/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <dlfcn.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_volcanic_draw_shader.h"
#include "pvr_volcanic_xfb_shader.h"
#include "pvr_volcanic_indexed_push_spv.h"
#include "vk_volcanic_compute_tiled_spv.h"
#include "pvr_volcanic_push_shader.h"
#include "pvr_buffer.h"
#include "pvr_descriptor_set.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"
#include "pvr_rt_dataset.h"
#include "pvr_sampler.h"
#include "pvr_winsys.h"
#include "pco/pco_volcanic_isa.h"
#include "volcanic/pvr_volcanic_private.h"
#include "pvr_query.h"

struct test_cache_entry {
   size_t data_size_off;
   size_t data_off;
   uint32_t data_size;
};

static size_t
test_cache_find_all_magic(const uint8_t *blob, size_t blob_sz, uint32_t magic,
                          struct test_cache_entry *out_entries, size_t max_entries)
{
   size_t n = 0U;
   if (blob_sz < 36U)
      return 0U;
   uint32_t count = 0U;
   memcpy(&count, blob + 32U, sizeof(count));
   size_t off = 36U;
   for (uint32_t i = 0U; i < count && off + 12U <= blob_sz && n < max_entries; i++) {
      uint32_t key_sz = 0U, data_sz = 0U;
      const size_t data_sz_off = off + 8U;
      memcpy(&key_sz, blob + off + 4U, sizeof(key_sz));
      memcpy(&data_sz, blob + data_sz_off, sizeof(data_sz));
      off += 12U;
      if (key_sz > blob_sz - off)
         break;
      off += key_sz;
      off = ALIGN_POT(off, 8U);
      if (data_sz > blob_sz - off)
         break;
      if (data_sz >= 8U) {
         uint32_t w0 = 0U, w1 = 0U;
         memcpy(&w0, blob + off, sizeof(w0));
         memcpy(&w1, blob + off + 4U, sizeof(w1));
         if (w0 == magic && w1 == 31U) {
            out_entries[n++] = (struct test_cache_entry){
               .data_size_off = data_sz_off,
               .data_off = off,
               .data_size = data_sz,
            };
         }
      }
      off += data_sz;
   }
   return n;
}

static bool
test_cache_find_magic(const uint8_t *blob, size_t blob_sz, uint32_t magic,
                      struct test_cache_entry *out_entry)
{
   return test_cache_find_all_magic(blob, blob_sz, magic, out_entry, 1U) == 1U;
}

static void
test_cache_poison_other_pvg(uint8_t *mut, const struct test_cache_entry *entries,
                            size_t n_entries, size_t keep_idx)
{
   const uint32_t bad_ver = 0U;
   for (size_t i = 0U; i < n_entries; i++) {
      if (i != keep_idx)
         memcpy(mut + entries[i].data_off + 4U, &bad_ver, 4U);
   }
}

static bool
test_cache_find_aux_magic(const uint8_t *blob, size_t blob_sz,
                          size_t start_off, size_t *out_off)
{
   const uint32_t aux_magic = 0x50564741U;
   for (size_t off = start_off; off + 8U <= blob_sz; off++) {
      uint32_t w0 = 0U;
      memcpy(&w0, blob + off, sizeof(w0));
      if (w0 == aux_magic) {
         *out_off = off;
         return true;
      }
   }
   return false;
}

static void
test_cache_expect_cs_miss(VkDevice device,
                          PFN_vkCreatePipelineCache p_create_cache,
                          PFN_vkDestroyPipelineCache p_destroy_cache,
                          PFN_vkCreateComputePipelines p_create_cs,
                          const VkComputePipelineCreateInfo *cp_ci,
                          const uint8_t *mutated, size_t mutated_sz)
{
   const VkPipelineCacheCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      .initialDataSize = mutated_sz,
      .pInitialData = mutated,
   };
   VkPipelineCache bad_cache = VK_NULL_HANDLE;
   assert(p_create_cache(device, &ci, NULL, &bad_cache) == VK_SUCCESS);
   VkComputePipelineCreateInfo miss_ci = *cp_ci;
   miss_ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   VkPipeline miss_pipe = VK_NULL_HANDLE;
   assert(p_create_cs(device, bad_cache, 1, &miss_ci, NULL, &miss_pipe) ==
          VK_PIPELINE_COMPILE_REQUIRED);
   assert(miss_pipe == VK_NULL_HANDLE);
   p_destroy_cache(device, bad_cache, NULL);
}

static void
test_cache_expect_gfx_miss(VkDevice device,
                           PFN_vkCreatePipelineCache p_create_cache,
                           PFN_vkDestroyPipelineCache p_destroy_cache,
                           PFN_vkCreateGraphicsPipelines p_create_gfx,
                           const VkGraphicsPipelineCreateInfo *gp_ci,
                           const uint8_t *mutated, size_t mutated_sz)
{
   const VkPipelineCacheCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      .initialDataSize = mutated_sz,
      .pInitialData = mutated,
   };
   VkPipelineCache bad_cache = VK_NULL_HANDLE;
   assert(p_create_cache(device, &ci, NULL, &bad_cache) == VK_SUCCESS);
   VkGraphicsPipelineCreateInfo miss_ci = *gp_ci;
   miss_ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   VkPipeline miss_pipe = VK_NULL_HANDLE;
   assert(p_create_gfx(device, bad_cache, 1, &miss_ci, NULL, &miss_pipe) ==
          VK_PIPELINE_COMPILE_REQUIRED);
   assert(miss_pipe == VK_NULL_HANDLE);
   p_destroy_cache(device, bad_cache, NULL);
}

/*
 * spirv-val verified GLSL 450 compute shader:
 *   layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
 *   layout(set = 0, binding = 0) buffer Buf { uint data[]; } buf;
 *   void main() { uint i = gl_GlobalInvocationID.x; buf.data[i] = i + 1u; }
 */
static const uint32_t comp_spv[205] = {
   0x07230203u, 0x00010000u, 0x0008000bu, 0x0000001eu, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00060010u, 0x00000004u,
   0x00000011u, 0x00000080u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u,
   0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u,
   0x00000008u, 0x00000069u, 0x00080005u, 0x0000000bu, 0x475f6c67u, 0x61626f6cu,
   0x766e496cu, 0x7461636fu, 0x496e6f69u, 0x00000044u, 0x00030005u, 0x00000011u,
   0x00667542u, 0x00050006u, 0x00000011u, 0x00000000u, 0x61746164u, 0x00000000u,
   0x00030005u, 0x00000013u, 0x00667562u, 0x00040047u, 0x0000000bu, 0x0000000bu,
   0x0000001cu, 0x00040047u, 0x00000010u, 0x00000006u, 0x00000004u, 0x00030047u,
   0x00000011u, 0x00000003u, 0x00050048u, 0x00000011u, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00040047u, 0x00000013u, 0x00000021u, 0x00000000u, 0x00040047u,
   0x00000013u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000001du, 0x0000000bu,
   0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
   0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u,
   0x00000007u, 0x00000006u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u,
   0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au,
   0x0000000bu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000000u,
   0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u, 0x0003001du, 0x00000010u,
   0x00000006u, 0x0003001eu, 0x00000011u, 0x00000010u, 0x00040020u, 0x00000012u,
   0x00000002u, 0x00000011u, 0x0004003bu, 0x00000012u, 0x00000013u, 0x00000002u,
   0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000014u,
   0x00000015u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000018u, 0x00000001u,
   0x00040020u, 0x0000001au, 0x00000002u, 0x00000006u, 0x0004002bu, 0x00000006u,
   0x0000001cu, 0x00000080u, 0x0006002cu, 0x00000009u, 0x0000001du, 0x0000001cu,
   0x00000018u, 0x00000018u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
   0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u,
   0x00000007u, 0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu,
   0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x0003003eu, 0x00000008u,
   0x0000000fu, 0x0004003du, 0x00000006u, 0x00000016u, 0x00000008u, 0x0004003du,
   0x00000006u, 0x00000017u, 0x00000008u, 0x00050080u, 0x00000006u, 0x00000019u,
   0x00000017u, 0x00000018u, 0x00060041u, 0x0000001au, 0x0000001bu, 0x00000013u,
   0x00000015u, 0x00000016u, 0x0003003eu, 0x0000001bu, 0x00000019u, 0x000100fdu,
   0x00010038u,
};

/* Empty compute shader with a 1x1x1 local size and no shared state. */
static const uint32_t empty_comp_spv[] = {
   0x07230203u, 0x00010000u, 0u, 5u, 0u,
   0x00020011u, 1u,
   0x0003000eu, 0u, 1u,
   0x0005000fu, 5u, 1u, 0x6e69616du, 0u,
   0x00060010u, 1u, 17u, 1u, 1u, 1u,
   0x00020013u, 2u,
   0x00030021u, 3u, 2u,
   0x00050036u, 2u, 1u, 0u, 3u,
   0x000200f8u, 4u,
   0x000100fdu,
   0x00010038u,
};

/* spirv-val verified GLSL 450 vertex shader (fullscreen triangle). */
static const uint32_t vert_spv[271] = {
   0x07230203u, 0x00010000u, 0x0008000bu, 0x00000028u, 0x00000000u, 0x00020011u,
   0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000000u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x00000019u, 0x0000001du, 0x00030003u,
   0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
   0x00030005u, 0x0000000cu, 0x00736f70u, 0x00060005u, 0x00000017u, 0x505f6c67u,
   0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x00000017u, 0x00000000u,
   0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x00000017u, 0x00000001u,
   0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u, 0x00000017u,
   0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u,
   0x00000017u, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu,
   0x00030005u, 0x00000019u, 0x00000000u, 0x00060005u, 0x0000001du, 0x565f6c67u,
   0x65747265u, 0x646e4978u, 0x00007865u, 0x00030047u, 0x00000017u, 0x00000002u,
   0x00050048u, 0x00000017u, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u,
   0x00000017u, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x00000017u,
   0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000017u, 0x00000003u,
   0x0000000bu, 0x00000004u, 0x00040047u, 0x0000001du, 0x0000000bu, 0x0000002au,
   0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
   0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u,
   0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u,
   0x00000009u, 0x00000003u, 0x0004001cu, 0x0000000au, 0x00000007u, 0x00000009u,
   0x00040020u, 0x0000000bu, 0x00000007u, 0x0000000au, 0x0004002bu, 0x00000006u,
   0x0000000du, 0x00000000u, 0x0004002bu, 0x00000006u, 0x0000000eu, 0xbf000000u,
   0x0005002cu, 0x00000007u, 0x0000000fu, 0x0000000du, 0x0000000eu, 0x0004002bu,
   0x00000006u, 0x00000010u, 0x3f000000u, 0x0005002cu, 0x00000007u, 0x00000011u,
   0x00000010u, 0x00000010u, 0x0005002cu, 0x00000007u, 0x00000012u, 0x0000000eu,
   0x00000010u, 0x0006002cu, 0x0000000au, 0x00000013u, 0x0000000fu, 0x00000011u,
   0x00000012u, 0x00040017u, 0x00000014u, 0x00000006u, 0x00000004u, 0x0004002bu,
   0x00000008u, 0x00000015u, 0x00000001u, 0x0004001cu, 0x00000016u, 0x00000006u,
   0x00000015u, 0x0006001eu, 0x00000017u, 0x00000014u, 0x00000006u, 0x00000016u,
   0x00000016u, 0x00040020u, 0x00000018u, 0x00000003u, 0x00000017u, 0x0004003bu,
   0x00000018u, 0x00000019u, 0x00000003u, 0x00040015u, 0x0000001au, 0x00000020u,
   0x00000001u, 0x0004002bu, 0x0000001au, 0x0000001bu, 0x00000000u, 0x00040020u,
   0x0000001cu, 0x00000001u, 0x0000001au, 0x0004003bu, 0x0000001cu, 0x0000001du,
   0x00000001u, 0x00040020u, 0x0000001fu, 0x00000007u, 0x00000007u, 0x0004002bu,
   0x00000006u, 0x00000022u, 0x3f800000u, 0x00040020u, 0x00000026u, 0x00000003u,
   0x00000014u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
   0x000200f8u, 0x00000005u, 0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000007u,
   0x0003003eu, 0x0000000cu, 0x00000013u, 0x0004003du, 0x0000001au, 0x0000001eu,
   0x0000001du, 0x00050041u, 0x0000001fu, 0x00000020u, 0x0000000cu, 0x0000001eu,
   0x0004003du, 0x00000007u, 0x00000021u, 0x00000020u, 0x00050051u, 0x00000006u,
   0x00000023u, 0x00000021u, 0x00000000u, 0x00050051u, 0x00000006u, 0x00000024u,
   0x00000021u, 0x00000001u, 0x00070050u, 0x00000014u, 0x00000025u, 0x00000023u,
   0x00000024u, 0x0000000du, 0x00000022u, 0x00050041u, 0x00000026u, 0x00000027u,
   0x00000019u, 0x0000001bu, 0x0003003eu, 0x00000027u, 0x00000025u, 0x000100fdu,
   0x00010038u,
};

/* spirv-val verified GLSL 450 fragment shader (solid red). */
static const uint32_t frag_spv[88] = {
   0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000du, 0x00000000u, 0x00020011u,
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

/* layout(push_constant) uniform PC { int i; } pc;
 * layout(binding = 0) uniform sampler2D tex[2];
 * layout(location = 0) out vec4 o;
 * void main() { o = texture(tex[pc.i & 1], vec2(0.5)); }
 *
 * Dynamically uniform indexing must use a memory-backed snapshot even
 * when the combined image sampler array belongs to a push layout.
 */
/*
 * Divergent NonUniformEXT input attachment array loads (color, depth without
 * InputAttachmentIndex, and stencil without InputAttachmentIndex) verifying
 * nir_lower_non_uniform_access waterfall lowering, in_memory descriptor set
 * selection, and off-chip ia_sampler wiring.
 */
static const uint32_t ia_nu_color_spv[268] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x0000002au, 0x00000000u, 0x00020011u,
   0x00000001u, 0x00020011u, 0x00000028u, 0x00020011u, 0x000014b5u, 0x00020011u,
   0x000014beu, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0008000fu, 0x00000004u,
   0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x0000001bu, 0x00000020u,
   0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u,
   0x00080004u, 0x455f4c47u, 0x6e5f5458u, 0x6e756e6fu, 0x726f6669u, 0x75715f6du,
   0x66696c61u, 0x00726569u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
   0x00030005u, 0x00000008u, 0x00786469u, 0x00060005u, 0x0000000cu, 0x465f6c67u,
   0x43676172u, 0x64726f6fu, 0x00000000u, 0x00030005u, 0x0000001bu, 0x0000006fu,
   0x00040005u, 0x00000020u, 0x75706e69u, 0x00007374u, 0x00040047u, 0x0000000cu,
   0x0000000bu, 0x0000000fu, 0x00040047u, 0x0000001bu, 0x0000001eu, 0x00000000u,
   0x00040047u, 0x00000020u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000020u,
   0x00000022u, 0x00000000u, 0x00040047u, 0x00000020u, 0x0000002bu, 0x00000000u,
   0x00030047u, 0x00000022u, 0x000014b4u, 0x00030047u, 0x00000024u, 0x000014b4u,
   0x00030047u, 0x00000025u, 0x000014b4u, 0x00020013u, 0x00000002u, 0x00030021u,
   0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000001u,
   0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00030016u, 0x00000009u,
   0x00000020u, 0x00040017u, 0x0000000au, 0x00000009u, 0x00000004u, 0x00040020u,
   0x0000000bu, 0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu, 0x0000000cu,
   0x00000001u, 0x00040015u, 0x0000000du, 0x00000020u, 0x00000000u, 0x0004002bu,
   0x0000000du, 0x0000000eu, 0x00000000u, 0x00040020u, 0x0000000fu, 0x00000001u,
   0x00000009u, 0x0004002bu, 0x0000000du, 0x00000013u, 0x00000001u, 0x0004002bu,
   0x00000006u, 0x00000018u, 0x00000003u, 0x00040020u, 0x0000001au, 0x00000003u,
   0x0000000au, 0x0004003bu, 0x0000001au, 0x0000001bu, 0x00000003u, 0x00090019u,
   0x0000001cu, 0x00000009u, 0x00000006u, 0x00000000u, 0x00000000u, 0x00000000u,
   0x00000002u, 0x00000000u, 0x0004002bu, 0x0000000du, 0x0000001du, 0x00000004u,
   0x0004001cu, 0x0000001eu, 0x0000001cu, 0x0000001du, 0x00040020u, 0x0000001fu,
   0x00000000u, 0x0000001eu, 0x0004003bu, 0x0000001fu, 0x00000020u, 0x00000000u,
   0x00040020u, 0x00000023u, 0x00000000u, 0x0000001cu, 0x0004002bu, 0x00000006u,
   0x00000026u, 0x00000000u, 0x00040017u, 0x00000027u, 0x00000006u, 0x00000002u,
   0x0005002cu, 0x00000027u, 0x00000028u, 0x00000026u, 0x00000026u, 0x00050036u,
   0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
   0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x00050041u, 0x0000000fu,
   0x00000010u, 0x0000000cu, 0x0000000eu, 0x0004003du, 0x00000009u, 0x00000011u,
   0x00000010u, 0x0004006eu, 0x00000006u, 0x00000012u, 0x00000011u, 0x00050041u,
   0x0000000fu, 0x00000014u, 0x0000000cu, 0x00000013u, 0x0004003du, 0x00000009u,
   0x00000015u, 0x00000014u, 0x0004006eu, 0x00000006u, 0x00000016u, 0x00000015u,
   0x00050080u, 0x00000006u, 0x00000017u, 0x00000012u, 0x00000016u, 0x000500c7u,
   0x00000006u, 0x00000019u, 0x00000017u, 0x00000018u, 0x0003003eu, 0x00000008u,
   0x00000019u, 0x0004003du, 0x00000006u, 0x00000021u, 0x00000008u, 0x00040053u,
   0x00000006u, 0x00000022u, 0x00000021u, 0x00050041u, 0x00000023u, 0x00000024u,
   0x00000020u, 0x00000022u, 0x0004003du, 0x0000001cu, 0x00000025u, 0x00000024u,
   0x00050062u, 0x0000000au, 0x00000029u, 0x00000025u, 0x00000028u, 0x0003003eu,
   0x0000001bu, 0x00000029u, 0x000100fdu, 0x00010038u,
};
static const uint32_t ia_nu_depth_no_idx_spv[264] = {
   0x07230203u, 0x00010500u, 0x00070000u, 0x0000002au, 0x00000000u, 0x00020011u,
   0x00000001u, 0x00020011u, 0x00000028u, 0x00020011u, 0x000014b5u, 0x00020011u,
   0x000014beu, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0008000fu, 0x00000004u,
   0x00000002u, 0x6e69616du, 0x00000000u, 0x00000003u, 0x00000004u, 0x00000005u,
   0x00030010u, 0x00000002u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u,
   0x00080004u, 0x455f4c47u, 0x6e5f5458u, 0x6e756e6fu, 0x726f6669u, 0x75715f6du,
   0x66696c61u, 0x00726569u, 0x00040005u, 0x00000002u, 0x6e69616du, 0x00000000u,
   0x00030005u, 0x00000006u, 0x00786469u, 0x00060005u, 0x00000003u, 0x465f6c67u,
   0x43676172u, 0x64726f6fu, 0x00000000u, 0x00030005u, 0x00000004u, 0x0000006fu,
   0x00040005u, 0x00000005u, 0x75706e69u, 0x00007374u, 0x00040047u, 0x00000003u,
   0x0000000bu, 0x0000000fu, 0x00040047u, 0x00000004u, 0x0000001eu, 0x00000000u,
   0x00040047u, 0x00000005u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000005u,
   0x00000022u, 0x00000000u, 0x00030047u, 0x00000007u, 0x000014b4u, 0x00030047u,
   0x00000008u, 0x000014b4u, 0x00030047u, 0x00000009u, 0x000014b4u, 0x00020013u,
   0x0000000au, 0x00030021u, 0x0000000bu, 0x0000000au, 0x00040015u, 0x0000000cu,
   0x00000020u, 0x00000001u, 0x00040020u, 0x0000000du, 0x00000007u, 0x0000000cu,
   0x00030016u, 0x0000000eu, 0x00000020u, 0x00040017u, 0x0000000fu, 0x0000000eu,
   0x00000004u, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000fu, 0x0004003bu,
   0x00000010u, 0x00000003u, 0x00000001u, 0x00040015u, 0x00000011u, 0x00000020u,
   0x00000000u, 0x0004002bu, 0x00000011u, 0x00000012u, 0x00000000u, 0x00040020u,
   0x00000013u, 0x00000001u, 0x0000000eu, 0x0004002bu, 0x00000011u, 0x00000014u,
   0x00000001u, 0x0004002bu, 0x0000000cu, 0x00000015u, 0x00000003u, 0x00040020u,
   0x00000016u, 0x00000003u, 0x0000000fu, 0x0004003bu, 0x00000016u, 0x00000004u,
   0x00000003u, 0x00090019u, 0x00000017u, 0x0000000eu, 0x00000006u, 0x00000000u,
   0x00000000u, 0x00000000u, 0x00000002u, 0x00000000u, 0x0004002bu, 0x00000011u,
   0x00000018u, 0x00000004u, 0x0004001cu, 0x00000019u, 0x00000017u, 0x00000018u,
   0x00040020u, 0x0000001au, 0x00000000u, 0x00000019u, 0x0004003bu, 0x0000001au,
   0x00000005u, 0x00000000u, 0x00040020u, 0x0000001bu, 0x00000000u, 0x00000017u,
   0x0004002bu, 0x0000000cu, 0x0000001cu, 0x00000000u, 0x00040017u, 0x0000001du,
   0x0000000cu, 0x00000002u, 0x0005002cu, 0x0000001du, 0x0000001eu, 0x0000001cu,
   0x0000001cu, 0x00050036u, 0x0000000au, 0x00000002u, 0x00000000u, 0x0000000bu,
   0x000200f8u, 0x0000001fu, 0x0004003bu, 0x0000000du, 0x00000006u, 0x00000007u,
   0x00050041u, 0x00000013u, 0x00000020u, 0x00000003u, 0x00000012u, 0x0004003du,
   0x0000000eu, 0x00000021u, 0x00000020u, 0x0004006eu, 0x0000000cu, 0x00000022u,
   0x00000021u, 0x00050041u, 0x00000013u, 0x00000023u, 0x00000003u, 0x00000014u,
   0x0004003du, 0x0000000eu, 0x00000024u, 0x00000023u, 0x0004006eu, 0x0000000cu,
   0x00000025u, 0x00000024u, 0x00050080u, 0x0000000cu, 0x00000026u, 0x00000022u,
   0x00000025u, 0x000500c7u, 0x0000000cu, 0x00000027u, 0x00000026u, 0x00000015u,
   0x0003003eu, 0x00000006u, 0x00000027u, 0x0004003du, 0x0000000cu, 0x00000028u,
   0x00000006u, 0x00040053u, 0x0000000cu, 0x00000007u, 0x00000028u, 0x00050041u,
   0x0000001bu, 0x00000008u, 0x00000005u, 0x00000007u, 0x0004003du, 0x00000017u,
   0x00000009u, 0x00000008u, 0x00050062u, 0x0000000fu, 0x00000029u, 0x00000009u,
   0x0000001eu, 0x0003003eu, 0x00000004u, 0x00000029u, 0x000100fdu, 0x00010038u,
};
static const uint32_t ia_nu_stencil_no_idx_spv[269] = {
   0x07230203u, 0x00010500u, 0x00070000u, 0x0000002bu, 0x00000000u, 0x00020011u,
   0x00000001u, 0x00020011u, 0x00000028u, 0x00020011u, 0x000014b5u, 0x00020011u,
   0x000014beu, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
   0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0008000fu, 0x00000004u,
   0x00000002u, 0x6e69616du, 0x00000000u, 0x00000003u, 0x00000004u, 0x00000005u,
   0x00030010u, 0x00000002u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u,
   0x00080004u, 0x455f4c47u, 0x6e5f5458u, 0x6e756e6fu, 0x726f6669u, 0x75715f6du,
   0x66696c61u, 0x00726569u, 0x00040005u, 0x00000002u, 0x6e69616du, 0x00000000u,
   0x00030005u, 0x00000006u, 0x00786469u, 0x00060005u, 0x00000003u, 0x465f6c67u,
   0x43676172u, 0x64726f6fu, 0x00000000u, 0x00030005u, 0x00000004u, 0x0000006fu,
   0x00040005u, 0x00000005u, 0x706e6973u, 0x00737475u, 0x00040047u, 0x00000003u,
   0x0000000bu, 0x0000000fu, 0x00040047u, 0x00000004u, 0x0000001eu, 0x00000000u,
   0x00040047u, 0x00000005u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000005u,
   0x00000022u, 0x00000000u, 0x00030047u, 0x00000007u, 0x000014b4u, 0x00030047u,
   0x00000008u, 0x000014b4u, 0x00030047u, 0x00000009u, 0x000014b4u, 0x00020013u,
   0x0000000au, 0x00030021u, 0x0000000bu, 0x0000000au, 0x00040015u, 0x0000000cu,
   0x00000020u, 0x00000001u, 0x00040020u, 0x0000000du, 0x00000007u, 0x0000000cu,
   0x00030016u, 0x0000000eu, 0x00000020u, 0x00040017u, 0x0000000fu, 0x0000000eu,
   0x00000004u, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000fu, 0x0004003bu,
   0x00000010u, 0x00000003u, 0x00000001u, 0x00040015u, 0x00000011u, 0x00000020u,
   0x00000000u, 0x0004002bu, 0x00000011u, 0x00000012u, 0x00000000u, 0x00040020u,
   0x00000013u, 0x00000001u, 0x0000000eu, 0x0004002bu, 0x00000011u, 0x00000014u,
   0x00000001u, 0x0004002bu, 0x0000000cu, 0x00000015u, 0x00000003u, 0x00040017u,
   0x00000016u, 0x00000011u, 0x00000004u, 0x00040020u, 0x00000017u, 0x00000003u,
   0x00000016u, 0x0004003bu, 0x00000017u, 0x00000004u, 0x00000003u, 0x00090019u,
   0x00000018u, 0x00000011u, 0x00000006u, 0x00000000u, 0x00000000u, 0x00000000u,
   0x00000002u, 0x00000000u, 0x0004002bu, 0x00000011u, 0x00000019u, 0x00000004u,
   0x0004001cu, 0x0000001au, 0x00000018u, 0x00000019u, 0x00040020u, 0x0000001bu,
   0x00000000u, 0x0000001au, 0x0004003bu, 0x0000001bu, 0x00000005u, 0x00000000u,
   0x00040020u, 0x0000001cu, 0x00000000u, 0x00000018u, 0x0004002bu, 0x0000000cu,
   0x0000001du, 0x00000000u, 0x00040017u, 0x0000001eu, 0x0000000cu, 0x00000002u,
   0x0005002cu, 0x0000001eu, 0x0000001fu, 0x0000001du, 0x0000001du, 0x00050036u,
   0x0000000au, 0x00000002u, 0x00000000u, 0x0000000bu, 0x000200f8u, 0x00000020u,
   0x0004003bu, 0x0000000du, 0x00000006u, 0x00000007u, 0x00050041u, 0x00000013u,
   0x00000021u, 0x00000003u, 0x00000012u, 0x0004003du, 0x0000000eu, 0x00000022u,
   0x00000021u, 0x0004006eu, 0x0000000cu, 0x00000023u, 0x00000022u, 0x00050041u,
   0x00000013u, 0x00000024u, 0x00000003u, 0x00000014u, 0x0004003du, 0x0000000eu,
   0x00000025u, 0x00000024u, 0x0004006eu, 0x0000000cu, 0x00000026u, 0x00000025u,
   0x00050080u, 0x0000000cu, 0x00000027u, 0x00000023u, 0x00000026u, 0x000500c7u,
   0x0000000cu, 0x00000028u, 0x00000027u, 0x00000015u, 0x0003003eu, 0x00000006u,
   0x00000028u, 0x0004003du, 0x0000000cu, 0x00000029u, 0x00000006u, 0x00040053u,
   0x0000000cu, 0x00000007u, 0x00000029u, 0x00050041u, 0x0000001cu, 0x00000008u,
   0x00000005u, 0x00000007u, 0x0004003du, 0x00000018u, 0x00000009u, 0x00000008u,
   0x00060062u, 0x00000016u, 0x0000002au, 0x00000009u, 0x0000001fu, 0x00002000u,
   0x0003003eu, 0x00000004u, 0x0000002au, 0x000100fdu, 0x00010038u,
};

static const uint32_t indexed_push_frag_spv[] = {
   0x07230203u, 0x00010500u, 0x0008000bu, 0x00000022u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
   0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
   0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000010u, 0x00000014u,
   0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
   0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u, 0x0000006fu, 0x00030005u, 0x00000010u, 0x00786574u,
   0x00030005u, 0x00000012u, 0x00004350u, 0x00040006u, 0x00000012u, 0x00000000u, 0x00000069u, 0x00030005u,
   0x00000014u, 0x00006370u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000010u,
   0x00000021u, 0x00000000u, 0x00040047u, 0x00000010u, 0x00000022u, 0x00000000u, 0x00030047u, 0x00000012u,
   0x00000002u, 0x00050048u, 0x00000012u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00020013u, 0x00000002u,
   0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u,
   0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u,
   0x00000009u, 0x00000003u, 0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u,
   0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040015u, 0x0000000cu,
   0x00000020u, 0x00000000u, 0x0004002bu, 0x0000000cu, 0x0000000du, 0x00000002u, 0x0004001cu, 0x0000000eu,
   0x0000000bu, 0x0000000du, 0x00040020u, 0x0000000fu, 0x00000000u, 0x0000000eu, 0x0004003bu, 0x0000000fu,
   0x00000010u, 0x00000000u, 0x00040015u, 0x00000011u, 0x00000020u, 0x00000001u, 0x0003001eu, 0x00000012u,
   0x00000011u, 0x00040020u, 0x00000013u, 0x00000009u, 0x00000012u, 0x0004003bu, 0x00000013u, 0x00000014u,
   0x00000009u, 0x0004002bu, 0x00000011u, 0x00000015u, 0x00000000u, 0x00040020u, 0x00000016u, 0x00000009u,
   0x00000011u, 0x0004002bu, 0x00000011u, 0x00000019u, 0x00000001u, 0x00040020u, 0x0000001bu, 0x00000000u,
   0x0000000bu, 0x00040017u, 0x0000001eu, 0x00000006u, 0x00000002u, 0x0004002bu, 0x00000006u, 0x0000001fu,
   0x3f000000u, 0x0005002cu, 0x0000001eu, 0x00000020u, 0x0000001fu, 0x0000001fu, 0x00050036u, 0x00000002u,
   0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x00000016u, 0x00000017u,
   0x00000014u, 0x00000015u, 0x0004003du, 0x00000011u, 0x00000018u, 0x00000017u, 0x000500c7u, 0x00000011u,
   0x0000001au, 0x00000018u, 0x00000019u, 0x00050041u, 0x0000001bu, 0x0000001cu, 0x00000010u, 0x0000001au,
   0x0004003du, 0x0000000bu, 0x0000001du, 0x0000001cu, 0x00050057u, 0x00000007u, 0x00000021u, 0x0000001du,
   0x00000020u, 0x0003003eu, 0x00000009u, 0x00000021u, 0x000100fdu, 0x00010038u,
};

#define LOAD_INST(fn)                                                \
   PFN_##fn p_##fn = (PFN_##fn)p_vkGetInstanceProcAddr(instance, #fn); \
   assert(p_##fn != NULL)

#define LOAD_DEV(fn)                                             \
   PFN_##fn p_##fn = (PFN_##fn)p_vkGetDeviceProcAddr(device, #fn); \
   assert(p_##fn != NULL)

/* The shim executes transfers and expands draws but does not execute USC.
 * Exercise a restarted indexed strip and use its byte count for another
 * capture. Resubmit the same recording with different initial counts.
 */
static void check_xfb_commands(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                               VkDevice device, VkQueue queue,
                               const VkCommandBufferAllocateInfo *allocate,
                               const VkRenderPassBeginInfo *pass,
                               const VkGraphicsPipelineCreateInfo *graphics,
                               VkBuffer buffer, VkDeviceMemory memory)
{
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkGetPipelineExecutableInternalRepresentationsKHR);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBindIndexBuffer);
   LOAD_DEV(vkCmdBindTransformFeedbackBuffersEXT);
   LOAD_DEV(vkCmdBeginTransformFeedbackEXT);
   LOAD_DEV(vkCmdEndTransformFeedbackEXT);
   LOAD_DEV(vkCmdDrawIndexed);
   LOAD_DEV(vkCmdDrawIndirectByteCountEXT);
   LOAD_DEV(vkCmdDrawIndirect);
   LOAD_DEV(vkCmdPipelineBarrier);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkDestroyShaderModule);

   VkShaderModuleCreateInfo module = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .pCode = xfb_vert_spv, .codeSize = sizeof(xfb_vert_spv),
   };
   VkPipelineShaderStageCreateInfo stages[] = { graphics->pStages[0], graphics->pStages[1] };
   assert(p_vkCreateShaderModule(device, &module, NULL, &stages[0].module) == VK_SUCCESS);
   VkGraphicsPipelineCreateInfo ci = *graphics;
   ci.pStages = stages;
   ci.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
   VkPipeline pipe;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ci, NULL, &pipe) == VK_SUCCESS);

   /* The shim does not execute USC. Check that the captured varying
    * survives VS/FS linking as a shader memory write.
    */
   VkPipelineExecutableInfoKHR vs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipe, .executableIndex = 0,
   };
   VkPipelineExecutableInternalRepresentationKHR ir[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR },
   };
   uint32_t count = ARRAY_SIZE(ir);
   assert(p_vkGetPipelineExecutableInternalRepresentationsKHR(device, &vs, &count, ir) == VK_SUCCESS);
   bool has_capture_store = false;
   for (unsigned i = 0; i < count; ++i) {
      if (!ir[i].isText)
         continue;
      ir[i].pData = malloc(ir[i].dataSize);
      assert(ir[i].pData);
      assert(p_vkGetPipelineExecutableInternalRepresentationsKHR(device, &vs, &count, ir) == VK_SUCCESS);
      has_capture_store |= strstr(ir[i].pData, "store_global_2x32") != NULL;
      free(ir[i].pData);
      ir[i].pData = NULL;
   }
   assert(has_capture_store);

   VkCommandBuffer cmd;
   assert(p_vkAllocateCommandBuffers(device, allocate, &cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
   assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
   VkDeviceSize range = 128, size = 128, initial = 4, captured = 8, replayed = 12;
   p_vkCmdBeginRenderPass(cmd, pass, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   p_vkCmdBindIndexBuffer(cmd, buffer, 32, VK_INDEX_TYPE_UINT16);
   p_vkCmdBindTransformFeedbackBuffersEXT(cmd, 0, 1, &buffer, &range, &size);
   p_vkCmdBeginTransformFeedbackEXT(cmd, 0, 1, &buffer, &initial);
   p_vkCmdDrawIndexed(cmd, 8, 1, 0, 0, 0);
   p_vkCmdEndTransformFeedbackEXT(cmd, 0, 1, &buffer, &captured);
   p_vkCmdEndRenderPass(cmd);
   VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT |
                       VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
   };
   p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                          VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                          0, 1, &barrier, 0, NULL, 0, NULL);
   p_vkCmdBeginRenderPass(cmd, pass, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   p_vkCmdBeginTransformFeedbackEXT(cmd, 0, 0, NULL, NULL);
   p_vkCmdDrawIndirectByteCountEXT(cmd, 2, 1, buffer, captured, 72, 8);
   p_vkCmdEndTransformFeedbackEXT(cmd, 0, 1, &buffer, &replayed);
   p_vkCmdEndRenderPass(cmd);
   /* Keep capture active across an indirect split, then use the published
    * byte counter as vertexCount in a second indirect argument record.
    */
   VkDeviceSize args = 64, produced_args = 80, final_counter = 96;
   VkDeviceSize ranges[] = { 512, 768 };
   p_vkCmdBeginRenderPass(cmd, pass, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   p_vkCmdBindTransformFeedbackBuffersEXT(cmd, 0, 1, &buffer, &ranges[0], &size);
   p_vkCmdBeginTransformFeedbackEXT(cmd, 0, 0, NULL, NULL);
   p_vkCmdDrawIndexed(cmd, 8, 1, 0, 0, 0);
   p_vkCmdDrawIndirect(cmd, buffer, args, 1, sizeof(VkDrawIndirectCommand));
   p_vkCmdEndTransformFeedbackEXT(cmd, 0, 1, &buffer, &produced_args);
   const VkMemoryBarrier counter_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
      .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
   };
   p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                          VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0,
                          1, &counter_barrier, 0, NULL, 0, NULL);
   p_vkCmdBindTransformFeedbackBuffersEXT(cmd, 0, 1, &buffer, &ranges[1], &size);
   p_vkCmdBeginTransformFeedbackEXT(cmd, 0, 0, NULL, NULL);
   p_vkCmdDrawIndirect(cmd, buffer, produced_args, 1, sizeof(VkDrawIndirectCommand));
   p_vkCmdEndTransformFeedbackEXT(cmd, 0, 1, &buffer, &final_counter);
   p_vkCmdEndRenderPass(cmd);
   barrier.srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
   barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
   p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT, VK_PIPELINE_STAGE_HOST_BIT,
                          0, 1, &barrier, 0, NULL, 0, NULL);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

   uint32_t *mapped;
   assert(p_vkMapMemory(device, memory, 0, 4096, 0, (void **)&mapped) == VK_SUCCESS);
   const uint16_t indices[] = { 3, 0, 1, 3, UINT16_MAX, 2, 3, 4 };
   memcpy((uint8_t *)mapped + 32, indices, sizeof(indices));
   VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                           .commandBufferCount = 1, .pCommandBuffers = &cmd };
   const struct { uint32_t start, end, replay; } cases[] = {
      { 24, 96, 48 }, /* Three strip triangles, then two instances of a three-vertex strip. */
      { 104, 128, 128 - 8 }, /* Only one triangle fits. Replay captures five whole triangles. */
      { 0, 72, 0 }, /* counterOffset equals the byte count. */
   };
   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      VkDrawIndirectCommand input = { 3, 1, 0, 0 };
      memcpy((uint8_t *)mapped + args, &input, sizeof(input));
      input.vertexCount = 0;
      memcpy((uint8_t *)mapped + produced_args, &input, sizeof(input));
      mapped[final_counter / 4] = 0;
      mapped[1] = cases[i].start;
      mapped[2] = mapped[3] = UINT32_MAX;
      assert(p_vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      assert(mapped[2] == cases[i].end && mapped[3] == cases[i].replay);
      assert(mapped[produced_args / 4] == 96 && mapped[final_counter / 4] == 120);
   }
   p_vkUnmapMemory(device, memory);
   p_vkFreeCommandBuffers(device, allocate->commandPool, 1, &cmd);
   p_vkDestroyPipeline(device, pipe, NULL);
   p_vkDestroyShaderModule(device, stages[0].module, NULL);
}

static void
check_dxvk_device_and_xfb_streams(
   PFN_vkGetPhysicalDeviceFeatures2 p_vkGetPhysicalDeviceFeatures2,
   PFN_vkGetPhysicalDeviceMemoryProperties p_vkGetPhysicalDeviceMemoryProperties,
   PFN_vkCreateDevice p_vkCreateDevice,
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkPhysicalDevice pdev,
   VkRenderPass rpass,
   VkPipelineLayout playout,
   VkShaderModule frag_mod)
{
   /* spirv-val verified VS + GS writing XFB stream 0 (buffer 0, stride 32)
    * and XFB stream 1 (buffer 1, stride 8) via EmitStreamVertex/EndStreamPrimitive.
    */
   static const uint32_t gs_xfb_vert_spv[] = {
      0x07230203u, 0x00010000u, 0x0008000bu, 0x0000001du, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
      0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
      0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x00000011u, 0x00030003u,
      0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060005u, 0x0000000bu,
      0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000000bu, 0x00000000u, 0x505f6c67u,
      0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000000bu, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u,
      0x00000000u, 0x00070006u, 0x0000000bu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu,
      0x00070006u, 0x0000000bu, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u,
      0x0000000du, 0x00000000u, 0x00060005u, 0x00000011u, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u,
      0x00030047u, 0x0000000bu, 0x00000002u, 0x00050048u, 0x0000000bu, 0x00000000u, 0x0000000bu, 0x00000000u,
      0x00050048u, 0x0000000bu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000000bu, 0x00000002u,
      0x0000000bu, 0x00000003u, 0x00050048u, 0x0000000bu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u,
      0x00000011u, 0x0000000bu, 0x0000002au, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
      0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040015u,
      0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u, 0x00000001u, 0x0004001cu,
      0x0000000au, 0x00000006u, 0x00000009u, 0x0006001eu, 0x0000000bu, 0x00000007u, 0x00000006u, 0x0000000au,
      0x0000000au, 0x00040020u, 0x0000000cu, 0x00000003u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du,
      0x00000003u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000eu, 0x0000000fu,
      0x00000000u, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000eu, 0x0004003bu, 0x00000010u, 0x00000011u,
      0x00000001u, 0x0004002bu, 0x00000006u, 0x00000014u, 0x3e800000u, 0x0004002bu, 0x00000006u, 0x00000016u,
      0x3f000000u, 0x0004002bu, 0x00000006u, 0x00000018u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000019u,
      0x3f800000u, 0x00040020u, 0x0000001bu, 0x00000003u, 0x00000007u, 0x00050036u, 0x00000002u, 0x00000004u,
      0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x0000000eu, 0x00000012u, 0x00000011u,
      0x0004006fu, 0x00000006u, 0x00000013u, 0x00000012u, 0x00050085u, 0x00000006u, 0x00000015u, 0x00000013u,
      0x00000014u, 0x00050083u, 0x00000006u, 0x00000017u, 0x00000015u, 0x00000016u, 0x00070050u, 0x00000007u,
      0x0000001au, 0x00000017u, 0x00000018u, 0x00000018u, 0x00000019u, 0x00050041u, 0x0000001bu, 0x0000001cu,
      0x0000000du, 0x0000000fu, 0x0003003eu, 0x0000001cu, 0x0000001au, 0x000100fdu, 0x00010038u,
   };
   static const uint32_t gs_xfb_geom_spv[] = {
      0x07230203u, 0x00010000u, 0x0008000bu, 0x00000031u, 0x00000000u, 0x00020011u, 0x00000002u, 0x00020011u,
      0x00000035u, 0x00020011u, 0x00000036u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
      0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x000a000fu, 0x00000003u, 0x00000004u, 0x6e69616du,
      0x00000000u, 0x0000000bu, 0x00000011u, 0x0000001du, 0x00000026u, 0x0000002bu, 0x00030010u, 0x00000004u,
      0x0000000bu, 0x00030010u, 0x00000004u, 0x00000013u, 0x00040010u, 0x00000004u, 0x00000000u, 0x00000001u,
      0x00030010u, 0x00000004u, 0x0000001bu, 0x00040010u, 0x00000004u, 0x0000001au, 0x00000002u, 0x00030003u,
      0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u,
      0x00000070u, 0x00070005u, 0x0000000bu, 0x505f6c67u, 0x696d6972u, 0x65766974u, 0x6e494449u, 0x00000000u,
      0x00060005u, 0x0000000fu, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000000fu,
      0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00030005u, 0x00000011u, 0x00000000u, 0x00040005u,
      0x0000001du, 0x5f74756fu, 0x00003073u, 0x00040005u, 0x00000026u, 0x5f74756fu, 0x00003173u, 0x00050005u,
      0x0000002bu, 0x5f74756fu, 0x745f3173u, 0x00006761u, 0x00040047u, 0x0000000bu, 0x0000000bu, 0x00000007u,
      0x00030047u, 0x0000000fu, 0x00000002u, 0x00050048u, 0x0000000fu, 0x00000000u, 0x0000000bu, 0x00000000u,
      0x00050048u, 0x0000000fu, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000011u, 0x0000001du,
      0x00000000u, 0x00040047u, 0x00000011u, 0x00000024u, 0x00000000u, 0x00040047u, 0x00000011u, 0x00000025u,
      0x00000020u, 0x00040047u, 0x0000001du, 0x0000001du, 0x00000000u, 0x00040047u, 0x0000001du, 0x0000001eu,
      0x00000000u, 0x00040047u, 0x0000001du, 0x00000023u, 0x00000010u, 0x00040047u, 0x0000001du, 0x00000024u,
      0x00000000u, 0x00040047u, 0x0000001du, 0x00000025u, 0x00000020u, 0x00040047u, 0x00000026u, 0x0000001du,
      0x00000001u, 0x00040047u, 0x00000026u, 0x0000001eu, 0x00000001u, 0x00040047u, 0x00000026u, 0x00000023u,
      0x00000000u, 0x00040047u, 0x00000026u, 0x00000024u, 0x00000001u, 0x00040047u, 0x00000026u, 0x00000025u,
      0x00000008u, 0x00040047u, 0x0000002bu, 0x0000001du, 0x00000001u, 0x00040047u, 0x0000002bu, 0x0000001eu,
      0x00000002u, 0x00040047u, 0x0000002bu, 0x00000023u, 0x00000004u, 0x00040047u, 0x0000002bu, 0x00000024u,
      0x00000001u, 0x00040047u, 0x0000002bu, 0x00000025u, 0x00000008u, 0x00020013u, 0x00000002u, 0x00030021u,
      0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040020u, 0x00000007u, 0x00000007u,
      0x00000006u, 0x00040015u, 0x00000009u, 0x00000020u, 0x00000001u, 0x00040020u, 0x0000000au, 0x00000001u,
      0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x00040017u, 0x0000000eu, 0x00000006u,
      0x00000004u, 0x0003001eu, 0x0000000fu, 0x0000000eu, 0x00040020u, 0x00000010u, 0x00000003u, 0x0000000fu,
      0x0004003bu, 0x00000010u, 0x00000011u, 0x00000003u, 0x0004002bu, 0x00000009u, 0x00000012u, 0x00000000u,
      0x0004002bu, 0x00000006u, 0x00000013u, 0xbf000000u, 0x0004002bu, 0x00000006u, 0x00000015u, 0x3f000000u,
      0x0004002bu, 0x00000006u, 0x00000018u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000019u, 0x3f800000u,
      0x00040020u, 0x0000001bu, 0x00000003u, 0x0000000eu, 0x0004003bu, 0x0000001bu, 0x0000001du, 0x00000003u,
      0x0004002bu, 0x00000006u, 0x00000020u, 0x40000000u, 0x0004002bu, 0x00000006u, 0x00000021u, 0x40400000u,
      0x0004002bu, 0x00000006u, 0x00000022u, 0x40800000u, 0x00040015u, 0x00000024u, 0x00000020u, 0x00000000u,
      0x00040020u, 0x00000025u, 0x00000003u, 0x00000024u, 0x0004003bu, 0x00000025u, 0x00000026u, 0x00000003u,
      0x0004002bu, 0x00000024u, 0x00000027u, 0x00000100u, 0x0004003bu, 0x00000025u, 0x0000002bu, 0x00000003u,
      0x0004002bu, 0x00000024u, 0x0000002cu, 0xcafe0000u, 0x0004002bu, 0x00000009u, 0x00000030u, 0x00000001u,
      0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu,
      0x00000007u, 0x00000008u, 0x00000007u, 0x0004003du, 0x00000009u, 0x0000000cu, 0x0000000bu, 0x0004006fu,
      0x00000006u, 0x0000000du, 0x0000000cu, 0x0003003eu, 0x00000008u, 0x0000000du, 0x0004003du, 0x00000006u,
      0x00000014u, 0x00000008u, 0x00050085u, 0x00000006u, 0x00000016u, 0x00000014u, 0x00000015u, 0x00050081u,
      0x00000006u, 0x00000017u, 0x00000013u, 0x00000016u, 0x00070050u, 0x0000000eu, 0x0000001au, 0x00000017u,
      0x00000018u, 0x00000018u, 0x00000019u, 0x00050041u, 0x0000001bu, 0x0000001cu, 0x00000011u, 0x00000012u,
      0x0003003eu, 0x0000001cu, 0x0000001au, 0x0004003du, 0x00000006u, 0x0000001eu, 0x00000008u, 0x00050081u,
      0x00000006u, 0x0000001fu, 0x00000019u, 0x0000001eu, 0x00070050u, 0x0000000eu, 0x00000023u, 0x0000001fu,
      0x00000020u, 0x00000021u, 0x00000022u, 0x0003003eu, 0x0000001du, 0x00000023u, 0x000200dcu, 0x00000012u,
      0x000200ddu, 0x00000012u, 0x0004003du, 0x00000009u, 0x00000028u, 0x0000000bu, 0x0004007cu, 0x00000024u,
      0x00000029u, 0x00000028u, 0x00050080u, 0x00000024u, 0x0000002au, 0x00000027u, 0x00000029u, 0x0003003eu,
      0x00000026u, 0x0000002au, 0x0004003du, 0x00000009u, 0x0000002du, 0x0000000bu, 0x0004007cu, 0x00000024u,
      0x0000002eu, 0x0000002du, 0x00050080u, 0x00000024u, 0x0000002fu, 0x0000002cu, 0x0000002eu, 0x0003003eu,
      0x0000002bu, 0x0000002fu, 0x000200dcu, 0x00000030u, 0x000200ddu, 0x00000030u, 0x000100fdu, 0x00010038u,
   };

   VkPhysicalDeviceTransformFeedbackFeaturesEXT q_xfb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
   };
   VkPhysicalDeviceRobustness2FeaturesEXT q_rob2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
      .pNext = &q_xfb,
   };
   VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT q_nsc = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT,
      .pNext = &q_rob2,
   };
   VkPhysicalDeviceDepthClipEnableFeaturesEXT q_dce = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT,
      .pNext = &q_nsc,
   };
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT q_eds3 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
      .pNext = &q_dce,
   };
   VkPhysicalDeviceVertexAttributeDivisorFeatures q_div = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES,
      .pNext = &q_eds3,
   };
   VkPhysicalDeviceFeatures2 q_f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &q_div,
   };
   p_vkGetPhysicalDeviceFeatures2(pdev, &q_f2);
   assert(q_f2.features.geometryShader == VK_TRUE);
   assert(q_xfb.transformFeedback == VK_TRUE && q_xfb.geometryStreams == VK_TRUE);
   assert(q_rob2.robustBufferAccess2 == VK_TRUE &&
          q_rob2.robustImageAccess2 == VK_TRUE &&
          q_rob2.nullDescriptor == VK_TRUE);
   assert(q_nsc.nonSeamlessCubeMap == VK_TRUE);
   assert(q_dce.depthClipEnable == VK_TRUE);
   assert(q_eds3.extendedDynamicState3DepthClipEnable == VK_TRUE);
   assert(q_div.vertexAttributeInstanceRateZeroDivisor == VK_TRUE);

   const char *dxvk_exts[] = {
      VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
      VK_EXT_ROBUSTNESS_2_EXTENSION_NAME,
      VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME,
      VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME,
      VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
      VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME,
   };
   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &qprio,
   };
   const VkPhysicalDeviceFeatures enabled_core = {
      .geometryShader = VK_TRUE,
      .multiViewport = VK_TRUE,
      .multiDrawIndirect = VK_TRUE,
      .drawIndirectFirstInstance = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &q_div,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(dxvk_exts),
      .ppEnabledExtensionNames = dxvk_exts,
      .pEnabledFeatures = &enabled_core,
   };
   VkDevice dxvk_dev = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dci, NULL, &dxvk_dev) == VK_SUCCESS && dxvk_dev != VK_NULL_HANDLE);

   VkPhysicalDeviceMemoryProperties mem_props = { 0 };
   p_vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   uint32_t hv_type = UINT32_MAX;
   for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
      if ((mem_props.memoryTypes[i].propertyFlags &
           (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
          (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
         hv_type = i;
         break;
      }
   }
   assert(hv_type != UINT32_MAX);

   PFN_vkAllocateMemory dxvk_vkAllocateMemory =
      (PFN_vkAllocateMemory)p_vkGetDeviceProcAddr(dxvk_dev, "vkAllocateMemory");
   PFN_vkFreeMemory dxvk_vkFreeMemory =
      (PFN_vkFreeMemory)p_vkGetDeviceProcAddr(dxvk_dev, "vkFreeMemory");
   PFN_vkCreateShaderModule dxvk_vkCreateShaderModule =
      (PFN_vkCreateShaderModule)p_vkGetDeviceProcAddr(dxvk_dev, "vkCreateShaderModule");
   PFN_vkDestroyShaderModule dxvk_vkDestroyShaderModule =
      (PFN_vkDestroyShaderModule)p_vkGetDeviceProcAddr(dxvk_dev, "vkDestroyShaderModule");
   PFN_vkCreatePipelineLayout dxvk_vkCreatePipelineLayout =
      (PFN_vkCreatePipelineLayout)p_vkGetDeviceProcAddr(dxvk_dev, "vkCreatePipelineLayout");
   PFN_vkDestroyPipelineLayout dxvk_vkDestroyPipelineLayout =
      (PFN_vkDestroyPipelineLayout)p_vkGetDeviceProcAddr(dxvk_dev, "vkDestroyPipelineLayout");
   PFN_vkCreateRenderPass dxvk_vkCreateRenderPass =
      (PFN_vkCreateRenderPass)p_vkGetDeviceProcAddr(dxvk_dev, "vkCreateRenderPass");
   PFN_vkDestroyRenderPass dxvk_vkDestroyRenderPass =
      (PFN_vkDestroyRenderPass)p_vkGetDeviceProcAddr(dxvk_dev, "vkDestroyRenderPass");
   PFN_vkCreateGraphicsPipelines dxvk_vkCreateGraphicsPipelines =
      (PFN_vkCreateGraphicsPipelines)p_vkGetDeviceProcAddr(dxvk_dev, "vkCreateGraphicsPipelines");
   PFN_vkCreatePipelineCache dxvk_vkCreatePipelineCache =
      (PFN_vkCreatePipelineCache)p_vkGetDeviceProcAddr(dxvk_dev, "vkCreatePipelineCache");
   PFN_vkGetPipelineCacheData dxvk_vkGetPipelineCacheData =
      (PFN_vkGetPipelineCacheData)p_vkGetDeviceProcAddr(dxvk_dev, "vkGetPipelineCacheData");
   PFN_vkDestroyPipelineCache dxvk_vkDestroyPipelineCache =
      (PFN_vkDestroyPipelineCache)p_vkGetDeviceProcAddr(dxvk_dev, "vkDestroyPipelineCache");
   PFN_vkDestroyPipeline dxvk_vkDestroyPipeline =
      (PFN_vkDestroyPipeline)p_vkGetDeviceProcAddr(dxvk_dev, "vkDestroyPipeline");
   PFN_vkDestroyDevice dxvk_vkDestroyDevice =
      (PFN_vkDestroyDevice)p_vkGetDeviceProcAddr(dxvk_dev, "vkDestroyDevice");
   (void)rpass;
   (void)playout;
   (void)frag_mod;

   /* OOM allocation must return VK_ERROR_OUT_OF_DEVICE_MEMORY (not MEMORY_MAP_FAILED). */
   VkDeviceMemory oom_mem = VK_NULL_HANDLE;
   const VkMemoryAllocateInfo oom_overflow = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = UINT64_MAX - 1024ULL,
      .memoryTypeIndex = hv_type,
   };
   assert(dxvk_vkAllocateMemory(dxvk_dev, &oom_overflow, NULL, &oom_mem) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(oom_mem == VK_NULL_HANDLE);

   const VkMemoryAllocateInfo oom_huge = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = (VkDeviceSize)256ULL * 1024ULL * 1024ULL * 1024ULL,
      .memoryTypeIndex = hv_type,
   };
   assert(dxvk_vkAllocateMemory(dxvk_dev, &oom_huge, NULL, &oom_mem) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(oom_mem == VK_NULL_HANDLE);
   (void)dxvk_vkFreeMemory;

   /* Verify GS multi-stream XFB pipeline builds cleanly on the DXVK feature device. */
   VkShaderModule vs = VK_NULL_HANDLE, gs = VK_NULL_HANDLE;
   assert(dxvk_vkCreateShaderModule(dxvk_dev,
                                    &(VkShaderModuleCreateInfo){
                                       .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                       .codeSize = sizeof(gs_xfb_vert_spv),
                                       .pCode = gs_xfb_vert_spv,
                                    },
                                    NULL, &vs) == VK_SUCCESS);
   assert(dxvk_vkCreateShaderModule(dxvk_dev,
                                    &(VkShaderModuleCreateInfo){
                                       .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                       .codeSize = sizeof(gs_xfb_geom_spv),
                                       .pCode = gs_xfb_geom_spv,
                                    },
                                    NULL, &gs) == VK_SUCCESS);
   VkPipelineLayout dxvk_pl = VK_NULL_HANDLE;
   assert(dxvk_vkCreatePipelineLayout(dxvk_dev,
                                      &(VkPipelineLayoutCreateInfo){
                                         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                      },
                                      NULL, &dxvk_pl) == VK_SUCCESS);
   const VkAttachmentDescription att = {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   const VkSubpassDescription sp = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &cref,
   };
   VkRenderPass dxvk_rp = VK_NULL_HANDLE;
   assert(dxvk_vkCreateRenderPass(dxvk_dev,
                                  &(VkRenderPassCreateInfo){
                                     .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                     .attachmentCount = 1,
                                     .pAttachments = &att,
                                     .subpassCount = 1,
                                     .pSubpasses = &sp,
                                  },
                                  NULL, &dxvk_rp) == VK_SUCCESS);
   const VkPipelineShaderStageCreateInfo stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_GEOMETRY_BIT, .module = gs, .pName = "main" },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
   };
   const VkViewport vp = { 0.0f, 0.0f, 32.0f, 32.0f, 0.0f, 1.0f };
   const VkRect2D sc = { { 0, 0 }, { 32, 32 } };
   const VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &vp,
      .scissorCount = 1, .pScissors = &sc,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .rasterizerDiscardEnable = VK_TRUE,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xf };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &cba,
   };
   const VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .layout = dxvk_pl,
      .renderPass = dxvk_rp,
   };
   VkPipeline gs_xfb_pipe = VK_NULL_HANDLE;
   assert(dxvk_vkCreateGraphicsPipelines(dxvk_dev, VK_NULL_HANDLE, 1, &pci, NULL,
                                         &gs_xfb_pipe) == VK_SUCCESS &&
          gs_xfb_pipe != VK_NULL_HANDLE);

   const struct pvr_volcanic_pipeline *xfb_pipe =
      pvr_volcanic_pipeline_from_handle(gs_xfb_pipe);
   assert(xfb_pipe->graphics.gs_xfb_streams_written == 3);
   assert(xfb_pipe->graphics.gs_xfb_buffers[0] == 1);
   assert(xfb_pipe->graphics.gs_xfb_buffers[1] == 2);
   assert(!xfb_pipe->graphics.has_xfb); /* No second capture in the replay VS. */
   const uint32_t cold_gs_out_dw = xfb_pipe->graphics.gs_out_dwords;
   const uint32_t cold_gs_inv = xfb_pipe->graphics.gs_invocations;
   const uint32_t cold_gs_xfb_out = xfb_pipe->graphics.gs_xfb_output_count;
   const VkPrimitiveTopology cold_topo = xfb_pipe->graphics.topology;
   const VkPrimitiveTopology cold_gs_in_topo = xfb_pipe->graphics.gs_input_topology;
   const VkPrimitiveTopology cold_gs_out_topo = xfb_pipe->graphics.gs_output_topology;
   dxvk_vkDestroyPipeline(dxvk_dev, gs_xfb_pipe, NULL);

   /* VS+GS VkPipelineCache round-trip: cold -> serialize -> fresh cache -> warm hit
    * with FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT and preserved GS/XFB metadata. */
   {
      VkPipelineCache cold_cache = VK_NULL_HANDLE;
      VkPipelineCache warm_cache = VK_NULL_HANDLE;
      const VkPipelineCacheCreateInfo empty_cache_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      };
      assert(dxvk_vkCreatePipelineCache(dxvk_dev, &empty_cache_ci, NULL,
                                        &cold_cache) == VK_SUCCESS);

      VkPipelineCreationFeedback pipe_fb = { 0 };
      VkPipelineCreationFeedback stage_fb[2] = { { 0 }, { 0 } };
      const VkPipelineCreationFeedbackCreateInfo fb_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
         .pPipelineCreationFeedback = &pipe_fb,
         .pipelineStageCreationFeedbackCount = 2,
         .pPipelineStageCreationFeedbacks = stage_fb,
      };
      VkGraphicsPipelineCreateInfo cached_pci = pci;
      cached_pci.pNext = &fb_ci;
      VkPipeline cold_pipe = VK_NULL_HANDLE;
      assert(dxvk_vkCreateGraphicsPipelines(dxvk_dev, cold_cache, 1, &cached_pci,
                                            NULL, &cold_pipe) == VK_SUCCESS);
      assert((pipe_fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) != 0);
      assert((pipe_fb.flags &
              VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) == 0);
      dxvk_vkDestroyPipeline(dxvk_dev, cold_pipe, NULL);

      size_t cache_sz = 0;
      assert(dxvk_vkGetPipelineCacheData(dxvk_dev, cold_cache, &cache_sz, NULL) == VK_SUCCESS);
      assert(cache_sz > 256);
      void *cache_blob = malloc(cache_sz);
      assert(cache_blob != NULL);
      assert(dxvk_vkGetPipelineCacheData(dxvk_dev, cold_cache, &cache_sz, cache_blob) == VK_SUCCESS);
      dxvk_vkDestroyPipelineCache(dxvk_dev, cold_cache, NULL);

      const VkPipelineCacheCreateInfo warm_cache_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
         .initialDataSize = cache_sz,
         .pInitialData = cache_blob,
      };
      assert(dxvk_vkCreatePipelineCache(dxvk_dev, &warm_cache_ci, NULL,
                                        &warm_cache) == VK_SUCCESS);

      /* Verify compact VS+GS aux header and reject corrupt/truncated/oversized blobs. */
      {
         struct test_cache_entry pvg_entries[4] = { { 0 } };
         const size_t n_pvg =
            test_cache_find_all_magic(cache_blob, cache_sz, 0x50564731U, pvg_entries, 4U);
         assert(n_pvg >= 1U);
         const struct test_cache_entry pvg_e = pvg_entries[0];
         const size_t pvg_off = pvg_e.data_off;
         size_t pvga_off = 0U;
         assert(test_cache_find_aux_magic(cache_blob, cache_sz, pvg_off + 32U, &pvga_off));
         uint32_t vs_sz = 0U, fs_sz = 0U, aux_sz = 0U;
         memcpy(&vs_sz, (const uint8_t *)cache_blob + pvg_off + 20U, 4U);
         memcpy(&fs_sz, (const uint8_t *)cache_blob + pvg_off + 24U, 4U);
         memcpy(&aux_sz, (const uint8_t *)cache_blob + pvg_off + 28U, 4U);
         const size_t gfx_hdr_sz = (pvga_off - pvg_off) - vs_sz - fs_sz;
         assert(gfx_hdr_sz < 300U); /* old fixed header was 1144 B */
         assert(aux_sz > 0U && pvg_off + gfx_hdr_sz + vs_sz + fs_sz + aux_sz <= cache_sz);
         uint32_t aux_total = 0U;
         memcpy(&aux_total, (const uint8_t *)cache_blob + pvga_off + 4U, 4U);
         assert(aux_total == aux_sz);
         uint32_t gs_xfb_cnt = 0U;
         memcpy(&gs_xfb_cnt, (const uint8_t *)cache_blob + pvga_off + 72U, 4U);
         assert(gs_xfb_cnt <= PVR_XFB_MAX_TOTAL_VARYINGS);
         printf("CACHE_SIZE vs_gs_xfb: total=%zu B entry=%u B gfx_hdr=%zu B aux=%u B (aliases=%zu)\n",
                cache_sz, pvg_e.data_size, gfx_hdr_sz, aux_sz, n_pvg);

         uint8_t *mut = malloc(cache_sz);
         assert(mut != NULL);

         /* Bad aux_size mismatch */
         memcpy(mut, cache_blob, cache_sz);
         test_cache_poison_other_pvg(mut, pvg_entries, n_pvg, 0U);
         uint32_t bad_aux = aux_sz - 1U;
         memcpy(mut + pvg_off + 28U, &bad_aux, 4U);
         test_cache_expect_gfx_miss(dxvk_dev, dxvk_vkCreatePipelineCache,
                                    dxvk_vkDestroyPipelineCache,
                                    dxvk_vkCreateGraphicsPipelines,
                                    &pci, mut, cache_sz);

         /* Oversized gs_xfb_output_count > PVR_XFB_MAX_TOTAL_VARYINGS */
         memcpy(mut, cache_blob, cache_sz);
         test_cache_poison_other_pvg(mut, pvg_entries, n_pvg, 0U);
         uint32_t bad_xfb_cnt = PVR_XFB_MAX_TOTAL_VARYINGS + 1U;
         memcpy(mut + pvga_off + 72U, &bad_xfb_cnt, 4U);
         test_cache_expect_gfx_miss(dxvk_dev, dxvk_vkCreatePipelineCache,
                                    dxvk_vkDestroyPipelineCache,
                                    dxvk_vkCreateGraphicsPipelines,
                                    &pci, mut, cache_sz);

         /* Sub-pipe blob size overflow / mismatch */
         memcpy(mut, cache_blob, cache_sz);
         test_cache_poison_other_pvg(mut, pvg_entries, n_pvg, 0U);
         uint32_t bad_sub = 0xfffffff0U;
         memcpy(mut + pvga_off + 16U + 3U * 4U, &bad_sub, 4U);
         test_cache_expect_gfx_miss(dxvk_dev, dxvk_vkCreatePipelineCache,
                                    dxvk_vkDestroyPipelineCache,
                                    dxvk_vkCreateGraphicsPipelines,
                                    &pci, mut, cache_sz);

         /* Truncated in PVGA variable payload */
         memcpy(mut, cache_blob, cache_sz);
         test_cache_poison_other_pvg(mut, pvg_entries, n_pvg, 0U);
         const uint32_t trunc_entry = (uint32_t)(pvga_off - pvg_off + 20U);
         memcpy(mut + pvg_e.data_size_off, &trunc_entry, 4U);
         test_cache_expect_gfx_miss(dxvk_dev, dxvk_vkCreatePipelineCache,
                                    dxvk_vkDestroyPipelineCache,
                                    dxvk_vkCreateGraphicsPipelines,
                                    &pci, mut, pvg_off + trunc_entry);

         free(mut);
      }
      free(cache_blob);

      pipe_fb = (VkPipelineCreationFeedback){ 0 };
      cached_pci.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
      VkPipeline warm_pipe = VK_NULL_HANDLE;
      assert(dxvk_vkCreateGraphicsPipelines(dxvk_dev, warm_cache, 1, &cached_pci,
                                            NULL, &warm_pipe) == VK_SUCCESS);
      assert(warm_pipe != VK_NULL_HANDLE);
      assert((pipe_fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) != 0);
      assert((pipe_fb.flags &
              VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) != 0);
      const struct pvr_volcanic_pipeline *wp =
         pvr_volcanic_pipeline_from_handle(warm_pipe);
      assert(wp->graphics.has_gs);
      assert(wp->graphics.gs_cs_pipeline != NULL);
      assert(wp->graphics.gs_cs_pipeline->compute.shader_bo != NULL);
      assert(wp->graphics.gs_cs_pipeline->compute.pds_primary.pvr_bo != NULL);
      assert(wp->graphics.topology == cold_topo);
      assert(wp->graphics.gs_input_topology == cold_gs_in_topo);
      assert(wp->graphics.gs_output_topology == cold_gs_out_topo);
      assert(wp->graphics.gs_invocations == cold_gs_inv);
      assert(wp->graphics.gs_out_dwords == cold_gs_out_dw);
      assert(wp->graphics.gs_xfb_streams_written == 3);
      assert(wp->graphics.gs_xfb_buffers[0] == 1);
      assert(wp->graphics.gs_xfb_buffers[1] == 2);
      assert(wp->graphics.gs_xfb_output_count == cold_gs_xfb_out);
      dxvk_vkDestroyPipeline(dxvk_dev, warm_pipe, NULL);

      /* Changing baked vertex input binding/offset must miss the GS cache entry. */
      const VkVertexInputBindingDescription alt_vb = {
         .binding = 0, .stride = 16, .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
      };
      const VkVertexInputAttributeDescription alt_va = {
         .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 4,
      };
      const VkPipelineVertexInputStateCreateInfo alt_vi = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
         .vertexBindingDescriptionCount = 1,
         .pVertexBindingDescriptions = &alt_vb,
         .vertexAttributeDescriptionCount = 1,
         .pVertexAttributeDescriptions = &alt_va,
      };
      VkGraphicsPipelineCreateInfo miss_pci = cached_pci;
      miss_pci.pVertexInputState = &alt_vi;
      VkPipeline miss_pipe = VK_NULL_HANDLE;
      assert(dxvk_vkCreateGraphicsPipelines(dxvk_dev, warm_cache, 1, &miss_pci,
                                            NULL, &miss_pipe) == VK_PIPELINE_COMPILE_REQUIRED);
      assert(miss_pipe == VK_NULL_HANDLE);
      dxvk_vkDestroyPipelineCache(dxvk_dev, warm_cache, NULL);
   }

   /* The streams have different holes and lengths. The second live
    * prefix overlaps its destination; its payload is not a sort key.
    */
   const struct pvr_volcanic_gs_counts counts[] = {
      { { 2, 4 } }, { { 4, 0 } }, { { 0, 2 } }, { { 1, 1 } },
   };
   uint32_t points[] = { 7, 5, 0, 0, 3, 9, 8, 2, 0, 0, 0, 0, 4, 0, 0, 0 };
   uint32_t lines[] = { 1, 2, 3, 4, 0, 0, 0, 0, 7, 6, 0, 0, 1, 0, 0, 0 };
   const uint32_t expected_points[] = { 7, 5, 3, 9, 8, 2, 4 };
   const uint32_t expected_lines[] = { 1, 2, 3, 4, 7, 6 };
   assert(pvr_volcanic_compact_gs_stream(points, 4, 0, counts, 4, 4, 1) == 7);
   assert(pvr_volcanic_compact_gs_stream(lines, 4, 1, counts, 4, 4, 2) == 6);
   assert(!memcmp(points, expected_points, sizeof(expected_points)));
   assert(!memcmp(lines, expected_lines, sizeof(expected_lines)));

   /* points -> points, max_vertices=1: gl_Position=vec4(1);
    * gl_ViewportIndex=1; gl_Layer=2; EmitVertex();
    */
   static const uint32_t route_spv[] = {
      0x07230203, 0x00010000, 0x0008000b, 0x00000016, 0x00000000, 0x00020011, 0x00000002,
      0x00020011, 0x00000039, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
      0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000003, 0x00000004,
      0x6e69616d, 0x00000000, 0x0000000a, 0x00000012, 0x00000014, 0x00030010, 0x00000004,
      0x00000013, 0x00040010, 0x00000004, 0x00000000, 0x00000001, 0x00030010, 0x00000004,
      0x0000001b, 0x00040010, 0x00000004, 0x0000001a, 0x00000001, 0x00030047, 0x00000008,
      0x00000002, 0x00050048, 0x00000008, 0x00000000, 0x0000000b, 0x00000000, 0x00040047,
      0x00000012, 0x0000000b, 0x0000000a, 0x00040047, 0x00000014, 0x0000000b, 0x00000009,
      0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006,
      0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x0003001e, 0x00000008,
      0x00000007, 0x00040020, 0x00000009, 0x00000003, 0x00000008, 0x0004003b, 0x00000009,
      0x0000000a, 0x00000003, 0x00040015, 0x0000000b, 0x00000020, 0x00000001, 0x0004002b,
      0x0000000b, 0x0000000c, 0x00000000, 0x0004002b, 0x00000006, 0x0000000d, 0x3f800000,
      0x0007002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0000000d, 0x0000000d,
      0x00040020, 0x0000000f, 0x00000003, 0x00000007, 0x00040020, 0x00000011, 0x00000003,
      0x0000000b, 0x0004003b, 0x00000011, 0x00000012, 0x00000003, 0x0004002b, 0x0000000b,
      0x00000013, 0x00000001, 0x0004003b, 0x00000011, 0x00000014, 0x00000003, 0x0004002b,
      0x0000000b, 0x00000015, 0x00000002, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
      0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f, 0x00000010, 0x0000000a,
      0x0000000c, 0x0003003e, 0x00000010, 0x0000000e, 0x0003003e, 0x00000012, 0x00000013,
      0x0003003e, 0x00000014, 0x00000015, 0x000100da, 0x000100fd, 0x00010038,
   };
   VkPipelineShaderStageCreateInfo route_stages[] = { stages[0], stages[1] };
   assert(dxvk_vkCreateShaderModule(dxvk_dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(route_spv), .pCode = route_spv,
   }, NULL, &route_stages[1].module) == VK_SUCCESS);
   VkGraphicsPipelineCreateInfo route_ci = pci;
   route_ci.pStages = route_stages;
   route_ci.pViewportState = &(VkPipelineViewportStateCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 2, .scissorCount = 2,
   };
   route_ci.pDynamicState = &(VkPipelineDynamicStateCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2,
      .pDynamicStates = (VkDynamicState[]){ VK_DYNAMIC_STATE_VIEWPORT,
                                            VK_DYNAMIC_STATE_SCISSOR },
   };
   VkPipeline route;
   assert(dxvk_vkCreateGraphicsPipelines(dxvk_dev, VK_NULL_HANDLE, 1, &route_ci,
                                         NULL, &route) == VK_SUCCESS);
   const struct pvr_volcanic_pipeline *p = pvr_volcanic_pipeline_from_handle(route);
   /* The GS record is Position, Layer, ViewportIndex. The replay VS must
    * leave the original index in memory and export Layer as the last word.
    */
   assert(p->graphics.gs_viewport_dw_plus_one == 6);
   assert(!p->graphics.vs_has_viewport && p->graphics.vs_has_layer);
   assert(p->graphics.gs_out_dwords == 6 && p->graphics.vs_usc_vtxouts == 5);

   assert(!p->graphics.has_static_viewport && p->graphics.static_viewport_count == 2);
   assert(!p->graphics.has_static_scissor && p->graphics.static_scissor_count == 2);

   /* The shim doesn't execute the GS. Supply its completed point records.
    * Changing just Layer must not end the run, and a later return to the
    * first viewport must not move before an intervening primitive.
    */
   const uint32_t records[] = {
      0, 0, 0, 0, 2, 1,
      0, 0, 0, 0, 0, 1,
      0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 2, 1,
   };
   uint32_t target;
   assert(pvr_volcanic_gs_viewport_run(p, records, 0, 4, &target) == 2 && target == 1);
   assert(pvr_volcanic_gs_viewport_run(p, records, 2, 4, &target) == 3 && target == 0);
   assert(pvr_volcanic_gs_viewport_run(p, records, 3, 4, &target) == 4 && target == 1);

   /* Check the post-GS vertex shader, not only the pipeline metadata. */
   const uint32_t *code = (const uint32_t *)p->graphics.vs_binary_copy;
   const unsigned count = p->graphics.vs_binary_size / sizeof(*code);
   unsigned written = 0;
   for (unsigned i = 0, len; i < count; i += len) {
      len = pco_volcanic_packet_len(code + i, count - i);
      assert(len && len <= count - i);
      if (pco_volcanic_classify_w0(code[i]) != PCO_VOLCANIC_FAM_EMI)
         continue;

      struct pco_volcanic_emi e;
      assert(pco_volcanic_decode_emi(code + i, len, &e, NULL));
      if (e.op == PCO_VOLCANIC_EMI_UVSW_WRITE ||
          e.op == PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK) {
         assert(e.src0.bank == PCO_VOLCANIC_BANK_IMM && e.src0.index < 5);
         assert(!(written & BITFIELD_BIT(e.src0.index)));
         written |= BITFIELD_BIT(e.src0.index);
      }
   }
   assert(written == 0x1f);
   dxvk_vkDestroyPipeline(dxvk_dev, route, NULL);
   dxvk_vkDestroyShaderModule(dxvk_dev, route_stages[1].module, NULL);

   /* points -> points, max_vertices=1: gl_Position=vec4(0,0,0,1);
    * gl_ClipDistance[4]; gl_CullDistance[4]; EmitVertex();
    */
   static const uint32_t clip_cull_spv[] = {
      0x07230203, 0x00010000, 0x0008000b, 0x00000028, 0x00000000, 0x00020011,
      0x00000002, 0x00020011, 0x00000020, 0x00020011, 0x00000021, 0x0006000b,
      0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
      0x00000000, 0x00000001, 0x0006000f, 0x00000003, 0x00000004, 0x6e69616d,
      0x00000000, 0x0000000d, 0x00030010, 0x00000004, 0x00000013, 0x00040010,
      0x00000004, 0x00000000, 0x00000001, 0x00030010, 0x00000004, 0x0000001b,
      0x00040010, 0x00000004, 0x0000001a, 0x00000001, 0x00030003, 0x00000002,
      0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060005,
      0x0000000b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006,
      0x0000000b, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006,
      0x0000000b, 0x00000001, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e,
      0x00070006, 0x0000000b, 0x00000002, 0x435f6c67, 0x446c6c75, 0x61747369,
      0x0065636e, 0x00030005, 0x0000000d, 0x00000000, 0x00030047, 0x0000000b,
      0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000,
      0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000003, 0x00050048,
      0x0000000b, 0x00000002, 0x0000000b, 0x00000004, 0x00020013, 0x00000002,
      0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
      0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015, 0x00000008,
      0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000004,
      0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0005001e, 0x0000000b,
      0x00000007, 0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003,
      0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015,
      0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f,
      0x00000000, 0x0004002b, 0x00000006, 0x00000010, 0x00000000, 0x0004002b,
      0x00000006, 0x00000011, 0x3f800000, 0x0007002c, 0x00000007, 0x00000012,
      0x00000010, 0x00000010, 0x00000010, 0x00000011, 0x00040020, 0x00000013,
      0x00000003, 0x00000007, 0x0004002b, 0x0000000e, 0x00000015, 0x00000001,
      0x00040020, 0x00000016, 0x00000003, 0x00000006, 0x0004002b, 0x00000006,
      0x00000018, 0x40000000, 0x0004002b, 0x0000000e, 0x0000001a, 0x00000002,
      0x0004002b, 0x00000006, 0x0000001b, 0x40400000, 0x0004002b, 0x0000000e,
      0x0000001d, 0x00000003, 0x0004002b, 0x00000006, 0x0000001e, 0x40800000,
      0x0004002b, 0x00000006, 0x00000020, 0x40a00000, 0x0004002b, 0x00000006,
      0x00000022, 0x40c00000, 0x0004002b, 0x00000006, 0x00000024, 0x40e00000,
      0x0004002b, 0x00000006, 0x00000026, 0x41000000, 0x00050036, 0x00000002,
      0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041,
      0x00000013, 0x00000014, 0x0000000d, 0x0000000f, 0x0003003e, 0x00000014,
      0x00000012, 0x00060041, 0x00000016, 0x00000017, 0x0000000d, 0x00000015,
      0x0000000f, 0x0003003e, 0x00000017, 0x00000011, 0x00060041, 0x00000016,
      0x00000019, 0x0000000d, 0x00000015, 0x00000015, 0x0003003e, 0x00000019,
      0x00000018, 0x00060041, 0x00000016, 0x0000001c, 0x0000000d, 0x00000015,
      0x0000001a, 0x0003003e, 0x0000001c, 0x0000001b, 0x00060041, 0x00000016,
      0x0000001f, 0x0000000d, 0x00000015, 0x0000001d, 0x0003003e, 0x0000001f,
      0x0000001e, 0x00060041, 0x00000016, 0x00000021, 0x0000000d, 0x0000001a,
      0x0000000f, 0x0003003e, 0x00000021, 0x00000020, 0x00060041, 0x00000016,
      0x00000023, 0x0000000d, 0x0000001a, 0x00000015, 0x0003003e, 0x00000023,
      0x00000022, 0x00060041, 0x00000016, 0x00000025, 0x0000000d, 0x0000001a,
      0x0000001a, 0x0003003e, 0x00000025, 0x00000024, 0x00060041, 0x00000016,
      0x00000027, 0x0000000d, 0x0000001a, 0x0000001d, 0x0003003e, 0x00000027,
      0x00000026, 0x000100da, 0x000100fd, 0x00010038,
   };
   VkPipelineShaderStageCreateInfo cc_stages[] = { stages[0], stages[1] };
   assert(dxvk_vkCreateShaderModule(dxvk_dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(clip_cull_spv), .pCode = clip_cull_spv,
   }, NULL, &cc_stages[1].module) == VK_SUCCESS);
   VkGraphicsPipelineCreateInfo cc_ci = pci;
   cc_ci.pStages = cc_stages;
   VkPipeline cc_pipe = VK_NULL_HANDLE;
   assert(dxvk_vkCreateGraphicsPipelines(dxvk_dev, VK_NULL_HANDLE, 1, &cc_ci,
                                         NULL, &cc_pipe) == VK_SUCCESS);
   const struct pvr_volcanic_pipeline *ccp = pvr_volcanic_pipeline_from_handle(cc_pipe);
   /* Position (4) + ClipDistance[4] (4) + CullDistance[4] (4) = 12 dwords. */
   assert(ccp->graphics.gs_out_dwords == 12);
   assert(ccp->graphics.vs_usc_vtxouts == 12);
   assert(ccp->graphics.vs_clip_cull_planes == 0xf0ff);
   code = (const uint32_t *)ccp->graphics.vs_binary_copy;
   const unsigned cc_count = ccp->graphics.vs_binary_size / sizeof(*code);
   unsigned cc_written = 0;
   for (unsigned i = 0, len; i < cc_count; i += len) {
      len = pco_volcanic_packet_len(code + i, cc_count - i);
      assert(len && len <= cc_count - i);
      if (pco_volcanic_classify_w0(code[i]) != PCO_VOLCANIC_FAM_EMI)
         continue;
      struct pco_volcanic_emi e;
      assert(pco_volcanic_decode_emi(code + i, len, &e, NULL));
      if (e.op == PCO_VOLCANIC_EMI_UVSW_WRITE ||
          e.op == PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK) {
         assert(e.src0.bank == PCO_VOLCANIC_BANK_IMM && e.src0.index < 12);
         assert(!(cc_written & BITFIELD_BIT(e.src0.index)));
         cc_written |= BITFIELD_BIT(e.src0.index);
      }
   }
   assert(cc_written == 0xfff);
   dxvk_vkDestroyPipeline(dxvk_dev, cc_pipe, NULL);
   dxvk_vkDestroyShaderModule(dxvk_dev, cc_stages[1].module, NULL);
   dxvk_vkDestroyRenderPass(dxvk_dev, dxvk_rp, NULL);
   dxvk_vkDestroyPipelineLayout(dxvk_dev, dxvk_pl, NULL);
   dxvk_vkDestroyShaderModule(dxvk_dev, gs, NULL);
   dxvk_vkDestroyShaderModule(dxvk_dev, vs, NULL);
   dxvk_vkDestroyDevice(dxvk_dev, NULL);
}

static const void *descriptor_pool_bytes(const struct pvr_descriptor_set *set)
{
   const struct pvr_descriptor_pool *pool = set->pool;
   const uint64_t off = set->dev_addr.addr - pool->pvr_bo->dev_addr.addr;

   return (const uint8_t *)pool->mapping + off;
}

/* A small set may be uploaded to shared registers in one pipeline and
 * dynamically indexed from device memory in another. Exercise both views,
 * including copies between a small set and a memory-only layout.
 */
static void check_descriptor_backing(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                     VkDevice device, VkBuffer buffer)
{
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkUpdateDescriptorSets);
   LOAD_DEV(vkDestroyDescriptorPool);
   LOAD_DEV(vkDestroyDescriptorSetLayout);

   const VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   const VkDescriptorPoolSize sizes[] = {
      { type, 66 }, { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1 },
   };
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2, .poolSizeCount = ARRAY_SIZE(sizes), .pPoolSizes = sizes,
   };
   VkDescriptorPool pool;
   assert(p_vkCreateDescriptorPool(device, &pool_info, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSetLayout layouts[2];
   for (unsigned i = 0; i < 2; i++) {
      const VkDescriptorSetLayoutBinding bindings[] = {
         { 0, type, i ? 64 : 2, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
         { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = i ? 1 : 2, .pBindings = bindings,
      };
      assert(p_vkCreateDescriptorSetLayout(device, &info, NULL, &layouts[i]) == VK_SUCCESS);
   }
   const VkDescriptorSetAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 2, .pSetLayouts = layouts,
   };
   VkDescriptorSet sets[2];
   assert(p_vkAllocateDescriptorSets(device, &alloc, sets) == VK_SUCCESS);
   const struct pvr_descriptor_set *small = pvr_descriptor_set_from_handle(sets[0]);
   const struct pvr_descriptor_set *large = pvr_descriptor_set_from_handle(sets[1]);
   assert(!small->layout->in_memory && small->mapping != descriptor_pool_bytes(small));
   assert(large->layout->in_memory && large->mapping == descriptor_pool_bytes(large));
   const VkDescriptorBufferInfo info[] = { { buffer, 0, 64 }, { buffer, 256, 128 } };
   const VkWriteDescriptorSet writes[] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[0],
        .descriptorCount = 1, .descriptorType = type, .pBufferInfo = &info[0] },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[0],
        .dstBinding = 1, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, .pBufferInfo = &info[1] },
   };
   const VkCopyDescriptorSet copies[] = {
      { .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, .srcSet = sets[0],
        .dstSet = sets[1], .dstArrayElement = 31, .descriptorCount = 1 },
      { .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, .srcSet = sets[1],
        .srcArrayElement = 31, .dstSet = sets[0], .dstArrayElement = 1, .descriptorCount = 1 },
   };
   p_vkUpdateDescriptorSets(device, ARRAY_SIZE(writes), writes, ARRAY_SIZE(copies), copies);
   const struct pvr_buffer_descriptor *desc = small->mapping;
   assert(desc[0].size == 64 && !memcmp(desc, desc + 1, sizeof(*desc)));
   assert(small->dynamic_buffers[0].size == 128);
   assert(!memcmp(desc, descriptor_pool_bytes(small), small->size));
   p_vkDestroyDescriptorPool(device, pool, NULL);
   for (unsigned i = 0; i < 2; i++)
      p_vkDestroyDescriptorSetLayout(device, layouts[i], NULL);
}

static void check_descriptor_templates(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                       VkDevice device, VkBuffer buffer)
{
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkCreateBufferView);
   LOAD_DEV(vkCreateDescriptorUpdateTemplate);
   LOAD_DEV(vkUpdateDescriptorSetWithTemplate);
   LOAD_DEV(vkDestroyDescriptorUpdateTemplate);
   LOAD_DEV(vkDestroyBufferView);
   LOAD_DEV(vkDestroyDescriptorPool);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {2, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 12, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
   };
   VkDescriptorSetLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 3, .pBindings = bindings,
   };
   VkDescriptorSetLayout layout;
   assert(p_vkCreateDescriptorSetLayout(device, &layout_info, NULL, &layout) == VK_SUCCESS);
   VkDescriptorPoolSize sizes[3];
   for (unsigned i = 0; i < 3; i++)
      sizes[i] = (VkDescriptorPoolSize){ bindings[i].descriptorType, bindings[i].descriptorCount };
   VkDescriptorPoolInlineUniformBlockCreateInfo inline_pool = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO,
      .maxInlineUniformBlockBindings = 1,
   };
   VkDescriptorPoolCreateInfo pool_info = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .pNext = &inline_pool, .poolSizeCount = 3, .pPoolSizes = sizes, .maxSets = 1 };
   VkDescriptorPool pool;
   assert(p_vkCreateDescriptorPool(device, &pool_info, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSetAllocateInfo allocate = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout };
   VkDescriptorSet set;
   assert(p_vkAllocateDescriptorSets(device, &allocate, &set) == VK_SUCCESS);
   struct payload { VkBufferView views[2]; uint8_t bytes[4]; } data = { .bytes = {1, 3, 5, 7} };
   VkDescriptorUpdateTemplateEntry entries[3] = { 0 };
   for (unsigned i = 0; i < 2; i++) {
      VkBufferViewCreateInfo view_info = { .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
         .buffer = buffer, .format = VK_FORMAT_R32_UINT, .offset = i * 256, .range = i ? 16500 * 4 : 256 };
      assert(p_vkCreateBufferView(device, &view_info, NULL, &data.views[i]) == VK_SUCCESS);
      entries[i] = (VkDescriptorUpdateTemplateEntry){
         .dstBinding = i, .descriptorType = bindings[i].descriptorType, .descriptorCount = 1,
         .offset = i * sizeof(VkBufferView), .stride = sizeof(VkBufferView),
      };
   }
   entries[2] = (VkDescriptorUpdateTemplateEntry){
      .dstBinding = 2, .dstArrayElement = 4, .descriptorCount = 4,
      .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
      .offset = offsetof(struct payload, bytes), .stride = 0,
   };
   VkDescriptorUpdateTemplateCreateInfo template_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 3, .pDescriptorUpdateEntries = entries,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = layout,
   };
   VkDescriptorUpdateTemplate templ;
   assert(p_vkCreateDescriptorUpdateTemplate(device, &template_info, NULL, &templ) == VK_SUCCESS);
   struct pvr_descriptor_set *driver_set = (void *)(uintptr_t)set;
   uint8_t *storage = driver_set->mapping;
   memset(storage, 0x55, driver_set->size);
   p_vkUpdateDescriptorSetWithTemplate(device, set, templ, &data);
   const uint8_t *pool_bytes = descriptor_pool_bytes(driver_set);
   const unsigned inline_off = driver_set->layout->bindings[2].offset;
   assert(!memcmp(storage, pool_bytes, inline_off));
   assert(!memcmp(pool_bytes + inline_off + 4, data.bytes, sizeof(data.bytes)));
   assert(pool_bytes[inline_off] == 0 && pool_bytes[inline_off + 8] == 0);
   for (unsigned i = 0; i < 2; i++) {
      struct pvr_buffer_view *view = (void *)(uintptr_t)data.views[i];
      struct VOLCANIC_TEXSTATE_IMAGE_WORD0 w0 = pvr_csb_unpack(&view->image_state.words[0], TEXSTATE_IMAGE_WORD0);
      struct VOLCANIC_TEXSTATE_STRIDE_IMAGE_WORD1 w1 = pvr_csb_unpack(&view->image_state.words[1], TEXSTATE_STRIDE_IMAGE_WORD1);
      assert(w0.textype == VOLCANIC_TEXSTATE_TEXTYPE_STRIDE && w0.width == (i ? 8191 : 63));
      assert(w0.height == (i ? 2 : 0) && w1.stride == 8191);
      assert(view->image_state.meta[PCO_IMAGE_META_BUFFER_ELEMS] == (i ? 16500 : 64));

      /* Shared bindings reserve the first dword for sampling. An atomic
       * reads WORD1 from dwords 3:4, including the buffer view offset.
       */
      uint32_t shared[8];
      pvr_volcanic_pack_texel_buffer_shared(shared, &view->image_state, 17);
      assert(shared[0] == 17);
      assert(!memcmp(shared + 1, view->image_state.words, sizeof(view->image_state.words)));
      assert(shared[5] == (i ? 16500 : 64));
      assert(shared[7] == view->image_state.meta[PCO_IMAGE_META_PCK_INFO]);
      assert(!memcmp(storage + driver_set->layout->bindings[i].offset,
                     &view->image_state, sizeof(view->image_state)));
   }
   /* A spec-valid zero-element view over a 3-byte buffer (VK_WHOLE_SIZE) must
    * pack a non-zero 1x1 STRIDE descriptor so upload_texel_buffer still stages
    * it, while retaining zero elements in metadata.
    */
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkFreeMemory);
   VkBufferCreateInfo tiny_ci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 3,
      .usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
   };
   VkBuffer tiny_buf = VK_NULL_HANDLE;
   assert(p_vkCreateBuffer(device, &tiny_ci, NULL, &tiny_buf) == VK_SUCCESS);
   VkMemoryRequirements tiny_req;
   p_vkGetBufferMemoryRequirements(device, tiny_buf, &tiny_req);
   VkMemoryAllocateInfo tiny_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = tiny_req.size,
      .memoryTypeIndex = (uint32_t)__builtin_ctz(tiny_req.memoryTypeBits),
   };
   VkDeviceMemory tiny_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &tiny_alloc, NULL, &tiny_mem) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, tiny_buf, tiny_mem, 0) == VK_SUCCESS);
   VkBufferViewCreateInfo empty_view_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
      .buffer = tiny_buf, .format = VK_FORMAT_R32_UINT,
      .offset = 0, .range = VK_WHOLE_SIZE,
   };
   VkBufferView empty_view_handle = VK_NULL_HANDLE;
   assert(p_vkCreateBufferView(device, &empty_view_info, NULL, &empty_view_handle) == VK_SUCCESS);
   struct pvr_buffer_view *empty_view = (void *)(uintptr_t)empty_view_handle;
   assert(empty_view->image_state.words[0] != 0);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 ew0 = pvr_csb_unpack(&empty_view->image_state.words[0], TEXSTATE_IMAGE_WORD0);
   assert(ew0.textype == VOLCANIC_TEXSTATE_TEXTYPE_STRIDE && ew0.width == 0 && ew0.height == 0);
   assert(empty_view->image_state.meta[PCO_IMAGE_META_BUFFER_ELEMS] == 0);
   p_vkDestroyBufferView(device, empty_view_handle, NULL);
   p_vkDestroyBuffer(device, tiny_buf, NULL);
   p_vkFreeMemory(device, tiny_mem, NULL);

   const uint8_t expected[] = { 0x55, 0x55, 0x55, 0x55, 1, 3, 5, 7, 0x55, 0x55, 0x55, 0x55 };
   assert(!memcmp(storage + driver_set->layout->bindings[2].offset, expected, sizeof(expected)));
   p_vkDestroyDescriptorUpdateTemplate(device, templ, NULL);
   p_vkDestroyDescriptorPool(device, pool, NULL);
   for (unsigned i = 0; i < 2; i++)
      p_vkDestroyBufferView(device, data.views[i], NULL);
   p_vkDestroyDescriptorSetLayout(device, layout, NULL);
}

/* Fail the first shader binary copy after allocating the pipeline object. */
static void *VKAPI_PTR fail_binary_alloc(void *user, size_t size, size_t align,
                                         VkSystemAllocationScope scope)
{
   unsigned *calls = user;
   if (scope == VK_SYSTEM_ALLOCATION_SCOPE_OBJECT && ++*calls == 2)
      return NULL;
   void *ptr;
   return posix_memalign(&ptr, align < sizeof(void *) ? sizeof(void *) : align, size) ? NULL : ptr;
}

static void *VKAPI_PTR test_realloc(void *user, void *ptr, size_t size, size_t align,
                                    VkSystemAllocationScope scope)
{
   assert(align <= _Alignof(max_align_t));
   return ptr ? realloc(ptr, size) : fail_binary_alloc(user, size, align, scope);
}

static void VKAPI_PTR test_free(void *user, void *ptr)
{
   (void)user;
   free(ptr);
}

enum fence_mode {
   LEGACY,
   TIER1,
   TIER2A,
   TIER2B,
   TIER2B_PDS,
   TIER2B_SEQ,
   TIER3,
   TIER3_PDS,
};

static const char *const fence_modes[] = {
   [LEGACY] = "legacy",
   [TIER1] = "tier1",
   [TIER2A] = "tier2a",
   [TIER2B] = "tier2b",
   [TIER2B_PDS] = "tier2b_pds",
   [TIER2B_SEQ] = "tier2b_seq",
   [TIER3] = "tier3",
   [TIER3_PDS] = "tier3_pds",
};

enum sd_type { SD_NONE, SD_PDS, SD_USC };
enum kernel { DISPATCH, SHARED_LOAD, USC_DRAIN, PDS_FENCE, TERMINATE };

struct packet_cursor {
   uint32_t words[80];
   unsigned count;
   unsigned next;
};

static void check_kernel(struct packet_cursor *packets, enum kernel kernel,
                         bool seq, enum sd_type sd)
{
   assert(packets->next + 8 <= packets->count);
   const uint32_t *words = &packets->words[packets->next];
   packets->next += 8;

   assert((words[0] >> 30) == (kernel >= PDS_FENCE ? 3u : 0u));
   assert(!!(words[0] & (1u << 28)) == (kernel == TERMINATE));
   assert(!!(words[0] & (1u << 27)) == seq);
   assert((words[0] & 1u) == (kernel == DISPATCH)); /* ANY or ALL */
   assert(((words[1] >> 2) & 3u) == sd);
   assert(!!(words[1] & 2u) == (kernel == SHARED_LOAD || kernel == USC_DRAIN ||
                                kernel == TERMINATE));
   /* Distinguish a USC-waiting shared load from the MCU-flush USC drain. */
   if (kernel == USC_DRAIN)
      assert((words[6] & 0x7ffu) == 1u);
   else if (kernel == SHARED_LOAD)
      assert((words[6] & 0x7ffu) != 0u);
}

static void check_full_fence(struct packet_cursor *packets)
{
   check_kernel(packets, USC_DRAIN, false, SD_USC);
   check_kernel(packets, PDS_FENCE, true, SD_PDS);
}

static void check_compute_packets(FILE *log, enum fence_mode mode, bool keep_fence)
{
   const bool fused = mode >= TIER2A;
   const bool dispatch_pds = mode == TIER2B_PDS || mode == TIER2B_SEQ ||
                             mode == TIER3_PDS;
   const enum sd_type dispatch_sd = !fused ? SD_NONE : dispatch_pds ? SD_PDS : SD_USC;
   /* Command order is the trailing barrier, the unbarriered and barriered
    * shared-load pairs, then the barriered pair without a second shared load.
    */
   char buf[1024];
   unsigned stream = 0;
   unsigned dispatches = 0;
   unsigned counts[4];
   while (fgets(buf, sizeof(buf), log)) {
      const char *count = strstr(buf, " dispatches=");
      if (count)
         dispatches = strtoul(count + strlen(" dispatches="), NULL, 10);

      const char *payload = strstr(buf, "   cdm_cs(");
      if (!payload)
         continue;
      assert(stream < 4 && dispatches == (stream == 0 ? 1u : 2u));

      struct packet_cursor packets = { 0 };
      const char *cursor = strchr(payload, ':');
      assert(cursor);
      cursor++;
      for (;;) {
         char *end;
         const unsigned long word = strtoul(cursor, &end, 16);
         if (end == cursor)
            break;
         assert(packets.count < sizeof(packets.words) / sizeof(packets.words[0]));
         packets.words[packets.count++] = word;
         cursor = end;
      }

      check_kernel(&packets, SHARED_LOAD, mode == TIER2B_SEQ, SD_NONE);
      check_kernel(&packets, DISPATCH, fused, dispatch_sd);
      if (stream == 0) {
         if (mode == LEGACY)
            check_full_fence(&packets);
         else if (mode == TIER1)
            check_kernel(&packets, PDS_FENCE, true, SD_USC);
      } else if (stream == 3) {
         if (mode == TIER1)
            check_kernel(&packets, PDS_FENCE, true, SD_USC);
         else
            check_full_fence(&packets);
         check_kernel(&packets, DISPATCH, false, SD_NONE);
      } else {
         bool load_seq = mode == TIER2B_SEQ;
         enum sd_type load_sd = SD_NONE;
         switch (mode) {
         case LEGACY:
            if (stream == 1) {
               /* Unbarriered consecutive dispatches use SD_TYPE_USC on CSF5. */
               load_sd = SD_USC;
            } else {
               check_kernel(&packets, USC_DRAIN, false, SD_USC);
               if (keep_fence)
                  check_kernel(&packets, PDS_FENCE, true, SD_PDS);
               load_seq = !keep_fence;
            }
            break;
         case TIER1:
            check_kernel(&packets, PDS_FENCE, true, SD_USC);
            break;
         case TIER2A:
            check_kernel(&packets, USC_DRAIN, false, SD_USC);
            load_seq = true;
            load_sd = SD_PDS;
            break;
         case TIER2B:
         case TIER2B_PDS:
         case TIER2B_SEQ:
            load_sd = SD_USC;
            break;
         case TIER3:
         case TIER3_PDS:
            load_sd = stream == 2 ? SD_USC : SD_NONE;
            break;
         }
         check_kernel(&packets, SHARED_LOAD, load_seq, load_sd);
         check_kernel(&packets, DISPATCH, fused, dispatch_sd);
      }

      if (stream != 0 || mode != LEGACY || keep_fence)
         check_full_fence(&packets);
      check_kernel(&packets, TERMINATE, true, SD_PDS);
      assert(packets.next == packets.count);
      counts[stream++] = packets.count / 8;
   }
   assert(stream == 4);
   printf("CDM %s keep=%u kernels: tail=%u unbarriered=%u barriered=%u no_shared_load=%u\n",
          fence_modes[mode], keep_fence, counts[0], counts[1], counts[2], counts[3]);
}

static uint32_t
find_host_visible_mem_type(VkDevice device, uint32_t type_bits)
{
   const struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   const VkPhysicalDeviceMemoryProperties *mem = &pvr_dev->pdevice->memory;
   const VkMemoryPropertyFlags req =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t i = 0U; i < mem->memoryTypeCount; i++) {
      if ((type_bits & (1U << i)) &&
          (mem->memoryTypes[i].propertyFlags & req) == req)
         return i;
   }
   assert(false && "no host visible memory type");
   return 0U;
}

struct transfer_test_image {
   VkImage image;
   VkDeviceMemory memory;
   VkDeviceSize bind_offset, size;
   uint8_t *mapped;
};

static struct transfer_test_image
make_test_image(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                    VkDevice device,
                    VkFormat format,
                    VkExtent3D extent,
                    uint32_t mips,
                    uint32_t layers,
                    VkImageUsageFlags usage)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkMapMemory);

   struct transfer_test_image img;
   VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = extent.depth > 1 && (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
                  ? VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT : 0,
      .imageType = extent.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = extent,
      .mipLevels = mips,
      .arrayLayers = layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
   };
   assert(p_vkCreateImage(device, &info, NULL, &img.image) == VK_SUCCESS);
   VkMemoryRequirements req;
   p_vkGetImageMemoryRequirements(device, img.image, &req);
   img.bind_offset = req.alignment;
   img.size = img.bind_offset + req.size + 4096;
   VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = img.size,
      .memoryTypeIndex = find_host_visible_mem_type(device, req.memoryTypeBits),
   };
   assert(p_vkAllocateMemory(device, &alloc, NULL, &img.memory) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, img.image, img.memory, img.bind_offset) ==
          VK_SUCCESS);
   void *mapped;
   assert(p_vkMapMemory(device, img.memory, 0, img.size, 0, &mapped) ==
          VK_SUCCESS);
   img.mapped = mapped;
   memset(img.mapped, 0xa5, img.size);
   return img;
}

static void check_combined_cache(
   const struct pvr_combined_image_sampler_descriptor *desc)
{
   struct pvr_volcanic_combined_cache cache = { 0 };
   struct pvr_volcanic_combined_cache_entry *entry, *slot;
   assert(!pvr_volcanic_combined_cache_lookup(&cache, 1, desc, &entry));
   *entry = (struct pvr_volcanic_combined_cache_entry){
      .desc = *desc, .valid_gen = 1, .image_idx = 32, .gather_idx = 8,
   };

   /* An identical descriptor at a different address can reuse both indices,
    * but a new recording must not reference the old texture heap uploads.
    */
   struct pvr_combined_image_sampler_descriptor copy = *desc;
   assert(pvr_volcanic_combined_cache_lookup(&cache, 1, &copy, &slot));
   assert(slot->image_idx == 32 && slot->gather_idx == 8);
   assert(!pvr_volcanic_combined_cache_lookup(&cache, 2, &copy, &slot));

   /* Same placement and normal sampler, different gather state. */
   copy.sampler.gather_words[1] ^= 1;
   assert(!pvr_volcanic_combined_cache_lookup(&cache, 1, &copy, &slot));
   assert(slot == entry);
   copy = *desc;
   copy.sampler.meta[PCO_SAMPLER_META_COMPARE_OP] ^= 1;
   assert(!pvr_volcanic_combined_cache_lookup(&cache, 1, &copy, &slot));
   copy = *desc;
   copy.image.words[0] ^= 1;
   assert(!pvr_volcanic_combined_cache_lookup(&cache, 1, &copy, &slot));
}

static void check_sampler_borders(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                  VkDevice device,
                                  const VkImageView views[4],
                                  bool integer,
                                  bool custom)
{
   LOAD_DEV(vkCreateSampler);
   LOAD_DEV(vkDestroySampler);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkDestroyDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkUpdateDescriptorSets);

   VkSamplerCustomBorderColorCreateInfoEXT color = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .customBorderColor.float32 = { 0.125f, 0.25f, 0.5f, 0.75f },
      .format = VK_FORMAT_UNDEFINED,
   };
   if (integer)
      color.customBorderColor = (VkClearColorValue){ .uint32 = { 19, 5, 9, 17 } };
   const VkBorderColor black = integer ? VK_BORDER_COLOR_INT_OPAQUE_BLACK
                                       : VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
   const VkBorderColor transparent = integer ? VK_BORDER_COLOR_INT_TRANSPARENT_BLACK
                                             : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
   const VkBorderColor custom_color = integer ? VK_BORDER_COLOR_INT_CUSTOM_EXT
                                              : VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
   const VkSamplerCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = custom ? &color : NULL,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .borderColor = custom ? custom_color : black,
   };
   VkSampler sampler;
   assert(p_vkCreateSampler(device, &ci, NULL, &sampler) == VK_SUCCESS);
   const VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
   const VkDescriptorSetLayoutBinding bindings[] = {
      { 0, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 1, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, &sampler },
      { 2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &sampler },
      { 3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
   };
   const VkDescriptorSetLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings), .pBindings = bindings,
   };
   VkDescriptorSetLayout layout;
   assert(p_vkCreateDescriptorSetLayout(device, &layout_info, NULL, &layout) == VK_SUCCESS);
   const VkDescriptorPoolSize sizes[] = {
      { type, 2 }, { VK_DESCRIPTOR_TYPE_SAMPLER, 1 },
      { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1 },
   };
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = ARRAY_SIZE(sizes), .pPoolSizes = sizes,
   };
   VkDescriptorPool pool;
   assert(p_vkCreateDescriptorPool(device, &pool_info, NULL, &pool) == VK_SUCCESS);
   const VkDescriptorSetAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
   };
   VkDescriptorSet set;
   assert(p_vkAllocateDescriptorSets(device, &alloc, &set) == VK_SUCCESS);
   const struct pvr_descriptor_set *drv = pvr_descriptor_set_from_handle(set);
   assert(!memcmp(drv->mapping, descriptor_pool_bytes(drv), drv->size));

   /* Change the view without changing the sampler. The immutable destination
    * must reselect its own border on copy, including the switch back to RGBA.
    */
   const unsigned banks[] = { 1, 2, integer ? 1 : 3, 0 };
   const unsigned base = pvr_sampler_from_handle(sampler)->border_color_table_index;
   for (unsigned i = 0; i < ARRAY_SIZE(banks); i++) {
      const VkDescriptorImageInfo image = {
         sampler, views[i], VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkWriteDescriptorSet write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
         .descriptorType = type, .descriptorCount = 1, .pImageInfo = &image,
      };
      const VkCopyDescriptorSet copy = {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = set, .dstSet = set, .dstBinding = 1, .descriptorCount = 1,
      };
      VkWriteDescriptorSet writes[] = { write, write };
      writes[1].dstBinding = 3;
      writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      p_vkUpdateDescriptorSets(device, ARRAY_SIZE(writes), writes, 1, &copy);
      assert(!memcmp(drv->mapping, descriptor_pool_bytes(drv), drv->size));
      const unsigned expected = custom
         ? base + banks[i] * VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES
         : (banks[i] == 1 || banks[i] == 2 ? transparent : black);
      /* The same immutable sampler must expose every encoding at once.
       * Only the shader copy of the sampled image carries the selector.
       */
      const uint8_t *heap = drv->tex_state_mapping;
      const struct pvr_volcanic_sampler_states *states =
         (const void *)(heap + drv->layout->bindings[2].tex_state_offset);
      assert(drv->layout->bindings[2].tex_state_stride == sizeof(*states));
      const struct pvr_descriptor_set_layout_binding *img = &drv->layout->bindings[3];
      const struct pvr_image_descriptor *view =
         (const void *)((const uint8_t *)drv->mapping + img->offset);
      const unsigned bank = view->meta[PCO_VOLCANIC_IMAGE_META_BORDER_BANK];
      assert(bank == banks[i]);
      const struct VOLCANIC_TEXSTATE_SAMPLER_WORD1 separate =
         pvr_csb_unpack(&states->normal[bank][1], TEXSTATE_SAMPLER_WORD1);
      assert(separate.bordercolor_index == expected);
      assert(states->gather[bank][1] == states->normal[bank][1]);
      for (unsigned b = 0; b < 2; b++) {
         const struct pvr_descriptor_set_layout_binding *binding =
            &drv->layout->bindings[b];
         const struct pvr_combined_image_sampler_descriptor *desc =
            (const void *)((const uint8_t *)drv->mapping + binding->offset);
         const struct VOLCANIC_TEXSTATE_SAMPLER_WORD1 word =
            pvr_csb_unpack(&desc->sampler.words[1], TEXSTATE_SAMPLER_WORD1);
         assert(word.bordercolor_index == expected);
         assert(desc->sampler.gather_words[1] == desc->sampler.words[1]);
         check_combined_cache(desc);
         assert(!memcmp(heap + img->tex_state_offset, &desc->image, sizeof(*view)));
         assert(drv->tex_state_mapping && binding->tex_state_offset != ~0U);
         const uint8_t *tex = (const uint8_t *)drv->tex_state_mapping +
                              binding->tex_state_offset;
         assert(memcmp(tex + sizeof(desc->image), desc->sampler.words,
                       sizeof(desc->sampler.words)) == 0);
      }
   }
   p_vkDestroyDescriptorPool(device, pool, NULL);
   p_vkDestroyDescriptorSetLayout(device, layout, NULL);
   p_vkDestroySampler(device, sampler, NULL);
}

/* Inspect the recorded load shader on the shim, which does not execute USC. */
static void check_load_jobs(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr, VkDevice device,
                            const VkCommandBufferAllocateInfo *allocate)
{
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBeginRendering);
   LOAD_DEV(vkCmdEndRendering);
   LOAD_DEV(vkCreateEvent);
   LOAD_DEV(vkDestroyEvent);
   LOAD_DEV(vkCmdSetEvent2KHR);
   LOAD_DEV(vkCmdWaitEvents2KHR);
   LOAD_DEV(vkCmdClearAttachments);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkFreeMemory);
   const struct {
      VkFormat format;
      uint32_t outputs, packmode;
   } cases[] = {
      { VK_FORMAT_R32_UINT, 1, VOLCANIC_PBESTATE_PACKMODE_U32 },
      { VK_FORMAT_R32_SINT, 1, VOLCANIC_PBESTATE_PACKMODE_S32 },
      { VK_FORMAT_R32_SFLOAT, 1, VOLCANIC_PBESTATE_PACKMODE_F32 },
      { VK_FORMAT_R8_SINT, 1, VOLCANIC_PBESTATE_PACKMODE_S8 },
      { VK_FORMAT_R8G8_SINT, 1, VOLCANIC_PBESTATE_PACKMODE_S8S8 },
      { VK_FORMAT_R16_SINT, 1, VOLCANIC_PBESTATE_PACKMODE_S16 },
      { VK_FORMAT_R16G16_UINT, 1, VOLCANIC_PBESTATE_PACKMODE_U16U16 },
      { VK_FORMAT_R16G16_SFLOAT, 1, VOLCANIC_PBESTATE_PACKMODE_F16F16 },
      { VK_FORMAT_R8G8B8A8_UINT, 1, VOLCANIC_PBESTATE_PACKMODE_U8U8U8U8 },
      { VK_FORMAT_R32G32B32_UINT, 3, VOLCANIC_PBESTATE_PACKMODE_U32U32U32 },
      { VK_FORMAT_R32G32B32_SINT, 3, VOLCANIC_PBESTATE_PACKMODE_S32S32S32 },
      { VK_FORMAT_R32G32B32_SFLOAT, 3, VOLCANIC_PBESTATE_PACKMODE_F32F32F32 },
      { VK_FORMAT_R32G32B32A32_UINT, 4, VOLCANIC_PBESTATE_PACKMODE_U32U32U32U32 },
      { VK_FORMAT_R32G32B32A32_SINT, 4, VOLCANIC_PBESTATE_PACKMODE_S32S32S32S32 },
      { VK_FORMAT_R32G32B32A32_SFLOAT, 4, VOLCANIC_PBESTATE_PACKMODE_F32F32F32F32 },
   };
   /* Repeat the split clear/load with sparse views 0 and 2 of layers 1..3. */
   for (unsigned n = 0; n <= ARRAY_SIZE(cases); ++n) {
      const bool multiview = n == ARRAY_SIZE(cases);
      const unsigned i = multiview ? 0 : n;
      const bool split = cases[i].format == VK_FORMAT_R32_UINT;
      struct transfer_test_image img = make_test_image(p_vkGetDeviceProcAddr, device, cases[i].format,
                                                       (VkExtent3D){32, 32, 1}, 1, multiview ? 4 : 1,
                                                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      VkImageViewCreateInfo iv = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img.image, .format = cases[i].format,
         .viewType = multiview ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, multiview ? 1 : 0, multiview ? 3 : 1 } };
      VkImageView view;
      assert(p_vkCreateImageView(device, &iv, NULL, &view) == VK_SUCCESS);
      VkAttachmentDescription att = { .format = cases[i].format, .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = split ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL };
      VkAttachmentReference color = { 0, VK_IMAGE_LAYOUT_GENERAL };
      VkSubpassDescription subpass = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 1, .pColorAttachments = &color };
      const uint32_t mask = 0x5;
      const VkRenderPassMultiviewCreateInfo mv = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO,
         .subpassCount = 1, .pViewMasks = &mask };
      VkRenderPassCreateInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .pNext = multiview ? &mv : NULL,
         .attachmentCount = 1, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &subpass };
      VkRenderPass pass;
      assert(p_vkCreateRenderPass(device, &rp, NULL, &pass) == VK_SUCCESS);
      VkFramebufferCreateInfo fb_info = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = pass, .attachmentCount = 1, .pAttachments = &view, .width = 32, .height = 32, .layers = 1 };
      VkFramebuffer fb;
      assert(p_vkCreateFramebuffer(device, &fb_info, NULL, &fb) == VK_SUCCESS);
      VkCommandBuffer cmd;
      assert(p_vkAllocateCommandBuffers(device, allocate, &cmd) == VK_SUCCESS);
      VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
      assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
      VkClearValue value = { .color.uint32 = { 0xdeadbeef } };
      VkRenderPassBeginInfo render = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = pass, .framebuffer = fb, .renderArea.extent = {32, 32},
         .clearValueCount = 1, .pClearValues = &value };
      VkDependencyInfo wait = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
      VkEvent event = VK_NULL_HANDLE;
      if (split) {
         VkEventCreateInfo info = { .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO };
         assert(p_vkCreateEvent(device, &info, NULL, &event) == VK_SUCCESS);
         p_vkCmdSetEvent2KHR(cmd, event, &wait);
      }
      p_vkCmdBeginRenderPass(cmd, &render, VK_SUBPASS_CONTENTS_INLINE);
      if (multiview) {
         const struct pvr_volcanic_sub_cmd *first =
            pvr_volcanic_cmd_buffer_from_handle(cmd)->current_sub_cmd;
         assert(first && first->view_index == 0 && first->color_clear_mask == 1);
         const struct pvr_volcanic_sub_cmd *last = first->next_view;
         assert(last && last->view_index == 2 && last->color_clear_mask == 1);
         assert(!last->next_view && !last->color_load_mask);
      }
      if (split) {
         p_vkCmdWaitEvents2KHR(cmd, 1, &event, &wait);
         VkClearAttachment clear = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                     .clearValue.color.uint32 = { 0x12345678 } };
         VkClearRect rect = { .rect.extent = {8, 8}, .layerCount = 1 };
         p_vkCmdClearAttachments(cmd, 1, &clear, 1, &rect);
      }
      struct pvr_volcanic_cmd_buffer *driver_cmd = pvr_volcanic_cmd_buffer_from_handle(cmd);
      const struct pvr_volcanic_sub_cmd *job = driver_cmd->current_sub_cmd;
      assert(job && job->type == PVR_SUB_CMD_TYPE_GRAPHICS && job->color_load_mask == 1);
      if (multiview) {
         const struct pvr_image *image = pvr_image_from_handle(img.image);
         const uint64_t pitch = image->planes[0].layer_size;
         assert(job->view_index == 0 && job->draw_count == 1);
         assert(job->pbe_state_words[0][0] == (uint32_t)(image->dev_addr.addr + pitch));
         job = job->next_view;
         assert(job && job->view_index == 2 && !job->next_view);
         assert(job->draw_count == 1 && job->color_load_mask == 1 && job->color_store_mask == 1);
         assert(job->pbe_state_words[0][0] == (uint32_t)(image->dev_addr.addr + 3 * pitch));
      }
      unsigned outputs = cases[i].outputs;
      struct VOLCANIC_CR_USC_PIXEL_OUTPUT_CTRL pout_ctrl =
         pvr_csb_unpack(&job->usc_pixel_output_ctrl, CR_USC_PIXEL_OUTPUT_CTRL);
      assert(pout_ctrl.width == (outputs > 2) &&
             pout_ctrl.partition_mask ==
                ((1U << driver_cmd->device->pdevice->dev_info.features.max_partitions) - 1U));
      struct VOLCANIC_PBESTATE_STATE_WORD1 w1 = pvr_csb_unpack(&job->pbe_state_words[0][1], PBESTATE_STATE_WORD1);
      struct VOLCANIC_PBESTATE_STATE_WORD2 w2 = pvr_csb_unpack(&job->pbe_state_words[0][2], PBESTATE_STATE_WORD2);
      assert(w1.packmode == cases[i].packmode && !w1.norm && !w1.gamma);
      const uint32_t expected_src_fmt =
         cases[i].format == VK_FORMAT_R16G16_SFLOAT
            ? VOLCANIC_PBESTATE_SOURCE_FORMAT_F16_PER_CHANNEL
            : VOLCANIC_PBESTATE_SOURCE_FORMAT_8_OR_RAW_PER_CHANNEL;
      assert(w2.source_format == expected_src_fmt && !w1.source_pos && !w2.mrt_index);
      const uint32_t texformat[] = { VOLCANIC_TEXSTATE_FORMAT_U32, VOLCANIC_TEXSTATE_FORMAT_U32U32,
                                     VOLCANIC_TEXSTATE_FORMAT_U32U32U32, VOLCANIC_TEXSTATE_FORMAT_U32U32U32U32 };
      unsigned descriptors = 0;
      const uint64_t target_va = job->bgnd_tex_state_addr.addr;
      assert(target_va != 0U);
      list_for_each_entry(struct pvr_suballoc_bo, sbo, &driver_cmd->suballoc_bo_list, link) {
         if (sbo->bo->vma->heap != driver_cmd->device->heaps.texture_state_heap)
            continue;
         if (target_va < sbo->dev_addr.addr ||
             target_va + 64U > sbo->dev_addr.addr + sbo->size)
            continue;
         const uint64_t rel = target_va - sbo->dev_addr.addr;
         const uint64_t *words =
            (const uint64_t *)((const uint8_t *)sbo->bo->bo->map + sbo->offset + rel);
         struct VOLCANIC_TEXSTATE_IMAGE_WORD0 image = pvr_csb_unpack(&words[4], TEXSTATE_IMAGE_WORD0);
         /* Narrow SINT loads must keep the sign bit without SNORM conversion. */
         if (cases[i].format == VK_FORMAT_R8_SINT)
            assert(image.texformat == VOLCANIC_TEXSTATE_FORMAT_U8);
         else if (cases[i].format == VK_FORMAT_R8G8_SINT || cases[i].format == VK_FORMAT_R16_SINT)
            assert(image.texformat == VOLCANIC_TEXSTATE_FORMAT_U16);
         else
            assert(image.texformat == texformat[outputs - 1]);
         if (multiview) {
            struct VOLCANIC_TEXSTATE_IMAGE_WORD1 addr = pvr_csb_unpack(&words[5], TEXSTATE_IMAGE_WORD1);
            assert((uint32_t)addr.texaddr.addr == job->pbe_state_words[0][0]);
         }
         ++descriptors;
      }
      assert(descriptors == 1);
      struct pco_volcanic_smp smp;
      unsigned len;
      assert(pco_volcanic_decode_smp(job->bgnd_usc_words + 2, job->bgnd_usc_dwords - 2, &smp, &len));
      assert(!smp.fcnorm && smp.chan + 1u == outputs && len == 3);
      unsigned pos = 8; /* Coordinate setup, SMP, OLCHK and fence wait. */
      for (unsigned o = 0; o < outputs; ++o) {
         struct pco_volcanic_psb_wr wr;
         assert(pco_volcanic_decode_psb_wr(job->bgnd_usc_words + pos, job->bgnd_usc_dwords - pos, &wr, &len));
         assert(wr.wr_mode == 1 && wr.pout == o && wr.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
                wr.src0.index == o && wr.end_flag == (o + 1 == outputs));
         pos += len;
         if (o + 1 < outputs) {
            /* Drain Desched-Fence D0 (CTRL.NOP) between consecutive PSB.WRs. */
            assert(pos + 2 <= job->bgnd_usc_dwords);
            assert(job->bgnd_usc_words[pos] == 0x0000029cU &&
                   job->bgnd_usc_words[pos + 1] == 0x80040000U);
            pos += 2;
         }
      }
      assert(pos + 1 == job->bgnd_usc_dwords);
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, allocate->commandPool, 1, &cmd);
      if (split)
         p_vkDestroyEvent(device, event, NULL);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, pass, NULL);
      p_vkDestroyImageView(device, view, NULL);
      p_vkUnmapMemory(device, img.memory);
      p_vkDestroyImage(device, img.image, NULL);
      p_vkFreeMemory(device, img.memory, NULL);
   }

   /* Mip 1 is 16x8x4. Layered rendering and sparse multiview both start
    * at slice 1; neither should advance the PBE base by an array pitch.
    */
   {
      const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
      struct transfer_test_image img = make_test_image(
         p_vkGetDeviceProcAddr, device, fmt, (VkExtent3D){32, 16, 8}, 2, 1,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      const struct pvr_image *image = pvr_image_from_handle(img.image);
      assert(!image->fbcdc.bound);
      const VkImageViewCreateInfo iv = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img.image, .format = fmt, .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 1, 3 },
      };
      VkImageView view;
      assert(p_vkCreateImageView(device, &iv, NULL, &view) == VK_SUCCESS);
      const VkRenderingAttachmentInfo color = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      for (unsigned mv = 0; mv < 2; mv++) {
         const VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { {2, 1}, {12, 6} },
            .layerCount = mv ? 1 : 3, .viewMask = mv ? 0x5 : 0,
            .colorAttachmentCount = 1, .pColorAttachments = &color,
         };
         VkCommandBuffer cmd;
         assert(p_vkAllocateCommandBuffers(device, allocate, &cmd) == VK_SUCCESS);
         const VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
         assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
         p_vkCmdBeginRendering(cmd, &info);
         const struct pvr_volcanic_sub_cmd *job =
            pvr_volcanic_cmd_buffer_from_handle(cmd)->current_sub_cmd;
         for (unsigned i = 0; i <= mv; i++, job = job->next_view) {
            assert(job && job->view_index == 2 * i && job->layers == info.layerCount);
            assert(job->pbe_state_words[0][0] ==
                   (uint32_t)(image->dev_addr.addr + image->planes[0].mip_levels[1].offset));
            const struct VOLCANIC_PBESTATE_REG_WORD0 reg =
               pvr_csb_unpack(&job->pbe_reg_words[0][0], PBESTATE_REG_WORD0);
            assert(reg.memlayout == VOLCANIC_PBESTATE_MEMLAYOUT_TWIDDLED_3D);
            assert(reg.size_x == 4 && reg.size_y == 3 && reg.size_z == 2);
            assert(reg.zslice == 1 + 2 * i);
            unsigned samples = 0;
            for (unsigned pos = 0, len; pos < job->bgnd_usc_dwords; pos += len) {
               const uint32_t *w = job->bgnd_usc_words + pos;
               len = pco_volcanic_packet_len(w, job->bgnd_usc_dwords - pos);
               assert(len && pos + len <= job->bgnd_usc_dwords);
               if (pco_volcanic_classify_w0(*w) == PCO_VOLCANIC_FAM_SMP) {
                  struct pco_volcanic_smp smp;
                  assert(pco_volcanic_decode_smp(w, len, &smp, NULL));
                  assert(smp.dmn == 2 && !smp.array);
                  samples++;
               }
            }
            assert(samples == 1);
         }
         assert(!job);
         p_vkCmdEndRendering(cmd);
         assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
         p_vkFreeCommandBuffers(device, allocate->commandPool, 1, &cmd);
      }
      p_vkDestroyImageView(device, view, NULL);
      p_vkUnmapMemory(device, img.memory);
      p_vkDestroyImage(device, img.image, NULL);
      p_vkFreeMemory(device, img.memory, NULL);
   }

   /* Verify multi-attachment alignment (R32_UINT @ loc 0 + RGBA32UI @ loc 1
    * -> pout0 + align gap + pout2..pout5 = 6 dwords -> width=2 / 8 output regs).
    */
   {
      struct transfer_test_image img0 = make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_R32_UINT,
                                                        (VkExtent3D){32, 32, 1}, 1, 1,
                                                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      struct transfer_test_image img1 = make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_R32G32B32A32_UINT,
                                                        (VkExtent3D){32, 32, 1}, 1, 1,
                                                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      VkImageView views[2];
      const VkFormat fmts[2] = { VK_FORMAT_R32_UINT, VK_FORMAT_R32G32B32A32_UINT };
      const VkImage imgs[2] = { img0.image, img1.image };
      for (unsigned a = 0; a < 2; ++a) {
         VkImageViewCreateInfo iv = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = imgs[a], .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmts[a],
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
         assert(p_vkCreateImageView(device, &iv, NULL, &views[a]) == VK_SUCCESS);
      }
      VkAttachmentDescription atts[2] = {
         { .format = fmts[0], .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
           .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
           .finalLayout = VK_IMAGE_LAYOUT_GENERAL },
         { .format = fmts[1], .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
           .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
           .finalLayout = VK_IMAGE_LAYOUT_GENERAL },
      };
      VkAttachmentReference colors[2] = {
         { 0, VK_IMAGE_LAYOUT_GENERAL },
         { 1, VK_IMAGE_LAYOUT_GENERAL },
      };
      VkSubpassDescription subpass = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 2, .pColorAttachments = colors };
      VkRenderPassCreateInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 2, .pAttachments = atts, .subpassCount = 1, .pSubpasses = &subpass };
      VkRenderPass pass;
      assert(p_vkCreateRenderPass(device, &rp, NULL, &pass) == VK_SUCCESS);
      VkFramebufferCreateInfo fb_info = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = pass, .attachmentCount = 2, .pAttachments = views, .width = 32, .height = 32, .layers = 1 };
      VkFramebuffer fb;
      assert(p_vkCreateFramebuffer(device, &fb_info, NULL, &fb) == VK_SUCCESS);
      VkCommandBuffer cmd;
      assert(p_vkAllocateCommandBuffers(device, allocate, &cmd) == VK_SUCCESS);
      VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
      assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
      VkClearValue values[2] = { 0 };
      values[0].color.uint32[0] = 0x11223344U;
      values[1].color.uint32[0] = 0x55667788U;
      values[1].color.uint32[3] = 0x99aabbccU;
      /* Full-fb clear fits in CR_USC_CLEAR_REGISTER[0..7] without BGND shader. */
      VkRenderPassBeginInfo hw_render = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = pass, .framebuffer = fb, .renderArea.extent = {32, 32},
         .clearValueCount = 2, .pClearValues = values };
      p_vkCmdBeginRenderPass(cmd, &hw_render, VK_SUBPASS_CONTENTS_INLINE);
      struct pvr_volcanic_cmd_buffer *driver_cmd = pvr_volcanic_cmd_buffer_from_handle(cmd);
      const struct pvr_volcanic_sub_cmd *hw_job = driver_cmd->current_sub_cmd;
      assert(hw_job);
      struct VOLCANIC_CR_USC_PIXEL_OUTPUT_CTRL hw_pout_ctrl =
         pvr_csb_unpack(&hw_job->usc_pixel_output_ctrl, CR_USC_PIXEL_OUTPUT_CTRL);
      assert(hw_pout_ctrl.width == 2U &&
             hw_pout_ctrl.partition_mask ==
                ((1U << driver_cmd->device->pdevice->dev_info.features.max_partitions) - 1U));
      assert(hw_job->bgnd_usc_dwords == 0U && hw_job->pds_bgnd[0] == 0ULL);
      assert(hw_job->usc_clear_register[0] == 0x11223344U &&
             hw_job->usc_clear_register[2] == 0x55667788U &&
             hw_job->usc_clear_register[5] == 0x99aabbccU);
      p_vkCmdEndRenderPass(cmd);

      /* Partial renderArea must keep the scissored BGND USC clear shader. */
      VkRenderPassBeginInfo render = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = pass, .framebuffer = fb, .renderArea.extent = {16, 16},
         .clearValueCount = 2, .pClearValues = values };
      p_vkCmdBeginRenderPass(cmd, &render, VK_SUBPASS_CONTENTS_INLINE);
      const struct pvr_volcanic_sub_cmd *job = driver_cmd->current_sub_cmd;
      assert(job);
      struct VOLCANIC_CR_USC_PIXEL_OUTPUT_CTRL pout_ctrl =
         pvr_csb_unpack(&job->usc_pixel_output_ctrl, CR_USC_PIXEL_OUTPUT_CTRL);
      assert(pout_ctrl.width == 2U &&
             pout_ctrl.partition_mask ==
                ((1U << driver_cmd->device->pdevice->dev_info.features.max_partitions) - 1U));
      assert(job->bgnd_usc_dwords > 0U);
      assert(pco_volcanic_validate_binary(job->bgnd_usc_words,
                                          job->bgnd_usc_dwords,
                                          NULL));
      bool saw_clear_psb_wr = false;
      for (unsigned pos = 0U, len = 0U; pos < job->bgnd_usc_dwords; pos += len) {
         enum pco_volcanic_family fam =
            pco_volcanic_classify_w0(job->bgnd_usc_words[pos]);
         len = pco_volcanic_packet_len(job->bgnd_usc_words + pos,
                                       job->bgnd_usc_dwords - pos);
         assert(len > 0U && pos + len <= job->bgnd_usc_dwords);
         if (fam == PCO_VOLCANIC_FAM_PSB_WR) {
            struct pco_volcanic_psb_wr wr;
            assert(pco_volcanic_decode_psb_wr(job->bgnd_usc_words + pos,
                                              len, &wr, NULL));
            assert(wr.wr_mode == 1U);
            assert(wr.src0.bank == PCO_VOLCANIC_BANK_TEMP && wr.src0.index < 32U);
            saw_clear_psb_wr = true;
         }
      }
      assert(saw_clear_psb_wr);
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, allocate->commandPool, 1, &cmd);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, pass, NULL);
      for (unsigned a = 0; a < 2; ++a)
         p_vkDestroyImageView(device, views[a], NULL);
      p_vkUnmapMemory(device, img0.memory);
      p_vkDestroyImage(device, img0.image, NULL);
      p_vkFreeMemory(device, img0.memory, NULL);
      p_vkUnmapMemory(device, img1.memory);
      p_vkDestroyImage(device, img1.image, NULL);
      p_vkFreeMemory(device, img1.memory, NULL);
   }

   /* Linear ZLS needs eight pixels per row, but a strided texture
    * continues halving the pitch in the mip tail.
    */
   for (unsigned levels = 1; levels <= 5; levels++) {
      struct transfer_test_image depth = make_test_image(
         p_vkGetDeviceProcAddr, device, VK_FORMAT_D32_SFLOAT,
         (VkExtent3D){ 31, 17, 1 }, levels, 1,
         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
      const struct pvr_image *image = pvr_image_from_handle(depth.image);
      assert(image->memlayout == (levels > 3 ? PVR_MEMLAYOUT_TWIDDLED
                                             : PVR_MEMLAYOUT_LINEAR));
      assert(image->planes[0].mip_levels[levels - 1].pitch ==
             (32U >> (levels - 1)) * sizeof(float));
      p_vkUnmapMemory(device, depth.memory);
      p_vkDestroyImage(device, depth.image, NULL);
      p_vkFreeMemory(device, depth.memory, NULL);
   }

   /* Verify BC1/BC3 TILING_OPTIMAL images use TWIDDLED on Volcanic. */
   {
      const VkFormat bcn_fmts[2] = {
         VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
         VK_FORMAT_BC3_UNORM_BLOCK,
      };
      for (unsigned bi = 0; bi < ARRAY_SIZE(bcn_fmts); ++bi) {
         struct transfer_test_image bcn = make_test_image(
            p_vkGetDeviceProcAddr, device, bcn_fmts[bi], (VkExtent3D){ 64, 64, 1 }, 1, 1,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
         assert(pvr_image_from_handle(bcn.image)->memlayout == PVR_MEMLAYOUT_TWIDDLED);
         p_vkUnmapMemory(device, bcn.memory);
         p_vkDestroyImage(device, bcn.image, NULL);
         p_vkFreeMemory(device, bcn.memory, NULL);
      }
   }

   /* Verify 2-RT sRGB + UNORM MRT PBE words (gamma_reg without STATE_WORD1.gamma,
    * per-RT mrt_index/source_pos) and multi-RT EOT wr_mode=2 -> wr_mode=3.
    */
   {
      struct transfer_test_image rt0 = make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_B8G8R8A8_SRGB,
                                                        (VkExtent3D){32, 32, 1}, 1, 1,
                                                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      struct transfer_test_image rt1 = make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_R8G8B8A8_UNORM,
                                                        (VkExtent3D){32, 32, 1}, 1, 1,
                                                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      const VkFormat fmts[2] = { VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM };
      const VkImage imgs[2] = { rt0.image, rt1.image };
      VkImageView views[2];
      for (unsigned a = 0; a < 2; ++a) {
         VkImageViewCreateInfo iv = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = imgs[a], .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmts[a],
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
         assert(p_vkCreateImageView(device, &iv, NULL, &views[a]) == VK_SUCCESS);
      }
      VkAttachmentDescription atts[2] = {
         { .format = fmts[0], .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
           .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
           .finalLayout = VK_IMAGE_LAYOUT_GENERAL },
         { .format = fmts[1], .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
           .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
           .finalLayout = VK_IMAGE_LAYOUT_GENERAL },
      };
      VkAttachmentReference colors[2] = {
         { 0, VK_IMAGE_LAYOUT_GENERAL },
         { 1, VK_IMAGE_LAYOUT_GENERAL },
      };
      VkSubpassDescription subpass = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 2, .pColorAttachments = colors };
      VkRenderPassCreateInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 2, .pAttachments = atts, .subpassCount = 1, .pSubpasses = &subpass };
      VkRenderPass pass;
      assert(p_vkCreateRenderPass(device, &rp, NULL, &pass) == VK_SUCCESS);
      VkFramebufferCreateInfo fb_info = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = pass, .attachmentCount = 2, .pAttachments = views, .width = 32, .height = 32, .layers = 1 };
      VkFramebuffer fb;
      assert(p_vkCreateFramebuffer(device, &fb_info, NULL, &fb) == VK_SUCCESS);
      VkCommandBuffer cmd;
      assert(p_vkAllocateCommandBuffers(device, allocate, &cmd) == VK_SUCCESS);
      VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
      assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
      VkClearValue values[2] = { 0 };
      VkRenderPassBeginInfo render = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = pass, .framebuffer = fb, .renderArea.extent = {32, 32},
         .clearValueCount = 2, .pClearValues = values };
      p_vkCmdBeginRenderPass(cmd, &render, VK_SUBPASS_CONTENTS_INLINE);
      struct pvr_volcanic_cmd_buffer *driver_cmd = pvr_volcanic_cmd_buffer_from_handle(cmd);
      const struct pvr_volcanic_sub_cmd *job = driver_cmd->current_sub_cmd;
      assert(job && job->color_store_mask == 0x3U);
      const struct VOLCANIC_PBESTATE_STATE_WORD1 w1_0 =
         pvr_csb_unpack(&job->pbe_state_words[0][1], PBESTATE_STATE_WORD1);
      const struct VOLCANIC_PBESTATE_STATE_WORD2 w2_0 =
         pvr_csb_unpack(&job->pbe_state_words[0][2], PBESTATE_STATE_WORD2);
      const struct VOLCANIC_PBESTATE_REG_WORD0 r0_0 =
         pvr_csb_unpack(&job->pbe_reg_words[0][0], PBESTATE_REG_WORD0);
      const struct VOLCANIC_PBESTATE_STATE_WORD1 w1_1 =
         pvr_csb_unpack(&job->pbe_state_words[1][1], PBESTATE_STATE_WORD1);
      const struct VOLCANIC_PBESTATE_STATE_WORD2 w2_1 =
         pvr_csb_unpack(&job->pbe_state_words[1][2], PBESTATE_STATE_WORD2);
      const struct VOLCANIC_PBESTATE_REG_WORD0 r0_1 =
         pvr_csb_unpack(&job->pbe_reg_words[1][0], PBESTATE_REG_WORD0);
      assert(!w1_0.gamma && r0_0.gamma == 1U &&
             w1_0.source_pos == 0U && w2_0.mrt_index == 0U);
      assert(!w1_1.gamma && r0_1.gamma == 0U &&
             w1_1.source_pos == 2U && w2_1.mrt_index == 1U);
      assert(job->eot_usc_dwords > 0U &&
             pco_volcanic_validate_binary(job->eot_usc_words, job->eot_usc_dwords, NULL));
      unsigned eot_emits = 0U;
      unsigned eot_wops = 0U;
      bool wop_before_emit = false;
      for (unsigned pos = 0U, len = 0U; pos < job->eot_usc_dwords; pos += len) {
         len = pco_volcanic_packet_len(job->eot_usc_words + pos, job->eot_usc_dwords - pos);
         assert(len > 0U && pos + len <= job->eot_usc_dwords);
         const uint32_t w0 = job->eot_usc_words[pos];
         if (pco_volcanic_classify_w0(w0) == PCO_VOLCANIC_FAM_CTRL && w0 == 0x8000021cU) {
            eot_wops++;
            wop_before_emit = true;
         } else if (pco_volcanic_classify_w0(w0) == PCO_VOLCANIC_FAM_PSB_WR) {
            struct pco_volcanic_psb_wr wr = { 0 };
            assert(pco_volcanic_decode_psb_wr(job->eot_usc_words + pos, len, &wr, NULL));
            assert(wop_before_emit);
            assert(wr.wr_mode == (eot_emits == 0U ? 2U : 3U));
            assert(wr.emit_tile_done);
            wop_before_emit = false;
            eot_emits++;
         }
      }
      assert(eot_emits == 2U && eot_wops == 2U);
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, allocate->commandPool, 1, &cmd);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, pass, NULL);
      for (unsigned a = 0; a < 2; ++a)
         p_vkDestroyImageView(device, views[a], NULL);
      p_vkUnmapMemory(device, rt0.memory);
      p_vkDestroyImage(device, rt0.image, NULL);
      p_vkFreeMemory(device, rt0.memory, NULL);
      p_vkUnmapMemory(device, rt1.memory);
      p_vkDestroyImage(device, rt1.image, NULL);
      p_vkFreeMemory(device, rt1.memory, NULL);
   }

   {
      const VkFormat formats[] = { VK_FORMAT_R8G8_SINT, VK_FORMAT_R16G16B16_UINT,
                                   VK_FORMAT_S8_UINT, VK_FORMAT_R8G8B8A8_UINT };
      struct transfer_test_image images[ARRAY_SIZE(formats)];
      VkImageView views[ARRAY_SIZE(formats)];
      for (unsigned i = 0; i < ARRAY_SIZE(formats); i++) {
         images[i] = make_test_image(p_vkGetDeviceProcAddr, device, formats[i],
                                     (VkExtent3D){ 1, 1, 1 }, 1, 1,
                                     VK_IMAGE_USAGE_SAMPLED_BIT);
         const VkImageViewCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = images[i].image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = formats[i], .subresourceRange = {
               formats[i] == VK_FORMAT_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT
                                               : VK_IMAGE_ASPECT_COLOR_BIT,
               0, 1, 0, 1,
            },
         };
         assert(p_vkCreateImageView(device, &info, NULL, &views[i]) == VK_SUCCESS);
      }
      for (unsigned custom = 0; custom < 2; custom++)
         check_sampler_borders(p_vkGetDeviceProcAddr, device, views, true, custom);
      for (unsigned i = 0; i < ARRAY_SIZE(formats); i++) {
         p_vkDestroyImageView(device, views[i], NULL);
         p_vkUnmapMemory(device, images[i].memory);
         p_vkDestroyImage(device, images[i].image, NULL);
         p_vkFreeMemory(device, images[i].memory, NULL);
      }
   }

   /* Verify >4 dw 4-RT MRT + D32S8 (T5_scene3d_srgb pattern:
    * RGBA8 + RGBA16F + B10G11R11F + BGRA8_SRGB + D32_SFLOAT_S8_UINT) sets
    * 8DW output ctrl, partition_mask, ISP_XTP_PIPE_ENABLE 8DW, and per-RT
    * PBE source_pos without wrapping mod 4.
    */
   {
      const VkFormat fmts[4] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         VK_FORMAT_B8G8R8A8_SRGB,
      };
      const uint32_t expected_pos[4] = { 0U, 2U, 4U, 6U };
      struct transfer_test_image rts[4];
      VkImageView views[5];
      const VkImageUsageFlags input = VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
      for (unsigned a = 0; a < 4; ++a) {
         rts[a] = make_test_image(p_vkGetDeviceProcAddr, device, fmts[a],
                                  (VkExtent3D){32, 32, 1}, 1, 1,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | input |
                                  VK_IMAGE_USAGE_SAMPLED_BIT);
         VkImageViewCreateInfo iv = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = rts[a].image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmts[a],
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
         assert(p_vkCreateImageView(device, &iv, NULL, &views[a]) == VK_SUCCESS);
      }
      struct transfer_test_image ds = make_test_image(p_vkGetDeviceProcAddr, device,
                                                      VK_FORMAT_D32_SFLOAT_S8_UINT,
                                                      (VkExtent3D){32, 32, 1}, 1, 1,
                                                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | input);
      VkImageViewCreateInfo ds_iv = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = ds.image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1 } };
      assert(p_vkCreateImageView(device, &ds_iv, NULL, &views[4]) == VK_SUCCESS);

      struct transfer_test_image rg = make_test_image(
         p_vkGetDeviceProcAddr, device, VK_FORMAT_R16G16_SFLOAT,
         (VkExtent3D){32, 32, 1}, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT);
      const VkImageViewCreateInfo rg_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = rg.image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R16G16_SFLOAT,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
      VkImageView rg_view;
      assert(p_vkCreateImageView(device, &rg_info, NULL, &rg_view) == VK_SUCCESS);
      const VkImageView float_views[] = { rg_view, views[2], views[3], views[0] };
      for (unsigned custom = 0; custom < 2; custom++)
         check_sampler_borders(p_vkGetDeviceProcAddr, device, float_views, false, custom);
      p_vkDestroyImageView(device, rg_view, NULL);
      p_vkUnmapMemory(device, rg.memory);
      p_vkDestroyImage(device, rg.image, NULL);
      p_vkFreeMemory(device, rg.memory, NULL);

      VkAttachmentDescription atts[5] = { 0 };
      VkAttachmentReference colors[4];
      for (unsigned a = 0; a < 4; ++a) {
         atts[a] = (VkAttachmentDescription){
            .format = fmts[a], .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
         };
         colors[a] = (VkAttachmentReference){ a, VK_IMAGE_LAYOUT_GENERAL };
      }
      atts[4] = (VkAttachmentDescription){
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT, .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      VkAttachmentReference ds_ref = { 4, VK_IMAGE_LAYOUT_GENERAL };
      VkSubpassDescription subpass = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 4, .pColorAttachments = colors,
         .pDepthStencilAttachment = &ds_ref };
      VkRenderPassCreateInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 5, .pAttachments = atts, .subpassCount = 1, .pSubpasses = &subpass };
      VkRenderPass pass;
      assert(p_vkCreateRenderPass(device, &rp, NULL, &pass) == VK_SUCCESS);
      VkFramebufferCreateInfo fb_info = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = pass, .attachmentCount = 5, .pAttachments = views,
         .width = 32, .height = 32, .layers = 1 };
      VkFramebuffer fb;
      assert(p_vkCreateFramebuffer(device, &fb_info, NULL, &fb) == VK_SUCCESS);
      VkCommandBuffer cmd;
      assert(p_vkAllocateCommandBuffers(device, allocate, &cmd) == VK_SUCCESS);
      VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
      assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
      VkClearValue clears[5] = { 0 };
      VkRenderPassBeginInfo render = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = pass, .framebuffer = fb, .renderArea.extent = {32, 32},
         .clearValueCount = 5, .pClearValues = clears };
      p_vkCmdBeginRenderPass(cmd, &render, VK_SUBPASS_CONTENTS_INLINE);

      struct pvr_volcanic_cmd_buffer *driver_cmd = pvr_volcanic_cmd_buffer_from_handle(cmd);
      const struct pvr_volcanic_sub_cmd *job = driver_cmd->current_sub_cmd;
      assert(job && job->color_store_mask == 0xfU);
      struct VOLCANIC_CR_USC_PIXEL_OUTPUT_CTRL pout_ctrl =
         pvr_csb_unpack(&job->usc_pixel_output_ctrl, CR_USC_PIXEL_OUTPUT_CTRL);
      assert(pout_ctrl.width == 2U &&
             pout_ctrl.partition_mask ==
                ((1U << driver_cmd->device->pdevice->dev_info.features.max_partitions) - 1U));
      assert((job->isp_xtp_pipe_enable & 3U) == 2U);
      for (unsigned a = 0; a < 4; ++a) {
         const struct VOLCANIC_PBESTATE_STATE_WORD1 w1 =
            pvr_csb_unpack(&job->pbe_state_words[a][1], PBESTATE_STATE_WORD1);
         const struct VOLCANIC_PBESTATE_STATE_WORD2 w2 =
            pvr_csb_unpack(&job->pbe_state_words[a][2], PBESTATE_STATE_WORD2);
         assert(w1.source_pos == expected_pos[a] && w2.mrt_index == a);
      }

      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, allocate->commandPool, 1, &cmd);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, pass, NULL);
      /* DONT_CARE applies after the last input read, not at each split.
       * Only color 0 and depth/stencil feed the second subpass; color 2
       * feeds the third. Neither color 1 nor the final output needs a store.
       */
      LOAD_DEV(vkCmdNextSubpass);
      for (unsigned a = 0; a < 5; ++a)
         atts[a].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      atts[4].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      const VkAttachmentReference inputs[] = {
         colors[0], { VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED }, ds_ref,
      };
      const VkSubpassDescription chain[] = {
         { .colorAttachmentCount = 2, .pColorAttachments = colors,
           .pDepthStencilAttachment = &ds_ref },
         { .colorAttachmentCount = 1, .pColorAttachments = &colors[2],
           .inputAttachmentCount = ARRAY_SIZE(inputs), .pInputAttachments = inputs },
         { .colorAttachmentCount = 1, .pColorAttachments = &colors[3],
           .inputAttachmentCount = 1, .pInputAttachments = &colors[2] },
      };
      VkSubpassDependency deps[2];
      for (unsigned i = 0; i < 2; ++i) {
         deps[i] = (VkSubpassDependency){
            .srcSubpass = i, .dstSubpass = i + 1,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
            .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
         };
      }
      rp.subpassCount = ARRAY_SIZE(chain);
      rp.pSubpasses = chain;
      rp.dependencyCount = ARRAY_SIZE(deps);
      rp.pDependencies = deps;
      assert(p_vkCreateRenderPass(device, &rp, NULL, &pass) == VK_SUCCESS);
      fb_info.renderPass = pass;
      assert(p_vkCreateFramebuffer(device, &fb_info, NULL, &fb) == VK_SUCCESS);
      render.renderPass = pass;
      render.framebuffer = fb;
      assert(p_vkAllocateCommandBuffers(device, allocate, &cmd) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cmd, &render, VK_SUBPASS_CONTENTS_INLINE);
      driver_cmd = pvr_volcanic_cmd_buffer_from_handle(cmd);
      job = driver_cmd->current_sub_cmd;
      assert(job->color_store_mask == 1U && job->depth_store && job->stencil_store);
      p_vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
      assert(driver_cmd->current_sub_cmd->color_store_mask == 1U);
      p_vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
      assert(driver_cmd->current_sub_cmd->color_store_mask == 0U);
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, allocate->commandPool, 1, &cmd);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, pass, NULL);
      for (unsigned a = 0; a < 5; ++a)
         p_vkDestroyImageView(device, views[a], NULL);
      for (unsigned a = 0; a < 4; ++a) {
         p_vkUnmapMemory(device, rts[a].memory);
         p_vkDestroyImage(device, rts[a].image, NULL);
         p_vkFreeMemory(device, rts[a].memory, NULL);
      }
      p_vkUnmapMemory(device, ds.memory);
      p_vkDestroyImage(device, ds.image, NULL);
      p_vkFreeMemory(device, ds.memory, NULL);
   }

   /* Verify 8-RT LOAD_OP_LOAD + D32S8 (T3_mrt8_ds pattern: 4x RGBA8, 2x RGBA16F,
    * B10G11R11F, BGRA8_SRGB + D32_SFLOAT_S8_UINT): tile-buffer spill into
    * BGND (SMP img_off 1..8 + DMA.ST) and EOT (DMA.LD -> POUT0 + 8 EMITPIX).
    */
   {
      const VkFormat fmts[8] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         VK_FORMAT_B8G8R8A8_SRGB,
      };
      const uint32_t expected_pos[8] = { 0U, 1U, 2U, 3U, 4U, 6U, 0U, 2U };
      struct transfer_test_image rts[8];
      VkImageView views[9];
      for (unsigned a = 0; a < 8; ++a) {
         rts[a] = make_test_image(p_vkGetDeviceProcAddr, device, fmts[a],
                                  (VkExtent3D){32, 32, 1}, 1, 1,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
         VkImageViewCreateInfo iv = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = rts[a].image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmts[a],
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
         assert(p_vkCreateImageView(device, &iv, NULL, &views[a]) == VK_SUCCESS);
      }
      struct transfer_test_image ds = make_test_image(p_vkGetDeviceProcAddr, device,
                                                      VK_FORMAT_D32_SFLOAT_S8_UINT,
                                                      (VkExtent3D){32, 32, 1}, 1, 1,
                                                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
      VkImageViewCreateInfo ds_iv = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = ds.image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1 } };
      assert(p_vkCreateImageView(device, &ds_iv, NULL, &views[8]) == VK_SUCCESS);

      VkAttachmentDescription atts[9] = { 0 };
      VkAttachmentReference colors[8];
      for (unsigned a = 0; a < 8; ++a) {
         atts[a] = (VkAttachmentDescription){
            .format = fmts[a], .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
         };
         colors[a] = (VkAttachmentReference){ a, VK_IMAGE_LAYOUT_GENERAL };
      }
      atts[8] = (VkAttachmentDescription){
         .format = VK_FORMAT_D32_SFLOAT_S8_UINT, .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      VkAttachmentReference ds_ref = { 8, VK_IMAGE_LAYOUT_GENERAL };
      VkSubpassDescription subpass = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 8, .pColorAttachments = colors,
         .pDepthStencilAttachment = &ds_ref };
      VkRenderPassCreateInfo rp = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 9, .pAttachments = atts, .subpassCount = 1, .pSubpasses = &subpass };
      VkRenderPass pass;
      assert(p_vkCreateRenderPass(device, &rp, NULL, &pass) == VK_SUCCESS);
      VkFramebufferCreateInfo fb_info = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = pass, .attachmentCount = 9, .pAttachments = views,
         .width = 32, .height = 32, .layers = 1 };
      VkFramebuffer fb;
      assert(p_vkCreateFramebuffer(device, &fb_info, NULL, &fb) == VK_SUCCESS);
      VkCommandBuffer cmd;
      assert(p_vkAllocateCommandBuffers(device, allocate, &cmd) == VK_SUCCESS);
      VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
      assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
      VkRenderPassBeginInfo render = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = pass, .framebuffer = fb, .renderArea.extent = {32, 32} };
      p_vkCmdBeginRenderPass(cmd, &render, VK_SUBPASS_CONTENTS_INLINE);

      struct pvr_volcanic_cmd_buffer *driver_cmd = pvr_volcanic_cmd_buffer_from_handle(cmd);
      const struct pvr_volcanic_sub_cmd *job = driver_cmd->current_sub_cmd;
      assert(job && job->color_load_mask == 0xffU && job->color_store_mask == 0xffU);
      struct VOLCANIC_CR_USC_PIXEL_OUTPUT_CTRL pout_ctrl =
         pvr_csb_unpack(&job->usc_pixel_output_ctrl, CR_USC_PIXEL_OUTPUT_CTRL);
      assert(pout_ctrl.width == 2U &&
             pout_ctrl.partition_mask ==
                ((1U << driver_cmd->device->pdevice->dev_info.features.max_partitions) - 1U));
      assert((job->isp_xtp_pipe_enable & 3U) == 2U);

      for (unsigned a = 0; a < 8; ++a) {
         const struct VOLCANIC_PBESTATE_STATE_WORD1 w1 =
            pvr_csb_unpack(&job->pbe_state_words[a][1], PBESTATE_STATE_WORD1);
         const struct VOLCANIC_PBESTATE_STATE_WORD2 w2 =
            pvr_csb_unpack(&job->pbe_state_words[a][2], PBESTATE_STATE_WORD2);
         assert(w1.source_pos == expected_pos[a] && w2.mrt_index == a);
      }

      assert(job->bgnd_usc_dwords > 0U &&
             pco_volcanic_validate_binary(job->bgnd_usc_words, job->bgnd_usc_dwords, NULL));
      unsigned bgnd_smps = 0U, bgnd_dma_st = 0U, bgnd_psb_wr = 0U;
      uint32_t bgnd_tex_mask = 0U;
      for (unsigned pos = 0U, len = 0U; pos < job->bgnd_usc_dwords; pos += len) {
         len = pco_volcanic_packet_len(job->bgnd_usc_words + pos, job->bgnd_usc_dwords - pos);
         assert(len > 0U && pos + len <= job->bgnd_usc_dwords);
         const enum pco_volcanic_family fam = pco_volcanic_classify_w0(job->bgnd_usc_words[pos]);
         if (fam == PCO_VOLCANIC_FAM_SMP) {
            struct pco_volcanic_smp smp = { 0 };
            assert(pco_volcanic_decode_smp(job->bgnd_usc_words + pos, len, &smp, NULL));
            const unsigned tex_slot = (unsigned)smp.img_off[0] |
                                      ((unsigned)smp.img_off[1] << 1) |
                                      ((unsigned)smp.img_off[2] << 2) |
                                      ((unsigned)smp.img_off[3] << 3);
            assert(tex_slot >= 1U && tex_slot <= 8U);
            bgnd_tex_mask |= BITFIELD_BIT(tex_slot - 1U);
            bgnd_smps++;
         } else if (fam == PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma dma = { 0 };
            assert(pco_volcanic_decode_dma(job->bgnd_usc_words + pos, len, &dma, NULL));
            if (dma.op == PCO_VOLCANIC_DMA_ST)
               bgnd_dma_st++;
         } else if (fam == PCO_VOLCANIC_FAM_PSB_WR) {
            bgnd_psb_wr++;
         }
      }
      assert(bgnd_smps == 8U && bgnd_tex_mask == 0xffU &&
             bgnd_dma_st == 4U && bgnd_psb_wr == 8U);

      assert(job->eot_usc_dwords > 0U &&
             pco_volcanic_validate_binary(job->eot_usc_words, job->eot_usc_dwords, NULL));
      unsigned eot_emits = 0U, eot_dma_ld = 0U;
      for (unsigned pos = 0U, len = 0U; pos < job->eot_usc_dwords; pos += len) {
         len = pco_volcanic_packet_len(job->eot_usc_words + pos, job->eot_usc_dwords - pos);
         assert(len > 0U && pos + len <= job->eot_usc_dwords);
         const enum pco_volcanic_family fam = pco_volcanic_classify_w0(job->eot_usc_words[pos]);
         if (fam == PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma dma = { 0 };
            assert(pco_volcanic_decode_dma(job->eot_usc_words + pos, len, &dma, NULL));
            if (dma.op == PCO_VOLCANIC_DMA_LD) {
               assert(eot_emits == 6U);
               eot_dma_ld++;
            }
         } else if (fam == PCO_VOLCANIC_FAM_PSB_WR) {
            struct pco_volcanic_psb_wr wr = { 0 };
            assert(pco_volcanic_decode_psb_wr(job->eot_usc_words + pos, len, &wr, NULL));
            assert(wr.wr_mode == (eot_emits == 7U ? 3U : 2U));
            eot_emits++;
         }
      }
      assert(eot_dma_ld >= 1U && eot_emits == 8U);

      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, allocate->commandPool, 1, &cmd);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, pass, NULL);
      for (unsigned a = 0; a < 9; ++a)
         p_vkDestroyImageView(device, views[a], NULL);
      for (unsigned a = 0; a < 8; ++a) {
         p_vkUnmapMemory(device, rts[a].memory);
         p_vkDestroyImage(device, rts[a].image, NULL);
         p_vkFreeMemory(device, rts[a].memory, NULL);
      }
      p_vkUnmapMemory(device, ds.memory);
      p_vkDestroyImage(device, ds.image, NULL);
      p_vkFreeMemory(device, ds.memory, NULL);
   }
}

static struct VOLCANIC_TEXSTATE_IMAGE_WORD2
unpack_image_word2(const struct pvr_image_view *view)
{
   uint64_t word;
   memcpy(&word, view->image_state[0].meta, sizeof(word));
   return pvr_csb_unpack(&word, TEXSTATE_IMAGE_WORD2);
}

static VkResult
fail_shadow_alloc(struct pvr_winsys *ws,
                  uint64_t size,
                  uint64_t alignment,
                  enum pvr_winsys_bo_type type,
                  uint32_t flags,
                  struct pvr_winsys_bo **bo_out)
{
   assert(flags & PVR_WINSYS_BO_FLAG_CPU_ACCESS);
   return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

static struct {
   const struct pvr_winsys_ops *ops;
   struct pvr_winsys_bo *bo;
   unsigned maps, unmaps;
} bptc_views;

static VkResult count_bptc_map(struct pvr_winsys_bo *bo, void *addr)
{
   if (bo == bptc_views.bo)
      bptc_views.maps++;
   return bptc_views.ops->buffer_map(bo, addr);
}

static VkResult count_bptc_unmap(struct pvr_winsys_bo *bo, bool reserve)
{
   if (bo == bptc_views.bo)
      bptc_views.unmaps++;
   return bptc_views.ops->buffer_unmap(bo, reserve);
}

static void
check_bptc_shadow_transfer(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                           VkDevice device,
                           VkQueue queue,
                           VkCommandPool pool,
                           VkBuffer buf,
                           VkDeviceMemory memory)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdCopyBufferToImage);
   LOAD_DEV(vkCmdCopyImageToBuffer);
   LOAD_DEV(vkCmdCopyImage);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);
   LOAD_DEV(vkFreeCommandBuffers);

   static const uint8_t bc7_blocks[4][16] = {
      /* Mode 0 -> [ff, 08, 8c, ff] */
      { 0xe1, 0xff, 0xff, 0x1f, 0x00, 0x00, 0x00, 0x11, 0x11, 0xb1, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00 },
      /* Mode 1 -> [02, ff, 42, ff] */
      { 0x02, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0x10, 0x04, 0x41, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00 },
      /* Mode 3 -> [fe, 80, 00, ff] */
      { 0x08, 0xfc, 0xff, 0xff, 0x3f, 0x10, 0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },
      /* Mode 7 -> [82, 41, c3, 82] */
      { 0x80, 0x00, 0x84, 0x10, 0x22, 0x84, 0x10, 0xc6, 0x18, 0x43, 0x08, 0x21, 0x00, 0x00, 0x00, 0x00 },
   };
   static const uint8_t bc7_m5_blk[16] = {
      0x20, 0x40, 0x20, 0x08, 0x04, 0x06, 0x03, 0x02, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
   };
   static const uint8_t bc6h_ufloat_blk[16] = {
      0xc3, 0xbb, 0xde, 0xac, 0xb3, 0xee, 0x3d, 0xef, 0xf0, 0x0c, 0xf0, 0x0c, 0xf0, 0x0c, 0xf0, 0x0c,
   };

   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_ALIAS_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_BC7_UNORM_BLOCK,
      .extent = { 6, 6, 1 },
      .mipLevels = 2,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage src_img = VK_NULL_HANDLE, dst_img = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &ci, NULL, &src_img) == VK_SUCCESS);
   assert(p_vkCreateImage(device, &ci, NULL, &dst_img) == VK_SUCCESS);

   const struct pvr_image *pvr_src = pvr_image_from_handle(src_img);
   const struct pvr_image *pvr_dst = pvr_image_from_handle(dst_img);
   assert(pvr_src->has_bptc_shadow && pvr_dst->has_bptc_shadow);
   assert(!pvr_src->bptc_shadow_bo && !pvr_dst->bptc_shadow_bo);
   assert(pvr_src->total_size == pvr_src->planes[0].size);

   VkMemoryRequirements ireq = { 0 };
   p_vkGetImageMemoryRequirements(device, src_img, &ireq);
   assert(ireq.size >= pvr_src->total_size);
   VkDeviceMemory src_mem = VK_NULL_HANDLE, dst_mem = VK_NULL_HANDLE;
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = ireq.size,
      .memoryTypeIndex = find_host_visible_mem_type(device, ireq.memoryTypeBits),
   };
   assert(p_vkAllocateMemory(device, &mai, NULL, &src_mem) == VK_SUCCESS);
   assert(p_vkAllocateMemory(device, &mai, NULL, &dst_mem) == VK_SUCCESS);
   VkImage alias;
   assert(p_vkCreateImage(device, &ci, NULL, &alias) == VK_SUCCESS);
   p_vkDestroyImage(device, alias, NULL);

   /* A failed private allocation must unwind the application binding. */
   assert(p_vkCreateImage(device, &ci, NULL, &alias) == VK_SUCCESS);
   struct pvr_winsys *ws = pvr_device_from_handle(device)->ws;
   const struct pvr_winsys_ops *ops = ws->ops;
   struct pvr_winsys_ops wrapped = *ops;
   wrapped.buffer_create = fail_shadow_alloc;
   ws->ops = &wrapped;
   assert(p_vkBindImageMemory(device, alias, src_mem, 0) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   ws->ops = ops;
   assert(!pvr_image_from_handle(alias)->vma);
   assert(!pvr_image_from_handle(alias)->bptc_shadow_bo);
   p_vkDestroyImage(device, alias, NULL);

   assert(p_vkBindImageMemory(device, src_img, src_mem, 0) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, dst_img, dst_mem, 0) == VK_SUCCESS);
   assert(pvr_dst->bptc_shadow_bo->bo != pvr_dst->vma->bo);
   assert(pvr_src->bptc_shadow_bo != pvr_dst->bptc_shadow_bo);
   assert(p_vkCreateImage(device, &ci, NULL, &alias) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, alias, src_mem, 0) == VK_SUCCESS);
   assert(pvr_image_from_handle(alias)->bptc_shadow_bo == pvr_src->bptc_shadow_bo);

   /* Verify views preserve UNORM vs SRGB while sampling the shadow plane. */
   VkImageView unorm_view = VK_NULL_HANDLE, srgb_view = VK_NULL_HANDLE;
   VkImageViewCreateInfo iv_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = dst_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_BC7_UNORM_BLOCK,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1 },
   };
   assert(p_vkCreateImageView(device, &iv_ci, NULL, &unorm_view) == VK_SUCCESS);
   iv_ci.format = VK_FORMAT_BC7_SRGB_BLOCK;
   assert(p_vkCreateImageView(device, &iv_ci, NULL, &srgb_view) == VK_SUCCESS);
   const struct pvr_image_view *pvr_uv = pvr_image_view_from_handle(unorm_view);
   const struct pvr_image_view *pvr_sv = pvr_image_view_from_handle(srgb_view);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 uw0 =
      pvr_csb_unpack(&pvr_uv->image_state[0].words[0], TEXSTATE_IMAGE_WORD0);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD1 uw1 =
      pvr_csb_unpack(&pvr_uv->image_state[0].words[1], TEXSTATE_IMAGE_WORD1);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 sw0 =
      pvr_csb_unpack(&pvr_sv->image_state[0].words[0], TEXSTATE_IMAGE_WORD0);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD1 sw1 =
      pvr_csb_unpack(&pvr_sv->image_state[0].words[1], TEXSTATE_IMAGE_WORD1);
   uint64_t expected_addr = pvr_dst->bptc_shadow_bo->vma->dev_addr.addr;
   uint64_t got_addr = uw1.texaddr.addr | ((uint64_t)uw1.texaddr_top << 47);
   assert(got_addr == expected_addr);
   assert(uw0.textype == VOLCANIC_TEXSTATE_TEXTYPE_2D);
   assert(uw0.texformat == VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8);
   assert(sw0.texformat == VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8);
   assert(!uw1.srgb_or_aux_flag && !sw1.srgb_or_aux_flag);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD2 uw2 = unpack_image_word2(pvr_uv);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD2 sw2 = unpack_image_word2(pvr_sv);
   assert(uw2.twocomp_gamma == VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_OFF);
   assert(sw2.twocomp_gamma == VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_R);
   assert((sw1.texaddr.addr | ((uint64_t)sw1.texaddr_top << 47)) == expected_addr);

   /* BC6H image shadow check. */
   VkImageCreateInfo bc6_ci = ci;
   bc6_ci.flags = 0;
   bc6_ci.format = VK_FORMAT_BC6H_UFLOAT_BLOCK;
   bc6_ci.extent = (VkExtent3D){ 4, 4, 1 };
   bc6_ci.mipLevels = 1;
   VkImage bc6_img = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &bc6_ci, NULL, &bc6_img) == VK_SUCCESS);
   VkMemoryRequirements bc6_req = { 0 };
   p_vkGetImageMemoryRequirements(device, bc6_img, &bc6_req);
   VkDeviceMemory bc6_mem = VK_NULL_HANDLE;
   const VkMemoryAllocateInfo bc6_mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = bc6_req.size,
      .memoryTypeIndex = find_host_visible_mem_type(device, bc6_req.memoryTypeBits),
   };
   assert(p_vkAllocateMemory(device, &bc6_mai, NULL, &bc6_mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, bc6_img, bc6_mem, 0) == VK_SUCCESS);

   void *buf_map = NULL;
   assert(p_vkMapMemory(device, memory, 0, 4096, 0, &buf_map) == VK_SUCCESS);
   uint8_t *b = buf_map;
   memset(b, 0, 1024);
   /* Leave a block of padding between rows, but read back tightly packed. */
   memcpy(b, bc7_blocks, 32);
   memcpy(b + 48, &bc7_blocks[2], 32);
   memcpy(b + 80, bc7_m5_blk, 16);
   memcpy(b + 128, bc6h_ufloat_blk, 16);
   p_vkUnmapMemory(device, memory);

   VkCommandBuffer cmd = VK_NULL_HANDLE;
   const VkCommandBufferAllocateInfo cb_ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   assert(p_vkAllocateCommandBuffers(device, &cb_ai, &cmd) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   assert(p_vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   const VkBufferImageCopy up_mip0 = {
      .bufferOffset = 0,
      .bufferRowLength = 12,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { 6, 6, 1 },
   };
   const VkBufferImageCopy up_mip1 = {
      .bufferOffset = 80,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1 },
      .imageExtent = { 3, 3, 1 },
   };
   /* The second region lowers the start of the shared buffer range. */
   const VkBufferImageCopy mips[] = { up_mip1, up_mip0 };
   p_vkCmdCopyBufferToImage(cmd, buf, src_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            ARRAY_SIZE(mips), mips);
   const VkImageCopy cpy = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .extent = { 6, 6, 1 },
   };
   p_vkCmdCopyImage(cmd, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dst_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cpy);
   const VkBufferImageCopy dn_mip0 = {
      .bufferOffset = 512,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { 6, 6, 1 },
   };
   p_vkCmdCopyImageToBuffer(cmd, dst_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            buf, 1, &dn_mip0);
   /* Update both blocks on row zero, then overwrite just the right edge.
    * The two uploads may share a map, but must not decode concurrently.
    */
   VkBufferImageCopy patch = up_mip0;
   patch.bufferOffset = 48;
   patch.imageExtent.height = 4;
   p_vkCmdCopyBufferToImage(cmd, buf, src_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            1, &patch);
   patch.bufferOffset = 0;
   patch.imageOffset.x = 4;
   patch.imageExtent.width = 2;
   p_vkCmdCopyBufferToImage(cmd, buf, src_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            1, &patch);
   VkBufferImageCopy patched = dn_mip0;
   patched.bufferOffset = 640;
   p_vkCmdCopyImageToBuffer(cmd, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            buf, 1, &patched);
   const VkBufferImageCopy up_bc6 = {
      .bufferOffset = 128,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { 4, 4, 1 },
   };
   p_vkCmdCopyBufferToImage(cmd, buf, bc6_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            1, &up_bc6);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

   const VkSubmitInfo sub = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   bptc_views.ops = ops;
   bptc_views.bo = pvr_src->vma->bo;
   bptc_views.maps = bptc_views.unmaps = 0;
   wrapped = *ops;
   wrapped.buffer_map = count_bptc_map;
   wrapped.buffer_unmap = count_bptc_unmap;
   ws->ops = &wrapped;
   assert(p_vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   ws->ops = ops;
   /* One view each for the mip chain, image copy, patches and readback. */
   assert(bptc_views.maps == 4 && bptc_views.unmaps == 4);

   /* Raw compressed BC7 blocks round-tripped identically. */
   assert(p_vkMapMemory(device, memory, 0, 4096, 0, &buf_map) == VK_SUCCESS);
   assert(memcmp((const uint8_t *)buf_map + 512, bc7_blocks, 64) == 0);
   assert(memcmp((const uint8_t *)buf_map + 640, bc7_blocks[2], 16) == 0);
   assert(memcmp((const uint8_t *)buf_map + 656, bc7_blocks[0], 16) == 0);
   assert(memcmp((const uint8_t *)buf_map + 672, &bc7_blocks[2], 32) == 0);
   p_vkUnmapMemory(device, memory);

   /* Verify shadow decoded RGBA8 in src/dst mip 0 & src mip 1. */
   const struct pvr_image_plane *sh = &pvr_dst->bptc_shadow_plane;
   const uint8_t *mip0_px = (const uint8_t *)pvr_dst->bptc_shadow_bo->bo->map +
                            sh->mip_levels[0].offset;
#define TW2D_IDX(x, y) \
   (((x) & 1U) | (((y) & 1U) << 1) | (((x) & 2U) << 1) | (((y) & 2U) << 2) | \
    (((x) & 4U) << 2) | (((y) & 4U) << 3))
   assert(memcmp(mip0_px + TW2D_IDX(0, 0) * 4U, ((const uint8_t[]){ 0xff, 0x08, 0x8c, 0xff }), 4) == 0);
   assert(memcmp(mip0_px + TW2D_IDX(5, 0) * 4U, ((const uint8_t[]){ 0x02, 0xff, 0x42, 0xff }), 4) == 0);
   assert(memcmp(mip0_px + TW2D_IDX(0, 5) * 4U, ((const uint8_t[]){ 0xfe, 0x80, 0x00, 0xff }), 4) == 0);
   assert(memcmp(mip0_px + TW2D_IDX(5, 5) * 4U, ((const uint8_t[]){ 0x82, 0x41, 0xc3, 0x82 }), 4) == 0);

   const struct pvr_image_plane *src_sh = &pvr_src->bptc_shadow_plane;
   const uint8_t *patched_px = (const uint8_t *)pvr_src->bptc_shadow_bo->bo->map +
                               src_sh->mip_levels[0].offset;
   assert(memcmp(patched_px, mip0_px + TW2D_IDX(0, 4) * 4U, 4) == 0);
   assert(memcmp(patched_px + TW2D_IDX(4, 0) * 4U, mip0_px, 4) == 0);
   const uint8_t *mip1_px = (const uint8_t *)pvr_src->bptc_shadow_bo->bo->map +
                            src_sh->mip_levels[1].offset;
   assert(memcmp(mip1_px + TW2D_IDX(1, 1) * 4U,
                 ((const uint8_t[]){ 0x81, 0x40, 0xc1, 0x80 }), 4) == 0);
#undef TW2D_IDX

   const struct pvr_image *pvr_bc6 = pvr_image_from_handle(bc6_img);
   const uint16_t *bc6_px = pvr_bc6->bptc_shadow_bo->bo->map;
   assert(bc6_px[3] == 0x3c00U); /* alpha == 1.0h */
   assert(bc6_px[0] > 0x3800U && bc6_px[1] > 0x3400U && bc6_px[2] > 0x3800U);

   p_vkFreeCommandBuffers(device, pool, 1, &cmd);
   p_vkDestroyImageView(device, srgb_view, NULL);
   p_vkDestroyImageView(device, unorm_view, NULL);
   p_vkDestroyImage(device, bc6_img, NULL);
   p_vkFreeMemory(device, bc6_mem, NULL);
   p_vkDestroyImage(device, dst_img, NULL);
   p_vkDestroyImage(device, src_img, NULL);
   assert(pvr_image_from_handle(alias)->bptc_shadow_bo->ref_count == 1);
   p_vkDestroyImage(device, alias, NULL);
   p_vkFreeMemory(device, dst_mem, NULL);
   p_vkFreeMemory(device, src_mem, NULL);
   printf("Verified Volcanic BPTC (BC7 multi-mode/NPOT/mipmap/SRGB-view + BC6H) shadow decode\n");
}

static uint32_t g_bcn_compute_submits = 0U;
static VkResult (*g_orig_bcn_compute_submit)(
   const struct pvr_winsys_compute_ctx *ctx,
   const struct pvr_winsys_compute_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync) = NULL;

static VkResult
count_bcn_compute_submit(const struct pvr_winsys_compute_ctx *ctx,
                         const struct pvr_winsys_compute_submit_info *submit_info,
                         const struct pvr_device_info *dev_info,
                         struct vk_sync *signal_sync)
{
   g_bcn_compute_submits++;
   return g_orig_bcn_compute_submit(ctx, submit_info, dev_info, signal_sync);
}

static uint32_t
twiddle_2d_index(uint32_t x, uint32_t y, uint32_t tw_w, uint32_t tw_h)
{
   uint32_t idx = 0U;
   uint32_t bit = 0U;
   for (uint32_t m = 1U; m < MAX2(tw_w, tw_h); m <<= 1) {
      if (m < tw_w)
         idx |= (uint32_t)!!(x & m) << bit++;
      if (m < tw_h)
         idx |= (uint32_t)!!(y & m) << bit++;
   }
   return idx;
}

static void
check_bcn_multi_mip_layouts(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                            VkDevice device,
                            VkQueue queue,
                            VkCommandPool pool,
                            VkBuffer buf,
                            VkDeviceMemory buf_mem)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdCopyBufferToImage);
   LOAD_DEV(vkCmdCopyImageToBuffer);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   static const struct {
      VkFormat fmt;
      uint32_t block_bytes;
      bool bptc;
      uint32_t hw_fmt;
      bool srgb;
   } bcn_fmts[] = {
      { VK_FORMAT_BC1_RGBA_UNORM_BLOCK,  8U, false, VOLCANIC_TEXSTATE_FORMAT_UBC1, false },
      { VK_FORMAT_BC2_UNORM_BLOCK,      16U, false, VOLCANIC_TEXSTATE_FORMAT_UBC2, false },
      { VK_FORMAT_BC3_UNORM_BLOCK,      16U, false, VOLCANIC_TEXSTATE_FORMAT_UBC3, false },
      { VK_FORMAT_BC4_UNORM_BLOCK,       8U, false, VOLCANIC_TEXSTATE_FORMAT_UBC4, false },
      { VK_FORMAT_BC5_UNORM_BLOCK,      16U, false, VOLCANIC_TEXSTATE_FORMAT_UBC5, false },
      { VK_FORMAT_BC6H_UFLOAT_BLOCK,    16U,  true, VOLCANIC_TEXSTATE_FORMAT_F16F16F16F16, false },
      { VK_FORMAT_BC6H_SFLOAT_BLOCK,    16U,  true, VOLCANIC_TEXSTATE_FORMAT_F16F16F16F16, false },
      { VK_FORMAT_BC7_UNORM_BLOCK,      16U,  true, VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8, false },
      { VK_FORMAT_BC7_SRGB_BLOCK,       16U,  true, VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8, true },
   };

   static const struct {
      uint32_t width;
      uint32_t height;
      uint32_t mips;
   } shapes[] = {
      { 64U, 64U, 4U }, /* POT 4-mip */
      { 24U, 12U, 4U }, /* NPOT non-square 4-mip */
      { 10U,  6U, 3U }, /* NPOT small 3-mip */
   };

   for (unsigned si = 0U; si < ARRAY_SIZE(shapes); si++) {
      const uint32_t w = shapes[si].width;
      const uint32_t h = shapes[si].height;
      const uint32_t mips = shapes[si].mips;
      const uint32_t pot_w = util_next_power_of_two(w);
      const uint32_t pot_h = util_next_power_of_two(h);

      for (unsigned fi = 0U; fi < ARRAY_SIZE(bcn_fmts); fi++) {
         const VkImageCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = bcn_fmts[fi].fmt,
            .extent = { w, h, 1U },
            .mipLevels = mips,
            .arrayLayers = 1U,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         };
         VkImage img = VK_NULL_HANDLE;
         assert(p_vkCreateImage(device, &ci, NULL, &img) == VK_SUCCESS);

         const struct pvr_image *pvr_img = pvr_image_from_handle(img);
         assert(pvr_img->memlayout == PVR_MEMLAYOUT_TWIDDLED);
         assert(pvr_img->has_bptc_shadow == bcn_fmts[fi].bptc);
         assert(pvr_img->planes[0].physical_extent.width == pot_w);
         assert(pvr_img->planes[0].physical_extent.height == pot_h);

         uint32_t exp_bw = pot_w / 4U;
         uint32_t exp_bh = pot_h / 4U;
         uint32_t exp_off = 0U;
         for (uint32_t m = 0U; m < mips; m++) {
            const uint32_t exp_sz = exp_bw * exp_bh * bcn_fmts[fi].block_bytes;
            assert(pvr_img->planes[0].mip_levels[m].offset == exp_off);
            assert(pvr_img->planes[0].mip_levels[m].size == exp_sz);
            exp_off += exp_sz;
            exp_bw = MAX2(exp_bw >> 1, 1U);
            exp_bh = MAX2(exp_bh >> 1, 1U);
         }

         if (bcn_fmts[fi].bptc) {
            const uint32_t sh_cpp =
               (bcn_fmts[fi].fmt == VK_FORMAT_BC6H_UFLOAT_BLOCK ||
                bcn_fmts[fi].fmt == VK_FORMAT_BC6H_SFLOAT_BLOCK) ? 8U : 4U;
            assert(pvr_img->bptc_shadow_plane.physical_extent.width == pot_w);
            assert(pvr_img->bptc_shadow_plane.physical_extent.height == pot_h);
            uint32_t sh_w = pot_w;
            uint32_t sh_h = pot_h;
            uint32_t sh_off = 0U;
            for (uint32_t m = 0U; m < mips; m++) {
               const uint32_t sh_sz = sh_w * sh_h * sh_cpp;
               assert(pvr_img->bptc_shadow_plane.mip_levels[m].offset == sh_off);
               assert(pvr_img->bptc_shadow_plane.mip_levels[m].size == sh_sz);
               sh_off += sh_sz;
               sh_w = MAX2(sh_w >> 1, 1U);
               sh_h = MAX2(sh_h >> 1, 1U);
            }
            assert(pvr_img->planes[0].offset == 0);
            assert(pvr_img->bptc_shadow_plane.offset == 0);
            assert(pvr_img->total_size == pvr_img->planes[0].size);
         }

         VkMemoryRequirements req = { 0 };
         p_vkGetImageMemoryRequirements(device, img, &req);
         assert(req.size == align64(pvr_img->planes[0].size, req.alignment));
         VkDeviceMemory mem = VK_NULL_HANDLE;
         const VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = find_host_visible_mem_type(device, req.memoryTypeBits),
         };
         assert(p_vkAllocateMemory(device, &mai, NULL, &mem) == VK_SUCCESS);
         assert(p_vkBindImageMemory(device, img, mem, 0) == VK_SUCCESS);

         const struct {
            uint32_t base_mip;
            uint32_t level_count;
         } view_cases[] = {
            { 0U, mips },
            { 1U, mips - 1U },
         };
         for (unsigned vi = 0U; vi < ARRAY_SIZE(view_cases); vi++) {
            VkImageView iv = VK_NULL_HANDLE;
            const VkImageViewCreateInfo ivci = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .image = img,
               .viewType = VK_IMAGE_VIEW_TYPE_2D,
               .format = bcn_fmts[fi].fmt,
               .subresourceRange = {
                  VK_IMAGE_ASPECT_COLOR_BIT,
                  view_cases[vi].base_mip,
                  view_cases[vi].level_count,
                  0U,
                  1U,
               },
            };
            assert(p_vkCreateImageView(device, &ivci, NULL, &iv) == VK_SUCCESS);
            const struct pvr_image_view *pvr_iv = pvr_image_view_from_handle(iv);
            struct VOLCANIC_TEXSTATE_IMAGE_WORD0 w0 =
               pvr_csb_unpack(&pvr_iv->image_state[0].words[0], TEXSTATE_IMAGE_WORD0);
            struct VOLCANIC_TEXSTATE_IMAGE_WORD1 w1 =
               pvr_csb_unpack(&pvr_iv->image_state[0].words[1], TEXSTATE_IMAGE_WORD1);
            struct VOLCANIC_TEXSTATE_IMAGE_WORD2 w2 =
               unpack_image_word2(pvr_iv);

            const uint64_t exp_addr = bcn_fmts[fi].bptc
               ? pvr_img->bptc_shadow_bo->vma->dev_addr.addr
               : pvr_img->dev_addr.addr + pvr_img->planes[0].offset;
            const uint64_t got_addr =
               w1.texaddr.addr | ((uint64_t)w1.texaddr_top << 47);

            assert(w0.width == w - 1U && w0.height == h - 1U);
            assert(w0.texformat == bcn_fmts[fi].hw_fmt);
            assert(w0.textype == VOLCANIC_TEXSTATE_TEXTYPE_2D);
            assert(w1.mipmaps_present);
            assert(!w1.srgb_or_aux_flag);
            assert(w2.twocomp_gamma == (bcn_fmts[fi].srgb
                                           ? VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_R
                                           : VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_OFF));
            assert(got_addr == exp_addr);
            assert(w2.baselevel == view_cases[vi].base_mip);
            assert(w2.num_mip_levels == view_cases[vi].level_count - 1U);
            p_vkDestroyImageView(device, iv, NULL);
         }

         p_vkDestroyImage(device, img, NULL);
         p_vkFreeMemory(device, mem, NULL);
      }
   }

   /* 4-mip BC7 roundtrip (POT 64x64): verify mip 0..3 raw blocks & shadow pixels. */
   {
      static const uint8_t mip_bc7_blks[4][16] = {
         /* Mode 0 -> [ff, 08, 8c, ff] */
         { 0xe1, 0xff, 0xff, 0x1f, 0x00, 0x00, 0x00, 0x11, 0x11, 0xb1, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00 },
         /* Mode 1 -> [02, ff, 42, ff] */
         { 0x02, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0x10, 0x04, 0x41, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00 },
         /* Mode 3 -> [fe, 80, 00, ff] */
         { 0x08, 0xfc, 0xff, 0xff, 0x3f, 0x10, 0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },
         /* Mode 5 -> [81, 40, c1, 80] */
         { 0x20, 0x40, 0x20, 0x08, 0x04, 0x06, 0x03, 0x02, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },
      };
      static const uint8_t mip_bc7_rgba[4][4] = {
         { 0xff, 0x08, 0x8c, 0xff },
         { 0x02, 0xff, 0x42, 0xff },
         { 0xfe, 0x80, 0x00, 0xff },
         { 0x81, 0x40, 0xc1, 0x80 },
      };

      const VkImageCreateInfo ci4 = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_BC7_UNORM_BLOCK,
         .extent = { 64U, 64U, 1U },
         .mipLevels = 4U,
         .arrayLayers = 1U,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkImage bc7_4 = VK_NULL_HANDLE;
      assert(p_vkCreateImage(device, &ci4, NULL, &bc7_4) == VK_SUCCESS);
      const struct pvr_image *pvr_bc7_4 = pvr_image_from_handle(bc7_4);
      VkMemoryRequirements req = { 0 };
      p_vkGetImageMemoryRequirements(device, bc7_4, &req);
      VkDeviceMemory mem = VK_NULL_HANDLE;
      const VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = find_host_visible_mem_type(device, req.memoryTypeBits),
      };
      assert(p_vkAllocateMemory(device, &mai, NULL, &mem) == VK_SUCCESS);
      assert(p_vkBindImageMemory(device, bc7_4, mem, 0) == VK_SUCCESS);

      void *bmap = NULL;
      assert(p_vkMapMemory(device, buf_mem, 0, 8192, 0, &bmap) == VK_SUCCESS);
      uint8_t *bp = bmap;
      memset(bp, 0, 8192);
      VkBufferImageCopy up_regs[4] = { 0 };
      uint32_t boff = 0U;
      for (uint32_t m = 0U; m < 4U; m++) {
         const uint32_t dim = 64U >> m;
         const uint32_t blks = (dim / 4U) * (dim / 4U);
         for (uint32_t b = 0U; b < blks; b++)
            memcpy(bp + boff + b * 16U, mip_bc7_blks[m], 16U);
         up_regs[m] = (VkBufferImageCopy){
            .bufferOffset = boff,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0U, 1U },
            .imageExtent = { dim, dim, 1U },
         };
         boff += blks * 16U;
      }
      p_vkUnmapMemory(device, buf_mem);

      VkCommandBuffer cmd = VK_NULL_HANDLE;
      const VkCommandBufferAllocateInfo cb_ai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      assert(p_vkAllocateCommandBuffers(device, &cb_ai, &cmd) == VK_SUCCESS);
      const VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      assert(p_vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
      p_vkCmdCopyBufferToImage(cmd, buf, bc7_4, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               4, up_regs);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      const VkSubmitInfo sub = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      assert(p_vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

      const uint8_t *imap = pvr_bc7_4->bptc_shadow_bo->bo->map;
      const struct pvr_image_plane *sh = &pvr_bc7_4->bptc_shadow_plane;
      for (uint32_t m = 0U; m < 4U; m++) {
         const uint32_t dim = 64U >> m;
         const uint8_t *mpx =
            (const uint8_t *)imap + sh->offset + sh->mip_levels[m].offset;
         const uint32_t idx0 = twiddle_2d_index(0U, 0U, dim, dim);
         const uint32_t idx1 = twiddle_2d_index(dim - 1U, dim - 1U, dim, dim);
         assert(memcmp(mpx + idx0 * 4U, mip_bc7_rgba[m], 4U) == 0);
         assert(memcmp(mpx + idx1 * 4U, mip_bc7_rgba[m], 4U) == 0);
      }
      p_vkFreeCommandBuffers(device, pool, 1, &cmd);
      p_vkDestroyImage(device, bc7_4, NULL);
      p_vkFreeMemory(device, mem, NULL);
   }

   /* DEVICE_LOCAL-only (!cpu_accessible) multi-mip BC6H/BC7 upload must preserve
    * prior mips via GPU readback before CPU shadow decode and GPU writeback.
    */
   {
      struct pvr_device *pvr_dev = pvr_device_from_handle(device);
      if (!pvr_dev->volcanic.cpu_transfer) {
         const VkFormat dl_fmts[2] = {
            VK_FORMAT_BC6H_UFLOAT_BLOCK,
            VK_FORMAT_BC7_UNORM_BLOCK,
         };
         struct pvr_winsys *ws = pvr_dev->ws;
         const struct pvr_winsys_ops *orig_ops = ws->ops;
         struct pvr_winsys_ops wrapped_ops = *orig_ops;
         g_orig_bcn_compute_submit = orig_ops->compute_submit;
         wrapped_ops.compute_submit = count_bcn_compute_submit;
         ws->ops = &wrapped_ops;

         for (unsigned fi = 0U; fi < ARRAY_SIZE(dl_fmts); fi++) {
            const VkImageCreateInfo dl_ci = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
               .imageType = VK_IMAGE_TYPE_2D,
               .format = dl_fmts[fi],
               .extent = { 64U, 64U, 1U },
               .mipLevels = 2U,
               .arrayLayers = 1U,
               .samples = VK_SAMPLE_COUNT_1_BIT,
               .tiling = VK_IMAGE_TILING_OPTIMAL,
               .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
               .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            VkImage dl_img = VK_NULL_HANDLE;
            assert(p_vkCreateImage(device, &dl_ci, NULL, &dl_img) == VK_SUCCESS);
            VkMemoryRequirements dl_req = { 0 };
            p_vkGetImageMemoryRequirements(device, dl_img, &dl_req);
            assert(dl_req.memoryTypeBits & 1U);
            VkDeviceMemory dl_mem = VK_NULL_HANDLE;
            const VkMemoryAllocateInfo dl_mai = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
               .allocationSize = dl_req.size,
               .memoryTypeIndex = 0U,
            };
            assert(p_vkAllocateMemory(device, &dl_mai, NULL, &dl_mem) == VK_SUCCESS);
            assert(!pvr_device_memory_from_handle(dl_mem)->bo->cpu_accessible);
            assert(p_vkBindImageMemory(device, dl_img, dl_mem, 0) == VK_SUCCESS);

            VkCommandBuffer cmd = VK_NULL_HANDLE;
            const VkCommandBufferAllocateInfo cb_ai = {
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
               .commandPool = pool,
               .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
               .commandBufferCount = 1,
            };
            assert(p_vkAllocateCommandBuffers(device, &cb_ai, &cmd) == VK_SUCCESS);
            const VkCommandBufferBeginInfo bi = {
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
               .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };
            assert(p_vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
            const VkBufferImageCopy regs[2] = {
               {
                  .bufferOffset = 0,
                  .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U },
                  .imageExtent = { 64U, 64U, 1U },
               },
               {
                  .bufferOffset = 4096U,
                  .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 1U, 0U, 1U },
                  .imageExtent = { 32U, 32U, 1U },
               },
            };
            p_vkCmdCopyBufferToImage(cmd, buf, dl_img,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 2, regs);
            assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

            g_bcn_compute_submits = 0U;
            const VkSubmitInfo sub = {
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = 1,
               .pCommandBuffers = &cmd,
            };
            assert(p_vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS);
            assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
            /* 2 mips * (1 GPU readback preserve + 1 GPU writeback) = 4 submits. */
            assert(g_bcn_compute_submits == 4U);

            p_vkFreeCommandBuffers(device, pool, 1, &cmd);
            p_vkDestroyImage(device, dl_img, NULL);
            p_vkFreeMemory(device, dl_mem, NULL);
         }

         ws->ops = orig_ops;
         g_orig_bcn_compute_submit = NULL;
      }
   }

   printf("Verified Volcanic BC1-BC7/BC6H multi-mip POT/NPOT layouts & DEVICE_LOCAL preserve\n");
}

static void
check_transfer_regions(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                       VkDevice device,
                       VkQueue queue,
                       VkCommandPool pool,
                       VkBuffer buf,
                       VkDeviceMemory memory)
{
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdPipelineBarrier);
   LOAD_DEV(vkCmdClearColorImage);
   LOAD_DEV(vkCmdCopyBufferToImage);
   LOAD_DEV(vkCmdCopyImageToBuffer);
   LOAD_DEV(vkCmdCopyImage);
   LOAD_DEV(vkCmdBlitImage);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkFreeMemory);

   /* Hold a winsys map across an application map and queued transfers.
    * Each owner drops its own reference.
    */
   struct pvr_winsys_bo *bo = pvr_buffer_from_handle(buf)->vma->bo;
   assert(bo->ws->ops->buffer_map(bo, NULL) == VK_SUCCESS);
   uint8_t *data = bo->map;
   void *mapped;
   assert(p_vkMapMemory(device, memory, 0, 4096, 0, &mapped) == VK_SUCCESS);
   assert(mapped == data && bo->map_count == 2);
   memset(data, 0xa5, 4096);
   uint8_t expected_buffer[4096];
   for (unsigned i = 0; i < 320; i++)
      data[i] = (uint8_t)(i * 37 + 1);
   memcpy(expected_buffer, data, sizeof(expected_buffer));

   const VkImageUsageFlags transfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   struct transfer_test_image images[] = {
      make_test_image(p_vkGetDeviceProcAddr,
                          device,
                          VK_FORMAT_R32G32B32A32_SFLOAT,
                          (VkExtent3D){ 8, 4, 1 },
                          3,
                          3, transfer),
      make_test_image(p_vkGetDeviceProcAddr,
                          device,
                          VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
                          (VkExtent3D){ 11, 11, 1 },
                          1,
                          2, transfer),
      make_test_image(p_vkGetDeviceProcAddr,
                          device,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          (VkExtent3D){ 4, 3, 2 },
                          1,
                          1, transfer),
      make_test_image(p_vkGetDeviceProcAddr,
                          device,
                          VK_FORMAT_R8G8B8A8_UNORM,
                          (VkExtent3D){ 4, 3, 2 },
                          1,
                          1, transfer),
   };
   VkCommandBufferAllocateInfo cb_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   assert(p_vkAllocateCommandBuffers(device, &cb_info, &cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
   };
   assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
   for (unsigned i = 0; i < ARRAY_SIZE(images); i++) {
      VkImageMemoryBarrier barrier = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = images[i].image,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT,
                               0,
                               VK_REMAINING_MIP_LEVELS,
                               0,
                               VK_REMAINING_ARRAY_LAYERS },
      };
      p_vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,
                             0,
                             NULL,
                             0,
                             NULL,
                             1,
                             &barrier);
   }

   VkClearColorValue color = { .float32 = { -1.25f, 0.5f, 3.25f, 19.0f } };
   VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT,
                                     1,
                                     VK_REMAINING_MIP_LEVELS,
                                     1,
                                     VK_REMAINING_ARRAY_LAYERS };
   p_vkCmdClearColorImage(cmd,
                          images[0].image,
                          VK_IMAGE_LAYOUT_GENERAL,
                          &color,
                          1,
                          &range);

   /* Two 8-byte blocks per row, two rows per layer. The final partial block
    * reaches the 11-texel edge. Padding differs in upload and readback.
    */
   VkBufferImageCopy etc = {
      .bufferOffset = 16,
      .bufferRowLength = 16,
      .bufferImageHeight = 12,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2 },
      .imageOffset = { 4, 4, 0 },
      .imageExtent = { 7, 7, 1 },
   };
   p_vkCmdCopyBufferToImage(cmd,
                            buf,
                            images[1].image,
                            VK_IMAGE_LAYOUT_GENERAL,
                            1,
                            &etc);

   VkBufferImageCopy volume = {
      .bufferOffset = 224,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { 4, 3, 2 },
   };
   p_vkCmdCopyBufferToImage(cmd,
                            buf,
                            images[2].image,
                            VK_IMAGE_LAYOUT_GENERAL,
                            1,
                            &volume);
   VkMemoryBarrier transfer_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
   };
   p_vkCmdPipelineBarrier(cmd,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0,
                          1,
                          &transfer_barrier,
                          0,
                          NULL,
                          0,
                          NULL);
   etc.bufferOffset = 3960;
   etc.bufferRowLength = 12;
   etc.bufferImageHeight = 16;
   p_vkCmdCopyImageToBuffer(cmd,
                            images[1].image,
                            VK_IMAGE_LAYOUT_GENERAL,
                            buf,
                            1,
                            &etc);

   VkImageBlit blit = {
      .srcSubresource = volume.imageSubresource,
      .srcOffsets = { { 4, 0, 2 }, { 0, 3, 0 } },
      .dstSubresource = volume.imageSubresource,
      .dstOffsets = { { 0, 3, 0 }, { 4, 0, 2 } },
   };
   p_vkCmdBlitImage(cmd,
                    images[2].image,
                    VK_IMAGE_LAYOUT_GENERAL,
                    images[3].image,
                    VK_IMAGE_LAYOUT_GENERAL,
                    1,
                    &blit,
                    VK_FILTER_NEAREST);
   p_vkCmdPipelineBarrier(cmd,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0,
                          1,
                          &transfer_barrier,
                          0,
                          NULL,
                          0,
                          NULL);
   volume.bufferOffset = 512;
   p_vkCmdCopyImageToBuffer(cmd,
                            images[3].image,
                            VK_IMAGE_LAYOUT_GENERAL,
                            buf,
                            1,
                            &volume);
   VkImageCopy block = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 1 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .srcOffset = { 4, 4, 0 },
      .extent = { 4, 4, 1 },
   };
   p_vkCmdCopyImage(cmd,
                    images[1].image,
                    VK_IMAGE_LAYOUT_GENERAL,
                    images[1].image,
                    VK_IMAGE_LAYOUT_GENERAL,
                    1,
                    &block);
   transfer_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
   p_vkCmdPipelineBarrier(cmd,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_HOST_BIT,
                          0,
                          1,
                          &transfer_barrier,
                          0,
                          NULL,
                          0,
                          NULL);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
   VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   assert(p_vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   assert(bo->map_count == 2 && bo->map == mapped);

   /* Compare full allocations, including untouched mips, layers, padding
    * and guard bytes on both sides of the binding.
    */
   for (unsigned i = 0; i < 2; i++) {
      const struct pvr_image_plane *p =
         &pvr_image_from_handle(images[i].image)->planes[0];
      uint8_t *expected = malloc(images[i].size);
      assert(expected);
      memset(expected, 0xa5, images[i].size);
      uint8_t *base = expected + images[i].bind_offset;
      if (i == 0) {
         for (unsigned l = 1; l < 3; l++) {
            for (unsigned m = 1; m < 3; m++) {
               for (unsigned y = 0; y < (4u >> m); y++) {
                  uint8_t *row = base + l * p->layer_size +
                                 p->mip_levels[m].offset +
                                 y * p->mip_levels[m].pitch;
                  for (unsigned x = 0; x < (8u >> m); x++)
                     memcpy(row + 16 * x, color.float32, 16);
               }
            }
         }
      } else {
         const struct pvr_image *etc_img = pvr_image_from_handle(images[1].image);
         const bool twiddled = etc_img->memlayout == PVR_MEMLAYOUT_TWIDDLED;
         const uint32_t bw = p->physical_extent.width / 4U;
         const uint32_t bh = p->physical_extent.height / 4U;
         memcpy(base, expected_buffer + 16 + 96, 8);
         for (unsigned l = 0; l < 2; l++) {
            for (unsigned y = 0; y < 2; y++) {
               const uint8_t *upload = expected_buffer + 16 + l * 96 + y * 32;
               if (twiddled) {
                  for (unsigned x = 0; x < 2; x++) {
                     const uint32_t bx = 1U + x;
                     const uint32_t by = 1U + y;
                     uint32_t idx = 0U;
                     uint32_t wx = bw, wy = bh, bit = 0U, rx = bx, ry = by;
                     while (wx > 1U || wy > 1U) {
                        if (wx > 1U) {
                           idx |= (rx & 1U) << bit++;
                           rx >>= 1;
                           wx >>= 1;
                        }
                        if (wy > 1U) {
                           idx |= (ry & 1U) << bit++;
                           ry >>= 1;
                           wy >>= 1;
                        }
                     }
                     memcpy(base + l * p->layer_size +
                               p->mip_levels[0].offset + idx * 8U,
                            upload + x * 8U,
                            8U);
                  }
               } else {
                  memcpy(base + l * p->layer_size +
                            (y + 1) * p->mip_levels[0].pitch + 8,
                         upload,
                         16);
               }
               memcpy(expected_buffer + 3960 + l * 96 + y * 24, upload, 16);
            }
         }
      }
      assert(memcmp(expected, images[i].mapped, images[i].size) == 0);
      free(expected);
   }
   for (unsigned i = 0; i < 24; i++)
      memcpy(expected_buffer + 512 + 4 * i,
             expected_buffer + 224 + 4 * (23 - i),
             4);
   assert(memcmp(data, expected_buffer, sizeof(expected_buffer)) == 0);

   p_vkUnmapMemory(device, memory);
   assert(bo->map_count == 1 && bo->map == data && data[3960] == data[16]);
   assert(bo->ws->ops->buffer_unmap(bo, false) == VK_SUCCESS);
   assert(bo->map_count == 0 && !bo->map);
   p_vkFreeCommandBuffers(device, pool, 1, &cmd);
   for (unsigned i = 0; i < ARRAY_SIZE(images); i++) {
      p_vkUnmapMemory(device, images[i].memory);
      p_vkDestroyImage(device, images[i].image, NULL);
      p_vkFreeMemory(device, images[i].memory, NULL);
   }
}

struct slot_busy_release_args {
   struct pvr_rt_dataset *rt;
   uint32_t slot_idx;
};

static void *release_busy_slot_thread(void *arg)
{
   struct slot_busy_release_args *a = arg;
   usleep(15000);
   pthread_mutex_lock(&a->rt->volcanic_slot_mtx);
   a->rt->rt_datas[a->slot_idx].slot_busy = false;
   pthread_cond_broadcast(&a->rt->volcanic_slot_cnd.cond);
   pthread_mutex_unlock(&a->rt->volcanic_slot_mtx);
   return NULL;
}

static void *signal_pipe_thread(void *arg)
{
   int write_fd = *(int *)arg;
   uint8_t byte = 1U;
   usleep(15000);
   ssize_t n = write(write_fd, &byte, sizeof(byte));
   assert(n == (ssize_t)sizeof(byte));
   return NULL;
}

static void check_async_3d_slot_pipelining(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   const VkCommandBufferAllocateInfo *allocate,
   const VkRenderPassBeginInfo *pass,
   VkPipeline gfx_pipe,
   bool test_fence_error)
{
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCreateFence);
   LOAD_DEV(vkDestroyFence);
   LOAD_DEV(vkWaitForFences);
   LOAD_DEV(vkResetFences);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);
   LOAD_DEV(vkFreeCommandBuffers);

   /* Verify Volcanic render context allocated GEOM CSW SR save/resume + task1 state. */
   struct pvr_queue *pvr_q = pvr_queue_from_handle(queue);
   struct pvr_volcanic_render_ctx *rctx =
      (struct pvr_volcanic_render_ctx *)pvr_q->gfx_ctx;
   assert(rctx != NULL);
   assert(rctx->sr_state_bo != NULL);
   assert(rctx->csw_noop_usc_bo != NULL);
   assert(rctx->csw_noop_pds.pvr_bo != NULL);
   for (unsigned i = 0U; i < 2U; i++) {
      assert(rctx->csw_store_usc_bo[i] != NULL);
      assert(rctx->csw_store_pds[i].pvr_bo != NULL);
      assert(rctx->csw_resume_pds[i].pvr_bo != NULL);
   }

   enum { NUM_ASYNC_CMDS = 6 };
   VkCommandBuffer cmds[NUM_ASYNC_CMDS + 1] = { VK_NULL_HANDLE };
   VkFence fences[NUM_ASYNC_CMDS + 1] = { VK_NULL_HANDLE };
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   const VkFenceCreateInfo fence_ci = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };

   for (unsigned i = 0U; i < NUM_ASYNC_CMDS + 1U; i++) {
      assert(p_vkAllocateCommandBuffers(device, allocate, &cmds[i]) == VK_SUCCESS);
      assert(p_vkCreateFence(device, &fence_ci, NULL, &fences[i]) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmds[i], &begin) == VK_SUCCESS);
      const unsigned passes = (i == NUM_ASYNC_CMDS) ? 2U : 1U;
      for (unsigned p = 0U; p < passes; p++) {
         p_vkCmdBeginRenderPass(cmds[i], pass, VK_SUBPASS_CONTENTS_INLINE);
         p_vkCmdBindPipeline(cmds[i], VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
         p_vkCmdDraw(cmds[i], 3U, 1U, 0U, 0U);
         p_vkCmdEndRenderPass(cmds[i]);
      }
      assert(p_vkEndCommandBuffer(cmds[i]) == VK_SUCCESS);
   }

   struct pvr_volcanic_cmd_buffer *first_cmd =
      pvr_volcanic_cmd_buffer_from_handle(cmds[0]);
   struct pvr_volcanic_sub_cmd *first_sub =
      list_first_entry(&first_cmd->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   struct pvr_rt_dataset *rt = first_sub->rt_dataset;
   assert(rt != NULL && rt->volcanic_slot_sync_init);

   const uint32_t idx_before = rt->rt_data_idx;
   const uint64_t gen0_before = rt->rt_datas[0].slot_gen;
   const uint64_t gen1_before = rt->rt_datas[1].slot_gen;

   /* Submit 6 single-pass submits + 1 dual-pass submit back-to-back without
    * intermediate vkQueueWaitIdle to exercise async per-slot pipelining.
    */
   for (unsigned i = 0U; i < NUM_ASYNC_CMDS + 1U; i++) {
      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmds[i],
      };
      assert(p_vkQueueSubmit(queue, 1U, &si, fences[i]) == VK_SUCCESS);
   }

   assert(p_vkWaitForFences(device, NUM_ASYNC_CMDS + 1U, fences, VK_TRUE,
                            UINT64_MAX) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   assert(rt->rt_data_idx == idx_before);
   assert(rt->rt_datas[0].slot_gen == gen0_before + 4U);
   assert(rt->rt_datas[1].slot_gen == gen1_before + 4U);
   assert(!rt->rt_datas[0].slot_busy && !rt->rt_datas[1].slot_busy);

   /* Verify slot_busy contention waits on volcanic_slot_cnd and wakes cleanly. */
   const uint32_t busy_slot = rt->rt_data_idx;
   pthread_mutex_lock(&rt->volcanic_slot_mtx);
   rt->rt_datas[busy_slot].slot_busy = true;
   pthread_mutex_unlock(&rt->volcanic_slot_mtx);

   struct slot_busy_release_args busy_args = {
      .rt = rt,
      .slot_idx = busy_slot,
   };
   pthread_t busy_thr;
   assert(pthread_create(&busy_thr, NULL, release_busy_slot_thread, &busy_args) == 0);

   assert(p_vkResetFences(device, 1U, &fences[0]) == VK_SUCCESS);
   const VkSubmitInfo busy_si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cmds[0],
   };
   assert(p_vkQueueSubmit(queue, 1U, &busy_si, fences[0]) == VK_SUCCESS);
   assert(pthread_join(busy_thr, NULL) == 0);
   assert(p_vkWaitForFences(device, 1U, &fences[0], VK_TRUE, UINT64_MAX) == VK_SUCCESS);
   assert(rt->rt_data_idx == ((idx_before + 1U) % ROGUE_NUM_RTDATAS));
   assert(!rt->rt_datas[0].slot_busy && !rt->rt_datas[1].slot_busy);

   if (test_fence_error) {
      /* Inject a non-sync-file pipe fd into the next slot's inflight_sync_fd so
       * pvr_volcanic_rt_slot_acquire blocks outside volcanic_slot_mtx, wakes on
       * POLLIN, detects invalid sync status, marks unquiesced loss, and fails
       * closed with VK_ERROR_DEVICE_LOST.
       */
      int pipe_fds[2] = { -1, -1 };
      assert(pipe(pipe_fds) == 0);
      const uint32_t err_slot = rt->rt_data_idx;
      pthread_mutex_lock(&rt->volcanic_slot_mtx);
      if (rt->rt_datas[err_slot].inflight_sync_fd >= 0)
         close(rt->rt_datas[err_slot].inflight_sync_fd);
      rt->rt_datas[err_slot].inflight_sync_fd = pipe_fds[0];
      pthread_mutex_unlock(&rt->volcanic_slot_mtx);

      pthread_t pipe_thr;
      assert(pthread_create(&pipe_thr, NULL, signal_pipe_thread, &pipe_fds[1]) == 0);
      assert(p_vkResetFences(device, 1U, &fences[0]) == VK_SUCCESS);
      VkResult err_res = p_vkQueueSubmit(queue, 1U, &busy_si, fences[0]);
      assert(pthread_join(pipe_thr, NULL) == 0);
      close(pipe_fds[1]);
      assert(err_res == VK_ERROR_DEVICE_LOST);
      assert(p_atomic_read(&pvr_q->device->volcanic_unquiesced_loss) != 0);
   }

   for (unsigned i = 0U; i < NUM_ASYNC_CMDS + 1U; i++)
      p_vkDestroyFence(device, fences[i], NULL);
   p_vkFreeCommandBuffers(device, allocate->commandPool, NUM_ASYNC_CMDS + 1U, cmds);
}

static void check_opaque_blend_hsr_cases(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   const VkCommandBufferAllocateInfo *cb_alloc,
   const VkRenderPassBeginInfo *rp_begin,
   const VkGraphicsPipelineCreateInfo *gp_ci)
{
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkResetCommandBuffer);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdEndRenderPass);

   const char *hsr_env = getenv("PVR_VOLCANIC_OPAQUE_BLEND_HSR");
   const bool hsr_enabled = !(hsr_env && strcmp(hsr_env, "0") == 0);

   struct {
      const char *name;
      VkPipelineColorBlendAttachmentState att;
      bool expect_translucent;
   } cases[] = {
      {
         .name = "blend ONE/ZERO ADD",
         .att = {
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = 0xf,
         },
         .expect_translucent = !hsr_enabled,
      },
      {
         .name = "blend SRC_ALPHA/ZERO ADD",
         .att = {
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = 0xf,
         },
         .expect_translucent = !hsr_enabled,
      },
      {
         .name = "blend ONE/ZERO SUBTRACT",
         .att = {
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
            .colorBlendOp = VK_BLEND_OP_SUBTRACT,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_SUBTRACT,
            .colorWriteMask = 0xf,
         },
         .expect_translucent = !hsr_enabled,
      },
      {
         .name = "blend DST_COLOR/ZERO ADD",
         .att = {
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = 0xf,
         },
         .expect_translucent = true,
      },
      {
         .name = "blend SRC_ALPHA_SATURATE/ZERO ADD",
         .att = {
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = 0xf,
         },
         .expect_translucent = true,
      },
      {
         .name = "blend ONE/ZERO REVERSE_SUBTRACT",
         .att = {
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
            .colorBlendOp = VK_BLEND_OP_REVERSE_SUBTRACT,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = 0xf,
         },
         .expect_translucent = true,
      },
      {
         .name = "blend ONE/ZERO MIN",
         .att = {
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
            .colorBlendOp = VK_BLEND_OP_MIN,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = 0xf,
         },
         .expect_translucent = true,
      },
      {
         .name = "partial write mask",
         .att = {
            .blendEnable = VK_FALSE,
            .colorWriteMask = 0x7,
         },
         .expect_translucent = true,
      },
   };

   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      VkPipelineColorBlendStateCreateInfo cb_state = *gp_ci->pColorBlendState;
      cb_state.pAttachments = &cases[i].att;
      VkGraphicsPipelineCreateInfo pipe_ci = *gp_ci;
      pipe_ci.pColorBlendState = &cb_state;

      VkPipeline pipe = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipe_ci,
                                         NULL, &pipe) == VK_SUCCESS);
      struct pvr_volcanic_pipeline *pvr_pipe = pvr_volcanic_pipeline_from_handle(pipe);
      if (pvr_pipe->graphics.is_translucent != cases[i].expect_translucent) {
         fprintf(stderr, "FAIL opaque_blend_hsr %s (hsr=%d got=%d exp=%d)\n",
                 cases[i].name, hsr_enabled,
                 pvr_pipe->graphics.is_translucent, cases[i].expect_translucent);
         assert(false);
      }

      VkCommandBuffer cmd = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cmd) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cmd, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      p_vkCmdDraw(cmd, 3, 1, 0, 0);
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

      struct pvr_volcanic_cmd_buffer *drv = pvr_volcanic_cmd_buffer_from_handle(cmd);
      struct pvr_volcanic_sub_cmd *sub =
         list_first_entry(&drv->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      struct VOLCANIC_TA_STATE_ISPA ispa =
         pvr_csb_unpack(&sub->last_ppp_words[2], TA_STATE_ISPA);
      const uint32_t exp_pass = cases[i].expect_translucent
                                   ? VOLCANIC_TA_PASSTYPE_TRANSLUCENT
                                   : VOLCANIC_TA_PASSTYPE_OPAQUE;
      assert(ispa.passtype == exp_pass);

      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cmd);
      p_vkDestroyPipeline(device, pipe, NULL);
   }
}

static void check_mrt_partial_write_bgnd_clear(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   const VkCommandBufferAllocateInfo *cb_alloc,
   const VkGraphicsPipelineCreateInfo *gp_ci)
{
   PFN_vkCreateRenderPass p_vkCreateRenderPass =
      (PFN_vkCreateRenderPass)p_vkGetDeviceProcAddr(device, "vkCreateRenderPass");
   PFN_vkDestroyRenderPass p_vkDestroyRenderPass =
      (PFN_vkDestroyRenderPass)p_vkGetDeviceProcAddr(device, "vkDestroyRenderPass");
   PFN_vkCreateFramebuffer p_vkCreateFramebuffer =
      (PFN_vkCreateFramebuffer)p_vkGetDeviceProcAddr(device, "vkCreateFramebuffer");
   PFN_vkDestroyFramebuffer p_vkDestroyFramebuffer =
      (PFN_vkDestroyFramebuffer)p_vkGetDeviceProcAddr(device, "vkDestroyFramebuffer");
   PFN_vkCreateImageView p_vkCreateImageView =
      (PFN_vkCreateImageView)p_vkGetDeviceProcAddr(device, "vkCreateImageView");
   PFN_vkDestroyImageView p_vkDestroyImageView =
      (PFN_vkDestroyImageView)p_vkGetDeviceProcAddr(device, "vkDestroyImageView");
   PFN_vkDestroyImage p_vkDestroyImage =
      (PFN_vkDestroyImage)p_vkGetDeviceProcAddr(device, "vkDestroyImage");
   PFN_vkUnmapMemory p_vkUnmapMemory =
      (PFN_vkUnmapMemory)p_vkGetDeviceProcAddr(device, "vkUnmapMemory");
   PFN_vkFreeMemory p_vkFreeMemory =
      (PFN_vkFreeMemory)p_vkGetDeviceProcAddr(device, "vkFreeMemory");
   PFN_vkCreateGraphicsPipelines p_vkCreateGraphicsPipelines =
      (PFN_vkCreateGraphicsPipelines)p_vkGetDeviceProcAddr(device, "vkCreateGraphicsPipelines");
   PFN_vkDestroyPipeline p_vkDestroyPipeline =
      (PFN_vkDestroyPipeline)p_vkGetDeviceProcAddr(device, "vkDestroyPipeline");
   PFN_vkAllocateCommandBuffers p_vkAllocateCommandBuffers =
      (PFN_vkAllocateCommandBuffers)p_vkGetDeviceProcAddr(device, "vkAllocateCommandBuffers");
   PFN_vkFreeCommandBuffers p_vkFreeCommandBuffers =
      (PFN_vkFreeCommandBuffers)p_vkGetDeviceProcAddr(device, "vkFreeCommandBuffers");
   PFN_vkBeginCommandBuffer p_vkBeginCommandBuffer =
      (PFN_vkBeginCommandBuffer)p_vkGetDeviceProcAddr(device, "vkBeginCommandBuffer");
   PFN_vkEndCommandBuffer p_vkEndCommandBuffer =
      (PFN_vkEndCommandBuffer)p_vkGetDeviceProcAddr(device, "vkEndCommandBuffer");
   PFN_vkCmdBeginRenderPass p_vkCmdBeginRenderPass =
      (PFN_vkCmdBeginRenderPass)p_vkGetDeviceProcAddr(device, "vkCmdBeginRenderPass");
   PFN_vkCmdEndRenderPass p_vkCmdEndRenderPass =
      (PFN_vkCmdEndRenderPass)p_vkGetDeviceProcAddr(device, "vkCmdEndRenderPass");
   PFN_vkCmdBindPipeline p_vkCmdBindPipeline =
      (PFN_vkCmdBindPipeline)p_vkGetDeviceProcAddr(device, "vkCmdBindPipeline");
   PFN_vkCmdDraw p_vkCmdDraw =
      (PFN_vkCmdDraw)p_vkGetDeviceProcAddr(device, "vkCmdDraw");

   struct transfer_test_image imgs[2];
   VkImageView views[2];
   for (unsigned a = 0U; a < 2U; a++) {
      imgs[a] = make_test_image(p_vkGetDeviceProcAddr, device,
                                VK_FORMAT_R8G8B8A8_UNORM,
                                (VkExtent3D){ 32, 32, 1 }, 1, 1,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      const VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = imgs[a].image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
      assert(p_vkCreateImageView(device, &ivci, NULL, &views[a]) == VK_SUCCESS);
   }

   static const struct {
      const char *name;
      unsigned rt_count;
      uint32_t cwm[2];
      uint8_t expect_fs_mask;
      bool expect_bgnd_fallback;
   } cases[] = {
      { "1rt_cwm_all",   1U, { 0xfU, 0x0U }, 0x1U, false },
      { "1rt_cwm_zero",  1U, { 0x0U, 0x0U }, 0x0U, false },
      { "2rt_cwm_zero",  2U, { 0x0U, 0x0U }, 0x0U, false },
      { "2rt_cwm_r1_0",  2U, { 0xfU, 0x0U }, 0x1U, true  },
      { "2rt_fs_omit_1", 2U, { 0xfU, 0xfU }, 0x1U, true  },
   };

   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   const VkClearValue clears[2] = {
      { .color.float32 = { 0.25f, 0.25f, 0.75f, 0.75f } },
      { .color.float32 = { 0.75f, 0.25f, 0.25f, 0.75f } },
   };

   for (unsigned i = 0U; i < ARRAY_SIZE(cases); i++) {
      const unsigned nrt = cases[i].rt_count;
      VkAttachmentDescription atts[2];
      VkAttachmentReference refs[2];
      VkPipelineColorBlendAttachmentState cba[2];
      for (unsigned a = 0U; a < nrt; a++) {
         atts[a] = (VkAttachmentDescription){
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         };
         refs[a] = (VkAttachmentReference){
            .attachment = a,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         };
         cba[a] = (VkPipelineColorBlendAttachmentState){
            .blendEnable = VK_FALSE,
            .colorWriteMask = cases[i].cwm[a],
         };
      }
      const VkSubpassDescription sp = {
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = nrt,
         .pColorAttachments = refs,
      };
      const VkRenderPassCreateInfo rpci = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = nrt,
         .pAttachments = atts,
         .subpassCount = 1,
         .pSubpasses = &sp,
      };
      VkRenderPass rp = VK_NULL_HANDLE;
      assert(p_vkCreateRenderPass(device, &rpci, NULL, &rp) == VK_SUCCESS);
      const VkFramebufferCreateInfo fbci = {
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = rp,
         .attachmentCount = nrt,
         .pAttachments = views,
         .width = 32,
         .height = 32,
         .layers = 1,
      };
      VkFramebuffer fb = VK_NULL_HANDLE;
      assert(p_vkCreateFramebuffer(device, &fbci, NULL, &fb) == VK_SUCCESS);

      VkPipelineColorBlendStateCreateInfo cb = *gp_ci->pColorBlendState;
      cb.attachmentCount = nrt;
      cb.pAttachments = cba;
      VkGraphicsPipelineCreateInfo pci = *gp_ci;
      pci.renderPass = rp;
      pci.subpass = 0;
      pci.pColorBlendState = &cb;
      VkPipeline pipe = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pci, NULL,
                                         &pipe) == VK_SUCCESS);
      struct pvr_volcanic_pipeline *pvr_pipe = pvr_volcanic_pipeline_from_handle(pipe);
      assert(pvr_pipe->graphics.fs_color_write_mask == cases[i].expect_fs_mask);

      VkCommandBuffer cmd = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cmd) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
      const VkRenderPassBeginInfo rpbi = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp,
         .framebuffer = fb,
         .renderArea = { { 0, 0 }, { 32, 32 } },
         .clearValueCount = nrt,
         .pClearValues = clears,
      };
      p_vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      p_vkCmdDraw(cmd, 3, 1, 0, 0);
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

      struct pvr_volcanic_cmd_buffer *drv = pvr_volcanic_cmd_buffer_from_handle(cmd);
      struct pvr_volcanic_sub_cmd *sub =
         list_first_entry(&drv->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      if (cases[i].expect_bgnd_fallback) {
         assert(!sub->hw_color_clear_active);
         assert(sub->needs_bgnd_color_clear);
         assert(sub->bgnd_usc_dwords > 0U && sub->pds_bgnd[0] != 0ULL);
         assert(pco_volcanic_validate_binary(sub->bgnd_usc_words,
                                             sub->bgnd_usc_dwords, NULL));
         for (unsigned w = 0U; w < ARRAY_SIZE(sub->usc_clear_register); w++)
            assert(sub->usc_clear_register[w] == 0U);
      } else {
         assert(sub->hw_color_clear_active);
         assert(!sub->needs_bgnd_color_clear);
         assert(sub->bgnd_usc_dwords == 0U && sub->pds_bgnd[0] == 0ULL);
      }

      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cmd);
      p_vkDestroyPipeline(device, pipe, NULL);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, rp, NULL);
   }

   for (unsigned a = 0U; a < 2U; a++) {
      p_vkDestroyImageView(device, views[a], NULL);
      p_vkUnmapMemory(device, imgs[a].memory);
      p_vkDestroyImage(device, imgs[a].image, NULL);
      p_vkFreeMemory(device, imgs[a].memory, NULL);
   }
}

static PFN_vkGetInstanceProcAddr g_cwe_gipa;
static VkInstance g_cwe_instance;
static VkPhysicalDevice g_cwe_pdev;

static void check_color_write_enable(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   const VkCommandBufferAllocateInfo *cb_alloc,
   const VkGraphicsPipelineCreateInfo *gp_ci)
{
   VkInstance instance = g_cwe_instance;
   VkPhysicalDevice pdev = g_cwe_pdev;
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkCreatePipelineCache);
   LOAD_DEV(vkDestroyPipelineCache);
   LOAD_DEV(vkGetPipelineCacheData);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdSetColorWriteEnableEXT);

   struct transfer_test_image imgs[2];
   VkImageView views[2];
   VkAttachmentDescription atts[2];
   VkAttachmentReference refs[2];
   VkPipelineColorBlendAttachmentState cba[2];
   for (unsigned a = 0U; a < 2U; a++) {
      imgs[a] = make_test_image(p_vkGetDeviceProcAddr, device,
                                VK_FORMAT_R8G8B8A8_UNORM,
                                (VkExtent3D){ 32, 32, 1 }, 1, 1,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      const VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = imgs[a].image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
      assert(p_vkCreateImageView(device, &ivci, NULL, &views[a]) == VK_SUCCESS);
      atts[a] = (VkAttachmentDescription){
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      };
      refs[a] = (VkAttachmentReference){
         .attachment = a,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      };
      cba[a] = (VkPipelineColorBlendAttachmentState){
         .blendEnable = VK_FALSE,
         .colorWriteMask = 0xfU,
      };
   }
   const VkSubpassDescription sp = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 2,
      .pColorAttachments = refs,
   };
   const VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2,
      .pAttachments = atts,
      .subpassCount = 1,
      .pSubpasses = &sp,
   };
   VkRenderPass rp = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &rpci, NULL, &rp) == VK_SUCCESS);
   const VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp,
      .attachmentCount = 2,
      .pAttachments = views,
      .width = 32,
      .height = 32,
      .layers = 1,
   };
   VkFramebuffer fb = VK_NULL_HANDLE;
   assert(p_vkCreateFramebuffer(device, &fbci, NULL, &fb) == VK_SUCCESS);

   VkPipelineCache cache = VK_NULL_HANDLE;
   const VkPipelineCacheCreateInfo pcci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   assert(p_vkCreatePipelineCache(device, &pcci, NULL, &cache) == VK_SUCCESS);

   VkPipelineColorBlendStateCreateInfo cb = *gp_ci->pColorBlendState;
   cb.attachmentCount = 2;
   cb.pAttachments = cba;

   /* 1. Default non-dynamic pipeline. */
   VkGraphicsPipelineCreateInfo pci = *gp_ci;
   pci.renderPass = rp;
   pci.subpass = 0;
   pci.pColorBlendState = &cb;
   VkPipeline def_pipe = VK_NULL_HANDLE;
   assert(p_vkCreateGraphicsPipelines(device, cache, 1, &pci, NULL,
                                      &def_pipe) == VK_SUCCESS);
   struct pvr_volcanic_pipeline *pdef = pvr_volcanic_pipeline_from_handle(def_pipe);
   assert(!pdef->graphics.dynamic_color_write_enable);
   assert(pdef->graphics.color_write_enables == 0xffU);
   assert(!pdef->graphics.is_translucent);
   size_t cache_sz_def = 0, cache_sz_dyn = 0;
   assert(p_vkGetPipelineCacheData(device, cache, &cache_sz_def, NULL) == VK_SUCCESS);

   /* 2. Dynamic CWE pipeline: must NOT hit default pipeline's cache entry. */
   const VkDynamicState dyn_cwe = VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT;
   const VkPipelineDynamicStateCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &dyn_cwe,
   };
   VkGraphicsPipelineCreateInfo dyn_pci = pci;
   dyn_pci.pDynamicState = &dyn_ci;
   VkPipeline dyn_pipe = VK_NULL_HANDLE;
   assert(p_vkCreateGraphicsPipelines(device, cache, 1, &dyn_pci, NULL,
                                      &dyn_pipe) == VK_SUCCESS);
   assert(p_vkGetPipelineCacheData(device, cache, &cache_sz_dyn, NULL) == VK_SUCCESS);
   assert(cache_sz_dyn > cache_sz_def);
   struct pvr_volcanic_pipeline *pdyn = pvr_volcanic_pipeline_from_handle(dyn_pipe);
   assert(pdyn->graphics.dynamic_color_write_enable);
   assert(pdyn->graphics.fs_meta_count == 1U);
   assert(pdyn->graphics.is_translucent);
   assert(pdyn->graphics.fs_binary_size != pdef->graphics.fs_binary_size);

   /* Re-create from cache with FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT. */
   VkPipeline dyn_hit = VK_NULL_HANDLE;
   dyn_pci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   assert(p_vkCreateGraphicsPipelines(device, cache, 1, &dyn_pci, NULL,
                                      &dyn_hit) == VK_SUCCESS);
   struct pvr_volcanic_pipeline *phit = pvr_volcanic_pipeline_from_handle(dyn_hit);
   assert(phit->graphics.dynamic_color_write_enable);
   assert(phit->graphics.fs_meta_count == 1U);
   assert(phit->graphics.is_translucent);

   /* 3. Mid-pass dynamic toggles emit distinct fs_meta words in fs_desc_tmpl. */
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   const VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp,
      .framebuffer = fb,
      .renderArea = { { 0, 0 }, { 32, 32 } },
   };
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cmd) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe);
   const VkBool32 cwe_tt[2] = { VK_TRUE, VK_TRUE };
   const VkBool32 cwe_tf[2] = { VK_TRUE, VK_FALSE };
   const VkBool32 cwe_ff[2] = { VK_FALSE, VK_FALSE };
   p_vkCmdSetColorWriteEnableEXT(cmd, 2, cwe_tt);
   p_vkCmdDraw(cmd, 3, 1, 0, 0);
   p_vkCmdSetColorWriteEnableEXT(cmd, 2, cwe_tf);
   p_vkCmdDraw(cmd, 3, 1, 0, 0);
   p_vkCmdSetColorWriteEnableEXT(cmd, 2, cwe_ff);
   p_vkCmdDraw(cmd, 3, 1, 0, 0);
   p_vkCmdEndRenderPass(cmd);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

   struct pvr_volcanic_cmd_buffer *drv = pvr_volcanic_cmd_buffer_from_handle(cmd);
   assert(drv->caches != NULL);
   const uint32_t meta_off = pdyn->graphics.fs_meta_start;
   uint32_t seen_cwe_bits = 0U;
   for (unsigned i = 0U; i < ARRAY_SIZE(drv->caches->fs_desc_tmpl); i++) {
      const struct pvr_volcanic_stage_desc_template *t =
         &drv->caches->fs_desc_tmpl[i];
      if (t->valid_gen == drv->cache_gen && t->pipe == pdyn && t->words) {
         const uint32_t cwe_val =
            (t->words[meta_off] >> PVR_FS_META_COLOR_WRITE_ENABLE_OFFSET) & 0xffU;
         const uint32_t tmpl_cwe =
            (t->fs_meta >> PVR_FS_META_COLOR_WRITE_ENABLE_OFFSET) & 0xffU;
         assert(cwe_val == tmpl_cwe);
         seen_cwe_bits |= BITFIELD_BIT(cwe_val);
      }
   }
   assert((seen_cwe_bits & BITFIELD_BIT(0x03U)) != 0U);
   assert((seen_cwe_bits & BITFIELD_BIT(0x01U)) != 0U);
   assert((seen_cwe_bits & BITFIELD_BIT(0x00U)) != 0U);
   p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cmd);

   /* 4. Static VkPipelineColorWriteCreateInfoEXT ({false, true}). */
   const VkBool32 static_cwe[2] = { VK_FALSE, VK_TRUE };
   const VkPipelineColorWriteCreateInfoEXT cwe_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT,
      .attachmentCount = 2,
      .pColorWriteEnables = static_cwe,
   };
   VkPipelineColorBlendStateCreateInfo static_cb = cb;
   static_cb.pNext = &cwe_ci;
   VkGraphicsPipelineCreateInfo static_pci = pci;
   static_pci.pColorBlendState = &static_cb;
   VkPipeline static_pipe = VK_NULL_HANDLE;
   assert(p_vkCreateGraphicsPipelines(device, cache, 1, &static_pci, NULL,
                                      &static_pipe) == VK_SUCCESS);
   struct pvr_volcanic_pipeline *pstat = pvr_volcanic_pipeline_from_handle(static_pipe);
   assert(!pstat->graphics.dynamic_color_write_enable);
   assert(pstat->graphics.color_write_enables == 0xfeU);
   assert(pstat->graphics.fs_meta_count == 1U);
   assert(pstat->graphics.is_translucent);

   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cmd) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, static_pipe);
   p_vkCmdDraw(cmd, 3, 1, 0, 0);
   p_vkCmdEndRenderPass(cmd);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
   drv = pvr_volcanic_cmd_buffer_from_handle(cmd);
   bool saw_static_02 = false;
   for (unsigned i = 0U; i < ARRAY_SIZE(drv->caches->fs_desc_tmpl); i++) {
      const struct pvr_volcanic_stage_desc_template *t =
         &drv->caches->fs_desc_tmpl[i];
      if (t->valid_gen == drv->cache_gen && t->pipe == pstat && t->words) {
         const uint32_t cwe_val =
            (t->words[pstat->graphics.fs_meta_start] >>
             PVR_FS_META_COLOR_WRITE_ENABLE_OFFSET) & 0xffU;
         assert(cwe_val == 0x02U);
         saw_static_02 = true;
      }
   }
   assert(saw_static_02);
   p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cmd);

   p_vkDestroyPipeline(device, static_pipe, NULL);
   p_vkDestroyPipeline(device, dyn_hit, NULL);
   p_vkDestroyPipeline(device, dyn_pipe, NULL);
   p_vkDestroyPipeline(device, def_pipe, NULL);
   p_vkDestroyPipelineCache(device, cache, NULL);
   p_vkDestroyFramebuffer(device, fb, NULL);
   p_vkDestroyRenderPass(device, rp, NULL);
   for (unsigned a = 0U; a < 2U; a++) {
      p_vkDestroyImageView(device, views[a], NULL);
      p_vkUnmapMemory(device, imgs[a].memory);
      p_vkDestroyImage(device, imgs[a].image, NULL);
      p_vkFreeMemory(device, imgs[a].memory, NULL);
   }

   /* 5. GPL fast-link epilogue path & epilogue cache key differentiation. */
   PFN_vkGetInstanceProcAddr gipa = g_cwe_gipa;
   assert(gipa && instance && pdev);
   PFN_vkCreateDevice p_vkCreateDevice =
      (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
   assert(p_vkCreateDevice);
   const float qp = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &qp,
   };
   const char *gpl_exts[] = {
      VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME,
      VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
      VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME,
   };
   const VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
      .graphicsPipelineLibrary = VK_TRUE,
   };
   const VkPhysicalDeviceColorWriteEnableFeaturesEXT cwe_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT,
      .pNext = (void *)&gpl_feat,
      .colorWriteEnable = VK_TRUE,
   };
   const VkDeviceCreateInfo gpl_dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &cwe_feat,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(gpl_exts),
      .ppEnabledExtensionNames = gpl_exts,
   };
   VkDevice gdev = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &gpl_dci, NULL, &gdev) == VK_SUCCESS);
   PFN_vkGetDeviceProcAddr gdpa =
      (PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
   PFN_vkDestroyDevice g_vkDestroyDevice =
      (PFN_vkDestroyDevice)gdpa(gdev, "vkDestroyDevice");
   PFN_vkCreatePipelineLayout g_vkCreatePipelineLayout =
      (PFN_vkCreatePipelineLayout)gdpa(gdev, "vkCreatePipelineLayout");
   PFN_vkDestroyPipelineLayout g_vkDestroyPipelineLayout =
      (PFN_vkDestroyPipelineLayout)gdpa(gdev, "vkDestroyPipelineLayout");
   PFN_vkCreateShaderModule g_vkCreateShaderModule =
      (PFN_vkCreateShaderModule)gdpa(gdev, "vkCreateShaderModule");
   PFN_vkDestroyShaderModule g_vkDestroyShaderModule =
      (PFN_vkDestroyShaderModule)gdpa(gdev, "vkDestroyShaderModule");
   PFN_vkCreateRenderPass g_vkCreateRenderPass =
      (PFN_vkCreateRenderPass)gdpa(gdev, "vkCreateRenderPass");
   PFN_vkDestroyRenderPass g_vkDestroyRenderPass =
      (PFN_vkDestroyRenderPass)gdpa(gdev, "vkDestroyRenderPass");
   PFN_vkCreatePipelineCache g_vkCreatePipelineCache =
      (PFN_vkCreatePipelineCache)gdpa(gdev, "vkCreatePipelineCache");
   PFN_vkDestroyPipelineCache g_vkDestroyPipelineCache =
      (PFN_vkDestroyPipelineCache)gdpa(gdev, "vkDestroyPipelineCache");
   PFN_vkGetPipelineCacheData g_vkGetPipelineCacheData =
      (PFN_vkGetPipelineCacheData)gdpa(gdev, "vkGetPipelineCacheData");
   PFN_vkCreateGraphicsPipelines g_vkCreateGraphicsPipelines =
      (PFN_vkCreateGraphicsPipelines)gdpa(gdev, "vkCreateGraphicsPipelines");
   PFN_vkDestroyPipeline g_vkDestroyPipeline =
      (PFN_vkDestroyPipeline)gdpa(gdev, "vkDestroyPipeline");

   VkPipelineLayout glayout = VK_NULL_HANDLE;
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   assert(g_vkCreatePipelineLayout(gdev, &plci, NULL, &glayout) == VK_SUCCESS);
   VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
   const VkShaderModuleCreateInfo vs_mci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(vert_spv),
      .pCode = vert_spv,
   };
   const VkShaderModuleCreateInfo fs_mci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(frag_spv),
      .pCode = frag_spv,
   };
   assert(g_vkCreateShaderModule(gdev, &vs_mci, NULL, &vs_mod) == VK_SUCCESS);
   assert(g_vkCreateShaderModule(gdev, &fs_mci, NULL, &fs_mod) == VK_SUCCESS);
   VkRenderPass grp = VK_NULL_HANDLE;
   assert(g_vkCreateRenderPass(gdev, &rpci, NULL, &grp) == VK_SUCCESS);
   VkPipelineCache gcache = VK_NULL_HANDLE;
   assert(g_vkCreatePipelineCache(gdev, &pcci, NULL, &gcache) == VK_SUCCESS);

   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport vp = { 0, 0, 32, 32, 0, 1 };
   const VkRect2D sc = { { 0, 0 }, { 32, 32 } };
   const VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &vp,
      .scissorCount = 1, .pScissors = &sc,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineShaderStageCreateInfo vs_st = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main",
   };
   const VkPipelineShaderStageCreateInfo fs_st = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_mod, .pName = "main",
   };

   const VkGraphicsPipelineLibraryCreateInfoEXT vi_lib_ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
   };
   const VkGraphicsPipelineLibraryCreateInfoEXT pr_lib_ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
   };
   const VkGraphicsPipelineLibraryCreateInfoEXT fs_lib_ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
   };
   const VkGraphicsPipelineLibraryCreateInfoEXT fo_lib_ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
      .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
   };
   VkPipeline libs[5] = { 0 };
   const VkGraphicsPipelineCreateInfo vi_pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &vi_lib_ci,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
   };
   const VkGraphicsPipelineCreateInfo pr_pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &pr_lib_ci,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .stageCount = 1, .pStages = &vs_st,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .layout = glayout, .renderPass = grp,
   };
   const VkGraphicsPipelineCreateInfo fs_pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &fs_lib_ci,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .stageCount = 1, .pStages = &fs_st,
      .pMultisampleState = &ms,
      .layout = glayout, .renderPass = grp,
   };
   const VkGraphicsPipelineCreateInfo fo_def_pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &fo_lib_ci,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .pColorBlendState = &cb,
      .pMultisampleState = &ms,
      .renderPass = grp,
   };
   const VkGraphicsPipelineCreateInfo fo_cwe_pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &fo_lib_ci,
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .pColorBlendState = &cb,
      .pMultisampleState = &ms,
      .pDynamicState = &dyn_ci,
      .renderPass = grp,
   };
   assert(g_vkCreateGraphicsPipelines(gdev, gcache, 1, &vi_pci, NULL, &libs[0]) == VK_SUCCESS);
   assert(g_vkCreateGraphicsPipelines(gdev, gcache, 1, &pr_pci, NULL, &libs[1]) == VK_SUCCESS);
   assert(g_vkCreateGraphicsPipelines(gdev, gcache, 1, &fs_pci, NULL, &libs[2]) == VK_SUCCESS);
   assert(g_vkCreateGraphicsPipelines(gdev, gcache, 1, &fo_def_pci, NULL, &libs[3]) == VK_SUCCESS);
   assert(g_vkCreateGraphicsPipelines(gdev, gcache, 1, &fo_cwe_pci, NULL, &libs[4]) == VK_SUCCESS);

   VkPipeline def_set[4] = { libs[0], libs[1], libs[2], libs[3] };
   VkPipeline cwe_set[4] = { libs[0], libs[1], libs[2], libs[4] };
   const VkPipelineLibraryCreateInfoKHR lci_def = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 4, .pLibraries = def_set,
   };
   const VkPipelineLibraryCreateInfoKHR lci_cwe = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 4, .pLibraries = cwe_set,
   };
   const VkGraphicsPipelineCreateInfo link_def_pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &lci_def, .layout = glayout, .renderPass = grp,
   };
   const VkGraphicsPipelineCreateInfo link_cwe_pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &lci_cwe, .layout = glayout, .renderPass = grp,
   };
   VkPipeline gpl_def = VK_NULL_HANDLE, gpl_cwe = VK_NULL_HANDLE;
   assert(g_vkCreateGraphicsPipelines(gdev, gcache, 1, &link_def_pci, NULL, &gpl_def) == VK_SUCCESS);
   size_t gpl_cache_sz_def = 0, gpl_cache_sz_cwe = 0;
   assert(g_vkGetPipelineCacheData(gdev, gcache, &gpl_cache_sz_def, NULL) == VK_SUCCESS);
   assert(g_vkCreateGraphicsPipelines(gdev, gcache, 1, &link_cwe_pci, NULL, &gpl_cwe) == VK_SUCCESS);
   assert(g_vkGetPipelineCacheData(gdev, gcache, &gpl_cache_sz_cwe, NULL) == VK_SUCCESS);
   assert(gpl_cache_sz_cwe > gpl_cache_sz_def);

   struct pvr_volcanic_pipeline *pgdef = pvr_volcanic_pipeline_from_handle(gpl_def);
   struct pvr_volcanic_pipeline *pgcwe = pvr_volcanic_pipeline_from_handle(gpl_cwe);
   assert(!pgdef->graphics.dynamic_color_write_enable);
   assert(!pgdef->graphics.is_translucent);
   assert(pgcwe->graphics.dynamic_color_write_enable);
   assert(pgcwe->graphics.fs_meta_count == 1U);
   assert(pgcwe->graphics.is_translucent);

   g_vkDestroyPipeline(gdev, gpl_cwe, NULL);
   g_vkDestroyPipeline(gdev, gpl_def, NULL);
   for (unsigned i = 0U; i < ARRAY_SIZE(libs); i++)
      g_vkDestroyPipeline(gdev, libs[i], NULL);
   g_vkDestroyPipelineCache(gdev, gcache, NULL);
   g_vkDestroyRenderPass(gdev, grp, NULL);
   g_vkDestroyShaderModule(gdev, fs_mod, NULL);
   g_vkDestroyShaderModule(gdev, vs_mod, NULL);
   g_vkDestroyPipelineLayout(gdev, glayout, NULL);
   g_vkDestroyDevice(gdev, NULL);
}

static const uint32_t *uploaded_words(struct pvr_volcanic_cmd_buffer *cmd,
                                      pvr_dev_addr_t addr, unsigned count);

static void check_async_gpu_transfer_and_pipelining(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   const VkCommandBufferAllocateInfo *cb_alloc,
   const VkRenderPassBeginInfo *rp_begin,
   const VkGraphicsPipelineCreateInfo *gp_ci,
   VkPipeline gfx_pipe,
   VkBuffer buf,
   VkDeviceMemory buf_mem)
{
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkResetCommandBuffer);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdCopyBuffer);
   LOAD_DEV(vkCmdFillBuffer);
   LOAD_DEV(vkCmdUpdateBuffer);
   LOAD_DEV(vkCmdCopyBufferToImage);
   LOAD_DEV(vkCmdCopyImageToBuffer);
   LOAD_DEV(vkCmdCopyImage);
   LOAD_DEV(vkCmdClearColorImage);
   LOAD_DEV(vkCmdClearDepthStencilImage);
   LOAD_DEV(vkCmdBlitImage);
   LOAD_DEV(vkCmdPipelineBarrier);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBeginRendering);
   LOAD_DEV(vkCmdEndRendering);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkCreateSemaphore);
   LOAD_DEV(vkDestroySemaphore);
   LOAD_DEV(vkCreateFence);
   LOAD_DEV(vkDestroyFence);
   LOAD_DEV(vkWaitForFences);
   LOAD_DEV(vkResetFences);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkFreeMemory);

   struct pvr_queue *pvr_q = pvr_queue_from_handle(queue);
   struct pvr_device *pvr_dev = pvr_q->device;

   /* 1. Default mode enables async GPU transfers and caches all 7 programs. */
   assert(!pvr_dev->volcanic.cpu_transfer);
   for (unsigned i = 0U; i < PVR_VOLCANIC_XFER_PROG_COUNT; i++) {
      assert(pvr_dev->volcanic.xfer_progs[i].usc_bo != NULL);
      assert(pvr_dev->volcanic.xfer_progs[i].pds_primary.pvr_bo != NULL);
      assert(pvr_dev->volcanic.xfer_progs[i].usc_temps > 0U);
   }

   /* 2. Record GPU transfer ops covering 16B/4B/1B copies, fill, update,
    *    1D-contiguous & 3D-strided buffer<->image copies, and linear image copy.
    */
   const VkImageUsageFlags xfer_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   struct transfer_test_image img_a =
      make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_R8G8B8A8_UNORM,
                      (VkExtent3D){ 16, 8, 1 }, 1, 2, xfer_usage);
   struct transfer_test_image img_b =
      make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_R8G8B8A8_UNORM,
                      (VkExtent3D){ 16, 8, 1 }, 1, 2,
                      xfer_usage | VK_IMAGE_USAGE_STORAGE_BIT);

   VkCommandBuffer gpu_cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &gpu_cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   FILE *cdm_log = tmpfile();
   assert(cdm_log != NULL);
   fflush(stderr);
   int saved_err = dup(STDERR_FILENO);
   assert(saved_err >= 0 && dup2(fileno(cdm_log), STDERR_FILENO) >= 0);
   assert(p_vkBeginCommandBuffer(gpu_cb, &begin) == VK_SUCCESS);

   const VkBufferCopy copies[3] = {
      { .srcOffset = 0, .dstOffset = 256, .size = 128 },   /* 16B burst */
      { .srcOffset = 4, .dstOffset = 516, .size = 20 },    /* 4B burst */
      { .srcOffset = 1, .dstOffset = 603, .size = 19 },    /* 1B burst */
   };
   p_vkCmdCopyBuffer(gpu_cb, buf, buf, 3, copies);
   p_vkCmdFillBuffer(gpu_cb, buf, 1024, 256, 0xdeadbeefU);
   uint32_t upd[16];
   for (unsigned i = 0; i < ARRAY_SIZE(upd); i++)
      upd[i] = 0x11220000U + i;
   p_vkCmdUpdateBuffer(gpu_cb, buf, 1536, sizeof(upd), upd);

   /* 1D contiguous fast-path (row length == image pitch in texels, 1 layer). */
   const struct pvr_image *pvr_img_a = pvr_image_from_handle(img_a.image);
   const uint32_t pitch_texels =
      (uint32_t)(pvr_img_a->planes[0].mip_levels[0].pitch / 4U);
   const VkBufferImageCopy b2i_1d = {
      .bufferOffset = 0,
      .bufferRowLength = pitch_texels,
      .bufferImageHeight = 8,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { 16, 4, 1 },
   };
   p_vkCmdCopyBufferToImage(gpu_cb, buf, img_a.image,
                            VK_IMAGE_LAYOUT_GENERAL, 1, &b2i_1d);

   /* 3D strided multi-layer buffer<->image copy. */
   const VkBufferImageCopy b2i_3d = {
      .bufferOffset = 64,
      .bufferRowLength = 20,
      .bufferImageHeight = 10,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2 },
      .imageOffset = { 2, 1, 0 },
      .imageExtent = { 6, 4, 1 },
   };
   p_vkCmdCopyBufferToImage(gpu_cb, buf, img_a.image,
                            VK_IMAGE_LAYOUT_GENERAL, 1, &b2i_3d);
   p_vkCmdCopyImageToBuffer(gpu_cb, img_a.image, VK_IMAGE_LAYOUT_GENERAL,
                            buf, 1, &b2i_3d);

   /* Linear 2D multi-layer image->image copy. */
   const VkImageCopy i2i = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2 },
      .srcOffset = { 1, 1, 0 },
      .dstOffset = { 2, 2, 0 },
      .extent = { 6, 4, 1 },
   };
   p_vkCmdCopyImage(gpu_cb, img_a.image, VK_IMAGE_LAYOUT_GENERAL,
                    img_b.image, VK_IMAGE_LAYOUT_GENERAL, 1, &i2i);
   assert(p_vkEndCommandBuffer(gpu_cb) == VK_SUCCESS);

   struct pvr_volcanic_cmd_buffer *drv_gpu_cb =
      pvr_volcanic_cmd_buffer_from_handle(gpu_cb);
   assert(list_is_empty(&drv_gpu_cb->bo_list));
   uint32_t gpu_dispatches = 0U;
   list_for_each_entry (struct pvr_volcanic_sub_cmd, sc, &drv_gpu_cb->sub_cmds, link) {
      assert(sc->type == PVR_SUB_CMD_TYPE_COMPUTE);
      assert(!sc->writes_external_bo);
      gpu_dispatches += sc->dispatch_count;
   }
   assert(gpu_dispatches >= 9U);

   /* Submit GPU transfer CB with PVR_DEBUG=cs and verify cached PDS reuse. */
   const VkSubmitInfo gpu_si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &gpu_cb,
   };
   assert(p_vkQueueSubmit(queue, 1, &gpu_si, VK_NULL_HANDLE) == VK_SUCCESS);
   fflush(stderr);
   assert(dup2(saved_err, STDERR_FILENO) >= 0);
   close(saved_err);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   rewind(cdm_log);
   char line[2048];
   bool saw_cdm = false;
   bool saw_1d_16 = false, saw_1d_4 = false, saw_1d_1 = false;
   bool saw_fill = false, saw_3d = false;
   char pat_1d_16[48], pat_1d_4[48], pat_1d_1[48], pat_fill[48];
   char pat_3d_16[48], pat_3d_4[48], pat_3d_1[48];
   snprintf(pat_1d_16, sizeof(pat_1d_16), "pds_code_off=0x%" PRIx32,
            pvr_dev->volcanic.xfer_progs[PVR_VOLCANIC_XFER_PROG_COPY_1D_16B].pds_primary.code_offset);
   snprintf(pat_1d_4, sizeof(pat_1d_4), "pds_code_off=0x%" PRIx32,
            pvr_dev->volcanic.xfer_progs[PVR_VOLCANIC_XFER_PROG_COPY_1D_4B].pds_primary.code_offset);
   snprintf(pat_1d_1, sizeof(pat_1d_1), "pds_code_off=0x%" PRIx32,
            pvr_dev->volcanic.xfer_progs[PVR_VOLCANIC_XFER_PROG_COPY_1D_1B].pds_primary.code_offset);
   snprintf(pat_fill, sizeof(pat_fill), "pds_code_off=0x%" PRIx32,
            pvr_dev->volcanic.xfer_progs[PVR_VOLCANIC_XFER_PROG_FILL_1D_4B].pds_primary.code_offset);
   snprintf(pat_3d_16, sizeof(pat_3d_16), "pds_code_off=0x%" PRIx32,
            pvr_dev->volcanic.xfer_progs[PVR_VOLCANIC_XFER_PROG_COPY_3D_16B].pds_primary.code_offset);
   snprintf(pat_3d_4, sizeof(pat_3d_4), "pds_code_off=0x%" PRIx32,
            pvr_dev->volcanic.xfer_progs[PVR_VOLCANIC_XFER_PROG_COPY_3D_4B].pds_primary.code_offset);
   snprintf(pat_3d_1, sizeof(pat_3d_1), "pds_code_off=0x%" PRIx32,
            pvr_dev->volcanic.xfer_progs[PVR_VOLCANIC_XFER_PROG_COPY_3D_1B].pds_primary.code_offset);
   while (fgets(line, sizeof(line), cdm_log)) {
      saw_cdm |= strstr(line, "CDM submit") != NULL;
      saw_1d_16 |= strstr(line, pat_1d_16) != NULL;
      saw_1d_4 |= strstr(line, pat_1d_4) != NULL;
      saw_1d_1 |= strstr(line, pat_1d_1) != NULL;
      saw_fill |= strstr(line, pat_fill) != NULL;
      saw_3d |= strstr(line, pat_3d_16) != NULL ||
                strstr(line, pat_3d_4) != NULL ||
                strstr(line, pat_3d_1) != NULL;
   }
   fclose(cdm_log);
   /* Verify CSF5 uses the MCU memory-flush USC drain program (not NOP). */
   assert(pvr_dev->nop_program.consts != NULL);
   assert(pvr_dev->nop_program.usc != NULL);
   assert(saw_cdm && saw_1d_16 && saw_1d_4 && saw_1d_1 && saw_fill && saw_3d);

   /* 3. Automatic per-region CPU fallback under default GPU mode:
    *    overlapping CopyBuffer, 3D twiddled image, partial D24S8 stencil,
    *    and ClearColorImage + BlitImage must all produce exact bytes.
    */
   void *buf_map = NULL;
   assert(p_vkMapMemory(device, buf_mem, 0, 4096, 0, &buf_map) == VK_SUCCESS);
   uint8_t *bbytes = buf_map;
   memset(bbytes, 0, 4096);
   for (unsigned i = 0; i < 64; i++)
      bbytes[i] = (uint8_t)(0x10U + i);
   for (unsigned i = 0; i < 4 * 3 * 2 * 4; i++)
      bbytes[256 + i] = (uint8_t)(0x40U + (i * 13U));
   for (unsigned i = 0; i < 16; i++)
      bbytes[512 + i] = (uint8_t)(0xa0U + i);

   struct transfer_test_image vol_img =
      make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_R8G8B8A8_UNORM,
                      (VkExtent3D){ 4, 3, 2 }, 1, 1, xfer_usage);
   struct transfer_test_image ds_img =
      make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_D24_UNORM_S8_UINT,
                      (VkExtent3D){ 4, 4, 1 }, 1, 1, xfer_usage);
   struct transfer_test_image clr_img =
      make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_R32G32B32A32_SFLOAT,
                      (VkExtent3D){ 4, 4, 2 }, 1, 1, xfer_usage);

   VkCommandBuffer fb_cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &fb_cb) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(fb_cb, &begin) == VK_SUCCESS);
   const VkBufferCopy overlap = { .srcOffset = 0, .dstOffset = 16, .size = 64 };
   p_vkCmdCopyBuffer(fb_cb, buf, buf, 1, &overlap);

   const VkBufferImageCopy vol_up = {
      .bufferOffset = 256,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { 4, 3, 2 },
   };
   const VkBufferImageCopy vol_dn = {
      .bufferOffset = 1024,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { 4, 3, 2 },
   };
   p_vkCmdCopyBufferToImage(fb_cb, buf, vol_img.image,
                            VK_IMAGE_LAYOUT_GENERAL, 1, &vol_up);
   p_vkCmdCopyImageToBuffer(fb_cb, vol_img.image, VK_IMAGE_LAYOUT_GENERAL,
                            buf, 1, &vol_dn);

   const VkBufferImageCopy st_up = {
      .bufferOffset = 512,
      .imageSubresource = { VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1 },
      .imageExtent = { 4, 4, 1 },
   };
   const VkBufferImageCopy st_dn = {
      .bufferOffset = 1536,
      .imageSubresource = { VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1 },
      .imageExtent = { 4, 4, 1 },
   };
   p_vkCmdCopyBufferToImage(fb_cb, buf, ds_img.image,
                            VK_IMAGE_LAYOUT_GENERAL, 1, &st_up);
   p_vkCmdCopyImageToBuffer(fb_cb, ds_img.image, VK_IMAGE_LAYOUT_GENERAL,
                            buf, 1, &st_dn);

   const VkClearColorValue clr_val = { .float32 = { 1.5f, -2.0f, 3.25f, 4.0f } };
   const VkImageSubresourceRange clr_rng = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
   p_vkCmdClearColorImage(fb_cb, clr_img.image, VK_IMAGE_LAYOUT_GENERAL,
                          &clr_val, 1, &clr_rng);
   assert(p_vkEndCommandBuffer(fb_cb) == VK_SUCCESS);

   struct pvr_volcanic_cmd_buffer *drv_fb_cb =
      pvr_volcanic_cmd_buffer_from_handle(fb_cb);
   bool saw_xfer_fallback = false;
   list_for_each_entry (struct pvr_volcanic_sub_cmd, sc, &drv_fb_cb->sub_cmds, link) {
      assert(sc->type == PVR_SUB_CMD_TYPE_TRANSFER);
      saw_xfer_fallback = true;
   }
   assert(saw_xfer_fallback);

   const VkSubmitInfo fb_si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &fb_cb,
   };
   assert(p_vkQueueSubmit(queue, 1, &fb_si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   for (unsigned i = 0; i < 64; i++)
      assert(bbytes[16 + i] == (uint8_t)(0x10U + i));
   assert(memcmp(bbytes + 256, bbytes + 1024, 4 * 3 * 2 * 4) == 0);
   assert(memcmp(bbytes + 512, bbytes + 1536, 16) == 0);
   const float *clr_px = (const float *)(clr_img.mapped + clr_img.bind_offset);
   assert(clr_px[0] == 1.5f && clr_px[1] == -2.0f &&
          clr_px[2] == 3.25f && clr_px[3] == 4.0f);
   p_vkUnmapMemory(device, buf_mem);

   /* A copy dependency on CSF5 must separate an earlier CDM upload from
    * a copy or overwrite, without splitting independent copies in the new kick.
    */
   for (unsigned test = 0; test < 4; test++) {
      const bool global = test & 1;
      const bool overwrite = test & 2;
      VkCommandBuffer cb;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS);
      struct pvr_volcanic_cmd_buffer *cmd = pvr_volcanic_cmd_buffer_from_handle(cb);
      p_vkCmdCopyBufferToImage(cb, buf, img_a.image, VK_IMAGE_LAYOUT_GENERAL,
                               1, &b2i_3d);
      struct pvr_volcanic_sub_cmd *upload = cmd->current_sub_cmd;
      assert(upload && upload->type == PVR_SUB_CMD_TYPE_COMPUTE);
      if (global) {
         const VkMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = overwrite ? VK_ACCESS_MEMORY_WRITE_BIT
                                       : VK_ACCESS_MEMORY_READ_BIT,
         };
         p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                1, &barrier, 0, NULL, 0, NULL);
      } else {
         const VkImageMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = overwrite ? VK_ACCESS_TRANSFER_WRITE_BIT
                                       : VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = img_a.image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2 },
         };
         p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                0, NULL, 0, NULL, 1, &barrier);
      }
      assert(cmd->current_sub_cmd == upload);
      struct pvr_volcanic_sub_cmd *next = NULL;
      for (unsigned layer = 0; layer < 2; layer++) {
         if (overwrite) {
            VkBufferImageCopy regions[] = { b2i_3d, b2i_3d };
            for (unsigned i = 0; i < ARRAY_SIZE(regions); i++) {
               regions[i].imageSubresource.baseArrayLayer = layer;
               regions[i].imageSubresource.layerCount = 1;
               regions[i].imageOffset.x += i * 3;
               regions[i].imageExtent.width = 3;
            }
            p_vkCmdCopyBufferToImage(cb, buf, img_a.image, VK_IMAGE_LAYOUT_GENERAL,
                                     ARRAY_SIZE(regions), regions);
         } else {
            VkImageCopy copy = i2i;
            copy.srcSubresource.layerCount = copy.dstSubresource.layerCount = 1;
            copy.srcSubresource.baseArrayLayer = copy.dstSubresource.baseArrayLayer = layer;
            p_vkCmdCopyImage(cb, img_a.image, VK_IMAGE_LAYOUT_GENERAL,
                             img_b.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
         }
         if (!layer) {
            next = cmd->current_sub_cmd;
            assert(next && next->type == PVR_SUB_CMD_TYPE_COMPUTE && next != upload);
            if (overwrite)
               assert(next->dispatch_count == 2);
         } else {
            assert(cmd->current_sub_cmd == next);
         }
      }
      assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cb);
   }

   /* Simulate the winsys flags of an AHB import and a dma-buf export.
    * Reading the import must not force completion. Writing either must,
    * even when a later internal copy shares the CDM kick.
    */
   VkCommandBuffer ext_cb;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &ext_cb) == VK_SUCCESS);
   struct pvr_volcanic_cmd_buffer *ext = pvr_volcanic_cmd_buffer_from_handle(ext_cb);
   struct pvr_winsys_bo *external = pvr_img_a->vma->bo;
   assert(!external->is_imported && !external->is_exported);
   external->is_imported = true;
   assert(p_vkBeginCommandBuffer(ext_cb, &begin) == VK_SUCCESS);
   p_vkCmdCopyImage(ext_cb, img_a.image, VK_IMAGE_LAYOUT_GENERAL,
                    img_b.image, VK_IMAGE_LAYOUT_GENERAL, 1, &i2i);
   assert(ext->current_sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE);
   assert(!ext->current_sub_cmd->writes_external_bo);
   p_vkCmdCopyImage(ext_cb, img_b.image, VK_IMAGE_LAYOUT_GENERAL,
                    img_a.image, VK_IMAGE_LAYOUT_GENERAL, 1, &i2i);
   assert(ext->current_sub_cmd->writes_external_bo);
   p_vkCmdCopyBufferToImage(ext_cb, buf, img_b.image, VK_IMAGE_LAYOUT_GENERAL,
                            1, &b2i_1d);
   assert(ext->current_sub_cmd->writes_external_bo);
   assert(p_vkEndCommandBuffer(ext_cb) == VK_SUCCESS);
   external->is_imported = false;
   external->is_exported = true;
   assert(p_vkResetCommandBuffer(ext_cb, 0) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(ext_cb, &begin) == VK_SUCCESS);
   p_vkCmdCopyBufferToImage(ext_cb, buf, img_a.image, VK_IMAGE_LAYOUT_GENERAL,
                            1, &b2i_3d);
   assert(ext->current_sub_cmd->writes_external_bo);
   assert(p_vkEndCommandBuffer(ext_cb) == VK_SUCCESS);
   external->is_exported = false;
   const VkSubmitInfo ext_si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &ext_cb,
   };
   assert(p_vkQueueSubmit(queue, 1, &ext_si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   assert(p_vkResetCommandBuffer(ext_cb, 0) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(ext_cb, &begin) == VK_SUCCESS);
   p_vkCmdFillBuffer(ext_cb, buf, 0, 64, 0);
   assert(!ext->current_sub_cmd->writes_external_bo);
   const VkBufferMemoryBarrier release = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buf,
      .size = 64,
   };
   struct pvr_winsys_bo *buffer_bo = pvr_buffer_from_handle(buf)->vma->bo;
   buffer_bo->is_exported = true;
   p_vkCmdPipelineBarrier(ext_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                          0, NULL, 1, &release, 0, NULL);
   buffer_bo->is_exported = false;
   assert(ext->current_sub_cmd->writes_external_bo);
   assert(p_vkEndCommandBuffer(ext_cb) == VK_SUCCESS);
   /* CSF5: a storage image upload must finish before a compute shader can
    * read and overwrite it. A transfer-only dependency stays in the kick.
    */
   assert(p_vkResetCommandBuffer(ext_cb, 0) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(ext_cb, &begin) == VK_SUCCESS);
   p_vkCmdCopyBufferToImage(ext_cb, buf, img_b.image, VK_IMAGE_LAYOUT_GENERAL,
                            1, &b2i_1d);
   struct pvr_volcanic_sub_cmd *upload = ext->current_sub_cmd;
   assert(upload && upload->type == PVR_SUB_CMD_TYPE_COMPUTE);
   VkImageMemoryBarrier storage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img_b.image,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2 },
   };
   p_vkCmdPipelineBarrier(ext_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                          0, NULL, 0, NULL, 1, &storage);
   assert(ext->current_sub_cmd == upload);
   storage.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
   p_vkCmdPipelineBarrier(ext_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                          0, NULL, 0, NULL, 1, &storage);
   assert(!ext->current_sub_cmd);

   /* Global dependencies must also work. A new kick must not inherit the
    * storage destination from the preceding one.
    */
   const VkMemoryBarrier memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
   };
   p_vkCmdCopyBufferToImage(ext_cb, buf, img_a.image, VK_IMAGE_LAYOUT_GENERAL,
                            1, &b2i_1d);
   p_vkCmdPipelineBarrier(ext_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                          1, &memory, 0, NULL, 0, NULL);
   assert(ext->current_sub_cmd);
   p_vkCmdCopyImage(ext_cb, img_a.image, VK_IMAGE_LAYOUT_GENERAL,
                    img_b.image, VK_IMAGE_LAYOUT_GENERAL, 1, &i2i);
   p_vkCmdPipelineBarrier(ext_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                          1, &memory, 0, NULL, 0, NULL);
   assert(!ext->current_sub_cmd);
   assert(p_vkEndCommandBuffer(ext_cb) == VK_SUCCESS);
   p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &ext_cb);

   /* 3b. Default GPU acceleration for 2D ClearColor/Blit (GRAPHICS) and
    * 2D twiddled BC1 Buffer<->Image copies (COMPUTE).
    */
   struct transfer_test_image gpu_clr_img =
      make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_R8G8B8A8_UNORM,
                      (VkExtent3D){ 4, 4, 1 }, 1, 1,
                      xfer_usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT);
   struct transfer_test_image gpu_blit_img =
      make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_R8G8B8A8_UNORM,
                      (VkExtent3D){ 64, 16, 1 }, 1, 1,
                      xfer_usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
   struct transfer_test_image bc1_img =
      make_test_image(p_vkGetDeviceProcAddr, device, VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                      (VkExtent3D){ 8, 8, 1 }, 1, 1,
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT);
   VkCommandBuffer gpu_xfer_cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &gpu_xfer_cb) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(gpu_xfer_cb, &begin) == VK_SUCCESS);
   const VkClearColorValue gpu_clr = { .float32 = { 0.25f, 0.5f, 0.75f, 1.0f } };
   p_vkCmdClearColorImage(gpu_xfer_cb, gpu_clr_img.image, VK_IMAGE_LAYOUT_GENERAL,
                          &gpu_clr, 1, &clr_rng);
   const VkImageBlit gpu_blit = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .srcOffsets = { { 4, 0, 0 }, { 0, 4, 1 } },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .dstOffsets = { { 1, 2, 0 }, { 7, 8, 1 } },
   };
   struct pvr_image *blit_pvr = pvr_image_from_handle(gpu_blit_img.image);
   blit_pvr->vma->bo->is_imported = true;
   p_vkCmdBlitImage(gpu_xfer_cb, gpu_clr_img.image, VK_IMAGE_LAYOUT_GENERAL,
                    gpu_blit_img.image, VK_IMAGE_LAYOUT_GENERAL,
                    1, &gpu_blit, VK_FILTER_LINEAR);
   blit_pvr->vma->bo->is_imported = false;
   const struct pvr_volcanic_sub_cmd *blit_sub = list_last_entry(
      &pvr_volcanic_cmd_buffer_from_handle(gpu_xfer_cb)->sub_cmds,
      struct pvr_volcanic_sub_cmd, link);
   assert(blit_sub->type == PVR_SUB_CMD_TYPE_GRAPHICS);
   assert(blit_sub->writes_external_bo);
   /* One triangle for the scaled, reflected blit. DRAW2 precedes the
    * terminating PPP update.
    */
   assert(blit_sub->draw_count == 1);
   const uint64_t *end_qw = (const uint64_t *)blit_sub->control_stream.next;
   assert(end_qw - (const uint64_t *)blit_sub->control_stream.start >= 2);
   const struct VOLCANIC_DCE_DRAW2 blit_draw = pvr_csb_unpack(end_qw - 2, DCE_DRAW2);
   assert(uploaded_words(pvr_volcanic_cmd_buffer_from_handle(gpu_xfer_cb),
                         blit_draw.draw_data_addr, 4)[0] == 3);
   const VkBufferImageCopy bc1_copy = {
      .bufferOffset = 0,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { 8, 8, 1 },
   };
   p_vkCmdCopyBufferToImage(gpu_xfer_cb, buf, bc1_img.image,
                            VK_IMAGE_LAYOUT_GENERAL, 1, &bc1_copy);
   p_vkCmdCopyImageToBuffer(gpu_xfer_cb, bc1_img.image, VK_IMAGE_LAYOUT_GENERAL,
                            buf, 1, &bc1_copy);
   struct pvr_image *clr_pvr = pvr_image_from_handle(gpu_clr_img.image);
   const bool clr_was_fbcdc = clr_pvr->fbcdc.bound;
   const bool blit_was_fbcdc = blit_pvr->fbcdc.bound;
   clr_pvr->fbcdc.bound = true;
   clr_pvr->fbcdc.tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8;
   clr_pvr->fbcdc.encoded_addr = PVR_DEV_ADDR(UINT64_C(0x800010000000));
   blit_pvr->fbcdc.bound = true;
   blit_pvr->fbcdc.tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8;
   blit_pvr->fbcdc.encoded_addr = PVR_DEV_ADDR(UINT64_C(0x800020000000));
   const VkBufferImageCopy fbcdc_copy = {
      .bufferOffset = 0,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { 4, 4, 1 },
   };
   const VkImageCopy fbcdc_i2i = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .extent = { 4, 4, 1 },
   };
   p_vkCmdCopyBufferToImage(gpu_xfer_cb, buf, gpu_clr_img.image,
                            VK_IMAGE_LAYOUT_GENERAL, 1, &fbcdc_copy);
   p_vkCmdCopyImage(gpu_xfer_cb, gpu_clr_img.image, VK_IMAGE_LAYOUT_GENERAL,
                    gpu_blit_img.image, VK_IMAGE_LAYOUT_GENERAL, 1, &fbcdc_i2i);
   p_vkCmdCopyImageToBuffer(gpu_xfer_cb, gpu_blit_img.image, VK_IMAGE_LAYOUT_GENERAL,
                            buf, 1, &fbcdc_copy);

   /* Partial groups, misaligned destinations and misaligned rows must
    * keep using the generic shader. Source coordinates need not align.
    */
   const struct pvr_device *dev = pvr_device_from_handle(device);
   assert(dev->volcanic.fbcdc_i2b_pipe);
   const VkBufferImageCopy full_groups = {
      .bufferOffset = 16,
      .bufferRowLength = 36,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageOffset = { 1, 2, 0 },
      .imageExtent = { 32, 8, 1 },
   };
   VkBufferImageCopy unaligned = full_groups;
   unaligned.bufferOffset = 4;
   p_vkCmdCopyImageToBuffer(gpu_xfer_cb, gpu_blit_img.image, VK_IMAGE_LAYOUT_GENERAL,
                            buf, 1, &unaligned);
   unaligned = full_groups;
   unaligned.bufferRowLength = 33;
   p_vkCmdCopyImageToBuffer(gpu_xfer_cb, gpu_blit_img.image, VK_IMAGE_LAYOUT_GENERAL,
                            buf, 1, &unaligned);
   assert(!dev->volcanic.fbcdc_rgba8_i2b_pipe);
   p_vkCmdCopyImageToBuffer(gpu_xfer_cb, gpu_blit_img.image, VK_IMAGE_LAYOUT_GENERAL,
                            buf, 1, &full_groups);
   const struct pvr_volcanic_pipeline *wide =
      pvr_volcanic_pipeline_from_handle(dev->volcanic.fbcdc_rgba8_i2b_pipe);
   assert(wide && wide->binary_encoded && !wide->compute.spill_size);
   const uint32_t *words = (const uint32_t *)wide->compute.binary_copy;
   const unsigned count = wide->compute.binary_size / sizeof(*words);
   unsigned stores = 0;
   for (unsigned pos = 0, len; pos < count; pos += len) {
      len = pco_volcanic_packet_len(words + pos, count - pos);
      assert(len && len <= count - pos);
      if (pco_volcanic_classify_w0(words[pos]) != PCO_VOLCANIC_FAM_DMA)
         continue;
      struct pco_volcanic_dma dma;
      assert(pco_volcanic_decode_dma(words + pos, len, &dma, NULL));
      if (dma.op == PCO_VOLCANIC_DMA_ST) {
         assert(dma.burst_bytes.bank == PCO_VOLCANIC_BANK_IMM);
         assert(dma.burst_bytes.index == 16);
         stores++;
      }
   }
   assert(stores == 1);
   clr_pvr->fbcdc.bound = clr_was_fbcdc;
   blit_pvr->fbcdc.bound = blit_was_fbcdc;
   assert(p_vkEndCommandBuffer(gpu_xfer_cb) == VK_SUCCESS);
   struct pvr_volcanic_cmd_buffer *drv_gpu_xfer_cb =
      pvr_volcanic_cmd_buffer_from_handle(gpu_xfer_cb);
   unsigned gpu_gfx_cnt = 0;
   unsigned gpu_comp_cnt = 0;
   unsigned gpu_comp_dispatches = 0;
   list_for_each_entry (struct pvr_volcanic_sub_cmd, sc,
                        &drv_gpu_xfer_cb->sub_cmds, link) {
      assert(sc->type != PVR_SUB_CMD_TYPE_TRANSFER);
      if (sc->type == PVR_SUB_CMD_TYPE_GRAPHICS)
         gpu_gfx_cnt++;
      else if (sc->type == PVR_SUB_CMD_TYPE_COMPUTE) {
         gpu_comp_cnt++;
         gpu_comp_dispatches += sc->dispatch_count;
      }
   }
   assert(gpu_gfx_cnt >= 2 && gpu_comp_cnt >= 1 && gpu_comp_dispatches >= 2);
   const VkSubmitInfo gpu_xfer_si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &gpu_xfer_cb,
   };
   assert(p_vkQueueSubmit(queue, 1, &gpu_xfer_si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &gpu_xfer_cb);
   struct transfer_test_image gpu_xfer_imgs[3] = {
      gpu_clr_img,
      gpu_blit_img,
      bc1_img,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(gpu_xfer_imgs); i++) {
      p_vkUnmapMemory(device, gpu_xfer_imgs[i].memory);
      p_vkDestroyImage(device, gpu_xfer_imgs[i].image, NULL);
      p_vkFreeMemory(device, gpu_xfer_imgs[i].memory, NULL);
   }

   /* 3c. GPU CDM D32_SFLOAT_S8_UINT aspect-extract/pack fast path (linear +
    * twiddled, depth + stencil, i2b + b2i, odd extents, row/height pitch,
    * unaligned stencil buffer offset, mip + array layers, and fail-closed
    * fallback).
    */
   {
      struct transfer_test_image ds_lin =
         make_test_image(p_vkGetDeviceProcAddr, device,
                         VK_FORMAT_D32_SFLOAT_S8_UINT,
                         (VkExtent3D){ 29, 19, 1 }, 1, 2,
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
      struct transfer_test_image ds_tw =
         make_test_image(p_vkGetDeviceProcAddr, device,
                         VK_FORMAT_D32_SFLOAT_S8_UINT,
                         (VkExtent3D){ 29, 19, 1 }, 2, 2,
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_SAMPLED_BIT);
      struct pvr_image *ds_lin_pvr = pvr_image_from_handle(ds_lin.image);
      struct pvr_image *ds_tw_pvr = pvr_image_from_handle(ds_tw.image);
      assert(ds_lin_pvr->memlayout == PVR_MEMLAYOUT_LINEAR);
      assert(ds_tw_pvr->memlayout == PVR_MEMLAYOUT_TWIDDLED);

      const VkBufferImageCopy ds_lin_d = {
         .bufferOffset = 0,
         .bufferRowLength = 19,
         .bufferImageHeight = 9,
         .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 2 },
         .imageOffset = { 3, 2, 0 },
         .imageExtent = { 13, 7, 1 },
      };
      const VkBufferImageCopy ds_lin_s_al = {
         .bufferOffset = 0,
         .bufferRowLength = 20,
         .bufferImageHeight = 9,
         .imageSubresource = { VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 2 },
         .imageOffset = { 3, 2, 0 },
         .imageExtent = { 13, 7, 1 },
      };
      const VkBufferImageCopy ds_lin_s_un = {
         .bufferOffset = 1,
         .bufferRowLength = 13,
         .bufferImageHeight = 9,
         .imageSubresource = { VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 2 },
         .imageOffset = { 3, 2, 0 },
         .imageExtent = { 13, 7, 1 },
      };
      const VkBufferImageCopy ds_tw_d = {
         .bufferOffset = 16,
         .bufferRowLength = 12,
         .bufferImageHeight = 7,
         .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 1, 0, 2 },
         .imageOffset = { 1, 2, 0 },
         .imageExtent = { 11, 5, 1 },
      };
      const VkBufferImageCopy ds_tw_s = {
         .bufferOffset = 4,
         .bufferRowLength = 16,
         .bufferImageHeight = 9,
         .imageSubresource = { VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 1 },
         .imageOffset = { 3, 1, 0 },
         .imageExtent = { 13, 7, 1 },
      };

      VkCommandBuffer ds_cb = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &ds_cb) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(ds_cb, &begin) == VK_SUCCESS);
      assert(!dev->volcanic.d32s8_copy_pipe);
      p_vkCmdCopyBufferToImage(ds_cb, buf, ds_lin.image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &ds_lin_d);
      p_vkCmdCopyImageToBuffer(ds_cb, ds_lin.image, VK_IMAGE_LAYOUT_GENERAL,
                               buf, 1, &ds_lin_d);
      p_vkCmdCopyBufferToImage(ds_cb, buf, ds_lin.image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &ds_lin_s_al);
      p_vkCmdCopyImageToBuffer(ds_cb, ds_lin.image, VK_IMAGE_LAYOUT_GENERAL,
                               buf, 1, &ds_lin_s_al);
      p_vkCmdCopyBufferToImage(ds_cb, buf, ds_lin.image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &ds_lin_s_un);
      p_vkCmdCopyImageToBuffer(ds_cb, ds_lin.image, VK_IMAGE_LAYOUT_GENERAL,
                               buf, 1, &ds_lin_s_un);
      p_vkCmdCopyBufferToImage(ds_cb, buf, ds_tw.image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &ds_tw_d);
      p_vkCmdCopyImageToBuffer(ds_cb, ds_tw.image, VK_IMAGE_LAYOUT_GENERAL,
                               buf, 1, &ds_tw_d);
      p_vkCmdCopyBufferToImage(ds_cb, buf, ds_tw.image,
                               VK_IMAGE_LAYOUT_GENERAL, 1, &ds_tw_s);
      p_vkCmdCopyImageToBuffer(ds_cb, ds_tw.image, VK_IMAGE_LAYOUT_GENERAL,
                               buf, 1, &ds_tw_s);
      assert(p_vkEndCommandBuffer(ds_cb) == VK_SUCCESS);

      const struct pvr_volcanic_pipeline *ds_pipe =
         pvr_volcanic_pipeline_from_handle(dev->volcanic.d32s8_copy_pipe);
      assert(ds_pipe && ds_pipe->binary_encoded && !ds_pipe->compute.spill_size);

      struct pvr_volcanic_cmd_buffer *drv_ds_cb =
         pvr_volcanic_cmd_buffer_from_handle(ds_cb);
      unsigned ds_comp_dispatches = 0;
      list_for_each_entry (struct pvr_volcanic_sub_cmd, sc,
                           &drv_ds_cb->sub_cmds, link) {
         assert(sc->type == PVR_SUB_CMD_TYPE_COMPUTE);
         ds_comp_dispatches += sc->dispatch_count;
      }
      assert(ds_comp_dispatches == 10);

      const VkSubmitInfo ds_si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &ds_cb,
      };
      assert(p_vkQueueSubmit(queue, 1, &ds_si, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &ds_cb);

      /* Misaligned depth bufferOffset and FBCDC-bound images must fail closed
       * to the CPU TRANSFER fallback path.
       */
      VkCommandBuffer ds_fb_cb = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &ds_fb_cb) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(ds_fb_cb, &begin) == VK_SUCCESS);
      VkBufferImageCopy bad_d = ds_lin_d;
      bad_d.bufferOffset = 2;
      p_vkCmdCopyImageToBuffer(ds_fb_cb, ds_lin.image, VK_IMAGE_LAYOUT_GENERAL,
                               buf, 1, &bad_d);
      const bool was_fbcdc = ds_lin_pvr->fbcdc.bound;
      ds_lin_pvr->fbcdc.bound = true;
      p_vkCmdCopyImageToBuffer(ds_fb_cb, ds_lin.image, VK_IMAGE_LAYOUT_GENERAL,
                               buf, 1, &ds_lin_d);
      ds_lin_pvr->fbcdc.bound = was_fbcdc;
      assert(p_vkEndCommandBuffer(ds_fb_cb) == VK_SUCCESS);
      struct pvr_volcanic_cmd_buffer *drv_ds_fb_cb =
         pvr_volcanic_cmd_buffer_from_handle(ds_fb_cb);
      unsigned ds_xfer_cnt = 0;
      list_for_each_entry (struct pvr_volcanic_sub_cmd, sc,
                           &drv_ds_fb_cb->sub_cmds, link) {
         assert(sc->type == PVR_SUB_CMD_TYPE_TRANSFER);
         ds_xfer_cnt++;
      }
      assert(ds_xfer_cnt >= 1);
      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &ds_fb_cb);

      p_vkUnmapMemory(device, ds_lin.memory);
      p_vkDestroyImage(device, ds_lin.image, NULL);
      p_vkFreeMemory(device, ds_lin.memory, NULL);
      p_vkUnmapMemory(device, ds_tw.memory);
      p_vkDestroyImage(device, ds_tw.image, NULL);
      p_vkFreeMemory(device, ds_tw.memory, NULL);
   }

   /* 4. Selective ISP pixel merging & geometry-wait decoupling. */
   VkPipelineColorBlendAttachmentState blend_att = {
      .blendEnable = VK_TRUE,
      .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
      .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .colorBlendOp = VK_BLEND_OP_ADD,
      .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
      .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
      .alphaBlendOp = VK_BLEND_OP_ADD,
      .colorWriteMask = 0xf,
   };
   VkPipelineColorBlendStateCreateInfo blend_cb = *gp_ci->pColorBlendState;
   blend_cb.pAttachments = &blend_att;
   VkGraphicsPipelineCreateInfo blend_ci = *gp_ci;
   blend_ci.pColorBlendState = &blend_cb;
   VkPipeline blend_pipe = VK_NULL_HANDLE;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &blend_ci,
                                      NULL, &blend_pipe) == VK_SUCCESS);

   VkCommandBuffer pipe_cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &pipe_cb) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(pipe_cb, &begin) == VK_SUCCESS);

   /* Pass 1: pure opaque single-sampled draw -> pixel merging enabled. */
   p_vkCmdBeginRenderPass(pipe_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(pipe_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
   p_vkCmdDraw(pipe_cb, 3, 1, 0, 0);
   p_vkCmdEndRenderPass(pipe_cb);

   /* Frag-only barrier -> Pass 2 geometry does NOT wait on Pass 1 fragment. */
   const VkMemoryBarrier frag_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   };
   p_vkCmdPipelineBarrier(pipe_cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                          1, &frag_bar, 0, NULL, 0, NULL);

   p_vkCmdBeginRenderPass(pipe_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(pipe_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
   p_vkCmdDraw(pipe_cb, 3, 1, 0, 0);
   p_vkCmdEndRenderPass(pipe_cb);

   /* Non-frag barrier -> Pass 3 geometry MUST wait on Pass 2 fragment. */
   const VkMemoryBarrier vs_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   };
   p_vkCmdPipelineBarrier(pipe_cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                          VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0,
                          1, &vs_bar, 0, NULL, 0, NULL);

   /* Pass 3: translucent draw -> pixel merging stays enabled (single-sampled),
    * PASSTYPE=TRANSLUCENT and disable_tri_merge=true.
    */
   p_vkCmdBeginRenderPass(pipe_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(pipe_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, blend_pipe);
   p_vkCmdDraw(pipe_cb, 3, 1, 0, 0);
   p_vkCmdDraw(pipe_cb, 3, 1, 0, 0);
   p_vkCmdEndRenderPass(pipe_cb);

   /* Trailing non-frag barrier must propagate out of CB at queue submit. */
   p_vkCmdPipelineBarrier(pipe_cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                          VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0,
                          1, &vs_bar, 0, NULL, 0, NULL);
   assert(p_vkEndCommandBuffer(pipe_cb) == VK_SUCCESS);

   struct pvr_volcanic_cmd_buffer *drv_pipe_cb =
      pvr_volcanic_cmd_buffer_from_handle(pipe_cb);
   assert(drv_pipe_cb->geom_wait_frag_pending);
   struct pvr_volcanic_sub_cmd *subs[3] = { NULL, NULL, NULL };
   unsigned sidx = 0U;
   list_for_each_entry (struct pvr_volcanic_sub_cmd, sc, &drv_pipe_cb->sub_cmds, link) {
      assert(sidx < 3U && sc->type == PVR_SUB_CMD_TYPE_GRAPHICS);
      subs[sidx++] = sc;
   }
   assert(sidx == 3U);
   assert(!subs[0]->disable_pixel_merging);
   assert(!subs[1]->disable_pixel_merging && !subs[1]->geom_wait_frag);
   assert(!subs[2]->disable_pixel_merging && subs[2]->geom_wait_frag);
   assert(((subs[0]->isp_ctl >> 16) & 0x7U) == 4U);
   assert(((subs[2]->isp_ctl >> 16) & 0x7U) == 4U);
   {
      struct VOLCANIC_TA_STATE_ISPA ispa2 =
         pvr_csb_unpack(&subs[2]->last_ppp_words[2], TA_STATE_ISPA);
      struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY1 ps_e1 =
         pvr_csb_unpack(&subs[2]->last_ps_entry[1], TA_PIXEL_SHADER_TABLE_ENTRY1);
      assert(ispa2.passtype == VOLCANIC_TA_PASSTYPE_TRANSLUCENT);
      assert(ps_e1.disable_tri_merge);
      /* Two identical draws in Pass 3 dedupe into one PS table entry
       * (3 unique entries across 4 total draws in Passes 1..3).
       */
      assert(subs[2]->draw_count == 2U);
      assert(drv_pipe_cb->pds_indirect_upload.bo != NULL);
      assert(subs[1]->last_ps_entry_va > subs[0]->last_ps_entry_va);
      const uint64_t ps_stride =
         subs[1]->last_ps_entry_va - subs[0]->last_ps_entry_va;
      assert(drv_pipe_cb->pds_indirect_upload.next_offset == 3U * ps_stride);
   }

   check_opaque_blend_hsr_cases(p_vkGetDeviceProcAddr, device, cb_alloc,
                                rp_begin, gp_ci);
   check_mrt_partial_write_bgnd_clear(p_vkGetDeviceProcAddr, device, cb_alloc,
                                      gp_ci);
   check_color_write_enable(p_vkGetDeviceProcAddr, device, cb_alloc, gp_ci);

   /* Depth feedback and discard restrict triangle merging, not pixel merging;
    * sample-rate shading and alpha-to-coverage restrict the whole job;
    * clear-only passes skip scissor/depth-bias uncached table allocation.
    */
   VkCommandBuffer pm_edge_cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &pm_edge_cb) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(pm_edge_cb, &begin) == VK_SUCCESS);
   /* Clear-only pass (0 draws). */
   p_vkCmdBeginRenderPass(pm_edge_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdEndRenderPass(pm_edge_cb);
   /* Depth feedback takes precedence over blending. */
   struct pvr_volcanic_pipeline *drv_blend_pipe =
      pvr_volcanic_pipeline_from_handle(blend_pipe);
   const bool orig_depth_fb = drv_blend_pipe->graphics.fs_uses_depth_feedback;
   const bool orig_discard = drv_blend_pipe->graphics.fs_uses_discard;
   drv_blend_pipe->graphics.fs_uses_depth_feedback = true;
   p_vkCmdBeginRenderPass(pm_edge_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(pm_edge_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, blend_pipe);
   p_vkCmdDraw(pm_edge_cb, 3, 1, 0, 0);
   p_vkCmdEndRenderPass(pm_edge_cb);
   drv_blend_pipe->graphics.fs_uses_depth_feedback = orig_depth_fb;
   /* Blended + discard -> PASSTYPE_PUNCH_THROUGH + disable_tri_merge + PM on. */
   drv_blend_pipe->graphics.fs_uses_discard = true;
   p_vkCmdBeginRenderPass(pm_edge_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(pm_edge_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, blend_pipe);
   p_vkCmdDraw(pm_edge_cb, 3, 1, 0, 0);
   p_vkCmdEndRenderPass(pm_edge_cb);
   drv_blend_pipe->graphics.fs_uses_discard = orig_discard;

   /* Isolate the pipeline bits even at 1x. Follow each draw with a plain
    * one: the job flag must remain set if any draw required it.
    */
   const struct {
      bool *flag;
      bool disable_pixel_merging;
   } cases[] = {
      { &drv_blend_pipe->graphics.fs_writes_memory, false },
      { &drv_blend_pipe->graphics.fs_sample_rate, true },
      { &drv_blend_pipe->graphics.alpha_to_coverage, true },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      const bool saved = *cases[i].flag;
      *cases[i].flag = true;
      p_vkCmdBeginRenderPass(pm_edge_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(pm_edge_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, blend_pipe);
      p_vkCmdDraw(pm_edge_cb, 3, 1, 0, 0);
      *cases[i].flag = saved;
      p_vkCmdBindPipeline(pm_edge_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
      p_vkCmdDraw(pm_edge_cb, 3, 1, 0, 0);
      p_vkCmdEndRenderPass(pm_edge_cb);
   }
   assert(p_vkEndCommandBuffer(pm_edge_cb) == VK_SUCCESS);

   {
      struct pvr_volcanic_cmd_buffer *drv_pm_cb =
         pvr_volcanic_cmd_buffer_from_handle(pm_edge_cb);
      struct pvr_volcanic_sub_cmd *esubs[3 + ARRAY_SIZE(cases)] = { 0 };
      unsigned eidx = 0U;
      list_for_each_entry (struct pvr_volcanic_sub_cmd, sc, &drv_pm_cb->sub_cmds, link) {
         assert(eidx < ARRAY_SIZE(esubs) && sc->type == PVR_SUB_CMD_TYPE_GRAPHICS);
         esubs[eidx++] = sc;
      }
      assert(eidx == ARRAY_SIZE(esubs));
      for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
         assert(esubs[3 + i]->draw_count == 2U);
         assert(esubs[3 + i]->disable_pixel_merging == cases[i].disable_pixel_merging);
      }
      assert(esubs[0]->draw_count == 0U);
      assert(esubs[0]->scissor_base.addr == PVR_DEV_ADDR_INVALID.addr);
      assert(esubs[0]->dbias_base.addr == PVR_DEV_ADDR_INVALID.addr);
      assert(!esubs[1]->disable_pixel_merging);
      struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY1 e1_df =
         pvr_csb_unpack(&esubs[1]->last_ps_entry[1], TA_PIXEL_SHADER_TABLE_ENTRY1);
      assert(e1_df.disable_tri_merge);
      struct VOLCANIC_TA_STATE_ISPA ispa_df =
         pvr_csb_unpack(&esubs[1]->last_ppp_words[2], TA_STATE_ISPA);
      assert(ispa_df.passtype == VOLCANIC_TA_PASSTYPE_DEPTH_FEEDBACK);
      assert(!esubs[2]->disable_pixel_merging);
      struct VOLCANIC_TA_STATE_ISPA ispa_pt =
         pvr_csb_unpack(&esubs[2]->last_ppp_words[2], TA_STATE_ISPA);
      struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY1 e1_pt =
         pvr_csb_unpack(&esubs[2]->last_ps_entry[1], TA_PIXEL_SHADER_TABLE_ENTRY1);
      assert(ispa_pt.passtype == VOLCANIC_TA_PASSTYPE_PUNCH_THROUGH);
      assert(e1_pt.disable_tri_merge);
   }
   p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &pm_edge_cb);

   /* Opaque early-tested FS with external memory writes must emit TRANSLUCENT
    * and disable_tri_merge while keeping pixel merging enabled.
    */
   {
      struct pvr_volcanic_pipeline *drv_gfx_pipe =
         pvr_volcanic_pipeline_from_handle(gfx_pipe);
      const bool saved_wm = drv_gfx_pipe->graphics.fs_writes_memory;
      const bool saved_df = drv_gfx_pipe->graphics.fs_uses_depth_feedback;
      const bool saved_di = drv_gfx_pipe->graphics.fs_uses_discard;
      const bool saved_tr = drv_gfx_pipe->graphics.is_translucent;
      VkCommandBuffer wm_cb = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &wm_cb) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(wm_cb, &begin) == VK_SUCCESS);
      drv_gfx_pipe->graphics.fs_uses_depth_feedback = false;
      drv_gfx_pipe->graphics.fs_uses_discard = false;
      drv_gfx_pipe->graphics.is_translucent = false;
      drv_gfx_pipe->graphics.fs_writes_memory = true;
      p_vkCmdBeginRenderPass(wm_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(wm_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
      p_vkCmdDraw(wm_cb, 3, 1, 0, 0);
      p_vkCmdEndRenderPass(wm_cb);
      drv_gfx_pipe->graphics.fs_writes_memory = false;
      p_vkCmdBeginRenderPass(wm_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(wm_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
      p_vkCmdDraw(wm_cb, 3, 1, 0, 0);
      p_vkCmdEndRenderPass(wm_cb);
      drv_gfx_pipe->graphics.fs_writes_memory = saved_wm;
      drv_gfx_pipe->graphics.fs_uses_depth_feedback = saved_df;
      drv_gfx_pipe->graphics.fs_uses_discard = saved_di;
      drv_gfx_pipe->graphics.is_translucent = saved_tr;
      assert(p_vkEndCommandBuffer(wm_cb) == VK_SUCCESS);

      struct pvr_volcanic_cmd_buffer *drv_wm_cb =
         pvr_volcanic_cmd_buffer_from_handle(wm_cb);
      struct pvr_volcanic_sub_cmd *wsubs[2] = { 0 };
      unsigned widx = 0U;
      list_for_each_entry (struct pvr_volcanic_sub_cmd, sc, &drv_wm_cb->sub_cmds, link) {
         assert(widx < ARRAY_SIZE(wsubs) && sc->type == PVR_SUB_CMD_TYPE_GRAPHICS);
         wsubs[widx++] = sc;
      }
      assert(widx == 2U);
      assert(!wsubs[0]->disable_pixel_merging);
      struct VOLCANIC_TA_STATE_ISPA ispa_wm =
         pvr_csb_unpack(&wsubs[0]->last_ppp_words[2], TA_STATE_ISPA);
      struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY1 e1_wm =
         pvr_csb_unpack(&wsubs[0]->last_ps_entry[1], TA_PIXEL_SHADER_TABLE_ENTRY1);
      assert(ispa_wm.passtype == VOLCANIC_TA_PASSTYPE_TRANSLUCENT);
      assert(e1_wm.disable_tri_merge);
      struct VOLCANIC_TA_STATE_ISPA ispa_op =
         pvr_csb_unpack(&wsubs[1]->last_ppp_words[2], TA_STATE_ISPA);
      assert(ispa_op.passtype == VOLCANIC_TA_PASSTYPE_OPAQUE);
      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &wm_cb);
   }

   /* External subpass dependency targeting VERTEX_INPUT marks pass->geom_wait_frag. */
   const VkAttachmentDescription dep_att = {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkAttachmentReference dep_ref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   const VkSubpassDescription dep_sp = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &dep_ref,
   };
   const VkSubpassDependency dep_edge = {
      .srcSubpass = VK_SUBPASS_EXTERNAL,
      .dstSubpass = 0,
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
   };
   const VkRenderPassCreateInfo dep_rp_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &dep_att,
      .subpassCount = 1,
      .pSubpasses = &dep_sp,
      .dependencyCount = 1,
      .pDependencies = &dep_edge,
   };
   VkRenderPass dep_rp = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &dep_rp_ci, NULL, &dep_rp) == VK_SUCCESS);
   assert(pvr_volcanic_render_pass_from_handle(dep_rp)->geom_wait_frag);
   assert(!pvr_volcanic_render_pass_from_handle(dep_rp)->external_geom_wait_frag);
   p_vkDestroyRenderPass(device, dep_rp, NULL);

   /* COLOR_ATTACHMENT_OUTPUT -> external VTF orders the next geometry
    * kick. An earlier incoming dependency must not hide that edge.
    */
   VkSubpassDependency edges[] = { dep_edge, {
      .srcSubpass = 0,
      .dstSubpass = VK_SUBPASS_EXTERNAL,
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   } };
   VkRenderPassCreateInfo outgoing = dep_rp_ci;
   outgoing.pDependencies = edges;
   outgoing.dependencyCount = ARRAY_SIZE(edges);
   assert(p_vkCreateRenderPass(device, &outgoing, NULL, &dep_rp) == VK_SUCCESS);
   assert(pvr_volcanic_render_pass_from_handle(dep_rp)->geom_wait_frag);
   assert(pvr_volcanic_render_pass_from_handle(dep_rp)->external_geom_wait_frag);
   p_vkDestroyRenderPass(device, dep_rp, NULL);

   outgoing.pDependencies = &edges[1];
   outgoing.dependencyCount = 1;
   assert(p_vkCreateRenderPass(device, &outgoing, NULL, &dep_rp) == VK_SUCCESS);
   assert(!pvr_volcanic_render_pass_from_handle(dep_rp)->geom_wait_frag);
   VkRenderPassBeginInfo producer = *rp_begin;
   producer.renderPass = dep_rp;
   VkImageView color_view = pvr_image_view_to_handle(
      pvr_volcanic_framebuffer_from_handle(rp_begin->framebuffer)->attachments[0]);
   const VkFramebufferCreateInfo producer_fb = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = dep_rp,
      .attachmentCount = 1,
      .pAttachments = &color_view,
      .width = producer.renderArea.extent.width,
      .height = producer.renderArea.extent.height,
      .layers = 1,
   };
   assert(p_vkCreateFramebuffer(device, &producer_fb, NULL, &producer.framebuffer) == VK_SUCCESS);
   VkCommandBuffer vtf_cb;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &vtf_cb) == VK_SUCCESS);
   struct pvr_volcanic_cmd_buffer *vtf = pvr_volcanic_cmd_buffer_from_handle(vtf_cb);
   assert(p_vkBeginCommandBuffer(vtf_cb, &begin) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(vtf_cb, &producer, VK_SUBPASS_CONTENTS_INLINE);
   assert(!vtf->current_sub_cmd->geom_wait_frag);
   p_vkCmdEndRenderPass(vtf_cb);
   assert(vtf->geom_wait_frag_pending);
   p_vkCmdBeginRenderPass(vtf_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
   assert(vtf->current_sub_cmd->geom_wait_frag);
   p_vkCmdEndRenderPass(vtf_cb);
   assert(!vtf->geom_wait_frag_pending);
   assert(p_vkEndCommandBuffer(vtf_cb) == VK_SUCCESS);
   p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &vtf_cb);
   p_vkDestroyFramebuffer(device, producer.framebuffer, NULL);
   p_vkDestroyRenderPass(device, dep_rp, NULL);

   edges[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
   assert(p_vkCreateRenderPass(device, &outgoing, NULL, &dep_rp) == VK_SUCCESS);
   assert(!pvr_volcanic_render_pass_from_handle(dep_rp)->external_geom_wait_frag);
   p_vkDestroyRenderPass(device, dep_rp, NULL);

   /* TBDR subpass merging: compatible color+DS subpasses merge into one
    * pass, whereas input-attachment subpasses do not merge. */
   {
      const VkAttachmentDescription m_atts[2] = {
         {
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         },
         {
            .format = VK_FORMAT_D24_UNORM_S8_UINT,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         },
      };
      const VkAttachmentReference m_col = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
      const VkAttachmentReference m_ds = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
      const VkSubpassDescription m_sps[2] = {
         {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1,
            .pColorAttachments = &m_col,
            .pDepthStencilAttachment = &m_ds,
         },
         {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1,
            .pColorAttachments = &m_col,
            .pDepthStencilAttachment = &m_ds,
         },
      };
      const VkSubpassDependency m_dep = {
         .srcSubpass = 0,
         .dstSubpass = 1,
         .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
         .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      };
      const VkRenderPassCreateInfo m_ci = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 2,
         .pAttachments = m_atts,
         .subpassCount = 2,
         .pSubpasses = m_sps,
         .dependencyCount = 1,
         .pDependencies = &m_dep,
      };
      VkRenderPass merge_rp = VK_NULL_HANDLE;
      assert(p_vkCreateRenderPass(device, &m_ci, NULL, &merge_rp) == VK_SUCCESS);
      const struct pvr_volcanic_render_pass *mrp =
         pvr_volcanic_render_pass_from_handle(merge_rp);
      assert(!mrp->subpasses[0].merges_with_prev);
      assert(mrp->subpasses[1].merges_with_prev);
      p_vkDestroyRenderPass(device, merge_rp, NULL);

      VkSubpassDescription nomerge_sps[2] = { m_sps[0], m_sps[1] };
      const VkAttachmentReference m_in = { 0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      nomerge_sps[1].inputAttachmentCount = 1;
      nomerge_sps[1].pInputAttachments = &m_in;
      VkRenderPassCreateInfo nm_ci = m_ci;
      nm_ci.pSubpasses = nomerge_sps;
      VkRenderPass nomerge_rp = VK_NULL_HANDLE;
      assert(p_vkCreateRenderPass(device, &nm_ci, NULL, &nomerge_rp) == VK_SUCCESS);
      assert(!pvr_volcanic_render_pass_from_handle(nomerge_rp)->subpasses[1].merges_with_prev);
      p_vkDestroyRenderPass(device, nomerge_rp, NULL);
   }

   /* Queue sync-chain behavior:
    * - Single opaque pass sets volcanic_geom_wait_sync.
    * - Frag-only semaphore wait preserves volcanic_geom_wait_sync.
    * - Non-frag semaphore wait clears volcanic_geom_wait_sync.
    * - Trailing non-frag barrier in CB clears volcanic_geom_wait_sync.
    * - Async GPU transfer clears volcanic_geom_wait_sync.
    */
   VkCommandBuffer single_gfx_cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &single_gfx_cb) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(single_gfx_cb, &begin) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(single_gfx_cb, rp_begin, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(single_gfx_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
   p_vkCmdDraw(single_gfx_cb, 3, 1, 0, 0);
   p_vkCmdEndRenderPass(single_gfx_cb);
   assert(p_vkEndCommandBuffer(single_gfx_cb) == VK_SUCCESS);

   VkSemaphore sem_frag = VK_NULL_HANDLE, sem_vs = VK_NULL_HANDLE;
   const VkSemaphoreCreateInfo sem_ci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
   assert(p_vkCreateSemaphore(device, &sem_ci, NULL, &sem_frag) == VK_SUCCESS);
   assert(p_vkCreateSemaphore(device, &sem_ci, NULL, &sem_vs) == VK_SUCCESS);

   const VkSubmitInfo sig_gfx = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &single_gfx_cb,
      .signalSemaphoreCount = 1,
      .pSignalSemaphores = &sem_frag,
   };
   assert(p_vkQueueSubmit(queue, 1, &sig_gfx, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(pvr_q->volcanic_geom_wait_sync != NULL);
   assert(pvr_q->volcanic_wait_sync_is_frag_only);

   const VkPipelineStageFlags frag_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkSubmitInfo wait_frag = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .waitSemaphoreCount = 1,
      .pWaitSemaphores = &sem_frag,
      .pWaitDstStageMask = &frag_stage,
      .signalSemaphoreCount = 1,
      .pSignalSemaphores = &sem_vs,
   };
   assert(p_vkQueueSubmit(queue, 1, &wait_frag, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(pvr_q->volcanic_geom_wait_sync != NULL);

   const VkPipelineStageFlags vs_stage = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
   const VkSubmitInfo wait_vs = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .waitSemaphoreCount = 1,
      .pWaitSemaphores = &sem_vs,
      .pWaitDstStageMask = &vs_stage,
   };
   assert(p_vkQueueSubmit(queue, 1, &wait_vs, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(pvr_q->volcanic_geom_wait_sync == NULL);
   assert(!pvr_q->volcanic_wait_sync_is_frag_only);

   /* Trailing non-frag barrier in pipe_cb clears geom_wait_sync on submit. */
   const VkSubmitInfo pipe_si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &pipe_cb,
   };
   assert(p_vkQueueSubmit(queue, 1, &pipe_si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(pvr_q->volcanic_geom_wait_sync == NULL);
   assert(!pvr_q->volcanic_wait_sync_is_frag_only);

   /* Async GPU transfer after graphics clears geom_wait_sync without blocking. */
   const VkSubmitInfo plain_gfx = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &single_gfx_cb,
   };
   assert(p_vkQueueSubmit(queue, 1, &plain_gfx, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(pvr_q->volcanic_geom_wait_sync != NULL);
   assert(pvr_q->volcanic_wait_sync_is_frag_only);
   assert(p_vkQueueSubmit(queue, 1, &gpu_si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(pvr_q->volcanic_geom_wait_sync == NULL);
   assert(!pvr_q->volcanic_wait_sync_is_frag_only);
   assert(pvr_q->volcanic_wait_sync != NULL);

   /* Leave geom_wait_sync live across QueueWaitIdle to exercise clean teardown. */
   assert(p_vkQueueSubmit(queue, 1, &plain_gfx, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(pvr_q->volcanic_geom_wait_sync != NULL);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   /* Lazy HWRTData overflow pool: when both primary RT slots are busy, submit
    * acquires a matching overflow dataset from volcanic_rt_cache without blocking.
    */
   {
      struct pvr_volcanic_framebuffer *pvr_fb =
         pvr_volcanic_framebuffer_from_handle(rp_begin->framebuffer);
      struct pvr_rt_dataset *primary_rt = pvr_fb->rt_dataset;
      assert(primary_rt != NULL && primary_rt->volcanic_slot_sync_init);

      simple_mtx_lock(&pvr_q->device->volcanic_rt_cache.mtx);
      const uint32_t cache_before = pvr_q->device->volcanic_rt_cache.count;
      simple_mtx_unlock(&pvr_q->device->volcanic_rt_cache.mtx);

      mtx_lock(&primary_rt->volcanic_slot_mtx);
      for (uint32_t s = 0U; s < ARRAY_SIZE(primary_rt->rt_datas); s++)
         primary_rt->rt_datas[s].slot_busy = true;
      mtx_unlock(&primary_rt->volcanic_slot_mtx);

      assert(p_vkQueueSubmit(queue, 1, &plain_gfx, VK_NULL_HANDLE) == VK_SUCCESS);

      simple_mtx_lock(&pvr_q->device->volcanic_rt_cache.mtx);
      const uint32_t cache_after = pvr_q->device->volcanic_rt_cache.count;
      simple_mtx_unlock(&pvr_q->device->volcanic_rt_cache.mtx);
      assert(cache_after > cache_before);

      mtx_lock(&primary_rt->volcanic_slot_mtx);
      for (uint32_t s = 0U; s < ARRAY_SIZE(primary_rt->rt_datas); s++)
         primary_rt->rt_datas[s].slot_busy = false;
      mtx_unlock(&primary_rt->volcanic_slot_mtx);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   }

   /* 5. Multi-pass perf & partial-aspect GPU DS clear regressions:
    *    - Single-aspect DEPTH_BIT clear on D24S8 stays on GPU ZLS path.
    *    - Deferred submit batch retirement recycles suballoc BOs via bo_cached.
    *    - volcanic_rt_cache retains >16 distinct RT sizes without eviction.
    */
   {
      VkCommandBuffer ds_cb = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &ds_cb) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(ds_cb, &begin) == VK_SUCCESS);
      const VkClearDepthStencilValue ds_cv = { 1.0f, 0 };
      const VkImageSubresourceRange d_rng = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
      p_vkCmdClearDepthStencilImage(ds_cb, ds_img.image,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    &ds_cv, 1, &d_rng);
      assert(p_vkEndCommandBuffer(ds_cb) == VK_SUCCESS);
      struct pvr_volcanic_cmd_buffer *drv_ds =
         pvr_volcanic_cmd_buffer_from_handle(ds_cb);
      bool saw_gpu_ds = false;
      list_for_each_entry (struct pvr_volcanic_sub_cmd, sc, &drv_ds->sub_cmds, link) {
         assert(sc->type == PVR_SUB_CMD_TYPE_GRAPHICS);
         assert(sc->depth_clear && !sc->stencil_clear &&
                sc->stencil_load && sc->zls_packed_ds);
         saw_gpu_ds = true;
      }
      assert(saw_gpu_ds);
      const VkSubmitInfo ds_si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &ds_cb,
      };
      assert(p_vkQueueSubmit(queue, 1, &ds_si, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &ds_cb);

      const VkCommandPoolCreateInfo rpool_ci = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = 0,
      };
      VkCommandPool rpool = VK_NULL_HANDLE;
      assert(p_vkCreateCommandPool(device, &rpool_ci, NULL, &rpool) == VK_SUCCESS);
      VkCommandBufferAllocateInfo rcb_ai = *cb_alloc;
      rcb_ai.commandPool = rpool;
      rcb_ai.commandBufferCount = 3U;
      VkCommandBuffer rec_cbs[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
      assert(p_vkAllocateCommandBuffers(device, &rcb_ai, rec_cbs) == VK_SUCCESS);

      /* Record 3 CBs so Slab A (128 KiB) in suballoc_vdm_dce is filled by
       * rec_cbs[0..1] (64 KiB each) and superseded by rec_cbs[2] (Slab B).
       * Releasing rec_cbs[0..1] while batch 1 holds a ref cannot cache Slab A
       * yet; retiring batch 1 on the next submit caches Slab A via
       * pvr_bo_free_or_cache().
       */
      const VkCommandBufferBeginInfo reuse_begin = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      for (unsigned k = 0U; k < 3U; k++) {
         assert(p_vkBeginCommandBuffer(rec_cbs[k], &reuse_begin) == VK_SUCCESS);
         p_vkCmdBeginRenderPass(rec_cbs[k], rp_begin, VK_SUBPASS_CONTENTS_INLINE);
         p_vkCmdBindPipeline(rec_cbs[k], VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
         p_vkCmdDraw(rec_cbs[k], 3, 1, 0, 0);
         p_vkCmdEndRenderPass(rec_cbs[k]);
         assert(p_vkEndCommandBuffer(rec_cbs[k]) == VK_SUCCESS);
      }

      VkFence rec_fence = VK_NULL_HANDLE;
      const VkFenceCreateInfo rf_ci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
      assert(p_vkCreateFence(device, &rf_ci, NULL, &rec_fence) == VK_SUCCESS);
      const VkSubmitInfo rec_si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 2U,
         .pCommandBuffers = rec_cbs,
      };
      assert(p_vkQueueSubmit(queue, 1, &rec_si, rec_fence) == VK_SUCCESS);
      assert(p_vkWaitForFences(device, 1, &rec_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
      assert(p_vkResetFences(device, 1, &rec_fence) == VK_SUCCESS);

      const uint32_t vdm_cached_before =
         pvr_q->device->suballoc_vdm_dce.bo_cached_count;
      assert(p_vkResetCommandBuffer(
         rec_cbs[0], VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS);
      assert(p_vkResetCommandBuffer(
         rec_cbs[1], VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS);

      assert(p_vkQueueSubmit(queue, 1, &plain_gfx, rec_fence) == VK_SUCCESS);
      assert(p_vkWaitForFences(device, 1, &rec_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
      assert(pvr_q->device->suballoc_vdm_dce.bo_cached_count > vdm_cached_before);

      /* Record 20 distinct RT sizes in volcanic_rt_cache without eviction. */
      assert(p_vkBeginCommandBuffer(rec_cbs[0], &reuse_begin) == VK_SUCCESS);
      for (uint32_t k = 0U; k < 20U; k++) {
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { { 0, 0 }, { 64U + k * 8U, 64U } },
            .layerCount = 1U,
         };
         p_vkCmdBeginRendering(rec_cbs[0], &ri);
         p_vkCmdEndRendering(rec_cbs[0]);
      }
      assert(p_vkEndCommandBuffer(rec_cbs[0]) == VK_SUCCESS);

      simple_mtx_lock(&pvr_q->device->volcanic_rt_cache.mtx);
      assert(pvr_q->device->volcanic_rt_cache.count >= 20U);
      simple_mtx_unlock(&pvr_q->device->volcanic_rt_cache.mtx);

      /* Check NPOT FBCDC block-alignment guard (80x45 RGBA16F vs 1280x720)
       * and O(1) cache_gen + free_sub_cmds recycling on ResetCommandBuffer(0).
       */
      VkImage npot_img = VK_NULL_HANDLE, pot_img = VK_NULL_HANDLE;
      VkImageCreateInfo rt_ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R16G16B16A16_SFLOAT,
         .extent = { 80U, 45U, 1U },
         .mipLevels = 1U,
         .arrayLayers = 1U,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      assert(p_vkCreateImage(device, &rt_ici, NULL, &npot_img) == VK_SUCCESS);
      assert(!pvr_image_from_handle(npot_img)->fbcdc.requested);
      rt_ici.extent = (VkExtent3D){ 1280U, 720U, 1U };
      assert(p_vkCreateImage(device, &rt_ici, NULL, &pot_img) == VK_SUCCESS);
      if (pvr_q->device->volcanic.fbcdc_enable && pvr_q->device->volcanic.fbcdc_table)
         assert(pvr_image_from_handle(pot_img)->fbcdc.requested);
      p_vkDestroyImage(device, npot_img, NULL);
      p_vkDestroyImage(device, pot_img, NULL);

      struct pvr_volcanic_cmd_buffer *drv_rec =
         pvr_volcanic_cmd_buffer_from_handle(rec_cbs[0]);
      const uint32_t gen_before = drv_rec->cache_gen;
      assert(p_vkResetCommandBuffer(rec_cbs[0], 0U) == VK_SUCCESS);
      assert(drv_rec->cache_gen == gen_before + 1U);
      assert(!list_is_empty(&drv_rec->free_sub_cmds));
      const unsigned free_before = list_length(&drv_rec->free_sub_cmds);
      assert(free_before >= 1U);
      assert(p_vkBeginCommandBuffer(rec_cbs[0], &reuse_begin) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(rec_cbs[0], rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(rec_cbs[0], VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
      p_vkCmdDraw(rec_cbs[0], 3, 1, 0, 0);
      p_vkCmdEndRenderPass(rec_cbs[0]);
      assert(p_vkEndCommandBuffer(rec_cbs[0]) == VK_SUCCESS);
      assert(list_length(&drv_rec->free_sub_cmds) == free_before - 1U);

      /* A stream of single-use sizes should recycle idle datasets rather
       * than fill the slots reserved for concurrent rendering.
       */
      const uint32_t limit = MAX2(pvr_q->device->volcanic_rt_cache.count,
                                  PVR_VOLCANIC_RT_CACHE_REUSE_LIMIT);
      for (uint32_t i = 0; i < limit * 2; i++) {
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { { 0, 0 }, { 256U + i, 96U } },
            .layerCount = 1U,
         };
         assert(p_vkBeginCommandBuffer(rec_cbs[0], &reuse_begin) == VK_SUCCESS);
         p_vkCmdBeginRendering(rec_cbs[0], &ri);
         p_vkCmdEndRendering(rec_cbs[0]);
         assert(p_vkEndCommandBuffer(rec_cbs[0]) == VK_SUCCESS);
         assert(p_vkResetCommandBuffer(rec_cbs[0], 0) == VK_SUCCESS);
         assert(pvr_q->device->volcanic_rt_cache.count <= limit);
      }

      p_vkDestroyFence(device, rec_fence, NULL);
      p_vkDestroyCommandPool(device, rpool, NULL);
   }

   p_vkDestroySemaphore(device, sem_vs, NULL);
   p_vkDestroySemaphore(device, sem_frag, NULL);
   p_vkDestroyPipeline(device, blend_pipe, NULL);
   VkCommandBuffer cbs[4] = { gpu_cb, fb_cb, pipe_cb, single_gfx_cb };
   p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 4, cbs);

   struct transfer_test_image imgs[5] = { img_a, img_b, vol_img, ds_img, clr_img };
   for (unsigned i = 0; i < ARRAY_SIZE(imgs); i++) {
      p_vkUnmapMemory(device, imgs[i].memory);
      p_vkDestroyImage(device, imgs[i].image, NULL);
      p_vkFreeMemory(device, imgs[i].memory, NULL);
   }

   printf("Verified async GPU transfer (7 cached progs, CPU fallbacks, pixel merging, geom decoupling)\n");
}

static const uint32_t *uploaded_words(struct pvr_volcanic_cmd_buffer *cmd,
                                      pvr_dev_addr_t addr, unsigned count)
{
   list_for_each_entry (struct pvr_suballoc_bo, sbo, &cmd->suballoc_bo_list, link) {
      if (addr.addr >= sbo->dev_addr.addr &&
          addr.addr + sizeof(uint32_t) * count <= sbo->dev_addr.addr + sbo->size) {
         const uintptr_t off = addr.addr - sbo->dev_addr.addr;
         assert(sbo->bo && sbo->bo->bo && sbo->bo->bo->map);
         return (const uint32_t *)((const uint8_t *)sbo->bo->bo->map +
                                   sbo->offset + off);
      }
   }
   assert(false);
   return NULL;
}

static void inspect_ppp_terminate_words(struct pvr_volcanic_cmd_buffer *drv_cb,
                                        const struct pvr_volcanic_sub_cmd *sub_cmd,
                                        uint32_t *left_out,
                                        uint32_t *right_out,
                                        uint32_t *bottom_out)
{
   const uintptr_t bytes =
      (const uint8_t *)sub_cmd->control_stream.next -
      (const uint8_t *)sub_cmd->control_stream.start;
   const uint32_t qw_count = bytes / sizeof(uint64_t);
   assert(qw_count >= 1U);
   const uint64_t *qws =
      (const uint64_t *)sub_cmd->control_stream.start;
   const struct VOLCANIC_DCE_PPP_STATE_UPDATE upd =
      pvr_csb_unpack(&qws[qw_count - 1U], DCE_PPP_STATE_UPDATE);
   assert(upd.word_count == 3U && upd.addr.addr != 0ULL);

   const uint32_t *term_words = uploaded_words(drv_cb, upd.addr, upd.word_count);
   const struct VOLCANIC_TA_STATE_HEADER hdr =
      pvr_csb_unpack(&term_words[0], TA_STATE_HEADER);
   const struct VOLCANIC_TA_STATE_TERMINATE0 term0 =
      pvr_csb_unpack(&term_words[1], TA_STATE_TERMINATE0);
   const struct VOLCANIC_TA_STATE_TERMINATE1 term1 =
      pvr_csb_unpack(&term_words[2], TA_STATE_TERMINATE1);
   assert(hdr.pres_terminate);
   *left_out = term1.clip_left;
   *right_out = term0.clip_right;
   *bottom_out = term0.clip_bottom;
}

static void unpack_last_ppp_region_clip(const struct pvr_volcanic_sub_cmd *sub_cmd,
                                        uint32_t *left_out,
                                        uint32_t *right_out,
                                        uint32_t *top_out,
                                        uint32_t *bottom_out)
{
   assert(sub_cmd->last_ppp_valid && sub_cmd->last_ppp_count >= 8U);
   const struct VOLCANIC_TA_STATE_HEADER hdr =
      pvr_csb_unpack(&sub_cmd->last_ppp_words[0], TA_STATE_HEADER);
   assert(hdr.pres_ispctl && hdr.pres_region_clip);
   uint32_t idx = 2U; /* header + TA_STATE_ISPCTL */
   idx += hdr.pres_ispctl_fa ? 1U : 0U;
   idx += hdr.pres_ispctl_fb ? 1U : 0U;
   idx += hdr.pres_ispctl_ba ? 1U : 0U;
   idx += hdr.pres_ispctl_bb ? 1U : 0U;
   idx += hdr.pres_pds_data_addr ? 1U : 0U;
   idx += hdr.pres_pds_shader_table_fsr ? 1U : 0U;
   assert(idx + 1U < sub_cmd->last_ppp_count);
   const struct VOLCANIC_TA_REGION_CLIP0 rc0 =
      pvr_csb_unpack(&sub_cmd->last_ppp_words[idx], TA_REGION_CLIP0);
   const struct VOLCANIC_TA_REGION_CLIP1 rc1 =
      pvr_csb_unpack(&sub_cmd->last_ppp_words[idx + 1U], TA_REGION_CLIP1);
   *left_out = rc0.left;
   *right_out = rc0.right;
   *top_out = rc1.top;
   *bottom_out = rc1.bottom;
}

static void create_test_img_view(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                 VkDevice device,
                                 uint32_t w,
                                 uint32_t h,
                                 uint32_t layers,
                                 VkSampleCountFlagBits samples,
                                 VkFormat format,
                                 VkImageTiling tiling,
                                 VkImageUsageFlags usage,
                                 VkImageAspectFlags aspect,
                                 uint32_t mem_type_idx,
                                 VkImage *img_out,
                                 VkDeviceMemory *mem_out,
                                 VkImageView *view_out)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);

   const VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = { w, h, 1U },
      .mipLevels = 1U,
      .arrayLayers = layers,
      .samples = samples,
      .tiling = tiling,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   assert(p_vkCreateImage(device, &ici, NULL, img_out) == VK_SUCCESS);

   VkMemoryRequirements req = { 0 };
   p_vkGetImageMemoryRequirements(device, *img_out, &req);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = mem_type_idx,
   };
   assert(p_vkAllocateMemory(device, &mai, NULL, mem_out) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, *img_out, *mem_out, 0U) == VK_SUCCESS);

   const VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = *img_out,
      .viewType = layers > 1U ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {
         .aspectMask = aspect,
         .levelCount = 1U,
         .layerCount = layers,
      },
   };
   assert(p_vkCreateImageView(device, &ivci, NULL, view_out) == VK_SUCCESS);
}

/* Interpret just the address instructions from a single layered store. */
static void check_layer_address(const struct pvr_volcanic_sub_cmd *sub,
                                uint64_t base, uint64_t stride, unsigned layer)
{
   uint32_t slots[4] = { 0 }, temps[4] = { 0 };
   bool added = false, emitted = false;
   for (unsigned pos = 0, len; pos < sub->eot_usc_dwords; pos += len) {
      const uint32_t *w = sub->eot_usc_words + pos;
      len = pco_volcanic_packet_len(w, sub->eot_usc_dwords - pos);
      assert(len && len <= sub->eot_usc_dwords - pos);
      switch (pco_volcanic_classify_w0(w[0])) {
      case PCO_VOLCANIC_FAM_CTRL: {
         struct pco_volcanic_ctrl c;
         assert(pco_volcanic_decode_ctrl(w, len, &c, NULL));
         if (c.op == PCO_VOLCANIC_CTRL_LIMM) {
            assert(c.dst < 4);
            slots[c.dst] = c.imm;
         }
         break;
      }
      case PCO_VOLCANIC_FAM_INT: {
         struct pco_volcanic_int i;
         assert(pco_volcanic_decode_int(w, len, &i, NULL));
         const struct pco_volcanic_reg src[] = { i.src0, i.src1, i.src2 };
         uint32_t v[3];
         for (unsigned j = 0; j < 3; j++) {
            const unsigned k = src[j].index;
            switch (src[j].bank) {
            case PCO_VOLCANIC_BANK_SLOT:
               assert(k < ARRAY_SIZE(slots));
               v[j] = slots[k];
               break;
            case PCO_VOLCANIC_BANK_TEMP:
               assert(k < ARRAY_SIZE(temps));
               v[j] = temps[k];
               break;
            case PCO_VOLCANIC_BANK_SC:
               assert(k == 0);
               v[j] = 0;
               break;
            case PCO_VOLCANIC_BANK_SR:
               assert(k == PCO_VOLCANIC_SR_RENDER_TGT_ID);
               v[j] = layer;
               break;
            default: assert(false);
            }
         }
         assert(i.dest_mask && i.dst0.index < 4);
         assert(i.dst0.bank == PCO_VOLCANIC_BANK_SLOT || i.dst0.bank == PCO_VOLCANIC_BANK_TEMP);
         uint32_t *dst = (i.dst0.bank == PCO_VOLCANIC_BANK_SLOT ? slots : temps) + i.dst0.index;
         if (i.dst_fmt == PCO_VOLCANIC_INT_FMT_U64) {
            assert(!added && i.res_fmt == PCO_VOLCANIC_INT_ALU_ADD);
            assert(i.src0_fmt == PCO_VOLCANIC_INT_FMT_U64 &&
                   i.src1_fmt == PCO_VOLCANIC_INT_FMT_U32 &&
                   i.src2_fmt == PCO_VOLCANIC_INT_FMT_U8);
            assert(i.src0.bank == PCO_VOLCANIC_BANK_SLOT && i.src0.index == 0);
            assert(i.src1.bank == PCO_VOLCANIC_BANK_TEMP && i.src1.index == 0);
            assert(i.src2.bank == PCO_VOLCANIC_BANK_SLOT && i.src2.index == 1);
            assert(v[0] == (uint32_t)base && v[1] == (uint32_t)(layer * stride));
            assert(v[2] == (base >> 32) + ((layer * stride) >> 32));
            const uint64_t result = ((uint64_t)v[2] << 32 | v[0]) + v[1];
            assert(i.dst0.bank == PCO_VOLCANIC_BANK_SLOT && i.dst0.index == 0);
            dst[0] = result;
            dst[1] = result >> 32;
            added = true;
         } else {
            assert(i.dst_fmt == PCO_VOLCANIC_INT_FMT_U32);
            switch (i.res_fmt) {
            case PCO_VOLCANIC_INT_ALU_ADD:
               *dst = v[0] + v[1];
               break;
            case PCO_VOLCANIC_INT_ALU_MUL:
               *dst = v[0] * v[2];
               break;
            case PCO_VOLCANIC_INT_ALU_MAD:
               *dst = v[0] * v[2] + v[1];
               break;
            default: assert(false);
            }
         }
         break;
      }
      case PCO_VOLCANIC_FAM_BIT_LUT16: {
         struct pco_volcanic_bit b;
         assert(pco_volcanic_decode_bit(w, len, &b, NULL));
         assert(b.sh_c == 2 && b.lut == 0xaaaa && b.src0.bank == PCO_VOLCANIC_BANK_SC &&
                b.src0.index == 39 && b.src1.bank == PCO_VOLCANIC_BANK_TEMP &&
                b.dst0.bank == PCO_VOLCANIC_BANK_TEMP && b.src1.index < 4 && b.dst0.index < 4);
         temps[b.dst0.index] = temps[b.src1.index] >> 16;
         break;
      }
      case PCO_VOLCANIC_FAM_PSB_WR: {
         struct pco_volcanic_psb_wr wr;
         assert(pco_volcanic_decode_psb_wr(w, len, &wr, NULL));
         assert(added && !emitted && wr.src0.bank == PCO_VOLCANIC_BANK_SLOT && !wr.src0.index);
         const uint64_t addr = base + layer * stride;
         assert(slots[0] == (uint32_t)addr);
         assert(slots[1] == ((sub->pbe_state_words[0][1] & ~0x1fffU) | (addr >> 32)));
         assert(slots[2] == sub->pbe_state_words[0][2]);
         emitted = true;
         break;
      }
      default: assert(false);
      }
   }
   assert(emitted);
}

static void check_subpass_ds_resolve(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                      VkDevice device, VkCommandBuffer cb,
                                      const VkImageView views[2])
{
   LOAD_DEV(vkCreateRenderPass2);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdNextSubpass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkDestroyRenderPass);

   const VkImageLayout layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   VkAttachmentDescription2 atts[2];
   for (unsigned i = 0; i < 2; ++i) {
      atts[i] = (VkAttachmentDescription2){
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = VK_FORMAT_D24_UNORM_S8_UINT,
         .samples = i ? VK_SAMPLE_COUNT_1_BIT : VK_SAMPLE_COUNT_4_BIT,
         .loadOp = i ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = i ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = layout,
         .finalLayout = layout,
      };
      atts[i].stencilLoadOp = atts[i].loadOp;
      atts[i].stencilStoreOp = atts[i].storeOp;
   }
   const VkAttachmentReference2 src = {
      .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2, .layout = layout,
   };
   VkAttachmentReference2 dst = src;
   dst.attachment = 1;
   VkSubpassDescriptionDepthStencilResolve resolve = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE,
      .pDepthStencilResolveAttachment = &dst,
   };
   VkSubpassDescription2 subpasses[2] = {
      { .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, .pDepthStencilAttachment = &src },
      { .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2, .pDepthStencilAttachment = &src,
        .pNext = &resolve },
   };
   const VkSubpassDependency2 dep = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2, .dstSubpass = 1,
      .srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
      .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
   };
   struct pvr_volcanic_cmd_buffer *cmd = pvr_volcanic_cmd_buffer_from_handle(cb);
   for (unsigned mask = 1; mask <= 3; ++mask) {
      resolve.depthResolveMode = mask & 1 ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT : VK_RESOLVE_MODE_NONE;
      resolve.stencilResolveMode = mask & 2 ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT : VK_RESOLVE_MODE_NONE;
      VkRenderPass pass;
      assert(p_vkCreateRenderPass2(device, &(VkRenderPassCreateInfo2){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
         .attachmentCount = 2, .pAttachments = atts,
         .subpassCount = 2, .pSubpasses = subpasses,
         .dependencyCount = 1, .pDependencies = &dep,
      }, NULL, &pass) == VK_SUCCESS);
      assert(!pvr_volcanic_render_pass_from_handle(pass)->subpasses[1].merges_with_prev);
      VkFramebuffer fb;
      assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = pass,
         .attachmentCount = 2, .pAttachments = views, .width = 32, .height = 32, .layers = 1,
      }, NULL, &fb) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = pass, .framebuffer = fb, .renderArea.extent = { 32, 32 },
         .clearValueCount = 1, .pClearValues = &(VkClearValue){ .depthStencil = { 0.5f, 37 } },
      }, VK_SUBPASS_CONTENTS_INLINE);
      assert(!cmd->resolve_mask);
      p_vkCmdNextSubpass(cb, VK_SUBPASS_CONTENTS_INLINE);
      const struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
      assert(sub && sub->samples == 4 && sub->has_resolve_attachment);
      assert(sub->depth_store == !!(mask & 1) && sub->stencil_store == !!(mask & 2));
      assert(cmd->resolve_mask == (mask << PVR_VOLCANIC_RESOLVE_DEPTH));
      assert(cmd->attachments[1].used_views == 1);
      p_vkCmdEndRenderPass(cb);
      assert(!cmd->resolve_mask && cmd->status == VK_SUCCESS);
      const struct pvr_volcanic_sub_cmd *last =
         list_last_entry(&cmd->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      assert(last->samples == 1 && last->draw_count);
      assert(last->any_draw_writes_stencil == !!(mask & 2));
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, pass, NULL);
   }
}

static void check_load_tile_clip_cases(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   const VkCommandBufferAllocateInfo *cb_alloc,
   const VkGraphicsPipelineCreateInfo *gp_ci,
   uint32_t mem_type_idx)
{
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkResetCommandBuffer);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBeginRendering);
   LOAD_DEV(vkCmdEndRendering);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdSetViewport);
   LOAD_DEV(vkCmdSetScissor);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdClearAttachments);
   LOAD_DEV(vkCmdResolveImage);

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   const char *ltc_env = getenv("PVR_VOLCANIC_LOAD_TILE_CLIP");
   const bool ltc_on = ltc_env && strcmp(ltc_env, "1") == 0;
   const char *rc_env = getenv("PVR_VOLCANIC_REGION_CLIP");
   const bool rc_on = rc_env && strcmp(rc_env, "1") == 0;
   assert(pvr_dev->volcanic.load_tile_clip == ltc_on);
   assert(pvr_dev->volcanic.region_clip == rc_on);

   VkImage c_img = VK_NULL_HANDLE, d_img = VK_NULL_HANDLE;
   VkImage u_img = VK_NULL_HANDLE, m_img = VK_NULL_HANDLE, l_img = VK_NULL_HANDLE;
   VkImage r_img = VK_NULL_HANDLE;
   VkDeviceMemory c_mem = VK_NULL_HANDLE, d_mem = VK_NULL_HANDLE;
   VkDeviceMemory u_mem = VK_NULL_HANDLE, m_mem = VK_NULL_HANDLE, l_mem = VK_NULL_HANDLE;
   VkDeviceMemory r_mem = VK_NULL_HANDLE;
   VkImageView c_view = VK_NULL_HANDLE, d_view = VK_NULL_HANDLE;
   VkImageView u_view = VK_NULL_HANDLE, m_view = VK_NULL_HANDLE, l_view = VK_NULL_HANDLE;
   VkImageView r_view = VK_NULL_HANDLE;

   create_test_img_view(p_vkGetDeviceProcAddr, device, 256U, 256U, 1U,
                        VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_TILING_LINEAR,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT, mem_type_idx,
                        &c_img, &c_mem, &c_view);
   create_test_img_view(p_vkGetDeviceProcAddr, device, 256U, 256U, 1U,
                        VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_D32_SFLOAT,
                        VK_IMAGE_TILING_OPTIMAL,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                        VK_IMAGE_ASPECT_DEPTH_BIT, mem_type_idx,
                        &d_img, &d_mem, &d_view);
   create_test_img_view(p_vkGetDeviceProcAddr, device, 100U, 84U, 1U,
                        VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_TILING_LINEAR,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT, mem_type_idx,
                        &u_img, &u_mem, &u_view);
   create_test_img_view(p_vkGetDeviceProcAddr, device, 256U, 256U, 1U,
                        VK_SAMPLE_COUNT_4_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_TILING_OPTIMAL,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                           VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT, mem_type_idx,
                        &m_img, &m_mem, &m_view);
   create_test_img_view(p_vkGetDeviceProcAddr, device, 256U, 256U, 2U,
                        VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_TILING_OPTIMAL,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT, mem_type_idx,
                        &l_img, &l_mem, &l_view);
   create_test_img_view(p_vkGetDeviceProcAddr, device, 256U, 256U, 1U,
                        VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_TILING_OPTIMAL,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT, mem_type_idx,
                        &r_img, &r_mem, &r_view);

   const VkAttachmentDescription load_ds_atts[2] = {
      {
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      },
      {
         .format = VK_FORMAT_D32_SFLOAT,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      },
   };
   const VkAttachmentReference cref0 = { 0U, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   const VkAttachmentReference dref1 = { 1U, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
   const VkSubpassDescription sp_ds = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U, .pColorAttachments = &cref0,
      .pDepthStencilAttachment = &dref1,
   };
   const VkSubpassDescription sp_c = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U, .pColorAttachments = &cref0,
   };
   VkRenderPass rp_load_ds = VK_NULL_HANDLE, rp_clr = VK_NULL_HANDLE;
   VkRenderPass rp_msaa = VK_NULL_HANDLE, rp_load_c = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2U, .pAttachments = load_ds_atts,
      .subpassCount = 1U, .pSubpasses = &sp_ds,
   }, NULL, &rp_load_ds) == VK_SUCCESS);

   VkAttachmentDescription clr_att = load_ds_atts[0];
   clr_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U, .pAttachments = &clr_att,
      .subpassCount = 1U, .pSubpasses = &sp_c,
   }, NULL, &rp_clr) == VK_SUCCESS);

   VkAttachmentDescription msaa_att = load_ds_atts[0];
   msaa_att.samples = VK_SAMPLE_COUNT_4_BIT;
   msaa_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   const VkAttachmentReference resolve_ref = { 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   VkSubpassDescription sp_msaa = sp_c;
   sp_msaa.pResolveAttachments = &resolve_ref;
   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2U,
      .pAttachments = (VkAttachmentDescription[]){ msaa_att, load_ds_atts[0] },
      .subpassCount = 1U, .pSubpasses = &sp_msaa,
   }, NULL, &rp_msaa) == VK_SUCCESS);

   VkRenderPass rp_chain = VK_NULL_HANDLE;
   const VkAttachmentReference ms_input = { 0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   const VkSubpassDescription after_resolve = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .inputAttachmentCount = 1, .pInputAttachments = &ms_input,
      .colorAttachmentCount = 1, .pColorAttachments = &resolve_ref,
   };
   const VkSubpassDependency resolve_dep = {
      .srcSubpass = 0, .dstSubpass = 1,
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT |
                       VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
   };
   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2U,
      .pAttachments = (VkAttachmentDescription[]){ msaa_att, load_ds_atts[0] },
      .subpassCount = 2U,
      .pSubpasses = (VkSubpassDescription[]){ sp_msaa, after_resolve },
      .dependencyCount = 1, .pDependencies = &resolve_dep,
   }, NULL, &rp_chain) == VK_SUCCESS);

   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U, .pAttachments = &load_ds_atts[0],
      .subpassCount = 1U, .pSubpasses = &sp_c,
   }, NULL, &rp_load_c) == VK_SUCCESS);

   VkImageView ds_views[2] = { c_view, d_view };
   VkFramebuffer fb_load_ds = VK_NULL_HANDLE, fb_clr = VK_NULL_HANDLE;
   VkFramebuffer fb_msaa = VK_NULL_HANDLE, fb_layer = VK_NULL_HANDLE, fb_unalign = VK_NULL_HANDLE;
   assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp_load_ds, .attachmentCount = 2U, .pAttachments = ds_views,
      .width = 256U, .height = 256U, .layers = 1U,
   }, NULL, &fb_load_ds) == VK_SUCCESS);
   assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp_clr, .attachmentCount = 1U, .pAttachments = &c_view,
      .width = 256U, .height = 256U, .layers = 1U,
   }, NULL, &fb_clr) == VK_SUCCESS);
   assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp_msaa, .attachmentCount = 2U,
      .pAttachments = (VkImageView[]){ m_view, r_view },
      .width = 256U, .height = 256U, .layers = 1U,
   }, NULL, &fb_msaa) == VK_SUCCESS);
   VkFramebuffer fb_chain = VK_NULL_HANDLE;
   assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp_chain, .attachmentCount = 2U,
      .pAttachments = (VkImageView[]){ m_view, r_view },
      .width = 256U, .height = 256U, .layers = 1U,
   }, NULL, &fb_chain) == VK_SUCCESS);
   assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp_load_c, .attachmentCount = 1U, .pAttachments = &l_view,
      .width = 256U, .height = 256U, .layers = 2U,
   }, NULL, &fb_layer) == VK_SUCCESS);
   assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp_load_c, .attachmentCount = 1U, .pAttachments = &u_view,
      .width = 100U, .height = 84U, .layers = 1U,
   }, NULL, &fb_unalign) == VK_SUCCESS);

   const VkDynamicState dyn_states[2] = {
      VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
   };
   const VkPipelineDynamicStateCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2U, .pDynamicStates = dyn_states,
   };
   const VkPipelineDepthStencilStateCreateInfo ds_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_LESS,
   };
   const VkPipelineMultisampleStateCreateInfo ms1_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineMultisampleStateCreateInfo ms4_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_4_BIT,
   };
   VkGraphicsPipelineCreateInfo clip_gp = *gp_ci;
   clip_gp.pDynamicState = &dyn_ci;
   clip_gp.pDepthStencilState = &ds_ci;
   clip_gp.pMultisampleState = &ms1_ci;
   clip_gp.renderPass = rp_load_ds;
   VkPipeline pipe_ds = VK_NULL_HANDLE, pipe_ms4 = VK_NULL_HANDLE, pipe_c = VK_NULL_HANDLE;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &clip_gp, NULL, &pipe_ds) == VK_SUCCESS);
   clip_gp.renderPass = rp_load_c;
   clip_gp.pDepthStencilState = NULL;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &clip_gp, NULL, &pipe_c) == VK_SUCCESS);
   clip_gp.renderPass = rp_msaa;
   clip_gp.pMultisampleState = &ms4_ci;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &clip_gp, NULL, &pipe_ms4) == VK_SUCCESS);

   /* CSF5: the primary fragment DOUTU allocates TEMP per pixel. Only a
    * sample-rate shader needs a separate set for each of the four samples.
    */
   VkPipelineMultisampleStateCreateInfo full_rate = ms4_ci;
   full_rate.sampleShadingEnable = VK_TRUE;
   full_rate.minSampleShading = 1.0f;
   clip_gp.pMultisampleState = &full_rate;
   VkPipeline pipe_full;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &clip_gp, NULL, &pipe_full) == VK_SUCCESS);
   for (unsigned i = 0; i < 2; i++) {
      const struct pvr_volcanic_pipeline *pipe =
         pvr_volcanic_pipeline_from_handle(i ? pipe_full : pipe_ms4);
      uint64_t src0;
      memcpy(&src0, pipe->graphics.fs_pds_blob, sizeof(src0));
      const struct VOLCANIC_PDSINST_DOUT_FIELDS_DOUTU_SRC0 doutu =
         pvr_csb_unpack(&src0, PDSINST_DOUT_FIELDS_DOUTU_SRC0);
      const unsigned temps = pipe->graphics.fs_usc_temps;
      assert(temps > 0 && temps <= 63);
      assert(doutu.sample_rate == (i ? VOLCANIC_PDSINST_DOUTU_SAMPLE_RATE_FULL
                                     : VOLCANIC_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE));
      assert(doutu.temps == DIV_ROUND_UP(temps * (i ? 4 : 1), 2));
   }
   p_vkDestroyPipeline(device, pipe_full, NULL);

   VkCommandBuffer cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb) == VK_SUCCESS);
   struct pvr_volcanic_cmd_buffer *drv_cb = pvr_volcanic_cmd_buffer_from_handle(cb);
   const VkCommandBufferBeginInfo cbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   const VkViewport vp256 = { 0.0f, 0.0f, 256.0f, 256.0f, 0.0f, 1.0f };
   const VkRect2D sc40 = { { 40, 40 }, { 20, 20 } };
   const VkClearValue clr_vals[2] = {
      { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } },
      { .depthStencil = { 1.0f, 0U } },
   };

   /* Case A: 256x256 LOAD_OP_LOAD + depth LOAD/STORE, single draw in tile (1, 1). */
   assert(p_vkBeginCommandBuffer(cb, &cbi) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp_load_ds, .framebuffer = fb_load_ds,
      .renderArea = { { 0, 0 }, { 256, 256 } },
      .clearValueCount = 2U, .pClearValues = clr_vals,
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_ds);
   p_vkCmdSetViewport(cb, 0U, 1U, &vp256);
   p_vkCmdSetScissor(cb, 0U, 1U, &sc40);
   p_vkCmdDraw(cb, 3U, 1U, 0U, 0U);
   p_vkCmdEndRenderPass(cb);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);

   struct pvr_volcanic_sub_cmd *sub = list_last_entry(
      &drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   uint32_t tl = 0U, tr = 0U, tb = 0U;
   inspect_ppp_terminate_words(drv_cb, sub, &tl, &tr, &tb);
   uint32_t rl = 0U, rr = 0U, rt_y = 0U, rb = 0U;
   unpack_last_ppp_region_clip(sub, &rl, &rr, &rt_y, &rb);
   const struct VOLCANIC_PBESTATE_REG_WORD1 prw1 =
      pvr_csb_unpack(&sub->pbe_reg_words[0][1], PBESTATE_REG_WORD1);
   const struct VOLCANIC_CR_ZLS_WORD1 zw1 =
      pvr_csb_unpack(&sub->zls_words[1], CR_ZLS_WORD1);
   if (ltc_on) {
      assert(tl == 1U && tr == 1U && tb == 1U);
      assert(prw1.minclip_x == 32U && prw1.maxclip_x == 63U);
      assert(prw1.minclip_y == 32U && prw1.maxclip_y == 63U);
      assert(zw1.min_x == 32U && zw1.max_x_m1 == 63U);
      assert(zw1.min_y == 32U && zw1.max_y_m1 == 63U);
   } else {
      assert(tl == 0U && tr == 7U && tb == 7U);
      assert(prw1.minclip_x == 0U && prw1.maxclip_x == 255U);
      assert(zw1.min_x == 0U && zw1.max_x_m1 == 255U);
   }
   if (rc_on)
      assert(rl == 1U && rr == 1U && rt_y == 1U && rb == 1U);
   else
      assert(rl == 0U && rr == 7U && rt_y == 0U && rb == 7U);

   /* Case B: Unaligned 100x84 linear renderArea=(10,10,70,60), scissor=(16,16,40,40). */
   assert(p_vkResetCommandBuffer(cb, 0U) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cb, &cbi) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp_load_c, .framebuffer = fb_unalign,
      .renderArea = { { 10, 10 }, { 70, 60 } },
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_c);
   const VkViewport vp_u = { 0.0f, 0.0f, 100.0f, 84.0f, 0.0f, 1.0f };
   const VkRect2D sc_u = { { 16, 16 }, { 40, 40 } };
   p_vkCmdSetViewport(cb, 0U, 1U, &vp_u);
   p_vkCmdSetScissor(cb, 0U, 1U, &sc_u);
   p_vkCmdDraw(cb, 3U, 1U, 0U, 0U);
   p_vkCmdEndRenderPass(cb);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
   sub = list_last_entry(&drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   inspect_ppp_terminate_words(drv_cb, sub, &tl, &tr, &tb);
   const struct VOLCANIC_PBESTATE_REG_WORD1 prw1_u =
      pvr_csb_unpack(&sub->pbe_reg_words[0][1], PBESTATE_REG_WORD1);
   if (ltc_on) {
      assert(tl == 0U && tr == 1U && tb == 1U);
      assert(prw1_u.minclip_x == 10U && prw1_u.maxclip_x == 63U);
      assert(prw1_u.minclip_y == 10U && prw1_u.maxclip_y == 63U);
   } else {
      assert(tl == 0U && tr == 3U && tb == 2U);
      assert(prw1_u.minclip_x == 10U && prw1_u.maxclip_x == 79U);
      assert(prw1_u.minclip_y == 10U && prw1_u.maxclip_y == 69U);
   }

   /* With no geometry shader, DCE must skip the adjacent vertices rather
    * than consuming them as vertices of a triangle list.
    */
   static const struct {
      VkPrimitiveTopology topology;
      uint32_t packet;
   } adjacent[] = {
      { VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
        VOLCANIC_DCE_PRIM_TOPOLOGY_LINE_LIST_WITH_ADJACENCY },
      { VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY,
        VOLCANIC_DCE_PRIM_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY },
      { VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
        VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY },
      { VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY,
        VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(adjacent); ++i) {
      VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = adjacent[i].topology,
      };
      VkGraphicsPipelineCreateInfo gp = clip_gp;
      gp.pInputAssemblyState = &ia;
      gp.pMultisampleState = &ms1_ci;
      gp.renderPass = rp_clr;
      VkPipeline pipe;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp, NULL, &pipe) == VK_SUCCESS);
      assert(p_vkResetCommandBuffer(cb, 0) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cb, &cbi) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp_clr, .framebuffer = fb_clr,
         .renderArea.extent = { 256, 256 }, .clearValueCount = 1, .pClearValues = clr_vals,
      }, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      p_vkCmdSetViewport(cb, 0, 1, &vp256);
      p_vkCmdSetScissor(cb, 0, 1, &sc40);
      p_vkCmdDraw(cb, 12, 1, 0, 0);
      p_vkCmdEndRenderPass(cb);
      assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
      sub = list_last_entry(&drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      /* Three draw words followed by the PPP terminator. */
      const uint64_t *end = sub->control_stream.next;
      assert(end - (const uint64_t *)sub->control_stream.start >= 4);
      const struct VOLCANIC_DCE_DRAW0 draw = pvr_csb_unpack(end - 4, DCE_DRAW0);
      assert(draw.primitive_topology == adjacent[i].packet);
      p_vkDestroyPipeline(device, pipe, NULL);
   }

   /* Case C: Fallback gates (LOAD_OP_CLEAR, MSAA 4x, layered=2, dynamic resolve). */
   assert(p_vkResetCommandBuffer(cb, 0U) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cb, &cbi) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp_clr, .framebuffer = fb_clr,
      .renderArea = { { 0, 0 }, { 256, 256 } },
      .clearValueCount = 1U, .pClearValues = clr_vals,
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_c);
   p_vkCmdSetViewport(cb, 0U, 1U, &vp256);
   p_vkCmdSetScissor(cb, 0U, 1U, &sc40);
   p_vkCmdDraw(cb, 3U, 1U, 0U, 0U);
   p_vkCmdEndRenderPass(cb);
   sub = list_last_entry(&drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   inspect_ppp_terminate_words(drv_cb, sub, &tl, &tr, &tb);
   assert(tl == 0U && tr == 7U && tb == 7U);

   p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp_msaa, .framebuffer = fb_msaa,
      .renderArea = { { 0, 0 }, { 256, 256 } },
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_ms4);
   p_vkCmdSetViewport(cb, 0U, 1U, &vp256);
   p_vkCmdSetScissor(cb, 0U, 1U, &sc40);
   p_vkCmdDraw(cb, 3U, 1U, 0U, 0U);
   p_vkCmdEndRenderPass(cb);
   const struct pvr_volcanic_sub_cmd *resolved = list_last_entry(
      &drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   assert(drv_cb->status == VK_SUCCESS);
   assert(resolved->samples == 1 && resolved->draw_count == 1);
   sub = list_entry(resolved->link.prev, struct pvr_volcanic_sub_cmd, link);
   assert(sub->samples == 4 && sub->has_resolve_attachment);
   assert(sub->color_store_mask == 1 && sub->disable_pixel_merging);
   inspect_ppp_terminate_words(drv_cb, sub, &tl, &tr, &tb);
   assert(tl == 0U && tr == 7U && tb == 7U);

   /* A multisample input must not change the single-sample render target. */
   LOAD_DEV(vkCmdNextSubpass);
   p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp_chain, .framebuffer = fb_chain,
      .renderArea = { { 0, 0 }, { 256, 256 } },
   }, VK_SUBPASS_CONTENTS_INLINE);
   assert(drv_cb->current_sub_cmd->samples == VK_SAMPLE_COUNT_4_BIT);
   assert(drv_cb->current_sub_cmd->rt_dataset->samples == VK_SAMPLE_COUNT_4_BIT);
   p_vkCmdNextSubpass(cb, VK_SUBPASS_CONTENTS_INLINE);
   assert(drv_cb->status == VK_SUCCESS);
   assert(drv_cb->current_sub_cmd->samples == VK_SAMPLE_COUNT_1_BIT);
   assert(drv_cb->current_sub_cmd->rt_dataset->samples == VK_SAMPLE_COUNT_1_BIT);
   p_vkCmdEndRenderPass(cb);

   p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp_load_c, .framebuffer = fb_layer,
      .renderArea = { { 0, 0 }, { 256, 256 } },
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_c);
   p_vkCmdSetViewport(cb, 0U, 1U, &vp256);
   p_vkCmdSetScissor(cb, 0U, 1U, &sc40);
   p_vkCmdDraw(cb, 3U, 1U, 0U, 0U);
   p_vkCmdEndRenderPass(cb);
   sub = list_last_entry(&drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   inspect_ppp_terminate_words(drv_cb, sub, &tl, &tr, &tb);
   assert(tl == 0U && tr == 7U && tb == 7U);
   unpack_last_ppp_region_clip(sub, &rl, &rr, &rt_y, &rb);
   assert(rl == 0U && rr == 7U && rt_y == 0U && rb == 7U);

   struct pvr_image *layered = pvr_image_from_handle(l_img);
   assert(sub->layers == 2);
   for (unsigned l = 0; l < 2; l++)
      check_layer_address(sub, layered->dev_addr.addr, layered->planes[0].layer_size, l);

   /* Empty layers still need a primitive so their background clear runs. */
   p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp_clr, .framebuffer = fb_layer,
      .renderArea = { { 0, 0 }, { 256, 256 } },
      .clearValueCount = 1U, .pClearValues = clr_vals,
   }, VK_SUBPASS_CONTENTS_INLINE);
   sub = drv_cb->current_sub_cmd;
   p_vkCmdEndRenderPass(cb);
   assert(sub->layers == 2 && sub->draw_count == 1);
   const uint64_t *qws = (const uint64_t *)sub->control_stream.start;
   assert((const uint64_t *)sub->control_stream.next - qws >= 13);
   const struct VOLCANIC_DCE_PPP_STATE_UPDATE upd =
      pvr_csb_unpack(&qws[6], DCE_PPP_STATE_UPDATE);
   const struct VOLCANIC_DCE_SHADER_STATE0 vs = pvr_csb_unpack(&qws[7], DCE_SHADER_STATE0);
   const struct VOLCANIC_DCE_DRAW2 draw = pvr_csb_unpack(&qws[12], DCE_DRAW2);
   assert(vs.output_size == 5 && vs.input_size_m1 == 4);
   assert(upd.word_count >= 8);
   const uint32_t *ppp = uploaded_words(drv_cb, upd.addr, upd.word_count);
   const struct VOLCANIC_TA_OUTPUT_SEL sel =
      pvr_csb_unpack(&ppp[upd.word_count - 8], TA_OUTPUT_SEL);
   assert(sel.vtxsize == 5 && sel.render_tgt_pres && !sel.vpt_tgt_pres);
   assert(uploaded_words(drv_cb, draw.draw_data_addr, 4)[0] == 6);

   /* Record only: exercise base carry, low product overflow and stride
    * above 4 GiB without allocating or submitting a multi-GiB image.
    */
   const uint64_t strides[] = {
      0x8000, 0x1000000, 0x1020000, 0xfffff000,
      UINT64_C(0x100000000), UINT64_C(0x18000f000),
   };
   const uint64_t addr = UINT64_C(0x12afffff000);
   const uint64_t saved_addr = layered->dev_addr.addr;
   const uint64_t saved_pitch = layered->planes[0].layer_size;
   for (unsigned i = 0; i < ARRAY_SIZE(strides); i++) {
      layered->dev_addr.addr = addr;
      layered->planes[0].layer_size = strides[i];
      p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp_load_c, .framebuffer = fb_layer,
         .renderArea = { { 0, 0 }, { 256, 256 } },
      }, VK_SUBPASS_CONTENTS_INLINE);
      for (unsigned l = 0; l < 256; l++)
         check_layer_address(drv_cb->current_sub_cmd, addr, strides[i], l);
      p_vkCmdEndRenderPass(cb);
   }
   layered->dev_addr.addr = saved_addr;
   layered->planes[0].layer_size = saved_pitch;

   const VkRenderingAttachmentInfo dyn_res_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = m_view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT,
      .resolveImageView = r_view,
      .resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   p_vkCmdBeginRendering(cb, &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { 256, 256 } },
      .layerCount = 1U,
      .colorAttachmentCount = 1U, .pColorAttachments = &dyn_res_att,
   });
   /* The shim does not rasterize. Inspect the clear's sample mask before
    * any regular draw can emit a mask of its own.
    */
   p_vkCmdClearAttachments(cb, 1, &(VkClearAttachment){
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .clearValue = clr_vals[0],
   }, 1, &(VkClearRect){ .rect = sc40, .layerCount = 1 });
   const struct util_dynarray *clear_cs =
      &drv_cb->current_sub_cmd->control_stream.deferred_cs_mem;
   assert(clear_cs->size >= 5 * sizeof(uint64_t));
   const uint64_t *clear_words = clear_cs->data;
   const struct VOLCANIC_DCE_SAMPLE_MASK mask =
      pvr_csb_unpack(&clear_words[4], DCE_SAMPLE_MASK);
   assert(mask.sample_mask == 0xfU);
   p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_ms4);
   p_vkCmdSetViewport(cb, 0U, 1U, &vp256);
   p_vkCmdSetScissor(cb, 0U, 1U, &sc40);
   p_vkCmdDraw(cb, 3U, 1U, 0U, 0U);
   p_vkCmdEndRendering(cb);
   sub = list_last_entry(&drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   inspect_ppp_terminate_words(drv_cb, sub, &tl, &tr, &tb);
   assert(tl == 0U && tr == 7U && tb == 7U);
   unpack_last_ppp_region_clip(sub, &rl, &rr, &rt_y, &rb);
   assert(rl == 0U && rr == 7U && rt_y == 0U && rb == 7U);

   assert(sub->samples == 1 && sub->draw_count == 1);
   assert(!drv_cb->resolve_mask && !drv_cb->in_render_pass);
   const VkImageResolve partial = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .srcOffset = { 13, 9, 0 }, .dstOffset = { 5, 7, 0 },
      .extent = { 64, 32, 1 },
   };
   const struct pvr_volcanic_upload_chunk before = drv_cb->shared_regs_upload;
   const uint32_t app_gen = drv_cb->draw.push_const_gen;
   p_vkCmdResolveImage(cb, m_img, VK_IMAGE_LAYOUT_GENERAL,
                       r_img, VK_IMAGE_LAYOUT_GENERAL, 1, &partial);
   assert(drv_cb->draw.push_const_gen == app_gen);

   /* The full resolve above uses the same VS. Its cached constants must
    * not replace the new destination transform and source texel range.
    */
   const float rect[] = {
      5.0f / 128 - 1, 7.0f / 128 - 1, 64.0f / 128, 32.0f / 128,
      13.0f, 9.0f, 64.0f, 32.0f,
   };
   const struct pvr_volcanic_upload_chunk after = drv_cb->shared_regs_upload;
   assert(after.bo);
   const uint32_t *words = uploaded_words(drv_cb, after.bo->dev_addr,
                                          after.next_offset / 4);
   bool found_rect = false;
   for (unsigned i = before.bo == after.bo ? before.next_offset / 4 : 0;
        i + ARRAY_SIZE(rect) <= after.next_offset / 4; i++) {
      if (memcmp(&words[i], rect, sizeof(rect)) == 0) {
         found_rect = true;
         break;
      }
   }
   assert(found_rect);
   resolved = list_last_entry(&drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   assert(resolved != sub && resolved->type == PVR_SUB_CMD_TYPE_GRAPHICS);
   assert(resolved->samples == 1 && resolved->draw_count == 1);
   assert(resolved->color_load_mask == 1 && resolved->color_store_mask == 1);

   /* A suspended render must store both source aspects even for DONT_CARE.
    * Only the final instance may resolve, and NONE must not select a sibling.
    */
   VkImage zs_img[2];
   VkImageView zs_view[2];
   VkDeviceMemory zs_mem[2];
   for (unsigned i = 0; i < 2; ++i) {
      create_test_img_view(p_vkGetDeviceProcAddr, device, 32, 32, 1,
                           i ? VK_SAMPLE_COUNT_1_BIT : VK_SAMPLE_COUNT_4_BIT,
                           VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_TILING_OPTIMAL,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                           mem_type_idx, &zs_img[i], &zs_mem[i], &zs_view[i]);
   }
   const VkRenderingAttachmentInfo zs_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = zs_view[0],
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .resolveImageView = zs_view[1],
      .resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
   };
   VkRenderingAttachmentInfo unused = zs_att;
   unused.resolveMode = VK_RESOLVE_MODE_NONE;
   for (unsigned s = 0; s < 2; ++s) {
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .flags = VK_RENDERING_SUSPENDING_BIT,
         .renderArea = { { 3, 4 }, { 16, 12 } },
         .layerCount = 1,
         .pDepthAttachment = s ? &unused : &zs_att,
         .pStencilAttachment = s ? &zs_att : &unused,
      };
      p_vkCmdBeginRendering(cb, &ri);
      sub = drv_cb->current_sub_cmd;
      assert(!drv_cb->resolve_mask && !sub->has_resolve_attachment);
      assert(sub->depth_store && sub->stencil_store);
      p_vkCmdEndRendering(cb);
      ri.flags = VK_RENDERING_RESUMING_BIT;
      p_vkCmdBeginRendering(cb, &ri);
      sub = drv_cb->current_sub_cmd;
      assert(sub->depth_load && sub->stencil_load);
      assert(!sub->depth_clear && !sub->stencil_clear);
      assert(sub->depth_store == !s && sub->stencil_store == !!s);
      assert(sub->zls_ds_addr.addr == pvr_image_from_handle(zs_img[0])->dev_addr.addr);
      p_vkCmdEndRendering(cb);
      assert(!drv_cb->resolve_mask && drv_cb->status == VK_SUCCESS);
      resolved = list_last_entry(&drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      assert(resolved->samples == 1 && resolved->draw_count);
      assert(resolved->zls_ds_addr.addr == pvr_image_from_handle(zs_img[1])->dev_addr.addr);
      assert(resolved->any_draw_writes_depth == !s);
      assert(resolved->any_draw_writes_stencil == !!s);
      assert(memcmp(&resolved->render_area, &ri.renderArea, sizeof(ri.renderArea)) == 0);
   }

   /* Case D: CmdClearAttachments single-layer clips vs layerCount=2 falls back. */
   const VkClearAttachment ca = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .colorAttachment = 0U,
      .clearValue = clr_vals[0],
   };
   const VkClearRect cr1 = { .rect = { { 64, 64 }, { 32, 32 } }, .layerCount = 1U };
   p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp_load_c, .framebuffer = fb_unalign,
      .renderArea = { { 0, 0 }, { 100, 84 } },
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdClearAttachments(cb, 1U, &ca, 1U, &cr1);
   p_vkCmdEndRenderPass(cb);
   sub = list_last_entry(&drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   inspect_ppp_terminate_words(drv_cb, sub, &tl, &tr, &tb);
   if (ltc_on)
      assert(tl == 2U && tr == 2U && tb == 2U);
   else
      assert(tl == 0U && tr == 3U && tb == 2U);

   const VkClearRect cr2 = { .rect = { { 64, 64 }, { 32, 32 } }, .layerCount = 2U };
   p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp_load_c, .framebuffer = fb_unalign,
      .renderArea = { { 0, 0 }, { 100, 84 } },
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdClearAttachments(cb, 1U, &ca, 1U, &cr2);
   p_vkCmdEndRenderPass(cb);
   sub = list_last_entry(&drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   inspect_ppp_terminate_words(drv_cb, sub, &tl, &tr, &tb);
   assert(tl == 0U && tr == 3U && tb == 2U);

   check_subpass_ds_resolve(p_vkGetDeviceProcAddr, device, cb, zs_view);

   /* A blend reads the clear registers before PBE conversion. Check all
    * four alpha codes, including 0.8333 just below 5/6: rounding to half
    * before UNORM conversion would move it above that boundary.
    */
   static const VkFormat packed_formats[] = {
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_A2R10G10B10_UNORM_PACK32,
      VK_FORMAT_B5G6R5_UNORM_PACK16,
   };
   VkImage packed_img[ARRAY_SIZE(packed_formats)];
   VkImageView packed_view[ARRAY_SIZE(packed_formats)];
   VkDeviceMemory packed_mem[ARRAY_SIZE(packed_formats)];
   static const float alpha[] = { 0.125f, 0.375f, 0.8333f, 0.875f };
   static const uint32_t ba[] = { 0x000038ff, 0x355538ff, 0x395538ff, 0x3c0038ff };
   for (unsigned i = 0; i < ARRAY_SIZE(packed_formats); i++) {
      const bool rgb565 = packed_formats[i] == VK_FORMAT_B5G6R5_UNORM_PACK16;
      create_test_img_view(p_vkGetDeviceProcAddr, device, 32U, 32U, 1U,
                           VK_SAMPLE_COUNT_1_BIT, packed_formats[i],
                           VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                           VK_IMAGE_ASPECT_COLOR_BIT, mem_type_idx,
                           &packed_img[i], &packed_mem[i], &packed_view[i]);
      for (unsigned j = 0; j < (rgb565 ? 1 : ARRAY_SIZE(alpha)); j++) {
         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = packed_view[i],
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue.color.float32 = { 0.125f, 0.375f, 0.625f, alpha[j] },
         };
         p_vkCmdBeginRendering(cb, &(VkRenderingInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea.extent = { 32, 32 }, .layerCount = 1,
            .colorAttachmentCount = 1, .pColorAttachments = &att,
         });
         /* Accumulate in logical RGB order; the PBE swizzles at store. */
         sub = drv_cb->current_sub_cmd;
         assert(sub);
         if (rgb565) {
            assert((sub->usc_clear_register[0] & 0xffffff) == 0x9f6020);
         } else {
            /* half(128/1023, 384/1023, 639/1023, j/3) */
            assert(sub->usc_clear_register[0] == 0x36023001);
            assert(sub->usc_clear_register[1] == ba[j]);
         }
         p_vkCmdEndRendering(cb);
      }
   }
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);

   p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1U, &cb);
   for (unsigned i = 0; i < ARRAY_SIZE(packed_formats); i++) {
      p_vkDestroyImageView(device, packed_view[i], NULL);
      p_vkDestroyImage(device, packed_img[i], NULL);
      p_vkFreeMemory(device, packed_mem[i], NULL);
   }
   p_vkDestroyPipeline(device, pipe_ms4, NULL);
   p_vkDestroyPipeline(device, pipe_c, NULL);
   p_vkDestroyPipeline(device, pipe_ds, NULL);
   p_vkDestroyFramebuffer(device, fb_unalign, NULL);
   p_vkDestroyFramebuffer(device, fb_layer, NULL);
   p_vkDestroyFramebuffer(device, fb_chain, NULL);
   p_vkDestroyFramebuffer(device, fb_msaa, NULL);
   p_vkDestroyFramebuffer(device, fb_clr, NULL);
   p_vkDestroyFramebuffer(device, fb_load_ds, NULL);
   p_vkDestroyRenderPass(device, rp_load_c, NULL);
   p_vkDestroyRenderPass(device, rp_chain, NULL);
   p_vkDestroyRenderPass(device, rp_msaa, NULL);
   p_vkDestroyRenderPass(device, rp_clr, NULL);
   p_vkDestroyRenderPass(device, rp_load_ds, NULL);
   p_vkDestroyImageView(device, r_view, NULL);
   p_vkDestroyImageView(device, l_view, NULL);
   p_vkDestroyImageView(device, m_view, NULL);
   p_vkDestroyImageView(device, u_view, NULL);
   for (unsigned i = 0; i < 2; ++i) {
      p_vkDestroyImageView(device, zs_view[i], NULL);
      p_vkDestroyImage(device, zs_img[i], NULL);
      p_vkFreeMemory(device, zs_mem[i], NULL);
   }
   p_vkDestroyImageView(device, d_view, NULL);
   p_vkDestroyImageView(device, c_view, NULL);
   p_vkDestroyImage(device, r_img, NULL);
   p_vkDestroyImage(device, l_img, NULL);
   p_vkDestroyImage(device, m_img, NULL);
   p_vkDestroyImage(device, u_img, NULL);
   p_vkDestroyImage(device, d_img, NULL);
   p_vkDestroyImage(device, c_img, NULL);
   p_vkFreeMemory(device, r_mem, NULL);
   p_vkFreeMemory(device, l_mem, NULL);
   p_vkFreeMemory(device, m_mem, NULL);
   p_vkFreeMemory(device, u_mem, NULL);
   p_vkFreeMemory(device, d_mem, NULL);
   p_vkFreeMemory(device, c_mem, NULL);
}
static void check_hotpath_cleanups_cases(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkPipeline comp_pipe,
   VkPipelineLayout playout,
   VkDescriptorSet dset)
{
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkResetCommandBuffer);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBindDescriptorSets);
   LOAD_DEV(vkCmdDispatch);

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   const char *cache_env = getenv("PVR_VOLCANIC_CACHE_ENV_OPTS");
   const bool cache_opts = !cache_env || strcmp(cache_env, "0") != 0;
   const char *recycle_env = getenv("PVR_VOLCANIC_CSB_BO_RECYCLE");
   const bool recycle_on = !recycle_env || strcmp(recycle_env, "0") != 0;
   const char *geom_env = getenv("PVR_VOLCANIC_ELIDE_GEOM_SYNC");
   const bool elide_geom = !geom_env || strcmp(geom_env, "0") != 0;

   assert(pvr_dev->volcanic.cache_env_opts == cache_opts);
   assert(pvr_dev->volcanic.recycle_csb_bos == recycle_on);
   assert(pvr_dev->volcanic.elide_unused_geom_sync == elide_geom);

   /* 1. Cached env options ignore post-init env mutations when enabled and
    *    pick them up dynamically when PVR_VOLCANIC_CACHE_ENV_OPTS=0.
    */
   assert(pvr_volcanic_g4a2_bisect(pvr_dev) == NULL);
   assert(!pvr_volcanic_dump_rgn_enabled(pvr_dev));
   assert(!pvr_volcanic_debug_3d_enabled(pvr_dev));
   assert(setenv("PVR_VOLCANIC_G4A2_BISECT", "post_init_probe", 1) == 0);
   assert(setenv("PVR_VOLCANIC_DUMP_RGN", "1", 1) == 0);
   assert(setenv("PVR_VOLCANIC_DEBUG_3D", "1", 1) == 0);
   if (cache_opts) {
      assert(pvr_volcanic_g4a2_bisect(pvr_dev) == NULL);
      assert(!pvr_volcanic_dump_rgn_enabled(pvr_dev));
      assert(!pvr_volcanic_debug_3d_enabled(pvr_dev));
   } else {
      const char *bisect = pvr_volcanic_g4a2_bisect(pvr_dev);
      assert(bisect && strcmp(bisect, "post_init_probe") == 0);
      assert(pvr_volcanic_dump_rgn_enabled(pvr_dev));
      assert(pvr_volcanic_debug_3d_enabled(pvr_dev));
   }
   assert(unsetenv("PVR_VOLCANIC_G4A2_BISECT") == 0);
   assert(unsetenv("PVR_VOLCANIC_DUMP_RGN") == 0);
   assert(unsetenv("PVR_VOLCANIC_DEBUG_3D") == 0);

   /* 2. Compute CSB BO recycling reuses first BO across ResetCommandBuffer(0)
    *    and frees cached BOs on RELEASE_RESOURCES or PVR_VOLCANIC_CSB_BO_RECYCLE=0.
    */
   const VkCommandPoolCreateInfo rpool_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0,
   };
   VkCommandPool rpool = VK_NULL_HANDLE;
   assert(p_vkCreateCommandPool(device, &rpool_ci, NULL, &rpool) == VK_SUCCESS);

   const VkCommandBufferAllocateInfo rcb_ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = rpool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer rcb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, &rcb_ai, &rcb) == VK_SUCCESS);

   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(p_vkBeginCommandBuffer(rcb, &bi) == VK_SUCCESS);
   p_vkCmdBindPipeline(rcb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
   p_vkCmdBindDescriptorSets(rcb, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                             0, 1, &dset, 0, NULL);
   p_vkCmdDispatch(rcb, 1, 1, 1);
   assert(p_vkEndCommandBuffer(rcb) == VK_SUCCESS);

   struct pvr_volcanic_cmd_buffer *drv_cb =
      pvr_volcanic_cmd_buffer_from_handle(rcb);
   struct pvr_volcanic_sub_cmd *sub0 = list_first_entry(
      &drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   struct pvr_bo *first_bo = sub0->control_stream.pvr_bo;
   assert(first_bo != NULL);

   assert(p_vkResetCommandBuffer(rcb, 0) == VK_SUCCESS);
   if (recycle_on) {
      assert(list_length(&drv_cb->free_csb_bos) == 1U);
      assert(list_first_entry(&drv_cb->free_csb_bos, struct pvr_bo, link) == first_bo);

      assert(p_vkBeginCommandBuffer(rcb, &bi) == VK_SUCCESS);
      p_vkCmdBindPipeline(rcb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      p_vkCmdBindDescriptorSets(rcb, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                                0, 1, &dset, 0, NULL);
      p_vkCmdDispatch(rcb, 1, 1, 1);
      assert(p_vkEndCommandBuffer(rcb) == VK_SUCCESS);

      struct pvr_volcanic_sub_cmd *sub1 = list_first_entry(
         &drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      assert(sub1->control_stream.pvr_bo == first_bo);
      assert(list_is_empty(&drv_cb->free_csb_bos));

      assert(p_vkResetCommandBuffer(
         rcb, VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS);
      assert(list_is_empty(&drv_cb->free_csb_bos));
   } else {
      assert(list_is_empty(&drv_cb->free_csb_bos));
   }

   p_vkFreeCommandBuffers(device, rpool, 1, &rcb);
   p_vkDestroyCommandPool(device, rpool, NULL);
}

struct zls_elision_expect {
   bool zload;
   bool zstore;
   bool sload;
   bool sstore;
   bool has_depth;
   bool has_stencil;
};

static void assert_zls_sub_cmd(const struct pvr_volcanic_sub_cmd *sub,
                               const struct zls_elision_expect *exp)
{
   assert(sub != NULL && sub->type == PVR_SUB_CMD_TYPE_GRAPHICS);
   assert(sub->zls_has_depth == exp->has_depth);
   assert(sub->zls_has_stencil == exp->has_stencil);

   const bool any_zls = exp->zload || exp->zstore || exp->sload || exp->sstore;
   if (!any_zls) {
      assert(sub->isp_zlsctl == 0ULL);
      assert(sub->zls_words[0] == 0ULL && sub->zls_words[1] == 0ULL &&
             sub->zls_words[2] == 0ULL);
      assert(sub->isp_zload_store_base.addr == PVR_DEV_ADDR_INVALID.addr);
      assert(sub->isp_stencil_load_store_base.addr == PVR_DEV_ADDR_INVALID.addr);
      assert(sub->zls_stride == 0U && sub->sls_stride == 0U);
      return;
   }

   uint32_t zlsctl_u32 = (uint32_t)sub->isp_zlsctl;
   struct VOLCANIC_CR_ISP_ZLSCTL zc =
      pvr_csb_unpack(&zlsctl_u32, CR_ISP_ZLSCTL);
   assert(zc.zloaden == exp->zload);
   assert(zc.zstoreen == exp->zstore);
   assert(zc.sloaden == exp->sload);
   assert(zc.sstoreen == exp->sstore);
   assert(sub->zls_ds_addr.addr != PVR_DEV_ADDR_INVALID.addr);
   const bool z_base = exp->zload || exp->zstore ||
                       (sub->zls_packed_ds && exp->sload);
   assert(sub->isp_zload_store_base.addr ==
          (z_base ? sub->zls_ds_addr.addr : PVR_DEV_ADDR_INVALID.addr));
   assert(sub->zls_stride == (z_base ? sub->zls_array_pitch : 0U));
   assert((sub->isp_stencil_load_store_base.addr != PVR_DEV_ADDR_INVALID.addr) ==
          (exp->sload || exp->sstore));
}

static void check_zls_rp_case(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                              VkDevice device,
                              const VkCommandBufferAllocateInfo *cb_alloc,
                              const VkImageView views[2],
                              VkAttachmentLoadOp d_load,
                              VkAttachmentStoreOp d_store,
                              VkAttachmentLoadOp s_load,
                              VkAttachmentStoreOp s_store,
                              VkPipeline pipe,
                              bool do_draw,
                              const struct zls_elision_expect *exp)
{
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdEndRenderPass);

   const VkAttachmentDescription atts[2] = {
      {
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      },
      {
         .format = VK_FORMAT_D24_UNORM_S8_UINT,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = d_load,
         .storeOp = d_store,
         .stencilLoadOp = s_load,
         .stencilStoreOp = s_store,
         .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      },
   };
   const VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   const VkAttachmentReference dsref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
   const VkSubpassDescription sp = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &cref,
      .pDepthStencilAttachment = &dsref,
   };
   const VkRenderPassCreateInfo rp_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2,
      .pAttachments = atts,
      .subpassCount = 1,
      .pSubpasses = &sp,
   };
   VkRenderPass rp = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &rp_ci, NULL, &rp) == VK_SUCCESS);

   const VkFramebufferCreateInfo fb_ci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp,
      .attachmentCount = 2,
      .pAttachments = views,
      .width = 256,
      .height = 256,
      .layers = 1,
   };
   VkFramebuffer fb = VK_NULL_HANDLE;
   assert(p_vkCreateFramebuffer(device, &fb_ci, NULL, &fb) == VK_SUCCESS);

   const VkClearValue clears[2] = {
      { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } },
      { .depthStencil = { .depth = 1.0f, .stencil = 0U } },
   };
   const VkRenderPassBeginInfo rpb = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp,
      .framebuffer = fb,
      .renderArea = { { 0, 0 }, { 256, 256 } },
      .clearValueCount = 2,
      .pClearValues = clears,
   };
   VkCommandBuffer cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(p_vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(cb, &rpb, VK_SUBPASS_CONTENTS_INLINE);
   if (do_draw && pipe != VK_NULL_HANDLE) {
      p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      p_vkCmdDraw(cb, 3, 1, 0, 0);
   }
   p_vkCmdEndRenderPass(cb);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);

   struct pvr_volcanic_cmd_buffer *drv_cb = pvr_volcanic_cmd_buffer_from_handle(cb);
   assert(!list_is_empty(&drv_cb->sub_cmds));
   struct pvr_volcanic_sub_cmd *sub = list_first_entry(&drv_cb->sub_cmds,
                                                       struct pvr_volcanic_sub_cmd,
                                                       link);
   assert_zls_sub_cmd(sub, exp);

   p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cb);
   p_vkDestroyFramebuffer(device, fb, NULL);
   p_vkDestroyRenderPass(device, rp, NULL);
}

static void check_zls_elision_cases(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                    VkDevice device,
                                    const VkCommandBufferAllocateInfo *cb_alloc,
                                    const VkGraphicsPipelineCreateInfo *gp_ci)
{
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdBeginRendering);
   LOAD_DEV(vkCmdEndRendering);

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   const char *env = getenv("PVR_VOLCANIC_ZLS_ELISION");
   const bool elision_on = !env || strcmp(env, "0") != 0;
   assert(pvr_dev->volcanic.elide_noop_zls == elision_on);

   struct transfer_test_image col_img = make_test_image(
      p_vkGetDeviceProcAddr, device, VK_FORMAT_R8G8B8A8_UNORM,
      (VkExtent3D){ 256, 256, 1 }, 1, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
   struct transfer_test_image ds_img = make_test_image(
      p_vkGetDeviceProcAddr, device, VK_FORMAT_D24_UNORM_S8_UINT,
      (VkExtent3D){ 256, 256, 1 }, 1, 1,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);

   VkImageView col_view = VK_NULL_HANDLE, ds_view = VK_NULL_HANDLE;
   const VkImageViewCreateInfo col_iv_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = col_img.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   const VkImageViewCreateInfo ds_iv_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = ds_img.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_D24_UNORM_S8_UINT,
      .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                            0, 1, 0, 1 },
   };
   assert(p_vkCreateImageView(device, &col_iv_ci, NULL, &col_view) == VK_SUCCESS);
   assert(p_vkCreateImageView(device, &ds_iv_ci, NULL, &ds_view) == VK_SUCCESS);
   const VkImageView views[2] = { col_view, ds_view };

   const VkAttachmentDescription compat_atts[2] = {
      {
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      },
      {
         .format = VK_FORMAT_D24_UNORM_S8_UINT,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      },
   };
   const VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   const VkAttachmentReference dsref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
   const VkSubpassDescription sp = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &cref,
      .pDepthStencilAttachment = &dsref,
   };
   const VkRenderPassCreateInfo rp_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2,
      .pAttachments = compat_atts,
      .subpassCount = 1,
      .pSubpasses = &sp,
   };
   VkRenderPass compat_rp = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &rp_ci, NULL, &compat_rp) == VK_SUCCESS);

   const VkPipelineDepthStencilStateCreateInfo ds_off = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
   };
   const VkPipelineDepthStencilStateCreateInfo ds_z_read = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_FALSE,
      .depthCompareOp = VK_COMPARE_OP_LESS,
   };
   const VkPipelineDepthStencilStateCreateInfo ds_z_write_always = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
   };
   const VkStencilOpState st_noop = {
      .failOp = VK_STENCIL_OP_KEEP,
      .passOp = VK_STENCIL_OP_KEEP,
      .depthFailOp = VK_STENCIL_OP_KEEP,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xffU,
      .writeMask = 0xffU,
      .reference = 0U,
   };
   const VkPipelineDepthStencilStateCreateInfo ds_noop = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_FALSE,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      .stencilTestEnable = VK_TRUE,
      .front = st_noop,
      .back = st_noop,
   };
   VkGraphicsPipelineCreateInfo ds_gp = *gp_ci;
   ds_gp.renderPass = compat_rp;
   VkPipeline pipe_color_only = VK_NULL_HANDLE;
   VkPipeline pipe_z_read = VK_NULL_HANDLE;
   VkPipeline pipe_z_write = VK_NULL_HANDLE;
   VkPipeline pipe_noop_ds = VK_NULL_HANDLE;
   ds_gp.pDepthStencilState = &ds_off;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ds_gp, NULL, &pipe_color_only) == VK_SUCCESS);
   ds_gp.pDepthStencilState = &ds_z_read;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ds_gp, NULL, &pipe_z_read) == VK_SUCCESS);
   ds_gp.pDepthStencilState = &ds_z_write_always;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ds_gp, NULL, &pipe_z_write) == VK_SUCCESS);
   ds_gp.pDepthStencilState = &ds_noop;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ds_gp, NULL, &pipe_noop_ds) == VK_SUCCESS);

   /* 1. LOAD + DONT_CARE with 0 draws, color-only draw, and ALWAYS/KEEP no-op draw. */
   const struct zls_elision_expect exp_load_dc = elision_on
      ? (struct zls_elision_expect){ false, false, false, false, false, false }
      : (struct zls_elision_expect){ true, false, true, false, true, true };
   check_zls_rp_case(p_vkGetDeviceProcAddr, device, cb_alloc, views,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_NULL_HANDLE, false, &exp_load_dc);
   check_zls_rp_case(p_vkGetDeviceProcAddr, device, cb_alloc, views,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     pipe_color_only, true, &exp_load_dc);
   check_zls_rp_case(p_vkGetDeviceProcAddr, device, cb_alloc, views,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     pipe_noop_ds, true, &exp_load_dc);

   /* 2. LOAD + STORE with color-only draw: no writes -> ZLS elided completely. */
   const struct zls_elision_expect exp_load_store_color = elision_on
      ? (struct zls_elision_expect){ false, false, false, false, false, false }
      : (struct zls_elision_expect){ true, true, true, true, true, true };
   check_zls_rp_case(p_vkGetDeviceProcAddr, device, cb_alloc, views,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     pipe_color_only, true, &exp_load_store_color);

   /* 3. Depth read-only draw (LOAD+DONT_CARE): only zload stays enabled when elision is ON. */
   const struct zls_elision_expect exp_z_read = elision_on
      ? (struct zls_elision_expect){ true, false, false, false, true, false }
      : (struct zls_elision_expect){ true, false, true, false, true, true };
   check_zls_rp_case(p_vkGetDeviceProcAddr, device, cb_alloc, views,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     pipe_z_read, true, &exp_z_read);

   /* A packed stencil read needs the Z base, not a depth load. Exercise
    * both an initially absent load and one elided after the draw.
    */
   for (unsigned i = 0; i < 2; i++) {
      const VkAttachmentLoadOp depth_load =
         i ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      VkPipelineDepthStencilStateCreateInfo ds = ds_noop;
      ds.depthTestEnable = i != 0;
      ds.front.compareOp = ds.back.compareOp = VK_COMPARE_OP_EQUAL;
      ds_gp.pDepthStencilState = &ds;
      VkPipeline pipe;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ds_gp,
                                         NULL, &pipe) == VK_SUCCESS);
      const struct zls_elision_expect exp = {
         .zload = i && !elision_on,
         .sload = true,
         .has_depth = !elision_on,
         .has_stencil = true,
      };
      check_zls_rp_case(p_vkGetDeviceProcAddr, device, cb_alloc, views,
                        depth_load, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                        VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                        pipe, true, &exp);
      p_vkDestroyPipeline(device, pipe, NULL);
   }

   /* 4. CLEAR + STORE with 0 draws: packed D24S8 preserves store of both aspects, no load. */
   const struct zls_elision_expect exp_clear_store =
      { false, true, false, true, true, true };
   check_zls_rp_case(p_vkGetDeviceProcAddr, device, cb_alloc, views,
                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_NULL_HANDLE, false, &exp_clear_store);

   /* 5. CLEAR + DONT_CARE: zero DRAM ZLS while keeping on-chip DS active. */
   const struct zls_elision_expect exp_clear_dc =
      { false, false, false, false, true, true };
   check_zls_rp_case(p_vkGetDeviceProcAddr, device, cb_alloc, views,
                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     pipe_color_only, true, &exp_clear_dc);

   /* 6. Depth write (ALWAYS) with STORE on D24S8 + sibling stencil (LOAD+DONT_CARE):
    *    packed D24S8 keeps both stores AND loads both aspects so untouched pixels survive.
    */
   const struct zls_elision_expect exp_z_write =
      { true, true, true, true, true, true };
   check_zls_rp_case(p_vkGetDeviceProcAddr, device, cb_alloc, views,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                     VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     pipe_z_write, true, &exp_z_write);

   /* 7. Dynamic rendering with pDepthAttachment=NULL and D24S8 pStencilAttachment=(LOAD, STORE):
    *    color-only draw elides ZLS without promoting depth; stencil write promotes packed D24S8.
    */
   {
      const VkFormat col_fmt = VK_FORMAT_R8G8B8A8_UNORM;
      const VkPipelineRenderingCreateInfo dyn_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
         .colorAttachmentCount = 1,
         .pColorAttachmentFormats = &col_fmt,
         .stencilAttachmentFormat = VK_FORMAT_D24_UNORM_S8_UINT,
      };
      const VkStencilOpState st_write = {
         .failOp = VK_STENCIL_OP_REPLACE,
         .passOp = VK_STENCIL_OP_REPLACE,
         .depthFailOp = VK_STENCIL_OP_KEEP,
         .compareOp = VK_COMPARE_OP_ALWAYS,
         .compareMask = 0xffU,
         .writeMask = 0xffU,
         .reference = 1U,
      };
      const VkPipelineDepthStencilStateCreateInfo ds_st_write = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
         .stencilTestEnable = VK_TRUE,
         .front = st_write,
         .back = st_write,
      };
      VkGraphicsPipelineCreateInfo dyn_gp = *gp_ci;
      dyn_gp.renderPass = VK_NULL_HANDLE;
      dyn_gp.pNext = &dyn_info;
      dyn_gp.pDepthStencilState = &ds_off;
      VkPipeline dyn_pipe_color = VK_NULL_HANDLE;
      VkPipeline dyn_pipe_st_write = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &dyn_gp,
                                         NULL, &dyn_pipe_color) == VK_SUCCESS);
      dyn_gp.pDepthStencilState = &ds_st_write;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &dyn_gp,
                                         NULL, &dyn_pipe_st_write) == VK_SUCCESS);

      const VkRenderingAttachmentInfo col_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = col_view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingAttachmentInfo st_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = ds_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = { { 0, 0 }, { 256, 256 } },
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &col_att,
         .pDepthAttachment = NULL,
         .pStencilAttachment = &st_att,
      };
      const VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };

      /* Neither CLEAR nor a final DONT_CARE may discard the contents
       * crossing a suspend/resume boundary, including a middle segment.
       */
      {
         VkRenderingAttachmentInfo color = col_att, ds = st_att;
         color.storeOp = ds.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
         ds.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
         VkRenderingInfo split = ri;
         split.pColorAttachments = &color;
         split.pDepthAttachment = split.pStencilAttachment = &ds;
         VkCommandBuffer cb;
         assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb) == VK_SUCCESS);
         assert(p_vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
         for (unsigned i = 0; i < 3; i++) {
            const bool resume = i != 0, suspend = i != 2;
            split.flags = (resume ? VK_RENDERING_RESUMING_BIT : 0) |
                          (suspend ? VK_RENDERING_SUSPENDING_BIT : 0);
            p_vkCmdBeginRendering(cb, &split);
            const struct pvr_volcanic_sub_cmd *sub =
               pvr_volcanic_cmd_buffer_from_handle(cb)->current_sub_cmd;
            assert(sub && sub->color_load_mask == resume);
            assert(sub->color_clear_mask == !resume);
            assert(sub->color_store_mask == suspend);
            assert(sub->depth_clear == !resume && sub->stencil_clear == !resume);
            assert(sub->depth_load == resume && sub->stencil_load == resume);
            assert(sub->depth_store == suspend && sub->stencil_store == suspend);
            p_vkCmdEndRendering(cb);
         }
         assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
         p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cb);
      }

      /* Disabling fragment shader output alone does not prevent ISP writes.
       * Toggle discard without rebinding a pipeline that writes both aspects.
       */
      LOAD_DEV(vkCmdSetRasterizerDiscardEnable);
      const VkDynamicState discard = VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE;
      const VkPipelineDynamicStateCreateInfo dyn = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = 1,
         .pDynamicStates = &discard,
      };
      VkPipelineRenderingCreateInfo both = dyn_info;
      both.depthAttachmentFormat = both.stencilAttachmentFormat;
      VkPipelineDepthStencilStateCreateInfo writes = ds_st_write;
      writes.depthTestEnable = VK_TRUE;
      writes.depthWriteEnable = VK_TRUE;
      writes.depthCompareOp = VK_COMPARE_OP_ALWAYS;
      dyn_gp.pNext = &both;
      dyn_gp.pDynamicState = &dyn;
      dyn_gp.pDepthStencilState = &writes;
      VkPipeline toggle;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &dyn_gp,
                                         NULL, &toggle) == VK_SUCCESS);
      VkRenderingInfo with_depth = ri;
      with_depth.pDepthAttachment = &st_att;
      VkCommandBuffer cb;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
      p_vkCmdBeginRendering(cb, &with_depth);
      p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, toggle);
      for (unsigned i = 0; i < 2; ++i) {
         p_vkCmdSetRasterizerDiscardEnable(cb, i == 0);
         p_vkCmdDraw(cb, 3, 1, 0, 0);
         const struct pvr_volcanic_sub_cmd *sub =
            pvr_volcanic_cmd_buffer_from_handle(cb)->current_sub_cmd;
         const struct VOLCANIC_TA_STATE_ISPA isp =
            pvr_csb_unpack(&sub->last_ppp_words[2], TA_STATE_ISPA);
         assert(isp.dwritedisable == (i == 0));
         assert(sub->any_draw_writes_depth == (i == 1));
         assert(sub->any_draw_writes_stencil == (i == 1));
      }
      p_vkCmdEndRendering(cb);
      assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cb);
      p_vkDestroyPipeline(device, toggle, NULL);

      VkCommandBuffer cb_no_write = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb_no_write) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cb_no_write, &bi) == VK_SUCCESS);
      p_vkCmdBeginRendering(cb_no_write, &ri);
      p_vkCmdBindPipeline(cb_no_write, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe_color);
      p_vkCmdDraw(cb_no_write, 3, 1, 0, 0);
      p_vkCmdEndRendering(cb_no_write);
      assert(p_vkEndCommandBuffer(cb_no_write) == VK_SUCCESS);

      struct pvr_volcanic_cmd_buffer *drv_nw =
         pvr_volcanic_cmd_buffer_from_handle(cb_no_write);
      struct pvr_volcanic_sub_cmd *sub_nw = list_first_entry(&drv_nw->sub_cmds,
                                                             struct pvr_volcanic_sub_cmd,
                                                             link);
      const struct zls_elision_expect exp_dyn_nw = elision_on
         ? (struct zls_elision_expect){ false, false, false, false, false, false }
         : (struct zls_elision_expect){ true, true, true, true, true, true };
      assert_zls_sub_cmd(sub_nw, &exp_dyn_nw);
      if (elision_on)
         assert(!sub_nw->has_depth_buffer);
      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cb_no_write);

      VkCommandBuffer cb_st_write = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb_st_write) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cb_st_write, &bi) == VK_SUCCESS);
      p_vkCmdBeginRendering(cb_st_write, &ri);
      p_vkCmdBindPipeline(cb_st_write, VK_PIPELINE_BIND_POINT_GRAPHICS, dyn_pipe_st_write);
      p_vkCmdDraw(cb_st_write, 3, 1, 0, 0);
      p_vkCmdEndRendering(cb_st_write);
      assert(p_vkEndCommandBuffer(cb_st_write) == VK_SUCCESS);

      struct pvr_volcanic_cmd_buffer *drv_sw =
         pvr_volcanic_cmd_buffer_from_handle(cb_st_write);
      struct pvr_volcanic_sub_cmd *sub_sw = list_first_entry(&drv_sw->sub_cmds,
                                                             struct pvr_volcanic_sub_cmd,
                                                             link);
      const struct zls_elision_expect exp_dyn_sw =
         { true, true, true, true, true, true };
      assert_zls_sub_cmd(sub_sw, &exp_dyn_sw);
      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cb_st_write);

      p_vkDestroyPipeline(device, dyn_pipe_color, NULL);
      p_vkDestroyPipeline(device, dyn_pipe_st_write, NULL);
   }

   /* A local read must see a load-op clear even before the first draw and
    * even when the application discards both aspects at the end of rendering.
    */
   {
      LOAD_DEV(vkCmdPipelineBarrier2);
      const VkMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &barrier,
      };
      const VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      for (unsigned i = 0; i < 2; i++) {
         const bool clear_depth = i == 0;
         const VkRenderingAttachmentInfo depth = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = ds_view,
            .imageLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
            .loadOp = clear_depth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         };
         VkRenderingAttachmentInfo stencil = depth;
         stencil.loadOp = clear_depth ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { { 0, 0 }, { 256, 256 } },
            .layerCount = 1,
            .pDepthAttachment = &depth,
            .pStencilAttachment = &stencil,
         };
         VkCommandBuffer cb;
         assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb) == VK_SUCCESS);
         assert(p_vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
         p_vkCmdBeginRendering(cb, &ri);
         const struct pvr_volcanic_cmd_buffer *cmd = pvr_volcanic_cmd_buffer_from_handle(cb);
         const struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
         assert(sub && !sub->depth_store && !sub->stencil_store);
         p_vkCmdPipelineBarrier2(cb, &dep);
         assert(!cmd->current_sub_cmd);
         const struct zls_elision_expect exp =
            { !clear_depth, true, clear_depth, true, true, true };
         assert_zls_sub_cmd(sub, &exp);
         p_vkCmdEndRendering(cb);
         assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
         p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cb);
      }
   }

   /* 8. CmdClearAttachments depth/stencil-only clears mark DS writes and keep ZLS store. */
   {
      LOAD_DEV(vkCmdClearAttachments);
      const VkClearRect cr = { .rect = { { 0, 0 }, { 256, 256 } }, .layerCount = 1 };
      const VkAttachmentDescription ds_att_descs[2] = {
         {
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         },
         {
            .format = VK_FORMAT_D24_UNORM_S8_UINT,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         },
      };
      const VkAttachmentReference cref_ds = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
      const VkAttachmentReference dsref_ds = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
      const VkSubpassDescription sp_ds = {
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 1,
         .pColorAttachments = &cref_ds,
         .pDepthStencilAttachment = &dsref_ds,
      };
      VkRenderPass rp_dc_store = VK_NULL_HANDLE;
      assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 2,
         .pAttachments = ds_att_descs,
         .subpassCount = 1,
         .pSubpasses = &sp_ds,
      }, NULL, &rp_dc_store) == VK_SUCCESS);

      LOAD_DEV(vkCreateFramebuffer);
      LOAD_DEV(vkDestroyFramebuffer);
      LOAD_DEV(vkCmdBeginRenderPass);
      LOAD_DEV(vkCmdEndRenderPass);
      VkFramebuffer fb_dc_store = VK_NULL_HANDLE;
      assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = rp_dc_store,
         .attachmentCount = 2,
         .pAttachments = views,
         .width = 256,
         .height = 256,
         .layers = 1,
      }, NULL, &fb_dc_store) == VK_SUCCESS);

      const VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      const VkRenderPassBeginInfo rpb = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp_dc_store,
         .framebuffer = fb_dc_store,
         .renderArea = { { 0, 0 }, { 256, 256 } },
      };

      VkCommandBuffer cb_d = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb_d) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cb_d, &bi) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cb_d, &rpb, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdClearAttachments(cb_d, 1, &(VkClearAttachment){
         .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
         .clearValue.depthStencil = { .depth = 1.0f, .stencil = 0U },
      }, 1, &cr);
      p_vkCmdEndRenderPass(cb_d);
      assert(p_vkEndCommandBuffer(cb_d) == VK_SUCCESS);
      struct pvr_volcanic_cmd_buffer *drv_d = pvr_volcanic_cmd_buffer_from_handle(cb_d);
      struct pvr_volcanic_sub_cmd *sub_d =
         list_first_entry(&drv_d->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      assert(sub_d->draw_count == 1U && sub_d->any_draw_writes_depth);
      const struct zls_elision_expect exp_clear_d =
         { true, true, true, true, true, true };
      assert_zls_sub_cmd(sub_d, &exp_clear_d);
      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cb_d);

      VkCommandBuffer cb_s = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb_s) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cb_s, &bi) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cb_s, &rpb, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdClearAttachments(cb_s, 1, &(VkClearAttachment){
         .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT,
         .clearValue.depthStencil = { .depth = 1.0f, .stencil = 0x42U },
      }, 1, &cr);
      p_vkCmdEndRenderPass(cb_s);
      assert(p_vkEndCommandBuffer(cb_s) == VK_SUCCESS);
      struct pvr_volcanic_cmd_buffer *drv_s = pvr_volcanic_cmd_buffer_from_handle(cb_s);
      struct pvr_volcanic_sub_cmd *sub_s =
         list_first_entry(&drv_s->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      assert(sub_s->draw_count == 1U && sub_s->any_draw_writes_stencil);
      assert_zls_sub_cmd(sub_s, &exp_clear_d);
      p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cb_s);

      p_vkDestroyFramebuffer(device, fb_dc_store, NULL);
      p_vkDestroyRenderPass(device, rp_dc_store, NULL);
   }

   /* Compressed D24S8 needs whole ZLS blocks but a pixel-exact clear.
    * Model the binding for command recording only; never submit it.
    */
   {
      struct pvr_image *image = pvr_image_from_handle(ds_img.image);
      const struct pvr_volcanic_fbcdc_image saved = image->fbcdc;
      image->fbcdc.tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8;
      image->fbcdc.encoded_addr = PVR_DEV_ADDR(UINT64_C(0x800010000000));
      const VkRect2D partial = { { 13, 7 }, { 84, 66 } };
      const VkRect2D aligned = { { 8, 0 }, { 96, 80 } };
      const struct {
         bool compressed, aligned, depth, stencil;
      } cases[] = {
         { true, false, true, false },
         { true, false, false, true },
         { true, false, true, true },
         { true, true, true, true },
         { false, false, true, true },
      };
      for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
         const bool fallback = cases[i].compressed && !cases[i].aligned;
         image->fbcdc.bound = cases[i].compressed;
         const VkRenderingAttachmentInfo depth = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = ds_view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = cases[i].depth ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                     : VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue.depthStencil = { 0.75f, 191 },
         };
         VkRenderingAttachmentInfo stencil = depth;
         stencil.loadOp = cases[i].stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                           : VK_ATTACHMENT_LOAD_OP_LOAD;
         const VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = cases[i].aligned ? aligned : partial,
            .layerCount = 1,
            .pDepthAttachment = &depth,
            .pStencilAttachment = &stencil,
         };
         VkCommandBuffer cb;
         assert(p_vkAllocateCommandBuffers(device, cb_alloc, &cb) == VK_SUCCESS);
         assert(p_vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         }) == VK_SUCCESS);
         p_vkCmdBeginRendering(cb, &info);
         p_vkCmdEndRendering(cb);
         assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
         const struct pvr_volcanic_cmd_buffer *cmd = pvr_volcanic_cmd_buffer_from_handle(cb);
         const struct pvr_volcanic_sub_cmd *sub =
            list_first_entry(&cmd->sub_cmds, struct pvr_volcanic_sub_cmd, link);
         assert(sub->draw_count == (fallback ? 1U : 0U));
         assert(sub->depth_clear == !fallback && sub->stencil_clear == !fallback);
         assert(sub->any_draw_writes_depth == (fallback && cases[i].depth));
         assert(sub->any_draw_writes_stencil == (fallback && cases[i].stencil));
         assert_zls_sub_cmd(sub, &(struct zls_elision_expect){
            fallback, true, fallback, true, true, true,
         });
         const struct VOLCANIC_CR_ZLS_WORD1 bounds =
            pvr_csb_unpack(&sub->zls_words[1], CR_ZLS_WORD1);
         const VkRect2D expected = fallback ? aligned : info.renderArea;
         assert(bounds.min_x == expected.offset.x && bounds.min_y == expected.offset.y);
         assert(bounds.max_x_m1 + 1 == expected.offset.x + expected.extent.width);
         assert(bounds.max_y_m1 + 1 == expected.offset.y + expected.extent.height);
         p_vkFreeCommandBuffers(device, cb_alloc->commandPool, 1, &cb);
      }
      image->fbcdc = saved;
   }

   p_vkDestroyPipeline(device, pipe_color_only, NULL);
   p_vkDestroyPipeline(device, pipe_z_read, NULL);
   p_vkDestroyPipeline(device, pipe_z_write, NULL);
   p_vkDestroyPipeline(device, pipe_noop_ds, NULL);
   p_vkDestroyRenderPass(device, compat_rp, NULL);
   p_vkDestroyImageView(device, ds_view, NULL);
   p_vkDestroyImageView(device, col_view, NULL);
   p_vkUnmapMemory(device, ds_img.memory);
   p_vkDestroyImage(device, ds_img.image, NULL);
   p_vkFreeMemory(device, ds_img.memory, NULL);
   p_vkUnmapMemory(device, col_img.memory);
   p_vkDestroyImage(device, col_img.image, NULL);
   p_vkFreeMemory(device, col_img.memory, NULL);
}

static int run_shim_test_cache(enum fence_mode mode,
                               bool keep_fence,
                               bool test_wgid,
                               bool test_slot_error,
                               bool test_gpu_transfer,
                               bool test_zls_elision,
                               bool test_hotpath_cleanups,
                               bool test_load_tile_clip,
                               int cache_out_fd,
                               const void *foreign_blob,
                               size_t foreign_size)
{
   assert(setenv("PVR_DEBUG", "cs", 1) == 0);

   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   if (!vk_lib) {
      fprintf(stderr, "FAIL: dlopen(libvulkan.so.1): %s\n", dlerror());
      return 1;
   }

   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);

   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE,
                                                    "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "pvr_volcanic_drm_shim_test",
      .apiVersion = VK_API_VERSION_1_4,
   };
   const VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };

   VkInstance instance = VK_NULL_HANDLE;
   VkResult res = p_vkCreateInstance(&inst_ci, NULL, &instance);
   assert(res == VK_SUCCESS && instance != VK_NULL_HANDLE);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkGetPhysicalDeviceProperties2);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pd_count = 0;
   res = p_vkEnumeratePhysicalDevices(instance, &pd_count, NULL);
   assert(res == VK_SUCCESS && pd_count >= 1U);

   VkPhysicalDevice pdevs[4] = { 0 };
   if (pd_count > 4U)
      pd_count = 4U;
   res = p_vkEnumeratePhysicalDevices(instance, &pd_count, pdevs);
   assert(res == VK_SUCCESS);

   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   for (uint32_t i = 0; i < pd_count; i++) {
      VkPhysicalDeviceVulkan14Properties props14 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES,
      };
      VkPhysicalDevicePushDescriptorPropertiesKHR push_props = {
         .pNext = &props14,
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR,
      };
      VkPhysicalDeviceVulkan13Properties props13 = {
         .pNext = &push_props,
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
      };
      VkPhysicalDeviceVulkan12Properties props12 = {
         .pNext = &props13,
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
      };
      VkPhysicalDeviceTransformFeedbackPropertiesEXT xfb_props = {
         .pNext = &props12,
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT,
      };
      VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl = {
         .pNext = &xfb_props,
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
      };
      VkPhysicalDeviceSubgroupProperties sg = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
         .pNext = &sg_ctrl,
      };
      VkPhysicalDeviceProperties2 props2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &sg,
      };
      p_vkGetPhysicalDeviceProperties2(pdevs[i], &props2);

      if (strstr(props2.properties.deviceName, "DXT-48-1536") != NULL) {
         pdev = pdevs[i];
         assert(VK_VERSION_MAJOR(props2.properties.apiVersion) == 1U &&
                VK_VERSION_MINOR(props2.properties.apiVersion) >= 4U);
         assert(push_props.maxPushDescriptors == 32U);
         assert(props14.maxPushDescriptors == 32U);
         assert(props14.maxCombinedImageSamplerDescriptorCount == 3U);
         assert(props14.blockTexelViewCompatibleMultipleLayers == VK_FALSE);
         assert(props14.fragmentShadingRateClampCombinerInputs == VK_FALSE);
         assert(props14.dynamicRenderingLocalReadDepthStencilAttachments == VK_FALSE);
         assert(props14.dynamicRenderingLocalReadMultisampledAttachments == VK_FALSE);
         assert(props14.identicalMemoryTypeRequirements == VK_FALSE);
         assert(props13.maxInlineUniformTotalSize == 4U * 256U);
         assert(props12.maxUpdateAfterBindDescriptorsInAllPools == 65536U);
         assert(props12.maxPerStageDescriptorUpdateAfterBindSamplers == 65536U);
         assert(props12.maxPerStageDescriptorUpdateAfterBindUniformBuffers == 65536U);
         assert(props12.maxPerStageDescriptorUpdateAfterBindStorageBuffers == 65536U);
         assert(props12.maxPerStageDescriptorUpdateAfterBindSampledImages == 65536U);
         assert(props12.maxPerStageDescriptorUpdateAfterBindStorageImages == 65536U);
         assert(props12.maxDescriptorSetUpdateAfterBindSamplers == 65536U);
         assert(props12.maxDescriptorSetUpdateAfterBindStorageImages == 65536U);
         assert(props12.maxPerStageUpdateAfterBindResources == 65536U);
         assert(props2.properties.limits.maxPerStageDescriptorStorageImages >= 16U);
         assert(props2.properties.limits.maxDescriptorSetStorageImages >= 48U);
         assert(props2.properties.limits.maxPerStageResources >= 128U);
         assert(props2.properties.limits.maxFragmentCombinedOutputResources >= 36U);
         assert(xfb_props.transformFeedbackDraw &&
                xfb_props.maxTransformFeedbackBuffers == 4U &&
                xfb_props.maxTransformFeedbackStreams == 4U);
         assert(sg.subgroupSize == 128U);
         assert((sg.supportedOperations & VK_SUBGROUP_FEATURE_QUAD_BIT) != 0U);
         assert(sg_ctrl.minSubgroupSize == 32U);
         assert(sg_ctrl.maxSubgroupSize == 128U);
         assert(sg_ctrl.maxComputeWorkgroupSubgroups == 32U);
         assert(sg_ctrl.requiredSubgroupSizeStages ==
                (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT));
         assert(props2.properties.limits.maxComputeWorkGroupInvocations ==
                1024U);
         assert(props2.properties.limits.maxComputeSharedMemorySize ==
                32768U);
         assert(props2.properties.limits.maxStorageBufferRange >=
                (256U * 1024U * 1024U));
         assert(props2.properties.limits.maxImageDimension2D == 32768U);
         assert(props2.properties.limits.maxFramebufferWidth == 32768U);

         LOAD_INST(vkGetPhysicalDeviceFeatures2);
         VkPhysicalDeviceVulkan14Features feat14 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
         };
         VkPhysicalDeviceColorWriteEnableFeaturesEXT cwe_caps = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT,
            .pNext = &feat14,
         };
         VkPhysicalDeviceVulkan13Features feat13 = {
            .pNext = &cwe_caps,
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
         };
         VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb_caps = {
            .pNext = &feat13,
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
         };
         VkPhysicalDeviceVulkan12Features feat12 = {
            .pNext = &xfb_caps,
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
         };
         VkPhysicalDeviceVulkan11Features feat11 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .pNext = &feat12,
         };
         VkPhysicalDeviceFeatures2 feat2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &feat11,
         };
         p_vkGetPhysicalDeviceFeatures2(pdev, &feat2);
         assert(xfb_caps.transformFeedback && xfb_caps.geometryStreams);
         assert(feat11.storageBuffer16BitAccess == VK_TRUE);
         assert(feat11.storagePushConstant16 == VK_TRUE);
         assert(feat12.storageBuffer8BitAccess == VK_TRUE);
         assert(feat12.storagePushConstant8 == VK_TRUE);
         assert(feat12.shaderFloat16 == VK_TRUE);
         assert(feat12.shaderInt8 == VK_TRUE);
         assert(feat12.descriptorIndexing == VK_TRUE);
         assert(feat12.shaderUniformBufferArrayNonUniformIndexing == VK_TRUE);
         assert(feat12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE);
         assert(feat12.shaderStorageBufferArrayNonUniformIndexing == VK_TRUE);
         assert(feat12.shaderUniformTexelBufferArrayNonUniformIndexing == VK_TRUE);
         assert(feat12.shaderStorageImageArrayNonUniformIndexing == VK_TRUE);
         assert(feat12.shaderStorageTexelBufferArrayNonUniformIndexing == VK_TRUE);
         assert(feat12.shaderInputAttachmentArrayNonUniformIndexing == VK_TRUE);
         assert(feat12.descriptorBindingUniformBufferUpdateAfterBind == VK_TRUE);
         assert(feat12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE);
         assert(feat12.descriptorBindingStorageBufferUpdateAfterBind == VK_TRUE);
         assert(feat12.descriptorBindingUniformTexelBufferUpdateAfterBind == VK_TRUE);
         assert(feat12.descriptorBindingStorageImageUpdateAfterBind == VK_TRUE);
         assert(feat12.descriptorBindingStorageTexelBufferUpdateAfterBind == VK_TRUE);
         assert(feat12.descriptorBindingPartiallyBound == VK_TRUE);
         assert(feat12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE);
         assert(feat12.descriptorBindingVariableDescriptorCount == VK_TRUE);
         assert(feat12.runtimeDescriptorArray == VK_TRUE);
         assert(feat12.bufferDeviceAddress == VK_TRUE);
         assert(feat12.bufferDeviceAddressCaptureReplay == VK_FALSE);
         assert(feat12.bufferDeviceAddressMultiDevice == VK_FALSE);
         assert(feat13.pipelineCreationCacheControl == VK_TRUE);
         assert(feat13.descriptorBindingInlineUniformBlockUpdateAfterBind == VK_TRUE);
         assert(feat14.maintenance6 == VK_TRUE);
         assert(feat14.dynamicRenderingLocalRead == VK_TRUE);
         assert(feat14.maintenance5 == VK_TRUE);
         assert(feat14.pushDescriptor == VK_TRUE);
         assert(feat14.pipelineRobustness == VK_TRUE);
         assert(feat14.indexTypeUint8 == VK_TRUE);
         assert(feat14.hostImageCopy == VK_FALSE);
         assert(feat14.pipelineProtectedAccess == VK_FALSE);
         assert(cwe_caps.colorWriteEnable == VK_TRUE);
         assert(props2.properties.limits.maxTexelBufferElements >= 128U * 1024U * 1024U);
         assert(props2.properties.limits.maxUniformBufferRange >= 64U * 1024U);
         assert(props2.properties.limits.maxVertexInputAttributeOffset >= 65535U);
         assert(props2.properties.limits.maxVertexInputBindingStride >= 0x80000000U);
         assert(props2.properties.limits.maxVertexOutputComponents >= 128U);
         assert(props2.properties.limits.maxFragmentInputComponents >= 128U);

         printf("Enumerated Volcanic device: %s (subgroupSize=%u, maxInvoc=%u, maxSSBO=%u)\n",
                props2.properties.deviceName,
                sg.subgroupSize,
                props2.properties.limits.maxComputeWorkGroupInvocations,
                props2.properties.limits.maxStorageBufferRange);
         break;
      }
   }
   assert(pdev != VK_NULL_HANDLE);
   g_cwe_gipa = p_vkGetInstanceProcAddr;
   g_cwe_instance = instance;
   g_cwe_pdev = pdev;

   LOAD_INST(vkEnumerateDeviceExtensionProperties);
   uint32_t extension_count;
   assert(p_vkEnumerateDeviceExtensionProperties(pdev, NULL, &extension_count, NULL) == VK_SUCCESS);
   VkExtensionProperties *extensions = calloc(extension_count, sizeof(*extensions));
   assert(extensions);
   assert(p_vkEnumerateDeviceExtensionProperties(pdev, NULL, &extension_count, extensions) == VK_SUCCESS);
   bool has_xfb = false;
   bool has_push_desc = false;
   bool has_cache_ctrl = false;
   bool has_feedback = false;
   bool has_desc_indexing = false;
   bool has_maint6 = false;
   bool has_dyn_local_read = false;
   bool has_bda = false;
   bool has_cwe = false;
   for (unsigned i = 0; i < extension_count; i++) {
      has_xfb |= !strcmp(extensions[i].extensionName, VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
      has_push_desc |= !strcmp(extensions[i].extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
      has_cache_ctrl |= !strcmp(extensions[i].extensionName, VK_EXT_PIPELINE_CREATION_CACHE_CONTROL_EXTENSION_NAME);
      has_feedback |= !strcmp(extensions[i].extensionName, VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME);
      has_desc_indexing |= !strcmp(extensions[i].extensionName, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
      has_maint6 |= !strcmp(extensions[i].extensionName, VK_KHR_MAINTENANCE_6_EXTENSION_NAME);
      has_dyn_local_read |= !strcmp(extensions[i].extensionName, VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME);
      has_bda |= !strcmp(extensions[i].extensionName, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
      has_cwe |= !strcmp(extensions[i].extensionName, VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME);
   }
   assert(has_xfb && has_push_desc && has_cache_ctrl && has_feedback &&
          has_desc_indexing && has_maint6 && has_dyn_local_read && has_bda &&
          has_cwe);
   free(extensions);

   /* Create real Volcanic VkDevice. */
   const float queue_prio = 1.0f;
   const VkDeviceQueueCreateInfo queue_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &queue_prio,
   };
   const char *enabled_extensions[] = { VK_EXT_INLINE_UNIFORM_BLOCK_EXTENSION_NAME,
                                       VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
                                       VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
                                       VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
                                       VK_KHR_MAINTENANCE_6_EXTENSION_NAME,
                                       VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME,
                                       VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME,
                                       VK_EXT_PIPELINE_CREATION_CACHE_CONTROL_EXTENSION_NAME,
                                       VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME,
                                       VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME,
                                       VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
                                       VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
                                       VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME,
                                       VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME,
                                       VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME };
   const VkPhysicalDeviceCustomBorderColorFeaturesEXT border_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
      .customBorderColors = VK_TRUE,
      .customBorderColorWithoutFormat = VK_TRUE,
   };
   const VkPhysicalDeviceDynamicRenderingFeatures dyn_rendering_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
      .pNext = (void *)&border_feature,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceBufferDeviceAddressFeatures bda_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
      .pNext = (void *)&dyn_rendering_feature,
      .bufferDeviceAddress = VK_TRUE,
   };
   const VkPhysicalDeviceDynamicRenderingLocalReadFeatures dyn_local_read_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES,
      .pNext = (void *)&bda_feature,
      .dynamicRenderingLocalRead = VK_TRUE,
   };
   const VkPhysicalDeviceMaintenance6Features maint6_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES,
      .pNext = (void *)&dyn_local_read_feature,
      .maintenance6 = VK_TRUE,
   };
   const VkPhysicalDeviceDescriptorIndexingFeatures desc_indexing_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
      .pNext = (void *)&maint6_feature,
      .shaderUniformBufferArrayNonUniformIndexing = VK_TRUE,
      .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
      .shaderStorageImageArrayNonUniformIndexing = VK_TRUE,
      .shaderInputAttachmentArrayNonUniformIndexing = VK_TRUE,
      .shaderStorageBufferArrayNonUniformIndexing = VK_TRUE,
      .shaderUniformTexelBufferArrayNonUniformIndexing = VK_TRUE,
      .shaderStorageTexelBufferArrayNonUniformIndexing = VK_TRUE,
      .descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE,
      .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
      .descriptorBindingStorageImageUpdateAfterBind = VK_TRUE,
      .descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = VK_TRUE,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = VK_TRUE,
      .descriptorBindingPartiallyBound = VK_TRUE,
      .descriptorBindingUpdateUnusedWhilePending = VK_TRUE,
      .descriptorBindingVariableDescriptorCount = VK_TRUE,
      .runtimeDescriptorArray = VK_TRUE,
   };
   const VkPhysicalDevicePipelineCreationCacheControlFeatures cache_ctrl_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES,
      .pNext = (void *)&desc_indexing_feature,
      .pipelineCreationCacheControl = VK_TRUE,
   };
   const VkPhysicalDeviceSynchronization2Features sync2_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
      .pNext = (void *)&cache_ctrl_feature,
      .synchronization2 = VK_TRUE,
   };
   const VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executable_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
      .pNext = (void *)&sync2_feature, .pipelineExecutableInfo = VK_TRUE,
   };
   const VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .pNext = (void *)&executable_feature,
      .transformFeedback = VK_TRUE,
      .geometryStreams = VK_TRUE,
   };
   const VkPhysicalDeviceColorWriteEnableFeaturesEXT cwe_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT,
      .pNext = (void *)&xfb_feature,
      .colorWriteEnable = VK_TRUE,
   };
   const VkPhysicalDeviceVertexAttributeDivisorFeatures divisor_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES,
      .pNext = (void *)&cwe_feature,
      .vertexAttributeInstanceRateDivisor = VK_TRUE, .vertexAttributeInstanceRateZeroDivisor = VK_TRUE,
   };
   const VkPhysicalDeviceInlineUniformBlockFeatures inline_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES,
      .pNext = (void *)&divisor_feature,
      .inlineUniformBlock = VK_TRUE,
      .descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE,
   };
   const VkDeviceCreateInfo dev_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceMultiviewFeatures){
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES,
         .pNext = (void *)&inline_feature, .multiview = VK_TRUE,
      },
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){
         .multiDrawIndirect = VK_TRUE, .drawIndirectFirstInstance = VK_TRUE,
         .sampleRateShading = VK_TRUE,
         .shaderStorageBufferArrayDynamicIndexing = VK_TRUE,
         .shaderSampledImageArrayDynamicIndexing = VK_TRUE,
      },
      .enabledExtensionCount = ARRAY_SIZE(enabled_extensions), .ppEnabledExtensionNames = enabled_extensions,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_ci,
   };

   VkDevice device = VK_NULL_HANDLE;
   res = p_vkCreateDevice(pdev, &dev_ci, NULL, &device);
   assert(res == VK_SUCCESS && device != VK_NULL_HANDLE);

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
   LOAD_DEV(vkGetBufferDeviceAddress);
   LOAD_DEV(vkGetBufferDeviceAddressKHR);
   LOAD_DEV(vkGetBufferOpaqueCaptureAddress);
   LOAD_DEV(vkGetDeviceMemoryOpaqueCaptureAddress);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkCreateSampler);
   LOAD_DEV(vkDestroySampler);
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
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkGetRenderAreaGranularity);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkCreatePipelineCache);
   LOAD_DEV(vkGetPipelineCacheData);
   LOAD_DEV(vkDestroyPipelineCache);
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBindDescriptorSets);
   LOAD_DEV(vkCmdDispatch);
   LOAD_DEV(vkCmdPipelineBarrier);
   LOAD_DEV(vkCmdFillBuffer);
   LOAD_DEV(vkCmdCopyBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdDrawIndexed);
   LOAD_DEV(vkCmdDrawIndirect);
   LOAD_DEV(vkCmdDrawIndexedIndirect);
   LOAD_DEV(vkCmdDrawIndirectCountKHR);
   LOAD_DEV(vkCmdDrawIndexedIndirectCountKHR);
   LOAD_DEV(vkCmdExecuteCommands);
   LOAD_DEV(vkCmdBindIndexBuffer);
   LOAD_DEV(vkCmdUpdateBuffer);
   LOAD_DEV(vkCmdClearAttachments);
   LOAD_DEV(vkCmdCopyBufferToImage);
   LOAD_DEV(vkCmdCopyImageToBuffer);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCreateFence);
   LOAD_DEV(vkDestroyFence);
   LOAD_DEV(vkCreateSemaphore);
   LOAD_DEV(vkDestroySemaphore);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkWaitForFences);
   LOAD_DEV(vkQueueWaitIdle);

   VkQueue queue = VK_NULL_HANDLE;
   p_vkGetDeviceQueue(device, 0, 0, &queue);
   assert(queue != VK_NULL_HANDLE);

   /* Storage buffer + memory map + bind. */
   VkBuffer buf = VK_NULL_HANDLE;
   const VkBufferCreateInfo buf_ci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 256 + 16500 * 4,
      .usage = VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT | VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
               VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   res = p_vkCreateBuffer(device, &buf_ci, NULL, &buf);
   assert(res == VK_SUCCESS);

   VkMemoryRequirements buf_req = { 0 };
   p_vkGetBufferMemoryRequirements(device, buf, &buf_req);
   assert(buf_req.size >= 4096);

   VkDeviceMemory buf_mem = VK_NULL_HANDLE;
   const VkMemoryAllocateFlagsInfo buf_alloc_flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo buf_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &buf_alloc_flags,
      .allocationSize = buf_req.size,
      .memoryTypeIndex = find_host_visible_mem_type(device, buf_req.memoryTypeBits),
   };
   /* Verify split DEVICE_LOCAL-only memory type 0 vs HOST_VISIBLE type 1. */
   {
      LOAD_INST(vkGetPhysicalDeviceProperties);
      LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
      VkPhysicalDeviceProperties pd_props = { 0 };
      p_vkGetPhysicalDeviceProperties(pdev, &pd_props);
      assert(pd_props.limits.maxMemoryAllocationCount == UINT32_MAX);
      assert(pd_props.limits.maxPushConstantsSize == 256U);
      assert(pd_props.limits.maxDescriptorSetUniformBuffersDynamic == 16U);
      assert(pd_props.limits.maxDescriptorSetStorageBuffersDynamic == 8U);

      VkPhysicalDeviceMemoryProperties mp = { 0 };
      p_vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
      assert(mp.memoryTypeCount == 2U);
      assert(mp.memoryTypes[0].propertyFlags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      assert(mp.memoryTypes[1].propertyFlags ==
             (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));

      VkDeviceMemory dl_mem = VK_NULL_HANDLE;
      const VkMemoryAllocateInfo dl_ai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = 4096,
         .memoryTypeIndex = 0U,
      };
      assert(p_vkAllocateMemory(device, &dl_ai, NULL, &dl_mem) == VK_SUCCESS);
      const struct pvr_device_memory *pvr_dl_mem =
         pvr_device_memory_from_handle(dl_mem);
      if (!pvr_device_from_handle(device)->volcanic.cpu_transfer)
         assert(!pvr_dl_mem->bo->cpu_accessible);
      void *dl_map = NULL;
      assert(p_vkMapMemory(device, dl_mem, 0, 4096, 0, &dl_map) ==
             VK_ERROR_MEMORY_MAP_FAILED);
      assert(dl_map == NULL);
      p_vkFreeMemory(device, dl_mem, NULL);
   }

   res = p_vkAllocateMemory(device, &buf_alloc, NULL, &buf_mem);
   assert(res == VK_SUCCESS);

   void *mapped = NULL;
   res = p_vkMapMemory(device, buf_mem, 0, 4096, 0, &mapped);
   assert(res == VK_SUCCESS && mapped != NULL);
   memset(mapped, 0, 4096);
   p_vkUnmapMemory(device, buf_mem);

   res = p_vkBindBufferMemory(device, buf, buf_mem, 0);
   assert(res == VK_SUCCESS);

   const VkBufferDeviceAddressInfo bda_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buf,
   };
   const VkDeviceAddress bda_core = p_vkGetBufferDeviceAddress(device, &bda_info);
   const VkDeviceAddress bda_khr = p_vkGetBufferDeviceAddressKHR(device, &bda_info);
   assert(bda_core != 0 && bda_core == bda_khr);
   assert((bda_core & 0xff) == 0);
   assert(p_vkGetBufferOpaqueCaptureAddress(device, &bda_info) == 0);
   const VkDeviceMemoryOpaqueCaptureAddressInfo mem_bda_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO,
      .memory = buf_mem,
   };
   assert(p_vkGetDeviceMemoryOpaqueCaptureAddress(device, &mem_bda_info) == 0);

   const VkFormat atlas_format = mode == TIER1 ? VK_FORMAT_R8_UNORM : VK_FORMAT_R8G8B8A8_UNORM;
   const unsigned pixel_bytes = atlas_format == VK_FORMAT_R8_UNORM ? 1 : 4;
   VkImage linear_img = VK_NULL_HANDLE;
   const VkImageCreateInfo img_ci_linear = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = atlas_format,
      .extent = { 256, 256, 1 },
      .mipLevels = 1,
      .arrayLayers = 2,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = mode == LEGACY ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   res = p_vkCreateImage(device, &img_ci_linear, NULL, &linear_img);
   assert(res == VK_SUCCESS);

   VkMemoryRequirements img_req = { 0 };
   p_vkGetImageMemoryRequirements(device, linear_img, &img_req);
   assert(img_req.size >= 2U * 256U * 256U * pixel_bytes);

   VkDeviceMemory img_mem = VK_NULL_HANDLE;
   const VkMemoryAllocateInfo img_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = img_req.size,
      .memoryTypeIndex = 0,
   };
   res = p_vkAllocateMemory(device, &img_alloc, NULL, &img_mem);
   assert(res == VK_SUCCESS);
   res = p_vkBindImageMemory(device, linear_img, img_mem, 0);
   assert(res == VK_SUCCESS);

   VkImageView img_view = VK_NULL_HANDLE;
   const VkImageViewCreateInfo iv_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = linear_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = atlas_format,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = 1,
         .layerCount = 1,
      },
   };
   res = p_vkCreateImageView(device, &iv_ci, NULL, &img_view);
   assert(res == VK_SUCCESS);

   VkSampler sampler = VK_NULL_HANDLE;
   const VkSamplerCreateInfo smp_ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
   };
   res = p_vkCreateSampler(device, &smp_ci, NULL, &sampler);
   assert(res == VK_SUCCESS);

   /* DADJUST is biased fixed point, not a two's complement field. */
   static const struct {
      float bias;
      uint32_t encoded;
   } bias_cases[] = {
      { -16.0f, 0U },
      { -1.25f, 4095U - 320U },
      { 0.0f, 4095U },
      { 0.5f, 4095U + 128U },
      { 16.0f, 8191U },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bias_cases); i++) {
      VkSamplerCreateInfo ci = smp_ci;
      ci.mipLodBias = bias_cases[i].bias;
      ci.maxLod = VK_LOD_CLAMP_NONE;
      VkSampler biased;
      assert(p_vkCreateSampler(device, &ci, NULL, &biased) == VK_SUCCESS);
      const struct pvr_sampler_descriptor *desc =
         &pvr_sampler_from_handle(biased)->descriptor;
      const struct VOLCANIC_TEXSTATE_SAMPLER_WORD0 word =
         pvr_csb_unpack(&desc->words[0], TEXSTATE_SAMPLER_WORD0);
      const struct VOLCANIC_TEXSTATE_SAMPLER_WORD0 gather =
         pvr_csb_unpack(&desc->gather_words[0], TEXSTATE_SAMPLER_WORD0);
      assert(word.dadjust == bias_cases[i].encoded);
      assert(gather.dadjust == word.dadjust);
      p_vkDestroySampler(device, biased, NULL);
   }

   /* Descriptors & pipeline layout. */
   const VkDescriptorSetLayoutBinding dsl_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &dsl_binding,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   res = p_vkCreateDescriptorSetLayout(device, &dsl_ci, NULL, &dsl);
   assert(res == VK_SUCCESS);

   const VkDescriptorPoolSize pool_size = {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
   };
   const VkDescriptorPoolCreateInfo dpool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   res = p_vkCreateDescriptorPool(device, &dpool_ci, NULL, &dpool);
   assert(res == VK_SUCCESS);

   const VkDescriptorSetAllocateInfo ds_alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet dset = VK_NULL_HANDLE;
   res = p_vkAllocateDescriptorSets(device, &ds_alloc, &dset);
   assert(res == VK_SUCCESS);

   const VkDescriptorBufferInfo dbi = {
      .buffer = buf,
      .offset = 0,
      .range = 4096,
   };
   const VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &dbi,
   };
   p_vkUpdateDescriptorSets(device, 1, &wds, 0, NULL);

   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   VkPipelineLayout playout = VK_NULL_HANDLE;
   res = p_vkCreatePipelineLayout(device, &pl_ci, NULL, &playout);
   assert(res == VK_SUCCESS);

   check_descriptor_backing(p_vkGetDeviceProcAddr, device, buf);
   check_descriptor_templates(p_vkGetDeviceProcAddr, device, buf);

   /* Compute shader module + compute pipeline (128-wide local_size_x). */
   VkShaderModule comp_mod = VK_NULL_HANDLE;
   const VkShaderModuleCreateInfo comp_sm_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(comp_spv),
      .pCode = comp_spv,
   };
   res = p_vkCreateShaderModule(device, &comp_sm_ci, NULL, &comp_mod);
   assert(res == VK_SUCCESS);

   const VkComputePipelineCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = comp_mod,
         .pName = "main",
      },
      .layout = playout,
   };
   VkPipeline comp_pipe = VK_NULL_HANDLE;
   res = p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp_ci, NULL, &comp_pipe);
   assert(res == VK_SUCCESS && comp_pipe != VK_NULL_HANDLE);

   /* Verify Vulkan 1.3 cache control + pipeline creation feedback + push descriptors +
    * GetDescriptorSetLayoutSupport + partially-bound descriptor indexing. */
   {
      LOAD_DEV(vkCreatePipelineCache);
      LOAD_DEV(vkDestroyPipelineCache);
      LOAD_DEV(vkGetDescriptorSetLayoutSupport);
      LOAD_DEV(vkCreateDescriptorUpdateTemplate);
      LOAD_DEV(vkDestroyDescriptorUpdateTemplate);
      LOAD_DEV(vkCmdPushDescriptorSetKHR);
      LOAD_DEV(vkCmdPushDescriptorSetWithTemplateKHR);

      /* Layout support: push descriptor cap (32) + inline uniform block cap (256B). */
      VkDescriptorSetLayoutBinding push_ok_bind = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 32,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      VkDescriptorSetLayoutCreateInfo push_sup_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
         .bindingCount = 1,
         .pBindings = &push_ok_bind,
      };
      VkDescriptorSetLayoutSupport sup = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
      };
      p_vkGetDescriptorSetLayoutSupport(device, &push_sup_ci, &sup);
      assert(sup.supported == VK_TRUE);
      push_ok_bind.descriptorCount = 33;
      p_vkGetDescriptorSetLayoutSupport(device, &push_sup_ci, &sup);
      assert(sup.supported == VK_FALSE);

      VkDescriptorSetLayoutBinding iub_bind = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
         .descriptorCount = 256,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      VkDescriptorSetLayoutCreateInfo iub_sup_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = &iub_bind,
      };
      p_vkGetDescriptorSetLayoutSupport(device, &iub_sup_ci, &sup);
      assert(sup.supported == VK_TRUE);
      iub_bind.descriptorCount = 512;
      p_vkGetDescriptorSetLayoutSupport(device, &iub_sup_ci, &sup);
      assert(sup.supported == VK_FALSE);

      /* Cache control + creation feedback on fresh application pipeline cache.
       * Attach a per-run unused specialization constant so Mesa's on-disk
       * shader cache cannot satisfy the initial cold-miss probe. */
      struct timespec cc_ts = { 0 };
      clock_gettime(CLOCK_MONOTONIC, &cc_ts);
      const uint64_t cc_nonce =
         ((uint64_t)getpid() << 32) ^ (uint64_t)cc_ts.tv_nsec ^
         ((uint64_t)cc_ts.tv_sec << 12);
      const VkSpecializationMapEntry cc_spec_map = {
         .constantID = 0x7fffU,
         .offset = 0,
         .size = sizeof(cc_nonce),
      };
      const VkSpecializationInfo cc_spec = {
         .mapEntryCount = 1,
         .pMapEntries = &cc_spec_map,
         .dataSize = sizeof(cc_nonce),
         .pData = &cc_nonce,
      };
      const VkPipelineCacheCreateInfo pcci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
         .flags = VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT,
      };
      VkPipelineCache pcache = VK_NULL_HANDLE;
      assert(p_vkCreatePipelineCache(device, &pcci, NULL, &pcache) == VK_SUCCESS);

      VkPipelineCreationFeedback pipe_fb = { 0 };
      VkPipelineCreationFeedback stage_fb = { 0 };
      const VkPipelineCreationFeedbackCreateInfo fb_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
         .pPipelineCreationFeedback = &pipe_fb,
         .pipelineStageCreationFeedbackCount = 1,
         .pPipelineStageCreationFeedbacks = &stage_fb,
      };
      VkComputePipelineCreateInfo cc_ci = cp_ci;
      cc_ci.stage.pSpecializationInfo = &cc_spec;
      cc_ci.pNext = &fb_ci;
      cc_ci.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT |
                    VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT;
      VkComputePipelineCreateInfo batch_ci[2] = { cc_ci, cp_ci };
      VkPipeline batch_pipes[2] = { (VkPipeline)1, (VkPipeline)1 };
      res = p_vkCreateComputePipelines(device, pcache, 2, batch_ci, NULL, batch_pipes);
      assert(res == VK_PIPELINE_COMPILE_REQUIRED);
      assert(batch_pipes[0] == VK_NULL_HANDLE && batch_pipes[1] == VK_NULL_HANDLE);
      assert(pipe_fb.flags == 0U);

      /* Cold compile populates pcache and sets VALID_BIT without APP_CACHE_HIT_BIT. */
      cc_ci.flags = 0;
      VkPipeline cold_pipe = VK_NULL_HANDLE;
      res = p_vkCreateComputePipelines(device, pcache, 1, &cc_ci, NULL, &cold_pipe);
      assert(res == VK_SUCCESS && cold_pipe != VK_NULL_HANDLE);
      assert((pipe_fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) != 0U);
      assert((pipe_fb.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) == 0U);
      assert((stage_fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) != 0U);

      /* Warm hit succeeds even with FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT and sets HIT bit. */
      cc_ci.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
      VkPipeline warm_pipe = VK_NULL_HANDLE;
      res = p_vkCreateComputePipelines(device, pcache, 1, &cc_ci, NULL, &warm_pipe);
      assert(res == VK_SUCCESS && warm_pipe != VK_NULL_HANDLE);
      assert((pipe_fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) != 0U);
      assert((pipe_fb.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) != 0U);
      assert((stage_fb.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) != 0U);

      p_vkDestroyPipeline(device, warm_pipe, NULL);
      p_vkDestroyPipeline(device, cold_pipe, NULL);

      /* The cache producer runs with disk caching disabled. Force the
       * implicit cache to wrap, then probe the newest and oldest keys.
       */
      if (cache_out_fd >= 0) {
         const struct pvr_volcanic_pipeline_cache *mem =
            &pvr_device_from_handle(device)->volcanic.mem_cache;
         VkSpecializationInfo spec = cc_spec;
         uint64_t key = cc_nonce;
         spec.pData = &key;
         VkComputePipelineCreateInfo ci = cc_ci;
         ci.stage.pSpecializationInfo = &spec;
         ci.flags = 0;
         VkPipeline pipe;
         for (unsigned i = 0; i <= ARRAY_SIZE(mem->entries); i++) {
            key = cc_nonce + i;
            assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci,
                                              NULL, &pipe) == VK_SUCCESS);
            p_vkDestroyPipeline(device, pipe, NULL);
            assert(mem->bytes <= PVR_VOLCANIC_PIPELINE_CACHE_BYTES);
            assert(mem->count <= ARRAY_SIZE(mem->entries));
         }
         ci.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
         assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci,
                                           NULL, &pipe) == VK_SUCCESS);
         p_vkDestroyPipeline(device, pipe, NULL);
         key = cc_nonce;
         assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci,
                                           NULL, &pipe) == VK_PIPELINE_COMPILE_REQUIRED);
         assert(pipe == VK_NULL_HANDLE);
         /* Evicting the implicit entry must not affect the application cache. */
         assert(p_vkCreateComputePipelines(device, pcache, 1, &ci,
                                           NULL, &pipe) == VK_SUCCESS);
         p_vkDestroyPipeline(device, pipe, NULL);
      }
      p_vkDestroyPipelineCache(device, pcache, NULL);

      /* Both arrays are indexed by workgroup ID. */
      const VkDescriptorSetLayoutBinding pbind[] = {
         { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_COMPUTE_BIT },
         { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2, VK_SHADER_STAGE_COMPUTE_BIT },
      };
      const VkDescriptorSetLayoutCreateInfo pdsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
         .bindingCount = ARRAY_SIZE(pbind),
         .pBindings = pbind,
      };
      VkDescriptorSetLayout pdsl = VK_NULL_HANDLE;
      assert(p_vkCreateDescriptorSetLayout(device, &pdsl_ci, NULL, &pdsl) == VK_SUCCESS);
      const VkPipelineLayoutCreateInfo ppl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &pdsl,
      };
      VkPipelineLayout pplayout = VK_NULL_HANDLE;
      assert(p_vkCreatePipelineLayout(device, &ppl_ci, NULL, &pplayout) == VK_SUCCESS);

      const VkDescriptorUpdateTemplateEntry pt_entry = {
         .dstBinding = 1,
         .dstArrayElement = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .stride = sizeof(VkDescriptorImageInfo),
      };
      const VkDescriptorUpdateTemplateCreateInfo pt_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
         .descriptorUpdateEntryCount = 1,
         .pDescriptorUpdateEntries = &pt_entry,
         .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR,
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_COMPUTE,
         .pipelineLayout = pplayout,
         .set = 0,
      };
      VkDescriptorUpdateTemplate ptmpl = VK_NULL_HANDLE;
      assert(p_vkCreateDescriptorUpdateTemplate(device, &pt_ci, NULL, &ptmpl) == VK_SUCCESS);

      /* Partially-bound layout creation + allocation check. */
      const VkDescriptorBindingFlags pb_flags[2] = {
         VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
         VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
      };
      const VkDescriptorSetLayoutBindingFlagsCreateInfo pb_flags_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 2,
         .pBindingFlags = pb_flags,
      };
      const VkDescriptorSetLayoutBinding pb_binds[2] = {
         { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
           .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
         { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
           .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      };
      const VkDescriptorSetLayoutCreateInfo pb_dsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &pb_flags_ci,
         .bindingCount = 2,
         .pBindings = pb_binds,
      };
      VkDescriptorSetLayout pb_dsl = VK_NULL_HANDLE;
      assert(p_vkCreateDescriptorSetLayout(device, &pb_dsl_ci, NULL, &pb_dsl) == VK_SUCCESS);

      LOAD_DEV(vkCreateCommandPool);
      LOAD_DEV(vkDestroyCommandPool);
      LOAD_DEV(vkAllocateCommandBuffers);
      LOAD_DEV(vkBeginCommandBuffer);
      LOAD_DEV(vkEndCommandBuffer);
      LOAD_DEV(vkCmdBindPipeline);
      LOAD_DEV(vkCmdDispatch);

      const VkCommandPoolCreateInfo pcp_ci = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .queueFamilyIndex = 0,
      };
      VkCommandPool pcp = VK_NULL_HANDLE;
      assert(p_vkCreateCommandPool(device, &pcp_ci, NULL, &pcp) == VK_SUCCESS);
      const VkCommandBufferAllocateInfo pcb_ai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pcp,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      VkCommandBuffer pcb = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, &pcb_ai, &pcb) == VK_SUCCESS);
      const VkCommandBufferBeginInfo pcb_bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      assert(p_vkBeginCommandBuffer(pcb, &pcb_bi) == VK_SUCCESS);
      VkShaderModuleCreateInfo push_sm = comp_sm_ci;
      push_sm.pCode = indexed_push_spv;
      push_sm.codeSize = sizeof(indexed_push_spv);
      VkComputePipelineCreateInfo push_ci = cp_ci;
      push_ci.layout = pplayout;
      assert(p_vkCreateShaderModule(device, &push_sm, NULL, &push_ci.stage.module) == VK_SUCCESS);
      VkPipeline push_pipe;
      assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &push_ci, NULL,
                                         &push_pipe) == VK_SUCCESS);
      p_vkDestroyShaderModule(device, push_ci.stage.module, NULL);
      p_vkCmdBindPipeline(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, push_pipe);

      VkImageViewCreateInfo other_ci = iv_ci;
      other_ci.subresourceRange.baseArrayLayer = 1;
      VkImageView other_view;
      assert(p_vkCreateImageView(device, &other_ci, NULL, &other_view) == VK_SUCCESS);
      VkDescriptorImageInfo images[] = {
         { sampler, img_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
         { sampler, img_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
      };
      const VkDescriptorBufferInfo buffers[] = { { buf, 0, 16 }, { buf, 256, 16 } };
      VkWriteDescriptorSet writes[] = {
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
           .descriptorType = pbind[0].descriptorType, .descriptorCount = 2,
           .pBufferInfo = buffers },
         { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1,
           .descriptorType = pbind[1].descriptorType, .descriptorCount = 2,
           .pImageInfo = images },
      };
      p_vkCmdPushDescriptorSetKHR(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, pplayout,
                                   0, ARRAY_SIZE(writes), writes);
      struct pvr_volcanic_cmd_buffer *cmd = pvr_volcanic_cmd_buffer_from_handle(pcb);
      const struct pvr_descriptor_set *push = cmd->push_set_compute.set;
      assert(push && !push->dev_addr.addr && push->size && push->tex_state_size);
      p_vkCmdDispatch(pcb, 2, 1, 1);
      const pvr_dev_addr_t first = push->dev_addr;
      const uint32_t *descs = uploaded_words(cmd, first, push->size / 4);
      assert(!memcmp(descs, push->mapping, push->size));
      const pvr_dev_addr_t heap = cmd->device->heaps.texture_state_heap->base_addr;
      const uint32_t base = push->tex_state_base_idx;
      const uint32_t *tex = uploaded_words(cmd, PVR_DEV_ADDR_OFFSET(heap, 16ULL * base),
                                           push->tex_state_size / 4);
      assert(!memcmp(tex, push->tex_state_mapping, push->tex_state_size));

      /* A partial template push must replace the texture snapshot without
       * modifying the first dispatch's state or dropping the SSBOs.
       */
      uint32_t gen = push->update_gen;
      images[1].imageView = other_view;
      p_vkCmdPushDescriptorSetWithTemplateKHR(pcb, ptmpl, pplayout, 0, &images[1]);
      assert(push->update_gen != gen && !push->dev_addr.addr);
      p_vkCmdDispatch(pcb, 2, 1, 1);
      assert(push->dev_addr.addr && push->dev_addr.addr != first.addr);
      assert(push->tex_state_base_idx != base);
      const pvr_dev_addr_t next = PVR_DEV_ADDR_OFFSET(heap, 16ULL * push->tex_state_base_idx);
      assert(!memcmp(uploaded_words(cmd, next, push->tex_state_size / 4),
                     push->tex_state_mapping, push->tex_state_size));
      assert(memcmp(tex, push->tex_state_mapping, push->tex_state_size));
      assert(!memcmp(descs, push->mapping, sizeof(struct pvr_buffer_descriptor) * 2));

      gen = push->update_gen;
      const VkDescriptorBufferInfo replacement = { buf, 512, 16 };
      writes[0].pBufferInfo = &replacement;
      writes[0].dstArrayElement = 1;
      writes[0].descriptorCount = 1;
      p_vkCmdPushDescriptorSetKHR(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, pplayout, 0, 1, writes);
      assert(push->update_gen != gen && !push->dev_addr.addr);
      p_vkCmdDispatch(pcb, 2, 1, 1);
      assert(!memcmp(uploaded_words(cmd, push->dev_addr, push->size / 4),
                     push->mapping, push->size));
      assert(memcmp(descs, push->mapping, sizeof(struct pvr_buffer_descriptor) * 2));

      /* Vulkan 1.4: maintenance6 BindBufferMemory2/BindImageMemory2 VkBindMemoryStatus,
       * null CmdBindIndexBuffer2, and dynamic_rendering_local_read commands. */
      {
         LOAD_DEV(vkBindBufferMemory2);
         LOAD_DEV(vkBindImageMemory2);
         LOAD_DEV(vkCmdBindIndexBuffer2);
         LOAD_DEV(vkCmdSetRenderingAttachmentLocations);
         LOAD_DEV(vkCmdSetRenderingInputAttachmentIndices);

         const VkBufferCreateInfo m6_bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 256,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
         };
         VkBuffer m6_buf = VK_NULL_HANDLE;
         assert(p_vkCreateBuffer(device, &m6_bci, NULL, &m6_buf) == VK_SUCCESS);
         VkMemoryRequirements m6_breq;
         p_vkGetBufferMemoryRequirements(device, m6_buf, &m6_breq);
         const VkMemoryAllocateInfo m6_bai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = m6_breq.size,
            .memoryTypeIndex = 0,
         };
         VkDeviceMemory m6_bmem = VK_NULL_HANDLE;
         assert(p_vkAllocateMemory(device, &m6_bai, NULL, &m6_bmem) == VK_SUCCESS);
         VkResult bind_buf_status_res = VK_ERROR_UNKNOWN;
         const VkBindMemoryStatus bind_buf_status = {
            .sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS,
            .pResult = &bind_buf_status_res,
         };
         const VkBindBufferMemoryInfo bind_buf_info = {
            .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
            .pNext = &bind_buf_status,
            .buffer = m6_buf,
            .memory = m6_bmem,
            .memoryOffset = 0,
         };
         assert(p_vkBindBufferMemory2(device, 1, &bind_buf_info) == VK_SUCCESS);
         assert(bind_buf_status_res == VK_SUCCESS);
         p_vkDestroyBuffer(device, m6_buf, NULL);
         p_vkFreeMemory(device, m6_bmem, NULL);

         const VkImageCreateInfo m6_ici = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = { 32, 32, 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         };
         VkImage m6_img = VK_NULL_HANDLE;
         assert(p_vkCreateImage(device, &m6_ici, NULL, &m6_img) == VK_SUCCESS);
         VkMemoryRequirements m6_ireq;
         p_vkGetImageMemoryRequirements(device, m6_img, &m6_ireq);
         const VkMemoryAllocateInfo m6_iai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = m6_ireq.size,
            .memoryTypeIndex = 0,
         };
         VkDeviceMemory m6_imem = VK_NULL_HANDLE;
         assert(p_vkAllocateMemory(device, &m6_iai, NULL, &m6_imem) == VK_SUCCESS);
         VkResult bind_img_status_res = VK_ERROR_UNKNOWN;
         const VkBindMemoryStatus bind_img_status = {
            .sType = VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS,
            .pResult = &bind_img_status_res,
         };
         const VkBindImageMemoryInfo bind_img_info = {
            .sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
            .pNext = &bind_img_status,
            .image = m6_img,
            .memory = m6_imem,
            .memoryOffset = 0,
         };
         assert(p_vkBindImageMemory2(device, 1, &bind_img_info) == VK_SUCCESS);
         assert(bind_img_status_res == VK_SUCCESS);
         p_vkDestroyImage(device, m6_img, NULL);
         p_vkFreeMemory(device, m6_imem, NULL);

         p_vkCmdBindIndexBuffer2(pcb, VK_NULL_HANDLE, 0, 0, VK_INDEX_TYPE_UINT16);
         const uint32_t loc0 = 0U;
         const VkRenderingAttachmentLocationInfo loc_info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO,
            .colorAttachmentCount = 1,
            .pColorAttachmentLocations = &loc0,
         };
         const VkRenderingInputAttachmentIndexInfo ia_info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO,
            .colorAttachmentCount = 1,
            .pColorAttachmentInputIndices = &loc0,
         };
         p_vkCmdSetRenderingAttachmentLocations(pcb, &loc_info);
         p_vkCmdSetRenderingInputAttachmentIndices(pcb, &ia_info);
      }

      assert(p_vkEndCommandBuffer(pcb) == VK_SUCCESS);

      p_vkDestroyCommandPool(device, pcp, NULL);
      p_vkDestroyDescriptorSetLayout(device, pb_dsl, NULL);
      p_vkDestroyImageView(device, other_view, NULL);
      p_vkDestroyPipeline(device, push_pipe, NULL);
      p_vkDestroyDescriptorUpdateTemplate(device, ptmpl, NULL);
      p_vkDestroyPipelineLayout(device, pplayout, NULL);
      p_vkDestroyDescriptorSetLayout(device, pdsl, NULL);

      /* Variable descriptor count layout support + update-after-bind pool +
       * post-dispatch descriptor update check. */
      const VkDescriptorBindingFlags vdc_flags[2] = {
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
      };
      const VkDescriptorSetLayoutBindingFlagsCreateInfo vdc_flags_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 2,
         .pBindingFlags = vdc_flags,
      };
      const VkDescriptorSetLayoutBinding vdc_binds[2] = {
         { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
           .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
         { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
           .descriptorCount = 1024, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      };
      const VkDescriptorSetLayoutCreateInfo vdc_dsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &vdc_flags_ci,
         .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         .bindingCount = 2,
         .pBindings = vdc_binds,
      };
      VkDescriptorSetVariableDescriptorCountLayoutSupport vdc_sup = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT,
      };
      VkDescriptorSetLayoutSupport vdc_lsup = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
         .pNext = &vdc_sup,
      };
      p_vkGetDescriptorSetLayoutSupport(device, &vdc_dsl_ci, &vdc_lsup);
      assert(vdc_lsup.supported == VK_TRUE);
      assert(vdc_sup.maxVariableDescriptorCount == 65536U);

      VkDescriptorSetLayout vdc_dsl = VK_NULL_HANDLE;
      assert(p_vkCreateDescriptorSetLayout(device, &vdc_dsl_ci, NULL, &vdc_dsl) == VK_SUCCESS);

      const VkPipelineLayoutCreateInfo vdc_pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &vdc_dsl,
      };
      VkPipelineLayout vdc_pl = VK_NULL_HANDLE;
      assert(p_vkCreatePipelineLayout(device, &vdc_pl_ci, NULL, &vdc_pl) == VK_SUCCESS);

      const VkDescriptorPoolSize vdc_pool_sizes[2] = {
         { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1 },
         { .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 256 },
      };
      const VkDescriptorPoolCreateInfo vdc_pool_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = vdc_pool_sizes,
      };
      VkDescriptorPool vdc_pool = VK_NULL_HANDLE;
      assert(p_vkCreateDescriptorPool(device, &vdc_pool_ci, NULL, &vdc_pool) == VK_SUCCESS);

      const uint32_t vdc_count = 256U;
      const VkDescriptorSetVariableDescriptorCountAllocateInfo vdc_alloc_ext = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
         .descriptorSetCount = 1,
         .pDescriptorCounts = &vdc_count,
      };
      const VkDescriptorSetAllocateInfo vdc_alloc_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .pNext = &vdc_alloc_ext,
         .descriptorPool = vdc_pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &vdc_dsl,
      };
      VkDescriptorSet vdc_set = VK_NULL_HANDLE;
      assert(p_vkAllocateDescriptorSets(device, &vdc_alloc_ci, &vdc_set) == VK_SUCCESS);

      VkCommandBuffer uab_cb = VK_NULL_HANDLE;
      assert(p_vkCreateCommandPool(device, &pcp_ci, NULL, &pcp) == VK_SUCCESS);
      const VkCommandBufferAllocateInfo uab_ai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pcp,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      assert(p_vkAllocateCommandBuffers(device, &uab_ai, &uab_cb) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(uab_cb, &pcb_bi) == VK_SUCCESS);
      p_vkCmdBindPipeline(uab_cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      p_vkCmdBindDescriptorSets(uab_cb, VK_PIPELINE_BIND_POINT_COMPUTE, vdc_pl, 0, 1, &vdc_set, 0, NULL);
      p_vkCmdDispatch(uab_cb, 1, 1, 1);

      /* Update binding 0 after recording CmdBindDescriptorSets + CmdDispatch. */
      const VkWriteDescriptorSet uab_wds = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = vdc_set,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &dbi,
      };
      p_vkUpdateDescriptorSets(device, 1, &uab_wds, 0, NULL);
      assert(p_vkEndCommandBuffer(uab_cb) == VK_SUCCESS);

      p_vkDestroyCommandPool(device, pcp, NULL);
      p_vkDestroyDescriptorPool(device, vdc_pool, NULL);
      p_vkDestroyPipelineLayout(device, vdc_pl, NULL);
      p_vkDestroyDescriptorSetLayout(device, vdc_dsl, NULL);

      /* Storage image and storage texel buffer UAB + partially-bound +
       * variable descriptor count + 16/17 storage image layout checks. */
      {
         LOAD_DEV(vkCreateBufferView);
         LOAD_DEV(vkDestroyBufferView);
         struct transfer_test_image si_img = make_test_image(
            p_vkGetDeviceProcAddr, device, VK_FORMAT_R32_UINT,
            (VkExtent3D){ 8, 8, 1 }, 1, 1, VK_IMAGE_USAGE_STORAGE_BIT);
         const VkImageViewCreateInfo si_iv_ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = si_img.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R32_UINT,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
         };
         VkImageView si_iv = VK_NULL_HANDLE;
         assert(p_vkCreateImageView(device, &si_iv_ci, NULL, &si_iv) == VK_SUCCESS);

         const VkBufferViewCreateInfo stb_bv_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .buffer = buf,
            .format = VK_FORMAT_R32_UINT,
            .offset = 256,
            .range = 16500 * 4,
         };
         VkBufferView stb_bv = VK_NULL_HANDLE;
         assert(p_vkCreateBufferView(device, &stb_bv_ci, NULL, &stb_bv) == VK_SUCCESS);

         for (unsigned kind = 0; kind < 2; kind++) {
            const VkDescriptorType dtype =
               kind ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                    : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            const VkDescriptorBindingFlags suab_bflags[2] = {
               VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                  VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                  VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
               VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                  VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                  VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
                  VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
            };
            const VkDescriptorSetLayoutBindingFlagsCreateInfo suab_fci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
               .bindingCount = 2,
               .pBindingFlags = suab_bflags,
            };
            const VkDescriptorSetLayoutBinding suab_binds[2] = {
               { .binding = 0, .descriptorType = dtype,
                 .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
               { .binding = 1, .descriptorType = dtype,
                 .descriptorCount = 1024, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
            };
            const VkDescriptorSetLayoutCreateInfo suab_dsl_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
               .pNext = &suab_fci,
               .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
               .bindingCount = 2,
               .pBindings = suab_binds,
            };
            VkDescriptorSetVariableDescriptorCountLayoutSupport suab_vsup = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT,
            };
            VkDescriptorSetLayoutSupport suab_lsup = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
               .pNext = &suab_vsup,
            };
            p_vkGetDescriptorSetLayoutSupport(device, &suab_dsl_ci, &suab_lsup);
            assert(suab_lsup.supported == VK_TRUE);
            assert(suab_vsup.maxVariableDescriptorCount == 65536U);

            VkDescriptorSetLayout suab_dsl = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorSetLayout(device, &suab_dsl_ci, NULL, &suab_dsl) == VK_SUCCESS);

            const VkPipelineLayoutCreateInfo suab_pl_ci = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
               .setLayoutCount = 1,
               .pSetLayouts = &suab_dsl,
            };
            VkPipelineLayout suab_pl = VK_NULL_HANDLE;
            assert(p_vkCreatePipelineLayout(device, &suab_pl_ci, NULL, &suab_pl) == VK_SUCCESS);

            const VkDescriptorPoolSize suab_ps = { .type = dtype, .descriptorCount = 128 };
            const VkDescriptorPoolCreateInfo suab_dp_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
               .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
               .maxSets = 1,
               .poolSizeCount = 1,
               .pPoolSizes = &suab_ps,
            };
            VkDescriptorPool suab_dp = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorPool(device, &suab_dp_ci, NULL, &suab_dp) == VK_SUCCESS);

            const uint32_t suab_vcount = 16U;
            const VkDescriptorSetVariableDescriptorCountAllocateInfo suab_vai = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
               .descriptorSetCount = 1,
               .pDescriptorCounts = &suab_vcount,
            };
            const VkDescriptorSetAllocateInfo suab_ai = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
               .pNext = &suab_vai,
               .descriptorPool = suab_dp,
               .descriptorSetCount = 1,
               .pSetLayouts = &suab_dsl,
            };
            VkDescriptorSet suab_set = VK_NULL_HANDLE;
            assert(p_vkAllocateDescriptorSets(device, &suab_ai, &suab_set) == VK_SUCCESS);

            struct pvr_descriptor_set *dset = (void *)(uintptr_t)suab_set;
            assert(dset->layout->in_memory);
            assert(dset->variable_descriptor_count == suab_vcount);
            assert(dset->size == (1U + suab_vcount) * sizeof(struct pvr_image_descriptor));
            assert(dset->tex_state_size == (1U + suab_vcount) * 32U);

            VkCommandBuffer suab_cb = VK_NULL_HANDLE;
            assert(p_vkCreateCommandPool(device, &pcp_ci, NULL, &pcp) == VK_SUCCESS);
            const VkCommandBufferAllocateInfo suab_cb_ai = {
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
               .commandPool = pcp,
               .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
               .commandBufferCount = 1,
            };
            assert(p_vkAllocateCommandBuffers(device, &suab_cb_ai, &suab_cb) == VK_SUCCESS);
            assert(p_vkBeginCommandBuffer(suab_cb, &pcb_bi) == VK_SUCCESS);
            p_vkCmdBindPipeline(suab_cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
            p_vkCmdBindDescriptorSets(suab_cb, VK_PIPELINE_BIND_POINT_COMPUTE, suab_pl, 0, 1, &suab_set, 0, NULL);
            p_vkCmdDispatch(suab_cb, 1, 1, 1);

            /* Update binding 1 elem 5 after bind+dispatch; leave others zero. */
            const VkDescriptorImageInfo suab_ii = {
               .imageView = si_iv,
               .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            };
            const VkWriteDescriptorSet suab_wds = {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = suab_set,
               .dstBinding = 1,
               .dstArrayElement = 5,
               .descriptorCount = 1,
               .descriptorType = dtype,
               .pImageInfo = kind ? NULL : &suab_ii,
               .pTexelBufferView = kind ? &stb_bv : NULL,
            };
            p_vkUpdateDescriptorSets(device, 1, &suab_wds, 0, NULL);
            assert(p_vkEndCommandBuffer(suab_cb) == VK_SUCCESS);

            const struct pvr_descriptor_set_layout_binding *b1 = &dset->layout->bindings[1];
            const uint8_t *slot5 = (const uint8_t *)dset->mapping + b1->offset + 5 * b1->stride;
            const uint8_t *slot4 = (const uint8_t *)dset->mapping + b1->offset + 4 * b1->stride;
            uint8_t zero[sizeof(struct pvr_image_descriptor)] = { 0 };
            assert(!memcmp(slot4, zero, sizeof(zero)));
            assert(memcmp(slot5, zero, sizeof(zero)) != 0);
            const struct pvr_image_descriptor *desc5 = (const void *)slot5;
            if (kind) {
               assert(desc5->meta[PCO_IMAGE_META_BUFFER_ELEMS] == 16500U);
            } else {
               assert(dset->storage_pck_info == NULL);
               const struct pvr_image_view *piv = (const void *)(uintptr_t)si_iv;
               assert(piv->vk.format == VK_FORMAT_R32_UINT);
               assert(desc5->meta[PCO_IMAGE_META_PCK_INFO] ==
                      pco_setup_pck_info(PIPE_FORMAT_R32_UINT));

               /* Verify copying an in-memory STORAGE_IMAGE into a static set
                * preserves meta[PCO_IMAGE_META_PCK_INFO] in storage_pck_info. */
               const VkDescriptorSetLayoutBinding st_bind = {
                  .binding = 0,
                  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                  .descriptorCount = 1,
                  .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
               };
               const VkDescriptorSetLayoutCreateInfo st_dsl_ci = {
                  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                  .bindingCount = 1,
                  .pBindings = &st_bind,
               };
               VkDescriptorSetLayout st_dsl = VK_NULL_HANDLE;
               assert(p_vkCreateDescriptorSetLayout(device, &st_dsl_ci, NULL, &st_dsl) == VK_SUCCESS);
               const VkDescriptorPoolSize st_ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1 };
               const VkDescriptorPoolCreateInfo st_dp_ci = {
                  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                  .maxSets = 1,
                  .poolSizeCount = 1,
                  .pPoolSizes = &st_ps,
               };
               VkDescriptorPool st_dp = VK_NULL_HANDLE;
               assert(p_vkCreateDescriptorPool(device, &st_dp_ci, NULL, &st_dp) == VK_SUCCESS);
               const VkDescriptorSetAllocateInfo st_ai = {
                  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                  .descriptorPool = st_dp,
                  .descriptorSetCount = 1,
                  .pSetLayouts = &st_dsl,
               };
               VkDescriptorSet st_set = VK_NULL_HANDLE;
               assert(p_vkAllocateDescriptorSets(device, &st_ai, &st_set) == VK_SUCCESS);
               struct pvr_descriptor_set *st_dset = (void *)(uintptr_t)st_set;
               assert(!st_dset->layout->in_memory);
               const VkCopyDescriptorSet cds = {
                  .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
                  .srcSet = suab_set,
                  .srcBinding = 1,
                  .srcArrayElement = 5,
                  .dstSet = st_set,
                  .dstBinding = 0,
                  .dstArrayElement = 0,
                  .descriptorCount = 1,
               };
               p_vkUpdateDescriptorSets(device, 0, NULL, 1, &cds);
               assert(st_dset->storage_pck_info != NULL);
               assert(st_dset->storage_pck_info[0] == desc5->meta[PCO_IMAGE_META_PCK_INFO]);
               p_vkDestroyDescriptorPool(device, st_dp, NULL);
               p_vkDestroyDescriptorSetLayout(device, st_dsl, NULL);
            }
            const uint8_t *tex5 = (const uint8_t *)dset->tex_state_mapping + b1->tex_state_offset + 5 * b1->tex_state_stride;
            const uint8_t *tex4 = (const uint8_t *)dset->tex_state_mapping + b1->tex_state_offset + 4 * b1->tex_state_stride;
            assert(!memcmp(tex4, zero, 32U));
            assert(memcmp(tex5, zero, 16U) != 0);

            p_vkDestroyCommandPool(device, pcp, NULL);
            p_vkDestroyDescriptorPool(device, suab_dp, NULL);
            p_vkDestroyPipelineLayout(device, suab_pl, NULL);
            p_vkDestroyDescriptorSetLayout(device, suab_dsl, NULL);
         }

         /* Verify 16 storage images fit in static SH (512 B) while 17 spill
          * cleanly to in-memory layout (544 B > 512 B). */
         for (unsigned count = 16U; count <= 17U; count++) {
            const VkDescriptorSetLayoutBinding b = {
               .binding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = count,
               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            };
            const VkDescriptorSetLayoutCreateInfo ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
               .bindingCount = 1,
               .pBindings = &b,
            };
            VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorSetLayout(device, &ci, NULL, &dsl) == VK_SUCCESS);
            const struct pvr_descriptor_set_layout *l = (const void *)(uintptr_t)dsl;
            assert(l->size == count * sizeof(struct pvr_image_descriptor));
            assert(l->in_memory == (count > 16U));
            p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
         }

         /* Verify non-uniform storage texel buffer array indexing compiles
          * through waterfall lowering for load, atomic, and store. */
         {
            static const uint32_t nu_stb_cs_spv[] = {
               0x07230203u, 0x00010500u, 0x0008000bu, 0x0000004au, 0x00000000u, 0x00020011u,
               0x00000001u, 0x00020011u, 0x0000002fu, 0x00020011u, 0x000014b5u, 0x00020011u,
               0x000014b6u, 0x00020011u, 0x000014c0u, 0x0006000bu, 0x00000001u, 0x4c534c47u,
               0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
               0x0008000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000au,
               0x00000019u, 0x00000040u, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000010u,
               0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00080004u,
               0x455f4c47u, 0x6e5f5458u, 0x6e756e6fu, 0x726f6669u, 0x75715f6du, 0x66696c61u,
               0x00726569u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00080005u,
               0x0000000au, 0x4c5f6c67u, 0x6c61636fu, 0x6f766e49u, 0x69746163u, 0x6e496e6fu,
               0x00786564u, 0x00040005u, 0x00000019u, 0x73667562u, 0x00000000u, 0x00030005u,
               0x0000003eu, 0x0054554fu, 0x00040006u, 0x0000003eu, 0x00000000u, 0x00000076u,
               0x00040005u, 0x00000040u, 0x6274756fu, 0x00000000u, 0x00040047u, 0x0000000au,
               0x0000000bu, 0x0000001du, 0x00040047u, 0x00000019u, 0x00000021u, 0x00000001u,
               0x00040047u, 0x00000019u, 0x00000022u, 0x00000000u, 0x00030047u, 0x0000001bu,
               0x000014b4u, 0x00030047u, 0x0000001du, 0x000014b4u, 0x00030047u, 0x0000001eu,
               0x000014b4u, 0x00030047u, 0x0000002eu, 0x000014b4u, 0x00030047u, 0x00000033u,
               0x000014b4u, 0x00040047u, 0x0000003du, 0x00000006u, 0x00000004u, 0x00030047u,
               0x0000003eu, 0x00000002u, 0x00050048u, 0x0000003eu, 0x00000000u, 0x00000023u,
               0x00000000u, 0x00040047u, 0x00000040u, 0x00000021u, 0x00000000u, 0x00040047u,
               0x00000040u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000049u, 0x0000000bu,
               0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
               0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040020u, 0x00000009u,
               0x00000001u, 0x00000006u, 0x0004003bu, 0x00000009u, 0x0000000au, 0x00000001u,
               0x0004002bu, 0x00000006u, 0x0000000eu, 0x00000001u, 0x0004002bu, 0x00000006u,
               0x00000010u, 0x00000000u, 0x00020014u, 0x00000011u, 0x0004002bu, 0x00000006u,
               0x00000013u, 0x00000003u, 0x00090019u, 0x00000016u, 0x00000006u, 0x00000005u,
               0x00000000u, 0x00000000u, 0x00000000u, 0x00000002u, 0x00000021u, 0x0003001du,
               0x00000017u, 0x00000016u, 0x00040020u, 0x00000018u, 0x00000000u, 0x00000017u,
               0x0004003bu, 0x00000018u, 0x00000019u, 0x00000000u, 0x00040020u, 0x0000001cu,
               0x00000000u, 0x00000016u, 0x00040015u, 0x00000020u, 0x00000020u, 0x00000001u,
               0x00040017u, 0x00000022u, 0x00000006u, 0x00000004u, 0x0004002bu, 0x00000006u,
               0x0000002au, 0x00002000u, 0x00040020u, 0x0000002du, 0x0000000bu, 0x00000006u,
               0x0004002bu, 0x00000006u, 0x00000035u, 0x00002010u, 0x0004002bu, 0x00000006u,
               0x0000003cu, 0x00000010u, 0x0004001cu, 0x0000003du, 0x00000006u, 0x0000003cu,
               0x0003001eu, 0x0000003eu, 0x0000003du, 0x00040020u, 0x0000003fu, 0x0000000cu,
               0x0000003eu, 0x0004003bu, 0x0000003fu, 0x00000040u, 0x0000000cu, 0x0004002bu,
               0x00000020u, 0x00000041u, 0x00000000u, 0x00040020u, 0x00000046u, 0x0000000cu,
               0x00000006u, 0x00040017u, 0x00000048u, 0x00000006u, 0x00000003u, 0x0006002cu,
               0x00000048u, 0x00000049u, 0x0000003cu, 0x0000000eu, 0x0000000eu, 0x00050036u,
               0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
               0x0004003du, 0x00000006u, 0x0000000bu, 0x0000000au, 0x000500c7u, 0x00000006u,
               0x0000000fu, 0x0000000bu, 0x0000000eu, 0x000500aau, 0x00000011u, 0x00000012u,
               0x0000000fu, 0x00000010u, 0x000600a9u, 0x00000006u, 0x00000014u, 0x00000012u,
               0x0000000eu, 0x00000013u, 0x00040053u, 0x00000006u, 0x0000001bu, 0x00000014u,
               0x00050041u, 0x0000001cu, 0x0000001du, 0x00000019u, 0x0000001bu, 0x0004003du,
               0x00000016u, 0x0000001eu, 0x0000001du, 0x0004007cu, 0x00000020u, 0x00000021u,
               0x0000000bu, 0x00060062u, 0x00000022u, 0x00000023u, 0x0000001eu, 0x00000021u,
               0x00002000u, 0x00050051u, 0x00000006u, 0x00000024u, 0x00000023u, 0x00000000u,
               0x00050080u, 0x00000006u, 0x0000002bu, 0x0000000bu, 0x0000002au, 0x0004007cu,
               0x00000020u, 0x0000002cu, 0x0000002bu, 0x0006003cu, 0x0000002du, 0x0000002eu,
               0x0000001du, 0x0000002cu, 0x00000010u, 0x000700eau, 0x00000006u, 0x0000002fu,
               0x0000002eu, 0x0000000eu, 0x00000010u, 0x0000000eu, 0x0004003du, 0x00000016u,
               0x00000033u, 0x0000001du, 0x00050080u, 0x00000006u, 0x00000036u, 0x0000000bu,
               0x00000035u, 0x0004007cu, 0x00000020u, 0x00000037u, 0x00000036u, 0x00050080u,
               0x00000006u, 0x0000003au, 0x00000024u, 0x0000002fu, 0x00070050u, 0x00000022u,
               0x0000003bu, 0x0000003au, 0x00000010u, 0x00000010u, 0x00000010u, 0x00050063u,
               0x00000033u, 0x00000037u, 0x0000003bu, 0x00002000u, 0x000500c6u, 0x00000006u,
               0x00000045u, 0x00000024u, 0x0000002fu, 0x00060041u, 0x00000046u, 0x00000047u,
               0x00000040u, 0x00000041u, 0x0000000bu, 0x0003003eu, 0x00000047u, 0x00000045u,
               0x000100fdu, 0x00010038u,
            };
            const VkDescriptorBindingFlags nu_bflags[2] = {
               0,
               VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                  VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                  VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
            };
            const VkDescriptorSetLayoutBindingFlagsCreateInfo nu_fci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
               .bindingCount = 2,
               .pBindingFlags = nu_bflags,
            };
            const VkDescriptorSetLayoutBinding nu_binds[2] = {
               { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
               { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                 .descriptorCount = 8, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            };
            const VkDescriptorSetLayoutCreateInfo nu_dsl_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
               .pNext = &nu_fci,
               .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
               .bindingCount = 2,
               .pBindings = nu_binds,
            };
            VkDescriptorSetLayout nu_dsl = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorSetLayout(device, &nu_dsl_ci, NULL, &nu_dsl) == VK_SUCCESS);
            const VkPipelineLayoutCreateInfo nu_pl_ci = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
               .setLayoutCount = 1,
               .pSetLayouts = &nu_dsl,
            };
            VkPipelineLayout nu_pl = VK_NULL_HANDLE;
            assert(p_vkCreatePipelineLayout(device, &nu_pl_ci, NULL, &nu_pl) == VK_SUCCESS);
            const VkShaderModuleCreateInfo nu_sm_ci = {
               .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
               .codeSize = sizeof(nu_stb_cs_spv),
               .pCode = nu_stb_cs_spv,
            };
            VkShaderModule nu_sm = VK_NULL_HANDLE;
            assert(p_vkCreateShaderModule(device, &nu_sm_ci, NULL, &nu_sm) == VK_SUCCESS);
            const VkComputePipelineCreateInfo nu_cp_ci = {
               .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
               .stage = {
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = nu_sm,
                  .pName = "main",
               },
               .layout = nu_pl,
            };
            VkPipeline nu_pipe = VK_NULL_HANDLE;
            assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &nu_cp_ci, NULL, &nu_pipe) == VK_SUCCESS);
            const struct pvr_volcanic_pipeline *pp = pvr_volcanic_pipeline_from_handle(nu_pipe);
            assert(pp->compute.desc_set_in_memory_mask & BITFIELD_BIT(0));
            p_vkDestroyPipeline(device, nu_pipe, NULL);
            p_vkDestroyShaderModule(device, nu_sm, NULL);
            p_vkDestroyPipelineLayout(device, nu_pl, NULL);
            p_vkDestroyDescriptorSetLayout(device, nu_dsl, NULL);
         }

         /* VK_EXT_mutable_descriptor_type unit tests: advertisement, layout
          * sizing, pool allocation (including HOST_ONLY), slot mutation with
          * zeroed stale metadata, UAB/partially-bound/variable-count, and
          * cross-layout vkCopyDescriptorSets (including STORAGE_IMAGE pck_info). */
         {
            LOAD_INST(vkGetPhysicalDeviceFeatures2);
            uint32_t mext_count = 0;
            assert(p_vkEnumerateDeviceExtensionProperties(pdev, NULL, &mext_count, NULL) == VK_SUCCESS);
            VkExtensionProperties *mexts = calloc(mext_count, sizeof(*mexts));
            assert(mexts);
            assert(p_vkEnumerateDeviceExtensionProperties(pdev, NULL, &mext_count, mexts) == VK_SUCCESS);
            bool has_mutable_ext = false;
            for (uint32_t i = 0; i < mext_count; i++) {
               if (!strcmp(mexts[i].extensionName, VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME)) {
                  has_mutable_ext = true;
                  break;
               }
            }
            free(mexts);
            assert(has_mutable_ext);

            VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mfeat = {
               .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT,
            };
            VkPhysicalDeviceFeatures2 mf2 = {
               .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
               .pNext = &mfeat,
            };
            p_vkGetPhysicalDeviceFeatures2(pdev, &mf2);
            assert(mfeat.mutableDescriptorType == VK_TRUE);

            /* 1. Layout sizing checks across type subsets. */
            const VkDescriptorType t_buf[] = {
               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            };
            const VkDescriptorType t_img[] = {
               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
               VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
            };
            const VkDescriptorType t_comb[] = {
               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            };
            const VkDescriptorType t_full[] = {
               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
               VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
               VK_DESCRIPTOR_TYPE_SAMPLER,
               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            };
            const struct {
               const VkDescriptorType *types;
               uint32_t count;
               uint32_t exp_stride;
               uint32_t exp_tex_stride;
            } size_cases[] = {
               { t_buf, ARRAY_SIZE(t_buf), sizeof(struct pvr_buffer_descriptor), 0U },
               { t_img, ARRAY_SIZE(t_img), sizeof(struct pvr_image_descriptor), 32U },
               { t_comb, ARRAY_SIZE(t_comb), sizeof(struct pvr_combined_image_sampler_descriptor), 64U },
               { t_full, ARRAY_SIZE(t_full), sizeof(struct pvr_combined_image_sampler_descriptor), 128U },
               { NULL, 0U, sizeof(struct pvr_combined_image_sampler_descriptor), 128U },
            };
            for (unsigned c = 0; c < ARRAY_SIZE(size_cases); c++) {
               const VkMutableDescriptorTypeListEXT ml = {
                  .descriptorTypeCount = size_cases[c].count,
                  .pDescriptorTypes = size_cases[c].types,
               };
               const VkMutableDescriptorTypeCreateInfoEXT mci = {
                  .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
                  .mutableDescriptorTypeListCount = 1,
                  .pMutableDescriptorTypeLists = &ml,
               };
               const VkDescriptorSetLayoutBinding mb = {
                  .binding = 0,
                  .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
                  .descriptorCount = 4,
                  .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
               };
               const VkDescriptorSetLayoutCreateInfo mdci = {
                  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                  .pNext = &mci,
                  .bindingCount = 1,
                  .pBindings = &mb,
               };
               VkDescriptorSetLayoutSupport msup = {
                  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
               };
               p_vkGetDescriptorSetLayoutSupport(device, &mdci, &msup);
               assert(msup.supported == VK_TRUE);

               VkDescriptorSetLayout mdsl = VK_NULL_HANDLE;
               assert(p_vkCreateDescriptorSetLayout(device, &mdci, NULL, &mdsl) == VK_SUCCESS);
               const struct pvr_descriptor_set_layout *mlay = (const void *)(uintptr_t)mdsl;
               assert(mlay->in_memory);
               assert(mlay->has_mutable_descriptor);
               assert(mlay->bindings[0].stride == size_cases[c].exp_stride);
               assert(mlay->bindings[0].tex_state_stride == size_cases[c].exp_tex_stride);
               assert(mlay->mutable_slot_count == 4U);
               p_vkDestroyDescriptorSetLayout(device, mdsl, NULL);
            }

            /* Invalid mutable types must be rejected by GetDescriptorSetLayoutSupport. */
            const VkDescriptorType t_bad[] = {
               VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
            };
            const VkMutableDescriptorTypeListEXT bad_ml = {
               .descriptorTypeCount = 1,
               .pDescriptorTypes = t_bad,
            };
            const VkMutableDescriptorTypeCreateInfoEXT bad_mci = {
               .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
               .mutableDescriptorTypeListCount = 1,
               .pMutableDescriptorTypeLists = &bad_ml,
            };
            const VkDescriptorSetLayoutBinding bad_mb = {
               .binding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
               .descriptorCount = 1,
               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            };
            const VkDescriptorSetLayoutCreateInfo bad_mdci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
               .pNext = &bad_mci,
               .bindingCount = 1,
               .pBindings = &bad_mb,
            };
            VkDescriptorSetLayoutSupport bad_sup = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
            };
            p_vkGetDescriptorSetLayoutSupport(device, &bad_mdci, &bad_sup);
            assert(bad_sup.supported == VK_FALSE);

            /* Push descriptor + mutable must be rejected. */
            const VkMutableDescriptorTypeListEXT push_ml = {
               .descriptorTypeCount = ARRAY_SIZE(t_img),
               .pDescriptorTypes = t_img,
            };
            const VkMutableDescriptorTypeCreateInfoEXT push_mci = {
               .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
               .mutableDescriptorTypeListCount = 1,
               .pMutableDescriptorTypeLists = &push_ml,
            };
            const VkDescriptorSetLayoutCreateInfo push_mdci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
               .pNext = &push_mci,
               .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
               .bindingCount = 1,
               .pBindings = &bad_mb,
            };
            p_vkGetDescriptorSetLayoutSupport(device, &push_mdci, &bad_sup);
            assert(bad_sup.supported == VK_FALSE);

            /* 2. Full mutable UAB + PARTIALLY_BOUND + VARIABLE_DESCRIPTOR_COUNT
             *    + UPDATE_UNUSED_WHILE_PENDING set, pool, and slot mutation checks. */
            struct transfer_test_image smp_img = make_test_image(
               p_vkGetDeviceProcAddr, device, VK_FORMAT_R8G8B8A8_UNORM,
               (VkExtent3D){ 4, 4, 1 }, 1, 1,
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
            const VkImageViewCreateInfo smp_iv_ci = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .image = smp_img.image,
               .viewType = VK_IMAGE_VIEW_TYPE_2D,
               .format = VK_FORMAT_R8G8B8A8_UNORM,
               .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            VkImageView smp_iv = VK_NULL_HANDLE;
            assert(p_vkCreateImageView(device, &smp_iv_ci, NULL, &smp_iv) == VK_SUCCESS);

            const VkSamplerCreateInfo msmp_ci = {
               .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
               .magFilter = VK_FILTER_NEAREST,
               .minFilter = VK_FILTER_NEAREST,
            };
            VkSampler msmp = VK_NULL_HANDLE;
            assert(p_vkCreateSampler(device, &msmp_ci, NULL, &msmp) == VK_SUCCESS);

            const VkMutableDescriptorTypeListEXT full_ml[2] = {
               { .descriptorTypeCount = ARRAY_SIZE(t_full), .pDescriptorTypes = t_full },
               { .descriptorTypeCount = ARRAY_SIZE(t_full), .pDescriptorTypes = t_full },
            };
            const VkDescriptorBindingFlags mut_bflags[2] = {
               VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                  VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                  VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
               VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                  VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                  VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
                  VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
            };
            const VkDescriptorSetLayoutBindingFlagsCreateInfo mut_fci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
               .bindingCount = 2,
               .pBindingFlags = mut_bflags,
            };
            const VkMutableDescriptorTypeCreateInfoEXT mut_mci = {
               .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
               .pNext = &mut_fci,
               .mutableDescriptorTypeListCount = 2,
               .pMutableDescriptorTypeLists = full_ml,
            };
            const VkDescriptorSetLayoutBinding mut_binds[2] = {
               { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
                 .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
               { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
                 .descriptorCount = 64, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
            };
            const VkDescriptorSetLayoutCreateInfo mut_dsl_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
               .pNext = &mut_mci,
               .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
               .bindingCount = 2,
               .pBindings = mut_binds,
            };
            VkDescriptorSetLayout mut_dsl = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorSetLayout(device, &mut_dsl_ci, NULL, &mut_dsl) == VK_SUCCESS);

            const VkDescriptorPoolSize mut_ps = {
               .type = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
               .descriptorCount = 32,
            };
            const VkMutableDescriptorTypeCreateInfoEXT mut_pool_mci = {
               .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
               .mutableDescriptorTypeListCount = 1,
               .pMutableDescriptorTypeLists = full_ml,
            };
            const VkDescriptorPoolCreateInfo mut_dp_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
               .pNext = &mut_pool_mci,
               .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
               .maxSets = 2,
               .poolSizeCount = 1,
               .pPoolSizes = &mut_ps,
            };
            VkDescriptorPool mut_dp = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorPool(device, &mut_dp_ci, NULL, &mut_dp) == VK_SUCCESS);

            const uint32_t mut_var_count = 8U;
            const VkDescriptorSetVariableDescriptorCountAllocateInfo mut_vai = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
               .descriptorSetCount = 1,
               .pDescriptorCounts = &mut_var_count,
            };
            const VkDescriptorSetAllocateInfo mut_ai = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
               .pNext = &mut_vai,
               .descriptorPool = mut_dp,
               .descriptorSetCount = 1,
               .pSetLayouts = &mut_dsl,
            };
            VkDescriptorSet mut_set = VK_NULL_HANDLE;
            assert(p_vkAllocateDescriptorSets(device, &mut_ai, &mut_set) == VK_SUCCESS);
            struct pvr_descriptor_set *mset = (void *)(uintptr_t)mut_set;
            const struct pvr_descriptor_set_layout_binding *mb1 = &mset->layout->bindings[1];
            assert(mset->layout->in_memory);
            assert(mset->variable_descriptor_count == mut_var_count);
            assert(mset->mutable_slot_count == 1U + mut_var_count);
            assert(mset->size == (1U + mut_var_count) * mb1->stride);
            assert(mset->tex_state_size == (1U + mut_var_count) * mb1->tex_state_stride);

            const VkPipelineLayoutCreateInfo mut_pl_ci = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
               .setLayoutCount = 1,
               .pSetLayouts = &mut_dsl,
            };
            VkPipelineLayout mut_pl = VK_NULL_HANDLE;
            assert(p_vkCreatePipelineLayout(device, &mut_pl_ci, NULL, &mut_pl) == VK_SUCCESS);

            /* Record bind+dispatch first, then mutate slot 2 across all types (UAB). */
            VkCommandPool mcp = VK_NULL_HANDLE;
            assert(p_vkCreateCommandPool(device, &pcp_ci, NULL, &mcp) == VK_SUCCESS);
            const VkCommandBufferAllocateInfo mcb_ai = {
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
               .commandPool = mcp,
               .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
               .commandBufferCount = 1,
            };
            VkCommandBuffer mcb = VK_NULL_HANDLE;
            assert(p_vkAllocateCommandBuffers(device, &mcb_ai, &mcb) == VK_SUCCESS);
            assert(p_vkBeginCommandBuffer(mcb, &pcb_bi) == VK_SUCCESS);
            p_vkCmdBindPipeline(mcb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
            p_vkCmdBindDescriptorSets(mcb, VK_PIPELINE_BIND_POINT_COMPUTE, mut_pl, 0, 1, &mut_set, 0, NULL);
            p_vkCmdDispatch(mcb, 1, 1, 1);

            uint8_t *slot2_desc = (uint8_t *)mset->mapping + mb1->offset + 2U * mb1->stride;
            uint8_t *slot2_tex = (uint8_t *)mset->tex_state_mapping + mb1->tex_state_offset + 2U * mb1->tex_state_stride;
            uint8_t *slot3_desc = (uint8_t *)mset->mapping + mb1->offset + 3U * mb1->stride;
            uint8_t mzero[128] = { 0 };

            const VkDescriptorBufferInfo mbi = { .buffer = buf, .offset = 0, .range = 256 };
            const VkDescriptorImageInfo mii_samp = { .imageView = smp_iv, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            const VkDescriptorImageInfo mii_stor = { .imageView = si_iv, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
            const VkDescriptorImageInfo mii_smp = { .sampler = msmp };
            const VkDescriptorImageInfo mii_comb = { .sampler = msmp, .imageView = smp_iv, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

            VkWriteDescriptorSet mw = {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = mut_set,
               .dstBinding = 1,
               .dstArrayElement = 2,
               .descriptorCount = 1,
            };

            mw.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            mw.pBufferInfo = &mbi;
            p_vkUpdateDescriptorSets(device, 1, &mw, 0, NULL);
            assert(((const struct pvr_buffer_descriptor *)slot2_desc)->size == 256U);
            assert(mset->mutable_types[mb1->mutable_slot_offset + 2U] == (uint8_t)(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER + 1U));

            mw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            p_vkUpdateDescriptorSets(device, 1, &mw, 0, NULL);
            assert(((const struct pvr_buffer_descriptor *)slot2_desc)->size == 256U);
            assert(mset->mutable_types[mb1->mutable_slot_offset + 2U] == (uint8_t)(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER + 1U));

            mw.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            mw.pBufferInfo = NULL;
            mw.pImageInfo = &mii_samp;
            p_vkUpdateDescriptorSets(device, 1, &mw, 0, NULL);
            assert(memcmp(slot2_tex, mzero, 16U) != 0);
            assert(memcmp(slot2_tex + 32U, mzero, 96U) == 0);

            mw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            mw.pImageInfo = &mii_stor;
            p_vkUpdateDescriptorSets(device, 1, &mw, 0, NULL);
            assert(((const struct pvr_image_descriptor *)slot2_desc)->meta[PCO_IMAGE_META_PCK_INFO] ==
                   pco_setup_pck_info(PIPE_FORMAT_R32_UINT));

            mw.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
            mw.pImageInfo = NULL;
            mw.pTexelBufferView = &stb_bv;
            p_vkUpdateDescriptorSets(device, 1, &mw, 0, NULL);
            assert(((const struct pvr_image_descriptor *)slot2_desc)->meta[PCO_IMAGE_META_BUFFER_ELEMS] == 16500U);

            mw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
            p_vkUpdateDescriptorSets(device, 1, &mw, 0, NULL);
            assert(((const struct pvr_image_descriptor *)slot2_desc)->meta[PCO_IMAGE_META_BUFFER_ELEMS] == 16500U);

            mw.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            mw.pTexelBufferView = NULL;
            mw.pImageInfo = &mii_smp;
            p_vkUpdateDescriptorSets(device, 1, &mw, 0, NULL);
            assert(memcmp(slot2_tex, mzero, 128U) != 0);
            assert(mset->mutable_types[mb1->mutable_slot_offset + 2U] == (uint8_t)(VK_DESCRIPTOR_TYPE_SAMPLER + 1U));

            mw.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            mw.pImageInfo = &mii_comb;
            p_vkUpdateDescriptorSets(device, 1, &mw, 0, NULL);
            assert(memcmp(slot2_desc, mzero, 16U) != 0);
            assert(memcmp(slot2_desc + 32U, mzero, 16U) != 0);
            assert(memcmp(slot2_tex + 32U, mzero, 16U) != 0);
            assert(memcmp(slot2_tex + 64U, mzero, 64U) == 0);

            /* Mutate back to UBO: stale bytes in descriptor and tex_state must be zero. */
            mw.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            mw.pImageInfo = NULL;
            mw.pBufferInfo = &mbi;
            p_vkUpdateDescriptorSets(device, 1, &mw, 0, NULL);
            assert(((const struct pvr_buffer_descriptor *)slot2_desc)->size == 256U);
            assert(memcmp(slot2_desc + 16U, mzero, mb1->stride - 16U) == 0);
            assert(memcmp(slot2_tex, mzero, mb1->tex_state_stride) == 0);
            /* Partially-bound untouched slot 3 must remain zeroed. */
            assert(memcmp(slot3_desc, mzero, mb1->stride) == 0);
            assert(p_vkEndCommandBuffer(mcb) == VK_SUCCESS);

            /* 3. Cross-layout vkCopyDescriptorSets checks:
             *    - typed static STORAGE_IMAGE -> mutable in_memory (pck_info preserved)
             *    - mutable in_memory -> typed static STORAGE_IMAGE (pck_info preserved)
             *    - mutable (stride=80) -> mutable (stride=32) (pck_info preserved)
             *    - HOST_ONLY mutable -> GPU mutable (descriptor + tex_state + pck_info)
             *    - unset mutable slot -> mutable slot (zeroed cleanly) */
            const VkDescriptorSetLayoutBinding mst_bind = {
               .binding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .descriptorCount = 1,
               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            };
            const VkDescriptorSetLayoutCreateInfo mst_dsl_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
               .bindingCount = 1,
               .pBindings = &mst_bind,
            };
            VkDescriptorSetLayout mst_dsl = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorSetLayout(device, &mst_dsl_ci, NULL, &mst_dsl) == VK_SUCCESS);
            const VkDescriptorPoolSize mst_ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 2 };
            const VkDescriptorPoolCreateInfo mst_dp_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
               .maxSets = 2,
               .poolSizeCount = 1,
               .pPoolSizes = &mst_ps,
            };
            VkDescriptorPool mst_dp = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorPool(device, &mst_dp_ci, NULL, &mst_dp) == VK_SUCCESS);
            const VkDescriptorSetLayout mst_layouts[2] = { mst_dsl, mst_dsl };
            const VkDescriptorSetAllocateInfo mst_ai = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
               .descriptorPool = mst_dp,
               .descriptorSetCount = 2,
               .pSetLayouts = mst_layouts,
            };
            VkDescriptorSet mst_sets[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
            assert(p_vkAllocateDescriptorSets(device, &mst_ai, mst_sets) == VK_SUCCESS);
            const VkWriteDescriptorSet mst_w = {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = mst_sets[0],
               .dstBinding = 0,
               .descriptorCount = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               .pImageInfo = &mii_stor,
            };
            p_vkUpdateDescriptorSets(device, 1, &mst_w, 0, NULL);

            /* Typed static STORAGE_IMAGE -> mutable slot 4 */
            const VkCopyDescriptorSet copy_t2m = {
               .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
               .srcSet = mst_sets[0], .srcBinding = 0, .srcArrayElement = 0,
               .dstSet = mut_set, .dstBinding = 1, .dstArrayElement = 4,
               .descriptorCount = 1,
            };
            p_vkUpdateDescriptorSets(device, 0, NULL, 1, &copy_t2m);
            const struct pvr_image_descriptor *slot4_img =
               (const void *)((const uint8_t *)mset->mapping + mb1->offset + 4U * mb1->stride);
            const uint32_t exp_pck = pco_setup_pck_info(PIPE_FORMAT_R32_UINT);
            assert(slot4_img->meta[PCO_IMAGE_META_PCK_INFO] == exp_pck);
            assert(mset->mutable_types[mb1->mutable_slot_offset + 4U] == (uint8_t)(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE + 1U));

            /* Mutable slot 4 -> typed static STORAGE_IMAGE */
            const VkCopyDescriptorSet copy_m2t = {
               .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
               .srcSet = mut_set, .srcBinding = 1, .srcArrayElement = 4,
               .dstSet = mst_sets[1], .dstBinding = 0, .dstArrayElement = 0,
               .descriptorCount = 1,
            };
            p_vkUpdateDescriptorSets(device, 0, NULL, 1, &copy_m2t);
            const struct pvr_descriptor_set *mst_dst = (const void *)(uintptr_t)mst_sets[1];
            assert(mst_dst->storage_pck_info != NULL && mst_dst->storage_pck_info[0] == exp_pck);

            /* Mutable (stride=80) -> smaller mutable (stride=32) */
            const VkMutableDescriptorTypeListEXT img_ml = {
               .descriptorTypeCount = ARRAY_SIZE(t_img), .pDescriptorTypes = t_img,
            };
            const VkMutableDescriptorTypeCreateInfoEXT img_mci = {
               .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
               .mutableDescriptorTypeListCount = 1,
               .pMutableDescriptorTypeLists = &img_ml,
            };
            const VkDescriptorSetLayoutBinding img_mb = {
               .binding = 0,
               .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
               .descriptorCount = 2,
               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            };
            const VkDescriptorSetLayoutCreateInfo img_dsl_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
               .pNext = &img_mci,
               .bindingCount = 1,
               .pBindings = &img_mb,
            };
            VkDescriptorSetLayout img_dsl = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorSetLayout(device, &img_dsl_ci, NULL, &img_dsl) == VK_SUCCESS);
            const VkDescriptorPoolSize img_ps = { .type = VK_DESCRIPTOR_TYPE_MUTABLE_EXT, .descriptorCount = 2 };
            const VkDescriptorPoolCreateInfo img_dp_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
               .maxSets = 1,
               .poolSizeCount = 1,
               .pPoolSizes = &img_ps,
            };
            VkDescriptorPool img_dp = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorPool(device, &img_dp_ci, NULL, &img_dp) == VK_SUCCESS);
            const VkDescriptorSetAllocateInfo img_ai = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
               .descriptorPool = img_dp,
               .descriptorSetCount = 1,
               .pSetLayouts = &img_dsl,
            };
            VkDescriptorSet img_set = VK_NULL_HANDLE;
            assert(p_vkAllocateDescriptorSets(device, &img_ai, &img_set) == VK_SUCCESS);
            const VkCopyDescriptorSet copy_m2m = {
               .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
               .srcSet = mut_set, .srcBinding = 1, .srcArrayElement = 4,
               .dstSet = img_set, .dstBinding = 0, .dstArrayElement = 0,
               .descriptorCount = 1,
            };
            p_vkUpdateDescriptorSets(device, 0, NULL, 1, &copy_m2m);
            const struct pvr_descriptor_set *iset = (const void *)(uintptr_t)img_set;
            const struct pvr_image_descriptor *is0 = iset->mapping;
            assert(iset->layout->bindings[0].stride == 32U);
            assert(is0->meta[PCO_IMAGE_META_PCK_INFO] == exp_pck);

            /* Unset mutable slot 3 -> mutable slot 4 clears slot 4 cleanly. */
            const VkCopyDescriptorSet copy_unset = {
               .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
               .srcSet = mut_set, .srcBinding = 1, .srcArrayElement = 3,
               .dstSet = mut_set, .dstBinding = 1, .dstArrayElement = 4,
               .descriptorCount = 1,
            };
            p_vkUpdateDescriptorSets(device, 0, NULL, 1, &copy_unset);
            assert(memcmp(slot4_img, mzero, mb1->stride) == 0);
            assert(mset->mutable_types[mb1->mutable_slot_offset + 4U] == 0U);

            /* HOST_ONLY pool + layout -> GPU mutable set copy. */
            const VkDescriptorSetLayoutCreateInfo ho_dsl_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
               .pNext = &mut_mci,
               .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_HOST_ONLY_POOL_BIT_EXT,
               .bindingCount = 2,
               .pBindings = mut_binds,
            };
            VkDescriptorSetLayoutSupport ho_sup = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
            };
            p_vkGetDescriptorSetLayoutSupport(device, &ho_dsl_ci, &ho_sup);
            assert(ho_sup.supported == VK_TRUE);
            VkDescriptorSetLayout ho_dsl = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorSetLayout(device, &ho_dsl_ci, NULL, &ho_dsl) == VK_SUCCESS);
            const VkDescriptorPoolCreateInfo ho_dp_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
               .pNext = &mut_pool_mci,
               .flags = VK_DESCRIPTOR_POOL_CREATE_HOST_ONLY_BIT_EXT,
               .maxSets = 1,
               .poolSizeCount = 1,
               .pPoolSizes = &mut_ps,
            };
            VkDescriptorPool ho_dp = VK_NULL_HANDLE;
            assert(p_vkCreateDescriptorPool(device, &ho_dp_ci, NULL, &ho_dp) == VK_SUCCESS);
            const struct pvr_descriptor_pool *ho_pool = (const void *)(uintptr_t)ho_dp;
            assert(ho_pool->pvr_bo == NULL);
            const VkDescriptorSetAllocateInfo ho_ai = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
               .pNext = &mut_vai,
               .descriptorPool = ho_dp,
               .descriptorSetCount = 1,
               .pSetLayouts = &ho_dsl,
            };
            VkDescriptorSet ho_set = VK_NULL_HANDLE;
            assert(p_vkAllocateDescriptorSets(device, &ho_ai, &ho_set) == VK_SUCCESS);
            const struct pvr_descriptor_set *hset = (const void *)(uintptr_t)ho_set;
            assert(hset->tex_state_bo == NULL && hset->tex_state_mapping != NULL);

            const VkWriteDescriptorSet ho_ws[2] = {
               {
                  .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                  .dstSet = ho_set, .dstBinding = 1, .dstArrayElement = 0,
                  .descriptorCount = 1,
                  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                  .pImageInfo = &mii_stor,
               },
               {
                  .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                  .dstSet = ho_set, .dstBinding = 1, .dstArrayElement = 1,
                  .descriptorCount = 1,
                  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
                  .pImageInfo = &mii_smp,
               },
            };
            p_vkUpdateDescriptorSets(device, 2, ho_ws, 0, NULL);
            const VkCopyDescriptorSet copy_ho2gpu = {
               .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
               .srcSet = ho_set, .srcBinding = 1, .srcArrayElement = 0,
               .dstSet = mut_set, .dstBinding = 1, .dstArrayElement = 5,
               .descriptorCount = 2,
            };
            p_vkUpdateDescriptorSets(device, 0, NULL, 1, &copy_ho2gpu);
            const struct pvr_image_descriptor *slot5_img =
               (const void *)((const uint8_t *)mset->mapping + mb1->offset + 5U * mb1->stride);
            const uint8_t *slot6_tex =
               (const uint8_t *)mset->tex_state_mapping + mb1->tex_state_offset + 6U * mb1->tex_state_stride;
            assert(slot5_img->meta[PCO_IMAGE_META_PCK_INFO] == exp_pck);
            assert(memcmp(slot6_tex, mzero, 128U) != 0);
            assert(mset->mutable_types[mb1->mutable_slot_offset + 5U] == (uint8_t)(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE + 1U));
            assert(mset->mutable_types[mb1->mutable_slot_offset + 6U] == (uint8_t)(VK_DESCRIPTOR_TYPE_SAMPLER + 1U));

            p_vkDestroyDescriptorPool(device, ho_dp, NULL);
            p_vkDestroyDescriptorSetLayout(device, ho_dsl, NULL);
            p_vkDestroyDescriptorPool(device, img_dp, NULL);
            p_vkDestroyDescriptorSetLayout(device, img_dsl, NULL);
            p_vkDestroyDescriptorPool(device, mst_dp, NULL);
            p_vkDestroyDescriptorSetLayout(device, mst_dsl, NULL);
            p_vkDestroyCommandPool(device, mcp, NULL);
            p_vkDestroyPipelineLayout(device, mut_pl, NULL);
            p_vkDestroyDescriptorPool(device, mut_dp, NULL);
            p_vkDestroyDescriptorSetLayout(device, mut_dsl, NULL);
            p_vkDestroySampler(device, msmp, NULL);
            p_vkDestroyImageView(device, smp_iv, NULL);
            p_vkUnmapMemory(device, smp_img.memory);
            p_vkDestroyImage(device, smp_img.image, NULL);
         }

         p_vkDestroyBufferView(device, stb_bv, NULL);
         p_vkDestroyImageView(device, si_iv, NULL);
         p_vkUnmapMemory(device, si_img.memory);
         p_vkDestroyImage(device, si_img.image, NULL);
      }
   }

   if (test_wgid) {
      /* Select GlobalInvocationID.z by replacing the access-chain index. */
      uint32_t comp_z_spv[sizeof(comp_spv) / sizeof(*comp_spv)];
      memcpy(comp_z_spv, comp_spv, sizeof(comp_z_spv));
      bool found = false;
      for (unsigned i = 0; i + 3 < sizeof(comp_z_spv) / sizeof(*comp_z_spv); i++) {
         if (comp_z_spv[i] == 0x0004002bu && comp_z_spv[i + 2] == 0xcu) {
            assert(comp_z_spv[i + 3] == 0);
            comp_z_spv[i + 3] = 2;
            found = true;
            break;
         }
      }
      assert(found);
      VkShaderModuleCreateInfo sm_ci = comp_sm_ci;
      sm_ci.pCode = comp_z_spv;
      VkShaderModule module;
      res = p_vkCreateShaderModule(device, &sm_ci, NULL, &module);
      assert(res == VK_SUCCESS);
      VkComputePipelineCreateInfo create = cp_ci;
      create.stage.module = module;
      VkPipeline pipeline;
      res = p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &create, NULL, &pipeline);
      assert(res == VK_SUCCESS && pipeline != VK_NULL_HANDLE);
      p_vkDestroyPipeline(device, pipeline, NULL);
      p_vkDestroyShaderModule(device, module, NULL);
   }

   VkShaderModuleCreateInfo empty_sm_ci = comp_sm_ci;
   empty_sm_ci.codeSize = sizeof(empty_comp_spv);
   empty_sm_ci.pCode = empty_comp_spv;
   VkShaderModule empty_sm = VK_NULL_HANDLE;
   res = p_vkCreateShaderModule(device, &empty_sm_ci, NULL, &empty_sm);
   assert(res == VK_SUCCESS && empty_sm != VK_NULL_HANDLE);

   VkComputePipelineCreateInfo empty_cp_ci = cp_ci;
   empty_cp_ci.stage.module = empty_sm;
   VkPipeline empty_pipe = VK_NULL_HANDLE;
   res = p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &empty_cp_ci, NULL, &empty_pipe);
   assert(res == VK_SUCCESS && empty_pipe != VK_NULL_HANDLE);
   p_vkDestroyShaderModule(device, empty_sm, NULL);

   /* RenderPass (verify 32x32 Volcanic tile granularity) + Framebuffer + Graphics pipeline. */
   const VkAttachmentDescription att = {
      .format = atlas_format,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkAttachmentReference att_ref = {
      .attachment = 0,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att_ref,
   };
   const VkSubpassDependency counter_dependency = {
      .srcSubpass = 0, .dstSubpass = 0,
      .srcStageMask = VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
      .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
      .dstStageMask = VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
   };
   const VkRenderPassCreateInfo rp_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &att,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = 1, .pDependencies = &counter_dependency,
   };
   VkRenderPass rpass = VK_NULL_HANDLE;
   res = p_vkCreateRenderPass(device, &rp_ci, NULL, &rpass);
   assert(res == VK_SUCCESS);

   VkExtent2D gran = { 0, 0 };
   p_vkGetRenderAreaGranularity(device, rpass, &gran);
   assert(gran.width == 32U && gran.height == 32U);

   const VkFramebufferCreateInfo fb_ci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rpass,
      .attachmentCount = 1,
      .pAttachments = &img_view,
      .width = 256,
      .height = 256,
      .layers = 1,
   };
   VkFramebuffer fb = VK_NULL_HANDLE;
   res = p_vkCreateFramebuffer(device, &fb_ci, NULL, &fb);
   assert(res == VK_SUCCESS);

   VkShaderModule vert_mod = VK_NULL_HANDLE;
   VkShaderModule frag_mod = VK_NULL_HANDLE;
   const VkShaderModuleCreateInfo vert_sm_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(vert_spv),
      .pCode = vert_spv,
   };
   const VkShaderModuleCreateInfo frag_sm_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(frag_spv),
      .pCode = frag_spv,
   };
   res = p_vkCreateShaderModule(device, &vert_sm_ci, NULL, &vert_mod);
   assert(res == VK_SUCCESS);
   res = p_vkCreateShaderModule(device, &frag_sm_ci, NULL, &frag_mod);
   assert(res == VK_SUCCESS);

   const VkPipelineShaderStageCreateInfo gfx_stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vert_mod,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = frag_mod,
         .pName = "main",
      },
   };
   VkVertexInputBindingDivisorDescription divisor = { .binding = 3, .divisor = 3 };
   VkPipelineVertexInputDivisorStateCreateInfo divisors = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO,
      .vertexBindingDivisorCount = 1, .pVertexBindingDivisors = &divisor,
   };
   VkVertexInputBindingDescription binding = { 3, 4, VK_VERTEX_INPUT_RATE_INSTANCE };
   const VkPipelineVertexInputStateCreateInfo vi_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .pNext = &divisors, .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
      .primitiveRestartEnable = VK_TRUE,
   };
   const VkViewport vp = { 0.0f, 0.0f, 256.0f, 256.0f, 0.0f, 1.0f };
   const VkRect2D scissor = { { 0, 0 }, { 256, 256 } };
   const VkPipelineViewportStateCreateInfo vp_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &vp,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   const VkSampleMask sample_mask = 0;
   const VkPipelineMultisampleStateCreateInfo ms_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .pSampleMask = &sample_mask,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState cb_att = {
      .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
   };
   const VkPipelineColorBlendStateCreateInfo cb_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &cb_att,
   };
   const VkGraphicsPipelineCreateInfo gp_ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2,
      .pStages = gfx_stages,
      .pVertexInputState = &vi_ci,
      .pInputAssemblyState = &ia_ci,
      .pViewportState = &vp_ci,
      .pRasterizationState = &rs_ci,
      .pMultisampleState = &ms_ci,
      .pColorBlendState = &cb_ci,
      .layout = playout,
      .renderPass = rpass,
      .subpass = 0,
   };
   VkPipeline gfx_pipe = VK_NULL_HANDLE;
   res = p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp_ci, NULL, &gfx_pipe);
   assert(res == VK_SUCCESS && gfx_pipe != VK_NULL_HANDLE);

   if (mode == LEGACY) {
      VkDescriptorSetLayoutBinding volume = {
         .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 2, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      };
      VkDescriptorSetLayoutCreateInfo volume_ci = dsl_ci;
      volume_ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
      volume_ci.pBindings = &volume;
      VkDescriptorSetLayout volume_set;
      assert(p_vkCreateDescriptorSetLayout(device, &volume_ci, NULL, &volume_set) == VK_SUCCESS);
      VkPushConstantRange pc_range = {
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
         .offset = 0,
         .size = 4,
      };
      VkPipelineLayoutCreateInfo layout_ci = pl_ci;
      layout_ci.pSetLayouts = &volume_set;
      layout_ci.pushConstantRangeCount = 1;
      layout_ci.pPushConstantRanges = &pc_range;
      VkPipelineLayout volume_layout;
      assert(p_vkCreatePipelineLayout(device, &layout_ci, NULL, &volume_layout) == VK_SUCCESS);
      VkShaderModuleCreateInfo module_ci = frag_sm_ci;
      module_ci.codeSize = sizeof(indexed_push_frag_spv);
      module_ci.pCode = indexed_push_frag_spv;
      VkPipelineShaderStageCreateInfo stages[] = { gfx_stages[0], gfx_stages[1] };
      assert(p_vkCreateShaderModule(device, &module_ci, NULL, &stages[1].module) == VK_SUCCESS);
      VkGraphicsPipelineCreateInfo batch[] = { gp_ci, gp_ci };
      batch[0].pStages = stages;
      batch[0].layout = volume_layout;
      VkPipeline results[2];
      if (cache_out_fd >= 0) {
         /* With disk caching disabled the indexed pipeline is cold. Keep
          * checking that a failed first entry doesn't suppress the second.
          */
         batch[0].flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
         results[0] = gfx_pipe;
         res = p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 2, batch, NULL, results);
         assert(res == VK_PIPELINE_COMPILE_REQUIRED);
         assert(results[0] == VK_NULL_HANDLE && results[1] != VK_NULL_HANDLE);
         p_vkDestroyPipeline(device, results[1], NULL);
         batch[0].flags = 0;
      }
      res = p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 2, batch, NULL, results);
      assert(res == VK_SUCCESS && results[0] && results[1]);
      assert(pvr_volcanic_pipeline_from_handle(results[0])->graphics.fs_desc_set_in_memory[0]);
      p_vkDestroyPipeline(device, results[0], NULL);
      p_vkDestroyPipeline(device, results[1], NULL);
      p_vkDestroyShaderModule(device, stages[1].module, NULL);
      p_vkDestroyPipelineLayout(device, volume_layout, NULL);
      p_vkDestroyDescriptorSetLayout(device, volume_set, NULL);

      /* Verify divergent NonUniformEXT input attachment array compilation
       * across color, depth (no InputAttachmentIndex), and stencil (no
       * InputAttachmentIndex) in both single-subpass and multi-subpass passes.
       */
      {
         const VkDescriptorSetLayoutBinding ia_bind = {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
            .descriptorCount = 4,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
         };
         const VkDescriptorSetLayoutCreateInfo ia_dsl_ci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1,
            .pBindings = &ia_bind,
         };
         VkDescriptorSetLayout ia_dsl = VK_NULL_HANDLE;
         assert(p_vkCreateDescriptorSetLayout(device, &ia_dsl_ci, NULL, &ia_dsl) == VK_SUCCESS);
         const VkPipelineLayoutCreateInfo ia_pl_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &ia_dsl,
         };
         VkPipelineLayout ia_layout = VK_NULL_HANDLE;
         assert(p_vkCreatePipelineLayout(device, &ia_pl_ci, NULL, &ia_layout) == VK_SUCCESS);

         VkAttachmentDescription ia_atts[5];
         VkAttachmentReference ia_refs[4];
         VkAttachmentReference col_refs[4];
         for (uint32_t i = 0; i < 5; i++) {
            ia_atts[i] = (VkAttachmentDescription){
               .format = VK_FORMAT_R8G8B8A8_UNORM,
               .samples = VK_SAMPLE_COUNT_1_BIT,
               .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
               .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
               .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
               .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
               .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
         }
         for (uint32_t i = 0; i < 4; i++) {
            ia_refs[i] = (VkAttachmentReference){
               .attachment = i,
               .layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            col_refs[i] = (VkAttachmentReference){
               .attachment = i,
               .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            };
         }
         const VkAttachmentReference out_ref = {
            .attachment = 4,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         };
         const VkSubpassDescription ia_single_sp = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .inputAttachmentCount = 4,
            .pInputAttachments = ia_refs,
            .colorAttachmentCount = 1,
            .pColorAttachments = &out_ref,
         };
         const VkRenderPassCreateInfo ia_single_rp_ci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 5,
            .pAttachments = ia_atts,
            .subpassCount = 1,
            .pSubpasses = &ia_single_sp,
         };
         const VkSubpassDescription ia_multi_sp[2] = {
            {
               .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
               .colorAttachmentCount = 4,
               .pColorAttachments = col_refs,
            },
            {
               .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
               .inputAttachmentCount = 4,
               .pInputAttachments = ia_refs,
               .colorAttachmentCount = 1,
               .pColorAttachments = &out_ref,
            },
         };
         const VkSubpassDependency ia_dep = {
            .srcSubpass = 0,
            .dstSubpass = 1,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
            .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
         };
         const VkRenderPassCreateInfo ia_multi_rp_ci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 5,
            .pAttachments = ia_atts,
            .subpassCount = 2,
            .pSubpasses = ia_multi_sp,
            .dependencyCount = 1,
            .pDependencies = &ia_dep,
         };
         VkRenderPass ia_rps[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
         const uint32_t ia_subpasses[2] = { 0, 1 };
         assert(p_vkCreateRenderPass(device, &ia_single_rp_ci, NULL, &ia_rps[0]) == VK_SUCCESS);
         assert(p_vkCreateRenderPass(device, &ia_multi_rp_ci, NULL, &ia_rps[1]) == VK_SUCCESS);

         const struct {
            const uint32_t *code;
            size_t size;
         } ia_cases[] = {
            { ia_nu_color_spv, sizeof(ia_nu_color_spv) },
            { ia_nu_depth_no_idx_spv, sizeof(ia_nu_depth_no_idx_spv) },
            { ia_nu_stencil_no_idx_spv, sizeof(ia_nu_stencil_no_idx_spv) },
         };
         for (unsigned c = 0; c < ARRAY_SIZE(ia_cases); c++) {
            VkShaderModuleCreateInfo sm_ci = frag_sm_ci;
            sm_ci.codeSize = ia_cases[c].size;
            sm_ci.pCode = ia_cases[c].code;
            VkPipelineShaderStageCreateInfo stages[2] = { gfx_stages[0], gfx_stages[1] };
            assert(p_vkCreateShaderModule(device, &sm_ci, NULL, &stages[1].module) == VK_SUCCESS);
            for (unsigned r = 0; r < ARRAY_SIZE(ia_rps); r++) {
               VkGraphicsPipelineCreateInfo ia_gp_ci = gp_ci;
               ia_gp_ci.pStages = stages;
               ia_gp_ci.layout = ia_layout;
               ia_gp_ci.renderPass = ia_rps[r];
               ia_gp_ci.subpass = ia_subpasses[r];
               VkPipeline ia_pipe = VK_NULL_HANDLE;
               assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1,
                                                   &ia_gp_ci, NULL, &ia_pipe) == VK_SUCCESS);
               struct pvr_volcanic_pipeline *vp = pvr_volcanic_pipeline_from_handle(ia_pipe);
               assert(vp->graphics.fs_desc_set_in_memory[0]);
               assert(vp->graphics.fs_ia_sampler.count > 0U);
               p_vkDestroyPipeline(device, ia_pipe, NULL);
            }
            p_vkDestroyShaderModule(device, stages[1].module, NULL);
         }
         p_vkDestroyRenderPass(device, ia_rps[0], NULL);
         p_vkDestroyRenderPass(device, ia_rps[1], NULL);
         p_vkDestroyPipelineLayout(device, ia_layout, NULL);
         p_vkDestroyDescriptorSetLayout(device, ia_dsl, NULL);
      }

      /* Volcanic VkPipelineCache round-trip: cold compile -> serialize ->
       * deserialize into fresh cache -> warm hit with
       * FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT (exact + cull-variant + compute). */
      VkPipelineCacheCreateInfo cache_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      };
      VkPipelineCache cold_cache = VK_NULL_HANDLE;
      assert(p_vkCreatePipelineCache(device, &cache_ci, NULL, &cold_cache) == VK_SUCCESS);

      VkPipeline cached_gfx = VK_NULL_HANDLE;
      VkPipeline cached_cs = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, cold_cache, 1, &gp_ci, NULL, &cached_gfx) == VK_SUCCESS);
      assert(p_vkCreateComputePipelines(device, cold_cache, 1, &cp_ci, NULL, &cached_cs) == VK_SUCCESS);
      p_vkDestroyPipeline(device, cached_gfx, NULL);
      p_vkDestroyPipeline(device, cached_cs, NULL);

      size_t blob_sz = 0;
      assert(p_vkGetPipelineCacheData(device, cold_cache, &blob_sz, NULL) == VK_SUCCESS);
      assert(blob_sz > 256);
      void *blob = malloc(blob_sz);
      assert(blob != NULL);
      assert(p_vkGetPipelineCacheData(device, cold_cache, &blob_sz, blob) == VK_SUCCESS);
      p_vkDestroyPipelineCache(device, cold_cache, NULL);

      if (cache_out_fd >= 0) {
         assert(write(cache_out_fd, &blob_sz, sizeof(blob_sz)) == (ssize_t)sizeof(blob_sz));
         size_t off = 0;
         while (off < blob_sz) {
            ssize_t nw = write(cache_out_fd, (const uint8_t *)blob + off, blob_sz - off);
            assert(nw > 0);
            off += (size_t)nw;
         }
      }

      if (foreign_blob && foreign_size > 0) {
         VkPipelineCacheCreateInfo foreign_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .initialDataSize = foreign_size,
            .pInitialData = foreign_blob,
         };
         VkPipelineCache foreign_cache = VK_NULL_HANDLE;
         assert(p_vkCreatePipelineCache(device, &foreign_ci, NULL, &foreign_cache) == VK_SUCCESS);

         VkGraphicsPipelineCreateInfo miss_gp = gp_ci;
         miss_gp.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
         VkPipeline miss_gfx = VK_NULL_HANDLE;
         assert(p_vkCreateGraphicsPipelines(device, foreign_cache, 1, &miss_gp,
                                            NULL, &miss_gfx) ==
                VK_PIPELINE_COMPILE_REQUIRED);
         assert(miss_gfx == VK_NULL_HANDLE);

         VkComputePipelineCreateInfo miss_cp = cp_ci;
         miss_cp.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
         VkPipeline miss_cs = VK_NULL_HANDLE;
         assert(p_vkCreateComputePipelines(device, foreign_cache, 1, &miss_cp,
                                           NULL, &miss_cs) ==
                VK_PIPELINE_COMPILE_REQUIRED);
         assert(miss_cs == VK_NULL_HANDLE);

         assert(p_vkCreateGraphicsPipelines(device, foreign_cache, 1, &gp_ci,
                                            NULL, &miss_gfx) == VK_SUCCESS);
         assert(p_vkCreateComputePipelines(device, foreign_cache, 1, &cp_ci,
                                           NULL, &miss_cs) == VK_SUCCESS);
         p_vkDestroyPipeline(device, miss_gfx, NULL);
         p_vkDestroyPipeline(device, miss_cs, NULL);
         p_vkDestroyPipelineCache(device, foreign_cache, NULL);
      }

      VkPipelineCacheCreateInfo warm_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
         .initialDataSize = blob_sz,
         .pInitialData = blob,
      };
      VkPipelineCache warm_cache = VK_NULL_HANDLE;
      assert(p_vkCreatePipelineCache(device, &warm_ci, NULL, &warm_cache) == VK_SUCCESS);

      /* Verify compact GFX+CS entry sizes and reject corrupted/truncated blobs. */
      {
         struct test_cache_entry pvg_entries[4] = { { 0 } };
         const size_t n_pvg =
            test_cache_find_all_magic(blob, blob_sz, 0x50564731U, pvg_entries, 4U);
         assert(n_pvg >= 1U);
         const struct test_cache_entry pvg_e = pvg_entries[0];
         const size_t pvg_off = pvg_e.data_off;
         struct test_cache_entry pvc_e = { 0 };
         assert(test_cache_find_magic(blob, blob_sz, 0x50564331U, &pvc_e));
         const size_t pvc_off = pvc_e.data_off;
         uint32_t vs_sz = 0U, fs_sz = 0U, aux_sz = 0U, cs_bin_sz = 0U;
         memcpy(&vs_sz, (const uint8_t *)blob + pvg_off + 20U, 4U);
         memcpy(&fs_sz, (const uint8_t *)blob + pvg_off + 24U, 4U);
         memcpy(&aux_sz, (const uint8_t *)blob + pvg_off + 28U, 4U);
         memcpy(&cs_bin_sz, (const uint8_t *)blob + pvc_off + 8U, 4U);
         assert(aux_sz == 0U);
         const size_t gfx_hdr_sz = pvg_e.data_size - vs_sz - fs_sz;
         const size_t cs_hdr_sz = pvc_e.data_size - cs_bin_sz;
         printf("CACHE_SIZE gfx_plus_cs: total=%zu B gfx_hdr=%zu B (vs=%u fs=%u aliases=%zu) cs_hdr=%zu B (bin=%u)\n",
                blob_sz, gfx_hdr_sz, vs_sz, fs_sz, n_pvg, cs_hdr_sz, cs_bin_sz);
         assert(gfx_hdr_sz < 260U); /* old fixed header was 1144 B */
         assert(cs_hdr_sz < 260U);  /* old fixed header was 1588 B */

         uint8_t *mut = malloc(blob_sz);
         assert(mut != NULL);

         /* Truncated GFX variable header */
         memcpy(mut, blob, blob_sz);
         test_cache_poison_other_pvg(mut, pvg_entries, n_pvg, 0U);
         const uint32_t bad_gfx_len = 48U;
         memcpy(mut + pvg_e.data_size_off, &bad_gfx_len, 4U);
         test_cache_expect_gfx_miss(device, p_vkCreatePipelineCache,
                                    p_vkDestroyPipelineCache,
                                    p_vkCreateGraphicsPipelines,
                                    &gp_ci, mut, pvg_off + bad_gfx_len);

         /* Unexpected non-zero aux_size on non-aux GFX pipeline */
         memcpy(mut, blob, blob_sz);
         test_cache_poison_other_pvg(mut, pvg_entries, n_pvg, 0U);
         uint32_t bad_aux = 1U;
         memcpy(mut + pvg_off + 28U, &bad_aux, 4U);
         test_cache_expect_gfx_miss(device, p_vkCreatePipelineCache,
                                    p_vkDestroyPipelineCache,
                                    p_vkCreateGraphicsPipelines,
                                    &gp_ci, mut, blob_sz);

         /* CS oversized ubo_sh_span_count > PCO_VOLCANIC_MAX_UBO_SH_SPANS */
         memcpy(mut, blob, blob_sz);
         uint32_t bad_spans = PCO_VOLCANIC_MAX_UBO_SH_SPANS + 1U;
         memcpy(mut + pvc_off + 80U, &bad_spans, 4U);
         test_cache_expect_cs_miss(device, p_vkCreatePipelineCache,
                                   p_vkDestroyPipelineCache,
                                   p_vkCreateComputePipelines,
                                   &cp_ci, mut, blob_sz);

         /* CS oversized const_pool_count > PCO_VOLCANIC_MAX_CONST_POOL */
         memcpy(mut, blob, blob_sz);
         uint32_t bad_cp = PCO_VOLCANIC_MAX_CONST_POOL + 1U;
         memcpy(mut + pvc_off + 84U, &bad_cp, 4U);
         test_cache_expect_cs_miss(device, p_vkCreatePipelineCache,
                                   p_vkDestroyPipelineCache,
                                   p_vkCreateComputePipelines,
                                   &cp_ci, mut, blob_sz);

         /* CS binary_size overflow */
         memcpy(mut, blob, blob_sz);
         uint32_t bad_bin = 0xffffffffU;
         memcpy(mut + pvc_off + 8U, &bad_bin, 4U);
         test_cache_expect_cs_miss(device, p_vkCreatePipelineCache,
                                   p_vkDestroyPipelineCache,
                                   p_vkCreateComputePipelines,
                                   &cp_ci, mut, blob_sz);

         /* CS invalid desc_set_used_mask */
         memcpy(mut, blob, blob_sz);
         uint32_t bad_desc = 0x10U;
         memcpy(mut + pvc_off + 60U, &bad_desc, 4U);
         test_cache_expect_cs_miss(device, p_vkCreatePipelineCache,
                                   p_vkDestroyPipelineCache,
                                   p_vkCreateComputePipelines,
                                   &cp_ci, mut, blob_sz);

         /* CS truncated variable payload */
         memcpy(mut, blob, blob_sz);
         const uint32_t bad_cs_len = cs_hdr_sz > 8U ? (uint32_t)(cs_hdr_sz - 4U) : 40U;
         memcpy(mut + pvc_e.data_size_off, &bad_cs_len, 4U);
         test_cache_expect_cs_miss(device, p_vkCreatePipelineCache,
                                   p_vkDestroyPipelineCache,
                                   p_vkCreateComputePipelines,
                                   &cp_ci, mut, pvc_off + bad_cs_len);

         free(mut);
      }
      free(blob);

      VkGraphicsPipelineCreateInfo warm_gp = gp_ci;
      warm_gp.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
      assert(p_vkCreateGraphicsPipelines(device, warm_cache, 1, &warm_gp, NULL, &cached_gfx) == VK_SUCCESS);
      p_vkDestroyPipeline(device, cached_gfx, NULL);

      /* Rasterizer-only state permutation (cullMode) must also hit warm cache. */
      VkPipelineRasterizationStateCreateInfo rs_alt = rs_ci;
      rs_alt.cullMode = VK_CULL_MODE_FRONT_BIT;
      warm_gp.pRasterizationState = &rs_alt;
      assert(p_vkCreateGraphicsPipelines(device, warm_cache, 1, &warm_gp, NULL, &cached_gfx) == VK_SUCCESS);
      p_vkDestroyPipeline(device, cached_gfx, NULL);

      VkComputePipelineCreateInfo warm_cp = cp_ci;
      warm_cp.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
      assert(p_vkCreateComputePipelines(device, warm_cache, 1, &warm_cp, NULL, &cached_cs) == VK_SUCCESS);
      p_vkDestroyPipeline(device, cached_cs, NULL);

      p_vkDestroyPipelineCache(device, warm_cache, NULL);
   }

   unsigned alloc_calls = 0;
   VkAllocationCallbacks fail_copy = {
      .pUserData = &alloc_calls, .pfnAllocation = fail_binary_alloc,
      .pfnReallocation = test_realloc, .pfnFree = test_free,
   };
   VkGraphicsPipelineCreateInfo graphics_batch[] = { gp_ci, gp_ci };
   VkPipeline outputs[2] = { gfx_pipe, VK_NULL_HANDLE };
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 2, graphics_batch, &fail_copy,
                                      outputs) == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(outputs[0] == VK_NULL_HANDLE && outputs[1] != VK_NULL_HANDLE);
   p_vkDestroyPipeline(device, outputs[1], &fail_copy);
   alloc_calls = 0;
   VkComputePipelineCreateInfo compute_batch[] = { cp_ci, cp_ci };
   outputs[0] = comp_pipe;
   assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 2, compute_batch, &fail_copy,
                                     outputs) == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(outputs[0] == VK_NULL_HANDLE && outputs[1] != VK_NULL_HANDLE);
   p_vkDestroyPipeline(device, outputs[1], &fail_copy);

   /* Command recording (Volcanic CDM compute dispatch + graphics render pass) + queue submit. */
   const VkCommandPoolCreateInfo cpool_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = 0,
   };
   VkCommandPool cpool = VK_NULL_HANDLE;
   res = p_vkCreateCommandPool(device, &cpool_ci, NULL, &cpool);
   assert(res == VK_SUCCESS);

   const VkCommandBufferAllocateInfo cb_alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cpool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   const VkClearValue clear_val = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } };
   const VkRenderPassBeginInfo rp_begin = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rpass,
      .framebuffer = fb,
      .renderArea = { { 0, 0 }, { 256, 256 } },
      .clearValueCount = 1,
      .pClearValues = &clear_val,
   };

   if (test_load_tile_clip) {
      check_load_tile_clip_cases(p_vkGetDeviceProcAddr, device, &cb_alloc,
                                 &gp_ci, 0U);
      p_vkDestroyCommandPool(device, cpool, NULL);
      p_vkDestroyPipeline(device, gfx_pipe, NULL);
      p_vkDestroyShaderModule(device, frag_mod, NULL);
      p_vkDestroyShaderModule(device, vert_mod, NULL);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, rpass, NULL);
      p_vkDestroyPipeline(device, empty_pipe, NULL);
      p_vkDestroyPipeline(device, comp_pipe, NULL);
      p_vkDestroyShaderModule(device, comp_mod, NULL);
      p_vkDestroyPipelineLayout(device, playout, NULL);
      p_vkDestroyDescriptorPool(device, dpool, NULL);
      p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
      p_vkDestroySampler(device, sampler, NULL);
      p_vkDestroyImageView(device, img_view, NULL);
      p_vkDestroyImage(device, linear_img, NULL);
      p_vkFreeMemory(device, img_mem, NULL);
      p_vkDestroyBuffer(device, buf, NULL);
      p_vkFreeMemory(device, buf_mem, NULL);
      p_vkDestroyDevice(device, NULL);
      p_vkDestroyInstance(instance, NULL);
      dlclose(vk_lib);
      return 0;
   }

   if (test_hotpath_cleanups) {
      LOAD_DEV(vkCmdPushConstants);
      LOAD_DEV(vkResetCommandPool);
      const VkDescriptorSetLayoutBinding binding = {
         0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL
      };
      const VkDescriptorSetLayoutCreateInfo set_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = &binding,
      };
      VkDescriptorSetLayout set_layout;
      assert(p_vkCreateDescriptorSetLayout(device, &set_ci, NULL, &set_layout) == VK_SUCCESS);
      const VkDescriptorPoolSize size = { binding.descriptorType, 1 };
      const VkDescriptorPoolCreateInfo pool_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 1,
         .pPoolSizes = &size,
      };
      VkDescriptorPool pool;
      assert(p_vkCreateDescriptorPool(device, &pool_ci, NULL, &pool) == VK_SUCCESS);
      const VkDescriptorSetAllocateInfo alloc = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layout,
      };
      VkDescriptorSet set;
      assert(p_vkAllocateDescriptorSets(device, &alloc, &set) == VK_SUCCESS);
      const VkDescriptorBufferInfo ubo = { buf, 0, 16 };
      const VkWriteDescriptorSet write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .descriptorCount = 1,
         .descriptorType = binding.descriptorType,
         .pBufferInfo = &ubo,
      };
      p_vkUpdateDescriptorSets(device, 1, &write, 0, NULL);
      const VkPushConstantRange pc = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float) };
      const VkPipelineLayoutCreateInfo layout_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &pc,
      };
      VkPipelineLayout layout;
      assert(p_vkCreatePipelineLayout(device, &layout_ci, NULL, &layout) == VK_SUCCESS);
      VkPipelineShaderStageCreateInfo stages[] = { gfx_stages[0], gfx_stages[1] };
      VkShaderModuleCreateInfo fs = frag_sm_ci;
      fs.codeSize = sizeof(draw_frag_spv);
      fs.pCode = draw_frag_spv;
      assert(p_vkCreateShaderModule(device, &fs, NULL, &stages[1].module) == VK_SUCCESS);
      VkGraphicsPipelineCreateInfo info = gp_ci;
      info.pStages = stages;
      info.layout = layout;
      VkPipeline pipe;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, NULL,
                                         &pipe) == VK_SUCCESS);
      assert(pvr_volcanic_pipeline_from_handle(pipe)->graphics.fs_ubo_sh.count);

      VkCommandBuffer cb;
      assert(p_vkAllocateCommandBuffers(device, &cb_alloc, &cb) == VK_SUCCESS);
      const VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
      struct pvr_volcanic_cmd_buffer *cmd = pvr_volcanic_cmd_buffer_from_handle(cb);
      assert(p_vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cb, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      p_vkCmdBindIndexBuffer(cb, buf, 3840, VK_INDEX_TYPE_UINT16);

      /* Same burst shape, different dynamic offset or push data, then
       * restore both values with new generations and vary firstIndex.
       */
      const uint32_t offsets[] = { 0, 256, 256, 0, 0 };
      const float scales[] = { 1, 1, 2, 1, 1 };
      uint32_t data[5], table[5];
      uint64_t records[5];
      for (unsigned i = 0; i < ARRAY_SIZE(offsets); i++) {
         p_vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                   0, 1, &set, 1, &offsets[i]);
         p_vkCmdPushConstants(cb, layout, pc.stageFlags, 0, pc.size, &scales[i]);
         p_vkCmdDrawIndexed(cb, 3, 1, i == 4, 0, 0);
         const struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
         assert(sub->last_ppp_valid);
         const struct VOLCANIC_TA_STATE_HEADER hdr =
            pvr_csb_unpack(sub->last_ppp_words, TA_STATE_HEADER);
         assert(hdr.pres_pds_data_addr && !hdr.pres_ispctl_fb && !hdr.pres_ispctl_ba);
         data[i] = sub->last_ppp_words[3];
         table[i] = sub->last_ppp_words[4];
         records[i] = cmd->last_indexed_draw_addr.addr;
         assert(table[i] == table[0]);
         assert(records[i] && (records[i] == records[0]) == (i != 4));
      }
      assert(data[0] != data[1] && data[1] != data[2] && data[0] != data[2]);
      assert(data[3] == data[0] && data[4] == data[0]);
      p_vkCmdEndRenderPass(cb);
      assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
      assert(p_vkResetCommandPool(device, cpool, 0) == VK_SUCCESS);
      assert(cmd->last_indexed_draw_addr.addr == PVR_DEV_ADDR_INVALID.addr);
      for (unsigned i = 0; i < ARRAY_SIZE(cmd->gfx_load_code_offsets); i++)
         assert(!cmd->gfx_load_code_offsets[i]);
      p_vkDestroyPipeline(device, pipe, NULL);
      p_vkDestroyShaderModule(device, stages[1].module, NULL);
      p_vkDestroyPipelineLayout(device, layout, NULL);
      p_vkDestroyDescriptorPool(device, pool, NULL);
      p_vkDestroyDescriptorSetLayout(device, set_layout, NULL);
   }

   if (test_gpu_transfer || test_zls_elision || test_hotpath_cleanups) {
      if (test_gpu_transfer) {
         LOAD_DEV(vkCmdPipelineBarrier2);
         /* Buffer, global and image releases must separate compute writes
          * from GPU readback. Shader and host dependencies must not split
          * an unrelated copy.
          */
         enum { BUFFER_RELEASE, GLOBAL_RELEASE, IMAGE_RELEASE, UNRELATED };
         for (unsigned i = 0; i <= UNRELATED; i++) {
            VkCommandBuffer readback;
            const VkCommandBufferBeginInfo begin = {
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            };
            assert(p_vkAllocateCommandBuffers(device, &cb_alloc, &readback) == VK_SUCCESS);
            assert(p_vkBeginCommandBuffer(readback, &begin) == VK_SUCCESS);
            p_vkCmdBindPipeline(readback, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
            p_vkCmdBindDescriptorSets(readback, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      playout, 0, 1, &dset, 0, NULL);
            p_vkCmdDispatch(readback, 1, 1, 1);
            const VkBufferMemoryBarrier2 buffer = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
               .dstStageMask = i == UNRELATED ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                                              : VK_PIPELINE_STAGE_2_COPY_BIT,
               .dstAccessMask = i == UNRELATED ? VK_ACCESS_2_SHADER_READ_BIT
                                               : VK_ACCESS_2_TRANSFER_READ_BIT,
               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .buffer = buf,
               .size = 512,
            };
            const VkMemoryBarrier2 global = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
               .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
               .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
            };
            const VkImageMemoryBarrier2 image = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
               .dstStageMask = i == UNRELATED ? VK_PIPELINE_STAGE_2_HOST_BIT
                                              : VK_PIPELINE_STAGE_2_COPY_BIT,
               .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
               .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .image = linear_img,
               .subresourceRange = iv_ci.subresourceRange,
            };
            const VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = i == GLOBAL_RELEASE,
               .pMemoryBarriers = &global,
               .bufferMemoryBarrierCount = i == BUFFER_RELEASE || i == UNRELATED,
               .pBufferMemoryBarriers = &buffer,
               .imageMemoryBarrierCount = i == IMAGE_RELEASE || i == UNRELATED,
               .pImageMemoryBarriers = &image,
            };
            p_vkCmdPipelineBarrier2(readback, &dep);
            if (i == IMAGE_RELEASE) {
               const VkBufferImageCopy copy = {
                  .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                  .imageExtent = { 8, 8, 1 },
               };
               p_vkCmdCopyImageToBuffer(readback, linear_img, VK_IMAGE_LAYOUT_GENERAL,
                                        buf, 1, &copy);
            } else {
               const VkBufferCopy copy = { i == UNRELATED ? 2048 : 0, 4096, 512 };
               p_vkCmdCopyBuffer(readback, buf, buf, 1, &copy);
            }
            assert(p_vkEndCommandBuffer(readback) == VK_SUCCESS);
            const struct pvr_volcanic_cmd_buffer *rec =
               pvr_volcanic_cmd_buffer_from_handle(readback);
            assert(list_length(&rec->sub_cmds) == (i == UNRELATED ? 1 : 2));
            list_for_each_entry(struct pvr_volcanic_sub_cmd, job, &rec->sub_cmds, link) {
               assert(job->type == PVR_SUB_CMD_TYPE_COMPUTE);
               assert(job->dispatch_count == (i == UNRELATED ? 2 : 1));
            }
         }
         check_async_gpu_transfer_and_pipelining(p_vkGetDeviceProcAddr,
                                                 device,
                                                 queue,
                                                 &cb_alloc,
                                                 &rp_begin,
                                                 &gp_ci,
                                                 gfx_pipe,
                                                 buf,
                                                 buf_mem);
      } else if (test_zls_elision) {
         check_zls_elision_cases(p_vkGetDeviceProcAddr, device, &cb_alloc, &gp_ci);
      } else {
         check_hotpath_cleanups_cases(p_vkGetDeviceProcAddr, device,
                                      comp_pipe, playout, dset);

         LOAD_DEV(vkCmdDraw);
         LOAD_DEV(vkCmdPushConstants);
         LOAD_DEV(vkResetCommandPool);
         const VkPushConstantRange pc = { VK_SHADER_STAGE_VERTEX_BIT, 0, 16 };
         const VkPipelineLayoutCreateInfo layout_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &pc,
         };
         VkPipelineLayout layout;
         assert(p_vkCreatePipelineLayout(device, &layout_ci, NULL, &layout) == VK_SUCCESS);
         VkPipelineShaderStageCreateInfo stages[] = { gfx_stages[0], gfx_stages[1] };
         VkShaderModuleCreateInfo vs = vert_sm_ci;
         vs.codeSize = sizeof(push_vert_spv);
         vs.pCode = push_vert_spv;
         assert(p_vkCreateShaderModule(device, &vs, NULL, &stages[0].module) == VK_SUCCESS);
         VkGraphicsPipelineCreateInfo info = gp_ci;
         info.pStages = stages;
         info.layout = layout;
         VkPipeline pipe;
         assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info,
                                            NULL, &pipe) == VK_SUCCESS);

         VkCommandBuffer cb;
         assert(p_vkAllocateCommandBuffers(device, &cb_alloc, &cb) == VK_SUCCESS);
         struct pvr_volcanic_cmd_buffer *cmd = pvr_volcanic_cmd_buffer_from_handle(cb);
         const VkCommandBufferBeginInfo begin = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         };
         for (unsigned pass = 0; pass < 2; pass++) {
            assert(p_vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS);
            p_vkCmdBeginRenderPass(cb, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
            p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            /* Re-pushing identical bytes changes the generation but must
             * reuse the secondary packet. A partial change needs fresh data.
             */
            float pos[] = { 0, 0, 0, 1 };
            uint64_t packet[3];
            for (unsigned i = 0; i < 3; i++) {
               pos[1] = i == 2 ? 0.5f : 0.0f;
               if (!i)
                  p_vkCmdPushConstants(cb, layout, pc.stageFlags, 0, sizeof(pos), pos);
               else
                  p_vkCmdPushConstants(cb, layout, pc.stageFlags, 4, 4, &pos[1]);
               p_vkCmdDraw(cb, 3, 1, 0, 0);
               const struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
               assert(sub->last_vs_sh_valid);
               if (!i) {
                  memcpy(packet, sub->last_vs_sh_qws, sizeof(packet));
               } else {
                  bool same = memcmp(packet, sub->last_vs_sh_qws, sizeof(packet)) == 0;
                  assert(same == (i == 1));
               }
               const struct pvr_volcanic_vs_push_upload *push = &cmd->caches->vs_push;
               assert(push->valid_gen == cmd->cache_gen && push->push_dw == 4);
               assert(memcmp(push->words, pos, sizeof(pos)) == 0);
               for (unsigned j = push->push_dw; j < push->total_dw; j++)
                  assert(push->words[j] == 0);
            }
            p_vkCmdEndRenderPass(cb);
            assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
            assert(p_vkResetCommandPool(device, cpool, 0) == VK_SUCCESS);
            assert(!cmd->caches || cmd->caches->vs_push.valid_gen != cmd->cache_gen);
         }
         p_vkDestroyPipeline(device, pipe, NULL);
         p_vkDestroyShaderModule(device, stages[0].module, NULL);
         p_vkDestroyPipelineLayout(device, layout, NULL);
      }
      p_vkDestroyCommandPool(device, cpool, NULL);
      p_vkDestroyPipeline(device, gfx_pipe, NULL);
      p_vkDestroyShaderModule(device, frag_mod, NULL);
      p_vkDestroyShaderModule(device, vert_mod, NULL);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, rpass, NULL);
      p_vkDestroyPipeline(device, empty_pipe, NULL);
      p_vkDestroyPipeline(device, comp_pipe, NULL);
      p_vkDestroyShaderModule(device, comp_mod, NULL);
      p_vkDestroyPipelineLayout(device, playout, NULL);
      p_vkDestroyDescriptorPool(device, dpool, NULL);
      p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
      p_vkDestroySampler(device, sampler, NULL);
      p_vkDestroyImageView(device, img_view, NULL);
      p_vkDestroyImage(device, linear_img, NULL);
      p_vkFreeMemory(device, img_mem, NULL);
      p_vkDestroyBuffer(device, buf, NULL);
      p_vkFreeMemory(device, buf_mem, NULL);
      p_vkDestroyDevice(device, NULL);
      p_vkDestroyInstance(instance, NULL);
      dlclose(vk_lib);
      return 0;
   }

   VkCommandBuffer cmd = VK_NULL_HANDLE;
   res = p_vkAllocateCommandBuffers(device, &cb_alloc, &cmd);
   assert(res == VK_SUCCESS);

   const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   res = p_vkBeginCommandBuffer(cmd, &begin_info);
   assert(res == VK_SUCCESS);

   VkCommandBufferAllocateInfo sec_alloc = cb_alloc;
   sec_alloc.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   VkCommandBuffer outside;
   assert(p_vkAllocateCommandBuffers(device, &sec_alloc, &outside) == VK_SUCCESS);
   VkCommandBufferInheritanceInfo outside_inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
   };
   VkCommandBufferBeginInfo outside_begin = begin_info;
   outside_begin.pInheritanceInfo = &outside_inheritance;
   assert(p_vkBeginCommandBuffer(outside, &outside_begin) == VK_SUCCESS);
   p_vkCmdFillBuffer(outside, buf, 0, 2048, 0x12345678u);
   const VkBufferCopy copy_region = {
      .srcOffset = 0,
      .dstOffset = 2048,
      .size = 2048,
   };
   p_vkCmdCopyBuffer(outside, buf, buf, 1, &copy_region);

   p_vkCmdBindPipeline(outside, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
   p_vkCmdBindDescriptorSets(outside,
                             VK_PIPELINE_BIND_POINT_COMPUTE,
                             playout,
                             0,
                             1,
                             &dset,
                             0,
                             NULL);
   p_vkCmdDispatch(outside, 8, 1, 1);

   assert(p_vkEndCommandBuffer(outside) == VK_SUCCESS);
   p_vkCmdExecuteCommands(cmd, 1, &outside);
   const uint16_t indices[] = { 0, 4, 5, 6, UINT16_MAX, 7, 8, 9 };
   p_vkCmdUpdateBuffer(cmd, buf, 3840, sizeof(indices), indices);
   const struct {
      VkDrawIndirectCommand args;
      uint32_t padding[4];
   } draws[] = {
      { .args = { 3, 4, 0, 0 } },
      { .args = { 3, 3, 0, 5 } },
   };
   const VkDrawIndexedIndirectCommand indexed = { 7, 2, 1, -4, 0 };
   p_vkCmdUpdateBuffer(cmd, buf, 3904, sizeof(draws), draws);
   p_vkCmdUpdateBuffer(cmd, buf, 3968, sizeof(indexed), &indexed);
   const uint32_t counts[] = { 0, 1, 3 };
   p_vkCmdUpdateBuffer(cmd, buf, 4000, sizeof(counts), counts);
   const VkMemoryBarrier index_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
   };
   p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                          0, 1, &index_barrier, 0, NULL, 0, NULL);
   LOAD_DEV(vkCreateEvent);
   LOAD_DEV(vkDestroyEvent);
   LOAD_DEV(vkCmdSetEvent2KHR);
   LOAD_DEV(vkCmdWaitEvents2KHR);
   VkEvent event;
   const VkEventCreateInfo event_info = { .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO };
   assert(p_vkCreateEvent(device, &event_info, NULL, &event) == VK_SUCCESS);
   const VkMemoryBarrier2 draw_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
   };
   const VkDependencyInfo dependency = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1, .pMemoryBarriers = &draw_barrier,
   };
   p_vkCmdSetEvent2KHR(cmd, event, &dependency);
   p_vkCmdBeginRenderPass(cmd, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
   p_vkCmdBindIndexBuffer(cmd, buf, 3840, VK_INDEX_TYPE_UINT16);
   p_vkCmdWaitEvents2KHR(cmd, 1, &event, &dependency);
   p_vkCmdDrawIndirect(cmd, buf, 3904, 2, sizeof(draws[0]));
   p_vkCmdWaitEvents2KHR(cmd, 1, &event, &dependency);
   p_vkCmdDrawIndexedIndirect(cmd, buf, 3968, 1, sizeof(indexed));
   p_vkCmdEndRenderPass(cmd);

   /* The divisor pipeline splits each instance. Check zero-count elision,
    * padded argument strides, and partial/clamped counts in adjacent passes.
    */
   struct pvr_volcanic_cmd_buffer *indirect_cb = pvr_volcanic_cmd_buffer_from_handle(cmd);
   for (unsigned i = 0; i < 2; i++) {
      p_vkCmdBeginRenderPass(cmd, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
      p_vkCmdBindIndexBuffer(cmd, buf, 3840, VK_INDEX_TYPE_UINT16);
      p_vkCmdDrawIndirect(cmd, buf, 3904, 0, 0);
      p_vkCmdDrawIndexedIndirectCountKHR(cmd, buf, 3968, buf, 4008, 0, 32);
      assert(!indirect_cb->current_sub_cmd->indirect_draws.size);
      /* Ignore each single draw's stride. The two records share a map,
       * but a following count-buffer command must remain independent.
       */
      p_vkCmdDrawIndirect(cmd, buf, 3904, 1, 0);
      const unsigned one_op = indirect_cb->current_sub_cmd->indirect_draws.size;
      p_vkCmdDrawIndirect(cmd, buf, 3936, 1, 48);
      assert(one_op && indirect_cb->current_sub_cmd->indirect_draws.size == one_op);
      p_vkCmdDrawIndirectCountKHR(cmd, buf, 3904, buf, 4000, 2, 32);
      p_vkCmdDrawIndirectCountKHR(cmd, buf, 3904, buf, 4004 + 4 * i, 2, 32);
      p_vkCmdDrawIndexedIndirectCountKHR(cmd, buf, 3968, buf, 4008, 1, 32);
      assert(indirect_cb->current_sub_cmd->indirect_draws.size == 4 * one_op);
      assert(indirect_cb->current_sub_cmd->serial_indirect); /* subpass dependency */
      p_vkCmdEndRenderPass(cmd);
   }

   VkCommandBuffer secondary;
   assert(p_vkAllocateCommandBuffers(device, &sec_alloc, &secondary) == VK_SUCCESS);
   VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, .renderPass = rpass, .framebuffer = fb,
   };
   VkCommandBufferBeginInfo sec_begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT, .pInheritanceInfo = &inheritance };
   assert(p_vkBeginCommandBuffer(secondary, &sec_begin) == VK_SUCCESS);
   p_vkCmdBindPipeline(secondary, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
   p_vkCmdBindIndexBuffer(secondary, buf, 3840, VK_INDEX_TYPE_UINT16);
   p_vkCmdDrawIndexed(secondary, 7, 1, 1, -4, 0);
   p_vkCmdDrawIndirect(secondary, buf, 3904, 2, sizeof(draws[0]));
   p_vkCmdDrawIndexedIndirect(secondary, buf, 3968, 1, sizeof(indexed));
   VkClearRect rects[700];
   for (unsigned i = 0; i < 700; ++i)
      rects[i] = (VkClearRect){ .rect = {{i % 256, i / 256}, {1, 1}}, .layerCount = 1 };
   const VkClearAttachment clear = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .clearValue = clear_val };
   p_vkCmdClearAttachments(secondary, 1, &clear, 700, rects);
   assert(p_vkEndCommandBuffer(secondary) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(cmd, &rp_begin, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
   p_vkCmdExecuteCommands(cmd, 1, &secondary);
   p_vkCmdEndRenderPass(cmd);

   uint32_t update[768];
   for (unsigned i = 0; i < sizeof(update) / sizeof(update[0]); i++)
      update[i] = 0x76540000U + i;
   p_vkCmdUpdateBuffer(cmd, buf, 512, sizeof(update), update);
   memset(update, 0, sizeof(update));

   VkBufferImageCopy region = {
      .bufferOffset = 512, .bufferRowLength = 7, .bufferImageHeight = 5,
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2 },
      .imageOffset = {4, 6, 0}, .imageExtent = {3, 2, 1},
   };
   VkImageMemoryBarrier atlas_barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = linear_img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2},
   };
   const VkMemoryBarrier upload = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
   };
   p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 1, &upload, 0, NULL, 1, &atlas_barrier);
   p_vkCmdCopyBufferToImage(cmd, buf, linear_img, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
   p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 1, &upload, 0, NULL, 0, NULL);
   region.bufferOffset = 3584;
   region.bufferRowLength = 0;
   region.bufferImageHeight = 0;
   region.imageOffset = (VkOffset3D){ 0, 0, 0 };
   region.imageExtent = (VkExtent3D){ 8, 8, 1 };
   p_vkCmdCopyImageToBuffer(cmd, linear_img, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &region);

   res = p_vkEndCommandBuffer(cmd);
   assert(res == VK_SUCCESS);

   /* CSF5 compute image visibility. Check the recorded job boundary for
    * both image and global dependencies through both barrier entrypoints.
    */
   {
      LOAD_DEV(vkCmdPipelineBarrier2);
      LOAD_DEV(vkFreeCommandBuffers);
      const VkPipelineStageFlags cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      const VkPipelineStageFlags all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      const VkAccessFlags write = VK_ACCESS_SHADER_WRITE_BIT;
      const VkAccessFlags read = VK_ACCESS_SHADER_READ_BIT;
      const struct {
         VkPipelineStageFlags src, dst;
         VkAccessFlags2 src_access, dst_access;
         bool split;
      } cases[] = {
         { cs, cs, write, read | write, true },
         { all, all, write, read, true },
         { all, all, VK_ACCESS_MEMORY_WRITE_BIT,
           VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, true },
         { cs, cs, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
           VK_ACCESS_2_SHADER_STORAGE_READ_BIT, true },
         { cs, cs, write, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true },
         { cs, cs, read, read, false },
         { cs, cs, write, write, false },
         { cs, cs, 0, 0, false },
         { VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, cs, write, read, false },
         { cs, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, write, read, false },
      };
      const struct transfer_test_image target = make_test_image(
         p_vkGetDeviceProcAddr, device, VK_FORMAT_R32_UINT,
         (VkExtent3D){ 8, 8, 1 }, 1, 1,
         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
      VkCommandBuffer probe;
      assert(p_vkAllocateCommandBuffers(device, &cb_alloc, &probe) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(probe, &begin_info) == VK_SUCCESS);
      p_vkCmdBindPipeline(probe, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      p_vkCmdBindDescriptorSets(probe, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                                0, 1, &dset, 0, NULL);
      const struct pvr_volcanic_cmd_buffer *rec =
         pvr_volcanic_cmd_buffer_from_handle(probe);
      for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
         const VkMemoryBarrier2 m = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = cases[i].src, .dstStageMask = cases[i].dst,
            .srcAccessMask = cases[i].src_access, .dstAccessMask = cases[i].dst_access,
         };
         const VkImageMemoryBarrier2 im = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = m.srcStageMask, .dstStageMask = m.dstStageMask,
            .srcAccessMask = m.srcAccessMask, .dstAccessMask = m.dstAccessMask,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = target.image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
         };
         for (unsigned image = 0; image < 2; image++) {
            const VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = !image, .pMemoryBarriers = &m,
               .imageMemoryBarrierCount = image, .pImageMemoryBarriers = &im,
            };
            const bool expect_split =
               cases[i].split && cases[i].dst == all &&
               (cases[i].dst_access & VK_ACCESS_MEMORY_READ_BIT);
            p_vkCmdDispatch(probe, 1, 1, 1);
            assert(rec->current_sub_cmd);
            p_vkCmdPipelineBarrier2(probe, &dep);
            assert((rec->current_sub_cmd == NULL) == expect_split);

            if ((m.srcAccessMask | m.dstAccessMask) > UINT32_MAX)
               continue;
            const VkMemoryBarrier legacy = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
               .srcAccessMask = m.srcAccessMask, .dstAccessMask = m.dstAccessMask,
            };
            const VkImageMemoryBarrier legacy_im = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
               .srcAccessMask = m.srcAccessMask, .dstAccessMask = m.dstAccessMask,
               .oldLayout = im.oldLayout, .newLayout = im.newLayout,
               .srcQueueFamilyIndex = im.srcQueueFamilyIndex,
               .dstQueueFamilyIndex = im.dstQueueFamilyIndex,
               .image = im.image, .subresourceRange = im.subresourceRange,
            };
            p_vkCmdDispatch(probe, 1, 1, 1);
            assert(rec->current_sub_cmd);
            p_vkCmdPipelineBarrier(probe, cases[i].src, cases[i].dst, 0,
                                   !image, &legacy, 0, NULL, image, &legacy_im);
            assert((rec->current_sub_cmd == NULL) == expect_split);
         }
      }
      assert(p_vkEndCommandBuffer(probe) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, cpool, 1, &probe);
      p_vkUnmapMemory(device, target.memory);
      p_vkDestroyImage(device, target.image, NULL);
      p_vkFreeMemory(device, target.memory, NULL);
   }

   /* Use a write-only destination for the in-stream fence packet tests. */
   VkCommandBuffer tail_cmd = VK_NULL_HANDLE;
   res = p_vkAllocateCommandBuffers(device, &cb_alloc, &tail_cmd);
   assert(res == VK_SUCCESS);
   res = p_vkBeginCommandBuffer(tail_cmd, &begin_info);
   assert(res == VK_SUCCESS);
   p_vkCmdBindPipeline(tail_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
   p_vkCmdBindDescriptorSets(tail_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                             0, 1, &dset, 0, NULL);
   p_vkCmdDispatch(tail_cmd, 8, 1, 1);
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
   };
   p_vkCmdPipelineBarrier(tail_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                          0, NULL, 0, NULL);
   res = p_vkEndCommandBuffer(tail_cmd);
   assert(res == VK_SUCCESS);

   /* An indirect grid cannot be prefetched in the producer's CDM job. */
   LOAD_DEV(vkCmdDispatchIndirect);
   VkCommandBuffer grid;
   assert(p_vkAllocateCommandBuffers(device, &cb_alloc, &grid) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(grid, &begin_info) == VK_SUCCESS);
   p_vkCmdBindPipeline(grid, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
   p_vkCmdBindDescriptorSets(grid, VK_PIPELINE_BIND_POINT_COMPUTE, playout,
                             0, 1, &dset, 0, NULL);
   p_vkCmdDispatch(grid, 1, 1, 1);
   VkMemoryBarrier args = barrier;
   args.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
   p_vkCmdPipelineBarrier(grid, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &args,
                          0, NULL, 0, NULL);
   p_vkCmdDispatchIndirect(grid, buf, 36);
   assert(p_vkEndCommandBuffer(grid) == VK_SUCCESS);
   struct pvr_volcanic_cmd_buffer *recorded = pvr_volcanic_cmd_buffer_from_handle(grid);
   assert(list_length(&recorded->sub_cmds) == 2);
   list_for_each_entry(struct pvr_volcanic_sub_cmd, job, &recorded->sub_cmds, link) {
      assert(job->type == PVR_SUB_CMD_TYPE_COMPUTE && job->dispatch_count == 1);
   }

   /* Check both implicit and explicit ordering between shared loads. */
   VkCommandBuffer pairs[3];
   for (unsigned i = 0; i < 3; i++) {
      res = p_vkAllocateCommandBuffers(device, &cb_alloc, &pairs[i]);
      assert(res == VK_SUCCESS);
      res = p_vkBeginCommandBuffer(pairs[i], &begin_info);
      assert(res == VK_SUCCESS);
      p_vkCmdBindPipeline(pairs[i], VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
      p_vkCmdBindDescriptorSets(pairs[i], VK_PIPELINE_BIND_POINT_COMPUTE,
                                playout, 0, 1, &dset, 0, NULL);
      p_vkCmdDispatch(pairs[i], 8, 1, 1);
      if (i != 0) {
         /* Consecutive barriers must produce only one dependency. */
         for (unsigned b = 0; b < 2; ++b) {
            p_vkCmdPipelineBarrier(pairs[i], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                   &barrier, 0, NULL, 0, NULL);
         }
      }
      if (i == 2)
         p_vkCmdBindPipeline(pairs[i], VK_PIPELINE_BIND_POINT_COMPUTE, empty_pipe);
      p_vkCmdDispatch(pairs[i], 8, 1, 1);
      res = p_vkEndCommandBuffer(pairs[i]);
      assert(res == VK_SUCCESS);
   }

   const VkFenceCreateInfo fence_ci = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence = VK_NULL_HANDLE;
   res = p_vkCreateFence(device, &fence_ci, NULL, &fence);
   assert(res == VK_SUCCESS);

   const VkSemaphoreCreateInfo sem_ci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
   };
   VkSemaphore sem_sig = VK_NULL_HANDLE;
   res = p_vkCreateSemaphore(device, &sem_ci, NULL, &sem_sig);
   assert(res == VK_SUCCESS);

   const VkSubmitInfo smoke_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   FILE *render_packets = tmpfile();
   assert(render_packets);
   fflush(stderr);
   int saved_fd = dup(STDERR_FILENO);
   assert(saved_fd >= 0 && dup2(fileno(render_packets), STDERR_FILENO) >= 0);
   const uint32_t recorded_gen = indirect_cb->cache_gen;
   res = p_vkQueueSubmit(queue, 1, &smoke_submit, VK_NULL_HANDLE);
   fflush(stderr);
   assert(dup2(saved_fd, STDERR_FILENO) >= 0);
   close(saved_fd);
   assert(res == VK_SUCCESS);
   rewind(render_packets);
   char packet_line[2048];
   uint64_t handle = 0;
   unsigned qwords = 0;
   bool strip_restart = false, saw_sample_mask = false, saw_draws = false;
   bool resumed_draw = false, resumed_indexed_draw = false;
   bool partial = false, clamped = false;
   while (fgets(packet_line, sizeof(packet_line), render_packets)) {
      partial |= strstr(packet_line, " draws=13 ") != NULL; /* 7 + 4 + 2 */
      clamped |= strstr(packet_line, " draws=16 ") != NULL; /* 7 + 4 + 3 + 2 */
      resumed_draw |= strstr(packet_line, " draws=7 ") != NULL;
      resumed_indexed_draw |= strstr(packet_line, " draws=2 ") != NULL;
      /* One indexed draw, 4+3 indirect instances, two indexed indirect
       * instances and 700 clear rectangles.
       */
      saw_draws |= strstr(packet_line, " draws=710 ") != NULL;
      char *field = strstr(packet_line, "handle[0]: ");
      if (field)
         assert(sscanf(field, "handle[0]: %" SCNx64, &handle) == 1);
      field = strstr(packet_line, "dce_cs(");
      if (field) {
         assert(sscanf(field, "dce_cs(%uqw)", &qwords) == 1);
         char *word = strchr(field, ':') + 1;
         for (; *word == ' ';) {
            uint64_t packet = strtoull(word, &word, 16);
            saw_sample_mask |= packet == (UINT64_C(8) << 56);
            if (packet >> 56 == 6 && (uint32_t)(packet >> 24) == UINT16_MAX &&
                (packet & (1u << 23)) && ((packet >> 19) & 15) == 5)
               strip_restart = true;
         }
      }
   }
   assert(resumed_draw && resumed_indexed_draw);
   assert(partial && clamped);
   assert(indirect_cb->caches && indirect_cb->cache_gen == recorded_gen + 5);
   assert(strip_restart && saw_sample_mask && saw_draws);
   assert(qwords > 65536 / 8 && handle >> 32 == qwords);
   /* All per-draw / per-pass graphics transient uploads must be suballocated
    * rather than creating standalone GEM BOs on cmd->bo_list.
    */
   assert(list_is_empty(&pvr_volcanic_cmd_buffer_from_handle(cmd)->bo_list));
   fclose(render_packets);

   const VkCommandBuffer commands[] = { tail_cmd, pairs[0], pairs[1], pairs[2] };
   const VkSubmitInfo submit_info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = sizeof(commands) / sizeof(commands[0]),
      .pCommandBuffers = commands,
      .signalSemaphoreCount = 1,
      .pSignalSemaphores = &sem_sig,
   };
   FILE *packets = tmpfile();
   assert(packets);
   fflush(stderr);
   int stderr_fd = dup(STDERR_FILENO);
   assert(stderr_fd >= 0 && dup2(fileno(packets), STDERR_FILENO) >= 0);
   res = p_vkQueueSubmit(queue, 1, &submit_info, fence);
   fflush(stderr);
   assert(dup2(stderr_fd, STDERR_FILENO) >= 0);
   close(stderr_fd);
   assert(res == VK_SUCCESS);
   rewind(packets);
   check_compute_packets(packets, mode, keep_fence);
   fclose(packets);

   /* Verify wait-semaphore forwarding on an empty submit (external sync_fd path). */
   const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
   const VkSubmitInfo wait_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .waitSemaphoreCount = 1,
      .pWaitSemaphores = &sem_sig,
      .pWaitDstStageMask = &wait_stage,
      .commandBufferCount = 0,
   };
   res = p_vkQueueSubmit(queue, 1, &wait_submit, VK_NULL_HANDLE);
   assert(res == VK_SUCCESS);

   res = p_vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
   assert(res == VK_SUCCESS);
   res = p_vkQueueWaitIdle(queue);
   assert(res == VK_SUCCESS);

   res = p_vkMapMemory(device, buf_mem, 0, 4096, 0, &mapped);
   assert(res == VK_SUCCESS);
   for (unsigned i = 0; i < sizeof(update) / sizeof(update[0]); i++)
      assert(((uint32_t *)mapped)[128 + i] == 0x76540000U + i);
   const uint8_t *bytes = mapped;
   for (unsigned layer = 0; layer < 2; layer++) {
      for (unsigned y = 0; y < 2; y++) {
         const uint8_t *src = bytes + 512 + (35 * layer + 7 * y) * pixel_bytes;
         const uint8_t *dst = bytes + 3584 + (64 * layer + 8 * (6 + y) + 4) * pixel_bytes;
         assert(memcmp(src, dst, 3 * pixel_bytes) == 0);
      }
   }
   printf("Verified %u DCE qwords, UINT16 strip restart and %u-byte atlas texels\n",
          qwords, pixel_bytes);
   p_vkUnmapMemory(device, buf_mem);

   if (mode == LEGACY && !test_wgid) {
      LOAD_INST(vkGetPhysicalDeviceFormatProperties);
      static const VkFormat packed[] = {
         VK_FORMAT_B5G6R5_UNORM_PACK16,
         VK_FORMAT_A2R10G10B10_UNORM_PACK32,
      };
      const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                                            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
                                            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
      for (unsigned i = 0; i < ARRAY_SIZE(packed); ++i) {
         VkFormatProperties properties;
         p_vkGetPhysicalDeviceFormatProperties(pdev, packed[i], &properties);
         assert((properties.optimalTilingFeatures & required) == required);
         assert(!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT));
      }
      for (VkFormat fmt = VK_FORMAT_BC1_RGB_UNORM_BLOCK; fmt <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK; ++fmt) {
         VkFormatProperties properties;
         p_vkGetPhysicalDeviceFormatProperties(pdev, fmt, &properties);
         bool etc2 = fmt >= VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK && fmt <= VK_FORMAT_EAC_R11G11_SNORM_BLOCK;
         assert(!!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) == etc2);
         assert(!(properties.linearTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT));
      }
      const VkFormat texel_formats[] = {
         VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         VK_FORMAT_R16_SNORM,
         VK_FORMAT_A2B10G10R10_UNORM_PACK32,
         VK_FORMAT_R16G16_SFLOAT,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(texel_formats); ++i) {
         VkFormatProperties properties;
         p_vkGetPhysicalDeviceFormatProperties(pdev, texel_formats[i], &properties);
         assert(properties.bufferFeatures & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT);
         assert(properties.bufferFeatures & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT);
         assert(!(properties.bufferFeatures & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT));
      }
      check_load_jobs(p_vkGetDeviceProcAddr, device, &cb_alloc);
      check_transfer_regions(p_vkGetDeviceProcAddr, device, queue, cpool, buf, buf_mem);
      check_bptc_shadow_transfer(p_vkGetDeviceProcAddr, device, queue, cpool, buf, buf_mem);
      check_bcn_multi_mip_layouts(p_vkGetDeviceProcAddr, device, queue, cpool, buf, buf_mem);
   }

   if (mode == LEGACY && !test_wgid) {
      LOAD_INST(vkGetPhysicalDeviceFeatures2);
      LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
      check_xfb_commands(p_vkGetDeviceProcAddr, device, queue, &cb_alloc, &rp_begin,
                         &gp_ci, buf, buf_mem);
      check_dxvk_device_and_xfb_streams(p_vkGetPhysicalDeviceFeatures2,
                                        p_vkGetPhysicalDeviceMemoryProperties,
                                        p_vkCreateDevice,
                                        p_vkGetDeviceProcAddr, pdev, rpass,
                                        playout, frag_mod);
      check_async_3d_slot_pipelining(p_vkGetDeviceProcAddr, device, queue,
                                     &cb_alloc, &rp_begin, gfx_pipe,
                                     test_slot_error);
   }

   /* Clean teardown. */
   p_vkDestroyEvent(device, event, NULL);
   p_vkDestroySemaphore(device, sem_sig, NULL);
   p_vkDestroyFence(device, fence, NULL);
   p_vkDestroyCommandPool(device, cpool, NULL);
   p_vkDestroyPipeline(device, gfx_pipe, NULL);
   p_vkDestroyShaderModule(device, frag_mod, NULL);
   p_vkDestroyShaderModule(device, vert_mod, NULL);
   p_vkDestroyFramebuffer(device, fb, NULL);
   p_vkDestroyRenderPass(device, rpass, NULL);
   p_vkDestroyPipeline(device, empty_pipe, NULL);
   p_vkDestroyPipeline(device, comp_pipe, NULL);
   p_vkDestroyShaderModule(device, comp_mod, NULL);
   p_vkDestroyPipelineLayout(device, playout, NULL);
   p_vkDestroyDescriptorPool(device, dpool, NULL);
   p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
   p_vkDestroySampler(device, sampler, NULL);
   p_vkDestroyImageView(device, img_view, NULL);
   p_vkDestroyImage(device, linear_img, NULL);
   p_vkFreeMemory(device, img_mem, NULL);
   p_vkDestroyBuffer(device, buf, NULL);
   p_vkFreeMemory(device, buf_mem, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);

   printf("PASS: pvr_volcanic_drm_shim (DXT-48-1536 VkDevice + compute CDM + graphics + 32x32 tiles)\n");
   return 0;
}

static int run_shim_test(enum fence_mode mode,
                         bool keep_fence,
                         bool test_wgid,
                         bool test_slot_error,
                         bool test_gpu_transfer,
                         bool test_zls_elision,
                         bool test_hotpath_cleanups,
                         bool test_load_tile_clip)
{
   return run_shim_test_cache(mode, keep_fence, test_wgid, test_slot_error,
                              test_gpu_transfer, test_zls_elision,
                              test_hotpath_cleanups, test_load_tile_clip,
                              -1, NULL, 0);
}

static void check_fence_mode(const char *env, enum fence_mode mode, bool keep_fence)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      if (env)
         assert(setenv("PVR_VOLCANIC_CDM_FENCE_MODE", env, 1) == 0);
      else
         assert(unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE") == 0);
      assert(setenv("PVR_VOLCANIC_KEEP_PDS_FENCE", keep_fence ? "1" : "0", 1) == 0);
      assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
      int result = run_shim_test(mode, keep_fence, false, false, false, false, false, false);
      fflush(stdout);
      _exit(result);
   }

   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void check_wgid(const char *env, unsigned stride, bool force)
{
   FILE *capture = tmpfile();
   assert(capture);
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      assert((env ? setenv("PVR_VOLCANIC_SPILL_STRIDE", env, 1)
                  : unsetenv("PVR_VOLCANIC_SPILL_STRIDE")) == 0);
      assert((force ? setenv("PVR_VOLCANIC_WGID_1COMP", "1", 1)
                    : unsetenv("PVR_VOLCANIC_WGID_1COMP")) == 0);
      assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
      int saved = dup(STDERR_FILENO);
      assert(saved >= 0 && dup2(fileno(capture), STDERR_FILENO) >= 0);
      int result = run_shim_test(LEGACY, true, true, false, false, false, false, false);
      fflush(stderr);
      assert(dup2(saved, STDERR_FILENO) >= 0);
      close(saved);
      rewind(capture);
      unsigned long long xyz_va = 0, x_va = 0, coeff = 0;
      bool x = false, xyz = false, shared = false;
      char line[4096];
      while (fgets(line, sizeof(line), capture)) {
         const char *va = strstr(line, "coeff_usc_va=0x");
         if (strstr(line, "compute wgid coeff-update USC:")) {
            assert(va && strstr(line, "018003f0"));
            xyz_va = strtoull(va + strlen("coeff_usc_va=0x"), NULL, 16);
         } else if (strstr(line, "compute wgid.x coeff-update USC:")) {
            assert(va && strstr(line, "store=008003f0"));
            x_va = strtoull(va + strlen("coeff_usc_va=0x"), NULL, 16);
         } else if (strstr(line, "compute PDS:")) {
            assert(va);
            coeff = strtoull(va + strlen("coeff_usc_va=0x"), NULL, 16);
         } else if (coeff && strstr(line, "   pds_data:")) {
            unsigned doutw;
            const char *data = strchr(line, ':') + 1;
            assert(sscanf(data, "%*x %*x %*x %x", &doutw) == 1);
            assert(coeff == x_va || coeff == xyz_va);
            assert(doutw == (coeff == x_va ? 0x80000001u : 0x80000347u));
            x |= coeff == x_va;
            xyz |= coeff == xyz_va;
         }
         const char *spill = strstr(line, "wgid_spill_stride=");
         if (spill) {
            unsigned value = strtoul(spill + strlen("wgid_spill_stride="), NULL, 10);
            if (value) {
               assert(value == stride);
               shared = true;
            }
         }
      }
      assert(x && xyz && shared && x_va != xyz_va);
      fclose(capture);
      printf("WGID spill stride %u, x and xyz coefficient updates verified\n", stride);
      fflush(stdout);
      _exit(result);
   }
   int status;
   assert(waitpid(child, &status, 0) == child);
   if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      rewind(capture);
      char line[4096];
      while (fgets(line, sizeof(line), capture))
         fputs(line, stderr);
   }
   fclose(capture);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void check_async_slot_fence_error(void)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      assert(unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE") == 0);
      assert(setenv("PVR_VOLCANIC_KEEP_PDS_FENCE", "1", 1) == 0);
      assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
      int result = run_shim_test(LEGACY, true, false, true, false, false, false, false);
      fflush(stdout);
      _exit(result);
   }

   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void check_async_gpu_transfer_mode(void)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      assert(unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE") == 0);
      assert(unsetenv("PVR_VOLCANIC_CPU_TRANSFER") == 0);
      assert(setenv("PVR_VOLCANIC_KEEP_PDS_FENCE", "1", 1) == 0);
      int result = run_shim_test(LEGACY, true, false, false, true, false, false, false);
      fflush(stdout);
      _exit(result);
   }

   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void check_load_tile_clip_mode(bool enabled)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      assert(unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE") == 0);
      assert(setenv("PVR_VOLCANIC_KEEP_PDS_FENCE", "1", 1) == 0);
      assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
      if (enabled) {
         assert(setenv("PVR_VOLCANIC_LOAD_TILE_CLIP", "1", 1) == 0);
         assert(setenv("PVR_VOLCANIC_REGION_CLIP", "1", 1) == 0);
      } else {
         assert(unsetenv("PVR_VOLCANIC_LOAD_TILE_CLIP") == 0);
         assert(unsetenv("PVR_VOLCANIC_REGION_CLIP") == 0);
      }
      int result = run_shim_test(LEGACY, true, false, false, false, false, false, true);
      fflush(stdout);
      _exit(result);
   }

   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void check_hotpath_cleanups_mode(bool disable_toggles)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      assert(unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE") == 0);
      assert(setenv("PVR_VOLCANIC_KEEP_PDS_FENCE", "1", 1) == 0);
      assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
      const char *val = disable_toggles ? "0" : "1";
      if (disable_toggles) {
         assert(setenv("PVR_VOLCANIC_CACHE_ENV_OPTS", val, 1) == 0);
         assert(setenv("PVR_VOLCANIC_CSB_BO_RECYCLE", val, 1) == 0);
         assert(setenv("PVR_VOLCANIC_ELIDE_GEOM_SYNC", val, 1) == 0);
      } else {
         assert(unsetenv("PVR_VOLCANIC_CACHE_ENV_OPTS") == 0);
         assert(unsetenv("PVR_VOLCANIC_CSB_BO_RECYCLE") == 0);
         assert(unsetenv("PVR_VOLCANIC_ELIDE_GEOM_SYNC") == 0);
      }
      int result = run_shim_test(LEGACY, true, false, false, false, false, true, false);
      fflush(stdout);
      _exit(result);
   }

   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void check_zls_elision_mode(bool disable_elision)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      assert(unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE") == 0);
      assert(setenv("PVR_VOLCANIC_KEEP_PDS_FENCE", "1", 1) == 0);
      assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
      assert((disable_elision ? setenv("PVR_VOLCANIC_ZLS_ELISION", "0", 1)
                              : unsetenv("PVR_VOLCANIC_ZLS_ELISION")) == 0);
      int result = run_shim_test(LEGACY, true, false, false, false, true, false, false);
      fflush(stdout);
      _exit(result);
   }

   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void check_opaque_blend_hsr_disabled(void)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      assert(unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE") == 0);
      assert(unsetenv("PVR_VOLCANIC_CPU_TRANSFER") == 0);
      assert(setenv("PVR_VOLCANIC_KEEP_PDS_FENCE", "1", 1) == 0);
      assert(setenv("PVR_VOLCANIC_OPAQUE_BLEND_HSR", "0", 1) == 0);
      int result = run_shim_test(LEGACY, true, false, false, true, false, false, false);
      fflush(stdout);
      _exit(result);
   }

   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void check_array_tao_cache_isolation(void)
{
   int pfd[2];
   assert(pipe(pfd) == 0);

   pid_t producer = fork();
   assert(producer >= 0);
   if (producer == 0) {
      close(pfd[0]);
      assert(unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE") == 0);
      assert(unsetenv("PCO_DEBUG") == 0);
      assert(setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) == 0);
      assert(setenv("PVR_VOLCANIC_KEEP_PDS_FENCE", "1", 1) == 0);
      assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
      int result = run_shim_test_cache(LEGACY, true, false, false, false, false,
                                       false, false, pfd[1], NULL, 0);
      close(pfd[1]);
      fflush(stdout);
      _exit(result);
   }
   close(pfd[1]);

   size_t blob_sz = 0;
   assert(read(pfd[0], &blob_sz, sizeof(blob_sz)) == (ssize_t)sizeof(blob_sz));
   assert(blob_sz > 256 && blob_sz < 16U * 1024U * 1024U);
   void *blob = malloc(blob_sz);
   assert(blob != NULL);
   size_t off = 0;
   while (off < blob_sz) {
      ssize_t nr = read(pfd[0], (uint8_t *)blob + off, blob_sz - off);
      assert(nr > 0);
      off += (size_t)nr;
   }
   close(pfd[0]);

   int pstatus;
   assert(waitpid(producer, &pstatus, 0) == producer);
   assert(WIFEXITED(pstatus) && WEXITSTATUS(pstatus) == 0);

   pid_t consumer = fork();
   assert(consumer >= 0);
   if (consumer == 0) {
      assert(unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE") == 0);
      assert(setenv("PCO_DEBUG", "volcanic_array_tao", 1) == 0);
      assert(setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) == 0);
      assert(setenv("PVR_VOLCANIC_KEEP_PDS_FENCE", "1", 1) == 0);
      assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
      int result = run_shim_test_cache(LEGACY, true, false, false, false, false,
                                       false, false, -1, blob, blob_sz);
      fflush(stdout);
      _exit(result);
   }

   int cstatus;
   assert(waitpid(consumer, &cstatus, 0) == consumer);
   free(blob);
   assert(WIFEXITED(cstatus) && WEXITSTATUS(cstatus) == 0);
}

static const uint32_t cs_over128_spv[1428] = {
   0x07230203u, 0x00010300u, 0x0008000bu, 0x000000d6u, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u,
   0x0000002du, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
   0x00000000u, 0x00000001u, 0x0008000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000au,
   0x0000001du, 0x000000b0u, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000010u, 0x00000010u, 0x00000001u,
   0x00030003u, 0x00000002u, 0x000001c2u, 0x000b0004u, 0x455f4c47u, 0x735f5458u, 0x6c706d61u, 0x656c7265u,
   0x745f7373u, 0x75747865u, 0x665f6572u, 0x74636e75u, 0x736e6f69u, 0x00000000u, 0x00040005u, 0x00000004u,
   0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x0064696cu, 0x00080005u, 0x0000000au, 0x4c5f6c67u,
   0x6c61636fu, 0x6f766e49u, 0x69746163u, 0x6e496e6fu, 0x00786564u, 0x00050005u, 0x00000013u, 0x696d5f73u,
   0x65645f6eu, 0x00687470u, 0x00030005u, 0x0000001au, 0x00007870u, 0x00080005u, 0x0000001du, 0x475f6c67u,
   0x61626f6cu, 0x766e496cu, 0x7461636fu, 0x496e6f69u, 0x00000044u, 0x00030005u, 0x00000025u, 0x00007675u,
   0x00030005u, 0x0000002fu, 0x00636361u, 0x00040005u, 0x00000032u, 0x304f4255u, 0x00000000u, 0x00040006u,
   0x00000032u, 0x00000000u, 0x00003075u, 0x00030005u, 0x00000034u, 0x00000000u, 0x00040005u, 0x0000003au,
   0x314f4255u, 0x00000000u, 0x00040006u, 0x0000003au, 0x00000000u, 0x00003175u, 0x00030005u, 0x0000003cu,
   0x00000000u, 0x00030005u, 0x00000042u, 0x00004350u, 0x00050006u, 0x00000042u, 0x00000000u, 0x61726170u,
   0x0000736du, 0x00030005u, 0x00000044u, 0x00006370u, 0x00030005u, 0x0000004bu, 0x00003074u, 0x00030005u,
   0x0000004fu, 0x00003174u, 0x00030005u, 0x00000055u, 0x00003274u, 0x00030005u, 0x00000058u, 0x00003374u,
   0x00030005u, 0x0000005eu, 0x00003474u, 0x00030005u, 0x00000061u, 0x00003574u, 0x00030005u, 0x00000067u,
   0x00003674u, 0x00030005u, 0x0000006cu, 0x00003774u, 0x00030005u, 0x00000076u, 0x00003874u, 0x00030005u,
   0x0000007au, 0x00003073u, 0x00030005u, 0x00000089u, 0x00003974u, 0x00030005u, 0x0000008bu, 0x00003173u,
   0x00050005u, 0x00000098u, 0x6e695f6bu, 0x69705f76u, 0x00000000u, 0x00040005u, 0x0000009au, 0x69735f6bu,
   0x00687478u, 0x00040005u, 0x0000009cu, 0x6c616373u, 0x00006465u, 0x00030005u, 0x000000a3u, 0x00000071u,
   0x00040005u, 0x000000adu, 0x696c5f73u, 0x00007473u, 0x00060005u, 0x000000b0u, 0x575f6c67u, 0x476b726fu,
   0x70756f72u, 0x00004449u, 0x00040005u, 0x000000b5u, 0x75646572u, 0x00646563u, 0x00040005u, 0x000000c2u,
   0x5f74756fu, 0x00676d69u, 0x00040005u, 0x000000ccu, 0x4274754fu, 0x00006675u, 0x00050006u, 0x000000ccu,
   0x00000000u, 0x61746164u, 0x00000000u, 0x00040005u, 0x000000ceu, 0x5f74756fu, 0x00667562u, 0x00040047u,
   0x0000000au, 0x0000000bu, 0x0000001du, 0x00040047u, 0x0000001du, 0x0000000bu, 0x0000001cu, 0x00040047u,
   0x00000031u, 0x00000006u, 0x00000010u, 0x00030047u, 0x00000032u, 0x00000002u, 0x00050048u, 0x00000032u,
   0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000034u, 0x00000021u, 0x00000000u, 0x00040047u,
   0x00000034u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000039u, 0x00000006u, 0x00000010u, 0x00030047u,
   0x0000003au, 0x00000002u, 0x00050048u, 0x0000003au, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u,
   0x0000003cu, 0x00000021u, 0x00000001u, 0x00040047u, 0x0000003cu, 0x00000022u, 0x00000000u, 0x00040047u,
   0x00000041u, 0x00000006u, 0x00000010u, 0x00030047u, 0x00000042u, 0x00000002u, 0x00050048u, 0x00000042u,
   0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x0000004bu, 0x00000021u, 0x00000004u, 0x00040047u,
   0x0000004bu, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000004fu, 0x00000021u, 0x00000005u, 0x00040047u,
   0x0000004fu, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000055u, 0x00000021u, 0x00000006u, 0x00040047u,
   0x00000055u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000058u, 0x00000021u, 0x00000007u, 0x00040047u,
   0x00000058u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000005eu, 0x00000021u, 0x00000008u, 0x00040047u,
   0x0000005eu, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000061u, 0x00000021u, 0x00000009u, 0x00040047u,
   0x00000061u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000067u, 0x00000021u, 0x0000000au, 0x00040047u,
   0x00000067u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000006cu, 0x00000021u, 0x0000000bu, 0x00040047u,
   0x0000006cu, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000076u, 0x00000021u, 0x0000000cu, 0x00040047u,
   0x00000076u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000007au, 0x00000021u, 0x00000002u, 0x00040047u,
   0x0000007au, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000089u, 0x00000021u, 0x0000000du, 0x00040047u,
   0x00000089u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000008bu, 0x00000021u, 0x00000003u, 0x00040047u,
   0x0000008bu, 0x00000022u, 0x00000000u, 0x00040047u, 0x000000b0u, 0x0000000bu, 0x0000001au, 0x00030047u,
   0x000000c2u, 0x00000019u, 0x00040047u, 0x000000c2u, 0x00000021u, 0x0000000eu, 0x00040047u, 0x000000c2u,
   0x00000022u, 0x00000000u, 0x00040047u, 0x000000cbu, 0x00000006u, 0x00000004u, 0x00030047u, 0x000000ccu,
   0x00000002u, 0x00040048u, 0x000000ccu, 0x00000000u, 0x00000019u, 0x00050048u, 0x000000ccu, 0x00000000u,
   0x00000023u, 0x00000000u, 0x00030047u, 0x000000ceu, 0x00000019u, 0x00040047u, 0x000000ceu, 0x00000021u,
   0x0000000fu, 0x00040047u, 0x000000ceu, 0x00000022u, 0x00000000u, 0x00040047u, 0x000000d5u, 0x0000000bu,
   0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u,
   0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00040020u, 0x00000009u,
   0x00000001u, 0x00000006u, 0x0004003bu, 0x00000009u, 0x0000000au, 0x00000001u, 0x0004002bu, 0x00000006u,
   0x0000000du, 0x00000000u, 0x00020014u, 0x0000000eu, 0x00040020u, 0x00000012u, 0x00000004u, 0x00000006u,
   0x0004003bu, 0x00000012u, 0x00000013u, 0x00000004u, 0x0004002bu, 0x00000006u, 0x00000014u, 0x7f7fffffu,
   0x0004002bu, 0x00000006u, 0x00000015u, 0x00000002u, 0x0004002bu, 0x00000006u, 0x00000016u, 0x00000108u,
   0x00040015u, 0x00000017u, 0x00000020u, 0x00000001u, 0x00040017u, 0x00000018u, 0x00000017u, 0x00000002u,
   0x00040020u, 0x00000019u, 0x00000007u, 0x00000018u, 0x00040017u, 0x0000001bu, 0x00000006u, 0x00000003u,
   0x00040020u, 0x0000001cu, 0x00000001u, 0x0000001bu, 0x0004003bu, 0x0000001cu, 0x0000001du, 0x00000001u,
   0x00040017u, 0x0000001eu, 0x00000006u, 0x00000002u, 0x00030016u, 0x00000022u, 0x00000020u, 0x00040017u,
   0x00000023u, 0x00000022u, 0x00000002u, 0x00040020u, 0x00000024u, 0x00000007u, 0x00000023u, 0x0004002bu,
   0x00000022u, 0x00000028u, 0x3f000000u, 0x0005002cu, 0x00000023u, 0x00000029u, 0x00000028u, 0x00000028u,
   0x0004002bu, 0x00000022u, 0x0000002bu, 0x3d800000u, 0x00040017u, 0x0000002du, 0x00000022u, 0x00000004u,
   0x00040020u, 0x0000002eu, 0x00000007u, 0x0000002du, 0x0004002bu, 0x00000006u, 0x00000030u, 0x00000004u,
   0x0004001cu, 0x00000031u, 0x0000002du, 0x00000030u, 0x0003001eu, 0x00000032u, 0x00000031u, 0x00040020u,
   0x00000033u, 0x00000002u, 0x00000032u, 0x0004003bu, 0x00000033u, 0x00000034u, 0x00000002u, 0x0004002bu,
   0x00000017u, 0x00000035u, 0x00000000u, 0x00040020u, 0x00000036u, 0x00000002u, 0x0000002du, 0x0004001cu,
   0x00000039u, 0x0000002du, 0x00000030u, 0x0003001eu, 0x0000003au, 0x00000039u, 0x00040020u, 0x0000003bu,
   0x00000002u, 0x0000003au, 0x0004003bu, 0x0000003bu, 0x0000003cu, 0x00000002u, 0x0004002bu, 0x00000006u,
   0x00000040u, 0x00000008u, 0x0004001cu, 0x00000041u, 0x0000002du, 0x00000040u, 0x0003001eu, 0x00000042u,
   0x00000041u, 0x00040020u, 0x00000043u, 0x00000009u, 0x00000042u, 0x0004003bu, 0x00000043u, 0x00000044u,
   0x00000009u, 0x00040020u, 0x00000045u, 0x00000009u, 0x0000002du, 0x00090019u, 0x00000049u, 0x00000022u,
   0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00040020u, 0x0000004au,
   0x00000000u, 0x00000049u, 0x0004003bu, 0x0000004au, 0x0000004bu, 0x00000000u, 0x0005002cu, 0x00000018u,
   0x0000004du, 0x00000035u, 0x00000035u, 0x0004003bu, 0x0000004au, 0x0000004fu, 0x00000000u, 0x0004003bu,
   0x0000004au, 0x00000055u, 0x00000000u, 0x0004003bu, 0x0000004au, 0x00000058u, 0x00000000u, 0x0004003bu,
   0x0000004au, 0x0000005eu, 0x00000000u, 0x0004003bu, 0x0000004au, 0x00000061u, 0x00000000u, 0x0004003bu,
   0x0000004au, 0x00000067u, 0x00000000u, 0x00090019u, 0x0000006au, 0x00000006u, 0x00000001u, 0x00000000u,
   0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00040020u, 0x0000006bu, 0x00000000u, 0x0000006au,
   0x0004003bu, 0x0000006bu, 0x0000006cu, 0x00000000u, 0x00040017u, 0x0000006eu, 0x00000006u, 0x00000004u,
   0x00090019u, 0x00000074u, 0x00000022u, 0x00000001u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00000001u,
   0x00000000u, 0x00040020u, 0x00000075u, 0x00000000u, 0x00000074u, 0x0004003bu, 0x00000075u, 0x00000076u,
   0x00000000u, 0x0002001au, 0x00000078u, 0x00040020u, 0x00000079u, 0x00000000u, 0x00000078u, 0x0004003bu,
   0x00000079u, 0x0000007au, 0x00000000u, 0x0003001bu, 0x0000007cu, 0x00000074u, 0x0004002bu, 0x00000022u,
   0x0000007fu, 0x00000000u, 0x00040017u, 0x00000080u, 0x00000022u, 0x00000003u, 0x00090019u, 0x00000087u,
   0x00000022u, 0x00000003u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00040020u,
   0x00000088u, 0x00000000u, 0x00000087u, 0x0004003bu, 0x00000088u, 0x00000089u, 0x00000000u, 0x0004003bu,
   0x00000079u, 0x0000008bu, 0x00000000u, 0x0003001bu, 0x0000008du, 0x00000087u, 0x0004002bu, 0x00000022u,
   0x00000090u, 0x3f800000u, 0x00040020u, 0x00000097u, 0x00000007u, 0x00000022u, 0x0004002bu, 0x00000022u,
   0x00000099u, 0x3ea2f983u, 0x0004002bu, 0x00000022u, 0x0000009bu, 0x3e2aaaabu, 0x0004002bu, 0x00000006u,
   0x000000a8u, 0x00000001u, 0x0004002bu, 0x00000006u, 0x000000aau, 0x00000100u, 0x0004001cu, 0x000000abu,
   0x00000006u, 0x000000aau, 0x00040020u, 0x000000acu, 0x00000004u, 0x000000abu, 0x0004003bu, 0x000000acu,
   0x000000adu, 0x00000004u, 0x0004003bu, 0x0000001cu, 0x000000b0u, 0x00000001u, 0x00090019u, 0x000000c0u,
   0x00000022u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000002u, 0x00000002u, 0x00040020u,
   0x000000c1u, 0x00000000u, 0x000000c0u, 0x0004003bu, 0x000000c1u, 0x000000c2u, 0x00000000u, 0x0003001du,
   0x000000cbu, 0x00000006u, 0x0003001eu, 0x000000ccu, 0x000000cbu, 0x00040020u, 0x000000cdu, 0x0000000cu,
   0x000000ccu, 0x0004003bu, 0x000000cdu, 0x000000ceu, 0x0000000cu, 0x00040020u, 0x000000d2u, 0x0000000cu,
   0x00000006u, 0x0004002bu, 0x00000006u, 0x000000d4u, 0x00000010u, 0x0006002cu, 0x0000001bu, 0x000000d5u,
   0x000000d4u, 0x000000d4u, 0x000000a8u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
   0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x0004003bu, 0x00000019u,
   0x0000001au, 0x00000007u, 0x0004003bu, 0x00000024u, 0x00000025u, 0x00000007u, 0x0004003bu, 0x0000002eu,
   0x0000002fu, 0x00000007u, 0x0004003bu, 0x00000097u, 0x00000098u, 0x00000007u, 0x0004003bu, 0x00000097u,
   0x0000009au, 0x00000007u, 0x0004003bu, 0x00000097u, 0x0000009cu, 0x00000007u, 0x0004003bu, 0x00000007u,
   0x000000a3u, 0x00000007u, 0x0004003bu, 0x00000007u, 0x000000b5u, 0x00000007u, 0x0004003du, 0x00000006u,
   0x0000000bu, 0x0000000au, 0x0003003eu, 0x00000008u, 0x0000000bu, 0x0004003du, 0x00000006u, 0x0000000cu,
   0x00000008u, 0x000500aau, 0x0000000eu, 0x0000000fu, 0x0000000cu, 0x0000000du, 0x000300f7u, 0x00000011u,
   0x00000000u, 0x000400fau, 0x0000000fu, 0x00000010u, 0x00000011u, 0x000200f8u, 0x00000010u, 0x0003003eu,
   0x00000013u, 0x00000014u, 0x000200f9u, 0x00000011u, 0x000200f8u, 0x00000011u, 0x000400e0u, 0x00000015u,
   0x00000015u, 0x00000016u, 0x0004003du, 0x0000001bu, 0x0000001fu, 0x0000001du, 0x0007004fu, 0x0000001eu,
   0x00000020u, 0x0000001fu, 0x0000001fu, 0x00000000u, 0x00000001u, 0x0004007cu, 0x00000018u, 0x00000021u,
   0x00000020u, 0x0003003eu, 0x0000001au, 0x00000021u, 0x0004003du, 0x00000018u, 0x00000026u, 0x0000001au,
   0x0004006fu, 0x00000023u, 0x00000027u, 0x00000026u, 0x00050081u, 0x00000023u, 0x0000002au, 0x00000027u,
   0x00000029u, 0x0005008eu, 0x00000023u, 0x0000002cu, 0x0000002au, 0x0000002bu, 0x0003003eu, 0x00000025u,
   0x0000002cu, 0x00060041u, 0x00000036u, 0x00000037u, 0x00000034u, 0x00000035u, 0x00000035u, 0x0004003du,
   0x0000002du, 0x00000038u, 0x00000037u, 0x00060041u, 0x00000036u, 0x0000003du, 0x0000003cu, 0x00000035u,
   0x00000035u, 0x0004003du, 0x0000002du, 0x0000003eu, 0x0000003du, 0x00050081u, 0x0000002du, 0x0000003fu,
   0x00000038u, 0x0000003eu, 0x00060041u, 0x00000045u, 0x00000046u, 0x00000044u, 0x00000035u, 0x00000035u,
   0x0004003du, 0x0000002du, 0x00000047u, 0x00000046u, 0x00050081u, 0x0000002du, 0x00000048u, 0x0000003fu,
   0x00000047u, 0x0003003eu, 0x0000002fu, 0x00000048u, 0x0004003du, 0x00000049u, 0x0000004cu, 0x0000004bu,
   0x0007005fu, 0x0000002du, 0x0000004eu, 0x0000004cu, 0x0000004du, 0x00000002u, 0x00000035u, 0x0004003du,
   0x00000049u, 0x00000050u, 0x0000004fu, 0x0007005fu, 0x0000002du, 0x00000051u, 0x00000050u, 0x0000004du,
   0x00000002u, 0x00000035u, 0x00050081u, 0x0000002du, 0x00000052u, 0x0000004eu, 0x00000051u, 0x0004003du,
   0x0000002du, 0x00000053u, 0x0000002fu, 0x00050081u, 0x0000002du, 0x00000054u, 0x00000053u, 0x00000052u,
   0x0003003eu, 0x0000002fu, 0x00000054u, 0x0004003du, 0x00000049u, 0x00000056u, 0x00000055u, 0x0007005fu,
   0x0000002du, 0x00000057u, 0x00000056u, 0x0000004du, 0x00000002u, 0x00000035u, 0x0004003du, 0x00000049u,
   0x00000059u, 0x00000058u, 0x0007005fu, 0x0000002du, 0x0000005au, 0x00000059u, 0x0000004du, 0x00000002u,
   0x00000035u, 0x00050081u, 0x0000002du, 0x0000005bu, 0x00000057u, 0x0000005au, 0x0004003du, 0x0000002du,
   0x0000005cu, 0x0000002fu, 0x00050081u, 0x0000002du, 0x0000005du, 0x0000005cu, 0x0000005bu, 0x0003003eu,
   0x0000002fu, 0x0000005du, 0x0004003du, 0x00000049u, 0x0000005fu, 0x0000005eu, 0x0007005fu, 0x0000002du,
   0x00000060u, 0x0000005fu, 0x0000004du, 0x00000002u, 0x00000035u, 0x0004003du, 0x00000049u, 0x00000062u,
   0x00000061u, 0x0007005fu, 0x0000002du, 0x00000063u, 0x00000062u, 0x0000004du, 0x00000002u, 0x00000035u,
   0x00050081u, 0x0000002du, 0x00000064u, 0x00000060u, 0x00000063u, 0x0004003du, 0x0000002du, 0x00000065u,
   0x0000002fu, 0x00050081u, 0x0000002du, 0x00000066u, 0x00000065u, 0x00000064u, 0x0003003eu, 0x0000002fu,
   0x00000066u, 0x0004003du, 0x00000049u, 0x00000068u, 0x00000067u, 0x0007005fu, 0x0000002du, 0x00000069u,
   0x00000068u, 0x0000004du, 0x00000002u, 0x00000035u, 0x0004003du, 0x0000006au, 0x0000006du, 0x0000006cu,
   0x0007005fu, 0x0000006eu, 0x0000006fu, 0x0000006du, 0x0000004du, 0x00000002u, 0x00000035u, 0x00040070u,
   0x0000002du, 0x00000070u, 0x0000006fu, 0x00050081u, 0x0000002du, 0x00000071u, 0x00000069u, 0x00000070u,
   0x0004003du, 0x0000002du, 0x00000072u, 0x0000002fu, 0x00050081u, 0x0000002du, 0x00000073u, 0x00000072u,
   0x00000071u, 0x0003003eu, 0x0000002fu, 0x00000073u, 0x0004003du, 0x00000074u, 0x00000077u, 0x00000076u,
   0x0004003du, 0x00000078u, 0x0000007bu, 0x0000007au, 0x00050056u, 0x0000007cu, 0x0000007du, 0x00000077u,
   0x0000007bu, 0x0004003du, 0x00000023u, 0x0000007eu, 0x00000025u, 0x00050051u, 0x00000022u, 0x00000081u,
   0x0000007eu, 0x00000000u, 0x00050051u, 0x00000022u, 0x00000082u, 0x0000007eu, 0x00000001u, 0x00060050u,
   0x00000080u, 0x00000083u, 0x00000081u, 0x00000082u, 0x0000007fu, 0x00070058u, 0x0000002du, 0x00000084u,
   0x0000007du, 0x00000083u, 0x00000002u, 0x0000007fu, 0x0004003du, 0x0000002du, 0x00000085u, 0x0000002fu,
   0x00050081u, 0x0000002du, 0x00000086u, 0x00000085u, 0x00000084u, 0x0003003eu, 0x0000002fu, 0x00000086u,
   0x0004003du, 0x00000087u, 0x0000008au, 0x00000089u, 0x0004003du, 0x00000078u, 0x0000008cu, 0x0000008bu,
   0x00050056u, 0x0000008du, 0x0000008eu, 0x0000008au, 0x0000008cu, 0x0004003du, 0x00000023u, 0x0000008fu,
   0x00000025u, 0x00050051u, 0x00000022u, 0x00000091u, 0x0000008fu, 0x00000000u, 0x00050051u, 0x00000022u,
   0x00000092u, 0x0000008fu, 0x00000001u, 0x00070050u, 0x0000002du, 0x00000093u, 0x00000091u, 0x00000092u,
   0x00000090u, 0x0000007fu, 0x00070058u, 0x0000002du, 0x00000094u, 0x0000008eu, 0x00000093u, 0x00000002u,
   0x0000007fu, 0x0004003du, 0x0000002du, 0x00000095u, 0x0000002fu, 0x00050081u, 0x0000002du, 0x00000096u,
   0x00000095u, 0x00000094u, 0x0003003eu, 0x0000002fu, 0x00000096u, 0x0003003eu, 0x00000098u, 0x00000099u,
   0x0003003eu, 0x0000009au, 0x0000009bu, 0x00050041u, 0x00000097u, 0x0000009du, 0x0000002fu, 0x0000000du,
   0x0004003du, 0x00000022u, 0x0000009eu, 0x0000009du, 0x0004003du, 0x00000022u, 0x0000009fu, 0x00000098u,
   0x00050085u, 0x00000022u, 0x000000a0u, 0x0000009eu, 0x0000009fu, 0x0004003du, 0x00000022u, 0x000000a1u,
   0x0000009au, 0x00050081u, 0x00000022u, 0x000000a2u, 0x000000a0u, 0x000000a1u, 0x0003003eu, 0x0000009cu,
   0x000000a2u, 0x0004003du, 0x00000022u, 0x000000a4u, 0x0000009cu, 0x0007000cu, 0x00000022u, 0x000000a5u,
   0x00000001u, 0x00000028u, 0x000000a4u, 0x0000007fu, 0x0004007cu, 0x00000006u, 0x000000a6u, 0x000000a5u,
   0x0003003eu, 0x000000a3u, 0x000000a6u, 0x0004003du, 0x00000006u, 0x000000a7u, 0x000000a3u, 0x000700edu,
   0x00000006u, 0x000000a9u, 0x00000013u, 0x000000a8u, 0x0000000du, 0x000000a7u, 0x0004003du, 0x00000006u,
   0x000000aeu, 0x00000008u, 0x0004003du, 0x00000006u, 0x000000afu, 0x000000a3u, 0x00050041u, 0x00000009u,
   0x000000b1u, 0x000000b0u, 0x0000000du, 0x0004003du, 0x00000006u, 0x000000b2u, 0x000000b1u, 0x00050080u,
   0x00000006u, 0x000000b3u, 0x000000afu, 0x000000b2u, 0x00050041u, 0x00000012u, 0x000000b4u, 0x000000adu,
   0x000000aeu, 0x0003003eu, 0x000000b4u, 0x000000b3u, 0x000400e0u, 0x00000015u, 0x00000015u, 0x00000016u,
   0x0004003du, 0x00000006u, 0x000000b6u, 0x00000013u, 0x0004003du, 0x00000006u, 0x000000b7u, 0x00000008u,
   0x000500c6u, 0x00000006u, 0x000000b8u, 0x000000b7u, 0x000000a8u, 0x00050041u, 0x00000012u, 0x000000b9u,
   0x000000adu, 0x000000b8u, 0x0004003du, 0x00000006u, 0x000000bau, 0x000000b9u, 0x000500c6u, 0x00000006u,
   0x000000bbu, 0x000000b6u, 0x000000bau, 0x0003003eu, 0x000000b5u, 0x000000bbu, 0x0004003du, 0x00000006u,
   0x000000bcu, 0x00000008u, 0x000500aau, 0x0000000eu, 0x000000bdu, 0x000000bcu, 0x0000000du, 0x000300f7u,
   0x000000bfu, 0x00000000u, 0x000400fau, 0x000000bdu, 0x000000beu, 0x000000bfu, 0x000200f8u, 0x000000beu,
   0x0004003du, 0x000000c0u, 0x000000c3u, 0x000000c2u, 0x0004003du, 0x00000018u, 0x000000c4u, 0x0000001au,
   0x0004003du, 0x00000006u, 0x000000c5u, 0x000000b5u, 0x0004007cu, 0x00000022u, 0x000000c6u, 0x000000c5u,
   0x0004003du, 0x00000022u, 0x000000c7u, 0x0000009cu, 0x00050041u, 0x00000097u, 0x000000c8u, 0x0000002fu,
   0x00000015u, 0x0004003du, 0x00000022u, 0x000000c9u, 0x000000c8u, 0x00070050u, 0x0000002du, 0x000000cau,
   0x000000c6u, 0x000000c7u, 0x000000c9u, 0x00000090u, 0x00040063u, 0x000000c3u, 0x000000c4u, 0x000000cau,
   0x00050041u, 0x00000009u, 0x000000cfu, 0x000000b0u, 0x0000000du, 0x0004003du, 0x00000006u, 0x000000d0u,
   0x000000cfu, 0x0004003du, 0x00000006u, 0x000000d1u, 0x000000b5u, 0x00060041u, 0x000000d2u, 0x000000d3u,
   0x000000ceu, 0x00000035u, 0x000000d0u, 0x0003003eu, 0x000000d3u, 0x000000d1u, 0x000200f9u, 0x000000bfu,
   0x000200f8u, 0x000000bfu, 0x000100fdu, 0x00010038u,
};
static const uint32_t cs_high512_spv[604] = {
   0x07230203u, 0x00010300u, 0x0008000bu, 0x00000057u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
   0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
   0x0007000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000au, 0x0000004fu, 0x00060010u,
   0x00000004u, 0x00000011u, 0x00000010u, 0x00000010u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u,
   0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x0064696cu, 0x00080005u,
   0x0000000au, 0x4c5f6c67u, 0x6c61636fu, 0x6f766e49u, 0x69746163u, 0x6e496e6fu, 0x00786564u, 0x00050005u,
   0x00000013u, 0x696d5f73u, 0x65645f6eu, 0x00687470u, 0x00030005u, 0x0000001au, 0x00636361u, 0x00030005u,
   0x0000001bu, 0x00003055u, 0x00040006u, 0x0000001bu, 0x00000000u, 0x00000076u, 0x00030005u, 0x0000001fu,
   0x00003075u, 0x00030005u, 0x00000026u, 0x00003155u, 0x00040006u, 0x00000026u, 0x00000000u, 0x00000076u,
   0x00030005u, 0x00000029u, 0x00003175u, 0x00030005u, 0x0000002du, 0x00003255u, 0x00040006u, 0x0000002du,
   0x00000000u, 0x00000076u, 0x00030005u, 0x00000030u, 0x00003275u, 0x00030005u, 0x00000034u, 0x00003355u,
   0x00040006u, 0x00000034u, 0x00000000u, 0x00000076u, 0x00030005u, 0x00000038u, 0x00003375u, 0x00030005u,
   0x0000003du, 0x00000071u, 0x00040005u, 0x0000004au, 0x4274754fu, 0x00006675u, 0x00050006u, 0x0000004au,
   0x00000000u, 0x61746164u, 0x00000000u, 0x00040005u, 0x0000004cu, 0x5f74756fu, 0x00667562u, 0x00060005u,
   0x0000004fu, 0x575f6c67u, 0x476b726fu, 0x70756f72u, 0x00004449u, 0x00040047u, 0x0000000au, 0x0000000bu,
   0x0000001du, 0x00030047u, 0x0000001bu, 0x00000002u, 0x00050048u, 0x0000001bu, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00040047u, 0x0000001fu, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000001fu, 0x00000022u,
   0x00000000u, 0x00030047u, 0x00000026u, 0x00000002u, 0x00050048u, 0x00000026u, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00040047u, 0x00000029u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000029u, 0x00000022u,
   0x00000001u, 0x00030047u, 0x0000002du, 0x00000002u, 0x00050048u, 0x0000002du, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00040047u, 0x00000030u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000030u, 0x00000022u,
   0x00000002u, 0x00030047u, 0x00000034u, 0x00000002u, 0x00050048u, 0x00000034u, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00040047u, 0x00000038u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000038u, 0x00000022u,
   0x00000003u, 0x00040047u, 0x00000049u, 0x00000006u, 0x00000004u, 0x00030047u, 0x0000004au, 0x00000002u,
   0x00040048u, 0x0000004au, 0x00000000u, 0x00000019u, 0x00050048u, 0x0000004au, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00030047u, 0x0000004cu, 0x00000019u, 0x00040047u, 0x0000004cu, 0x00000021u, 0x00000001u,
   0x00040047u, 0x0000004cu, 0x00000022u, 0x00000003u, 0x00040047u, 0x0000004fu, 0x0000000bu, 0x0000001au,
   0x00040047u, 0x00000056u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
   0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u,
   0x00000006u, 0x00040020u, 0x00000009u, 0x00000001u, 0x00000006u, 0x0004003bu, 0x00000009u, 0x0000000au,
   0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000du, 0x00000000u, 0x00020014u, 0x0000000eu, 0x00040020u,
   0x00000012u, 0x00000004u, 0x00000006u, 0x0004003bu, 0x00000012u, 0x00000013u, 0x00000004u, 0x0004002bu,
   0x00000006u, 0x00000014u, 0x7f7fffffu, 0x0004002bu, 0x00000006u, 0x00000015u, 0x00000002u, 0x0004002bu,
   0x00000006u, 0x00000016u, 0x00000108u, 0x00030016u, 0x00000017u, 0x00000020u, 0x00040017u, 0x00000018u,
   0x00000017u, 0x00000004u, 0x00040020u, 0x00000019u, 0x00000007u, 0x00000018u, 0x0003001eu, 0x0000001bu,
   0x00000018u, 0x0004002bu, 0x00000006u, 0x0000001cu, 0x0000001eu, 0x0004001cu, 0x0000001du, 0x0000001bu,
   0x0000001cu, 0x00040020u, 0x0000001eu, 0x00000002u, 0x0000001du, 0x0004003bu, 0x0000001eu, 0x0000001fu,
   0x00000002u, 0x00040015u, 0x00000020u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000020u, 0x00000021u,
   0x0000001du, 0x0004002bu, 0x00000020u, 0x00000022u, 0x00000000u, 0x00040020u, 0x00000023u, 0x00000002u,
   0x00000018u, 0x0003001eu, 0x00000026u, 0x00000018u, 0x0004001cu, 0x00000027u, 0x00000026u, 0x0000001cu,
   0x00040020u, 0x00000028u, 0x00000002u, 0x00000027u, 0x0004003bu, 0x00000028u, 0x00000029u, 0x00000002u,
   0x0003001eu, 0x0000002du, 0x00000018u, 0x0004001cu, 0x0000002eu, 0x0000002du, 0x0000001cu, 0x00040020u,
   0x0000002fu, 0x00000002u, 0x0000002eu, 0x0004003bu, 0x0000002fu, 0x00000030u, 0x00000002u, 0x0003001eu,
   0x00000034u, 0x00000018u, 0x0004002bu, 0x00000006u, 0x00000035u, 0x0000001cu, 0x0004001cu, 0x00000036u,
   0x00000034u, 0x00000035u, 0x00040020u, 0x00000037u, 0x00000002u, 0x00000036u, 0x0004003bu, 0x00000037u,
   0x00000038u, 0x00000002u, 0x0004002bu, 0x00000020u, 0x00000039u, 0x0000001bu, 0x00040020u, 0x0000003eu,
   0x00000007u, 0x00000017u, 0x0004002bu, 0x00000006u, 0x00000043u, 0x00000001u, 0x0003001du, 0x00000049u,
   0x00000006u, 0x0003001eu, 0x0000004au, 0x00000049u, 0x00040020u, 0x0000004bu, 0x0000000cu, 0x0000004au,
   0x0004003bu, 0x0000004bu, 0x0000004cu, 0x0000000cu, 0x00040017u, 0x0000004du, 0x00000006u, 0x00000003u,
   0x00040020u, 0x0000004eu, 0x00000001u, 0x0000004du, 0x0004003bu, 0x0000004eu, 0x0000004fu, 0x00000001u,
   0x00040020u, 0x00000053u, 0x0000000cu, 0x00000006u, 0x0004002bu, 0x00000006u, 0x00000055u, 0x00000010u,
   0x0006002cu, 0x0000004du, 0x00000056u, 0x00000055u, 0x00000055u, 0x00000043u, 0x00050036u, 0x00000002u,
   0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u,
   0x00000007u, 0x0004003bu, 0x00000019u, 0x0000001au, 0x00000007u, 0x0004003bu, 0x00000007u, 0x0000003du,
   0x00000007u, 0x0004003du, 0x00000006u, 0x0000000bu, 0x0000000au, 0x0003003eu, 0x00000008u, 0x0000000bu,
   0x0004003du, 0x00000006u, 0x0000000cu, 0x00000008u, 0x000500aau, 0x0000000eu, 0x0000000fu, 0x0000000cu,
   0x0000000du, 0x000300f7u, 0x00000011u, 0x00000000u, 0x000400fau, 0x0000000fu, 0x00000010u, 0x00000011u,
   0x000200f8u, 0x00000010u, 0x0003003eu, 0x00000013u, 0x00000014u, 0x000200f9u, 0x00000011u, 0x000200f8u,
   0x00000011u, 0x000400e0u, 0x00000015u, 0x00000015u, 0x00000016u, 0x00060041u, 0x00000023u, 0x00000024u,
   0x0000001fu, 0x00000021u, 0x00000022u, 0x0004003du, 0x00000018u, 0x00000025u, 0x00000024u, 0x00060041u,
   0x00000023u, 0x0000002au, 0x00000029u, 0x00000021u, 0x00000022u, 0x0004003du, 0x00000018u, 0x0000002bu,
   0x0000002au, 0x00050081u, 0x00000018u, 0x0000002cu, 0x00000025u, 0x0000002bu, 0x00060041u, 0x00000023u,
   0x00000031u, 0x00000030u, 0x00000021u, 0x00000022u, 0x0004003du, 0x00000018u, 0x00000032u, 0x00000031u,
   0x00050081u, 0x00000018u, 0x00000033u, 0x0000002cu, 0x00000032u, 0x00060041u, 0x00000023u, 0x0000003au,
   0x00000038u, 0x00000039u, 0x00000022u, 0x0004003du, 0x00000018u, 0x0000003bu, 0x0000003au, 0x00050081u,
   0x00000018u, 0x0000003cu, 0x00000033u, 0x0000003bu, 0x0003003eu, 0x0000001au, 0x0000003cu, 0x00050041u,
   0x0000003eu, 0x0000003fu, 0x0000001au, 0x0000000du, 0x0004003du, 0x00000017u, 0x00000040u, 0x0000003fu,
   0x0004007cu, 0x00000006u, 0x00000041u, 0x00000040u, 0x0003003eu, 0x0000003du, 0x00000041u, 0x0004003du,
   0x00000006u, 0x00000042u, 0x0000003du, 0x000700edu, 0x00000006u, 0x00000044u, 0x00000013u, 0x00000043u,
   0x0000000du, 0x00000042u, 0x000400e0u, 0x00000015u, 0x00000015u, 0x00000016u, 0x0004003du, 0x00000006u,
   0x00000045u, 0x00000008u, 0x000500aau, 0x0000000eu, 0x00000046u, 0x00000045u, 0x0000000du, 0x000300f7u,
   0x00000048u, 0x00000000u, 0x000400fau, 0x00000046u, 0x00000047u, 0x00000048u, 0x000200f8u, 0x00000047u,
   0x00050041u, 0x00000009u, 0x00000050u, 0x0000004fu, 0x0000000du, 0x0004003du, 0x00000006u, 0x00000051u,
   0x00000050u, 0x0004003du, 0x00000006u, 0x00000052u, 0x00000013u, 0x00060041u, 0x00000053u, 0x00000054u,
   0x0000004cu, 0x00000022u, 0x00000051u, 0x0003003eu, 0x00000054u, 0x00000052u, 0x000200f9u, 0x00000048u,
   0x000200f8u, 0x00000048u, 0x000100fdu, 0x00010038u,
};
static const uint32_t cs_over512_spv[596] = {
   0x07230203u, 0x00010300u, 0x0008000bu, 0x00000055u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
   0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
   0x0007000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000au, 0x0000004du, 0x00060010u,
   0x00000004u, 0x00000011u, 0x00000010u, 0x00000010u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u,
   0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x0064696cu, 0x00080005u,
   0x0000000au, 0x4c5f6c67u, 0x6c61636fu, 0x6f766e49u, 0x69746163u, 0x6e496e6fu, 0x00786564u, 0x00050005u,
   0x00000013u, 0x696d5f73u, 0x65645f6eu, 0x00687470u, 0x00030005u, 0x0000001au, 0x00636361u, 0x00030005u,
   0x0000001bu, 0x00003055u, 0x00040006u, 0x0000001bu, 0x00000000u, 0x00000076u, 0x00030005u, 0x0000001fu,
   0x00003075u, 0x00030005u, 0x00000025u, 0x00003155u, 0x00040006u, 0x00000025u, 0x00000000u, 0x00000076u,
   0x00030005u, 0x00000028u, 0x00003175u, 0x00030005u, 0x0000002cu, 0x00003255u, 0x00040006u, 0x0000002cu,
   0x00000000u, 0x00000076u, 0x00030005u, 0x0000002fu, 0x00003275u, 0x00030005u, 0x00000033u, 0x00003355u,
   0x00040006u, 0x00000033u, 0x00000000u, 0x00000076u, 0x00030005u, 0x00000037u, 0x00003375u, 0x00030005u,
   0x0000003bu, 0x00000071u, 0x00040005u, 0x00000048u, 0x4274754fu, 0x00006675u, 0x00050006u, 0x00000048u,
   0x00000000u, 0x61746164u, 0x00000000u, 0x00040005u, 0x0000004au, 0x5f74756fu, 0x00667562u, 0x00060005u,
   0x0000004du, 0x575f6c67u, 0x476b726fu, 0x70756f72u, 0x00004449u, 0x00040047u, 0x0000000au, 0x0000000bu,
   0x0000001du, 0x00030047u, 0x0000001bu, 0x00000002u, 0x00050048u, 0x0000001bu, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00040047u, 0x0000001fu, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000001fu, 0x00000022u,
   0x00000000u, 0x00030047u, 0x00000025u, 0x00000002u, 0x00050048u, 0x00000025u, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00040047u, 0x00000028u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000028u, 0x00000022u,
   0x00000001u, 0x00030047u, 0x0000002cu, 0x00000002u, 0x00050048u, 0x0000002cu, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00040047u, 0x0000002fu, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000002fu, 0x00000022u,
   0x00000002u, 0x00030047u, 0x00000033u, 0x00000002u, 0x00050048u, 0x00000033u, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00040047u, 0x00000037u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000037u, 0x00000022u,
   0x00000003u, 0x00040047u, 0x00000047u, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000048u, 0x00000002u,
   0x00040048u, 0x00000048u, 0x00000000u, 0x00000019u, 0x00050048u, 0x00000048u, 0x00000000u, 0x00000023u,
   0x00000000u, 0x00030047u, 0x0000004au, 0x00000019u, 0x00040047u, 0x0000004au, 0x00000021u, 0x00000000u,
   0x00040047u, 0x0000004au, 0x00000022u, 0x00000003u, 0x00040047u, 0x0000004du, 0x0000000bu, 0x0000001au,
   0x00040047u, 0x00000054u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
   0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u,
   0x00000006u, 0x00040020u, 0x00000009u, 0x00000001u, 0x00000006u, 0x0004003bu, 0x00000009u, 0x0000000au,
   0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000du, 0x00000000u, 0x00020014u, 0x0000000eu, 0x00040020u,
   0x00000012u, 0x00000004u, 0x00000006u, 0x0004003bu, 0x00000012u, 0x00000013u, 0x00000004u, 0x0004002bu,
   0x00000006u, 0x00000014u, 0x7f7fffffu, 0x0004002bu, 0x00000006u, 0x00000015u, 0x00000002u, 0x0004002bu,
   0x00000006u, 0x00000016u, 0x00000108u, 0x00030016u, 0x00000017u, 0x00000020u, 0x00040017u, 0x00000018u,
   0x00000017u, 0x00000004u, 0x00040020u, 0x00000019u, 0x00000007u, 0x00000018u, 0x0003001eu, 0x0000001bu,
   0x00000018u, 0x0004002bu, 0x00000006u, 0x0000001cu, 0x00000020u, 0x0004001cu, 0x0000001du, 0x0000001bu,
   0x0000001cu, 0x00040020u, 0x0000001eu, 0x00000002u, 0x0000001du, 0x0004003bu, 0x0000001eu, 0x0000001fu,
   0x00000002u, 0x00040015u, 0x00000020u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000020u, 0x00000021u,
   0x00000000u, 0x00040020u, 0x00000022u, 0x00000002u, 0x00000018u, 0x0003001eu, 0x00000025u, 0x00000018u,
   0x0004001cu, 0x00000026u, 0x00000025u, 0x0000001cu, 0x00040020u, 0x00000027u, 0x00000002u, 0x00000026u,
   0x0004003bu, 0x00000027u, 0x00000028u, 0x00000002u, 0x0003001eu, 0x0000002cu, 0x00000018u, 0x0004001cu,
   0x0000002du, 0x0000002cu, 0x0000001cu, 0x00040020u, 0x0000002eu, 0x00000002u, 0x0000002du, 0x0004003bu,
   0x0000002eu, 0x0000002fu, 0x00000002u, 0x0003001eu, 0x00000033u, 0x00000018u, 0x0004002bu, 0x00000006u,
   0x00000034u, 0x0000001fu, 0x0004001cu, 0x00000035u, 0x00000033u, 0x00000034u, 0x00040020u, 0x00000036u,
   0x00000002u, 0x00000035u, 0x0004003bu, 0x00000036u, 0x00000037u, 0x00000002u, 0x00040020u, 0x0000003cu,
   0x00000007u, 0x00000017u, 0x0004002bu, 0x00000006u, 0x00000041u, 0x00000001u, 0x0003001du, 0x00000047u,
   0x00000006u, 0x0003001eu, 0x00000048u, 0x00000047u, 0x00040020u, 0x00000049u, 0x0000000cu, 0x00000048u,
   0x0004003bu, 0x00000049u, 0x0000004au, 0x0000000cu, 0x00040017u, 0x0000004bu, 0x00000006u, 0x00000003u,
   0x00040020u, 0x0000004cu, 0x00000001u, 0x0000004bu, 0x0004003bu, 0x0000004cu, 0x0000004du, 0x00000001u,
   0x00040020u, 0x00000051u, 0x0000000cu, 0x00000006u, 0x0004002bu, 0x00000006u, 0x00000053u, 0x00000010u,
   0x0006002cu, 0x0000004bu, 0x00000054u, 0x00000053u, 0x00000053u, 0x00000041u, 0x00050036u, 0x00000002u,
   0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u,
   0x00000007u, 0x0004003bu, 0x00000019u, 0x0000001au, 0x00000007u, 0x0004003bu, 0x00000007u, 0x0000003bu,
   0x00000007u, 0x0004003du, 0x00000006u, 0x0000000bu, 0x0000000au, 0x0003003eu, 0x00000008u, 0x0000000bu,
   0x0004003du, 0x00000006u, 0x0000000cu, 0x00000008u, 0x000500aau, 0x0000000eu, 0x0000000fu, 0x0000000cu,
   0x0000000du, 0x000300f7u, 0x00000011u, 0x00000000u, 0x000400fau, 0x0000000fu, 0x00000010u, 0x00000011u,
   0x000200f8u, 0x00000010u, 0x0003003eu, 0x00000013u, 0x00000014u, 0x000200f9u, 0x00000011u, 0x000200f8u,
   0x00000011u, 0x000400e0u, 0x00000015u, 0x00000015u, 0x00000016u, 0x00060041u, 0x00000022u, 0x00000023u,
   0x0000001fu, 0x00000021u, 0x00000021u, 0x0004003du, 0x00000018u, 0x00000024u, 0x00000023u, 0x00060041u,
   0x00000022u, 0x00000029u, 0x00000028u, 0x00000021u, 0x00000021u, 0x0004003du, 0x00000018u, 0x0000002au,
   0x00000029u, 0x00050081u, 0x00000018u, 0x0000002bu, 0x00000024u, 0x0000002au, 0x00060041u, 0x00000022u,
   0x00000030u, 0x0000002fu, 0x00000021u, 0x00000021u, 0x0004003du, 0x00000018u, 0x00000031u, 0x00000030u,
   0x00050081u, 0x00000018u, 0x00000032u, 0x0000002bu, 0x00000031u, 0x00060041u, 0x00000022u, 0x00000038u,
   0x00000037u, 0x00000021u, 0x00000021u, 0x0004003du, 0x00000018u, 0x00000039u, 0x00000038u, 0x00050081u,
   0x00000018u, 0x0000003au, 0x00000032u, 0x00000039u, 0x0003003eu, 0x0000001au, 0x0000003au, 0x00050041u,
   0x0000003cu, 0x0000003du, 0x0000001au, 0x0000000du, 0x0004003du, 0x00000017u, 0x0000003eu, 0x0000003du,
   0x0004007cu, 0x00000006u, 0x0000003fu, 0x0000003eu, 0x0003003eu, 0x0000003bu, 0x0000003fu, 0x0004003du,
   0x00000006u, 0x00000040u, 0x0000003bu, 0x000700edu, 0x00000006u, 0x00000042u, 0x00000013u, 0x00000041u,
   0x0000000du, 0x00000040u, 0x000400e0u, 0x00000015u, 0x00000015u, 0x00000016u, 0x0004003du, 0x00000006u,
   0x00000043u, 0x00000008u, 0x000500aau, 0x0000000eu, 0x00000044u, 0x00000043u, 0x0000000du, 0x000300f7u,
   0x00000046u, 0x00000000u, 0x000400fau, 0x00000044u, 0x00000045u, 0x00000046u, 0x000200f8u, 0x00000045u,
   0x00050041u, 0x00000009u, 0x0000004eu, 0x0000004du, 0x0000000du, 0x0004003du, 0x00000006u, 0x0000004fu,
   0x0000004eu, 0x0004003du, 0x00000006u, 0x00000050u, 0x00000013u, 0x00060041u, 0x00000051u, 0x00000052u,
   0x0000004au, 0x00000021u, 0x0000004fu, 0x0003003eu, 0x00000052u, 0x00000050u, 0x000200f9u, 0x00000046u,
   0x000200f8u, 0x00000046u, 0x000100fdu, 0x00010038u,
};

static uint64_t get_compute_usc_shareds(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                        VkDevice device, VkPipeline pipe)
{
   LOAD_DEV(vkGetPipelineExecutablePropertiesKHR);
   LOAD_DEV(vkGetPipelineExecutableStatisticsKHR);

   const VkPipelineInfoKHR pinfo = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
      .pipeline = pipe,
   };
   uint32_t exe_count = 0U;
   assert(p_vkGetPipelineExecutablePropertiesKHR(device, &pinfo, &exe_count, NULL) == VK_SUCCESS);
   assert(exe_count >= 1U);

   const VkPipelineExecutableInfoKHR einfo = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
      .pipeline = pipe,
      .executableIndex = 0U,
   };
   uint32_t stat_count = 0U;
   assert(p_vkGetPipelineExecutableStatisticsKHR(device, &einfo, &stat_count, NULL) == VK_SUCCESS);
   assert(stat_count > 0U);
   VkPipelineExecutableStatisticKHR *stats = calloc(stat_count, sizeof(*stats));
   assert(stats != NULL);
   assert(p_vkGetPipelineExecutableStatisticsKHR(device, &einfo, &stat_count, stats) == VK_SUCCESS);
   uint64_t shareds = 0U;
   bool found = false;
   for (uint32_t i = 0U; i < stat_count; i++) {
      if (strcmp(stats[i].name, "USC Shareds") == 0) {
         shareds = stats[i].value.u64;
         found = true;
         break;
      }
   }
   free(stats);
   assert(found);
   return shareds;
}

static void check_storage_mip_address(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                      VkDevice device,
                                      VkDescriptorSet set,
                                      uint32_t binding)
{
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkUpdateDescriptorSets);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkFreeMemory);

   const struct pvr_descriptor_set *drv = pvr_descriptor_set_from_handle(set);
   const struct pvr_descriptor_set_layout_binding *b = &drv->layout->bindings[binding];
   const struct pvr_image_descriptor *shader =
      (const void *)((const uint8_t *)drv->mapping + b->offset);
   assert(drv->tex_state_mapping && b->tex_state_offset != ~0U);
   const struct pvr_image_descriptor *tpu =
      (const void *)((const uint8_t *)drv->tex_state_mapping + b->tex_state_offset);

   for (unsigned volume = 0; volume < 2; volume++) {
      const VkFormat format = volume ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT;
      struct transfer_test_image img = make_test_image(
         p_vkGetDeviceProcAddr, device, format,
         (VkExtent3D){ 32, 16, volume ? 16 : 1 }, 6, volume ? 1 : 4,
         VK_IMAGE_USAGE_STORAGE_BIT);
      const struct pvr_image *image = pvr_image_from_handle(img.image);
      const unsigned layer = volume ? 0 : 1;
      /* Rebind mip zero last to catch stale biases. */
      for (unsigned i = 1; i <= 4; i++) {
         const unsigned mip = i % 4;
         const VkImageViewCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = img.image,
            .viewType = volume ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D_ARRAY,
            .format = format,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, layer, volume ? 1 : 2 },
         };
         VkDescriptorImageInfo info = { .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
         assert(p_vkCreateImageView(device, &ci, NULL, &info.imageView) == VK_SUCCESS);
         const VkWriteDescriptorSet write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = binding, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &info,
         };
         p_vkUpdateDescriptorSets(device, 1, &write, 0, NULL);
         const uint32_t offset = image->planes[0].mip_levels[mip].offset;
         assert((offset != 0) == (mip != 0));
         assert(shader->words[1] == tpu->words[1] + offset);
         assert(shader->meta[PVR_VOLCANIC_STORAGE_MIP_OFFSET] == offset);
         assert(tpu->meta[PVR_VOLCANIC_STORAGE_MIP_OFFSET] == 0);
         uint64_t word;
         memcpy(&word, tpu->meta, sizeof(word));
         const struct VOLCANIC_TEXSTATE_IMAGE_WORD2 state =
            pvr_csb_unpack(&word, TEXSTATE_IMAGE_WORD2);
         assert(state.baselevel == mip);
         p_vkDestroyImageView(device, info.imageView, NULL);
      }
      p_vkUnmapMemory(device, img.memory);
      p_vkDestroyImage(device, img.image, NULL);
      p_vkFreeMemory(device, img.memory, NULL);
   }
}

static int run_cs_shareds_over_128_and_512(const char *bvnc)
{
   assert(setenv("PVR_SHIM_DEVICE_BVNC", bvnc, 1) == 0);
   assert(unsetenv("PVR_DEBUG") == 0);
   assert(setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) == 0);

   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "cs_shareds_512",
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };
   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&inst_ci, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pd_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   VkResult res = p_vkEnumeratePhysicalDevices(instance, &pd_count, &pdev);
   assert((res == VK_SUCCESS || res == VK_INCOMPLETE) && pdev != VK_NULL_HANDLE);

   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0U,
      .queueCount = 1U,
      .pQueuePriorities = &qprio,
   };
   const char *exts[] = { VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME };
   const VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exe_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
      .pipelineExecutableInfo = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &exe_feat,
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){ .robustBufferAccess = VK_TRUE },
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(exts),
      .ppEnabledExtensionNames = exts,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dci, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkGetDeviceQueue);
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkCreateSampler);
   LOAD_DEV(vkDestroySampler);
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
   LOAD_DEV(vkCmdPushConstants);
   LOAD_DEV(vkCmdDispatch);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   VkQueue queue = VK_NULL_HANDLE;
   p_vkGetDeviceQueue(device, 0U, 0U, &queue);

   VkBuffer buf = VK_NULL_HANDLE;
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4096U,
      .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   assert(p_vkCreateBuffer(device, &bci, NULL, &buf) == VK_SUCCESS);
   VkMemoryRequirements breq;
   p_vkGetBufferMemoryRequirements(device, buf, &breq);
   VkDeviceMemory bmem = VK_NULL_HANDLE;
   const VkMemoryAllocateInfo bmai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = breq.size,
      .memoryTypeIndex = find_host_visible_mem_type(device, breq.memoryTypeBits),
   };
   assert(p_vkAllocateMemory(device, &bmai, NULL, &bmem) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, buf, bmem, 0U) == VK_SUCCESS);

   const VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
   };
   VkSampler sampler = VK_NULL_HANDLE;
   assert(p_vkCreateSampler(device, &sci, NULL, &sampler) == VK_SUCCESS);

   struct {
      VkImageCreateFlags flags;
      VkFormat format;
      uint32_t layers;
      VkImageUsageFlags usage;
      VkImageViewType view_type;
      VkImage img;
      VkDeviceMemory mem;
      VkImageView view;
   } imgs[5] = {
      { 0U, VK_FORMAT_R16G16B16A16_SFLOAT, 1U,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_VIEW_TYPE_2D },
      { 0U, VK_FORMAT_R32_UINT, 1U, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_VIEW_TYPE_2D },
      { 0U, VK_FORMAT_R16G16B16A16_SFLOAT, 2U, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY },
      { VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, VK_FORMAT_R16G16B16A16_SFLOAT, 6U,
        VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY },
      { 0U, VK_FORMAT_R32_UINT, 3U, VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_VIEW_TYPE_2D_ARRAY },
   };
   for (unsigned i = 0U; i < ARRAY_SIZE(imgs); i++) {
      const VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = imgs[i].flags,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = imgs[i].format,
         .extent = { 16U, 16U, 1U },
         .mipLevels = 1U,
         .arrayLayers = imgs[i].layers,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = imgs[i].usage,
      };
      assert(p_vkCreateImage(device, &ici, NULL, &imgs[i].img) == VK_SUCCESS);
      VkMemoryRequirements ireq;
      p_vkGetImageMemoryRequirements(device, imgs[i].img, &ireq);
      const VkMemoryAllocateInfo imai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = ireq.size,
         .memoryTypeIndex = find_host_visible_mem_type(device, ireq.memoryTypeBits),
      };
      assert(p_vkAllocateMemory(device, &imai, NULL, &imgs[i].mem) == VK_SUCCESS);
      assert(p_vkBindImageMemory(device, imgs[i].img, imgs[i].mem, 0U) == VK_SUCCESS);
      const VkImageViewCreateInfo vci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = imgs[i].img,
         .viewType = imgs[i].view_type,
         .format = imgs[i].format,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, imgs[i].layers },
      };
      assert(p_vkCreateImageView(device, &vci, NULL, &imgs[i].view) == VK_SUCCESS);
   }

   VkCommandPool cpool = VK_NULL_HANDLE;
   const VkCommandPoolCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0U,
   };
   assert(p_vkCreateCommandPool(device, &cp_ci, NULL, &cpool) == VK_SUCCESS);
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   const VkCommandBufferAllocateInfo cb_ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cpool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   };
   assert(p_vkAllocateCommandBuffers(device, &cb_ai, &cmd) == VK_SUCCESS);
   const VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };

   /* Read x and w from 18 UBOs. The dynamic binding must stay on the
    * guarded path, and even a split on every span must fit the PDS program.
    */
   {
      VkDescriptorSetLayoutBinding bindings[19];
      for (unsigned i = 0; i < ARRAY_SIZE(bindings); i++) {
         bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER :
                              i == 1 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC :
                                       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         };
      }
      VkDescriptorSetLayout dsl;
      const VkDescriptorSetLayoutCreateInfo dsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(bindings), .pBindings = bindings,
      };
      assert(p_vkCreateDescriptorSetLayout(device, &dsl_ci, NULL, &dsl) == VK_SUCCESS);
      VkPipelineLayout pl;
      const VkPipelineLayoutCreateInfo pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1, .pSetLayouts = &dsl,
      };
      assert(p_vkCreatePipelineLayout(device, &pl_ci, NULL, &pl) == VK_SUCCESS);
      VkShaderModule sm;
      const VkShaderModuleCreateInfo sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(volcanic_comp_ubo_partial_spans_spv),
         .pCode = volcanic_comp_ubo_partial_spans_spv,
      };
      assert(p_vkCreateShaderModule(device, &sm_ci, NULL, &sm) == VK_SUCCESS);
      VkPipeline pipe;
      const VkComputePipelineCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
         .layout = pl,
      };
      assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, NULL, &pipe) == VK_SUCCESS);
      const struct pvr_volcanic_pipeline *p = pvr_volcanic_pipeline_from_handle(pipe);
      const unsigned spans = p->compute.ubo_sh_span_count;
      const unsigned base = DIV_ROUND_UP(p->compute.usc_base_shareds, 64U);
      const unsigned pool = DIV_ROUND_UP(p->compute.const_pool_count, 64U);
      assert(spans == (PVR_VOLCANIC_MAX_DOUTD_BURSTS - base -
                       DIV_ROUND_UP(PCO_VOLCANIC_MAX_CONST_POOL, 64U) - 1) / 2);
      assert(base + 2 * spans + pool <= PVR_VOLCANIC_MAX_DOUTD_BURSTS);
      for (unsigned i = 0; i < spans; i++) {
         const pco_ubo_sh_span *sp = &p->compute.ubo_sh_spans[i];
         assert(sp->binding > 1 && sp->dword_count == 4);
         assert(sp->sh_start + sp->dword_count <= 512 - PCO_VOLCANIC_CONST_POOL_HEADROOM);
      }

      /* Round-trip populated ubo_sh_spans + const_pool through VkPipelineCache. */
      {
         PFN_vkCreatePipelineCache p_vkCreatePipelineCache =
            (PFN_vkCreatePipelineCache)p_vkGetDeviceProcAddr(device, "vkCreatePipelineCache");
         PFN_vkGetPipelineCacheData p_vkGetPipelineCacheData =
            (PFN_vkGetPipelineCacheData)p_vkGetDeviceProcAddr(device, "vkGetPipelineCacheData");
         PFN_vkDestroyPipelineCache p_vkDestroyPipelineCache =
            (PFN_vkDestroyPipelineCache)p_vkGetDeviceProcAddr(device, "vkDestroyPipelineCache");
         assert(p_vkCreatePipelineCache && p_vkGetPipelineCacheData && p_vkDestroyPipelineCache);
         const VkPipelineCacheCreateInfo cc_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
         };
         VkPipelineCache cold_c = VK_NULL_HANDLE, warm_c = VK_NULL_HANDLE;
         assert(p_vkCreatePipelineCache(device, &cc_ci, NULL, &cold_c) == VK_SUCCESS);
         VkPipeline cp_cold = VK_NULL_HANDLE, cp_warm = VK_NULL_HANDLE;
         assert(p_vkCreateComputePipelines(device, cold_c, 1, &ci, NULL, &cp_cold) == VK_SUCCESS);
         const struct pvr_volcanic_pipeline *pc = pvr_volcanic_pipeline_from_handle(cp_cold);

         size_t csz = 0U;
         assert(p_vkGetPipelineCacheData(device, cold_c, &csz, NULL) == VK_SUCCESS);
         uint8_t *cblob = malloc(csz);
         assert(cblob != NULL);
         assert(p_vkGetPipelineCacheData(device, cold_c, &csz, cblob) == VK_SUCCESS);
         p_vkDestroyPipelineCache(device, cold_c, NULL);

         struct test_cache_entry pvc_e = { 0 };
         assert(test_cache_find_magic(cblob, csz, 0x50564331U, &pvc_e));
         const size_t pvc_off = pvc_e.data_off;
         uint32_t cs_bin_sz = 0U;
         memcpy(&cs_bin_sz, cblob + pvc_off + 8U, 4U);
         const size_t cs_hdr_sz = pvc_e.data_size - cs_bin_sz;
         assert(cs_hdr_sz < 1588U);
         printf("CACHE_SIZE cs_populated: total=%zu B cs_hdr=%zu B (bin=%u spans=%u cpool=%u)\n",
                csz, cs_hdr_sz, cs_bin_sz, pc->compute.ubo_sh_span_count,
                pc->compute.const_pool_count);

         const VkPipelineCacheCreateInfo wc_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .initialDataSize = csz,
            .pInitialData = cblob,
         };
         assert(p_vkCreatePipelineCache(device, &wc_ci, NULL, &warm_c) == VK_SUCCESS);
         VkComputePipelineCreateInfo warm_ci = ci;
         warm_ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
         assert(p_vkCreateComputePipelines(device, warm_c, 1, &warm_ci, NULL, &cp_warm) == VK_SUCCESS);
         const struct pvr_volcanic_pipeline *pw = pvr_volcanic_pipeline_from_handle(cp_warm);
         assert(pw->compute.ubo_sh_span_count == pc->compute.ubo_sh_span_count);
         assert(memcmp(pw->compute.ubo_sh_spans, pc->compute.ubo_sh_spans,
                       pc->compute.ubo_sh_span_count * sizeof(pco_ubo_sh_span)) == 0);
         assert(pw->compute.const_pool_count == pc->compute.const_pool_count);
         assert(pw->compute.const_pool_sh_start == pc->compute.const_pool_sh_start);
         assert(memcmp(pw->compute.const_pool, pc->compute.const_pool,
                       pc->compute.const_pool_count * sizeof(uint32_t)) == 0);
         assert(pw->compute.usc_base_shareds == pc->compute.usc_base_shareds);
         assert(pw->compute.usc_shareds == pc->compute.usc_shareds);
         p_vkDestroyPipeline(device, cp_warm, NULL);
         p_vkDestroyPipeline(device, cp_cold, NULL);
         p_vkDestroyPipelineCache(device, warm_c, NULL);

         /* Truncated inside variable ubo_sh_spans/const_pool payload must miss. */
         if (pc->compute.ubo_sh_span_count > 0U || pc->compute.const_pool_count > 0U) {
            uint8_t *mut = malloc(csz);
            assert(mut != NULL);
            memcpy(mut, cblob, csz);
            const uint32_t trunc_sz = (uint32_t)(cs_hdr_sz - 4U);
            memcpy(mut + pvc_e.data_size_off, &trunc_sz, 4U);
            test_cache_expect_cs_miss(device, p_vkCreatePipelineCache,
                                      p_vkDestroyPipelineCache,
                                      p_vkCreateComputePipelines,
                                      &ci, mut, pvc_off + trunc_sz);
            free(mut);
         }
         free(cblob);
      }

      const VkDescriptorPoolSize sizes[] = {
         { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 },
         { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1 },
         { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 17 },
      };
      const VkDescriptorPoolCreateInfo dp_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
         .poolSizeCount = ARRAY_SIZE(sizes), .pPoolSizes = sizes,
      };
      VkDescriptorPool dp;
      assert(p_vkCreateDescriptorPool(device, &dp_ci, NULL, &dp) == VK_SUCCESS);
      const VkDescriptorSetAllocateInfo ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl,
      };
      VkDescriptorSet set;
      assert(p_vkAllocateDescriptorSets(device, &ai, &set) == VK_SUCCESS);
      const unsigned ranges[] = { 3, 6, 10, 14, 16 };
      for (unsigned r = 0; r < ARRAY_SIZE(ranges); r++) {
         const VkDescriptorBufferInfo ubo = { buf, 256, ranges[r] };
         const VkDescriptorBufferInfo ssbo = { buf, 0, 64 };
         VkWriteDescriptorSet writes[ARRAY_SIZE(bindings)];
         for (unsigned i = 0; i < ARRAY_SIZE(writes); i++) {
            writes[i] = (VkWriteDescriptorSet){
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = set, .dstBinding = i, .descriptorCount = 1,
               .descriptorType = bindings[i].descriptorType,
               .pBufferInfo = i ? &ubo : &ssbo,
            };
         }
         p_vkUpdateDescriptorSets(device, ARRAY_SIZE(writes), writes, 0, NULL);
         assert(p_vkBeginCommandBuffer(cmd, &cbbi) == VK_SUCCESS);
         p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
         const uint32_t dyn = 4096 - 256 - 16;
         p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 1, &dyn);
         /* The second dispatch reuses the code and uploads just the DMA data. */
         p_vkCmdDispatch(cmd, 1, 1, 1);
         p_vkCmdDispatch(cmd, 1, 1, 1);
         assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
         const struct pvr_volcanic_cmd_buffer *cb = pvr_volcanic_cmd_buffer_from_handle(cmd);
         const unsigned valid = ranges[r] / 4;
         const unsigned bursts = base + spans * (valid && valid < 4 ? 2 : 1) + pool;
         assert(cb->shared_load_code_offsets[bursts - 1]);
         const struct pvr_suballoc_bo *bo = cb->shared_pds_upload.bo;
         assert(bo && cb->shared_pds_upload.next_offset >= bursts * 16);
         const uint32_t *dma = (const uint32_t *)((const uint8_t *)bo->bo->bo->map +
            bo->offset + cb->shared_pds_upload.next_offset - bursts * 16);
         const uint64_t sh_va = dma[0] | ((uint64_t)dma[1] << 32);
         const struct pvr_suballoc_bo *regs = cb->shared_regs_upload.bo;
         assert(regs && sh_va >= regs->dev_addr.addr &&
                sh_va - regs->dev_addr.addr + p->compute.usc_shareds * 4 <= regs->size);
         const uint32_t *sh = (const uint32_t *)((const uint8_t *)regs->bo->bo->map +
            regs->offset + (sh_va - regs->dev_addr.addr));
         dma += 4 * base;
         for (unsigned i = 0; i < spans; i++) {
            const unsigned start = p->compute.ubo_sh_spans[i].sh_start;
            if (valid) {
               assert((dma[0] | ((uint64_t)dma[1] << 32)) ==
                      pvr_buffer_from_handle(buf)->dev_addr.addr + ubo.offset);
               assert(((dma[2] >> 13) & 0x1fff) == start && (dma[2] & 0xfff) == valid);
               dma += 4;
            }
            if (valid < 4) {
               assert((dma[0] | ((uint64_t)dma[1] << 32)) == sh_va + (start + valid) * 4);
               assert(((dma[2] >> 13) & 0x1fff) == start + valid && (dma[2] & 0xfff) == 4 - valid);
               for (unsigned j = valid; j < 4; j++)
                  assert(sh[start + j] == 0);
               dma += 4;
            }
         }
      }
      p_vkDestroyDescriptorPool(device, dp, NULL);
      p_vkDestroyPipeline(device, pipe, NULL);
      p_vkDestroyShaderModule(device, sm, NULL);
      p_vkDestroyPipelineLayout(device, pl, NULL);
      p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
   }

   /* Case 1: 16-binding compute shader with >128 shareds, 0x7f7fffff, atomicMin, barrier. */
   {
      VkDescriptorSetLayoutBinding bnds[16];
      for (uint32_t i = 0U; i < 16U; i++) {
         bnds[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorCount = 1U,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         };
         if (i < 2U)
            bnds[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
         else if (i < 4U)
            bnds[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
         else if (i < 14U)
            bnds[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
         else if (i == 14U)
            bnds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
         else
            bnds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      }
      const VkDescriptorSetLayoutCreateInfo dsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(bnds),
         .pBindings = bnds,
      };
      VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
      assert(p_vkCreateDescriptorSetLayout(device, &dsl_ci, NULL, &dsl) == VK_SUCCESS);

      const VkPushConstantRange pcr = {
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .offset = 0U,
         .size = 128U,
      };
      const VkPipelineLayoutCreateInfo pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1U,
         .pSetLayouts = &dsl,
         .pushConstantRangeCount = 1U,
         .pPushConstantRanges = &pcr,
      };
      VkPipelineLayout pl = VK_NULL_HANDLE;
      assert(p_vkCreatePipelineLayout(device, &pl_ci, NULL, &pl) == VK_SUCCESS);

      const VkShaderModuleCreateInfo sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(cs_over128_spv),
         .pCode = cs_over128_spv,
      };
      VkShaderModule sm = VK_NULL_HANDLE;
      assert(p_vkCreateShaderModule(device, &sm_ci, NULL, &sm) == VK_SUCCESS);

      const VkComputePipelineCreateInfo pipe_ci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
         },
         .layout = pl,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1U, &pipe_ci, NULL, &pipe) == VK_SUCCESS);
      uint64_t sh = get_compute_usc_shareds(p_vkGetDeviceProcAddr, device, pipe);
      assert(sh > 128U && sh <= 512U);

      const VkDescriptorPoolSize psizes[] = {
         { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2U },
         { VK_DESCRIPTOR_TYPE_SAMPLER, 2U },
         { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 10U },
         { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1U },
         { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1U },
      };
      const VkDescriptorPoolCreateInfo dp_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1U,
         .poolSizeCount = ARRAY_SIZE(psizes),
         .pPoolSizes = psizes,
      };
      VkDescriptorPool dp = VK_NULL_HANDLE;
      assert(p_vkCreateDescriptorPool(device, &dp_ci, NULL, &dp) == VK_SUCCESS);
      const VkDescriptorSetAllocateInfo ds_ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dp,
         .descriptorSetCount = 1U,
         .pSetLayouts = &dsl,
      };
      VkDescriptorSet ds = VK_NULL_HANDLE;
      assert(p_vkAllocateDescriptorSets(device, &ds_ai, &ds) == VK_SUCCESS);

      check_storage_mip_address(p_vkGetDeviceProcAddr, device, ds, 14U);
      const VkDescriptorBufferInfo dbi = { buf, 0U, 256U };
      const VkDescriptorImageInfo dsmp = { .sampler = sampler };
      VkDescriptorImageInfo dii[11];
      for (unsigned i = 0U; i < 10U; i++) {
         VkImageView v = imgs[0].view;
         if (i == 7U)
            v = imgs[1].view;
         else if (i == 8U)
            v = imgs[2].view;
         else if (i == 9U)
            v = imgs[3].view;
         dii[i] = (VkDescriptorImageInfo){ .imageView = v, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
      }
      dii[10] = (VkDescriptorImageInfo){ .imageView = imgs[4].view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };

      VkWriteDescriptorSet writes[16];
      for (uint32_t i = 0U; i < 16U; i++) {
         writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds,
            .dstBinding = i,
            .descriptorCount = 1U,
            .descriptorType = bnds[i].descriptorType,
         };
         if (i < 2U || i == 15U)
            writes[i].pBufferInfo = &dbi;
         else if (i < 4U)
            writes[i].pImageInfo = &dsmp;
         else
            writes[i].pImageInfo = &dii[i - 4U];
      }
      p_vkUpdateDescriptorSets(device, ARRAY_SIZE(writes), writes, 0U, NULL);

      /* Array atomics need the layer pitch in the shader copy only. */
      const struct pvr_descriptor_set *set = pvr_descriptor_set_from_handle(ds);
      const struct pvr_descriptor_set_layout_binding *storage = &set->layout->bindings[14];
      const struct pvr_image_descriptor *desc =
         (const void *)((const uint8_t *)set->mapping + storage->offset);
      const struct pvr_image *image = pvr_image_from_handle(imgs[4].img);
      assert(image->planes[0].layer_size > 0);
      assert(desc->meta[PCO_VOLCANIC_IMAGE_META_LAYER_SIZE] == image->planes[0].layer_size);
      assert(set->tex_state_mapping && storage->tex_state_offset != ~0U);
      const struct pvr_image_descriptor *tex =
         (const void *)((const uint8_t *)set->tex_state_mapping + storage->tex_state_offset);
      assert(tex->meta[PCO_VOLCANIC_IMAGE_META_LAYER_SIZE] == 0);

      /* Restore the 2D binding used by the dispatch. */
      dii[10].imageView = imgs[0].view;
      p_vkUpdateDescriptorSets(device, 1, &writes[14], 0, NULL);
      assert(desc->meta[PCO_VOLCANIC_IMAGE_META_LAYER_SIZE] == 0);

      uint32_t pc_data[32] = { 0 };
      assert(p_vkBeginCommandBuffer(cmd, &cbbi) == VK_SUCCESS);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0U, 1U, &ds, 0U, NULL);
      p_vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(pc_data), pc_data);
      p_vkCmdDispatch(cmd, 1U, 1U, 1U);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      const VkSubmitInfo sub = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmd,
      };
      assert(p_vkQueueSubmit(queue, 1U, &sub, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

      p_vkDestroyDescriptorPool(device, dp, NULL);
      p_vkDestroyPipeline(device, pipe, NULL);
      p_vkDestroyShaderModule(device, sm, NULL);
      p_vkDestroyPipelineLayout(device, pl, NULL);
      p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
   }

   /* Case 2 & Case 3: high shareds (<=512, 8 DOUTD bursts) succeeds; >512 fails closed. */
   for (unsigned over_cap = 0U; over_cap < 2U; over_cap++) {
      const uint32_t u_cnt = over_cap ? 32U : 30U;
      const uint32_t u3_cnt = over_cap ? 31U : 28U;
      const VkDescriptorSetLayoutBinding b0 = {
         .binding = 0U,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = u_cnt,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      const VkDescriptorSetLayoutBinding b3[2] = {
         { 0U, over_cap ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
           over_cap ? 1U : u3_cnt, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
         { 1U, over_cap ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
           over_cap ? u3_cnt : 1U, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      };
      VkDescriptorSetLayout dsls[4];
      const VkDescriptorSetLayoutCreateInfo dci0 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1U,
         .pBindings = &b0,
      };
      const VkDescriptorSetLayoutCreateInfo dci3 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2U,
         .pBindings = b3,
      };
      for (unsigned s = 0U; s < 3U; s++)
         assert(p_vkCreateDescriptorSetLayout(device, &dci0, NULL, &dsls[s]) == VK_SUCCESS);
      assert(p_vkCreateDescriptorSetLayout(device, &dci3, NULL, &dsls[3]) == VK_SUCCESS);

      const VkPipelineLayoutCreateInfo pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 4U,
         .pSetLayouts = dsls,
      };
      VkPipelineLayout pl = VK_NULL_HANDLE;
      assert(p_vkCreatePipelineLayout(device, &pl_ci, NULL, &pl) == VK_SUCCESS);

      const VkShaderModuleCreateInfo sm_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = over_cap ? sizeof(cs_over512_spv) : sizeof(cs_high512_spv),
         .pCode = over_cap ? cs_over512_spv : cs_high512_spv,
      };
      VkShaderModule sm = VK_NULL_HANDLE;
      assert(p_vkCreateShaderModule(device, &sm_ci, NULL, &sm) == VK_SUCCESS);
      const VkComputePipelineCreateInfo pipe_ci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
         },
         .layout = pl,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1U, &pipe_ci, NULL, &pipe) == VK_SUCCESS);
      uint64_t sh = get_compute_usc_shareds(p_vkGetDeviceProcAddr, device, pipe);
      if (over_cap)
         assert(sh > 512U);
      else
         assert(sh > 448U && sh <= 512U);

      const VkDescriptorPoolSize psizes[2] = {
         { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3U * u_cnt + u3_cnt },
         { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1U },
      };
      const VkDescriptorPoolCreateInfo dp_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 4U,
         .poolSizeCount = 2U,
         .pPoolSizes = psizes,
      };
      VkDescriptorPool dp = VK_NULL_HANDLE;
      assert(p_vkCreateDescriptorPool(device, &dp_ci, NULL, &dp) == VK_SUCCESS);
      VkDescriptorSet sets[4];
      const VkDescriptorSetAllocateInfo ds_ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dp,
         .descriptorSetCount = 4U,
         .pSetLayouts = dsls,
      };
      assert(p_vkAllocateDescriptorSets(device, &ds_ai, sets) == VK_SUCCESS);

      VkDescriptorBufferInfo dbis[32];
      for (unsigned i = 0U; i < 32U; i++)
         dbis[i] = (VkDescriptorBufferInfo){ buf, 0U, 256U };
      VkWriteDescriptorSet writes[5];
      for (unsigned s = 0U; s < 3U; s++) {
         writes[s] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = sets[s],
            .dstBinding = 0U,
            .descriptorCount = u_cnt,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = dbis,
         };
      }
      writes[3] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = sets[3],
         .dstBinding = 0U,
         .descriptorCount = b3[0].descriptorCount,
         .descriptorType = b3[0].descriptorType,
         .pBufferInfo = dbis,
      };
      writes[4] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = sets[3],
         .dstBinding = 1U,
         .descriptorCount = b3[1].descriptorCount,
         .descriptorType = b3[1].descriptorType,
         .pBufferInfo = dbis,
      };
      p_vkUpdateDescriptorSets(device, 5U, writes, 0U, NULL);

      assert(p_vkBeginCommandBuffer(cmd, &cbbi) == VK_SUCCESS);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0U, 4U, sets, 0U, NULL);
      p_vkCmdDispatch(cmd, 1U, 1U, 1U);
      res = p_vkEndCommandBuffer(cmd);
      if (over_cap) {
         assert(res == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      } else {
         assert(res == VK_SUCCESS);
         const VkSubmitInfo sub = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1U,
            .pCommandBuffers = &cmd,
         };
         assert(p_vkQueueSubmit(queue, 1U, &sub, VK_NULL_HANDLE) == VK_SUCCESS);
         assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      }

      p_vkDestroyDescriptorPool(device, dp, NULL);
      p_vkDestroyPipeline(device, pipe, NULL);
      p_vkDestroyShaderModule(device, sm, NULL);
      p_vkDestroyPipelineLayout(device, pl, NULL);
      for (unsigned s = 0U; s < 4U; s++)
         p_vkDestroyDescriptorSetLayout(device, dsls[s], NULL);
   }

   p_vkDestroyCommandPool(device, cpool, NULL);
   for (unsigned i = 0U; i < ARRAY_SIZE(imgs); i++) {
      p_vkDestroyImageView(device, imgs[i].view, NULL);
      p_vkDestroyImage(device, imgs[i].img, NULL);
      p_vkFreeMemory(device, imgs[i].mem, NULL);
   }
   p_vkDestroySampler(device, sampler, NULL);
   p_vkDestroyBuffer(device, buf, NULL);
   p_vkFreeMemory(device, bmem, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);
   return 0;
}

static void check_cs_shareds_over_128_and_512(const char *bvnc)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      int r = run_cs_shareds_over_128_and_512(bvnc);
      fflush(stdout);
      _exit(r);
   }
   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static int run_depth_only_nofs_and_d24s8_swizzle(void)
{
   assert(setenv("PVR_SHIM_DEVICE_BVNC", "70.3.2448.1042", 1) == 0);
   assert(unsetenv("PVR_DEBUG") == 0);
   assert(setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) == 0);

   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "depth_only_nofs_d24s8",
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };
   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&inst_ci, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pd_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   VkResult res = p_vkEnumeratePhysicalDevices(instance, &pd_count, &pdev);
   assert((res == VK_SUCCESS || res == VK_INCOMPLETE) && pdev != VK_NULL_HANDLE);

   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0U,
      .queueCount = 1U,
      .pQueuePriorities = &qprio,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &qci,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dci, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkGetDeviceQueue);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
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
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   assert(pvr_dev->volcanic.fs_nop_pds.pvr_bo != NULL);
   assert(pvr_dev->volcanic.fs_nop_pds.data_offset !=
          pvr_dev->pds_volcanic_doutu_code.code_offset);
   assert((pvr_dev->volcanic.fs_nop_pds_blob[0] != 0U ||
           pvr_dev->volcanic.fs_nop_pds_blob[1] != 0U) &&
          pvr_dev->volcanic.fs_nop_pds_blob[8] == 0xf4001002U);

   VkQueue queue = VK_NULL_HANDLE;
   p_vkGetDeviceQueue(device, 0U, 0U, &queue);

   /* 1. Verify D24_UNORM_S8_UINT and D32_SFLOAT_S8_UINT aspect formats & swizzles. */
   const struct {
      VkFormat format;
      VkImageAspectFlags aspect;
      VkComponentMapping swizzle;
      uint32_t exp_texformat;
      uint32_t exp_swiz[4];
   } view_cases[] = {
      {
         VK_FORMAT_D24_UNORM_S8_UINT,
         VK_IMAGE_ASPECT_DEPTH_BIT,
         { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY },
         VOLCANIC_TEXSTATE_FORMAT_X8U24,
         { VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0, VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO,
           VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO, VOLCANIC_TEXSTATE_SWIZ_SRC_ONE },
      },
      {
         VK_FORMAT_D24_UNORM_S8_UINT,
         VK_IMAGE_ASPECT_STENCIL_BIT,
         { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY },
         VOLCANIC_TEXSTATE_FORMAT_U8X24,
         { VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0, VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO,
           VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO, VOLCANIC_TEXSTATE_SWIZ_SRC_ONE },
      },
      {
         VK_FORMAT_D24_UNORM_S8_UINT,
         VK_IMAGE_ASPECT_DEPTH_BIT,
         { VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
           VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_ZERO },
         VOLCANIC_TEXSTATE_FORMAT_X8U24,
         { VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0, VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO,
           VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO, VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO },
      },
      {
         VK_FORMAT_D32_SFLOAT_S8_UINT,
         VK_IMAGE_ASPECT_DEPTH_BIT,
         { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY },
         VOLCANIC_TEXSTATE_FORMAT_X24X8F32,
         { VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0, VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO,
           VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO, VOLCANIC_TEXSTATE_SWIZ_SRC_ONE },
      },
      {
         VK_FORMAT_D32_SFLOAT_S8_UINT,
         VK_IMAGE_ASPECT_STENCIL_BIT,
         { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY },
         VOLCANIC_TEXSTATE_FORMAT_X24G8X32,
         { VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0, VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO,
           VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO, VOLCANIC_TEXSTATE_SWIZ_SRC_ONE },
      },
   };

   for (unsigned i = 0U; i < ARRAY_SIZE(view_cases); i++) {
      const VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = view_cases[i].format,
         .extent = { 64U, 64U, 1U },
         .mipLevels = 1U,
         .arrayLayers = 1U,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      VkImage img = VK_NULL_HANDLE;
      assert(p_vkCreateImage(device, &ici, NULL, &img) == VK_SUCCESS);
      VkMemoryRequirements mreq;
      p_vkGetImageMemoryRequirements(device, img, &mreq);
      const VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mreq.size,
         .memoryTypeIndex = find_host_visible_mem_type(device, mreq.memoryTypeBits),
      };
      VkDeviceMemory mem = VK_NULL_HANDLE;
      assert(p_vkAllocateMemory(device, &mai, NULL, &mem) == VK_SUCCESS);
      assert(p_vkBindImageMemory(device, img, mem, 0U) == VK_SUCCESS);

      const VkImageViewCreateInfo vci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = view_cases[i].format,
         .components = view_cases[i].swizzle,
         .subresourceRange = { view_cases[i].aspect, 0U, 1U, 0U, 1U },
      };
      VkImageView iv = VK_NULL_HANDLE;
      assert(p_vkCreateImageView(device, &vci, NULL, &iv) == VK_SUCCESS);

      struct pvr_image_view *pvr_iv = pvr_image_view_from_handle(iv);
      struct VOLCANIC_TEXSTATE_IMAGE_WORD0 w0 = pvr_csb_unpack(
         &pvr_iv->image_state[PVR_TEXTURE_STATE_SAMPLE].words[0],
         TEXSTATE_IMAGE_WORD0);
      assert(w0.texformat == view_cases[i].exp_texformat);
      assert(w0.swiz0 == view_cases[i].exp_swiz[0]);
      assert(w0.swiz1 == view_cases[i].exp_swiz[1]);
      assert(w0.swiz2 == view_cases[i].exp_swiz[2]);
      assert(w0.swiz3 == view_cases[i].exp_swiz[3]);

      p_vkDestroyImageView(device, iv, NULL);
      p_vkDestroyImage(device, img, NULL);
      p_vkFreeMemory(device, mem, NULL);
   }

   /* 2. Verify fs == NULL (!has_fs_pds) depth-only and color+depth PSTBL & tag_write_disable. */
   const VkImageCreateInfo d_ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_D24_UNORM_S8_UINT,
      .extent = { 64U, 64U, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage d_img = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &d_ici, NULL, &d_img) == VK_SUCCESS);
   VkMemoryRequirements d_req;
   p_vkGetImageMemoryRequirements(device, d_img, &d_req);
   const VkMemoryAllocateInfo d_mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = d_req.size,
      .memoryTypeIndex = find_host_visible_mem_type(device, d_req.memoryTypeBits),
   };
   VkDeviceMemory d_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &d_mai, NULL, &d_mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, d_img, d_mem, 0U) == VK_SUCCESS);
   const VkImageViewCreateInfo d_vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = d_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_D24_UNORM_S8_UINT,
      .subresourceRange = {
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0U, 1U, 0U, 1U
      },
   };
   VkImageView d_iv = VK_NULL_HANDLE;
   assert(p_vkCreateImageView(device, &d_vci, NULL, &d_iv) == VK_SUCCESS);

   const VkImageCreateInfo c_ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64U, 64U, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   VkImage c_img = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &c_ici, NULL, &c_img) == VK_SUCCESS);
   VkMemoryRequirements c_req;
   p_vkGetImageMemoryRequirements(device, c_img, &c_req);
   const VkMemoryAllocateInfo c_mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = c_req.size,
      .memoryTypeIndex = find_host_visible_mem_type(device, c_req.memoryTypeBits),
   };
   VkDeviceMemory c_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &c_mai, NULL, &c_mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, c_img, c_mem, 0U) == VK_SUCCESS);
   const VkImageViewCreateInfo c_vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = c_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
   };
   VkImageView c_iv = VK_NULL_HANDLE;
   assert(p_vkCreateImageView(device, &c_vci, NULL, &c_iv) == VK_SUCCESS);

   const VkAttachmentDescription ds_att = {
      .format = VK_FORMAT_D24_UNORM_S8_UINT,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkAttachmentReference ds_ref_only = {
      .attachment = 0U,
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
   };
   const VkSubpassDescription sub_donly = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .pDepthStencilAttachment = &ds_ref_only,
   };
   const VkRenderPassCreateInfo rp_donly_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U,
      .pAttachments = &ds_att,
      .subpassCount = 1U,
      .pSubpasses = &sub_donly,
   };
   VkRenderPass rp_donly = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &rp_donly_ci, NULL, &rp_donly) == VK_SUCCESS);
   const VkFramebufferCreateInfo fb_donly_ci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp_donly,
      .attachmentCount = 1U,
      .pAttachments = &d_iv,
      .width = 64U,
      .height = 64U,
      .layers = 1U,
   };
   VkFramebuffer fb_donly = VK_NULL_HANDLE;
   assert(p_vkCreateFramebuffer(device, &fb_donly_ci, NULL, &fb_donly) == VK_SUCCESS);

   const VkAttachmentDescription cd_atts[2] = {
      {
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      },
      ds_att,
   };
   const VkAttachmentReference c_ref = {
      .attachment = 0U,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkAttachmentReference d_ref = {
      .attachment = 1U,
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
   };
   const VkSubpassDescription sub_cd = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U,
      .pColorAttachments = &c_ref,
      .pDepthStencilAttachment = &d_ref,
   };
   const VkRenderPassCreateInfo rp_cd_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2U,
      .pAttachments = cd_atts,
      .subpassCount = 1U,
      .pSubpasses = &sub_cd,
   };
   VkRenderPass rp_cd = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &rp_cd_ci, NULL, &rp_cd) == VK_SUCCESS);
   const VkImageView cd_views[2] = { c_iv, d_iv };
   const VkFramebufferCreateInfo fb_cd_ci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp_cd,
      .attachmentCount = 2U,
      .pAttachments = cd_views,
      .width = 64U,
      .height = 64U,
      .layers = 1U,
   };
   VkFramebuffer fb_cd = VK_NULL_HANDLE;
   assert(p_vkCreateFramebuffer(device, &fb_cd_ci, NULL, &fb_cd) == VK_SUCCESS);

   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VkPipelineLayout pl = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &pl_ci, NULL, &pl) == VK_SUCCESS);

   const VkShaderModuleCreateInfo vs_sm_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(vert_spv),
      .pCode = vert_spv,
   };
   VkShaderModule vs_sm = VK_NULL_HANDLE;
   assert(p_vkCreateShaderModule(device, &vs_sm_ci, NULL, &vs_sm) == VK_SUCCESS);
   const VkShaderModuleCreateInfo fs_sm_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(frag_spv),
      .pCode = frag_spv,
   };
   VkShaderModule fs_sm = VK_NULL_HANDLE;
   assert(p_vkCreateShaderModule(device, &fs_sm_ci, NULL, &fs_sm) == VK_SUCCESS);

   const VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs_sm,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs_sm,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport vp = { 0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f };
   const VkRect2D sc = { { 0, 0 }, { 64U, 64U } };
   const VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1U,
      .pViewports = &vp,
      .scissorCount = 1U,
      .pScissors = &sc,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineDepthStencilStateCreateInfo ds_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      .stencilTestEnable = VK_TRUE,
      .front = {
         .failOp = VK_STENCIL_OP_KEEP,
         .passOp = VK_STENCIL_OP_REPLACE,
         .depthFailOp = VK_STENCIL_OP_KEEP,
         .compareOp = VK_COMPARE_OP_ALWAYS,
         .compareMask = 0xffU,
         .writeMask = 0xffU,
         .reference = 0xa5U,
      },
      .back = {
         .failOp = VK_STENCIL_OP_KEEP,
         .passOp = VK_STENCIL_OP_REPLACE,
         .depthFailOp = VK_STENCIL_OP_KEEP,
         .compareOp = VK_COMPARE_OP_ALWAYS,
         .compareMask = 0xffU,
         .writeMask = 0xffU,
         .reference = 0xa5U,
      },
   };
   const VkPipelineColorBlendAttachmentState cb_att_blend = {
      .blendEnable = VK_TRUE,
      .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
      .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .colorBlendOp = VK_BLEND_OP_ADD,
      .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
      .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
      .alphaBlendOp = VK_BLEND_OP_ADD,
      .colorWriteMask = 0xfU,
   };
   const VkPipelineColorBlendStateCreateInfo cb_donly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
   };
   const VkPipelineColorBlendStateCreateInfo cb_cd = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1U,
      .pAttachments = &cb_att_blend,
   };

   const VkGraphicsPipelineCreateInfo gp_donly_nofs_ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 1U,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds_state,
      .pColorBlendState = &cb_donly,
      .layout = pl,
      .renderPass = rp_donly,
   };
   const VkGraphicsPipelineCreateInfo gp_cd_nofs_ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 1U,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds_state,
      .pColorBlendState = &cb_cd,
      .layout = pl,
      .renderPass = rp_cd,
   };
   const VkGraphicsPipelineCreateInfo gp_cd_withfs_ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2U,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds_state,
      .pColorBlendState = &cb_cd,
      .layout = pl,
      .renderPass = rp_cd,
   };

   VkPipeline pipe_donly_nofs = VK_NULL_HANDLE;
   VkPipeline pipe_cd_nofs = VK_NULL_HANDLE;
   VkPipeline pipe_cd_withfs = VK_NULL_HANDLE;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U,
                                      &gp_donly_nofs_ci, NULL, &pipe_donly_nofs) == VK_SUCCESS);
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U,
                                      &gp_cd_nofs_ci, NULL, &pipe_cd_nofs) == VK_SUCCESS);
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U,
                                      &gp_cd_withfs_ci, NULL, &pipe_cd_withfs) == VK_SUCCESS);

   struct pvr_volcanic_pipeline *p_donly = pvr_volcanic_pipeline_from_handle(pipe_donly_nofs);
   struct pvr_volcanic_pipeline *p_cd_nofs = pvr_volcanic_pipeline_from_handle(pipe_cd_nofs);
   struct pvr_volcanic_pipeline *p_cd_fs = pvr_volcanic_pipeline_from_handle(pipe_cd_withfs);
   assert(p_donly->graphics.fs_pds_primary.pvr_bo == NULL);
   assert(p_cd_nofs->graphics.fs_pds_primary.pvr_bo == NULL);
   assert(p_cd_fs->graphics.fs_pds_primary.pvr_bo != NULL);

   VkCommandPool cpool = VK_NULL_HANDLE;
   const VkCommandPoolCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0U,
   };
   assert(p_vkCreateCommandPool(device, &cp_ci, NULL, &cpool) == VK_SUCCESS);
   const VkCommandBufferAllocateInfo cb_ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cpool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   };
   const VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   const VkClearValue clears[2] = {
      { .color = { .float32 = { 0.2f, 0.4f, 0.6f, 1.0f } } },
      { .depthStencil = { 1.0f, 0U } },
   };

   struct {
      VkRenderPass rp;
      VkFramebuffer fb;
      uint32_t clear_cnt;
      const VkClearValue *clears;
      VkPipeline pipe;
      bool exp_tagwrite_disable;
      uint32_t exp_passtype;
      uint64_t exp_pds_shader_base;
   } draw_cases[] = {
      {
         rp_donly, fb_donly, 1U, &clears[1], pipe_donly_nofs,
         true, VOLCANIC_TA_PASSTYPE_OPAQUE, pvr_dev->volcanic.fs_nop_pds.data_offset,
      },
      {
         rp_cd, fb_cd, 2U, clears, pipe_cd_nofs,
         true, VOLCANIC_TA_PASSTYPE_OPAQUE, pvr_dev->volcanic.fs_nop_pds.data_offset,
      },
      {
         rp_cd, fb_cd, 2U, clears, pipe_cd_withfs,
         false, VOLCANIC_TA_PASSTYPE_TRANSLUCENT, p_cd_fs->graphics.fs_pds_primary.data_offset,
      },
   };

   for (unsigned i = 0U; i < ARRAY_SIZE(draw_cases); i++) {
      VkCommandBuffer cmd = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, &cb_ai, &cmd) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &cbbi) == VK_SUCCESS);
      const VkRenderPassBeginInfo rbi = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = draw_cases[i].rp,
         .framebuffer = draw_cases[i].fb,
         .renderArea = { { 0, 0 }, { 64U, 64U } },
         .clearValueCount = draw_cases[i].clear_cnt,
         .pClearValues = draw_cases[i].clears,
      };
      p_vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_cases[i].pipe);
      p_vkCmdDraw(cmd, 3U, 1U, 0U, 0U);
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

      struct pvr_volcanic_cmd_buffer *drv = pvr_volcanic_cmd_buffer_from_handle(cmd);
      struct pvr_volcanic_sub_cmd *sub =
         list_first_entry(&drv->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY0 pstbl0 =
         pvr_csb_unpack(&sub->last_ps_entry[0], TA_PIXEL_SHADER_TABLE_ENTRY0);
      assert(pstbl0.pds_shader_base.addr == draw_cases[i].exp_pds_shader_base);
      assert(sub->last_fs_pds_blob[8] == 0xf4001002U);
      struct VOLCANIC_TA_STATE_ISPA ispa =
         pvr_csb_unpack(&sub->last_ppp_words[2], TA_STATE_ISPA);
      assert(ispa.tagwritedisable == draw_cases[i].exp_tagwrite_disable);
      assert(ispa.passtype == draw_cases[i].exp_passtype);
      assert(!ispa.dwritedisable);

      const VkSubmitInfo sub_info = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmd,
      };
      assert(p_vkQueueSubmit(queue, 1U, &sub_info, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, cpool, 1U, &cmd);
   }

   p_vkDestroyCommandPool(device, cpool, NULL);
   p_vkDestroyPipeline(device, pipe_donly_nofs, NULL);
   p_vkDestroyPipeline(device, pipe_cd_nofs, NULL);
   p_vkDestroyPipeline(device, pipe_cd_withfs, NULL);
   p_vkDestroyShaderModule(device, fs_sm, NULL);
   p_vkDestroyShaderModule(device, vs_sm, NULL);
   p_vkDestroyPipelineLayout(device, pl, NULL);
   p_vkDestroyFramebuffer(device, fb_cd, NULL);
   p_vkDestroyRenderPass(device, rp_cd, NULL);
   p_vkDestroyFramebuffer(device, fb_donly, NULL);
   p_vkDestroyRenderPass(device, rp_donly, NULL);
   p_vkDestroyImageView(device, c_iv, NULL);
   p_vkDestroyImage(device, c_img, NULL);
   p_vkFreeMemory(device, c_mem, NULL);
   p_vkDestroyImageView(device, d_iv, NULL);
   p_vkDestroyImage(device, d_img, NULL);
   p_vkFreeMemory(device, d_mem, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);
   printf("PASS: depth-only fs==NULL (fs_nop_pds + tag_write_disable) & D24S8/D32S8 aspect swizzle\n");
   return 0;
}

static void check_depth_only_nofs_and_d24s8_swizzle(void)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      int r = run_depth_only_nofs_and_d24s8_swizzle();
      fflush(stdout);
      _exit(r);
   }
   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static int run_csf4_local_id_keeps_wgid(void)
{
   static const uint32_t local_id_only_spv[] = {
      0x07230203, 0x00010500, 0x0008000b, 0x0000001d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
      0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
      0x0007000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000013, 0x00060010,
      0x00000004, 0x00000011, 0x00000008, 0x00000001, 0x00000001, 0x00030003, 0x00000002, 0x000001cc,
      0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000008, 0x00000069, 0x00080005,
      0x0000000b, 0x4c5f6c67, 0x6c61636f, 0x6f766e49, 0x69746163, 0x44496e6f, 0x00000000, 0x00030005,
      0x00000011, 0x0074754f, 0x00040006, 0x00000011, 0x00000000, 0x00000076, 0x00030005, 0x00000013,
      0x00000000, 0x00040047, 0x0000000b, 0x0000000b, 0x0000001b, 0x00040047, 0x00000010, 0x00000006,
      0x00000004, 0x00030047, 0x00000011, 0x00000002, 0x00050048, 0x00000011, 0x00000000, 0x00000023,
      0x00000000, 0x00040047, 0x00000013, 0x00000021, 0x00000000, 0x00040047, 0x00000013, 0x00000022,
      0x00000000, 0x00040047, 0x0000001c, 0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021,
      0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040020, 0x00000007,
      0x00000007, 0x00000006, 0x00040017, 0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000a,
      0x00000001, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x0004002b, 0x00000006,
      0x0000000c, 0x00000000, 0x00040020, 0x0000000d, 0x00000001, 0x00000006, 0x0003001d, 0x00000010,
      0x00000006, 0x0003001e, 0x00000011, 0x00000010, 0x00040020, 0x00000012, 0x0000000c, 0x00000011,
      0x0004003b, 0x00000012, 0x00000013, 0x0000000c, 0x00040015, 0x00000014, 0x00000020, 0x00000001,
      0x0004002b, 0x00000014, 0x00000015, 0x00000000, 0x00040020, 0x00000018, 0x0000000c, 0x00000006,
      0x0004002b, 0x00000006, 0x0000001a, 0x00000008, 0x0004002b, 0x00000006, 0x0000001b, 0x00000001,
      0x0006002c, 0x00000009, 0x0000001c, 0x0000001a, 0x0000001b, 0x0000001b, 0x00050036, 0x00000002,
      0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000007, 0x00000008,
      0x00000007, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006,
      0x0000000f, 0x0000000e, 0x0003003e, 0x00000008, 0x0000000f, 0x0004003d, 0x00000006, 0x00000016,
      0x00000008, 0x0004003d, 0x00000006, 0x00000017, 0x00000008, 0x00060041, 0x00000018, 0x00000019,
      0x00000013, 0x00000015, 0x00000016, 0x0003003e, 0x00000019, 0x00000017, 0x000100fd, 0x00010038,
   };

   assert(setenv("PVR_DEBUG", "cs", 1) == 0);
   assert(setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) == 0);

   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "csf4_local_id_wgid",
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };
   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&inst_ci, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pd_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   assert(p_vkEnumeratePhysicalDevices(instance, &pd_count, &pdev) == VK_SUCCESS);

   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0U,
      .queueCount = 1U,
      .pQueuePriorities = &qprio,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &qci,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dci, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkGetDeviceQueue);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkCreateComputePipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkDestroyDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkUpdateDescriptorSets);
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBindDescriptorSets);
   LOAD_DEV(vkCmdDispatch);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   const VkDescriptorSetLayoutBinding bind = {
      .binding = 0U,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1U,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1U,
      .pBindings = &bind,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   assert(p_vkCreateDescriptorSetLayout(device, &dsl_ci, NULL, &dsl) == VK_SUCCESS);
   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1U,
      .pSetLayouts = &dsl,
   };
   VkPipelineLayout pl = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &pl_ci, NULL, &pl) == VK_SUCCESS);
   const VkShaderModuleCreateInfo sm_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(local_id_only_spv),
      .pCode = local_id_only_spv,
   };
   VkShaderModule sm = VK_NULL_HANDLE;
   assert(p_vkCreateShaderModule(device, &sm_ci, NULL, &sm) == VK_SUCCESS);
   const VkComputePipelineCreateInfo pipe_ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = sm,
         .pName = "main",
      },
      .layout = pl,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1U, &pipe_ci, NULL, &pipe) == VK_SUCCESS);

   const VkBufferCreateInfo buf_ci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 64U,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkBuffer buf = VK_NULL_HANDLE;
   assert(p_vkCreateBuffer(device, &buf_ci, NULL, &buf) == VK_SUCCESS);
   VkMemoryRequirements req;
   p_vkGetBufferMemoryRequirements(device, buf, &req);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = 0U,
   };
   VkDeviceMemory mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &mai, NULL, &mem) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, buf, mem, 0U) == VK_SUCCESS);

   const VkDescriptorPoolSize pool_sz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1U };
   const VkDescriptorPoolCreateInfo dp_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1U,
      .poolSizeCount = 1U,
      .pPoolSizes = &pool_sz,
   };
   VkDescriptorPool dp = VK_NULL_HANDLE;
   assert(p_vkCreateDescriptorPool(device, &dp_ci, NULL, &dp) == VK_SUCCESS);
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dp,
      .descriptorSetCount = 1U,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet ds = VK_NULL_HANDLE;
   assert(p_vkAllocateDescriptorSets(device, &dsai, &ds) == VK_SUCCESS);
   const VkDescriptorBufferInfo dbi = { .buffer = buf, .offset = 0U, .range = 64U };
   const VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = ds,
      .dstBinding = 0U,
      .descriptorCount = 1U,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &dbi,
   };
   p_vkUpdateDescriptorSets(device, 1U, &wds, 0U, NULL);

   const VkCommandPoolCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = 0U,
   };
   VkCommandPool cp = VK_NULL_HANDLE;
   assert(p_vkCreateCommandPool(device, &cp_ci, NULL, &cp) == VK_SUCCESS);
   const VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   };
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, &cbai, &cmd) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
   assert(p_vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0U, 1U, &ds, 0U, NULL);
   p_vkCmdDispatch(cmd, 1U, 1U, 1U);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
   VkQueue queue = VK_NULL_HANDLE;
   p_vkGetDeviceQueue(device, 0U, 0U, &queue);
   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cmd,
   };
   assert(p_vkQueueSubmit(queue, 1U, &si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   p_vkDestroyCommandPool(device, cp, NULL);
   p_vkDestroyDescriptorPool(device, dp, NULL);
   p_vkFreeMemory(device, mem, NULL);
   p_vkDestroyBuffer(device, buf, NULL);
   p_vkDestroyPipeline(device, pipe, NULL);
   p_vkDestroyShaderModule(device, sm, NULL);
   p_vkDestroyPipelineLayout(device, pl, NULL);
   p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);
   return 0;
}

static void check_csf4_local_id_keeps_wgid(const char *bvnc, bool expect_wgid)
{
   int pipefd[2];
   assert(pipe(pipefd) == 0);
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      close(pipefd[0]);
      assert(dup2(pipefd[1], STDERR_FILENO) >= 0);
      close(pipefd[1]);
      assert(setenv("PVR_SHIM_DEVICE_BVNC", bvnc, 1) == 0);
      assert(setenv("PVR_TEST_CSF4_LOCAL_ID_CHILD", "1", 1) == 0);
      execl("/proc/self/exe", "pvr_volcanic_drm_shim_test", NULL);
      _exit(127);
   }
   close(pipefd[1]);
   char buf[65536];
   size_t total = 0U;
   while (total < sizeof(buf) - 1U) {
      ssize_t n = read(pipefd[0], buf + total, sizeof(buf) - 1U - total);
      if (n <= 0)
         break;
      total += (size_t)n;
   }
   buf[total] = '\0';
   close(pipefd[0]);
   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
   if (expect_wgid) {
      assert(strstr(buf, "coeffs=3") != NULL);
      assert(strstr(buf, "pds_code: dcb40002 f4001b01 f0002301 f8001002 d2800000") != NULL);
      assert(strstr(buf, "00001001 00700000") != NULL);
   } else {
      assert(strstr(buf, "coeffs=0") != NULL);
      assert(strstr(buf, "pds_code: f0001b01 f8001002 d2800000") != NULL);
      assert(strstr(buf, "00001000 00700000") != NULL);
   }
   printf("PASS: %s local-ID-only compute PDS (%s)\n",
          bvnc, expect_wgid ? "keeps IF1/WGID" : "3-dw local-ID-only");
}

static int
run_tess_gen_dedup_child(const char *bvnc, int write_fd,
                         const uint8_t *init_cache, size_t init_cache_sz,
                         bool warm_only)
{
   assert(setenv("PVR_SHIM_DEVICE_BVNC", bvnc, 1) == 0);
   assert(setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) == 0);
   assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);

   void *vk_lib = dlopen("libvulkan_powervr_mesa.so", RTLD_NOW | RTLD_LOCAL);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vk_icdGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(NULL, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };
   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&ici, NULL, &instance) == VK_SUCCESS);

   PFN_vkDestroyInstance p_vkDestroyInstance =
      (PFN_vkDestroyInstance)p_vkGetInstanceProcAddr(instance, "vkDestroyInstance");
   PFN_vkEnumeratePhysicalDevices p_vkEnumeratePhysicalDevices =
      (PFN_vkEnumeratePhysicalDevices)p_vkGetInstanceProcAddr(instance, "vkEnumeratePhysicalDevices");
   PFN_vkCreateDevice p_vkCreateDevice =
      (PFN_vkCreateDevice)p_vkGetInstanceProcAddr(instance, "vkCreateDevice");
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr =
      (PFN_vkGetDeviceProcAddr)p_vkGetInstanceProcAddr(instance, "vkGetDeviceProcAddr");

   uint32_t pd_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   assert(p_vkEnumeratePhysicalDevices(instance, &pd_count, &pdev) == VK_SUCCESS && pd_count >= 1U);

   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0U,
      .queueCount = 1U,
      .pQueuePriorities = &qprio,
   };
   const VkPhysicalDeviceFeatures features = {
      .tessellationShader = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &qci,
      .pEnabledFeatures = &features,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dci, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkCreatePipelineCache);
   LOAD_DEV(vkDestroyPipelineCache);
   LOAD_DEV(vkGetPipelineCacheData);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);

   static const uint32_t spv_vs[] = {
      0x07230203,0x00010000,0x0008000b,0x0000001f,0x00000000,0x00020011,0x00000001,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x0009000f,0x00000000,0x00000004,0x6e69616d,0x00000000,0x0000000d,0x00000012,0x0000001b,
      0x0000001d,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,
      0x00060005,0x0000000b,0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x0000000b,
      0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,0x0000000b,0x00000001,0x505f6c67,
      0x746e696f,0x657a6953,0x00000000,0x00070006,0x0000000b,0x00000002,0x435f6c67,0x4470696c,
      0x61747369,0x0065636e,0x00070006,0x0000000b,0x00000003,0x435f6c67,0x446c6c75,0x61747369,
      0x0065636e,0x00030005,0x0000000d,0x00000000,0x00030005,0x00000012,0x00736f70,0x00040005,
      0x0000001b,0x6c6f6376,0x00000000,0x00030005,0x0000001d,0x006c6f63,0x00030047,0x0000000b,
      0x00000002,0x00050048,0x0000000b,0x00000000,0x0000000b,0x00000000,0x00050048,0x0000000b,
      0x00000001,0x0000000b,0x00000001,0x00050048,0x0000000b,0x00000002,0x0000000b,0x00000003,
      0x00050048,0x0000000b,0x00000003,0x0000000b,0x00000004,0x00040047,0x00000012,0x0000001e,
      0x00000000,0x00040047,0x0000001b,0x0000001e,0x00000000,0x00040047,0x0000001d,0x0000001e,
      0x00000001,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,0x00000006,
      0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,0x00040015,0x00000008,0x00000020,
      0x00000000,0x0004002b,0x00000008,0x00000009,0x00000001,0x0004001c,0x0000000a,0x00000006,
      0x00000009,0x0006001e,0x0000000b,0x00000007,0x00000006,0x0000000a,0x0000000a,0x00040020,
      0x0000000c,0x00000003,0x0000000b,0x0004003b,0x0000000c,0x0000000d,0x00000003,0x00040015,
      0x0000000e,0x00000020,0x00000001,0x0004002b,0x0000000e,0x0000000f,0x00000000,0x00040017,
      0x00000010,0x00000006,0x00000002,0x00040020,0x00000011,0x00000001,0x00000010,0x0004003b,
      0x00000011,0x00000012,0x00000001,0x0004002b,0x00000006,0x00000014,0x00000000,0x0004002b,
      0x00000006,0x00000015,0x3f800000,0x00040020,0x00000019,0x00000003,0x00000007,0x0004003b,
      0x00000019,0x0000001b,0x00000003,0x00040020,0x0000001c,0x00000001,0x00000007,0x0004003b,
      0x0000001c,0x0000001d,0x00000001,0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,
      0x000200f8,0x00000005,0x0004003d,0x00000010,0x00000013,0x00000012,0x00050051,0x00000006,
      0x00000016,0x00000013,0x00000000,0x00050051,0x00000006,0x00000017,0x00000013,0x00000001,
      0x00070050,0x00000007,0x00000018,0x00000016,0x00000017,0x00000014,0x00000015,0x00050041,
      0x00000019,0x0000001a,0x0000000d,0x0000000f,0x0003003e,0x0000001a,0x00000018,0x0004003d,
      0x00000007,0x0000001e,0x0000001d,0x0003003e,0x0000001b,0x0000001e,0x000100fd,0x00010038
   };
   static const uint32_t spv_tcs_tri[] = {
      0x07230203,0x00010000,0x0008000b,0x00000050,0x00000000,0x00020011,0x00000003,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x000d000f,0x00000001,0x00000004,0x6e69616d,0x00000000,0x0000000f,0x00000012,0x00000019,
      0x00000022,0x00000026,0x00000033,0x00000039,0x0000004c,0x00040010,0x00000004,0x0000001a,
      0x00000003,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,
      0x00060005,0x0000000b,0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x0000000b,
      0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,0x0000000b,0x00000001,0x505f6c67,
      0x746e696f,0x657a6953,0x00000000,0x00070006,0x0000000b,0x00000002,0x435f6c67,0x4470696c,
      0x61747369,0x0065636e,0x00070006,0x0000000b,0x00000003,0x435f6c67,0x446c6c75,0x61747369,
      0x0065636e,0x00040005,0x0000000f,0x6f5f6c67,0x00007475,0x00060005,0x00000012,0x495f6c67,
      0x636f766e,0x6f697461,0x0044496e,0x00060005,0x00000015,0x505f6c67,0x65567265,0x78657472,
      0x00000000,0x00060006,0x00000015,0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,
      0x00000015,0x00000001,0x505f6c67,0x746e696f,0x657a6953,0x00000000,0x00070006,0x00000015,
      0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,0x00070006,0x00000015,0x00000003,
      0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00040005,0x00000019,0x695f6c67,0x0000006e,
      0x00040005,0x00000022,0x635f6374,0x00006c6f,0x00040005,0x00000026,0x6c6f6376,0x00000000,
      0x00040005,0x00000033,0x69745f70,0x0000746e,0x00070005,0x00000039,0x545f6c67,0x4c737365,
      0x6c657665,0x6574754f,0x00000072,0x00030005,0x0000003a,0x00004350,0x00040006,0x0000003a,
      0x00000000,0x006c766c,0x00030005,0x0000003c,0x00006370,0x00070005,0x0000004c,0x545f6c67,
      0x4c737365,0x6c657665,0x656e6e49,0x00000072,0x00030047,0x0000000b,0x00000002,0x00050048,
      0x0000000b,0x00000000,0x0000000b,0x00000000,0x00050048,0x0000000b,0x00000001,0x0000000b,
      0x00000001,0x00050048,0x0000000b,0x00000002,0x0000000b,0x00000003,0x00050048,0x0000000b,
      0x00000003,0x0000000b,0x00000004,0x00040047,0x00000012,0x0000000b,0x00000008,0x00030047,
      0x00000015,0x00000002,0x00050048,0x00000015,0x00000000,0x0000000b,0x00000000,0x00050048,
      0x00000015,0x00000001,0x0000000b,0x00000001,0x00050048,0x00000015,0x00000002,0x0000000b,
      0x00000003,0x00050048,0x00000015,0x00000003,0x0000000b,0x00000004,0x00040047,0x00000022,
      0x0000001e,0x00000000,0x00040047,0x00000026,0x0000001e,0x00000000,0x00030047,0x00000033,
      0x0000000f,0x00040047,0x00000033,0x0000001e,0x00000001,0x00040047,0x00000039,0x0000000b,
      0x0000000b,0x00030047,0x00000039,0x0000000f,0x00030047,0x0000003a,0x00000002,0x00050048,
      0x0000003a,0x00000000,0x00000023,0x00000000,0x00040047,0x0000004c,0x0000000b,0x0000000c,
      0x00030047,0x0000004c,0x0000000f,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,
      0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,0x00040015,
      0x00000008,0x00000020,0x00000000,0x0004002b,0x00000008,0x00000009,0x00000001,0x0004001c,
      0x0000000a,0x00000006,0x00000009,0x0006001e,0x0000000b,0x00000007,0x00000006,0x0000000a,
      0x0000000a,0x0004002b,0x00000008,0x0000000c,0x00000003,0x0004001c,0x0000000d,0x0000000b,
      0x0000000c,0x00040020,0x0000000e,0x00000003,0x0000000d,0x0004003b,0x0000000e,0x0000000f,
      0x00000003,0x00040015,0x00000010,0x00000020,0x00000001,0x00040020,0x00000011,0x00000001,
      0x00000010,0x0004003b,0x00000011,0x00000012,0x00000001,0x0004002b,0x00000010,0x00000014,
      0x00000000,0x0006001e,0x00000015,0x00000007,0x00000006,0x0000000a,0x0000000a,0x0004002b,
      0x00000008,0x00000016,0x00000020,0x0004001c,0x00000017,0x00000015,0x00000016,0x00040020,
      0x00000018,0x00000001,0x00000017,0x0004003b,0x00000018,0x00000019,0x00000001,0x00040020,
      0x0000001b,0x00000001,0x00000007,0x00040020,0x0000001e,0x00000003,0x00000007,0x0004001c,
      0x00000020,0x00000007,0x0000000c,0x00040020,0x00000021,0x00000003,0x00000020,0x0004003b,
      0x00000021,0x00000022,0x00000003,0x0004001c,0x00000024,0x00000007,0x00000016,0x00040020,
      0x00000025,0x00000001,0x00000024,0x0004003b,0x00000025,0x00000026,0x00000001,0x0004002b,
      0x00000008,0x0000002b,0x00000002,0x0004002b,0x00000008,0x0000002c,0x00000004,0x0004002b,
      0x00000008,0x0000002d,0x00000000,0x00020014,0x0000002f,0x0004003b,0x0000001e,0x00000033,
      0x00000003,0x0004002b,0x00000006,0x00000034,0x00000000,0x0004002b,0x00000006,0x00000035,
      0x3e800000,0x0007002c,0x00000007,0x00000036,0x00000034,0x00000035,0x00000034,0x00000034,
      0x0004001c,0x00000037,0x00000006,0x0000002c,0x00040020,0x00000038,0x00000003,0x00000037,
      0x0004003b,0x00000038,0x00000039,0x00000003,0x0003001e,0x0000003a,0x00000006,0x00040020,
      0x0000003b,0x00000009,0x0000003a,0x0004003b,0x0000003b,0x0000003c,0x00000009,0x00040020,
      0x0000003d,0x00000009,0x00000006,0x00040020,0x00000040,0x00000003,0x00000006,0x0004002b,
      0x00000010,0x00000042,0x00000001,0x0004002b,0x00000010,0x00000046,0x00000002,0x0004001c,
      0x0000004a,0x00000006,0x0000002b,0x00040020,0x0000004b,0x00000003,0x0000004a,0x0004003b,
      0x0000004b,0x0000004c,0x00000003,0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,
      0x000200f8,0x00000005,0x0004003d,0x00000010,0x00000013,0x00000012,0x0004003d,0x00000010,
      0x0000001a,0x00000012,0x00060041,0x0000001b,0x0000001c,0x00000019,0x0000001a,0x00000014,
      0x0004003d,0x00000007,0x0000001d,0x0000001c,0x00060041,0x0000001e,0x0000001f,0x0000000f,
      0x00000013,0x00000014,0x0003003e,0x0000001f,0x0000001d,0x0004003d,0x00000010,0x00000023,
      0x00000012,0x0004003d,0x00000010,0x00000027,0x00000012,0x00050041,0x0000001b,0x00000028,
      0x00000026,0x00000027,0x0004003d,0x00000007,0x00000029,0x00000028,0x00050041,0x0000001e,
      0x0000002a,0x00000022,0x00000023,0x0003003e,0x0000002a,0x00000029,0x000400e0,0x0000002b,
      0x0000002c,0x0000002d,0x0004003d,0x00000010,0x0000002e,0x00000012,0x000500aa,0x0000002f,
      0x00000030,0x0000002e,0x00000014,0x000300f7,0x00000032,0x00000000,0x000400fa,0x00000030,
      0x00000031,0x00000032,0x000200f8,0x00000031,0x0003003e,0x00000033,0x00000036,0x00050041,
      0x0000003d,0x0000003e,0x0000003c,0x00000014,0x0004003d,0x00000006,0x0000003f,0x0000003e,
      0x00050041,0x00000040,0x00000041,0x00000039,0x00000014,0x0003003e,0x00000041,0x0000003f,
      0x00050041,0x0000003d,0x00000043,0x0000003c,0x00000014,0x0004003d,0x00000006,0x00000044,
      0x00000043,0x00050041,0x00000040,0x00000045,0x00000039,0x00000042,0x0003003e,0x00000045,
      0x00000044,0x00050041,0x0000003d,0x00000047,0x0000003c,0x00000014,0x0004003d,0x00000006,
      0x00000048,0x00000047,0x00050041,0x00000040,0x00000049,0x00000039,0x00000046,0x0003003e,
      0x00000049,0x00000048,0x00050041,0x0000003d,0x0000004d,0x0000003c,0x00000014,0x0004003d,
      0x00000006,0x0000004e,0x0000004d,0x00050041,0x00000040,0x0000004f,0x0000004c,0x00000014,
      0x0003003e,0x0000004f,0x0000004e,0x000200f9,0x00000032,0x000200f8,0x00000032,0x000100fd,
      0x00010038
   };
   static const uint32_t spv_tcs_quad[] = {
      0x07230203,0x00010000,0x0008000b,0x00000055,0x00000000,0x00020011,0x00000003,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x000d000f,0x00000001,0x00000004,0x6e69616d,0x00000000,0x0000000f,0x00000012,0x00000019,
      0x00000022,0x00000026,0x00000032,0x00000037,0x0000004e,0x00040010,0x00000004,0x0000001a,
      0x00000004,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,
      0x00060005,0x0000000b,0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x0000000b,
      0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,0x0000000b,0x00000001,0x505f6c67,
      0x746e696f,0x657a6953,0x00000000,0x00070006,0x0000000b,0x00000002,0x435f6c67,0x4470696c,
      0x61747369,0x0065636e,0x00070006,0x0000000b,0x00000003,0x435f6c67,0x446c6c75,0x61747369,
      0x0065636e,0x00040005,0x0000000f,0x6f5f6c67,0x00007475,0x00060005,0x00000012,0x495f6c67,
      0x636f766e,0x6f697461,0x0044496e,0x00060005,0x00000015,0x505f6c67,0x65567265,0x78657472,
      0x00000000,0x00060006,0x00000015,0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,
      0x00000015,0x00000001,0x505f6c67,0x746e696f,0x657a6953,0x00000000,0x00070006,0x00000015,
      0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,0x00070006,0x00000015,0x00000003,
      0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00040005,0x00000019,0x695f6c67,0x0000006e,
      0x00040005,0x00000022,0x635f6374,0x00006c6f,0x00040005,0x00000026,0x6c6f6376,0x00000000,
      0x00040005,0x00000032,0x69745f70,0x0000746e,0x00070005,0x00000037,0x545f6c67,0x4c737365,
      0x6c657665,0x6574754f,0x00000072,0x00030005,0x00000038,0x00004350,0x00040006,0x00000038,
      0x00000000,0x006c766c,0x00030005,0x0000003a,0x00006370,0x00070005,0x0000004e,0x545f6c67,
      0x4c737365,0x6c657665,0x656e6e49,0x00000072,0x00030047,0x0000000b,0x00000002,0x00050048,
      0x0000000b,0x00000000,0x0000000b,0x00000000,0x00050048,0x0000000b,0x00000001,0x0000000b,
      0x00000001,0x00050048,0x0000000b,0x00000002,0x0000000b,0x00000003,0x00050048,0x0000000b,
      0x00000003,0x0000000b,0x00000004,0x00040047,0x00000012,0x0000000b,0x00000008,0x00030047,
      0x00000015,0x00000002,0x00050048,0x00000015,0x00000000,0x0000000b,0x00000000,0x00050048,
      0x00000015,0x00000001,0x0000000b,0x00000001,0x00050048,0x00000015,0x00000002,0x0000000b,
      0x00000003,0x00050048,0x00000015,0x00000003,0x0000000b,0x00000004,0x00040047,0x00000022,
      0x0000001e,0x00000000,0x00040047,0x00000026,0x0000001e,0x00000000,0x00030047,0x00000032,
      0x0000000f,0x00040047,0x00000032,0x0000001e,0x00000001,0x00040047,0x00000037,0x0000000b,
      0x0000000b,0x00030047,0x00000037,0x0000000f,0x00030047,0x00000038,0x00000002,0x00050048,
      0x00000038,0x00000000,0x00000023,0x00000000,0x00040047,0x0000004e,0x0000000b,0x0000000c,
      0x00030047,0x0000004e,0x0000000f,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,
      0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,0x00040015,
      0x00000008,0x00000020,0x00000000,0x0004002b,0x00000008,0x00000009,0x00000001,0x0004001c,
      0x0000000a,0x00000006,0x00000009,0x0006001e,0x0000000b,0x00000007,0x00000006,0x0000000a,
      0x0000000a,0x0004002b,0x00000008,0x0000000c,0x00000004,0x0004001c,0x0000000d,0x0000000b,
      0x0000000c,0x00040020,0x0000000e,0x00000003,0x0000000d,0x0004003b,0x0000000e,0x0000000f,
      0x00000003,0x00040015,0x00000010,0x00000020,0x00000001,0x00040020,0x00000011,0x00000001,
      0x00000010,0x0004003b,0x00000011,0x00000012,0x00000001,0x0004002b,0x00000010,0x00000014,
      0x00000000,0x0006001e,0x00000015,0x00000007,0x00000006,0x0000000a,0x0000000a,0x0004002b,
      0x00000008,0x00000016,0x00000020,0x0004001c,0x00000017,0x00000015,0x00000016,0x00040020,
      0x00000018,0x00000001,0x00000017,0x0004003b,0x00000018,0x00000019,0x00000001,0x00040020,
      0x0000001b,0x00000001,0x00000007,0x00040020,0x0000001e,0x00000003,0x00000007,0x0004001c,
      0x00000020,0x00000007,0x0000000c,0x00040020,0x00000021,0x00000003,0x00000020,0x0004003b,
      0x00000021,0x00000022,0x00000003,0x0004001c,0x00000024,0x00000007,0x00000016,0x00040020,
      0x00000025,0x00000001,0x00000024,0x0004003b,0x00000025,0x00000026,0x00000001,0x0004002b,
      0x00000008,0x0000002b,0x00000002,0x0004002b,0x00000008,0x0000002c,0x00000000,0x00020014,
      0x0000002e,0x0004003b,0x0000001e,0x00000032,0x00000003,0x0004002b,0x00000006,0x00000033,
      0x00000000,0x0007002c,0x00000007,0x00000034,0x00000033,0x00000033,0x00000033,0x00000033,
      0x0004001c,0x00000035,0x00000006,0x0000000c,0x00040020,0x00000036,0x00000003,0x00000035,
      0x0004003b,0x00000036,0x00000037,0x00000003,0x0003001e,0x00000038,0x00000006,0x00040020,
      0x00000039,0x00000009,0x00000038,0x0004003b,0x00000039,0x0000003a,0x00000009,0x00040020,
      0x0000003b,0x00000009,0x00000006,0x00040020,0x0000003e,0x00000003,0x00000006,0x0004002b,
      0x00000010,0x00000040,0x00000001,0x0004002b,0x00000010,0x00000044,0x00000002,0x0004002b,
      0x00000010,0x00000048,0x00000003,0x0004001c,0x0000004c,0x00000006,0x0000002b,0x00040020,
      0x0000004d,0x00000003,0x0000004c,0x0004003b,0x0000004d,0x0000004e,0x00000003,0x00050036,
      0x00000002,0x00000004,0x00000000,0x00000003,0x000200f8,0x00000005,0x0004003d,0x00000010,
      0x00000013,0x00000012,0x0004003d,0x00000010,0x0000001a,0x00000012,0x00060041,0x0000001b,
      0x0000001c,0x00000019,0x0000001a,0x00000014,0x0004003d,0x00000007,0x0000001d,0x0000001c,
      0x00060041,0x0000001e,0x0000001f,0x0000000f,0x00000013,0x00000014,0x0003003e,0x0000001f,
      0x0000001d,0x0004003d,0x00000010,0x00000023,0x00000012,0x0004003d,0x00000010,0x00000027,
      0x00000012,0x00050041,0x0000001b,0x00000028,0x00000026,0x00000027,0x0004003d,0x00000007,
      0x00000029,0x00000028,0x00050041,0x0000001e,0x0000002a,0x00000022,0x00000023,0x0003003e,
      0x0000002a,0x00000029,0x000400e0,0x0000002b,0x0000000c,0x0000002c,0x0004003d,0x00000010,
      0x0000002d,0x00000012,0x000500aa,0x0000002e,0x0000002f,0x0000002d,0x00000014,0x000300f7,
      0x00000031,0x00000000,0x000400fa,0x0000002f,0x00000030,0x00000031,0x000200f8,0x00000030,
      0x0003003e,0x00000032,0x00000034,0x00050041,0x0000003b,0x0000003c,0x0000003a,0x00000014,
      0x0004003d,0x00000006,0x0000003d,0x0000003c,0x00050041,0x0000003e,0x0000003f,0x00000037,
      0x00000014,0x0003003e,0x0000003f,0x0000003d,0x00050041,0x0000003b,0x00000041,0x0000003a,
      0x00000014,0x0004003d,0x00000006,0x00000042,0x00000041,0x00050041,0x0000003e,0x00000043,
      0x00000037,0x00000040,0x0003003e,0x00000043,0x00000042,0x00050041,0x0000003b,0x00000045,
      0x0000003a,0x00000014,0x0004003d,0x00000006,0x00000046,0x00000045,0x00050041,0x0000003e,
      0x00000047,0x00000037,0x00000044,0x0003003e,0x00000047,0x00000046,0x00050041,0x0000003b,
      0x00000049,0x0000003a,0x00000014,0x0004003d,0x00000006,0x0000004a,0x00000049,0x00050041,
      0x0000003e,0x0000004b,0x00000037,0x00000048,0x0003003e,0x0000004b,0x0000004a,0x00050041,
      0x0000003b,0x0000004f,0x0000003a,0x00000014,0x0004003d,0x00000006,0x00000050,0x0000004f,
      0x00050041,0x0000003e,0x00000051,0x0000004e,0x00000014,0x0003003e,0x00000051,0x00000050,
      0x00050041,0x0000003b,0x00000052,0x0000003a,0x00000014,0x0004003d,0x00000006,0x00000053,
      0x00000052,0x00050041,0x0000003e,0x00000054,0x0000004e,0x00000040,0x0003003e,0x00000054,
      0x00000053,0x000200f9,0x00000031,0x000200f8,0x00000031,0x000100fd,0x00010038
};
   static const uint32_t spv_tes_tri[] = {
      0x07230203,0x00010000,0x0008000b,0x0000003a,0x00000000,0x00020011,0x00000003,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x000b000f,0x00000002,0x00000004,0x6e69616d,0x00000000,0x0000000d,0x00000012,0x0000001b,
      0x00000031,0x00000034,0x00000037,0x00030010,0x00000004,0x00000016,0x00030010,0x00000004,
      0x00000001,0x00030010,0x00000004,0x00000005,0x00030003,0x00000002,0x000001c2,0x00040005,
      0x00000004,0x6e69616d,0x00000000,0x00060005,0x0000000b,0x505f6c67,0x65567265,0x78657472,
      0x00000000,0x00060006,0x0000000b,0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,
      0x0000000b,0x00000001,0x505f6c67,0x746e696f,0x657a6953,0x00000000,0x00070006,0x0000000b,
      0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,0x00070006,0x0000000b,0x00000003,
      0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00030005,0x0000000d,0x00000000,0x00060005,
      0x00000012,0x545f6c67,0x43737365,0x64726f6f,0x00000000,0x00060005,0x00000017,0x505f6c67,
      0x65567265,0x78657472,0x00000000,0x00060006,0x00000017,0x00000000,0x505f6c67,0x7469736f,
      0x006e6f69,0x00070006,0x00000017,0x00000001,0x505f6c67,0x746e696f,0x657a6953,0x00000000,
      0x00070006,0x00000017,0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,0x00070006,
      0x00000017,0x00000003,0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00040005,0x0000001b,
      0x695f6c67,0x0000006e,0x00040005,0x00000031,0x6f6c6f63,0x00000072,0x00040005,0x00000034,
      0x635f6374,0x00006c6f,0x00040005,0x00000037,0x69745f70,0x0000746e,0x00030047,0x0000000b,
      0x00000002,0x00050048,0x0000000b,0x00000000,0x0000000b,0x00000000,0x00050048,0x0000000b,
      0x00000001,0x0000000b,0x00000001,0x00050048,0x0000000b,0x00000002,0x0000000b,0x00000003,
      0x00050048,0x0000000b,0x00000003,0x0000000b,0x00000004,0x00040047,0x00000012,0x0000000b,
      0x0000000d,0x00030047,0x00000017,0x00000002,0x00050048,0x00000017,0x00000000,0x0000000b,
      0x00000000,0x00050048,0x00000017,0x00000001,0x0000000b,0x00000001,0x00050048,0x00000017,
      0x00000002,0x0000000b,0x00000003,0x00050048,0x00000017,0x00000003,0x0000000b,0x00000004,
      0x00040047,0x00000031,0x0000001e,0x00000000,0x00040047,0x00000034,0x0000001e,0x00000000,
      0x00030047,0x00000037,0x0000000f,0x00040047,0x00000037,0x0000001e,0x00000001,0x00020013,
      0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,0x00000006,0x00000020,0x00040017,
      0x00000007,0x00000006,0x00000004,0x00040015,0x00000008,0x00000020,0x00000000,0x0004002b,
      0x00000008,0x00000009,0x00000001,0x0004001c,0x0000000a,0x00000006,0x00000009,0x0006001e,
      0x0000000b,0x00000007,0x00000006,0x0000000a,0x0000000a,0x00040020,0x0000000c,0x00000003,
      0x0000000b,0x0004003b,0x0000000c,0x0000000d,0x00000003,0x00040015,0x0000000e,0x00000020,
      0x00000001,0x0004002b,0x0000000e,0x0000000f,0x00000000,0x00040017,0x00000010,0x00000006,
      0x00000003,0x00040020,0x00000011,0x00000001,0x00000010,0x0004003b,0x00000011,0x00000012,
      0x00000001,0x0004002b,0x00000008,0x00000013,0x00000000,0x00040020,0x00000014,0x00000001,
      0x00000006,0x0006001e,0x00000017,0x00000007,0x00000006,0x0000000a,0x0000000a,0x0004002b,
      0x00000008,0x00000018,0x00000020,0x0004001c,0x00000019,0x00000017,0x00000018,0x00040020,
      0x0000001a,0x00000001,0x00000019,0x0004003b,0x0000001a,0x0000001b,0x00000001,0x00040020,
      0x0000001c,0x00000001,0x00000007,0x0004002b,0x0000000e,0x00000022,0x00000001,0x0004002b,
      0x00000008,0x00000027,0x00000002,0x0004002b,0x0000000e,0x0000002a,0x00000002,0x00040020,
      0x0000002f,0x00000003,0x00000007,0x0004003b,0x0000002f,0x00000031,0x00000003,0x0004001c,
      0x00000032,0x00000007,0x00000018,0x00040020,0x00000033,0x00000001,0x00000032,0x0004003b,
      0x00000033,0x00000034,0x00000001,0x0004003b,0x0000001c,0x00000037,0x00000001,0x00050036,
      0x00000002,0x00000004,0x00000000,0x00000003,0x000200f8,0x00000005,0x00050041,0x00000014,
      0x00000015,0x00000012,0x00000013,0x0004003d,0x00000006,0x00000016,0x00000015,0x00060041,
      0x0000001c,0x0000001d,0x0000001b,0x0000000f,0x0000000f,0x0004003d,0x00000007,0x0000001e,
      0x0000001d,0x0005008e,0x00000007,0x0000001f,0x0000001e,0x00000016,0x00050041,0x00000014,
      0x00000020,0x00000012,0x00000009,0x0004003d,0x00000006,0x00000021,0x00000020,0x00060041,
      0x0000001c,0x00000023,0x0000001b,0x00000022,0x0000000f,0x0004003d,0x00000007,0x00000024,
      0x00000023,0x0005008e,0x00000007,0x00000025,0x00000024,0x00000021,0x00050081,0x00000007,
      0x00000026,0x0000001f,0x00000025,0x00050041,0x00000014,0x00000028,0x00000012,0x00000027,
      0x0004003d,0x00000006,0x00000029,0x00000028,0x00060041,0x0000001c,0x0000002b,0x0000001b,
      0x0000002a,0x0000000f,0x0004003d,0x00000007,0x0000002c,0x0000002b,0x0005008e,0x00000007,
      0x0000002d,0x0000002c,0x00000029,0x00050081,0x00000007,0x0000002e,0x00000026,0x0000002d,
      0x00050041,0x0000002f,0x00000030,0x0000000d,0x0000000f,0x0003003e,0x00000030,0x0000002e,
      0x00050041,0x0000001c,0x00000035,0x00000034,0x0000000f,0x0004003d,0x00000007,0x00000036,
      0x00000035,0x0004003d,0x00000007,0x00000038,0x00000037,0x00050081,0x00000007,0x00000039,
      0x00000036,0x00000038,0x0003003e,0x00000031,0x00000039,0x000100fd,0x00010038
};
   static const uint32_t spv_tes_quad[] = {
      0x07230203,0x00010000,0x0008000b,0x00000040,0x00000000,0x00020011,0x00000003,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x000b000f,0x00000002,0x00000004,0x6e69616d,0x00000000,0x00000011,0x0000001c,0x00000030,
      0x00000039,0x0000003c,0x0000003f,0x00030010,0x00000004,0x00000018,0x00030010,0x00000004,
      0x00000002,0x00030010,0x00000004,0x00000005,0x00030003,0x00000002,0x000001c2,0x00040005,
      0x00000004,0x6e69616d,0x00000000,0x00030005,0x00000009,0x00000061,0x00060005,0x0000000d,
      0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x0000000d,0x00000000,0x505f6c67,
      0x7469736f,0x006e6f69,0x00070006,0x0000000d,0x00000001,0x505f6c67,0x746e696f,0x657a6953,
      0x00000000,0x00070006,0x0000000d,0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,
      0x00070006,0x0000000d,0x00000003,0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00040005,
      0x00000011,0x695f6c67,0x0000006e,0x00060005,0x0000001c,0x545f6c67,0x43737365,0x64726f6f,
      0x00000000,0x00030005,0x00000023,0x00000062,0x00060005,0x0000002e,0x505f6c67,0x65567265,
      0x78657472,0x00000000,0x00060006,0x0000002e,0x00000000,0x505f6c67,0x7469736f,0x006e6f69,
      0x00070006,0x0000002e,0x00000001,0x505f6c67,0x746e696f,0x657a6953,0x00000000,0x00070006,
      0x0000002e,0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,0x00070006,0x0000002e,
      0x00000003,0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00030005,0x00000030,0x00000000,
      0x00040005,0x00000039,0x6f6c6f63,0x00000072,0x00040005,0x0000003c,0x635f6374,0x00006c6f,
      0x00040005,0x0000003f,0x69745f70,0x0000746e,0x00030047,0x0000000d,0x00000002,0x00050048,
      0x0000000d,0x00000000,0x0000000b,0x00000000,0x00050048,0x0000000d,0x00000001,0x0000000b,
      0x00000001,0x00050048,0x0000000d,0x00000002,0x0000000b,0x00000003,0x00050048,0x0000000d,
      0x00000003,0x0000000b,0x00000004,0x00040047,0x0000001c,0x0000000b,0x0000000d,0x00030047,
      0x0000002e,0x00000002,0x00050048,0x0000002e,0x00000000,0x0000000b,0x00000000,0x00050048,
      0x0000002e,0x00000001,0x0000000b,0x00000001,0x00050048,0x0000002e,0x00000002,0x0000000b,
      0x00000003,0x00050048,0x0000002e,0x00000003,0x0000000b,0x00000004,0x00040047,0x00000039,
      0x0000001e,0x00000000,0x00040047,0x0000003c,0x0000001e,0x00000000,0x00030047,0x0000003f,
      0x0000000f,0x00040047,0x0000003f,0x0000001e,0x00000001,0x00020013,0x00000002,0x00030021,
      0x00000003,0x00000002,0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,
      0x00000004,0x00040020,0x00000008,0x00000007,0x00000007,0x00040015,0x0000000a,0x00000020,
      0x00000000,0x0004002b,0x0000000a,0x0000000b,0x00000001,0x0004001c,0x0000000c,0x00000006,
      0x0000000b,0x0006001e,0x0000000d,0x00000007,0x00000006,0x0000000c,0x0000000c,0x0004002b,
      0x0000000a,0x0000000e,0x00000020,0x0004001c,0x0000000f,0x0000000d,0x0000000e,0x00040020,
      0x00000010,0x00000001,0x0000000f,0x0004003b,0x00000010,0x00000011,0x00000001,0x00040015,
      0x00000012,0x00000020,0x00000001,0x0004002b,0x00000012,0x00000013,0x00000000,0x00040020,
      0x00000014,0x00000001,0x00000007,0x0004002b,0x00000012,0x00000017,0x00000001,0x00040017,
      0x0000001a,0x00000006,0x00000003,0x00040020,0x0000001b,0x00000001,0x0000001a,0x0004003b,
      0x0000001b,0x0000001c,0x00000001,0x0004002b,0x0000000a,0x0000001d,0x00000000,0x00040020,
      0x0000001e,0x00000001,0x00000006,0x0004002b,0x00000012,0x00000024,0x00000003,0x0004002b,
      0x00000012,0x00000027,0x00000002,0x0006001e,0x0000002e,0x00000007,0x00000006,0x0000000c,
      0x0000000c,0x00040020,0x0000002f,0x00000003,0x0000002e,0x0004003b,0x0000002f,0x00000030,
      0x00000003,0x00040020,0x00000037,0x00000003,0x00000007,0x0004003b,0x00000037,0x00000039,
      0x00000003,0x0004001c,0x0000003a,0x00000007,0x0000000e,0x00040020,0x0000003b,0x00000001,
      0x0000003a,0x0004003b,0x0000003b,0x0000003c,0x00000001,0x0004003b,0x00000014,0x0000003f,
      0x00000001,0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,0x000200f8,0x00000005,
      0x0004003b,0x00000008,0x00000009,0x00000007,0x0004003b,0x00000008,0x00000023,0x00000007,
      0x00060041,0x00000014,0x00000015,0x00000011,0x00000013,0x00000013,0x0004003d,0x00000007,
      0x00000016,0x00000015,0x00060041,0x00000014,0x00000018,0x00000011,0x00000017,0x00000013,
      0x0004003d,0x00000007,0x00000019,0x00000018,0x00050041,0x0000001e,0x0000001f,0x0000001c,
      0x0000001d,0x0004003d,0x00000006,0x00000020,0x0000001f,0x00070050,0x00000007,0x00000021,
      0x00000020,0x00000020,0x00000020,0x00000020,0x0008000c,0x00000007,0x00000022,0x00000001,
      0x0000002e,0x00000016,0x00000019,0x00000021,0x0003003e,0x00000009,0x00000022,0x00060041,
      0x00000014,0x00000025,0x00000011,0x00000024,0x00000013,0x0004003d,0x00000007,0x00000026,
      0x00000025,0x00060041,0x00000014,0x00000028,0x00000011,0x00000027,0x00000013,0x0004003d,
      0x00000007,0x00000029,0x00000028,0x00050041,0x0000001e,0x0000002a,0x0000001c,0x0000001d,
      0x0004003d,0x00000006,0x0000002b,0x0000002a,0x00070050,0x00000007,0x0000002c,0x0000002b,
      0x0000002b,0x0000002b,0x0000002b,0x0008000c,0x00000007,0x0000002d,0x00000001,0x0000002e,
      0x00000026,0x00000029,0x0000002c,0x0003003e,0x00000023,0x0000002d,0x0004003d,0x00000007,
      0x00000031,0x00000009,0x0004003d,0x00000007,0x00000032,0x00000023,0x00050041,0x0000001e,
      0x00000033,0x0000001c,0x0000000b,0x0004003d,0x00000006,0x00000034,0x00000033,0x00070050,
      0x00000007,0x00000035,0x00000034,0x00000034,0x00000034,0x00000034,0x0008000c,0x00000007,
      0x00000036,0x00000001,0x0000002e,0x00000031,0x00000032,0x00000035,0x00050041,0x00000037,
      0x00000038,0x00000030,0x00000013,0x0003003e,0x00000038,0x00000036,0x00050041,0x00000014,
      0x0000003d,0x0000003c,0x00000013,0x0004003d,0x00000007,0x0000003e,0x0000003d,0x0003003e,
      0x00000039,0x0000003e,0x000100fd,0x00010038
   };
   static const uint32_t spv_tes_iso[] = {
      0x07230203,0x00010000,0x0008000b,0x00000032,0x00000000,0x00020011,0x00000003,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x000a000f,0x00000002,0x00000004,0x6e69616d,0x00000000,0x0000000d,0x0000001f,0x00000029,
      0x0000002d,0x00000031,0x00030010,0x00000004,0x00000019,0x00030010,0x00000004,0x00000001,
      0x00030010,0x00000004,0x00000005,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,
      0x6e69616d,0x00000000,0x00030005,0x00000008,0x00000078,0x00060005,0x0000000d,0x545f6c67,
      0x43737365,0x64726f6f,0x00000000,0x00030005,0x00000014,0x00000079,0x00060005,0x0000001d,
      0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x0000001d,0x00000000,0x505f6c67,
      0x7469736f,0x006e6f69,0x00070006,0x0000001d,0x00000001,0x505f6c67,0x746e696f,0x657a6953,
      0x00000000,0x00070006,0x0000001d,0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,
      0x00070006,0x0000001d,0x00000003,0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00030005,
      0x0000001f,0x00000000,0x00040005,0x00000029,0x6f6c6f63,0x00000072,0x00040005,0x0000002d,
      0x635f6374,0x00006c6f,0x00040005,0x00000031,0x69745f70,0x0000746e,0x00040047,0x0000000d,
      0x0000000b,0x0000000d,0x00030047,0x0000001d,0x00000002,0x00050048,0x0000001d,0x00000000,
      0x0000000b,0x00000000,0x00050048,0x0000001d,0x00000001,0x0000000b,0x00000001,0x00050048,
      0x0000001d,0x00000002,0x0000000b,0x00000003,0x00050048,0x0000001d,0x00000003,0x0000000b,
      0x00000004,0x00040047,0x00000029,0x0000001e,0x00000000,0x00040047,0x0000002d,0x0000001e,
      0x00000000,0x00030047,0x00000031,0x0000000f,0x00040047,0x00000031,0x0000001e,0x00000001,
      0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,0x00000006,0x00000020,
      0x00040020,0x00000007,0x00000007,0x00000006,0x0004002b,0x00000006,0x00000009,0xbf4ccccd,
      0x0004002b,0x00000006,0x0000000a,0x3f4ccccd,0x00040017,0x0000000b,0x00000006,0x00000003,
      0x00040020,0x0000000c,0x00000001,0x0000000b,0x0004003b,0x0000000c,0x0000000d,0x00000001,
      0x00040015,0x0000000e,0x00000020,0x00000000,0x0004002b,0x0000000e,0x0000000f,0x00000000,
      0x00040020,0x00000010,0x00000001,0x00000006,0x0004002b,0x00000006,0x00000015,0xbf000000,
      0x0004002b,0x00000006,0x00000016,0x3f000000,0x0004002b,0x0000000e,0x00000017,0x00000001,
      0x00040017,0x0000001b,0x00000006,0x00000004,0x0004001c,0x0000001c,0x00000006,0x00000017,
      0x0006001e,0x0000001d,0x0000001b,0x00000006,0x0000001c,0x0000001c,0x00040020,0x0000001e,
      0x00000003,0x0000001d,0x0004003b,0x0000001e,0x0000001f,0x00000003,0x00040015,0x00000020,
      0x00000020,0x00000001,0x0004002b,0x00000020,0x00000021,0x00000000,0x0004002b,0x00000006,
      0x00000024,0x00000000,0x0004002b,0x00000006,0x00000025,0x3f800000,0x00040020,0x00000027,
      0x00000003,0x0000001b,0x0004003b,0x00000027,0x00000029,0x00000003,0x0004002b,0x0000000e,0x0000002a,
      0x00000020,0x0004001c,0x0000002b,0x0000001b,0x0000002a,0x00040020,0x0000002c,0x00000001,0x0000002b,
      0x0004003b,0x0000002c,0x0000002d,0x00000001,0x00040020,0x0000002e,0x00000001,0x0000001b,
      0x0004003b,0x0000002e,0x00000031,0x00000001,0x00050036,0x00000002,0x00000004,0x00000000,
      0x00000003,0x000200f8,0x00000005,0x0004003b,0x00000007,0x00000008,0x00000007,0x0004003b,
      0x00000007,0x00000014,0x00000007,0x00050041,0x00000010,0x00000011,0x0000000d,0x0000000f,
      0x0004003d,0x00000006,0x00000012,0x00000011,0x0008000c,0x00000006,0x00000013,0x00000001,
      0x0000002e,0x00000009,0x0000000a,0x00000012,0x0003003e,0x00000008,0x00000013,0x00050041,
      0x00000010,0x00000018,0x0000000d,0x00000017,0x0004003d,0x00000006,0x00000019,0x00000018,
      0x0008000c,0x00000006,0x0000001a,0x00000001,0x0000002e,0x00000015,0x00000016,0x00000019,
      0x0003003e,0x00000014,0x0000001a,0x0004003d,0x00000006,0x00000022,0x00000008,0x0004003d,
      0x00000006,0x00000023,0x00000014,0x00070050,0x0000001b,0x00000026,0x00000022,0x00000023,
      0x00000024,0x00000025,0x00050041,0x00000027,0x00000028,0x0000001f,0x00000021,0x0003003e,
      0x00000028,0x00000026,0x00050041,0x0000002e,0x0000002f,0x0000002d,0x00000021,0x0004003d,
      0x0000001b,0x00000030,0x0000002f,0x0003003e,0x00000029,0x00000030,0x000100fd,0x00010038
   };
   static const uint32_t spv_fs[] = {
      0x07230203,0x00010000,0x0008000b,0x0000000d,0x00000000,0x00020011,0x00000001,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x0006000f,0x00000004,0x00000004,0x6e69616d,0x00000000,0x00000009,0x00030010,0x00000004,
      0x00000007,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,
      0x00040005,0x00000009,0x74756f43,0x00000000,0x00040047,0x00000009,0x0000001e,0x00000000,
      0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,0x00000006,0x00000020,
      0x00040017,0x00000007,0x00000006,0x00000004,0x00040020,0x00000008,0x00000003,0x00000007,
      0x0004003b,0x00000008,0x00000009,0x00000003,0x0004002b,0x00000006,0x0000000a,0x3f800000,
      0x0004002b,0x00000006,0x0000000b,0x00000000,0x00050036,0x00000002,0x00000004,0x00000000,
      0x00000003,0x000200f8,0x00000005,0x00070050,0x00000007,0x0000000c,0x0000000a,0x0000000b,
      0x0000000b,0x0000000a,0x0003003e,0x00000009,0x0000000c,0x000100fd,0x00010038
   };

   VkShaderModule vsm = VK_NULL_HANDLE, tcs_tri = VK_NULL_HANDLE, tcs_quad = VK_NULL_HANDLE,
                  tes_tri = VK_NULL_HANDLE, tes_quad = VK_NULL_HANDLE, tes_iso = VK_NULL_HANDLE,
                  fsm = VK_NULL_HANDLE;
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_vs), .pCode = spv_vs,
   }, NULL, &vsm) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_tcs_tri), .pCode = spv_tcs_tri,
   }, NULL, &tcs_tri) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_tcs_quad), .pCode = spv_tcs_quad,
   }, NULL, &tcs_quad) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_tes_tri), .pCode = spv_tes_tri,
   }, NULL, &tes_tri) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_tes_quad), .pCode = spv_tes_quad,
   }, NULL, &tes_quad) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_tes_iso), .pCode = spv_tes_iso,
   }, NULL, &tes_iso) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_fs), .pCode = spv_fs,
   }, NULL, &fsm) == VK_SUCCESS);

   const VkAttachmentDescription atts[2] = {
      {
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      },
      {
         .format = VK_FORMAT_D32_SFLOAT,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      },
   };
   const VkAttachmentReference cref = { 0U, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   const VkAttachmentReference dref = { 1U, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
   const VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U,
      .pColorAttachments = &cref,
      .pDepthStencilAttachment = &dref,
   };
   VkRenderPass rp = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2U, .pAttachments = atts,
      .subpassCount = 1U, .pSubpasses = &sub,
   }, NULL, &rp) == VK_SUCCESS);

   const VkPushConstantRange pcr = {
      .stageFlags = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
      .offset = 0U,
      .size = 4U,
   };
   VkPipelineLayout pl = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1U,
      .pPushConstantRanges = &pcr,
   }, NULL, &pl) == VK_SUCCESS);

   VkPipelineCache cache = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineCache(device, &(VkPipelineCacheCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      .initialDataSize = init_cache_sz,
      .pInitialData = init_cache,
   }, NULL, &cache) == VK_SUCCESS);

   const struct {
      const char *name;
      uint32_t domain;
      uint32_t patch_cp;
      uint32_t max_bin_bytes;
      VkShaderModule tcs;
      VkShaderModule tes;
   } domains[3] = {
      { "tri",  0U, 3U, 30000U, tcs_tri,  tes_tri  },
      { "quad", 1U, 4U, 32000U, tcs_quad, tes_quad },
      { "iso",  2U, 3U, 16000U, tcs_tri,  tes_iso  },
   };

   const VkVertexInputBindingDescription vbind = {
      .binding = 0U, .stride = 24U, .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
   };
   const VkVertexInputAttributeDescription vattrs[2] = {
      { .location = 0U, .binding = 0U, .format = VK_FORMAT_R32G32_SFLOAT, .offset = 0U },
      { .location = 1U, .binding = 0U, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 8U },
   };

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   const VkViewport vp = { 0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f };
   const VkRect2D sc = { { 0, 0 }, { 64U, 64U } };
   const VkPipelineColorBlendAttachmentState cb_att = { .colorWriteMask = 0xFU };

   for (unsigned d = 0U; d < 3U; d++) {
      VkPipelineShaderStageCreateInfo stages[4] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vsm, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, .module = domains[d].tcs, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, .module = domains[d].tes, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fsm, .pName = "main" },
      };
      VkPipelineDepthStencilStateCreateInfo ds = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
         .depthTestEnable = VK_TRUE,
         .depthWriteEnable = VK_TRUE,
         .depthCompareOp = VK_COMPARE_OP_LESS,
      };
      VkGraphicsPipelineCreateInfo gp_ci = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .flags = warm_only ? VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT : 0U,
         .stageCount = 4U, .pStages = stages,
         .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1U, .pVertexBindingDescriptions = &vbind,
            .vertexAttributeDescriptionCount = 2U, .pVertexAttributeDescriptions = vattrs,
         },
         .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
         },
         .pTessellationState = &(VkPipelineTessellationStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
            .patchControlPoints = domains[d].patch_cp,
         },
         .pViewportState = &(VkPipelineViewportStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1U, .pViewports = &vp,
            .scissorCount = 1U, .pScissors = &sc,
         },
         .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .lineWidth = 1.0f,
         },
         .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
         },
         .pDepthStencilState = &ds,
         .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1U, .pAttachments = &cb_att,
         },
         .layout = pl, .renderPass = rp,
      };

      VkPipeline p_a = VK_NULL_HANDLE, p_b = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, cache, 1U, &gp_ci, NULL, &p_a) == VK_SUCCESS);
      ds.depthWriteEnable = VK_FALSE;
      assert(p_vkCreateGraphicsPipelines(device, cache, 1U, &gp_ci, NULL, &p_b) == VK_SUCCESS);

      struct pvr_volcanic_pipeline *gen = pvr_dev->volcanic.tess_gen_pipeline[domains[d].domain];
      struct pvr_volcanic_pipeline *da = pvr_volcanic_pipeline_from_handle(p_a);
      struct pvr_volcanic_pipeline *db = pvr_volcanic_pipeline_from_handle(p_b);
      assert(gen != NULL);
      printf("TESS_GEN[%s]: mode=%s binary=%u entry_offset=%u nir=%u temps=%u shareds=%u\n",
             domains[d].name, warm_only ? "warm" : "cold",
             gen->compute.binary_size, gen->compute.entry_offset,
             gen->compute.nir_instr_count, gen->compute.usc_temps,
             gen->compute.usc_shareds);
      assert(gen->layout == NULL);
      assert(gen->compute.entry_offset == 0U);
      assert(gen->compute.binary_size > 0U &&
             gen->compute.binary_size < domains[d].max_bin_bytes);
      assert(da->graphics.tess_gen_pipeline == gen);
      assert(db->graphics.tess_gen_pipeline == gen);

      p_vkDestroyPipeline(device, p_a, NULL);
      assert(pvr_dev->volcanic.tess_gen_pipeline[domains[d].domain] == gen);
      assert(gen->compute.binary_copy != NULL && gen->compute.binary_size > 0U);
      assert(db->graphics.tess_gen_pipeline == gen);
      p_vkDestroyPipeline(device, p_b, NULL);
      assert(pvr_dev->volcanic.tess_gen_pipeline[domains[d].domain] == gen);
      assert(gen->compute.binary_copy != NULL && gen->compute.binary_size > 0U);
   }

   if (write_fd >= 0) {
      size_t blob_sz = 0U;
      assert(p_vkGetPipelineCacheData(device, cache, &blob_sz, NULL) == VK_SUCCESS);
      assert(blob_sz > 0U);
      uint8_t *blob = malloc(blob_sz);
      assert(blob != NULL);
      assert(p_vkGetPipelineCacheData(device, cache, &blob_sz, blob) == VK_SUCCESS);

      struct test_cache_entry entries[16];
      size_t n_entries = test_cache_find_all_magic(blob, blob_sz, 0x50564731U,
                                                   entries, ARRAY_SIZE(entries));
      assert(n_entries >= 3U);
      for (size_t i = 0U; i < n_entries; i++) {
         size_t aux_off = 0U;
         assert(test_cache_find_aux_magic(blob, blob_sz, entries[i].data_off, &aux_off));
         /* Verify PVGA omits PVR_VOLCANIC_GFX_AUX_TESS_GEN (bit 1). */
         uint32_t sub_pipe_mask = 0U, tess_gen_sz = 0U;
         memcpy(&sub_pipe_mask, blob + aux_off + 12U, sizeof(sub_pipe_mask));
         memcpy(&tess_gen_sz, blob + aux_off + 16U + 4U, sizeof(tess_gen_sz));
         assert((sub_pipe_mask & (1U << 1)) == 0U);
         assert(tess_gen_sz == 0U);
      }
      printf("TESS_GEN_CACHE: entries=%zu total_bytes=%zu (no embedded tess_gen)\n",
             n_entries, blob_sz);

      assert(write(write_fd, &blob_sz, sizeof(blob_sz)) == (ssize_t)sizeof(blob_sz));
      size_t written = 0U;
      while (written < blob_sz) {
         ssize_t nw = write(write_fd, blob + written, blob_sz - written);
         assert(nw > 0);
         written += (size_t)nw;
      }
      free(blob);
   }

   p_vkDestroyPipelineCache(device, cache, NULL);
   p_vkDestroyPipelineLayout(device, pl, NULL);
   p_vkDestroyRenderPass(device, rp, NULL);
   p_vkDestroyShaderModule(device, fsm, NULL);
   p_vkDestroyShaderModule(device, tes_iso, NULL);
   p_vkDestroyShaderModule(device, tes_quad, NULL);
   p_vkDestroyShaderModule(device, tes_tri, NULL);
   p_vkDestroyShaderModule(device, tcs_quad, NULL);
   p_vkDestroyShaderModule(device, tcs_tri, NULL);
   p_vkDestroyShaderModule(device, vsm, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);
   return 0;
}

static void
check_tess_gen_dedup_and_sharing(const char *bvnc)
{
   int pfd[2];
   assert(pipe(pfd) == 0);
   pid_t producer = fork();
   assert(producer >= 0);
   if (producer == 0) {
      close(pfd[0]);
      int rc = run_tess_gen_dedup_child(bvnc, pfd[1], NULL, 0U, false);
      close(pfd[1]);
      fflush(stdout);
      _exit(rc);
   }
   close(pfd[1]);

   size_t blob_sz = 0U;
   assert(read(pfd[0], &blob_sz, sizeof(blob_sz)) == (ssize_t)sizeof(blob_sz));
   assert(blob_sz > 128U && blob_sz < 4U * 1024U * 1024U);
   uint8_t *blob = malloc(blob_sz);
   assert(blob != NULL);
   size_t got = 0U;
   while (got < blob_sz) {
      ssize_t nr = read(pfd[0], blob + got, blob_sz - got);
      assert(nr > 0);
      got += (size_t)nr;
   }
   close(pfd[0]);

   int st = 0;
   assert(waitpid(producer, &st, 0) == producer);
   assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);

   pid_t consumer = fork();
   assert(consumer >= 0);
   if (consumer == 0) {
      int rc = run_tess_gen_dedup_child(bvnc, -1, blob, blob_sz, true);
      fflush(stdout);
      _exit(rc);
   }
   assert(waitpid(consumer, &st, 0) == consumer);
   free(blob);
   assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
   printf("PASS: %s tess_gen dedup, device sharing, and warm cache round-trip\n", bvnc);
}

static int run_cs_quad_and_ssc(void)
{
   static const uint32_t cs_sg_quad_ssc_spv[669] = {
      0x07230203u, 0x00010600u, 0x0008000bu, 0x00000062u, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u,
      0x0000003du, 0x00020011u, 0x0000003fu, 0x00020011u, 0x00000040u, 0x00020011u, 0x00000044u, 0x0006000bu,
      0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
      0x000b000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000011u, 0x00000038u,
      0x0000003cu, 0x0000003eu, 0x00000041u, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000080u, 0x00000001u,
      0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x000a0004u, 0x4b5f4c47u, 0x735f5248u, 0x65646168u,
      0x75735f72u, 0x6f726762u, 0x615f7075u, 0x68746972u, 0x6974656du, 0x00000063u, 0x00090004u, 0x4b5f4c47u,
      0x735f5248u, 0x65646168u, 0x75735f72u, 0x6f726762u, 0x625f7075u, 0x6f6c6c61u, 0x00000074u, 0x00090004u,
      0x4b5f4c47u, 0x735f5248u, 0x65646168u, 0x75735f72u, 0x6f726762u, 0x625f7075u, 0x63697361u, 0x00000000u,
      0x00080004u, 0x4b5f4c47u, 0x735f5248u, 0x65646168u, 0x75735f72u, 0x6f726762u, 0x715f7075u, 0x00646175u,
      0x00080004u, 0x4b5f4c47u, 0x735f5248u, 0x65646168u, 0x75735f72u, 0x6f726762u, 0x765f7075u, 0x0065746fu,
      0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x00000069u, 0x00080005u,
      0x0000000bu, 0x475f6c67u, 0x61626f6cu, 0x766e496cu, 0x7461636fu, 0x496e6f69u, 0x00000044u, 0x00030005u,
      0x00000010u, 0x0000006cu, 0x00080005u, 0x00000011u, 0x535f6c67u, 0x72676275u, 0x4970756fu, 0x636f766eu,
      0x6f697461u, 0x0044496eu, 0x00030005u, 0x00000015u, 0x00000062u, 0x00030005u, 0x0000001au, 0x00000065u,
      0x00030005u, 0x0000001eu, 0x00006662u, 0x00030005u, 0x00000022u, 0x00006173u, 0x00030005u, 0x00000028u,
      0x00006871u, 0x00030005u, 0x0000002bu, 0x00007671u, 0x00030005u, 0x0000002eu, 0x00006471u, 0x00030005u,
      0x00000032u, 0x00006271u, 0x00030005u, 0x00000036u, 0x0074754fu, 0x00040006u, 0x00000036u, 0x00000000u,
      0x00000076u, 0x00030005u, 0x00000038u, 0x0000006fu, 0x00060005u, 0x0000003cu, 0x535f6c67u, 0x72676275u,
      0x5370756fu, 0x00657a69u, 0x00060005u, 0x0000003eu, 0x4e5f6c67u, 0x75536d75u, 0x6f726762u, 0x00737075u,
      0x00060005u, 0x00000041u, 0x535f6c67u, 0x72676275u, 0x4970756fu, 0x00000044u, 0x00040047u, 0x0000000bu,
      0x0000000bu, 0x0000001cu, 0x00030047u, 0x00000011u, 0x00000000u, 0x00040047u, 0x00000011u, 0x0000000bu,
      0x00000029u, 0x00030047u, 0x00000012u, 0x00000000u, 0x00040047u, 0x00000035u, 0x00000006u, 0x00000004u,
      0x00030047u, 0x00000036u, 0x00000002u, 0x00050048u, 0x00000036u, 0x00000000u, 0x00000023u, 0x00000000u,
      0x00040047u, 0x00000038u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000038u, 0x00000022u, 0x00000000u,
      0x00030047u, 0x0000003cu, 0x00000000u, 0x00040047u, 0x0000003cu, 0x0000000bu, 0x00000024u, 0x00030047u,
      0x0000003du, 0x00000000u, 0x00040047u, 0x0000003eu, 0x0000000bu, 0x00000026u, 0x00040047u, 0x00000041u,
      0x0000000bu, 0x00000028u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u,
      0x00000006u, 0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00040017u,
      0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu,
      0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u,
      0x0000000du, 0x00000001u, 0x00000006u, 0x0004003bu, 0x0000000du, 0x00000011u, 0x00000001u, 0x00040017u,
      0x00000013u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000014u, 0x00000007u, 0x00000013u, 0x00020014u,
      0x00000016u, 0x00030029u, 0x00000016u, 0x00000017u, 0x0004002bu, 0x00000006u, 0x00000018u, 0x00000003u,
      0x0004002bu, 0x00000006u, 0x0000001cu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x00000030u, 0x00000002u,
      0x0003001du, 0x00000035u, 0x00000006u, 0x0003001eu, 0x00000036u, 0x00000035u, 0x00040020u, 0x00000037u,
      0x0000000cu, 0x00000036u, 0x0004003bu, 0x00000037u, 0x00000038u, 0x0000000cu, 0x00040015u, 0x00000039u,
      0x00000020u, 0x00000001u, 0x0004002bu, 0x00000039u, 0x0000003au, 0x00000000u, 0x0004003bu, 0x0000000du,
      0x0000003cu, 0x00000001u, 0x0004003bu, 0x0000000du, 0x0000003eu, 0x00000001u, 0x0004003bu, 0x0000000du,
      0x00000041u, 0x00000001u, 0x00040020u, 0x0000005eu, 0x0000000cu, 0x00000006u, 0x0004002bu, 0x00000006u,
      0x00000060u, 0x00000080u, 0x0006002cu, 0x00000009u, 0x00000061u, 0x00000060u, 0x0000001cu, 0x0000001cu,
      0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu,
      0x00000007u, 0x00000008u, 0x00000007u, 0x0004003bu, 0x00000007u, 0x00000010u, 0x00000007u, 0x0004003bu,
      0x00000014u, 0x00000015u, 0x00000007u, 0x0004003bu, 0x00000007u, 0x0000001au, 0x00000007u, 0x0004003bu,
      0x00000007u, 0x0000001eu, 0x00000007u, 0x0004003bu, 0x00000007u, 0x00000022u, 0x00000007u, 0x0004003bu,
      0x00000007u, 0x00000028u, 0x00000007u, 0x0004003bu, 0x00000007u, 0x0000002bu, 0x00000007u, 0x0004003bu,
      0x00000007u, 0x0000002eu, 0x00000007u, 0x0004003bu, 0x00000007u, 0x00000032u, 0x00000007u, 0x00050041u,
      0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu,
      0x0003003eu, 0x00000008u, 0x0000000fu, 0x0004003du, 0x00000006u, 0x00000012u, 0x00000011u, 0x0003003eu,
      0x00000010u, 0x00000012u, 0x00050153u, 0x00000013u, 0x00000019u, 0x00000018u, 0x00000017u, 0x0003003eu,
      0x00000015u, 0x00000019u, 0x0004014du, 0x00000016u, 0x0000001bu, 0x00000018u, 0x000600a9u, 0x00000006u,
      0x0000001du, 0x0000001bu, 0x0000001cu, 0x0000000cu, 0x0003003eu, 0x0000001au, 0x0000001du, 0x0004003du,
      0x00000006u, 0x0000001fu, 0x00000010u, 0x00050080u, 0x00000006u, 0x00000020u, 0x0000001fu, 0x0000001cu,
      0x00050152u, 0x00000006u, 0x00000021u, 0x00000018u, 0x00000020u, 0x0003003eu, 0x0000001eu, 0x00000021u,
      0x0004003du, 0x00000006u, 0x00000023u, 0x00000010u, 0x00050080u, 0x00000006u, 0x00000024u, 0x00000023u,
      0x0000001cu, 0x0006015du, 0x00000006u, 0x00000025u, 0x00000018u, 0x00000000u, 0x00000024u, 0x0006015du,
      0x00000006u, 0x00000026u, 0x00000018u, 0x00000000u, 0x0000001cu, 0x00050080u, 0x00000006u, 0x00000027u,
      0x00000025u, 0x00000026u, 0x0003003eu, 0x00000022u, 0x00000027u, 0x0004003du, 0x00000006u, 0x00000029u,
      0x00000010u, 0x0006016eu, 0x00000006u, 0x0000002au, 0x00000018u, 0x00000029u, 0x0000000cu, 0x0003003eu,
      0x00000028u, 0x0000002au, 0x0004003du, 0x00000006u, 0x0000002cu, 0x00000010u, 0x0006016eu, 0x00000006u,
      0x0000002du, 0x00000018u, 0x0000002cu, 0x0000001cu, 0x0003003eu, 0x0000002bu, 0x0000002du, 0x0004003du,
      0x00000006u, 0x0000002fu, 0x00000010u, 0x0006016eu, 0x00000006u, 0x00000031u, 0x00000018u, 0x0000002fu,
      0x00000030u, 0x0003003eu, 0x0000002eu, 0x00000031u, 0x0004003du, 0x00000006u, 0x00000033u, 0x00000010u,
      0x0006016du, 0x00000006u, 0x00000034u, 0x00000018u, 0x00000033u, 0x0000000cu, 0x0003003eu, 0x00000032u,
      0x00000034u, 0x0004003du, 0x00000006u, 0x0000003bu, 0x00000008u, 0x0004003du, 0x00000006u, 0x0000003du,
      0x0000003cu, 0x0004003du, 0x00000006u, 0x0000003fu, 0x0000003eu, 0x000500c6u, 0x00000006u, 0x00000040u,
      0x0000003du, 0x0000003fu, 0x0004003du, 0x00000006u, 0x00000042u, 0x00000041u, 0x000500c6u, 0x00000006u,
      0x00000043u, 0x00000040u, 0x00000042u, 0x00050041u, 0x00000007u, 0x00000044u, 0x00000015u, 0x0000000cu,
      0x0004003du, 0x00000006u, 0x00000045u, 0x00000044u, 0x000500c6u, 0x00000006u, 0x00000046u, 0x00000043u,
      0x00000045u, 0x00050041u, 0x00000007u, 0x00000047u, 0x00000015u, 0x0000001cu, 0x0004003du, 0x00000006u,
      0x00000048u, 0x00000047u, 0x000500c6u, 0x00000006u, 0x00000049u, 0x00000046u, 0x00000048u, 0x00050041u,
      0x00000007u, 0x0000004au, 0x00000015u, 0x00000030u, 0x0004003du, 0x00000006u, 0x0000004bu, 0x0000004au,
      0x000500c6u, 0x00000006u, 0x0000004cu, 0x00000049u, 0x0000004bu, 0x00050041u, 0x00000007u, 0x0000004du,
      0x00000015u, 0x00000018u, 0x0004003du, 0x00000006u, 0x0000004eu, 0x0000004du, 0x000500c6u, 0x00000006u,
      0x0000004fu, 0x0000004cu, 0x0000004eu, 0x0004003du, 0x00000006u, 0x00000050u, 0x0000001au, 0x000500c6u,
      0x00000006u, 0x00000051u, 0x0000004fu, 0x00000050u, 0x0004003du, 0x00000006u, 0x00000052u, 0x0000001eu,
      0x000500c6u, 0x00000006u, 0x00000053u, 0x00000051u, 0x00000052u, 0x0004003du, 0x00000006u, 0x00000054u,
      0x00000022u, 0x000500c6u, 0x00000006u, 0x00000055u, 0x00000053u, 0x00000054u, 0x0004003du, 0x00000006u,
      0x00000056u, 0x00000028u, 0x000500c6u, 0x00000006u, 0x00000057u, 0x00000055u, 0x00000056u, 0x0004003du,
      0x00000006u, 0x00000058u, 0x0000002bu, 0x000500c6u, 0x00000006u, 0x00000059u, 0x00000057u, 0x00000058u,
      0x0004003du, 0x00000006u, 0x0000005au, 0x0000002eu, 0x000500c6u, 0x00000006u, 0x0000005bu, 0x00000059u,
      0x0000005au, 0x0004003du, 0x00000006u, 0x0000005cu, 0x00000032u, 0x000500c6u, 0x00000006u, 0x0000005du,
      0x0000005bu, 0x0000005cu, 0x00060041u, 0x0000005eu, 0x0000005fu, 0x00000038u, 0x0000003au, 0x0000003bu,
      0x0003003eu, 0x0000005fu, 0x0000005du, 0x000100fdu, 0x00010038u,
   };

   assert(setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) == 0);
   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "cs_quad_ssc",
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };
   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&inst_ci, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkGetPhysicalDeviceProperties2);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pd_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   assert(p_vkEnumeratePhysicalDevices(instance, &pd_count, &pdev) == VK_SUCCESS);

   VkPhysicalDeviceSubgroupProperties sg_props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
   };
   VkPhysicalDeviceSubgroupSizeControlProperties ssc_props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
      .pNext = &sg_props,
   };
   VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &ssc_props,
   };
   p_vkGetPhysicalDeviceProperties2(pdev, &props2);
   assert(sg_props.subgroupSize == 128U);
   assert((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_QUAD_BIT) != 0U);
   assert(ssc_props.minSubgroupSize == 32U);
   assert(ssc_props.maxSubgroupSize == 128U);
   assert(ssc_props.maxComputeWorkgroupSubgroups == 32U);
   assert((sg_props.supportedStages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0U);
   assert(ssc_props.requiredSubgroupSizeStages ==
          (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT));

   VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
      .pipelineExecutableInfo = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features feat13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &pep_feat,
      .subgroupSizeControl = VK_TRUE,
      .computeFullSubgroups = VK_TRUE,
   };
   const char *dev_exts[] = { VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME };
   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0U,
      .queueCount = 1U,
      .pQueuePriorities = &qprio,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &feat13,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = 1U,
      .ppEnabledExtensionNames = dev_exts,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dci, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkCreatePipelineCache);
   LOAD_DEV(vkDestroyPipelineCache);
   LOAD_DEV(vkCreateComputePipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkGetPipelineExecutablePropertiesKHR);

   const VkDescriptorSetLayoutBinding bind = {
      .binding = 0U,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1U,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1U,
      .pBindings = &bind,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   assert(p_vkCreateDescriptorSetLayout(device, &dsl_ci, NULL, &dsl) == VK_SUCCESS);
   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1U,
      .pSetLayouts = &dsl,
   };
   VkPipelineLayout pl = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &pl_ci, NULL, &pl) == VK_SUCCESS);
   const VkShaderModuleCreateInfo sm_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(cs_sg_quad_ssc_spv),
      .pCode = cs_sg_quad_ssc_spv,
   };
   VkShaderModule sm = VK_NULL_HANDLE;
   assert(p_vkCreateShaderModule(device, &sm_ci, NULL, &sm) == VK_SUCCESS);
   const VkPipelineCacheCreateInfo pc_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   VkPipelineCache pc = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineCache(device, &pc_ci, NULL, &pc) == VK_SUCCESS);

   const struct {
      uint32_t req;
      VkPipelineShaderStageCreateFlags stage_flags;
      uint32_t expected;
      bool check_cache_hit;
   } cases[] = {
      { 0U, 0U, 128U, false },
      { 0U, VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT, 128U, false },
      { 32U, 0U, 32U, true },
      { 64U, 0U, 64U, true },
      { 128U, 0U, 128U, true },
      { 32U, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, 32U, false },
      { 64U, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, 64U, false },
      { 128U, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, 128U, false },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
         .requiredSubgroupSize = cases[i].req,
      };
      VkComputePipelineCreateInfo cp_ci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = cases[i].req ? &rss : NULL,
            .flags = cases[i].stage_flags,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
         },
         .layout = pl,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      assert(p_vkCreateComputePipelines(device, pc, 1U, &cp_ci, NULL, &pipe) == VK_SUCCESS);

      VkPipelineInfoKHR pinfo = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
         .pipeline = pipe,
      };
      uint32_t exec_count = 1U;
      VkPipelineExecutablePropertiesKHR eprops = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR,
      };
      assert(p_vkGetPipelineExecutablePropertiesKHR(device, &pinfo, &exec_count, &eprops) == VK_SUCCESS);
      assert(exec_count == 1U);
      assert(eprops.subgroupSize == cases[i].expected);
      p_vkDestroyPipeline(device, pipe, NULL);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      if (!cases[i].check_cache_hit)
         continue;
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
         .requiredSubgroupSize = cases[i].req,
      };
      VkComputePipelineCreateInfo cp_ci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &rss,
            .flags = cases[i].stage_flags,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
         },
         .layout = pl,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      assert(p_vkCreateComputePipelines(device, pc, 1U, &cp_ci, NULL, &pipe) == VK_SUCCESS);

      VkPipelineInfoKHR pinfo = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
         .pipeline = pipe,
      };
      uint32_t exec_count = 1U;
      VkPipelineExecutablePropertiesKHR eprops = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR,
      };
      assert(p_vkGetPipelineExecutablePropertiesKHR(device, &pinfo, &exec_count, &eprops) == VK_SUCCESS);
      assert(exec_count == 1U);
      assert(eprops.subgroupSize == cases[i].expected);
      p_vkDestroyPipeline(device, pipe, NULL);
   }

   p_vkDestroyPipelineCache(device, pc, NULL);
   p_vkDestroyShaderModule(device, sm, NULL);
   p_vkDestroyPipelineLayout(device, pl, NULL);
   p_vkDestroyDescriptorSetLayout(device, dsl, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);
   printf("PASS: CS QUAD_BIT + VK_EXT_subgroup_size_control (32/64/128) + cache key differentiation\n");
   return 0;
}

static void check_cs_quad_and_ssc(void)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      assert(setenv("PVR_SHIM_DEVICE_BVNC", "71.2.2448.1212", 1) == 0);
      assert(setenv("PVR_TEST_CS_QUAD_SSC_CHILD", "1", 1) == 0);
      execl("/proc/self/exe", "pvr_volcanic_drm_shim_test", NULL);
      _exit(127);
   }
   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static int run_xfb_queries_test(void)
{
   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance);

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };
   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&inst_ci, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkGetPhysicalDeviceProperties2);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t dev_count = 0;
   assert(p_vkEnumeratePhysicalDevices(instance, &dev_count, NULL) == VK_SUCCESS);
   assert(dev_count > 0);
   VkPhysicalDevice pdevs[8];
   assert(p_vkEnumeratePhysicalDevices(instance, &dev_count, pdevs) == VK_SUCCESS);
   VkPhysicalDevice pdev = pdevs[0];

   VkPhysicalDeviceTransformFeedbackPropertiesEXT xfb_props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT,
   };
   VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &xfb_props,
   };
   p_vkGetPhysicalDeviceProperties2(pdev, &props2);
   assert(xfb_props.transformFeedbackQueries == VK_TRUE);
   assert(xfb_props.maxTransformFeedbackStreams == 4U);

   const float queue_prio = 1.0f;
   const VkDeviceQueueCreateInfo queue_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &queue_prio,
   };
   const char *enabled_extensions[] = {
      VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
   };
   const VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .transformFeedback = VK_TRUE,
      .geometryStreams = VK_TRUE,
   };
   const VkDeviceCreateInfo dev_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &xfb_features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_ci,
      .enabledExtensionCount = ARRAY_SIZE(enabled_extensions),
      .ppEnabledExtensionNames = enabled_extensions,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dev_ci, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkGetDeviceQueue);
   LOAD_DEV(vkCreateQueryPool);
   LOAD_DEV(vkDestroyQueryPool);
   LOAD_DEV(vkResetQueryPool);
   LOAD_DEV(vkGetQueryPoolResults);
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdResetQueryPool);
   LOAD_DEV(vkCmdBeginQueryIndexedEXT);
   LOAD_DEV(vkCmdEndQueryIndexedEXT);
   LOAD_DEV(vkCmdCopyQueryPoolResults);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   VkQueue queue = VK_NULL_HANDLE;
   p_vkGetDeviceQueue(device, 0, 0, &queue);

   VkQueryPool qp = VK_NULL_HANDLE;
   const VkQueryPoolCreateInfo qp_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT,
      .queryCount = 4U,
   };
   assert(p_vkCreateQueryPool(device, &qp_ci, NULL, &qp) == VK_SUCCESS);
   struct pvr_query_pool *pool = pvr_query_pool_from_handle(qp);
   assert(pool->query_report_count == 2U);
   assert(pool->result_elem_stride == 16U);

   /* Reset and verify unavailable semantics. */
   p_vkResetQueryPool(device, qp, 0U, 4U);
   uint64_t r64[3] = { 0xdeadULL, 0xbeefULL, 0xcafeULL };
   assert(p_vkGetQueryPoolResults(device, qp, 0U, 1U, sizeof(r64), r64,
                                  sizeof(r64),
                                  VK_QUERY_RESULT_64_BIT |
                                     VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ==
          VK_NOT_READY);
   assert(r64[0] == 0xdeadULL && r64[1] == 0xbeefULL && r64[2] == 0ULL);

   /* PARTIAL_BIT on unavailable query returns VK_SUCCESS and zeroes. */
   assert(p_vkGetQueryPoolResults(device, qp, 0U, 1U, sizeof(r64), r64,
                                  sizeof(r64),
                                  VK_QUERY_RESULT_64_BIT |
                                     VK_QUERY_RESULT_PARTIAL_BIT |
                                     VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ==
          VK_SUCCESS);
   assert(r64[0] == 0ULL && r64[1] == 0ULL && r64[2] == 0ULL);

   /* Direct 64-bit result check: two separate values (NOT summed!), 32/64 + avail. */
   const uint64_t expected_written = 0x100000002ULL;
   const uint64_t expected_needed = 0x200000005ULL;
   uint64_t *res_map = (uint64_t *)((uint8_t *)pool->result_buffer->bo->bo->map +
                                    pool->result_buffer->offset +
                                    2U * pool->result_elem_stride);
   uint32_t *avail_map = (uint32_t *)((uint8_t *)pool->availability_buffer->bo->bo->map +
                                      pool->availability_buffer->offset);
   res_map[0] = expected_written;
   res_map[1] = expected_needed;
   avail_map[2] = 1U;

   assert(p_vkGetQueryPoolResults(device, qp, 2U, 1U, sizeof(r64), r64,
                                  sizeof(r64),
                                  VK_QUERY_RESULT_64_BIT |
                                     VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ==
          VK_SUCCESS);
   assert(r64[0] == expected_written);
   assert(r64[1] == expected_needed);
   assert(r64[2] == 1ULL);

   uint32_t r32[3] = { 0U, 0U, 0U };
   assert(p_vkGetQueryPoolResults(device, qp, 2U, 1U, sizeof(r32), r32,
                                  sizeof(r32),
                                  VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ==
          VK_SUCCESS);
   assert(r32[0] == (uint32_t)expected_written);
   assert(r32[1] == (uint32_t)expected_needed);
   assert(r32[2] == 1U);

   /* Reset clears BOTH availability and result buffer. */
   p_vkResetQueryPool(device, qp, 2U, 1U);
   assert(avail_map[2] == 0U && res_map[0] == 0ULL && res_map[1] == 0ULL);

   /* Empty queries on stream 0 and stream 3 + CmdCopyQueryPoolResults. */
   VkBuffer dst = VK_NULL_HANDLE;
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 256U,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   assert(p_vkCreateBuffer(device, &bci, NULL, &dst) == VK_SUCCESS);
   VkMemoryRequirements mreq = { 0 };
   p_vkGetBufferMemoryRequirements(device, dst, &mreq);
   VkDeviceMemory mem = VK_NULL_HANDLE;
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mreq.size,
      .memoryTypeIndex = find_host_visible_mem_type(device, mreq.memoryTypeBits),
   };
   assert(p_vkAllocateMemory(device, &mai, NULL, &mem) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, dst, mem, 0U) == VK_SUCCESS);

   uint8_t *dst_map = NULL;
   assert(p_vkMapMemory(device, mem, 0U, 256U, 0U, (void **)&dst_map) == VK_SUCCESS);
   memset(dst_map, 0xaa, 256U);

   VkCommandPool cp = VK_NULL_HANDLE;
   const VkCommandPoolCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = 0,
   };
   assert(p_vkCreateCommandPool(device, &cp_ci, NULL, &cp) == VK_SUCCESS);
   VkCommandBuffer cb = VK_NULL_HANDLE;
   const VkCommandBufferAllocateInfo cb_ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   assert(p_vkAllocateCommandBuffers(device, &cb_ai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo cb_bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(p_vkBeginCommandBuffer(cb, &cb_bi) == VK_SUCCESS);
   p_vkCmdResetQueryPool(cb, qp, 0U, 4U);
   p_vkCmdBeginQueryIndexedEXT(cb, qp, 0U, 0U, 0U);
   p_vkCmdBeginQueryIndexedEXT(cb, qp, 1U, 0U, 3U);
   p_vkCmdEndQueryIndexedEXT(cb, qp, 0U, 0U);
   p_vkCmdEndQueryIndexedEXT(cb, qp, 1U, 3U);
   p_vkCmdCopyQueryPoolResults(cb, qp, 0U, 2U, dst, 0U, 24U,
                               VK_QUERY_RESULT_64_BIT |
                                  VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                                  VK_QUERY_RESULT_WAIT_BIT);
   p_vkCmdCopyQueryPoolResults(cb, qp, 0U, 2U, dst, 64U, 12U,
                               VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                                  VK_QUERY_RESULT_WAIT_BIT);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);

   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   assert(p_vkQueueSubmit(queue, 1U, &si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   const uint64_t *c64 = (const uint64_t *)dst_map;
   assert(c64[0] == 0ULL && c64[1] == 0ULL && c64[2] == 1ULL);
   assert(c64[3] == 0ULL && c64[4] == 0ULL && c64[5] == 1ULL);
   const uint32_t *c32 = (const uint32_t *)(dst_map + 64U);
   assert(c32[0] == 0U && c32[1] == 0U && c32[2] == 1U);
   assert(c32[3] == 0U && c32[4] == 0U && c32[5] == 1U);

   /* Out-of-range stream index must fail command buffer recording. */
   VkCommandBuffer bad_cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, &cb_ai, &bad_cb) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(bad_cb, &cb_bi) == VK_SUCCESS);
   p_vkCmdBeginQueryIndexedEXT(bad_cb, qp, 0U, 0U, 4U);
   assert(p_vkEndCommandBuffer(bad_cb) == VK_ERROR_FEATURE_NOT_PRESENT);

   p_vkUnmapMemory(device, mem);
   p_vkDestroyCommandPool(device, cp, NULL);
   p_vkFreeMemory(device, mem, NULL);
   p_vkDestroyBuffer(device, dst, NULL);
   p_vkDestroyQueryPool(device, qp, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);
   printf("PASS: VK_EXT_transform_feedback transformFeedbackQueries (64/32/avail/partial/reset/copy/streams)\n");
   return 0;
}

static void check_xfb_queries(void)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      assert(setenv("PVR_SHIM_DEVICE_BVNC", "71.2.2448.1212", 1) == 0);
      assert(setenv("PVR_TEST_XFB_QUERIES_CHILD", "1", 1) == 0);
      execl("/proc/self/exe", "pvr_volcanic_drm_shim_test", NULL);
      _exit(127);
   }
   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static struct {
   uint32_t last_ws_flags;
   unsigned create_calls;
   unsigned sync_calls;
   bool last_sync_start;
   bool last_sync_read;
   bool last_sync_write;
   bool saw_start_rw;
   bool saw_end_rw;
   VkResult (*orig_create)(struct pvr_winsys *ws,
                           uint64_t size,
                           uint64_t alignment,
                           enum pvr_winsys_bo_type type,
                           uint32_t ws_flags,
                           struct pvr_winsys_bo **const bo_out);
   VkResult (*orig_cpu_sync)(struct pvr_winsys_bo *bo,
                             bool start,
                             bool read,
                             bool write);
} g_export_coherency_spy;

static VkResult spy_export_buffer_create(struct pvr_winsys *ws,
                                         uint64_t size,
                                         uint64_t alignment,
                                         enum pvr_winsys_bo_type type,
                                         uint32_t ws_flags,
                                         struct pvr_winsys_bo **const bo_out)
{
   g_export_coherency_spy.create_calls++;
   g_export_coherency_spy.last_ws_flags = ws_flags;
   return g_export_coherency_spy.orig_create(ws, size, alignment, type, ws_flags, bo_out);
}

static VkResult spy_export_buffer_cpu_sync(struct pvr_winsys_bo *bo,
                                           bool start,
                                           bool read,
                                           bool write)
{
   g_export_coherency_spy.sync_calls++;
   g_export_coherency_spy.last_sync_start = start;
   g_export_coherency_spy.last_sync_read = read;
   g_export_coherency_spy.last_sync_write = write;
   if (start && read && write)
      g_export_coherency_spy.saw_start_rw = true;
   if (!start && read && write)
      g_export_coherency_spy.saw_end_rw = true;
   return VK_SUCCESS;
}

static int run_export_cache_coherency(void)
{
   assert(setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) == 0);
   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "export_cache_coherency",
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };
   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&inst_ci, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pd_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   assert(p_vkEnumeratePhysicalDevices(instance, &pd_count, &pdev) == VK_SUCCESS);

   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0U,
      .queueCount = 1U,
      .pQueuePriorities = &qprio,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &qci,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dci, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkFlushMappedMemoryRanges);
   LOAD_DEV(vkInvalidateMappedMemoryRanges);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBlitImage);
   LOAD_DEV(vkGetDeviceQueue);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   struct pvr_winsys_ops spy_ops = *pvr_dev->ws->ops;
   const struct pvr_winsys_ops *orig_ops = pvr_dev->ws->ops;
   memset(&g_export_coherency_spy, 0, sizeof(g_export_coherency_spy));
   g_export_coherency_spy.orig_create = orig_ops->buffer_create;
   g_export_coherency_spy.orig_cpu_sync = orig_ops->buffer_cpu_sync;
   spy_ops.buffer_create = spy_export_buffer_create;
   spy_ops.buffer_cpu_sync = spy_export_buffer_cpu_sync;
   pvr_dev->ws->ops = &spy_ops;

   /* 1. DEVICE_LOCAL-only allocation: non-export stays cached; export sets GPU_UNCACHED. */
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = 4096U,
      .memoryTypeIndex = 0U,
   };
   VkDeviceMemory dl_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &mai, NULL, &dl_mem) == VK_SUCCESS);
   assert(g_export_coherency_spy.create_calls == 1U);
   assert((g_export_coherency_spy.last_ws_flags & PVR_WINSYS_BO_FLAG_GPU_UNCACHED) == 0U);
   p_vkFreeMemory(device, dl_mem, NULL);

   VkExportMemoryAllocateInfo ema = {
      .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   mai.pNext = &ema;
   VkDeviceMemory exp_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &mai, NULL, &exp_mem) == VK_SUCCESS);
   assert(g_export_coherency_spy.create_calls == 2U);
   assert((g_export_coherency_spy.last_ws_flags & PVR_WINSYS_BO_FLAG_GPU_UNCACHED) != 0U);

   /* 2. Flush/InvalidateMappedMemoryRanges must sync exported BOs, not only imported ones. */
   struct pvr_device_memory *pvr_exp_mem = pvr_device_memory_from_handle(exp_mem);
   pvr_exp_mem->bo->is_exported = true;
   pvr_exp_mem->bo->is_imported = false;
   VkMappedMemoryRange rng = {
      .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
      .memory = exp_mem,
      .offset = 0U,
      .size = VK_WHOLE_SIZE,
   };
   g_export_coherency_spy.sync_calls = 0U;
   assert(p_vkFlushMappedMemoryRanges(device, 1U, &rng) == VK_SUCCESS);
   assert(g_export_coherency_spy.sync_calls == 2U);
   assert(g_export_coherency_spy.last_sync_start && g_export_coherency_spy.last_sync_write);
   g_export_coherency_spy.sync_calls = 0U;
   assert(p_vkInvalidateMappedMemoryRanges(device, 1U, &rng) == VK_SUCCESS);
   assert(g_export_coherency_spy.sync_calls == 2U);
   assert(g_export_coherency_spy.last_sync_start && g_export_coherency_spy.last_sync_read);
   p_vkFreeMemory(device, exp_mem, NULL);

   /* 3. CmdBlitImage CPU fallback (3D src -> 2D linear BGRA8 exported dst) marks
    * writes_external_bo and triggers READ|WRITE buffer_cpu_sync on HOST_VISIBLE dst
    * (preserving existing bytes outside the blit region).
    */
   VkImageCreateInfo src_ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_3D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = { 16U, 16U, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VkImageCreateInfo dst_ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = { 16U, 16U, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImage src_img = VK_NULL_HANDLE, dst_img = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &src_ici, NULL, &src_img) == VK_SUCCESS);
   assert(p_vkCreateImage(device, &dst_ici, NULL, &dst_img) == VK_SUCCESS);
   VkMemoryRequirements src_mr, dst_mr;
   p_vkGetImageMemoryRequirements(device, src_img, &src_mr);
   p_vkGetImageMemoryRequirements(device, dst_img, &dst_mr);
   VkMemoryAllocateInfo smai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = src_mr.size,
      .memoryTypeIndex = 1U,
   };
   VkMemoryAllocateInfo dmai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &ema,
      .allocationSize = dst_mr.size,
      .memoryTypeIndex = 1U,
   };
   VkDeviceMemory smem = VK_NULL_HANDLE, dmem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &smai, NULL, &smem) == VK_SUCCESS);
   assert(p_vkAllocateMemory(device, &dmai, NULL, &dmem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, src_img, smem, 0U) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, dst_img, dmem, 0U) == VK_SUCCESS);
   struct pvr_winsys_bo *dst_bo = pvr_device_memory_from_handle(dmem)->bo;
   dst_bo->is_exported = true;

   VkCommandPool cp = VK_NULL_HANDLE;
   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = 0U,
   };
   assert(p_vkCreateCommandPool(device, &cpci, NULL, &cp) == VK_SUCCESS);
   VkCommandBuffer cb = VK_NULL_HANDLE;
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   };
   assert(p_vkAllocateCommandBuffers(device, &cbai, &cb) == VK_SUCCESS);
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(p_vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
   VkImageBlit blit = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U },
      .srcOffsets = { { 0, 0, 0 }, { 8, 8, 1 } },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U },
      .dstOffsets = { { 0, 0, 0 }, { 8, 8, 1 } },
   };
   p_vkCmdBlitImage(cb, src_img, VK_IMAGE_LAYOUT_GENERAL,
                    dst_img, VK_IMAGE_LAYOUT_GENERAL, 1U, &blit, VK_FILTER_NEAREST);
   struct pvr_volcanic_sub_cmd *sub = pvr_volcanic_cmd_buffer_from_handle(cb)->current_sub_cmd;
   assert(sub != NULL);
   assert(sub->type == PVR_SUB_CMD_TYPE_TRANSFER);
   assert(sub->writes_external_bo);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);

   VkQueue queue = VK_NULL_HANDLE;
   p_vkGetDeviceQueue(device, 0U, 0U, &queue);
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cb,
   };
   g_export_coherency_spy.sync_calls = 0U;
   g_export_coherency_spy.saw_start_rw = false;
   g_export_coherency_spy.saw_end_rw = false;
   assert(p_vkQueueSubmit(queue, 1U, &si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   assert(g_export_coherency_spy.sync_calls >= 2U);
   assert(g_export_coherency_spy.saw_start_rw);
   assert(g_export_coherency_spy.saw_end_rw);

   pvr_dev->ws->ops = orig_ops;
   p_vkDestroyCommandPool(device, cp, NULL);
   p_vkDestroyImage(device, dst_img, NULL);
   p_vkDestroyImage(device, src_img, NULL);
   p_vkFreeMemory(device, dmem, NULL);
   p_vkFreeMemory(device, smem, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);
   printf("PASS: export cache coherency (GPU_UNCACHED export, flush/inval, RMW cpu_sync, blit writes_external_bo)\n");
   return 0;
}

static int run_ext_wait_and_csf5_cdm_child(void)
{
   assert(setenv("PVR_SHIM_DEVICE_BVNC", "71.2.2448.1212", 1) == 0);
   assert(unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE") == 0);
   assert(unsetenv("PVR_VOLCANIC_KEEP_PDS_FENCE") == 0);
   assert(unsetenv("PVR_VOLCANIC_BARRIER_SPLIT_SUBCMD") == 0);

   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3,
      },
   }, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pdev_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   assert(p_vkEnumeratePhysicalDevices(instance, &pdev_count, &pdev) == VK_SUCCESS);
   VkPhysicalDeviceMemoryProperties mem_props;
   p_vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);

   const char *exts[] = { VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME };
   float prio = 1.0f;
   VkPhysicalDeviceVulkan12Features feat12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .descriptorBindingStorageImageUpdateAfterBind = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features feat13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &feat12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &feat13,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = 0U,
         .queueCount = 1U,
         .pQueuePriorities = &prio,
      },
      .enabledExtensionCount = ARRAY_SIZE(exts),
      .ppEnabledExtensionNames = exts,
   }, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkGetDeviceQueue);
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkResetCommandBuffer);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkGetMemoryFdKHR);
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
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBindDescriptorSets);
   LOAD_DEV(vkCmdDispatch);
   LOAD_DEV(vkCmdBeginRendering);
   LOAD_DEV(vkCmdEndRendering);
   LOAD_DEV(vkCmdSetViewport);
   LOAD_DEV(vkCmdSetScissor);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdPipelineBarrier2);

   VkQueue queue = VK_NULL_HANDLE;
   p_vkGetDeviceQueue(device, 0U, 0U, &queue);

   VkCommandPool pool = VK_NULL_HANDLE;
   assert(p_vkCreateCommandPool(device, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0U,
   }, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   }, &cmd) == VK_SUCCESS);

   /* Helper: create exported RGBA8 storage+color image (is_exported=true). */
   VkImage imgA, imgB;
   VkDeviceMemory memA, memB;
   VkImageView viewA, viewB;
   VkExternalMemoryImageCreateInfo ext_ici = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   for (int k = 0; k < 2; k++) {
      VkImage *im = k ? &imgB : &imgA;
      VkDeviceMemory *mem = k ? &memB : &memA;
      VkImageView *view = k ? &viewB : &viewA;
      assert(p_vkCreateImage(device, &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = k == 0 ? &ext_ici : NULL,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = { 64U, 64U, 1U },
         .mipLevels = 1U, .arrayLayers = 1U,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      }, NULL, im) == VK_SUCCESS);
      VkMemoryRequirements mr;
      p_vkGetImageMemoryRequirements(device, *im, &mr);
      uint32_t mtype = UINT32_MAX;
      for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
         if ((mr.memoryTypeBits & (1U << i)) &&
             (mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            mtype = i;
            break;
         }
      }
      assert(mtype != UINT32_MAX);
      VkExportMemoryAllocateInfo exp_ai = {
         .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = k == 0 ? &exp_ai : NULL,
         .allocationSize = mr.size,
         .memoryTypeIndex = mtype,
      }, NULL, mem) == VK_SUCCESS);
      assert(p_vkBindImageMemory(device, *im, *mem, 0) == VK_SUCCESS);
      if (k == 0) {
         int exp_fd = -1;
         VkResult fd_res = p_vkGetMemoryFdKHR(device, &(VkMemoryGetFdInfoKHR){
            .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            .memory = *mem,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
         }, &exp_fd);
         if (fd_res == VK_SUCCESS && exp_fd >= 0)
            close(exp_fd);
         pvr_device_memory_from_handle(*mem)->bo->is_exported = true;
      }
      assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = *im, .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      }, NULL, view) == VK_SUCCESS);
   }

   /* 1) Slice 3: static vs disjoint vs matching vs global vs UAB storage image */
   const VkDescriptorSetLayoutBinding si_bind = {
      .binding = 0U,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .descriptorCount = 1U,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   VkDescriptorSetLayout dsl_static = VK_NULL_HANDLE, dsl_uab = VK_NULL_HANDLE;
   assert(p_vkCreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1U, .pBindings = &si_bind,
   }, NULL, &dsl_static) == VK_SUCCESS);
   const VkDescriptorBindingFlags uab_flag =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
   assert(p_vkCreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      .pNext = &(VkDescriptorSetLayoutBindingFlagsCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 1U, .pBindingFlags = &uab_flag,
      },
      .bindingCount = 1U, .pBindings = &si_bind,
   }, NULL, &dsl_uab) == VK_SUCCESS);

   const VkDescriptorPoolSize dps = {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 4U,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   assert(p_vkCreateDescriptorPool(device, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
      .maxSets = 4U, .poolSizeCount = 1U, .pPoolSizes = &dps,
   }, NULL, &dpool) == VK_SUCCESS);
   VkDescriptorSet ds_static = VK_NULL_HANDLE, ds_uab = VK_NULL_HANDLE;
   assert(p_vkAllocateDescriptorSets(device, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool, .descriptorSetCount = 1U, .pSetLayouts = &dsl_static,
   }, &ds_static) == VK_SUCCESS);
   assert(p_vkAllocateDescriptorSets(device, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool, .descriptorSetCount = 1U, .pSetLayouts = &dsl_uab,
   }, &ds_uab) == VK_SUCCESS);
   const VkDescriptorImageInfo ii_a = {
      .imageView = viewA, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet ws[2] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_static,
        .dstBinding = 0U, .descriptorCount = 1U,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii_a },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds_uab,
        .dstBinding = 0U, .descriptorCount = 1U,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii_a },
   };
   p_vkUpdateDescriptorSets(device, 2U, ws, 0U, NULL);

   const VkPushConstantRange cs_pcr = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0U, .size = 16U,
   };
   VkPipelineLayout pl_static = VK_NULL_HANDLE, pl_uab = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1U, .pSetLayouts = &dsl_static,
      .pushConstantRangeCount = 1U, .pPushConstantRanges = &cs_pcr,
   }, NULL, &pl_static) == VK_SUCCESS);
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1U, .pSetLayouts = &dsl_uab,
      .pushConstantRangeCount = 1U, .pPushConstantRanges = &cs_pcr,
   }, NULL, &pl_uab) == VK_SUCCESS);

   static const uint32_t img_write_spv[] = {
0x07230203u,0x00010600u,0x0008000bu,0x00000052u,0x00000000u,0x00020011u,0x00000001u,0x0006000bu,
0x00000001u,0x4c534c47u,0x6474732eu,0x3035342eu,0x00000000u,0x0003000eu,0x00000000u,0x00000001u,
0x0008000fu,0x00000005u,0x00000004u,0x6e69616du,0x00000000u,0x0000000cu,0x00000016u,0x00000040u,
0x00060010u,0x00000004u,0x00000011u,0x00000008u,0x00000008u,0x00000001u,0x00030003u,0x00000002u,
0x000001c2u,0x00040005u,0x00000004u,0x6e69616du,0x00000000u,0x00030005u,0x00000009u,0x00000070u,
0x00080005u,0x0000000cu,0x475f6c67u,0x61626f6cu,0x766e496cu,0x7461636fu,0x496e6f69u,0x00000044u,
0x00030005u,0x00000014u,0x00004350u,0x00040006u,0x00000014u,0x00000000u,0x006c6176u,0x00040006u,
0x00000014u,0x00000001u,0x00000077u,0x00040006u,0x00000014u,0x00000002u,0x00000068u,0x00040006u,
0x00000014u,0x00000003u,0x00646170u,0x00030005u,0x00000016u,0x00006370u,0x00030005u,0x0000002bu,
0x00000072u,0x00030005u,0x00000034u,0x00000067u,0x00030005u,0x00000040u,0x00676d69u,0x00040047u,
0x0000000cu,0x0000000bu,0x0000001cu,0x00030047u,0x00000014u,0x00000002u,0x00050048u,0x00000014u,
0x00000000u,0x00000023u,0x00000000u,0x00050048u,0x00000014u,0x00000001u,0x00000023u,0x00000004u,
0x00050048u,0x00000014u,0x00000002u,0x00000023u,0x00000008u,0x00050048u,0x00000014u,0x00000003u,
0x00000023u,0x0000000cu,0x00030047u,0x00000040u,0x00000019u,0x00040047u,0x00000040u,0x00000021u,
0x00000000u,0x00040047u,0x00000040u,0x00000022u,0x00000000u,0x00020013u,0x00000002u,0x00030021u,
0x00000003u,0x00000002u,0x00040015u,0x00000006u,0x00000020u,0x00000000u,0x00040017u,0x00000007u,
0x00000006u,0x00000002u,0x00040020u,0x00000008u,0x00000007u,0x00000007u,0x00040017u,0x0000000au,
0x00000006u,0x00000003u,0x00040020u,0x0000000bu,0x00000001u,0x0000000au,0x0004003bu,0x0000000bu,
0x0000000cu,0x00000001u,0x00020014u,0x0000000fu,0x0004002bu,0x00000006u,0x00000010u,0x00000000u,
0x00040020u,0x00000011u,0x00000007u,0x00000006u,0x0006001eu,0x00000014u,0x00000006u,0x00000006u,
0x00000006u,0x00000006u,0x00040020u,0x00000015u,0x00000009u,0x00000014u,0x0004003bu,0x00000015u,
0x00000016u,0x00000009u,0x00040015u,0x00000017u,0x00000020u,0x00000001u,0x0004002bu,0x00000017u,
0x00000018u,0x00000001u,0x00040020u,0x00000019u,0x00000009u,0x00000006u,0x0004002bu,0x00000006u,
0x00000020u,0x00000001u,0x0004002bu,0x00000017u,0x00000023u,0x00000002u,0x0004002bu,0x00000017u,
0x0000002cu,0x00000000u,0x0004002bu,0x00000006u,0x00000032u,0x000000ffu,0x0004002bu,0x00000006u,
0x00000037u,0x00000003u,0x00030016u,0x0000003du,0x00000020u,0x00090019u,0x0000003eu,0x0000003du,
0x00000001u,0x00000000u,0x00000000u,0x00000000u,0x00000002u,0x00000004u,0x00040020u,0x0000003fu,
0x00000000u,0x0000003eu,0x0004003bu,0x0000003fu,0x00000040u,0x00000000u,0x00040017u,0x00000043u,
0x00000017u,0x00000002u,0x0004002bu,0x0000003du,0x00000047u,0x437f0000u,0x0004002bu,0x0000003du,
0x0000004cu,0x3f000000u,0x0004002bu,0x0000003du,0x0000004du,0x3f800000u,0x00040017u,0x0000004eu,
0x0000003du,0x00000004u,0x0004002bu,0x00000006u,0x00000050u,0x00000008u,0x0006002cu,0x0000000au,
0x00000051u,0x00000050u,0x00000050u,0x00000020u,0x00050036u,0x00000002u,0x00000004u,0x00000000u,
0x00000003u,0x000200f8u,0x00000005u,0x0004003bu,0x00000008u,0x00000009u,0x00000007u,0x0004003bu,
0x00000011u,0x0000002bu,0x00000007u,0x0004003bu,0x00000011u,0x00000034u,0x00000007u,0x0004003du,
0x0000000au,0x0000000du,0x0000000cu,0x0007004fu,0x00000007u,0x0000000eu,0x0000000du,0x0000000du,
0x00000000u,0x00000001u,0x0003003eu,0x00000009u,0x0000000eu,0x00050041u,0x00000011u,0x00000012u,
0x00000009u,0x00000010u,0x0004003du,0x00000006u,0x00000013u,0x00000012u,0x00050041u,0x00000019u,
0x0000001au,0x00000016u,0x00000018u,0x0004003du,0x00000006u,0x0000001bu,0x0000001au,0x000500aeu,
0x0000000fu,0x0000001cu,0x00000013u,0x0000001bu,0x000400a8u,0x0000000fu,0x0000001du,0x0000001cu,
0x000300f7u,0x0000001fu,0x00000000u,0x000400fau,0x0000001du,0x0000001eu,0x0000001fu,0x000200f8u,
0x0000001eu,0x00050041u,0x00000011u,0x00000021u,0x00000009u,0x00000020u,0x0004003du,0x00000006u,
0x00000022u,0x00000021u,0x00050041u,0x00000019u,0x00000024u,0x00000016u,0x00000023u,0x0004003du,
0x00000006u,0x00000025u,0x00000024u,0x000500aeu,0x0000000fu,0x00000026u,0x00000022u,0x00000025u,
0x000200f9u,0x0000001fu,0x000200f8u,0x0000001fu,0x000700f5u,0x0000000fu,0x00000027u,0x0000001cu,
0x00000005u,0x00000026u,0x0000001eu,0x000300f7u,0x00000029u,0x00000000u,0x000400fau,0x00000027u,
0x00000028u,0x00000029u,0x000200f8u,0x00000028u,0x000100fdu,0x000200f8u,0x00000029u,0x00050041u,
0x00000019u,0x0000002du,0x00000016u,0x0000002cu,0x0004003du,0x00000006u,0x0000002eu,0x0000002du,
0x00050041u,0x00000011u,0x0000002fu,0x00000009u,0x00000010u,0x0004003du,0x00000006u,0x00000030u,
0x0000002fu,0x00050080u,0x00000006u,0x00000031u,0x0000002eu,0x00000030u,0x000500c7u,0x00000006u,
0x00000033u,0x00000031u,0x00000032u,0x0003003eu,0x0000002bu,0x00000033u,0x00050041u,0x00000019u,
0x00000035u,0x00000016u,0x0000002cu,0x0004003du,0x00000006u,0x00000036u,0x00000035u,0x00050084u,
0x00000006u,0x00000038u,0x00000036u,0x00000037u,0x00050041u,0x00000011u,0x00000039u,0x00000009u,
0x00000020u,0x0004003du,0x00000006u,0x0000003au,0x00000039u,0x00050080u,0x00000006u,0x0000003bu,
0x00000038u,0x0000003au,0x000500c7u,0x00000006u,0x0000003cu,0x0000003bu,0x00000032u,0x0003003eu,
0x00000034u,0x0000003cu,0x0004003du,0x0000003eu,0x00000041u,0x00000040u,0x0004003du,0x00000007u,
0x00000042u,0x00000009u,0x0004007cu,0x00000043u,0x00000044u,0x00000042u,0x0004003du,0x00000006u,
0x00000045u,0x0000002bu,0x00040070u,0x0000003du,0x00000046u,0x00000045u,0x00050088u,0x0000003du,
0x00000048u,0x00000046u,0x00000047u,0x0004003du,0x00000006u,0x00000049u,0x00000034u,0x00040070u,
0x0000003du,0x0000004au,0x00000049u,0x00050088u,0x0000003du,0x0000004bu,0x0000004au,0x00000047u,
0x00070050u,0x0000004eu,0x0000004fu,0x00000048u,0x0000004bu,0x0000004cu,0x0000004du,0x00040063u,
0x00000041u,0x00000044u,0x0000004fu,0x000100fdu,0x00010038u,
   };
   VkShaderModule csm = VK_NULL_HANDLE;
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(img_write_spv), .pCode = img_write_spv,
   }, NULL, &csm) == VK_SUCCESS);
   VkPipeline cp_static = VK_NULL_HANDLE, cp_uab = VK_NULL_HANDLE;
   assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1U, &(VkComputePipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = csm, .pName = "main" },
      .layout = pl_static,
   }, NULL, &cp_static) == VK_SUCCESS);
   assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1U, &(VkComputePipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = csm, .pName = "main" },
      .layout = pl_uab,
   }, NULL, &cp_uab) == VK_SUCCESS);
   p_vkDestroyShaderModule(device, csm, NULL);

   const struct pvr_volcanic_cmd_buffer *rec =
      pvr_volcanic_cmd_buffer_from_handle(cmd);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   const VkImageMemoryBarrier2 bar_disjoint = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .image = imgB,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   const VkImageMemoryBarrier2 bar_match = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .image = imgA,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   const VkMemoryBarrier2 bar_global = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };

   assert(p_vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp_static);
   p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_static,
                             0U, 1U, &ds_static, 0U, NULL);
   /* Static imgA write + disjoint imgB barrier stays in-stream. */
   p_vkCmdDispatch(cmd, 1U, 1U, 1U);
   assert(rec->current_sub_cmd && rec->current_sub_cmd->has_storage_image_write &&
          !rec->current_sub_cmd->written_images_overflow);
   p_vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1U, .pImageMemoryBarriers = &bar_disjoint,
   });
   assert(rec->current_sub_cmd != NULL);

   /* Static imgA write + matching imgA barrier splits. */
   p_vkCmdDispatch(cmd, 1U, 1U, 1U);
   p_vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1U, .pImageMemoryBarriers = &bar_match,
   });
   assert(rec->current_sub_cmd == NULL);

   /* Static imgA write + global memory barrier splits. */
   p_vkCmdDispatch(cmd, 1U, 1U, 1U);
   p_vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1U, .pMemoryBarriers = &bar_global,
   });
   assert(rec->current_sub_cmd == NULL);

   /* UAB/in_memory storage-image set + disjoint imgB barrier splits fail-closed. */
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp_uab);
   p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_uab,
                             0U, 1U, &ds_uab, 0U, NULL);
   p_vkCmdDispatch(cmd, 1U, 1U, 1U);
   assert(rec->current_sub_cmd && rec->current_sub_cmd->has_storage_image_write &&
          rec->current_sub_cmd->written_images_overflow);
   p_vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1U, .pImageMemoryBarriers = &bar_disjoint,
   });
   assert(rec->current_sub_cmd == NULL);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

   /* 2) Slice 1: deferred writes_external_bo on split-4 exported dynamic RT */
   VkShaderModule vsm = VK_NULL_HANDLE, fsm = VK_NULL_HANDLE;
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(vert_spv), .pCode = vert_spv,
   }, NULL, &vsm) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(frag_spv), .pCode = frag_spv,
   }, NULL, &fsm) == VK_SUCCESS);
   VkPipelineLayout gpl = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   }, NULL, &gpl) == VK_SUCCESS);
   VkFormat gfmt = VK_FORMAT_R8G8B8A8_UNORM;
   VkPipelineShaderStageCreateInfo stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vsm, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fsm, .pName = "main" },
   };
   VkDynamicState dstates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
   VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xf };
   VkPipeline gpipe = VK_NULL_HANDLE;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
         .colorAttachmentCount = 1U, .pColorAttachmentFormats = &gfmt,
      },
      .stageCount = 2U, .pStages = stages,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      },
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      },
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U, .scissorCount = 1U,
      },
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1.0f,
      },
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      },
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U, .pAttachments = &cba,
      },
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = 2U, .pDynamicStates = dstates,
      },
      .layout = gpl,
   }, NULL, &gpipe) == VK_SUCCESS);
   p_vkDestroyShaderModule(device, vsm, NULL);
   p_vkDestroyShaderModule(device, fsm, NULL);

   assert(p_vkResetCommandBuffer(cmd, 0U) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = viewA,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   p_vkCmdBeginRendering(cmd, &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { 64U, 64U } },
      .layerCount = 1U, .colorAttachmentCount = 1U, .pColorAttachments = &att,
   });
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gpipe);
   p_vkCmdSetViewport(cmd, 0U, 1U, &(VkViewport){ 0, 0, 64, 64, 0, 1 });
   p_vkCmdSetScissor(cmd, 0U, 1U, &(VkRect2D){ { 0, 0 }, { 64, 64 } });
   const VkImageMemoryBarrier2 raw_rt = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .image = imgA,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   for (int s = 0; s < 4; s++) {
      p_vkCmdDraw(cmd, 3U, 1U, 0U, 0U);
      if (s < 3) {
         p_vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1U, .pImageMemoryBarriers = &raw_rt,
         });
      }
   }
   p_vkCmdEndRendering(cmd);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

   unsigned ext_subs = 0U;
   list_for_each_entry(struct pvr_volcanic_sub_cmd, sc, &rec->sub_cmds, link) {
      if (sc->type == PVR_SUB_CMD_TYPE_GRAPHICS && sc->writes_external_bo)
         ext_subs++;
   }
   assert(ext_subs == 4U);

   /* Submit without a fence: deferred external wait must still drain before return. */
   assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U, .pCommandBuffers = &cmd,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   p_vkDestroyPipeline(device, gpipe, NULL);
   p_vkDestroyPipelineLayout(device, gpl, NULL);
   p_vkDestroyPipeline(device, cp_static, NULL);
   p_vkDestroyPipeline(device, cp_uab, NULL);
   p_vkDestroyPipelineLayout(device, pl_static, NULL);
   p_vkDestroyPipelineLayout(device, pl_uab, NULL);
   p_vkDestroyDescriptorPool(device, dpool, NULL);
   p_vkDestroyDescriptorSetLayout(device, dsl_static, NULL);
   p_vkDestroyDescriptorSetLayout(device, dsl_uab, NULL);
   p_vkDestroyImageView(device, viewA, NULL);
   p_vkDestroyImageView(device, viewB, NULL);
   p_vkDestroyImage(device, imgA, NULL);
   p_vkDestroyImage(device, imgB, NULL);
   p_vkFreeMemory(device, memA, NULL);
   p_vkFreeMemory(device, memB, NULL);
   p_vkDestroyCommandPool(device, pool, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);
   printf("PASS: deferred ext wait, CSF5 unbarriered SD_TYPE_USC, compute_release_needs_split\n");
   return 0;
}

static void check_ext_wait_and_csf5_cdm(void)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0)
      _exit(run_ext_wait_and_csf5_cdm_child());
   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void check_export_cache_coherency(void)
{
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      assert(setenv("PVR_SHIM_DEVICE_BVNC", "70.3.2448.1042", 1) == 0);
      assert(setenv("PVR_TEST_EXPORT_COHERENCY_CHILD", "1", 1) == 0);
      execl("/proc/self/exe", "pvr_volcanic_drm_shim_test", NULL);
      _exit(127);
   }
   int status;
   assert(waitpid(child, &status, 0) == child);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void
check_fs_subgroups_and_ssc(void)
{
   setenv("PVR_SHIM_FORCE_BVNC", "71.2.2448.1212", 1);
   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "fs_subgroups_ssc",
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };
   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&inst_ci, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkGetPhysicalDeviceProperties2);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pd_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   assert(p_vkEnumeratePhysicalDevices(instance, &pd_count, &pdev) == VK_SUCCESS);

   VkPhysicalDeviceVulkan11Properties props11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
   };
   VkPhysicalDeviceVulkan13Properties props13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
      .pNext = &props11,
   };
   VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &props13,
   };
   p_vkGetPhysicalDeviceProperties2(pdev, &props2);
   assert(props11.subgroupSize == 128U);
   assert(props11.subgroupSupportedStages ==
          (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT));
   assert((props11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_QUAD_BIT) != 0U);
   assert(props11.subgroupQuadOperationsInAllStages);
   assert(props13.minSubgroupSize == 32U);
   assert(props13.maxSubgroupSize == 128U);
   assert(props13.requiredSubgroupSizeStages ==
          (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT));

   VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
      .pipelineExecutableInfo = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features feat13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &pep_feat,
      .subgroupSizeControl = VK_TRUE,
      .computeFullSubgroups = VK_TRUE,
   };
   const char *dev_exts[] = { VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME };
   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0U,
      .queueCount = 1U,
      .pQueuePriorities = &qprio,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &feat13,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(dev_exts),
      .ppEnabledExtensionNames = dev_exts,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dci, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreatePipelineCache);
   LOAD_DEV(vkDestroyPipelineCache);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   PFN_vkGetPipelineExecutablePropertiesKHR p_get_exec =
      (PFN_vkGetPipelineExecutablePropertiesKHR)
         p_vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR");
   assert(p_get_exec != NULL);

   static const uint32_t vs_spv[] = {
      0x07230203U, 0x00010600U, 0x0008000bU, 0x0000002bU, 0x00000000U, 0x00020011U,
      0x00000001U, 0x0006000bU, 0x00000001U, 0x4c534c47U, 0x6474732eU, 0x3035342eU,
      0x00000000U, 0x0003000eU, 0x00000000U, 0x00000001U, 0x0007000fU, 0x00000000U,
      0x00000004U, 0x6e69616dU, 0x00000000U, 0x0000000cU, 0x0000001dU, 0x00030003U,
      0x00000002U, 0x000001c2U, 0x00040005U, 0x00000004U, 0x6e69616dU, 0x00000000U,
      0x00030005U, 0x00000009U, 0x00000070U, 0x00060005U, 0x0000000cU, 0x565f6c67U,
      0x65747265U, 0x646e4978U, 0x00007865U, 0x00060005U, 0x0000001bU, 0x505f6c67U,
      0x65567265U, 0x78657472U, 0x00000000U, 0x00060006U, 0x0000001bU, 0x00000000U,
      0x505f6c67U, 0x7469736fU, 0x006e6f69U, 0x00070006U, 0x0000001bU, 0x00000001U,
      0x505f6c67U, 0x746e696fU, 0x657a6953U, 0x00000000U, 0x00070006U, 0x0000001bU,
      0x00000002U, 0x435f6c67U, 0x4470696cU, 0x61747369U, 0x0065636eU, 0x00070006U,
      0x0000001bU, 0x00000003U, 0x435f6c67U, 0x446c6c75U, 0x61747369U, 0x0065636eU,
      0x00030005U, 0x0000001dU, 0x00000000U, 0x00040047U, 0x0000000cU, 0x0000000bU,
      0x0000002aU, 0x00030047U, 0x0000001bU, 0x00000002U, 0x00050048U, 0x0000001bU,
      0x00000000U, 0x0000000bU, 0x00000000U, 0x00050048U, 0x0000001bU, 0x00000001U,
      0x0000000bU, 0x00000001U, 0x00050048U, 0x0000001bU, 0x00000002U, 0x0000000bU,
      0x00000003U, 0x00050048U, 0x0000001bU, 0x00000003U, 0x0000000bU, 0x00000004U,
      0x00020013U, 0x00000002U, 0x00030021U, 0x00000003U, 0x00000002U, 0x00030016U,
      0x00000006U, 0x00000020U, 0x00040017U, 0x00000007U, 0x00000006U, 0x00000002U,
      0x00040020U, 0x00000008U, 0x00000007U, 0x00000007U, 0x00040015U, 0x0000000aU,
      0x00000020U, 0x00000001U, 0x00040020U, 0x0000000bU, 0x00000001U, 0x0000000aU,
      0x0004003bU, 0x0000000bU, 0x0000000cU, 0x00000001U, 0x0004002bU, 0x0000000aU,
      0x0000000eU, 0x00000001U, 0x0004002bU, 0x0000000aU, 0x00000010U, 0x00000002U,
      0x00040017U, 0x00000017U, 0x00000006U, 0x00000004U, 0x00040015U, 0x00000018U,
      0x00000020U, 0x00000000U, 0x0004002bU, 0x00000018U, 0x00000019U, 0x00000001U,
      0x0004001cU, 0x0000001aU, 0x00000006U, 0x00000019U, 0x0006001eU, 0x0000001bU,
      0x00000017U, 0x00000006U, 0x0000001aU, 0x0000001aU, 0x00040020U, 0x0000001cU,
      0x00000003U, 0x0000001bU, 0x0004003bU, 0x0000001cU, 0x0000001dU, 0x00000003U,
      0x0004002bU, 0x0000000aU, 0x0000001eU, 0x00000000U, 0x0004002bU, 0x00000006U,
      0x00000020U, 0x40000000U, 0x0004002bU, 0x00000006U, 0x00000022U, 0x3f800000U,
      0x0004002bU, 0x00000006U, 0x00000025U, 0x00000000U, 0x00040020U, 0x00000029U,
      0x00000003U, 0x00000017U, 0x00050036U, 0x00000002U, 0x00000004U, 0x00000000U,
      0x00000003U, 0x000200f8U, 0x00000005U, 0x0004003bU, 0x00000008U, 0x00000009U,
      0x00000007U, 0x0004003dU, 0x0000000aU, 0x0000000dU, 0x0000000cU, 0x000500c4U,
      0x0000000aU, 0x0000000fU, 0x0000000dU, 0x0000000eU, 0x000500c7U, 0x0000000aU,
      0x00000011U, 0x0000000fU, 0x00000010U, 0x0004006fU, 0x00000006U, 0x00000012U,
      0x00000011U, 0x0004003dU, 0x0000000aU, 0x00000013U, 0x0000000cU, 0x000500c7U,
      0x0000000aU, 0x00000014U, 0x00000013U, 0x00000010U, 0x0004006fU, 0x00000006U,
      0x00000015U, 0x00000014U, 0x00050050U, 0x00000007U, 0x00000016U, 0x00000012U,
      0x00000015U, 0x0003003eU, 0x00000009U, 0x00000016U, 0x0004003dU, 0x00000007U,
      0x0000001fU, 0x00000009U, 0x0005008eU, 0x00000007U, 0x00000021U, 0x0000001fU,
      0x00000020U, 0x00050050U, 0x00000007U, 0x00000023U, 0x00000022U, 0x00000022U,
      0x00050083U, 0x00000007U, 0x00000024U, 0x00000021U, 0x00000023U, 0x00050051U,
      0x00000006U, 0x00000026U, 0x00000024U, 0x00000000U, 0x00050051U, 0x00000006U,
      0x00000027U, 0x00000024U, 0x00000001U, 0x00070050U, 0x00000017U, 0x00000028U,
      0x00000026U, 0x00000027U, 0x00000025U, 0x00000022U, 0x00050041U, 0x00000029U,
      0x0000002aU, 0x0000001dU, 0x0000001eU, 0x0003003eU, 0x0000002aU, 0x00000028U,
      0x000100fdU, 0x00010038U,
   };
   static const uint32_t fs_spv[] = {
      0x07230203U, 0x00010600U, 0x0008000bU, 0x00000058U, 0x00000000U, 0x00020011U,
      0x00000001U, 0x00020011U, 0x0000003dU, 0x00020011U, 0x0000003eU, 0x00020011U,
      0x0000003fU, 0x00020011U, 0x00000040U, 0x00020011U, 0x00000041U, 0x00020011U,
      0x00000044U, 0x0006000bU, 0x00000001U, 0x4c534c47U, 0x6474732eU, 0x3035342eU,
      0x00000000U, 0x0003000eU, 0x00000000U, 0x00000001U, 0x0008000fU, 0x00000004U,
      0x00000004U, 0x6e69616dU, 0x00000000U, 0x0000000aU, 0x0000000dU, 0x00000041U,
      0x00030010U, 0x00000004U, 0x00000007U, 0x00030003U, 0x00000002U, 0x000001c2U,
      0x000a0004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U,
      0x615f7075U, 0x68746972U, 0x6974656dU, 0x00000063U, 0x00090004U, 0x4b5f4c47U,
      0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U, 0x625f7075U, 0x6f6c6c61U,
      0x00000074U, 0x00090004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U,
      0x6f726762U, 0x625f7075U, 0x63697361U, 0x00000000U, 0x00080004U, 0x4b5f4c47U,
      0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U, 0x715f7075U, 0x00646175U,
      0x00090004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U,
      0x735f7075U, 0x66667568U, 0x0000656cU, 0x00080004U, 0x4b5f4c47U, 0x735f5248U,
      0x65646168U, 0x75735f72U, 0x6f726762U, 0x765f7075U, 0x0065746fU, 0x00040005U,
      0x00000004U, 0x6e69616dU, 0x00000000U, 0x00040005U, 0x00000008U, 0x656e616cU,
      0x00000000U, 0x00080005U, 0x0000000aU, 0x535f6c67U, 0x72676275U, 0x4970756fU,
      0x636f766eU, 0x6f697461U, 0x0044496eU, 0x00030005U, 0x0000000cU, 0x00007a73U,
      0x00060005U, 0x0000000dU, 0x535f6c67U, 0x72676275U, 0x5370756fU, 0x00657a69U,
      0x00030005U, 0x00000011U, 0x00000062U, 0x00030005U, 0x0000001aU, 0x00000065U,
      0x00030005U, 0x0000001dU, 0x00006662U, 0x00030005U, 0x00000020U, 0x00000073U,
      0x00030005U, 0x00000022U, 0x00006176U, 0x00030005U, 0x00000029U, 0x00006c76U,
      0x00030005U, 0x0000002fU, 0x00006873U, 0x00030005U, 0x00000034U, 0x00006871U,
      0x00030005U, 0x00000037U, 0x00007671U, 0x00030005U, 0x0000003aU, 0x00006471U,
      0x00030005U, 0x0000003dU, 0x00006271U, 0x00040005U, 0x00000041U, 0x5f74756fU,
      0x006c6f63U, 0x00030047U, 0x0000000aU, 0x00000000U, 0x00040047U, 0x0000000aU,
      0x0000000bU, 0x00000029U, 0x00030047U, 0x0000000aU, 0x0000000eU, 0x00030047U,
      0x0000000bU, 0x00000000U, 0x00030047U, 0x0000000dU, 0x00000000U, 0x00040047U,
      0x0000000dU, 0x0000000bU, 0x00000024U, 0x00030047U, 0x0000000dU, 0x0000000eU,
      0x00030047U, 0x0000000eU, 0x00000000U, 0x00040047U, 0x00000041U, 0x0000001eU,
      0x00000000U, 0x00020013U, 0x00000002U, 0x00030021U, 0x00000003U, 0x00000002U,
      0x00040015U, 0x00000006U, 0x00000020U, 0x00000000U, 0x00040020U, 0x00000007U,
      0x00000007U, 0x00000006U, 0x00040020U, 0x00000009U, 0x00000001U, 0x00000006U,
      0x0004003bU, 0x00000009U, 0x0000000aU, 0x00000001U, 0x0004003bU, 0x00000009U,
      0x0000000dU, 0x00000001U, 0x00040017U, 0x0000000fU, 0x00000006U, 0x00000004U,
      0x00040020U, 0x00000010U, 0x00000007U, 0x0000000fU, 0x0004002bU, 0x00000006U,
      0x00000013U, 0x00000001U, 0x0004002bU, 0x00000006U, 0x00000015U, 0x00000000U,
      0x00020014U, 0x00000016U, 0x0004002bU, 0x00000006U, 0x00000018U, 0x00000003U,
      0x0004002bU, 0x00000006U, 0x00000025U, 0x00000002U, 0x0004002bU, 0x00000006U,
      0x0000002bU, 0x00000020U, 0x00040020U, 0x00000040U, 0x00000003U, 0x0000000fU,
      0x0004003bU, 0x00000040U, 0x00000041U, 0x00000003U, 0x00050036U, 0x00000002U,
      0x00000004U, 0x00000000U, 0x00000003U, 0x000200f8U, 0x00000005U, 0x0004003bU,
      0x00000007U, 0x00000008U, 0x00000007U, 0x0004003bU, 0x00000007U, 0x0000000cU,
      0x00000007U, 0x0004003bU, 0x00000010U, 0x00000011U, 0x00000007U, 0x0004003bU,
      0x00000007U, 0x0000001aU, 0x00000007U, 0x0004003bU, 0x00000007U, 0x0000001dU,
      0x00000007U, 0x0004003bU, 0x00000007U, 0x00000020U, 0x00000007U, 0x0004003bU,
      0x00000007U, 0x00000022U, 0x00000007U, 0x0004003bU, 0x00000007U, 0x00000029U,
      0x00000007U, 0x0004003bU, 0x00000007U, 0x0000002fU, 0x00000007U, 0x0004003bU,
      0x00000007U, 0x00000034U, 0x00000007U, 0x0004003bU, 0x00000007U, 0x00000037U,
      0x00000007U, 0x0004003bU, 0x00000007U, 0x0000003aU, 0x00000007U, 0x0004003bU,
      0x00000007U, 0x0000003dU, 0x00000007U, 0x0004003dU, 0x00000006U, 0x0000000bU,
      0x0000000aU, 0x0003003eU, 0x00000008U, 0x0000000bU, 0x0004003dU, 0x00000006U,
      0x0000000eU, 0x0000000dU, 0x0003003eU, 0x0000000cU, 0x0000000eU, 0x0004003dU,
      0x00000006U, 0x00000012U, 0x00000008U, 0x000500c7U, 0x00000006U, 0x00000014U,
      0x00000012U, 0x00000013U, 0x000500abU, 0x00000016U, 0x00000017U, 0x00000014U,
      0x00000015U, 0x00050153U, 0x0000000fU, 0x00000019U, 0x00000018U, 0x00000017U,
      0x0003003eU, 0x00000011U, 0x00000019U, 0x0004014dU, 0x00000016U, 0x0000001bU,
      0x00000018U, 0x000600a9U, 0x00000006U, 0x0000001cU, 0x0000001bU, 0x00000013U,
      0x00000015U, 0x0003003eU, 0x0000001aU, 0x0000001cU, 0x0004003dU, 0x00000006U,
      0x0000001eU, 0x00000008U, 0x00050152U, 0x00000006U, 0x0000001fU, 0x00000018U,
      0x0000001eU, 0x0003003eU, 0x0000001dU, 0x0000001fU, 0x0006015dU, 0x00000006U,
      0x00000021U, 0x00000018U, 0x00000000U, 0x00000013U, 0x0003003eU, 0x00000020U,
      0x00000021U, 0x0004003dU, 0x00000006U, 0x00000023U, 0x00000008U, 0x000500c7U,
      0x00000006U, 0x00000024U, 0x00000023U, 0x00000018U, 0x000500aaU, 0x00000016U,
      0x00000026U, 0x00000024U, 0x00000025U, 0x0005014fU, 0x00000016U, 0x00000027U,
      0x00000018U, 0x00000026U, 0x000600a9U, 0x00000006U, 0x00000028U, 0x00000027U,
      0x00000013U, 0x00000015U, 0x0003003eU, 0x00000022U, 0x00000028U, 0x0004003dU,
      0x00000006U, 0x0000002aU, 0x0000000cU, 0x000500aeU, 0x00000016U, 0x0000002cU,
      0x0000002aU, 0x0000002bU, 0x0005014eU, 0x00000016U, 0x0000002dU, 0x00000018U,
      0x0000002cU, 0x000600a9U, 0x00000006U, 0x0000002eU, 0x0000002dU, 0x00000013U,
      0x00000015U, 0x0003003eU, 0x00000029U, 0x0000002eU, 0x0004003dU, 0x00000006U,
      0x00000030U, 0x00000008U, 0x0004003dU, 0x00000006U, 0x00000031U, 0x00000008U,
      0x000500c6U, 0x00000006U, 0x00000032U, 0x00000031U, 0x00000013U, 0x00060159U,
      0x00000006U, 0x00000033U, 0x00000018U, 0x00000030U, 0x00000032U, 0x0003003eU,
      0x0000002fU, 0x00000033U, 0x0004003dU, 0x00000006U, 0x00000035U, 0x00000008U,
      0x0006016eU, 0x00000006U, 0x00000036U, 0x00000018U, 0x00000035U, 0x00000015U,
      0x0003003eU, 0x00000034U, 0x00000036U, 0x0004003dU, 0x00000006U, 0x00000038U,
      0x00000008U, 0x0006016eU, 0x00000006U, 0x00000039U, 0x00000018U, 0x00000038U,
      0x00000013U, 0x0003003eU, 0x00000037U, 0x00000039U, 0x0004003dU, 0x00000006U,
      0x0000003bU, 0x00000008U, 0x0006016eU, 0x00000006U, 0x0000003cU, 0x00000018U,
      0x0000003bU, 0x00000025U, 0x0003003eU, 0x0000003aU, 0x0000003cU, 0x0004003dU,
      0x00000006U, 0x0000003eU, 0x00000008U, 0x0006016dU, 0x00000006U, 0x0000003fU,
      0x00000018U, 0x0000003eU, 0x00000015U, 0x0003003eU, 0x0000003dU, 0x0000003fU,
      0x0004003dU, 0x00000006U, 0x00000042U, 0x0000000cU, 0x00050041U, 0x00000007U,
      0x00000043U, 0x00000011U, 0x00000015U, 0x0004003dU, 0x00000006U, 0x00000044U,
      0x00000043U, 0x0004003dU, 0x00000006U, 0x00000045U, 0x0000001aU, 0x000500c6U,
      0x00000006U, 0x00000046U, 0x00000044U, 0x00000045U, 0x0004003dU, 0x00000006U,
      0x00000047U, 0x0000001dU, 0x000500c6U, 0x00000006U, 0x00000048U, 0x00000046U,
      0x00000047U, 0x0004003dU, 0x00000006U, 0x00000049U, 0x00000020U, 0x0004003dU,
      0x00000006U, 0x0000004aU, 0x00000022U, 0x000500c6U, 0x00000006U, 0x0000004bU,
      0x00000049U, 0x0000004aU, 0x0004003dU, 0x00000006U, 0x0000004cU, 0x00000029U,
      0x000500c6U, 0x00000006U, 0x0000004dU, 0x0000004bU, 0x0000004cU, 0x0004003dU,
      0x00000006U, 0x0000004eU, 0x0000002fU, 0x000500c6U, 0x00000006U, 0x0000004fU,
      0x0000004dU, 0x0000004eU, 0x0004003dU, 0x00000006U, 0x00000050U, 0x00000034U,
      0x0004003dU, 0x00000006U, 0x00000051U, 0x00000037U, 0x000500c6U, 0x00000006U,
      0x00000052U, 0x00000050U, 0x00000051U, 0x0004003dU, 0x00000006U, 0x00000053U,
      0x0000003aU, 0x000500c6U, 0x00000006U, 0x00000054U, 0x00000052U, 0x00000053U,
      0x0004003dU, 0x00000006U, 0x00000055U, 0x0000003dU, 0x000500c6U, 0x00000006U,
      0x00000056U, 0x00000054U, 0x00000055U, 0x00070050U, 0x0000000fU, 0x00000057U,
      0x00000042U, 0x00000048U, 0x0000004fU, 0x00000056U, 0x0003003eU, 0x00000041U,
      0x00000057U, 0x000100fdU, 0x00010038U,
   };

   VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
   VkShaderModuleCreateInfo vs_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(vs_spv),
      .pCode = vs_spv,
   };
   VkShaderModuleCreateInfo fs_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(fs_spv),
      .pCode = fs_spv,
   };
   assert(p_vkCreateShaderModule(device, &vs_ci, NULL, &vs_mod) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &fs_ci, NULL, &fs_mod) == VK_SUCCESS);

   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipelineLayoutCreateInfo lci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
   assert(p_vkCreatePipelineLayout(device, &lci, NULL, &layout) == VK_SUCCESS);

   VkAttachmentDescription att = {
      .format = VK_FORMAT_R32G32B32A32_UINT,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   VkAttachmentReference cref = {
      .attachment = 0U,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U,
      .pColorAttachments = &cref,
   };
   VkRenderPass rp = VK_NULL_HANDLE;
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U,
      .pAttachments = &att,
      .subpassCount = 1U,
      .pSubpasses = &subpass,
   };
   assert(p_vkCreateRenderPass(device, &rpci, NULL, &rp) == VK_SUCCESS);

   VkPipelineCache cache = VK_NULL_HANDLE;
   VkPipelineCacheCreateInfo pcci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
   assert(p_vkCreatePipelineCache(device, &pcci, NULL, &cache) == VK_SUCCESS);

   const struct {
      uint32_t req_sg;
      VkPipelineShaderStageCreateFlags flags;
      uint32_t expected_sg;
   } cases[] = {
      { 0U, 0U, 128U },
      { 0U, VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT, 128U },
      { 32U, 0U, 32U },
      { 64U, 0U, 64U },
      { 128U, 0U, 128U },
   };

   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkViewport vp = { 0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f };
   VkRect2D sc = { { 0, 0 }, { 16U, 16U } };
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1U,
      .pViewports = &vp,
      .scissorCount = 1U,
      .pScissors = &sc,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState cba = {
      .colorWriteMask = 0xfU,
   };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1U,
      .pAttachments = &cba,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
         .requiredSubgroupSize = cases[i].req_sg,
      };
      VkPipelineShaderStageCreateInfo stages[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vs_mod,
            .pName = "main",
         },
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = cases[i].req_sg ? &rss : NULL,
            .flags = cases[i].flags,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = fs_mod,
            .pName = "main",
         },
      };
      VkGraphicsPipelineCreateInfo gpci = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
         .stageCount = 2U,
         .pStages = stages,
         .pVertexInputState = &vi,
         .pInputAssemblyState = &ia,
         .pViewportState = &vps,
         .pRasterizationState = &rs,
         .pMultisampleState = &ms,
         .pColorBlendState = &cb,
         .layout = layout,
         .renderPass = rp,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      VkResult res = p_vkCreateGraphicsPipelines(device, cache, 1U, &gpci, NULL, &pipe);
      assert(res == VK_SUCCESS && pipe != VK_NULL_HANDLE);

      uint32_t exec_cnt = 0U;
      assert(p_get_exec(device, &(VkPipelineInfoKHR){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
         .pipeline = pipe,
      }, &exec_cnt, NULL) == VK_SUCCESS);
      assert(exec_cnt == 2U);
      VkPipelineExecutablePropertiesKHR exec_props[2] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
      };
      assert(p_get_exec(device, &(VkPipelineInfoKHR){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
         .pipeline = pipe,
      }, &exec_cnt, exec_props) == VK_SUCCESS);
      bool found_fs = false;
      for (uint32_t e = 0; e < exec_cnt; e++) {
         if (exec_props[e].stages == VK_SHADER_STAGE_FRAGMENT_BIT) {
            assert(exec_props[e].subgroupSize == cases[i].expected_sg);
            found_fs = true;
         }
      }
      assert(found_fs);
      p_vkDestroyPipeline(device, pipe, NULL);
   }

   p_vkDestroyPipelineCache(device, cache, NULL);
   p_vkDestroyRenderPass(device, rp, NULL);
   p_vkDestroyPipelineLayout(device, layout, NULL);
   p_vkDestroyShaderModule(device, fs_mod, NULL);
   p_vkDestroyShaderModule(device, vs_mod, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   fprintf(stderr, "PASS: FS subgroups and SSC (32/64/128)\n");
}

static int
run_tess_prefix_order_child(const char *bvnc)
{
   assert(setenv("PVR_SHIM_DEVICE_BVNC", bvnc, 1) == 0);
   assert(setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) == 0);
   assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);

   void *vk_lib = dlopen("libvulkan_powervr_mesa.so", RTLD_NOW | RTLD_LOCAL);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vk_icdGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(NULL, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };
   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&ici, NULL, &instance) == VK_SUCCESS);

   PFN_vkDestroyInstance p_vkDestroyInstance =
      (PFN_vkDestroyInstance)p_vkGetInstanceProcAddr(instance, "vkDestroyInstance");
   PFN_vkEnumeratePhysicalDevices p_vkEnumeratePhysicalDevices =
      (PFN_vkEnumeratePhysicalDevices)p_vkGetInstanceProcAddr(instance, "vkEnumeratePhysicalDevices");
   PFN_vkGetPhysicalDeviceMemoryProperties p_vkGetPhysicalDeviceMemoryProperties =
      (PFN_vkGetPhysicalDeviceMemoryProperties)p_vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceMemoryProperties");
   PFN_vkCreateDevice p_vkCreateDevice =
      (PFN_vkCreateDevice)p_vkGetInstanceProcAddr(instance, "vkCreateDevice");
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr =
      (PFN_vkGetDeviceProcAddr)p_vkGetInstanceProcAddr(instance, "vkGetDeviceProcAddr");

   uint32_t pd_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   assert(p_vkEnumeratePhysicalDevices(instance, &pd_count, &pdev) == VK_SUCCESS && pd_count >= 1U);
   VkPhysicalDeviceMemoryProperties mem_props = { 0 };
   p_vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);

   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0U,
      .queueCount = 1U,
      .pQueuePriorities = &qprio,
   };
   const VkPhysicalDeviceFeatures features = {
      .tessellationShader = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &qci,
      .pEnabledFeatures = &features,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dci, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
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
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdPushConstants);
   LOAD_DEV(vkCmdBindVertexBuffers);
   LOAD_DEV(vkCmdDraw);

   static const uint32_t spv_vs[] = {
      0x07230203,0x00010000,0x0008000b,0x0000001f,0x00000000,0x00020011,0x00000001,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x0009000f,0x00000000,0x00000004,0x6e69616d,0x00000000,0x0000000d,0x00000012,0x0000001b,
      0x0000001d,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,
      0x00060005,0x0000000b,0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x0000000b,
      0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,0x0000000b,0x00000001,0x505f6c67,
      0x746e696f,0x657a6953,0x00000000,0x00070006,0x0000000b,0x00000002,0x435f6c67,0x4470696c,
      0x61747369,0x0065636e,0x00070006,0x0000000b,0x00000003,0x435f6c67,0x446c6c75,0x61747369,
      0x0065636e,0x00030005,0x0000000d,0x00000000,0x00030005,0x00000012,0x00736f70,0x00040005,
      0x0000001b,0x6c6f6376,0x00000000,0x00030005,0x0000001d,0x006c6f63,0x00030047,0x0000000b,
      0x00000002,0x00050048,0x0000000b,0x00000000,0x0000000b,0x00000000,0x00050048,0x0000000b,
      0x00000001,0x0000000b,0x00000001,0x00050048,0x0000000b,0x00000002,0x0000000b,0x00000003,
      0x00050048,0x0000000b,0x00000003,0x0000000b,0x00000004,0x00040047,0x00000012,0x0000001e,
      0x00000000,0x00040047,0x0000001b,0x0000001e,0x00000000,0x00040047,0x0000001d,0x0000001e,
      0x00000001,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,0x00000006,
      0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,0x00040015,0x00000008,0x00000020,
      0x00000000,0x0004002b,0x00000008,0x00000009,0x00000001,0x0004001c,0x0000000a,0x00000006,
      0x00000009,0x0006001e,0x0000000b,0x00000007,0x00000006,0x0000000a,0x0000000a,0x00040020,
      0x0000000c,0x00000003,0x0000000b,0x0004003b,0x0000000c,0x0000000d,0x00000003,0x00040015,
      0x0000000e,0x00000020,0x00000001,0x0004002b,0x0000000e,0x0000000f,0x00000000,0x00040017,
      0x00000010,0x00000006,0x00000002,0x00040020,0x00000011,0x00000001,0x00000010,0x0004003b,
      0x00000011,0x00000012,0x00000001,0x0004002b,0x00000006,0x00000014,0x00000000,0x0004002b,
      0x00000006,0x00000015,0x3f800000,0x00040020,0x00000019,0x00000003,0x00000007,0x0004003b,
      0x00000019,0x0000001b,0x00000003,0x00040020,0x0000001c,0x00000001,0x00000007,0x0004003b,
      0x0000001c,0x0000001d,0x00000001,0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,
      0x000200f8,0x00000005,0x0004003d,0x00000010,0x00000013,0x00000012,0x00050051,0x00000006,
      0x00000016,0x00000013,0x00000000,0x00050051,0x00000006,0x00000017,0x00000013,0x00000001,
      0x00070050,0x00000007,0x00000018,0x00000016,0x00000017,0x00000014,0x00000015,0x00050041,
      0x00000019,0x0000001a,0x0000000d,0x0000000f,0x0003003e,0x0000001a,0x00000018,0x0004003d,
      0x00000007,0x0000001e,0x0000001d,0x0003003e,0x0000001b,0x0000001e,0x000100fd,0x00010038
   };
   static const uint32_t spv_tcs_tri[] = {
      0x07230203,0x00010000,0x0008000b,0x00000050,0x00000000,0x00020011,0x00000003,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x000d000f,0x00000001,0x00000004,0x6e69616d,0x00000000,0x0000000f,0x00000012,0x00000019,
      0x00000022,0x00000026,0x00000033,0x00000039,0x0000004c,0x00040010,0x00000004,0x0000001a,
      0x00000003,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,
      0x00060005,0x0000000b,0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x0000000b,
      0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,0x0000000b,0x00000001,0x505f6c67,
      0x746e696f,0x657a6953,0x00000000,0x00070006,0x0000000b,0x00000002,0x435f6c67,0x4470696c,
      0x61747369,0x0065636e,0x00070006,0x0000000b,0x00000003,0x435f6c67,0x446c6c75,0x61747369,
      0x0065636e,0x00040005,0x0000000f,0x6f5f6c67,0x00007475,0x00060005,0x00000012,0x495f6c67,
      0x636f766e,0x6f697461,0x0044496e,0x00060005,0x00000015,0x505f6c67,0x65567265,0x78657472,
      0x00000000,0x00060006,0x00000015,0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,
      0x00000015,0x00000001,0x505f6c67,0x746e696f,0x657a6953,0x00000000,0x00070006,0x00000015,
      0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,0x00070006,0x00000015,0x00000003,
      0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00040005,0x00000019,0x695f6c67,0x0000006e,
      0x00040005,0x00000022,0x635f6374,0x00006c6f,0x00040005,0x00000026,0x6c6f6376,0x00000000,
      0x00040005,0x00000033,0x69745f70,0x0000746e,0x00070005,0x00000039,0x545f6c67,0x4c737365,
      0x6c657665,0x6574754f,0x00000072,0x00030005,0x0000003a,0x00004350,0x00040006,0x0000003a,
      0x00000000,0x006c766c,0x00030005,0x0000003c,0x00006370,0x00070005,0x0000004c,0x545f6c67,
      0x4c737365,0x6c657665,0x656e6e49,0x00000072,0x00030047,0x0000000b,0x00000002,0x00050048,
      0x0000000b,0x00000000,0x0000000b,0x00000000,0x00050048,0x0000000b,0x00000001,0x0000000b,
      0x00000001,0x00050048,0x0000000b,0x00000002,0x0000000b,0x00000003,0x00050048,0x0000000b,
      0x00000003,0x0000000b,0x00000004,0x00040047,0x00000012,0x0000000b,0x00000008,0x00030047,
      0x00000015,0x00000002,0x00050048,0x00000015,0x00000000,0x0000000b,0x00000000,0x00050048,
      0x00000015,0x00000001,0x0000000b,0x00000001,0x00050048,0x00000015,0x00000002,0x0000000b,
      0x00000003,0x00050048,0x00000015,0x00000003,0x0000000b,0x00000004,0x00040047,0x00000022,
      0x0000001e,0x00000000,0x00040047,0x00000026,0x0000001e,0x00000000,0x00030047,0x00000033,
      0x0000000f,0x00040047,0x00000033,0x0000001e,0x00000001,0x00040047,0x00000039,0x0000000b,
      0x0000000b,0x00030047,0x00000039,0x0000000f,0x00030047,0x0000003a,0x00000002,0x00050048,
      0x0000003a,0x00000000,0x00000023,0x00000000,0x00040047,0x0000004c,0x0000000b,0x0000000c,
      0x00030047,0x0000004c,0x0000000f,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,
      0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,0x00040015,
      0x00000008,0x00000020,0x00000000,0x0004002b,0x00000008,0x00000009,0x00000001,0x0004001c,
      0x0000000a,0x00000006,0x00000009,0x0006001e,0x0000000b,0x00000007,0x00000006,0x0000000a,
      0x0000000a,0x0004002b,0x00000008,0x0000000c,0x00000003,0x0004001c,0x0000000d,0x0000000b,
      0x0000000c,0x00040020,0x0000000e,0x00000003,0x0000000d,0x0004003b,0x0000000e,0x0000000f,
      0x00000003,0x00040015,0x00000010,0x00000020,0x00000001,0x00040020,0x00000011,0x00000001,
      0x00000010,0x0004003b,0x00000011,0x00000012,0x00000001,0x0004002b,0x00000010,0x00000014,
      0x00000000,0x0006001e,0x00000015,0x00000007,0x00000006,0x0000000a,0x0000000a,0x0004002b,
      0x00000008,0x00000016,0x00000020,0x0004001c,0x00000017,0x00000015,0x00000016,0x00040020,
      0x00000018,0x00000001,0x00000017,0x0004003b,0x00000018,0x00000019,0x00000001,0x00040020,
      0x0000001b,0x00000001,0x00000007,0x00040020,0x0000001e,0x00000003,0x00000007,0x0004001c,
      0x00000020,0x00000007,0x0000000c,0x00040020,0x00000021,0x00000003,0x00000020,0x0004003b,
      0x00000021,0x00000022,0x00000003,0x0004001c,0x00000024,0x00000007,0x00000016,0x00040020,
      0x00000025,0x00000001,0x00000024,0x0004003b,0x00000025,0x00000026,0x00000001,0x0004002b,
      0x00000008,0x0000002b,0x00000002,0x0004002b,0x00000008,0x0000002c,0x00000004,0x0004002b,
      0x00000008,0x0000002d,0x00000000,0x00020014,0x0000002f,0x0004003b,0x0000001e,0x00000033,
      0x00000003,0x0004002b,0x00000006,0x00000034,0x00000000,0x0004002b,0x00000006,0x00000035,
      0x3e800000,0x0007002c,0x00000007,0x00000036,0x00000034,0x00000035,0x00000034,0x00000034,
      0x0004001c,0x00000037,0x00000006,0x0000002c,0x00040020,0x00000038,0x00000003,0x00000037,
      0x0004003b,0x00000038,0x00000039,0x00000003,0x0003001e,0x0000003a,0x00000006,0x00040020,
      0x0000003b,0x00000009,0x0000003a,0x0004003b,0x0000003b,0x0000003c,0x00000009,0x00040020,
      0x0000003d,0x00000009,0x00000006,0x00040020,0x00000040,0x00000003,0x00000006,0x0004002b,
      0x00000010,0x00000042,0x00000001,0x0004002b,0x00000010,0x00000046,0x00000002,0x0004001c,
      0x0000004a,0x00000006,0x0000002b,0x00040020,0x0000004b,0x00000003,0x0000004a,0x0004003b,
      0x0000004b,0x0000004c,0x00000003,0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,
      0x000200f8,0x00000005,0x0004003d,0x00000010,0x00000013,0x00000012,0x0004003d,0x00000010,
      0x0000001a,0x00000012,0x00060041,0x0000001b,0x0000001c,0x00000019,0x0000001a,0x00000014,
      0x0004003d,0x00000007,0x0000001d,0x0000001c,0x00060041,0x0000001e,0x0000001f,0x0000000f,
      0x00000013,0x00000014,0x0003003e,0x0000001f,0x0000001d,0x0004003d,0x00000010,0x00000023,
      0x00000012,0x0004003d,0x00000010,0x00000027,0x00000012,0x00050041,0x0000001b,0x00000028,
      0x00000026,0x00000027,0x0004003d,0x00000007,0x00000029,0x00000028,0x00050041,0x0000001e,
      0x0000002a,0x00000022,0x00000023,0x0003003e,0x0000002a,0x00000029,0x000400e0,0x0000002b,
      0x0000002c,0x0000002d,0x0004003d,0x00000010,0x0000002e,0x00000012,0x000500aa,0x0000002f,
      0x00000030,0x0000002e,0x00000014,0x000300f7,0x00000032,0x00000000,0x000400fa,0x00000030,
      0x00000031,0x00000032,0x000200f8,0x00000031,0x0003003e,0x00000033,0x00000036,0x00050041,
      0x0000003d,0x0000003e,0x0000003c,0x00000014,0x0004003d,0x00000006,0x0000003f,0x0000003e,
      0x00050041,0x00000040,0x00000041,0x00000039,0x00000014,0x0003003e,0x00000041,0x0000003f,
      0x00050041,0x0000003d,0x00000043,0x0000003c,0x00000014,0x0004003d,0x00000006,0x00000044,
      0x00000043,0x00050041,0x00000040,0x00000045,0x00000039,0x00000042,0x0003003e,0x00000045,
      0x00000044,0x00050041,0x0000003d,0x00000047,0x0000003c,0x00000014,0x0004003d,0x00000006,
      0x00000048,0x00000047,0x00050041,0x00000040,0x00000049,0x00000039,0x00000046,0x0003003e,
      0x00000049,0x00000048,0x00050041,0x0000003d,0x0000004d,0x0000003c,0x00000014,0x0004003d,
      0x00000006,0x0000004e,0x0000004d,0x00050041,0x00000040,0x0000004f,0x0000004c,0x00000014,
      0x0003003e,0x0000004f,0x0000004e,0x000200f9,0x00000032,0x000200f8,0x00000032,0x000100fd,
      0x00010038
   };
   static const uint32_t spv_tes_iso[] = {
      0x07230203,0x00010000,0x0008000b,0x00000032,0x00000000,0x00020011,0x00000003,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x000a000f,0x00000002,0x00000004,0x6e69616d,0x00000000,0x0000000d,0x0000001f,0x00000029,
      0x0000002d,0x00000031,0x00030010,0x00000004,0x00000019,0x00030010,0x00000004,0x00000001,
      0x00030010,0x00000004,0x00000005,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,
      0x6e69616d,0x00000000,0x00030005,0x00000008,0x00000078,0x00060005,0x0000000d,0x545f6c67,
      0x43737365,0x64726f6f,0x00000000,0x00030005,0x00000014,0x00000079,0x00060005,0x0000001d,
      0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x0000001d,0x00000000,0x505f6c67,
      0x7469736f,0x006e6f69,0x00070006,0x0000001d,0x00000001,0x505f6c67,0x746e696f,0x657a6953,
      0x00000000,0x00070006,0x0000001d,0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,
      0x00070006,0x0000001d,0x00000003,0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00030005,
      0x0000001f,0x00000000,0x00040005,0x00000029,0x6f6c6f63,0x00000072,0x00040005,0x0000002d,
      0x635f6374,0x00006c6f,0x00040005,0x00000031,0x69745f70,0x0000746e,0x00040047,0x0000000d,
      0x0000000b,0x0000000d,0x00030047,0x0000001d,0x00000002,0x00050048,0x0000001d,0x00000000,
      0x0000000b,0x00000000,0x00050048,0x0000001d,0x00000001,0x0000000b,0x00000001,0x00050048,
      0x0000001d,0x00000002,0x0000000b,0x00000003,0x00050048,0x0000001d,0x00000003,0x0000000b,
      0x00000004,0x00040047,0x00000029,0x0000001e,0x00000000,0x00040047,0x0000002d,0x0000001e,
      0x00000000,0x00030047,0x00000031,0x0000000f,0x00040047,0x00000031,0x0000001e,0x00000001,
      0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,0x00000006,0x00000020,
      0x00040020,0x00000007,0x00000007,0x00000006,0x0004002b,0x00000006,0x00000009,0xbf4ccccd,
      0x0004002b,0x00000006,0x0000000a,0x3f4ccccd,0x00040017,0x0000000b,0x00000006,0x00000003,
      0x00040020,0x0000000c,0x00000001,0x0000000b,0x0004003b,0x0000000c,0x0000000d,0x00000001,
      0x00040015,0x0000000e,0x00000020,0x00000000,0x0004002b,0x0000000e,0x0000000f,0x00000000,
      0x00040020,0x00000010,0x00000001,0x00000006,0x0004002b,0x00000006,0x00000015,0xbf000000,
      0x0004002b,0x00000006,0x00000016,0x3f000000,0x0004002b,0x0000000e,0x00000017,0x00000001,
      0x00040017,0x0000001b,0x00000006,0x00000004,0x0004001c,0x0000001c,0x00000006,0x00000017,
      0x0006001e,0x0000001d,0x0000001b,0x00000006,0x0000001c,0x0000001c,0x00040020,0x0000001e,
      0x00000003,0x0000001d,0x0004003b,0x0000001e,0x0000001f,0x00000003,0x00040015,0x00000020,
      0x00000020,0x00000001,0x0004002b,0x00000020,0x00000021,0x00000000,0x0004002b,0x00000006,
      0x00000024,0x00000000,0x0004002b,0x00000006,0x00000025,0x3f800000,0x00040020,0x00000027,
      0x00000003,0x0000001b,0x0004003b,0x00000027,0x00000029,0x00000003,0x0004002b,0x0000000e,0x0000002a,
      0x00000020,0x0004001c,0x0000002b,0x0000001b,0x0000002a,0x00040020,0x0000002c,0x00000001,0x0000002b,
      0x0004003b,0x0000002c,0x0000002d,0x00000001,0x00040020,0x0000002e,0x00000001,0x0000001b,
      0x0004003b,0x0000002e,0x00000031,0x00000001,0x00050036,0x00000002,0x00000004,0x00000000,
      0x00000003,0x000200f8,0x00000005,0x0004003b,0x00000007,0x00000008,0x00000007,0x0004003b,
      0x00000007,0x00000014,0x00000007,0x00050041,0x00000010,0x00000011,0x0000000d,0x0000000f,
      0x0004003d,0x00000006,0x00000012,0x00000011,0x0008000c,0x00000006,0x00000013,0x00000001,
      0x0000002e,0x00000009,0x0000000a,0x00000012,0x0003003e,0x00000008,0x00000013,0x00050041,
      0x00000010,0x00000018,0x0000000d,0x00000017,0x0004003d,0x00000006,0x00000019,0x00000018,
      0x0008000c,0x00000006,0x0000001a,0x00000001,0x0000002e,0x00000015,0x00000016,0x00000019,
      0x0003003e,0x00000014,0x0000001a,0x0004003d,0x00000006,0x00000022,0x00000008,0x0004003d,
      0x00000006,0x00000023,0x00000014,0x00070050,0x0000001b,0x00000026,0x00000022,0x00000023,
      0x00000024,0x00000025,0x00050041,0x00000027,0x00000028,0x0000001f,0x00000021,0x0003003e,
      0x00000028,0x00000026,0x00050041,0x0000002e,0x0000002f,0x0000002d,0x00000021,0x0004003d,
      0x0000001b,0x00000030,0x0000002f,0x0003003e,0x00000029,0x00000030,0x000100fd,0x00010038
   };
   static const uint32_t spv_fs[] = {
      0x07230203,0x00010000,0x0008000b,0x0000000d,0x00000000,0x00020011,0x00000001,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x0006000f,0x00000004,0x00000004,0x6e69616d,0x00000000,0x00000009,0x00030010,0x00000004,
      0x00000007,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,
      0x00040005,0x00000009,0x74756f43,0x00000000,0x00040047,0x00000009,0x0000001e,0x00000000,
      0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,0x00000006,0x00000020,
      0x00040017,0x00000007,0x00000006,0x00000004,0x00040020,0x00000008,0x00000003,0x00000007,
      0x0004003b,0x00000008,0x00000009,0x00000003,0x0004002b,0x00000006,0x0000000a,0x3f800000,
      0x0004002b,0x00000006,0x0000000b,0x00000000,0x00050036,0x00000002,0x00000004,0x00000000,
      0x00000003,0x000200f8,0x00000005,0x00070050,0x00000007,0x0000000c,0x0000000a,0x0000000b,
      0x0000000b,0x0000000a,0x0003003e,0x00000009,0x0000000c,0x000100fd,0x00010038
   };

   VkShaderModule vsm = VK_NULL_HANDLE, tcs = VK_NULL_HANDLE,
                  tes = VK_NULL_HANDLE, fsm = VK_NULL_HANDLE;
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_vs), .pCode = spv_vs,
   }, NULL, &vsm) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_tcs_tri), .pCode = spv_tcs_tri,
   }, NULL, &tcs) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_tes_iso), .pCode = spv_tes_iso,
   }, NULL, &tes) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_fs), .pCode = spv_fs,
   }, NULL, &fsm) == VK_SUCCESS);

   const VkAttachmentDescription att = {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkAttachmentReference cref = { 0U, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   const VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U,
      .pColorAttachments = &cref,
   };
   VkRenderPass rp = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U, .pAttachments = &att,
      .subpassCount = 1U, .pSubpasses = &sub,
   }, NULL, &rp) == VK_SUCCESS);

   VkImage img = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64U, 24U, 1U },
      .mipLevels = 1U, .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   }, NULL, &img) == VK_SUCCESS);
   VkMemoryRequirements img_mr = { 0 };
   p_vkGetImageMemoryRequirements(device, img, &img_mr);
   uint32_t img_mt = 0U;
   while (img_mt < mem_props.memoryTypeCount &&
          !(img_mr.memoryTypeBits & (1U << img_mt)))
      img_mt++;
   assert(img_mt < mem_props.memoryTypeCount);
   VkDeviceMemory img_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = img_mr.size, .memoryTypeIndex = img_mt,
   }, NULL, &img_mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, img, img_mem, 0U) == VK_SUCCESS);
   VkImageView iv = VK_NULL_HANDLE;
   assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
   }, NULL, &iv) == VK_SUCCESS);
   VkFramebuffer fb = VK_NULL_HANDLE;
   assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp, .attachmentCount = 1U, .pAttachments = &iv,
      .width = 64U, .height = 24U, .layers = 1U,
   }, NULL, &fb) == VK_SUCCESS);

   VkBuffer vb = VK_NULL_HANDLE;
   assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 256U, .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
   }, NULL, &vb) == VK_SUCCESS);
   VkMemoryRequirements vb_mr = { 0 };
   p_vkGetBufferMemoryRequirements(device, vb, &vb_mr);
   uint32_t vb_mt = 0U;
   while (vb_mt < mem_props.memoryTypeCount &&
          !(vb_mr.memoryTypeBits & (1U << vb_mt)))
      vb_mt++;
   assert(vb_mt < mem_props.memoryTypeCount);
   VkDeviceMemory vb_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = vb_mr.size, .memoryTypeIndex = vb_mt,
   }, NULL, &vb_mem) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, vb, vb_mem, 0U) == VK_SUCCESS);

   const VkPushConstantRange pcr = {
      .stageFlags = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
      .offset = 0U, .size = 4U,
   };
   VkPipelineLayout pl = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1U, .pPushConstantRanges = &pcr,
   }, NULL, &pl) == VK_SUCCESS);

   const VkPipelineShaderStageCreateInfo stages[4] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vsm, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, .module = tcs, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, .module = tes, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fsm, .pName = "main" },
   };
   const VkVertexInputBindingDescription vbind = {
      .binding = 0U, .stride = 24U, .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
   };
   const VkVertexInputAttributeDescription vattrs[2] = {
      { .location = 0U, .binding = 0U, .format = VK_FORMAT_R32G32_SFLOAT, .offset = 0U },
      { .location = 1U, .binding = 0U, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 8U },
   };
   const VkViewport vp = { 0.0f, 0.0f, 64.0f, 24.0f, 0.0f, 1.0f };
   const VkRect2D sc = { { 0, 0 }, { 64U, 24U } };
   const VkPipelineColorBlendAttachmentState cb_att = { .colorWriteMask = 0xFU };
   VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthWriteEnable = VK_FALSE,
   };
   VkGraphicsPipelineCreateInfo gp_ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 4U, .pStages = stages,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
         .vertexBindingDescriptionCount = 1U, .pVertexBindingDescriptions = &vbind,
         .vertexAttributeDescriptionCount = 2U, .pVertexAttributeDescriptions = vattrs,
      },
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
      },
      .pTessellationState = &(VkPipelineTessellationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
         .patchControlPoints = 3U,
      },
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U, .pViewports = &vp,
         .scissorCount = 1U, .pScissors = &sc,
      },
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .polygonMode = VK_POLYGON_MODE_FILL,
         .cullMode = VK_CULL_MODE_NONE,
         .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
         .lineWidth = 1.0f,
      },
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      },
      .pDepthStencilState = &ds,
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U, .pAttachments = &cb_att,
      },
      .layout = pl, .renderPass = rp,
   };

   VkPipeline p_a = VK_NULL_HANDLE, p_b = VK_NULL_HANDLE;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &gp_ci, NULL, &p_a) == VK_SUCCESS);
   ds.depthWriteEnable = VK_TRUE;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &gp_ci, NULL, &p_b) == VK_SUCCESS);

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   /* Before the first non-grid draw, prefix pass is lazily compiled. */
   assert(pvr_dev->volcanic.tess_prefix_pipeline == NULL);

   VkCommandPool cp = VK_NULL_HANDLE;
   assert(p_vkCreateCommandPool(device, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = 0U,
   }, NULL, &cp) == VK_SUCCESS);
   VkCommandBuffer cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   }, &cb) == VK_SUCCESS);

   const VkClearValue clear = { 0 };
   const VkDeviceSize vb_off = 0U;
   const float lvl = 3.375f;
   assert(p_vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(cb, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp, .framebuffer = fb,
      .renderArea = { { 0, 0 }, { 64U, 24U } },
      .clearValueCount = 1U, .pClearValues = &clear,
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_a);
   p_vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, 0U, 4U, &lvl);
   p_vkCmdBindVertexBuffers(cb, 0U, 1U, &vb, &vb_off);
   p_vkCmdDraw(cb, 6U, 1U, 0U, 0U);
   struct pvr_volcanic_pipeline *pfx = pvr_dev->volcanic.tess_prefix_pipeline;
   assert(pfx != NULL);
   assert(pfx->layout == NULL);
   assert(pfx->compute.workgroup_size[0] == PVR_VOLCANIC_TESS_WORKGROUP_SIZE);
   assert(pfx->compute.binary_size > 0U && pfx->compute.binary_copy != NULL);

   p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_b);
   p_vkCmdDraw(cb, 6U, 1U, 0U, 0U);
   assert(pvr_dev->volcanic.tess_prefix_pipeline == pfx);
   p_vkCmdEndRenderPass(cb);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);

   struct pvr_volcanic_cmd_buffer *drv_cb = pvr_volcanic_cmd_buffer_from_handle(cb);
   uint32_t prepass_dispatches = 0U;
   list_for_each_entry (struct pvr_volcanic_sub_cmd, sc, &drv_cb->sub_cmds, link) {
      if (sc->type == PVR_SUB_CMD_TYPE_COMPUTE)
         prepass_dispatches += sc->dispatch_count;
   }
   /* 4 dispatches per non-grid draw: Pass 1, Pass 1.5 (prefix sum), Pass 2 (gen), Pass 3 (TES). */
   assert(prepass_dispatches == 8U);

   printf("TESS_PREFIX[%s]: binary=%u wg=%u nir=%u temps=%u shareds=%u dispatches=%u\n",
          bvnc, pfx->compute.binary_size, pfx->compute.workgroup_size[0],
          pfx->compute.nir_instr_count, pfx->compute.usc_temps,
          pfx->compute.usc_shareds, prepass_dispatches);

   p_vkDestroyPipeline(device, p_a, NULL);
   assert(pvr_dev->volcanic.tess_prefix_pipeline == pfx);
   p_vkDestroyPipeline(device, p_b, NULL);
   p_vkDestroyCommandPool(device, cp, NULL);
   p_vkDestroyPipelineLayout(device, pl, NULL);
   p_vkDestroyFramebuffer(device, fb, NULL);
   p_vkDestroyImageView(device, iv, NULL);
   p_vkDestroyImage(device, img, NULL);
   p_vkFreeMemory(device, img_mem, NULL);
   p_vkDestroyBuffer(device, vb, NULL);
   p_vkFreeMemory(device, vb_mem, NULL);
   p_vkDestroyRenderPass(device, rp, NULL);
   p_vkDestroyShaderModule(device, vsm, NULL);
   p_vkDestroyShaderModule(device, tcs, NULL);
   p_vkDestroyShaderModule(device, tes, NULL);
   p_vkDestroyShaderModule(device, fsm, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);
   return 0;
}

static void
check_tess_prefix_order_dispatch(const char *bvnc)
{
   fflush(stdout);
   pid_t child = fork();
   assert(child >= 0);
   if (child == 0) {
      int rc = run_tess_prefix_order_child(bvnc);
      fflush(stdout);
      _exit(rc);
   }
   int st = 0;
   assert(waitpid(child, &st, 0) == child);
   assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
   printf("PASS: %s tess prefix-sum pass shared and dispatched (4 passes/draw)\n", bvnc);
}


static void check_all_stage_subgroups_and_ssc(void)
{
   assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
   assert(setenv("PVR_VOLCANIC_BVNC", "71.2.2448.1212", 1) == 0);
   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&ici, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkGetPhysicalDeviceProperties2);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pdev_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   assert(p_vkEnumeratePhysicalDevices(instance, &pdev_count, &pdev) == VK_SUCCESS);

   VkPhysicalDeviceVulkan11Properties props11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
   };
   VkPhysicalDeviceVulkan13Properties props13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
      .pNext = &props11,
   };
   VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &props13,
   };
   p_vkGetPhysicalDeviceProperties2(pdev, &props2);
   assert(props11.subgroupSize == 128U);
   assert(props11.subgroupSupportedStages ==
          (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT));
   assert((props11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_QUAD_BIT) != 0U);
   assert(props11.subgroupQuadOperationsInAllStages);
   assert(props13.minSubgroupSize == 32U);
   assert(props13.maxSubgroupSize == 128U);
   assert(props13.requiredSubgroupSizeStages ==
          (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT));

   VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
      .pipelineExecutableInfo = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features feat13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &pep_feat,
      .subgroupSizeControl = VK_TRUE,
      .computeFullSubgroups = VK_TRUE,
   };
   VkPhysicalDeviceFeatures2 feat2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &feat13,
      .features = {
         .tessellationShader = VK_TRUE,
         .geometryShader = VK_TRUE,
      },
   };
   const char *dev_exts[] = { VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME };
   const float qprio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0U,
      .queueCount = 1U,
      .pQueuePriorities = &qprio,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &feat2,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(dev_exts),
      .ppEnabledExtensionNames = dev_exts,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &dci, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   PFN_vkGetPipelineExecutablePropertiesKHR p_get_exec =
      (PFN_vkGetPipelineExecutablePropertiesKHR)
         p_vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR");
   assert(p_get_exec != NULL);

   static const uint32_t vs_spv[] = {
      0x07230203U, 0x00010600U, 0x0008000bU, 0x0000004dU, 0x00000000U, 0x00020011U,
      0x00000001U, 0x00020011U, 0x0000003dU, 0x00020011U, 0x0000003eU, 0x00020011U,
      0x0000003fU, 0x00020011U, 0x00000040U, 0x00020011U, 0x00000041U, 0x00020011U,
      0x00000044U, 0x0006000bU, 0x00000001U, 0x4c534c47U, 0x6474732eU, 0x3035342eU,
      0x00000000U, 0x0003000eU, 0x00000000U, 0x00000001U, 0x0009000fU, 0x00000000U,
      0x00000004U, 0x6e69616dU, 0x00000000U, 0x0000000aU, 0x00000026U, 0x00000038U,
      0x00000045U, 0x00030003U, 0x00000002U, 0x000001c2U, 0x000a0004U, 0x4b5f4c47U,
      0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U, 0x615f7075U, 0x68746972U,
      0x6974656dU, 0x00000063U, 0x00090004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U,
      0x75735f72U, 0x6f726762U, 0x625f7075U, 0x6f6c6c61U, 0x00000074U, 0x00090004U,
      0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U, 0x625f7075U,
      0x63697361U, 0x00000000U, 0x00080004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U,
      0x75735f72U, 0x6f726762U, 0x715f7075U, 0x00646175U, 0x00090004U, 0x4b5f4c47U,
      0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U, 0x735f7075U, 0x66667568U,
      0x0000656cU, 0x00080004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U,
      0x6f726762U, 0x765f7075U, 0x0065746fU, 0x00040005U, 0x00000004U, 0x6e69616dU,
      0x00000000U, 0x00030005U, 0x00000008U, 0x00000069U, 0x00080005U, 0x0000000aU,
      0x535f6c67U, 0x72676275U, 0x4970756fU, 0x636f766eU, 0x6f697461U, 0x0044496eU,
      0x00030005U, 0x0000000eU, 0x00000062U, 0x00030005U, 0x00000017U, 0x00000072U,
      0x00060005U, 0x00000026U, 0x535f6c67U, 0x72676275U, 0x5370756fU, 0x00657a69U,
      0x00040005U, 0x00000038U, 0x5f74756fU, 0x00000076U, 0x00060005U, 0x00000043U,
      0x505f6c67U, 0x65567265U, 0x78657472U, 0x00000000U, 0x00060006U, 0x00000043U,
      0x00000000U, 0x505f6c67U, 0x7469736fU, 0x006e6f69U, 0x00070006U, 0x00000043U,
      0x00000001U, 0x505f6c67U, 0x746e696fU, 0x657a6953U, 0x00000000U, 0x00070006U,
      0x00000043U, 0x00000002U, 0x435f6c67U, 0x4470696cU, 0x61747369U, 0x0065636eU,
      0x00070006U, 0x00000043U, 0x00000003U, 0x435f6c67U, 0x446c6c75U, 0x61747369U,
      0x0065636eU, 0x00030005U, 0x00000045U, 0x00000000U, 0x00030047U, 0x0000000aU,
      0x00000000U, 0x00040047U, 0x0000000aU, 0x0000000bU, 0x00000029U, 0x00030047U,
      0x0000000bU, 0x00000000U, 0x00030047U, 0x00000026U, 0x00000000U, 0x00040047U,
      0x00000026U, 0x0000000bU, 0x00000024U, 0x00030047U, 0x00000027U, 0x00000000U,
      0x00030047U, 0x00000038U, 0x0000000eU, 0x00040047U, 0x00000038U, 0x0000001eU,
      0x00000000U, 0x00030047U, 0x00000039U, 0x00000000U, 0x00030047U, 0x00000043U,
      0x00000002U, 0x00050048U, 0x00000043U, 0x00000000U, 0x0000000bU, 0x00000000U,
      0x00050048U, 0x00000043U, 0x00000001U, 0x0000000bU, 0x00000001U, 0x00050048U,
      0x00000043U, 0x00000002U, 0x0000000bU, 0x00000003U, 0x00050048U, 0x00000043U,
      0x00000003U, 0x0000000bU, 0x00000004U, 0x00020013U, 0x00000002U, 0x00030021U,
      0x00000003U, 0x00000002U, 0x00040015U, 0x00000006U, 0x00000020U, 0x00000000U,
      0x00040020U, 0x00000007U, 0x00000007U, 0x00000006U, 0x00040020U, 0x00000009U,
      0x00000001U, 0x00000006U, 0x0004003bU, 0x00000009U, 0x0000000aU, 0x00000001U,
      0x00040017U, 0x0000000cU, 0x00000006U, 0x00000004U, 0x00040020U, 0x0000000dU,
      0x00000007U, 0x0000000cU, 0x0004002bU, 0x00000006U, 0x00000010U, 0x00000001U,
      0x0004002bU, 0x00000006U, 0x00000012U, 0x00000000U, 0x00020014U, 0x00000013U,
      0x0004002bU, 0x00000006U, 0x00000015U, 0x00000003U, 0x0004003bU, 0x00000009U,
      0x00000026U, 0x00000001U, 0x00040020U, 0x00000037U, 0x00000003U, 0x0000000cU,
      0x0004003bU, 0x00000037U, 0x00000038U, 0x00000003U, 0x00030016U, 0x00000040U,
      0x00000020U, 0x00040017U, 0x00000041U, 0x00000040U, 0x00000004U, 0x0004001cU,
      0x00000042U, 0x00000040U, 0x00000010U, 0x0006001eU, 0x00000043U, 0x00000041U,
      0x00000040U, 0x00000042U, 0x00000042U, 0x00040020U, 0x00000044U, 0x00000003U,
      0x00000043U, 0x0004003bU, 0x00000044U, 0x00000045U, 0x00000003U, 0x00040015U,
      0x00000046U, 0x00000020U, 0x00000001U, 0x0004002bU, 0x00000046U, 0x00000047U,
      0x00000000U, 0x0004002bU, 0x00000040U, 0x00000048U, 0x00000000U, 0x0004002bU,
      0x00000040U, 0x00000049U, 0x3f800000U, 0x0007002cU, 0x00000041U, 0x0000004aU,
      0x00000048U, 0x00000048U, 0x00000048U, 0x00000049U, 0x00040020U, 0x0000004bU,
      0x00000003U, 0x00000041U, 0x00050036U, 0x00000002U, 0x00000004U, 0x00000000U,
      0x00000003U, 0x000200f8U, 0x00000005U, 0x0004003bU, 0x00000007U, 0x00000008U,
      0x00000007U, 0x0004003bU, 0x0000000dU, 0x0000000eU, 0x00000007U, 0x0004003bU,
      0x00000007U, 0x00000017U, 0x00000007U, 0x0004003dU, 0x00000006U, 0x0000000bU,
      0x0000000aU, 0x0003003eU, 0x00000008U, 0x0000000bU, 0x0004003dU, 0x00000006U,
      0x0000000fU, 0x00000008U, 0x000500c7U, 0x00000006U, 0x00000011U, 0x0000000fU,
      0x00000010U, 0x000500aaU, 0x00000013U, 0x00000014U, 0x00000011U, 0x00000012U,
      0x00050153U, 0x0000000cU, 0x00000016U, 0x00000015U, 0x00000014U, 0x0003003eU,
      0x0000000eU, 0x00000016U, 0x0004003dU, 0x00000006U, 0x00000018U, 0x00000008U,
      0x00050080U, 0x00000006U, 0x00000019U, 0x00000018U, 0x00000010U, 0x0006015dU,
      0x00000006U, 0x0000001aU, 0x00000015U, 0x00000000U, 0x00000019U, 0x0004003dU,
      0x00000006U, 0x0000001bU, 0x00000008U, 0x00050152U, 0x00000006U, 0x0000001cU,
      0x00000015U, 0x0000001bU, 0x00050080U, 0x00000006U, 0x0000001dU, 0x0000001aU,
      0x0000001cU, 0x0004014dU, 0x00000013U, 0x0000001eU, 0x00000015U, 0x000600a9U,
      0x00000006U, 0x0000001fU, 0x0000001eU, 0x00000010U, 0x00000012U, 0x00050080U,
      0x00000006U, 0x00000020U, 0x0000001dU, 0x0000001fU, 0x0003003eU, 0x00000017U,
      0x00000020U, 0x0004003dU, 0x00000006U, 0x00000021U, 0x00000008U, 0x000500aaU,
      0x00000013U, 0x00000022U, 0x00000021U, 0x00000012U, 0x0005014fU, 0x00000013U,
      0x00000023U, 0x00000015U, 0x00000022U, 0x000600a9U, 0x00000006U, 0x00000024U,
      0x00000023U, 0x00000010U, 0x00000012U, 0x0004003dU, 0x00000006U, 0x00000025U,
      0x00000008U, 0x0004003dU, 0x00000006U, 0x00000027U, 0x00000026U, 0x000500b0U,
      0x00000013U, 0x00000028U, 0x00000025U, 0x00000027U, 0x0005014eU, 0x00000013U,
      0x00000029U, 0x00000015U, 0x00000028U, 0x000600a9U, 0x00000006U, 0x0000002aU,
      0x00000029U, 0x00000010U, 0x00000012U, 0x00050080U, 0x00000006U, 0x0000002bU,
      0x00000024U, 0x0000002aU, 0x0004003dU, 0x00000006U, 0x0000002cU, 0x00000017U,
      0x00050080U, 0x00000006U, 0x0000002dU, 0x0000002cU, 0x0000002bU, 0x0003003eU,
      0x00000017U, 0x0000002dU, 0x0004003dU, 0x00000006U, 0x0000002eU, 0x00000008U,
      0x0004003dU, 0x00000006U, 0x0000002fU, 0x00000008U, 0x000500c6U, 0x00000006U,
      0x00000030U, 0x0000002fU, 0x00000010U, 0x00060159U, 0x00000006U, 0x00000031U,
      0x00000015U, 0x0000002eU, 0x00000030U, 0x0004003dU, 0x00000006U, 0x00000032U,
      0x00000008U, 0x0006016eU, 0x00000006U, 0x00000033U, 0x00000015U, 0x00000032U,
      0x00000012U, 0x00050080U, 0x00000006U, 0x00000034U, 0x00000031U, 0x00000033U,
      0x0004003dU, 0x00000006U, 0x00000035U, 0x00000017U, 0x00050080U, 0x00000006U,
      0x00000036U, 0x00000035U, 0x00000034U, 0x0003003eU, 0x00000017U, 0x00000036U,
      0x0004003dU, 0x00000006U, 0x00000039U, 0x00000026U, 0x0004003dU, 0x00000006U,
      0x0000003aU, 0x00000017U, 0x00050041U, 0x00000007U, 0x0000003bU, 0x0000000eU,
      0x00000012U, 0x0004003dU, 0x00000006U, 0x0000003cU, 0x0000003bU, 0x00050041U,
      0x00000007U, 0x0000003dU, 0x0000000eU, 0x00000010U, 0x0004003dU, 0x00000006U,
      0x0000003eU, 0x0000003dU, 0x00070050U, 0x0000000cU, 0x0000003fU, 0x00000039U,
      0x0000003aU, 0x0000003cU, 0x0000003eU, 0x0003003eU, 0x00000038U, 0x0000003fU,
      0x00050041U, 0x0000004bU, 0x0000004cU, 0x00000045U, 0x00000047U, 0x0003003eU,
      0x0000004cU, 0x0000004aU, 0x000100fdU, 0x00010038U,
   };
   static const uint32_t tcs_spv[] = {
      0x07230203U, 0x00010600U, 0x0008000bU, 0x00000052U, 0x00000000U, 0x00020011U,
      0x00000003U, 0x00020011U, 0x0000003dU, 0x00020011U, 0x0000003fU, 0x00020011U,
      0x00000040U, 0x00020011U, 0x00000044U, 0x0006000bU, 0x00000001U, 0x4c534c47U,
      0x6474732eU, 0x3035342eU, 0x00000000U, 0x0003000eU, 0x00000000U, 0x00000001U,
      0x000c000fU, 0x00000001U, 0x00000004U, 0x6e69616dU, 0x00000000U, 0x0000000aU,
      0x0000000fU, 0x00000026U, 0x00000029U, 0x00000030U, 0x0000003dU, 0x0000004dU,
      0x00040010U, 0x00000004U, 0x0000001aU, 0x00000004U, 0x00030003U, 0x00000002U,
      0x000001c2U, 0x000a0004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U,
      0x6f726762U, 0x615f7075U, 0x68746972U, 0x6974656dU, 0x00000063U, 0x00090004U,
      0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U, 0x625f7075U,
      0x6f6c6c61U, 0x00000074U, 0x00090004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U,
      0x75735f72U, 0x6f726762U, 0x625f7075U, 0x63697361U, 0x00000000U, 0x00080004U,
      0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U, 0x715f7075U,
      0x00646175U, 0x00040005U, 0x00000004U, 0x6e69616dU, 0x00000000U, 0x00030005U,
      0x00000008U, 0x00000069U, 0x00080005U, 0x0000000aU, 0x535f6c67U, 0x72676275U,
      0x4970756fU, 0x636f766eU, 0x6f697461U, 0x0044496eU, 0x00030005U, 0x0000000eU,
      0x00000076U, 0x00060005U, 0x0000000fU, 0x535f6c67U, 0x72676275U, 0x5370756fU,
      0x00657a69U, 0x00060005U, 0x00000022U, 0x505f6c67U, 0x65567265U, 0x78657472U,
      0x00000000U, 0x00060006U, 0x00000022U, 0x00000000U, 0x505f6c67U, 0x7469736fU,
      0x006e6f69U, 0x00070006U, 0x00000022U, 0x00000001U, 0x505f6c67U, 0x746e696fU,
      0x657a6953U, 0x00000000U, 0x00070006U, 0x00000022U, 0x00000002U, 0x435f6c67U,
      0x4470696cU, 0x61747369U, 0x0065636eU, 0x00070006U, 0x00000022U, 0x00000003U,
      0x435f6c67U, 0x446c6c75U, 0x61747369U, 0x0065636eU, 0x00040005U, 0x00000026U,
      0x6f5f6c67U, 0x00007475U, 0x00060005U, 0x00000029U, 0x495f6c67U, 0x636f766eU,
      0x6f697461U, 0x0044496eU, 0x00060005U, 0x0000002cU, 0x505f6c67U, 0x65567265U,
      0x78657472U, 0x00000000U, 0x00060006U, 0x0000002cU, 0x00000000U, 0x505f6c67U,
      0x7469736fU, 0x006e6f69U, 0x00070006U, 0x0000002cU, 0x00000001U, 0x505f6c67U,
      0x746e696fU, 0x657a6953U, 0x00000000U, 0x00070006U, 0x0000002cU, 0x00000002U,
      0x435f6c67U, 0x4470696cU, 0x61747369U, 0x0065636eU, 0x00070006U, 0x0000002cU,
      0x00000003U, 0x435f6c67U, 0x446c6c75U, 0x61747369U, 0x0065636eU, 0x00040005U,
      0x00000030U, 0x695f6c67U, 0x0000006eU, 0x00070005U, 0x0000003dU, 0x545f6c67U,
      0x4c737365U, 0x6c657665U, 0x6574754fU, 0x00000072U, 0x00070005U, 0x0000004dU,
      0x545f6c67U, 0x4c737365U, 0x6c657665U, 0x656e6e49U, 0x00000072U, 0x00030047U,
      0x0000000aU, 0x00000000U, 0x00040047U, 0x0000000aU, 0x0000000bU, 0x00000029U,
      0x00030047U, 0x0000000bU, 0x00000000U, 0x00030047U, 0x0000000fU, 0x00000000U,
      0x00040047U, 0x0000000fU, 0x0000000bU, 0x00000024U, 0x00030047U, 0x00000010U,
      0x00000000U, 0x00030047U, 0x00000014U, 0x00000000U, 0x00030047U, 0x0000001aU,
      0x00000000U, 0x00030047U, 0x0000001bU, 0x00000000U, 0x00030047U, 0x00000022U,
      0x00000002U, 0x00050048U, 0x00000022U, 0x00000000U, 0x0000000bU, 0x00000000U,
      0x00050048U, 0x00000022U, 0x00000001U, 0x0000000bU, 0x00000001U, 0x00050048U,
      0x00000022U, 0x00000002U, 0x0000000bU, 0x00000003U, 0x00050048U, 0x00000022U,
      0x00000003U, 0x0000000bU, 0x00000004U, 0x00040047U, 0x00000029U, 0x0000000bU,
      0x00000008U, 0x00030047U, 0x0000002cU, 0x00000002U, 0x00050048U, 0x0000002cU,
      0x00000000U, 0x0000000bU, 0x00000000U, 0x00050048U, 0x0000002cU, 0x00000001U,
      0x0000000bU, 0x00000001U, 0x00050048U, 0x0000002cU, 0x00000002U, 0x0000000bU,
      0x00000003U, 0x00050048U, 0x0000002cU, 0x00000003U, 0x0000000bU, 0x00000004U,
      0x00040047U, 0x0000003dU, 0x0000000bU, 0x0000000bU, 0x00030047U, 0x0000003dU,
      0x0000000fU, 0x00040047U, 0x0000004dU, 0x0000000bU, 0x0000000cU, 0x00030047U,
      0x0000004dU, 0x0000000fU, 0x00020013U, 0x00000002U, 0x00030021U, 0x00000003U,
      0x00000002U, 0x00040015U, 0x00000006U, 0x00000020U, 0x00000000U, 0x00040020U,
      0x00000007U, 0x00000007U, 0x00000006U, 0x00040020U, 0x00000009U, 0x00000001U,
      0x00000006U, 0x0004003bU, 0x00000009U, 0x0000000aU, 0x00000001U, 0x00030016U,
      0x0000000cU, 0x00000020U, 0x00040020U, 0x0000000dU, 0x00000007U, 0x0000000cU,
      0x0004003bU, 0x00000009U, 0x0000000fU, 0x00000001U, 0x0004002bU, 0x00000006U,
      0x00000011U, 0x00000001U, 0x0004002bU, 0x00000006U, 0x00000012U, 0x00000003U,
      0x00020014U, 0x00000015U, 0x00030029U, 0x00000015U, 0x00000016U, 0x00040017U,
      0x00000017U, 0x00000006U, 0x00000004U, 0x0004002bU, 0x00000006U, 0x00000019U,
      0x00000000U, 0x00040017U, 0x00000020U, 0x0000000cU, 0x00000004U, 0x0004001cU,
      0x00000021U, 0x0000000cU, 0x00000011U, 0x0006001eU, 0x00000022U, 0x00000020U,
      0x0000000cU, 0x00000021U, 0x00000021U, 0x0004002bU, 0x00000006U, 0x00000023U,
      0x00000004U, 0x0004001cU, 0x00000024U, 0x00000022U, 0x00000023U, 0x00040020U,
      0x00000025U, 0x00000003U, 0x00000024U, 0x0004003bU, 0x00000025U, 0x00000026U,
      0x00000003U, 0x00040015U, 0x00000027U, 0x00000020U, 0x00000001U, 0x00040020U,
      0x00000028U, 0x00000001U, 0x00000027U, 0x0004003bU, 0x00000028U, 0x00000029U,
      0x00000001U, 0x0004002bU, 0x00000027U, 0x0000002bU, 0x00000000U, 0x0006001eU,
      0x0000002cU, 0x00000020U, 0x0000000cU, 0x00000021U, 0x00000021U, 0x0004002bU,
      0x00000006U, 0x0000002dU, 0x00000020U, 0x0004001cU, 0x0000002eU, 0x0000002cU,
      0x0000002dU, 0x00040020U, 0x0000002fU, 0x00000001U, 0x0000002eU, 0x0004003bU,
      0x0000002fU, 0x00000030U, 0x00000001U, 0x00040020U, 0x00000032U, 0x00000001U,
      0x00000020U, 0x00040020U, 0x00000035U, 0x00000003U, 0x00000020U, 0x0004001cU,
      0x0000003bU, 0x0000000cU, 0x00000023U, 0x00040020U, 0x0000003cU, 0x00000003U,
      0x0000003bU, 0x0004003bU, 0x0000003cU, 0x0000003dU, 0x00000003U, 0x00040020U,
      0x0000003fU, 0x00000003U, 0x0000000cU, 0x0004002bU, 0x00000027U, 0x00000041U,
      0x00000001U, 0x0004002bU, 0x00000027U, 0x00000044U, 0x00000002U, 0x0004002bU,
      0x00000027U, 0x00000047U, 0x00000003U, 0x0004002bU, 0x00000006U, 0x0000004aU,
      0x00000002U, 0x0004001cU, 0x0000004bU, 0x0000000cU, 0x0000004aU, 0x00040020U,
      0x0000004cU, 0x00000003U, 0x0000004bU, 0x0004003bU, 0x0000004cU, 0x0000004dU,
      0x00000003U, 0x00050036U, 0x00000002U, 0x00000004U, 0x00000000U, 0x00000003U,
      0x000200f8U, 0x00000005U, 0x0004003bU, 0x00000007U, 0x00000008U, 0x00000007U,
      0x0004003bU, 0x0000000dU, 0x0000000eU, 0x00000007U, 0x0004003dU, 0x00000006U,
      0x0000000bU, 0x0000000aU, 0x0003003eU, 0x00000008U, 0x0000000bU, 0x0004003dU,
      0x00000006U, 0x00000010U, 0x0000000fU, 0x0006015dU, 0x00000006U, 0x00000013U,
      0x00000012U, 0x00000000U, 0x00000011U, 0x00050080U, 0x00000006U, 0x00000014U,
      0x00000010U, 0x00000013U, 0x00050153U, 0x00000017U, 0x00000018U, 0x00000012U,
      0x00000016U, 0x00050051U, 0x00000006U, 0x0000001aU, 0x00000018U, 0x00000000U,
      0x00050080U, 0x00000006U, 0x0000001bU, 0x00000014U, 0x0000001aU, 0x0004003dU,
      0x00000006U, 0x0000001cU, 0x00000008U, 0x0006016eU, 0x00000006U, 0x0000001dU,
      0x00000012U, 0x0000001cU, 0x00000019U, 0x00050080U, 0x00000006U, 0x0000001eU,
      0x0000001bU, 0x0000001dU, 0x00040070U, 0x0000000cU, 0x0000001fU, 0x0000001eU,
      0x0003003eU, 0x0000000eU, 0x0000001fU, 0x0004003dU, 0x00000027U, 0x0000002aU,
      0x00000029U, 0x0004003dU, 0x00000027U, 0x00000031U, 0x00000029U, 0x00060041U,
      0x00000032U, 0x00000033U, 0x00000030U, 0x00000031U, 0x0000002bU, 0x0004003dU,
      0x00000020U, 0x00000034U, 0x00000033U, 0x00060041U, 0x00000035U, 0x00000036U,
      0x00000026U, 0x0000002aU, 0x0000002bU, 0x0003003eU, 0x00000036U, 0x00000034U,
      0x0004003dU, 0x00000027U, 0x00000037U, 0x00000029U, 0x000500aaU, 0x00000015U,
      0x00000038U, 0x00000037U, 0x0000002bU, 0x000300f7U, 0x0000003aU, 0x00000000U,
      0x000400faU, 0x00000038U, 0x00000039U, 0x0000003aU, 0x000200f8U, 0x00000039U,
      0x0004003dU, 0x0000000cU, 0x0000003eU, 0x0000000eU, 0x00050041U, 0x0000003fU,
      0x00000040U, 0x0000003dU, 0x0000002bU, 0x0003003eU, 0x00000040U, 0x0000003eU,
      0x0004003dU, 0x0000000cU, 0x00000042U, 0x0000000eU, 0x00050041U, 0x0000003fU,
      0x00000043U, 0x0000003dU, 0x00000041U, 0x0003003eU, 0x00000043U, 0x00000042U,
      0x0004003dU, 0x0000000cU, 0x00000045U, 0x0000000eU, 0x00050041U, 0x0000003fU,
      0x00000046U, 0x0000003dU, 0x00000044U, 0x0003003eU, 0x00000046U, 0x00000045U,
      0x0004003dU, 0x0000000cU, 0x00000048U, 0x0000000eU, 0x00050041U, 0x0000003fU,
      0x00000049U, 0x0000003dU, 0x00000047U, 0x0003003eU, 0x00000049U, 0x00000048U,
      0x0004003dU, 0x0000000cU, 0x0000004eU, 0x0000000eU, 0x00050041U, 0x0000003fU,
      0x0000004fU, 0x0000004dU, 0x0000002bU, 0x0003003eU, 0x0000004fU, 0x0000004eU,
      0x0004003dU, 0x0000000cU, 0x00000050U, 0x0000000eU, 0x00050041U, 0x0000003fU,
      0x00000051U, 0x0000004dU, 0x00000041U, 0x0003003eU, 0x00000051U, 0x00000050U,
      0x000200f9U, 0x0000003aU, 0x000200f8U, 0x0000003aU, 0x000100fdU, 0x00010038U,
   };
   static const uint32_t tes_spv[] = {
      0x07230203U, 0x00010600U, 0x0008000bU, 0x00000034U, 0x00000000U, 0x00020011U,
      0x00000003U, 0x00020011U, 0x0000003dU, 0x00020011U, 0x0000003fU, 0x00020011U,
      0x00000040U, 0x00020011U, 0x00000044U, 0x0006000bU, 0x00000001U, 0x4c534c47U,
      0x6474732eU, 0x3035342eU, 0x00000000U, 0x0003000eU, 0x00000000U, 0x00000001U,
      0x0009000fU, 0x00000002U, 0x00000004U, 0x6e69616dU, 0x00000000U, 0x0000000aU,
      0x0000000fU, 0x00000024U, 0x00000029U, 0x00030010U, 0x00000004U, 0x00000018U,
      0x00030010U, 0x00000004U, 0x00000001U, 0x00030010U, 0x00000004U, 0x00000005U,
      0x00030003U, 0x00000002U, 0x000001c2U, 0x000a0004U, 0x4b5f4c47U, 0x735f5248U,
      0x65646168U, 0x75735f72U, 0x6f726762U, 0x615f7075U, 0x68746972U, 0x6974656dU,
      0x00000063U, 0x00090004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U,
      0x6f726762U, 0x625f7075U, 0x6f6c6c61U, 0x00000074U, 0x00090004U, 0x4b5f4c47U,
      0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U, 0x625f7075U, 0x63697361U,
      0x00000000U, 0x00080004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U,
      0x6f726762U, 0x715f7075U, 0x00646175U, 0x00040005U, 0x00000004U, 0x6e69616dU,
      0x00000000U, 0x00030005U, 0x00000008U, 0x00000069U, 0x00080005U, 0x0000000aU,
      0x535f6c67U, 0x72676275U, 0x4970756fU, 0x636f766eU, 0x6f697461U, 0x0044496eU,
      0x00030005U, 0x0000000eU, 0x00000076U, 0x00060005U, 0x0000000fU, 0x535f6c67U,
      0x72676275U, 0x5370756fU, 0x00657a69U, 0x00060005U, 0x00000022U, 0x505f6c67U,
      0x65567265U, 0x78657472U, 0x00000000U, 0x00060006U, 0x00000022U, 0x00000000U,
      0x505f6c67U, 0x7469736fU, 0x006e6f69U, 0x00070006U, 0x00000022U, 0x00000001U,
      0x505f6c67U, 0x746e696fU, 0x657a6953U, 0x00000000U, 0x00070006U, 0x00000022U,
      0x00000002U, 0x435f6c67U, 0x4470696cU, 0x61747369U, 0x0065636eU, 0x00070006U,
      0x00000022U, 0x00000003U, 0x435f6c67U, 0x446c6c75U, 0x61747369U, 0x0065636eU,
      0x00030005U, 0x00000024U, 0x00000000U, 0x00060005U, 0x00000029U, 0x545f6c67U,
      0x43737365U, 0x64726f6fU, 0x00000000U, 0x00030047U, 0x0000000aU, 0x00000000U,
      0x00040047U, 0x0000000aU, 0x0000000bU, 0x00000029U, 0x00030047U, 0x0000000bU,
      0x00000000U, 0x00030047U, 0x0000000fU, 0x00000000U, 0x00040047U, 0x0000000fU,
      0x0000000bU, 0x00000024U, 0x00030047U, 0x00000010U, 0x00000000U, 0x00030047U,
      0x00000014U, 0x00000000U, 0x00030047U, 0x0000001aU, 0x00000000U, 0x00030047U,
      0x0000001bU, 0x00000000U, 0x00030047U, 0x00000022U, 0x00000002U, 0x00050048U,
      0x00000022U, 0x00000000U, 0x0000000bU, 0x00000000U, 0x00050048U, 0x00000022U,
      0x00000001U, 0x0000000bU, 0x00000001U, 0x00050048U, 0x00000022U, 0x00000002U,
      0x0000000bU, 0x00000003U, 0x00050048U, 0x00000022U, 0x00000003U, 0x0000000bU,
      0x00000004U, 0x00040047U, 0x00000029U, 0x0000000bU, 0x0000000dU, 0x00020013U,
      0x00000002U, 0x00030021U, 0x00000003U, 0x00000002U, 0x00040015U, 0x00000006U,
      0x00000020U, 0x00000000U, 0x00040020U, 0x00000007U, 0x00000007U, 0x00000006U,
      0x00040020U, 0x00000009U, 0x00000001U, 0x00000006U, 0x0004003bU, 0x00000009U,
      0x0000000aU, 0x00000001U, 0x00030016U, 0x0000000cU, 0x00000020U, 0x00040020U,
      0x0000000dU, 0x00000007U, 0x0000000cU, 0x0004003bU, 0x00000009U, 0x0000000fU,
      0x00000001U, 0x0004002bU, 0x00000006U, 0x00000011U, 0x00000001U, 0x0004002bU,
      0x00000006U, 0x00000012U, 0x00000003U, 0x00020014U, 0x00000015U, 0x00030029U,
      0x00000015U, 0x00000016U, 0x00040017U, 0x00000017U, 0x00000006U, 0x00000004U,
      0x0004002bU, 0x00000006U, 0x00000019U, 0x00000000U, 0x00040017U, 0x00000020U,
      0x0000000cU, 0x00000004U, 0x0004001cU, 0x00000021U, 0x0000000cU, 0x00000011U,
      0x0006001eU, 0x00000022U, 0x00000020U, 0x0000000cU, 0x00000021U, 0x00000021U,
      0x00040020U, 0x00000023U, 0x00000003U, 0x00000022U, 0x0004003bU, 0x00000023U,
      0x00000024U, 0x00000003U, 0x00040015U, 0x00000025U, 0x00000020U, 0x00000001U,
      0x0004002bU, 0x00000025U, 0x00000026U, 0x00000000U, 0x00040017U, 0x00000027U,
      0x0000000cU, 0x00000003U, 0x00040020U, 0x00000028U, 0x00000001U, 0x00000027U,
      0x0004003bU, 0x00000028U, 0x00000029U, 0x00000001U, 0x00040017U, 0x0000002aU,
      0x0000000cU, 0x00000002U, 0x0004002bU, 0x0000000cU, 0x0000002eU, 0x3f800000U,
      0x00040020U, 0x00000032U, 0x00000003U, 0x00000020U, 0x00050036U, 0x00000002U,
      0x00000004U, 0x00000000U, 0x00000003U, 0x000200f8U, 0x00000005U, 0x0004003bU,
      0x00000007U, 0x00000008U, 0x00000007U, 0x0004003bU, 0x0000000dU, 0x0000000eU,
      0x00000007U, 0x0004003dU, 0x00000006U, 0x0000000bU, 0x0000000aU, 0x0003003eU,
      0x00000008U, 0x0000000bU, 0x0004003dU, 0x00000006U, 0x00000010U, 0x0000000fU,
      0x0006015dU, 0x00000006U, 0x00000013U, 0x00000012U, 0x00000000U, 0x00000011U,
      0x00050080U, 0x00000006U, 0x00000014U, 0x00000010U, 0x00000013U, 0x00050153U,
      0x00000017U, 0x00000018U, 0x00000012U, 0x00000016U, 0x00050051U, 0x00000006U,
      0x0000001aU, 0x00000018U, 0x00000000U, 0x00050080U, 0x00000006U, 0x0000001bU,
      0x00000014U, 0x0000001aU, 0x0004003dU, 0x00000006U, 0x0000001cU, 0x00000008U,
      0x0006016eU, 0x00000006U, 0x0000001dU, 0x00000012U, 0x0000001cU, 0x00000019U,
      0x00050080U, 0x00000006U, 0x0000001eU, 0x0000001bU, 0x0000001dU, 0x00040070U,
      0x0000000cU, 0x0000001fU, 0x0000001eU, 0x0003003eU, 0x0000000eU, 0x0000001fU,
      0x0004003dU, 0x00000027U, 0x0000002bU, 0x00000029U, 0x0007004fU, 0x0000002aU,
      0x0000002cU, 0x0000002bU, 0x0000002bU, 0x00000000U, 0x00000001U, 0x0004003dU,
      0x0000000cU, 0x0000002dU, 0x0000000eU, 0x00050051U, 0x0000000cU, 0x0000002fU,
      0x0000002cU, 0x00000000U, 0x00050051U, 0x0000000cU, 0x00000030U, 0x0000002cU,
      0x00000001U, 0x00070050U, 0x00000020U, 0x00000031U, 0x0000002fU, 0x00000030U,
      0x0000002dU, 0x0000002eU, 0x00050041U, 0x00000032U, 0x00000033U, 0x00000024U,
      0x00000026U, 0x0003003eU, 0x00000033U, 0x00000031U, 0x000100fdU, 0x00010038U,
   };
   static const uint32_t gs_spv[] = {
      0x07230203U, 0x00010600U, 0x0008000bU, 0x00000030U, 0x00000000U, 0x00020011U,
      0x00000002U, 0x00020011U, 0x00000018U, 0x00020011U, 0x0000003dU, 0x00020011U,
      0x0000003fU, 0x00020011U, 0x00000040U, 0x00020011U, 0x00000044U, 0x0006000bU,
      0x00000001U, 0x4c534c47U, 0x6474732eU, 0x3035342eU, 0x00000000U, 0x0003000eU,
      0x00000000U, 0x00000001U, 0x0008000fU, 0x00000003U, 0x00000004U, 0x6e69616dU,
      0x00000000U, 0x0000000aU, 0x0000000fU, 0x00000024U, 0x00030010U, 0x00000004U,
      0x00000013U, 0x00040010U, 0x00000004U, 0x00000000U, 0x00000001U, 0x00030010U,
      0x00000004U, 0x0000001bU, 0x00040010U, 0x00000004U, 0x0000001aU, 0x00000001U,
      0x00030003U, 0x00000002U, 0x000001c2U, 0x000a0004U, 0x4b5f4c47U, 0x735f5248U,
      0x65646168U, 0x75735f72U, 0x6f726762U, 0x615f7075U, 0x68746972U, 0x6974656dU,
      0x00000063U, 0x00090004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U,
      0x6f726762U, 0x625f7075U, 0x6f6c6c61U, 0x00000074U, 0x00090004U, 0x4b5f4c47U,
      0x735f5248U, 0x65646168U, 0x75735f72U, 0x6f726762U, 0x625f7075U, 0x63697361U,
      0x00000000U, 0x00080004U, 0x4b5f4c47U, 0x735f5248U, 0x65646168U, 0x75735f72U,
      0x6f726762U, 0x715f7075U, 0x00646175U, 0x00040005U, 0x00000004U, 0x6e69616dU,
      0x00000000U, 0x00030005U, 0x00000008U, 0x00000069U, 0x00080005U, 0x0000000aU,
      0x535f6c67U, 0x72676275U, 0x4970756fU, 0x636f766eU, 0x6f697461U, 0x0044496eU,
      0x00030005U, 0x0000000eU, 0x00000076U, 0x00060005U, 0x0000000fU, 0x535f6c67U,
      0x72676275U, 0x5370756fU, 0x00657a69U, 0x00060005U, 0x00000022U, 0x505f6c67U,
      0x65567265U, 0x78657472U, 0x00000000U, 0x00060006U, 0x00000022U, 0x00000000U,
      0x505f6c67U, 0x7469736fU, 0x006e6f69U, 0x00070006U, 0x00000022U, 0x00000001U,
      0x505f6c67U, 0x746e696fU, 0x657a6953U, 0x00000000U, 0x00070006U, 0x00000022U,
      0x00000002U, 0x435f6c67U, 0x4470696cU, 0x61747369U, 0x0065636eU, 0x00070006U,
      0x00000022U, 0x00000003U, 0x435f6c67U, 0x446c6c75U, 0x61747369U, 0x0065636eU,
      0x00030005U, 0x00000024U, 0x00000000U, 0x00030047U, 0x0000000aU, 0x00000000U,
      0x00040047U, 0x0000000aU, 0x0000000bU, 0x00000029U, 0x00030047U, 0x0000000bU,
      0x00000000U, 0x00030047U, 0x0000000fU, 0x00000000U, 0x00040047U, 0x0000000fU,
      0x0000000bU, 0x00000024U, 0x00030047U, 0x00000010U, 0x00000000U, 0x00030047U,
      0x00000014U, 0x00000000U, 0x00030047U, 0x0000001aU, 0x00000000U, 0x00030047U,
      0x0000001bU, 0x00000000U, 0x00030047U, 0x00000022U, 0x00000002U, 0x00050048U,
      0x00000022U, 0x00000000U, 0x0000000bU, 0x00000000U, 0x00050048U, 0x00000022U,
      0x00000001U, 0x0000000bU, 0x00000001U, 0x00050048U, 0x00000022U, 0x00000002U,
      0x0000000bU, 0x00000003U, 0x00050048U, 0x00000022U, 0x00000003U, 0x0000000bU,
      0x00000004U, 0x00020013U, 0x00000002U, 0x00030021U, 0x00000003U, 0x00000002U,
      0x00040015U, 0x00000006U, 0x00000020U, 0x00000000U, 0x00040020U, 0x00000007U,
      0x00000007U, 0x00000006U, 0x00040020U, 0x00000009U, 0x00000001U, 0x00000006U,
      0x0004003bU, 0x00000009U, 0x0000000aU, 0x00000001U, 0x00030016U, 0x0000000cU,
      0x00000020U, 0x00040020U, 0x0000000dU, 0x00000007U, 0x0000000cU, 0x0004003bU,
      0x00000009U, 0x0000000fU, 0x00000001U, 0x0004002bU, 0x00000006U, 0x00000011U,
      0x00000001U, 0x0004002bU, 0x00000006U, 0x00000012U, 0x00000003U, 0x00020014U,
      0x00000015U, 0x00030029U, 0x00000015U, 0x00000016U, 0x00040017U, 0x00000017U,
      0x00000006U, 0x00000004U, 0x0004002bU, 0x00000006U, 0x00000019U, 0x00000000U,
      0x00040017U, 0x00000020U, 0x0000000cU, 0x00000004U, 0x0004001cU, 0x00000021U,
      0x0000000cU, 0x00000011U, 0x0006001eU, 0x00000022U, 0x00000020U, 0x0000000cU,
      0x00000021U, 0x00000021U, 0x00040020U, 0x00000023U, 0x00000003U, 0x00000022U,
      0x0004003bU, 0x00000023U, 0x00000024U, 0x00000003U, 0x00040015U, 0x00000025U,
      0x00000020U, 0x00000001U, 0x0004002bU, 0x00000025U, 0x00000026U, 0x00000000U,
      0x0004002bU, 0x0000000cU, 0x00000028U, 0x00000000U, 0x0004002bU, 0x0000000cU,
      0x00000029U, 0x3f800000U, 0x00040020U, 0x0000002bU, 0x00000003U, 0x00000020U,
      0x0004002bU, 0x00000025U, 0x0000002dU, 0x00000001U, 0x00040020U, 0x0000002eU,
      0x00000003U, 0x0000000cU, 0x00050036U, 0x00000002U, 0x00000004U, 0x00000000U,
      0x00000003U, 0x000200f8U, 0x00000005U, 0x0004003bU, 0x00000007U, 0x00000008U,
      0x00000007U, 0x0004003bU, 0x0000000dU, 0x0000000eU, 0x00000007U, 0x0004003dU,
      0x00000006U, 0x0000000bU, 0x0000000aU, 0x0003003eU, 0x00000008U, 0x0000000bU,
      0x0004003dU, 0x00000006U, 0x00000010U, 0x0000000fU, 0x0006015dU, 0x00000006U,
      0x00000013U, 0x00000012U, 0x00000000U, 0x00000011U, 0x00050080U, 0x00000006U,
      0x00000014U, 0x00000010U, 0x00000013U, 0x00050153U, 0x00000017U, 0x00000018U,
      0x00000012U, 0x00000016U, 0x00050051U, 0x00000006U, 0x0000001aU, 0x00000018U,
      0x00000000U, 0x00050080U, 0x00000006U, 0x0000001bU, 0x00000014U, 0x0000001aU,
      0x0004003dU, 0x00000006U, 0x0000001cU, 0x00000008U, 0x0006016eU, 0x00000006U,
      0x0000001dU, 0x00000012U, 0x0000001cU, 0x00000019U, 0x00050080U, 0x00000006U,
      0x0000001eU, 0x0000001bU, 0x0000001dU, 0x00040070U, 0x0000000cU, 0x0000001fU,
      0x0000001eU, 0x0003003eU, 0x0000000eU, 0x0000001fU, 0x0004003dU, 0x0000000cU,
      0x00000027U, 0x0000000eU, 0x00070050U, 0x00000020U, 0x0000002aU, 0x00000027U,
      0x00000028U, 0x00000028U, 0x00000029U, 0x00050041U, 0x0000002bU, 0x0000002cU,
      0x00000024U, 0x00000026U, 0x0003003eU, 0x0000002cU, 0x0000002aU, 0x00050041U,
      0x0000002eU, 0x0000002fU, 0x00000024U, 0x0000002dU, 0x0003003eU, 0x0000002fU,
      0x00000029U, 0x000100daU, 0x000100dbU, 0x000100fdU, 0x00010038U,
   };
   static const uint32_t fs_spv[] = {
      0x07230203U, 0x00010600U, 0x0008000bU, 0x0000000cU, 0x00000000U, 0x00020011U,
      0x00000001U, 0x0006000bU, 0x00000001U, 0x4c534c47U, 0x6474732eU, 0x3035342eU,
      0x00000000U, 0x0003000eU, 0x00000000U, 0x00000001U, 0x0006000fU, 0x00000004U,
      0x00000004U, 0x6e69616dU, 0x00000000U, 0x00000009U, 0x00030010U, 0x00000004U,
      0x00000007U, 0x00030003U, 0x00000002U, 0x000001c2U, 0x00040005U, 0x00000004U,
      0x6e69616dU, 0x00000000U, 0x00030005U, 0x00000009U, 0x0000006fU, 0x00040047U,
      0x00000009U, 0x0000001eU, 0x00000000U, 0x00020013U, 0x00000002U, 0x00030021U,
      0x00000003U, 0x00000002U, 0x00030016U, 0x00000006U, 0x00000020U, 0x00040017U,
      0x00000007U, 0x00000006U, 0x00000004U, 0x00040020U, 0x00000008U, 0x00000003U,
      0x00000007U, 0x0004003bU, 0x00000008U, 0x00000009U, 0x00000003U, 0x0004002bU,
      0x00000006U, 0x0000000aU, 0x3f800000U, 0x0007002cU, 0x00000007U, 0x0000000bU,
      0x0000000aU, 0x0000000aU, 0x0000000aU, 0x0000000aU, 0x00050036U, 0x00000002U,
      0x00000004U, 0x00000000U, 0x00000003U, 0x000200f8U, 0x00000005U, 0x0003003eU,
      0x00000009U, 0x0000000bU, 0x000100fdU, 0x00010038U,
   };

   VkShaderModule vs_mod, tcs_mod, tes_mod, gs_mod, fs_mod;
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(vs_spv), .pCode = vs_spv,
   }, NULL, &vs_mod) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(tcs_spv), .pCode = tcs_spv,
   }, NULL, &tcs_mod) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(tes_spv), .pCode = tes_spv,
   }, NULL, &tes_mod) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(gs_spv), .pCode = gs_spv,
   }, NULL, &gs_mod) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(fs_spv), .pCode = fs_spv,
   }, NULL, &fs_mod) == VK_SUCCESS);

   VkPipelineLayout layout = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   }, NULL, &layout) == VK_SUCCESS);

   VkAttachmentDescription att = {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   VkAttachmentReference cref = { .attachment = 0U, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U, .pColorAttachments = &cref,
   };
   VkRenderPass rp = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U, .pAttachments = &att,
      .subpassCount = 1U, .pSubpasses = &sub,
   }, NULL, &rp) == VK_SUCCESS);

   VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
   VkViewport vp = { 0.f, 0.f, 16.f, 16.f, 0.f, 1.f };
   VkRect2D sc = { { 0, 0 }, { 16U, 16U } };
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1U, .pViewports = &vp, .scissorCount = 1U, .pScissors = &sc,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xfU };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1U, .pAttachments = &cba,
   };

   const struct {
      uint32_t vs_sg;
      uint32_t fs_sg;
      VkPipelineShaderStageCreateFlags vs_flags;
      uint32_t exp_vs;
      uint32_t exp_fs;
   } vs_cases[] = {
      { 0U,   0U,   0U, 128U, 128U },
      { 0U,   0U,   VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT, 128U, 128U },
      { 32U,  128U, 0U, 32U,  128U },
      { 64U,  64U,  0U, 64U,  64U  },
      { 128U, 32U,  0U, 128U, 32U  },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(vs_cases); i++) {
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo vrss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
         .requiredSubgroupSize = vs_cases[i].vs_sg,
      };
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo frss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
         .requiredSubgroupSize = vs_cases[i].fs_sg,
      };
      VkPipelineShaderStageCreateInfo stages[2] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .pNext = vs_cases[i].vs_sg ? &vrss : NULL,
           .flags = vs_cases[i].vs_flags,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .pNext = vs_cases[i].fs_sg ? &frss : NULL,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_mod, .pName = "main" },
      };
      VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
         .stageCount = 2U, .pStages = stages,
         .pVertexInputState = &vi, .pInputAssemblyState = &ia,
         .pViewportState = &vps, .pRasterizationState = &rs,
         .pMultisampleState = &ms, .pColorBlendState = &cb,
         .layout = layout, .renderPass = rp,
      }, NULL, &pipe) == VK_SUCCESS);

      VkPipelineExecutablePropertiesKHR ep[2] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
      };
      uint32_t ec = 2U;
      assert(p_get_exec(device, &(VkPipelineInfoKHR){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipe,
      }, &ec, ep) == VK_SUCCESS && ec == 2U);
      bool saw_vs = false, saw_fs = false;
      for (uint32_t e = 0; e < ec; e++) {
         if (ep[e].stages == VK_SHADER_STAGE_VERTEX_BIT) {
            assert(ep[e].subgroupSize == vs_cases[i].exp_vs);
            saw_vs = true;
         } else if (ep[e].stages == VK_SHADER_STAGE_FRAGMENT_BIT) {
            assert(ep[e].subgroupSize == vs_cases[i].exp_fs);
            saw_fs = true;
         }
      }
      assert(saw_vs && saw_fs);
      p_vkDestroyPipeline(device, pipe, NULL);
   }

   /* TCS + TES across default / 32 / 64 / 128. */
   const struct { uint32_t tcs_sg, tes_sg; } tess_cases[] = {
      { 0U, 0U }, { 32U, 64U }, { 64U, 32U }, { 128U, 128U },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(tess_cases); i++) {
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo crss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
         .requiredSubgroupSize = tess_cases[i].tcs_sg,
      };
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo erss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
         .requiredSubgroupSize = tess_cases[i].tes_sg,
      };
      VkPipelineShaderStageCreateInfo stages[4] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .pNext = tess_cases[i].tcs_sg ? &crss : NULL,
           .stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, .module = tcs_mod, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .pNext = tess_cases[i].tes_sg ? &erss : NULL,
           .stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, .module = tes_mod, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_mod, .pName = "main" },
      };
      VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
      };
      VkPipelineTessellationStateCreateInfo ts = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
         .patchControlPoints = 4U,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
         .stageCount = 4U, .pStages = stages,
         .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pTessellationState = &ts,
         .pViewportState = &vps, .pRasterizationState = &rs,
         .pMultisampleState = &ms, .pColorBlendState = &cb,
         .layout = layout, .renderPass = rp,
      }, NULL, &pipe) == VK_SUCCESS);

      VkPipelineExecutablePropertiesKHR ep[4] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
      };
      uint32_t ec = 4U;
      assert(p_get_exec(device, &(VkPipelineInfoKHR){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipe,
      }, &ec, ep) == VK_SUCCESS && ec == 4U);
      const uint32_t exp_tcs = tess_cases[i].tcs_sg ? tess_cases[i].tcs_sg : 128U;
      const uint32_t exp_tes = tess_cases[i].tes_sg ? tess_cases[i].tes_sg : 128U;
      bool saw_tcs = false, saw_tes = false;
      for (uint32_t e = 0; e < ec; e++) {
         if (ep[e].stages == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
            assert(ep[e].subgroupSize == exp_tcs);
            saw_tcs = true;
         } else if (ep[e].stages == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
            assert(ep[e].subgroupSize == exp_tes);
            saw_tes = true;
         }
      }
      assert(saw_tcs && saw_tes);
      p_vkDestroyPipeline(device, pipe, NULL);
   }

   /* GS across default / 32 / 64 / 128. */
   const uint32_t gs_cases[] = { 0U, 32U, 64U, 128U };
   for (unsigned i = 0; i < ARRAY_SIZE(gs_cases); i++) {
      VkPipelineShaderStageRequiredSubgroupSizeCreateInfo grss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
         .requiredSubgroupSize = gs_cases[i],
      };
      VkPipelineShaderStageCreateInfo stages[3] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .pNext = gs_cases[i] ? &grss : NULL,
           .stage = VK_SHADER_STAGE_GEOMETRY_BIT, .module = gs_mod, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_mod, .pName = "main" },
      };
      VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
         .stageCount = 3U, .pStages = stages,
         .pVertexInputState = &vi, .pInputAssemblyState = &ia,
         .pViewportState = &vps, .pRasterizationState = &rs,
         .pMultisampleState = &ms, .pColorBlendState = &cb,
         .layout = layout, .renderPass = rp,
      }, NULL, &pipe) == VK_SUCCESS);

      VkPipelineExecutablePropertiesKHR ep[3] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR },
      };
      uint32_t ec = 3U;
      assert(p_get_exec(device, &(VkPipelineInfoKHR){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipe,
      }, &ec, ep) == VK_SUCCESS && ec == 3U);
      const uint32_t exp_gs = gs_cases[i] ? gs_cases[i] : 128U;
      bool saw_gs = false;
      for (uint32_t e = 0; e < ec; e++) {
         if (ep[e].stages == VK_SHADER_STAGE_GEOMETRY_BIT) {
            assert(ep[e].subgroupSize == exp_gs);
            saw_gs = true;
         }
      }
      assert(saw_gs);
      p_vkDestroyPipeline(device, pipe, NULL);
   }

   p_vkDestroyRenderPass(device, rp, NULL);
   p_vkDestroyPipelineLayout(device, layout, NULL);
   p_vkDestroyShaderModule(device, fs_mod, NULL);
   p_vkDestroyShaderModule(device, gs_mod, NULL);
   p_vkDestroyShaderModule(device, tes_mod, NULL);
   p_vkDestroyShaderModule(device, tcs_mod, NULL);
   p_vkDestroyShaderModule(device, vs_mod, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   fprintf(stderr, "PASS: All-stage subgroups and SSC (0x3f, quadAll=1, 32/64/128)\n");
}

static uint32_t
count_gfx_sub_cmds(const struct pvr_volcanic_cmd_buffer *cb)
{
   uint32_t n = 0U;
   list_for_each_entry (struct pvr_volcanic_sub_cmd, sc, &cb->sub_cmds, link) {
      if (sc->type == PVR_SUB_CMD_TYPE_GRAPHICS)
         n++;
   }
   return n;
}

static void
create_bound_test_image(PFN_vkCreateImage p_vkCreateImage,
                        PFN_vkGetImageMemoryRequirements p_vkGetImageMemoryRequirements,
                        PFN_vkAllocateMemory p_vkAllocateMemory,
                        PFN_vkBindImageMemory p_vkBindImageMemory,
                        PFN_vkCreateImageView p_vkCreateImageView,
                        VkDevice device,
                        uint32_t mem_type,
                        VkFormat format,
                        VkImageUsageFlags usage,
                        VkImageAspectFlags aspect,
                        uint32_t mip_levels,
                        VkImage *out_img,
                        VkDeviceMemory *out_mem,
                        VkImageView *out_view)
{
   assert(p_vkCreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = { 64U, 64U, 1U },
      .mipLevels = mip_levels,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   }, NULL, out_img) == VK_SUCCESS);

   VkMemoryRequirements req;
   p_vkGetImageMemoryRequirements(device, *out_img, &req);
   uint32_t idx = 0U;
   while (!(req.memoryTypeBits & (1U << idx)))
      idx++;
   (void)mem_type;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = idx,
   }, NULL, out_mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, *out_img, *out_mem, 0U) == VK_SUCCESS);
   assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = *out_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {
         .aspectMask = aspect,
         .baseMipLevel = 0U,
         .levelCount = 1U,
         .baseArrayLayer = 0U,
         .layerCount = 1U,
      },
   }, NULL, out_view) == VK_SUCCESS);
}

static void check_dynamic_render_smart_barrier_split(void)
{
   assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
   assert(setenv("PVR_VOLCANIC_BVNC", "71.2.2448.1212", 1) == 0);
   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3,
      },
   }, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pdev_count = 1U;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   assert(p_vkEnumeratePhysicalDevices(instance, &pdev_count, &pdev) == VK_SUCCESS);

   float prio = 1.0f;
   VkPhysicalDeviceVulkan13Features feat13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &feat13,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = 0U,
         .queueCount = 1U,
         .pQueuePriorities = &prio,
      },
   }, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkResetCommandBuffer);
   LOAD_DEV(vkCmdBeginRendering);
   LOAD_DEV(vkCmdEndRendering);
   LOAD_DEV(vkCmdPipelineBarrier2);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdSetViewport);
   LOAD_DEV(vkCmdSetScissor);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);

   VkImage color_img, ds_img, other_img;
   VkDeviceMemory color_mem, ds_mem, other_mem;
   VkImageView color_view, ds_view, other_view;
   const VkImageUsageFlags color_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
      VK_IMAGE_USAGE_STORAGE_BIT;
   create_bound_test_image(p_vkCreateImage, p_vkGetImageMemoryRequirements,
                           p_vkAllocateMemory, p_vkBindImageMemory,
                           p_vkCreateImageView, device, 0U,
                           VK_FORMAT_R8G8B8A8_UNORM, color_usage,
                           VK_IMAGE_ASPECT_COLOR_BIT, 2U,
                           &color_img, &color_mem, &color_view);
   create_bound_test_image(p_vkCreateImage, p_vkGetImageMemoryRequirements,
                           p_vkAllocateMemory, p_vkBindImageMemory,
                           p_vkCreateImageView, device, 0U,
                           VK_FORMAT_D32_SFLOAT,
                           VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_SAMPLED_BIT,
                           VK_IMAGE_ASPECT_DEPTH_BIT, 1U,
                           &ds_img, &ds_mem, &ds_view);
   create_bound_test_image(p_vkCreateImage, p_vkGetImageMemoryRequirements,
                           p_vkAllocateMemory, p_vkBindImageMemory,
                           p_vkCreateImageView, device, 0U,
                           VK_FORMAT_R8G8B8A8_UNORM, color_usage,
                           VK_IMAGE_ASPECT_COLOR_BIT, 1U,
                           &other_img, &other_mem, &other_view);

   VkBuffer buf = VK_NULL_HANDLE;
   assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4096U,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   }, NULL, &buf) == VK_SUCCESS);
   VkMemoryRequirements breq;
   p_vkGetBufferMemoryRequirements(device, buf, &breq);
   uint32_t bidx = 0U;
   while (!(breq.memoryTypeBits & (1U << bidx)))
      bidx++;
   VkDeviceMemory buf_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = breq.size,
      .memoryTypeIndex = bidx,
   }, NULL, &buf_mem) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, buf, buf_mem, 0U) == VK_SUCCESS);

   /* Minimal VS + FS dynamic rendering pipeline. */
   static const uint32_t vs_spv[] = {
      0x07230203U, 0x00010300U, 0x0008000bU, 0x0000000dU, 0x00000000U, 0x00020011U,
      0x00000001U, 0x0006000bU, 0x00000001U, 0x4c534c47U, 0x6474732eU, 0x3035342eU,
      0x00000000U, 0x0003000eU, 0x00000000U, 0x00000001U, 0x0006000fU, 0x00000000U,
      0x00000004U, 0x6e69616dU, 0x00000000U, 0x00000009U, 0x00040047U, 0x00000009U,
      0x0000000bU, 0x00000000U, 0x00020013U, 0x00000002U, 0x00030021U, 0x00000003U,
      0x00000002U, 0x00030016U, 0x00000006U, 0x00000020U, 0x00040017U, 0x00000007U,
      0x00000006U, 0x00000004U, 0x00040020U, 0x00000008U, 0x00000003U, 0x00000007U,
      0x0004003bU, 0x00000008U, 0x00000009U, 0x00000003U, 0x0004002bU, 0x00000006U,
      0x0000000aU, 0x00000000U, 0x0004002bU, 0x00000006U, 0x0000000bU, 0x3f800000U,
      0x0007002cU, 0x00000007U, 0x0000000cU, 0x0000000aU, 0x0000000aU, 0x0000000aU,
      0x0000000bU, 0x00050036U, 0x00000002U, 0x00000004U, 0x00000000U, 0x00000003U,
      0x000200f8U, 0x00000005U, 0x0003003eU, 0x00000009U, 0x0000000cU, 0x000100fdU,
      0x00010038U,
   };
   static const uint32_t fs_spv[] = {
      0x07230203U, 0x00010300U, 0x0008000bU, 0x0000000cU, 0x00000000U, 0x00020011U,
      0x00000001U, 0x0006000bU, 0x00000001U, 0x4c534c47U, 0x6474732eU, 0x3035342eU,
      0x00000000U, 0x0003000eU, 0x00000000U, 0x00000001U, 0x0006000fU, 0x00000004U,
      0x00000004U, 0x6e69616dU, 0x00000000U, 0x00000009U, 0x00030010U, 0x00000004U,
      0x00000007U, 0x00040047U, 0x00000009U, 0x0000001eU, 0x00000000U, 0x00020013U,
      0x00000002U, 0x00030021U, 0x00000003U, 0x00000002U, 0x00030016U, 0x00000006U,
      0x00000020U, 0x00040017U, 0x00000007U, 0x00000006U, 0x00000004U, 0x00040020U,
      0x00000008U, 0x00000003U, 0x00000007U, 0x0004003bU, 0x00000008U, 0x00000009U,
      0x00000003U, 0x0004002bU, 0x00000006U, 0x0000000aU, 0x3f800000U, 0x0007002cU,
      0x00000007U, 0x0000000bU, 0x0000000aU, 0x0000000aU, 0x0000000aU, 0x0000000aU,
      0x00050036U, 0x00000002U, 0x00000004U, 0x00000000U, 0x00000003U, 0x000200f8U,
      0x00000005U, 0x0003003eU, 0x00000009U, 0x0000000bU, 0x000100fdU, 0x00010038U,
   };
   VkShaderModule vs_mod, fs_mod;
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(vs_spv), .pCode = vs_spv,
   }, NULL, &vs_mod) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(fs_spv), .pCode = fs_spv,
   }, NULL, &fs_mod) == VK_SUCCESS);

   VkPipelineLayout layout = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   }, NULL, &layout) == VK_SUCCESS);

   const VkFormat col_fmt = VK_FORMAT_R8G8B8A8_UNORM;
   VkPipelineRenderingCreateInfo dyn_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1U,
      .pColorAttachmentFormats = &col_fmt,
      .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
   };
   VkPipelineShaderStageCreateInfo stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_mod, .pName = "main" },
   };
   VkPipelineColorBlendAttachmentState cb_att = { .colorWriteMask = 0xfU };
   VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
   VkPipeline pipe = VK_NULL_HANDLE;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &dyn_info,
      .stageCount = 2U, .pStages = stages,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO },
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST },
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U, .scissorCount = 1U },
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .lineWidth = 1.0f },
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT },
      .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
         .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE,
         .depthCompareOp = VK_COMPARE_OP_ALWAYS },
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U, .pAttachments = &cb_att },
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = 2U, .pDynamicStates = dyn_states },
      .layout = layout,
   }, NULL, &pipe) == VK_SUCCESS);

   VkCommandPool pool = VK_NULL_HANDLE;
   assert(p_vkCreateCommandPool(device, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   }, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1U,
   }, &cb) == VK_SUCCESS);
   struct pvr_volcanic_cmd_buffer *drv = pvr_volcanic_cmd_buffer_from_handle(cb);

   const VkRenderingAttachmentInfo col_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color_view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
   };
   const VkRenderingAttachmentInfo ds_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = ds_view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
   };
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { 64U, 64U } },
      .layerCount = 1U,
      .colorAttachmentCount = 1U,
      .pColorAttachments = &col_att,
      .pDepthAttachment = &ds_att,
   };
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   const VkViewport vp = { 0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f };
   const VkRect2D sc = { { 0, 0 }, { 64U, 64U } };

   /* 1. Benign barriers inside dynamic rendering MUST NOT split (sub_cmd == 1)
    *    and MUST leave DONT_CARE store masks untouched.
    */
   assert(p_vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
   p_vkCmdBeginRendering(cb, &ri);
   p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   p_vkCmdSetViewport(cb, 0U, 1U, &vp);
   p_vkCmdSetScissor(cb, 0U, 1U, &sc);
   p_vkCmdDraw(cb, 3U, 1U, 0U, 0U);

   /* 1b. TOP_OF_PIPE -> FRAGMENT_SHADER memory barrier. */
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .srcAccessMask = VK_ACCESS_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1U, .pMemoryBarriers = &mb,
   });
   assert(!drv->geom_wait_frag_pending);
   /* 1c. HOST -> FRAGMENT_SHADER. */
   mb.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
   mb.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1U, .pMemoryBarriers = &mb,
   });
   assert(!drv->geom_wait_frag_pending);
   /* 1d. TRANSFER -> VERTEX_SHADER buffer barrier (also no geom_wait_frag!). */
   VkBufferMemoryBarrier2 bb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .buffer = buf, .offset = 0U, .size = VK_WHOLE_SIZE,
   };
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1U, .pBufferMemoryBarriers = &bb,
   });
   assert(!drv->geom_wait_frag_pending);
   /* 1e. COMPUTE -> VERTEX_SHADER buffer barrier. */
   bb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   bb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1U, .pBufferMemoryBarriers = &bb,
   });
   assert(!drv->geom_wait_frag_pending);
   /* 1f. VERTEX_SHADER -> FRAGMENT_SHADER buffer & memory barriers. */
   bb.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
   bb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   bb.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   bb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1U, .pBufferMemoryBarriers = &bb,
   });
   mb.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
   mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
   mb.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1U, .pMemoryBarriers = &mb,
   });
   assert(!drv->geom_wait_frag_pending);
   /* 1a. Pure execution-only barrier (does not split dynamic rendering; still
    *     conservatively sets geom_wait_frag_pending because vkCmdPipelineBarrier
    *     strips stages when all barrier counts are 0).
    */
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   });
   /* 1g. Read -> read memory barrier. */
   mb.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   mb.srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1U, .pMemoryBarriers = &mb,
   });
   /* 1h. Non-attachment image barrier (even with layout change + COLOR_ATT_WRITE). */
   VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = other_img,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
   };
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1U, .pImageMemoryBarriers = &ib,
   });
   /* 1i. Same-image non-overlapping mip level (mip 1 while view binds mip 0). */
   ib.image = color_img;
   ib.subresourceRange.baseMipLevel = 1U;
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1U, .pImageMemoryBarriers = &ib,
   });
   /* 1j. Active color attachment read->read & att-write->att-write (same layout). */
   ib.subresourceRange.baseMipLevel = 0U;
   ib.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   ib.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   ib.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   ib.srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   ib.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   ib.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1U, .pImageMemoryBarriers = &ib,
   });
   ib.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   ib.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   ib.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   ib.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1U, .pImageMemoryBarriers = &ib,
   });
   /* 1k. Buffer barrier with COLOR_ATTACHMENT_WRITE (buffers are not attachments). */
   bb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   bb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   bb.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   bb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1U, .pBufferMemoryBarriers = &bb,
   });

   p_vkCmdDraw(cb, 3U, 1U, 0U, 0U);
   assert(drv->current_sub_cmd != NULL);
   assert(drv->current_sub_cmd->color_store_mask == 0U);
   assert(!drv->current_sub_cmd->depth_store);
   p_vkCmdEndRendering(cb);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
   assert(count_gfx_sub_cmds(drv) == 1U);

   /* 2. Coherency-critical barriers MUST split and force store masks. */
   const struct {
      const char *name;
      int kind; /* 0 = image, 1 = mem, 2 = buf */
      VkImage image;
      VkImageAspectFlags aspect;
      VkImageLayout old_layout;
      VkImageLayout new_layout;
      VkDependencyFlags dep_flags;
      VkPipelineStageFlags2 src_stage;
      VkAccessFlags2 src_access;
      VkPipelineStageFlags2 dst_stage;
      VkAccessFlags2 dst_access;
   } split_cases[] = {
      { "color->sampled", 0, color_img, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0U,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT },
      { "color->input_by_region", 0, color_img, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_DEPENDENCY_BY_REGION_BIT,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT },
      { "color->transfer_src", 0, color_img, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0U,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT },
      { "color->storage", 0, color_img, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, 0U,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT },
      { "color_layout_transition", 0, color_img, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0U,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT },
      { "depth->sampled", 0, ds_img, VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, 0U,
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT },
      { "non_att_storage_raw", 0, other_img, VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, 0U,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT },
      { "global_mem_write->shader_read", 1, VK_NULL_HANDLE, 0U,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED, 0U,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT },
      { "global_mem_write->indirect", 1, VK_NULL_HANDLE, 0U,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED, 0U,
        VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT },
      { "buf_fs_storage->indirect", 2, VK_NULL_HANDLE, 0U,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED, 0U,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT },
   };

   for (unsigned i = 0U; i < ARRAY_SIZE(split_cases); i++) {
      assert(p_vkResetCommandBuffer(cb, 0U) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
      p_vkCmdBeginRendering(cb, &ri);
      p_vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      p_vkCmdSetViewport(cb, 0U, 1U, &vp);
      p_vkCmdSetScissor(cb, 0U, 1U, &sc);
      p_vkCmdDraw(cb, 3U, 1U, 0U, 0U);
      if (split_cases[i].kind == 0) {
         VkImageMemoryBarrier2 b = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = split_cases[i].src_stage,
            .srcAccessMask = split_cases[i].src_access,
            .dstStageMask = split_cases[i].dst_stage,
            .dstAccessMask = split_cases[i].dst_access,
            .oldLayout = split_cases[i].old_layout,
            .newLayout = split_cases[i].new_layout,
            .image = split_cases[i].image,
            .subresourceRange = { split_cases[i].aspect, 0U, 1U, 0U, 1U },
         };
         p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .dependencyFlags = split_cases[i].dep_flags,
            .imageMemoryBarrierCount = 1U, .pImageMemoryBarriers = &b,
         });
      } else if (split_cases[i].kind == 1) {
         VkMemoryBarrier2 b = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = split_cases[i].src_stage,
            .srcAccessMask = split_cases[i].src_access,
            .dstStageMask = split_cases[i].dst_stage,
            .dstAccessMask = split_cases[i].dst_access,
         };
         p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .dependencyFlags = split_cases[i].dep_flags,
            .memoryBarrierCount = 1U, .pMemoryBarriers = &b,
         });
      } else {
         VkBufferMemoryBarrier2 b = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = split_cases[i].src_stage,
            .srcAccessMask = split_cases[i].src_access,
            .dstStageMask = split_cases[i].dst_stage,
            .dstAccessMask = split_cases[i].dst_access,
            .buffer = buf, .offset = 0U, .size = VK_WHOLE_SIZE,
         };
         p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .dependencyFlags = split_cases[i].dep_flags,
            .bufferMemoryBarrierCount = 1U, .pBufferMemoryBarriers = &b,
         });
      }
      assert(drv->current_sub_cmd == NULL);
      p_vkCmdDraw(cb, 3U, 1U, 0U, 0U);
      p_vkCmdEndRendering(cb);
      assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
      assert(count_gfx_sub_cmds(drv) == 2U);
      struct pvr_volcanic_sub_cmd *first =
         list_first_entry(&drv->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      assert(first->color_store_mask == 1U);
      assert(first->depth_store);
   }

   /* 3. Clear-only pass: benign barrier stays unsplit; active RAW splits. */
   assert(p_vkResetCommandBuffer(cb, 0U) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
   p_vkCmdBeginRendering(cb, &ri);
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1U,
      .pMemoryBarriers = &(VkMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      },
   });
   assert(drv->current_sub_cmd != NULL);
   assert(drv->current_sub_cmd->color_store_mask == 0U);
   p_vkCmdPipelineBarrier2(cb, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1U,
      .pImageMemoryBarriers = &(VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = color_img,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
      },
   });
   assert(drv->current_sub_cmd == NULL);
   p_vkCmdEndRendering(cb);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
   assert(count_gfx_sub_cmds(drv) == 1U);
   assert(list_first_entry(&drv->sub_cmds, struct pvr_volcanic_sub_cmd, link)->color_store_mask == 1U);

   p_vkDestroyCommandPool(device, pool, NULL);
   p_vkDestroyPipeline(device, pipe, NULL);
   p_vkDestroyPipelineLayout(device, layout, NULL);
   p_vkDestroyShaderModule(device, fs_mod, NULL);
   p_vkDestroyShaderModule(device, vs_mod, NULL);
   p_vkDestroyBuffer(device, buf, NULL);
   p_vkFreeMemory(device, buf_mem, NULL);
   p_vkDestroyImageView(device, other_view, NULL);
   p_vkDestroyImage(device, other_img, NULL);
   p_vkFreeMemory(device, other_mem, NULL);
   p_vkDestroyImageView(device, ds_view, NULL);
   p_vkDestroyImage(device, ds_img, NULL);
   p_vkFreeMemory(device, ds_mem, NULL);
   p_vkDestroyImageView(device, color_view, NULL);
   p_vkDestroyImage(device, color_img, NULL);
   p_vkFreeMemory(device, color_mem, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   fprintf(stderr, "PASS: Dynamic-render smart barrier coalescing (11 benign unsplit, 10 RAW/layout split, clear-only)\n");
}

int main(void)
{
   if (getenv("PVR_TEST_EXPORT_COHERENCY_CHILD"))
      return run_export_cache_coherency();
   if (getenv("PVR_TEST_XFB_QUERIES_CHILD"))
      return run_xfb_queries_test();
   if (getenv("PVR_TEST_CS_QUAD_SSC_CHILD"))
      return run_cs_quad_and_ssc();
   if (getenv("PVR_TEST_CSF4_LOCAL_ID_CHILD"))
      return run_csf4_local_id_keeps_wgid();

   const char *env = getenv("PVR_VOLCANIC_CDM_FENCE_MODE");
   const char *keep = getenv("PVR_VOLCANIC_KEEP_PDS_FENCE");
   if (env || keep) {
      enum fence_mode mode = LEGACY;
      for (unsigned i = TIER1; env && i <= TIER3_PDS; i++) {
         if (strcmp(env, fence_modes[i]) == 0)
            mode = i;
      }
      assert(setenv("PVR_VOLCANIC_CPU_TRANSFER", "1", 1) == 0);
      return run_shim_test(mode, !keep || strcmp(keep, "0") != 0,
                           false, false, false, false, false, false);
   }

   check_fence_mode(NULL, LEGACY, true);
   check_fence_mode("unrecognized", LEGACY, true);
   check_fence_mode("legacy", LEGACY, false);
   for (unsigned i = TIER1; i <= TIER3_PDS; i++)
      check_fence_mode(fence_modes[i], i, true);
   check_fence_mode("tier1", TIER1, false);
   check_async_slot_fence_error();
   check_async_gpu_transfer_mode();
   check_load_tile_clip_mode(false);
   check_load_tile_clip_mode(true);
   check_hotpath_cleanups_mode(false);
   check_hotpath_cleanups_mode(true);
   check_zls_elision_mode(false);
   check_zls_elision_mode(true);
   check_opaque_blend_hsr_disabled();
   check_array_tao_cache_isolation();
   check_wgid(NULL, 2048, false);
   check_wgid("16", 16, true);
   check_wgid("64", 64, false);
   check_wgid("17", 2048, false);
   check_cs_shareds_over_128_and_512("70.3.2448.1042");
   check_cs_shareds_over_128_and_512("71.2.2448.1212");
   check_depth_only_nofs_and_d24s8_swizzle();
   check_csf4_local_id_keeps_wgid("70.3.2448.1042", true);
   check_csf4_local_id_keeps_wgid("71.2.2448.1212", false);
   check_tess_gen_dedup_and_sharing("70.3.2448.1042");
   check_tess_prefix_order_dispatch("70.3.2448.1042");
   check_tess_prefix_order_dispatch("71.2.2448.1212");
   check_cs_quad_and_ssc();
   check_xfb_queries();
   check_ext_wait_and_csf5_cdm();
   check_export_cache_coherency();
   check_fs_subgroups_and_ssc();
   check_all_stage_subgroups_and_ssc();
   check_dynamic_render_smart_barrier_split();
   return 0;
}
