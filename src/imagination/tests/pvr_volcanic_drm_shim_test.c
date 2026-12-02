/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <dlfcn.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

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

#define LOAD_INST(fn)                                                \
   PFN_##fn p_##fn = (PFN_##fn)p_vkGetInstanceProcAddr(instance, #fn); \
   assert(p_##fn != NULL)

#define LOAD_DEV(fn)                                             \
   PFN_##fn p_##fn = (PFN_##fn)p_vkGetDeviceProcAddr(device, #fn); \
   assert(p_##fn != NULL)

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
   /* Distinguish a USC-waiting shared load from the NOP USC drain. */
   if (kernel == SHARED_LOAD || kernel == USC_DRAIN)
      assert(!!(words[6] & 0x7ffu) == (kernel == SHARED_LOAD));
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
            check_kernel(&packets, USC_DRAIN, false, SD_USC);
            if (keep_fence)
               check_kernel(&packets, PDS_FENCE, true, SD_PDS);
            load_seq = !keep_fence;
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

static int run_shim_test(enum fence_mode mode, bool keep_fence, bool test_wgid)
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
      .apiVersion = VK_API_VERSION_1_2,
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
      VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl = {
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
         assert(sg.subgroupSize == 128U);
         assert(sg_ctrl.minSubgroupSize == 128U);
         assert(sg_ctrl.maxSubgroupSize == 128U);
         assert(sg_ctrl.maxComputeWorkgroupSubgroups == 4U);
         assert(props2.properties.limits.maxComputeWorkGroupInvocations ==
                512U);
         assert(props2.properties.limits.maxComputeSharedMemorySize ==
                32768U);
         assert(props2.properties.limits.maxStorageBufferRange >=
                (256U * 1024U * 1024U));
         assert(props2.properties.limits.maxImageDimension2D == 32768U);
         assert(props2.properties.limits.maxFramebufferWidth == 32768U);

         LOAD_INST(vkGetPhysicalDeviceFeatures2);
         VkPhysicalDeviceVulkan12Features feat12 = {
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
         assert(feat11.storageBuffer16BitAccess == VK_TRUE);
         assert(feat12.storageBuffer8BitAccess == VK_TRUE);
         assert(feat12.shaderFloat16 == VK_TRUE);
         assert(feat12.shaderInt8 == VK_TRUE);

         printf("Enumerated Volcanic device: %s (subgroupSize=%u, maxInvoc=%u, maxSSBO=%u)\n",
                props2.properties.deviceName,
                sg.subgroupSize,
                props2.properties.limits.maxComputeWorkGroupInvocations,
                props2.properties.limits.maxStorageBufferRange);
         break;
      }
   }
   assert(pdev != VK_NULL_HANDLE);

   /* Create real Volcanic VkDevice. */
   const float queue_prio = 1.0f;
   const VkDeviceQueueCreateInfo queue_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &queue_prio,
   };
   const VkDeviceCreateInfo dev_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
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
      .size = 4096,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   res = p_vkCreateBuffer(device, &buf_ci, NULL, &buf);
   assert(res == VK_SUCCESS);

   VkMemoryRequirements buf_req = { 0 };
   p_vkGetBufferMemoryRequirements(device, buf, &buf_req);
   assert(buf_req.size >= 4096);

   VkDeviceMemory buf_mem = VK_NULL_HANDLE;
   const VkMemoryAllocateInfo buf_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = buf_req.size,
      .memoryTypeIndex = 0,
   };
   res = p_vkAllocateMemory(device, &buf_alloc, NULL, &buf_mem);
   assert(res == VK_SUCCESS);

   void *mapped = NULL;
   res = p_vkMapMemory(device, buf_mem, 0, 4096, 0, &mapped);
   assert(res == VK_SUCCESS && mapped != NULL);
   memset(mapped, 0, 4096);
   p_vkUnmapMemory(device, buf_mem);

   res = p_vkBindBufferMemory(device, buf, buf_mem, 0);
   assert(res == VK_SUCCESS);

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
   const VkRenderPassCreateInfo rp_ci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &att,
      .subpassCount = 1,
      .pSubpasses = &subpass,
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
   const VkPipelineVertexInputStateCreateInfo vi_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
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
   const VkPipelineMultisampleStateCreateInfo ms_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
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
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   res = p_vkAllocateCommandBuffers(device, &cb_alloc, &cmd);
   assert(res == VK_SUCCESS);

   const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   res = p_vkBeginCommandBuffer(cmd, &begin_info);
   assert(res == VK_SUCCESS);

   p_vkCmdFillBuffer(cmd, buf, 0, 2048, 0x12345678u);
   const VkBufferCopy copy_region = {
      .srcOffset = 0,
      .dstOffset = 2048,
      .size = 2048,
   };
   p_vkCmdCopyBuffer(cmd, buf, buf, 1, &copy_region);

   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
   p_vkCmdBindDescriptorSets(cmd,
                             VK_PIPELINE_BIND_POINT_COMPUTE,
                             playout,
                             0,
                             1,
                             &dset,
                             0,
                             NULL);
   p_vkCmdDispatch(cmd, 8, 1, 1);

   const VkClearValue clear_val = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } };
   const VkRenderPassBeginInfo rp_begin = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rpass,
      .framebuffer = fb,
      .renderArea = { { 0, 0 }, { 256, 256 } },
      .clearValueCount = 1,
      .pClearValues = &clear_val,
   };
   const uint16_t indices[] = { 0, 4, 5, 6, UINT16_MAX, 7, 8, 9 };
   p_vkCmdUpdateBuffer(cmd, buf, 3840, sizeof(indices), indices);
   const VkMemoryBarrier index_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_INDEX_READ_BIT,
   };
   p_vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                          0, 1, &index_barrier, 0, NULL, 0, NULL);
   p_vkCmdBeginRenderPass(cmd, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
   p_vkCmdBindIndexBuffer(cmd, buf, 3840, VK_INDEX_TYPE_UINT16);
   p_vkCmdDrawIndexed(cmd, 7, 1, 1, -4, 0);
   VkClearRect rects[700];
   for (unsigned i = 0; i < 700; ++i)
      rects[i] = (VkClearRect){ .rect = {{i % 256, i / 256}, {1, 1}}, .layerCount = 1 };
   const VkClearAttachment clear = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .clearValue = clear_val };
   p_vkCmdClearAttachments(cmd, 1, &clear, 700, rects);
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

   /* Exercise a trailing barrier with no following dispatch. */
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
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   };
   p_vkCmdPipelineBarrier(tail_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                          0, NULL, 0, NULL);
   res = p_vkEndCommandBuffer(tail_cmd);
   assert(res == VK_SUCCESS);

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
   res = p_vkQueueSubmit(queue, 1, &smoke_submit, VK_NULL_HANDLE);
   fflush(stderr);
   assert(dup2(saved_fd, STDERR_FILENO) >= 0);
   close(saved_fd);
   assert(res == VK_SUCCESS);
   rewind(render_packets);
   char packet_line[2048];
   uint64_t handle = 0;
   unsigned qwords = 0;
   bool strip_restart = false;
   while (fgets(packet_line, sizeof(packet_line), render_packets)) {
      char *field = strstr(packet_line, "handle[0]: ");
      if (field)
         assert(sscanf(field, "handle[0]: %" SCNx64, &handle) == 1);
      field = strstr(packet_line, "dce_cs(");
      if (field) {
         assert(sscanf(field, "dce_cs(%uqw)", &qwords) == 1);
         char *word = strchr(field, ':') + 1;
         for (; *word == ' ';) {
            uint64_t packet = strtoull(word, &word, 16);
            if (packet >> 56 == 6 && (uint32_t)(packet >> 24) == UINT16_MAX &&
                (packet & (1u << 23)) && ((packet >> 19) & 15) == 5)
               strip_restart = true;
         }
      }
   }
   assert(strip_restart);
   assert(qwords > 65536 / 8 && handle >> 32 == qwords);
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

   /* Clean teardown. */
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
      int result = run_shim_test(mode, keep_fence, false);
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
      int saved = dup(STDERR_FILENO);
      assert(saved >= 0 && dup2(fileno(capture), STDERR_FILENO) >= 0);
      int result = run_shim_test(LEGACY, true, true);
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

int main(void)
{
   const char *env = getenv("PVR_VOLCANIC_CDM_FENCE_MODE");
   const char *keep = getenv("PVR_VOLCANIC_KEEP_PDS_FENCE");
   if (env || keep) {
      enum fence_mode mode = LEGACY;
      for (unsigned i = TIER1; env && i <= TIER3_PDS; i++) {
         if (strcmp(env, fence_modes[i]) == 0)
            mode = i;
      }
      return run_shim_test(mode, !keep || strcmp(keep, "0") != 0, false);
   }

   check_fence_mode(NULL, LEGACY, true);
   check_fence_mode("unrecognized", LEGACY, true);
   check_fence_mode("legacy", LEGACY, false);
   for (unsigned i = TIER1; i <= TIER3_PDS; i++)
      check_fence_mode(fence_modes[i], i, true);
   check_fence_mode("tier1", TIER1, false);
   check_wgid(NULL, 2048, false);
   check_wgid("16", 16, true);
   check_wgid("64", 64, false);
   check_wgid("17", 2048, false);
   return 0;
}
