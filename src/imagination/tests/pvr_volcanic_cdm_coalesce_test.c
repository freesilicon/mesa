/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pvr_volcanic_cdm_coalesce_test.c
 *
 * \brief Checks which barriers between dispatches end a CSF5 compute job.
 *
 * Counts the jobs that reach the winsys, not only the recorded sub-commands,
 * and walks the recorded CDM stream to check what orders the dispatches that
 * share a job. The shim doesn't run shaders, so this says nothing about
 * whether the hardware honours that ordering.
 */

#undef NDEBUG
#include <assert.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>
#include <vulkan/vulkan.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_csb.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_cdm_coalesce_spv.h"
#include "pvr_winsys.h"
#include "volcanic/pvr_volcanic_private.h"

/* Enough to need more than one control stream BO. */
#define NUM_DISPATCHES 64

#define DEVICE_PROCS(X)                                                       \
   X(AllocateCommandBuffers)                                                  \
   X(AllocateDescriptorSets)                                                  \
   X(AllocateMemory)                                                          \
   X(BeginCommandBuffer)                                                      \
   X(BindBufferMemory)                                                        \
   X(CmdBeginRendering)                                                       \
   X(CmdBindDescriptorSets)                                                   \
   X(CmdBindPipeline)                                                         \
   X(CmdCopyBuffer)                                                           \
   X(CmdDispatch)                                                             \
   X(CmdDispatchIndirect)                                                     \
   X(CmdEndRendering)                                                         \
   X(CmdPipelineBarrier)                                                      \
   X(CmdPipelineBarrier2)                                                     \
   X(CmdPushConstants)                                                        \
   X(CmdSetEvent)                                                             \
   X(CreateBuffer)                                                            \
   X(CreateCommandPool)                                                       \
   X(CreateComputePipelines)                                                  \
   X(CreateDescriptorPool)                                                    \
   X(CreateDescriptorSetLayout)                                               \
   X(CreateEvent)                                                             \
   X(CreatePipelineLayout)                                                    \
   X(CreateShaderModule)                                                      \
   X(DestroyBuffer)                                                           \
   X(DestroyCommandPool)                                                      \
   X(DestroyDescriptorPool)                                                   \
   X(DestroyDescriptorSetLayout)                                              \
   X(DestroyDevice)                                                           \
   X(DestroyEvent)                                                            \
   X(DestroyPipeline)                                                         \
   X(DestroyPipelineLayout)                                                   \
   X(DestroyShaderModule)                                                     \
   X(EndCommandBuffer)                                                        \
   X(FreeMemory)                                                              \
   X(GetBufferMemoryRequirements)                                             \
   X(GetDeviceQueue)                                                          \
   X(QueueSubmit)                                                             \
   X(QueueWaitIdle)                                                           \
   X(ResetCommandBuffer)

static struct {
#define DECLARE_PROC(name) PFN_vk##name name;
   DEVICE_PROCS(DECLARE_PROC)
#undef DECLARE_PROC
} vk;

static VkDevice device;
static VkQueue queue;
static VkCommandBuffer cmd;
static VkBuffer buffer;
static VkPipelineLayout layout;
static VkDescriptorSet set;
static VkPipeline pipeline;

static const struct pvr_winsys_ops *real_ops;
static unsigned num_kicks;

static VkResult
count_compute_submit(const struct pvr_winsys_compute_ctx *ctx,
                     const struct pvr_winsys_compute_submit_info *submit_info,
                     const struct pvr_device_info *dev_info,
                     struct vk_sync *signal_sync)
{
   num_kicks++;
   return real_ops->compute_submit(ctx, submit_info, dev_info, signal_sync);
}

static const struct pvr_volcanic_cmd_buffer *begin(void)
{
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(vk.ResetCommandBuffer(cmd, 0) == VK_SUCCESS);
   assert(vk.BeginCommandBuffer(cmd, &info) == VK_SUCCESS);
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                            &set, 0, NULL);
   return pvr_volcanic_cmd_buffer_from_handle(cmd);
}

static void dispatch(uint32_t add)
{
   vk.CmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(add),
                       &add);
   vk.CmdDispatch(cmd, 4, 1, 1);
}

/* Returns the number of compute jobs handed to the winsys. */
static unsigned end_and_submit(void)
{
   assert(vk.EndCommandBuffer(cmd) == VK_SUCCESS);
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   num_kicks = 0;
   assert(vk.QueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);
   return num_kicks;
}

enum barrier_kind {
   GLOBAL_BARRIER,
   BUFFER_BARRIER,
   GLOBAL_BARRIER_V1,
   BUFFER_BARRIER_V1,
   NUM_BARRIER_KINDS,
};

static const char *const barrier_kind_names[] = {
   [GLOBAL_BARRIER] = "vkCmdPipelineBarrier2, global",
   [BUFFER_BARRIER] = "vkCmdPipelineBarrier2, buffer",
   [GLOBAL_BARRIER_V1] = "vkCmdPipelineBarrier, global",
   [BUFFER_BARRIER_V1] = "vkCmdPipelineBarrier, buffer",
};

struct dependency {
   VkPipelineStageFlags2 src_stages;
   VkAccessFlags2 src_access;
   VkPipelineStageFlags2 dst_stages;
   VkAccessFlags2 dst_access;
};

static bool has_v1_form(const struct dependency *dep)
{
   return ((dep->src_stages | dep->src_access | dep->dst_stages |
            dep->dst_access) >> 32) == 0;
}

static void barrier(enum barrier_kind kind, const struct dependency *dep)
{
   const VkMemoryBarrier2 global2 = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = dep->src_stages,
      .srcAccessMask = dep->src_access,
      .dstStageMask = dep->dst_stages,
      .dstAccessMask = dep->dst_access,
   };
   const VkBufferMemoryBarrier2 buffer2 = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = dep->src_stages,
      .srcAccessMask = dep->src_access,
      .dstStageMask = dep->dst_stages,
      .dstAccessMask = dep->dst_access,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .size = VK_WHOLE_SIZE,
   };
   const VkMemoryBarrier global1 = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = dep->src_access,
      .dstAccessMask = dep->dst_access,
   };
   const VkBufferMemoryBarrier buffer1 = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = dep->src_access,
      .dstAccessMask = dep->dst_access,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .size = VK_WHOLE_SIZE,
   };

   switch (kind) {
   case GLOBAL_BARRIER:
   case BUFFER_BARRIER:
      vk.CmdPipelineBarrier2(cmd, &(VkDependencyInfo){
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = kind == GLOBAL_BARRIER,
         .pMemoryBarriers = &global2,
         .bufferMemoryBarrierCount = kind == BUFFER_BARRIER,
         .pBufferMemoryBarriers = &buffer2,
      });
      break;
   case GLOBAL_BARRIER_V1:
   case BUFFER_BARRIER_V1:
      assert(has_v1_form(dep));
      vk.CmdPipelineBarrier(cmd, dep->src_stages, dep->dst_stages, 0,
                            kind == GLOBAL_BARRIER_V1, &global1,
                            kind == BUFFER_BARRIER_V1, &buffer1, 0, NULL);
      break;
   default:
      UNREACHABLE("bad barrier kind");
   }
}

/* What each block of a CDM stream does, see the packers in
 * pvr_volcanic_csb.c.
 */
enum block {
   /* Shared register load that waits for nothing. */
   BLOCK_LOAD,
   /* Shared register load that waits for earlier USC tasks. */
   BLOCK_LOAD_AFTER_USC,
   BLOCK_DISPATCH,
   /* Waits for earlier USC tasks, then writes back the MCU. */
   BLOCK_USC_FLUSH,
   /* PDS fence, sequentially dependent on the flush. */
   BLOCK_PDS_FENCE,
   BLOCK_TERMINATE,
};

static enum block classify_block(const uint32_t words[static 8])
{
   const struct pvr_device *dev = pvr_device_from_handle(device);
   const struct pvr_pds_upload *flush = &dev->nop_program.pds;
   const struct pvr_pds_upload *fence = &dev->pds_compute_fence_program;
   const struct VOLCANIC_CDMCTRL_KERNEL0 k0 =
      pvr_csb_unpack(&words[0], CDMCTRL_KERNEL0);
   const struct VOLCANIC_CDMCTRL_KERNEL1 k1 =
      pvr_csb_unpack(&words[1], CDMCTRL_KERNEL1);
   const struct VOLCANIC_CDMCTRL_KERNEL2 k2 =
      pvr_csb_unpack(&words[2], CDMCTRL_KERNEL2);

   assert(!k0.indirect_present);

   if (k0.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL_EXT) {
      assert(k0.pds_seq_dep);
      assert(k0.usc_target == VOLCANIC_CDMCTRL_USC_TARGET_ALL);
      assert(k1.sd_type == VOLCANIC_CDMCTRL_SD_TYPE_PDS);
      assert(k1.data_addr.addr == fence->data_offset);
      assert(k2.code_addr.addr == fence->code_offset);
      /* The terminator also releases the shared registers. */
      assert(k1.usc_common_shared == k0.event_object_present);
      return k0.event_object_present ? BLOCK_TERMINATE : BLOCK_PDS_FENCE;
   }

   assert(k0.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL);
   assert(!k0.event_object_present && !k0.pds_seq_dep);
   if (k0.usc_target == VOLCANIC_CDMCTRL_USC_TARGET_ANY) {
      assert(!k1.usc_common_shared);
      return BLOCK_DISPATCH;
   }

   assert(k1.usc_common_shared);
   if (k1.data_addr.addr == flush->data_offset &&
       k2.code_addr.addr == flush->code_offset) {
      assert(k1.sd_type == VOLCANIC_CDMCTRL_SD_TYPE_USC);
      return BLOCK_USC_FLUSH;
   }

   if (k1.sd_type == VOLCANIC_CDMCTRL_SD_TYPE_USC)
      return BLOCK_LOAD_AFTER_USC;
   assert(k1.sd_type == VOLCANIC_CDMCTRL_SD_TYPE_NONE);
   return BLOCK_LOAD;
}

static unsigned read_stream(const struct pvr_csb *csb,
                            enum block *blocks,
                            unsigned max_blocks,
                            unsigned *num_links)
{
   const struct pvr_bo *bo =
      list_first_entry(&csb->pvr_bo_list, struct pvr_bo, link);
   const uint32_t *words = bo->bo->map;
   unsigned count = 0;

   *num_links = 0;
   while (count == 0 || blocks[count - 1] != BLOCK_TERMINATE) {
      if (pvr_csb_unpack(&words[0], CDMCTRL_KERNEL0).block_type ==
          VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_LINK) {
         assert(bo != csb->pvr_bo);
         bo = list_entry(bo->link.next, struct pvr_bo, link);
         const uint64_t target =
            pvr_csb_unpack(&words[0], CDMCTRL_STREAM_LINK0).link_addrmsb.addr |
            pvr_csb_unpack(&words[1], CDMCTRL_STREAM_LINK1).link_addrlsb.addr;
         assert(target == bo->vma->dev_addr.addr);
         words = bo->bo->map;
         (*num_links)++;
         continue;
      }

      assert(count < max_blocks);
      blocks[count++] = classify_block(words);
      words += 8;
   }

   assert(bo == csb->pvr_bo && (const void *)words == csb->next);
   return count;
}

/* Checks the only job of the command buffer. */
static void check_stream(const struct pvr_volcanic_cmd_buffer *rec, bool fenced)
{
   assert(list_is_singular(&rec->sub_cmds));
   const struct pvr_volcanic_sub_cmd *sub =
      list_first_entry(&rec->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   assert(sub->type == PVR_SUB_CMD_TYPE_COMPUTE);
   assert(sub->dispatch_count == NUM_DISPATCHES);

   enum block blocks[4 * NUM_DISPATCHES + 4];
   unsigned num_links;
   const unsigned count =
      read_stream(&sub->control_stream, blocks, ARRAY_SIZE(blocks), &num_links);
   assert(num_links > 0);

   unsigned b = 0;
   for (unsigned i = 0; i < NUM_DISPATCHES; i++) {
      if (i > 0 && fenced) {
         assert(blocks[b++] == BLOCK_USC_FLUSH);
         assert(blocks[b++] == BLOCK_PDS_FENCE);
      }
      assert(blocks[b++] ==
             (i > 0 && !fenced ? BLOCK_LOAD_AFTER_USC : BLOCK_LOAD));
      assert(blocks[b++] == BLOCK_DISPATCH);
   }
   assert(blocks[b++] == BLOCK_USC_FLUSH);
   assert(blocks[b++] == BLOCK_PDS_FENCE);
   assert(blocks[b++] == BLOCK_TERMINATE);
   assert(b == count);
}

/* Dispatches that depend on each other through one kind of barrier. */
static void test_dispatch_chains(void)
{
   const VkPipelineStageFlags2 cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 transfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkAccessFlags2 read = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 write = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 mem_read = VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 mem_write = VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 xfer_read = VK_ACCESS_2_TRANSFER_READ_BIT;
   const VkAccessFlags2 xfer_write = VK_ACCESS_2_TRANSFER_WRITE_BIT;

   const struct {
      const char *name;
      struct dependency dep;
      bool one_kick;
   } cases[] = {
      { "compute write -> compute read", { cs, write, cs, read }, true },
      { "compute write -> compute read/write",
        { cs, write, cs, read | write }, true },
      { "compute read/write -> compute read/write",
        { cs, read | write, cs, read | write }, true },
      { "compute storage write -> compute storage read",
        { cs, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, cs,
          VK_ACCESS_2_SHADER_STORAGE_READ_BIT }, true },
      { "compute memory write -> compute memory read/write",
        { cs, mem_write, cs, mem_read | mem_write }, true },
      /* A copy can consume these, and may read stale data in the same job. */
      { "compute write -> transfer read",
        { cs, write, transfer, xfer_read }, false },
      { "compute/transfer -> compute/transfer",
        { cs | transfer, write | xfer_write, cs | transfer,
          read | write | xfer_read | xfer_write }, false },
      { "all commands -> all commands",
        { all, mem_write, all, mem_read | mem_write }, false },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
      for (unsigned kind = 0; kind < NUM_BARRIER_KINDS; kind++) {
         if (kind >= GLOBAL_BARRIER_V1 && !has_v1_form(&cases[c].dep))
            continue;

         const struct pvr_volcanic_cmd_buffer *rec = begin();
         for (unsigned i = 0; i < NUM_DISPATCHES; i++) {
            if (i > 0)
               barrier(kind, &cases[c].dep);
            dispatch(i);
         }
         const unsigned kicks = end_and_submit();
         printf("%s (%s): %u dispatches, %u kicks\n", cases[c].name,
                barrier_kind_names[kind], NUM_DISPATCHES, kicks);
         assert(kicks == (cases[c].one_kick ? 1 : NUM_DISPATCHES));
         if (cases[c].one_kick)
            check_stream(rec, true);
      }
   }

   /* Without a barrier there is one kick too, but nothing to fence. */
   const struct pvr_volcanic_cmd_buffer *rec = begin();
   for (unsigned i = 0; i < NUM_DISPATCHES; i++)
      dispatch(i);
   assert(end_and_submit() == 1);
   check_stream(rec, false);
}

static void expect_sub_cmds(const struct pvr_volcanic_cmd_buffer *rec,
                            const enum pvr_sub_cmd_type types[static 3])
{
   unsigned i = 0;
   list_for_each_entry (struct pvr_volcanic_sub_cmd, sub, &rec->sub_cmds, link) {
      assert(i < 3 && sub->type == types[i]);
      if (sub->type == PVR_SUB_CMD_TYPE_COMPUTE)
         assert(sub->dispatch_count == 1);
      i++;
   }
   assert(i == 3);
}

/* Work outside the compute shader stage must not share a job with the
 * dispatch it depends on, whether or not the barrier itself ends the job.
 */
static void test_other_consumers(void)
{
   const struct pvr_volcanic_cmd_buffer *rec;
   struct dependency dep = {
      .src_stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .src_access = VK_ACCESS_2_SHADER_WRITE_BIT,
   };

   for (unsigned kind = 0; kind < NUM_BARRIER_KINDS; kind++) {
      dep.dst_stages = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
      dep.dst_access = VK_ACCESS_2_TRANSFER_READ_BIT;
      rec = begin();
      dispatch(0);
      barrier(kind, &dep);
      const struct pvr_volcanic_sub_cmd *producer =
         list_first_entry(&rec->sub_cmds, struct pvr_volcanic_sub_cmd, link);
      assert(!rec->current_sub_cmd);
      vk.CmdCopyBuffer(cmd, buffer, buffer, 1,
                       &(VkBufferCopy){ .dstOffset = 4096, .size = 4096 });
      assert(rec->current_sub_cmd && rec->current_sub_cmd != producer);
      assert(producer->dispatch_count == 1 && producer->cdm_terminated);
      end_and_submit();

      dep.dst_stages = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
      dep.dst_access = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
      rec = begin();
      dispatch(0);
      barrier(kind, &dep);
      vk.CmdDispatchIndirect(cmd, buffer, 0);
      assert(end_and_submit() == 2);
      assert(list_length(&rec->sub_cmds) == 2);

      dep.dst_stages = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      dep.dst_access = VK_ACCESS_2_SHADER_READ_BIT;
      rec = begin();
      dispatch(0);
      barrier(kind, &dep);
      vk.CmdBeginRendering(cmd, &(VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = { .extent = { 32, 32 } },
         .layerCount = 1,
      });
      vk.CmdEndRendering(cmd);
      dispatch(1);
      assert(end_and_submit() == 2);
      expect_sub_cmds(rec, (enum pvr_sub_cmd_type[]){
         PVR_SUB_CMD_TYPE_COMPUTE,
         PVR_SUB_CMD_TYPE_GRAPHICS,
         PVR_SUB_CMD_TYPE_COMPUTE,
      });

      /* Within a command buffer the host learns about progress from events. */
      dep.dst_stages = VK_PIPELINE_STAGE_2_HOST_BIT;
      dep.dst_access = VK_ACCESS_2_HOST_READ_BIT;
      VkEvent event;
      assert(vk.CreateEvent(device, &(VkEventCreateInfo){
         .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
      }, NULL, &event) == VK_SUCCESS);
      rec = begin();
      dispatch(0);
      barrier(kind, &dep);
      vk.CmdSetEvent(cmd, event, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      dispatch(1);
      assert(end_and_submit() == 2);
      expect_sub_cmds(rec, (enum pvr_sub_cmd_type[]){
         PVR_SUB_CMD_TYPE_COMPUTE,
         PVR_SUB_CMD_TYPE_EVENT,
         PVR_SUB_CMD_TYPE_COMPUTE,
      });
      vk.DestroyEvent(device, event, NULL);
   }
}

int main(void)
{
   /* Only the defaults are of interest. */
   unsetenv("PVR_VOLCANIC_BARRIER_SPLIT_SUBCMD");
   unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE");
   unsetenv("PVR_VOLCANIC_KEEP_PDS_FENCE");
   unsetenv("PVR_VOLCANIC_CPU_TRANSFER");

   void *lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(lib);
   PFN_vkGetInstanceProcAddr get_proc =
      (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
   assert(get_proc);
#define INSTANCE_PROC(name)                                                   \
   PFN_##name name = (PFN_##name)get_proc(instance, #name);                   \
   assert(name)

   VkInstance instance = VK_NULL_HANDLE;
   INSTANCE_PROC(vkCreateInstance);
   assert(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3,
      },
   }, NULL, &instance) == VK_SUCCESS);

   INSTANCE_PROC(vkCreateDevice);
   INSTANCE_PROC(vkDestroyInstance);
   INSTANCE_PROC(vkEnumeratePhysicalDevices);
   INSTANCE_PROC(vkGetDeviceProcAddr);

   uint32_t count = 1;
   VkPhysicalDevice pdev;
   assert(vkEnumeratePhysicalDevices(instance, &count, &pdev) == VK_SUCCESS);

   assert(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan13Features){
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
         .synchronization2 = VK_TRUE,
         .dynamicRendering = VK_TRUE,
      },
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1,
         .pQueuePriorities = &(float){ 1.0f },
      },
   }, NULL, &device) == VK_SUCCESS);

#define LOAD_PROC(name)                                                       \
   vk.name = (PFN_vk##name)vkGetDeviceProcAddr(device, "vk" #name);           \
   assert(vk.name);
   DEVICE_PROCS(LOAD_PROC)

   vk.GetDeviceQueue(device, 0, 0, &queue);

   VkCommandPool cmd_pool;
   assert(vk.CreateCommandPool(device, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   }, NULL, &cmd_pool) == VK_SUCCESS);
   assert(vk.AllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cmd_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   }, &cmd) == VK_SUCCESS);

   assert(vk.CreateBuffer(device, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 8192,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   }, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements reqs;
   vk.GetBufferMemoryRequirements(device, buffer, &reqs);
   VkDeviceMemory memory;
   assert(vk.AllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = ffs(reqs.memoryTypeBits) - 1,
   }, NULL, &memory) == VK_SUCCESS);
   assert(vk.BindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS);

   VkDescriptorSetLayout set_layout;
   assert(vk.CreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &(VkDescriptorSetLayoutBinding){
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   }, NULL, &set_layout) == VK_SUCCESS);
   VkDescriptorPool set_pool;
   assert(vk.CreateDescriptorPool(device, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &(VkDescriptorPoolSize){
         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
      },
   }, NULL, &set_pool) == VK_SUCCESS);
   assert(vk.AllocateDescriptorSets(device, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   }, &set) == VK_SUCCESS);
   INSTANCE_PROC(vkUpdateDescriptorSets);
   vkUpdateDescriptorSets(device, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &(VkDescriptorBufferInfo){ buffer, 0, VK_WHOLE_SIZE },
   }, 0, NULL);

   assert(vk.CreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .size = sizeof(uint32_t),
      },
   }, NULL, &layout) == VK_SUCCESS);
   VkShaderModule module;
   assert(vk.CreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(pvr_volcanic_cdm_coalesce_spv),
      .pCode = (const uint32_t *)pvr_volcanic_cdm_coalesce_spv,
   }, NULL, &module) == VK_SUCCESS);
   assert(vk.CreateComputePipelines(device, VK_NULL_HANDLE, 1,
                                    &(VkComputePipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = module,
         .pName = "main",
      },
      .layout = layout,
   }, NULL, &pipeline) == VK_SUCCESS);
   vk.DestroyShaderModule(device, module, NULL);

   struct pvr_device *dev = pvr_device_from_handle(device);
   assert(PVR_GET_FEATURE_VALUE(&dev->pdevice->dev_info,
                                cdm_control_stream_format, 0) == 5);
   real_ops = dev->ws->ops;
   struct pvr_winsys_ops counting_ops = *real_ops;
   counting_ops.compute_submit = count_compute_submit;
   dev->ws->ops = &counting_ops;

   test_dispatch_chains();
   test_other_consumers();

   dev->ws->ops = real_ops;
   vk.DestroyPipeline(device, pipeline, NULL);
   vk.DestroyPipelineLayout(device, layout, NULL);
   vk.DestroyDescriptorPool(device, set_pool, NULL);
   vk.DestroyDescriptorSetLayout(device, set_layout, NULL);
   vk.DestroyBuffer(device, buffer, NULL);
   vk.FreeMemory(device, memory, NULL);
   vk.DestroyCommandPool(device, cmd_pool, NULL);
   vk.DestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   dlclose(lib);
   printf("PASS: pvr_volcanic_cdm_coalesce\n");
   return 0;
}
