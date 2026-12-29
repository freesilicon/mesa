/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pvr_volcanic_cdm_coalesce_test.c
 *
 * \brief Checks what ends a CSF5 compute job after a barrier.
 *
 * Dispatches that only use buffers share a job whatever the barrier between
 * them covers. The job ends once something else follows, such as a copy.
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
#include "pvr_volcanic_cdm_coalesce_group_barrier_spv.h"
#include "pvr_volcanic_cdm_coalesce_sampled_image_spv.h"
#include "pvr_volcanic_cdm_coalesce_spv.h"
#include "pvr_volcanic_cdm_coalesce_storage_image_spv.h"
#include "pvr_volcanic_cdm_coalesce_texel_buffer_spv.h"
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
   X(BindImageMemory)                                                         \
   X(CmdBeginRendering)                                                       \
   X(CmdBindDescriptorSets)                                                   \
   X(CmdBindPipeline)                                                         \
   X(CmdBlitImage)                                                            \
   X(CmdClearColorImage)                                                      \
   X(CmdCopyBuffer)                                                           \
   X(CmdCopyBufferToImage)                                                    \
   X(CmdCopyImage)                                                            \
   X(CmdCopyImageToBuffer)                                                    \
   X(CmdDispatch)                                                             \
   X(CmdDispatchIndirect)                                                     \
   X(CmdEndRendering)                                                         \
   X(CmdFillBuffer)                                                           \
   X(CmdPipelineBarrier)                                                      \
   X(CmdPipelineBarrier2)                                                     \
   X(CmdPushConstants)                                                        \
   X(CmdResetEvent)                                                           \
   X(CmdSetEvent)                                                             \
   X(CmdUpdateBuffer)                                                         \
   X(CmdWaitEvents)                                                           \
   X(CmdWriteTimestamp)                                                       \
   X(CreateBuffer)                                                            \
   X(CreateBufferView)                                                        \
   X(CreateCommandPool)                                                       \
   X(CreateComputePipelines)                                                  \
   X(CreateDescriptorPool)                                                    \
   X(CreateDescriptorSetLayout)                                               \
   X(CreateEvent)                                                             \
   X(CreateImage)                                                             \
   X(CreateImageView)                                                         \
   X(CreatePipelineLayout)                                                    \
   X(CreateQueryPool)                                                         \
   X(CreateShaderModule)                                                      \
   X(DestroyBuffer)                                                           \
   X(DestroyBufferView)                                                       \
   X(DestroyCommandPool)                                                      \
   X(DestroyDescriptorPool)                                                   \
   X(DestroyDescriptorSetLayout)                                              \
   X(DestroyDevice)                                                           \
   X(DestroyEvent)                                                            \
   X(DestroyImage)                                                            \
   X(DestroyImageView)                                                        \
   X(DestroyPipeline)                                                         \
   X(DestroyPipelineLayout)                                                   \
   X(DestroyQueryPool)                                                        \
   X(DestroyShaderModule)                                                     \
   X(EndCommandBuffer)                                                        \
   X(FreeMemory)                                                              \
   X(GetBufferMemoryRequirements)                                             \
   X(GetDeviceQueue)                                                          \
   X(GetImageMemoryRequirements)                                              \
   X(QueueSubmit)                                                             \
   X(QueueWaitIdle)                                                           \
   X(ResetCommandBuffer)                                                      \
   X(SetEvent)                                                                \
   X(UpdateDescriptorSets)

static struct {
#define DECLARE_PROC(name) PFN_vk##name name;
   DEVICE_PROCS(DECLARE_PROC)
#undef DECLARE_PROC
} vk;

static VkDevice device;
static VkQueue queue;
static VkCommandBuffer cmd;
static VkBuffer buffer;
static VkImage image_2d[2];
static VkImage image_3d;
static VkEvent events[2];
static VkQueryPool query_pool;

/* What the shader reads besides the storage buffer that it updates. */
enum source {
   SOURCE_NONE,
   SOURCE_TEXEL_BUFFER,
   SOURCE_SAMPLED_IMAGE,
   SOURCE_STORAGE_IMAGE,
   /* Nothing, but its workgroups need two tasks and have a barrier. */
   SOURCE_NONE_GROUP_BARRIER,
   NUM_SOURCES,
};

static struct {
   VkDescriptorSetLayout set_layout;
   VkPipelineLayout layout;
   VkDescriptorSet set;
   VkPipeline pipeline;
} programs[NUM_SOURCES];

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
   return pvr_volcanic_cmd_buffer_from_handle(cmd);
}

static void dispatch_source(enum source source)
{
   const uint32_t add = 1;
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                      programs[source].pipeline);
   vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                            programs[source].layout, 0, 1,
                            &programs[source].set, 0, NULL);
   vk.CmdPushConstants(cmd, programs[source].layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(add), &add);
   vk.CmdDispatch(cmd, 4, 1, 1);
}

static void dispatch(void)
{
   dispatch_source(SOURCE_NONE);
}

static void copy_buffer(void)
{
   vk.CmdCopyBuffer(cmd, buffer, buffer, 1,
                    &(VkBufferCopy){ .dstOffset = 4096, .size = 4096 });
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

static const struct pvr_volcanic_sub_cmd *
first_sub_cmd(const struct pvr_volcanic_cmd_buffer *rec)
{
   return list_first_entry(&rec->sub_cmds, struct pvr_volcanic_sub_cmd, link);
}

/* Checks a job of buffer dispatches. Barriers come before the dispatches in
 * [1, num_fenced), and after the last one if trailing_barrier is set.
 */
static void check_stream(const struct pvr_volcanic_sub_cmd *sub,
                         unsigned num_dispatches,
                         unsigned num_fenced,
                         bool trailing_barrier)
{
   assert(sub->type == PVR_SUB_CMD_TYPE_COMPUTE);
   assert(sub->dispatch_count == num_dispatches);

   enum block blocks[4 * NUM_DISPATCHES + 6];
   unsigned num_links;
   const unsigned count =
      read_stream(&sub->control_stream, blocks, ARRAY_SIZE(blocks), &num_links);
   assert(num_links > 0 || num_dispatches < NUM_DISPATCHES);

   unsigned b = 0;
   const bool mixed = sub->has_compute_dispatch && sub->has_transfer_dispatch;
   for (unsigned i = 0; i < num_dispatches; i++) {
      const bool fenced = i > 0 && i < num_fenced;
      if (fenced) {
         assert(blocks[b++] == BLOCK_USC_FLUSH);
         assert(blocks[b++] == BLOCK_PDS_FENCE);
      }
      /* Unbarriered pure transfer and pure compute streams elide SD_TYPE_USC;
       * mixed transfer+compute streams keep SD_TYPE_USC once the app dispatch
       * has entered (i >= 6 in test_independent_copies()).
       */
      const bool expect_usc_wait = mixed && !fenced && i >= 6;
      assert(blocks[b++] == (expect_usc_wait ? BLOCK_LOAD_AFTER_USC
                                             : BLOCK_LOAD));
      assert(blocks[b++] == BLOCK_DISPATCH);
   }
   if (trailing_barrier) {
      assert(blocks[b++] == BLOCK_USC_FLUSH);
      assert(blocks[b++] == BLOCK_PDS_FENCE);
   }
   assert(blocks[b++] == BLOCK_USC_FLUSH);
   assert(blocks[b++] == BLOCK_PDS_FENCE);
   assert(blocks[b++] == BLOCK_TERMINATE);
   assert(b == count);
}

static const struct dependency all_commands = {
   .src_stages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   .src_access = VK_ACCESS_2_MEMORY_WRITE_BIT,
   .dst_stages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   .dst_access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
};

/* Dispatches that depend on each other through one kind of barrier. */
static void test_dispatch_chains(void)
{
   const VkPipelineStageFlags2 cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 transfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
   const VkAccessFlags2 read = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 write = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 mem_read = VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 mem_write = VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 xfer_read = VK_ACCESS_2_TRANSFER_READ_BIT;
   const VkAccessFlags2 xfer_write = VK_ACCESS_2_TRANSFER_WRITE_BIT;

   const struct {
      const char *name;
      struct dependency dep;
   } cases[] = {
      { "compute write -> compute read", { cs, write, cs, read } },
      { "compute write -> compute read/write",
        { cs, write, cs, read | write } },
      { "compute read/write -> compute read/write",
        { cs, read | write, cs, read | write } },
      { "compute storage write -> compute storage read",
        { cs, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, cs,
          VK_ACCESS_2_SHADER_STORAGE_READ_BIT } },
      { "compute memory write -> compute memory read/write",
        { cs, mem_write, cs, mem_read | mem_write } },
      /* A copy could consume these, but none follows. */
      { "compute write -> transfer read",
        { cs, write, transfer, xfer_read } },
      { "compute/transfer -> compute/transfer",
        { cs | transfer, write | xfer_write, cs | transfer,
          read | write | xfer_read | xfer_write } },
      { "all commands -> all commands", all_commands },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
      for (unsigned kind = 0; kind < NUM_BARRIER_KINDS; kind++) {
         if (kind >= GLOBAL_BARRIER_V1 && !has_v1_form(&cases[c].dep))
            continue;

         const struct pvr_volcanic_cmd_buffer *rec = begin();
         for (unsigned i = 0; i < NUM_DISPATCHES; i++) {
            if (i > 0)
               barrier(kind, &cases[c].dep);
            dispatch();
         }
         const unsigned kicks = end_and_submit();
         printf("%s (%s): %u dispatches, %u kicks\n", cases[c].name,
                barrier_kind_names[kind], NUM_DISPATCHES, kicks);
         assert(kicks == 1 && list_is_singular(&rec->sub_cmds));
         check_stream(first_sub_cmd(rec), NUM_DISPATCHES, NUM_DISPATCHES, false);
      }
   }

   /* Without a barrier there is one kick too, but nothing to fence. */
   const struct pvr_volcanic_cmd_buffer *rec = begin();
   for (unsigned i = 0; i < NUM_DISPATCHES; i++)
      dispatch();
   assert(end_and_submit() == 1 && list_is_singular(&rec->sub_cmds));
   check_stream(first_sub_cmd(rec), NUM_DISPATCHES, 1, false);
}

static const VkImageSubresourceLayers color_layer = {
   .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
   .layerCount = 1,
};

static void fill_buffer(void)
{
   vk.CmdFillBuffer(cmd, buffer, 0, 4096, 1);
}

static void update_buffer(void)
{
   vk.CmdUpdateBuffer(cmd, buffer, 0, 16, (const uint32_t[4]){ 0 });
}

static void copy_image(void)
{
   vk.CmdCopyImage(cmd, image_2d[0], VK_IMAGE_LAYOUT_GENERAL, image_2d[1],
                   VK_IMAGE_LAYOUT_GENERAL, 1, &(VkImageCopy){
      .srcSubresource = color_layer,
      .dstSubresource = color_layer,
      .extent = { 32, 32, 1 },
   });
}

static void blit_image(void)
{
   vk.CmdBlitImage(cmd, image_2d[0], VK_IMAGE_LAYOUT_GENERAL, image_2d[1],
                   VK_IMAGE_LAYOUT_GENERAL, 1, &(VkImageBlit){
      .srcSubresource = color_layer,
      .srcOffsets = { { 0, 0, 0 }, { 32, 32, 1 } },
      .dstSubresource = color_layer,
      .dstOffsets = { { 0, 0, 0 }, { 16, 16, 1 } },
   }, VK_FILTER_NEAREST);
}

static void clear_image(void)
{
   vk.CmdClearColorImage(cmd, image_2d[1], VK_IMAGE_LAYOUT_GENERAL,
                         &(VkClearColorValue){ 0 }, 1,
                         &(VkImageSubresourceRange){
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .levelCount = 1,
      .layerCount = 1,
   });
}

static void copy_buffer_to_image(void)
{
   vk.CmdCopyBufferToImage(cmd, buffer, image_2d[1], VK_IMAGE_LAYOUT_GENERAL, 1,
                           &(VkBufferImageCopy){
      .imageSubresource = color_layer,
      .imageExtent = { 32, 32, 1 },
   });
}

static void copy_buffer_to_3d_image(void)
{
   vk.CmdCopyBufferToImage(cmd, buffer, image_3d, VK_IMAGE_LAYOUT_GENERAL, 1,
                           &(VkBufferImageCopy){
      .imageSubresource = color_layer,
      .imageExtent = { 8, 8, 8 },
   });
}

static void copy_image_to_buffer(void)
{
   vk.CmdCopyImageToBuffer(cmd, image_2d[0], VK_IMAGE_LAYOUT_GENERAL, buffer, 1,
                           &(VkBufferImageCopy){
      .imageSubresource = color_layer,
      .imageExtent = { 32, 32, 1 },
   });
}

static void dispatch_indirect(void)
{
   vk.CmdDispatchIndirect(cmd, buffer, 0);
}

static void render_pass(void)
{
   vk.CmdBeginRendering(cmd, &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { .extent = { 32, 32 } },
      .layerCount = 1,
   });
   vk.CmdEndRendering(cmd);
}

/* Within a command buffer the host learns about progress from events. */
static void set_event(void)
{
   vk.CmdSetEvent(cmd, events[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

static void reset_event(void)
{
   vk.CmdResetEvent(cmd, events[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

static void wait_event(void)
{
   vk.CmdWaitEvents(cmd, 1, &events[1], VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, NULL, 0, NULL, 0,
                    NULL);
}

static void write_timestamp(void)
{
   vk.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, 0);
}

/* Everything but a dispatch must not share a job with the dispatches it may
 * depend on, however many of them follow the barrier.
 */
static void test_other_consumers(void)
{
   static const struct {
      const char *name;
      void (*record)(void);
   } consumers[] = {
      { "vkCmdCopyBuffer", copy_buffer },
      { "vkCmdFillBuffer", fill_buffer },
      { "vkCmdUpdateBuffer", update_buffer },
      { "vkCmdCopyImage", copy_image },
      { "vkCmdBlitImage", blit_image },
      { "vkCmdClearColorImage", clear_image },
      { "vkCmdCopyBufferToImage, 2D", copy_buffer_to_image },
      { "vkCmdCopyBufferToImage, 3D", copy_buffer_to_3d_image },
      { "vkCmdCopyImageToBuffer", copy_image_to_buffer },
      { "vkCmdDispatchIndirect", dispatch_indirect },
      { "render pass", render_pass },
      { "vkCmdSetEvent", set_event },
      { "vkCmdResetEvent", reset_event },
      { "vkCmdWaitEvents", wait_event },
      { "vkCmdWriteTimestamp", write_timestamp },
   };
   const struct dependency deps[] = {
      all_commands,
      { VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(consumers); c++) {
      for (unsigned d = 0; d < ARRAY_SIZE(deps); d++) {
         for (unsigned kind = 0; kind < NUM_BARRIER_KINDS; kind++) {
            for (unsigned unrelated = 0; unrelated < 3; unrelated++) {
               const struct pvr_volcanic_cmd_buffer *rec = begin();
               for (unsigned i = 0; i < 3; i++) {
                  dispatch();
                  barrier(kind, &deps[d]);
               }
               for (unsigned i = 0; i < unrelated; i++)
                  dispatch();
               const struct pvr_volcanic_sub_cmd *producer = first_sub_cmd(rec);
               assert(rec->current_sub_cmd == producer);
               assert(producer->copy_release_pending && !producer->cdm_terminated);

               consumers[c].record();
               assert(rec->current_sub_cmd != producer);
               assert(list_length(&rec->sub_cmds) >= 2);

               /* This can't get back into the first job. */
               dispatch();
               assert(end_and_submit() >= 2);
               check_stream(producer, 3 + unrelated, 4, unrelated == 0);
            }
         }
      }
      printf("%s: ends the job\n", consumers[c].name);
   }

   /* For the host it is enough that the job is complete and flushed. */
   for (unsigned kind = 0; kind < NUM_BARRIER_KINDS; kind++) {
      const struct pvr_volcanic_cmd_buffer *rec = begin();
      dispatch();
      barrier(kind, &all_commands);
      dispatch();
      barrier(kind, &(struct dependency){
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
         VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT });
      assert(end_and_submit() == 1 && list_is_singular(&rec->sub_cmds));
      check_stream(first_sub_cmd(rec), 2, 2, true);
   }

   /* The checks above do depend on the flag: without it, the copy joins the
    * job of the dispatch. Don't submit that.
    */
   const struct pvr_volcanic_cmd_buffer *rec = begin();
   dispatch();
   barrier(GLOBAL_BARRIER, &all_commands);
   assert(rec->current_sub_cmd->copy_release_pending);
   rec->current_sub_cmd->copy_release_pending = false;
   copy_buffer();
   assert(rec->current_sub_cmd == first_sub_cmd(rec));
   assert(vk.EndCommandBuffer(cmd) == VK_SUCCESS);
}

/* Copies, fills, updates and dispatches which don't depend on each other share
 * a job. Pure transfer streams elide SD_TYPE_USC just like pure compute streams;
 * mixed transfer+compute streams keep SD_TYPE_USC once both kinds are present.
 */
static void test_independent_copies(void)
{
   static const struct {
      const char *name;
      void (*record)(void);
   } cases[] = {
      { "vkCmdCopyBuffer", copy_buffer },
      { "vkCmdFillBuffer", fill_buffer },
      { "vkCmdUpdateBuffer", update_buffer },
      { "vkCmdCopyBufferToImage, 2D", copy_buffer_to_image },
      { "vkCmdCopyBufferToImage, 3D", copy_buffer_to_3d_image },
      { "vkCmdCopyImageToBuffer", copy_image_to_buffer },
      { "vkCmdDispatch", dispatch },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
      const struct pvr_volcanic_cmd_buffer *rec = begin();
      for (unsigned i = 0; i < NUM_DISPATCHES; i++)
         cases[c].record();
      const unsigned kicks = end_and_submit();
      printf("%u x %s: %u kicks\n", NUM_DISPATCHES, cases[c].name, kicks);
      assert(kicks == 1 && list_is_singular(&rec->sub_cmds));
      check_stream(first_sub_cmd(rec), NUM_DISPATCHES, 1, false);
   }

   /* Mixed with dispatches of the application. */
   const struct pvr_volcanic_cmd_buffer *rec = begin();
   for (unsigned i = 0; i < NUM_DISPATCHES; i++)
      cases[i % ARRAY_SIZE(cases)].record();
   assert(end_and_submit() == 1 && list_is_singular(&rec->sub_cmds));
   check_stream(first_sub_cmd(rec), NUM_DISPATCHES, 1, false);

   /* A barrier still needs the fence, for each kind of dispatch after it. */
   const struct dependency to_shader = {
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
   };
   for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
      rec = begin();
      dispatch();
      barrier(GLOBAL_BARRIER, &to_shader);
      cases[c].record();
      assert(end_and_submit() == 1 && list_is_singular(&rec->sub_cmds));
      check_stream(first_sub_cmd(rec), 2, 2, false);
   }
}

/* The in-stream fence leaves stale texels in the texture cache, so jobs which
 * may read any through it still end at ALL_COMMANDS barriers.
 */
static void test_texels_and_copies(void)
{
   static const struct {
      /* B: ALL_COMMANDS barrier, c: buffer copy, and dispatches that use
       * b: buffers only, t: a texel buffer, s: a sampled or i: a storage image.
       */
      const char *commands;
      unsigned job_dispatches[4];
   } cases[] = {
      { "bBb", { 2 } },
      { "bBbbBb", { 4 } },
      { "tBt", { 1, 1 } },
      { "sBs", { 1, 1 } },
      { "iBi", { 1, 1 } },
      { "tBb", { 1, 1 } },
      { "sBb", { 1, 1 } },
      { "iBb", { 1, 1 } },
      { "bBt", { 1, 1 } },
      { "bBs", { 1, 1 } },
      { "bBi", { 1, 1 } },
      { "bBbBtBb", { 2, 1, 1 } },
      { "btBb", { 2, 1 } },
      { "bBc", { 1, 1 } },
      { "bBbBc", { 2, 1 } },
      { "bBbc", { 2, 1 } },
      /* A copy that depends on nothing shares the job. */
      { "bcBb", { 2, 1 } },
      { "cBbBb", { 2, 1 } },
      { "bBcBbBbBb", { 1, 2, 2 } },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
      const struct pvr_volcanic_cmd_buffer *rec = begin();
      for (const char *p = cases[c].commands; *p; p++) {
         switch (*p) {
         case 'B':
            barrier(GLOBAL_BARRIER, &all_commands);
            break;
         case 'b':
            dispatch_source(SOURCE_NONE);
            break;
         case 't':
            dispatch_source(SOURCE_TEXEL_BUFFER);
            break;
         case 's':
            dispatch_source(SOURCE_SAMPLED_IMAGE);
            break;
         case 'i':
            dispatch_source(SOURCE_STORAGE_IMAGE);
            break;
         case 'c':
            copy_buffer();
            break;
         default:
            UNREACHABLE("bad command");
         }
      }
      const unsigned kicks = end_and_submit();
      printf("%s: %u kicks\n", cases[c].commands, kicks);

      unsigned job = 0;
      list_for_each_entry (struct pvr_volcanic_sub_cmd, sub, &rec->sub_cmds, link) {
         assert(sub->type == PVR_SUB_CMD_TYPE_COMPUTE && sub->cdm_terminated);
         assert(job < ARRAY_SIZE(cases[c].job_dispatches));
         assert(sub->dispatch_count == cases[c].job_dispatches[job]);
         job++;
      }
      assert(job == kicks);
      assert(job == ARRAY_SIZE(cases[c].job_dispatches) ||
             cases[c].job_dispatches[job] == 0);
   }
}

static VkDeviceMemory allocate_memory(const VkMemoryRequirements *reqs)
{
   VkDeviceMemory memory;
   assert(vk.AllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs->size,
      .memoryTypeIndex = ffs(reqs->memoryTypeBits) - 1,
   }, NULL, &memory) == VK_SUCCESS);
   return memory;
}

static VkImage create_image(VkImageType type, VkExtent3D extent,
                            VkDeviceMemory *memory)
{
   VkImage image;
   assert(vk.CreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = type,
      .format = VK_FORMAT_R32_UINT,
      .extent = extent,
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_STORAGE_BIT,
   }, NULL, &image) == VK_SUCCESS);
   VkMemoryRequirements reqs;
   vk.GetImageMemoryRequirements(device, image, &reqs);
   *memory = allocate_memory(&reqs);
   assert(vk.BindImageMemory(device, image, *memory, 0) == VK_SUCCESS);
   return image;
}

static uint32_t dispatch_common_size(enum source source)
{
   const struct pvr_volcanic_cmd_buffer *rec = begin();
   dispatch_source(source);
   assert(vk.EndCommandBuffer(cmd) == VK_SUCCESS);

   const struct pvr_csb *csb = &first_sub_cmd(rec)->control_stream;
   const uint32_t *words =
      list_first_entry(&csb->pvr_bo_list, struct pvr_bo, link)->bo->map;
   assert(classify_block(&words[0]) == BLOCK_LOAD);
   assert(classify_block(&words[8]) == BLOCK_DISPATCH);
   return pvr_csb_unpack(&words[14], CDMCTRL_KERNEL8).usc_common_size;
}

/* If workgroups have a barrier and several tasks, their number has to be
 * limited, as they can deadlock otherwise.
 */
static void test_group_barrier(void)
{
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline,
                  programs[SOURCE_NONE_GROUP_BARRIER].pipeline);
   assert(pipeline->compute.uses_barriers);

   const uint32_t size = dispatch_common_size(SOURCE_NONE_GROUP_BARRIER);
   printf("barrier in a workgroup of two tasks: %u common store units\n", size);
   assert(size > 1);
   assert(size == pvr_volcanic_compute_barrier_common_size(
                     256, 128, pipeline->compute.usc_temps,
                     pipeline->compute.usc_vtxins));
   assert(dispatch_common_size(SOURCE_NONE) == 1);
}

static void create_program(enum source source, VkDescriptorPool set_pool,
                           const uint32_t *spv, size_t spv_size,
                           VkBufferView buffer_view, VkImageView image_view)
{
   static const VkDescriptorType types[] = {
      [SOURCE_TEXEL_BUFFER] = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      [SOURCE_SAMPLED_IMAGE] = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      [SOURCE_STORAGE_IMAGE] = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   const uint32_t count =
      source == SOURCE_NONE || source == SOURCE_NONE_GROUP_BARRIER ? 1 : 2;

   assert(vk.CreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = count,
      .pBindings = (VkDescriptorSetLayoutBinding[]){
         {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
         {
            .binding = 1,
            .descriptorType = types[source],
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
      },
   }, NULL, &programs[source].set_layout) == VK_SUCCESS);
   assert(vk.AllocateDescriptorSets(device, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &programs[source].set_layout,
   }, &programs[source].set) == VK_SUCCESS);
   vk.UpdateDescriptorSets(device, count, (VkWriteDescriptorSet[]){
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = programs[source].set,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &(VkDescriptorBufferInfo){ buffer, 0, VK_WHOLE_SIZE },
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = programs[source].set,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = types[source],
         .pImageInfo = &(VkDescriptorImageInfo){
            .imageView = image_view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         },
         .pTexelBufferView = &buffer_view,
      },
   }, 0, NULL);

   assert(vk.CreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &programs[source].set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .size = sizeof(uint32_t),
      },
   }, NULL, &programs[source].layout) == VK_SUCCESS);
   VkShaderModule module;
   assert(vk.CreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_size,
      .pCode = spv,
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
      .layout = programs[source].layout,
   }, NULL, &programs[source].pipeline) == VK_SUCCESS);
   vk.DestroyShaderModule(device, module, NULL);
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
               VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   }, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements reqs;
   vk.GetBufferMemoryRequirements(device, buffer, &reqs);
   VkDeviceMemory memory = allocate_memory(&reqs);
   assert(vk.BindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS);
   VkBufferView buffer_view;
   assert(vk.CreateBufferView(device, &(VkBufferViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
      .buffer = buffer,
      .format = VK_FORMAT_R32_UINT,
      .range = VK_WHOLE_SIZE,
   }, NULL, &buffer_view) == VK_SUCCESS);

   VkDeviceMemory image_memory[3];
   for (unsigned i = 0; i < 2; i++) {
      image_2d[i] = create_image(VK_IMAGE_TYPE_2D, (VkExtent3D){ 32, 32, 1 },
                                 &image_memory[i]);
   }
   image_3d = create_image(VK_IMAGE_TYPE_3D, (VkExtent3D){ 8, 8, 8 },
                           &image_memory[2]);
   VkImageView image_view;
   assert(vk.CreateImageView(device, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image_2d[0],
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R32_UINT,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   }, NULL, &image_view) == VK_SUCCESS);

   for (unsigned i = 0; i < ARRAY_SIZE(events); i++) {
      assert(vk.CreateEvent(device, &(VkEventCreateInfo){
         .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
      }, NULL, &events[i]) == VK_SUCCESS);
   }
   assert(vk.SetEvent(device, events[1]) == VK_SUCCESS);
   assert(vk.CreateQueryPool(device, &(VkQueryPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 1,
   }, NULL, &query_pool) == VK_SUCCESS);

   VkDescriptorPool set_pool;
   assert(vk.CreateDescriptorPool(device, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = NUM_SOURCES,
      .poolSizeCount = 4,
      .pPoolSizes = (VkDescriptorPoolSize[]){
         { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NUM_SOURCES },
         { VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1 },
         { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1 },
         { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1 },
      },
   }, NULL, &set_pool) == VK_SUCCESS);

#define CREATE_PROGRAM(source, spv)                                           \
   create_program(source, set_pool, (const uint32_t *)spv, sizeof(spv),        \
                  buffer_view, image_view)
   CREATE_PROGRAM(SOURCE_NONE, pvr_volcanic_cdm_coalesce_spv);
   CREATE_PROGRAM(SOURCE_TEXEL_BUFFER, pvr_volcanic_cdm_coalesce_texel_buffer_spv);
   CREATE_PROGRAM(SOURCE_SAMPLED_IMAGE, pvr_volcanic_cdm_coalesce_sampled_image_spv);
   CREATE_PROGRAM(SOURCE_STORAGE_IMAGE, pvr_volcanic_cdm_coalesce_storage_image_spv);
   CREATE_PROGRAM(SOURCE_NONE_GROUP_BARRIER,
                  pvr_volcanic_cdm_coalesce_group_barrier_spv);
#undef CREATE_PROGRAM

   struct pvr_device *dev = pvr_device_from_handle(device);
   assert(PVR_GET_FEATURE_VALUE(&dev->pdevice->dev_info,
                                cdm_control_stream_format, 0) == 5);
   real_ops = dev->ws->ops;
   struct pvr_winsys_ops counting_ops = *real_ops;
   counting_ops.compute_submit = count_compute_submit;
   dev->ws->ops = &counting_ops;

   test_dispatch_chains();
   test_other_consumers();
   test_independent_copies();
   test_texels_and_copies();
   test_group_barrier();

   dev->ws->ops = real_ops;
   for (unsigned i = 0; i < NUM_SOURCES; i++) {
      vk.DestroyPipeline(device, programs[i].pipeline, NULL);
      vk.DestroyPipelineLayout(device, programs[i].layout, NULL);
      vk.DestroyDescriptorSetLayout(device, programs[i].set_layout, NULL);
   }
   vk.DestroyDescriptorPool(device, set_pool, NULL);
   vk.DestroyQueryPool(device, query_pool, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(events); i++)
      vk.DestroyEvent(device, events[i], NULL);
   vk.DestroyImageView(device, image_view, NULL);
   for (unsigned i = 0; i < 2; i++)
      vk.DestroyImage(device, image_2d[i], NULL);
   vk.DestroyImage(device, image_3d, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(image_memory); i++)
      vk.FreeMemory(device, image_memory[i], NULL);
   vk.DestroyBufferView(device, buffer_view, NULL);
   vk.DestroyBuffer(device, buffer, NULL);
   vk.FreeMemory(device, memory, NULL);
   vk.DestroyCommandPool(device, cmd_pool, NULL);
   vk.DestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   dlclose(lib);
   printf("PASS: pvr_volcanic_cdm_coalesce\n");
   return 0;
}
