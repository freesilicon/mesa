/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pvr_volcanic_compute_overlap_test.c
 *
 * \brief Checks which jobs application dispatches and graphics wait for.
 *
 * They may only overlap if no dependency of any kind orders them. Follows the
 * syncs of all jobs that reach the winsys to find everything that each of them
 * waits for, directly or not. The shim runs nothing, so this says nothing about
 * whether the hardware makes use of it.
 */

#undef NDEBUG
#include <assert.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_volcanic_cdm_coalesce_group_barrier_spv.h"
#include "pvr_volcanic_cdm_coalesce_spv.h"
#include "pvr_device.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"
#include "pvr_winsys.h"
#include "volcanic/pvr_volcanic_private.h"

#define DEVICE_PROCS(X)                                                       \
   X(AllocateCommandBuffers)                                                  \
   X(AllocateDescriptorSets)                                                  \
   X(AllocateMemory)                                                          \
   X(BeginCommandBuffer)                                                      \
   X(BindBufferMemory)                                                        \
   X(BindImageMemory)                                                         \
   X(CmdBeginRenderPass)                                                      \
   X(CmdBeginRendering)                                                       \
   X(CmdBindDescriptorSets)                                                   \
   X(CmdBindPipeline)                                                         \
   X(CmdBlitImage)                                                            \
   X(CmdClearColorImage)                                                      \
   X(CmdClearDepthStencilImage)                                               \
   X(CmdCopyBuffer)                                                           \
   X(CmdCopyBufferToImage)                                                    \
   X(CmdCopyImage)                                                            \
   X(CmdDispatch)                                                             \
   X(CmdDispatchIndirect)                                                     \
   X(CmdEndRenderPass)                                                        \
   X(CmdEndRendering)                                                         \
   X(CmdPipelineBarrier2)                                                     \
   X(CmdPushConstants)                                                        \
   X(CmdResetEvent)                                                           \
   X(CmdResolveImage)                                                         \
   X(CmdSetEvent)                                                             \
   X(CmdWaitEvents)                                                           \
   X(CmdWriteTimestamp)                                                       \
   X(CreateBuffer)                                                            \
   X(CreateCommandPool)                                                       \
   X(CreateComputePipelines)                                                  \
   X(CreateDescriptorPool)                                                    \
   X(CreateDescriptorSetLayout)                                               \
   X(CreateEvent)                                                             \
   X(CreateFramebuffer)                                                       \
   X(CreateImage)                                                             \
   X(CreateImageView)                                                         \
   X(CreatePipelineLayout)                                                    \
   X(CreateQueryPool)                                                         \
   X(CreateRenderPass)                                                        \
   X(CreateSemaphore)                                                         \
   X(CreateShaderModule)                                                      \
   X(DestroyBuffer)                                                           \
   X(DestroyCommandPool)                                                      \
   X(DestroyDescriptorPool)                                                   \
   X(DestroyDescriptorSetLayout)                                              \
   X(DestroyDevice)                                                           \
   X(DestroyEvent)                                                            \
   X(DestroyFramebuffer)                                                      \
   X(DestroyImage)                                                            \
   X(DestroyImageView)                                                        \
   X(DestroyPipeline)                                                         \
   X(DestroyPipelineLayout)                                                   \
   X(DestroyQueryPool)                                                        \
   X(DestroyRenderPass)                                                       \
   X(DestroySemaphore)                                                        \
   X(DestroyShaderModule)                                                     \
   X(EndCommandBuffer)                                                        \
   X(FreeMemory)                                                              \
   X(GetBufferMemoryRequirements)                                             \
   X(GetDeviceQueue)                                                          \
   X(GetImageMemoryRequirements)                                              \
   X(QueueSubmit)                                                             \
   X(QueueWaitIdle)                                                           \
   X(ResetCommandBuffer)                                                      \
   X(UpdateDescriptorSets)

static struct {
#define DECLARE_PROC(name) PFN_vk##name name;
   DEVICE_PROCS(DECLARE_PROC)
#undef DECLARE_PROC
} vk;

static VkDevice device;
static VkQueue queue;
static VkCommandBuffer cmds[3];
static VkCommandBuffer cmd;
static VkBuffer buffer;
static VkImage image;
static VkImageView image_view;
static VkImage xfer_src, xfer_dst, xfer_depth, xfer_msaa;
static VkEvent event;
static VkQueryPool query_pool;
static VkSemaphore semaphore;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout pipeline_layout;
static VkDescriptorSet set;
static VkPipeline pipeline, group_barrier_pipeline;
static VkRenderPass passes[3];
static VkFramebuffer framebuffer;

/* The jobs since reset_jobs(). Renders have two parts, each with its own bit
 * in the masks: geometry has that of the job, fragments the one after it.
 */
static struct job {
   bool compute;
   bool prevent_overlap;
   /* All that has completed before (each part of) the job starts. */
   uint64_t before;
   uint64_t before_frag;
} jobs[32];
static unsigned num_jobs;

/* What has completed once a sync is signaled. */
static struct {
   const struct vk_sync *sync;
   uint64_t done;
} syncs[256];
static unsigned num_syncs;

static const struct pvr_winsys_ops *real_ops;
/* Fails the merge after this many others, if it isn't negative. */
static int fail_merge = -1;
/* Whether draw attribution is on, which must not change any job. */
static bool tracing;

static uint64_t job_mask(unsigned job)
{
   return (jobs[job].compute ? 1ull : 3ull) << (2 * job);
}

static uint64_t sync_mask(const struct vk_sync *sync)
{
   for (unsigned i = 0; i < num_syncs; i++) {
      if (syncs[i].sync == sync)
         return syncs[i].done;
   }
   return 0;
}

static void signal_sync(const struct vk_sync *sync, uint64_t done)
{
   if (!sync)
      return;
   unsigned i = 0;
   while (i < num_syncs && syncs[i].sync != sync)
      i++;
   assert(i < ARRAY_SIZE(syncs));
   syncs[i].sync = sync;
   syncs[i].done = done;
   num_syncs = MAX2(num_syncs, i + 1);
}

static VkResult
spy_compute_submit(const struct pvr_winsys_compute_ctx *ctx,
                   const struct pvr_winsys_compute_submit_info *info,
                   const struct pvr_device_info *dev_info,
                   struct vk_sync *signal)
{
   assert(num_jobs < ARRAY_SIZE(jobs));
   const unsigned job = num_jobs++;
   jobs[job] = (struct job){
      .compute = true,
      .prevent_overlap = info->flags.prevent_all_overlap,
      .before = sync_mask(info->wait),
   };
   signal_sync(signal, jobs[job].before | job_mask(job));
   return real_ops->compute_submit(ctx, info, dev_info, signal);
}

static VkResult
spy_render_submit(const struct pvr_winsys_render_ctx *ctx,
                  const struct pvr_winsys_render_submit_info *info,
                  const struct pvr_device_info *dev_info,
                  struct vk_sync *signal_geom,
                  struct vk_sync *signal_frag)
{
   assert(num_jobs < ARRAY_SIZE(jobs));
   const unsigned job = num_jobs++;
   const uint64_t before = sync_mask(info->geometry.wait);
   const uint64_t geom_done = before | (1ull << (2 * job));
   jobs[job] = (struct job){
      .before = before,
      .before_frag = geom_done | sync_mask(info->fragment.wait),
   };
   signal_sync(signal_geom, geom_done);
   signal_sync(signal_frag, jobs[job].before_frag | job_mask(job));
   return real_ops->render_submit(ctx, info, dev_info, signal_geom, signal_frag);
}

static VkResult spy_null_job_submit(struct pvr_winsys *ws,
                                    struct vk_sync_wait *waits,
                                    uint32_t wait_count,
                                    struct vk_sync_signal *signal)
{
   if (fail_merge >= 0 && fail_merge-- == 0)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   uint64_t done = 0;
   for (uint32_t i = 0; i < wait_count; i++)
      done |= sync_mask(waits[i].sync);
   signal_sync(signal->sync, done);
   return real_ops->null_job_submit(ws, waits, wait_count, signal);
}

static void reset_jobs(void)
{
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);
   num_jobs = num_syncs = 0;
}

/* Whether all of a job waits for all of an earlier one. */
static bool waits_for(unsigned job, unsigned earlier)
{
   assert(earlier < job && job < num_jobs);
   const uint64_t mask = job_mask(earlier);
   return (jobs[job].before & mask) == mask &&
          (jobs[job].compute || (jobs[job].before_frag & mask) == mask);
}

/* Whether renders are in order. Without a dependency, geometry only waits for
 * earlier geometry.
 */
static bool render_follows(unsigned job, unsigned earlier)
{
   assert(earlier < job && job < num_jobs);
   const uint64_t mask = job_mask(earlier);
   const uint64_t geom = 1ull << (2 * earlier);
   return !jobs[job].compute && !jobs[earlier].compute &&
          (jobs[job].before & geom) && (jobs[job].before_frag & mask) == mask;
}

/* Whether a job waits for the geometry of an earlier render, but no part of it
 * that has to wait for its fragments.
 */
static bool skips_frag(unsigned job, unsigned earlier)
{
   assert(earlier < job && job < num_jobs && !jobs[earlier].compute);
   return ((jobs[job].before & job_mask(earlier)) >> (2 * earlier)) == 1;
}

/* Whether no part of a job waits for any of an earlier one. */
static bool may_overlap(unsigned job, unsigned earlier)
{
   assert(earlier < job && job < num_jobs);
   return !((jobs[job].before | jobs[job].before_frag) & job_mask(earlier));
}

static void begin(unsigned i)
{
   cmd = cmds[i];
   assert(vk.ResetCommandBuffer(cmd, 0) == VK_SUCCESS);
   assert(vk.BeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
}

static void end(void)
{
   assert(vk.EndCommandBuffer(cmd) == VK_SUCCESS);
}

static void submit(unsigned first, unsigned count)
{
   assert(vk.QueueSubmit(queue, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = count,
      .pCommandBuffers = &cmds[first],
   }, VK_NULL_HANDLE) == VK_SUCCESS);

   /* Fences, semaphores and memory lifetimes rely on this one. */
   uint64_t all = 0;
   for (unsigned i = 0; i < num_jobs; i++)
      all |= job_mask(i);
   const struct pvr_queue *q = pvr_queue_from_handle(queue);
   assert((sync_mask(q->volcanic_wait_sync) & all) == all);
}

static void dispatch_pipeline(VkPipeline compute_pipeline)
{
   const uint32_t add = 1;
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
   vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                            0, 1, &set, 0, NULL);
   vk.CmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof(add), &add);
   vk.CmdDispatch(cmd, 4, 1, 1);
}

static void dispatch(void)
{
   dispatch_pipeline(pipeline);
}

static void render(void)
{
   vk.CmdBeginRendering(cmd, &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { .extent = { 32, 32 } },
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = image_view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   });
   vk.CmdEndRendering(cmd);
}

static void render_pass(VkRenderPass pass)
{
   vk.CmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = pass,
      .framebuffer = framebuffer,
      .renderArea = { .extent = { 32, 32 } },
      .clearValueCount = 1,
      .pClearValues = &(VkClearValue){ .color.uint32 = { 0 } },
   }, VK_SUBPASS_CONTENTS_INLINE);
   vk.CmdEndRenderPass(cmd);
}

static void record(char job)
{
   if (job == 'C')
      dispatch();
   else
      render();
}

/* Shorter names for the tables. */
#define ALL VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
#define ALL_GFX VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
#define BLIT VK_PIPELINE_STAGE_2_BLIT_BIT
#define CLEAR VK_PIPELINE_STAGE_2_CLEAR_BIT
#define COMPUTE VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
#define COPY VK_PIPELINE_STAGE_2_COPY_BIT
#define FRAG VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
#define HOST VK_PIPELINE_STAGE_2_HOST_BIT
#define INDIRECT VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
#define OUTPUT VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
#define RESOLVE VK_PIPELINE_STAGE_2_RESOLVE_BIT
#define TRANSFER VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
#define VERTEX VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
#define VERTEX_INPUT VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT

enum barrier_kind {
   GLOBAL_BARRIER,
   BUFFER_BARRIER,
   IMAGE_BARRIER,
   LAYOUT_TRANSITION,
   NUM_BARRIER_KINDS,
};

static void barrier(enum barrier_kind kind, VkPipelineStageFlags2 src,
                    VkPipelineStageFlags2 dst)
{
   const VkAccessFlags2 src_access = VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 dst_access = VK_ACCESS_2_MEMORY_READ_BIT |
                                     VK_ACCESS_2_MEMORY_WRITE_BIT;
   vk.CmdPipelineBarrier2(cmd, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = kind == GLOBAL_BARRIER,
      .pMemoryBarriers = &(VkMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = src,
         .srcAccessMask = src_access,
         .dstStageMask = dst,
         .dstAccessMask = dst_access,
      },
      .bufferMemoryBarrierCount = kind == BUFFER_BARRIER,
      .pBufferMemoryBarriers = &(VkBufferMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = src,
         .srcAccessMask = src_access,
         .dstStageMask = dst,
         .dstAccessMask = dst_access,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = buffer,
         .size = VK_WHOLE_SIZE,
      },
      .imageMemoryBarrierCount =
         kind == IMAGE_BARRIER || kind == LAYOUT_TRANSITION,
      .pImageMemoryBarriers = &(VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = src,
         .srcAccessMask = src_access,
         .dstStageMask = dst,
         .dstAccessMask = dst_access,
         .oldLayout = kind == LAYOUT_TRANSITION
                         ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                         : VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = image,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      },
   });
}

/* Everything waits for what came before, then both kinds of jobs are in flight
 * without a dependency between them. The next job has index 2.
 */
static void record_prologue(void)
{
   barrier(GLOBAL_BARRIER, ALL, ALL);
   render();
   dispatch();
}

/* Where command buffers and submissions end around a dependency. */
enum split {
   SPLIT_NONE,
   SPLIT_BEFORE,
   SPLIT_AFTER,
   SPLIT_SUBMIT_BEFORE,
   SPLIT_SUBMIT_AFTER,
   NUM_SPLITS,
};

/* Submits the prologue, a job, a dependency (or none), and another job, which
 * get indices 2 and 3 unless the dependency adds jobs.
 */
static void run(enum split split, char first, void (*dependency)(const void *),
                const void *data, char second)
{
   const bool before = split == SPLIT_BEFORE || split == SPLIT_SUBMIT_BEFORE;
   const bool after = split == SPLIT_AFTER || split == SPLIT_SUBMIT_AFTER;

   reset_jobs();
   begin(0);
   record_prologue();
   /* Keep the dispatch out of the job of the prologue. */
   end();
   submit(0, 1);
   begin(1);
   record(first);
   if (before) {
      end();
      begin(2);
   }
   if (dependency)
      dependency(data);
   if (after) {
      end();
      begin(2);
   }
   record(second);
   end();

   if (split == SPLIT_SUBMIT_BEFORE || split == SPLIT_SUBMIT_AFTER) {
      submit(1, 1);
      submit(2, 1);
   } else {
      submit(1, split == SPLIT_NONE ? 1 : 2);
   }
}

/* Without a dependency, dispatches and graphics don't wait for each other. */
static void test_independent(void)
{
   for (unsigned split = 0; split < NUM_SPLITS; split++) {
      run(split, 'C', NULL, NULL, 'F');
      assert(num_jobs == 4 && jobs[2].compute && !jobs[3].compute);
      assert(may_overlap(1, 0) && may_overlap(2, 0) && waits_for(2, 1));
      assert(may_overlap(3, 2) && may_overlap(3, 1) && render_follows(3, 0));

      run(split, 'F', NULL, NULL, 'C');
      assert(num_jobs == 4 && !jobs[2].compute && jobs[3].compute);
      assert(may_overlap(2, 1) && render_follows(2, 0));
      assert(may_overlap(3, 2) && waits_for(3, 1));

      /* Jobs of the same kind stay in order. */
      run(split, 'F', NULL, NULL, 'F');
      assert(num_jobs == 4 && render_follows(3, 2));
      if (split != SPLIT_NONE) {
         run(split, 'C', NULL, NULL, 'C');
         assert(num_jobs == 4 && waits_for(3, 2));
      }
   }

   /* A long dispatch doesn't hold up any number of renders, nor the other way
    * around, until there is a dependency.
    */
   reset_jobs();
   begin(0);
   record_prologue();
   for (unsigned i = 0; i < 4; i++)
      render();
   dispatch();
   render();
   barrier(GLOBAL_BARRIER, COMPUTE, FRAG);
   render();
   end();
   submit(0, 1);
   assert(num_jobs == 9);
   for (unsigned i = 2; i < 6; i++)
      assert(may_overlap(i, 1) && may_overlap(6, i));
   assert(waits_for(6, 1) && may_overlap(7, 6) && may_overlap(7, 1));
   for (unsigned i = 0; i < 8; i++)
      assert(waits_for(8, i));
}

struct barrier_case {
   VkPipelineStageFlags2 src, dst;
   /* Whether graphics waits for dispatches, and the other way around. */
   bool gfx_waits, compute_waits;
};

static enum barrier_kind current_kind;

static void record_barrier(const void *data)
{
   const struct barrier_case *c = data;
   barrier(current_kind, c->src, c->dst);
}

static void test_barriers(void)
{
   static const struct barrier_case cases[] = {
      { COMPUTE, FRAG, true, false },
      { COMPUTE, VERTEX, true, false },
      { COMPUTE, VERTEX_INPUT, true, false },
      { COMPUTE, INDIRECT, true, false },
      { COMPUTE, OUTPUT, true, false },
      { COMPUTE, ALL_GFX, true, false },
      { COMPUTE, ALL, true, false },
      { COMPUTE, COMPUTE | FRAG, true, false },
      { COMPUTE, HOST, true, false },
      { COMPUTE, TRANSFER, true, false },
      { FRAG, COMPUTE, false, true },
      { VERTEX, COMPUTE, false, true },
      { OUTPUT, COMPUTE, false, true },
      { OUTPUT, FRAG | COMPUTE, false, true },
      { OUTPUT, ALL, false, true },
      { OUTPUT, INDIRECT, false, false },
      { ALL_GFX, COMPUTE, false, true },
      { FRAG | COMPUTE, FRAG | COMPUTE, true, true },
      { ALL, ALL, true, true },
      { ALL, FRAG, true, false },
      { ALL, COMPUTE, false, true },
      { TRANSFER, ALL, true, true },
      { COPY, FRAG, true, false },
      { HOST, COMPUTE, false, true },
      { VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, true, true },
      /* These don't involve both kinds of jobs. */
      { COMPUTE, COMPUTE, false, false },
      { OUTPUT, FRAG, false, false },
      { OUTPUT, VERTEX, false, false },
      { ALL_GFX, ALL_GFX, false, false },
      { OUTPUT, ALL_GFX, false, false },
      { VERTEX, OUTPUT, false, false },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      const struct barrier_case *c = &cases[i];
      for (unsigned kind = 0; kind < NUM_BARRIER_KINDS; kind++) {
         for (unsigned split = 0; split < NUM_SPLITS; split++) {
            current_kind = kind;
            run(split, 'C', record_barrier, c, 'F');
            assert(num_jobs == 4);
            assert(c->gfx_waits ? waits_for(3, 2) && waits_for(3, 1)
                                : may_overlap(3, 2));

            run(split, 'F', record_barrier, c, 'C');
            assert(num_jobs == 4);
            assert(c->compute_waits ? waits_for(3, 2) : may_overlap(3, 2));

            /* Dispatches always wait for earlier ones in other jobs. */
            if (split != SPLIT_NONE) {
               run(split, 'C', record_barrier, c, 'C');
               assert(num_jobs == 4 && waits_for(3, 2));
            }
         }
      }
   }
   printf("%zu stage masks, %u kinds of barriers\n", ARRAY_SIZE(cases),
          NUM_BARRIER_KINDS);
}

static void record_nothing_barrier(const void *data)
{
   vk.CmdPipelineBarrier2(cmd, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   });
}

/* Neither barrier names both kinds of jobs. */
static void record_chain(const void *data)
{
   const VkPipelineStageFlags2 *stages = data;
   barrier(GLOBAL_BARRIER, stages[0], COPY);
   barrier(BUFFER_BARRIER, COPY, stages[1]);
}

static void record_two_barriers(const void *data)
{
   barrier(GLOBAL_BARRIER, OUTPUT, FRAG);
   vk.CmdPipelineBarrier2(cmd, &(VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 3,
      .pMemoryBarriers = (VkMemoryBarrier2[]){
         {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = COMPUTE,
            .dstStageMask = FRAG,
         },
         {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = OUTPUT,
            .dstStageMask = COMPUTE,
         },
         {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VERTEX,
            .dstStageMask = VERTEX,
         },
      },
   });
   barrier(GLOBAL_BARRIER, COMPUTE, COMPUTE);
}

static void record_event(const void *data)
{
   vk.CmdSetEvent(cmd, event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
   vk.CmdWaitEvents(cmd, 1, &event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, NULL, 0, NULL, 0, NULL);
   vk.CmdResetEvent(cmd, event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
}

static void record_timestamp(const void *data)
{
   vk.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 0);
}

static void record_copy(const void *data)
{
   vk.CmdCopyBuffer(cmd, buffer, buffer, 1,
                    &(VkBufferCopy){ .dstOffset = 4096, .size = 4096 });
}

static void record_internal_copy(const void *data)
{
   record_copy(data);
   pvr_volcanic_cmd_buffer_from_handle(cmd)->current_sub_cmd->has_internal_transfer_dispatch = true;
}

/* Commands that the driver orders by itself, and less direct dependencies. */
static void test_other_dependencies(void)
{
   static const VkPipelineStageFlags2 to_gfx[] = { COMPUTE, FRAG };
   static const VkPipelineStageFlags2 to_compute[] = { OUTPUT, COMPUTE };
   static const struct {
      const char *name;
      void (*record)(const void *data);
      const void *data[2];
   } cases[] = {
      { "empty barrier", record_nothing_barrier },
      { "barrier chain", record_chain, { to_gfx, to_compute } },
      { "several barriers", record_two_barriers },
      { "event", record_event },
      { "timestamp", record_timestamp },
      { "internal transfer", record_internal_copy },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      for (unsigned split = 0; split < NUM_SPLITS; split++) {
         run(split, 'C', cases[i].record, cases[i].data[0], 'F');
         assert(!jobs[num_jobs - 1].compute && waits_for(num_jobs - 1, 2));
         run(split, 'F', cases[i].record, cases[i].data[1], 'C');
         assert(jobs[num_jobs - 1].compute && waits_for(num_jobs - 1, 2));
      }
      printf("%s: keeps the order\n", cases[i].name);
   }

   /* Vulkan API buffer copies run on the compute lane and overlap graphics. */
   for (unsigned split = 0; split < NUM_SPLITS; split++) {
      run(split, 'C', record_copy, NULL, 'F');
      assert(!jobs[num_jobs - 1].compute && may_overlap(num_jobs - 1, 2));
      run(split, 'F', record_copy, NULL, 'C');
      assert(jobs[num_jobs - 1].compute && may_overlap(num_jobs - 1, 2));
   }
   printf("buffer copy: overlaps graphics\n");
}

static void test_semaphores(void)
{
   static const VkPipelineStageFlags stages[] = {
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
      for (unsigned gfx_last = 0; gfx_last < 2; gfx_last++) {
         reset_jobs();
         begin(0);
         record_prologue();
         end();
         submit(0, 1);
         begin(1);
         record(gfx_last ? 'C' : 'F');
         end();
         begin(2);
         record(gfx_last ? 'F' : 'C');
         end();
         assert(vk.QueueSubmit(queue, 2, (VkSubmitInfo[]){
            {
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = 1,
               .pCommandBuffers = &cmds[1],
               .signalSemaphoreCount = 1,
               .pSignalSemaphores = &semaphore,
            },
            {
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .waitSemaphoreCount = 1,
               .pWaitSemaphores = &semaphore,
               .pWaitDstStageMask = &stages[i],
               .commandBufferCount = 1,
               .pCommandBuffers = &cmds[2],
            },
         }, VK_NULL_HANDLE) == VK_SUCCESS);
         assert(num_jobs == 4 && waits_for(3, 2) && waits_for(3, 1));
      }
   }
}

/* External dependencies of render passes are barriers, too. */
static void test_render_passes(void)
{
   for (unsigned split = 0; split < NUM_SPLITS; split++) {
      static const struct {
         unsigned pass;
         bool gfx_waits, compute_waits;
      } cases[] = {
         { 0, false, false }, /* no dependencies */
         { 1, true, false },  /* compute to color output */
         { 2, false, true },  /* color output to compute */
      };
      for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
         reset_jobs();
         begin(0);
         record_prologue();
         if (split != SPLIT_NONE) {
            end();
            begin(1);
         }
         render_pass(passes[cases[i].pass]);
         if (split != SPLIT_NONE) {
            end();
            begin(2);
         }
         dispatch();
         end();
         if (split == SPLIT_SUBMIT_BEFORE || split == SPLIT_SUBMIT_AFTER) {
            for (unsigned c = 0; c < 3; c++)
               submit(c, 1);
         } else {
            submit(0, split == SPLIT_NONE ? 1 : 3);
         }
         assert(num_jobs == 4);
         assert(cases[i].gfx_waits ? waits_for(2, 1) : may_overlap(2, 1));
         assert(cases[i].compute_waits ? waits_for(3, 2) : may_overlap(3, 2));
      }
   }
}

/* A barrier between dispatches that share a job concerns all of it. */
static void test_open_job(void)
{
   for (unsigned kind = 0; kind < NUM_BARRIER_KINDS; kind++) {
      if (kind == IMAGE_BARRIER || kind == LAYOUT_TRANSITION)
         continue;

      /* The render has to wait for the first dispatch. */
      reset_jobs();
      begin(0);
      record_prologue();
      render();
      dispatch();
      barrier(kind, COMPUTE, FRAG);
      dispatch();
      render();
      end();
      submit(0, 1);
      assert(num_jobs == 5 && jobs[3].compute);
      assert(may_overlap(3, 2) && waits_for(4, 3));
      assert(jobs[3].prevent_overlap);

      /* The second dispatch has to wait for the render. */
      reset_jobs();
      begin(0);
      record_prologue();
      render();
      dispatch();
      barrier(kind, OUTPUT, COMPUTE);
      dispatch();
      end();
      submit(0, 1);
      assert(num_jobs == 4 && waits_for(3, 2) && jobs[3].prevent_overlap);

      /* Nothing in the job depends on this one. */
      reset_jobs();
      begin(0);
      record_prologue();
      render();
      dispatch();
      barrier(kind, ALL, ALL);
      render();
      end();
      submit(0, 1);
      assert(num_jobs == 5 && may_overlap(3, 2) && waits_for(4, 3));
      assert(!jobs[1].prevent_overlap && !jobs[3].prevent_overlap);
   }

}

enum shader_kind {
   SHADER_PLAIN,
   SHADER_BARRIER,
   /* Also uses shared memory, which keeps its jobs out of the lane for
    * application dispatches. API barriers at their end count, too.
    */
   SHADER_BARRIER_SHARED,
   NUM_SHADER_KINDS,
};

static void bind_shader(enum shader_kind kind)
{
   VK_FROM_HANDLE(pvr_volcanic_pipeline, plain, pipeline);
   plain->compute.uses_barriers = kind == SHADER_BARRIER;
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                      kind == SHADER_BARRIER_SHARED ? group_barrier_pipeline
                                                    : pipeline);
}

static void dispatch_shader(enum shader_kind kind)
{
   bind_shader(kind);
   dispatch_pipeline(kind == SHADER_BARRIER_SHARED ? group_barrier_pipeline
                                                   : pipeline);
}

/* Barriers in shaders don't concern other jobs, and don't hide API barriers. */
static void test_shader_barriers(void)
{
   for (enum shader_kind a = 0; a < NUM_SHADER_KINDS; a++) {
      for (enum shader_kind b = 0; b < NUM_SHADER_KINDS; b++) {
         const bool shared =
            a == SHADER_BARRIER_SHARED || b == SHADER_BARRIER_SHARED;

         /* No API barrier. */
         reset_jobs();
         begin(0);
         dispatch_shader(a);
         dispatch_shader(b);
         end();
         submit(0, 1);
         assert(num_jobs == 1 && !jobs[0].prevent_overlap);

         /* After the last dispatch. */
         reset_jobs();
         begin(0);
         dispatch_shader(a);
         dispatch_shader(b);
         barrier(GLOBAL_BARRIER, ALL, ALL);
         barrier(GLOBAL_BARRIER, COMPUTE, COMPUTE);
         end();
         submit(0, 1);
         assert(num_jobs == 1 && jobs[0].prevent_overlap == shared);

         /* Between dispatches, with or without another one at the end. */
         for (unsigned tail = 0; tail < 2; tail++) {
            reset_jobs();
            begin(0);
            dispatch_shader(a);
            barrier(GLOBAL_BARRIER, COMPUTE, COMPUTE);
            dispatch_shader(b);
            if (tail)
               barrier(GLOBAL_BARRIER, ALL, ALL);
            end();
            submit(0, 1);
            assert(num_jobs == 1 && jobs[0].prevent_overlap);
         }

         /* Indirect dispatches after a barrier get another job. */
         reset_jobs();
         begin(0);
         dispatch_shader(a);
         barrier(BUFFER_BARRIER, COMPUTE, INDIRECT);
         bind_shader(b);
         vk.CmdDispatchIndirect(cmd, buffer, 0);
         end();
         submit(0, 1);
         assert(num_jobs == 2 && waits_for(1, 0));
         assert(jobs[0].prevent_overlap == (a == SHADER_BARRIER_SHARED) &&
                !jobs[1].prevent_overlap);
      }
   }
   bind_shader(SHADER_PLAIN);

   /* Transfers and pre-passes with API barriers aren't exempt. */
   for (unsigned transfer = 0; transfer < 2; transfer++) {
      reset_jobs();
      begin(0);
      dispatch();
      if (!transfer)
         barrier(GLOBAL_BARRIER, ALL, ALL);
      end();
      struct pvr_volcanic_sub_cmd *sub =
         list_first_entry(&pvr_volcanic_cmd_buffer_from_handle(cmd)->sub_cmds,
                          struct pvr_volcanic_sub_cmd, link);
      sub->has_transfer_dispatch = transfer;
      sub->has_internal_transfer_dispatch = transfer;
      sub->uses_barrier = true;
      sub->is_gs_pre_compute = !transfer;
      submit(0, 1);
      assert(num_jobs == 1 && jobs[0].prevent_overlap);
   }

   /* Vulkan API transfers with a trailing non-copy API barrier may overlap. */
   reset_jobs();
   begin(0);
   dispatch();
   barrier(GLOBAL_BARRIER, TRANSFER, FRAG);
   end();
   struct pvr_volcanic_sub_cmd *xfer =
      list_first_entry(&pvr_volcanic_cmd_buffer_from_handle(cmd)->sub_cmds,
                       struct pvr_volcanic_sub_cmd, link);
   xfer->has_transfer_dispatch = true;
   xfer->has_internal_transfer_dispatch = false;
   xfer->uses_barrier = true;
   submit(0, 1);
   assert(num_jobs == 1 && !jobs[0].prevent_overlap);
}

/* Turns the last dispatches before the last render of the current command
 * buffer into the pre-pass of that render. As with those of the driver, only
 * the render knows about the barriers before it.
 */
static struct pvr_volcanic_sub_cmd *make_pre_pass(void)
{
   struct list_head *subs = &pvr_volcanic_cmd_buffer_from_handle(cmd)->sub_cmds;
   struct pvr_volcanic_sub_cmd *consumer =
      list_last_entry(subs, struct pvr_volcanic_sub_cmd, link);
   assert(consumer->type == PVR_SUB_CMD_TYPE_GRAPHICS);
   struct pvr_volcanic_sub_cmd *pre =
      list_entry(consumer->link.prev, struct pvr_volcanic_sub_cmd, link);
   assert(pre->type == PVR_SUB_CMD_TYPE_COMPUTE);
   pre->is_gs_pre_compute = true;
   pre->geom_wait_frag = consumer->geom_wait_frag;
   consumer->wait_lanes |= pre->wait_lanes;
   pre->wait_lanes = 0;
   return pre;
}

/* Submits a command buffer. If draw attribution is on, checks what it says
 * about the last pre-pass.
 */
static void submit_pre_pass(unsigned first, unsigned count, bool overlaps)
{
   FILE *log = NULL;
   int saved_stderr = -1;
   if (tracing) {
      log = tmpfile();
      assert(log);
      fflush(stderr);
      saved_stderr = dup(STDERR_FILENO);
      assert(saved_stderr >= 0 && dup2(fileno(log), STDERR_FILENO) >= 0);
   }
   submit(first, count);
   if (!tracing)
      return;

   fflush(stderr);
   assert(dup2(saved_stderr, STDERR_FILENO) >= 0);
   close(saved_stderr);
   rewind(log);
   char line[1024], last[1024] = "";
   while (fgets(line, sizeof(line), log)) {
      if (strstr(line, " disp ") && strstr(line, " app=0 "))
         memcpy(last, line, sizeof(last));
   }
   fclose(log);
   assert(strstr(last, overlaps ? " ovl=1 all=0 pav=0 " : " ovl=0 all=1 "));
   assert(!strstr(last, "non_app_comp") == overlaps);
}

enum pre_pass_hazard {
   HAZARD_NONE,
   HAZARD_GEOM_WAIT_FRAG,
   HAZARD_EXTERNAL,
   HAZARD_IMPORTED,
   NUM_PRE_PASS_HAZARDS,
};

/* Pre-passes only wait for the geometry of earlier renders, unless a dependency
 * needs their fragments. Renders wait for all of their own pre-pass.
 */
static void test_pre_pass(void)
{
   /* Without application dispatches in flight. */
   for (unsigned hazard = 0; hazard < NUM_PRE_PASS_HAZARDS; hazard++) {
      for (unsigned split = 0; split < 2; split++) {
         reset_jobs();
         begin(0);
         render();
         if (split) {
            end();
            submit(0, 1);
            begin(1);
         }
         dispatch_pipeline(group_barrier_pipeline);
         render();
         end();
         struct pvr_volcanic_sub_cmd *pre = make_pre_pass();
         pre->geom_wait_frag |= hazard == HAZARD_GEOM_WAIT_FRAG;
         pre->writes_external_bo = hazard == HAZARD_EXTERNAL;
         pre->writes_imported_bo = hazard == HAZARD_IMPORTED;
         submit_pre_pass(split, 1, hazard == HAZARD_NONE);
         assert(num_jobs == 3 && jobs[1].compute);
         assert(hazard == HAZARD_NONE ? skips_frag(1, 0) : waits_for(1, 0));
         assert(!jobs[1].prevent_overlap);
         assert(waits_for(2, 1) && render_follows(2, 0));
      }
   }

   /* With dispatches in flight that no render waited for, both before and after
    * the render that the pre-pass overlaps. It always waits for them, and for
    * everything if its render has to wait for other kinds of work.
    */
   for (unsigned dependency = 0; dependency < 2; dependency++) {
      for (unsigned late = 0; late < 2; late++) {
         for (unsigned split = 0; split < 2; split++) {
            for (unsigned consumer_waits = 0; consumer_waits < 2; consumer_waits++) {
               reset_jobs();
               begin(0);
               record_prologue();
               end();
               submit(0, 1);
               begin(1);
               render();
               if (late)
                  dispatch();
               if (split) {
                  end();
                  submit(1, 1);
                  begin(2);
               } else if (late) {
                  /* Keep the pre-pass out of the job. */
                  end();
                  begin(2);
               }
               dispatch();
               render();
               if (dependency) {
                  /* A barrier after the dispatches and before the render. */
                  struct pvr_volcanic_cmd_buffer *cb =
                     pvr_volcanic_cmd_buffer_from_handle(cmd);
                  list_last_entry(&cb->sub_cmds, struct pvr_volcanic_sub_cmd,
                                  link)->wait_lanes = PVR_VOLCANIC_LANE_GFX;
               }
               dispatch();
               end();

               struct list_head *subs =
                  &pvr_volcanic_cmd_buffer_from_handle(cmd)->sub_cmds;
               struct pvr_volcanic_sub_cmd *after =
                  list_last_entry(subs, struct pvr_volcanic_sub_cmd, link);
               struct pvr_volcanic_sub_cmd *consumer =
                  list_entry(after->link.prev, struct pvr_volcanic_sub_cmd, link);
               struct pvr_volcanic_sub_cmd *pre =
                  list_entry(consumer->link.prev, struct pvr_volcanic_sub_cmd,
                             link);
               assert(pre->type == PVR_SUB_CMD_TYPE_COMPUTE);
               pre->is_gs_pre_compute = true;
               /* Even if its geometry waits for "everything". */
               consumer->geom_wait_frag = consumer_waits;

               if (split)
                  submit_pre_pass(2, 1, !dependency);
               else
                  submit_pre_pass(1, late ? 2 : 1, !dependency);

               const unsigned p = late ? 4 : 3;
               assert(num_jobs == p + 3 && jobs[p].compute);
               assert(may_overlap(2, 1));
               assert(dependency ? waits_for(p, 2) : skips_frag(p, 2));
               assert(waits_for(p, 1) && (!late || waits_for(p, 3)));
               /* The render follows the pre-pass and all fragments. */
               assert(waits_for(p + 1, p) && render_follows(p + 1, 2));
               assert(waits_for(p + 1, 1) && (!late || waits_for(p + 1, 3)));
               if (consumer_waits)
                  assert(waits_for(p + 1, 2));
               /* Dispatches after it wait for all of that again. */
               for (unsigned i = 0; i <= p; i++)
                  assert(waits_for(p + 2, i));
            }
         }
      }
   }

   /* The dispatches have no sync of their own after a barrier for them. */
   reset_jobs();
   begin(0);
   record_prologue();
   render();
   end();
   submit(0, 1);
   begin(1);
   dispatch();
   render();
   end();
   make_pre_pass()->wait_lanes = PVR_VOLCANIC_LANE_COMPUTE;
   submit_pre_pass(1, 1, false);
   assert(num_jobs == 5 && waits_for(3, 1) && waits_for(3, 2));
   assert(waits_for(4, 3));
}

/* Fragment-only and compute->gfx barriers on a render after a pre-pass must
 * keep lanes open so the pre-pass (and its exported cdm_sync_fd) stay decoupled
 * from unrelated prior fragment work, while real clear/blit/frag -> pre-rast
 * barriers still force the pre-pass to wait for prior fragment completion.
 * Also covers incoming VkSubpassDependency2 and CB resubmit.
 */
static VkRenderPass create_render_pass(const VkSubpassDependency *dependency);

static void test_pre_pass_frag_only_lanes(void)
{
   static const struct {
      VkPipelineStageFlags2 src;
      VkPipelineStageFlags2 dst;
      bool expect_overlap;
   } bar_cases[] = {
      { COMPUTE, FRAG, true },
      { TRANSFER, FRAG, true },
      { ALL, OUTPUT, true },
      { COMPUTE, VERTEX, true },
      { TRANSFER, VERTEX, false },
      { CLEAR, VERTEX, false },
      { BLIT, VERTEX, false },
      { FRAG, VERTEX, false },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(bar_cases); i++) {
      for (unsigned late = 0; late < 2; late++) {
         for (unsigned split = 0; split < 2; split++) {
            reset_jobs();
            begin(0);
            record_prologue();
            end();
            submit(0, 1);

            begin(1);
            render(); /* job 2: heavy prior frag.draw */
            if (late)
               dispatch(); /* job 3: intervening app compute */
            if (split) {
               end();
               submit(1, 1);
               begin(2);
            } else if (late) {
               end();
               begin(2);
            }
            dispatch(); /* pre-pass */
            barrier(GLOBAL_BARRIER, bar_cases[i].src, bar_cases[i].dst);
            render();   /* consumer render */
            end();

            struct list_head *subs =
               &pvr_volcanic_cmd_buffer_from_handle(cmd)->sub_cmds;
            struct pvr_volcanic_sub_cmd *consumer =
               list_last_entry(subs, struct pvr_volcanic_sub_cmd, link);
            struct pvr_volcanic_sub_cmd *pre =
               list_entry(consumer->link.prev, struct pvr_volcanic_sub_cmd, link);
            assert(pre->type == PVR_SUB_CMD_TYPE_COMPUTE &&
                   consumer->type == PVR_SUB_CMD_TYPE_GRAPHICS);
            pre->is_gs_pre_compute = true;
            /* Mirror note_graphics_pass_end(): consumer's barrier happened
             * before the render recorded its draws; apply it to consumer as a
             * real pre-render barrier would.
             */
            const struct pvr_volcanic_cmd_buffer *cb =
               pvr_volcanic_cmd_buffer_from_handle(cmd);
            pvr_volcanic_add_wait_lanes(&consumer->wait_lanes,
                                        &consumer->wait_gfx_geom_safe,
                                        cb->wait_lanes_pending,
                                        cb->wait_gfx_geom_safe_pending);
            consumer->geom_wait_frag |= cb->geom_wait_frag_pending;
            pre->geom_wait_frag = consumer->geom_wait_frag;
            const uint8_t expect_lane =
               bar_cases[i].src == FRAG ? 0U : PVR_VOLCANIC_LANE_GFX;
            assert((consumer->wait_lanes & PVR_VOLCANIC_LANE_GFX) == expect_lane);
            if (bar_cases[i].expect_overlap)
               assert(consumer->wait_gfx_geom_safe && !consumer->geom_wait_frag);
            else
               assert((expect_lane && !consumer->wait_gfx_geom_safe) ||
                      consumer->geom_wait_frag);

            if (split)
               submit(2, 1);
            else
               submit(1, late ? 2 : 1);

            const unsigned p = late ? 4 : 3;
            assert(num_jobs == p + 2 && jobs[p].compute);
            assert(waits_for(p, 1) && (!late || waits_for(p, 3)));
            if (bar_cases[i].expect_overlap) {
               assert(skips_frag(p, 2));
               /* Consumer geometry.wait equals pre's signal_sync, so
                * cdm_sync_fd stays decoupled from job 2's fragments.
                */
               assert(((jobs[p + 1].before & job_mask(2)) >> 4) == 1);
            } else {
               assert(waits_for(p, 2));
            }
            assert(waits_for(p + 1, p) && render_follows(p + 1, 2));
         }
      }
   }

   /* Combined frag-only barrier followed by TRANSFER -> VERTEX must fail closed. */
   reset_jobs();
   begin(0);
   record_prologue();
   end();
   submit(0, 1);
   begin(1);
   render();
   dispatch();
   end();
   begin(2);
   barrier(GLOBAL_BARRIER, COMPUTE, FRAG);
   barrier(GLOBAL_BARRIER, TRANSFER, VERTEX);
   dispatch();
   render();
   end();
   struct pvr_volcanic_sub_cmd *c_pre = make_pre_pass();
   assert(c_pre->geom_wait_frag);
   submit(1, 2);
   assert(num_jobs == 6 && waits_for(4, 2) && waits_for(5, 4));

   /* Incoming VkSubpassDependency2 on legacy render pass: frag-only vs geom. */
   VkRenderPass rp_frag = create_render_pass(&(VkSubpassDependency){
      .srcSubpass = VK_SUBPASS_EXTERNAL,
      .dstSubpass = 0,
      .srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   });
   VkRenderPass rp_geom = create_render_pass(&(VkSubpassDependency){
      .srcSubpass = VK_SUBPASS_EXTERNAL,
      .dstSubpass = 0,
      .srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   });
   for (unsigned is_geom = 0; is_geom < 2; is_geom++) {
      reset_jobs();
      begin(0);
      record_prologue();
      end();
      submit(0, 1);
      begin(1);
      render();
      dispatch();
      end();
      begin(2);
      dispatch();
      render_pass(is_geom ? rp_geom : rp_frag);
      end();
      struct list_head *subs =
         &pvr_volcanic_cmd_buffer_from_handle(cmd)->sub_cmds;
      struct pvr_volcanic_sub_cmd *consumer =
         list_last_entry(subs, struct pvr_volcanic_sub_cmd, link);
      struct pvr_volcanic_sub_cmd *pre =
         list_entry(consumer->link.prev, struct pvr_volcanic_sub_cmd, link);
      pre->is_gs_pre_compute = true;
      pre->geom_wait_frag = consumer->geom_wait_frag;
      assert((consumer->wait_lanes & PVR_VOLCANIC_LANE_GFX) != 0U);
      assert(consumer->wait_gfx_geom_safe == !is_geom);
      submit(1, 2);
      assert(num_jobs == 6 && jobs[4].compute);
      if (is_geom) {
         assert(waits_for(4, 2));
      } else {
         assert(skips_frag(4, 2) && waits_for(4, 1) && waits_for(4, 3));
         assert(((jobs[5].before & job_mask(2)) >> 4) == 1);
      }
      assert(waits_for(5, 4) && render_follows(5, 2));
   }
   vk.DestroyRenderPass(device, rp_frag, NULL);
   vk.DestroyRenderPass(device, rp_geom, NULL);

   /* CB resubmit: same recorded CB submitted twice with open lanes and a
    * frag-only barrier keeps overlap and decoupled geometry.wait both times.
    */
   reset_jobs();
   begin(0);
   record_prologue();
   end();
   submit(0, 1);
   begin(1);
   render();
   dispatch();
   end();
   begin(2);
   barrier(GLOBAL_BARRIER, COMPUTE, FRAG);
   dispatch();
   render();
   end();
   struct pvr_volcanic_sub_cmd *r_sub =
      list_last_entry(&pvr_volcanic_cmd_buffer_from_handle(cmd)->sub_cmds,
                      struct pvr_volcanic_sub_cmd, link);
   struct pvr_volcanic_sub_cmd *p_sub =
      list_entry(r_sub->link.prev, struct pvr_volcanic_sub_cmd, link);
   pvr_volcanic_add_wait_lanes(&r_sub->wait_lanes, &r_sub->wait_gfx_geom_safe,
                               p_sub->wait_lanes, p_sub->wait_gfx_geom_safe);
   p_sub->wait_lanes = 0;
   p_sub->wait_gfx_geom_safe = false;
   p_sub->is_gs_pre_compute = true;
   p_sub->geom_wait_frag = r_sub->geom_wait_frag;
   for (unsigned iter = 0; iter < 2; iter++) {
      const unsigned base = num_jobs;
      submit(1, 2);
      const unsigned r0 = base;
      const unsigned c0 = base + 1;
      const unsigned pre = base + 2;
      const unsigned r1 = base + 3;
      assert(num_jobs == base + 4 && jobs[pre].compute);
      assert(skips_frag(pre, r0) && waits_for(pre, c0));
      assert(((jobs[r1].before & job_mask(r0)) >> (2 * r0)) == 1);
      assert(waits_for(r1, pre) && render_follows(r1, r0));
   }
}

/* A geometry sync is only requested if a pre-pass can use it. */
static void test_pre_pass_elision(void)
{
   const struct pvr_queue *q = pvr_queue_from_handle(queue);
   struct pvr_device *dev = pvr_device_from_handle(device);
   struct vk_sync_type *type = &dev->pdevice->ws->syncobj_type;
   const struct vk_sync_type saved_type = *type;
   const bool saved_elide = dev->volcanic.elide_unused_geom_sync;

   type->import_opaque_fd = NULL;
   dev->volcanic.elide_unused_geom_sync = true;

   reset_jobs();
   begin(0);
   render();
   end();
   submit(0, 1);
   assert(!q->volcanic_geom_wait_sync);

   for (unsigned dispatches = 0; dispatches < 2; dispatches++) {
      for (unsigned split = 0; split < 2; split++) {
         if (dispatches && !split)
            continue;
         reset_jobs();
         begin(0);
         /* The first dispatches wait for everything, later ones don't. */
         if (dispatches)
            dispatch();
         render();
         if (dispatches)
            dispatch();
         if (split) {
            end();
            begin(1);
         }
         dispatch();
         render();
         end();
         make_pre_pass();
         submit_pre_pass(0, 1 + split, true);
         const unsigned r = dispatches, p = 1 + 2 * dispatches;
         assert(num_jobs == p + 2 && skips_frag(p, r));
         assert(!dispatches || (waits_for(p, 0) && waits_for(p, 2)));
         assert(waits_for(p + 1, p) && render_follows(p + 1, r));
      }
   }

   *type = saved_type;
   dev->volcanic.elide_unused_geom_sync = saved_elide;
}

/* Jobs that the driver orders itself, between a render and a pre-pass. These
 * may write what the pre-pass or its render read, which neither the external
 * nor the geometry hazard flags tell. So everything has to wait for them, even
 * if there is no trace of a dependency.
 */
static void test_pre_pass_after_clear(void)
{
   for (unsigned with_barrier = 0; with_barrier < 2; with_barrier++) {
      for (unsigned dispatches = 0; dispatches < 2; dispatches++) {
         /* A job for the compute data master. */
         reset_jobs();
         begin(0);
         if (dispatches)
            record_prologue();
         render();
         dispatch();
         end();
         struct pvr_volcanic_sub_cmd *transfer =
            list_last_entry(&pvr_volcanic_cmd_buffer_from_handle(cmd)->sub_cmds,
                            struct pvr_volcanic_sub_cmd, link);
         transfer->has_transfer_dispatch = true;
         transfer->has_internal_transfer_dispatch = true;
         transfer->uses_barrier = true;
         begin(1);
         if (with_barrier)
            barrier(IMAGE_BARRIER, TRANSFER, VERTEX);
         dispatch();
         render();
         end();
         make_pre_pass();
         submit_pre_pass(0, 2, false);
         const unsigned clear = dispatches ? 3 : 1;
         assert(num_jobs == clear + 3 && jobs[clear].prevent_overlap);
         assert(waits_for(clear, clear - 1));
         assert(waits_for(clear + 1, clear) && waits_for(clear + 1, clear - 1));
         assert(waits_for(clear + 2, clear + 1) && waits_for(clear + 2, clear));
      }
   }

   /* Clears of images are renders. Barriers after them name the transfer stage,
    * so nothing but the lanes to wait for tells that fragments matter.
    */
   for (unsigned split = 0; split < 2; split++) {
      reset_jobs();
      begin(0);
      record_prologue();
      vk.CmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL,
                            &(VkClearColorValue){ .uint32 = { 1 } }, 1,
                            &(VkImageSubresourceRange){
                               VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 });
      if (split) {
         end();
         begin(1);
      }
      barrier(IMAGE_BARRIER, TRANSFER, VERTEX);
      dispatch();
      render();
      end();
      make_pre_pass();
      submit_pre_pass(0, 1 + split, false);
      assert(num_jobs == 5 && !jobs[2].compute && jobs[3].compute);
      assert(waits_for(3, 2) && waits_for(4, 2) && waits_for(4, 3));
   }
}

/* Without memory for a merged sync, pre-passes wait for everything. */
static void test_pre_pass_merge_failure(void)
{
   for (unsigned merge = 0; merge < 2; merge++) {
      reset_jobs();
      begin(0);
      record_prologue();
      render();
      end();
      submit(0, 1);
      begin(1);
      dispatch();
      render();
      end();
      make_pre_pass();

      fail_merge = merge;
      assert(vk.QueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmds[1],
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(fail_merge == -1 && num_jobs == 5);
      assert(waits_for(3, 1) && waits_for(4, 3));
      /* The host waits for the fragments if only the second merge fails. */
      assert(merge ? skips_frag(3, 2) : waits_for(3, 2) && waits_for(4, 2));
   }
}

/* Jobs that use shared memory slots or write memory that others can see. */
static void test_hazards(void)
{
   for (unsigned hazard = 0; hazard < 5; hazard++) {
      for (unsigned gfx_last = 0; gfx_last < 2; gfx_last++) {
         for (unsigned second = 0; second < 2; second++) {
            reset_jobs();
            begin(0);
            record_prologue();
            end();
            submit(0, 1);
            begin(1);
            record(gfx_last ? 'C' : 'F');
            record(gfx_last ? 'F' : 'C');
            end();
            struct list_head *subs =
               &pvr_volcanic_cmd_buffer_from_handle(cmd)->sub_cmds;
            assert(list_length(subs) == 2);
            struct pvr_volcanic_sub_cmd *sub =
               second ? list_last_entry(subs, struct pvr_volcanic_sub_cmd, link)
                      : list_first_entry(subs, struct pvr_volcanic_sub_cmd, link);
            const bool compute = sub->type == PVR_SUB_CMD_TYPE_COMPUTE;
            switch (hazard) {
            case 0:
               sub->writes_external_bo = true;
               break;
            case 1:
               sub->writes_external_bo = sub->writes_imported_bo = true;
               break;
            case 2:
               if (!compute)
                  continue;
               sub->uses_global_shmem = true;
               sub->global_shmem_size = 4096;
               break;
            case 3:
               if (!compute)
                  continue;
               sub->has_transfer_dispatch = true;
               sub->has_internal_transfer_dispatch = true;
               break;
            case 4:
               if (compute)
                  continue;
               sub->has_xfb_writes = true;
               break;
            }
            submit(1, 1);
            assert(num_jobs == 4 && waits_for(3, 2));
         }
      }
   }
}

/* If syncs can't be merged, later jobs have to wait for everything again. */
static void test_merge_failure(void)
{
   for (unsigned gfx = 0; gfx < 2; gfx++) {
      reset_jobs();
      begin(0);
      record_prologue();
      end();
      submit(0, 1);
      begin(1);
      record(gfx ? 'F' : 'C');
      end();
      begin(2);
      render();
      dispatch();
      end();

      fail_merge = 0;
      assert(vk.QueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmds[1],
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(fail_merge == -1 && num_jobs == 3);
      const struct pvr_queue *q = pvr_queue_from_handle(queue);
      const uint64_t mask = job_mask(2);
      assert((sync_mask(q->volcanic_wait_sync) & mask) == mask);

      assert(vk.QueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmds[2],
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(num_jobs == 5);
      if (gfx)
         assert((jobs[3].before_frag & mask) == mask);
      else
         assert(waits_for(3, 2) && waits_for(4, 2));
   }
}

enum xfer_3d_kind {
   XFER_3D_CLEAR_COLOR,
   XFER_3D_CLEAR_DS,
   XFER_3D_BLIT,
   XFER_3D_RESOLVE,
   XFER_3D_COPY_IMAGE,
   XFER_3D_COPY_B2I,
   NUM_XFER_3D_KINDS,
};

static void record_3d_transfer(enum xfer_3d_kind kind)
{
   switch (kind) {
   case XFER_3D_CLEAR_COLOR:
      vk.CmdClearColorImage(cmd, xfer_dst, VK_IMAGE_LAYOUT_GENERAL,
                            &(VkClearColorValue){ .float32 = { 0.25f, 0.5f, 0.75f, 1.0f } },
                            1, &(VkImageSubresourceRange){
                               VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 });
      break;
   case XFER_3D_CLEAR_DS:
      vk.CmdClearDepthStencilImage(cmd, xfer_depth, VK_IMAGE_LAYOUT_GENERAL,
                                   &(VkClearDepthStencilValue){ 0.5f, 0 },
                                   1, &(VkImageSubresourceRange){
                                      VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 });
      break;
   case XFER_3D_BLIT:
      vk.CmdBlitImage(cmd, xfer_src, VK_IMAGE_LAYOUT_GENERAL,
                      xfer_dst, VK_IMAGE_LAYOUT_GENERAL, 1,
                      &(VkImageBlit){
                         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                         .srcOffsets = { { 0, 0, 0 }, { 64, 64, 1 } },
                         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                         .dstOffsets = { { 0, 0, 0 }, { 64, 64, 1 } },
                      }, VK_FILTER_NEAREST);
      break;
   case XFER_3D_RESOLVE:
      vk.CmdResolveImage(cmd, xfer_msaa, VK_IMAGE_LAYOUT_GENERAL,
                         xfer_dst, VK_IMAGE_LAYOUT_GENERAL, 1,
                         &(VkImageResolve){
                            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                            .extent = { 64, 64, 1 },
                         });
      break;
   case XFER_3D_COPY_IMAGE: {
      struct pvr_image *src_pvr = pvr_image_from_handle(xfer_src);
      struct pvr_image *dst_pvr = pvr_image_from_handle(xfer_dst);
      const struct pvr_volcanic_fbcdc_image saved_src = src_pvr->fbcdc;
      const struct pvr_volcanic_fbcdc_image saved_dst = dst_pvr->fbcdc;
      src_pvr->fbcdc.bound = true;
      src_pvr->fbcdc.tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8;
      src_pvr->fbcdc.encoded_addr = PVR_DEV_ADDR(UINT64_C(0x800010000000));
      dst_pvr->fbcdc.bound = true;
      dst_pvr->fbcdc.tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8;
      dst_pvr->fbcdc.encoded_addr = PVR_DEV_ADDR(UINT64_C(0x800020000000));
      vk.CmdCopyImage(cmd, xfer_src, VK_IMAGE_LAYOUT_GENERAL,
                      xfer_dst, VK_IMAGE_LAYOUT_GENERAL, 1,
                      &(VkImageCopy){
                         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                         .extent = { 64, 64, 1 },
                      });
      src_pvr->fbcdc = saved_src;
      dst_pvr->fbcdc = saved_dst;
      break;
   }
   case XFER_3D_COPY_B2I: {
      struct pvr_image *dst_pvr = pvr_image_from_handle(xfer_dst);
      const struct pvr_volcanic_fbcdc_image saved_dst = dst_pvr->fbcdc;
      dst_pvr->fbcdc.bound = true;
      dst_pvr->fbcdc.tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8;
      dst_pvr->fbcdc.encoded_addr = PVR_DEV_ADDR(UINT64_C(0x800020000000));
      vk.CmdCopyBufferToImage(cmd, buffer, xfer_dst, VK_IMAGE_LAYOUT_GENERAL, 1,
                              &(VkBufferImageCopy){
                                 .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                 .imageExtent = { 32, 32, 1 },
                              });
      dst_pvr->fbcdc = saved_dst;
      break;
   }
   default:
      assert(!"unreachable");
   }
}

/* 3D-executed transfers (clears, blits, resolves, FBCDC copies) run on the
 * fragment pipeline. Barriers from transfer stages to pre-rasterization or
 * indirect stages must order subsequent geometry and pre-passes after the
 * transfer's fragment pass, whether or not app compute is in flight.
 */
static void test_transfer_to_geom(void)
{
   static const struct {
      enum xfer_3d_kind op;
      VkPipelineStageFlags2 exact_src;
   } ops[NUM_XFER_3D_KINDS] = {
      { XFER_3D_CLEAR_COLOR, CLEAR },
      { XFER_3D_CLEAR_DS, CLEAR },
      { XFER_3D_BLIT, BLIT },
      { XFER_3D_RESOLVE, RESOLVE },
      { XFER_3D_COPY_IMAGE, COPY },
      { XFER_3D_COPY_B2I, COPY },
   };

   for (unsigned oi = 0; oi < ARRAY_SIZE(ops); oi++) {
      const VkPipelineStageFlags2 srcs[2] = { TRANSFER, ops[oi].exact_src };
      const VkPipelineStageFlags2 dsts[2] = { VERTEX, INDIRECT };

      for (unsigned open = 0; open < 2; open++) {
         for (unsigned si = 0; si < ARRAY_SIZE(srcs); si++) {
            for (unsigned di = 0; di < ARRAY_SIZE(dsts); di++) {
               for (unsigned kind = 0; kind < NUM_BARRIER_KINDS; kind++) {
                  for (unsigned split = 0; split < NUM_SPLITS; split++) {
                     const bool before = split == SPLIT_BEFORE ||
                                         split == SPLIT_SUBMIT_BEFORE;
                     const bool after = split == SPLIT_AFTER ||
                                        split == SPLIT_SUBMIT_AFTER;
                     reset_jobs();
                     if (open) {
                        begin(0);
                        record_prologue();
                        end();
                        submit(0, 1);
                     }
                     begin(1);
                     record_3d_transfer(ops[oi].op);
                     if (before) {
                        end();
                        begin(2);
                     }
                     barrier(kind, srcs[si], dsts[di]);
                     if (after) {
                        end();
                        begin(2);
                     }
                     render();
                     end();
                     if (split == SPLIT_SUBMIT_BEFORE ||
                         split == SPLIT_SUBMIT_AFTER) {
                        submit(1, 1);
                        submit(2, 1);
                     } else {
                        submit(1, split == SPLIT_NONE ? 1 : 2);
                     }

                     const unsigned xfer = open ? 2 : 0;
                     const unsigned draw = xfer + 1;
                     assert(num_jobs == draw + 1);
                     assert(!jobs[xfer].compute && !jobs[draw].compute);
                     assert(waits_for(draw, xfer));
                  }
               }
            }
         }

         /* Pre-pass + consumer render after a 3D transfer + TRANSFER -> VERTEX. */
         reset_jobs();
         if (open) {
            begin(0);
            record_prologue();
            end();
            submit(0, 1);
         }
         begin(1);
         record_3d_transfer(ops[oi].op);
         barrier(IMAGE_BARRIER, TRANSFER, VERTEX);
         dispatch();
         render();
         end();
         struct list_head *subs =
            &pvr_volcanic_cmd_buffer_from_handle(cmd)->sub_cmds;
         struct pvr_volcanic_sub_cmd *consumer =
            list_last_entry(subs, struct pvr_volcanic_sub_cmd, link);
         struct pvr_volcanic_sub_cmd *pre =
            list_entry(consumer->link.prev, struct pvr_volcanic_sub_cmd, link);
         assert(consumer->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
                pre->type == PVR_SUB_CMD_TYPE_COMPUTE);
         pre->is_gs_pre_compute = true;
         pre->geom_wait_frag = consumer->geom_wait_frag;
         consumer->wait_lanes |= pre->wait_lanes;
         pre->wait_lanes = 0;
         submit(1, 1);

         const unsigned xfer = open ? 2 : 0;
         const unsigned pre_job = xfer + 1;
         const unsigned draw = xfer + 2;
         assert(num_jobs == draw + 1);
         assert(!jobs[xfer].compute && jobs[pre_job].compute &&
                !jobs[draw].compute);
         assert(waits_for(pre_job, xfer) && waits_for(draw, xfer) &&
                waits_for(draw, pre_job));
      }

      /* TRANSFER -> FRAG keeps render-to-render geometry pipelining intact. */
      reset_jobs();
      begin(0);
      record_3d_transfer(ops[oi].op);
      barrier(IMAGE_BARRIER, TRANSFER, FRAG);
      render();
      end();
      submit(0, 1);
      assert(num_jobs == 2 && !jobs[0].compute && !jobs[1].compute);
      assert(render_follows(1, 0) && !waits_for(1, 0));
   }
   printf("3D transfer -> geom: %u ops x open={0,1}, pre-pass, and frag-only pipelining\n",
          NUM_XFER_3D_KINDS);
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

static VkPipeline create_pipeline(const void *spv, size_t spv_size)
{
   VkShaderModule module;
   assert(vk.CreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_size,
      .pCode = spv,
   }, NULL, &module) == VK_SUCCESS);
   VkPipeline compute_pipeline;
   assert(vk.CreateComputePipelines(device, VK_NULL_HANDLE, 1,
                                    &(VkComputePipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = module,
         .pName = "main",
      },
      .layout = pipeline_layout,
   }, NULL, &compute_pipeline) == VK_SUCCESS);
   vk.DestroyShaderModule(device, module, NULL);
   return compute_pipeline;
}

static VkRenderPass create_render_pass(const VkSubpassDependency *dependency)
{
   VkRenderPass pass;
   assert(vk.CreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &(VkAttachmentDescription){
         .format = VK_FORMAT_R32_UINT,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_GENERAL,
         .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
      },
      .subpassCount = 1,
      .pSubpasses = &(VkSubpassDescription){
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 1,
         .pColorAttachments =
            &(VkAttachmentReference){ 0, VK_IMAGE_LAYOUT_GENERAL },
      },
      .dependencyCount = dependency != NULL,
      .pDependencies = dependency,
   }, NULL, &pass) == VK_SUCCESS);
   return pass;
}

int main(void)
{
   /* Only the defaults are of interest. */
   unsetenv("PVR_VOLCANIC_BARRIER_SPLIT_SUBCMD");
   unsetenv("PVR_VOLCANIC_CDM_FENCE_MODE");
   unsetenv("PVR_VOLCANIC_CPU_TRANSFER");

   void *lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(lib);
   const char *draw_attr = getenv("PVR_VOLCANIC_DRAW_ATTR");
   tracing = draw_attr && !strcmp(draw_attr, "1");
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
      .commandBufferCount = ARRAY_SIZE(cmds),
   }, cmds) == VK_SUCCESS);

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
   VkDeviceMemory buffer_memory = allocate_memory(&reqs);
   assert(vk.BindBufferMemory(device, buffer, buffer_memory, 0) == VK_SUCCESS);

   assert(vk.CreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32_UINT,
      .extent = { 32, 32, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   }, NULL, &image) == VK_SUCCESS);
   vk.GetImageMemoryRequirements(device, image, &reqs);
   VkDeviceMemory image_memory = allocate_memory(&reqs);
   assert(vk.BindImageMemory(device, image, image_memory, 0) == VK_SUCCESS);
   assert(vk.CreateImageView(device, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R32_UINT,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   }, NULL, &image_view) == VK_SUCCESS);

   const VkImageCreateInfo xfer_color_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   assert(vk.CreateImage(device, &xfer_color_ci, NULL, &xfer_src) == VK_SUCCESS);
   vk.GetImageMemoryRequirements(device, xfer_src, &reqs);
   VkDeviceMemory xfer_src_mem = allocate_memory(&reqs);
   assert(vk.BindImageMemory(device, xfer_src, xfer_src_mem, 0) == VK_SUCCESS);

   assert(vk.CreateImage(device, &xfer_color_ci, NULL, &xfer_dst) == VK_SUCCESS);
   vk.GetImageMemoryRequirements(device, xfer_dst, &reqs);
   VkDeviceMemory xfer_dst_mem = allocate_memory(&reqs);
   assert(vk.BindImageMemory(device, xfer_dst, xfer_dst_mem, 0) == VK_SUCCESS);

   assert(vk.CreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_D32_SFLOAT,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   }, NULL, &xfer_depth) == VK_SUCCESS);
   vk.GetImageMemoryRequirements(device, xfer_depth, &reqs);
   VkDeviceMemory xfer_depth_mem = allocate_memory(&reqs);
   assert(vk.BindImageMemory(device, xfer_depth, xfer_depth_mem, 0) == VK_SUCCESS);

   assert(vk.CreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_4_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   }, NULL, &xfer_msaa) == VK_SUCCESS);
   vk.GetImageMemoryRequirements(device, xfer_msaa, &reqs);
   VkDeviceMemory xfer_msaa_mem = allocate_memory(&reqs);
   assert(vk.BindImageMemory(device, xfer_msaa, xfer_msaa_mem, 0) == VK_SUCCESS);

   assert(vk.CreateEvent(device, &(VkEventCreateInfo){
      .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
   }, NULL, &event) == VK_SUCCESS);
   assert(vk.CreateSemaphore(device, &(VkSemaphoreCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
   }, NULL, &semaphore) == VK_SUCCESS);
   assert(vk.CreateQueryPool(device, &(VkQueryPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 1,
   }, NULL, &query_pool) == VK_SUCCESS);

   passes[0] = create_render_pass(NULL);
   passes[1] = create_render_pass(&(VkSubpassDependency){
      .srcSubpass = VK_SUBPASS_EXTERNAL,
      .srcStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
   });
   passes[2] = create_render_pass(&(VkSubpassDependency){
      .dstSubpass = VK_SUBPASS_EXTERNAL,
      .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   });
   assert(vk.CreateFramebuffer(device, &(VkFramebufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = passes[0],
      .attachmentCount = 1,
      .pAttachments = &image_view,
      .width = 32,
      .height = 32,
      .layers = 1,
   }, NULL, &framebuffer) == VK_SUCCESS);

   VkDescriptorPool set_pool;
   assert(vk.CreateDescriptorPool(device, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes =
         &(VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 },
   }, NULL, &set_pool) == VK_SUCCESS);
   assert(vk.CreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &(VkDescriptorSetLayoutBinding){
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   }, NULL, &set_layout) == VK_SUCCESS);
   assert(vk.AllocateDescriptorSets(device, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   }, &set) == VK_SUCCESS);
   vk.UpdateDescriptorSets(device, 1, &(VkWriteDescriptorSet){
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
   }, NULL, &pipeline_layout) == VK_SUCCESS);
   pipeline = create_pipeline(pvr_volcanic_cdm_coalesce_spv,
                              sizeof(pvr_volcanic_cdm_coalesce_spv));
   group_barrier_pipeline =
      create_pipeline(pvr_volcanic_cdm_coalesce_group_barrier_spv,
                      sizeof(pvr_volcanic_cdm_coalesce_group_barrier_spv));

   struct pvr_device *dev = pvr_device_from_handle(device);
   real_ops = dev->ws->ops;
   struct pvr_winsys_ops spy_ops = *real_ops;
   spy_ops.compute_submit = spy_compute_submit;
   spy_ops.render_submit = spy_render_submit;
   spy_ops.null_job_submit = spy_null_job_submit;
   dev->ws->ops = &spy_ops;

   /* First, since there is a limit to what draw attribution logs. */
   test_pre_pass();
   test_pre_pass_elision();
   test_pre_pass_after_clear();
   test_pre_pass_merge_failure();
   test_pre_pass_frag_only_lanes();
   test_shader_barriers();
   test_independent();
   test_barriers();
   test_other_dependencies();
   test_semaphores();
   test_render_passes();
   test_open_job();
   test_hazards();
   test_merge_failure();
   test_transfer_to_geom();

   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);
   dev->ws->ops = real_ops;
   vk.DestroyPipeline(device, pipeline, NULL);
   vk.DestroyPipeline(device, group_barrier_pipeline, NULL);
   vk.DestroyPipelineLayout(device, pipeline_layout, NULL);
   vk.DestroyDescriptorSetLayout(device, set_layout, NULL);
   vk.DestroyDescriptorPool(device, set_pool, NULL);
   vk.DestroyFramebuffer(device, framebuffer, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(passes); i++)
      vk.DestroyRenderPass(device, passes[i], NULL);
   vk.DestroyQueryPool(device, query_pool, NULL);
   vk.DestroySemaphore(device, semaphore, NULL);
   vk.DestroyEvent(device, event, NULL);
   vk.DestroyImage(device, xfer_msaa, NULL);
   vk.FreeMemory(device, xfer_msaa_mem, NULL);
   vk.DestroyImage(device, xfer_depth, NULL);
   vk.FreeMemory(device, xfer_depth_mem, NULL);
   vk.DestroyImage(device, xfer_dst, NULL);
   vk.FreeMemory(device, xfer_dst_mem, NULL);
   vk.DestroyImage(device, xfer_src, NULL);
   vk.FreeMemory(device, xfer_src_mem, NULL);
   vk.DestroyImageView(device, image_view, NULL);
   vk.DestroyImage(device, image, NULL);
   vk.FreeMemory(device, image_memory, NULL);
   vk.DestroyBuffer(device, buffer, NULL);
   vk.FreeMemory(device, buffer_memory, NULL);
   vk.DestroyCommandPool(device, cmd_pool, NULL);
   vk.DestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   dlclose(lib);
   printf("PASS: pvr_volcanic_compute_overlap\n");
   return 0;
}
