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
#include <vulkan/vulkan.h>

#include "pvr_volcanic_cdm_coalesce_group_barrier_spv.h"
#include "pvr_volcanic_cdm_coalesce_spv.h"
#include "pvr_device.h"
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
   X(CmdCopyBuffer)                                                           \
   X(CmdDispatch)                                                             \
   X(CmdEndRenderPass)                                                        \
   X(CmdEndRendering)                                                         \
   X(CmdPipelineBarrier2)                                                     \
   X(CmdPushConstants)                                                        \
   X(CmdResetEvent)                                                           \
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
#define COMPUTE VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
#define COPY VK_PIPELINE_STAGE_2_COPY_BIT
#define FRAG VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
#define HOST VK_PIPELINE_STAGE_2_HOST_BIT
#define INDIRECT VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
#define OUTPUT VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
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
      assert(waits_for(2, 0) && waits_for(2, 1));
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
      { OUTPUT, INDIRECT, false, true },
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
      { "buffer copy", record_copy },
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

   /* Barriers in the shader still prevent any overlap. */
   reset_jobs();
   begin(0);
   dispatch_pipeline(group_barrier_pipeline);
   barrier(GLOBAL_BARRIER, ALL, ALL);
   end();
   submit(0, 1);
   assert(num_jobs == 1 && jobs[0].prevent_overlap);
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
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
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

   test_independent();
   test_barriers();
   test_other_dependencies();
   test_semaphores();
   test_render_passes();
   test_open_job();
   test_hazards();
   test_merge_failure();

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
