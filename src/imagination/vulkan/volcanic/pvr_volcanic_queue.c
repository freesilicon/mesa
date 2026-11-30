/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_private.h"
#include "pvr_winsys.h"
#include "util/macros.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_log.h"
#include "vk_queue.h"
#include "vk_sync.h"
#include "vk_util.h"

static inline enum pvr_winsys_ctx_priority
pvr_volcanic_winsys_priority(const VkQueueGlobalPriority priority)
{
   switch (priority) {
   case VK_QUEUE_GLOBAL_PRIORITY_LOW:
      return PVR_WINSYS_CTX_PRIORITY_LOW;
   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM:
   default:
      return PVR_WINSYS_CTX_PRIORITY_MEDIUM;
   }
}

VkResult pvr_volcanic_compute_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   struct pvr_volcanic_compute_ctx **ctx_out)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_winsys_compute_ctx_create_info create_info = {
      .priority = priority,
   };
   struct pvr_volcanic_compute_ctx *ctx;
   VkResult result;

   ctx = vk_zalloc(&device->vk.alloc,
                   sizeof(*ctx),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!ctx)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   ctx->device = device;

   result = pvr_bo_alloc(
      device,
      device->heaps.general_heap,
      volcanic_get_cdm_context_resume_buffer_size(dev_info),
      volcanic_get_cdm_context_resume_buffer_alignment(dev_info),
      0,
      &ctx->context_state_bo);
   if (result != VK_SUCCESS)
      goto err_free_ctx;

   result = device->ws->ops->compute_ctx_create(device->ws,
                                                &create_info,
                                                dev_info,
                                                &ctx->ws_ctx);
   if (result != VK_SUCCESS)
      goto err_free_bo;

   *ctx_out = ctx;
   return VK_SUCCESS;

err_free_bo:
   pvr_bo_free(device, ctx->context_state_bo);
err_free_ctx:
   vk_free(&device->vk.alloc, ctx);
   return result;
}

void pvr_volcanic_compute_ctx_destroy(struct pvr_volcanic_compute_ctx *ctx)
{
   if (!ctx)
      return;

   if (ctx->ws_ctx)
      ctx->device->ws->ops->compute_ctx_destroy(ctx->ws_ctx);

   if (ctx->context_state_bo)
      pvr_bo_free(ctx->device, ctx->context_state_bo);

   vk_free(&ctx->device->vk.alloc, ctx);
}

VkResult pvr_volcanic_render_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   struct pvr_volcanic_render_ctx **ctx_out)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   struct pvr_winsys_render_ctx_create_info create_info = {
      .priority = priority,
   };
   struct pvr_volcanic_render_ctx *ctx;
   VkResult result;

   ctx = vk_zalloc(&device->vk.alloc,
                   sizeof(*ctx),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!ctx)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   ctx->device = device;

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         device->ws->page_size,
                         cache_line_size,
                         0,
                         &ctx->vdm_callstack_bo);
   if (result != VK_SUCCESS)
      goto err_free_ctx;

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         ALIGN_POT(VOLCANIC_LLS_TA_STATE_BUFFER_SIZE,
                                   cache_line_size),
                         MAX2(cache_line_size,
                              (uint32_t)VOLCANIC_LLS_TA_STATE_BUFFER_ALIGNMENT),
                         0,
                         &ctx->vdm_state_bo);
   if (result != VK_SUCCESS)
      goto err_free_callstack;

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         ALIGN_POT(VOLCANIC_LLS_TA_STATE_BUFFER_SIZE,
                                   cache_line_size),
                         MAX2(cache_line_size,
                              (uint32_t)VOLCANIC_LLS_TA_STATE_BUFFER_ALIGNMENT),
                         0,
                         &ctx->geom_state_bo);
   if (result != VK_SUCCESS)
      goto err_free_vdm_state;

   create_info.vdm_callstack_addr = ctx->vdm_callstack_bo->vma->dev_addr;
   create_info.static_state.volcanic.vdm_ctx_state_base_addr =
      ctx->vdm_state_bo->vma->dev_addr.addr;
   create_info.static_state.volcanic.geom_ctx_state_base_addr =
      ctx->geom_state_bo->vma->dev_addr.addr;

   result = device->ws->ops->render_ctx_create(device->ws,
                                               &create_info,
                                               dev_info,
                                               &ctx->ws_ctx);
   if (result != VK_SUCCESS)
      goto err_free_geom_state;

   *ctx_out = ctx;
   return VK_SUCCESS;

err_free_geom_state:
   pvr_bo_free(device, ctx->geom_state_bo);
err_free_vdm_state:
   pvr_bo_free(device, ctx->vdm_state_bo);
err_free_callstack:
   pvr_bo_free(device, ctx->vdm_callstack_bo);
err_free_ctx:
   vk_free(&device->vk.alloc, ctx);
   return result;
}

void pvr_volcanic_render_ctx_destroy(struct pvr_volcanic_render_ctx *ctx)
{
   if (!ctx)
      return;

   if (ctx->ws_ctx)
      ctx->device->ws->ops->render_ctx_destroy(ctx->ws_ctx);

   if (ctx->geom_state_bo)
      pvr_bo_free(ctx->device, ctx->geom_state_bo);
   if (ctx->vdm_state_bo)
      pvr_bo_free(ctx->device, ctx->vdm_state_bo);
   if (ctx->vdm_callstack_bo)
      pvr_bo_free(ctx->device, ctx->vdm_callstack_bo);

   vk_free(&ctx->device->vk.alloc, ctx);
}

VkResult pvr_volcanic_transfer_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   struct pvr_volcanic_transfer_ctx **ctx_out)
{
   struct pvr_winsys_transfer_ctx_create_info create_info = {
      .priority = priority,
   };
   struct pvr_volcanic_transfer_ctx *ctx;
   VkResult result;

   ctx = vk_zalloc(&device->vk.alloc,
                   sizeof(*ctx),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!ctx)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   ctx->device = device;

   result = device->ws->ops->transfer_ctx_create(device->ws,
                                                 &create_info,
                                                 &ctx->ws_ctx);
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, ctx);
      return result;
   }

   *ctx_out = ctx;
   return VK_SUCCESS;
}

void pvr_volcanic_transfer_ctx_destroy(struct pvr_volcanic_transfer_ctx *ctx)
{
   if (!ctx)
      return;

   if (ctx->ws_ctx)
      ctx->device->ws->ops->transfer_ctx_destroy(ctx->ws_ctx);

   vk_free(&ctx->device->vk.alloc, ctx);
}

static void pvr_volcanic_dump_compute_stream(const struct pvr_csb *csb)
{
   list_for_each_entry (struct pvr_bo, bo, &csb->pvr_bo_list, link) {
      const uint32_t *words = bo->bo->map;
      uint32_t count;
      if (bo == csb->pvr_bo) {
         count = (const uint32_t *)csb->next - words;
      } else {
         /* Direct Volcanic kernels occupy eight dwords. A link ends each
          * preceding BO, before the unused space and the guard region.
          */
         const uint32_t limit = bo->bo->size / sizeof(*words);
         for (count = 0; count + 2 <= limit; count += 8) {
            if (pvr_csb_unpack(&words[count], CDMCTRL_KERNEL0).block_type ==
                VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_LINK)
               break;
         }
         if (count + 2 > limit) {
            fprintf(stderr, "[pvr-volcanic]   cdm_cs: missing stream link\n");
            return;
         }
         count += 2;
      }

      fprintf(stderr, "[pvr-volcanic]   cdm_cs(%udw):", count);
      for (uint32_t i = 0; i < count; ++i)
         fprintf(stderr, " %08x", words[i]);
      fprintf(stderr, "\n");
   }
}

static VkResult pvr_volcanic_submit_compute_sub_cmd(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_volcanic_compute_ctx *compute_ctx =
      (struct pvr_volcanic_compute_ctx *)queue->compute_ctx;
   struct pvr_winsys_compute_submit_info submit_info = { 0 };
   struct vk_sync *signal_sync = NULL;
   VkResult result;

   if (pvr_csb_is_empty(&sub_cmd->control_stream))
      return VK_SUCCESS;

   struct pvr_volcanic_kmd_compute_stream_info kmd_info = {
      .border_color_table_addr = device->null_state.zero_bo->vma->dev_addr,
      .cdm_ctrl_stream_base =
         pvr_csb_get_start_address(&sub_cmd->control_stream),
      .cdm_context_state_base =
         compute_ctx->context_state_bo->vma->dev_addr,
      /* Volcanic CDM: encode shared-register count in 64-dw blocks at
       * CMDCDM +0x28 (cdm_resume_pds1[..:13]) for context-switch save/restore.
       */
      .cdm_resume_pds1 =
         (sub_cmd->num_shared_regs > 0U)
            ? (DIV_ROUND_UP(sub_cmd->num_shared_regs, 64U) << 13)
            : 0U,
      .compute_cluster_mask = 0U,
      .force_linear_morton = device->volcanic.force_linear_morton,
   };

   submit_info.frame_num = device->global_queue_present_count;
   submit_info.job_num = device->global_cmd_buffer_submit_count++;
   submit_info.wait = queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE];
   submit_info.fw_stream_len = pvr_volcanic_pack_kmd_compute_stream(
      dev_info,
      &kmd_info,
      submit_info.fw_stream,
      sizeof(submit_info.fw_stream));
   submit_info.flags.prevent_all_overlap = sub_cmd->uses_barrier;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      const enum pvr_volcanic_cdm_bisect_mode bisect =
         device->volcanic.cdm_bisect;
      fprintf(stderr,
              "[pvr-volcanic] CDM submit job=%u bisect=%s cs_base=0x%" PRIx64
              " ctx_state=0x%" PRIx64 " border=0x%" PRIx64
              " fw_stream_len=%u dispatches=%u shared_regs=%u fenced_tail=%u\n",
              submit_info.job_num,
              pvr_volcanic_cdm_bisect_mode_name(bisect),
              kmd_info.cdm_ctrl_stream_base.addr,
              kmd_info.cdm_context_state_base.addr,
              kmd_info.border_color_table_addr.addr,
              submit_info.fw_stream_len,
              sub_cmd->dispatch_count,
              sub_cmd->num_shared_regs,
              sub_cmd->last_was_fence);
      const uint32_t fw_dw = submit_info.fw_stream_len / sizeof(uint32_t);
      const uint32_t *fw_words = (const uint32_t *)submit_info.fw_stream;
      fprintf(stderr, "[pvr-volcanic]   fw_stream:");
      for (uint32_t i = 0U; i < fw_dw; i++)
         fprintf(stderr, " %08x", fw_words[i]);
      fprintf(stderr, "\n");
      pvr_volcanic_dump_compute_stream(&sub_cmd->control_stream);
   }

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &signal_sync);
   if (result != VK_SUCCESS)
      return result;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM) &&
       device->compute_local_mem_spill_bo &&
       device->compute_local_mem_spill_bo->bo &&
       device->compute_local_mem_spill_bo->bo->map) {
      memset(device->compute_local_mem_spill_bo->bo->map,
             0,
             4U * 1024U * 1024U);
      __atomic_store_n(&device->compute_spill_debug_pending,
                       true,
                       __ATOMIC_RELEASE);
   }

   result = device->ws->ops->compute_submit(compute_ctx->ws_ctx,
                                            &submit_info,
                                            dev_info,
                                            signal_sync);
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, signal_sync);
      return result;
   }

   if (queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE]) {
      vk_sync_destroy(&device->vk,
                      queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE]);
      queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE] = NULL;
   }

   if (queue->last_job_signal_sync[PVR_JOB_TYPE_COMPUTE]) {
      vk_sync_destroy(&device->vk,
                      queue->last_job_signal_sync[PVR_JOB_TYPE_COMPUTE]);
   }
   queue->last_job_signal_sync[PVR_JOB_TYPE_COMPUTE] = signal_sync;

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_process_queue_waits(
   struct pvr_queue *queue,
   struct vk_sync_wait *waits,
   uint32_t wait_count)
{
   struct pvr_device *device = queue->device;
   struct vk_sync_signal next_wait_signal;
   struct vk_sync *merged_wait = NULL;
   VkResult result;

   if (wait_count == 0U)
      return VK_SUCCESS;

   STACK_ARRAY(struct vk_sync_wait, compute_waits, wait_count + 1U);
   if (!compute_waits)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint32_t count = 0U;
   if (queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE]) {
      compute_waits[count++] = (struct vk_sync_wait){
         .sync = queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE],
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      };
   }

   for (uint32_t i = 0U; i < wait_count; i++) {
      compute_waits[count++] = (struct vk_sync_wait){
         .sync = waits[i].sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = waits[i].wait_value,
      };
   }

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &merged_wait);
   if (result != VK_SUCCESS) {
      STACK_ARRAY_FINISH(compute_waits);
      return result;
   }

   next_wait_signal = (struct vk_sync_signal){
      .sync = merged_wait,
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .signal_value = 0,
   };

   result = device->ws->ops->null_job_submit(device->ws,
                                             compute_waits,
                                             count,
                                             &next_wait_signal);
   STACK_ARRAY_FINISH(compute_waits);
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, merged_wait);
      return result;
   }

   if (queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE])
      vk_sync_destroy(&device->vk, queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE]);
   queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE] = merged_wait;

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_process_event_sub_cmd(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   VkResult result;

   if (sub_cmd->event_type == PVR_EVENT_TYPE_SET ||
       sub_cmd->event_type == PVR_EVENT_TYPE_RESET) {
      struct pvr_event *event = sub_cmd->event;
      if (!event)
         return VK_SUCCESS;

      struct vk_sync_wait waits[PVR_JOB_TYPE_MAX + 1U];
      uint32_t wait_count = 0U;
      for (uint32_t j = 0U; j < PVR_JOB_TYPE_MAX; j++) {
         if (!queue->last_job_signal_sync[j])
            continue;
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->last_job_signal_sync[j],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }
      if (queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE]) {
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      struct vk_sync *signal_sync = NULL;
      result = vk_sync_create(&device->vk,
                              &device->pdevice->ws->syncobj_type,
                              0U,
                              0UL,
                              &signal_sync);
      if (result != VK_SUCCESS)
         return result;

      struct vk_sync_signal signal = {
         .sync = signal_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .signal_value = 0,
      };
      result = device->ws->ops->null_job_submit(device->ws,
                                                waits,
                                                wait_count,
                                                &signal);
      if (result != VK_SUCCESS) {
         vk_sync_destroy(&device->vk, signal_sync);
         return result;
      }

      if (event->sync)
         vk_sync_destroy(&device->vk, event->sync);
      event->sync = signal_sync;
      event->state = (sub_cmd->event_type == PVR_EVENT_TYPE_SET)
                        ? PVR_EVENT_STATE_SET_BY_DEVICE
                        : PVR_EVENT_STATE_RESET_BY_DEVICE;
      return VK_SUCCESS;
   }

   if (sub_cmd->event_type == PVR_EVENT_TYPE_WAIT &&
       sub_cmd->wait_event_count > 0U && sub_cmd->wait_events) {
      STACK_ARRAY(struct vk_sync_wait, waits, sub_cmd->wait_event_count);
      if (!waits)
         return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

      uint32_t wait_count = 0U;
      for (uint32_t i = 0U; i < sub_cmd->wait_event_count; i++) {
         struct pvr_event *event = sub_cmd->wait_events[i];
         if (!event || !event->sync)
            continue;
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = event->sync,
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }
      result = (wait_count > 0U)
                  ? pvr_volcanic_process_queue_waits(queue, waits, wait_count)
                  : VK_SUCCESS;
      STACK_ARRAY_FINISH(waits);
      return result;
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_driver_queue_submit(struct vk_queue *vk_queue,
                                                 struct vk_queue_submit *submit)
{
   struct pvr_queue *queue = container_of(vk_queue, struct pvr_queue, vk);
   struct pvr_device *device = queue->device;
   VkResult result;

   if (submit->wait_count > 0U) {
      result = pvr_volcanic_process_queue_waits(queue,
                                                submit->waits,
                                                submit->wait_count);
      if (result != VK_SUCCESS) {
         mesa_loge("pvr_volcanic_driver_queue_submit: process_queue_waits failed "
                   "(res=%d, wait_count=%u)",
                   result,
                   submit->wait_count);
         return result;
      }
   }

   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      struct pvr_volcanic_cmd_buffer *cmd_buffer =
         container_of(submit->command_buffers[i],
                      struct pvr_volcanic_cmd_buffer,
                      vk);

      list_for_each_entry (struct pvr_volcanic_sub_cmd,
                           sub_cmd,
                           &cmd_buffer->sub_cmds,
                           link) {
         if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE) {
            result = pvr_volcanic_submit_compute_sub_cmd(device, queue, sub_cmd);
            if (result != VK_SUCCESS) {
               mesa_loge("pvr_volcanic_driver_queue_submit: submit_compute failed "
                         "(res=%d, dispatches=%u, uses_barrier=%d, shared_regs=%u)",
                         result,
                         sub_cmd->dispatch_count,
                         sub_cmd->uses_barrier ? 1 : 0,
                         sub_cmd->num_shared_regs);
               return result;
            }
         } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_EVENT) {
            result = pvr_volcanic_process_event_sub_cmd(device, queue, sub_cmd);
            if (result != VK_SUCCESS) {
               mesa_loge("pvr_volcanic_driver_queue_submit: process_event failed "
                         "(res=%d)",
                         result);
               return result;
            }
         } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
                    sub_cmd->draw_count > 0U) {
            pvr_finishme(
               "Volcanic graphics sub-command recorded (%u draws, %u DCE QWs, "
               "%u PPP updates); HWRT dataset & render KMD submit pending.",
               sub_cmd->draw_count,
               sub_cmd->dce_qword_count,
               sub_cmd->ppp_state_count);
         }
      }
   }

   for (uint32_t i = 0U; i < submit->signal_count; i++) {
      struct vk_sync_wait signal_waits[PVR_JOB_TYPE_MAX + 1U];
      uint32_t wait_count = 0U;

      for (uint32_t j = 0U; j < PVR_JOB_TYPE_MAX; j++) {
         if (!queue->last_job_signal_sync[j])
            continue;

         signal_waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->last_job_signal_sync[j],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      if (queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE]) {
         signal_waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->next_job_wait_sync[PVR_JOB_TYPE_COMPUTE],
            .stage_mask = ~(VkPipelineStageFlags2)0,
            .wait_value = 0,
         };
      }

      result = device->ws->ops->null_job_submit(device->ws,
                                                signal_waits,
                                                wait_count,
                                                &submit->signals[i]);
      if (result != VK_SUCCESS) {
         mesa_loge("pvr_volcanic_driver_queue_submit: signal[%u/%u] null_job_submit "
                   "failed (res=%d, wait_count=%u, signal_value=%" PRIu64 ")",
                   i,
                   submit->signal_count,
                   result,
                   wait_count,
                   submit->signals[i].signal_value);
         return result;
      }
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_queue_init(
   struct pvr_device *device,
   struct pvr_queue *queue,
   const VkDeviceQueueCreateInfo *pCreateInfo,
   uint32_t index_in_family)
{
   struct pvr_volcanic_transfer_ctx *transfer_ctx;
   struct pvr_volcanic_compute_ctx *compute_ctx;
   struct pvr_volcanic_render_ctx *gfx_ctx;
   VkResult result;

   const VkDeviceQueueGlobalPriorityCreateInfo *gp =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);
   const VkQueueGlobalPriority global_priority =
      gp ? gp->globalPriority : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
   const enum pvr_winsys_ctx_priority ws_priority =
      pvr_volcanic_winsys_priority(global_priority);

   *queue = (struct pvr_queue){ 0 };

   result =
      vk_queue_init(&queue->vk, &device->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS)
      return result;

   if (device->ws->features.supports_threaded_submit) {
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto err_vk_queue_finish;
   }

   result = pvr_volcanic_transfer_ctx_create(device, ws_priority, &transfer_ctx);
   if (result != VK_SUCCESS)
      goto err_vk_queue_finish;

   result = pvr_volcanic_compute_ctx_create(device, ws_priority, &compute_ctx);
   if (result != VK_SUCCESS)
      goto err_transfer_ctx_destroy;

   result = pvr_volcanic_render_ctx_create(device, ws_priority, &gfx_ctx);
   if (result != VK_SUCCESS)
      goto err_compute_ctx_destroy;

   queue->device = device;
   queue->transfer_ctx = (struct pvr_transfer_ctx *)transfer_ctx;
   queue->compute_ctx = (struct pvr_compute_ctx *)compute_ctx;
   queue->gfx_ctx = (struct pvr_render_ctx *)gfx_ctx;
   queue->vk.driver_submit = pvr_volcanic_driver_queue_submit;

   return VK_SUCCESS;

err_compute_ctx_destroy:
   pvr_volcanic_compute_ctx_destroy(compute_ctx);
err_transfer_ctx_destroy:
   pvr_volcanic_transfer_ctx_destroy(transfer_ctx);
err_vk_queue_finish:
   vk_queue_finish(&queue->vk);
   return result;
}

static void pvr_volcanic_queue_finish(struct pvr_queue *queue)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(queue->next_job_wait_sync); i++) {
      if (queue->next_job_wait_sync[i])
         vk_sync_destroy(&queue->device->vk, queue->next_job_wait_sync[i]);
   }

   for (uint32_t i = 0; i < ARRAY_SIZE(queue->last_job_signal_sync); i++) {
      if (queue->last_job_signal_sync[i])
         vk_sync_destroy(&queue->device->vk, queue->last_job_signal_sync[i]);
   }

   pvr_volcanic_render_ctx_destroy((struct pvr_volcanic_render_ctx *)queue->gfx_ctx);
   pvr_volcanic_compute_ctx_destroy(
      (struct pvr_volcanic_compute_ctx *)queue->compute_ctx);
   pvr_volcanic_transfer_ctx_destroy(
      (struct pvr_volcanic_transfer_ctx *)queue->transfer_ctx);

   vk_queue_finish(&queue->vk);
}

VkResult pvr_volcanic_queues_create(struct pvr_device *device,
                                    const VkDeviceCreateInfo *pCreateInfo)
{
   const VkDeviceQueueCreateInfo *queue_create =
      &pCreateInfo->pQueueCreateInfos[0];
   VkResult result;

   assert(pCreateInfo->queueCreateInfoCount == 1);
   assert(queue_create->queueFamilyIndex == 0);
   assert(queue_create->queueCount <= PVR_MAX_QUEUES);

   device->queues = vk_alloc(&device->vk.alloc,
                             queue_create->queueCount * sizeof(*device->queues),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device->queues)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   device->queue_count = 0U;

   for (uint32_t i = 0U; i < queue_create->queueCount; i++) {
      result = pvr_volcanic_queue_init(device,
                                       &device->queues[i],
                                       queue_create,
                                       i);
      if (result != VK_SUCCESS) {
         pvr_volcanic_queues_destroy(device);
         return result;
      }
      device->queue_count++;
   }

   return VK_SUCCESS;
}

void pvr_volcanic_queues_destroy(struct pvr_device *device)
{
   for (uint32_t i = 0U; i < device->queue_count; i++)
      pvr_volcanic_queue_finish(&device->queues[i]);

   vk_free(&device->vk.alloc, device->queues);
   device->queues = NULL;
   device->queue_count = 0U;
}

static void pvr_volcanic_dump_compute_spill_bo(struct pvr_device *device)
{
   if (!device ||
       !__atomic_exchange_n(&device->compute_spill_debug_pending,
                            false,
                            __ATOMIC_ACQ_REL)) {
      return;
   }

   if (!device->compute_local_mem_spill_bo ||
       !device->compute_local_mem_spill_bo->bo ||
       !device->compute_local_mem_spill_bo->bo->map) {
      return;
   }

   const uint8_t *base =
      (const uint8_t *)device->compute_local_mem_spill_bo->bo->map;
   uint32_t nonzero_slots = 0U;
   uint32_t printed = 0U;

   for (uint32_t slot = 0U; slot < device->volcanic.wgid_spill_slots; slot++) {
      const uint32_t off = slot * device->volcanic.wgid_spill_stride;
      const uint32_t *w = (const uint32_t *)(base + off);
      if (w[0] != 0U || w[1] != 0U || w[2] != 0U) {
         nonzero_slots++;
         if (printed < 16U) {
            fprintf(stderr,
                    "[pvr-volcanic] spill[slot=%u sr9=%u sr56=%u off=0x%x]: "
                    "%08x %08x %08x\n",
                    slot,
                    slot >> 7,
                    slot & 127U,
                    off,
                    w[0],
                    w[1],
                    w[2]);
            printed++;
         }
      }
   }

   fprintf(stderr,
           "[pvr-volcanic] spill scan: nonzero_slots=%u / %u\n",
           nonzero_slots, device->volcanic.wgid_spill_slots);
}

VkResult PVR_PER_ARCH(WaitForFences)(VkDevice _device,
                                     uint32_t fenceCount,
                                     const VkFence *pFences,
                                     VkBool32 waitAll,
                                     uint64_t timeout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result =
      vk_common_WaitForFences(_device, fenceCount, pFences, waitAll, timeout);
   if (result == VK_SUCCESS && PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))
      pvr_volcanic_dump_compute_spill_bo(device);
   return result;
}

VkResult PVR_PER_ARCH(QueueWaitIdle)(VkQueue _queue)
{
   VK_FROM_HANDLE(pvr_queue, queue, _queue);
   VkResult result = vk_common_QueueWaitIdle(_queue);
   if (result == VK_SUCCESS && PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))
      pvr_volcanic_dump_compute_spill_bo(queue->device);
   return result;
}

VkResult PVR_PER_ARCH(QueueBindSparse)(VkQueue _queue,
                                       uint32_t bindInfoCount,
                                       const VkBindSparseInfo *pBindInfo,
                                       VkFence fence)
{
   (void)_queue;
   (void)bindInfoCount;
   (void)pBindInfo;
   (void)fence;
   return VK_SUCCESS;
}
