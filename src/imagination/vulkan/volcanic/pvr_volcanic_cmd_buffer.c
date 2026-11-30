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
#include "pco/pco_volcanic_isa.h"
#include "pds/pvr_pds.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_csb.h"
#include "pvr_debug.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_private.h"
#include "util/bitscan.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_log.h"

static bool pvr_volcanic_csb_buffer_extend(struct pvr_csb *csb)
{
   const uint32_t stream_link_space =
      PVR_DW_TO_BYTES(pvr_cmd_length(CDMCTRL_STREAM_LINK0) +
                      pvr_cmd_length(CDMCTRL_STREAM_LINK1));
   const uint32_t stream_reserved_space =
      stream_link_space + VOLCANIC_CDMCTRL_GUARD_SIZE_DEFAULT;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&csb->device->pdevice->dev_info);
   /* Keep short streams small. Amortize links once a compute stream grows. */
   const uint32_t bo_size =
      csb->pvr_bo && csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE
         ? 16U * 1024U
         : PVR_CMD_BUFFER_CSB_BO_SIZE;
   size_t current_state_update_size = 0;
   struct pvr_bo *pvr_bo;
   VkResult result;

   result = pvr_bo_alloc(csb->device,
                         csb->device->heaps.general_heap,
                         bo_size,
                         cache_line_size,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                         &pvr_bo);
   if (result != VK_SUCCESS) {
      vk_error(csb->device, result);
      csb->status = result;
      return false;
   }

   if (csb->pvr_bo) {
      void *new_buffer = pvr_bo->bo->map;

      if (csb->relocation_mark && csb->next >= csb->relocation_mark) {
         current_state_update_size =
            (uint8_t *)csb->next - (uint8_t *)csb->relocation_mark;
         memcpy(new_buffer, csb->relocation_mark, current_state_update_size);
         csb->next = csb->relocation_mark;
      }

#if MESA_DEBUG
      if (csb->relocation_mark_status == PVR_CSB_RELOCATION_MARK_SET)
         csb->relocation_mark_status = PVR_CSB_RELOCATION_MARK_SET_AND_CONSUMED;
#endif

      csb->end = (uint8_t *)csb->end + stream_link_space;
      assert((uint8_t *)csb->next + stream_link_space <= (uint8_t *)csb->end);

      if (csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE) {
         uint32_t link_dwords[2];
         pvr_volcanic_pack_cdm_stream_link(pvr_bo->vma->dev_addr, link_dwords);
         memcpy(csb->next, link_dwords, sizeof(link_dwords));
         csb->next = (uint8_t *)csb->next + sizeof(link_dwords);
      } else {
         /* Volcanic DCE component streams are linked via the resident Handle
          * Buffer rather than inline VDMCTRL_STREAM_LINK words.
          */
         uint64_t barrier = pvr_volcanic_pack_dce_barrier();
         memcpy(csb->next, &barrier, sizeof(barrier));
         csb->next = (uint8_t *)csb->next + sizeof(barrier);
      }
   }

   csb->pvr_bo = pvr_bo;
   csb->start = pvr_bo->bo->map;
   csb->end = (uint8_t *)csb->start + pvr_bo->bo->size - stream_reserved_space;
   csb->next = (uint8_t *)csb->start + current_state_update_size;

   list_addtail(&pvr_bo->link, &csb->pvr_bo_list);

   return true;
}

void *PVR_PER_ARCH(csb_alloc_dwords)(struct pvr_csb *csb, uint32_t num_dwords)
{
   const uint32_t required_space = PVR_DW_TO_BYTES(num_dwords);
   void *p;

   if (csb->status != VK_SUCCESS)
      return NULL;

   if (csb->stream_type == PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED) {
      p = util_dynarray_grow_bytes(&csb->deferred_cs_mem, 1, required_space);
      if (!p)
         csb->status = vk_error(csb->device, VK_ERROR_OUT_OF_HOST_MEMORY);

      return p;
   }

   if ((uint8_t *)csb->next + required_space > (uint8_t *)csb->end) {
      if (!pvr_volcanic_csb_buffer_extend(csb))
         return NULL;
   }

   p = csb->next;
   csb->next = (uint8_t *)csb->next + required_space;
   assert(csb->next <= csb->end);

   return p;
}

VkResult PVR_PER_ARCH(csb_copy)(struct pvr_csb *csb_dst,
                                struct pvr_csb *csb_src)
{
   const uint32_t size = csb_src->deferred_cs_mem.size;
   void *dst;

   if (size == 0U)
      return VK_SUCCESS;

   dst = PVR_PER_ARCH(csb_alloc_dwords)(csb_dst, size / sizeof(uint32_t));
   if (!dst)
      return csb_dst->status;

   memcpy(dst, csb_src->deferred_cs_mem.data, size);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(csb_emit_link)(struct pvr_csb *csb,
                                 pvr_dev_addr_t addr,
                                 bool ret)
{
   assert(csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE && !ret);

   pvr_csb_set_relocation_mark(csb);

   pvr_csb_emit (csb, CDMCTRL_STREAM_LINK0, link) {
      link.link_addrmsb = addr;
   }

   pvr_csb_emit (csb, CDMCTRL_STREAM_LINK1, link) {
      link.link_addrlsb = addr;
   }

   pvr_csb_clear_relocation_mark(csb);
}

VkResult PVR_PER_ARCH(csb_emit_return)(struct pvr_csb *csb)
{
   /* Volcanic DCE links secondary streams via the resident Handle Buffer; no
    * inline return opcode is emitted inside component streams.
    */
   return pvr_csb_get_status(csb);
}

static VkResult pvr_volcanic_terminate_compute(struct pvr_csb *csb,
                                               bool already_fenced)
{
   const struct pvr_pds_upload *fence =
      &csb->device->pds_compute_fence_program;

   /* On Volcanic DXT-48-1536, block_type=2 (0x80000000) is STREAM_RETURN
    * (pops from CDM Stack State CR 0x0598), NOT STREAM_TERMINATE. Primary
    * CDM streams emit a non-terminating PDS fence block (block_type=3,
    * event_object_present=0, usc_common_shared=0) immediately followed by
    * an 8-dword COMPUTE_KERNEL_EXT (block_type=3) + BIT(28)
    * dealloc-fence-and-terminate block.
    */
   assert(fence->pvr_bo != NULL);

   const struct pvr_pds_upload *usc_drain = &csb->device->nop_program.pds;
   const bool emit_usc_drain = !already_fenced && usc_drain->pvr_bo;
   const pvr_dev_addr_t fence_data = PVR_DEV_ADDR(fence->data_offset);
   const pvr_dev_addr_t fence_code = PVR_DEV_ADDR(fence->code_offset);
   const uint32_t fence_data_chunks = DIV_ROUND_UP(fence->data_size, 4U);
   const enum pvr_volcanic_cdm_bisect_mode bisect =
      csb->device->volcanic.cdm_bisect;
   const bool append_8000 =
      (bisect == PVR_VOLCANIC_CDM_BISECT_TERM_8000 ||
       bisect == PVR_VOLCANIC_CDM_BISECT_FULL_8000);
   const uint32_t term_dw =
      8U * (1U + !already_fenced + emit_usc_drain) + append_8000;

   pvr_csb_set_relocation_mark(csb);
   uint32_t *dwords = pvr_arch_csb_alloc_dwords(csb, term_dw);
   if (dwords) {
      uint32_t *p = dwords;
      if (emit_usc_drain) {
         pvr_volcanic_pack_cdm_usc_drain_kernel(
            PVR_DEV_ADDR(usc_drain->data_offset),
            PVR_DEV_ADDR(usc_drain->code_offset),
            DIV_ROUND_UP(usc_drain->data_size, 4U),
            p);
         p += 8U;
      }
      if (!already_fenced) {
         pvr_volcanic_pack_cdm_fence_kernel(fence_data,
                                            fence_code,
                                            fence_data_chunks,
                                            p);
         p += 8U;
      }
      pvr_volcanic_pack_cdm_terminate_kernel(fence_data,
                                             fence_code,
                                             fence_data_chunks,
                                             p);
      p += 8U;
      if (append_8000)
         *p = pvr_volcanic_pack_cdm_terminate();
   }
   pvr_csb_clear_relocation_mark(csb);
   return pvr_csb_get_status(csb);
}

VkResult PVR_PER_ARCH(csb_emit_terminate)(struct pvr_csb *csb)
{
   if (csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE)
      return pvr_volcanic_terminate_compute(csb, false);

   /* Graphics DCE terminate is emitted via DCE_PPP_STATE_UPDATE(word_count=3)
    * referencing a 3-dword PPP terminate packet in end_sub_cmd.
    */
   uint64_t *qw = pvr_arch_csb_alloc_dwords(csb, 2U);
   if (qw)
      *qw = pvr_volcanic_pack_dce_barrier();

   return pvr_csb_get_status(csb);
}

static struct pvr_bo *pvr_volcanic_cmd_alloc_transient_bo(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   size_t size,
   uint64_t alignment,
   const void *init_data)
{
   struct pvr_bo *bo = NULL;
   VkResult result;

   result = pvr_bo_alloc(cmd_buffer->device,
                         cmd_buffer->device->heaps.general_heap,
                         MAX2(size, 64U),
                         MAX2(alignment, 16U),
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                         &bo);
   if (result != VK_SUCCESS) {
      cmd_buffer->status = result;
      return NULL;
   }

   if (init_data && size > 0U)
      memcpy(bo->bo->map, init_data, size);
   else
      memset(bo->bo->map, 0, MAX2(size, 64U));

   list_addtail(&bo->link, &cmd_buffer->bo_list);
   return bo;
}

static void pvr_volcanic_cmd_buffer_reset_state(
   struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   list_for_each_entry_safe (struct pvr_volcanic_sub_cmd,
                             sub_cmd,
                             &cmd_buffer->sub_cmds,
                             link) {
      if (sub_cmd->control_stream.stream_type != PVR_CMD_STREAM_TYPE_INVALID)
         pvr_csb_finish(&sub_cmd->control_stream);
      if (sub_cmd->dce_handle_bo)
         pvr_bo_free(cmd_buffer->device, sub_cmd->dce_handle_bo);
      if (sub_cmd->wait_events)
         vk_free(&cmd_buffer->vk.pool->alloc, sub_cmd->wait_events);
      list_del(&sub_cmd->link);
      vk_free(&cmd_buffer->vk.pool->alloc, sub_cmd);
   }

   list_for_each_entry_safe (struct pvr_bo, pvr_bo, &cmd_buffer->bo_list, link) {
      list_del(&pvr_bo->link);
      pvr_bo_free(cmd_buffer->device, pvr_bo);
   }

   list_for_each_entry_safe (struct pvr_suballoc_bo,
                             suballoc_bo,
                             &cmd_buffer->suballoc_bo_list,
                             link) {
      list_del(&suballoc_bo->link);
      pvr_bo_suballoc_free(suballoc_bo);
   }

   memset(cmd_buffer->shared_load_code_offsets,
          0,
          sizeof(cmd_buffer->shared_load_code_offsets));
   cmd_buffer->shared_regs_upload = (struct pvr_volcanic_upload_chunk){ 0 };
   cmd_buffer->shared_pds_upload = (struct pvr_volcanic_upload_chunk){ 0 };
   cmd_buffer->current_sub_cmd = NULL;
   cmd_buffer->compute_pipeline = NULL;
   cmd_buffer->gfx_pipeline = NULL;
   cmd_buffer->render_pass = NULL;
   cmd_buffer->framebuffer = NULL;
   cmd_buffer->in_render_pass = false;
   memset(cmd_buffer->compute_desc_sets,
          0,
          sizeof(cmd_buffer->compute_desc_sets));
   memset(cmd_buffer->gfx_desc_sets, 0, sizeof(cmd_buffer->gfx_desc_sets));
   cmd_buffer->viewport_set = false;
   cmd_buffer->scissor_set = false;
   cmd_buffer->index_buffer_va = PVR_DEV_ADDR_INVALID;
   cmd_buffer->index_buffer_size = 0U;
   cmd_buffer->index_type = VOLCANIC_DCE_INDEX_TYPE_UINT16;
   cmd_buffer->push_constants_size = 0U;
   cmd_buffer->status = VK_SUCCESS;
}

static void pvr_volcanic_cmd_buffer_reset(struct vk_command_buffer *vk_cmd_buf,
                                          VkCommandBufferResetFlags flags)
{
   struct pvr_volcanic_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buf, struct pvr_volcanic_cmd_buffer, vk);

   vk_command_buffer_reset(&cmd_buffer->vk);
   pvr_volcanic_cmd_buffer_reset_state(cmd_buffer);
   (void)flags;
}

static void pvr_volcanic_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd_buf)
{
   struct pvr_volcanic_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buf, struct pvr_volcanic_cmd_buffer, vk);

   pvr_volcanic_cmd_buffer_reset_state(cmd_buffer);
   vk_command_buffer_finish(&cmd_buffer->vk);
   vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer);
}

static const struct vk_command_buffer_ops pvr_volcanic_cmd_buffer_ops = {
   .reset = pvr_volcanic_cmd_buffer_reset,
   .destroy = pvr_volcanic_cmd_buffer_destroy,
};

static void pvr_volcanic_emit_cdm_fence(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd);

static VkResult pvr_volcanic_cmd_buffer_end_sub_cmd(
   struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   struct pvr_volcanic_sub_cmd *sub_cmd = cmd_buffer->current_sub_cmd;
   VkResult result = VK_SUCCESS;

   if (!sub_cmd)
      return VK_SUCCESS;

   if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
       !pvr_csb_is_empty(&sub_cmd->control_stream) &&
       !sub_cmd->cdm_terminated) {
      const bool legacy = cmd_buffer->device->volcanic.cdm_fence_mode ==
                          PVR_VOLCANIC_CDM_FENCE_LEGACY;
      /* The full termination sequence also satisfies a deferred barrier. */
      if (legacy && sub_cmd->barrier_pending)
         pvr_volcanic_emit_cdm_fence(cmd_buffer, sub_cmd);

      result = cmd_buffer->status;
      if (result == VK_SUCCESS) {
         /* Reuse an explicit trailing barrier's DOUTC fence. */
         const bool reuse_fence = legacy && sub_cmd->last_was_fence &&
            cmd_buffer->device->volcanic.cdm_bisect == PVR_VOLCANIC_CDM_BISECT_FULL &&
            !cmd_buffer->device->volcanic.keep_pds_fence;
         result = pvr_volcanic_terminate_compute(&sub_cmd->control_stream, reuse_fence);
         if (result != VK_SUCCESS)
            cmd_buffer->status = result;
         else
            sub_cmd->cdm_terminated = true;
      }
   } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
              !pvr_csb_is_empty(&sub_cmd->control_stream)) {
      uint32_t term_ppp[3] = { 0 };
      pvr_volcanic_pack_ppp_terminate(MAX2(sub_cmd->fb_width, 1U),
                                      MAX2(sub_cmd->fb_height, 1U),
                                      term_ppp);

      struct pvr_bo *term_bo =
         pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                             sizeof(term_ppp),
                                             16U,
                                             term_ppp);
      if (term_bo) {
         uint64_t *qw = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 2U);
         if (qw) {
            *qw = pvr_volcanic_pack_dce_ppp_state_update(term_bo->vma->dev_addr,
                                                         3U);
            sub_cmd->dce_qword_count++;
         }
      }

      /* Populate top-level Volcanic DCE Handle Buffer entry. */
      const pvr_dev_addr_t stream_addr =
         pvr_csb_get_start_address(&sub_cmd->control_stream);
      uint64_t handle_entry =
         pvr_volcanic_pack_dce_handle_entry(stream_addr,
                                            sub_cmd->dce_qword_count);
      result = pvr_bo_alloc(cmd_buffer->device,
                            cmd_buffer->device->heaps.general_heap,
                            64U,
                            16U,
                            PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                            &sub_cmd->dce_handle_bo);
      if (result == VK_SUCCESS) {
         memcpy(sub_cmd->dce_handle_bo->bo->map,
                &handle_entry,
                sizeof(handle_entry));
      } else {
         cmd_buffer->status = result;
      }
   }

   cmd_buffer->current_sub_cmd = NULL;
   return result;
}

static struct pvr_volcanic_sub_cmd *pvr_volcanic_cmd_buffer_start_sub_cmd(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   enum pvr_sub_cmd_type type)
{
   struct pvr_volcanic_sub_cmd *sub_cmd;

   if (type != PVR_SUB_CMD_TYPE_EVENT &&
       cmd_buffer->current_sub_cmd &&
       cmd_buffer->current_sub_cmd->type == type) {
      return cmd_buffer->current_sub_cmd;
   }

   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);

   sub_cmd = vk_zalloc(&cmd_buffer->vk.pool->alloc,
                       sizeof(*sub_cmd),
                       8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!sub_cmd) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }

   sub_cmd->type = type;
   if (type == PVR_SUB_CMD_TYPE_COMPUTE) {
      pvr_csb_init(cmd_buffer->device,
                   PVR_CMD_STREAM_TYPE_COMPUTE,
                   &sub_cmd->control_stream);
   } else if (type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      pvr_csb_init(cmd_buffer->device,
                   PVR_CMD_STREAM_TYPE_GRAPHICS,
                   &sub_cmd->control_stream);
   }

   list_addtail(&sub_cmd->link, &cmd_buffer->sub_cmds);
   cmd_buffer->current_sub_cmd = sub_cmd;
   return sub_cmd;
}

VkResult PVR_PER_ARCH(AllocateCommandBuffers)(
   VkDevice _device,
   const VkCommandBufferAllocateInfo *pAllocateInfo,
   VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(vk_command_pool, pool, pAllocateInfo->commandPool);
   VkResult result = VK_SUCCESS;
   uint32_t i;

   for (i = 0; i < pAllocateInfo->commandBufferCount; i++) {
      struct pvr_volcanic_cmd_buffer *cmd_buffer;

      cmd_buffer = vk_zalloc(&pool->alloc,
                             sizeof(*cmd_buffer),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!cmd_buffer) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free;
      }

      result = vk_command_buffer_init(pool,
                                      &cmd_buffer->vk,
                                      &pvr_volcanic_cmd_buffer_ops,
                                      pAllocateInfo->level);
      if (result != VK_SUCCESS) {
         vk_free(&pool->alloc, cmd_buffer);
         goto err_free;
      }

      cmd_buffer->device = device;
      cmd_buffer->status = VK_SUCCESS;
      list_inithead(&cmd_buffer->sub_cmds);
      list_inithead(&cmd_buffer->bo_list);
      list_inithead(&cmd_buffer->suballoc_bo_list);

      pCommandBuffers[i] = pvr_volcanic_cmd_buffer_to_handle(cmd_buffer);
   }

   return VK_SUCCESS;

err_free:
   while (i--) {
      VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, pCommandBuffers[i]);
      pvr_volcanic_cmd_buffer_destroy(&cmd_buffer->vk);
      pCommandBuffers[i] = VK_NULL_HANDLE;
   }

   return result;
}

VkResult PVR_PER_ARCH(BeginCommandBuffer)(
   VkCommandBuffer commandBuffer,
   const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   pvr_volcanic_cmd_buffer_reset_state(cmd_buffer);
   cmd_buffer->usage_flags = pBeginInfo->flags;

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(EndCommandBuffer)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);

   return cmd_buffer->status;
}

void PVR_PER_ARCH(CmdBindPipeline)(VkCommandBuffer commandBuffer,
                                   VkPipelineBindPoint pipelineBindPoint,
                                   VkPipeline _pipeline)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, _pipeline);

   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
      cmd_buffer->compute_pipeline = pipeline;
   else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
      cmd_buffer->gfx_pipeline = pipeline;
}

void PVR_PER_ARCH(CmdBindDescriptorSets2KHR)(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   const struct pvr_descriptor_set **dst_sets = NULL;
   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      dst_sets = cmd_buffer->compute_desc_sets;
   else
      dst_sets = cmd_buffer->gfx_desc_sets;

   for (uint32_t i = 0U; i < pBindDescriptorSetsInfo->descriptorSetCount; i++) {
      uint32_t set_idx = pBindDescriptorSetsInfo->firstSet + i;
      if (set_idx >= PVR_MAX_DESCRIPTOR_SETS)
         continue;
      VK_FROM_HANDLE(pvr_descriptor_set,
                     set,
                     pBindDescriptorSetsInfo->pDescriptorSets[i]);
      dst_sets[set_idx] = set;
   }
}

void PVR_PER_ARCH(CmdPushConstants2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   if (pPushConstantsInfo->offset + pPushConstantsInfo->size <=
       sizeof(cmd_buffer->push_constants)) {
      memcpy(cmd_buffer->push_constants + pPushConstantsInfo->offset,
             pPushConstantsInfo->pValues,
             pPushConstantsInfo->size);
      cmd_buffer->push_constants_size =
         MAX2(cmd_buffer->push_constants_size,
              pPushConstantsInfo->offset + pPushConstantsInfo->size);
   }
}

void PVR_PER_ARCH(CmdSetViewport)(VkCommandBuffer commandBuffer,
                                  uint32_t firstViewport,
                                  uint32_t viewportCount,
                                  const VkViewport *pViewports)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   if (firstViewport == 0U && viewportCount > 0U && pViewports) {
      cmd_buffer->viewport = pViewports[0];
      cmd_buffer->viewport_set = true;
   }
}

void PVR_PER_ARCH(CmdSetScissor)(VkCommandBuffer commandBuffer,
                                 uint32_t firstScissor,
                                 uint32_t scissorCount,
                                 const VkRect2D *pScissors)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   if (firstScissor == 0U && scissorCount > 0U && pScissors) {
      cmd_buffer->scissor = pScissors[0];
      cmd_buffer->scissor_set = true;
   }
}

void PVR_PER_ARCH(CmdBindVertexBuffers2)(VkCommandBuffer commandBuffer,
                                         uint32_t firstBinding,
                                         uint32_t bindingCount,
                                         const VkBuffer *pBuffers,
                                         const VkDeviceSize *pOffsets,
                                         const VkDeviceSize *pSizes,
                                         const VkDeviceSize *pStrides)
{
   (void)commandBuffer;
   (void)firstBinding;
   (void)bindingCount;
   (void)pBuffers;
   (void)pOffsets;
   (void)pSizes;
   (void)pStrides;
}

void PVR_PER_ARCH(CmdBindIndexBuffer2)(VkCommandBuffer commandBuffer,
                                       VkBuffer _buffer,
                                       VkDeviceSize offset,
                                       VkDeviceSize size,
                                       VkIndexType indexType)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);

   if (!buffer) {
      cmd_buffer->index_buffer_va = PVR_DEV_ADDR_INVALID;
      cmd_buffer->index_buffer_size = 0U;
      return;
   }

   cmd_buffer->index_buffer_va = PVR_DEV_ADDR_OFFSET(buffer->dev_addr, offset);
   cmd_buffer->index_buffer_size =
      (uint32_t)vk_buffer_range(&buffer->vk, offset, size);
   switch (indexType) {
   case VK_INDEX_TYPE_UINT32:
      cmd_buffer->index_type = VOLCANIC_DCE_INDEX_TYPE_UINT32;
      break;
   case VK_INDEX_TYPE_UINT8_KHR:
      cmd_buffer->index_type = VOLCANIC_DCE_INDEX_TYPE_UINT8;
      break;
   case VK_INDEX_TYPE_UINT16:
   default:
      cmd_buffer->index_type = VOLCANIC_DCE_INDEX_TYPE_UINT16;
      break;
   }
}

static bool pvr_volcanic_can_fuse_dispatch_fence(const struct pvr_device *device)
{
   return device->volcanic.cdm_bisect == PVR_VOLCANIC_CDM_BISECT_FULL &&
          !device->volcanic.keep_pds_fence &&
          device->pds_compute_fence_program.pvr_bo &&
          device->nop_program.pds.pvr_bo;
}

static void pvr_volcanic_pack_usc_drain(const struct pvr_device *device,
                                       uint32_t *dwords)
{
   const struct pvr_pds_upload *drain = &device->nop_program.pds;
   pvr_volcanic_pack_cdm_usc_drain_kernel(PVR_DEV_ADDR(drain->data_offset),
                                         PVR_DEV_ADDR(drain->code_offset),
                                         DIV_ROUND_UP(drain->data_size, 4U),
                                         dwords);
}

static void pvr_volcanic_emit_cdm_fence_with_dependency(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   bool wait_on_usc)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_pds_upload *fence = &device->pds_compute_fence_program;
   if (!sub_cmd || sub_cmd->type != PVR_SUB_CMD_TYPE_COMPUTE ||
       sub_cmd->dispatch_count == 0U || sub_cmd->last_was_fence ||
       !fence->pvr_bo)
      return;

   /* Tier 1 moves the wait on prior USC waves to the DOUTC kick. */
   const bool emit_usc_drain = !wait_on_usc && device->nop_program.pds.pvr_bo;
   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint32_t *p = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream,
                                           emit_usc_drain ? 16U : 8U);
   if (p) {
      if (emit_usc_drain) {
         pvr_volcanic_pack_usc_drain(device, p);
         p += 8U;
      }
      pvr_volcanic_pack_cdm_fence_kernel_dep(
         PVR_DEV_ADDR(fence->data_offset),
         PVR_DEV_ADDR(fence->code_offset),
         DIV_ROUND_UP(fence->data_size, 4U),
         wait_on_usc ? VOLCANIC_CDMCTRL_SD_TYPE_USC : VOLCANIC_CDMCTRL_SD_TYPE_PDS,
         p);
      sub_cmd->last_was_fence = true;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   sub_cmd->barrier_pending = false;
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
}

static void pvr_volcanic_emit_cdm_fence(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   pvr_volcanic_emit_cdm_fence_with_dependency(cmd_buffer, sub_cmd, false);
}

void PVR_PER_ARCH(CmdPipelineBarrier2)(
   VkCommandBuffer commandBuffer,
   const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   const struct pvr_device *device = cmd_buffer->device;
   const enum pvr_volcanic_cdm_fence_mode mode = device->volcanic.cdm_fence_mode;
   struct pvr_volcanic_sub_cmd *sub_cmd = cmd_buffer->current_sub_cmd;

   (void)pDependencyInfo;
   if (sub_cmd) {
      sub_cmd->uses_barrier = true;
      if (device->volcanic.split_barrier_subcmd) {
         pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);
      } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
                 (mode >= PVR_VOLCANIC_CDM_FENCE_TIER2A ||
                  (mode == PVR_VOLCANIC_CDM_FENCE_LEGACY &&
                   pvr_volcanic_can_fuse_dispatch_fence(device)))) {
         /* The next shared load can consume this dependency. Otherwise
          * materialize the standalone fence before the next dispatch or end.
          */
         sub_cmd->barrier_pending = sub_cmd->dispatch_count > 0U &&
                                    !sub_cmd->last_was_fence;
      } else {
         pvr_volcanic_emit_cdm_fence_with_dependency(
            cmd_buffer, sub_cmd, mode == PVR_VOLCANIC_CDM_FENCE_TIER1);
      }
   }
}

void PVR_PER_ARCH(CmdSetEvent2)(VkCommandBuffer commandBuffer,
                                VkEvent _event,
                                const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_event, event, _event);

   (void)pDependencyInfo;
   if (!event)
      return;

   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (!sub_cmd)
      return;

   sub_cmd->event_type = PVR_EVENT_TYPE_SET;
   sub_cmd->event = event;
   cmd_buffer->current_sub_cmd = NULL;
}

void PVR_PER_ARCH(CmdResetEvent2)(VkCommandBuffer commandBuffer,
                                  VkEvent _event,
                                  VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_event, event, _event);

   (void)stageMask;
   if (!event)
      return;

   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (!sub_cmd)
      return;

   sub_cmd->event_type = PVR_EVENT_TYPE_RESET;
   sub_cmd->event = event;
   cmd_buffer->current_sub_cmd = NULL;
}

void PVR_PER_ARCH(CmdWaitEvents2)(VkCommandBuffer commandBuffer,
                                  uint32_t eventCount,
                                  const VkEvent *pEvents,
                                  const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   (void)pDependencyInfos;
   if (eventCount == 0U || !pEvents)
      return;

   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (!sub_cmd)
      return;

   sub_cmd->wait_events = vk_alloc(&cmd_buffer->vk.pool->alloc,
                                   eventCount * sizeof(*sub_cmd->wait_events),
                                   8,
                                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!sub_cmd->wait_events) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      cmd_buffer->current_sub_cmd = NULL;
      return;
   }

   for (uint32_t i = 0U; i < eventCount; i++)
      sub_cmd->wait_events[i] = pvr_event_from_handle(pEvents[i]);

   sub_cmd->event_type = PVR_EVENT_TYPE_WAIT;
   sub_cmd->wait_event_count = eventCount;
   cmd_buffer->current_sub_cmd = NULL;
}

void PVR_PER_ARCH(CmdResetQueryPool)(VkCommandBuffer commandBuffer,
                                     VkQueryPool queryPool,
                                     uint32_t firstQuery,
                                     uint32_t queryCount)
{
   (void)commandBuffer;
   (void)queryPool;
   (void)firstQuery;
   (void)queryCount;
}

void PVR_PER_ARCH(CmdWriteTimestamp2)(VkCommandBuffer commandBuffer,
                                      VkPipelineStageFlags2 stage,
                                      VkQueryPool queryPool,
                                      uint32_t query)
{
   (void)commandBuffer;
   (void)stage;
   (void)queryPool;
   (void)query;
}

static void *
pvr_volcanic_alloc_upload(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                          struct pvr_volcanic_upload_chunk *chunk,
                          struct pvr_suballocator *allocator,
                          uint32_t size,
                          pvr_dev_addr_t *addr)
{
   const uint32_t align =
      MAX2(16U, pvr_get_slc_cache_line_size(&cmd_buffer->device->pdevice->dev_info));
   const uint32_t aligned_size = ALIGN_POT(size, align);
   if (!chunk->bo || aligned_size > chunk->bo->size - chunk->next_offset) {
      /* Retain every chunk until reset, including those no longer current. */
      struct pvr_suballoc_bo *bo;
      VkResult result =
         pvr_bo_suballoc(allocator, MAX2(4096U, aligned_size), align, false, &bo);
      if (result != VK_SUCCESS) {
         cmd_buffer->status = result;
         return NULL;
      }

      list_addtail(&bo->link, &cmd_buffer->suballoc_bo_list);
      *chunk = (struct pvr_volcanic_upload_chunk){ .bo = bo };
   }

   const uint32_t offset = chunk->next_offset;
   chunk->next_offset += aligned_size;
   *addr = PVR_DEV_ADDR_OFFSET(chunk->bo->dev_addr, offset);
   return (uint8_t *)pvr_bo_suballoc_get_map_addr(chunk->bo) + offset;
}

static uint32_t *
pvr_volcanic_alloc_shared_regs(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                              uint32_t count,
                              pvr_dev_addr_t *addr)
{
   return pvr_volcanic_alloc_upload(cmd_buffer,
                                    &cmd_buffer->shared_regs_upload,
                                    &cmd_buffer->device->suballoc_general,
                                    count * sizeof(uint32_t),
                                    addr);
}

static void pvr_volcanic_clear_shared_gap(uint32_t *image,
                                         uint32_t *initialized,
                                         uint32_t start,
                                         uint32_t count)
{
   /* Establish the prefix through this write, even for overlapping ranges. */
   if (*initialized < start)
      memset(image + *initialized, 0, (start - *initialized) * sizeof(*image));
   *initialized = MAX2(*initialized, start + count);
}

static VkResult pvr_volcanic_emit_compute_shared_load(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   const struct pvr_volcanic_pipeline *pipeline,
   uint32_t groupCountX,
   uint32_t groupCountY,
   uint32_t groupCountZ,
   bool *emitted_shared_load)
{
   struct pvr_device *device = cmd_buffer->device;
   const enum pvr_volcanic_cdm_fence_mode mode = device->volcanic.cdm_fence_mode;
   *emitted_shared_load = false;
   /* Two 64-dword DOUTD bursts cover the compute shared-register file. */
   uint32_t code_buf[3] = { 0 };
   uint32_t data_buf[8] = { 0 };

   const bool need_spill_sh =
      pipeline->compute.has_workgroup_id &&
      device->compute_local_mem_spill_bo != NULL;
   const bool need_push_consts =
      pipeline->compute.push_consts_range.count > 0U;
   const bool need_num_wgs =
      pipeline->compute.num_workgroups_range.count > 0U;
   const bool need_global_shmem =
      pipeline->compute.global_shmem && pipeline->compute.shared_size > 0U;
   const bool need_const_pool = pipeline->compute.const_pool_count > 0U;

   if (pipeline->compute.desc_set_used_mask == 0U && !need_spill_sh &&
       !need_push_consts && !need_num_wgs && !need_global_shmem &&
       !need_const_pool)
      return VK_SUCCESS;

   uint32_t bound_sets = 0U;
   u_foreach_bit(s, pipeline->compute.desc_set_used_mask) {
      if (cmd_buffer->compute_desc_sets[s])
         bound_sets |= BITFIELD_BIT(s);
   }

   if (bound_sets == 0U && !need_spill_sh && !need_push_consts &&
       !need_num_wgs && !need_global_shmem && !need_const_pool) {
      if (mode <= PVR_VOLCANIC_CDM_FENCE_TIER1) {
         pvr_volcanic_emit_cdm_fence_with_dependency(
            cmd_buffer, sub_cmd, mode == PVR_VOLCANIC_CDM_FENCE_TIER1);
      }
      return cmd_buffer->status;
   }

   /* Pack the dispatch state into one contiguous DOUTD source. */
   uint32_t sh_dwords = pipeline->compute.usc_shareds;
   if (need_spill_sh)
      sh_dwords = MAX2(sh_dwords, 8U);
   if (need_const_pool) {
      sh_dwords = MAX2(sh_dwords,
                       pipeline->compute.const_pool_sh_start +
                          pipeline->compute.const_pool_count);
   }
   if (sh_dwords == 0U || sh_dwords > 128U) {
      cmd_buffer->status = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      return cmd_buffer->status;
   }

   pvr_dev_addr_t sh_addr;
   uint32_t *sh_img = pvr_volcanic_alloc_shared_regs(cmd_buffer, sh_dwords, &sh_addr);
   if (!sh_img)
      return cmd_buffer->status;
   uint32_t initialized = 0;

   if (need_spill_sh) {
      pvr_volcanic_clear_shared_gap(sh_img, &initialized, 4U, 4U);
      const uint64_t spill_va =
         device->compute_local_mem_spill_bo->vma->dev_addr.addr;
      sh_img[4] = (uint32_t)(spill_va & 0xffffffffULL);
      sh_img[5] = (uint32_t)(spill_va >> 32);
      sh_img[6] = device->volcanic.wgid_spill_stride;
      sh_img[7] = 0x00000000U;
   }

   if (need_global_shmem) {
      const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
      const uint32_t num_clusters =
         MAX2(PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 6U), 6U);
      /* Volcanic global_shmem indexes workgroups by SR[9] * 128 + SR[56]
       * (cluster_id * 128 + per-WG local_addr_inst), matching coeff_usc spill.
       * Reuse a single device-wide BO across serialized CDM dispatches so
       * multi-hundred-dispatch compute workloads do not allocate a fresh
       * multi-MiB GEM BO on every vkCmdDispatch.
       */
      const uint32_t concurrent_wgs = num_clusters * 128U;
      const size_t shmem_total =
         (size_t)concurrent_wgs * ALIGN_POT(pipeline->compute.shared_size, 16U);
      struct pvr_bo *shmem_bo = NULL;

      simple_mtx_lock(&device->rs_mtx);
      if (!device->compute_global_shmem_bo) {
         const size_t alloc_size =
            MAX2(shmem_total, (size_t)concurrent_wgs * (32U * 1024U));
         VkResult alloc_res = pvr_bo_alloc(device,
                                           device->heaps.general_heap,
                                           alloc_size,
                                           128U,
                                           0,
                                           &device->compute_global_shmem_bo);
         if (alloc_res == VK_SUCCESS)
            device->compute_global_shmem_size = alloc_size;
      }
      if (device->compute_global_shmem_bo &&
          shmem_total <= device->compute_global_shmem_size) {
         shmem_bo = device->compute_global_shmem_bo;
      }
      simple_mtx_unlock(&device->rs_mtx);

      if (!shmem_bo) {
         shmem_bo = pvr_volcanic_cmd_alloc_transient_bo(
            cmd_buffer, shmem_total, 128U, NULL);
         if (!shmem_bo)
            return cmd_buffer->status;
      }

      const uint64_t shmem_va = shmem_bo->vma->dev_addr.addr;
      const uint32_t sh_start = pipeline->compute.global_shmem_sh_start;
      if (sh_start + 2U <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, sh_start, 2U);
         sh_img[sh_start + 0U] = (uint32_t)(shmem_va & 0xffffffffULL);
         sh_img[sh_start + 1U] = (uint32_t)(shmem_va >> 32);
      }
   }

   if (need_num_wgs) {
      const pco_range nwg_range = pipeline->compute.num_workgroups_range;
      if (nwg_range.start + 3U <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, nwg_range.start, 3U);
         sh_img[nwg_range.start + 0U] = groupCountX;
         sh_img[nwg_range.start + 1U] = groupCountY;
         sh_img[nwg_range.start + 2U] = groupCountZ;
      }
   }

   if (need_push_consts) {
      const pco_range pc_range = pipeline->compute.push_consts_range;
      const uint32_t pc_copy_dw =
         MIN2(pc_range.count,
              (uint32_t)(sizeof(cmd_buffer->push_constants) / sizeof(uint32_t)));
      if (pc_range.start + pc_copy_dw <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, pc_range.start, pc_copy_dw);
         memcpy(&sh_img[pc_range.start],
                cmd_buffer->push_constants,
                pc_copy_dw * sizeof(uint32_t));
      }
   }

   u_foreach_bit(s, bound_sets) {
      const struct pvr_descriptor_set *set = cmd_buffer->compute_desc_sets[s];
      if (!set->mapping)
         continue;

      const pco_range range = pipeline->compute.desc_set_ranges[s];
      if (range.start + range.count <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, range.start, range.count);
         memcpy(&sh_img[range.start],
                set->mapping,
                range.count * sizeof(uint32_t));
      }
   }

   if (need_const_pool) {
      const uint32_t cp_start = pipeline->compute.const_pool_sh_start;
      const uint32_t cp_count = pipeline->compute.const_pool_count;
      if (cp_start + cp_count <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, cp_start, cp_count);
         memcpy(&sh_img[cp_start],
                pipeline->compute.const_pool,
                cp_count * sizeof(uint32_t));
      }
   }
   pvr_volcanic_clear_shared_gap(sh_img, &initialized, sh_dwords, 0);

   /* Chunk PDS DOUTD bursts to <= 64 dwords per transfer by default (silicon-
    * proven for <= 128 shareds); optional PVR_VOLCANIC_SINGLE_DOUTD=1 emits a
    * single DOUTD burst (doffset=0, bsize=sh_dwords) for A/B isolation.
    */
   const uint32_t doutd_chunk_limit =
      device->volcanic.single_doutd ? sh_dwords : 64U;
   uint32_t chunk_idx = 0U;
   for (uint32_t off = 0U; off < sh_dwords; off += doutd_chunk_limit, chunk_idx++) {
      assert(chunk_idx < ARRAY_SIZE(data_buf) / 4U);
      const uint32_t chunk_dw = MIN2(doutd_chunk_limit, sh_dwords - off);
      const bool is_last = (off + chunk_dw >= sh_dwords);
      const pvr_dev_addr_t chunk_addr =
         PVR_DEV_ADDR_OFFSET(sh_addr, off * sizeof(uint32_t));
      uint64_t doutd_src0 = 0U;
      uint32_t doutd_src1 = 0U;
      pvr_volcanic_pack_pds_doutd_dma(off,
                                      chunk_dw,
                                      chunk_addr,
                                      VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                      is_last,
                                      &doutd_src0,
                                      &doutd_src1);
      data_buf[chunk_idx * 4U + 0U] = (uint32_t)(doutd_src0 & 0xffffffffU);
      data_buf[chunk_idx * 4U + 1U] = (uint32_t)(doutd_src0 >> 32);
      data_buf[chunk_idx * 4U + 2U] = doutd_src1;
      data_buf[chunk_idx * 4U + 3U] = 0U;
      code_buf[chunk_idx] = pvr_volcanic_pack_pds_inst_doutd(
         false, is_last, chunk_idx * 2U, chunk_idx * 4U + 2U);
   }
   code_buf[chunk_idx] = pvr_volcanic_pack_pds_inst_halt(false);

   const uint32_t data_size_dw = chunk_idx * 4U;
   const uint32_t code_size_dw = chunk_idx + 1U;
   /* The code depends only on the burst count. Addresses, lengths and
    * destination offsets are all in the per-dispatch data segment.
    */
   uint32_t *code_offset = &cmd_buffer->shared_load_code_offsets[chunk_idx - 1U];

   uint32_t data_offset;
   if (*code_offset) {
      pvr_dev_addr_t data_addr;
      const uint32_t size = data_size_dw * sizeof(uint32_t);
      void *data = pvr_volcanic_alloc_upload(cmd_buffer,
                                            &cmd_buffer->shared_pds_upload,
                                            &device->suballoc_pds,
                                            size,
                                            &data_addr);
      if (!data)
         return cmd_buffer->status;
      memcpy(data, data_buf, size);
      data_offset = data_addr.addr - device->heaps.pds_heap->base_addr.addr;
   } else {
      struct pvr_pds_upload pds_upload;
      VkResult result = pvr_gpu_upload_pds(device,
                                          data_buf,
                                          data_size_dw,
                                          16U,
                                          code_buf,
                                          code_size_dw,
                                          16U,
                                          16U,
                                          &pds_upload);
      if (result != VK_SUCCESS) {
         cmd_buffer->status = result;
         return result;
      }
      list_addtail(&pds_upload.pvr_bo->link, &cmd_buffer->suballoc_bo_list);
      *code_offset = pds_upload.code_offset;
      data_offset = pds_upload.data_offset;
   }

   const bool prior_dispatch = sub_cmd->dispatch_count > 0U &&
                               !sub_cmd->last_was_fence;
   bool emit_usc_drain = false;
   bool pds_seq_dep = false;
   uint32_t sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE;
   switch (mode) {
   case PVR_VOLCANIC_CDM_FENCE_LEGACY:
      emit_usc_drain = prior_dispatch && pvr_volcanic_can_fuse_dispatch_fence(device);
      pds_seq_dep = emit_usc_drain;
      if (!emit_usc_drain)
         pvr_volcanic_emit_cdm_fence(cmd_buffer, sub_cmd);
      break;
   case PVR_VOLCANIC_CDM_FENCE_TIER1:
      pvr_volcanic_emit_cdm_fence_with_dependency(cmd_buffer, sub_cmd, true);
      break;
   case PVR_VOLCANIC_CDM_FENCE_TIER2A:
      if (prior_dispatch) {
         emit_usc_drain = true;
         pds_seq_dep = true;
         sd_type = VOLCANIC_CDMCTRL_SD_TYPE_PDS;
      }
      break;
   case PVR_VOLCANIC_CDM_FENCE_TIER2B_SEQ:
      pds_seq_dep = true;
      FALLTHROUGH;
   case PVR_VOLCANIC_CDM_FENCE_TIER2B:
   case PVR_VOLCANIC_CDM_FENCE_TIER2B_PDS:
      if (prior_dispatch)
         sd_type = VOLCANIC_CDMCTRL_SD_TYPE_USC;
      break;
   case PVR_VOLCANIC_CDM_FENCE_TIER3:
   case PVR_VOLCANIC_CDM_FENCE_TIER3_PDS:
      if (prior_dispatch && sub_cmd->barrier_pending)
         sd_type = VOLCANIC_CDMCTRL_SD_TYPE_USC;
      break;
   }
   if (cmd_buffer->status != VK_SUCCESS)
      return cmd_buffer->status;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] shared-load PDS: sets=%u shareds=%u "
              "pds_data_off=0x%" PRIx32 "(%udw) pds_code_off=0x%" PRIx32
              "(%udw) pds_seq_dep=%u wgid_spill_stride=%u\n",
              util_bitcount(bound_sets),
              pipeline->compute.usc_shareds,
              data_offset,
              data_size_dw,
              *code_offset,
              code_size_dw,
              pds_seq_dep,
              need_spill_sh ? sh_img[6] : 0U);
      fprintf(stderr, "[pvr-volcanic]   sh_code:");
      for (uint32_t i = 0U; i < code_size_dw; i++)
         fprintf(stderr, " %08x", code_buf[i]);
      fprintf(stderr, "\n[pvr-volcanic]   sh_data:");
      for (uint32_t i = 0U; i < data_size_dw; i++)
         fprintf(stderr, " %08x", data_buf[i]);
      fprintf(stderr, "\n");
   }

   const struct pvr_volcanic_cdm_kernel_info sh_info = {
      .use_ext_block_type = false,
      .indirect_present = false,
      .pds_seq_dep = pds_seq_dep,
      .usc_unified_size = 0U,
      .pds_temp_size = 0U,
      .pds_data_size = DIV_ROUND_UP(data_size_dw, 4U),
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
      .pds_data_addr = PVR_DEV_ADDR(data_offset),
      .pds_code_addr = PVR_DEV_ADDR(*code_offset),
      .sd_type = sd_type,
      .usc_common_shared = true,
      .workgroup_x = 0U,
      .workgroup_y = 0U,
      .workgroup_z = 0U,
      .max_instances = 1U,
      .event_type = 0U,
      .usc_common_size = DIV_ROUND_UP(sh_dwords, 16U),
      .workgroup_size_x = 1U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint32_t *dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream,
                                                emit_usc_drain ? 16U : 8U);
   if (dwords) {
      /* Keep the drain and its waiting DOUTD adjacent across CSB chunks. */
      if (emit_usc_drain) {
         pvr_volcanic_pack_usc_drain(device, dwords);
         dwords += 8U;
      }
      pvr_volcanic_pack_cdm_kernel(&sh_info, dwords);
      *emitted_shared_load = true;
      sub_cmd->num_shared_regs = MAX2(sub_cmd->num_shared_regs, sh_dwords);
      sub_cmd->last_was_fence = false;
      sub_cmd->barrier_pending = false;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);

   return cmd_buffer->status;
}

void PVR_PER_ARCH(CmdDispatchBase)(VkCommandBuffer commandBuffer,
                                   uint32_t baseGroupX,
                                   uint32_t baseGroupY,
                                   uint32_t baseGroupZ,
                                   uint32_t groupCountX,
                                   uint32_t groupCountY,
                                   uint32_t groupCountZ)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   const struct pvr_device_info *dev_info =
      &cmd_buffer->device->pdevice->dev_info;
   struct pvr_volcanic_sub_cmd *sub_cmd;
   uint32_t *dwords;

   (void)baseGroupX;
   (void)baseGroupY;
   (void)baseGroupZ;

   if (groupCountX == 0U || groupCountY == 0U || groupCountZ == 0U)
      return;

   sub_cmd = pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                   PVR_SUB_CMD_TYPE_COMPUTE);
   if (!sub_cmd)
      return;

   const enum pvr_volcanic_cdm_bisect_mode bisect =
      cmd_buffer->device->volcanic.cdm_bisect;

   if (bisect == PVR_VOLCANIC_CDM_BISECT_TERM_ONLY ||
       bisect == PVR_VOLCANIC_CDM_BISECT_TERM_8000) {
      if (!sub_cmd->cdm_terminated) {
         VkResult term_res =
            pvr_arch_csb_emit_terminate(&sub_cmd->control_stream);
         if (term_res != VK_SUCCESS)
            cmd_buffer->status = term_res;
         else
            sub_cmd->cdm_terminated = true;
      }
      return;
   }

   if (bisect == PVR_VOLCANIC_CDM_BISECT_TERM_FW) {
      if (!sub_cmd->cdm_terminated) {
         const struct pvr_pds_upload *fence =
            &cmd_buffer->device->pds_compute_fence_program;
         const struct pvr_volcanic_cdm_kernel_info fw_term = {
            .use_ext_block_type = true,
            .indirect_present = false,
            .event_object_present = true,
            .pds_seq_dep = false,
            .wg_mode = 0U,
            .usc_unified_size = 0U,
            .pds_temp_size = 0U,
            .pds_data_size = DIV_ROUND_UP(fence->data_size, 4U),
            .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
            .pds_data_addr = PVR_DEV_ADDR(fence->data_offset),
            .pds_code_addr = PVR_DEV_ADDR(fence->code_offset),
            .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_PDS,
            .usc_common_shared = true,
            .workgroup_x = 0U,
            .workgroup_y = 0U,
            .workgroup_z = 0U,
            .max_instances = 1U,
            .event_type = 0U,
            .usc_common_size = 0U,
            .workgroup_size_x = 1U,
            .workgroup_size_y = 1U,
            .workgroup_size_z = 1U,
         };
         pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
         dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 8U);
         if (dwords) {
            pvr_volcanic_pack_cdm_kernel(&fw_term, dwords);
            sub_cmd->cdm_terminated = true;
         } else {
            cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
         }
         pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
      }
      return;
   }

   const struct pvr_volcanic_pipeline *pipeline = cmd_buffer->compute_pipeline;
   const bool has_real_pds =
      pipeline && pipeline->binary_encoded &&
      pipeline->compute.pds_primary.pvr_bo != NULL;

   bool emitted_shared_load = false;
   if (has_real_pds) {
      if (pvr_volcanic_emit_compute_shared_load(cmd_buffer,
                                                sub_cmd,
                                                pipeline,
                                                groupCountX,
                                                groupCountY,
                                                groupCountZ,
                                                &emitted_shared_load) != VK_SUCCESS) {
         return;
      }
   }

   if (sub_cmd->barrier_pending)
      pvr_volcanic_emit_cdm_fence(cmd_buffer, sub_cmd);
   if (cmd_buffer->status != VK_SUCCESS ||
       bisect == PVR_VOLCANIC_CDM_BISECT_SHLOAD_ONLY)
      return;

   const uint32_t min_vtxins = cmd_buffer->device->volcanic.min_vtxins;
   uint32_t unified_dwords =
      (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS)
         ? 0U
         : (pipeline ? MAX2(pipeline->compute.usc_vtxins, 1U) : 1U);
   if (bisect != PVR_VOLCANIC_CDM_BISECT_NOP_PDS && min_vtxins > unified_dwords)
      unified_dwords = min_vtxins;
   const uint32_t local_mem_bytes =
      (pipeline && !pipeline->compute.global_shmem) ? pipeline->compute.shared_size : 0U;
   const uint32_t wg_x = pipeline ? pipeline->compute.workgroup_size[0] : 1U;
   const uint32_t wg_y = pipeline ? pipeline->compute.workgroup_size[1] : 1U;
   const uint32_t wg_z = pipeline ? pipeline->compute.workgroup_size[2] : 1U;
   const uint32_t wg_invocations = wg_x * wg_y * wg_z;
   /* Volcanic CDM requires KERNEL0.wg_mode=1 (BIT(20)) for 128-invocation
    * workgroups, multi-slot workgroups that are exact multiples of 128, and
    * any workgroup using barriers (even when wg_invocations < 128).
    */
   const uint32_t wg_mode =
      ((wg_invocations >= 128U && (wg_invocations % 128U) == 0U) ||
       (pipeline && pipeline->compute.uses_barriers))
         ? 1U
         : 0U;

   const enum pvr_volcanic_cdm_fence_mode mode =
      cmd_buffer->device->volcanic.cdm_fence_mode;
   const bool wait_on_load = emitted_shared_load && mode >= PVR_VOLCANIC_CDM_FENCE_TIER2A;
   uint32_t sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE;
   if (wait_on_load) {
      const bool wait_on_pds = mode == PVR_VOLCANIC_CDM_FENCE_TIER2B_PDS ||
                               mode == PVR_VOLCANIC_CDM_FENCE_TIER2B_SEQ ||
                               mode == PVR_VOLCANIC_CDM_FENCE_TIER3_PDS;
      sd_type = wait_on_pds ? VOLCANIC_CDMCTRL_SD_TYPE_PDS : VOLCANIC_CDMCTRL_SD_TYPE_USC;
   }
   struct pvr_volcanic_cdm_kernel_info kinfo = {
      .use_ext_block_type = false,
      .indirect_present = false,
      .pds_seq_dep = wait_on_load,
      .wg_mode = wg_mode,
      .usc_unified_size = (unified_dwords + 1U) >> 1,
      /* Volcanic CDMCTRL_KERNEL0.pds_temp_size is encoded in 4-dword (16-byte)
       * units (same chunk granularity as pds_data_size).
       */
      .pds_temp_size = has_real_pds
                          ? DIV_ROUND_UP(pipeline->compute.pds_primary_temps, 4U)
                          : 0U,
      .pds_data_size =
         has_real_pds
            ? DIV_ROUND_UP(pipeline->compute.pds_primary_data_size_dw, 4U)
            : 1U,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY,
      .pds_data_addr =
         has_real_pds ? PVR_DEV_ADDR(pipeline->compute.pds_primary.data_offset)
                      : PVR_DEV_ADDR(0x100U),
      .pds_code_addr =
         has_real_pds ? PVR_DEV_ADDR(pipeline->compute.pds_primary.code_offset)
                      : PVR_DEV_ADDR(0x200U),
      .sd_type = sd_type,
      .usc_common_shared = false,
      .workgroup_x = groupCountX - 1U,
      .workgroup_y = groupCountY - 1U,
      .workgroup_z = groupCountZ - 1U,
      .max_instances = pipeline ? pipeline->compute.max_instances
                                : volcanic_get_max_instances_per_task(dev_info),
      .event_type = has_real_pds ? 2U : 0U,
      /* KERNEL8.usc_common_size counts 16-dword (64-byte) Common Store units,
       * matching shared_load (DIV_ROUND_UP(sh_dwords, 16U)). A nonzero size
       * also enables the coefficient update task used for WorkGroupID.
       */
      .usc_common_size = MAX2(
         DIV_ROUND_UP(local_mem_bytes, 64U),
         (pipeline && pipeline->compute.has_workgroup_id) ? 1U : 0U),
      /* Flatten 2D/3D compute workgroups to 1D (wg_invocations, 1, 1) so
       * Volcanic CDM loads linear LocalInvocationIndex (0..wg_invocations-1)
       * into vi0, matching Mesa PCO's 3D LocalInvocationID derivation from vi0.
       */
      .workgroup_size_x = wg_invocations,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 8U);
   if (dwords) {
      pvr_volcanic_pack_cdm_kernel(&kinfo, dwords);
      if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
         fprintf(stderr, "[pvr-volcanic] dispatch pds_code_off=0x%" PRIx64
                         " groups=%ux%ux%u\n",
                 kinfo.pds_code_addr.addr, groupCountX, groupCountY, groupCountZ);
      }
      sub_cmd->dispatch_count++;
      if (pipeline && pipeline->compute.uses_barriers)
         sub_cmd->uses_barrier = true;
      sub_cmd->last_was_fence = false;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
}

void PVR_PER_ARCH(CmdDispatchIndirect)(VkCommandBuffer commandBuffer,
                                       VkBuffer buffer,
                                       VkDeviceSize offset)
{
   (void)commandBuffer;
   (void)buffer;
   (void)offset;
   pvr_finishme(
      "Volcanic CmdDispatchIndirect pending CDM KERNEL6/7 indirect plumbing");
}

static VkResult pvr_volcanic_emit_internal_transfer_dispatch(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const uint32_t *usc_words,
   uint32_t usc_num_words,
   uint32_t usc_temps,
   const uint32_t *sh_img,
   uint32_t sh_dwords,
   uint32_t group_count_x)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_COMPUTE);
   if (!sub_cmd)
      return cmd_buffer->status;

   struct pvr_suballoc_bo *usc_bo = NULL;
   VkResult result = pvr_gpu_upload_usc(device,
                                        usc_words,
                                        usc_num_words * sizeof(uint32_t),
                                        cache_line_size,
                                        &usc_bo);
   if (result != VK_SUCCESS) {
      cmd_buffer->status = result;
      return result;
   }
   list_addtail(&usc_bo->link, &cmd_buffer->suballoc_bo_list);

   /* Fence any prior dispatch in this CDM stream before overwriting shared regs. */
   pvr_volcanic_emit_cdm_fence(cmd_buffer, sub_cmd);
   if (cmd_buffer->status != VK_SUCCESS)
      return cmd_buffer->status;

   /* 1. Upload shared registers via single DOUTD kick. */
   pvr_dev_addr_t sh_addr;
   uint32_t *upload = pvr_volcanic_alloc_shared_regs(cmd_buffer, sh_dwords, &sh_addr);
   if (!upload)
      return cmd_buffer->status;
   memcpy(upload, sh_img, sh_dwords * sizeof(*upload));

   uint32_t sh_code[2] = { 0 };
   uint32_t sh_data[4] = { 0 };
   uint64_t doutd_src0 = 0U;
   uint32_t doutd_src1 = 0U;
   pvr_volcanic_pack_pds_doutd_dma(0U,
                                   sh_dwords,
                                   sh_addr,
                                   VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                   true,
                                   &doutd_src0,
                                   &doutd_src1);
   sh_data[0] = (uint32_t)(doutd_src0 & 0xffffffffU);
   sh_data[1] = (uint32_t)(doutd_src0 >> 32);
   sh_data[2] = doutd_src1;
   sh_code[0] = pvr_volcanic_pack_pds_inst_doutd(false, true, 0U, 2U);
   sh_code[1] = pvr_volcanic_pack_pds_inst_halt(false);

   struct pvr_pds_upload sh_pds = { 0 };
   result = pvr_gpu_upload_pds(device, sh_data, 4U, 16U, sh_code, 2U, 16U, 16U,
                               &sh_pds);
   if (result != VK_SUCCESS) {
      cmd_buffer->status = result;
      return result;
   }
   list_addtail(&sh_pds.pvr_bo->link, &cmd_buffer->suballoc_bo_list);

   const struct pvr_volcanic_cdm_kernel_info sh_info = {
      .use_ext_block_type = false,
      .indirect_present = false,
      .pds_seq_dep = false,
      .usc_unified_size = 0U,
      .pds_temp_size = 0U,
      .pds_data_size = 1U,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
      .pds_data_addr = PVR_DEV_ADDR(sh_pds.data_offset),
      .pds_code_addr = PVR_DEV_ADDR(sh_pds.code_offset),
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE,
      .usc_common_shared = true,
      .max_instances = 1U,
      .usc_common_size = DIV_ROUND_UP(sh_dwords, 16U),
      .workgroup_size_x = 1U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint32_t *dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 8U);
   if (dwords) {
      pvr_volcanic_pack_cdm_kernel(&sh_info, dwords);
      sub_cmd->num_shared_regs = MAX2(sub_cmd->num_shared_regs, sh_dwords);
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
   if (cmd_buffer->status != VK_SUCCESS)
      return cmd_buffer->status;

   /* 2. Build shipping IF1 compute primary PDS for 128-wide WG + WorkGroupID. */
   struct pvr_volcanic_compute_pds_info pds_info = {
      .has_local_id = true,
      .local_id_reg = 0U,
      .has_workgroup_id = true,
      .workgroup_id_reg = 0U,
      .wgid_comps = 3U,
   };
   struct pvr_suballoc_bo *coeff = device->usc_compute_wgid_x_coeff_bo;
   if (coeff)
      pds_info.wgid_comps = 1U;
   else
      coeff = device->usc_compute_wgid_coeff_bo;
   if (coeff) {
      pds_info.has_coeff_update = true;
      pvr_dev_addr_t coeff_exec = PVR_DEV_ADDR(
         coeff->dev_addr.addr -
         device->heaps.usc_heap->base_addr.addr);
      pds_info.coeff_doutu_src0 =
         pvr_volcanic_pack_pds_doutu_src0(coeff_exec, 2U, false, false, false);
   }
   pvr_dev_addr_t usc_exec = PVR_DEV_ADDR(
      usc_bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
   pds_info.doutu_src0 =
      pvr_volcanic_pack_pds_doutu_src0(usc_exec, usc_temps, false, false, false);

   struct pvr_volcanic_compute_pds_prog pds_prog = { 0 };
   pvr_volcanic_emit_compute_pds(&pds_info, &pds_prog);

   struct pvr_pds_upload primary_pds = { 0 };
   result = pvr_gpu_upload_pds(device,
                               pds_prog.data,
                               pds_prog.data_size_dw,
                               16U,
                               pds_prog.code,
                               pds_prog.code_size_dw,
                               16U,
                               16U,
                               &primary_pds);
   if (result != VK_SUCCESS) {
      cmd_buffer->status = result;
      return result;
   }
   list_addtail(&primary_pds.pvr_bo->link, &cmd_buffer->suballoc_bo_list);

   const struct pvr_volcanic_cdm_kernel_info kinfo = {
      .use_ext_block_type = false,
      .indirect_present = false,
      .pds_seq_dep = false,
      .wg_mode = 1U,
      .usc_unified_size = 2U, /* vtxins >= 4 for 3-dw WorkGroupID DOUTW */
      .pds_temp_size = DIV_ROUND_UP(pds_prog.temps_used, 4U),
      .pds_data_size = DIV_ROUND_UP(pds_prog.data_size_dw, 4U),
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY,
      .pds_data_addr = PVR_DEV_ADDR(primary_pds.data_offset),
      .pds_code_addr = PVR_DEV_ADDR(primary_pds.code_offset),
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE,
      .usc_common_shared = false,
      .workgroup_x = group_count_x - 1U,
      .workgroup_y = 0U,
      .workgroup_z = 0U,
      .max_instances = volcanic_get_max_instances_per_task(dev_info),
      .event_type = 2U,
      .usc_common_size = 1U,
      .workgroup_size_x = 128U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 8U);
   if (dwords) {
      pvr_volcanic_pack_cdm_kernel(&kinfo, dwords);
      if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
         fprintf(stderr, "[pvr-volcanic] transfer dispatch groups=%ux1x1 temps=%u usc:",
                 group_count_x, usc_temps);
         for (uint32_t i = 0; i < usc_num_words; ++i)
            fprintf(stderr, " %08x", usc_words[i]);
         fprintf(stderr, "\n");
      }
      sub_cmd->dispatch_count++;
      sub_cmd->uses_barrier = true;
      sub_cmd->last_was_fence = false;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);

   return cmd_buffer->status;
}

static unsigned pvr_volcanic_build_wgid_tid_prefix(uint32_t *out,
                                                   uint16_t count_sh_idx)
{
   unsigned off = 0U;
   /* 1. i0 = 128*sr9 + sr56 (sf=W0, fw=0) */
   static const uint32_t wgid_slot_imad[4] = {
      0x500042f0U, 0x01d0ad0dU, 0x040c0c98U, 0x80000080U,
   };
   memcpy(out + off, wgid_slot_imad, sizeof(wgid_slot_imad));
   off += 4U;

   /* 2. r0 = sh6 * i0 (fw=1 W0, sf=W1) */
   struct pco_volcanic_int mul_slot = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_ALT,
      .fence_wait = 1U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_S32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SH, 6),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_S32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_S32,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&mul_slot, out + off);

   /* 3. Drain W1 before D0 DMA.LD (prevents Error 395), then load wg_id. */
   struct pco_volcanic_ctrl nop_w1 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&nop_w1, out + off);

   /* 3b. DMA.LD r0 <- [sh4:sh5 + r0] (4B, sf=D0, fset=1, fw=0, bypass+coh) */
   struct pco_volcanic_dma ld_wg = {
      .op = PCO_VOLCANIC_DMA_LD,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = 1U,
      .fence_set = 1U,
      .fence_wait = 0U,
      .cache_bypass = true,
      .cache_coherent = true,
      .data = pco_vreg_none(),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 4),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&ld_wg, out + off);

   /* 4. r0 = r0 * SC[1].b2(128) + vi0 (fw=0, sf=W0) */
   struct pco_volcanic_int gid_mad = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_0,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MAD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_VI, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 1),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src2_elem = 2U, /* SC[1].b2 = 128 */
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&gid_mad, out + off);

   /* 5. ICMP.LT p0 = (r0 < sh[count_sh_idx]) (fw=1 W0, sf=W1) */
   struct pco_volcanic_int cmp = {
      .op = PCO_VOLCANIC_INT_TEST_LT,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_ALT,
      .fence_wait = 1U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = false,
      .pred_out_en = true,
      .dst0 = pco_vreg_none(),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, count_sh_idx),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&cmp, out + off);
   return off;
}

void PVR_PER_ARCH(CmdCopyBuffer2)(VkCommandBuffer commandBuffer,
                                  const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, src_buf, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(pvr_buffer, dst_buf, pCopyBufferInfo->dstBuffer);
   struct pvr_device *device = cmd_buffer->device;

   if (!src_buf || !dst_buf || !device->compute_local_mem_spill_bo)
      return;

   const uint64_t spill_va =
      device->compute_local_mem_spill_bo->vma->dev_addr.addr;

   for (uint32_t r = 0U; r < pCopyBufferInfo->regionCount; r++) {
      const VkBufferCopy2 *reg = &pCopyBufferInfo->pRegions[r];
      if (reg->size == 0U)
         continue;

      const bool dword_aligned =
         ((reg->srcOffset & 3U) == 0U) && ((reg->dstOffset & 3U) == 0U) &&
         ((reg->size & 3U) == 0U);
      const uint32_t elem_bytes = dword_aligned ? 4U : 1U;
      const uint64_t max_elems_per_dispatch = (uint64_t)65535U * 128U;
      uint64_t remaining = reg->size / elem_bytes;
      uint64_t byte_cursor = 0U;

      while (remaining > 0U) {
         const uint32_t chunk_elems =
            (uint32_t)MIN2(remaining, max_elems_per_dispatch);
         const uint64_t src_va =
            src_buf->dev_addr.addr + reg->srcOffset + byte_cursor;
         const uint64_t dst_va =
            dst_buf->dev_addr.addr + reg->dstOffset + byte_cursor;

         uint32_t usc[48];
         unsigned off = pvr_volcanic_build_wgid_tid_prefix(usc, 2U);

         /* r1 = r0 * 4 (or r0 + 0 for 1B mode) under p0 (fw=2 W1, sf=W0) */
         struct pco_volcanic_int calc_off = {
            .op = PCO_VOLCANIC_INT_TEST_NONE,
            .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
            .cc = PCO_VOLCANIC_CC_P0,
            .sf = PCO_VOLCANIC_SF_0,
            .fence_wait = 2U,
            .res_fmt = dword_aligned ? PCO_VOLCANIC_INT_ALU_MUL
                                     : PCO_VOLCANIC_INT_ALU_ADD,
            .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .dest_mask = true,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src2 = dword_aligned ? pco_vreg(PCO_VOLCANIC_BANK_SC, 61)
                                  : pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src1_fmt = dword_aligned ? PCO_VOLCANIC_INT_FMT_U8
                                      : PCO_VOLCANIC_INT_FMT_U32,
            .src2_fmt = dword_aligned ? PCO_VOLCANIC_INT_FMT_U32
                                      : PCO_VOLCANIC_INT_FMT_U8,
            .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
         };
         off += pco_volcanic_encode_int(&calc_off, usc + off);

         /* Drain W0 before D0 DMA.LD (prevents Error 395). */
         struct pco_volcanic_ctrl nop_w0 = {
            .op = PCO_VOLCANIC_CTRL_NOP,
            .fence_wait = 1U,
         };
         off += pco_volcanic_encode_ctrl(&nop_w0, usc + off);

         /* DMA.LD r2 <- [sh0:sh1 + r1] (D0, fset=1, fw=0, bypass+coh, cc=P0) */
         struct pco_volcanic_dma ld = {
            .op = PCO_VOLCANIC_DMA_LD,
            .cc = PCO_VOLCANIC_CC_P0,
            .sf = 1U,
            .fence_set = 1U,
            .fence_wait = 0U,
            .cache_bypass = true,
            .cache_coherent = true,
            .data = pco_vreg_none(),
            .index = pco_vreg_none(),
            .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
            .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
            .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)elem_bytes),
            .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .aux_state = pco_vreg_none(),
         };
         off += pco_volcanic_encode_dma(&ld, usc + off);

         /* DMA.ST [sh8:sh9 + r1] <- r2 (W0, fset=0, fw=0, bypass+coh, cc=P0) */
         struct pco_volcanic_dma st = {
            .op = PCO_VOLCANIC_DMA_ST,
            .cc = PCO_VOLCANIC_CC_P0,
            .sf = 4U,
            .fence_set = 0U,
            .fence_wait = 0U,
            .cache_bypass = true,
            .cache_coherent = true,
            .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
            .index = pco_vreg_none(),
            .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 8),
            .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
            .dst = pco_vreg_none(),
            .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)elem_bytes),
            .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .aux_state = pco_vreg_none(),
         };
         off += pco_volcanic_encode_dma(&st, usc + off);

         struct pco_volcanic_ctrl end = {
            .op = PCO_VOLCANIC_CTRL_END,
            .fence_wait = 1U,
         };
         off += pco_volcanic_encode_ctrl(&end, usc + off);
         assert(off <= ARRAY_SIZE(usc));

         const uint32_t sh_img[10] = {
            (uint32_t)(src_va & 0xffffffffULL),
            (uint32_t)(src_va >> 32),
            chunk_elems,
            0U,
            (uint32_t)(spill_va & 0xffffffffULL),
            (uint32_t)(spill_va >> 32),
            device->volcanic.wgid_spill_stride,
            0U,
            (uint32_t)(dst_va & 0xffffffffULL),
            (uint32_t)(dst_va >> 32),
         };

         const uint32_t groups = DIV_ROUND_UP(chunk_elems, 128U);
         if (pvr_volcanic_emit_internal_transfer_dispatch(
                cmd_buffer, usc, off, 4U, sh_img, ARRAY_SIZE(sh_img), groups) !=
             VK_SUCCESS)
            return;

         remaining -= chunk_elems;
         byte_cursor += (uint64_t)chunk_elems * elem_bytes;
      }
   }
}

void PVR_PER_ARCH(CmdFillBuffer)(VkCommandBuffer commandBuffer,
                                 VkBuffer _dstBuffer,
                                 VkDeviceSize dstOffset,
                                 VkDeviceSize size,
                                 uint32_t data)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, dst_buf, _dstBuffer);
   struct pvr_device *device = cmd_buffer->device;

   if (!dst_buf || !device->compute_local_mem_spill_bo)
      return;

   const VkDeviceSize eff_size =
      vk_buffer_range(&dst_buf->vk, dstOffset, size) & ~(VkDeviceSize)3U;
   if (eff_size == 0U)
      return;

   const uint64_t spill_va =
      device->compute_local_mem_spill_bo->vma->dev_addr.addr;
   const uint64_t max_dwords_per_dispatch = (uint64_t)65535U * 128U;
   uint64_t remaining = eff_size / 4U;
   uint64_t byte_cursor = 0U;

   while (remaining > 0U) {
      const uint32_t chunk_dwords =
         (uint32_t)MIN2(remaining, max_dwords_per_dispatch);
      const uint64_t dst_va = dst_buf->dev_addr.addr + dstOffset + byte_cursor;

      uint32_t usc[44];
      unsigned off = pvr_volcanic_build_wgid_tid_prefix(usc, 3U);

      /* r1 = r0 * 4 under p0 (fw=2 W1, sf=W0) */
      struct pco_volcanic_int calc_off = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_P0,
         .sf = PCO_VOLCANIC_SF_0,
         .fence_wait = 2U,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 61),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      off += pco_volcanic_encode_int(&calc_off, usc + off);

      /* Shipping zero-FTZ SH -> TEMP: INT.IADD i0 = sc0 + sh2 (fw=1 W0, sf=W1),
       * then BIT_LUT16 lut16=0xcccc mask_en=0 src_sel=2 tst_op0=2 s0=sc0 s1=i0 -> r2 (fw=2 W1, sf=W0).
       */
      struct pco_volcanic_int sh_to_i0 = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_P0,
         .sf = PCO_VOLCANIC_SF_ALT,
         .fence_wait = 1U,
         .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 2),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      off += pco_volcanic_encode_int(&sh_to_i0, usc + off);

      struct pco_volcanic_bit copy_val = {
         .use_lut32 = false,
         .cc = PCO_VOLCANIC_CC_P0,
         .sf = PCO_VOLCANIC_SF_0,
         .fence_wait = 2U,
         .mask_en = false,
         .tst_op0 = 2U,
         .src_sel = 2U,
         .sft2_mode = 0U,
         .lut = 0xccccU,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      off += pco_volcanic_encode_bit(&copy_val, usc + off);

      /* DMA.ST [sh0:sh1 + r1] <- r2 (4B, W1, fset=0, fw=1 W0, bypass+coh, cc=P0) */
      struct pco_volcanic_dma st = {
         .op = PCO_VOLCANIC_DMA_ST,
         .cc = PCO_VOLCANIC_CC_P0,
         .sf = 5U,
         .fence_set = 0U,
         .fence_wait = 1U,
         .cache_bypass = true,
         .cache_coherent = true,
         .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
         .index = pco_vreg_none(),
         .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
         .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      off += pco_volcanic_encode_dma(&st, usc + off);

      struct pco_volcanic_ctrl end = {
         .op = PCO_VOLCANIC_CTRL_END,
         .fence_wait = 2U,
      };
      off += pco_volcanic_encode_ctrl(&end, usc + off);
      assert(off <= ARRAY_SIZE(usc));

      const uint32_t sh_img[8] = {
         (uint32_t)(dst_va & 0xffffffffULL),
         (uint32_t)(dst_va >> 32),
         data,
         chunk_dwords,
         (uint32_t)(spill_va & 0xffffffffULL),
         (uint32_t)(spill_va >> 32),
         device->volcanic.wgid_spill_stride,
         0U,
      };

      const uint32_t groups = DIV_ROUND_UP(chunk_dwords, 128U);
      if (pvr_volcanic_emit_internal_transfer_dispatch(
             cmd_buffer, usc, off, 4U, sh_img, ARRAY_SIZE(sh_img), groups) !=
          VK_SUCCESS)
         return;

      remaining -= chunk_dwords;
      byte_cursor += (uint64_t)chunk_dwords * 4U;
   }
}

static uint32_t pvr_volcanic_dce_topology(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_POINT_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_LINE_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_LINE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_FAN;
   case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_PATCH_LIST;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
   default:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_LIST;
   }
}

static uint32_t pvr_volcanic_ta_cullmode(VkCullModeFlags cull_mode,
                                         VkFrontFace front_face)
{
   if (cull_mode == VK_CULL_MODE_NONE)
      return VOLCANIC_TA_CULLMODE_NO_CULLING;

   const bool ccw = (front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE);
   if (cull_mode == VK_CULL_MODE_BACK_BIT)
      return ccw ? VOLCANIC_TA_CULLMODE_CULL_CW : VOLCANIC_TA_CULLMODE_CULL_CCW;
   return ccw ? VOLCANIC_TA_CULLMODE_CULL_CCW : VOLCANIC_TA_CULLMODE_CULL_CW;
}

static void pvr_volcanic_setup_render_pass_pbe_isp(
   struct pvr_volcanic_sub_cmd *sub_cmd,
   const struct pvr_volcanic_framebuffer *fb,
   uint32_t width,
   uint32_t height)
{
   sub_cmd->fb_width = width;
   sub_cmd->fb_height = height;
   sub_cmd->isp_ctl = pvr_volcanic_pack_cr_isp_ctl(0x0010U, 0x7500U);
   sub_cmd->isp_xtp_pipe_enable =
      pvr_volcanic_pack_cr_isp_xtp_pipe_enable(VOLCANIC_CR_ISP_XTP_PIPE_WIDTH_4DW);

   struct pvr_volcanic_pbe_info pbe_info = {
      .emptytile = true,
   };

   if (fb && fb->attachment_count > 0U && fb->attachments && fb->attachments[0]) {
      const struct pvr_image *img = pvr_image_view_get_image(fb->attachments[0]);
      if (img) {
         pbe_info.emptytile = false;
         pbe_info.surface_addr = img->dev_addr;
         pbe_info.packmode = VOLCANIC_PBESTATE_PACKMODE_U8U8U8U8;
         pbe_info.mrt_index = 0U;
         pbe_info.source_pos = VOLCANIC_PBESTATE_SOURCE_POS_START_BIT0;
         pbe_info.source_format =
            VOLCANIC_PBESTATE_SOURCE_FORMAT_8_OR_RAW_PER_CHANNEL;
         pbe_info.norm = true;
         pbe_info.linestride = MAX2(img->planes[0].physical_extent.width, 1U);
         pbe_info.size_x_log2 = util_logbase2_ceil(MAX2(width, 1U));
         pbe_info.size_y_log2 = util_logbase2_ceil(MAX2(height, 1U));
         pbe_info.size_z_log2 = 0U;
         pbe_info.memlayout = img->memlayout == PVR_MEMLAYOUT_LINEAR
                                 ? VOLCANIC_PBESTATE_MEMLAYOUT_STRIDE
                                 : VOLCANIC_PBESTATE_MEMLAYOUT_TWIDDLED_2D;
         pbe_info.tirt_enable = true;
         pbe_info.minclip_x = 0U;
         pbe_info.maxclip_x = width > 0U ? width - 1U : 0U;
         pbe_info.minclip_y = 0U;
         pbe_info.maxclip_y = height > 0U ? height - 1U : 0U;
      }
   }

   pvr_volcanic_pack_pbe_state_words(&pbe_info, sub_cmd->pbe_state_words);
   pvr_volcanic_pack_pbe_reg_words(&pbe_info, sub_cmd->pbe_reg_words);
}

static void pvr_volcanic_emit_dce_draw_common(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   bool indexed,
   const void *draw_data,
   size_t draw_data_size)
{
   struct pvr_volcanic_sub_cmd *sub_cmd = cmd_buffer->current_sub_cmd;
   const struct pvr_volcanic_pipeline *pipe = cmd_buffer->gfx_pipeline;
   if (!sub_cmd || sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS)
      return;

   const uint32_t fb_w = MAX2(sub_cmd->fb_width, 1U);
   const uint32_t fb_h = MAX2(sub_cmd->fb_height, 1U);
   const VkViewport vp =
      cmd_buffer->viewport_set
         ? cmd_buffer->viewport
         : (pipe && pipe->graphics.has_static_viewport
               ? pipe->graphics.static_viewport
               : (VkViewport){ 0.0f, 0.0f, (float)fb_w, (float)fb_h, 0.0f, 1.0f });
   const VkRect2D sc =
      cmd_buffer->scissor_set
         ? cmd_buffer->scissor
         : (pipe && pipe->graphics.has_static_scissor
               ? pipe->graphics.static_scissor
               : (VkRect2D){ { 0, 0 }, { fb_w, fb_h } });

   /* 1. Upload 16-byte indirect Pixel Shader Descriptor Table entry. */
   uint64_t ps_entry[2] = { 0 };
   pvr_volcanic_pack_pixel_shader_table_entry(PVR_DEV_ADDR(0U),
                                              PVR_DEV_ADDR(0U),
                                              4U,
                                              0U,
                                              64U,
                                              ps_entry);
   struct pvr_bo *ps_tbl_bo =
      pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                          sizeof(ps_entry),
                                          16U,
                                          ps_entry);
   if (!ps_tbl_bo)
      return;

   /* 2. Pack and upload 23-dword Volcanic single-viewport PPP_STATE (0x00ff0d87). */
   const struct pvr_volcanic_ppp_single_vp_info ppp_info = {
      .dce_scissor_active = true,
      .upass = 0xffU,
      .two_sided = false,
      .db_enable = pipe ? pipe->graphics.depth_bias_enable : false,
      .sc_enable = true,
      .objtype = VOLCANIC_TA_OBJTYPE_TRIANGLE,
      .passtype = VOLCANIC_TA_PASSTYPE_OPAQUE,
      .tag_write_disable = false,
      .depth_write_disable = pipe ? !pipe->graphics.depth_write_enable : true,
      .depth_cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
      .point_line_width = 16U,
      .stencil_ref = 0U,
      .pds_data_addr = PVR_DEV_ADDR(0U),
      .shader_table_index = 0U,
      .fsr_width_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
      .fsr_height_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
      .region_clip_left = 0U,
      .region_clip_right = ((fb_w + 31U) >> 5) - 1U,
      .region_clip_top = 0U,
      .region_clip_bottom = ((fb_h + 31U) >> 5) - 1U,
      .viewport_a = {
         vp.x + vp.width * 0.5f,
         vp.width * 0.5f,
         vp.y + vp.height * 0.5f,
         vp.height * 0.5f,
         vp.minDepth,
         vp.maxDepth - vp.minDepth,
      },
      .wclamp = 0x29e12e13U,
      .vtxsize = 4U,
      .rhw_pres = true,
      .winding_ccw =
         pipe ? (pipe->graphics.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE)
              : true,
      .pres_prim_id_mode = true,
      .clip_mode = true,
      .cullmode = pipe ? pvr_volcanic_ta_cullmode(pipe->graphics.cull_mode,
                                                  pipe->graphics.front_face)
                       : VOLCANIC_TA_CULLMODE_NO_CULLING,
   };
   uint32_t ppp_words[23] = { 0 };
   uint32_t ppp_count =
      pvr_volcanic_pack_ppp_single_viewport_state(&ppp_info,
                                                  ppp_words,
                                                  ARRAY_SIZE(ppp_words));
   struct pvr_bo *ppp_bo =
      pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                          PVR_DW_TO_BYTES(ppp_count),
                                          16U,
                                          ppp_words);
   if (!ppp_bo)
      return;

   /* 3. Upload DCE draw-argument descriptor + draw-data struct. */
   uint64_t arg_desc[2] = { 0 };
   uint32_t arg_desc_count = indexed ? 2U : 1U;
   if (indexed)
      pvr_volcanic_dce_indexed_arg_desc(arg_desc);
   else
      arg_desc[0] = pvr_volcanic_dce_non_indexed_arg_desc();

   struct pvr_bo *arg_desc_bo =
      pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                          arg_desc_count * sizeof(uint64_t),
                                          16U,
                                          arg_desc);
   struct pvr_bo *draw_data_bo =
      pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                          draw_data_size,
                                          16U,
                                          draw_data);
   if (!arg_desc_bo || !draw_data_bo)
      return;

   /* 4. Emit 64-bit QWORD DCE packets: PPP_UPDATE + SCISSOR + SHADER + DRAW. */
   uint64_t vs_qws[3] = { 0 };
   const struct pvr_volcanic_dce_shader_info vs_info = {
      .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
      .present = true,
      .max_instances = 128U,
      .vertex_output_stride = 4U,
      .output_size = 4U,
      .input_size = 1U,
      .cam_vertex_count = 32U,
      .cam_size = 0U,
      .usc_unified_size = 1U,
      .pds_data_size = 1U,
      .pds_temp_size = 0U,
      .pds_code_addr = PVR_DEV_ADDR(0U),
      .pds_data_addr = PVR_DEV_ADDR(0U),
   };
   pvr_volcanic_pack_dce_shader_state(&vs_info, vs_qws);

   uint64_t draw_qws[5] = { 0 };
   const struct pvr_volcanic_dce_draw_info dinfo = {
      .primitive_topology =
         pvr_volcanic_dce_topology(pipe ? pipe->graphics.topology
                                        : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
      .degen_cull_enable = true,
      .arg_desc_count = arg_desc_count,
      .arg_desc_addr = arg_desc_bo->vma->dev_addr,
      .split_count = 0xfcU,
      .draw_data_addr = draw_data_bo->vma->dev_addr,
   };
   const uint32_t draw_qw_count = pvr_volcanic_pack_dce_draw(&dinfo, draw_qws);

   const uint32_t total_qws = 1U + 2U + 1U + 3U + draw_qw_count;
   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint64_t *dst =
      pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, total_qws * 2U);
   if (dst) {
      uint32_t q = 0U;
      dst[q++] = pvr_volcanic_pack_dce_ppp_state_update(ppp_bo->vma->dev_addr,
                                                        ppp_count);
      dst[q++] = pvr_volcanic_pack_dce_scissor_hdr(1U,
                                                   VOLCANIC_DCE_SCISSOR_TABLE_USER);
      dst[q++] = pvr_volcanic_pack_dce_scissor_rect(
         (uint16_t)MAX2(sc.offset.x, 0),
         (uint16_t)(MAX2(sc.offset.x, 0) + MAX2(sc.extent.width, 1U) - 1U),
         (uint16_t)MAX2(sc.offset.y, 0),
         (uint16_t)(MAX2(sc.offset.y, 0) + MAX2(sc.extent.height, 1U) - 1U));
      dst[q++] = pvr_volcanic_pack_dce_scissor_dbias_emit(1U, false, true);
      memcpy(&dst[q], vs_qws, sizeof(vs_qws));
      q += 3U;
      memcpy(&dst[q], draw_qws, draw_qw_count * sizeof(uint64_t));
      q += draw_qw_count;
      assert(q == total_qws);

      sub_cmd->dce_qword_count += total_qws;
      sub_cmd->ppp_state_count++;
      sub_cmd->draw_count++;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
}

void PVR_PER_ARCH(CmdBeginRenderPass2)(
   VkCommandBuffer commandBuffer,
   const VkRenderPassBeginInfo *pRenderPassBegin,
   const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, pRenderPassBegin->renderPass);
   VK_FROM_HANDLE(pvr_volcanic_framebuffer, fb, pRenderPassBegin->framebuffer);

   (void)pSubpassBeginInfo;

   cmd_buffer->render_pass = pass;
   cmd_buffer->framebuffer = fb;
   cmd_buffer->in_render_pass = true;

   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                            PVR_SUB_CMD_TYPE_GRAPHICS);
   if (sub_cmd) {
      const uint32_t w = fb ? fb->width : pRenderPassBegin->renderArea.extent.width;
      const uint32_t h = fb ? fb->height : pRenderPassBegin->renderArea.extent.height;
      pvr_volcanic_setup_render_pass_pbe_isp(sub_cmd, fb, w, h);
   }
}

void PVR_PER_ARCH(CmdNextSubpass2)(VkCommandBuffer commandBuffer,
                                   const VkSubpassBeginInfo *pSubpassBeginInfo,
                                   const VkSubpassEndInfo *pSubpassEndInfo)
{
   (void)commandBuffer;
   (void)pSubpassBeginInfo;
   (void)pSubpassEndInfo;
}

void PVR_PER_ARCH(CmdEndRenderPass2)(VkCommandBuffer commandBuffer,
                                     const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   (void)pSubpassEndInfo;
   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);
   cmd_buffer->in_render_pass = false;
   cmd_buffer->render_pass = NULL;
   cmd_buffer->framebuffer = NULL;
}

void PVR_PER_ARCH(CmdBeginRendering)(VkCommandBuffer commandBuffer,
                                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   cmd_buffer->in_render_pass = true;
   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                            PVR_SUB_CMD_TYPE_GRAPHICS);
   if (sub_cmd && pRenderingInfo) {
      pvr_volcanic_setup_render_pass_pbe_isp(
         sub_cmd,
         NULL,
         pRenderingInfo->renderArea.extent.width,
         pRenderingInfo->renderArea.extent.height);
   }
}

void PVR_PER_ARCH(CmdEndRendering)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);
   cmd_buffer->in_render_pass = false;
}

void PVR_PER_ARCH(CmdDraw)(VkCommandBuffer commandBuffer,
                           uint32_t vertexCount,
                           uint32_t instanceCount,
                           uint32_t firstVertex,
                           uint32_t firstInstance)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   const struct pvr_volcanic_dce_non_indexed_draw_data draw_data = {
      .vertex_count = vertexCount,
      .instance_count = instanceCount,
      .first_vertex = firstVertex,
      .first_instance = firstInstance,
   };

   pvr_volcanic_emit_dce_draw_common(cmd_buffer,
                                     false,
                                     &draw_data,
                                     sizeof(draw_data));
}

void PVR_PER_ARCH(CmdDrawIndexed)(VkCommandBuffer commandBuffer,
                                  uint32_t indexCount,
                                  uint32_t instanceCount,
                                  uint32_t firstIndex,
                                  int32_t vertexOffset,
                                  uint32_t firstInstance)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   const struct pvr_volcanic_dce_indexed_draw_data draw_data = {
      .index_buffer_va = cmd_buffer->index_buffer_va.addr,
      .index_buffer_size = cmd_buffer->index_buffer_size,
      .index_type = cmd_buffer->index_type,
      .index_count = indexCount,
      .instance_count = instanceCount,
      .first_index = firstIndex,
      .vertex_offset = vertexOffset,
      .first_instance = firstInstance,
   };

   pvr_volcanic_emit_dce_draw_common(cmd_buffer,
                                     true,
                                     &draw_data,
                                     sizeof(draw_data));
}
