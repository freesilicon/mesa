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
#include "pvr_rt_dataset.h"
#include "util/u_atomic.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_private.h"
#include "util/bitscan.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_log.h"

struct pvr_rt_dataset *
pvr_volcanic_rt_cache_get(struct pvr_device *device,
                          uint32_t width,
                          uint32_t height)
{
   struct pvr_volcanic_rt_cache_entry *cache =
      &device->volcanic_rt_cache.entries[0];
   struct pvr_rt_dataset *rt = NULL;
   const uint32_t samples = 1U;
   const uint32_t layers = 1U;

   width = MAX2(width, 1U);
   height = MAX2(height, 1U);

   simple_mtx_lock(&device->volcanic_rt_cache.mtx);
   for (uint32_t i = 0U; i < device->volcanic_rt_cache.count; i++) {
      if (cache[i].width == width && cache[i].height == height &&
          cache[i].samples == samples && cache[i].layers == layers) {
         rt = cache[i].rt_dataset;
         p_atomic_inc(&rt->ref_count);
         break;
      }
   }
   simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
   if (rt)
      return rt;

   VkResult res = pvr_volcanic_render_target_dataset_create(device,
                                                            width,
                                                            height,
                                                            samples,
                                                            layers,
                                                            &rt);
   if (res != VK_SUCCESS)
      return NULL;

   simple_mtx_lock(&device->volcanic_rt_cache.mtx);
   /* Re-check under lock (another thread may have inserted). */
   for (uint32_t i = 0U; i < device->volcanic_rt_cache.count; i++) {
      if (cache[i].width == width && cache[i].height == height &&
          cache[i].samples == samples && cache[i].layers == layers) {
         struct pvr_rt_dataset *existing = cache[i].rt_dataset;
         p_atomic_inc(&existing->ref_count);
         simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
         pvr_volcanic_render_target_dataset_destroy(rt);
         return existing;
      }
   }
   if (device->volcanic_rt_cache.count >= PVR_VOLCANIC_RT_CACHE_MAX) {
      pvr_volcanic_render_target_dataset_destroy(cache[0].rt_dataset);
      memmove(&cache[0], &cache[1],
              (PVR_VOLCANIC_RT_CACHE_MAX - 1U) * sizeof(cache[0]));
      device->volcanic_rt_cache.count = PVR_VOLCANIC_RT_CACHE_MAX - 1U;
   }
   uint32_t idx = device->volcanic_rt_cache.count++;
   cache[idx].rt_dataset = rt;
   p_atomic_inc(&rt->ref_count);
   cache[idx].width = width;
   cache[idx].height = height;
   cache[idx].samples = samples;
   cache[idx].layers = layers;
   simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
   return rt;
}

void pvr_volcanic_rt_cache_fini(struct pvr_device *device)
{
   simple_mtx_lock(&device->volcanic_rt_cache.mtx);
   for (uint32_t i = 0U; i < device->volcanic_rt_cache.count; i++)
      pvr_volcanic_render_target_dataset_destroy(
         device->volcanic_rt_cache.entries[i].rt_dataset);
   pvr_volcanic_render_target_dataset_destroy(device->volcanic_rt_cache.last_dump);
   device->volcanic_rt_cache.last_dump = NULL;
   device->volcanic_rt_cache.count = 0U;
   simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
}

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
      csb->pvr_bo
         ? 16U * 1024U
         : PVR_CMD_BUFFER_CSB_BO_SIZE;
   size_t current_state_update_size = 0;
   struct pvr_bo *pvr_bo;
   VkResult result;

   assert(csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE);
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

      uint32_t link_dwords[2];
      pvr_volcanic_pack_cdm_stream_link(pvr_bo->vma->dev_addr, link_dwords);
      memcpy(csb->next, link_dwords, sizeof(link_dwords));
      csb->next = (uint8_t *)csb->next + sizeof(link_dwords);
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

static struct pvr_bo *pvr_volcanic_cmd_alloc_transient_bo_in_heap(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_winsys_heap *heap,
   size_t size,
   uint64_t alignment,
   const void *init_data)
{
   struct pvr_bo *bo = NULL;
   VkResult result;

   result = pvr_bo_alloc(cmd_buffer->device,
                         heap ? heap : cmd_buffer->device->heaps.general_heap,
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

static struct pvr_bo *pvr_volcanic_cmd_alloc_transient_bo(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   size_t size,
   uint64_t alignment,
   const void *init_data)
{
   return pvr_volcanic_cmd_alloc_transient_bo_in_heap(
      cmd_buffer,
      cmd_buffer->device->heaps.general_heap,
      size,
      alignment,
      init_data);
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
      util_dynarray_foreach(&sub_cmd->transfer_ops, struct pvr_volcanic_transfer_op, op) {
         if (op->kind == PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER)
            vk_free(&cmd_buffer->vk.pool->alloc, op->update_data);
      }
      util_dynarray_fini(&sub_cmd->transfer_ops);
      if (sub_cmd->dce_handle_bo)
         pvr_bo_free(cmd_buffer->device, sub_cmd->dce_handle_bo);
      if (sub_cmd->wait_events)
         vk_free(&cmd_buffer->vk.pool->alloc, sub_cmd->wait_events);
      if (sub_cmd->dce_resident_desc_bo)
         pvr_bo_free(cmd_buffer->device, sub_cmd->dce_resident_desc_bo);
      if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS)
         pvr_volcanic_render_target_dataset_destroy(sub_cmd->rt_dataset);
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
   cmd_buffer->index_buffer_va = PVR_DEV_ADDR_INVALID;
   cmd_buffer->index_buffer_size = 0U;
   cmd_buffer->index_type = VOLCANIC_DCE_INDEX_TYPE_UINT16;
   memset(cmd_buffer->vertex_bindings,
          0,
          sizeof(cmd_buffer->vertex_bindings));
   cmd_buffer->vertex_bindings_mask = 0U;
   cmd_buffer->push_constants_size = 0U;
   cmd_buffer->scratch_bo = NULL;
   cmd_buffer->scratch_bo_size = 0U;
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

   /* Opt-in G4-A.2 IPP-stall bisect overrides (strictly NO-OP when unset). */
   {
      const char *g4a2_bisect = getenv("PVR_VOLCANIC_G4A2_BISECT");
      if (g4a2_bisect && sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
          sub_cmd->draw_count > 0U) {
         if (strcmp(g4a2_bisect, "no_bgnd") == 0)
            memset(sub_cmd->pds_bgnd, 0, sizeof(sub_cmd->pds_bgnd));
         else if (strcmp(g4a2_bisect, "tif_1") == 0 ||
                  strcmp(g4a2_bisect, "so0_zero_tif1") == 0)
            sub_cmd->isp_ctl =
               pvr_volcanic_pack_cr_isp_ctl(0x0001U, 0x7540U);
         else if (strcmp(g4a2_bisect, "tif_7") == 0)
            sub_cmd->isp_ctl =
               pvr_volcanic_pack_cr_isp_ctl(0x0007U, 0x7540U);
      }
   }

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
              (sub_cmd->control_stream.deferred_cs_mem.size ||
               sub_cmd->color_clear_mask != 0U || sub_cmd->depth_clear ||
               sub_cmd->stencil_clear)) {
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
         /* Opt-in: PVR_VOLCANIC_G4A2_BISECT=dce_barrier_term emits a
          * DCE_BARRIER QWORD immediately before PPP_TERMINATE. */
         {
            const char *term_bisect = getenv("PVR_VOLCANIC_G4A2_BISECT");
            if (term_bisect && strcmp(term_bisect, "dce_barrier_term") == 0) {
               uint64_t *bw =
                  pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 2U);
               if (bw) {
                  *bw = pvr_volcanic_pack_dce_barrier();
               }
            }
         }
         uint64_t *qw = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 2U);
         if (qw) {
            *qw = pvr_volcanic_pack_dce_ppp_state_update(term_bo->vma->dev_addr,
                                                         3U);
         }
      }

      /* Populate Volcanic DCE Handle Buffer (Buffer A) + 16-byte Resident
       * Descriptor (Buffer C) & State Block (Buffer B) in general_heap (full
       * 40-bit VAs), while DCE_HANDLE_ENTRY[31:0] encodes the 8-byte-aligned
       * component stream offset relative to vdm_dce_heap (0xEB_0000_0000).
       */
      struct pvr_winsys_heap *dce_heap = cmd_buffer->device->heaps.vdm_dce_heap;
      struct util_dynarray *words = &sub_cmd->control_stream.deferred_cs_mem;
      if (sub_cmd->control_stream.status != VK_SUCCESS)
         cmd_buffer->status = sub_cmd->control_stream.status;
      if (cmd_buffer->status != VK_SUCCESS) {
         cmd_buffer->current_sub_cmd = NULL;
         return cmd_buffer->status;
      }
      assert(words->size && words->size % sizeof(uint64_t) == 0);
      struct pvr_bo *stream = pvr_volcanic_cmd_alloc_transient_bo_in_heap(
         cmd_buffer, dce_heap, words->size, 128U, words->data);
      if (!stream) {
         cmd_buffer->current_sub_cmd = NULL;
         return cmd_buffer->status;
      }
      const uint32_t qword_count = words->size / sizeof(uint64_t);
      sub_cmd->control_stream.start = stream->bo->map;
      sub_cmd->control_stream.next = (uint8_t *)stream->bo->map + words->size;
      util_dynarray_fini(words);
      const pvr_dev_addr_t stream_addr = stream->vma->dev_addr;
      /* Each draw commits a viewport scissor and depth-bias/sample mask.
       * Keep the TA output tables alive through this job's fragment phase.
       */
      const size_t size =
         ALIGN_POT(MAX2((size_t)4096, (size_t)sub_cmd->draw_count * 16), 128);
      struct pvr_bo *tables;
      result = pvr_bo_alloc(cmd_buffer->device, cmd_buffer->device->heaps.general_heap,
                            2 * size, 128, PVR_BO_ALLOC_FLAG_GPU_UNCACHED |
                                           PVR_BO_ALLOC_FLAG_CPU_MAPPED, &tables);
      if (result != VK_SUCCESS) {
         cmd_buffer->current_sub_cmd = NULL;
         cmd_buffer->status = result;
         return result;
      }
      memset(tables->bo->map, 0, 2 * size);
      list_addtail(&tables->link, &cmd_buffer->bo_list);
      sub_cmd->scissor_base = tables->vma->dev_addr;
      sub_cmd->dbias_base = PVR_DEV_ADDR_OFFSET(sub_cmd->scissor_base, size);
      uint64_t stream_off = stream_addr.addr;
      if (dce_heap) {
         assert(stream_addr.addr >= dce_heap->base_addr.addr);
         stream_off = stream_addr.addr - dce_heap->base_addr.addr;
         assert(stream_off < dce_heap->size);
         assert(((stream_off + 7ULL) >> 3) <= UINT64_C(0xffffffff));
      }
      uint64_t handle_entry =
         pvr_volcanic_pack_dce_handle_entry(PVR_DEV_ADDR(stream_off),
                                            qword_count);
      result = pvr_bo_alloc(cmd_buffer->device,
                            cmd_buffer->device->heaps.general_heap,
                            64U,
                            16U,
                            PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                            &sub_cmd->dce_handle_bo);
      if (result == VK_SUCCESS) {
         memset(sub_cmd->dce_handle_bo->bo->map, 0, 64U);
         memcpy(sub_cmd->dce_handle_bo->bo->map,
                &handle_entry,
                sizeof(handle_entry));
         sub_cmd->dce_handle_count = 1U;

         result = pvr_bo_alloc(cmd_buffer->device,
                               cmd_buffer->device->heaps.general_heap,
                               64U,
                               16U,
                               PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                               &sub_cmd->dce_resident_desc_bo);
         if (result == VK_SUCCESS) {
            /* Volcanic 3-buffer DCE layout inside the 64 B BO:
             *   +0x00 (16 B): Buffer C resident descriptor (rdesc[0..1])
             *   +0x20 (16 B): Buffer B state block { 0ULL, handle_count }
             */
            const pvr_dev_addr_t state_va = PVR_DEV_ADDR_OFFSET(
               sub_cmd->dce_resident_desc_bo->vma->dev_addr, 0x20U);
            uint64_t rdesc[2] = { 0 };
            const uint64_t rdesc_state[2] = {
               0ULL,
               (uint64_t)sub_cmd->dce_handle_count,
            };
            pvr_volcanic_pack_dce_resident_desc(
               sub_cmd->dce_handle_bo->vma->dev_addr,
               state_va,
               rdesc);
            memset(sub_cmd->dce_resident_desc_bo->bo->map, 0, 64U);
            memcpy(sub_cmd->dce_resident_desc_bo->bo->map, rdesc, sizeof(rdesc));
            memcpy((uint8_t *)sub_cmd->dce_resident_desc_bo->bo->map + 0x20U,
                   rdesc_state,
                   sizeof(rdesc_state));
         } else {
            cmd_buffer->status = result;
         }
      } else {
         cmd_buffer->status = result;
      }
   }

   cmd_buffer->current_sub_cmd = NULL;
   return result;
}

struct pvr_volcanic_sub_cmd *
pvr_volcanic_cmd_buffer_start_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd_buffer,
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
   sub_cmd->transfer_ops = UTIL_DYNARRAY_INIT;
   if (type == PVR_SUB_CMD_TYPE_COMPUTE) {
      pvr_csb_init(cmd_buffer->device,
                   PVR_CMD_STREAM_TYPE_COMPUTE,
                   &sub_cmd->control_stream);
   } else if (type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      pvr_csb_init(cmd_buffer->device,
                   PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED,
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

   const bool bind_compute =
      (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) != 0U;
   const bool bind_gfx =
      (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) != 0U ||
      !bind_compute;

   unsigned dyn_off = 0U;
   for (uint32_t i = 0U; i < pBindDescriptorSetsInfo->descriptorSetCount; i++) {
      uint32_t set_idx = pBindDescriptorSetsInfo->firstSet + i;
      if (set_idx >= PVR_MAX_DESCRIPTOR_SETS)
         continue;
      VK_FROM_HANDLE(pvr_descriptor_set,
                     set,
                     pBindDescriptorSetsInfo->pDescriptorSets[i]);
      if (bind_compute)
         cmd_buffer->compute_desc_sets[set_idx] = set;
      if (bind_gfx)
         cmd_buffer->gfx_desc_sets[set_idx] = set;
      if (set && set->layout && set->layout->dynamic_buffer_count) {
         unsigned count = set->layout->dynamic_buffer_count;
         assert(count <= PVR_MAX_DYNAMIC_BUFFERS);
         assert(dyn_off + count <= pBindDescriptorSetsInfo->dynamicOffsetCount);
         const uint32_t *offsets = pBindDescriptorSetsInfo->pDynamicOffsets + dyn_off;
         if (bind_compute)
            memcpy(cmd_buffer->compute_dynamic_offsets[set_idx], offsets,
                   count * sizeof(*offsets));
         if (bind_gfx)
            memcpy(cmd_buffer->gfx_dynamic_offsets[set_idx], offsets,
                   count * sizeof(*offsets));
         dyn_off += count;
      }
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

void PVR_PER_ARCH(CmdBindVertexBuffers2)(VkCommandBuffer commandBuffer,
                                         uint32_t firstBinding,
                                         uint32_t bindingCount,
                                         const VkBuffer *pBuffers,
                                         const VkDeviceSize *pOffsets,
                                         const VkDeviceSize *pSizes,
                                         const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   if (!cmd_buffer)
      return;

   for (uint32_t i = 0U; i < bindingCount; i++) {
      uint32_t slot = firstBinding + i;
      if (slot >= PVR_VOLCANIC_MAX_VERTEX_BINDINGS)
         continue;

      VkBuffer buffer_handle = pBuffers ? pBuffers[i] : VK_NULL_HANDLE;
      if (buffer_handle == VK_NULL_HANDLE) {
         cmd_buffer->vertex_bindings[slot].valid = false;
         cmd_buffer->vertex_bindings[slot].dev_addr = PVR_DEV_ADDR_INVALID;
         cmd_buffer->vertex_bindings[slot].size = 0U;
         if (pStrides)
            cmd_buffer->vertex_bindings[slot].stride = pStrides[i];
         cmd_buffer->vertex_bindings_mask &= ~(1U << slot);
         continue;
      }

      VK_FROM_HANDLE(pvr_buffer, buffer, buffer_handle);
      if (!buffer) {
         cmd_buffer->vertex_bindings[slot].valid = false;
         cmd_buffer->vertex_bindings[slot].dev_addr = PVR_DEV_ADDR_INVALID;
         cmd_buffer->vertex_bindings[slot].size = 0U;
         if (pStrides)
            cmd_buffer->vertex_bindings[slot].stride = pStrides[i];
         cmd_buffer->vertex_bindings_mask &= ~(1U << slot);
         continue;
      }

      VkDeviceSize offset = pOffsets ? pOffsets[i] : 0U;
      cmd_buffer->vertex_bindings[slot].dev_addr =
         PVR_DEV_ADDR_OFFSET(buffer->dev_addr, offset);
      cmd_buffer->vertex_bindings[slot].size =
         pSizes ? pSizes[i] : VK_WHOLE_SIZE;
      if (pStrides)
         cmd_buffer->vertex_bindings[slot].stride = pStrides[i];
      cmd_buffer->vertex_bindings[slot].valid = true;
      cmd_buffer->vertex_bindings_mask |= (1U << slot);
   }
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
      vk_buffer_range(&buffer->vk, offset, size);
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

static bool
pvr_volcanic_write_scratch(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                           uint32_t *sh_buf,
                           unsigned total_sh_dw,
                           unsigned scratch_size,
                           pco_range range)
{
   struct pvr_device *device = cmd_buffer->device;
   if (range.count >= 3U && scratch_size > 0U &&
       range.start + 3U <= total_sh_dw) {
      /* Volcanic DXT-48-1536: 6 USC clusters * 64 slots * 128 instances = 49152
       * simultaneous hardware instances; flat_inst_id is clamped to 0..65535.
       * One BO uses the same stride for every shader referencing it.
       */
      const size_t req_bytes =
         ALIGN_POT((size_t)scratch_size * 65536ULL, 4096ULL);
      if (!cmd_buffer->scratch_bo ||
          cmd_buffer->scratch_bo_size < req_bytes) {
         struct pvr_bo *sbo = NULL;
         VkResult sres = pvr_bo_alloc(device,
                                      device->heaps.general_heap,
                                      req_bytes,
                                      4096U,
                                      0U,
                                      &sbo);
         if (sres != VK_SUCCESS || !sbo) {
            cmd_buffer->status = sres != VK_SUCCESS ? sres
                                                    : VK_ERROR_OUT_OF_DEVICE_MEMORY;
            return false;
         }
         list_addtail(&sbo->link, &cmd_buffer->bo_list);
         cmd_buffer->scratch_bo = sbo;
         cmd_buffer->scratch_bo_size = req_bytes;
      }
      const uint64_t sva = cmd_buffer->scratch_bo->vma->dev_addr.addr;
      sh_buf[range.start + 0U] = (uint32_t)(sva & 0xffffffffULL);
      sh_buf[range.start + 1U] = (uint32_t)(sva >> 32);
      sh_buf[range.start + 2U] = cmd_buffer->scratch_bo_size / 65536U;
   }
   return true;
}

static bool
pvr_volcanic_write_static_sampler(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                  uint32_t *image,
                                  unsigned image_size_dw,
                                  pco_range range,
                                  bool input_attachment)
{
   if (!range.count)
      return true;

   const unsigned index_dw = range.start + range.count;
   if (index_dw >= image_size_dw || range.count != PVR_SAMPLER_DESCRIPTOR_SIZE) {
      cmd_buffer->status = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      return false;
   }

   uint64_t words[2];
   pvr_csb_pack (&words[0], TEXSTATE_SAMPLER_WORD0, sampler) {
      sampler.addrmode_u = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.addrmode_v = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.addrmode_w = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.minfilter = VOLCANIC_TEXSTATE_FILTER_POINT;
      sampler.magfilter = VOLCANIC_TEXSTATE_FILTER_POINT;
      sampler.dadjust = VOLCANIC_TEXSTATE_DADJUST_ZERO_UINT;
      sampler.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_DISABLED;
      sampler.maxlod = input_attachment ? 0 :
         BITFIELD_MASK(VOLCANIC_TEXSTATE_CLAMP_INTEGER_BITS +
                       VOLCANIC_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      sampler.non_normalized_coords = input_attachment;
   }
   words[1] = pvr_volcanic_pack_tex_sampler_word1(0);
   struct pvr_winsys_heap *heap = cmd_buffer->device->heaps.texture_state_heap;
   if (!heap)
      heap = cmd_buffer->device->heaps.general_heap;
   struct pvr_bo *bo = pvr_volcanic_cmd_alloc_transient_bo_in_heap(
      cmd_buffer, heap, sizeof(words), 128, words);
   if (!bo)
      return false;

   memcpy(image + range.start, words, sizeof(words));
   image[index_dw] = (bo->vma->dev_addr.addr - heap->base_addr.addr) >> 4;
   return true;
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
       !need_const_pool && !pipeline->compute.point_sampler.count &&
       !pipeline->compute.scratch_info.count)
      return VK_SUCCESS;

   uint32_t bound_sets = 0U;
   u_foreach_bit(s, pipeline->compute.desc_set_used_mask) {
      if (cmd_buffer->compute_desc_sets[s])
         bound_sets |= BITFIELD_BIT(s);
   }

   if (bound_sets == 0U && !need_spill_sh && !need_push_consts &&
       !need_num_wgs && !need_global_shmem && !need_const_pool && !pipeline->compute.point_sampler.count &&
       !pipeline->compute.scratch_info.count) {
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
      const pco_range range = pipeline->compute.desc_set_ranges[s];
      if (set->mapping && range.count && range.start + range.count <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, range.start, range.count);
         memcpy(&sh_img[range.start],
                set->mapping,
                range.count * sizeof(uint32_t));
      }

      const pco_range dyn = pipeline->compute.dynamic_desc_set_ranges[s];
      if (dyn.count && dyn.start + dyn.count <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, dyn.start, dyn.count);
         for (unsigned i = 0; i < dyn.count / 4; i++) {
            struct pvr_buffer_descriptor desc = set->dynamic_buffers[i];
            desc.offset = desc.size ? cmd_buffer->compute_dynamic_offsets[s][i] : 0;
            memcpy(sh_img + dyn.start + 4 * i, &desc, sizeof(desc));
         }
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
   if (!pvr_volcanic_write_scratch(cmd_buffer, sh_img, sh_dwords,
                                   pipeline->compute.scratch_size, pipeline->compute.scratch_info) ||
       !pvr_volcanic_write_static_sampler(cmd_buffer, sh_img, sh_dwords,
                                          pipeline->compute.point_sampler, false))
      return cmd_buffer->status;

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

   if (!src_buf || !dst_buf)
      return;
   if (!device->compute_local_mem_spill_bo ||
       (!(dst_buf->vk.usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) &&
        !cmd_buffer->compute_pipeline)) {
      pvr_volcanic_record_copy_buffer(cmd_buffer, pCopyBufferInfo);
      return;
   }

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

   if (!dst_buf)
      return;
   if (!device->compute_local_mem_spill_bo ||
       (!(dst_buf->vk.usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) &&
        !cmd_buffer->compute_pipeline)) {
      pvr_volcanic_record_fill_buffer(cmd_buffer, _dstBuffer, dstOffset, size, data);
      return;
   }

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

static uint32_t pvr_volcanic_pack_rgba8_unorm(const float rgba[4])
{
   uint32_t packed = 0U;
   for (uint32_t i = 0U; i < 4U; i++) {
      float v = rgba[i];
      if (v < 0.0f)
         v = 0.0f;
      else if (v > 1.0f)
         v = 1.0f;
      uint32_t b = (uint32_t)(v * 255.0f + 0.5f) & 0xffU;
      packed |= (b << (i * 8U));
   }
   return packed;
}

static uint32_t pvr_volcanic_build_eot_usc_path_a(const uint32_t state_words[3],
                                                  uint32_t out[static 16])
{
   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len;
   /* Opt-in: PVR_VOLCANIC_G4A2_BISECT=eot_end_fw0 emits CTRL.END fw=0.
    * PVR_VOLCANIC_G4A2_BISECT=eot_shipping emits the shipping-exact
    * EMITPIX.FREEP triple (end_flag=1, emit_tile_done=0) plus END fw=0.
    * PVR_VOLCANIC_G4A2_BISECT=eot_shipping_fmt2 emits the shipping-exact
    * fmt/wmask variant (fmt_src0=2, fmt_src1=2, write_mask=1) plus END fw=0.
    * PVR_VOLCANIC_G4A2_BISECT=eot_no_wop skips CTRL.WOP before
    * EMITPIX.FREEP (reference single-emit EOT omits WOP on emit 0),
    * keeping default EMITPIX.FREEP and END fw=1.
    * PVR_VOLCANIC_G4A2_BISECT=eot_no_wop_shipping skips CTRL.WOP,
    * emits shipping EMITPIX.FREEP, and END fw=0.
    */
   const char *eot_bisect = getenv("PVR_VOLCANIC_G4A2_BISECT");
   const bool eot_end_fw0 =
      eot_bisect && strcmp(eot_bisect, "eot_end_fw0") == 0;
   const bool eot_shipping =
      eot_bisect && strcmp(eot_bisect, "eot_shipping") == 0;
   const bool eot_shipping_fmt2 =
      eot_bisect && strcmp(eot_bisect, "eot_shipping_fmt2") == 0;
   const bool eot_no_wop =
      eot_bisect && strcmp(eot_bisect, "eot_no_wop") == 0;
   const bool eot_no_wop_shipping =
      eot_bisect && strcmp(eot_bisect, "eot_no_wop_shipping") == 0;

   /* Inline CTRL.LIMM sl0..sl2 <- PBE STATE_WORD0..2 (3 consecutive SLOT regs;
    * 2-dw CTRL.LIMM requires bcc=1 / W1[10]=1 on Volcanic silicon).
    */
   for (uint8_t s = 0U; s < 3U; s++) {
      len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
         .op = PCO_VOLCANIC_CTRL_LIMM,
         .bcc = 1U,
         .dst = s,
         .imm = state_words[s],
         .min_words = 2U,
      }, w);
      assert(len == 2U && n + len <= 16U);
      memcpy(&out[n], w, len * sizeof(uint32_t));
      n += len;
   }

   /* CTRL.WOP (0x8000021c): wait on output partition before PBE emit.
    * Opt-in eot_no_wop and eot_no_wop_shipping skip it (reference
    * single-emit EOT omits WOP on emit 0).
    */
   if (!eot_no_wop && !eot_no_wop_shipping) {
      len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
         .op = PCO_VOLCANIC_CTRL_WOP,
      }, w);
      assert(len == 1U && w[0] == 0x8000021cU);
      out[n++] = w[0];
   }

   /* ISA_PSB_WR wr_mode=3 (EMITPIX.FREEP), src0=sl0, pout0, cc=ALWAYS,
    * sf=D0 (PCO_VOLCANIC_SF_1), fset=1, emit_tile_done (W1[29]). CTRL.END
    * waits on that D0 fence before releasing the pixel partition.
    */
   len = pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_1,
      .fence_set = 1U,
      .wr_mode = 3U,
      .end_flag = (eot_shipping || eot_shipping_fmt2 ||
                   eot_no_wop_shipping),
      .emit_tile_done = !(eot_shipping || eot_shipping_fmt2 ||
                          eot_no_wop_shipping),
      .fmt_src0 = eot_shipping_fmt2 ? 2U : 0U,
      .fmt_src1 = eot_shipping_fmt2 ? 2U : 0U,
      .write_mask = eot_shipping_fmt2 ? 1U : 0U,
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
      .src1 = pco_vreg_none(),
      .pout = 0U,
   }, w);
   assert(len == 3U &&
          w[0] == (eot_shipping_fmt2 ? 0x000270aaU
                                     : (eot_shipping || eot_no_wop_shipping) ? 0x000070aaU : 0x000050aaU) &&
          w[1] == (eot_shipping_fmt2 ? 0x09000030U
                                     : (eot_shipping || eot_no_wop_shipping) ? 0x01000030U : 0x21000030U) &&
          w[2] == (eot_shipping_fmt2 ? 0x8000100eU : 0x8000000eU) &&
          n + len <= 16U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   /* CTRL.END fw=1 (0x8000071c): wait EMITPIX.FREEP's D0 fence.
    * Opt-in PVR_VOLCANIC_G4A2_BISECT=eot_end_fw0, eot_shipping,
    * eot_shipping_fmt2, and eot_no_wop_shipping emit fw=0 (0x8000031c).
    */
   len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = (eot_end_fw0 || eot_shipping ||
                     eot_shipping_fmt2 || eot_no_wop_shipping) ? 0U : 1U,
   }, w);
   assert(len == 1U &&
          w[0] == ((eot_end_fw0 || eot_shipping ||
                    eot_shipping_fmt2 || eot_no_wop_shipping) ? 0x8000031cU : 0x8000071cU));
   out[n++] = w[0];

   return n;
}

static uint32_t pvr_volcanic_build_bgnd_load_usc(uint32_t out[static 24])
{
   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len;

   /* Pack screen-space pixel coordinates (sr27=x, sr29=y) into r0 (sf=W0). */
   out[n++] = 0x4301e1e0U;
   out[n++] = 0xd091a13aU;

   /* Sample all 4 normalized channels (R,G,B,A) from color0 into r0..r3 via
    * indirect TEXSTATE descriptor at sh0 (+0x20 image, +0x00 sampler, sh4=lod).
    * Using chan=0/fcnorm=false would unpack only channel 0 (R) as a raw integer,
    * zeroing G, B, and A on every LOAD_OP_LOAD partial-damage pass.
    */
   len = pco_volcanic_encode_smp(&(struct pco_volcanic_smp){
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_1,
      .fence_wait = 1U,
      .fence_set = 0U,
      .dmn = 1U,
      .lodm = 1U,
      .chan = 3U,
      .sb_mode = 3U,
      .fcnorm = true,
      .img_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0U),
      .smp_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0U),
      .coord = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
      .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
      .lod = pco_vreg(PCO_VOLCANIC_BANK_SH, 4U),
      .img_off = { 1U, 0U, 0U, 0U },
   }, w);
   assert(len == 3U && n + len <= 24U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   /* CTRL.OLCHK (0x800101dc) before pixel-output write. */
   out[n++] = 0x800101dcU;

   /* Drain SMP Desched-Fence D0 (0x0000029c 0x80040000) so r0..r3 are ready. */
   out[n++] = 0x0000029cU;
   out[n++] = 0x80040000U;

   /* MOV PCK U8888 (conv_fmt=59 scale=1, burst_count=4): pack r0..r3 -> r4. */
   len = pco_volcanic_encode_mov(&(struct pco_volcanic_mov){
      .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = 1U,
      .fence_set = 1U,
      .fence_wait = 0U,
      .elem_size = 0U,
      .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4U),
      .src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
      .bst_len = pco_vreg_none(),
      .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0U),
      .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 59U),
      .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4U),
   }, w);
   assert(len > 0U && n + len <= 24U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   /* Drain MOV PCK Desched-Fence D0 before POUTWRITE reads r4. */
   out[n++] = 0x0000029cU;
   out[n++] = 0x80040000U;

   /* ISA_PSB_WR wr_mode=1 (POUTWRITE), pout0 <- r4, sf=D0 (fence_set=1),
    * fw=0 (D0 already drained), end_flag=1.
    */
   len = pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_1,
      .fence_set = 1U,
      .fence_wait = 0U,
      .wr_mode = 1U,
      .end_flag = true,
      .fmt_src0 = 2U,
      .fmt_src1 = 1U,
      .write_mask = 2U,
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4U),
      .src1 = pco_vreg_none(),
      .pout = 0U,
   }, w);
   assert(len > 0U && n + len <= 24U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   /* CTRL.END (0x8000031c) */
   assert(n + 1U <= 24U);
   out[n++] = 0x8000031cU;

   return n;
}

static uint32_t pvr_volcanic_build_bgnd_clear_usc(uint32_t rgba8,
                                                  uint32_t out[static 16])
{
   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len;

   /* CTRL.LIMM sl0, rgba8 (2-dw LIMM requires bcc=1 / W1[10]=1 on Volcanic). */
   len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_LIMM,
      .bcc = 1U,
      .dst = 0U,
      .imm = rgba8,
      .min_words = 2U,
   }, w);
   assert(len == 2U && n + len <= 16U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   /* INT.IADD r0, sl0, sc0 (u32, sf=W0, cc=ALWAYS) */
   len = pco_volcanic_encode_int(&(struct pco_volcanic_int){
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_0,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U32,
   }, w);
   assert(len > 0U && n + len <= 16U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   /* CTRL.OLCHK (0x800101dc) before pixel-output write. */
   len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_OLCHK,
      .imm = 1U,
   }, w);
   assert(len == 1U && w[0] == 0x800101dcU && n + len <= 16U);
   out[n++] = w[0];

   /* ISA_PSB_WR wr_mode=1 (POUTWRITE), pout0 <- r0, sf=D0 (fence_set=1),
    * fw=1 (wait W0), end_flag=1 (0x800076aa).
    */
   len = pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_1,
      .fence_set = 1U,
      .fence_wait = 1U,
      .wr_mode = 1U,
      .end_flag = true,
      .fmt_src0 = 2U,
      .fmt_src1 = 1U,
      .write_mask = 2U,
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
      .src1 = pco_vreg_none(),
      .pout = 0U,
   }, w);
   assert(len == 1U && w[0] == 0x800076aaU && n + len <= 16U);
   out[n++] = w[0];

   /* CTRL.END (0x8000031c) */
   len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_END,
   }, w);
   assert(len == 1U && w[0] == 0x8000031cU);
   out[n++] = w[0];

   return n;
}

static void pvr_volcanic_setup_render_pass_pbe_isp(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   struct pvr_rt_dataset *rt_dataset,
   const struct pvr_image_view *color0_iview,
   uint32_t width,
   uint32_t height)
{
   struct pvr_device *device = cmd_buffer->device;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);

   sub_cmd->rt_dataset = rt_dataset;
   sub_cmd->fb_width = width;
   sub_cmd->fb_height = height;
   sub_cmd->isp_ctl = pvr_volcanic_pack_cr_isp_ctl(0x0004U, 0x7540U);
   /* Opt-in G4-A.2 IPP-stall bisect modes (strictly NO-OP when unset). */
   {
      const char *g4a2_bisect = getenv("PVR_VOLCANIC_G4A2_BISECT");
      if (g4a2_bisect &&
          (strcmp(g4a2_bisect, "tagwrite_disable") == 0 ||
           strcmp(g4a2_bisect, "no_bgnd") == 0 ||
           strcmp(g4a2_bisect, "single_tile_tri") == 0 ||
           strcmp(g4a2_bisect, "tif_1") == 0 ||
           strcmp(g4a2_bisect, "pstbl_entry1_0") == 0 ||
           strcmp(g4a2_bisect, "single_tile_2_5") == 0 ||
           strcmp(g4a2_bisect, "two_tile_tri") == 0 ||
           strcmp(g4a2_bisect, "three_tile_tri") == 0 ||
           strcmp(g4a2_bisect, "true_no_scissor_dbias") == 0 ||
           strcmp(g4a2_bisect, "no_so_cam") == 0 ||
           strcmp(g4a2_bisect, "true_no_scissor_no_so_cam") == 0 ||
           strcmp(g4a2_bisect, "tif_7") == 0 ||
           strcmp(g4a2_bisect, "full_cover_tri") == 0 ||
           strcmp(g4a2_bisect, "eot_end_fw0") == 0 ||
           strcmp(g4a2_bisect, "eot_shipping") == 0 ||
           strcmp(g4a2_bisect, "eot_shipping_fmt2") == 0 ||
           strcmp(g4a2_bisect, "ppp_mode_words") == 0 ||
           strcmp(g4a2_bisect, "ppp_upass_ff") == 0 ||
           strcmp(g4a2_bisect, "ppp_prim_id") == 0 ||
           strcmp(g4a2_bisect, "dce_barrier_term") == 0 ||
           strcmp(g4a2_bisect, "so0_zero") == 0 ||
           strcmp(g4a2_bisect, "so0_zero_tif1") == 0 ||
           strcmp(g4a2_bisect, "eot_no_wop") == 0 ||
           strcmp(g4a2_bisect, "eot_no_wop_shipping") == 0))
         fprintf(stderr, "[pvr-volcanic] bisect=%s\n", g4a2_bisect);
   }
   sub_cmd->isp_xtp_pipe_enable =
      pvr_volcanic_pack_cr_isp_xtp_pipe_enable(VOLCANIC_CR_ISP_XTP_PIPE_WIDTH_4DW);

   struct pvr_volcanic_pbe_info pbe_info = {
      .emptytile = true,
   };

   if (color0_iview) {
      const struct pvr_image *img = pvr_image_view_get_image(color0_iview);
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
         pbe_info.dither = false;
         pbe_info.downscale = false;
         pbe_info.gamma_reg = 0U;
         pbe_info.minclip_x = 0U;
         pbe_info.maxclip_x = width > 0U ? width - 1U : 0U;
         pbe_info.minclip_y = 0U;
         pbe_info.maxclip_y = height > 0U ? height - 1U : 0U;
         pbe_info.zslice = 0U;
         if (img->vk.format == VK_FORMAT_B8G8R8A8_UNORM ||
             img->vk.format == VK_FORMAT_B8G8R8A8_SRGB) {
            /* BGRA store: byte0=B <- shader chan2, byte2=R <- shader chan0. */
            pbe_info.swiz_chan0 = VOLCANIC_PBESTATE_SWIZ_SOURCE_CHAN2;
            pbe_info.swiz_chan1 = VOLCANIC_PBESTATE_SWIZ_SOURCE_CHAN1;
            pbe_info.swiz_chan2 = VOLCANIC_PBESTATE_SWIZ_SOURCE_CHAN0;
            pbe_info.swiz_chan3 = VOLCANIC_PBESTATE_SWIZ_SOURCE_CHAN3;
         }
      }
   }

   pvr_volcanic_pack_pbe_state_words(&pbe_info, sub_cmd->pbe_state_words);
   pvr_volcanic_pack_pbe_reg_words(&pbe_info, sub_cmd->pbe_reg_words);

   /* Upload per-pass EOT Path A USC (inline CTRL.LIMM sl0..sl2 + CTRL.WOP +
    * ISA_PSB_WR wr_mode=3 EMITPIX.FREEP + CTRL.END fw=1, or fw=0 when
    * PVR_VOLCANIC_G4A2_BISECT=eot_end_fw0) and 3-dw DOUTU-only EOT
    * PDS data paired with static DRM_PVR_STATIC_DATA_AREA_EOT (0xF4001002).
    */
   sub_cmd->eot_usc_dwords = pvr_volcanic_build_eot_usc_path_a(
      sub_cmd->pbe_state_words, sub_cmd->eot_usc_words);
   struct pvr_suballoc_bo *eot_usc_bo = NULL;
   VkResult res = pvr_gpu_upload_usc(device,
                                     sub_cmd->eot_usc_words,
                                     sub_cmd->eot_usc_dwords * sizeof(uint32_t),
                                     cache_line_size,
                                     &eot_usc_bo);
   if (res == VK_SUCCESS) {
      list_addtail(&eot_usc_bo->link, &cmd_buffer->suballoc_bo_list);
      const pvr_dev_addr_t eot_exec_off = PVR_DEV_ADDR(
         eot_usc_bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
      struct pvr_volcanic_compute_pds_prog eot_pds = { 0 };
      pvr_volcanic_emit_eot_pds(eot_exec_off, 0U, &eot_pds);

      struct pvr_pds_upload eot_upload = { 0 };
      res = pvr_gpu_upload_pds(device,
                               eot_pds.data,
                               eot_pds.data_size_dw,
                               16U,
                               NULL,
                               0U,
                               0U,
                               16U,
                               &eot_upload);
      if (res == VK_SUCCESS) {
         list_addtail(&eot_upload.pvr_bo->link, &cmd_buffer->suballoc_bo_list);
         sub_cmd->eot_pds_data_offset = eot_upload.data_offset;
      } else {
         cmd_buffer->status = res;
      }
   } else {
      cmd_buffer->status = res;
   }

   /* Upload BGND Clear USC + combined 36B PDS blob when color attachment 0 has LOAD_OP_CLEAR. */
   memset(sub_cmd->pds_bgnd, 0, sizeof(sub_cmd->pds_bgnd));
   memset(sub_cmd->bgnd_pds_blob, 0, sizeof(sub_cmd->bgnd_pds_blob));
   sub_cmd->bgnd_usc_dwords = 0U;
   if ((sub_cmd->color_clear_mask & 1U) != 0U) {
      const float default_clear[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
      const float *cf = (sub_cmd->clear_value_count > 0U)
                           ? sub_cmd->clear_values[0].color.float32
                           : default_clear;
      const uint32_t clear_rgba8 = pvr_volcanic_pack_rgba8_unorm(cf);
      sub_cmd->bgnd_usc_dwords =
         pvr_volcanic_build_bgnd_clear_usc(clear_rgba8, sub_cmd->bgnd_usc_words);

      struct pvr_suballoc_bo *bgnd_usc_bo = NULL;
      res = pvr_gpu_upload_usc(device,
                               sub_cmd->bgnd_usc_words,
                               sub_cmd->bgnd_usc_dwords * sizeof(uint32_t),
                               cache_line_size,
                               &bgnd_usc_bo);
      if (res == VK_SUCCESS) {
         list_addtail(&bgnd_usc_bo->link, &cmd_buffer->suballoc_bo_list);
         const pvr_dev_addr_t bgnd_exec_off = PVR_DEV_ADDR(
            bgnd_usc_bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
         struct pvr_volcanic_compute_pds_prog bgnd_pds = { 0 };
         pvr_volcanic_emit_fragment_pds(bgnd_exec_off, 2U, false, &bgnd_pds);
         assert(bgnd_pds.data_size_dw == 3U && bgnd_pds.code_size_dw == 1U &&
                bgnd_pds.code[0] == 0xf4001002U);

         /* Hardware CR_PDS_BGND0_BASE.shader_addr expects a contiguous 36B
          * (9-dword) combined Fragment-Primary PDS blob: fixed 32B data
          * segment (dw[0..2] = DOUTU data, dw[3..7] = 0) + code at +0x20.
          */
         uint32_t bgnd_blob[9] = { 0 };
         bgnd_blob[0] = bgnd_pds.data[0];
         bgnd_blob[1] = bgnd_pds.data[1];
         bgnd_blob[2] = bgnd_pds.data[2];
         bgnd_blob[8] = bgnd_pds.code[0];
         memcpy(sub_cmd->bgnd_pds_blob, bgnd_blob, sizeof(bgnd_blob));

         struct pvr_pds_upload bgnd_upload = { 0 };
         res = pvr_gpu_upload_pds(device,
                                  bgnd_blob,
                                  ARRAY_SIZE(bgnd_blob),
                                  16U,
                                  NULL,
                                  0U,
                                  0U,
                                  16U,
                                  &bgnd_upload);
         if (res == VK_SUCCESS) {
            list_addtail(&bgnd_upload.pvr_bo->link, &cmd_buffer->suballoc_bo_list);
            pvr_volcanic_pack_pds_bgnd(
               bgnd_upload.data_offset, /* shader_addr [31:4]: combined 36B blob */
               0ULL,                    /* texunicode_addr [63:36]: unused */
               0ULL,                    /* texturedata_addr: unused */
               0U,                      /* usc_shared_bytes: 0 (inline LIMM) */
               0U,                      /* tex_pds_temps: 0 */
               0U,                      /* tex_pds_data_dw: 0 (skip tex PDS) */
               sub_cmd->pds_bgnd);
         } else {
            cmd_buffer->status = res;
         }
      } else {
         cmd_buffer->status = res;
      }
   }

   /* Packet 54 §3: LOAD_OP_LOAD BGND texture-load path. */
   if ((sub_cmd->color_clear_mask & 1U) == 0U &&
       (sub_cmd->color_load_mask & 1U) != 0U && color0_iview &&
       device->heaps.texture_state_heap != NULL) {
      const struct pvr_image_view *color0 = color0_iview;
      uint8_t tex_block[64] = { 0 };
      /* +0x00..+0x0f: sampler descriptor. */
      const uint64_t sampler_words[2] = { 0x0112401fffffefffULL, 0ULL };
      memcpy(tex_block, sampler_words, 16U);
      /* +0x20..+0x3f: color0 IMAGE_WORD0..3 (exact VA/stride/dims/format). */
      memcpy(tex_block + 0x20, color0->image_state[0].words, 16U);
      memcpy(tex_block + 0x30, color0->image_state[0].meta, 16U);
      struct pvr_bo *tex_bo = pvr_volcanic_cmd_alloc_transient_bo_in_heap(
         cmd_buffer, device->heaps.texture_state_heap, 64U, 32U, tex_block);
      if (tex_bo) {
         uint32_t sh[8] = { 0 };
         sh[0] = (uint32_t)((tex_bo->vma->dev_addr.addr -
                             device->heaps.texture_state_heap->base_addr.addr) >> 4);
         struct pvr_bo *sh_bo = pvr_volcanic_cmd_alloc_transient_bo(
            cmd_buffer, 8U * sizeof(uint32_t), 16U, sh);
         if (sh_bo) {
            struct pvr_volcanic_compute_pds_prog bgnd_tex_pds = { 0 };
            pvr_volcanic_emit_sh_dma_pds(sh_bo->vma->dev_addr, 8U, &bgnd_tex_pds);
            struct pvr_pds_upload tex_up = { 0 };
            res = pvr_gpu_upload_pds(device,
                                     bgnd_tex_pds.data,
                                     bgnd_tex_pds.data_size_dw,
                                     16U,
                                     bgnd_tex_pds.code,
                                     bgnd_tex_pds.code_size_dw,
                                     16U,
                                     16U,
                                     &tex_up);
            if (res == VK_SUCCESS) {
               list_addtail(&tex_up.pvr_bo->link,
                            &cmd_buffer->suballoc_bo_list);
               uint32_t bgnd_load_usc[24] = { 0 };
               const uint32_t bgnd_load_dwords =
                  pvr_volcanic_build_bgnd_load_usc(bgnd_load_usc);
               struct pvr_suballoc_bo *bgnd_usc_bo = NULL;
               res = pvr_gpu_upload_usc(device,
                                        bgnd_load_usc,
                                        bgnd_load_dwords * sizeof(uint32_t),
                                        cache_line_size,
                                        &bgnd_usc_bo);
               if (res == VK_SUCCESS) {
                  list_addtail(&bgnd_usc_bo->link,
                               &cmd_buffer->suballoc_bo_list);
                  const pvr_dev_addr_t bgnd_exec_off = PVR_DEV_ADDR(
                     bgnd_usc_bo->dev_addr.addr -
                     device->heaps.usc_heap->base_addr.addr);
                  struct pvr_volcanic_compute_pds_prog bgnd_pds = { 0 };
                  pvr_volcanic_emit_fragment_pds(bgnd_exec_off, 6U, false,
                                                 &bgnd_pds);
                  uint32_t bgnd_blob[9] = { 0 };
                  bgnd_blob[0] = bgnd_pds.data[0];
                  bgnd_blob[1] = bgnd_pds.data[1];
                  bgnd_blob[2] = bgnd_pds.data[2];
                  bgnd_blob[8] = bgnd_pds.code[0];
                  memcpy(sub_cmd->bgnd_pds_blob, bgnd_blob, sizeof(bgnd_blob));
                  struct pvr_pds_upload bgnd_up = { 0 };
                  res = pvr_gpu_upload_pds(device,
                                           bgnd_blob,
                                           ARRAY_SIZE(bgnd_blob),
                                           16U,
                                           NULL,
                                           0U,
                                           0U,
                                           16U,
                                           &bgnd_up);
                  if (res == VK_SUCCESS) {
                     list_addtail(&bgnd_up.pvr_bo->link,
                                  &cmd_buffer->suballoc_bo_list);
                     pvr_volcanic_pack_pds_bgnd(
                        bgnd_up.data_offset,
                        tex_up.code_offset,
                        tex_up.data_offset,
                        32U,
                        0U,
                        bgnd_tex_pds.data_size_dw,
                        sub_cmd->pds_bgnd);
                  } else {
                     cmd_buffer->status = res;
                  }
               } else {
                  cmd_buffer->status = res;
               }
            } else {
               cmd_buffer->status = res;
            }
         }
      }
   }
}

/* Shared SH register image builder (Packets 54/55): assemble the full
 * shared-register image from every used descriptor set (static and dynamic
 * UBOs/SSBOs, indirect texture/sampler indices), push constants, and per-stage
 * scratch memory, and upload it with pvr_volcanic_emit_sh_dma_pds() (DOUTD -> SH).
 * Used by BOTH FS and VS. */
static bool pvr_volcanic_build_stage_sh_pds(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_pipeline *pipe,
   bool fragment,
   const bool *desc_set_used,
   const uint32_t *desc_set_sh_start,
   const uint32_t *desc_set_sh_count,
   const uint32_t *desc_set_dyn_sh_start,
   const uint32_t *desc_set_dyn_sh_count,
   uint32_t total_shareds,
   uint32_t push_const_start,
   uint32_t push_const_count,
   uint32_t meta_start,
   uint32_t meta_count,
   uint32_t scratch_size,
   uint32_t scratch_start,
   uint32_t scratch_count,
   struct pvr_volcanic_compute_pds_prog *prog_out,
   pvr_dev_addr_t *code_off_out,
   pvr_dev_addr_t *data_off_out,
   uint32_t *data_dw_out)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct vk_pipeline_layout *pipe_layout = pipe->layout;
   if (total_shareds > 256U) {
      cmd_buffer->status = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      return false;
   }
   const uint32_t total_sh_dw = total_shareds;
   uint32_t sh_buf[256] = { 0 };
   const uint64_t zero_va =
      (device->null_state.zero_bo && device->null_state.zero_bo->vma)
         ? device->null_state.zero_bo->vma->dev_addr.addr
         : 0ULL;
   if (fragment && pipe->graphics.fs_blend_consts_count) {
      const float *values = pipe->graphics.dynamic_blend_constants
         ? cmd_buffer->vk.dynamic_graphics_state.cb.blend_constants
         : pipe->graphics.blend_constants;
      unsigned dst = pipe->graphics.fs_blend_consts_start;
      assert(dst + pipe->graphics.fs_blend_consts_count <= total_sh_dw);
      u_foreach_bit (component, pipe->graphics.fs_blend_consts_needed)
         memcpy(&sh_buf[dst++], &values[component], sizeof(float));
   }
   if (!pvr_volcanic_write_static_sampler(cmd_buffer, sh_buf, total_sh_dw,
                                          fragment ? pipe->graphics.fs_point_sampler
                                                   : pipe->graphics.vs_point_sampler,
                                          false))
      return false;
   if (fragment && !pvr_volcanic_write_static_sampler(cmd_buffer, sh_buf, total_sh_dw,
                                                      pipe->graphics.fs_ia_sampler, true))
      return false;
   if (meta_count > 0U && meta_start < total_sh_dw)
      sh_buf[meta_start] = 0U;
   if (push_const_count > 0U && push_const_start < total_sh_dw) {
      const uint32_t pc_dw =
         MIN2(push_const_count, total_sh_dw - push_const_start);
      const uint32_t pc_bytes =
         MIN2(pc_dw * 4U, (uint32_t)sizeof(cmd_buffer->push_constants));
      memcpy(sh_buf + push_const_start, cmd_buffer->push_constants, pc_bytes);
   }
   if (!pvr_volcanic_write_scratch(cmd_buffer, sh_buf, total_sh_dw, scratch_size,
                                   (pco_range){ .start = scratch_start, .count = scratch_count }))
      return false;

   struct pvr_winsys_heap *tex_state_heap =
      device->heaps.texture_state_heap ? device->heaps.texture_state_heap
                                       : device->heaps.general_heap;

   for (uint32_t s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      (void)desc_set_sh_count;
      (void)desc_set_dyn_sh_count;
      if (!desc_set_used[s])
         continue;
      const struct pvr_descriptor_set *set = cmd_buffer->gfx_desc_sets[s];
      const struct pvr_descriptor_set_layout *layout =
         (set && set->layout)
            ? set->layout
            : ((pipe_layout && s < pipe_layout->set_count &&
                pipe_layout->set_layouts[s])
                  ? vk_to_pvr_descriptor_set_layout(pipe_layout->set_layouts[s])
                  : NULL);
      if (!layout)
         continue;
      const uint32_t sh_base = desc_set_sh_start[s];
      const uint32_t dyn_sh_base = desc_set_dyn_sh_start[s];
      for (uint32_t b = 0U; b < layout->binding_count; b++) {
         const struct pvr_descriptor_set_layout_binding *bind =
            &layout->bindings[b];
         const bool is_dynamic = (bind->dynamic_buffer_idx != ~0U);
         if (!is_dynamic && bind->offset == ~0U)
            continue;
         for (uint32_t elem = 0U; elem < bind->descriptor_count; elem++) {
            if (is_dynamic) {
               const uint32_t dst_dw =
                  dyn_sh_base + (bind->dynamic_buffer_idx + elem) * 4U;
               if (dst_dw + 4U > total_sh_dw)
                  continue;
               uint64_t dyn_addr = 0ULL;
               uint32_t dyn_size = 0U;
               uint32_t dyn_off = 0U;
               if (set) {
                  const struct pvr_buffer_descriptor *desc =
                     &set->dynamic_buffers[bind->dynamic_buffer_idx + elem];
                  /* PCO adds sh[dst_dw + 3] (dyn_off) to sh[dst_dw + 0..1], so
                   * keep desc->addr un-offset here instead of double-adding. */
                  dyn_addr = desc->addr;
                  dyn_size = desc->size;
                  dyn_off = desc->size
                            ? cmd_buffer->gfx_dynamic_offsets[s][bind->dynamic_buffer_idx + elem]
                            : 0U;
               }
               if (dyn_addr == 0ULL && zero_va != 0ULL) {
                  dyn_addr = zero_va;
                  dyn_off = 0U;
               }
               sh_buf[dst_dw + 0U] = (uint32_t)(dyn_addr & 0xffffffffULL);
               sh_buf[dst_dw + 1U] = (uint32_t)(dyn_addr >> 32);
               sh_buf[dst_dw + 2U] = dyn_size;
               sh_buf[dst_dw + 3U] = dyn_off;
               continue;
            }
            const uint32_t src_off = bind->offset + elem * bind->stride;
            const uint32_t dst_dw = sh_base + src_off / 4U;
            const bool words_fit = dst_dw < total_sh_dw;
            switch (bind->type) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
               if (words_fit && dst_dw + 4U <= total_sh_dw) {
                  if (set && set->mapping) {
                     memcpy(sh_buf + dst_dw,
                            (const uint8_t *)set->mapping + src_off,
                            16U);
                  }
                  if (sh_buf[dst_dw + 0U] == 0U && sh_buf[dst_dw + 1U] == 0U &&
                      zero_va != 0ULL) {
                     sh_buf[dst_dw + 0U] = (uint32_t)(zero_va & 0xffffffffULL);
                     sh_buf[dst_dw + 1U] = (uint32_t)(zero_va >> 32);
                  }
               }
               break;
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
               if (!set || !set->mapping)
                  break;
               uint8_t tex_desc[48] = { 0 };
               memcpy(tex_desc,
                      (const uint8_t *)set->mapping + src_off,
                      32U);
               memcpy(tex_desc + 32U,
                      (const uint8_t *)set->mapping + src_off +
                         sizeof(struct pvr_image_descriptor),
                      16U);
               struct pvr_bo *tex_state_bo =
                  pvr_volcanic_cmd_alloc_transient_bo_in_heap(cmd_buffer,
                                                              tex_state_heap,
                                                              sizeof(tex_desc),
                                                              128U,
                                                              tex_desc);
               if (!tex_state_bo)
                  return false;
               const uint32_t img_idx = (uint32_t)(
                  (tex_state_bo->vma->dev_addr.addr -
                   tex_state_heap->base_addr.addr) >> 4);
               const uint32_t smp_idx = img_idx + 2U;
               if (words_fit && dst_dw + 12U <= total_sh_dw) {
                  sh_buf[dst_dw + 0U] = img_idx;
                  sh_buf[dst_dw + 8U] = smp_idx;
               }
               break;
            }
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
               if (!set || !set->mapping)
                  break;
               struct pvr_bo *tex_state_bo =
                  pvr_volcanic_cmd_alloc_transient_bo_in_heap(cmd_buffer,
                                                              tex_state_heap,
                                                              32U,
                                                              128U,
                                                              (const uint8_t *)
                                                                 set->mapping +
                                                                 src_off);
               if (!tex_state_bo)
                  return false;
               const uint32_t img_idx = (uint32_t)(
                  (tex_state_bo->vma->dev_addr.addr -
                   tex_state_heap->base_addr.addr) >> 4);
               if (words_fit)
                  sh_buf[dst_dw + 0U] = img_idx;
               break;
            }
            case VK_DESCRIPTOR_TYPE_SAMPLER: {
               if (!set || !set->mapping)
                  break;
               struct pvr_bo *tex_state_bo =
                  pvr_volcanic_cmd_alloc_transient_bo_in_heap(cmd_buffer,
                                                              tex_state_heap,
                                                              16U,
                                                              128U,
                                                              (const uint8_t *)
                                                                 set->mapping +
                                                                 src_off);
               if (!tex_state_bo)
                  return false;
               const uint32_t smp_idx = (uint32_t)(
                  (tex_state_bo->vma->dev_addr.addr -
                   tex_state_heap->base_addr.addr) >> 4);
               if (words_fit)
                  sh_buf[dst_dw + 0U] = smp_idx;
               break;
            }
            default:
               break;
            }
         }
      }
   }

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] sh_buf(%udw scratch=%u@sh%u+%u):",
              total_sh_dw,
              scratch_size,
              scratch_start,
              scratch_count);
      for (uint32_t i = 0U; i < total_sh_dw; i++)
         fprintf(stderr, " %08x", sh_buf[i]);
      fprintf(stderr, "\n");
   }

   struct pvr_bo *sh_bo = pvr_volcanic_cmd_alloc_transient_bo(
      cmd_buffer, total_sh_dw * sizeof(uint32_t), 16U, sh_buf);
   if (!sh_bo)
      return false;
   pvr_volcanic_emit_sh_dma_pds(sh_bo->vma->dev_addr, total_sh_dw, prog_out);
   struct pvr_pds_upload sh_up = { 0 };
   const VkResult sh_res = pvr_gpu_upload_pds(device,
                                              prog_out->data,
                                              prog_out->data_size_dw,
                                              16U,
                                              prog_out->code,
                                              prog_out->code_size_dw,
                                              16U,
                                              16U,
                                              &sh_up);
   if (sh_res != VK_SUCCESS) {
      cmd_buffer->status = sh_res;
      return false;
   }
   list_addtail(&sh_up.pvr_bo->link, &cmd_buffer->suballoc_bo_list);
   *code_off_out = PVR_DEV_ADDR(sh_up.code_offset);
   *data_off_out = PVR_DEV_ADDR(sh_up.data_offset);
   *data_dw_out = prog_out->data_size_dw;
   return true;
}

static struct pvr_suballoc_bo *
pvr_volcanic_upload_pixel_shader_entry(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                       const uint64_t entry[static 2])
{
   struct pvr_suballoc_bo *bo;
   struct pvr_suballocator *allocator = &cmd_buffer->device->suballoc_pds_indirect;
   if (!allocator->heap) {
      cmd_buffer->status = VK_ERROR_FEATURE_NOT_PRESENT;
      return NULL;
   }
   VkResult result = pvr_bo_suballoc(allocator, 16, 16, false, &bo);
   if (result != VK_SUCCESS) {
      cmd_buffer->status = result;
      return NULL;
   }
   memcpy(pvr_bo_suballoc_get_map_addr(bo), entry, 16);
   list_addtail(&bo->link, &cmd_buffer->suballoc_bo_list);
   return bo;
}

static void pvr_volcanic_emit_dce_draw_common(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   bool indexed,
   const void *draw_data,
   size_t draw_data_size)
{
   struct pvr_volcanic_sub_cmd *sub_cmd = cmd_buffer->current_sub_cmd;
   const struct pvr_volcanic_pipeline *pipe = cmd_buffer->gfx_pipeline;
   struct pvr_device *device = cmd_buffer->device;
   if (!sub_cmd || sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS)
      return;
   if (pipe && (pipe->graphics.vs_encode_failed || pipe->graphics.fs_encode_failed)) {
      mesa_loge("pvr-volcanic: skipping draw with failed shader encode (vs=%d fs=%d)",
                pipe->graphics.vs_encode_failed,
                pipe->graphics.fs_encode_failed);
      return;
   }

   const uint32_t fb_w = MAX2(sub_cmd->fb_width, 1U);
   const uint32_t fb_h = MAX2(sub_cmd->fb_height, 1U);
   const struct vk_dynamic_graphics_state *dyn = &cmd_buffer->vk.dynamic_graphics_state;
   VkViewport vp = { 0, 0, fb_w, fb_h, 0, 1 };
   VkRect2D sc = { { 0, 0 }, { fb_w, fb_h } };
   if (pipe && pipe->graphics.has_static_viewport)
      vp = pipe->graphics.static_viewport;
   else if (BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_VP_VIEWPORTS))
      vp = dyn->vp.viewports[0];
   if (pipe && pipe->graphics.has_static_scissor)
      sc = pipe->graphics.static_scissor;
   else if (BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_VP_SCISSORS))
      sc = dyn->vp.scissors[0];

   /* Optional env-gated bisect hooks (strictly NO-OP when unset). */
   const char *g4a2_bisect = getenv("PVR_VOLCANIC_G4A2_BISECT");
   const bool bisect_ppp_only =
      g4a2_bisect && strcmp(g4a2_bisect, "ppp_only") == 0;
   const bool bisect_scissor_ppp =
      g4a2_bisect && strcmp(g4a2_bisect, "scissor_ppp") == 0;
   const bool bisect_shader_no_draw =
      g4a2_bisect && strcmp(g4a2_bisect, "shader_no_draw") == 0;
   const bool bisect_draw_zero_verts =
      g4a2_bisect && strcmp(g4a2_bisect, "draw_zero_verts") == 0;
   const bool bisect_vs_vdm_sync =
      g4a2_bisect && strcmp(g4a2_bisect, "vs_vdm_sync") == 0;
   const bool bisect_vs_const4_no_doutw =
      g4a2_bisect && strcmp(g4a2_bisect, "vs_const4_no_doutw") == 0;
   const bool bisect_vs_full_no_doutw =
      g4a2_bisect && strcmp(g4a2_bisect, "vs_full_no_doutw") == 0;
   const bool bisect_pstbl_bgnd_blob =
      g4a2_bisect && strcmp(g4a2_bisect, "pstbl_bgnd_blob") == 0;
   const bool bisect_fs_no_scissor =
      g4a2_bisect && strcmp(g4a2_bisect, "fs_no_scissor") == 0;
   const bool bisect_fs_ppp_23dw =
      g4a2_bisect && strcmp(g4a2_bisect, "fs_ppp_23dw") == 0;
   const bool bisect_tagwrite_disable =
      g4a2_bisect && strcmp(g4a2_bisect, "tagwrite_disable") == 0;
   const bool bisect_single_tile_tri =
      g4a2_bisect && strcmp(g4a2_bisect, "single_tile_tri") == 0;
   const bool bisect_single_tile_2_5 =
      g4a2_bisect && strcmp(g4a2_bisect, "single_tile_2_5") == 0;
   const bool bisect_two_tile_tri =
      g4a2_bisect && strcmp(g4a2_bisect, "two_tile_tri") == 0;
   const bool bisect_three_tile_tri =
      g4a2_bisect && strcmp(g4a2_bisect, "three_tile_tri") == 0;
   const bool bisect_full_cover_tri =
      g4a2_bisect && strcmp(g4a2_bisect, "full_cover_tri") == 0;
   const bool bisect_pstbl_entry1_0 =
      g4a2_bisect && strcmp(g4a2_bisect, "pstbl_entry1_0") == 0;
   const bool bisect_true_no_scissor =
      g4a2_bisect &&
      (strcmp(g4a2_bisect, "true_no_scissor_dbias") == 0 ||
       strcmp(g4a2_bisect, "true_no_scissor_no_so_cam") == 0);
   const bool bisect_no_so_cam =
      g4a2_bisect &&
      (strcmp(g4a2_bisect, "no_so_cam") == 0 ||
       strcmp(g4a2_bisect, "true_no_scissor_no_so_cam") == 0);
   const bool bisect_ppp_upass_ff =
      g4a2_bisect && strcmp(g4a2_bisect, "ppp_upass_ff") == 0;
   const bool bisect_ppp_prim_id =
      g4a2_bisect && strcmp(g4a2_bisect, "ppp_prim_id") == 0;
   const bool bisect_ppp_mode_words =
      g4a2_bisect && strcmp(g4a2_bisect, "ppp_mode_words") == 0;
   const bool bisect_so0_zero =
      g4a2_bisect &&
      (strcmp(g4a2_bisect, "so0_zero") == 0 ||
       strcmp(g4a2_bisect, "so0_zero_tif1") == 0);

   /* Strictly opt-in viewport overrides (NO-OP when unset). */
   if (bisect_single_tile_tri) {
      vp.x = 96.0f;
      vp.y = 96.0f;
      vp.width = 32.0f;
      vp.height = 32.0f;
      vp.minDepth = 0.0f;
      vp.maxDepth = 1.0f;
   } else if (bisect_single_tile_2_5) {
      vp = (VkViewport){ .x = 64.0f,
                         .y = 160.0f,
                         .width = 32.0f,
                         .height = 32.0f,
                         .minDepth = 0.0f,
                         .maxDepth = 1.0f };
   } else if (bisect_two_tile_tri) {
      vp = (VkViewport){ .x = 96.0f,
                         .y = 96.0f,
                         .width = 64.0f,
                         .height = 32.0f,
                         .minDepth = 0.0f,
                         .maxDepth = 1.0f };
   } else if (bisect_three_tile_tri) {
      /* Tiles (3,3), (4,3), (5,3): 2 on SPU0 + 1 on SPU1. */
      vp = (VkViewport){ .x = 96.0f,
                         .y = 96.0f,
                         .width = 96.0f,
                         .height = 32.0f,
                         .minDepth = 0.0f,
                         .maxDepth = 1.0f };
   } else if (bisect_full_cover_tri) {
      /* NDC (0,-0.5), (-0.5,0.5), (0.5,0.5) through x=-2W..+3W and
       * y=-2H..+3H. Apex (0.5W, -0.75H), base (-0.75W..1.75W, 1.75H)
       * covers every 32x32 tile of [0..W, 0..H] (6/6 of 96x64).
       */
      vp = (VkViewport){ .x = -(float)fb_w * 2.0f,
                         .y = -(float)fb_h * 2.0f,
                         .width = (float)fb_w * 5.0f,
                         .height = (float)fb_h * 5.0f,
                         .minDepth = 0.0f,
                         .maxDepth = 1.0f };
   }

   /* 1. Upload 16-byte indirect Pixel Shader Descriptor Table entry into
    *    DRM_PVR_HEAP_PDS_INDIRECT (0xED_0000_0000) with real FS PDS blob offset.
    *    ENTRY1.pds_data_size/pds_temp_size and PPP.pds_data_addr belong to the
    *    optional texture/uniform PDS (pds_tex_unicode_base) and remain 0 when
    *    no texture/uniform PDS is bound.
    */
   const bool has_fs_pds =
      pipe && pipe->graphics.fs_pds_primary.pvr_bo != NULL;
   pvr_dev_addr_t fs_pds_blob_off =
      has_fs_pds ? PVR_DEV_ADDR(pipe->graphics.fs_pds_primary.data_offset)
                 : PVR_DEV_ADDR(device->pds_volcanic_doutu_code.code_offset);
   uint32_t bisect_bgnd_blob[9] = { 0 };
   bool have_bisect_bgnd = false;
   if (bisect_pstbl_bgnd_blob) {
      const float default_clear[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
      const float *cf = (sub_cmd->clear_value_count > 0U)
                           ? sub_cmd->clear_values[0].color.float32
                           : default_clear;
      const uint32_t clear_rgba8 = pvr_volcanic_pack_rgba8_unorm(cf);
      uint32_t bgnd_usc_words[16] = { 0 };
      const uint32_t bgnd_usc_dwords =
         pvr_volcanic_build_bgnd_clear_usc(clear_rgba8, bgnd_usc_words);
      const uint32_t cache_line_size =
         pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
      struct pvr_suballoc_bo *bgnd_usc_bo = NULL;
      VkResult res = pvr_gpu_upload_usc(device,
                                        bgnd_usc_words,
                                        bgnd_usc_dwords * sizeof(uint32_t),
                                        cache_line_size,
                                        &bgnd_usc_bo);
      if (res != VK_SUCCESS) {
         cmd_buffer->status = res;
         return;
      }
      list_addtail(&bgnd_usc_bo->link, &cmd_buffer->suballoc_bo_list);
      const pvr_dev_addr_t bgnd_exec_off = PVR_DEV_ADDR(
         bgnd_usc_bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
      struct pvr_volcanic_compute_pds_prog bgnd_pds = { 0 };
      pvr_volcanic_emit_fragment_pds(bgnd_exec_off, 2U, false, &bgnd_pds);
      assert(bgnd_pds.data_size_dw == 3U && bgnd_pds.code_size_dw == 1U &&
             bgnd_pds.code[0] == 0xf4001002U);
      bisect_bgnd_blob[0] = bgnd_pds.data[0];
      bisect_bgnd_blob[1] = bgnd_pds.data[1];
      bisect_bgnd_blob[2] = 0U;
      bisect_bgnd_blob[8] = 0xf4001002U;
      struct pvr_pds_upload bgnd_upload = { 0 };
      res = pvr_gpu_upload_pds(device,
                               bisect_bgnd_blob,
                               ARRAY_SIZE(bisect_bgnd_blob),
                               16U,
                               NULL,
                               0U,
                               0U,
                               16U,
                               &bgnd_upload);
      if (res != VK_SUCCESS) {
         cmd_buffer->status = res;
         return;
      }
      list_addtail(&bgnd_upload.pvr_bo->link,
                   &cmd_buffer->suballoc_bo_list);
      fs_pds_blob_off = PVR_DEV_ADDR(bgnd_upload.data_offset);
      have_bisect_bgnd = true;
   }
   pvr_dev_addr_t fs_tex_pds_code_off = PVR_DEV_ADDR(0U);
   pvr_dev_addr_t fs_tex_pds_data_off = PVR_DEV_ADDR(0U);
   uint32_t fs_tex_pds_data_dw = 0U;
   uint32_t fs_usc_bytes = 0U;

   /* FS shared-register descriptor upload (DOUTD -> SH) via shared helper. */
   if (pipe && pipe->graphics.fs_usc_shareds > 0U) {
      struct pvr_volcanic_compute_pds_prog tex_pds = { 0 };
      pvr_dev_addr_t code_off;
      pvr_dev_addr_t data_off;
      uint32_t data_dw;
      if (!pvr_volcanic_build_stage_sh_pds(cmd_buffer,
                                           pipe,
                                           true,
                                           pipe->graphics.fs_desc_set_used,
                                           pipe->graphics.fs_desc_set_sh_start,
                                           pipe->graphics.fs_desc_set_sh_count,
                                           pipe->graphics.fs_desc_set_dyn_sh_start,
                                           pipe->graphics.fs_desc_set_dyn_sh_count,
                                           pipe->graphics.fs_usc_shareds,
                                           pipe->graphics.fs_push_const_start,
                                           pipe->graphics.fs_push_const_count,
                                           pipe->graphics.fs_meta_start,
                                           pipe->graphics.fs_meta_count,
                                           pipe->graphics.fs_scratch_size,
                                           pipe->graphics.fs_scratch_start,
                                           pipe->graphics.fs_scratch_count,
                                           &tex_pds,
                                           &code_off,
                                           &data_off,
                                           &data_dw))
         return;
      fs_tex_pds_code_off = code_off;
      fs_tex_pds_data_off = data_off;
      fs_tex_pds_data_dw = data_dw;
      fs_usc_bytes = ALIGN_POT(MIN2(pipe->graphics.fs_usc_shareds, 256U) * 4U, 16U);
      if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
         fprintf(stderr,
                 "[pvr-volcanic] fs_tex_pds: (data %udw code %udw) data:",
                 tex_pds.data_size_dw,
                 tex_pds.code_size_dw);
         for (uint32_t dw = 0U; dw < tex_pds.data_size_dw; dw++)
            fprintf(stderr, " %08x", tex_pds.data[dw]);
         fprintf(stderr, " code:");
         for (uint32_t dw = 0U; dw < tex_pds.code_size_dw; dw++)
            fprintf(stderr, " %08x", tex_pds.code[dw]);
         fprintf(stderr, "\n");
      }
   }
   const uint32_t fs_usc_coeffs =
      pipe ? pipe->graphics.fs_usc_coeffs : 0U;
   const pvr_dev_addr_t fs_coeff_off =
      (has_fs_pds && pipe->graphics.fs_coeff_pds.pvr_bo)
         ? PVR_DEV_ADDR(pipe->graphics.fs_coeff_pds.data_offset)
         : PVR_DEV_ADDR(0U);
   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      if (fs_tex_pds_data_off.addr == 0U)
         fprintf(stderr,
                 "[pvr-volcanic] fs_tex_desc: none (fs_tex_pds=0)\n");
      if (pipe && pipe->graphics.fs_coeff_pds.pvr_bo) {
         const struct pvr_pds_upload *coeff = &pipe->graphics.fs_coeff_pds;
         const uint32_t *data = pvr_bo_suballoc_get_map_addr(coeff->pvr_bo);
         const uint32_t *code = data + (coeff->code_offset - coeff->data_offset) / 4;
         fprintf(stderr, "[pvr-volcanic] fs_coeff_pds: (data %udw code %udw) data:",
                 coeff->data_size, coeff->code_size);
         for (unsigned i = 0; i < coeff->data_size; i++)
            fprintf(stderr, " %08x", data[i]);
         fprintf(stderr, " code:");
         for (unsigned i = 0; i < coeff->code_size; i++)
            fprintf(stderr, " %08x", code[i]);
         fprintf(stderr, "\n");
      }
      if (fs_tex_pds_data_off.addr != 0U)
         fprintf(stderr,
                 "[pvr-volcanic] fs_tex_pds: data_off=0x%" PRIx64
                 " code_off=0x%" PRIx64 " data_size_dw=%u\n",
                 fs_tex_pds_data_off.addr,
                 fs_tex_pds_code_off.addr,
                 fs_tex_pds_data_dw);
   }

   uint64_t ps_entry[2] = { 0 };
   pvr_volcanic_pack_pixel_shader_table_entry_ex(
      fs_pds_blob_off,
      fs_tex_pds_code_off,
      fs_coeff_off,
      fs_tex_pds_data_dw,
      pipe ? pipe->graphics.fs_coeff_pds_data_size_dw : 0U,
      fs_usc_bytes,
      fs_usc_coeffs,
      (pipe && pipe->graphics.is_translucent),
      ps_entry);
   /* Strictly opt-in PSTBL ENTRY1 clear (NO-OP when unset). */
   if (bisect_pstbl_entry1_0)
      ps_entry[1] = 0ULL;
   struct pvr_suballoc_bo *ps_tbl_bo =
      pvr_volcanic_upload_pixel_shader_entry(cmd_buffer, ps_entry);
   if (!ps_tbl_bo)
      return;
   const uint32_t shader_table_index =
      (ps_tbl_bo->dev_addr.addr - device->heaps.pds_indirect_heap->base_addr.addr) / 16;

   memcpy(sub_cmd->last_ps_entry, ps_entry, sizeof(ps_entry));
   sub_cmd->last_ps_entry_va = ps_tbl_bo->dev_addr.addr;
   if (have_bisect_bgnd)
      memcpy(sub_cmd->last_fs_pds_blob,
             bisect_bgnd_blob,
             sizeof(sub_cmd->last_fs_pds_blob));
   else if (has_fs_pds)
      memcpy(sub_cmd->last_fs_pds_blob,
             pipe->graphics.fs_pds_blob,
             sizeof(sub_cmd->last_fs_pds_blob));
   else
      memset(sub_cmd->last_fs_pds_blob, 0, sizeof(sub_cmd->last_fs_pds_blob));

   /* 2. Pack and upload Volcanic single-viewport PPP_STATE (22 dw without
    *    texture/uniform PDS data addr, 23 dw with it).
    */
   const uint32_t vs_vtxouts =
      (bisect_vs_vdm_sync || bisect_vs_const4_no_doutw)
         ? 4U
         : ((pipe && pipe->graphics.vs_usc_vtxouts >= 4U)
               ? pipe->graphics.vs_usc_vtxouts
               : 4U);
   const bool sc_inactive =
      (bisect_ppp_only || bisect_fs_no_scissor || bisect_true_no_scissor);
   const bool stencil_enable =
      cmd_buffer->framebuffer && cmd_buffer->framebuffer->has_depth_stencil;
   const struct pvr_volcanic_ppp_single_vp_info ppp_info = {
      .dce_scissor_active = !sc_inactive,
      .upass = (bisect_ppp_upass_ff || bisect_ppp_mode_words) ? 0xFFU : 0U,
      .two_sided = false,
      .db_enable = bisect_true_no_scissor
                      ? false
                      : (pipe ? pipe->graphics.depth_bias_enable : false),
      .sc_enable = !sc_inactive,
      .omit_stream_out_program = bisect_no_so_cam,
      .stream0_ta_output_zero = bisect_so0_zero,
      .stencil_test_enable = stencil_enable,
      .objtype = VOLCANIC_TA_OBJTYPE_TRIANGLE,
      .passtype = (pipe && pipe->graphics.is_translucent)
                     ? VOLCANIC_TA_PASSTYPE_TRANSLUCENT
                     : VOLCANIC_TA_PASSTYPE_OPAQUE,
      .tag_write_disable = bisect_tagwrite_disable,
      .depth_write_disable = pipe ? !pipe->graphics.depth_write_enable : true,
      .depth_cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
      .point_line_width = 15U,
      .stencil_ref = 0U,
      .pds_data_addr = fs_tex_pds_data_off,
      .shader_table_index = shader_table_index,
      .coeff_prog_present = (fs_usc_coeffs > 0U && fs_coeff_off.addr != 0U),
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
      .vtxsize = vs_vtxouts,
      .f32_linear = pipe ? pipe->graphics.vs_f32_linear : 0U,
      .f32_flat = pipe ? pipe->graphics.vs_f32_flat : 0U,
      .f32_npc = pipe ? pipe->graphics.vs_f32_npc : 0U,
      .psprite_size_pres =
         (pipe && pipe->graphics.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST &&
          vs_vtxouts > 4U),
      .rhw_pres = true,
      .unclamped_z_pres = pipe && pipe->graphics.fs_uses_z,
      .winding_ccw =
         pipe ? (pipe->graphics.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE)
              : true,
      .pres_prim_id_mode = (bisect_ppp_prim_id || bisect_ppp_mode_words),
      .clip_mode = true,
      .flatshade_vtx = VOLCANIC_TA_FLATSHADE_VTX_VERTEX_1,
      .cullmode = pipe ? pvr_volcanic_ta_cullmode(pipe->graphics.cull_mode,
                                                  pipe->graphics.front_face)
                       : VOLCANIC_TA_CULLMODE_NO_CULLING,
   };
   uint32_t ppp_words[23] = { 0 };
   uint32_t ppp_count =
      pvr_volcanic_pack_ppp_single_viewport_state(&ppp_info,
                                                  ppp_words,
                                                  ARRAY_SIZE(ppp_words));
   if (bisect_fs_ppp_23dw) {
      /* Force the legacy 23-dw stencil-enabled shape so the hook still
       * exercises pres_pds_data_addr; no-op when env var unset.
       */
      struct pvr_volcanic_ppp_single_vp_info forced = ppp_info;
      forced.stencil_test_enable = true;
      forced.pds_data_addr = PVR_DEV_ADDR(16U);
      uint32_t forced_words[23] = { 0 };
      const uint32_t forced_count =
         pvr_volcanic_pack_ppp_single_viewport_state(&forced,
                                                     forced_words,
                                                     ARRAY_SIZE(forced_words));
      assert(forced_count == 23U);
      forced_words[4] = 0U;
      assert(forced_words[0] == 0x00ff0d87U);
      memcpy(ppp_words, forced_words, sizeof(forced_words));
      ppp_count = forced_count;
   }
   memcpy(sub_cmd->last_ppp_words, ppp_words, ppp_count * sizeof(uint32_t));
   sub_cmd->last_ppp_count = ppp_count;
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
   const void *upload_draw_data;
   struct pvr_volcanic_dce_non_indexed_draw_data direct;
   struct pvr_volcanic_dce_indexed_draw_data elements;
   int64_t vtx_offset;
   uint32_t first_instance;
   /* DCE supplies raw indices to PDS. Apply the bases once, in the vertex
    * fetch addresses and shader system values below.
    */
   if (indexed) {
      elements = *(const struct pvr_volcanic_dce_indexed_draw_data *)draw_data;
      vtx_offset = elements.vertex_offset;
      first_instance = elements.first_instance;
      elements.vertex_offset = 0;
      elements.first_instance = 0;
      if (bisect_draw_zero_verts)
         elements.index_count = 0;
      upload_draw_data = &elements;
   } else {
      direct = *(const struct pvr_volcanic_dce_non_indexed_draw_data *)draw_data;
      vtx_offset = direct.first_vertex;
      first_instance = direct.first_instance;
      direct.first_vertex = 0;
      direct.first_instance = 0;
      if (bisect_draw_zero_verts)
         direct.vertex_count = 0;
      upload_draw_data = &direct;
   }

   struct pvr_bo *draw_data_bo =
      pvr_volcanic_cmd_alloc_transient_bo(cmd_buffer,
                                          draw_data_size,
                                          16U,
                                          upload_draw_data);
   if (!arg_desc_bo || !draw_data_bo)
      return;

   /* 4. Emit 64-bit QWORD DCE packets: SCISSOR + SAMPLE_MASK + PPP + SHADER + DRAW. */
   const bool has_vs_pds =
      pipe && pipe->graphics.vs_pds_primary.pvr_bo != NULL;
   const uint32_t vs_vtxins =
      (pipe && pipe->graphics.vs_usc_vtxins > 0U)
         ? pipe->graphics.vs_usc_vtxins
         : 1U;
   uint32_t vs_usc_unified_size = DIV_ROUND_UP(vs_vtxins, 2U);
   uint32_t vs_pds_data_size =
      has_vs_pds ? DIV_ROUND_UP(4U + pipe->graphics.vs_pds_data_size_dw, 4U) : 1U;
   uint32_t vs_pds_temp_size =
      has_vs_pds ? DIV_ROUND_UP(pipe->graphics.vs_pds_temps, 2U) : 0U;
   pvr_dev_addr_t vs_pds_code_addr =
      has_vs_pds ? PVR_DEV_ADDR(pipe->graphics.vs_pds_primary.code_offset)
                 : PVR_DEV_ADDR(device->pds_volcanic_doutu_code.code_offset);
   pvr_dev_addr_t vs_pds_data_addr =
      has_vs_pds ? PVR_DEV_ADDR(pipe->graphics.vs_pds_primary.data_offset)
                 : PVR_DEV_ADDR(0U);

   /* Packet 55 §2: multi-VBO / per-attribute DDMAD vertex input PDS.
    * Build the per-attribute DMA list from pipe->graphics.vertex_attribs[]
    * (sorted by vi_start, coalescing adjacent attributes sharing the same
    * binding with contiguous byte offsets & vi slots up to 8 dwords). */
   if (pipe && has_vs_pds &&
       (pipe->graphics.vertex_attrib_count || pipe->graphics.vertex_pds_info.has_base_vertex ||
        pipe->graphics.vertex_pds_info.has_base_instance || pipe->graphics.vertex_pds_info.has_draw_id) &&
       !(bisect_vs_vdm_sync || bisect_vs_const4_no_doutw ||
         bisect_vs_full_no_doutw)) {
      /* Gather attributes with a bound, valid vertex buffer. */
      struct pvr_volcanic_vbo_attr {
         uint32_t vi_start;
         uint32_t vi_dwords;
         uint32_t binding;
         uint32_t offset;
         uint32_t stride;
         bool instanced;
         uint64_t base;
      };
      struct pvr_volcanic_vbo_attr attrs[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
      uint32_t n_attrs = 0U;
      for (uint32_t a = 0U; a < pipe->graphics.vertex_attrib_count; a++) {
         if (pipe->graphics.vertex_attribs[a].vi_dwords == 0U)
            continue;
         const uint32_t b = pipe->graphics.vertex_attribs[a].binding;
         if (b >= PVR_VOLCANIC_MAX_VERTEX_BINDINGS)
            continue;
         if (!(cmd_buffer->vertex_bindings_mask & (1U << b)))
            continue;
         if (!cmd_buffer->vertex_bindings[b].valid ||
             cmd_buffer->vertex_bindings[b].dev_addr.addr == 0ULL)
            continue;
         uint32_t stride = cmd_buffer->vertex_bindings[b].stride;
         bool is_inst = false;
         for (uint32_t p = 0; p < pipe->graphics.vertex_binding_count; p++) {
            if (pipe->graphics.vertex_bindings[p].binding == b) {
               if (!pipe->graphics.dynamic_stride)
                  stride = pipe->graphics.vertex_bindings[p].stride;
               is_inst = pipe->graphics.vertex_bindings[p].input_rate ==
                         VK_VERTEX_INPUT_RATE_INSTANCE;
               break;
            }
         }
         attrs[n_attrs].vi_start =
            pipe->graphics.vertex_attribs[a].vi_start;
         attrs[n_attrs].vi_dwords =
            pipe->graphics.vertex_attribs[a].vi_dwords;
         attrs[n_attrs].binding = b;
         attrs[n_attrs].offset = pipe->graphics.vertex_attribs[a].offset;
         attrs[n_attrs].stride = stride;
         attrs[n_attrs].instanced = is_inst;
         attrs[n_attrs].base =
            cmd_buffer->vertex_bindings[b].dev_addr.addr +
            pipe->graphics.vertex_attribs[a].offset +
            (uint64_t)((is_inst ? (int64_t)first_instance : vtx_offset) *
                       (int64_t)stride);
         n_attrs++;
      }
      /* Sort by vi_start (insertion sort, tiny N). */
      for (uint32_t i = 1U; i < n_attrs; i++) {
         const struct pvr_volcanic_vbo_attr key = attrs[i];
         uint32_t j = i;
         while (j > 0U && attrs[j - 1U].vi_start > key.vi_start) {
            attrs[j] = attrs[j - 1U];
            j--;
         }
         attrs[j] = key;
      }
      /* Coalesce adjacent attributes sharing a binding with contiguous byte
       * offsets & vi slots up to 8 dwords; split spans >8 dwords. */
      struct pvr_volcanic_vertex_vbo_dma dmas[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
      uint32_t dma_count = 0U;
      for (uint32_t i = 0U; i < n_attrs;) {
         uint32_t run_dwords = attrs[i].vi_dwords;
         uint32_t j = i + 1U;
         while (j < n_attrs) {
            if (attrs[j].binding != attrs[i].binding)
               break;
            /* contiguous: byte offset continues exactly, vi continues. */
            const uint32_t prev_end_byte =
               attrs[j - 1U].offset + attrs[j - 1U].vi_dwords * 4U;
            if (attrs[j].offset != prev_end_byte)
               break;
            if (attrs[j].vi_start !=
                attrs[i].vi_start + run_dwords)
               break;
            if (run_dwords + attrs[j].vi_dwords > 8U)
               break;
            run_dwords += attrs[j].vi_dwords;
            j++;
         }
         dmas[dma_count++] = (struct pvr_volcanic_vertex_vbo_dma){
            .buffer_addr = PVR_DEV_ADDR(attrs[i].base),
            .stride = attrs[i].stride,
            .copy_dwords = run_dwords,
            .dst_vi_offset = attrs[i].vi_start,
            .instanced = attrs[i].instanced,
         };
         i = j;
      }

      struct pvr_volcanic_compute_pds_prog vbo_prog = { 0 };
      pvr_volcanic_emit_vertex_pds_vbo_multi(
         dmas,
         dma_count,
         &pipe->graphics.vertex_pds_info,
         (uint32_t)vtx_offset,
         first_instance,
         &vbo_prog);
      struct pvr_pds_upload vbo_up = { 0 };
      VkResult res = pvr_gpu_upload_pds(device,
                                        vbo_prog.data,
                                        vbo_prog.data_size_dw,
                                        16U,
                                        vbo_prog.code,
                                        vbo_prog.code_size_dw,
                                        16U,
                                        16U,
                                        &vbo_up);
      if (res != VK_SUCCESS) {
         cmd_buffer->status = res;
         return;
      }
      if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
         fprintf(stderr,
                 "[pvr-volcanic] vbo_pds_multi: (data %udw code %udw) data:",
                 vbo_prog.data_size_dw,
                 vbo_prog.code_size_dw);
         for (uint32_t dw = 0U; dw < vbo_prog.data_size_dw; dw++)
            fprintf(stderr, " %08x", vbo_prog.data[dw]);
         fprintf(stderr, " code:");
         for (uint32_t dw = 0U; dw < vbo_prog.code_size_dw; dw++)
            fprintf(stderr, " %08x", vbo_prog.code[dw]);
         fprintf(stderr, "\n");
      }
      list_addtail(&vbo_up.pvr_bo->link,
                   &cmd_buffer->suballoc_bo_list);
      vs_pds_code_addr = PVR_DEV_ADDR(vbo_up.code_offset);
      vs_pds_data_addr = PVR_DEV_ADDR(vbo_up.data_offset);
      vs_pds_data_size = DIV_ROUND_UP(4U + vbo_prog.data_size_dw, 4U);
      vs_pds_temp_size = 1U;
      vs_usc_unified_size = DIV_ROUND_UP(vs_vtxins, 2U);
   }

   /* Strictly opt-in VS micro-bisect overrides (NO-OP when env var unset). */
   if (bisect_vs_vdm_sync || bisect_vs_const4_no_doutw || bisect_vs_full_no_doutw) {
      pvr_dev_addr_t ov_usc_exec_off = PVR_DEV_ADDR(0ULL);
      uint32_t ov_temps = 0U;
      if (bisect_vs_vdm_sync) {
         ov_usc_exec_off = PVR_DEV_ADDR(0ULL);
         ov_temps = 0U;
         vs_usc_unified_size = 0U;
      } else if (bisect_vs_const4_no_doutw) {
         uint32_t c4_usc[16] = { 0 };
         uint32_t n = 0U;
         uint32_t w[4];
         unsigned len;
         /* FOP.FMOV sl0, sc0 (0.0f) */
         len = pco_volcanic_encode_fop(&(struct pco_volcanic_fop){
            .op = PCO_VOLCANIC_FOP_FMOV,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_NONE,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
         }, w);
         assert(len > 0U && n + len <= ARRAY_SIZE(c4_usc));
         memcpy(&c4_usc[n], w, len * sizeof(uint32_t));
         n += len;
         for (uint16_t slot = 0U; slot < 3U; slot++) {
            len = pco_volcanic_encode_emi(&(struct pco_volcanic_emi){
               .op = PCO_VOLCANIC_EMI_UVSW_WRITE,
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf = PCO_VOLCANIC_SF_1,
               .fence_set = 0U,
               .fence_wait = 0U,
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, slot),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
               .dst = pco_vreg_none(),
            }, w);
            assert(len == 1U && n + len <= ARRAY_SIZE(c4_usc));
            c4_usc[n++] = w[0];
         }
         /* FOP.FMOV sl1, sc1 (1.0f) */
         len = pco_volcanic_encode_fop(&(struct pco_volcanic_fop){
            .op = PCO_VOLCANIC_FOP_FMOV,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_NONE,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 1U),
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 1U),
         }, w);
         assert(len > 0U && n + len <= ARRAY_SIZE(c4_usc));
         memcpy(&c4_usc[n], w, len * sizeof(uint32_t));
         n += len;
         /* EMI op=20 IMM(3) <- sl1 (cc=EXEC_MASK, sf=1, fset=1, fw=1) */
         len = pco_volcanic_encode_emi(&(struct pco_volcanic_emi){
            .op = PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_1,
            .fence_set = 1U,
            .fence_wait = 1U,
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, 3U),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 1U),
            .dst = pco_vreg_none(),
         }, w);
         assert(len == 1U && n + len <= ARRAY_SIZE(c4_usc));
         c4_usc[n++] = w[0];
         c4_usc[n++] = 0x8000031cU; /* CTRL.END fw=0 */

         const uint32_t cache_line_size =
            pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
         struct pvr_suballoc_bo *c4_bo = NULL;
         VkResult res = pvr_gpu_upload_usc(device,
                                           c4_usc,
                                           n * sizeof(uint32_t),
                                           cache_line_size,
                                           &c4_bo);
         if (res != VK_SUCCESS) {
            cmd_buffer->status = res;
            return;
         }
         list_addtail(&c4_bo->link, &cmd_buffer->suballoc_bo_list);
         ov_usc_exec_off = PVR_DEV_ADDR(
            c4_bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
         ov_temps = 0U;
         vs_usc_unified_size = 0U;
      } else if (pipe && pipe->graphics.vs_shader_bo) {
         ov_usc_exec_off = PVR_DEV_ADDR(
            (pipe->graphics.vs_shader_bo->dev_addr.addr -
             device->heaps.usc_heap->base_addr.addr) +
            pipe->graphics.vs_entry_offset);
         ov_temps = pipe->graphics.vs_usc_temps;
      }

      struct pvr_volcanic_compute_pds_prog ov_pds = { 0 };
      pvr_volcanic_emit_fragment_pds(ov_usc_exec_off, ov_temps, false, &ov_pds);
      struct pvr_pds_upload ov_up = { 0 };
      VkResult res = pvr_gpu_upload_pds(device,
                                        ov_pds.data,
                                        ov_pds.data_size_dw,
                                        16U,
                                        NULL,
                                        0U,
                                        0U,
                                        16U,
                                        &ov_up);
      if (res != VK_SUCCESS) {
         cmd_buffer->status = res;
         return;
      }
      list_addtail(&ov_up.pvr_bo->link, &cmd_buffer->suballoc_bo_list);
      vs_pds_code_addr = PVR_DEV_ADDR(device->pds_volcanic_doutu_code.code_offset);
      vs_pds_data_addr = PVR_DEV_ADDR(ov_up.data_offset);
      vs_pds_data_size = 1U;
      vs_pds_temp_size = 0U;
   }

   uint64_t vs_qws[3] = { 0 };
   const struct pvr_volcanic_dce_shader_info vs_info = {
      .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
      .present = true,
      .max_instances = 64U,
      .flatshade_ctrl =
         (pipe && pipe->graphics.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN)
            ? VOLCANIC_DCE_FLATSHADE_CTRL_FIRST
            : VOLCANIC_DCE_FLATSHADE_CTRL_DEFAULT,
      .vertex_output_stride = 1U,
      .output_size = vs_vtxouts,
      .input_size = vs_vtxins,
      .cam_vertex_count = bisect_no_so_cam ? 32U : 0U,
      .cam_size = bisect_no_so_cam ? 64U : 0U,
      .usc_unified_size = vs_usc_unified_size,
      .pds_data_size = vs_pds_data_size,
      .pds_temp_size = vs_pds_temp_size,
      .pds_code_addr = vs_pds_code_addr,
      .pds_data_addr = vs_pds_data_addr,
   };
   pvr_volcanic_pack_dce_shader_state(&vs_info, vs_qws);

   /* Packet 55 §1: VS SH DDM_SECONDARY packet (before primary VERTEX). */
   uint64_t vs_sh_qws[3] = { 0 };
   bool vs_sh_emit = false;
   if (pipe && pipe->graphics.vs_usc_shareds > 0U) {
      struct pvr_volcanic_compute_pds_prog vs_sh_pds = { 0 };
      pvr_dev_addr_t vs_sh_code;
      pvr_dev_addr_t vs_sh_data;
      uint32_t vs_sh_data_dw = 0U;
      (void)vs_sh_data_dw;
      if (!pvr_volcanic_build_stage_sh_pds(cmd_buffer,
                                           pipe,
                                           false,
                                           pipe->graphics.vs_desc_set_used,
                                           pipe->graphics.vs_desc_set_sh_start,
                                           pipe->graphics.vs_desc_set_sh_count,
                                           pipe->graphics.vs_desc_set_dyn_sh_start,
                                           pipe->graphics.vs_desc_set_dyn_sh_count,
                                           pipe->graphics.vs_usc_shareds,
                                           pipe->graphics.vs_push_const_start,
                                           pipe->graphics.vs_push_const_count,
                                           0U,
                                           0U,
                                           pipe->graphics.vs_scratch_size,
                                           pipe->graphics.vs_scratch_start,
                                           pipe->graphics.vs_scratch_count,
                                           &vs_sh_pds,
                                           &vs_sh_code,
                                           &vs_sh_data,
                                           &vs_sh_data_dw))
         return;
      /* Volcanic DCE stage=4 BIT(50) (stage_aux_flag) selects VS secondary (0,
       * 0x0480_0000_0800_0000) vs DDM/TES/GS secondary (1, 0x0484_0000_0800_0000).
       * Vertex shaders without tess/GS MUST use stage_aux_flag = false so DOUTD
       * loads VS Common Store instead of routing to DDM/GS. */
      const struct pvr_volcanic_dce_shader_info ddm_info = {
         .stage = VOLCANIC_DCE_SHADER_STAGE_DDM_SECONDARY,
         .stage_aux_flag = false,
         .present = false,
         .vertex_output_stride = 1U,
         .usc_common_size = DIV_ROUND_UP(pipe->graphics.vs_usc_shareds, 64U),
         .pds_data_size = DIV_ROUND_UP(vs_sh_pds.data_size_dw, 4U),
         .pds_temp_size = 0U,
         .pds_code_addr = vs_sh_code,
         .pds_data_addr = vs_sh_data,
      };
      pvr_volcanic_pack_dce_shader_state(&ddm_info, vs_sh_qws);
      vs_sh_emit = true;
   }

   uint64_t draw_qws[5] = { 0 };
   const struct pvr_volcanic_dce_draw_info dinfo = {
      .cut_index_enable = indexed && pipe && pipe->graphics.primitive_restart,
      .cut_index = indexed && pipe && pipe->graphics.primitive_restart
                      ? pvr_volcanic_restart_index(cmd_buffer->index_type) : 0,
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

   /* 4. Emit 64-bit QWORD DCE packets in Volcanic hardware order:
    *    SCISSOR(USER) -> SCISSOR(VIEWPORT_CLIP) -> SAMPLE_MASK ->
    *    SCISSOR_DBIAS_EMIT(0x3) -> PPP_UPDATE -> SHADER -> DRAW.
    *    Both scissor rects use EXCLUSIVE upper bounds (offset + extent),
    *    clamped to fb size (256x256 -> 0x0100000001000000).
    */
   const int64_t fb_lim_x = (int64_t)fb_w;
   const int64_t fb_lim_y = (int64_t)fb_h;
   const uint16_t sc_min_x =
      (uint16_t)CLAMP((int64_t)sc.offset.x, 0, fb_lim_x);
   const uint16_t sc_max_x = (uint16_t)CLAMP(
      MAX2((int64_t)sc_min_x,
           (int64_t)sc.offset.x + (int64_t)sc.extent.width),
      (int64_t)sc_min_x,
      fb_lim_x);
   const uint16_t sc_min_y =
      (uint16_t)CLAMP((int64_t)sc.offset.y, 0, fb_lim_y);
   const uint16_t sc_max_y = (uint16_t)CLAMP(
      MAX2((int64_t)sc_min_y,
           (int64_t)sc.offset.y + (int64_t)sc.extent.height),
      (int64_t)sc_min_y,
      fb_lim_y);

   const float vp_x0_f = MIN2(vp.x, vp.x + vp.width);
   const float vp_x1_f = MAX2(vp.x, vp.x + vp.width);
   const float vp_y0_f = MIN2(vp.y, vp.y + vp.height);
   const float vp_y1_f = MAX2(vp.y, vp.y + vp.height);
   const int64_t vp_x0_i =
      (int64_t)vp_x0_f - ((float)(int64_t)vp_x0_f > vp_x0_f ? 1 : 0);
   const int64_t vp_x1_ceil =
      (int64_t)vp_x1_f + ((float)(int64_t)vp_x1_f < vp_x1_f ? 1 : 0);
   const int64_t vp_y0_i =
      (int64_t)vp_y0_f - ((float)(int64_t)vp_y0_f > vp_y0_f ? 1 : 0);
   const int64_t vp_y1_ceil =
      (int64_t)vp_y1_f + ((float)(int64_t)vp_y1_f < vp_y1_f ? 1 : 0);
   const uint16_t vp_min_x =
      (uint16_t)CLAMP(vp_x0_i, 0, fb_lim_x);
   const uint16_t vp_max_x = (uint16_t)CLAMP(
      MAX2((int64_t)vp_min_x, vp_x1_ceil), (int64_t)vp_min_x, fb_lim_x);
   const uint16_t vp_min_y =
      (uint16_t)CLAMP(vp_y0_i, 0, fb_lim_y);
   const uint16_t vp_max_y = (uint16_t)CLAMP(
      MAX2((int64_t)vp_min_y, vp_y1_ceil), (int64_t)vp_min_y, fb_lim_y);

   const bool emit_scissor = !bisect_ppp_only && !bisect_true_no_scissor;
   const bool emit_shader = !(bisect_ppp_only || bisect_scissor_ppp);
   const bool emit_vs_sh = emit_shader && vs_sh_emit;
   const bool emit_draw =
      !(bisect_ppp_only || bisect_scissor_ppp || bisect_shader_no_draw);
   const uint32_t total_qws =
      (emit_scissor ? (2U + 2U + 1U + 1U) : 0U) + 1U +
      (emit_shader ? 3U : 0U) + (emit_vs_sh ? 3U : 0U) +
      (emit_draw ? draw_qw_count : 0U);
   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint64_t *dst =
      pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, total_qws * 2U);
   if (dst) {
      uint32_t q = 0U;
      if (emit_scissor) {
         dst[q++] = pvr_volcanic_pack_dce_scissor_hdr(
            1U, VOLCANIC_DCE_SCISSOR_TABLE_USER);
         dst[q++] = pvr_volcanic_pack_dce_scissor_rect(sc_min_x, sc_max_x,
                                                       sc_min_y, sc_max_y);
         dst[q++] = pvr_volcanic_pack_dce_scissor_hdr(
            1U, VOLCANIC_DCE_SCISSOR_TABLE_VIEWPORT_CLIP);
         dst[q++] = pvr_volcanic_pack_dce_scissor_rect(vp_min_x, vp_max_x,
                                                       vp_min_y, vp_max_y);
         dst[q++] = pvr_volcanic_pack_dce_sample_mask(0x1U);
      }
      /* Emit VS secondary (0x0480) before SCISSOR_DBIAS_EMIT / PPP_UPDATE /
       * VERTEX, matching shipping Volcanic DCE packet ordering. */
      if (emit_vs_sh) {
         memcpy(&dst[q], vs_sh_qws, sizeof(vs_sh_qws));
         q += 3U;
      }
      if (emit_scissor)
         dst[q++] = pvr_volcanic_pack_dce_scissor_dbias_emit(1U, true, true);
      dst[q++] = pvr_volcanic_pack_dce_ppp_state_update(ppp_bo->vma->dev_addr,
                                                        ppp_count);
      if (emit_shader) {
         memcpy(&dst[q], vs_qws, sizeof(vs_qws));
         q += 3U;
      }
      if (emit_draw) {
         memcpy(&dst[q], draw_qws, draw_qw_count * sizeof(uint64_t));
         q += draw_qw_count;
      }
      assert(q == total_qws);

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

      sub_cmd->render_area = pRenderPassBegin->renderArea;
      sub_cmd->samples = fb ? fb->samples
                            : (pass ? pass->max_samples : VK_SAMPLE_COUNT_1_BIT);
      sub_cmd->color_clear_mask = 0U;
      sub_cmd->color_load_mask = 0U;
      sub_cmd->color_store_mask = 0U;
      sub_cmd->depth_clear = false;
      sub_cmd->stencil_clear = false;
      sub_cmd->clear_value_count =
         pRenderPassBegin->pClearValues
            ? MIN2(pRenderPassBegin->clearValueCount,
                   PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
            : 0U;
      if (sub_cmd->clear_value_count > 0U) {
         memcpy(sub_cmd->clear_values,
                pRenderPassBegin->pClearValues,
                sub_cmd->clear_value_count * sizeof(sub_cmd->clear_values[0]));
      }

      if (pass && pass->attachments) {
         const uint32_t att_limit =
            MIN2(pass->attachment_count, PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
         for (uint32_t i = 0; i < att_limit; i++) {
            const struct pvr_volcanic_render_pass_attachment *att =
               &pass->attachments[i];
            if (att->is_depth_stencil) {
               if (att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR)
                  sub_cmd->depth_clear = true;
               if (att->stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR)
                  sub_cmd->stencil_clear = true;
            } else {
               if (att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR)
                  sub_cmd->color_clear_mask |= (1U << i);
               else if (att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD)
                  sub_cmd->color_load_mask |= (1U << i);
               if (att->store_op == VK_ATTACHMENT_STORE_OP_STORE)
                  sub_cmd->color_store_mask |= (1U << i);
            }
         }
      }

      if (fb && fb->rt_dataset)
         p_atomic_inc(&fb->rt_dataset->ref_count);
      pvr_volcanic_setup_render_pass_pbe_isp(
         cmd_buffer,
         sub_cmd,
         fb ? fb->rt_dataset : NULL,
         (fb && fb->attachment_count > 0U && fb->attachments)
            ? fb->attachments[0]
            : NULL,
         w,
         h);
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
      sub_cmd->render_area = pRenderingInfo->renderArea;
      sub_cmd->samples = VK_SAMPLE_COUNT_1_BIT;
      sub_cmd->color_clear_mask = 0U;
      sub_cmd->color_load_mask = 0U;
      sub_cmd->color_store_mask = 0U;
      sub_cmd->depth_clear = false;
      sub_cmd->stencil_clear = false;

      const uint32_t ccount =
         pRenderingInfo->pColorAttachments
            ? MIN2(pRenderingInfo->colorAttachmentCount,
                   PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
            : 0U;
      sub_cmd->clear_value_count = ccount;
      for (uint32_t i = 0; i < ccount; i++) {
         const VkRenderingAttachmentInfo *att =
            &pRenderingInfo->pColorAttachments[i];
         sub_cmd->clear_values[i] = att->clearValue;
         if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)
            sub_cmd->color_clear_mask |= (1U << i);
         else if (att->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD)
            sub_cmd->color_load_mask |= (1U << i);
         if (att->storeOp == VK_ATTACHMENT_STORE_OP_STORE)
            sub_cmd->color_store_mask |= (1U << i);
      }
      if (pRenderingInfo->pDepthAttachment &&
          pRenderingInfo->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         sub_cmd->depth_clear = true;
      }
      if (pRenderingInfo->pStencilAttachment &&
          pRenderingInfo->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         sub_cmd->stencil_clear = true;
      }

      const struct pvr_image_view *color0_iview = NULL;
      if (pRenderingInfo->colorAttachmentCount > 0U &&
          pRenderingInfo->pColorAttachments &&
          pRenderingInfo->pColorAttachments[0].imageView != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(pvr_image_view,
                        iv,
                        pRenderingInfo->pColorAttachments[0].imageView);
         color0_iview = iv;
      }
      uint32_t w = pRenderingInfo->renderArea.extent.width;
      uint32_t h = pRenderingInfo->renderArea.extent.height;
      if (color0_iview) {
         const struct pvr_image *img =
            pvr_image_view_get_image(color0_iview);
         if (img && img->vk.extent.width > 0U && img->vk.extent.height > 0U) {
            w = img->vk.extent.width;
            h = img->vk.extent.height;
         }
      }
      struct pvr_rt_dataset *rt_dataset =
         pvr_volcanic_rt_cache_get(cmd_buffer->device, w, h);
      pvr_volcanic_setup_render_pass_pbe_isp(cmd_buffer,
                                             sub_cmd,
                                             rt_dataset,
                                             color0_iview,
                                             w,
                                             h);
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

   VkDeviceSize skip = 0;
   if (cmd_buffer->index_buffer_size > UINT32_MAX) {
      unsigned width = cmd_buffer->index_type == VOLCANIC_DCE_INDEX_TYPE_UINT32 ? 4 :
                       cmd_buffer->index_type == VOLCANIC_DCE_INDEX_TYPE_UINT16 ? 2 : 1;
      skip = MIN2((VkDeviceSize)firstIndex * width, cmd_buffer->index_buffer_size);
      firstIndex = 0;
   }
   const struct pvr_volcanic_dce_indexed_draw_data draw_data = {
      .index_buffer_va = cmd_buffer->index_buffer_va.addr + skip,
      .index_buffer_size = MIN2(cmd_buffer->index_buffer_size - skip, UINT32_MAX),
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

static uint32_t
pvr_volcanic_build_clear_vs_usc(uint32_t out[static 16])
{
   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len;

   for (uint16_t slot = 0U; slot < 3U; slot++) {
      len = pco_volcanic_encode_emi(&(struct pco_volcanic_emi){
         .op = PCO_VOLCANIC_EMI_UVSW_WRITE,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_set = 0U,
         .fence_wait = 0U,
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, slot),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_VI, slot),
         .dst = pco_vreg_none(),
      }, w);
      assert(len > 0U && n + len <= 16U);
      memcpy(&out[n], w, len * sizeof(uint32_t));
      n += len;
   }

   len = pco_volcanic_encode_emi(&(struct pco_volcanic_emi){
      .op = PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_1,
      .fence_set = 1U,
      .fence_wait = 1U,
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, 3U),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_VI, 3U),
      .dst = pco_vreg_none(),
   }, w);
   assert(len > 0U && n + len <= 16U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   assert(n + 1U <= 16U);
   out[n++] = 0x8000031cU; /* CTRL.END fw=0 */
   return n;
}

void PVR_PER_ARCH(CmdClearAttachments)(VkCommandBuffer commandBuffer,
                                       uint32_t attachmentCount,
                                       const VkClearAttachment *pAttachments,
                                       uint32_t rectCount,
                                       const VkClearRect *pRects)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_volcanic_sub_cmd *sub_cmd = cmd_buffer->current_sub_cmd;
   struct pvr_device *device = cmd_buffer->device;

   if (!cmd_buffer->in_render_pass || !sub_cmd ||
       sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS ||
       attachmentCount == 0U || !pAttachments ||
       rectCount == 0U || !pRects)
      return;

   const uint32_t fb_w = sub_cmd->fb_width;
   const uint32_t fb_h = sub_cmd->fb_height;
   if (fb_w == 0U || fb_h == 0U)
      return;

   /* Find the last color attachment 0 clear (depth/stencil and MRT > 0 are
    * currently ignored rather than crashing).
    */
   const VkClearAttachment *color0_att = NULL;
   for (uint32_t a = 0U; a < attachmentCount; a++) {
      if ((pAttachments[a].aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0U &&
          pAttachments[a].colorAttachment == 0U) {
         color0_att = &pAttachments[a];
      }
   }
   if (!color0_att)
      return;

   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   const uint32_t clear_rgba8 =
      pvr_volcanic_pack_rgba8_unorm(color0_att->clearValue.color.float32);

   /* 1. Upload solid-color Fragment USC + 36B combined PDS blob + 16B PSTBL entry. */
   uint32_t fs_usc[16] = { 0 };
   const uint32_t fs_usc_dw =
      pvr_volcanic_build_bgnd_clear_usc(clear_rgba8, fs_usc);
   struct pvr_suballoc_bo *fs_usc_bo = NULL;
   VkResult res = pvr_gpu_upload_usc(device,
                                     fs_usc,
                                     fs_usc_dw * sizeof(uint32_t),
                                     cache_line_size,
                                     &fs_usc_bo);
   if (res != VK_SUCCESS) {
      cmd_buffer->status = res;
      return;
   }
   list_addtail(&fs_usc_bo->link, &cmd_buffer->suballoc_bo_list);

   const pvr_dev_addr_t fs_exec_off = PVR_DEV_ADDR(
      fs_usc_bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
   struct pvr_volcanic_compute_pds_prog fs_pds = { 0 };
   pvr_volcanic_emit_fragment_pds(fs_exec_off, 2U, false, &fs_pds);
   assert(fs_pds.data_size_dw == 3U && fs_pds.code_size_dw == 1U);

   uint32_t fs_blob[9] = { 0 };
   fs_blob[0] = fs_pds.data[0];
   fs_blob[1] = fs_pds.data[1];
   fs_blob[2] = fs_pds.data[2];
   fs_blob[8] = fs_pds.code[0];
   struct pvr_pds_upload fs_up = { 0 };
   res = pvr_gpu_upload_pds(device,
                            fs_blob,
                            ARRAY_SIZE(fs_blob),
                            16U,
                            NULL,
                            0U,
                            0U,
                            16U,
                            &fs_up);
   if (res != VK_SUCCESS) {
      cmd_buffer->status = res;
      return;
   }
   list_addtail(&fs_up.pvr_bo->link, &cmd_buffer->suballoc_bo_list);

   uint64_t ps_entry[2] = { 0 };
   pvr_volcanic_pack_pixel_shader_table_entry_ex(
      PVR_DEV_ADDR(fs_up.data_offset),
      PVR_DEV_ADDR(0U),
      PVR_DEV_ADDR(0U),
      0U,
      0U,
      0U,
      0U,
      false,
      ps_entry);
   struct pvr_suballoc_bo *ps_tbl_bo =
      pvr_volcanic_upload_pixel_shader_entry(cmd_buffer, ps_entry);
   if (!ps_tbl_bo)
      return;
   const uint32_t shader_table_index =
      (ps_tbl_bo->dev_addr.addr - device->heaps.pds_indirect_heap->base_addr.addr) / 16;


   /* 2. Upload fullscreen clip-space triangle VBO + pass-through VS USC + VBO PDS. */
   static const float fs_tri[12] = {
      -1.0f, -1.0f, 0.0f, 1.0f,
       3.0f, -1.0f, 0.0f, 1.0f,
      -1.0f,  3.0f, 0.0f, 1.0f,
   };
   struct pvr_bo *vbo_bo = pvr_volcanic_cmd_alloc_transient_bo(
      cmd_buffer, sizeof(fs_tri), 16U, fs_tri);
   if (!vbo_bo)
      return;

   uint32_t vs_usc[16] = { 0 };
   const uint32_t vs_usc_dw = pvr_volcanic_build_clear_vs_usc(vs_usc);
   struct pvr_suballoc_bo *vs_usc_bo = NULL;
   res = pvr_gpu_upload_usc(device,
                            vs_usc,
                            vs_usc_dw * sizeof(uint32_t),
                            cache_line_size,
                            &vs_usc_bo);
   if (res != VK_SUCCESS) {
      cmd_buffer->status = res;
      return;
   }
   list_addtail(&vs_usc_bo->link, &cmd_buffer->suballoc_bo_list);

   const struct pvr_volcanic_vertex_vbo_info vbo_info = {
      .buffer_addr = vbo_bo->vma->dev_addr,
      .stride = 16U,
      .copy_dwords = 4U,
      .usc_exec_offset = PVR_DEV_ADDR(
         vs_usc_bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr),
      .usc_temps = 0U,
   };
   struct pvr_volcanic_compute_pds_prog vs_pds = { 0 };
   pvr_volcanic_emit_vertex_pds_vbo(&vbo_info, &vs_pds);
   struct pvr_pds_upload vs_up = { 0 };
   res = pvr_gpu_upload_pds(device,
                            vs_pds.data,
                            vs_pds.data_size_dw,
                            16U,
                            vs_pds.code,
                            vs_pds.code_size_dw,
                            16U,
                            16U,
                            &vs_up);
   if (res != VK_SUCCESS) {
      cmd_buffer->status = res;
      return;
   }
   list_addtail(&vs_up.pvr_bo->link, &cmd_buffer->suballoc_bo_list);

   /* 3. Pack PPP state (opaque, no blend, no cull, full-fb viewport) + DCE draw. */
   const bool stencil_enable =
      cmd_buffer->framebuffer && cmd_buffer->framebuffer->has_depth_stencil;
   const struct pvr_volcanic_ppp_single_vp_info ppp_info = {
      .dce_scissor_active = true,
      .upass = 0U,
      .two_sided = false,
      .db_enable = false,
      .sc_enable = true,
      .stencil_test_enable = stencil_enable,
      .objtype = VOLCANIC_TA_OBJTYPE_TRIANGLE,
      .passtype = VOLCANIC_TA_PASSTYPE_OPAQUE,
      .tag_write_disable = false,
      .depth_write_disable = true,
      .depth_cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
      .point_line_width = 15U,
      .stencil_ref = 0U,
      .pds_data_addr = PVR_DEV_ADDR(0U),
      .shader_table_index = shader_table_index,
      .coeff_prog_present = false,
      .fsr_width_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
      .fsr_height_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
      .region_clip_left = 0U,
      .region_clip_right = ((fb_w + 31U) >> 5) - 1U,
      .region_clip_top = 0U,
      .region_clip_bottom = ((fb_h + 31U) >> 5) - 1U,
      .viewport_a = {
         (float)fb_w * 0.5f,
         (float)fb_w * 0.5f,
         (float)fb_h * 0.5f,
         (float)fb_h * 0.5f,
         0.0f,
         1.0f,
      },
      .wclamp = 0x29e12e13U,
      .vtxsize = 4U,
      .f32_linear = 0U,
      .f32_flat = 0U,
      .f32_npc = 0U,
      .psprite_size_pres = false,
      .rhw_pres = true,
      .winding_ccw = true,
      .pres_prim_id_mode = false,
      .clip_mode = true,
      .flatshade_vtx = VOLCANIC_TA_FLATSHADE_VTX_VERTEX_1,
      .cullmode = VOLCANIC_TA_CULLMODE_NO_CULLING,
   };
   uint32_t ppp_words[23] = { 0 };
   const uint32_t ppp_count =
      pvr_volcanic_pack_ppp_single_viewport_state(&ppp_info,
                                                  ppp_words,
                                                  ARRAY_SIZE(ppp_words));
   struct pvr_bo *ppp_bo = pvr_volcanic_cmd_alloc_transient_bo(
      cmd_buffer, PVR_DW_TO_BYTES(ppp_count), 16U, ppp_words);
   if (!ppp_bo)
      return;

   const uint64_t arg_desc = pvr_volcanic_dce_non_indexed_arg_desc();
   struct pvr_bo *arg_desc_bo = pvr_volcanic_cmd_alloc_transient_bo(
      cmd_buffer, sizeof(arg_desc), 16U, &arg_desc);
   const struct pvr_volcanic_dce_non_indexed_draw_data draw_data = {
      .vertex_count = 3U,
      .instance_count = 1U,
      .first_vertex = 0U,
      .first_instance = 0U,
   };
   struct pvr_bo *draw_data_bo = pvr_volcanic_cmd_alloc_transient_bo(
      cmd_buffer, sizeof(draw_data), 16U, &draw_data);
   if (!arg_desc_bo || !draw_data_bo)
      return;

   uint64_t vs_qws[3] = { 0 };
   const struct pvr_volcanic_dce_shader_info vs_info = {
      .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
      .present = true,
      .max_instances = 64U,
      .flatshade_ctrl = VOLCANIC_DCE_FLATSHADE_CTRL_DEFAULT,
      .vertex_output_stride = 1U,
      .output_size = 4U,
      .input_size = 4U,
      .usc_unified_size = 2U,
      .pds_data_size = 3U,
      .pds_temp_size = 1U,
      .pds_code_addr = PVR_DEV_ADDR(vs_up.code_offset),
      .pds_data_addr = PVR_DEV_ADDR(vs_up.data_offset),
   };
   pvr_volcanic_pack_dce_shader_state(&vs_info, vs_qws);

   uint64_t draw_qws[5] = { 0 };
   const struct pvr_volcanic_dce_draw_info dinfo = {
      .primitive_topology =
         pvr_volcanic_dce_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
      .degen_cull_enable = true,
      .arg_desc_count = 1U,
      .arg_desc_addr = arg_desc_bo->vma->dev_addr,
      .split_count = 0xfcU,
      .draw_data_addr = draw_data_bo->vma->dev_addr,
   };
   const uint32_t draw_qw_count = pvr_volcanic_pack_dce_draw(&dinfo, draw_qws);

   /* 4. Emit one scissored DCE draw per non-empty clear rect. */
   const int64_t fb_lim_x = (int64_t)fb_w;
   const int64_t fb_lim_y = (int64_t)fb_h;
   for (uint32_t r = 0U; r < rectCount; r++) {
      const VkRect2D rect = pRects[r].rect;
      const uint16_t sc_min_x =
         (uint16_t)CLAMP((int64_t)rect.offset.x, 0, fb_lim_x);
      const uint16_t sc_max_x = (uint16_t)CLAMP(
         MAX2((int64_t)sc_min_x,
              (int64_t)rect.offset.x + (int64_t)rect.extent.width),
         (int64_t)sc_min_x,
         fb_lim_x);
      const uint16_t sc_min_y =
         (uint16_t)CLAMP((int64_t)rect.offset.y, 0, fb_lim_y);
      const uint16_t sc_max_y = (uint16_t)CLAMP(
         MAX2((int64_t)sc_min_y,
              (int64_t)rect.offset.y + (int64_t)rect.extent.height),
         (int64_t)sc_min_y,
         fb_lim_y);
      if (sc_max_x <= sc_min_x || sc_max_y <= sc_min_y)
         continue;

      const uint32_t total_qws = 6U + 1U + 3U + draw_qw_count;
      pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
      uint64_t *dst =
         pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, total_qws * 2U);
      if (!dst) {
         cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
         pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
         return;
      }

      uint32_t q = 0U;
      dst[q++] = pvr_volcanic_pack_dce_scissor_hdr(
         1U, VOLCANIC_DCE_SCISSOR_TABLE_USER);
      dst[q++] = pvr_volcanic_pack_dce_scissor_rect(
         sc_min_x, sc_max_x, sc_min_y, sc_max_y);
      dst[q++] = pvr_volcanic_pack_dce_scissor_hdr(
         1U, VOLCANIC_DCE_SCISSOR_TABLE_VIEWPORT_CLIP);
      dst[q++] = pvr_volcanic_pack_dce_scissor_rect(
         sc_min_x, sc_max_x, sc_min_y, sc_max_y);
      dst[q++] = pvr_volcanic_pack_dce_sample_mask(0x1U);
      dst[q++] = pvr_volcanic_pack_dce_scissor_dbias_emit(1U, true, true);
      dst[q++] = pvr_volcanic_pack_dce_ppp_state_update(
         ppp_bo->vma->dev_addr, ppp_count);
      memcpy(&dst[q], vs_qws, sizeof(vs_qws));
      q += 3U;
      memcpy(&dst[q], draw_qws, draw_qw_count * sizeof(uint64_t));
      q += draw_qw_count;
      assert(q == total_qws);
      pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);

      sub_cmd->ppp_state_count++;
      sub_cmd->draw_count++;
   }
}
