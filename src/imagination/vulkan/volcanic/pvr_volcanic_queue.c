/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pco/pco_volcanic_isa.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_csb.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_query.h"
#include "pvr_queue.h"
#include "pvr_rt_dataset.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_diag_telemetry.h"
#include "pvr_volcanic_draw_attr.h"
#include "pvr_volcanic_fbcdc_storage.h"
#include "pvr_volcanic_private.h"
#include "pvr_winsys.h"
#include "util/libsync.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/timespec.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_log.h"
#include "vk_queue.h"
#include "vk_sync.h"
#include "vk_util.h"

#include "util/u_atomic.h"
#include "util/u_thread.h"

struct pvr_volcanic_submit_scope {
   struct pvr_queue *queue;
   bool accepted;
};

static thread_local struct pvr_volcanic_submit_scope *
   pvr_volcanic_submit_scope_tls = NULL;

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

static VkResult
pvr_volcanic_reset_status_bo_alloc(struct pvr_device *device,
                                   struct pvr_bo **bo_out)
{
   VkResult result =
      pvr_bo_alloc(device,
                   device->heaps.general_heap,
                   device->ws->page_size,
                   pvr_get_slc_cache_line_size(&device->pdevice->dev_info),
                   PVR_BO_ALLOC_FLAG_CPU_MAPPED | PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                   bo_out);
   if (result == VK_SUCCESS)
      memset((*bo_out)->bo->map, 0, device->ws->page_size);
   return result;
}

VkResult pvr_volcanic_compute_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   bool track_resets,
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

   /* The winsys also uses the upper half of the buffer. */
   assert(volcanic_get_cdm_context_resume_buffer_size(dev_info) <=
          PVR_WINSYS_VOLCANIC_CDM_CSWITCH_UPPER_OFFSET);

   result = pvr_bo_alloc(
      device,
      device->heaps.general_heap,
      PVR_WINSYS_VOLCANIC_CDM_CSWITCH_BUFFER_SIZE,
      volcanic_get_cdm_context_resume_buffer_alignment(dev_info),
      PVR_BO_ALLOC_FLAG_CPU_MAPPED,
      &ctx->context_state_bo);
   if (result != VK_SUCCESS)
      goto err_free_ctx;
   memset(ctx->context_state_bo->bo->map,
          0,
          PVR_WINSYS_VOLCANIC_CDM_CSWITCH_BUFFER_SIZE);

   if (track_resets) {
      result =
         pvr_volcanic_reset_status_bo_alloc(device, &ctx->reset_status_bo);
      if (result != VK_SUCCESS)
         goto err_free_bo;
      create_info.reset_status_addr =
         ctx->reset_status_bo->vma->dev_addr.addr;
   }

   result = device->ws->ops->compute_ctx_create(device->ws,
                                                &create_info,
                                                dev_info,
                                                &ctx->ws_ctx);
   if (result != VK_SUCCESS)
      goto err_free_reset_status;

   *ctx_out = ctx;
   return VK_SUCCESS;

err_free_reset_status:
   if (ctx->reset_status_bo)
      pvr_bo_free(device, ctx->reset_status_bo);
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

   if (ctx->context_state_bo) {
      if (ctx->device->ws->compute_teardown_unquiesced) {
         simple_mtx_lock(&ctx->device->rs_mtx);
         list_addtail(&ctx->context_state_bo->link,
                      &ctx->device->volcanic_deferred_bos);
         simple_mtx_unlock(&ctx->device->rs_mtx);
      } else {
         pvr_bo_free(ctx->device, ctx->context_state_bo);
      }
   }
   if (ctx->reset_status_bo) {
      if (ctx->device->ws->compute_teardown_unquiesced)
         pvr_bo_free_unquiesced_host(ctx->device, ctx->reset_status_bo);
      else
         pvr_bo_free(ctx->device, ctx->reset_status_bo);
   }

   vk_free(&ctx->device->vk.alloc, ctx);
}

static uint32_t
pvr_volcanic_emit_limm_to_r(uint32_t dst_r, uint32_t imm, uint32_t *out)
{
   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_LIMM,
      .bcc = 1U,
      .dst = 0U,
      .imm = imm,
      .min_words = 2U,
   }, w);
   assert(len == 2U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   len = pco_volcanic_encode_int(&(struct pco_volcanic_int){
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_0,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, dst_r),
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
   assert(len > 0U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   /* Drain W0 before any subsequent LIMM overwrites sl0 or DMA reads dst_r. */
   len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 1U,
   }, w);
   assert(len > 0U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;
   return n;
}

/* A geometry job can be switched out in the middle of a draw. The rest of the
 * draw then only has the shared registers which are saved and restored here.
 * Neither program knows the vertex shader, so cover the most it can use.
 */
#define PVR_VOLCANIC_CSW_SR_BURSTS 8U
#define PVR_VOLCANIC_CSW_SR_BURST_DWORDS \
   (PVR_VOLCANIC_MAX_STAGE_SHAREDS / PVR_VOLCANIC_CSW_SR_BURSTS)
static_assert(PVR_VOLCANIC_MAX_STAGE_SHAREDS % PVR_VOLCANIC_CSW_SR_BURSTS == 0 &&
                 PVR_DW_TO_BYTES(PVR_VOLCANIC_MAX_STAGE_SHAREDS) <=
                    VOLCANIC_LLS_USC_SHARED_REGS_BUFFER_SIZE,
              "The shared registers must fit into the save buffer");

static uint32_t
pvr_volcanic_build_csw_sr_store_usc(uint64_t slot_va,
                                    uint32_t out[static 160])
{
   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len;
   const struct pco_volcanic_ctrl nop_w0 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 1U,
   };

   n += pvr_volcanic_emit_limm_to_r(0U, (uint32_t)(slot_va & 0xffffffffULL), &out[n]);
   n += pvr_volcanic_emit_limm_to_r(1U, (uint32_t)(slot_va >> 32), &out[n]);

   for (uint32_t k = 0U; k < PVR_VOLCANIC_CSW_SR_BURSTS; k++) {
      const uint32_t sh = k * PVR_VOLCANIC_CSW_SR_BURST_DWORDS;

      len = pco_volcanic_encode_ctrl(&nop_w0, w);
      memcpy(&out[n], w, len * sizeof(uint32_t));
      n += len;

      n += pvr_volcanic_emit_limm_to_r(3U, PVR_DW_TO_BYTES(sh), &out[n]);

      len = pco_volcanic_encode_ctrl(&nop_w0, w);
      memcpy(&out[n], w, len * sizeof(uint32_t));
      n += len;

      len = pco_volcanic_encode_dma(&(struct pco_volcanic_dma){
         .op = PCO_VOLCANIC_DMA_ST,
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         .sf = 4U,
         .fence_set = 0U,
         .fence_wait = 0U,
         .cache_bypass = true,
         .cache_coherent = true,
         .data = pco_vreg(PCO_VOLCANIC_BANK_SH, sh),
         .index = pco_vreg_none(),
         .addr_base = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
         .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3U),
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
         .burst_bytes =
            pco_vreg(PCO_VOLCANIC_BANK_IMM,
                     PVR_DW_TO_BYTES(PVR_VOLCANIC_CSW_SR_BURST_DWORDS)),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
         .aux_state = pco_vreg_none(),
      }, w);
      assert(len > 0U);
      memcpy(&out[n], w, len * sizeof(uint32_t));
      n += len;
   }

   len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = 1U,
   }, w);
   assert(len > 0U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;
   assert(n <= 160U);
   return n;
}

VkResult pvr_volcanic_render_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   bool track_resets,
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

   const uint32_t state_buf_size =
      ALIGN_POT(MAX2((uint32_t)VOLCANIC_LLS_TA_STATE_BUFFER_SIZE, 4096U),
                cache_line_size);
   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         state_buf_size,
                         MAX2(cache_line_size,
                              (uint32_t)VOLCANIC_LLS_TA_STATE_BUFFER_ALIGNMENT),
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                            PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &ctx->vdm_state_bo);
   if (result != VK_SUCCESS)
      goto err_free_callstack;
   memset(ctx->vdm_state_bo->bo->map, 0, state_buf_size);

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         state_buf_size,
                         MAX2(cache_line_size,
                              (uint32_t)VOLCANIC_LLS_TA_STATE_BUFFER_ALIGNMENT),
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                            PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &ctx->geom_state_bo);
   if (result != VK_SUCCESS)
      goto err_free_vdm_state;
   memset(ctx->geom_state_bo->bo->map, 0, state_buf_size);

   /* Volcanic 8 KiB 3DContextState buffer (128 B-aligned, zeroed) in user
    * general_heap, bound to FWRENDERCONTEXT +0x2E0 via vdm_ctx_state_resume_addr.
    */
   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         8192U,
                         MAX2(cache_line_size, 128U),
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                            PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &ctx->context_state_3d_bo);
   if (result != VK_SUCCESS)
      goto err_free_geom_state;

   memset(ctx->context_state_3d_bo->bo->map, 0, 8192U);

   /* Upload a 1-instruction CTRL.END USC shader + DOUTU(end=1) PDS program
    * for unused DDM/TES/GS secondary context-switch tasks (task1) so every
    * DCE shader task completes with an explicit end=1 DOUT.
    */
   const uint32_t noop_usc_words[4] = { 0x8000031cU, 0U, 0U, 0U }; /* CTRL.END */
   result = pvr_gpu_upload_usc(device,
                               noop_usc_words,
                               sizeof(noop_usc_words),
                               cache_line_size,
                               &ctx->csw_noop_usc_bo);
   if (result != VK_SUCCESS)
      goto err_free_3d_state;

   uint32_t noop_pds_data_size_units = 1U;
   {
      const pvr_dev_addr_t noop_usc_off = PVR_DEV_ADDR(
         ctx->csw_noop_usc_bo->dev_addr.addr -
         device->heaps.usc_heap->base_addr.addr);
      struct pvr_volcanic_compute_pds_prog noop_pds = { 0 };
      pvr_volcanic_emit_fragment_pds(dev_info, noop_usc_off, 0U, false, &noop_pds);
      noop_pds_data_size_units = DIV_ROUND_UP(noop_pds.data_size_dw, 4U);
      result = pvr_gpu_upload_pds(device,
                                  noop_pds.data,
                                  noop_pds.data_size_dw,
                                  16U,
                                  noop_pds.code,
                                  noop_pds.code_size_dw,
                                  16U,
                                  16U,
                                  &ctx->csw_noop_pds);
      if (result != VK_SUCCESS)
         goto err_free_csw_noop_usc;
   }

   /* Allocate 2 x 16 KiB per-HWRTData USC shared-register save buffer. */
   const uint32_t sr_slot_size = VOLCANIC_LLS_USC_SHARED_REGS_BUFFER_SIZE;
   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         (uint64_t)sr_slot_size * 2ULL,
                         MAX2(cache_line_size,
                              (uint32_t)VOLCANIC_LLS_USC_SHARED_REGS_BUFFER_ALIGNMENT),
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                            PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &ctx->sr_state_bo);
   if (result != VK_SUCCESS)
      goto err_free_csw_noop_pds;
   memset(ctx->sr_state_bo->bo->map, 0, (size_t)sr_slot_size * 2U);

   if (track_resets) {
      result =
         pvr_volcanic_reset_status_bo_alloc(device, &ctx->reset_status_bo);
      if (result != VK_SUCCESS)
         goto err_free_sr_state;
      create_info.reset_status_addr =
         ctx->reset_status_bo->vma->dev_addr.addr;
   }

   create_info.vdm_callstack_addr = ctx->vdm_callstack_bo->vma->dev_addr;
   create_info.static_state.volcanic.vdm_ctx_state_base_addr =
      ctx->vdm_state_bo->vma->dev_addr.addr;
   create_info.static_state.volcanic.vdm_ctx_state_resume_addr =
      ctx->context_state_3d_bo->vma->dev_addr.addr;
   create_info.static_state.volcanic.geom_ctx_state_base_addr =
      ctx->geom_state_bo->vma->dev_addr.addr;

   uint64_t csw_task1_qws[3] = { 0 };
   struct pvr_volcanic_dce_shader_info csw_task_info = {
      .stage = VOLCANIC_DCE_SHADER_STAGE_DDM_SECONDARY,
      .stage_aux_flag = true,
      .present = false,
      .vertex_output_stride = 1U,
      .pds_data_size = noop_pds_data_size_units,
      .pds_temp_size = 0U,
      .pds_code_addr = PVR_DEV_ADDR(ctx->csw_noop_pds.code_offset),
      .pds_data_addr = PVR_DEV_ADDR(ctx->csw_noop_pds.data_offset),
   };
   pvr_volcanic_pack_dce_shader_state(&csw_task_info, csw_task1_qws);

   /* Zero stream-out CSW tasks (no active transform-feedback persistent temps). */
   const uint64_t stream_out_qw = 0ULL;

   for (uint32_t i = 0U;
        i < ARRAY_SIZE(create_info.static_state.volcanic.dce_cswitch);
        i++) {
      const pvr_dev_addr_t slot_va = PVR_DEV_ADDR_OFFSET(
         ctx->sr_state_bo->vma->dev_addr, (uint64_t)i * sr_slot_size);
      uint32_t usc_words[160];
      const uint32_t usc_dw =
         pvr_volcanic_build_csw_sr_store_usc(slot_va.addr, usc_words);
      result = pvr_gpu_upload_usc(device,
                                  usc_words,
                                  usc_dw * sizeof(uint32_t),
                                  cache_line_size,
                                  &ctx->csw_store_usc_bo[i]);
      if (result != VK_SUCCESS)
         goto err_free_sr_csw;

      const pvr_dev_addr_t usc_off = PVR_DEV_ADDR(
         ctx->csw_store_usc_bo[i]->dev_addr.addr -
         device->heaps.usc_heap->base_addr.addr);
      struct pvr_volcanic_compute_pds_prog st_pds = { 0 };
      pvr_volcanic_emit_fragment_pds(dev_info, usc_off, 4U, false, &st_pds);
      result = pvr_gpu_upload_pds(device,
                                  st_pds.data,
                                  st_pds.data_size_dw,
                                  16U,
                                  st_pds.code,
                                  st_pds.code_size_dw,
                                  16U,
                                  16U,
                                  &ctx->csw_store_pds[i]);
      if (result != VK_SUCCESS)
         goto err_free_sr_csw;

      struct pvr_volcanic_compute_pds_prog rs_pds = { 0 };
      pvr_volcanic_emit_sh_dma_pds(slot_va, PVR_VOLCANIC_MAX_STAGE_SHAREDS, &rs_pds);
      result = pvr_gpu_upload_pds(device,
                                  rs_pds.data,
                                  rs_pds.data_size_dw,
                                  16U,
                                  rs_pds.code,
                                  rs_pds.code_size_dw,
                                  16U,
                                  16U,
                                  &ctx->csw_resume_pds[i]);
      if (result != VK_SUCCESS)
         goto err_free_sr_csw;

      const struct pvr_volcanic_dce_shader_info st0_info = {
         .stage = VOLCANIC_DCE_SHADER_STAGE_DDM_SECONDARY,
         .stage_aux_flag = false,
         .present = false,
         .vertex_output_stride = 1U,
         .usc_common_size = 0U,
         .pds_data_size = DIV_ROUND_UP(st_pds.data_size_dw, 4U),
         .pds_temp_size = 0U,
         .pds_code_addr = PVR_DEV_ADDR(ctx->csw_store_pds[i].code_offset),
         .pds_data_addr = PVR_DEV_ADDR(ctx->csw_store_pds[i].data_offset),
      };
      const struct pvr_volcanic_dce_shader_info rs0_info = {
         .stage = VOLCANIC_DCE_SHADER_STAGE_DDM_SECONDARY,
         .stage_aux_flag = false,
         .present = false,
         .vertex_output_stride = 1U,
         .usc_common_size =
            DIV_ROUND_UP(PVR_DW_TO_BYTES(PVR_VOLCANIC_MAX_STAGE_SHAREDS),
                         VOLCANIC_DCE_SHADER_STATE1_USC_COMMON_SIZE_UNIT_SIZE),
         .pds_data_size = DIV_ROUND_UP(rs_pds.data_size_dw, 4U),
         .pds_temp_size = 0U,
         .pds_code_addr = PVR_DEV_ADDR(ctx->csw_resume_pds[i].code_offset),
         .pds_data_addr = PVR_DEV_ADDR(ctx->csw_resume_pds[i].data_offset),
      };
      pvr_volcanic_pack_dce_shader_state(
         &st0_info, create_info.static_state.volcanic.dce_cswitch[i].store_task0);
      memcpy(create_info.static_state.volcanic.dce_cswitch[i].store_task1,
             csw_task1_qws,
             sizeof(csw_task1_qws));
      create_info.static_state.volcanic.dce_cswitch[i].store_stream_out =
         stream_out_qw;
      pvr_volcanic_pack_dce_shader_state(
         &rs0_info, create_info.static_state.volcanic.dce_cswitch[i].resume_task0);
      memcpy(create_info.static_state.volcanic.dce_cswitch[i].resume_task1,
             csw_task1_qws,
             sizeof(csw_task1_qws));
      create_info.static_state.volcanic.dce_cswitch[i].resume_stream_out =
         stream_out_qw;
   }

   result = device->ws->ops->render_ctx_create(device->ws,
                                               &create_info,
                                               dev_info,
                                               &ctx->ws_ctx);
   if (result != VK_SUCCESS)
      goto err_free_sr_csw;

   *ctx_out = ctx;
   return VK_SUCCESS;

err_free_sr_csw:
   for (uint32_t i = 0U; i < 2U; i++) {
      if (ctx->csw_resume_pds[i].pvr_bo)
         pvr_bo_suballoc_free(ctx->csw_resume_pds[i].pvr_bo);
      if (ctx->csw_store_pds[i].pvr_bo)
         pvr_bo_suballoc_free(ctx->csw_store_pds[i].pvr_bo);
      if (ctx->csw_store_usc_bo[i])
         pvr_bo_suballoc_free(ctx->csw_store_usc_bo[i]);
   }
   if (ctx->reset_status_bo)
      pvr_bo_free(device, ctx->reset_status_bo);
err_free_sr_state:
   pvr_bo_free(device, ctx->sr_state_bo);
err_free_csw_noop_pds:
   pvr_bo_suballoc_free(ctx->csw_noop_pds.pvr_bo);
err_free_csw_noop_usc:
   pvr_bo_suballoc_free(ctx->csw_noop_usc_bo);
err_free_3d_state:
   pvr_bo_free(device, ctx->context_state_3d_bo);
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

static void
pvr_volcanic_free_suballoc_maybe_unquiesced(struct pvr_device *device,
                                            struct pvr_suballoc_bo **bo_ptr,
                                            bool unquiesced)
{
   if (!*bo_ptr)
      return;

   if (unquiesced) {
      pvr_bo_free_unquiesced_host(device, (*bo_ptr)->bo);
      vk_free(&device->vk.alloc, *bo_ptr);
   } else {
      pvr_bo_suballoc_free(*bo_ptr);
   }
   *bo_ptr = NULL;
}

void pvr_volcanic_render_ctx_destroy(struct pvr_volcanic_render_ctx *ctx)
{
   if (!ctx)
      return;

   if (ctx->ws_ctx)
      ctx->device->ws->ops->render_ctx_destroy(ctx->ws_ctx);

   const bool unquiesced = ctx->device->ws->compute_teardown_unquiesced;
   for (uint32_t i = 0U; i < 2U; i++) {
      pvr_volcanic_free_suballoc_maybe_unquiesced(
         ctx->device, &ctx->csw_resume_pds[i].pvr_bo, unquiesced);
      pvr_volcanic_free_suballoc_maybe_unquiesced(
         ctx->device, &ctx->csw_store_pds[i].pvr_bo, unquiesced);
      pvr_volcanic_free_suballoc_maybe_unquiesced(
         ctx->device, &ctx->csw_store_usc_bo[i], unquiesced);
   }
   if (ctx->reset_status_bo) {
      if (unquiesced)
         pvr_bo_free_unquiesced_host(ctx->device, ctx->reset_status_bo);
      else
         pvr_bo_free(ctx->device, ctx->reset_status_bo);
   }
   if (ctx->sr_state_bo) {
      if (unquiesced)
         pvr_bo_free_unquiesced_host(ctx->device, ctx->sr_state_bo);
      else
         pvr_bo_free(ctx->device, ctx->sr_state_bo);
   }
   pvr_volcanic_free_suballoc_maybe_unquiesced(
      ctx->device, &ctx->csw_noop_pds.pvr_bo, unquiesced);
   pvr_volcanic_free_suballoc_maybe_unquiesced(
      ctx->device, &ctx->csw_noop_usc_bo, unquiesced);
   if (ctx->context_state_3d_bo) {
      if (unquiesced)
         pvr_bo_free_unquiesced_host(ctx->device, ctx->context_state_3d_bo);
      else
         pvr_bo_free(ctx->device, ctx->context_state_3d_bo);
   }
   if (ctx->geom_state_bo) {
      if (unquiesced)
         pvr_bo_free_unquiesced_host(ctx->device, ctx->geom_state_bo);
      else
         pvr_bo_free(ctx->device, ctx->geom_state_bo);
   }
   if (ctx->vdm_state_bo) {
      if (unquiesced)
         pvr_bo_free_unquiesced_host(ctx->device, ctx->vdm_state_bo);
      else
         pvr_bo_free(ctx->device, ctx->vdm_state_bo);
   }
   if (ctx->frag_flush_rt) {
      if (unquiesced) {
         struct pvr_volcanic_deferred_rt *deferred_rt =
            vk_zalloc(&ctx->device->vk.alloc, sizeof(*deferred_rt), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
         if (deferred_rt) {
            deferred_rt->rt_dataset = ctx->frag_flush_rt;
            simple_mtx_lock(&ctx->device->rs_mtx);
            list_addtail(&deferred_rt->link,
                         &ctx->device->volcanic_deferred_rt_datasets);
            simple_mtx_unlock(&ctx->device->rs_mtx);
         }
      } else {
         pvr_volcanic_render_target_dataset_destroy(ctx->frag_flush_rt);
      }
   }
   if (ctx->frag_flush_eot_pds_bo) {
      if (unquiesced)
         pvr_bo_free_unquiesced_host(ctx->device, ctx->frag_flush_eot_pds_bo);
      else
         pvr_bo_free(ctx->device, ctx->frag_flush_eot_pds_bo);
   }
   if (ctx->frag_flush_meta_bo) {
      if (unquiesced)
         pvr_bo_free_unquiesced_host(ctx->device, ctx->frag_flush_meta_bo);
      else
         pvr_bo_free(ctx->device, ctx->frag_flush_meta_bo);
   }
   if (ctx->frag_flush_stream_bo) {
      if (unquiesced)
         pvr_bo_free_unquiesced_host(ctx->device, ctx->frag_flush_stream_bo);
      else
         pvr_bo_free(ctx->device, ctx->frag_flush_stream_bo);
   }
   if (ctx->vdm_callstack_bo) {
      if (unquiesced)
         pvr_bo_free_unquiesced_host(ctx->device, ctx->vdm_callstack_bo);
      else
         pvr_bo_free(ctx->device, ctx->vdm_callstack_bo);
   }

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

static VkResult pvr_volcanic_process_queue_waits(
   struct pvr_queue *queue,
   struct vk_sync_wait *waits,
   uint32_t wait_count);

struct pvr_volcanic_shmem_slot {
   struct list_head link;
   struct pvr_bo *bo;
   size_t size;
   int sync_fd;
   struct list_head transient_bos;
   struct list_head transient_suballoc_bos;
};

static void
pvr_volcanic_shmem_slot_free_transients(struct pvr_device *device,
                                        struct pvr_volcanic_shmem_slot *slot)
{
   list_for_each_entry_safe (struct pvr_bo, bo, &slot->transient_bos, link) {
      list_del(&bo->link);
      pvr_bo_free(device, bo);
   }
   list_for_each_entry_safe (struct pvr_suballoc_bo,
                             sbo,
                             &slot->transient_suballoc_bos,
                             link) {
      list_del(&sbo->link);
      pvr_bo_suballoc_free(sbo);
   }
}

static void
pvr_volcanic_shmem_slot_destroy(struct pvr_device *device,
                                struct pvr_volcanic_shmem_slot *slot)
{
   if (slot->sync_fd >= 0)
      close(slot->sync_fd);
   pvr_volcanic_shmem_slot_free_transients(device, slot);
   if (slot->bo)
      pvr_bo_free(device, slot->bo);
   vk_free(&device->vk.alloc, slot);
}

static inline void pvr_volcanic_mark_unquiesced_loss(struct pvr_device *device)
{
   p_atomic_set(&device->volcanic_unquiesced_loss, 1);
   p_atomic_set(&device->ws->device_lost, 1);
}

void pvr_volcanic_shmem_pool_fini(struct pvr_device *device)
{
   for (unsigned q = 0U; q < ARRAY_SIZE(device->compute_shmem_inflight_slots); q++) {
      list_for_each_entry (struct pvr_volcanic_shmem_slot,
                           slot,
                           &device->compute_shmem_inflight_slots[q],
                           link) {
         if (slot->sync_fd < 0 || pvr_sync_fd_poll_ready(slot->sync_fd) <= 0) {
            pvr_volcanic_mark_unquiesced_loss(device);
            device->ws->compute_teardown_unquiesced = true;
         }
      }
   }
   list_for_each_entry (struct pvr_volcanic_shmem_slot,
                        slot,
                        &device->compute_shmem_pinned_slots,
                        link) {
      if (slot->sync_fd < 0 || pvr_sync_fd_poll_ready(slot->sync_fd) <= 0) {
         pvr_volcanic_mark_unquiesced_loss(device);
         device->ws->compute_teardown_unquiesced = true;
      }
   }

   if (device->ws->compute_teardown_unquiesced) {
      list_for_each_entry_safe (struct pvr_volcanic_shmem_slot,
                                slot,
                                &device->compute_shmem_idle_slots,
                                link) {
         list_del(&slot->link);
         if (slot->sync_fd >= 0) {
            close(slot->sync_fd);
            slot->sync_fd = -1;
         }
         list_addtail(&slot->link, &device->compute_shmem_pinned_slots);
      }
      for (unsigned q = 0U; q < ARRAY_SIZE(device->compute_shmem_inflight_slots); q++) {
         list_for_each_entry_safe (struct pvr_volcanic_shmem_slot,
                                   slot,
                                   &device->compute_shmem_inflight_slots[q],
                                   link) {
            list_del(&slot->link);
            if (slot->sync_fd >= 0) {
               close(slot->sync_fd);
               slot->sync_fd = -1;
            }
            list_addtail(&slot->link, &device->compute_shmem_pinned_slots);
         }
      }
      list_for_each_entry (struct pvr_volcanic_shmem_slot,
                           slot,
                           &device->compute_shmem_pinned_slots,
                           link) {
         if (slot->sync_fd >= 0) {
            close(slot->sync_fd);
            slot->sync_fd = -1;
         }
      }
      device->compute_shmem_idle_count = 0U;
      __atomic_store_n(&device->compute_shmem_inflight_count, 0U,
                       __ATOMIC_RELEASE);
      return;
   }

   list_for_each_entry_safe (struct pvr_volcanic_shmem_slot,
                             slot,
                             &device->compute_shmem_idle_slots,
                             link) {
      list_del(&slot->link);
      pvr_volcanic_shmem_slot_destroy(device, slot);
   }
   for (unsigned q = 0U; q < ARRAY_SIZE(device->compute_shmem_inflight_slots); q++) {
      list_for_each_entry_safe (struct pvr_volcanic_shmem_slot,
                                slot,
                                &device->compute_shmem_inflight_slots[q],
                                link) {
         list_del(&slot->link);
         pvr_volcanic_shmem_slot_destroy(device, slot);
      }
   }
   list_for_each_entry_safe (struct pvr_volcanic_shmem_slot,
                             slot,
                             &device->compute_shmem_pinned_slots,
                             link) {
      list_del(&slot->link);
      pvr_volcanic_shmem_slot_destroy(device, slot);
   }
   device->compute_shmem_idle_count = 0U;
   __atomic_store_n(&device->compute_shmem_inflight_count, 0U,
                    __ATOMIC_RELEASE);
}

void pvr_volcanic_shmem_pool_free_unquiesced_host(struct pvr_device *device)
{
   list_for_each_entry_safe (struct pvr_volcanic_shmem_slot,
                             slot,
                             &device->compute_shmem_pinned_slots,
                             link) {
      if (slot->sync_fd >= 0) {
         close(slot->sync_fd);
         slot->sync_fd = -1;
      }
      list_for_each_entry_safe (struct pvr_bo, bo, &slot->transient_bos, link) {
         list_del(&bo->link);
         pvr_bo_free_unquiesced_host(device, bo);
      }
      list_for_each_entry_safe (struct pvr_suballoc_bo,
                                sbo,
                                &slot->transient_suballoc_bos,
                                link) {
         list_del(&sbo->link);
         pvr_bo_free_unquiesced_host(device, sbo->bo);
         vk_free(&device->vk.alloc, sbo);
      }
      if (slot->bo)
         pvr_bo_free_unquiesced_host(device, slot->bo);
      list_del(&slot->link);
      vk_free(&device->vk.alloc, slot);
   }
}

#define PVR_VOLCANIC_SHMEM_POOL_IDLE_MAX 16U

static void
pvr_volcanic_shmem_slot_release_idle(struct pvr_device *device,
                                     struct pvr_volcanic_shmem_slot *slot)
{
   if (slot->sync_fd >= 0) {
      close(slot->sync_fd);
      slot->sync_fd = -1;
   }
   pvr_volcanic_shmem_slot_free_transients(device, slot);

   bool destroy_now = false;
   simple_mtx_lock(&device->compute_shmem_pool_mtx);
   if (device->compute_shmem_idle_count < PVR_VOLCANIC_SHMEM_POOL_IDLE_MAX) {
      list_addtail(&slot->link, &device->compute_shmem_idle_slots);
      device->compute_shmem_idle_count++;
   } else {
      destroy_now = true;
   }
   simple_mtx_unlock(&device->compute_shmem_pool_mtx);

   if (destroy_now)
      pvr_volcanic_shmem_slot_destroy(device, slot);
}

/* Makes the slots of finished jobs available again. */
static VkResult pvr_volcanic_shmem_pool_retire(struct pvr_device *device)
{
   struct list_head to_retire;
   bool fence_error = false;

   list_inithead(&to_retire);

   simple_mtx_lock(&device->compute_shmem_pool_mtx);
   for (unsigned q = 0U; q < ARRAY_SIZE(device->compute_shmem_inflight_slots); q++) {
      list_for_each_entry_safe (struct pvr_volcanic_shmem_slot,
                                slot,
                                &device->compute_shmem_inflight_slots[q],
                                link) {
         if (slot->sync_fd >= 0) {
            int poll_ret = pvr_sync_fd_poll_ready(slot->sync_fd);
            if (poll_ret <= 0) {
               if (poll_ret == 0)
                  break;
               close(slot->sync_fd);
               slot->sync_fd = -1;
               list_del(&slot->link);
               __atomic_sub_fetch(&device->compute_shmem_inflight_count, 1U,
                                  __ATOMIC_RELEASE);
               list_addtail(&slot->link, &device->compute_shmem_pinned_slots);
               fence_error = true;
               break;
            }
            close(slot->sync_fd);
            slot->sync_fd = -1;
         }
         list_del(&slot->link);
         __atomic_sub_fetch(&device->compute_shmem_inflight_count, 1U,
                            __ATOMIC_RELEASE);
         list_addtail(&slot->link, &to_retire);
      }
   }
   simple_mtx_unlock(&device->compute_shmem_pool_mtx);

   list_for_each_entry_safe (struct pvr_volcanic_shmem_slot,
                             slot,
                             &to_retire,
                             link) {
      pvr_volcanic_shmem_slot_free_transients(device, slot);
   }

   simple_mtx_lock(&device->compute_shmem_pool_mtx);
   list_for_each_entry_safe (struct pvr_volcanic_shmem_slot,
                             slot,
                             &to_retire,
                             link) {
      list_del(&slot->link);
      list_addtail(&slot->link, &device->compute_shmem_idle_slots);
      device->compute_shmem_idle_count++;
   }

   simple_mtx_unlock(&device->compute_shmem_pool_mtx);

   if (fence_error) {
      pvr_volcanic_mark_unquiesced_loss(device);
      return vk_device_set_lost(&device->vk,
                                "compute shared-memory slot fence error");
   }

   return VK_SUCCESS;
}

/* Frees the slots that aren't in use. Returns false if there were none. */
static bool pvr_volcanic_shmem_pool_trim(struct pvr_device *device)
{
   struct list_head idle;

   /* An error means that the device is lost, which others will report. */
   (void)pvr_volcanic_shmem_pool_retire(device);

   list_inithead(&idle);
   simple_mtx_lock(&device->compute_shmem_pool_mtx);
   list_splicetail(&device->compute_shmem_idle_slots, &idle);
   list_inithead(&device->compute_shmem_idle_slots);
   device->compute_shmem_idle_count = 0U;
   simple_mtx_unlock(&device->compute_shmem_pool_mtx);

   if (list_is_empty(&idle))
      return false;

   list_for_each_entry_safe (struct pvr_volcanic_shmem_slot, slot, &idle, link) {
      list_del(&slot->link);
      pvr_volcanic_shmem_slot_destroy(device, slot);
   }
   return true;
}

/* Frees already-completed inflight BO batches on every queue. Defined with
 * the batch retirement code below; declared here for the scratch paths.
 */
static bool pvr_volcanic_reclaim_completed_bo_batches(struct pvr_device *device);
static bool pvr_volcanic_bo_batch_wait(struct pvr_device *device,
                                       int64_t deadline);

/* References are only added with the mutex held, so if the device has the only
 * one, neither a command buffer nor a job uses the memory.
 */
static bool
pvr_volcanic_shared_scratch_trim_locked(struct pvr_device *device,
                                        struct pvr_volcanic_shared_scratch *shared)
{
   simple_mtx_assert_locked(&device->volcanic.shared_scratch_mtx);

   if (!shared->bo || p_atomic_read(&shared->bo->ref_count) != 1U)
      return false;

   pvr_bo_free(device, shared->bo);
   *shared = (struct pvr_volcanic_shared_scratch){ 0 };
   return true;
}

/* Frees memory of shaders that is only kept for later. Returns false if there
 * was none.
 */
bool pvr_volcanic_scratch_trim(struct pvr_device *device)
{
   bool freed = pvr_volcanic_shmem_pool_trim(device);

   simple_mtx_lock(&device->volcanic.shared_scratch_mtx);
   freed |= pvr_volcanic_shared_scratch_trim_locked(
      device, &device->volcanic.shared_spill);
   freed |= pvr_volcanic_shared_scratch_trim_locked(
      device, &device->volcanic.shared_private);
   simple_mtx_unlock(&device->volcanic.shared_scratch_mtx);

   /* Finished jobs keep their scratch buffers alive until the next submit
    * reaps their batches. If the GPU is idle, that may never come before
    * the caller runs out of scratch space, so drop the references of
    * batches that already completed and trim again. This only polls fence
    * state: a batch that is still running stays untouched.
    */
   if (pvr_volcanic_reclaim_completed_bo_batches(device)) {
      freed = true;
      simple_mtx_lock(&device->volcanic.shared_scratch_mtx);
      freed |= pvr_volcanic_shared_scratch_trim_locked(
         device, &device->volcanic.shared_spill);
      freed |= pvr_volcanic_shared_scratch_trim_locked(
         device, &device->volcanic.shared_private);
      simple_mtx_unlock(&device->volcanic.shared_scratch_mtx);
   }

   return freed;
}

static VkResult pvr_volcanic_scratch_bo_try_alloc(struct pvr_device *device,
                                                  uint64_t size,
                                                  struct pvr_bo **bo_out)
{
   return pvr_bo_alloc(device,
                       device->heaps.general_heap,
                       size,
                       4096U,
                       PVR_BO_ALLOC_FLAG_SCRATCH,
                       bo_out);
}

/* Allocates memory that running shaders use for private or shared memory. */
VkResult pvr_volcanic_scratch_bo_alloc(struct pvr_device *device,
                                       uint64_t size,
                                       struct pvr_bo **bo_out)
{
   VkResult result;

   do {
      result = pvr_volcanic_scratch_bo_try_alloc(device, size, bo_out);
   } while (result == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
            pvr_volcanic_scratch_trim(device));

   return result;
}

static VkResult
pvr_volcanic_shared_scratch_try_get(struct pvr_device *device,
                                    struct pvr_volcanic_shared_scratch *shared,
                                    uint32_t min_stride,
                                    struct pvr_volcanic_shared_scratch *out)
{
   VkResult result = VK_SUCCESS;

   /* Also held while allocating, for others to wait for the new buffer instead
    * of allocating their own.
    */
   simple_mtx_lock(&device->volcanic.shared_scratch_mtx);

   if (!shared->bo || shared->stride < min_stride) {
      /* 6 USC clusters * 64 slots * 128 instances = 49152 simultaneous hardware
       * instances; flat_inst_id is clamped to 0..65535.
       */
      const uint64_t size = (uint64_t)min_stride * 65536ULL;
      struct pvr_bo *bo = NULL;

      /* This one is too small for good. */
      pvr_volcanic_shared_scratch_trim_locked(device, shared);

      do {
         result = pvr_volcanic_scratch_bo_try_alloc(device, size, &bo);
      } while (result == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
               (pvr_volcanic_shmem_pool_trim(device) ||
                pvr_volcanic_shared_scratch_trim_locked(
                   device, &device->volcanic.shared_spill) ||
                pvr_volcanic_shared_scratch_trim_locked(
                   device, &device->volcanic.shared_private)));

      if (result == VK_SUCCESS) {
         pvr_bo_free(device, shared->bo);
         shared->bo = bo;
         shared->stride = min_stride;
      }
   }

   if (result == VK_SUCCESS) {
      p_atomic_inc(&shared->bo->ref_count);
      *out = *shared;
   }

   simple_mtx_unlock(&device->volcanic.shared_scratch_mtx);

   return result;
}

/* Returns whether new command buffers would get this buffer, too. */
bool pvr_volcanic_shared_scratch_is_current(
   struct pvr_device *device,
   const struct pvr_volcanic_shared_scratch *shared,
   const struct pvr_bo *bo)
{
   simple_mtx_lock(&device->volcanic.shared_scratch_mtx);
   const bool current = shared->bo == bo;
   simple_mtx_unlock(&device->volcanic.shared_scratch_mtx);

   return current;
}

static VkResult
pvr_volcanic_shmem_slot_try_acquire(struct pvr_device *device,
                                    size_t required_size,
                                    struct pvr_volcanic_shmem_slot **slot_out)
{
   struct list_head to_destroy;
   struct pvr_volcanic_shmem_slot *chosen = NULL;

   list_inithead(&to_destroy);

   VkResult result = pvr_volcanic_shmem_pool_retire(device);
   if (result != VK_SUCCESS)
      return result;

   simple_mtx_lock(&device->compute_shmem_pool_mtx);
   list_for_each_entry (struct pvr_volcanic_shmem_slot,
                        slot,
                        &device->compute_shmem_idle_slots,
                        link) {
      if (slot->size >= required_size &&
          (!chosen || slot->size < chosen->size)) {
         chosen = slot;
      }
   }
   if (chosen) {
      list_del(&chosen->link);
      device->compute_shmem_idle_count--;
   }

   while (device->compute_shmem_idle_count > PVR_VOLCANIC_SHMEM_POOL_IDLE_MAX) {
      struct pvr_volcanic_shmem_slot *evict = list_first_entry(
         &device->compute_shmem_idle_slots, struct pvr_volcanic_shmem_slot, link);
      list_del(&evict->link);
      device->compute_shmem_idle_count--;
      list_addtail(&evict->link, &to_destroy);
   }
   simple_mtx_unlock(&device->compute_shmem_pool_mtx);

   list_for_each_entry_safe (struct pvr_volcanic_shmem_slot,
                             slot,
                             &to_destroy,
                             link) {
      list_del(&slot->link);
      pvr_volcanic_shmem_slot_destroy(device, slot);
   }

   if (!chosen) {
      const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
      const uint32_t num_clusters =
         MAX2(PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 6U), 6U);
      const size_t max_cached = (size_t)(num_clusters * 128U) * (32U * 1024U);
      size_t alloc_size = MAX2((size_t)util_next_power_of_two64(required_size),
                               (size_t)(64U * 1024U));
      if (required_size <= max_cached && alloc_size > max_cached)
         alloc_size = max_cached;

      chosen = vk_zalloc(&device->vk.alloc,
                         sizeof(*chosen),
                         8U,
                         VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (!chosen)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

      chosen->sync_fd = -1;
      chosen->size = alloc_size;
      list_inithead(&chosen->transient_bos);
      list_inithead(&chosen->transient_suballoc_bos);

      VkResult res =
         pvr_volcanic_scratch_bo_alloc(device, alloc_size, &chosen->bo);
      if (res != VK_SUCCESS) {
         chosen->bo = NULL;
         pvr_volcanic_shmem_slot_destroy(device, chosen);
         return res;
      }
   }

   *slot_out = chosen;
   return VK_SUCCESS;
}

/* For callers that only limit each wait, not all of them together. */
#define PVR_VOLCANIC_JOB_WAIT_DEADLINE() \
   os_time_get_absolute_timeout(10ULL * 1000ULL * 1000ULL * 1000ULL)

/* Waits for a sync file until a time of os_time_get_nano(). Unlike with
 * sync_wait(), signals don't start the wait over.
 */
static bool pvr_volcanic_sync_fd_wait_until(int fd, int64_t deadline)
{
   struct pollfd pfd = {
      .fd = fd,
      .events = POLLIN,
   };
   int ret;

   do {
      const int64_t left_ms = (deadline - os_time_get_nano()) / 1000000LL;
      ret = poll(&pfd, 1, (int)CLAMP(left_ms, 0LL, (int64_t)INT_MAX));
   } while (ret < 0 && (errno == EINTR || errno == EAGAIN));

   return ret > 0 && !(pfd.revents & (POLLERR | POLLNVAL));
}

/* Waits for the oldest job of any queue that uses a slot. Returns false if
 * there is none or it doesn't finish by the deadline.
 */
static bool pvr_volcanic_shmem_pool_wait(struct pvr_device *device,
                                         int64_t deadline)
{
   int fd = -1;

   simple_mtx_lock(&device->compute_shmem_pool_mtx);
   for (unsigned q = 0U;
        fd < 0 && q < ARRAY_SIZE(device->compute_shmem_inflight_slots);
        q++) {
      if (!list_is_empty(&device->compute_shmem_inflight_slots[q])) {
         const struct pvr_volcanic_shmem_slot *slot =
            list_first_entry(&device->compute_shmem_inflight_slots[q],
                             struct pvr_volcanic_shmem_slot,
                             link);
         fd = os_dupfd_cloexec(slot->sync_fd);
      }
   }
   simple_mtx_unlock(&device->compute_shmem_pool_mtx);

   if (fd < 0)
      return false;

   const bool done = pvr_volcanic_sync_fd_wait_until(fd, deadline);
   close(fd);
   return done;
}

/**
 * \brief Get memory for spilled registers or private memory.
 *
 * Shaders address it by the hardware slot they run in. Whatever runs at the same
 * time is in different slots, whether it is from the same command buffer or not.
 * Nothing in it outlives a task either. So all command buffers can use the same
 * memory, as long as they agree on the number of bytes per instance.
 *
 * If a shader needs more than there is, allocate a new buffer. Command buffers
 * that use the old one keep it alive.
 *
 * \param[in] device      Logical device pointer.
 * \param[in,out] shared  shared_spill or shared_private of the device.
 * \param[in] min_stride  Number of bytes each instance needs.
 * \param[out] out        The buffer, with a reference for the caller, and the
 *                        number of bytes per instance that shaders have to use.
 */
VkResult
pvr_volcanic_shared_scratch_get(struct pvr_device *device,
                                struct pvr_volcanic_shared_scratch *shared,
                                uint32_t min_stride,
                                struct pvr_volcanic_shared_scratch *out)
{
   VkResult result;

   /* Jobs in flight may have what is missing, see
    * pvr_volcanic_shmem_slot_acquire(). First drop the references of
    * batches that already finished; only wait if that didn't help. Not every
    * job has a slot, and batches can finish later than the slots of their jobs.
    */
   do {
      result =
         pvr_volcanic_shared_scratch_try_get(device, shared, min_stride, out);
   } while (result == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
            (pvr_volcanic_reclaim_completed_bo_batches(device) ||
             pvr_volcanic_shmem_pool_wait(device,
                                          PVR_VOLCANIC_JOB_WAIT_DEADLINE()) ||
             pvr_volcanic_bo_batch_wait(device,
                                        PVR_VOLCANIC_JOB_WAIT_DEADLINE())));

   return result;
}

/* Like pvr_volcanic_scratch_bo_alloc(), but waits for jobs in flight if they
 * have what is missing. The retries and waits together take no longer than
 * scratch_wait_ms, however often a wait makes progress or is interrupted.
 *
 * Jobs can depend on later submissions, so this is not for callers that hold a
 * lock which submitting takes.
 */
VkResult pvr_volcanic_scratch_bo_alloc_wait(struct pvr_device *device,
                                            uint64_t size,
                                            struct pvr_bo **bo_out)
{
   const int64_t deadline = os_time_get_absolute_timeout(
      (uint64_t)device->volcanic.scratch_wait_ms * 1000000ULL);
   VkResult result;

   do {
      result = pvr_volcanic_scratch_bo_alloc(device, size, bo_out);
   } while (result == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
            os_time_get_nano() < deadline &&
            (pvr_volcanic_shmem_pool_wait(device, deadline) ||
             pvr_volcanic_bo_batch_wait(device, deadline)));

   return result;
}

static VkResult
pvr_volcanic_shmem_slot_acquire(struct pvr_device *device,
                                size_t required_size,
                                struct pvr_volcanic_shmem_slot **slot_out)
{
   VkResult result;

   /* The number of jobs in flight isn't limited, but the memory for them is.
    * Failing the submission would be fatal to most applications, so wait for
    * earlier ones to return their slots first. Scratch buffers count towards
    * the same limit, and batches keep those, also of jobs without a slot.
    */
   do {
      result =
         pvr_volcanic_shmem_slot_try_acquire(device, required_size, slot_out);
   } while (result == VK_ERROR_OUT_OF_DEVICE_MEMORY &&
            (pvr_volcanic_reclaim_completed_bo_batches(device) ||
             pvr_volcanic_shmem_pool_wait(device,
                                          PVR_VOLCANIC_JOB_WAIT_DEADLINE()) ||
             pvr_volcanic_bo_batch_wait(device,
                                        PVR_VOLCANIC_JOB_WAIT_DEADLINE())));

   if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
      return vk_errorf(device,
                       result,
                       "no memory for %zu bytes of workgroup shared memory",
                       required_size);
   }
   return result;
}

static VkResult
pvr_volcanic_clone_shmem_sub_cmd(struct pvr_device *device,
                                 const struct pvr_volcanic_sub_cmd *sub_cmd,
                                 struct pvr_volcanic_shmem_slot *slot,
                                 uint64_t shmem_va,
                                 pvr_dev_addr_t *ctrl_stream_base_out)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   const uint32_t csb_bo_count = list_length(&sub_cmd->control_stream.pvr_bo_list);
   const uint32_t patch_count =
      util_dynarray_num_elements(&sub_cmd->shmem_patches,
                                 struct pvr_volcanic_shmem_patch);

   if (csb_bo_count == 0U || patch_count == 0U) {
      *ctrl_stream_base_out = pvr_csb_get_start_address(&sub_cmd->control_stream);
      return VK_SUCCESS;
   }

   struct pvr_bo *orig_inline[16];
   struct pvr_bo *cloned_inline[16];
   struct pvr_bo **orig_bos = orig_inline;
   struct pvr_bo **cloned_bos = cloned_inline;
   if (csb_bo_count > ARRAY_SIZE(orig_inline)) {
      orig_bos = vk_alloc(&device->vk.alloc,
                          csb_bo_count * sizeof(*orig_bos),
                          8U,
                          VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      cloned_bos = vk_alloc(&device->vk.alloc,
                            csb_bo_count * sizeof(*cloned_bos),
                            8U,
                            VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (!orig_bos || !cloned_bos) {
         if (orig_bos && orig_bos != orig_inline)
            vk_free(&device->vk.alloc, orig_bos);
         if (cloned_bos && cloned_bos != cloned_inline)
            vk_free(&device->vk.alloc, cloned_bos);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   VkResult result = VK_SUCCESS;
   uint32_t idx = 0U;
   list_for_each_entry (struct pvr_bo, orig_bo, &sub_cmd->control_stream.pvr_bo_list, link) {
      orig_bos[idx] = orig_bo;
      struct pvr_bo *cloned_bo = NULL;
      result = pvr_bo_alloc(device,
                            device->heaps.general_heap,
                            orig_bo->bo->size,
                            cache_line_size,
                            PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                            &cloned_bo);
      if (result != VK_SUCCESS || !cloned_bo) {
         if (result == VK_SUCCESS)
            result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto out_free_arrays;
      }
      memcpy(cloned_bo->bo->map, orig_bo->bo->map, orig_bo->bo->size);
      list_addtail(&cloned_bo->link, &slot->transient_bos);
      cloned_bos[idx] = cloned_bo;
      idx++;
   }

   for (uint32_t i = 0U; i + 1U < csb_bo_count; i++) {
      uint32_t expected_link[2];
      uint32_t new_link[2];
      pvr_volcanic_pack_cdm_stream_link(orig_bos[i + 1U]->vma->dev_addr, expected_link);
      pvr_volcanic_pack_cdm_stream_link(cloned_bos[i + 1U]->vma->dev_addr, new_link);

      uint32_t *words = (uint32_t *)cloned_bos[i]->bo->map;
      const uint32_t limit = cloned_bos[i]->bo->size / sizeof(uint32_t);
      bool found = false;
      for (uint32_t off = 0U; off + 2U <= limit; off += 8U) {
         if (words[off] == expected_link[0] &&
             words[off + 1U] == expected_link[1]) {
            words[off] = new_link[0];
            words[off + 1U] = new_link[1];
            found = true;
            break;
         }
      }
      if (!found) {
         mesa_loge("compute control stream link to clone not found");
         result = vk_error(device, VK_ERROR_DEVICE_LOST);
         goto out_free_arrays;
      }
   }

   uint64_t total_sh_bytes = 0ULL;
   uint64_t total_pds_bytes = 0ULL;
   util_dynarray_foreach (&sub_cmd->shmem_patches,
                          struct pvr_volcanic_shmem_patch,
                          patch) {
      const uint64_t sh_bytes =
         ALIGN_POT((uint64_t)patch->sh_dwords * sizeof(uint32_t), 16ULL);
      const uint64_t chunks = patch->burst_count
         ? (uint64_t)patch->burst_count
         : DIV_ROUND_UP(patch->sh_dwords, MAX2(patch->doutd_chunk_limit, 1U));
      const uint64_t pds_data_bytes = (chunks + patch->has_preamble) * 16ULL;
      const uint64_t pds_code_bytes =
         ALIGN_POT((chunks + 1ULL + patch->has_preamble) * sizeof(uint32_t),
                   16ULL);
      if (total_sh_bytes > UINT32_MAX - sh_bytes ||
          pds_data_bytes > UINT32_MAX - pds_code_bytes ||
          total_pds_bytes > UINT32_MAX - (pds_data_bytes + pds_code_bytes)) {
         result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto out_free_arrays;
      }
      total_sh_bytes += sh_bytes;
      total_pds_bytes += pds_data_bytes + pds_code_bytes;
   }

   struct pvr_bo *sh_copy_bo = NULL;
   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         MAX2(total_sh_bytes, 64ULL),
                         128U,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                         &sh_copy_bo);
   if (result != VK_SUCCESS || !sh_copy_bo) {
      if (result == VK_SUCCESS)
         result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto out_free_arrays;
   }
   list_addtail(&sh_copy_bo->link, &slot->transient_bos);

   struct pvr_suballoc_bo *pds_sbo = NULL;
   result = pvr_bo_suballoc(&device->suballoc_pds,
                            (uint32_t)MAX2(total_pds_bytes, 16ULL),
                            16U,
                            false,
                            &pds_sbo);
   if (result != VK_SUCCESS || !pds_sbo) {
      if (result == VK_SUCCESS)
         result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto out_free_arrays;
   }
   list_addtail(&pds_sbo->link, &slot->transient_suballoc_bos);

   uint8_t *sh_copy_base = (uint8_t *)sh_copy_bo->bo->map;
   uint8_t *pds_base = (uint8_t *)pvr_bo_suballoc_get_map_addr(pds_sbo);
   const uint64_t pds_base_offset =
      pds_sbo->dev_addr.addr - device->heaps.pds_heap->base_addr.addr;

   uint64_t sh_byte_off = 0ULL;
   uint64_t pds_byte_off = 0ULL;
   util_dynarray_foreach (&sub_cmd->shmem_patches,
                          struct pvr_volcanic_shmem_patch,
                          patch) {
      struct pvr_bo *target_csb = NULL;
      for (uint32_t c = 0U; c < csb_bo_count; c++) {
         if (orig_bos[c] == patch->csb_bo) {
            target_csb = cloned_bos[c];
            break;
         }
      }
      if (!target_csb ||
          patch->csb_kernel_dword_off + 8U >
             target_csb->bo->size / sizeof(uint32_t)) {
         mesa_loge("compute control stream to patch not found");
         result = vk_error(device, VK_ERROR_DEVICE_LOST);
         goto out_free_arrays;
      }

      uint32_t *sh_dst = (uint32_t *)(sh_copy_base + sh_byte_off);
      const pvr_dev_addr_t sh_dst_va =
         PVR_DEV_ADDR_OFFSET(sh_copy_bo->vma->dev_addr, sh_byte_off);
      memcpy(sh_dst, patch->sh_img, (size_t)patch->sh_dwords * sizeof(uint32_t));
      if (patch->sh_start + 2U <= patch->sh_dwords) {
         sh_dst[patch->sh_start + 0U] = (uint32_t)(shmem_va & 0xffffffffULL);
         sh_dst[patch->sh_start + 1U] = (uint32_t)(shmem_va >> 32);
      }

      uint32_t *pds_dw = (uint32_t *)(pds_base + pds_byte_off);
      const uint32_t limit = MAX2(patch->doutd_chunk_limit, 1U);
      const uint32_t chunks = patch->burst_count
         ? patch->burst_count
         : DIV_ROUND_UP(patch->sh_dwords, limit);
      const uint64_t data_bytes = (uint64_t)(chunks + patch->has_preamble) * 16ULL;
      const uint64_t code_bytes =
         ALIGN_POT(((uint64_t)chunks + 1ULL + patch->has_preamble) *
                      sizeof(uint32_t),
                   16ULL);
      uint32_t *code_dw = (uint32_t *)(pds_base + pds_byte_off + data_bytes);
      memset(code_dw, 0, code_bytes);

      uint32_t chunk_idx = 0U;
      if (patch->burst_count && patch->pds_data_ptr) {
         memcpy(pds_dw, patch->pds_data_ptr, (size_t)chunks * 16ULL);
         const uint64_t orig_lo = patch->orig_sh_addr;
         const uint64_t orig_hi =
            orig_lo + (uint64_t)patch->sh_dwords * sizeof(uint32_t);
         const uint64_t addr_mask = (UINT64_C(1) << 48) - 1U;
         for (; chunk_idx < chunks; chunk_idx++) {
            const uint64_t raw =
               (uint64_t)pds_dw[chunk_idx * 4U + 0U] |
               ((uint64_t)pds_dw[chunk_idx * 4U + 1U] << 32);
            const uint64_t sbase = raw & addr_mask;
            if (sbase >= orig_lo && sbase < orig_hi) {
               const uint64_t new_sbase =
                  (sh_dst_va.addr + (sbase - orig_lo)) & addr_mask;
               const uint64_t patched = (raw & ~addr_mask) | new_sbase;
               pds_dw[chunk_idx * 4U + 0U] = (uint32_t)(patched & 0xffffffffULL);
               pds_dw[chunk_idx * 4U + 1U] = (uint32_t)(patched >> 32);
            }
            const bool is_last = (chunk_idx + 1U == chunks);
            code_dw[chunk_idx] = pvr_volcanic_pack_pds_inst_doutd(
               false, is_last && !patch->has_preamble,
               chunk_idx * 2U, chunk_idx * 4U + 2U);
         }
      } else {
         for (uint32_t off = 0U; off < patch->sh_dwords; off += limit, chunk_idx++) {
            const uint32_t chunk_dw = MIN2(limit, patch->sh_dwords - off);
            const bool is_last = (off + chunk_dw >= patch->sh_dwords);
            const pvr_dev_addr_t chunk_addr =
               PVR_DEV_ADDR_OFFSET(sh_dst_va, (uint64_t)off * sizeof(uint32_t));
            uint64_t doutd_src0 = 0U;
            uint32_t doutd_src1 = 0U;
            pvr_volcanic_pack_pds_doutd_dma(off,
                                            chunk_dw,
                                            chunk_addr,
                                            VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                            is_last,
                                            &doutd_src0,
                                            &doutd_src1);
            pds_dw[chunk_idx * 4U + 0U] = (uint32_t)(doutd_src0 & 0xffffffffULL);
            pds_dw[chunk_idx * 4U + 1U] = (uint32_t)(doutd_src0 >> 32);
            pds_dw[chunk_idx * 4U + 2U] = doutd_src1;
            pds_dw[chunk_idx * 4U + 3U] = 0U;
            code_dw[chunk_idx] = pvr_volcanic_pack_pds_inst_doutd(
               false, is_last && !patch->has_preamble,
               chunk_idx * 2U, chunk_idx * 4U + 2U);
         }
      }
      if (patch->has_preamble) {
         pds_dw[chunk_idx * 4U + 0U] =
            (uint32_t)(patch->preamble_doutu_src0 & 0xffffffffULL);
         pds_dw[chunk_idx * 4U + 1U] =
            (uint32_t)(patch->preamble_doutu_src0 >> 32);
         pds_dw[chunk_idx * 4U + 2U] = 0U;
         pds_dw[chunk_idx * 4U + 3U] = 0U;
         code_dw[chunk_idx] = pvr_volcanic_pack_pds_inst_doutu(
            false, true, chunk_idx * 2U, chunk_idx * 4U + 2U);
         chunk_idx++;
      }
      code_dw[chunk_idx] = pvr_volcanic_pack_pds_inst_halt(false);

      uint32_t *kwords =
         (uint32_t *)target_csb->bo->map + patch->csb_kernel_dword_off;
      const pvr_dev_addr_t new_data_addr =
         PVR_DEV_ADDR(pds_base_offset + pds_byte_off);
      const pvr_dev_addr_t new_code_addr =
         PVR_DEV_ADDR(pds_base_offset + pds_byte_off + data_bytes);
      pvr_csb_pack (&kwords[1], CDMCTRL_KERNEL1, k1) {
         k1.data_addr = new_data_addr;
         k1.sd_type = patch->sd_type;
         k1.usc_common_shared = patch->usc_common_shared;
      }
      pvr_csb_pack (&kwords[2], CDMCTRL_KERNEL2, k2) {
         k2.code_addr = new_code_addr;
      }

      sh_byte_off +=
         ALIGN_POT((uint64_t)patch->sh_dwords * sizeof(uint32_t), 16ULL);
      pds_byte_off += data_bytes + code_bytes;
   }

   *ctrl_stream_base_out = cloned_bos[0]->vma->dev_addr;

out_free_arrays:
   if (orig_bos != orig_inline)
      vk_free(&device->vk.alloc, orig_bos);
   if (cloned_bos != cloned_inline)
      vk_free(&device->vk.alloc, cloned_bos);
   return result;
}

static VkResult pvr_volcanic_queue_alloc_sync_opts(struct pvr_device *device,
                                                   struct pvr_queue *queue,
                                                   bool reset_pooled,
                                                   struct vk_sync **sync_out)
{
   if (queue && queue->volcanic_sync_pool_count > 0U &&
       device->pdevice->ws->syncobj_type.reset != NULL) {
      struct vk_sync *sync =
         queue->volcanic_sync_pool[--queue->volcanic_sync_pool_count];
      if (!reset_pooled || vk_sync_reset(&device->vk, sync) == VK_SUCCESS) {
         *sync_out = sync;
         return VK_SUCCESS;
      }
      vk_sync_destroy(&device->vk, sync);
   }
   return vk_sync_create(&device->vk,
                         &device->pdevice->ws->syncobj_type,
                         0U,
                         0UL,
                         sync_out);
}

static VkResult pvr_volcanic_queue_alloc_sync(struct pvr_device *device,
                                              struct pvr_queue *queue,
                                              struct vk_sync **sync_out)
{
   return pvr_volcanic_queue_alloc_sync_opts(device, queue, true, sync_out);
}

static void pvr_volcanic_queue_release_sync(struct pvr_device *device,
                                            struct pvr_queue *queue,
                                            struct vk_sync *sync)
{
   if (!sync)
      return;
   if (queue && queue->volcanic_geom_dep_sync == sync) {
      assert(!queue->volcanic_geom_dep_owned);
      queue->volcanic_geom_dep_owned = true;
      return;
   }
   if (queue && device->pdevice->ws->syncobj_type.reset != NULL &&
       queue->volcanic_sync_pool_count < PVR_VOLCANIC_QUEUE_SYNC_POOL_MAX) {
      queue->volcanic_sync_pool[queue->volcanic_sync_pool_count++] = sync;
      return;
   }
   vk_sync_destroy(&device->vk, sync);
}

static void pvr_volcanic_queue_advance_completed_seq(struct pvr_queue *queue,
                                                     uint64_t seq)
{
   uint64_t cur = __atomic_load_n(&queue->volcanic_completed_seq,
                                  __ATOMIC_ACQUIRE);
   while (seq > cur) {
      if (__atomic_compare_exchange_n(&queue->volcanic_completed_seq,
                                      &cur,
                                      seq,
                                      true,
                                      __ATOMIC_ACQ_REL,
                                      __ATOMIC_ACQUIRE)) {
         break;
      }
   }
}

static struct vk_sync *
pvr_volcanic_queue_find_covering_sync_locked(struct pvr_queue *owner,
                                             uint64_t seq,
                                             uint64_t *sync_seq_out)
{
   for (uint32_t i = 0U; i < owner->volcanic_rt_ckpt_count; i++) {
      const uint32_t slot =
         (owner->volcanic_rt_ckpt_head + i) % PVR_VOLCANIC_RT_CKPT_MAX;
      if (owner->volcanic_rt_ckpt[slot].sync &&
          owner->volcanic_rt_ckpt[slot].seq >= seq) {
         *sync_seq_out = owner->volcanic_rt_ckpt[slot].seq;
         return owner->volcanic_rt_ckpt[slot].sync;
      }
   }
   if (owner->volcanic_wait_sync && owner->volcanic_wait_sync_seq >= seq) {
      *sync_seq_out = owner->volcanic_wait_sync_seq;
      return owner->volcanic_wait_sync;
   }
   *sync_seq_out = 0ULL;
   return NULL;
}

static struct vk_sync *
pvr_volcanic_queue_set_wait_sync_ckpt(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct vk_sync *new_sync,
                                      uint64_t new_seq,
                                      bool allow_ckpt)
{
   struct vk_sync *retired[PVR_VOLCANIC_RT_CKPT_MAX];
   uint32_t retired_count = 0U;
   const uint64_t completed =
      __atomic_load_n(&queue->volcanic_completed_seq, __ATOMIC_ACQUIRE);

   simple_mtx_lock(&queue->volcanic_wait_sync_mtx);
   while (queue->volcanic_rt_ckpt_count > 0U) {
      const uint32_t head = queue->volcanic_rt_ckpt_head;
      if (queue->volcanic_rt_ckpt[head].seq > completed)
         break;
      retired[retired_count++] = queue->volcanic_rt_ckpt[head].sync;
      queue->volcanic_rt_ckpt[head].sync = NULL;
      queue->volcanic_rt_ckpt[head].seq = 0ULL;
      queue->volcanic_rt_ckpt_head =
         (head + 1U) % PVR_VOLCANIC_RT_CKPT_MAX;
      queue->volcanic_rt_ckpt_count--;
   }

   struct vk_sync *old_sync = queue->volcanic_wait_sync;
   const uint64_t old_seq = queue->volcanic_wait_sync_seq;
   if (allow_ckpt && old_sync && old_seq > completed &&
       old_seq >= queue->volcanic_rt_ckpt_last_seq +
                     PVR_VOLCANIC_RT_CKPT_STRIDE &&
       queue->volcanic_rt_ckpt_count < PVR_VOLCANIC_RT_CKPT_MAX) {
      const uint32_t tail =
         (queue->volcanic_rt_ckpt_head + queue->volcanic_rt_ckpt_count) %
         PVR_VOLCANIC_RT_CKPT_MAX;
      queue->volcanic_rt_ckpt[tail].sync = old_sync;
      queue->volcanic_rt_ckpt[tail].seq = old_seq;
      queue->volcanic_rt_ckpt_count++;
      queue->volcanic_rt_ckpt_last_seq = old_seq;
      old_sync = NULL;
   }
   queue->volcanic_wait_sync = new_sync;
   queue->volcanic_wait_sync_is_cdm_only = false;
   __atomic_store_n(&queue->volcanic_wait_sync_seq,
                    new_sync ? new_seq : 0ULL,
                    __ATOMIC_RELEASE);
   simple_mtx_unlock(&queue->volcanic_wait_sync_mtx);

   for (uint32_t i = 0U; i < retired_count; i++)
      pvr_volcanic_queue_release_sync(device, queue, retired[i]);
   return old_sync;
}

static struct vk_sync *
pvr_volcanic_queue_set_wait_sync(struct pvr_queue *queue,
                                 struct vk_sync *new_sync,
                                 uint64_t new_seq)
{
   return pvr_volcanic_queue_set_wait_sync_ckpt(queue->device,
                                                queue,
                                                new_sync,
                                                new_seq,
                                                false);
}

#define PVR_VOLCANIC_BUSY_CKPT_CACHE_SLOTS 16U
#define PVR_VOLCANIC_BUSY_CKPT_MAX_SKIPS 8U

struct pvr_volcanic_busy_ckpt_entry {
   struct pvr_queue *owner;
   uint64_t lifecycle_gen;
   uint64_t polled_seq;
   uint64_t sync_seq;
   uint64_t last_acquire_id;
   uint32_t skips_left;
};

static uint64_t pvr_volcanic_queue_lifecycle_gen = 1ULL;
static thread_local uint64_t pvr_volcanic_rt_acquire_id = 0ULL;
static thread_local struct pvr_volcanic_busy_ckpt_entry
   pvr_volcanic_busy_ckpt_cache[PVR_VOLCANIC_BUSY_CKPT_CACHE_SLOTS];

static void
pvr_volcanic_busy_ckpt_invalidate_owner(const struct pvr_queue *owner,
                                        uint64_t completed_seq)
{
   for (uint32_t i = 0U; i < PVR_VOLCANIC_BUSY_CKPT_CACHE_SLOTS; i++) {
      if (pvr_volcanic_busy_ckpt_cache[i].owner == owner &&
          (completed_seq == UINT64_MAX ||
           pvr_volcanic_busy_ckpt_cache[i].sync_seq <= completed_seq)) {
         pvr_volcanic_busy_ckpt_cache[i].owner = NULL;
      }
   }
}

static bool
pvr_volcanic_busy_ckpt_lookup(struct pvr_queue *owner,
                              uint64_t seq,
                              uint64_t completed_seq,
                              uint64_t acquire_id)
{
   const uint64_t gen =
      __atomic_load_n(&pvr_volcanic_queue_lifecycle_gen, __ATOMIC_ACQUIRE);

   for (uint32_t i = 0U; i < PVR_VOLCANIC_BUSY_CKPT_CACHE_SLOTS; i++) {
      struct pvr_volcanic_busy_ckpt_entry *e = &pvr_volcanic_busy_ckpt_cache[i];
      if (e->owner != owner)
         continue;
      if (e->lifecycle_gen != gen || e->sync_seq <= completed_seq) {
         e->owner = NULL;
         continue;
      }
      if (seq < e->polled_seq || seq > e->sync_seq)
         continue;
      if (acquire_id != 0ULL && e->last_acquire_id == acquire_id)
         return true;
      if (e->skips_left == 0U) {
         e->owner = NULL;
         continue;
      }
      e->skips_left--;
      e->last_acquire_id = acquire_id;
      return true;
   }
   return false;
}

static void
pvr_volcanic_busy_ckpt_record(struct pvr_queue *owner,
                              uint64_t polled_seq,
                              uint64_t sync_seq,
                              uint64_t acquire_id)
{
   const uint64_t gen =
      __atomic_load_n(&pvr_volcanic_queue_lifecycle_gen, __ATOMIC_ACQUIRE);
   struct pvr_volcanic_busy_ckpt_entry *slot = &pvr_volcanic_busy_ckpt_cache[0];

   for (uint32_t i = 0U; i < PVR_VOLCANIC_BUSY_CKPT_CACHE_SLOTS; i++) {
      struct pvr_volcanic_busy_ckpt_entry *e = &pvr_volcanic_busy_ckpt_cache[i];
      if (e->owner == owner && e->lifecycle_gen == gen &&
          e->sync_seq == sync_seq) {
         e->polled_seq = MIN2(e->polled_seq, polled_seq);
         e->last_acquire_id = acquire_id;
         e->skips_left = PVR_VOLCANIC_BUSY_CKPT_MAX_SKIPS;
         return;
      }
      if (e->owner == NULL || e->lifecycle_gen != gen) {
         slot = e;
         break;
      }
      if (e->last_acquire_id < slot->last_acquire_id)
         slot = e;
   }
   slot->owner = owner;
   slot->lifecycle_gen = gen;
   slot->polled_seq = polled_seq;
   slot->sync_seq = sync_seq;
   slot->last_acquire_id = acquire_id;
   slot->skips_left = PVR_VOLCANIC_BUSY_CKPT_MAX_SKIPS;
}

static int
pvr_volcanic_queue_seq_poll_ready_impl(struct pvr_device *device,
                                       uint32_t queue_idx,
                                       uint64_t seq,
                                       bool use_busy_cache,
                                       uint64_t acquire_id,
                                       bool *skipped_busy_out)
{
   if (seq == 0ULL)
      return 1;
   if (!device || !device->queues || queue_idx >= device->queue_count)
      return (device && p_atomic_read(&device->volcanic_unquiesced_loss)) ? -1 : 1;

   struct pvr_queue *owner = &device->queues[queue_idx];
   const uint64_t completed =
      __atomic_load_n(&owner->volcanic_completed_seq, __ATOMIC_ACQUIRE);
   if (completed >= seq)
      return 1;

   if (use_busy_cache &&
       pvr_volcanic_busy_ckpt_lookup(owner, seq, completed, acquire_id)) {
      if (skipped_busy_out)
         *skipped_busy_out = true;
      return 0;
   }

   simple_mtx_lock(&owner->volcanic_wait_sync_mtx);
   if (__atomic_load_n(&owner->volcanic_completed_seq, __ATOMIC_ACQUIRE) >= seq) {
      simple_mtx_unlock(&owner->volcanic_wait_sync_mtx);
      return 1;
   }
   uint64_t sync_seq = 0ULL;
   struct vk_sync *poll_sync =
      pvr_volcanic_queue_find_covering_sync_locked(owner, seq, &sync_seq);
   if (!poll_sync) {
      simple_mtx_unlock(&owner->volcanic_wait_sync_mtx);
      /* Fail closed if the covering wait sync is missing or older than seq. */
      return p_atomic_read(&device->volcanic_unquiesced_loss) ? -1 : 0;
   }

   /* Zero-timeout wait polls srv_sync->fd directly without dup()/close(). */
   VkResult res =
      vk_sync_wait(&device->vk, poll_sync, 0, VK_SYNC_WAIT_COMPLETE, 0);
   simple_mtx_unlock(&owner->volcanic_wait_sync_mtx);
   if (res == VK_SUCCESS) {
      pvr_volcanic_queue_advance_completed_seq(owner, sync_seq);
      pvr_volcanic_busy_ckpt_invalidate_owner(owner, sync_seq);
      return 1;
   }
   if (res == VK_TIMEOUT) {
      pvr_volcanic_busy_ckpt_record(owner, seq, sync_seq, acquire_id);
      return 0;
   }
   pvr_volcanic_busy_ckpt_invalidate_owner(owner, UINT64_MAX);
   return -1;
}

int pvr_volcanic_queue_seq_poll_ready(struct pvr_device *device,
                                      uint32_t queue_idx,
                                      uint64_t seq)
{
   return pvr_volcanic_queue_seq_poll_ready_impl(device,
                                                 queue_idx,
                                                 seq,
                                                 false,
                                                 0ULL,
                                                 NULL);
}

/* Exports a fence for jobs up to seq, which were submitted without one. Only the
 * caller gets to see it. The queue's state is for submitting to change, but this
 * is also for threads that don't submit, and must not wait for one that does.
 */
static VkResult pvr_volcanic_queue_export_unfenced(struct pvr_device *device,
                                                   struct pvr_queue *queue,
                                                   uint64_t seq,
                                                   int *fd_out)
{
   const struct pvr_volcanic_render_ctx *render_ctx =
      (const struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
   struct vk_sync *sync;

   if (!render_ctx || !render_ctx->ws_ctx->export_timeline_frag ||
       p_atomic_read(&device->volcanic_unquiesced_loss) ||
       __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_ACQUIRE) < seq)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   VkResult result = vk_sync_create(&device->vk,
                                    &device->pdevice->ws->syncobj_type,
                                    0U,
                                    0ULL,
                                    &sync);
   if (result != VK_SUCCESS)
      return result;

   result = render_ctx->ws_ctx->export_timeline_frag(render_ctx->ws_ctx, sync);
   if (result == VK_SUCCESS)
      result = vk_sync_export_sync_file(&device->vk, sync, fd_out);
   vk_sync_destroy(&device->vk, sync);
   return result;
}

void pvr_volcanic_queue_wait_seq_timeout(struct pvr_device *device,
                                         uint32_t queue_idx,
                                         uint64_t seq,
                                         uint64_t timeout_ms)
{
   if (seq == 0ULL || !device || !device->queues ||
       queue_idx >= device->queue_count)
      return;

   struct pvr_queue *owner = &device->queues[queue_idx];
   if (__atomic_load_n(&owner->volcanic_completed_seq, __ATOMIC_ACQUIRE) >= seq)
      return;

   const int64_t deadline = os_time_get_absolute_timeout(timeout_ms * 1000000ULL);
   int wait_fd = -1;
   uint64_t sync_seq = 0ULL;
   simple_mtx_lock(&owner->volcanic_wait_sync_mtx);
   if (__atomic_load_n(&owner->volcanic_completed_seq, __ATOMIC_ACQUIRE) >= seq) {
      simple_mtx_unlock(&owner->volcanic_wait_sync_mtx);
      return;
   }
   struct vk_sync *cover_sync =
      pvr_volcanic_queue_find_covering_sync_locked(owner, seq, &sync_seq);
   VkResult exp_res = VK_ERROR_DEVICE_LOST;
   if (cover_sync)
      exp_res = vk_sync_export_sync_file(&device->vk, cover_sync, &wait_fd);
   simple_mtx_unlock(&owner->volcanic_wait_sync_mtx);

   if (!cover_sync) {
      sync_seq = seq;
      exp_res =
         pvr_volcanic_queue_export_unfenced(device, owner, seq, &wait_fd);
   }
   if (exp_res != VK_SUCCESS)
      return;
   if (wait_fd < 0) {
      pvr_volcanic_queue_advance_completed_seq(owner, sync_seq);
      return;
   }

   if (pvr_volcanic_sync_fd_wait_until(wait_fd, deadline) &&
       pvr_sync_fd_check_status(wait_fd) == 0) {
      pvr_volcanic_queue_advance_completed_seq(owner, sync_seq);
   }
   close(wait_fd);
}

static VkResult
pvr_volcanic_render_ctx_ensure_frag_flush_barrier(
   struct pvr_device *device,
   struct pvr_volcanic_render_ctx *ctx)
{
   if (ctx->frag_flush_rt)
      return VK_SUCCESS;

   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_winsys_heap *dce_heap = device->heaps.vdm_dce_heap;
   struct pvr_winsys_heap *general_heap = device->heaps.general_heap;
   struct pvr_winsys_heap *usc_heap = device->heaps.usc_heap;
   struct pvr_winsys_heap *pds_heap = device->heaps.pds_heap;
   if (!dce_heap || !general_heap || !usc_heap || !pds_heap ||
       !ctx->csw_noop_usc_bo) {
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   VkResult result = pvr_volcanic_render_target_dataset_create(
      device, 16U, 16U, 1U, 1U, &ctx->frag_flush_rt);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_bo_alloc(device, dce_heap, 4096U, 128U,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                            PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &ctx->frag_flush_stream_bo);
   if (result != VK_SUCCESS)
      goto err_rt;

   const uint64_t stream_addr = ctx->frag_flush_stream_bo->vma->dev_addr.addr;
   if (stream_addr < dce_heap->base_addr.addr ||
       stream_addr - dce_heap->base_addr.addr >= dce_heap->size) {
      result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto err_stream;
   }
   const uint64_t stream_off = stream_addr - dce_heap->base_addr.addr;
   uint8_t *stream_map = ctx->frag_flush_stream_bo->bo->map;
   memset(stream_map, 0, 4096U);
   uint32_t term_ppp[3] = { 0 };
   pvr_volcanic_pack_ppp_terminate_tiles(0U, 0U, 0U, term_ppp);
   memcpy(stream_map + 0x100U, term_ppp, sizeof(term_ppp));
   uint64_t *vdm_qw = (uint64_t *)stream_map;
   vdm_qw[0] = pvr_volcanic_pack_dce_ppp_state_update(
      PVR_DEV_ADDR(stream_addr + 0x100U), 3U);

   result = pvr_bo_alloc(device, general_heap, 4096U, 128U,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                            PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &ctx->frag_flush_meta_bo);
   if (result != VK_SUCCESS)
      goto err_stream;

   uint8_t *meta_map = ctx->frag_flush_meta_bo->bo->map;
   memset(meta_map, 0, 4096U);
   const pvr_dev_addr_t handle_addr = ctx->frag_flush_meta_bo->vma->dev_addr;
   const pvr_dev_addr_t rdesc_addr = PVR_DEV_ADDR_OFFSET(handle_addr, 0x40U);
   const pvr_dev_addr_t state_va = PVR_DEV_ADDR_OFFSET(rdesc_addr, 0x20U);
   uint64_t dce_meta[16] = { 0 };
   dce_meta[0] =
      pvr_volcanic_pack_dce_handle_entry(PVR_DEV_ADDR(stream_off), 1U);
   pvr_volcanic_pack_dce_resident_desc(handle_addr, state_va, &dce_meta[8]);
   dce_meta[13] = 1ULL;
   memcpy(meta_map, dce_meta, sizeof(dce_meta));
   ctx->frag_flush_rdesc_va = rdesc_addr.addr;

   result = pvr_bo_alloc(device, pds_heap, 4096U, 16U,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                            PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &ctx->frag_flush_eot_pds_bo);
   if (result != VK_SUCCESS)
      goto err_meta;

   const uint64_t pds_addr = ctx->frag_flush_eot_pds_bo->vma->dev_addr.addr;
   if (pds_addr < pds_heap->base_addr.addr ||
       pds_addr - pds_heap->base_addr.addr > UINT32_MAX - 256U ||
       ctx->csw_noop_usc_bo->dev_addr.addr < usc_heap->base_addr.addr) {
      result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto err_eot;
   }
   const pvr_dev_addr_t noop_usc_off = PVR_DEV_ADDR(
      ctx->csw_noop_usc_bo->dev_addr.addr - usc_heap->base_addr.addr);
   struct pvr_volcanic_compute_pds_prog eot_pds = { 0 };
   pvr_volcanic_emit_eot_pds(dev_info, noop_usc_off, 0U, &eot_pds);
   uint8_t *pds_map = ctx->frag_flush_eot_pds_bo->bo->map;
   memset(pds_map, 0, 4096U);
   memcpy(pds_map, eot_pds.data, PVR_DW_TO_BYTES(eot_pds.data_size_dw));
   ctx->frag_flush_eot_pds_data_off =
      (uint32_t)(pds_addr - pds_heap->base_addr.addr);

   pvr_cpu_to_device_barrier();
   return VK_SUCCESS;

err_eot:
   pvr_bo_free(device, ctx->frag_flush_eot_pds_bo);
   ctx->frag_flush_eot_pds_bo = NULL;
err_meta:
   pvr_bo_free(device, ctx->frag_flush_meta_bo);
   ctx->frag_flush_meta_bo = NULL;
err_stream:
   pvr_bo_free(device, ctx->frag_flush_stream_bo);
   ctx->frag_flush_stream_bo = NULL;
err_rt:
   pvr_volcanic_render_target_dataset_destroy(ctx->frag_flush_rt);
   ctx->frag_flush_rt = NULL;
   return result;
}

static void
pvr_volcanic_queue_clear_geom_dep(struct pvr_device *device,
                                  struct pvr_queue *queue)
{
   struct vk_sync *const sync =
      queue->volcanic_geom_dep_owned ? queue->volcanic_geom_dep_sync : NULL;
   queue->volcanic_geom_dep_sync = NULL;
   queue->volcanic_geom_dep_valid = false;
   queue->volcanic_geom_dep_owned = false;
   pvr_volcanic_queue_release_sync(device, queue, sync);
}

/* Call this before releasing the sync that the geometry job waited for. */
static void
pvr_volcanic_queue_update_geom_dep(struct pvr_device *device,
                                   struct pvr_queue *queue,
                                   const struct pvr_volcanic_sub_cmd *sub_cmd,
                                   bool waited,
                                   struct vk_sync *wait_sync,
                                   bool kick_ok)
{
   if (!kick_ok || sub_cmd->has_mem_write || sub_cmd->has_storage_image_write ||
       sub_cmd->has_xfb_writes || sub_cmd->writes_external_bo ||
       sub_cmd->writes_imported_bo) {
      /* Only the job's own completion covers what it did. */
      pvr_volcanic_queue_clear_geom_dep(device, queue);
   } else if (waited) {
      if (queue->volcanic_geom_dep_sync != wait_sync) {
         pvr_volcanic_queue_clear_geom_dep(device, queue);
         queue->volcanic_geom_dep_sync = wait_sync;
      }
      queue->volcanic_geom_dep_valid = true;
   }
}

static void
pvr_volcanic_render_ctx_clear_pre_gfx_compute_sync(struct pvr_device *device,
                                                   struct pvr_queue *queue)
{
   if (!queue || !queue->gfx_ctx)
      return;
   struct pvr_volcanic_render_ctx *render_ctx =
      (struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
   if (render_ctx->pre_gfx_compute_sync) {
      pvr_volcanic_queue_release_sync(device, queue,
                                      render_ctx->pre_gfx_compute_sync);
      render_ctx->pre_gfx_compute_sync = NULL;
   }
   render_ctx->pre_gfx_compute_valid = false;
   render_ctx->pre_gfx_compute_min_seq =
      __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_ACQUIRE);
}

static void
pvr_volcanic_maybe_capture_pre_gfx_compute_sync(struct pvr_queue *queue,
                                                bool had_prev_wait,
                                                uint64_t prev_submit_seq,
                                                uint64_t prev_wait_seq,
                                                struct vk_sync **old_wait_io)
{
   if (!queue || !queue->gfx_ctx || queue->volcanic_compute_sync)
      return;
   struct pvr_volcanic_render_ctx *render_ctx =
      (struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
   if (render_ctx->pre_gfx_compute_valid ||
       prev_wait_seq < render_ctx->pre_gfx_compute_min_seq)
      return;
   if (had_prev_wait ? (*old_wait_io == NULL) : (prev_submit_seq > 0ULL))
      return;
   render_ctx->pre_gfx_compute_sync = *old_wait_io;
   render_ctx->pre_gfx_compute_valid = true;
   *old_wait_io = NULL;
}

static inline void
pvr_volcanic_render_ctx_mark_frag_writes_unknown(struct pvr_queue *queue)
{
   if (!queue || !queue->gfx_ctx)
      return;
   struct pvr_volcanic_render_ctx *render_ctx =
      (struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
   render_ctx->pending_frag_writes.unknown = true;
}

static bool
pvr_volcanic_vs_reads_hit_frag_writes(
   const struct pvr_volcanic_sub_cmd *sub_cmd,
   const struct pvr_volcanic_frag_write_set *pending)
{
   if (!pending || pending->unknown || sub_cmd->vs_read_unknown ||
       sub_cmd->vs_read_count == 0U)
      return true;
   return pvr_volcanic_frag_ranges_overlap(sub_cmd->vs_read_count,
                                           sub_cmd->vs_read_addrs,
                                           sub_cmd->vs_read_ends,
                                           pending->count,
                                           pending->addrs,
                                           pending->ends);
}

static bool
pvr_volcanic_effective_geom_wait_frag(
   const struct pvr_queue *queue,
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (!sub_cmd->geom_wait_frag)
      return false;
   if (!sub_cmd->geom_wait_frag_defer_to_queue)
      return true;
   const struct pvr_volcanic_render_ctx *render_ctx =
      queue ? (const struct pvr_volcanic_render_ctx *)queue->gfx_ctx : NULL;
   return render_ctx ? pvr_volcanic_vs_reads_hit_frag_writes(
                          sub_cmd, &render_ctx->pending_frag_writes)
                     : true;
}

static void
pvr_volcanic_record_queue_frag_writes(
   struct pvr_volcanic_render_ctx *render_ctx,
   const struct pvr_volcanic_sub_cmd *sub_cmd,
   bool waited_prior_frag,
   bool kick_ok,
   bool slot_done)
{
   if (waited_prior_frag)
      pvr_volcanic_frag_write_set_clear(&render_ctx->pending_frag_writes);

   if (!kick_ok || !sub_cmd->frag_writes_recorded ||
       sub_cmd->frag_writes_unknown || sub_cmd->has_mem_write ||
       sub_cmd->has_storage_image_write || sub_cmd->writes_external_bo ||
       sub_cmd->writes_imported_bo || sub_cmd->has_xfb_writes ||
       sub_cmd->vis_test_base.addr != 0ULL) {
      render_ctx->pending_frag_writes.unknown = true;
      return;
   }
   if (slot_done)
      return;
   for (uint8_t i = 0U; i < sub_cmd->frag_writes_count; i++) {
      pvr_volcanic_frag_write_set_add_bounds(
         &render_ctx->pending_frag_writes,
         sub_cmd->frag_writes_addrs[i],
         sub_cmd->frag_writes_ends[i]);
   }
}

static VkResult
pvr_volcanic_queue_ensure_wait_sync(struct pvr_device *device,
                                    struct pvr_queue *queue)
{
   if (!queue || !queue->gfx_ctx ||
       p_atomic_read(&device->volcanic_unquiesced_loss)) {
      return VK_SUCCESS;
   }

   const uint64_t submit_seq =
      __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_ACQUIRE);
   const uint64_t wait_seq =
      __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE);
   if (wait_seq >= submit_seq)
      return VK_SUCCESS;

   struct pvr_volcanic_render_ctx *render_ctx =
      (struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
   const bool reset_pooled_sync = !device->ws->features.volcanic_direct_kmd_info;
   struct vk_sync *sync = NULL;
   VkResult result = pvr_volcanic_queue_alloc_sync_opts(
      device, queue, reset_pooled_sync, &sync);
   if (result != VK_SUCCESS) {
      pvr_volcanic_mark_unquiesced_loss(device);
      return vk_device_set_lost(&device->vk,
                                "failed to allocate frag flush sync (%d)",
                                result);
   }

   if (render_ctx->ws_ctx->export_timeline_frag) {
      result = render_ctx->ws_ctx->export_timeline_frag(render_ctx->ws_ctx, sync);
      if (result == VK_SUCCESS) {
         const bool had_prev_wait = queue->volcanic_wait_sync != NULL;
         struct vk_sync *old_wait =
            pvr_volcanic_queue_set_wait_sync_ckpt(device,
                                                  queue,
                                                  sync,
                                                  submit_seq,
                                                  false);
         pvr_volcanic_maybe_capture_pre_gfx_compute_sync(queue,
                                                         had_prev_wait,
                                                         wait_seq,
                                                         wait_seq,
                                                         &old_wait);
         if (old_wait)
            pvr_volcanic_queue_release_sync(device, queue, old_wait);
         return VK_SUCCESS;
      }
      if (result != VK_ERROR_FEATURE_NOT_PRESENT) {
         pvr_volcanic_queue_release_sync(device, queue, sync);
         pvr_volcanic_mark_unquiesced_loss(device);
         return vk_device_set_lost(&device->vk,
                                   "export_timeline_frag failed (%d)",
                                   result);
      }
   }

   /* Fallback: emit one tiny 16x16 zero-write render flush barrier on the
    * same render context so the firmware issues a real ordered timeline_frag
    * fence behind all prior unfenced fragment jobs.
    */
   result = pvr_volcanic_render_ctx_ensure_frag_flush_barrier(device, render_ctx);
   if (result != VK_SUCCESS) {
      pvr_volcanic_queue_release_sync(device, queue, sync);
      pvr_volcanic_mark_unquiesced_loss(device);
      return vk_device_set_lost(&device->vk,
                                "frag flush barrier init failed (%d)",
                                result);
   }

   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint64_t vdm_ctrl_stream_base =
      (render_ctx->frag_flush_rdesc_va & ~UINT64_C(7)) | (UINT64_C(2) << 48);
   struct pvr_volcanic_kmd_geom_stream_info geom_info = {
      .vdm_ctrl_stream_base = vdm_ctrl_stream_base,
      .border_color_table_addr = pvr_volcanic_border_color_table_addr(device),
      .ppp_ctrl = (1U << 9) | (1U << 1),
      .te_psg = (1U << 17) |
                (uint32_t)(render_ctx->frag_flush_rt->rgn_headers_stride / 4096U),
   };
   struct pvr_volcanic_kmd_frag_stream_info frag_info = {
      .isp_scissor_base = PVR_DEV_ADDR_INVALID,
      .isp_dbias_base = PVR_DEV_ADDR_INVALID,
      .border_color_table_addr = pvr_volcanic_border_color_table_addr(device),
      .isp_aa = pvr_volcanic_pack_cr_isp_aa(VOLCANIC_CR_ISP_AA_MODE_1X),
      .event_pixel_pds_info = (1U << 9) | 1U,
      .event_pixel_pds_data = render_ctx->frag_flush_eot_pds_data_off,
   };
   struct pvr_winsys_render_submit_info flush_info;
   const bool use_direct_kmd =
      device->ws->features.volcanic_direct_kmd_info &&
      !PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM);
   if (!use_direct_kmd)
      memset(&flush_info, 0, sizeof(flush_info));

   flush_info.rt_dataset = render_ctx->frag_flush_rt->ws_rt_dataset;
   flush_info.rt_data_idx = 0U;
   flush_info.frame_num = device->global_queue_present_count;
   flush_info.job_num =
      p_atomic_fetch_add(&device->global_cmd_buffer_submit_count, 1);
   flush_info.has_fragment_job = true;
   flush_info.geometry.wait = NULL;
   flush_info.geometry.flags = (struct pvr_winsys_geometry_state_flags){
      .is_first_geometry = true,
      .is_last_geometry = true,
   };
   flush_info.fragment.wait = NULL;
   flush_info.fragment.flags = (struct pvr_winsys_fragment_state_flags){ 0 };
   if (use_direct_kmd) {
      flush_info.geometry.fw_stream_len = 0U;
      flush_info.geometry.volcanic_info = &geom_info;
      flush_info.fragment.fw_stream_len = 0U;
      flush_info.fragment.volcanic_info = &frag_info;
      flush_info.fragment_pr.fw_stream_len = 0U;
      flush_info.fragment_pr.flags = flush_info.fragment.flags;
      flush_info.fragment_pr.wait = NULL;
      flush_info.fragment_pr.volcanic_info = &frag_info;
   } else {
      flush_info.geometry.volcanic_info = NULL;
      flush_info.geometry.fw_stream_len = pvr_volcanic_pack_kmd_geom_stream(
         dev_info, &geom_info,
         flush_info.geometry.fw_stream,
         sizeof(flush_info.geometry.fw_stream));
      flush_info.fragment.volcanic_info = NULL;
      flush_info.fragment.fw_stream_len = pvr_volcanic_pack_kmd_frag_stream(
         dev_info, &frag_info,
         flush_info.fragment.fw_stream,
         sizeof(flush_info.fragment.fw_stream));
      flush_info.fragment_pr = flush_info.fragment;
      flush_info.fragment_pr.wait = NULL;
   }

   result = device->ws->ops->render_submit(
      render_ctx->ws_ctx, &flush_info, dev_info, NULL, sync);
   if (result != VK_SUCCESS) {
      pvr_volcanic_queue_release_sync(device, queue, sync);
      pvr_volcanic_mark_unquiesced_loss(device);
      return vk_device_set_lost(&device->vk,
                                "frag flush barrier submit failed (%d)",
                                result);
   }

   const uint64_t next_seq =
      __atomic_add_fetch(&queue->volcanic_submit_seq, 1ULL, __ATOMIC_RELAXED);
   const bool had_prev_wait = queue->volcanic_wait_sync != NULL;
   struct vk_sync *old_wait =
      pvr_volcanic_queue_set_wait_sync_ckpt(device, queue, sync, next_seq, false);
   pvr_volcanic_maybe_capture_pre_gfx_compute_sync(queue,
                                                   had_prev_wait,
                                                   wait_seq,
                                                   wait_seq,
                                                   &old_wait);
   if (old_wait)
      pvr_volcanic_queue_release_sync(device, queue, old_wait);
   return VK_SUCCESS;
}

static void pvr_volcanic_clear_geom_wait_sync(struct pvr_device *device,
                                              struct pvr_queue *queue)
{
   queue->volcanic_wait_sync_is_frag_only = false;
   queue->volcanic_geom_overlap_allowed = false;
   if (queue->volcanic_geom_wait_sync) {
      pvr_volcanic_queue_release_sync(device, queue, queue->volcanic_geom_wait_sync);
      queue->volcanic_geom_wait_sync = NULL;
   }
   pvr_kick_prof_set_geom_wait_comp(queue->kick_prof, false);
}

/* Makes the next jobs of these lanes wait for everything before them. */
static void
pvr_volcanic_queue_join_lanes_reason(struct pvr_device *device,
                                     struct pvr_queue *queue,
                                     uint8_t lanes,
                                     uint32_t reasons,
                                     uint64_t src_stage,
                                     uint64_t dst_stage,
                                     uint64_t src_access,
                                     uint64_t dst_access)
{
   if (unlikely(device->volcanic.draw_attr) && reasons != PVR_DA_BLK_NONE) {
      if (lanes & PVR_VOLCANIC_LANE_COMPUTE) {
         queue->da_compute_join_reasons |= reasons;
         queue->da_compute_src_stage |= src_stage;
         queue->da_compute_dst_stage |= dst_stage;
         queue->da_compute_src_access |= src_access;
         queue->da_compute_dst_access |= dst_access;
      }
      if (lanes & PVR_VOLCANIC_LANE_GFX)
         queue->da_gfx_join_reasons |= reasons;
   }
   if (lanes & PVR_VOLCANIC_LANE_COMPUTE) {
      if (queue->volcanic_compute_sync) {
         pvr_volcanic_queue_release_sync(device, queue, queue->volcanic_compute_sync);
         queue->volcanic_compute_sync = NULL;
      }
      pvr_volcanic_render_ctx_clear_pre_gfx_compute_sync(device, queue);
   }
   if ((lanes & PVR_VOLCANIC_LANE_GFX) && queue->volcanic_gfx_sync) {
      pvr_volcanic_queue_release_sync(device, queue, queue->volcanic_gfx_sync);
      queue->volcanic_gfx_sync = NULL;
      /* What geometry waits for doesn't cover the dispatches. */
      pvr_volcanic_clear_geom_wait_sync(device, queue);
      pvr_volcanic_render_ctx_mark_frag_writes_unknown(queue);
   }
}

static void pvr_volcanic_queue_join_lanes(struct pvr_device *device,
                                          struct pvr_queue *queue,
                                          uint8_t lanes)
{
   pvr_volcanic_queue_join_lanes_reason(device, queue, lanes,
                                        PVR_DA_BLK_UNKNOWN,
                                        0ULL, 0ULL, 0ULL, 0ULL);
}

/* If overlapped app compute has already completed on silicon, close the
 * compute lane so subsequent graphics kicks avoid per-kick SYNC_IOC_MERGE
 * ioctls and can re-enable frag-signal elision and seq-based retirement.
 * Gated on volcanic_direct_kmd_info so instant-signaling drm-shim overlap
 * tests keep exercising open-lane merge paths deterministically.
 */
static bool
pvr_volcanic_queue_reap_completed_compute_sync(struct pvr_device *device,
                                               struct pvr_queue *queue)
{
   if (!device->ws->features.volcanic_direct_kmd_info ||
       p_atomic_read(&device->volcanic_unquiesced_loss))
      return false;

   if (queue->volcanic_compute_sync) {
      if (vk_sync_wait(&device->vk, queue->volcanic_compute_sync, 0,
                       VK_SYNC_WAIT_COMPLETE, 0) != VK_SUCCESS)
         return false;
      pvr_volcanic_queue_release_sync(device, queue,
                                      queue->volcanic_compute_sync);
      queue->volcanic_compute_sync = NULL;
      if (queue->volcanic_gfx_sync) {
         struct vk_sync *gfx_sync = queue->volcanic_gfx_sync;
         queue->volcanic_gfx_sync = NULL;
         const uint64_t wait_seq =
            __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE);
         struct vk_sync *old_wait =
            pvr_volcanic_queue_set_wait_sync(queue, gfx_sync, wait_seq);
         if (old_wait)
            pvr_volcanic_queue_release_sync(device, queue, old_wait);
      }
      return true;
   }

   /* If LANE_COMPUTE was joined while volcanic_gfx_sync stayed open, only
    * close volcanic_gfx_sync once the entire cumulative wait sync is done.
    */
   if (queue->volcanic_gfx_sync && queue->volcanic_wait_sync &&
       vk_sync_wait(&device->vk, queue->volcanic_wait_sync, 0,
                    VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS) {
      pvr_volcanic_queue_release_sync(device, queue, queue->volcanic_gfx_sync);
      queue->volcanic_gfx_sync = NULL;
      pvr_volcanic_queue_advance_completed_seq(
         queue,
         __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE));
      return true;
   }

   return false;
}

/* Merges the completion of a job with b, which may be NULL. */
static VkResult pvr_volcanic_queue_merge_syncs(struct pvr_device *device,
                                               struct pvr_queue *queue,
                                               struct vk_sync *a,
                                               struct vk_sync *b,
                                               struct vk_sync **merged_out)
{
   VkResult result = pvr_volcanic_queue_alloc_sync(device, queue, merged_out);
   if (result != VK_SUCCESS)
      return result;

   struct vk_sync_wait waits[2] = {
      { .sync = a, .stage_mask = ~(VkPipelineStageFlags2)0 },
      { .sync = b, .stage_mask = ~(VkPipelineStageFlags2)0 },
   };
   struct vk_sync_signal signal = {
      .sync = *merged_out,
      .stage_mask = ~(VkPipelineStageFlags2)0,
   };
   result = device->ws->ops->null_job_submit(device->ws, waits, b ? 2U : 1U,
                                             &signal);
   if (result != VK_SUCCESS) {
      pvr_volcanic_queue_release_sync(device, queue, *merged_out);
      *merged_out = NULL;
   }
   return result;
}

static void pvr_volcanic_prof_track_kick(struct pvr_device *device,
                                         struct pvr_kick_prof *prof,
                                         const struct pvr_kick_info *info,
                                         struct vk_sync *sync)
{
   int fd = -1;
   const VkResult result = vk_sync_export_sync_file(&device->vk, sync, &fd);
   /* Waits that have already completed cannot delay a later kick. */
   if (info->kind == PVR_KICK_WAIT && result == VK_SUCCESS && fd < 0)
      return;
   pvr_kick_prof_track(prof, info, result == VK_SUCCESS ? fd : -1);
}

/* What the final state of a render loads into the tiles, and stores from them.
 * Clipped renders only visit the tiles inside the rectangles in that state.
 */
static void
pvr_volcanic_prof_tile_traffic(const struct pvr_device *device,
                               const struct pvr_volcanic_sub_cmd *sub_cmd,
                               struct pvr_kick_info *info)
{
   const uint64_t copies = (uint64_t)MAX2((uint32_t)sub_cmd->samples, 1U) *
                           MAX2(sub_cmd->layers, 1U);
   const VkRect2D area = sub_cmd->render_area;
   const int64_t area_w =
      MIN2((int64_t)area.offset.x + area.extent.width, sub_cmd->fb_width) -
      MAX2(area.offset.x, 0);
   const int64_t area_h =
      MIN2((int64_t)area.offset.y + area.extent.height, sub_cmd->fb_height) -
      MAX2(area.offset.y, 0);
   const uint64_t area_px = MAX2(area_w, 0) * MAX2(area_h, 0);

   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
      const VkFormat format = sub_cmd->color_formats[i];
      if (format == VK_FORMAT_UNDEFINED)
         continue;
      const uint32_t bit = BITFIELD_BIT(i);
      uint64_t px = area_px;
      if (sub_cmd->color_store_mask & bit) {
         const struct VOLCANIC_PBESTATE_STATE_WORD1 state =
            pvr_csb_unpack(&sub_cmd->pbe_state_words[i][1], PBESTATE_STATE_WORD1);
         const struct VOLCANIC_PBESTATE_REG_WORD1 clip =
            pvr_csb_unpack(&sub_cmd->pbe_reg_words[i][1], PBESTATE_REG_WORD1);
         px = state.emptytile ? 0U
                              : (uint64_t)(clip.maxclip_x - clip.minclip_x + 1U) *
                                   (clip.maxclip_y - clip.minclip_y + 1U);
      }
      const uint64_t bytes = px * copies * vk_format_get_blocksize(format);
      if (sub_cmd->color_load_mask & ~sub_cmd->color_clear_mask & bit) {
         info->load_mask |= bit;
         info->load_bytes += bytes;
      }
      if ((sub_cmd->color_store_mask & bit) && bytes != 0U) {
         info->store_mask |= bit;
         info->store_bytes += bytes;
      }
   }

   if (sub_cmd->zls_configured && sub_cmd->isp_zlsctl != 0ULL) {
      const uint32_t ctl_word = (uint32_t)sub_cmd->isp_zlsctl;
      const struct VOLCANIC_CR_ISP_ZLSCTL ctl =
         pvr_csb_unpack(&ctl_word, CR_ISP_ZLSCTL);
      const struct VOLCANIC_CR_ZLS_WORD1 rect =
         pvr_csb_unpack(&sub_cmd->zls_words[1], CR_ZLS_WORD1);
      const uint64_t texels =
         (uint64_t)(rect.max_x_m1 - rect.min_x + 1U) *
         (rect.max_y_m1 - rect.min_y + 1U) * copies;
      const bool split_ds = !sub_cmd->zls_packed_ds &&
                            sub_cmd->ds_format == VK_FORMAT_D32_SFLOAT_S8_UINT;
      const unsigned z_bytes =
         split_ds ? 4U : vk_format_get_blocksize(sub_cmd->ds_format);
      info->load_mask |= (ctl.zloaden ? PVR_KICK_ATT_DEPTH : 0U) |
                         (ctl.sloaden ? PVR_KICK_ATT_STENCIL : 0U);
      info->store_mask |= (ctl.zstoreen ? PVR_KICK_ATT_DEPTH : 0U) |
                          (ctl.sstoreen ? PVR_KICK_ATT_STENCIL : 0U);
      /* Depth and stencil share their texels, unless in separate planes. */
      if (ctl.zloaden || (ctl.sloaden && !split_ds))
         info->load_bytes += texels * z_bytes;
      if (ctl.zstoreen || (ctl.sstoreen && !split_ds))
         info->store_bytes += texels * z_bytes;
      if (split_ds) {
         info->load_bytes += ctl.sloaden ? texels : 0U;
         info->store_bytes += ctl.sstoreen ? texels : 0U;
      }
   }

   struct pvr_volcanic_mrt_layout mrt;
   pvr_volcanic_alloc_mrt_layout(&device->pdevice->dev_info,
                                 sub_cmd->color_formats,
                                 PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS, &mrt);
   info->tile_buffers = mrt.num_tile_buffers;
}

/* Whether a job only has application dispatches, whose dependencies are all
 * known from barriers. Fail closed for anything the driver orders itself, for
 * memory that others can see, and for slots of the shared memory pool.
 */
static bool
pvr_volcanic_sub_cmd_is_app_compute(const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   return sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
          sub_cmd->has_compute_dispatch && !sub_cmd->has_transfer_dispatch &&
          !sub_cmd->has_indirect_dispatch &&
          !sub_cmd->is_gs_pre_compute && !sub_cmd->uses_global_shmem &&
          !sub_cmd->writes_external_bo && !sub_cmd->writes_imported_bo &&
          !sub_cmd->wait_idle_before && !sub_cmd->wait_idle_after &&
          !sub_cmd->query_ops.size;
}

/* Whether a compute job (application dispatches or Vulkan API transfer
 * dispatches) may run concurrently with graphics while lane dependencies are
 * tracked through barriers. Driver-internal transfer dispatches (such as
 * indirect index packing, query copies, and FBCDC shadow syncs) stay
 * fail-closed.
 */
static bool
pvr_volcanic_sub_cmd_can_overlap_gfx(const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   return sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
          (sub_cmd->has_compute_dispatch || sub_cmd->has_transfer_dispatch) &&
          !sub_cmd->has_internal_transfer_dispatch &&
          !sub_cmd->has_indirect_dispatch &&
          !sub_cmd->is_gs_pre_compute && !sub_cmd->uses_global_shmem &&
          !sub_cmd->writes_external_bo && !sub_cmd->writes_imported_bo &&
          !sub_cmd->wait_idle_before && !sub_cmd->wait_idle_after &&
          !sub_cmd->query_ops.size;
}

static VkResult pvr_volcanic_submit_compute_on_ctx(
   struct pvr_device *device,
   struct pvr_queue *queue_opt,
   struct pvr_volcanic_compute_ctx *compute_ctx,
   uint32_t queue_index_in_family,
   struct vk_sync *wait_sync,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   struct vk_sync **signal_sync_out)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_winsys_compute_submit_info submit_info = { 0 };
   struct pvr_volcanic_shmem_slot *shmem_slot = NULL;
   struct vk_sync *signal_sync = NULL;
   VkResult result;

   *signal_sync_out = NULL;
   if (pvr_csb_is_empty(&sub_cmd->control_stream))
      return VK_SUCCESS;

   result = pvr_volcanic_queue_alloc_sync(device, queue_opt, &signal_sync);
   if (result != VK_SUCCESS)
      return result;

   pvr_dev_addr_t ctrl_stream_base =
      pvr_csb_get_start_address(&sub_cmd->control_stream);

   if (sub_cmd->uses_global_shmem) {
      result = pvr_volcanic_shmem_slot_acquire(device,
                                               sub_cmd->global_shmem_size,
                                               &shmem_slot);
      if (result != VK_SUCCESS) {
         vk_sync_destroy(&device->vk, signal_sync);
         return result;
      }

      const uint64_t shmem_va = shmem_slot->bo->vma->dev_addr.addr;
      if (sub_cmd->simultaneous_use) {
         result = pvr_volcanic_clone_shmem_sub_cmd(device,
                                                   sub_cmd,
                                                   shmem_slot,
                                                   shmem_va,
                                                   &ctrl_stream_base);
         if (result != VK_SUCCESS) {
            pvr_volcanic_shmem_slot_release_idle(device, shmem_slot);
            vk_sync_destroy(&device->vk, signal_sync);
            return result;
         }
      } else {
         util_dynarray_foreach (&sub_cmd->shmem_patches,
                                struct pvr_volcanic_shmem_patch,
                                patch) {
            if (patch->sh_start + 2U <= patch->sh_dwords) {
               patch->sh_img[patch->sh_start + 0U] =
                  (uint32_t)(shmem_va & 0xffffffffULL);
               patch->sh_img[patch->sh_start + 1U] =
                  (uint32_t)(shmem_va >> 32);
            }
         }
      }
   }

   /* Publish all host writes, not only shared-memory patches. Tessellation
    * replay also patches descriptor bases and private per-chunk headers.
    */
   pvr_cpu_to_device_barrier();

   struct pvr_volcanic_kmd_compute_stream_info kmd_info = {
      .border_color_table_addr = pvr_volcanic_border_color_table_addr(device),
      .cdm_ctrl_stream_base = ctrl_stream_base,
      .cdm_context_state_base =
         compute_ctx->context_state_bo->vma->dev_addr,
      /* Volcanic CDM: encode shared-register count in 64-dw blocks at
       * CMDCDM +0x28 (cdm_resume_pds1[..:13]) for context-switch save/restore.
       */
      .cdm_resume_pds1 =
         (sub_cmd->num_shared_regs > 0U)
            ? (DIV_ROUND_UP(sub_cmd->num_shared_regs, 64U) << 13)
            : 0U,
      .compute_cluster_mask =
         PVR_HAS_FEATURE(dev_info, cluster_grouping)
            ? ((1U << PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 1U)) - 1U)
            : 0U,
      .force_linear_morton = device->volcanic.force_linear_morton,
   };

   submit_info.frame_num = device->global_queue_present_count;
   submit_info.job_num = p_atomic_fetch_add(&device->global_cmd_buffer_submit_count, 1);
   submit_info.wait = wait_sync;
   submit_info.fw_stream_len = pvr_volcanic_pack_kmd_compute_stream(
      dev_info,
      &kmd_info,
      submit_info.fw_stream,
      sizeof(submit_info.fw_stream));
   submit_info.volcanic_shared_dwords = sub_cmd->num_shared_regs;
   /* An API barrier after the last dispatch only affects later jobs, which
    * wait for this one if they have to (including CSF5 copy_to_copy_barrier
    * splits emitted by begin_image_copy()). Barriers in shaders only order the
    * invocations of a workgroup, so they don't concern other jobs at all.
    * Keep prevent_all_overlap for internal transfers, mid-stream API barriers,
    * non-overlap-eligible sub-commands, and synthetic copy_to_copy_barrier
    * without an API barrier position.
    */
   const bool has_tail_api_barrier =
      sub_cmd->has_api_barrier &&
      sub_cmd->barrier_dispatch_count == sub_cmd->dispatch_count;
   submit_info.flags.prevent_all_overlap =
      sub_cmd->has_internal_transfer_dispatch ||
      (sub_cmd->copy_to_copy_barrier && sub_cmd->has_transfer_dispatch &&
       !has_tail_api_barrier) ||
      (sub_cmd->has_api_barrier &&
       !(pvr_volcanic_sub_cmd_can_overlap_gfx(sub_cmd) &&
         sub_cmd->barrier_dispatch_count == sub_cmd->dispatch_count));

   if (unlikely(PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))) {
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
      fprintf(stderr,
              "[pvr-volcanic]   heaps: general=0x%" PRIx64 " pds=0x%" PRIx64
              " usc=0x%" PRIx64 "\n",
              device->heaps.general_heap->base_addr.addr,
              device->heaps.pds_heap->base_addr.addr,
              device->heaps.usc_heap->base_addr.addr);
      pvr_volcanic_dump_compute_stream(&sub_cmd->control_stream);
   }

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

   struct pvr_kick_prof *prof = queue_opt ? queue_opt->kick_prof : NULL;
   const uint64_t kick_ns = prof ? (uint64_t)os_time_get_nano() : 0ULL;
   result = device->ws->ops->compute_submit(compute_ctx->ws_ctx,
                                            &submit_info,
                                            dev_info,
                                            signal_sync);
   if (result != VK_SUCCESS) {
      if (shmem_slot) {
         if (result == VK_ERROR_DEVICE_LOST) {
            simple_mtx_lock(&device->compute_shmem_pool_mtx);
            list_addtail(&shmem_slot->link, &device->compute_shmem_pinned_slots);
            simple_mtx_unlock(&device->compute_shmem_pool_mtx);
         } else {
            pvr_volcanic_shmem_slot_release_idle(device, shmem_slot);
         }
      }
      pvr_volcanic_queue_release_sync(device, queue_opt, signal_sync);
      return result;
   }

   if (unlikely(prof)) {
      const bool can_ovl = pvr_volcanic_sub_cmd_can_overlap_gfx(sub_cmd);
      struct pvr_kick_info info = {
         .submit_ns = kick_ns,
         .job_num = submit_info.job_num,
         .dispatches = sub_cmd->dispatch_count,
         .width = sub_cmd->prof_xfer_w,
         .height = sub_cmd->prof_xfer_h,
         .store_bytes = sub_cmd->prof_xfer_bytes,
         .kind = sub_cmd->is_gs_pre_compute ? PVR_KICK_COMP_PRE
                                            : PVR_KICK_COMP_MAIN,
         .comp_pao = submit_info.flags.prevent_all_overlap,
         .comp_ovl = can_ovl && wait_sync != queue_opt->volcanic_wait_sync,
         /* An overlapping pre-pass or compute/transfer job does not wait for
          * the prior fragments unless firmware prevent_all_overlap serializes
          * it against all in-flight engines.
          */
         .deps = pvr_kick_compute_deps(wait_sync == queue_opt->volcanic_wait_sync,
                                       submit_info.flags.prevent_all_overlap,
                                       can_ovl,
                                       wait_sync != NULL),
         .flags =
            (pvr_volcanic_effective_geom_wait_frag(queue_opt, sub_cmd)
                ? PVR_KICK_FLAG_GEOM_WAIT_FRAG
                : 0U) |
            (sub_cmd->uses_barrier ? PVR_KICK_FLAG_BARRIER : 0U) |
            (sub_cmd->has_mem_write ? PVR_KICK_FLAG_MEM_WRITE : 0U) |
            (sub_cmd->writes_external_bo ? PVR_KICK_FLAG_EXTERNAL : 0U),
         .origins = sub_cmd->prof_origins,
      };
      memcpy(info.geom_hash, sub_cmd->prof_geom_hash, sizeof(info.geom_hash));
      pvr_volcanic_prof_track_kick(device, prof, &info, signal_sync);
   }

   if (unlikely(device->volcanic.draw_attr) && queue_opt) {
      const bool is_app = pvr_volcanic_sub_cmd_is_app_compute(sub_cmd);
      const bool can_ovl = pvr_volcanic_sub_cmd_can_overlap_gfx(sub_cmd);
      const bool waited_all = wait_sync == queue_opt->volcanic_wait_sync;
      /* An overlapping app compute, transfer, or pre-pass job waits for less
       * than volcanic_wait_sync so it can run concurrently with prior fragments.
       */
      const bool ovl =
         !waited_all && (can_ovl || sub_cmd->is_gs_pre_compute);
      uint32_t blk = 0U;
      if (sub_cmd->da_has_shader_barrier)
         blk |= PVR_DA_BLK_SHADER_BARRIER;
      if (sub_cmd->has_api_barrier) {
         blk |= (sub_cmd->barrier_dispatch_count == sub_cmd->dispatch_count)
                   ? PVR_DA_BLK_API_BARR_TAIL
                   : PVR_DA_BLK_API_BARR_MID;
      }
      if (!is_app) {
         if (!can_ovl && !ovl)
            blk |= PVR_DA_BLK_NON_APP_COMP;
         if (sub_cmd->uses_global_shmem)
            blk |= PVR_DA_BLK_GLOBAL_SHMEM;
         if (sub_cmd->writes_external_bo || sub_cmd->writes_imported_bo)
            blk |= PVR_DA_BLK_EXT_BO_WRITE;
         if (sub_cmd->wait_idle_before || sub_cmd->wait_idle_after)
            blk |= PVR_DA_BLK_WAIT_IDLE;
         if (sub_cmd->query_ops.size)
            blk |= PVR_DA_BLK_QUERY;
      }
      if (waited_all) {
         blk |= queue_opt->da_compute_join_reasons;
         if (__atomic_load_n(&queue_opt->volcanic_submit_seq, __ATOMIC_RELAXED) == 0ULL)
            blk |= PVR_DA_BLK_FIRST_SUBMIT;
         if (!device->ws->ops->null_job_submit)
            blk |= PVR_DA_BLK_NO_MERGE;
         const uint32_t non_local =
            blk & ~(PVR_DA_BLK_SHADER_BARRIER | PVR_DA_BLK_API_BARR_MID |
                    PVR_DA_BLK_API_BARR_TAIL);
         if (non_local == 0U)
            blk |= PVR_DA_BLK_UNKNOWN;
      }
      struct pvr_draw_attr_disp_rec rec = {
         .job_num = submit_info.job_num,
         .sub_id = sub_cmd->da_sub_id,
         .dispatches = sub_cmd->dispatch_count,
         .cs_hash = { sub_cmd->prof_geom_hash[0], sub_cmd->prof_geom_hash[1] },
         .block_reasons = blk,
         .src_stage_mask = queue_opt->da_compute_src_stage,
         .dst_stage_mask = queue_opt->da_compute_dst_stage,
         .src_access_mask = queue_opt->da_compute_src_access,
         .dst_access_mask = queue_opt->da_compute_dst_access,
         .is_app_compute = is_app,
         .overlap_allowed = ovl,
         .waited_all = waited_all,
         .prevent_all_overlap = submit_info.flags.prevent_all_overlap,
      };
      pvr_volcanic_draw_attr_record_disp_kick(
         device->volcanic.draw_attr, &rec,
         (enum pvr_draw_attr_kick_reason)sub_cmd->da_kick_reason);
      if (waited_all) {
         queue_opt->da_compute_join_reasons = 0U;
         queue_opt->da_compute_src_stage = 0ULL;
         queue_opt->da_compute_dst_stage = 0ULL;
         queue_opt->da_compute_src_access = 0ULL;
         queue_opt->da_compute_dst_access = 0ULL;
      }
   }

   if (shmem_slot) {
      int slot_fd = -1;
      VkResult exp_res =
         vk_sync_export_sync_file(&device->vk, signal_sync, &slot_fd);
      if (exp_res == VK_SUCCESS && slot_fd >= 0) {
         assert(queue_index_in_family <
                ARRAY_SIZE(device->compute_shmem_inflight_slots));
         shmem_slot->sync_fd = slot_fd;
         simple_mtx_lock(&device->compute_shmem_pool_mtx);
         list_addtail(
            &shmem_slot->link,
            &device->compute_shmem_inflight_slots[queue_index_in_family]);
         __atomic_add_fetch(&device->compute_shmem_inflight_count, 1U,
                            __ATOMIC_RELEASE);
         simple_mtx_unlock(&device->compute_shmem_pool_mtx);
      } else if (exp_res == VK_SUCCESS) {
         /* Already-signaled sync_file (-1): work is complete, recycle slot. */
         pvr_volcanic_shmem_slot_release_idle(device, shmem_slot);
      } else {
         /* Never block the caller after kick acceptance: pin the slot and
          * advance queue order cleanly, then report terminal failure.
          */
         simple_mtx_lock(&device->compute_shmem_pool_mtx);
         list_addtail(&shmem_slot->link, &device->compute_shmem_pinned_slots);
         simple_mtx_unlock(&device->compute_shmem_pool_mtx);
         *signal_sync_out = signal_sync;
         return vk_device_set_lost(&device->vk,
                                   "compute shmem slot sync export failed (%d)",
                                   exp_res);
      }
   }

   *signal_sync_out = signal_sync;

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_submit_compute_sub_cmd_opts(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   bool geom_wait_satisfied,
   bool skip_indep_geom)
{
   VkResult flush_res = pvr_volcanic_queue_ensure_wait_sync(device, queue);
   if (flush_res != VK_SUCCESS)
      return flush_res;

   /* When no prior barrier, subpass dependency, event, or semaphore orders
    * fragment output into this pre-compute pass (tess Pass 1..3 / indirect
    * pack), wait on the prior GFX geometry sync (or nothing when the caller
    * already waited on it) so CDM overlaps the prior fragment job. Merge
    * (prior_frag, cdm) into volcanic_wait_sync so later fragment jobs,
    * transfers, and external waits keep both dependencies. With
    * skip_indep_geom, don't wait for geometry that merely comes first, only
    * for what that geometry had to wait for itself.
    */
   const bool effective_geom_wait_frag =
      pvr_volcanic_effective_geom_wait_frag(queue, sub_cmd);
   const bool lanes_open = queue->volcanic_gfx_sync != NULL;
   const bool prev_frag_only =
      queue->volcanic_wait_sync_is_frag_only && !lanes_open;
   const bool geom_overlap_ok =
      queue->volcanic_wait_sync_is_frag_only ||
      queue->volcanic_geom_overlap_allowed;
   const bool idle_frag_only_sem =
      queue->volcanic_geom_overlap_allowed &&
      !queue->volcanic_wait_sync_is_frag_only &&
      !lanes_open && !queue->volcanic_compute_sync &&
      __atomic_load_n(&queue->volcanic_completed_seq, __ATOMIC_ACQUIRE) >=
         __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_RELAXED);
   bool overlap_frag =
      sub_cmd->is_gs_pre_compute &&
      !effective_geom_wait_frag &&
      !sub_cmd->writes_external_bo &&
      !sub_cmd->writes_imported_bo &&
      (queue->volcanic_geom_wait_sync != NULL || geom_wait_satisfied ||
       idle_frag_only_sem) &&
      geom_overlap_ok &&
      queue->volcanic_wait_sync != NULL &&
      device->ws->ops->null_job_submit != NULL;

   struct vk_sync *wait_sync = queue->volcanic_wait_sync;
   if (overlap_frag) {
      wait_sync = skip_indep_geom && queue->volcanic_geom_dep_valid
                     ? queue->volcanic_geom_dep_sync
                     : queue->volcanic_geom_wait_sync;
   }
   struct vk_sync *lanes_wait = NULL;
   if (overlap_frag && lanes_open) {
      /* The geometry sync doesn't cover the dispatches in flight. Later
       * geometry only waits for this job once the lanes are joined below, so
       * it has to. That is only possible without the fragments if they still
       * have a sync of their own.
       */
      if (!queue->volcanic_compute_sync) {
         overlap_frag = false;
      } else if (!wait_sync) {
         wait_sync = queue->volcanic_compute_sync;
      } else if (pvr_volcanic_queue_merge_syncs(
                    device, queue, wait_sync, queue->volcanic_compute_sync,
                    &lanes_wait) == VK_SUCCESS) {
         wait_sync = lanes_wait;
      } else {
         overlap_frag = false;
      }
      if (!overlap_frag)
         wait_sync = queue->volcanic_wait_sync;
   }

   if (sub_cmd->is_gs_pre_compute)
      queue->volcanic_saw_gs_pre_compute = true;

   const uint32_t join_reasons = pvr_volcanic_sub_cmd_can_overlap_gfx(sub_cmd)
                                    ? PVR_DA_BLK_NONE
                                    : PVR_DA_BLK_NON_APP_COMP;
   if (!overlap_frag) {
      pvr_volcanic_queue_join_lanes_reason(device, queue, PVR_VOLCANIC_LANE_ALL,
                                           join_reasons, 0ULL, 0ULL, 0ULL, 0ULL);
   }
   /* Capture after any lane join: volcanic_wait_sync_is_cdm_only is cleared on
    * every non-CDM wait_sync write, so preserving it across chained
    * gs_pre_compute passes avoids false cdm_sync_is_fallback reports.
    */
   const bool prev_wait_is_cdm_only = queue->volcanic_wait_sync_is_cdm_only;

   struct vk_sync *signal_sync = NULL;
   VkResult result = pvr_volcanic_submit_compute_on_ctx(
      device,
      queue,
      (struct pvr_volcanic_compute_ctx *)queue->compute_ctx,
      queue->vk.index_in_family,
      wait_sync,
      sub_cmd,
      &signal_sync);

   if (overlap_frag) {
      /* The job may wait for syncs of the lanes, so join them only now. */
      if (lanes_wait)
         pvr_volcanic_queue_release_sync(device, queue, lanes_wait);
      pvr_volcanic_queue_join_lanes_reason(device, queue, PVR_VOLCANIC_LANE_ALL,
                                           join_reasons, 0ULL, 0ULL, 0ULL, 0ULL);
   }

   if (signal_sync) {
      if (overlap_frag) {
         struct vk_sync *merged_wait = NULL;
         VkResult mres = pvr_volcanic_queue_merge_syncs(
            device, queue, queue->volcanic_wait_sync, signal_sync, &merged_wait);
         if (mres == VK_SUCCESS) {
            const uint64_t cur_seq =
               __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_RELAXED);
            pvr_volcanic_clear_geom_wait_sync(device, queue);
            queue->volcanic_geom_wait_sync = signal_sync;
            pvr_kick_prof_set_geom_wait_comp(queue->kick_prof, true);
            struct vk_sync *old_wait =
               pvr_volcanic_queue_set_wait_sync(queue, merged_wait, cur_seq);
            if (old_wait)
               pvr_volcanic_queue_release_sync(device, queue, old_wait);
            queue->volcanic_wait_sync_is_frag_only = prev_frag_only;
            queue->volcanic_geom_overlap_allowed = true;
         } else {
            /* Fail-closed: drain prior frag before dropping it from wait_sync. */
            VkResult wres = pvr_volcanic_wait_queue_sync_complete(queue);
            if (wres != VK_SUCCESS) {
               pvr_volcanic_render_ctx_mark_frag_writes_unknown(queue);
               pvr_volcanic_render_ctx_clear_pre_gfx_compute_sync(device, queue);
            }
            const uint64_t cur_seq =
               __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_RELAXED);
            pvr_volcanic_clear_geom_wait_sync(device, queue);
            struct vk_sync *old_wait =
               pvr_volcanic_queue_set_wait_sync(queue, signal_sync, cur_seq);
            if (wres == VK_SUCCESS && sub_cmd->is_gs_pre_compute)
               queue->volcanic_wait_sync_is_cdm_only = true;
            if (old_wait)
               pvr_volcanic_queue_release_sync(device, queue, old_wait);
            if (result == VK_SUCCESS && wres != VK_SUCCESS)
               result = wres;
         }
      } else {
         const uint64_t cur_seq =
            __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_RELAXED);
         pvr_volcanic_clear_geom_wait_sync(device, queue);
         pvr_volcanic_render_ctx_mark_frag_writes_unknown(queue);
         struct vk_sync *old_wait =
            pvr_volcanic_queue_set_wait_sync(queue, signal_sync, cur_seq);
         if (sub_cmd->is_gs_pre_compute &&
             (wait_sync == NULL || prev_wait_is_cdm_only))
            queue->volcanic_wait_sync_is_cdm_only = true;
         if (old_wait)
            pvr_volcanic_queue_release_sync(device, queue, old_wait);
      }
   }

   return result;
}

VkResult pvr_volcanic_submit_compute_sub_cmd(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   return pvr_volcanic_submit_compute_sub_cmd_opts(device, queue, sub_cmd,
                                                   false, false);
}

/* Whether a pre-pass has no conflict with earlier geometry jobs that write
 * nothing but their parameter buffers. It reads memory of the application, and
 * writes memory that only its own render uses, unless
 * - its shaders have side effects, which are recorded for the render,
 * - the command buffer may be pending more than once, or
 * - it reuses the vertex buffer of an earlier render.
 */
static bool
pvr_volcanic_pre_compute_is_indep_of_geom(
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (!sub_cmd->is_gs_pre_compute || sub_cmd->tess_grid_vbos != 0U ||
       sub_cmd->link.next == &cmd_buffer->sub_cmds)
      return false;

   const struct pvr_volcanic_sub_cmd *render =
      list_entry(sub_cmd->link.next, struct pvr_volcanic_sub_cmd, link);
   if (render->gs_pre_compute_sub_cmd != sub_cmd)
      return false;

   const struct pvr_volcanic_sub_cmd *const jobs[] = { sub_cmd, render };
   for (unsigned i = 0U; i < ARRAY_SIZE(jobs); i++) {
      if (jobs[i]->simultaneous_use || jobs[i]->has_mem_write ||
          jobs[i]->has_storage_image_write || jobs[i]->has_xfb_writes ||
          jobs[i]->writes_external_bo || jobs[i]->writes_imported_bo)
         return false;
   }
   return true;
}

/* Submits application dispatches. They wait for earlier ones, and for graphics
 * only if a dependency joined the lanes since. Until one does, graphics doesn't
 * wait for them either.
 */
static VkResult
pvr_volcanic_submit_app_compute_sub_cmd(struct pvr_device *device,
                                        struct pvr_queue *queue,
                                        struct pvr_volcanic_sub_cmd *sub_cmd)
{
   /* Nothing to overlap with on queues without graphics jobs. */
   if (__atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_RELAXED) == 0ULL ||
       !device->ws->ops->null_job_submit)
      return pvr_volcanic_submit_compute_sub_cmd(device, queue, sub_cmd);

   VkResult result = pvr_volcanic_queue_ensure_wait_sync(device, queue);
   if (result != VK_SUCCESS)
      return result;

   struct pvr_volcanic_render_ctx *const render_ctx =
      (struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
   struct vk_sync *const prev_compute = queue->volcanic_compute_sync;
   const bool use_pre_gfx =
      !prev_compute && render_ctx && render_ctx->pre_gfx_compute_valid &&
      queue->volcanic_wait_sync != NULL &&
      render_ctx->pre_gfx_compute_sync != queue->volcanic_wait_sync;
   struct vk_sync *const wait_sync =
      prev_compute ? prev_compute
                   : (use_pre_gfx ? render_ctx->pre_gfx_compute_sync
                                  : queue->volcanic_wait_sync);
   const bool overlapped = prev_compute != NULL || use_pre_gfx;

   struct vk_sync *signal_sync = NULL;
   result = pvr_volcanic_submit_compute_on_ctx(
      device,
      queue,
      (struct pvr_volcanic_compute_ctx *)queue->compute_ctx,
      queue->vk.index_in_family,
      wait_sync,
      sub_cmd,
      &signal_sync);
   if (!signal_sync)
      return result;

   if (render_ctx && render_ctx->pre_gfx_compute_valid) {
      if (render_ctx->pre_gfx_compute_sync) {
         pvr_volcanic_queue_release_sync(device, queue,
                                         render_ctx->pre_gfx_compute_sync);
         render_ctx->pre_gfx_compute_sync = NULL;
      }
      render_ctx->pre_gfx_compute_valid = false;
   }

   /* The job covers everything only if it waited for volcanic_wait_sync. */
   struct vk_sync *new_wait = NULL;
   const bool merged =
      result == VK_SUCCESS &&
      pvr_volcanic_queue_merge_syncs(
         device, queue, signal_sync,
         overlapped ? queue->volcanic_wait_sync : NULL,
         &new_wait) == VK_SUCCESS;
   if (!merged) {
      /* Fail closed, but don't lose track of the other jobs. */
      if (overlapped) {
         VkResult wait_result = pvr_volcanic_wait_queue_sync_complete(queue);
         if (wait_result != VK_SUCCESS)
            pvr_volcanic_render_ctx_mark_frag_writes_unknown(queue);
         if (result == VK_SUCCESS)
            result = wait_result;
      } else {
         pvr_volcanic_render_ctx_mark_frag_writes_unknown(queue);
      }
      pvr_volcanic_queue_join_lanes_reason(device, queue, PVR_VOLCANIC_LANE_ALL,
                                           PVR_DA_BLK_MERGE_FAIL,
                                           0ULL, 0ULL, 0ULL, 0ULL);
      new_wait = signal_sync;
   }

   struct vk_sync *old_wait = pvr_volcanic_queue_set_wait_sync(
      queue, new_wait,
      __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_RELAXED));
   if (merged) {
      pvr_volcanic_queue_join_lanes_reason(device, queue,
                                           PVR_VOLCANIC_LANE_COMPUTE,
                                           PVR_DA_BLK_NONE,
                                           0ULL, 0ULL, 0ULL, 0ULL);
      queue->volcanic_compute_sync = signal_sync;
      if (!queue->volcanic_gfx_sync) {
         queue->volcanic_gfx_sync = old_wait;
         old_wait = NULL;
      }
   }
   if (!queue->volcanic_gfx_sync)
      pvr_volcanic_clear_geom_wait_sync(device, queue);
   if (old_wait)
      pvr_volcanic_queue_release_sync(device, queue, old_wait);
   return result;
}

VkResult pvr_volcanic_run_internal_compute(
   struct pvr_device *device,
   struct pvr_queue *queue_opt,
   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (pvr_csb_is_empty(&sub_cmd->control_stream))
      return VK_SUCCESS;

   if (queue_opt) {
      VkResult res = pvr_volcanic_submit_compute_sub_cmd(device, queue_opt, sub_cmd);
      if (res != VK_SUCCESS)
         return res;
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INTERNAL);
      return pvr_volcanic_wait_queue_sync_complete(queue_opt);
   }

   simple_mtx_lock(&device->volcanic.internal_compute_mtx);
   if (!device->volcanic.internal_compute_ctx) {
      VkResult ctx_res = pvr_volcanic_compute_ctx_create(
         device,
         PVR_WINSYS_CTX_PRIORITY_MEDIUM,
         false,
         &device->volcanic.internal_compute_ctx);
      if (ctx_res != VK_SUCCESS) {
         simple_mtx_unlock(&device->volcanic.internal_compute_mtx);
         return ctx_res;
      }
   }

   struct vk_sync *signal_sync = NULL;
   VkResult res = pvr_volcanic_submit_compute_on_ctx(
      device,
      NULL,
      device->volcanic.internal_compute_ctx,
      0U,
      NULL,
      sub_cmd,
      &signal_sync);
   if (signal_sync) {
      if (res == VK_SUCCESS) {
         PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INTERNAL);
         res = vk_sync_wait(&device->vk,
                            signal_sync,
                            0U,
                            VK_SYNC_WAIT_COMPLETE,
                            UINT64_MAX);
      }
      vk_sync_destroy(&device->vk, signal_sync);
   }
   simple_mtx_unlock(&device->volcanic.internal_compute_mtx);
   return res;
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

   result = pvr_volcanic_queue_ensure_wait_sync(device, queue);
   if (result != VK_SUCCESS)
      return result;

   bool all_frag_only = true;
   for (uint32_t i = 0U; i < wait_count; i++) {
      if (!pvr_volcanic_stages_are_frag_only(waits[i].stage_mask)) {
         all_frag_only = false;
         break;
      }
   }

   const bool had_wait_sync = queue->volcanic_wait_sync != NULL;
   const bool prev_geom_overlap =
      queue->volcanic_wait_sync_is_frag_only ||
      queue->volcanic_geom_overlap_allowed;
   const bool open_lanes =
      queue->volcanic_gfx_sync != NULL || queue->volcanic_compute_sync != NULL;
   const bool preserve_geom_overlap =
      all_frag_only && !open_lanes && (!had_wait_sync || prev_geom_overlap);

   if (!preserve_geom_overlap) {
      pvr_volcanic_queue_join_lanes_reason(device, queue, PVR_VOLCANIC_LANE_ALL,
                                           PVR_DA_BLK_QUEUE_WAIT,
                                           0ULL, 0ULL, 0ULL, 0ULL);
      pvr_volcanic_clear_geom_wait_sync(device, queue);
   } else {
      /* External frag-only semaphores cannot be elided from fragment.wait,
       * and execution dependency chaining in a later command buffer can make
       * external writes visible to vertex stages after a FRAG->VS barrier, so
       * pending_frag_writes must still be marked unknown. Join only
       * LANE_COMPUTE to clear pre_gfx_compute_sync so future async compute
       * waits on the merged external wait, without spuriously joining
       * LANE_GFX or clearing volcanic_geom_wait_sync.
       */
      pvr_volcanic_queue_join_lanes_reason(device, queue,
                                           PVR_VOLCANIC_LANE_COMPUTE,
                                           PVR_DA_BLK_QUEUE_WAIT,
                                           0ULL, 0ULL, 0ULL, 0ULL);
   }
   pvr_volcanic_render_ctx_mark_frag_writes_unknown(queue);

   STACK_ARRAY(struct vk_sync_wait, combined_waits, wait_count + 1U);
   if (!combined_waits) {
      pvr_volcanic_queue_join_lanes_reason(device, queue, PVR_VOLCANIC_LANE_ALL,
                                           PVR_DA_BLK_QUEUE_WAIT,
                                           0ULL, 0ULL, 0ULL, 0ULL);
      pvr_volcanic_clear_geom_wait_sync(device, queue);
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint32_t count = 0U;
   if (queue->volcanic_wait_sync) {
      combined_waits[count++] = (struct vk_sync_wait){
         .sync = queue->volcanic_wait_sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = 0,
      };
   }

   for (uint32_t i = 0U; i < wait_count; i++) {
      combined_waits[count++] = (struct vk_sync_wait){
         .sync = waits[i].sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = waits[i].wait_value,
      };
   }

   result = pvr_volcanic_queue_alloc_sync(device, queue, &merged_wait);
   if (result != VK_SUCCESS) {
      STACK_ARRAY_FINISH(combined_waits);
      pvr_volcanic_queue_join_lanes_reason(device, queue, PVR_VOLCANIC_LANE_ALL,
                                           PVR_DA_BLK_QUEUE_WAIT,
                                           0ULL, 0ULL, 0ULL, 0ULL);
      pvr_volcanic_clear_geom_wait_sync(device, queue);
      return result;
   }

   next_wait_signal = (struct vk_sync_signal){
      .sync = merged_wait,
      .stage_mask = ~(VkPipelineStageFlags2)0,
      .signal_value = 0,
   };

   result = device->ws->ops->null_job_submit(device->ws,
                                             combined_waits,
                                             count,
                                             &next_wait_signal);
   STACK_ARRAY_FINISH(combined_waits);
   if (result != VK_SUCCESS) {
      pvr_volcanic_queue_release_sync(device, queue, merged_wait);
      pvr_volcanic_queue_join_lanes_reason(device, queue, PVR_VOLCANIC_LANE_ALL,
                                           PVR_DA_BLK_QUEUE_WAIT,
                                           0ULL, 0ULL, 0ULL, 0ULL);
      pvr_volcanic_clear_geom_wait_sync(device, queue);
      return result;
   }

   if (!preserve_geom_overlap) {
      pvr_volcanic_clear_geom_wait_sync(device, queue);
   } else {
      /* External frag-only semaphores cannot be elided from fragment.wait,
       * but geometry can still run ahead on volcanic_geom_wait_sync (or NULL
       * when the queue had no prior work).
       */
      queue->volcanic_wait_sync_is_frag_only = false;
      queue->volcanic_geom_overlap_allowed = true;
   }
   const uint64_t cur_seq =
      __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_RELAXED);
   struct vk_sync *old_wait =
      pvr_volcanic_queue_set_wait_sync(queue, merged_wait, cur_seq);
   if (old_wait)
      pvr_volcanic_queue_release_sync(device, queue, old_wait);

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

      struct vk_sync_wait waits[1];
      unsigned wait_count = 0;
      result = pvr_volcanic_queue_ensure_wait_sync(device, queue);
      if (result != VK_SUCCESS)
         return result;
      if (queue->volcanic_wait_sync) {
         waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->volcanic_wait_sync,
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

      pvr_event_set_sync(device,
                         event,
                         signal_sync,
                         sub_cmd->event_type == PVR_EVENT_TYPE_SET
                            ? PVR_EVENT_STATE_SET_BY_DEVICE
                            : PVR_EVENT_STATE_RESET_BY_DEVICE);
      return VK_SUCCESS;
   }

   if (sub_cmd->event_type == PVR_EVENT_TYPE_WAIT &&
       sub_cmd->wait_event_count > 0U && sub_cmd->wait_events) {
      STACK_ARRAY(struct vk_sync_wait, waits, sub_cmd->wait_event_count);
      if (!waits)
         return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

      /* No need to lock the events: Only submissions to this queue replace
       * their syncs, as events don't work across queues.
       */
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

static uint64_t
pvr_volcanic_get_max_abs_timeout_ns(void);

VkResult
pvr_volcanic_wait_queue_sync_complete(struct pvr_queue *queue);

static VkResult
pvr_volcanic_wait_sync_with_timeout(struct pvr_queue *queue,
                                    struct vk_sync *wait_sync,
                                    bool advance_seq,
                                    uint64_t wait_seq);

static VkResult
pvr_volcanic_queue_check_wait_interrupt(struct pvr_queue *queue)
{
   struct pvr_device *device = queue->device;

   if (vk_device_is_lost_no_report(&device->vk))
      return VK_ERROR_DEVICE_LOST;

   if (queue->vk.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED) {
      mtx_lock(&queue->vk.submit.mutex);
      const bool stop_requested = !queue->vk.submit.thread_run;
      mtx_unlock(&queue->vk.submit.mutex);
      if (stop_requested) {
         return vk_device_set_lost(&device->vk,
                                   "queue teardown interrupted sync wait");
      }
   }

   return VK_SUCCESS;
}

static VkResult
pvr_volcanic_wait_pending_sync_fd(struct pvr_queue *queue, int sync_fd)
{
   struct pvr_device *device = queue->device;
   const uint64_t overall_deadline = pvr_volcanic_get_max_abs_timeout_ns();
   for (;;) {
      VkResult interrupt_res = pvr_volcanic_queue_check_wait_interrupt(queue);
      if (interrupt_res != VK_SUCCESS)
         return interrupt_res;

      int timeout_ms = 10;
      if (overall_deadline != UINT64_MAX) {
         const uint64_t now = (uint64_t)os_time_get_nano();
         if (now >= overall_deadline) {
            pvr_volcanic_mark_unquiesced_loss(device);
            return vk_device_set_lost(&device->vk, "Maximum timeout exceeded!");
         }
         const uint64_t rem_ms =
            DIV_ROUND_UP(overall_deadline - now, 1000ULL * 1000ULL);
         if (rem_ms < (uint64_t)timeout_ms)
            timeout_ms = (int)rem_ms;
      }

      struct pollfd pfd = {
         .fd = sync_fd,
         .events = POLLIN,
      };
      const int ret = poll(&pfd, 1, timeout_ms);
      if (ret > 0) {
         if (pvr_sync_fd_check_revents(sync_fd, pfd.revents) < 0) {
            pvr_volcanic_mark_unquiesced_loss(device);
            return vk_device_set_lost(&device->vk,
                                      "render-target slot fence error");
         }
         return VK_SUCCESS;
      }
      if (ret < 0 && errno != EINTR && errno != EAGAIN) {
         pvr_volcanic_mark_unquiesced_loss(device);
         return vk_device_set_lost(&device->vk,
                                   "render-target slot poll failed (%d)",
                                   errno);
      }
   }
}

static VkResult
pvr_volcanic_wait_sync_fd_complete(struct pvr_queue *queue, int sync_fd)
{
   struct pvr_device *device = queue->device;

   if (sync_fd < 0)
      return VK_SUCCESS;

   PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_EXT);
   struct pvr_diag_op_token diag_tok =
      PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
   VkResult res = VK_SUCCESS;

   const int fast_ret = pvr_sync_fd_poll_ready(sync_fd);
   if (fast_ret > 0)
      goto out;
   if (fast_ret < 0) {
      pvr_volcanic_mark_unquiesced_loss(device);
      res = vk_device_set_lost(&device->vk,
                               "render-target slot fence error");
      goto out;
   }

   res = pvr_volcanic_wait_pending_sync_fd(queue, sync_fd);
out:
   PVR_DIAG_OP_END(diag_tok);
   return res;
}

static VkResult
pvr_volcanic_wait_queue_seq(struct pvr_queue *waiter,
                            uint32_t owner_idx,
                            uint64_t target_seq)
{
   struct pvr_device *device = waiter->device;

   if (target_seq == 0ULL)
      return VK_SUCCESS;
   if (!device->queues || owner_idx >= device->queue_count) {
      pvr_volcanic_mark_unquiesced_loss(device);
      return vk_device_set_lost(&device->vk,
                                "render-target slot owner queue unavailable");
   }

   struct pvr_queue *owner = &device->queues[owner_idx];
   if (__atomic_load_n(&owner->volcanic_completed_seq, __ATOMIC_ACQUIRE) >=
       target_seq) {
      return VK_SUCCESS;
   }

   /* Mid-submit RT slot stalls belong to wait.internal, not wait.app. */
   PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INTERNAL);

   /* Same-queue wait: caller already serializes submissions on owner. Wait on
    * the oldest covering checkpoint sync instead of draining the whole queue.
    */
   if (owner == waiter) {
      if (target_seq <= __atomic_load_n(&owner->volcanic_submit_seq,
                                        __ATOMIC_ACQUIRE) &&
          target_seq > __atomic_load_n(&owner->volcanic_wait_sync_seq,
                                       __ATOMIC_ACQUIRE)) {
         VkResult flush_res = pvr_volcanic_queue_ensure_wait_sync(device, owner);
         if (flush_res != VK_SUCCESS)
            return flush_res;
      }
      simple_mtx_lock(&owner->volcanic_wait_sync_mtx);
      uint64_t cover_seq = 0ULL;
      struct vk_sync *cover_sync =
         pvr_volcanic_queue_find_covering_sync_locked(owner,
                                                      target_seq,
                                                      &cover_seq);
      simple_mtx_unlock(&owner->volcanic_wait_sync_mtx);
      if (!cover_sync) {
         pvr_volcanic_mark_unquiesced_loss(device);
         return vk_device_set_lost(&device->vk,
                                   "render-target slot sync sequence incomplete");
      }

      struct pvr_diag_op_token diag_tok =
         PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
      VkResult res = VK_SUCCESS;
      const uint64_t overall_deadline = pvr_volcanic_get_max_abs_timeout_ns();
      for (;;) {
         VkResult interrupt_res = pvr_volcanic_queue_check_wait_interrupt(owner);
         if (interrupt_res != VK_SUCCESS) {
            res = interrupt_res;
            break;
         }
         const uint64_t poll_deadline =
            (uint64_t)os_time_get_absolute_timeout(10ULL * 1000ULL * 1000ULL);
         const uint64_t step_deadline = MIN2(poll_deadline, overall_deadline);
         VkResult result;
         {
            PVR_DIAG_SUPPRESS_FENCE_WAIT_SCOPE();
            result = vk_sync_wait(&device->vk,
                                  cover_sync,
                                  0,
                                  VK_SYNC_WAIT_COMPLETE,
                                  step_deadline);
         }
         if (result != VK_TIMEOUT) {
            res = result;
            break;
         }
         if (overall_deadline != UINT64_MAX &&
             (step_deadline == overall_deadline ||
              (uint64_t)os_time_get_nano() >= overall_deadline)) {
            res = vk_device_set_lost(&device->vk, "Maximum timeout exceeded!");
            break;
         }
      }
      PVR_DIAG_OP_END(diag_tok);
      if (res == VK_SUCCESS)
         pvr_volcanic_queue_advance_completed_seq(owner, cover_seq);
      return res;
   }

   /* Cross-queue wait: snapshot a duped sync_file fd under owner's leaf lock
    * and block outside all locks.
    */
   int wait_fd = -1;
   uint64_t sync_seq = 0ULL;
   simple_mtx_lock(&owner->volcanic_wait_sync_mtx);
   if (__atomic_load_n(&owner->volcanic_completed_seq, __ATOMIC_ACQUIRE) >=
       target_seq) {
      simple_mtx_unlock(&owner->volcanic_wait_sync_mtx);
      return VK_SUCCESS;
   }
   struct vk_sync *wait_sync =
      pvr_volcanic_queue_find_covering_sync_locked(owner,
                                                   target_seq,
                                                   &sync_seq);
   VkResult exp_res = VK_ERROR_DEVICE_LOST;
   if (wait_sync)
      exp_res = vk_sync_export_sync_file(&device->vk, wait_sync, &wait_fd);
   simple_mtx_unlock(&owner->volcanic_wait_sync_mtx);

   if (exp_res != VK_SUCCESS) {
      pvr_volcanic_mark_unquiesced_loss(device);
      return vk_device_set_lost(&device->vk,
                                "cross-queue render-target sync export failed (%d)",
                                exp_res);
   }
   if (wait_fd < 0) {
      pvr_volcanic_queue_advance_completed_seq(owner, sync_seq);
      return VK_SUCCESS;
   }

   VkResult wait_res = pvr_volcanic_wait_pending_sync_fd(waiter, wait_fd);
   close(wait_fd);
   if (wait_res == VK_SUCCESS)
      pvr_volcanic_queue_advance_completed_seq(owner, sync_seq);
   return wait_res;
}

static inline void
pvr_volcanic_rt_note_free_cursor(struct pvr_rt_dataset *rt_dataset,
                                 uint64_t next_hint)
{
   if (rt_dataset->device &&
       rt_dataset->volcanic_hint_idx < PVR_VOLCANIC_RT_CACHE_MAX &&
       (next_hint & 3ULL) == PVR_RT_NEXT_HINT_FREE) {
      __atomic_store_n(&rt_dataset->device->volcanic_rt_cache.hint_mru_cursor,
                       rt_dataset->volcanic_hint_idx,
                       __ATOMIC_RELAXED);
   }
}

static uint32_t
pvr_volcanic_rt_slot_claim_locked(struct pvr_rt_dataset *rt_dataset)
{
   const uint32_t idx = rt_dataset->rt_data_idx;

   assert(!rt_dataset->rt_datas[idx].slot_busy);
   assert(rt_dataset->rt_datas[idx].inflight_sync_fd < 0);
   assert(rt_dataset->rt_datas[idx].inflight_seq == 0ULL);
   rt_dataset->rt_datas[idx].slot_busy = true;
   rt_dataset->rt_datas[idx].slot_gen++;
   rt_dataset->rt_data_idx = (idx + 1U) % ARRAY_SIZE(rt_dataset->rt_datas);
   pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
   return idx;
}

static VkResult
pvr_volcanic_rt_slot_acquire(struct pvr_queue *queue,
                             struct pvr_rt_dataset *rt_dataset,
                             uint32_t *slot_idx_out)
{
   struct pvr_device *device = queue->device;
   const uint64_t overall_deadline = pvr_volcanic_get_max_abs_timeout_ns();

   assert(rt_dataset->volcanic_slot_sync_init);

   mtx_lock(&rt_dataset->volcanic_slot_mtx);
   for (;;) {
      VkResult interrupt_res = pvr_volcanic_queue_check_wait_interrupt(queue);
      if (interrupt_res != VK_SUCCESS) {
         mtx_unlock(&rt_dataset->volcanic_slot_mtx);
         return interrupt_res;
      }

      const uint32_t idx = rt_dataset->rt_data_idx;
      if (rt_dataset->rt_datas[idx].slot_busy) {
         const uint64_t poll_deadline =
            (uint64_t)os_time_get_absolute_timeout(10ULL * 1000ULL * 1000ULL);
         const uint64_t step_deadline = MIN2(poll_deadline, overall_deadline);
         struct timespec ts;
         timespec_from_nsec(&ts, step_deadline);
         rt_dataset->volcanic_slot_waiters++;
         const int wret = u_cnd_monotonic_timedwait(
            &rt_dataset->volcanic_slot_cnd, &rt_dataset->volcanic_slot_mtx, &ts);
         rt_dataset->volcanic_slot_waiters--;
         if (wret == thrd_timedout && overall_deadline != UINT64_MAX &&
             (step_deadline == overall_deadline ||
              (uint64_t)os_time_get_nano() >= overall_deadline)) {
            mtx_unlock(&rt_dataset->volcanic_slot_mtx);
            pvr_volcanic_mark_unquiesced_loss(device);
            return vk_device_set_lost(&device->vk, "Maximum timeout exceeded!");
         }
         continue;
      }

      if (rt_dataset->rt_datas[idx].inflight_sync_fd >= 0) {
         const int poll_ret =
            pvr_sync_fd_poll_ready(rt_dataset->rt_datas[idx].inflight_sync_fd);
         if (poll_ret > 0) {
            close(rt_dataset->rt_datas[idx].inflight_sync_fd);
            rt_dataset->rt_datas[idx].inflight_sync_fd = -1;
            pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
         } else if (poll_ret < 0) {
            close(rt_dataset->rt_datas[idx].inflight_sync_fd);
            rt_dataset->rt_datas[idx].inflight_sync_fd = -1;
            pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
            mtx_unlock(&rt_dataset->volcanic_slot_mtx);
            pvr_volcanic_mark_unquiesced_loss(device);
            return vk_device_set_lost(&device->vk,
                                      "render-target slot fence error");
         } else {
            const int wait_fd =
               os_dupfd_cloexec(rt_dataset->rt_datas[idx].inflight_sync_fd);
            const uint64_t wait_gen = rt_dataset->rt_datas[idx].slot_gen;
            mtx_unlock(&rt_dataset->volcanic_slot_mtx);
            if (wait_fd < 0)
               return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

            /* The duplicate refers to the fence we just polled. */
            VkResult wait_res =
               pvr_volcanic_wait_pending_sync_fd(queue, wait_fd);
            close(wait_fd);
            if (wait_res != VK_SUCCESS)
               return wait_res;

            mtx_lock(&rt_dataset->volcanic_slot_mtx);
            if (rt_dataset->rt_datas[idx].slot_gen == wait_gen &&
                rt_dataset->rt_datas[idx].inflight_sync_fd >= 0) {
               close(rt_dataset->rt_datas[idx].inflight_sync_fd);
               rt_dataset->rt_datas[idx].inflight_sync_fd = -1;
               if (idx == rt_dataset->rt_data_idx)
                  pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
            }
            continue;
         }
      } else if (rt_dataset->rt_datas[idx].inflight_seq > 0ULL) {
         const uint32_t owner_idx = rt_dataset->rt_datas[idx].inflight_queue_idx;
         const uint64_t owner_seq = rt_dataset->rt_datas[idx].inflight_seq;
         const int poll_ret =
            pvr_volcanic_queue_seq_poll_ready(device, owner_idx, owner_seq);
         if (poll_ret > 0) {
            rt_dataset->rt_datas[idx].inflight_queue_idx = UINT32_MAX;
            rt_dataset->rt_datas[idx].inflight_seq = 0ULL;
            pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
         } else if (poll_ret < 0) {
            rt_dataset->rt_datas[idx].inflight_queue_idx = UINT32_MAX;
            rt_dataset->rt_datas[idx].inflight_seq = 0ULL;
            pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
            mtx_unlock(&rt_dataset->volcanic_slot_mtx);
            pvr_volcanic_mark_unquiesced_loss(device);
            return vk_device_set_lost(&device->vk,
                                      "render-target slot fence error");
         } else {
            const uint64_t wait_gen = rt_dataset->rt_datas[idx].slot_gen;
            mtx_unlock(&rt_dataset->volcanic_slot_mtx);

            VkResult wait_res =
               pvr_volcanic_wait_queue_seq(queue, owner_idx, owner_seq);
            if (wait_res != VK_SUCCESS)
               return wait_res;

            mtx_lock(&rt_dataset->volcanic_slot_mtx);
            if (rt_dataset->rt_datas[idx].slot_gen == wait_gen &&
                rt_dataset->rt_datas[idx].inflight_queue_idx == owner_idx &&
                rt_dataset->rt_datas[idx].inflight_seq == owner_seq) {
               rt_dataset->rt_datas[idx].inflight_queue_idx = UINT32_MAX;
               rt_dataset->rt_datas[idx].inflight_seq = 0ULL;
               if (idx == rt_dataset->rt_data_idx)
                  pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
            }
            continue;
         }
      }

      *slot_idx_out = pvr_volcanic_rt_slot_claim_locked(rt_dataset);
      mtx_unlock(&rt_dataset->volcanic_slot_mtx);
      return VK_SUCCESS;
   }
}

/* Allow up to 48 datasets (96 HWRTData slots) per geometry key so
 * 86-pass frames stay pipelined without overflowing the pool. Total
 * device cache memory remains bounded by PVR_VOLCANIC_RT_CACHE_MAX.
 */
#define PVR_VOLCANIC_RT_OVERFLOW_MAX_PER_KEY 47U

static inline bool
pvr_volcanic_queue_seq_is_unfenced(struct pvr_device *device,
                                   uint32_t owner_idx,
                                   uint64_t owner_seq)
{
   if (owner_seq == 0ULL || !device->queues ||
       owner_idx >= device->queue_count ||
       p_atomic_read(&device->volcanic_unquiesced_loss))
      return false;

   struct pvr_queue *owner = &device->queues[owner_idx];
   if (__atomic_load_n(&owner->volcanic_completed_seq, __ATOMIC_ACQUIRE) >=
       owner_seq)
      return false;

   return owner_seq >
          __atomic_load_n(&owner->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE);
}

static inline bool
pvr_volcanic_rt_other_slot_covered_locked(const struct pvr_rt_dataset *rt,
                                          uint32_t slot,
                                          uint64_t wait_sync_seq)
{
   STATIC_ASSERT(ARRAY_SIZE(rt->rt_datas) == 2U);
   const uint32_t other = slot ^ 1U;
   return !rt->rt_datas[other].slot_busy &&
          rt->rt_datas[other].inflight_seq <= wait_sync_seq;
}

static VkResult
pvr_volcanic_rt_slot_try_acquire(struct pvr_queue *queue,
                                 struct pvr_rt_dataset *rt_dataset,
                                 uint32_t *slot_idx_out,
                                 bool *acquired_out,
                                 bool *all_busy_out,
                                 uint32_t *polled_busy_mask_inout,
                                 bool use_busy_cache,
                                 uint64_t acquire_id,
                                 bool *skipped_busy_out,
                                 uint64_t wait_sync_seq,
                                 bool *other_slot_covered_out,
                                 bool require_other_covered,
                                 bool *uncovered_ready_out)
{
   struct pvr_device *device = queue->device;
   const uint32_t num_slots = ARRAY_SIZE(rt_dataset->rt_datas);
   uint32_t local_busy_mask =
      polled_busy_mask_inout ? *polled_busy_mask_inout : 0U;

   *acquired_out = false;
   if (all_busy_out)
      *all_busy_out = false;
   if (uncovered_ready_out)
      *uncovered_ready_out = false;
   assert(rt_dataset->volcanic_slot_sync_init);

   mtx_lock(&rt_dataset->volcanic_slot_mtx);
   VkResult interrupt_res = pvr_volcanic_queue_check_wait_interrupt(queue);
   if (interrupt_res != VK_SUCCESS) {
      mtx_unlock(&rt_dataset->volcanic_slot_mtx);
      return interrupt_res;
   }

   const uint32_t idx = rt_dataset->rt_data_idx;
   bool next_busy = rt_dataset->rt_datas[idx].slot_busy;
   bool next_is_unfenced = false;
   if (!next_busy && rt_dataset->rt_datas[idx].inflight_sync_fd >= 0) {
      const int poll_ret =
         pvr_sync_fd_poll_ready(rt_dataset->rt_datas[idx].inflight_sync_fd);
      if (poll_ret > 0) {
         close(rt_dataset->rt_datas[idx].inflight_sync_fd);
         rt_dataset->rt_datas[idx].inflight_sync_fd = -1;
         pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
      } else if (poll_ret < 0) {
         close(rt_dataset->rt_datas[idx].inflight_sync_fd);
         rt_dataset->rt_datas[idx].inflight_sync_fd = -1;
         pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
         mtx_unlock(&rt_dataset->volcanic_slot_mtx);
         pvr_volcanic_mark_unquiesced_loss(device);
         return vk_device_set_lost(&device->vk,
                                   "render-target slot fence error");
      } else {
         next_busy = true;
      }
   } else if (!next_busy && rt_dataset->rt_datas[idx].inflight_seq > 0ULL) {
      const uint32_t owner_idx = rt_dataset->rt_datas[idx].inflight_queue_idx;
      const uint64_t owner_seq = rt_dataset->rt_datas[idx].inflight_seq;
      if (pvr_volcanic_queue_seq_is_unfenced(device, owner_idx, owner_seq)) {
         next_busy = true;
         next_is_unfenced = true;
      } else {
         const bool already_busy =
            (owner_idx < 32U &&
             (local_busy_mask & (1U << owner_idx)) != 0U &&
             (!device->queues || owner_idx >= device->queue_count ||
              __atomic_load_n(&device->queues[owner_idx].volcanic_completed_seq,
                              __ATOMIC_ACQUIRE) < owner_seq));
         if (already_busy) {
            next_busy = true;
         } else {
            bool skipped = false;
            const int poll_ret =
               pvr_volcanic_queue_seq_poll_ready_impl(device,
                                                      owner_idx,
                                                      owner_seq,
                                                      use_busy_cache,
                                                      acquire_id,
                                                      &skipped);
            if (poll_ret > 0) {
               rt_dataset->rt_datas[idx].inflight_queue_idx = UINT32_MAX;
               rt_dataset->rt_datas[idx].inflight_seq = 0ULL;
               pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
            } else if (poll_ret < 0) {
               rt_dataset->rt_datas[idx].inflight_queue_idx = UINT32_MAX;
               rt_dataset->rt_datas[idx].inflight_seq = 0ULL;
               pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
               mtx_unlock(&rt_dataset->volcanic_slot_mtx);
               pvr_volcanic_mark_unquiesced_loss(device);
               return vk_device_set_lost(&device->vk,
                                         "render-target slot fence error");
            } else {
               if (skipped && skipped_busy_out)
                  *skipped_busy_out = true;
               if (owner_idx < 32U)
                  local_busy_mask |= (1U << owner_idx);
               next_busy = true;
            }
         }
      }
   }

   if (!next_busy) {
      const bool other_cov =
         pvr_volcanic_rt_other_slot_covered_locked(rt_dataset,
                                                   idx,
                                                   wait_sync_seq);
      if (require_other_covered && !other_cov) {
         mtx_unlock(&rt_dataset->volcanic_slot_mtx);
         if (polled_busy_mask_inout)
            *polled_busy_mask_inout = local_busy_mask;
         if (uncovered_ready_out)
            *uncovered_ready_out = true;
         return VK_SUCCESS;
      }
      const uint32_t claimed = pvr_volcanic_rt_slot_claim_locked(rt_dataset);
      *slot_idx_out = claimed;
      if (other_slot_covered_out)
         *other_slot_covered_out = other_cov;
      mtx_unlock(&rt_dataset->volcanic_slot_mtx);
      if (polled_busy_mask_inout)
         *polled_busy_mask_inout = local_busy_mask;
      *acquired_out = true;
      return VK_SUCCESS;
   }

   if (all_busy_out) {
      if (next_is_unfenced) {
         /* pvr_volcanic_rt_slot_acquire() waits on rt_data_idx; avoid entering
          * it while rt_data_idx points to an unfenced interior slot.
          */
         *all_busy_out = true;
         mtx_unlock(&rt_dataset->volcanic_slot_mtx);
         if (polled_busy_mask_inout)
            *polled_busy_mask_inout = local_busy_mask;
         return VK_SUCCESS;
      }
      bool all_busy = true;
      for (uint32_t k = 1U; k < num_slots; k++) {
         const uint32_t other = (idx + k) % num_slots;
         if (rt_dataset->rt_datas[other].slot_busy)
            continue;
         if (rt_dataset->rt_datas[other].inflight_sync_fd >= 0) {
            const int poll_ret = pvr_sync_fd_poll_ready(
               rt_dataset->rt_datas[other].inflight_sync_fd);
            if (poll_ret > 0) {
               close(rt_dataset->rt_datas[other].inflight_sync_fd);
               rt_dataset->rt_datas[other].inflight_sync_fd = -1;
               all_busy = false;
               break;
            } else if (poll_ret < 0) {
               close(rt_dataset->rt_datas[other].inflight_sync_fd);
               rt_dataset->rt_datas[other].inflight_sync_fd = -1;
               mtx_unlock(&rt_dataset->volcanic_slot_mtx);
               pvr_volcanic_mark_unquiesced_loss(device);
               return vk_device_set_lost(&device->vk,
                                         "render-target slot fence error");
            }
            continue;
         } else if (rt_dataset->rt_datas[other].inflight_seq > 0ULL) {
            const uint32_t owner_idx =
               rt_dataset->rt_datas[other].inflight_queue_idx;
            const uint64_t owner_seq = rt_dataset->rt_datas[other].inflight_seq;
            if (pvr_volcanic_queue_seq_is_unfenced(device,
                                                   owner_idx,
                                                   owner_seq)) {
               continue;
            }
            if (owner_idx < 32U &&
                (local_busy_mask & (1U << owner_idx)) != 0U &&
                (!device->queues || owner_idx >= device->queue_count ||
                 __atomic_load_n(
                    &device->queues[owner_idx].volcanic_completed_seq,
                    __ATOMIC_ACQUIRE) < owner_seq)) {
               continue;
            }
            bool skipped = false;
            const int poll_ret =
               pvr_volcanic_queue_seq_poll_ready_impl(device,
                                                      owner_idx,
                                                      owner_seq,
                                                      use_busy_cache,
                                                      acquire_id,
                                                      &skipped);
            if (poll_ret > 0) {
               rt_dataset->rt_datas[other].inflight_queue_idx = UINT32_MAX;
               rt_dataset->rt_datas[other].inflight_seq = 0ULL;
               all_busy = false;
               break;
            } else if (poll_ret < 0) {
               rt_dataset->rt_datas[other].inflight_queue_idx = UINT32_MAX;
               rt_dataset->rt_datas[other].inflight_seq = 0ULL;
               mtx_unlock(&rt_dataset->volcanic_slot_mtx);
               pvr_volcanic_mark_unquiesced_loss(device);
               return vk_device_set_lost(&device->vk,
                                         "render-target slot fence error");
            }
            if (skipped && skipped_busy_out)
               *skipped_busy_out = true;
            if (owner_idx < 32U)
               local_busy_mask |= (1U << owner_idx);
            continue;
         }
         all_busy = false;
         break;
      }
      *all_busy_out = all_busy;
   }

   mtx_unlock(&rt_dataset->volcanic_slot_mtx);
   if (polled_busy_mask_inout)
      *polled_busy_mask_inout = local_busy_mask;
   return VK_SUCCESS;
}

/* The cache lock serializes scans and keeps the datasets in cache order.
 * Hold their slot locks across the nonblocking poll: a concurrent primary
 * acquisition could otherwise close and reuse a descriptor. Never wait for
 * a fence with these locks held.
 */
static VkResult
pvr_volcanic_rt_try_overflow_locked(struct pvr_queue *queue,
                                    uint32_t *candidates,
                                    uint32_t count,
                                    uint32_t polled_busy_mask,
                                    bool use_busy_cache,
                                    uint64_t acquire_id,
                                    bool *skipped_busy_out,
                                    bool *skipped_hint_out,
                                    uint32_t *slot_idx_out,
                                    uint32_t *hit_idx_out,
                                    uint64_t wait_sync_seq,
                                    bool *other_slot_covered_out,
                                    bool prefer_covered,
                                    bool covered_only)
{
   struct pvr_device *device = queue->device;
   struct pvr_volcanic_rt_cache_entry *cache = device->volcanic_rt_cache.entries;
   uint64_t *const hints = device->volcanic_rt_cache.hints;
   struct pvr_queue *const queues = device->queues;
   const uint32_t queue_count = device->queue_count;
   struct pollfd fds[PVR_VOLCANIC_RT_CACHE_MAX];
   uint32_t cached_q = UINT32_MAX;
   uint64_t cached_completed = 0ULL;
   uint32_t locked = 0;
   uint32_t first = UINT32_MAX;
   uint32_t uncovered_first = UINT32_MAX;
   bool fence_error = false;
   const bool allow_hints =
      use_busy_cache && !p_atomic_read(&device->volcanic_unquiesced_loss);

   *hit_idx_out = UINT32_MAX;

   for (uint32_t i = 0; i < count; i++) {
      const uint32_t packed = candidates[i];
      const uint32_t entry = packed >> 8;
      const uint32_t h = packed & 0xffU;

      if (allow_hints) {
         const uint64_t hint =
            (h < PVR_VOLCANIC_RT_CACHE_MAX)
               ? __atomic_load_n(&hints[h], __ATOMIC_RELAXED)
               : __atomic_load_n(
                    pvr_volcanic_rt_hint_ptr(cache[entry].rt_dataset),
                    __ATOMIC_RELAXED);
         const uint64_t hstate = hint & 3ULL;
         if (hstate == PVR_RT_NEXT_HINT_BUSY) {
            if (skipped_hint_out)
               *skipped_hint_out = true;
            continue;
         }
         if (hstate == PVR_RT_NEXT_HINT_SEQ) {
            const uint32_t hq = (uint32_t)((hint >> 2) & 0x1fU);
            const uint64_t hseq = hint >> 7;
            if (hq < 31U && hseq > 0ULL && queues && hq < queue_count) {
               if (cached_q != hq) {
                  cached_completed = __atomic_load_n(
                     &queues[hq].volcanic_completed_seq,
                     __ATOMIC_ACQUIRE);
                  cached_q = hq;
               }
               if (cached_completed < hseq) {
                  if (hseq > __atomic_load_n(&queues[hq].volcanic_wait_sync_seq,
                                             __ATOMIC_ACQUIRE)) {
                     if (skipped_hint_out)
                        *skipped_hint_out = true;
                     continue;
                  }
                  if ((polled_busy_mask & (1U << hq)) != 0U) {
                     if (skipped_hint_out)
                        *skipped_hint_out = true;
                     continue;
                  }
                  if (pvr_volcanic_busy_ckpt_lookup(&queues[hq],
                                                    hseq,
                                                    cached_completed,
                                                    acquire_id)) {
                     if (skipped_busy_out)
                        *skipped_busy_out = true;
                     polled_busy_mask |= (1U << hq);
                     continue;
                  }
               }
            }
         }
      }

      struct pvr_rt_dataset *rt = cache[entry].rt_dataset;
      mtx_lock(&rt->volcanic_slot_mtx);
      const uint32_t idx = rt->rt_data_idx;
      if (rt->rt_datas[idx].slot_busy) {
         mtx_unlock(&rt->volcanic_slot_mtx);
         continue;
      }
      if (covered_only &&
          (rt->rt_datas[idx].inflight_sync_fd >= 0 ||
           !pvr_volcanic_rt_other_slot_covered_locked(rt, idx, wait_sync_seq))) {
         mtx_unlock(&rt->volcanic_slot_mtx);
         continue;
      }

      if (rt->rt_datas[idx].inflight_sync_fd < 0 &&
          rt->rt_datas[idx].inflight_seq > 0ULL) {
         const uint32_t owner_idx = rt->rt_datas[idx].inflight_queue_idx;
         const uint64_t owner_seq = rt->rt_datas[idx].inflight_seq;
         if (pvr_volcanic_queue_seq_is_unfenced(device, owner_idx, owner_seq)) {
            mtx_unlock(&rt->volcanic_slot_mtx);
            continue;
         }
         if (owner_idx < 32U &&
             (polled_busy_mask & (1U << owner_idx)) != 0U &&
             (!device->queues || owner_idx >= device->queue_count ||
              __atomic_load_n(&device->queues[owner_idx].volcanic_completed_seq,
                              __ATOMIC_ACQUIRE) < owner_seq)) {
            mtx_unlock(&rt->volcanic_slot_mtx);
            continue;
         }
         bool skipped = false;
         const int poll_ret =
            pvr_volcanic_queue_seq_poll_ready_impl(device,
                                                   owner_idx,
                                                   owner_seq,
                                                   use_busy_cache,
                                                   acquire_id,
                                                   &skipped);
         if (poll_ret > 0) {
            rt->rt_datas[idx].inflight_queue_idx = UINT32_MAX;
            rt->rt_datas[idx].inflight_seq = 0ULL;
            pvr_volcanic_rt_update_next_hint_locked(rt);
         } else if (poll_ret < 0) {
            rt->rt_datas[idx].inflight_queue_idx = UINT32_MAX;
            rt->rt_datas[idx].inflight_seq = 0ULL;
            pvr_volcanic_rt_update_next_hint_locked(rt);
            mtx_unlock(&rt->volcanic_slot_mtx);
            fence_error = true;
            goto out;
         } else {
            if (skipped && skipped_busy_out)
               *skipped_busy_out = true;
            if (owner_idx < 32U)
               polled_busy_mask |= (1U << owner_idx);
            mtx_unlock(&rt->volcanic_slot_mtx);
            continue;
         }
      }

      /* Compact in place, stopping at the first unfenced slot. */
      const uint32_t n = locked++;
      candidates[n] = entry;
      fds[n] = (struct pollfd){
         .fd = rt->rt_datas[idx].inflight_sync_fd,
         .events = POLLIN,
      };
      if (fds[n].fd < 0) {
         const bool other_cov =
            pvr_volcanic_rt_other_slot_covered_locked(rt, idx, wait_sync_seq);
         if (!prefer_covered || other_cov) {
            first = n;
            break;
         }
         if (uncovered_first == UINT32_MAX)
            uncovered_first = n;
         fds[n].events = 0;
      }
   }

   VkResult res = pvr_volcanic_queue_check_wait_interrupt(queue);
   if (res != VK_SUCCESS)
      goto out;

   const uint32_t pending = MIN2(first, locked);
   int ret = pending ? poll(fds, pending, 0) : 0;
   /* As in pvr_sync_fd_poll_ready(), transient errors mean not ready. */
   if (ret < 0 && errno != EINTR && errno != EAGAIN) {
      pvr_sync_fd_log_error(-1, "poll errno", errno, strerror(errno));
      fence_error = true;
      goto out;
   }

   /* Retire every reported fence, but only claim the first available slot. */
   for (uint32_t i = 0; ret > 0 && i < pending; i++) {
      if (fds[i].fd < 0 || !fds[i].revents)
         continue;

      struct pvr_rt_dataset *rt = cache[candidates[i]].rt_dataset;
      fence_error = pvr_sync_fd_check_revents(fds[i].fd, fds[i].revents) < 0;
      close(fds[i].fd);
      rt->rt_datas[rt->rt_data_idx].inflight_sync_fd = -1;
      const uint64_t retired_hint = pvr_volcanic_rt_update_next_hint_locked(rt);
      if (fence_error)
         goto out;
      if (i > first)
         pvr_volcanic_rt_note_free_cursor(rt, retired_hint);
      first = MIN2(first, i);
      ret--;
   }

   if (first == UINT32_MAX)
      first = uncovered_first;

   if (first != UINT32_MAX) {
      *hit_idx_out = candidates[first];
      struct pvr_rt_dataset *chosen = cache[*hit_idx_out].rt_dataset;
      const uint32_t claimed = pvr_volcanic_rt_slot_claim_locked(chosen);
      *slot_idx_out = claimed;
      if (other_slot_covered_out) {
         *other_slot_covered_out =
            pvr_volcanic_rt_other_slot_covered_locked(chosen,
                                                      claimed,
                                                      wait_sync_seq);
      }
   }

out:
   for (uint32_t i = 0; i < locked; i++)
      mtx_unlock(&cache[candidates[i]].rt_dataset->volcanic_slot_mtx);
   if (fence_error) {
      pvr_volcanic_mark_unquiesced_loss(device);
      return vk_device_set_lost(&device->vk, "render-target slot fence error");
   }
   return res;
}

/* Only probe unrelated fences if a cache miss actually needs eviction. */
static uint32_t
pvr_volcanic_rt_find_victim_locked(struct pvr_device *device,
                                   const struct pvr_rt_dataset *primary)
{
   const struct pvr_volcanic_rt_cache_entry *cache =
      device->volcanic_rt_cache.entries;

   for (uint32_t i = 0; i < device->volcanic_rt_cache.count; i++) {
      if (cache[i].width == primary->width && cache[i].height == primary->height &&
          cache[i].samples == primary->samples && cache[i].layers == primary->layers)
         continue;
      if (pvr_volcanic_rt_dataset_is_idle(cache[i].rt_dataset))
         return i;
   }
   return UINT32_MAX;
}

/* When primary and all matching overflow datasets are busy, wait on the
 * dataset whose next round-robin slot has the lowest inflight_seq (on the
 * same owner queue) rather than blindly blocking on a recently-kicked
 * primary slot. Takes a borrowed ref when returning an overflow dataset.
 */
static struct pvr_rt_dataset *
pvr_volcanic_rt_select_wait_victim(struct pvr_device *device,
                                   struct pvr_rt_dataset *primary_rt,
                                   bool *borrowed_ref_out)
{
   struct pvr_volcanic_rt_cache_entry *cache =
      device->volcanic_rt_cache.entries;
   const uint32_t width = primary_rt->width;
   const uint32_t height = primary_rt->height;
   const uint32_t samples = primary_rt->samples;
   const uint32_t layers = primary_rt->layers;
   struct pvr_rt_dataset *best_rt = primary_rt;
   uint32_t best_owner_idx = UINT32_MAX;
   uint64_t best_seq = UINT64_MAX;
   bool best_found = false;

   *borrowed_ref_out = false;

   simple_mtx_lock(&device->volcanic_rt_cache.mtx);

   mtx_lock(&primary_rt->volcanic_slot_mtx);
   const uint32_t prim_idx = primary_rt->rt_data_idx;
   if (!primary_rt->rt_datas[prim_idx].slot_busy &&
       primary_rt->rt_datas[prim_idx].inflight_sync_fd < 0) {
      best_owner_idx = primary_rt->rt_datas[prim_idx].inflight_queue_idx;
      best_seq = primary_rt->rt_datas[prim_idx].inflight_seq;
      best_found = true;
   }
   mtx_unlock(&primary_rt->volcanic_slot_mtx);

   if (!(best_found && best_seq == 0ULL)) {
      for (uint32_t i = 0U; i < device->volcanic_rt_cache.count; i++) {
         struct pvr_rt_dataset *rt = cache[i].rt_dataset;
         if (cache[i].width != width || cache[i].height != height ||
             cache[i].samples != samples || cache[i].layers != layers ||
             rt == primary_rt) {
            continue;
         }

         mtx_lock(&rt->volcanic_slot_mtx);
         const uint32_t idx = rt->rt_data_idx;
         const bool busy = rt->rt_datas[idx].slot_busy;
         const int fd = rt->rt_datas[idx].inflight_sync_fd;
         const uint32_t owner_idx = rt->rt_datas[idx].inflight_queue_idx;
         const uint64_t owner_seq = rt->rt_datas[idx].inflight_seq;
         mtx_unlock(&rt->volcanic_slot_mtx);

         if (busy || fd >= 0)
            continue;
         if (owner_seq == 0ULL) {
            best_rt = rt;
            best_owner_idx = owner_idx;
            best_seq = 0ULL;
            best_found = true;
            break;
         }
         if (!best_found ||
             (owner_idx == best_owner_idx && owner_seq < best_seq)) {
            best_rt = rt;
            best_owner_idx = owner_idx;
            best_seq = owner_seq;
            best_found = true;
         }
      }
   }

   if (best_rt != primary_rt) {
      p_atomic_inc(&best_rt->ref_count);
      *borrowed_ref_out = true;
   }
   simple_mtx_unlock(&device->volcanic_rt_cache.mtx);

   return best_rt;
}

static uint32_t
pvr_volcanic_rt_collect_overflow_locked(struct pvr_device *device,
                                        struct pvr_rt_dataset *primary_rt,
                                        uint32_t *candidates,
                                        bool move_mru_first)
{
   struct pvr_volcanic_rt_cache_entry *cache =
      &device->volcanic_rt_cache.entries[0];
   struct pvr_rt_dataset *const *hint_owners =
      device->volcanic_rt_cache.hint_owners;
   const uint32_t width = primary_rt->width;
   const uint32_t height = primary_rt->height;
   const uint32_t samples = primary_rt->samples;
   const uint32_t layers = primary_rt->layers;
   uint32_t mru_hint = UINT32_MAX;
   uint32_t mru_pos = 0U;
   uint32_t overflow_count = 0U;

   if (move_mru_first) {
      mru_hint =
         __atomic_load_n(&primary_rt->volcanic_last_ovf_hint_idx,
                         __ATOMIC_RELAXED);
      if (mru_hint >= PVR_VOLCANIC_RT_CACHE_MAX) {
         mru_hint =
            __atomic_load_n(&device->volcanic_rt_cache.hint_mru_cursor,
                            __ATOMIC_RELAXED);
      }
   }

   for (uint32_t i = 0U; i < device->volcanic_rt_cache.count; i++) {
      struct pvr_rt_dataset *rt = cache[i].rt_dataset;
      if (cache[i].width == width && cache[i].height == height &&
          cache[i].samples == samples && cache[i].layers == layers &&
          rt != primary_rt) {
         uint8_t h = cache[i].hint_idx;
         if (unlikely(h >= PVR_VOLCANIC_RT_CACHE_MAX ||
                      __atomic_load_n(&hint_owners[h], __ATOMIC_RELAXED) != rt)) {
            h = rt->volcanic_hint_idx;
            cache[i].hint_idx = h;
         }
         if (move_mru_first && h == mru_hint)
            mru_pos = overflow_count;
         candidates[overflow_count++] = (i << 8) | (uint32_t)h;
      }
   }
   if (move_mru_first && mru_pos > 0U) {
      const uint32_t tmp = candidates[0];
      candidates[0] = candidates[mru_pos];
      candidates[mru_pos] = tmp;
   }
   return overflow_count;
}

static VkResult
pvr_volcanic_rt_acquire_with_overflow(struct pvr_queue *queue,
                                      struct pvr_rt_dataset *primary_rt,
                                      struct pvr_rt_dataset **active_rt_out,
                                      uint32_t *slot_idx_out,
                                      bool *borrowed_ref_out,
                                      uint64_t wait_sync_seq,
                                      bool prefer_covered,
                                      bool *other_slot_covered_valid_out,
                                      bool *other_slot_covered_out)
{
   struct pvr_device *device = queue->device;
   bool acquired = false;
   bool all_busy = false;
   bool primary_uncovered_ready = false;
   uint32_t polled_busy_mask = 0U;
   bool skipped_busy = false;
   bool skipped_hint = false;
   uint64_t acquire_id = ++pvr_volcanic_rt_acquire_id;
   if (unlikely(acquire_id == 0ULL))
      acquire_id = ++pvr_volcanic_rt_acquire_id;

   *active_rt_out = primary_rt;
   *borrowed_ref_out = false;
   if (other_slot_covered_valid_out)
      *other_slot_covered_valid_out = false;

   /* Fast path: next primary HWRTData slot is free (and covered when
    * frag-signal elision is active).
    */
   VkResult res = pvr_volcanic_rt_slot_try_acquire(queue,
                                                   primary_rt,
                                                   slot_idx_out,
                                                   &acquired,
                                                   &all_busy,
                                                   &polled_busy_mask,
                                                   true,
                                                   acquire_id,
                                                   &skipped_busy,
                                                   wait_sync_seq,
                                                   other_slot_covered_out,
                                                   prefer_covered,
                                                   &primary_uncovered_ready);
   if (res != VK_SUCCESS || acquired) {
      if (res == VK_SUCCESS && acquired && other_slot_covered_valid_out &&
          other_slot_covered_out)
         *other_slot_covered_valid_out = true;
      return res;
   }

   /* Primary slot is free, but its sibling slot is unfenced/busy (so claiming
    * it would force a sync_file export). Check already-cached overflow datasets
    * for a ready covered slot first without allocating new datasets.
    */
   if (primary_uncovered_ready) {
      struct pvr_volcanic_rt_cache_entry *cache =
         &device->volcanic_rt_cache.entries[0];
      uint32_t candidates[PVR_VOLCANIC_RT_CACHE_MAX];
      simple_mtx_lock(&device->volcanic_rt_cache.mtx);
      const uint32_t overflow_count =
         pvr_volcanic_rt_collect_overflow_locked(device, primary_rt,
                                                 candidates, true);
      if (overflow_count > 0U) {
         uint32_t hit = UINT32_MAX;
         res = pvr_volcanic_rt_try_overflow_locked(queue,
                                                   candidates,
                                                   overflow_count,
                                                   polled_busy_mask,
                                                   true,
                                                   acquire_id,
                                                   NULL,
                                                   NULL,
                                                   slot_idx_out,
                                                   &hit,
                                                   wait_sync_seq,
                                                   other_slot_covered_out,
                                                   true,
                                                   true);
         if (res != VK_SUCCESS) {
            simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
            return res;
         }
         if (hit != UINT32_MAX) {
            const uint8_t hit_hint = cache[hit].hint_idx;
            p_atomic_inc(&cache[hit].rt_dataset->ref_count);
            *active_rt_out = cache[hit].rt_dataset;
            __atomic_store_n(&primary_rt->volcanic_last_ovf_hint_idx,
                             hit_hint,
                             __ATOMIC_RELAXED);
            pvr_volcanic_rt_cache_promote_mru_locked(device, hit);
            *borrowed_ref_out = true;
            if (other_slot_covered_valid_out && other_slot_covered_out)
               *other_slot_covered_valid_out = true;
            simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
            return VK_SUCCESS;
         }
      }
      simple_mtx_unlock(&device->volcanic_rt_cache.mtx);

      res = pvr_volcanic_rt_slot_try_acquire(queue,
                                             primary_rt,
                                             slot_idx_out,
                                             &acquired,
                                             &all_busy,
                                             &polled_busy_mask,
                                             true,
                                             acquire_id,
                                             &skipped_busy,
                                             wait_sync_seq,
                                             other_slot_covered_out,
                                             false,
                                             NULL);
      if (res != VK_SUCCESS || acquired) {
         if (res == VK_SUCCESS && acquired && other_slot_covered_valid_out &&
             other_slot_covered_out)
            *other_slot_covered_valid_out = true;
         return res;
      }
   }

   /* Only spill to an overflow dataset when all primary slots are saturated;
    * if a single slot is busy/pending while another is idle, wait directly on
    * the primary slot to preserve round-robin ordering and fail-closed fence
    * checks.
    */
   if (!all_busy)
      return pvr_volcanic_rt_slot_acquire(queue, primary_rt, slot_idx_out);

   /* Both slots of the primary dataset are busy/in-flight. Reuse or lazily
    * allocate a matching overflow dataset from volcanic_rt_cache so back-to-back
    * passes targeting the same framebuffer geometry stay pipelined without CPU
    * stalls.
    */
   const uint32_t width = primary_rt->width;
   const uint32_t height = primary_rt->height;
   const uint32_t samples = primary_rt->samples;
   const uint32_t layers = primary_rt->layers;
   struct pvr_volcanic_rt_cache_entry *cache =
      &device->volcanic_rt_cache.entries[0];

   uint32_t candidates[PVR_VOLCANIC_RT_CACHE_MAX];
   simple_mtx_lock(&device->volcanic_rt_cache.mtx);
   uint32_t overflow_count =
      pvr_volcanic_rt_collect_overflow_locked(device, primary_rt,
                                              candidates, true);

   uint32_t hit;
   res = pvr_volcanic_rt_try_overflow_locked(queue,
                                             candidates,
                                             overflow_count,
                                             polled_busy_mask,
                                             true,
                                             acquire_id,
                                             &skipped_busy,
                                             &skipped_hint,
                                             slot_idx_out,
                                             &hit,
                                             wait_sync_seq,
                                             other_slot_covered_out,
                                             prefer_covered,
                                             false);
   if (res != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
      return res;
   }
   if (hit != UINT32_MAX) {
      const uint8_t hit_hint = cache[hit].hint_idx;
      p_atomic_inc(&cache[hit].rt_dataset->ref_count);
      *active_rt_out = cache[hit].rt_dataset;
      __atomic_store_n(&primary_rt->volcanic_last_ovf_hint_idx,
                       hit_hint,
                       __ATOMIC_RELAXED);
      pvr_volcanic_rt_cache_promote_mru_locked(device, hit);
      *borrowed_ref_out = true;
      if (other_slot_covered_valid_out && other_slot_covered_out)
         *other_slot_covered_valid_out = true;
      simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
      return VK_SUCCESS;
   }

   bool can_grow =
      width > 0U && height > 0U && samples > 0U && layers > 0U &&
      overflow_count < PVR_VOLCANIC_RT_OVERFLOW_MAX_PER_KEY &&
      !p_atomic_read(&device->volcanic_unquiesced_loss) &&
      !device->ws->compute_teardown_unquiesced &&
      (device->volcanic_rt_cache.count < PVR_VOLCANIC_RT_CACHE_MAX ||
       pvr_volcanic_rt_find_victim_locked(device, primary_rt) != UINT32_MAX);
   simple_mtx_unlock(&device->volcanic_rt_cache.mtx);

   /* Before allocating a new overflow dataset, re-check uncached if any slot
    * was skipped due to the busy-checkpoint cache or lock-free hint so VRAM
    * never grows and fence errors surface immediately.
    */
   if (can_grow && (skipped_busy || skipped_hint)) {
      if (skipped_busy) {
         polled_busy_mask = 0U;
         res = pvr_volcanic_rt_slot_try_acquire(queue,
                                                primary_rt,
                                                slot_idx_out,
                                                &acquired,
                                                &all_busy,
                                                &polled_busy_mask,
                                                false,
                                                0ULL,
                                                NULL,
                                                wait_sync_seq,
                                                other_slot_covered_out,
                                                false,
                                                NULL);
         if (res != VK_SUCCESS || acquired) {
            if (res == VK_SUCCESS && acquired && other_slot_covered_valid_out &&
                other_slot_covered_out)
               *other_slot_covered_valid_out = true;
            return res;
         }
         if (!all_busy)
            return pvr_volcanic_rt_slot_acquire(queue, primary_rt, slot_idx_out);
      }

      simple_mtx_lock(&device->volcanic_rt_cache.mtx);
      overflow_count =
         pvr_volcanic_rt_collect_overflow_locked(device, primary_rt,
                                                 candidates, false);
      res = pvr_volcanic_rt_try_overflow_locked(queue,
                                                candidates,
                                                overflow_count,
                                                polled_busy_mask,
                                                false,
                                                0ULL,
                                                NULL,
                                                NULL,
                                                slot_idx_out,
                                                &hit,
                                                wait_sync_seq,
                                                other_slot_covered_out,
                                                prefer_covered,
                                                false);
      if (res != VK_SUCCESS) {
         simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
         return res;
      }
      if (hit != UINT32_MAX) {
         const uint8_t hit_hint = cache[hit].hint_idx;
         p_atomic_inc(&cache[hit].rt_dataset->ref_count);
         *active_rt_out = cache[hit].rt_dataset;
         __atomic_store_n(&primary_rt->volcanic_last_ovf_hint_idx,
                          hit_hint,
                          __ATOMIC_RELAXED);
         pvr_volcanic_rt_cache_promote_mru_locked(device, hit);
         *borrowed_ref_out = true;
         if (other_slot_covered_valid_out && other_slot_covered_out)
            *other_slot_covered_valid_out = true;
         simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
         return VK_SUCCESS;
      }
      can_grow =
         width > 0U && height > 0U && samples > 0U && layers > 0U &&
         overflow_count < PVR_VOLCANIC_RT_OVERFLOW_MAX_PER_KEY &&
         !p_atomic_read(&device->volcanic_unquiesced_loss) &&
         !device->ws->compute_teardown_unquiesced &&
         (device->volcanic_rt_cache.count < PVR_VOLCANIC_RT_CACHE_MAX ||
          pvr_volcanic_rt_find_victim_locked(device, primary_rt) != UINT32_MAX);
      simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
   }

   if (can_grow) {
      struct pvr_rt_dataset *new_rt = NULL;
      VkResult create_res = pvr_volcanic_render_target_dataset_create(device,
                                                                      width,
                                                                      height,
                                                                      samples,
                                                                      layers,
                                                                      &new_rt);
      if (create_res == VK_SUCCESS && new_rt) {
         struct pvr_rt_dataset *evicted = NULL;
         bool inserted = false;

         simple_mtx_lock(&device->volcanic_rt_cache.mtx);
         overflow_count = 0U;
         for (uint32_t i = 0U; i < device->volcanic_rt_cache.count; i++) {
            if (cache[i].width == width && cache[i].height == height &&
                cache[i].samples == samples && cache[i].layers == layers &&
                cache[i].rt_dataset != primary_rt) {
               overflow_count++;
            }
         }
         if (overflow_count < PVR_VOLCANIC_RT_OVERFLOW_MAX_PER_KEY &&
             !p_atomic_read(&device->volcanic_unquiesced_loss) &&
             !device->ws->compute_teardown_unquiesced) {
            if (device->volcanic_rt_cache.count >= PVR_VOLCANIC_RT_CACHE_MAX) {
               const uint32_t i =
                  pvr_volcanic_rt_find_victim_locked(device, primary_rt);
               if (i != UINT32_MAX) {
                  evicted = cache[i].rt_dataset;
                  if (i + 1U < device->volcanic_rt_cache.count) {
                     memmove(&cache[i],
                             &cache[i + 1U],
                             (device->volcanic_rt_cache.count - 1U - i) *
                                sizeof(cache[0]));
                  }
                  device->volcanic_rt_cache.count--;
               }
            }
            if (device->volcanic_rt_cache.count < PVR_VOLCANIC_RT_CACHE_MAX) {
               const uint32_t idx = device->volcanic_rt_cache.count++;
               cache[idx].rt_dataset = new_rt;
               p_atomic_inc(&new_rt->ref_count);
               cache[idx].width = width;
               cache[idx].height = height;
               cache[idx].samples = samples;
               cache[idx].layers = layers;
               cache[idx].hint_idx = new_rt->volcanic_hint_idx;
               inserted = true;
               res = pvr_volcanic_rt_slot_try_acquire(queue,
                                                      new_rt,
                                                      slot_idx_out,
                                                      &acquired,
                                                      NULL,
                                                      NULL,
                                                      false,
                                                      0ULL,
                                                      NULL,
                                                      wait_sync_seq,
                                                      other_slot_covered_out,
                                                      false,
                                                      NULL);
            }
         }
         simple_mtx_unlock(&device->volcanic_rt_cache.mtx);

         if (evicted)
            pvr_volcanic_render_target_dataset_destroy(evicted);

         if (inserted) {
            if (res == VK_SUCCESS && acquired) {
               __atomic_store_n(&primary_rt->volcanic_last_ovf_hint_idx,
                                new_rt->volcanic_hint_idx,
                                __ATOMIC_RELAXED);
               *active_rt_out = new_rt;
               *borrowed_ref_out = true;
               if (other_slot_covered_valid_out && other_slot_covered_out)
                  *other_slot_covered_valid_out = true;
               return VK_SUCCESS;
            }
            pvr_volcanic_render_target_dataset_destroy(new_rt);
            if (res != VK_SUCCESS)
               return res;
         } else {
            pvr_volcanic_render_target_dataset_destroy(new_rt);
         }
      }
   }

   /* All primary and overflow slots are busy: wait on the dataset whose next
    * slot has the lowest inflight_seq on its owner queue.
    */
   bool victim_borrowed = false;
   struct pvr_rt_dataset *victim_rt =
      pvr_volcanic_rt_select_wait_victim(device, primary_rt, &victim_borrowed);
   res = pvr_volcanic_rt_slot_acquire(queue, victim_rt, slot_idx_out);
   if (res == VK_SUCCESS) {
      *active_rt_out = victim_rt;
      *borrowed_ref_out = victim_borrowed;
      return VK_SUCCESS;
   }
   if (victim_borrowed)
      pvr_volcanic_render_target_dataset_destroy(victim_rt);
   return res;
}

static void
pvr_volcanic_rt_slot_release_seq(struct pvr_rt_dataset *rt_dataset,
                                 uint32_t slot_idx,
                                 uint32_t queue_idx,
                                 uint64_t seq,
                                 int new_sync_fd)
{
   assert(rt_dataset->volcanic_slot_sync_init);
   assert(slot_idx < ARRAY_SIZE(rt_dataset->rt_datas));

   mtx_lock(&rt_dataset->volcanic_slot_mtx);
   if (rt_dataset->rt_datas[slot_idx].inflight_sync_fd >= 0)
      close(rt_dataset->rt_datas[slot_idx].inflight_sync_fd);
   rt_dataset->rt_datas[slot_idx].inflight_sync_fd = new_sync_fd;
   if (new_sync_fd >= 0) {
      rt_dataset->rt_datas[slot_idx].inflight_queue_idx = UINT32_MAX;
      rt_dataset->rt_datas[slot_idx].inflight_seq = 0ULL;
   } else {
      rt_dataset->rt_datas[slot_idx].inflight_queue_idx = queue_idx;
      rt_dataset->rt_datas[slot_idx].inflight_seq = seq;
   }
   rt_dataset->rt_datas[slot_idx].slot_busy = false;
   if (slot_idx == rt_dataset->rt_data_idx) {
      const uint64_t next_hint =
         pvr_volcanic_rt_update_next_hint_locked(rt_dataset);
      pvr_volcanic_rt_note_free_cursor(rt_dataset, next_hint);
   }
   if (rt_dataset->volcanic_slot_waiters > 0U)
      u_cnd_monotonic_broadcast(&rt_dataset->volcanic_slot_cnd);
   mtx_unlock(&rt_dataset->volcanic_slot_mtx);
}

static void
pvr_volcanic_rt_slot_release(struct pvr_rt_dataset *rt_dataset,
                             uint32_t slot_idx,
                             int new_sync_fd)
{
   pvr_volcanic_rt_slot_release_seq(rt_dataset,
                                    slot_idx,
                                    UINT32_MAX,
                                    0ULL,
                                    new_sync_fd);
}

static uint32_t
pvr_volcanic_encode_bgobjdepth(uint64_t isp_zlsctl, float depth)
{
   if (isp_zlsctl == 0ULL)
      return fui(depth);

   uint32_t zlsctl_val = (uint32_t)isp_zlsctl;
   const struct VOLCANIC_CR_ISP_ZLSCTL zlsctl =
      pvr_csb_unpack(&zlsctl_val, CR_ISP_ZLSCTL);
   const double clamped =
      isnan(depth) ? 0.0 : (double)CLAMP(depth, 0.0f, 1.0f);

   switch (zlsctl.zformat) {
   case VOLCANIC_CR_ZLS_FORMAT_D24S8:
      return (uint32_t)(clamped * 16777215.0 + 0.5);
   case VOLCANIC_CR_ZLS_FORMAT_U16:
      return (uint32_t)(clamped * 65535.0 + 0.5);
   case VOLCANIC_CR_ZLS_FORMAT_F32Z:
   case VOLCANIC_CR_ZLS_FORMAT_EXT:
   default:
      return fui(depth);
   }
}

/* Whether the next job after this one, other than application dispatches which
 * may overlap it, is a pre-pass that only needs its geometry to be done.
 */
static bool
pvr_volcanic_sub_cmd_precedes_indep_gs_pre_compute(
   const struct vk_queue_submit *submit,
   uint32_t cb_idx,
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (sub_cmd->has_xfb_writes)
      return false;

   bool saw_app_compute = false;
   const struct list_head *link = sub_cmd->link.next;
   while (true) {
      while (link == &cmd_buffer->sub_cmds) {
         if (!submit || cmd_buffer->geom_wait_frag_pending ||
             ++cb_idx >= submit->command_buffer_count)
            return false;
         cmd_buffer = container_of(submit->command_buffers[cb_idx],
                                   struct pvr_volcanic_cmd_buffer,
                                   vk);
         link = cmd_buffer->sub_cmds.next;
      }

      const struct pvr_volcanic_sub_cmd *next =
         list_entry(link, struct pvr_volcanic_sub_cmd, link);
      if (next->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
          !next->fbcdc_storage_skip &&
          next->draw_count == 0U && next->color_clear_mask == 0U &&
          !next->depth_clear && !next->stencil_clear &&
          next->indirect_draws.size == 0U &&
          next->pre_timestamp_ops.size == 0U &&
          next->post_timestamp_ops.size == 0U &&
          next->query_ops.size == 0U &&
          !next->geom_wait_frag &&
          !(next->wait_lanes & PVR_VOLCANIC_LANE_GFX) &&
          !(saw_app_compute && (next->wait_lanes & PVR_VOLCANIC_LANE_COMPUTE))) {
         link = link->next;
         continue;
      }
      if (next->type != PVR_SUB_CMD_TYPE_COMPUTE)
         return false;
      if (next->is_gs_pre_compute) {
         return (!next->geom_wait_frag || next->geom_wait_frag_defer_to_queue) &&
                !next->writes_external_bo &&
                !next->writes_imported_bo &&
                !pvr_csb_is_empty(&next->control_stream);
      }
      /* The pre-pass waits for these dispatches. */
      if (!pvr_volcanic_sub_cmd_is_app_compute(next) || next->wait_lanes)
         return false;
      saw_app_compute = true;
      link = link->next;
   }
}

/* Whether no later sub-command in this submit will run after this pass, so
 * preserving volcanic_geom_wait_sync lets the next submit's gs_pre_compute
 * overlap this pass's fragment work.
 */
static bool
pvr_volcanic_sub_cmd_is_submit_tail(
   const struct vk_queue_submit *submit,
   uint32_t cb_idx,
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (!submit || sub_cmd->has_xfb_writes ||
       sub_cmd->writes_external_bo || sub_cmd->writes_imported_bo ||
       sub_cmd->post_timestamp_ops.size != 0U || sub_cmd->query_ops.size != 0U)
      return false;

   bool saw_app_compute = false;
   const struct list_head *link = sub_cmd->link.next;
   while (true) {
      while (link == &cmd_buffer->sub_cmds) {
         if (cmd_buffer->geom_wait_frag_pending)
            return false;
         if (++cb_idx >= submit->command_buffer_count)
            return true;
         cmd_buffer = container_of(submit->command_buffers[cb_idx],
                                   struct pvr_volcanic_cmd_buffer,
                                   vk);
         link = cmd_buffer->sub_cmds.next;
      }

      const struct pvr_volcanic_sub_cmd *next =
         list_entry(link, struct pvr_volcanic_sub_cmd, link);
      if (next->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
          !next->fbcdc_storage_skip &&
          next->draw_count == 0U && next->color_clear_mask == 0U &&
          !next->depth_clear && !next->stencil_clear &&
          next->indirect_draws.size == 0U &&
          next->pre_timestamp_ops.size == 0U &&
          next->post_timestamp_ops.size == 0U &&
          next->query_ops.size == 0U &&
          !next->geom_wait_frag &&
          !(next->wait_lanes & PVR_VOLCANIC_LANE_GFX) &&
          !(saw_app_compute && (next->wait_lanes & PVR_VOLCANIC_LANE_COMPUTE))) {
         link = link->next;
         continue;
      }
      /* Overlapping app compute keeps volcanic_geom_wait_sync intact so the
       * next submit's gs_pre_compute can wait on (geom_wait_sync, compute_sync)
       * instead of falling back to the prior fragment fence.
       */
      if (next->type == PVR_SUB_CMD_TYPE_COMPUTE &&
          pvr_volcanic_sub_cmd_is_app_compute(next) &&
          !next->wait_lanes) {
         saw_app_compute = true;
         link = link->next;
         continue;
      }
      return false;
   }
}

static bool
pvr_volcanic_sub_cmd_is_kickable_gfx(
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   return sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
          !sub_cmd->fbcdc_storage_skip &&
          (sub_cmd->draw_count > 0U || sub_cmd->color_clear_mask != 0U ||
           sub_cmd->depth_clear || sub_cmd->stencil_clear);
}

static bool
pvr_volcanic_sub_cmd_can_elide_frag_signal(
   const struct pvr_device *device,
   const struct pvr_queue *queue,
   const struct vk_queue_submit *submit,
   uint32_t cb_idx,
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (!device->ws->features.volcanic_direct_kmd_info ||
       PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM) ||
       device->queue_count != 1U ||
       p_atomic_read(&((struct pvr_device *)device)->volcanic_unquiesced_loss) ||
       !queue->volcanic_wait_sync || queue->volcanic_gfx_sync ||
       !queue->volcanic_wait_sync_is_frag_only)
      return false;

   if (sub_cmd->writes_external_bo ||
       sub_cmd->writes_imported_bo ||
       sub_cmd->has_xfb_writes ||
       sub_cmd->post_timestamp_ops.size != 0U ||
       sub_cmd->query_ops.size != 0U)
      return false;

   const struct pvr_volcanic_sub_cmd *next = NULL;
   if (sub_cmd->link.next != &cmd_buffer->sub_cmds) {
      next = list_entry(sub_cmd->link.next, struct pvr_volcanic_sub_cmd, link);
   } else {
      /* Crossing a command buffer boundary inside the same vkQueueSubmit.
       * Fail closed if a pending geometry-wait-frag barrier would clear
       * geom_wait_sync before the next command buffer starts.
       */
      if (cmd_buffer->geom_wait_frag_pending)
         return false;

      for (uint32_t next_cb_idx = cb_idx + 1U;
           next_cb_idx < submit->command_buffer_count;
           next_cb_idx++) {
         const struct pvr_volcanic_cmd_buffer *next_cb =
            container_of(submit->command_buffers[next_cb_idx],
                         struct pvr_volcanic_cmd_buffer,
                         vk);
         if (!list_is_empty(&next_cb->sub_cmds)) {
            next = list_first_entry(&next_cb->sub_cmds,
                                    struct pvr_volcanic_sub_cmd,
                                    link);
            break;
         }
         if (next_cb->geom_wait_frag_pending)
            return false;
      }
      if (!next) {
         /* True cross-submit elision: allow the final pure-graphics kick of
          * an unfenced vkQueueSubmit (no fence, no signal semaphores) to elide
          * signal_sync_frag when the render context can materialize a timeline
          * barrier at any subsequent non-graphics or wait boundary.
          */
         const struct pvr_volcanic_render_ctx *render_ctx =
            (const struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
         if (submit->signal_count != 0U ||
             queue->volcanic_saw_gs_pre_compute ||
             !render_ctx || !render_ctx->ws_ctx ||
             !render_ctx->ws_ctx->export_timeline_frag)
            return false;

         /* Use a 2x checkpoint stride window for cross-submit elision so
          * pre-recorded multi-submit bursts do not emit mid-burst frag
          * sync_file exports in lockstep with volcanic_rt_ckpt promotion
          * (which saturates the 8-entry checkpoint ring and stalls backend).
          */
         const uint64_t next_seq =
            __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_RELAXED) + 1ULL;
         const uint64_t wait_sync_seq =
            __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE);
         return next_seq > wait_sync_seq &&
                (next_seq - wait_sync_seq) < (2U * PVR_VOLCANIC_RT_CKPT_STRIDE);
      }
   }

   if (next->type != PVR_SUB_CMD_TYPE_GRAPHICS ||
       next->geom_wait_frag ||
       (next->wait_lanes & PVR_VOLCANIC_LANE_COMPUTE) != 0U ||
       next->has_xfb_writes ||
       next->writes_external_bo ||
       next->writes_imported_bo ||
       next->pre_timestamp_ops.size != 0U ||
       next->post_timestamp_ops.size != 0U ||
       next->query_ops.size != 0U ||
       next->gs_pre_compute_sub_cmd != NULL ||
       (next->indirect_draws.size != 0U &&
        pvr_volcanic_sub_cmd_needs_cpu_arg_wait(next)))
      return false;

   /* Ensure driver_queue_submit() will actually kick `next`. */
   if (!pvr_volcanic_sub_cmd_is_kickable_gfx(next) ||
       !next->rt_dataset || !next->rt_dataset->ws_rt_dataset ||
       !next->dce_resident_desc_map || !next->dce_handle_map)
      return false;

   const uint64_t next_seq =
      __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_RELAXED) + 1ULL;
   const uint64_t wait_sync_seq =
      __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE);
   return next_seq > wait_sync_seq &&
          (next_seq - wait_sync_seq) < PVR_VOLCANIC_RT_CKPT_STRIDE;
}

static bool
pvr_volcanic_rt_other_slot_covered(struct pvr_rt_dataset *rt_dataset,
                                   uint32_t rt_idx,
                                   uint64_t wait_sync_seq)
{
   mtx_lock(&rt_dataset->volcanic_slot_mtx);
   const bool covered =
      pvr_volcanic_rt_other_slot_covered_locked(rt_dataset,
                                                rt_idx,
                                                wait_sync_seq);
   mtx_unlock(&rt_dataset->volcanic_slot_mtx);
   return covered;
}

static VkResult pvr_volcanic_submit_graphics_sub_cmd(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   bool defer_ext_wait,
   bool request_geom_sync,
   bool allow_elide_frag_signal,
   bool *ext_wait_pending_out,
   bool *imp_wait_pending_out,
   bool *kicked_out)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   struct pvr_volcanic_render_ctx *render_ctx =
      (struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
   struct pvr_rt_dataset *rt_dataset = sub_cmd->rt_dataset;
   struct pvr_winsys_render_submit_info submit_info;
   const bool use_direct_kmd =
      device->ws->features.volcanic_direct_kmd_info &&
      !PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM);
   if (unlikely(!use_direct_kmd))
      memset(&submit_info, 0, sizeof(submit_info));
   struct vk_sync *signal_sync_geom = NULL;
   struct vk_sync *signal_sync_frag = NULL;
   VkResult result;

   if (unlikely(!rt_dataset || !rt_dataset->ws_rt_dataset ||
                !sub_cmd->dce_resident_desc_map || !sub_cmd->dce_handle_map)) {
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   if (unlikely(sub_cmd->writes_external_bo || sub_cmd->writes_imported_bo ||
                sub_cmd->has_xfb_writes))
      pvr_volcanic_queue_join_lanes_reason(device, queue, PVR_VOLCANIC_LANE_ALL,
                                           PVR_DA_BLK_GFX_EXT_WRITE,
                                           0ULL, 0ULL, 0ULL, 0ULL);

   const bool reset_pooled_sync = !device->ws->features.volcanic_direct_kmd_info;
   const bool need_geom_sync =
      request_geom_sync ||
      !device->volcanic.elide_unused_geom_sync ||
      device->pdevice->ws->syncobj_type.import_opaque_fd != NULL;
   /* Profiling needs a fence for each kick, including those otherwise elided. */
   struct pvr_kick_prof *prof = queue->kick_prof;
   if (need_geom_sync || prof) {
      result = pvr_volcanic_queue_alloc_sync_opts(device,
                                                  queue,
                                                  reset_pooled_sync,
                                                  &signal_sync_geom);
      if (result != VK_SUCCESS)
         return result;
   }

   /* Acquire a free HWRTData slot from the primary dataset or a matching
    * overflow dataset, blocking on the oldest primary slot only when all
    * pooled slots are in-flight.
    */
   const uint64_t wait_sync_seq =
      __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE);
   const bool prefer_covered =
      !prof && allow_elide_frag_signal && !request_geom_sync &&
      !queue->volcanic_gfx_sync;
   uint32_t rt_idx = 0U;
   bool borrowed_rt_ref = false;
   bool other_slot_covered_valid = false;
   bool other_slot_covered = false;
   result = pvr_volcanic_rt_acquire_with_overflow(queue,
                                                  rt_dataset,
                                                  &rt_dataset,
                                                  &rt_idx,
                                                  &borrowed_rt_ref,
                                                  wait_sync_seq,
                                                  prefer_covered,
                                                  &other_slot_covered_valid,
                                                  &other_slot_covered);
   if (result != VK_SUCCESS) {
      pvr_volcanic_queue_release_sync(device, queue, signal_sync_geom);
      return result;
   }

   const bool need_frag_sync =
      prof ||
      !allow_elide_frag_signal ||
      request_geom_sync ||
      queue->volcanic_gfx_sync ||
      !(other_slot_covered_valid
           ? other_slot_covered
           : pvr_volcanic_rt_other_slot_covered(rt_dataset, rt_idx, wait_sync_seq));
   if (need_frag_sync) {
      result = pvr_volcanic_queue_alloc_sync_opts(device,
                                                  queue,
                                                  reset_pooled_sync,
                                                  &signal_sync_frag);
      if (result != VK_SUCCESS) {
         pvr_volcanic_rt_slot_release(rt_dataset, rt_idx, -1);
         if (borrowed_rt_ref)
            pvr_volcanic_render_target_dataset_destroy(rt_dataset);
         pvr_volcanic_queue_release_sync(device, queue, signal_sync_geom);
         return result;
      }
   }

   const uint64_t resident_desc_va = sub_cmd->dce_resident_desc_addr.addr;
   /* Top-level Buffer C holds 2 QWORDs (rdesc[0..1]); handle_count lives in
    * Buffer B at rdesc_va + 0x20.
    */
   const uint64_t vdm_ctrl_stream_base =
      (resident_desc_va & ~UINT64_C(7)) | (UINT64_C(2) << 48);

   struct pvr_volcanic_kmd_geom_stream_info geom_info = {
      .vdm_ctrl_stream_base = vdm_ctrl_stream_base,
      .border_color_table_addr = pvr_volcanic_border_color_table_addr(device),
      .ppp_ctrl = (1U << 9) | (1U << 1), /* fixed_point_format=1 (16.8), wclampen=1 */
      .te_psg = (1U << 17) |
                (uint32_t)(rt_dataset->rgn_headers_stride / 4096U),
      .vdm_context_resume_task0_size = 0U,
      .vdm_context_resume_task3_size = 0U,
      .view_idx = 0U,
   };

   const bool enable_bg_tag = (sub_cmd->pds_bgnd[0] != 0ULL);
   const bool has_draws = (sub_cmd->draw_count > 0U);
   /* Opt-in: true_no_scissor_* matches has_draws==false (NO-OP when unset).
    * pvr_laguna copies these ISP bases into CMDTA ppp_scissor_base/ppp_dbias_base.
    */
   const char *g4a2_bisect_sc = device->volcanic.g4a2_bisect;
   const bool bisect_true_no_scissor =
      g4a2_bisect_sc &&
      (strcmp(g4a2_bisect_sc, "true_no_scissor_dbias") == 0 ||
       strcmp(g4a2_bisect_sc, "true_no_scissor_no_so_cam") == 0);
   const bool bind_scissor_dbias = has_draws && !bisect_true_no_scissor;
   if (bisect_true_no_scissor) {
      geom_info.ppp_scissor_base = PVR_DEV_ADDR_INVALID;
      geom_info.ppp_dbias_base = PVR_DEV_ADDR_INVALID;
   }
   const bool zls_ok = sub_cmd->zls_configured;
   const uint64_t isp_zlsctl = zls_ok ? sub_cmd->isp_zlsctl : 0ULL;
   struct pvr_volcanic_kmd_frag_stream_info frag_info = {
      .isp_scissor_base =
         bind_scissor_dbias ? sub_cmd->scissor_base
            : PVR_DEV_ADDR_INVALID,
      .isp_dbias_base =
         bind_scissor_dbias ? sub_cmd->dbias_base
            : PVR_DEV_ADDR_INVALID,
      .isp_oclqry_base = sub_cmd->vis_test_base,
      .isp_zlsctl = isp_zlsctl,
      .isp_zload_store_base =
         zls_ok ? sub_cmd->isp_zload_store_base : PVR_DEV_ADDR_INVALID,
      .isp_stencil_load_store_base =
         zls_ok ? sub_cmd->isp_stencil_load_store_base : PVR_DEV_ADDR_INVALID,
      .border_color_table_addr = pvr_volcanic_border_color_table_addr(device),
      .usc_pixel_output_ctrl = sub_cmd->usc_pixel_output_ctrl,
      .isp_bgobjdepth = pvr_volcanic_encode_bgobjdepth(
         isp_zlsctl,
         sub_cmd->depth_clear ? sub_cmd->ds_clear_value.depth : 1.0f),
      .isp_bgobjvals =
         (enable_bg_tag ? 0x200U : 0U) |
         (sub_cmd->zls_has_stencil ? 0x100U : 0U) |
         (sub_cmd->stencil_clear ? (sub_cmd->ds_clear_value.stencil & 0xffU) : 0U),
      .isp_aa = pvr_volcanic_pack_cr_isp_aa(
         sub_cmd->samples == VK_SAMPLE_COUNT_8_BIT
            ? VOLCANIC_CR_ISP_AA_MODE_8X
            : (sub_cmd->samples == VK_SAMPLE_COUNT_4_BIT
                  ? VOLCANIC_CR_ISP_AA_MODE_4X
                  : (sub_cmd->samples == VK_SAMPLE_COUNT_2_BIT
                        ? VOLCANIC_CR_ISP_AA_MODE_2X
                        : VOLCANIC_CR_ISP_AA_MODE_1X))),
      .isp_xtp_pipe_enable = sub_cmd->isp_xtp_pipe_enable,
      .isp_ctl = sub_cmd->isp_ctl,
      .event_pixel_pds_info = (1U << 9) | 1U, /* usc_sr_size=1, const_size=1 */
      .view_idx = 0U,
      .event_pixel_pds_data = sub_cmd->eot_pds_data_offset,
      .zls_stride = zls_ok ? sub_cmd->zls_stride : 0U,
      .sls_stride = zls_ok ? sub_cmd->sls_stride : 0U,
   };
   if (zls_ok) {
      memcpy(frag_info.zls_words, sub_cmd->zls_words, sizeof(frag_info.zls_words));
   } else {
      memset(frag_info.zls_words, 0, sizeof(frag_info.zls_words));
   }
   memcpy(frag_info.pbe_word,
          sub_cmd->pbe_reg_words,
          sizeof(frag_info.pbe_word));
   memcpy(frag_info.pds_bgnd, sub_cmd->pds_bgnd, sizeof(frag_info.pds_bgnd));
   memcpy(frag_info.pds_pr_bgnd,
          sub_cmd->pds_pr_bgnd[0] != 0ULL ? sub_cmd->pds_pr_bgnd
                                          : sub_cmd->pds_bgnd,
          sizeof(frag_info.pds_pr_bgnd));
   memcpy(frag_info.usc_clear_register,
          sub_cmd->usc_clear_register,
          sizeof(frag_info.usc_clear_register));

   /* Opt-in G4-A.2 bisect: skip background object on draws>0 passes
    * (strictly NO-OP when unset). isp_bgobjvals is built here since
    * sub_cmd carries no isp_bgobjvals field. */
   if (unlikely(g4a2_bisect_sc) &&
       strcmp(g4a2_bisect_sc, "no_bgnd") == 0 && has_draws) {
      frag_info.isp_bgobjvals = 0U;
      memset(frag_info.pds_bgnd, 0, sizeof(frag_info.pds_bgnd));
      memset(frag_info.pds_pr_bgnd, 0, sizeof(frag_info.pds_pr_bgnd));
   }

   submit_info.rt_dataset = rt_dataset->ws_rt_dataset;
   submit_info.rt_data_idx = rt_idx;
   submit_info.frame_num = device->global_queue_present_count;
   submit_info.job_num = p_atomic_fetch_add(&device->global_cmd_buffer_submit_count, 1);
   submit_info.has_fragment_job = true;

   /* At an external store boundary even the vertex stage can consume the
    * preceding render (e.g. a vertex texture fetch in a present pass).
    * Keep independent internal passes pipelined; resolve cross-CB deferred
    * VS non-UBO descriptor checks against the queue's pending fragment writes.
    */
   const bool geom_overlap_ok =
      queue->volcanic_wait_sync_is_frag_only ||
      queue->volcanic_geom_overlap_allowed;
   const bool effective_geom_wait_frag =
      pvr_volcanic_effective_geom_wait_frag(queue, sub_cmd);
   const bool wait_frag_in_geom = effective_geom_wait_frag ||
                                  sub_cmd->writes_external_bo ||
                                  !geom_overlap_ok;
   const bool elide_in_frag_wait =
      device->ws->features.volcanic_direct_kmd_info &&
      queue->volcanic_wait_sync_is_frag_only &&
      !sub_cmd->writes_external_bo &&
      !sub_cmd->writes_imported_bo &&
      !p_atomic_read(&device->volcanic_unquiesced_loss);
   if (wait_frag_in_geom || !elide_in_frag_wait) {
      result = pvr_volcanic_queue_ensure_wait_sync(device, queue);
      if (result != VK_SUCCESS) {
         pvr_volcanic_rt_slot_release(rt_dataset, rt_idx, -1);
         if (borrowed_rt_ref)
            pvr_volcanic_render_target_dataset_destroy(rt_dataset);
         pvr_volcanic_queue_release_sync(device, queue, signal_sync_geom);
         pvr_volcanic_queue_release_sync(device, queue, signal_sync_frag);
         return result;
      }
   }
   /* Without a dependency, skip dispatches which may still be running. */
   struct vk_sync *const gfx_wait_sync = queue->volcanic_gfx_sync
                                            ? queue->volcanic_gfx_sync
                                            : queue->volcanic_wait_sync;
   submit_info.geometry.wait =
      wait_frag_in_geom ? gfx_wait_sync
                        : queue->volcanic_geom_wait_sync;
   submit_info.geometry.flags = (struct pvr_winsys_geometry_state_flags){
      .is_first_geometry = true,
      .is_last_geometry = true,
   };

   submit_info.fragment.wait =
      elide_in_frag_wait ? NULL : gfx_wait_sync;
   submit_info.fragment.flags = (struct pvr_winsys_fragment_state_flags){
      .get_vis_results = sub_cmd->vis_test_base.addr != 0,
      .has_depth_buffer = sub_cmd->zls_has_depth,
      .has_stencil_buffer = sub_cmd->zls_has_stencil,
      /* Also cover multisampled jobs without draws (e.g. clear-only passes). */
      .disable_pixel_merging =
         sub_cmd->disable_pixel_merging ||
         sub_cmd->samples > VK_SAMPLE_COUNT_1_BIT,
   };

   struct pvr_volcanic_kmd_frag_stream_info pr_frag_info;
   const struct pvr_volcanic_kmd_frag_stream_info *pr_frag_ptr = &frag_info;
   if (unlikely((sub_cmd->zls_has_depth || sub_cmd->zls_has_stencil) &&
                sub_cmd->pr_isp_zlsctl != 0ULL &&
                sub_cmd->zls_ds_addr.addr != 0ULL &&
                sub_cmd->pr_isp_zlsctl != isp_zlsctl)) {
      pr_frag_info = frag_info;
      pr_frag_info.isp_zlsctl = sub_cmd->pr_isp_zlsctl;
      pr_frag_info.isp_bgobjdepth = pvr_volcanic_encode_bgobjdepth(
         sub_cmd->pr_isp_zlsctl,
         sub_cmd->depth_clear ? sub_cmd->ds_clear_value.depth : 1.0f);
      memcpy(pr_frag_info.zls_words, sub_cmd->pr_zls_words,
             sizeof(pr_frag_info.zls_words));
      const bool has_z = sub_cmd->zls_has_depth || sub_cmd->zls_packed_ds;
      const bool has_s = sub_cmd->zls_has_stencil || sub_cmd->zls_packed_ds;
      pr_frag_info.isp_zload_store_base =
         has_z ? sub_cmd->zls_ds_addr : PVR_DEV_ADDR_INVALID;
      pr_frag_info.isp_stencil_load_store_base =
         has_s ? sub_cmd->sls_ds_addr : PVR_DEV_ADDR_INVALID;
      pr_frag_info.zls_stride = has_z ? sub_cmd->zls_array_pitch : 0U;
      pr_frag_info.sls_stride = has_s ? sub_cmd->sls_array_pitch : 0U;
      /* A multisampled kick which resumes after a partial render reads the
       * spilled depth and stencil through its own ZLS state, even if the pass
       * itself neither loads nor stores them. Describe the spill, but leave
       * the traffic disabled for passes which don't overflow.
       */
      if (sub_cmd->samples > VK_SAMPLE_COUNT_1_BIT) {
         frag_info = pr_frag_info;
         frag_info.isp_zlsctl = isp_zlsctl;
         if (!isp_zlsctl) {
            uint32_t ctl = (uint32_t)sub_cmd->pr_isp_zlsctl;
            struct VOLCANIC_CR_ISP_ZLSCTL idle =
               pvr_csb_unpack(&ctl, CR_ISP_ZLSCTL);
            idle.zloaden = idle.zstoreen = false;
            idle.sloaden = idle.sstoreen = false;
            pvr_csb_pack (&ctl, CR_ISP_ZLSCTL, packed) {
               packed = idle;
            }
            frag_info.isp_zlsctl = ctl;
         }
      }
      pr_frag_ptr = &pr_frag_info;
   }

   if (use_direct_kmd) {
      submit_info.geometry.fw_stream_len = 0U;
      submit_info.geometry.volcanic_info = &geom_info;
      submit_info.fragment.fw_stream_len = 0U;
      submit_info.fragment.volcanic_info = &frag_info;
      submit_info.fragment_pr.fw_stream_len = 0U;
      submit_info.fragment_pr.flags = submit_info.fragment.flags;
      submit_info.fragment_pr.wait = NULL;
      submit_info.fragment_pr.volcanic_info = pr_frag_ptr;
   } else {
      submit_info.geometry.volcanic_info = NULL;
      submit_info.geometry.fw_stream_len = pvr_volcanic_pack_kmd_geom_stream(
         dev_info,
         &geom_info,
         submit_info.geometry.fw_stream,
         sizeof(submit_info.geometry.fw_stream));
      submit_info.fragment.volcanic_info = NULL;
      submit_info.fragment.fw_stream_len = pvr_volcanic_pack_kmd_frag_stream(
         dev_info,
         &frag_info,
         submit_info.fragment.fw_stream,
         sizeof(submit_info.fragment.fw_stream));
      submit_info.fragment_pr.volcanic_info = NULL;
      submit_info.fragment_pr.flags = submit_info.fragment.flags;
      submit_info.fragment_pr.wait = NULL;
      submit_info.fragment_pr.fw_stream_len = pvr_volcanic_pack_kmd_frag_stream(
         dev_info,
         pr_frag_ptr,
         submit_info.fragment_pr.fw_stream,
         sizeof(submit_info.fragment_pr.fw_stream));
   }

   if (unlikely(PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))) {
      const uint64_t *rdesc =
         (const uint64_t *)sub_cmd->dce_resident_desc_map;
      const uint64_t *handles =
         (const uint64_t *)sub_cmd->dce_handle_map;
      fprintf(stderr,
              "[pvr-volcanic] 3D submit job=%u fb=%ux%u draws=%u clear_mask=0x%x "
              "rt_data_idx=%u vdm_base=0x%016" PRIx64 " rdesc_va=0x%" PRIx64
              " handle_va=0x%" PRIx64 " isp_scissor_base=0x%" PRIx64
              " isp_dbias_base=0x%" PRIx64 "\n",
              submit_info.job_num,
              sub_cmd->fb_width,
              sub_cmd->fb_height,
              sub_cmd->draw_count,
              sub_cmd->color_clear_mask,
              submit_info.rt_data_idx,
              vdm_ctrl_stream_base,
              resident_desc_va,
              sub_cmd->dce_handle_addr.addr,
              frag_info.isp_scissor_base.addr,
              frag_info.isp_dbias_base.addr);
      const uint32_t rt_idx = submit_info.rt_data_idx;
      fprintf(stderr,
              "[pvr-volcanic]   hwrt[%u]: mta_va=0x%" PRIx64
              " mlist_va=0x%" PRIx64 " rgn_va=0x%" PRIx64 " tpc_va=0x%" PRIx64
              "\n",
              rt_idx,
              rt_dataset->rt_datas[rt_idx].mta_dev_addr.addr,
              rt_dataset->rt_datas[rt_idx].mlist_dev_addr.addr,
              rt_dataset->rt_datas[rt_idx].rgn_headers_dev_addr.addr,
              rt_dataset->tpc_bo->vma->dev_addr.addr);
      fprintf(stderr,
              "[pvr-volcanic]   dce_rdesc: %016" PRIx64 " %016" PRIx64
              " rdesc_state: %016" PRIx64 " %016" PRIx64
              " handle[0]: %016" PRIx64 "\n",
              rdesc[0],
              rdesc[1],
              rdesc[4],
              rdesc[5],
              handles[0]);
      if (sub_cmd->control_stream.start &&
          sub_cmd->control_stream.next > sub_cmd->control_stream.start) {
         const uint64_t *qws = (const uint64_t *)sub_cmd->control_stream.start;
         const size_t qw_n = ((const uint8_t *)sub_cmd->control_stream.next -
                              (const uint8_t *)sub_cmd->control_stream.start) / sizeof(*qws);
         fprintf(stderr, "[pvr-volcanic]   dce_cs(%zuqw):", qw_n);
         for (size_t q = 0; q < MIN2(qw_n, 32); q++)
            fprintf(stderr, " %016" PRIx64, qws[q]);
         fprintf(stderr, "\n");
      }
      if (sub_cmd->last_ppp_count > 0U) {
         if (sub_cmd->last_ps_entry_va != 0ULL) {
            fprintf(stderr,
                    "[pvr-volcanic]   pstbl(va=0x%" PRIx64 "): %016" PRIx64
                    " %016" PRIx64 "\n",
                    sub_cmd->last_ps_entry_va,
                    sub_cmd->last_ps_entry[0],
                    sub_cmd->last_ps_entry[1]);
         }
         if (sub_cmd->last_ppp_has_fs_pds) {
            fprintf(stderr, "[pvr-volcanic]   fs_blob(9dw):");
            for (uint32_t f = 0U; f < ARRAY_SIZE(sub_cmd->last_fs_pds_blob); f++)
               fprintf(stderr, " %08x", sub_cmd->last_fs_pds_blob[f]);
            fprintf(stderr, "\n");
         }
         fprintf(stderr, "[pvr-volcanic]   ppp(%udw):", sub_cmd->last_ppp_count);
         for (uint32_t p = 0U; p < sub_cmd->last_ppp_count; p++)
            fprintf(stderr, " %08x", sub_cmd->last_ppp_words[p]);
         fprintf(stderr, "\n");
      }
      uint32_t merge[6];
      volcanic_isp_merge_fill(sub_cmd->fb_width, sub_cmd->fb_height, merge);
      fprintf(stderr,
              "[pvr-volcanic]   isp_merge=%08x/%08x %08x/%08x %08x/%08x\n",
              merge[0], merge[1], merge[2], merge[3], merge[4], merge[5]);
      fprintf(stderr,
              "[pvr-volcanic]   pbe_sw: %08x %08x %08x  pbe_rw: %016" PRIx64
              " %016" PRIx64 " %016" PRIx64 "\n",
              sub_cmd->pbe_state_words[0][0],
              sub_cmd->pbe_state_words[0][1],
              sub_cmd->pbe_state_words[0][2],
              sub_cmd->pbe_reg_words[0][0],
              sub_cmd->pbe_reg_words[0][1],
              sub_cmd->pbe_reg_words[0][2]);
      fprintf(stderr,
              "[pvr-volcanic]   eot_pds_data_off=0x%x eot_usc(%udw):",
              sub_cmd->eot_pds_data_offset,
              sub_cmd->eot_usc_dwords);
      for (uint32_t e = 0U; e < sub_cmd->eot_usc_dwords; e++)
         fprintf(stderr, " %08x", sub_cmd->eot_usc_words[e]);
      fprintf(stderr, "\n");
      if (sub_cmd->bgnd_usc_dwords > 0U) {
         fprintf(stderr,
                 "[pvr-volcanic]   pds_bgnd: %016" PRIx64 " %016" PRIx64
                 " %016" PRIx64 " bgnd_usc(%udw):",
                 sub_cmd->pds_bgnd[0],
                 sub_cmd->pds_bgnd[1],
                 sub_cmd->pds_bgnd[2],
                 sub_cmd->bgnd_usc_dwords);
         for (uint32_t b = 0U; b < sub_cmd->bgnd_usc_dwords; b++)
            fprintf(stderr, " %08x", sub_cmd->bgnd_usc_words[b]);
         fprintf(stderr, "\n[pvr-volcanic]   bgnd_blob(9dw):");
         for (uint32_t b = 0U; b < ARRAY_SIZE(sub_cmd->bgnd_pds_blob); b++)
            fprintf(stderr, " %08x", sub_cmd->bgnd_pds_blob[b]);
         fprintf(stderr, "\n");
      }
      const uint32_t *gwords = (const uint32_t *)submit_info.geometry.fw_stream;
      const uint32_t gdw = submit_info.geometry.fw_stream_len / sizeof(uint32_t);
      fprintf(stderr, "[pvr-volcanic]   kmd_geom(%uB/%udw):",
              submit_info.geometry.fw_stream_len, gdw);
      for (uint32_t g = 0U; g < gdw; g++)
         fprintf(stderr, " %08x", gwords[g]);
      fprintf(stderr, "\n");
      const uint32_t *fwords = (const uint32_t *)submit_info.fragment.fw_stream;
      const uint32_t fdw = submit_info.fragment.fw_stream_len / sizeof(uint32_t);
      fprintf(stderr, "[pvr-volcanic]   kmd_frag(%uB/%udw):",
              submit_info.fragment.fw_stream_len, fdw);
      for (uint32_t f = 0U; f < MIN2(fdw, 32U); f++)
         fprintf(stderr, " %08x", fwords[f]);
      if (fdw > 32U) {
         fprintf(stderr, " ... tail:");
         for (uint32_t f = fdw - 14U; f < fdw; f++)
            fprintf(stderr, " %08x", fwords[f]);
      }
      fprintf(stderr, "\n");
   }

   const uint64_t kick_ns = prof ? (uint64_t)os_time_get_nano() : 0ULL;
   result = device->ws->ops->render_submit(render_ctx->ws_ctx,
                                           &submit_info,
                                           dev_info,
                                           signal_sync_geom,
                                           signal_sync_frag);
   if (result != VK_SUCCESS) {
      pvr_volcanic_rt_slot_release(rt_dataset, rt_idx, -1);
      if (borrowed_rt_ref)
         pvr_volcanic_render_target_dataset_destroy(rt_dataset);
      pvr_volcanic_queue_release_sync(device, queue, signal_sync_geom);
      pvr_volcanic_queue_release_sync(device, queue, signal_sync_frag);
      return result;
   }

   if (kicked_out)
      *kicked_out = true;

   if (unlikely(prof)) {
      const bool gfx_sync_open = queue->volcanic_gfx_sync != NULL;
      const uint32_t skipped_deps = gfx_sync_open ? PVR_KICK_DEP(COMP) : 0U;
      struct pvr_kick_info info = {
         .submit_ns = kick_ns,
         .job_num = submit_info.job_num,
         .draws = sub_cmd->draw_count,
         .width = sub_cmd->fb_width,
         .height = sub_cmd->fb_height,
         .samples = sub_cmd->samples,
         .part = sub_cmd->prof_part,
         .kind = PVR_KICK_GEOM,
         /* volcanic_geom_wait_sync is the prior geometry or compute pre-pass. */
         .deps = pvr_kick_geom_deps(wait_frag_in_geom,
                                    gfx_sync_open,
                                    submit_info.geometry.wait != NULL,
                                    pvr_kick_prof_geom_wait_is_comp(prof)),
         .flags =
            (effective_geom_wait_frag ? PVR_KICK_FLAG_GEOM_WAIT_FRAG : 0U) |
            (sub_cmd->uses_barrier ? PVR_KICK_FLAG_BARRIER : 0U) |
            (sub_cmd->color_load_mask || sub_cmd->depth_load ||
                   sub_cmd->stencil_load
                ? PVR_KICK_FLAG_LOAD
                : 0U) |
            (sub_cmd->has_mem_write ? PVR_KICK_FLAG_MEM_WRITE : 0U) |
            (sub_cmd->writes_external_bo ? PVR_KICK_FLAG_EXTERNAL : 0U) |
            (sub_cmd->prof_tess ? PVR_KICK_FLAG_TESS : 0U),
      };
      memcpy(info.geom_hash, sub_cmd->prof_geom_hash, sizeof(info.geom_hash));
      memcpy(info.frag_hash, sub_cmd->prof_frag_hash, sizeof(info.frag_hash));
      pvr_volcanic_prof_track_kick(device, prof, &info, signal_sync_geom);
      info.kind = has_draws ? PVR_KICK_FRAG_DRAW : PVR_KICK_FRAG_CLEAR;
      pvr_volcanic_prof_tile_traffic(device, sub_cmd, &info);
      info.deps = elide_in_frag_wait ? PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(FRAG)
                                     : PVR_KICK_DEP_ALL & ~skipped_deps;
      pvr_volcanic_prof_track_kick(device, prof, &info, signal_sync_frag);
   }

   if (unlikely(device->volcanic.draw_attr)) {
      uint32_t att_count = (sub_cmd->has_depth_buffer || sub_cmd->has_stencil_buffer) ? 1U : 0U;
      for (uint32_t c = 0U; c < PVR_DRAW_ATTR_MAX_COLORS; c++) {
         if (sub_cmd->color_formats[c] != VK_FORMAT_UNDEFINED)
            att_count++;
      }
      struct pvr_draw_attr_kick_rec kick = {
         .job_num = submit_info.job_num,
         .sub_id = sub_cmd->da_sub_id,
         .draws = sub_cmd->draw_count,
         .fb_w = sub_cmd->fb_width,
         .fb_h = sub_cmd->fb_height,
         .samples = sub_cmd->samples,
         .att_count = att_count,
         .block_reasons = queue->volcanic_gfx_sync ? 0U : queue->da_gfx_join_reasons,
         .kick_reason = sub_cmd->da_kick_reason,
         .is_compute = false,
         .overlap_allowed = queue->volcanic_gfx_sync != NULL,
      };
      pvr_volcanic_draw_attr_record_gfx_kick(device->volcanic.draw_attr, &kick);
      if (!queue->volcanic_gfx_sync)
         queue->da_gfx_join_reasons = 0U;
   }

   const uint32_t queue_idx = queue->vk.index_in_family;
   const uint64_t prev_submit_seq =
      __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_RELAXED);
   const uint64_t prev_wait_sync_seq =
      __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE);
   const uint64_t next_seq =
      __atomic_add_fetch(&queue->volcanic_submit_seq, 1ULL, __ATOMIC_RELAXED);

   /* Only export a per-kick sync_file fd when writing an imported/exported
    * dma-buf/AHB. Internal single-queue passes track HWRTData slot completion
    * via monotonic queue sequence numbers without per-kick dup/poll/ioctl/close.
    */
   int slot_fd = -1;
   VkResult exp_res = VK_SUCCESS;
   VkResult ext_wait_res = VK_SUCCESS;
   bool slot_done = false;
   if (unlikely(sub_cmd->writes_external_bo)) {
      exp_res =
         vk_sync_export_sync_file(&device->vk, signal_sync_frag, &slot_fd);
      if (exp_res != VK_SUCCESS) {
         pvr_volcanic_mark_unquiesced_loss(device);
         (void)vk_device_set_lost(&device->vk,
                                  "render-target slot sync export failed (%d)",
                                  exp_res);
      } else if (slot_fd >= 0) {
         /* Wait only when this graphics sub-command writes an imported or
          * exported dma-buf/AHB so cross-process readers see completed pixels
          * without serializing internal passes. When defer_ext_wait is set,
          * coalesce all segment waits within one queue submit into a single
          * final drain while keeping slot_fd attached for ring-slot safety.
          */
         if (defer_ext_wait && ext_wait_pending_out &&
             (!sub_cmd->writes_imported_bo || imp_wait_pending_out)) {
            *ext_wait_pending_out = true;
            if (sub_cmd->writes_imported_bo)
               *imp_wait_pending_out = true;
         } else {
            ext_wait_res = pvr_volcanic_wait_sync_fd_complete(queue, slot_fd);
            close(slot_fd);
            slot_fd = -1;
            if (ext_wait_res == VK_SUCCESS) {
               (void)vk_sync_signal(&device->vk, signal_sync_frag, 0);
               slot_done = true;
            }
         }
      } else {
         /* Already-signaled sync_file (-1): GPU work is complete. */
         slot_done = true;
      }
   }

   /* Publish the new cumulative wait sync before releasing the RT slot so any
    * cross-queue acquirer or dataset teardown observing inflight_seq sees a
    * matching volcanic_wait_sync_seq.
    */
   const bool prev_wait_is_frag_only = queue->volcanic_wait_sync_is_frag_only;
   const bool prev_geom_overlap =
      queue->volcanic_wait_sync_is_frag_only ||
      queue->volcanic_geom_overlap_allowed;
   const bool kick_ok =
      (exp_res == VK_SUCCESS && ext_wait_res == VK_SUCCESS);
   pvr_volcanic_record_queue_frag_writes(render_ctx,
                                         sub_cmd,
                                         wait_frag_in_geom,
                                         kick_ok,
                                         slot_done);
   pvr_volcanic_queue_update_geom_dep(device, queue, sub_cmd,
                                      wait_frag_in_geom, gfx_wait_sync,
                                      kick_ok);
   pvr_volcanic_clear_geom_wait_sync(device, queue);
   if (signal_sync_geom) {
      if (need_geom_sync && kick_ok && !sub_cmd->has_xfb_writes &&
          signal_sync_frag != NULL) {
         queue->volcanic_geom_wait_sync = signal_sync_geom;
      } else {
         pvr_volcanic_queue_release_sync(device, queue, signal_sync_geom);
      }
   }
   if (sub_cmd->writes_external_bo || sub_cmd->writes_imported_bo ||
       sub_cmd->has_xfb_writes || !kick_ok) {
      pvr_volcanic_render_ctx_clear_pre_gfx_compute_sync(device, queue);
   }
   if (signal_sync_frag) {
      if (kick_ok)
         pvr_volcanic_queue_reap_completed_compute_sync(device, queue);
      struct vk_sync *new_wait_sync = signal_sync_frag;
      if (queue->volcanic_gfx_sync) {
         struct vk_sync *new_gfx_sync = NULL;
         if (pvr_volcanic_queue_merge_syncs(device,
                                            queue,
                                            signal_sync_frag,
                                            queue->volcanic_wait_sync,
                                            &new_wait_sync) == VK_SUCCESS) {
            new_gfx_sync = signal_sync_frag;
         } else {
            /* Fail closed: drain the dispatches this job doesn't cover. */
            const VkResult wait_result = pvr_volcanic_wait_sync_with_timeout(
               queue, queue->volcanic_wait_sync, false, 0ULL);
            if (ext_wait_res == VK_SUCCESS)
               ext_wait_res = wait_result;
            new_wait_sync = signal_sync_frag;
         }
         pvr_volcanic_queue_release_sync(device, queue, queue->volcanic_gfx_sync);
         queue->volcanic_gfx_sync = new_gfx_sync;
      }
      const bool had_prev_wait = queue->volcanic_wait_sync != NULL;
      const bool want_pre_gfx_capture =
         !queue->volcanic_compute_sync && !render_ctx->pre_gfx_compute_valid &&
         !sub_cmd->writes_external_bo && !sub_cmd->writes_imported_bo &&
         !sub_cmd->has_xfb_writes && exp_res == VK_SUCCESS &&
         ext_wait_res == VK_SUCCESS &&
         prev_wait_sync_seq >= render_ctx->pre_gfx_compute_min_seq;
      struct vk_sync *old_wait_sync =
         pvr_volcanic_queue_set_wait_sync_ckpt(device,
                                               queue,
                                               new_wait_sync,
                                               next_seq,
                                               !want_pre_gfx_capture &&
                                                  exp_res == VK_SUCCESS &&
                                                  ext_wait_res == VK_SUCCESS &&
                                                  !slot_done);
      if (want_pre_gfx_capture) {
         pvr_volcanic_maybe_capture_pre_gfx_compute_sync(queue,
                                                         had_prev_wait,
                                                         prev_submit_seq,
                                                         prev_wait_sync_seq,
                                                         &old_wait_sync);
      }
      if (old_wait_sync)
         pvr_volcanic_queue_release_sync(device, queue, old_wait_sync);
      const bool frag_only_now =
         (exp_res == VK_SUCCESS && ext_wait_res == VK_SUCCESS &&
          !sub_cmd->has_xfb_writes);
      queue->volcanic_wait_sync_is_frag_only = frag_only_now;
      queue->volcanic_geom_overlap_allowed = frag_only_now;
   } else {
      const bool ok =
         (exp_res == VK_SUCCESS && ext_wait_res == VK_SUCCESS &&
          !sub_cmd->has_xfb_writes);
      queue->volcanic_wait_sync_is_frag_only = prev_wait_is_frag_only && ok;
      queue->volcanic_geom_overlap_allowed = prev_geom_overlap && ok;
   }
   if (slot_done)
      pvr_volcanic_queue_advance_completed_seq(queue, next_seq);

   if (slot_done) {
      pvr_volcanic_rt_slot_release(rt_dataset, rt_idx, -1);
   } else if (exp_res == VK_SUCCESS && slot_fd >= 0) {
      pvr_volcanic_rt_slot_release_seq(rt_dataset,
                                       rt_idx,
                                       queue_idx,
                                       next_seq,
                                       slot_fd);
   } else {
      /* Fail closed: track via queue sequence even on export/wait failure so
       * the slot is never marked idle while the kick may still be in flight.
       */
      pvr_volcanic_rt_slot_release_seq(rt_dataset,
                                       rt_idx,
                                       queue_idx,
                                       next_seq,
                                       -1);
   }

   if (exp_res != VK_SUCCESS) {
      if (borrowed_rt_ref)
         pvr_volcanic_render_target_dataset_destroy(rt_dataset);
      return VK_ERROR_DEVICE_LOST;
   }
   if (ext_wait_res != VK_SUCCESS) {
      if (borrowed_rt_ref)
         pvr_volcanic_render_target_dataset_destroy(rt_dataset);
      return ext_wait_res;
   }

   if (device->volcanic.dump_rgn) {
      simple_mtx_lock(&device->volcanic_rt_cache.mtx);
      p_atomic_inc(&rt_dataset->ref_count);
      pvr_volcanic_render_target_dataset_destroy(device->volcanic_rt_cache.last_dump);
      device->volcanic_rt_cache.last_dump = rt_dataset;
      simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
   }

   if (borrowed_rt_ref)
      pvr_volcanic_render_target_dataset_destroy(rt_dataset);

   return VK_SUCCESS;
}

VkResult pvr_volcanic_run_internal_cmd_buffer(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   if (!queue)
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);

   pvr_volcanic_queue_join_lanes_reason(device, queue, PVR_VOLCANIC_LANE_ALL,
                                        PVR_DA_BLK_INTERNAL_CB,
                                        0ULL, 0ULL, 0ULL, 0ULL);
   list_for_each_entry (struct pvr_volcanic_sub_cmd, sub_cmd,
                        &cmd_buffer->sub_cmds, link) {
      VkResult res = VK_SUCCESS;
      if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE) {
         if (pvr_csb_is_empty(&sub_cmd->control_stream))
            continue;
         res = pvr_volcanic_run_internal_compute(device, queue, sub_cmd);
      } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
         if (!queue->gfx_ctx)
            return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
         if (sub_cmd->draw_count == 0U && sub_cmd->color_clear_mask == 0U &&
             !sub_cmd->depth_clear && !sub_cmd->stencil_clear)
            continue;
         bool ext_wait = false;
         bool imp_wait = false;
         bool kicked = false;
         res = pvr_volcanic_submit_graphics_sub_cmd(device,
                                                    queue,
                                                    sub_cmd,
                                                    true,
                                                    false,
                                                    false,
                                                    &ext_wait,
                                                    &imp_wait,
                                                    &kicked);
         if (res == VK_SUCCESS && kicked) {
            PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INTERNAL);
            res = pvr_volcanic_wait_queue_sync_complete(queue);
         }
      }
      if (res != VK_SUCCESS)
         return res;
   }

   pvr_volcanic_clear_geom_wait_sync(device, queue);
   return VK_SUCCESS;
}

#define PVR_VOLCANIC_BATCH_SEEN_CAP 512U
#define PVR_VOLCANIC_BATCH_SEEN_MAX_LOAD 384U
#define PVR_VOLCANIC_BATCH_LINEAR_LIMIT 4U
#define PVR_VOLCANIC_BATCH_BO_STACK_CAP 128U
#define PVR_VOLCANIC_BATCH_RT_STACK_CAP 32U

struct pvr_volcanic_batch_seen_entry {
   struct pvr_bo *bo;
   uint32_t gen;
};

static thread_local struct pvr_volcanic_batch_seen_entry
   pvr_volcanic_batch_tls_seen[PVR_VOLCANIC_BATCH_SEEN_CAP];
static thread_local uint32_t pvr_volcanic_batch_tls_gen = 0U;

struct pvr_volcanic_bo_batch_builder {
   struct pvr_device *device;
   struct pvr_bo **bos;
   struct pvr_bo *bos_stack[PVR_VOLCANIC_BATCH_BO_STACK_CAP];
   uint32_t bo_count;
   uint32_t bo_cap;
   struct pvr_bo *last_bo;
   struct pvr_bo *prev_bo;

   struct pvr_rt_dataset **rts;
   struct pvr_rt_dataset *rts_stack[PVR_VOLCANIC_BATCH_RT_STACK_CAP];
   uint32_t rt_count;
   uint32_t rt_cap;
   struct pvr_rt_dataset *last_rt;

   struct pvr_volcanic_batch_seen_entry *seen;
   uint32_t seen_cap;
   uint32_t seen_gen;
   bool using_tls_seen;
};

static inline uint32_t
pvr_volcanic_batch_hash_bo(const struct pvr_bo *bo, uint32_t mask)
{
   uintptr_t h = (uintptr_t)bo;
   h ^= h >> 17;
   h *= UINT64_C(0x9e3779b97f4a7c15);
   return (uint32_t)(h ^ (h >> 15)) & mask;
}

static void
pvr_volcanic_bo_batch_builder_init(struct pvr_volcanic_bo_batch_builder *b,
                                   struct pvr_device *device)
{
   b->device = device;
   b->bos = b->bos_stack;
   b->bo_count = 0U;
   b->bo_cap = ARRAY_SIZE(b->bos_stack);
   b->last_bo = NULL;
   b->prev_bo = NULL;

   b->rts = b->rts_stack;
   b->rt_count = 0U;
   b->rt_cap = ARRAY_SIZE(b->rts_stack);
   b->last_rt = NULL;

   b->seen = NULL;
   b->seen_cap = 0U;
   b->seen_gen = 0U;
   b->using_tls_seen = false;
}

static void
pvr_volcanic_bo_batch_builder_fini(struct pvr_volcanic_bo_batch_builder *b)
{
   if (b->bos != b->bos_stack)
      vk_free(&b->device->vk.alloc, b->bos);
   if (b->rts != b->rts_stack)
      vk_free(&b->device->vk.alloc, b->rts);
   if (b->seen && !b->using_tls_seen)
      vk_free(&b->device->vk.alloc, b->seen);
}

static inline void
pvr_volcanic_batch_seen_insert_raw(struct pvr_volcanic_batch_seen_entry *tbl,
                                   uint32_t mask,
                                   uint32_t gen,
                                   struct pvr_bo *bo)
{
   uint32_t slot = pvr_volcanic_batch_hash_bo(bo, mask);
   while (tbl[slot].gen == gen)
      slot = (slot + 1U) & mask;
   tbl[slot].bo = bo;
   tbl[slot].gen = gen;
}

static bool
pvr_volcanic_batch_builder_enable_seen(struct pvr_volcanic_bo_batch_builder *b)
{
   uint32_t gen = ++pvr_volcanic_batch_tls_gen;
   if (unlikely(gen == 0U)) {
      memset(pvr_volcanic_batch_tls_seen,
             0,
             sizeof(pvr_volcanic_batch_tls_seen));
      gen = 1U;
      pvr_volcanic_batch_tls_gen = gen;
   }
   b->seen = pvr_volcanic_batch_tls_seen;
   b->seen_cap = PVR_VOLCANIC_BATCH_SEEN_CAP;
   b->seen_gen = gen;
   b->using_tls_seen = true;

   const uint32_t mask = b->seen_cap - 1U;
   for (uint32_t i = 0U; i < b->bo_count; i++)
      pvr_volcanic_batch_seen_insert_raw(b->seen, mask, gen, b->bos[i]);
   return true;
}

static bool
pvr_volcanic_batch_builder_grow_seen(struct pvr_volcanic_bo_batch_builder *b)
{
   if (b->seen_cap > UINT32_MAX / 2U)
      return false;
#if UINTPTR_MAX == UINT32_MAX
   if (b->seen_cap > SIZE_MAX / (2U * sizeof(*b->seen)))
      return false;
#endif

   const uint32_t new_cap = b->seen_cap * 2U;
   struct pvr_volcanic_batch_seen_entry *new_tbl =
      vk_zalloc(&b->device->vk.alloc,
                (size_t)new_cap * sizeof(*new_tbl),
                8U,
                VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!new_tbl)
      return false;

   const uint32_t new_mask = new_cap - 1U;
   for (uint32_t i = 0U; i < b->bo_count; i++)
      pvr_volcanic_batch_seen_insert_raw(new_tbl, new_mask, 1U, b->bos[i]);

   if (b->seen && !b->using_tls_seen)
      vk_free(&b->device->vk.alloc, b->seen);
   b->seen = new_tbl;
   b->seen_cap = new_cap;
   b->seen_gen = 1U;
   b->using_tls_seen = false;
   return true;
}

static inline bool
pvr_volcanic_bo_batch_builder_add_bo(struct pvr_volcanic_bo_batch_builder *b,
                                     struct pvr_bo *bo)
{
   if (!bo || bo == b->last_bo || bo == b->prev_bo)
      return true;

   b->prev_bo = b->last_bo;
   b->last_bo = bo;
   const uint32_t count = b->bo_count;
   if (b->seen) {
      if (unlikely(count >= (b->seen_cap - (b->seen_cap >> 2)))) {
         if (!pvr_volcanic_batch_builder_grow_seen(b))
            return false;
      }
      const uint32_t mask = b->seen_cap - 1U;
      const uint32_t gen = b->seen_gen;
      uint32_t slot = pvr_volcanic_batch_hash_bo(bo, mask);
      for (;;) {
         if (b->seen[slot].gen != gen) {
            b->seen[slot].bo = bo;
            b->seen[slot].gen = gen;
            break;
         }
         if (b->seen[slot].bo == bo)
            return true;
         slot = (slot + 1U) & mask;
      }
   } else {
      for (uint32_t k = count; k > 0U; k--) {
         if (b->bos[k - 1U] == bo)
            return true;
      }
      if (count == PVR_VOLCANIC_BATCH_LINEAR_LIMIT) {
         pvr_volcanic_batch_builder_enable_seen(b);
         const uint32_t mask = b->seen_cap - 1U;
         pvr_volcanic_batch_seen_insert_raw(b->seen, mask, b->seen_gen, bo);
      }
   }

   if (unlikely(count == b->bo_cap)) {
      if (b->bo_cap > UINT32_MAX / 2U)
         return false;
#if UINTPTR_MAX == UINT32_MAX
      if (b->bo_cap > SIZE_MAX / (2U * sizeof(*b->bos)))
         return false;
#endif
      const uint32_t new_cap = b->bo_cap * 2U;
      struct pvr_bo **new_bos =
         vk_alloc(&b->device->vk.alloc,
                  (size_t)new_cap * sizeof(*new_bos),
                  8U,
                  VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (!new_bos)
         return false;
      memcpy(new_bos, b->bos, (size_t)count * sizeof(*new_bos));
      if (b->bos != b->bos_stack)
         vk_free(&b->device->vk.alloc, b->bos);
      b->bos = new_bos;
      b->bo_cap = new_cap;
   }

   b->bos[count] = bo;
   b->bo_count = count + 1U;
   return true;
}

static inline bool
pvr_volcanic_bo_batch_builder_add_rt(struct pvr_volcanic_bo_batch_builder *b,
                                     struct pvr_rt_dataset *rt)
{
   if (!rt || rt == b->last_rt)
      return true;

   b->last_rt = rt;
   const uint32_t count = b->rt_count;
   for (uint32_t k = count; k > 0U; k--) {
      if (b->rts[k - 1U] == rt)
         return true;
   }

   if (unlikely(count == b->rt_cap)) {
      if (b->rt_cap > UINT32_MAX / 2U)
         return false;
#if UINTPTR_MAX == UINT32_MAX
      if (b->rt_cap > SIZE_MAX / (2U * sizeof(*b->rts)))
         return false;
#endif
      const uint32_t new_cap = b->rt_cap * 2U;
      struct pvr_rt_dataset **new_rts =
         vk_alloc(&b->device->vk.alloc,
                  (size_t)new_cap * sizeof(*new_rts),
                  8U,
                  VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (!new_rts)
         return false;
      memcpy(new_rts, b->rts, (size_t)count * sizeof(*new_rts));
      if (b->rts != b->rts_stack)
         vk_free(&b->device->vk.alloc, b->rts);
      b->rts = new_rts;
      b->rt_cap = new_cap;
   }

   b->rts[count] = rt;
   b->rt_count = count + 1U;
   return true;
}

static inline bool
pvr_volcanic_sub_cmd_has_gpu_work(const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   return (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
           !pvr_csb_is_empty(&sub_cmd->control_stream)) ||
          pvr_volcanic_sub_cmd_is_kickable_gfx(sub_cmd);
}

static inline bool
pvr_volcanic_cmd_buffer_has_gpu_work(const struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   list_for_each_entry (struct pvr_volcanic_sub_cmd,
                        sub_cmd,
                        &cmd_buffer->sub_cmds,
                        link) {
      if (pvr_volcanic_sub_cmd_has_gpu_work(sub_cmd))
         return true;
   }
   return false;
}

static bool
pvr_volcanic_collect_cmd_bos(struct pvr_volcanic_bo_batch_builder *b,
                             struct pvr_volcanic_cmd_buffer *cmd_buffer,
                             bool require_gpu_work,
                             bool collect_rts)
{
   if (cmd_buffer->submit_bo_cache_valid) {
      if (require_gpu_work && !cmd_buffer->submit_bo_cache_has_gpu_work)
         return true;

      const struct pvr_volcanic_bo_manifest *m = cmd_buffer->submit_bo_manifest;
      if (!m)
         return true;
      for (uint32_t i = 0U; i < m->bo_count; i++) {
         if (!pvr_volcanic_bo_batch_builder_add_bo(b, m->bos[i]))
            return false;
      }
      if (collect_rts) {
         for (uint32_t i = 0U; i < m->rt_dataset_count; i++) {
            if (!pvr_volcanic_bo_batch_builder_add_rt(b, m->rt_datasets[i]))
               return false;
         }
      }
      return true;
   }

   const bool single_cb_probe =
      require_gpu_work && b->bo_count == 0U && b->rt_count == 0U && !b->seen;
   bool has_gpu_work = !require_gpu_work;
   if (require_gpu_work && !single_cb_probe &&
       !pvr_volcanic_cmd_buffer_has_gpu_work(cmd_buffer))
      return true;

   list_for_each_entry (struct pvr_volcanic_sub_cmd,
                        sub_cmd,
                        &cmd_buffer->sub_cmds,
                        link) {
      if (single_cb_probe && !has_gpu_work &&
          pvr_volcanic_sub_cmd_has_gpu_work(sub_cmd))
         has_gpu_work = true;
      if (sub_cmd->control_stream.stream_type != PVR_CMD_STREAM_TYPE_INVALID &&
          sub_cmd->control_stream.stream_type !=
             PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED) {
         list_for_each_entry (struct pvr_bo,
                              bo,
                              &sub_cmd->control_stream.pvr_bo_list,
                              link) {
            if (!pvr_volcanic_bo_batch_builder_add_bo(b, bo))
               return false;
         }
      }
      if (collect_rts && sub_cmd->rt_dataset &&
          pvr_volcanic_sub_cmd_is_kickable_gfx(sub_cmd)) {
         if (!pvr_volcanic_bo_batch_builder_add_rt(b, sub_cmd->rt_dataset))
            return false;
      }
   }
   if (single_cb_probe && !has_gpu_work) {
      b->bo_count = 0U;
      b->rt_count = 0U;
      b->last_bo = NULL;
      b->prev_bo = NULL;
      b->last_rt = NULL;
      if (b->seen) {
         if (!b->using_tls_seen)
            vk_free(&b->device->vk.alloc, b->seen);
         b->seen = NULL;
         b->seen_cap = 0U;
         b->seen_gen = 0U;
         b->using_tls_seen = false;
      }
      return true;
   }

   /* Superseded slot BOs are on bo_list and superseded instance BOs in
    * outgrown_scratch_bos, but the most recent ones live outside them. In
    * particular the tessellator spills registers and the transient expansion
    * command buffer is reset immediately after kick.
    */
   if (!pvr_volcanic_bo_batch_builder_add_bo(b, cmd_buffer->scratch.bo) ||
       !pvr_volcanic_bo_batch_builder_add_bo(b, cmd_buffer->spill.bo))
      return false;

   const struct util_dynarray *const slot_bos[] = {
      &cmd_buffer->fs_sg_shmem_bos,
      &cmd_buffer->vs_sg_shmem_bos,
   };
   for (unsigned i = 0U; i < ARRAY_SIZE(slot_bos); i++) {
      util_dynarray_foreach (slot_bos[i],
                             const struct pvr_volcanic_slot_bo,
                             slot_bo) {
         if (!pvr_volcanic_bo_batch_builder_add_bo(b, slot_bo->bo))
            return false;
      }
   }

   util_dynarray_foreach (&cmd_buffer->outgrown_scratch_bos,
                          struct pvr_bo *,
                          entry) {
      if (!pvr_volcanic_bo_batch_builder_add_bo(b, *entry))
         return false;
   }

   list_for_each_entry (struct pvr_bo, bo, &cmd_buffer->bo_list, link) {
      if (!pvr_volcanic_bo_batch_builder_add_bo(b, bo))
         return false;
   }
   list_for_each_entry (struct pvr_suballoc_bo,
                        sbo,
                        &cmd_buffer->suballoc_bo_list,
                        link) {
      if (!pvr_volcanic_bo_batch_builder_add_bo(b, sbo->bo))
         return false;
   }
   util_dynarray_foreach (&cmd_buffer->compute_pipeline_bos,
                          struct pvr_bo *,
                          entry) {
      if (!pvr_volcanic_bo_batch_builder_add_bo(b, *entry))
         return false;
   }
   return true;
}

#define PVR_VOLCANIC_BATCH_SYNC_SEQ (-2)

static inline bool
pvr_volcanic_batch_is_seq(const struct pvr_volcanic_deferred_bo_batch *batch)
{
   return batch->sync_fd == PVR_VOLCANIC_BATCH_SYNC_SEQ;
}

static inline uint64_t
pvr_volcanic_batch_get_seq(const struct pvr_volcanic_deferred_bo_batch *batch)
{
   return batch->seq;
}

static inline void
pvr_volcanic_batch_set_seq(struct pvr_volcanic_deferred_bo_batch *batch,
                           uint64_t seq)
{
   assert(seq > 0ULL);
   assert(batch->sync_fd == -1);
   batch->seq = seq;
   batch->sync_fd = PVR_VOLCANIC_BATCH_SYNC_SEQ;
}

static inline void
pvr_volcanic_bo_manifest_ref(struct pvr_volcanic_bo_manifest *manifest)
{
   assert(manifest);
   p_atomic_inc(&manifest->ref_count);
}

void
pvr_volcanic_bo_manifest_unref(struct pvr_device *device,
                               struct pvr_volcanic_bo_manifest *manifest)
{
   if (!manifest || !p_atomic_dec_zero(&manifest->ref_count))
      return;

   for (uint32_t i = 0U; i < manifest->bo_count; i++)
      pvr_bo_free_or_cache(device, manifest->bos[i]);
   for (uint32_t i = 0U; i < manifest->rt_dataset_count; i++)
      pvr_volcanic_render_target_dataset_destroy(manifest->rt_datasets[i]);
   vk_free(&device->vk.alloc, manifest);
}

static VkResult
pvr_volcanic_bo_manifest_create(
   struct pvr_device *device,
   struct pvr_bo *const *bos,
   size_t bo_count,
   struct pvr_rt_dataset *const *rts,
   size_t rt_count,
   struct pvr_volcanic_bo_manifest **manifest_out)
{
   *manifest_out = NULL;
   if (bo_count == 0U && rt_count == 0U)
      return VK_SUCCESS;

   if (bo_count > SIZE_MAX - rt_count ||
       (bo_count + rt_count) >
          (SIZE_MAX - sizeof(struct pvr_volcanic_bo_manifest)) /
             sizeof(void *))
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const size_t bytes =
      sizeof(struct pvr_volcanic_bo_manifest) +
      (bo_count + rt_count) * sizeof(void *);
   struct pvr_volcanic_bo_manifest *manifest =
      vk_alloc(&device->vk.alloc, bytes, 8U, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!manifest)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (size_t i = 0U; i < bo_count; i++) {
      p_atomic_inc(&bos[i]->ref_count);
      manifest->bos[i] = bos[i];
   }
   manifest->ref_count = 1;
   manifest->bo_count = (uint32_t)bo_count;
   manifest->rt_dataset_count = (uint32_t)rt_count;
   if (rt_count > 0U) {
      manifest->rt_datasets =
         (struct pvr_rt_dataset **)&manifest->bos[bo_count];
      for (size_t i = 0U; i < rt_count; i++) {
         p_atomic_inc(&rts[i]->ref_count);
         manifest->rt_datasets[i] = rts[i];
      }
   } else {
      manifest->rt_datasets = NULL;
   }
   *manifest_out = manifest;
   return VK_SUCCESS;
}

static VkResult
pvr_volcanic_batch_wrap_manifests(
   struct pvr_device *device,
   struct pvr_volcanic_bo_manifest *const *manifests,
   uint32_t count,
   bool take_ownership,
   struct pvr_volcanic_deferred_bo_batch **batch_out)
{
   *batch_out = NULL;
   if (count == 0U)
      return VK_SUCCESS;

   if ((size_t)count > (SIZE_MAX - sizeof(struct pvr_volcanic_deferred_bo_batch)) /
                         sizeof(void *))
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const size_t bytes =
      sizeof(struct pvr_volcanic_deferred_bo_batch) + count * sizeof(void *);
   struct pvr_volcanic_deferred_bo_batch *batch =
      vk_alloc(&device->vk.alloc, bytes, 8U, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!batch)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   batch->sync_fd = -1;
   batch->seq = 0ULL;
   batch->manifest_count = count;
   for (uint32_t i = 0U; i < count; i++) {
      if (!take_ownership)
         pvr_volcanic_bo_manifest_ref(manifests[i]);
      batch->manifests[i] = manifests[i];
   }
   list_inithead(&batch->suballoc_bos);
   *batch_out = batch;
   return VK_SUCCESS;
}

static VkResult
pvr_volcanic_bo_batch_builder_commit(
   struct pvr_volcanic_bo_batch_builder *b,
   struct pvr_volcanic_deferred_bo_batch **batch_out)
{
   struct pvr_volcanic_bo_manifest *manifest = NULL;
   VkResult result = pvr_volcanic_bo_manifest_create(
      b->device, b->bos, b->bo_count, b->rts, b->rt_count, &manifest);
   if (result != VK_SUCCESS || !manifest) {
      *batch_out = NULL;
      return result;
   }
   result =
      pvr_volcanic_batch_wrap_manifests(b->device, &manifest, 1U, true, batch_out);
   if (result != VK_SUCCESS)
      pvr_volcanic_bo_manifest_unref(b->device, manifest);
   return result;
}

void
pvr_volcanic_cmd_buffer_build_submit_bo_cache(
   struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   if (cmd_buffer->submit_bo_manifest) {
      pvr_volcanic_bo_manifest_unref(cmd_buffer->device,
                                     cmd_buffer->submit_bo_manifest);
      cmd_buffer->submit_bo_manifest = NULL;
   }
   cmd_buffer->submit_bo_cache_valid = false;
   cmd_buffer->submit_bo_cache_has_gpu_work = false;

   const bool has_gpu_work = pvr_volcanic_cmd_buffer_has_gpu_work(cmd_buffer);
   struct pvr_volcanic_bo_batch_builder b;
   pvr_volcanic_bo_batch_builder_init(&b, cmd_buffer->device);

   if (!pvr_volcanic_collect_cmd_bos(&b, cmd_buffer, false, true))
      goto out;

   struct pvr_volcanic_bo_manifest *manifest = NULL;
   if (pvr_volcanic_bo_manifest_create(cmd_buffer->device,
                                       b.bos,
                                       b.bo_count,
                                       b.rts,
                                       b.rt_count,
                                       &manifest) != VK_SUCCESS)
      goto out;

   cmd_buffer->submit_bo_manifest = manifest;
   cmd_buffer->submit_bo_cache_has_gpu_work = has_gpu_work;
   cmd_buffer->submit_bo_cache_valid = true;

out:
   pvr_volcanic_bo_batch_builder_fini(&b);
}

static VkResult pvr_volcanic_alloc_cmd_bo_batch(
   struct pvr_device *device,
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_deferred_bo_batch **batch_out)
{
   if (cmd_buffer->submit_bo_cache_valid) {
      if (!cmd_buffer->submit_bo_manifest) {
         *batch_out = NULL;
         return VK_SUCCESS;
      }
      return pvr_volcanic_batch_wrap_manifests(
         device, &cmd_buffer->submit_bo_manifest, 1U, false, batch_out);
   }

   struct pvr_volcanic_bo_batch_builder b;
   pvr_volcanic_bo_batch_builder_init(&b, device);

   VkResult result;
   if (!pvr_volcanic_collect_cmd_bos(&b, cmd_buffer, false, false))
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   else
      result = pvr_volcanic_bo_batch_builder_commit(&b, batch_out);

   pvr_volcanic_bo_batch_builder_fini(&b);
   return result;
}

static VkResult pvr_volcanic_alloc_indirect_work_bo_batch(
   struct pvr_device *device,
   struct pvr_volcanic_cmd_buffer *work,
   struct pvr_rt_dataset *rt_dataset,
   struct pvr_volcanic_deferred_bo_batch **batch_out)
{
   struct pvr_volcanic_bo_batch_builder b;
   pvr_volcanic_bo_batch_builder_init(&b, device);

   VkResult result;
   if (!pvr_volcanic_collect_cmd_bos(&b, work, false, false) ||
       (rt_dataset && !pvr_volcanic_bo_batch_builder_add_rt(&b, rt_dataset)))
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   else
      result = pvr_volcanic_bo_batch_builder_commit(&b, batch_out);

   pvr_volcanic_bo_batch_builder_fini(&b);
   return result;
}

static VkResult pvr_volcanic_alloc_submit_bo_batch(
   struct pvr_device *device,
   const struct vk_queue_submit *submit,
   struct pvr_volcanic_deferred_bo_batch **batch_out)
{
   *batch_out = NULL;
   if (submit->command_buffer_count == 0U)
      return VK_SUCCESS;

   bool all_cached = true;
   uint32_t manifest_count = 0U;
   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      struct pvr_volcanic_cmd_buffer *cmd_buffer =
         container_of(submit->command_buffers[i],
                      struct pvr_volcanic_cmd_buffer,
                      vk);
      if (!cmd_buffer->submit_bo_cache_valid) {
         all_cached = false;
         break;
      }
      if (cmd_buffer->submit_bo_cache_has_gpu_work &&
          cmd_buffer->submit_bo_manifest)
         manifest_count++;
   }

   if (all_cached) {
      if (manifest_count == 0U)
         return VK_SUCCESS;
      if (manifest_count == 1U) {
         for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
            struct pvr_volcanic_cmd_buffer *cmd_buffer =
               container_of(submit->command_buffers[i],
                            struct pvr_volcanic_cmd_buffer,
                            vk);
            if (cmd_buffer->submit_bo_cache_has_gpu_work &&
                cmd_buffer->submit_bo_manifest)
               return pvr_volcanic_batch_wrap_manifests(
                  device, &cmd_buffer->submit_bo_manifest, 1U, false, batch_out);
         }
         return VK_SUCCESS;
      }

      if ((size_t)manifest_count >
          (SIZE_MAX - sizeof(struct pvr_volcanic_deferred_bo_batch)) /
             sizeof(void *))
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

      const size_t bytes = sizeof(struct pvr_volcanic_deferred_bo_batch) +
                           manifest_count * sizeof(void *);
      struct pvr_volcanic_deferred_bo_batch *batch =
         vk_alloc(&device->vk.alloc, bytes, 8U,
                  VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (!batch)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

      batch->sync_fd = -1;
      batch->seq = 0ULL;
      uint32_t dst = 0U;
      for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
         struct pvr_volcanic_cmd_buffer *cmd_buffer =
            container_of(submit->command_buffers[i],
                         struct pvr_volcanic_cmd_buffer,
                         vk);
         if (!cmd_buffer->submit_bo_cache_has_gpu_work ||
             !cmd_buffer->submit_bo_manifest)
            continue;
         struct pvr_volcanic_bo_manifest *m = cmd_buffer->submit_bo_manifest;
         bool dup = false;
         for (uint32_t j = 0U; j < dst; j++) {
            if (batch->manifests[j] == m) {
               dup = true;
               break;
            }
         }
         if (dup)
            continue;
         pvr_volcanic_bo_manifest_ref(m);
         batch->manifests[dst++] = m;
      }
      batch->manifest_count = dst;
      list_inithead(&batch->suballoc_bos);
      *batch_out = batch;
      return VK_SUCCESS;
   }

   struct pvr_volcanic_bo_batch_builder b;
   pvr_volcanic_bo_batch_builder_init(&b, device);

   VkResult result = VK_SUCCESS;
   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      if (i + 1U < submit->command_buffer_count) {
         struct pvr_volcanic_cmd_buffer *next_cb =
            container_of(submit->command_buffers[i + 1U],
                         struct pvr_volcanic_cmd_buffer,
                         vk);
         __builtin_prefetch(next_cb, 0, 1);
      }
      struct pvr_volcanic_cmd_buffer *cmd_buffer =
         container_of(submit->command_buffers[i],
                      struct pvr_volcanic_cmd_buffer,
                      vk);
      if (!pvr_volcanic_collect_cmd_bos(&b, cmd_buffer, true, true)) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto out;
      }
   }

   result = pvr_volcanic_bo_batch_builder_commit(&b, batch_out);

out:
   pvr_volcanic_bo_batch_builder_fini(&b);
   return result;
}

static void pvr_volcanic_free_cmd_bo_batch(
   struct pvr_device *device,
   struct pvr_volcanic_deferred_bo_batch *batch)
{
   if (!batch)
      return;

   if (batch->sync_fd >= 0) {
      close(batch->sync_fd);
      batch->sync_fd = -1;
   }
   for (uint32_t i = 0U; i < batch->manifest_count; i++)
      pvr_volcanic_bo_manifest_unref(device, batch->manifests[i]);
   list_for_each_entry_safe (struct pvr_suballoc_bo,
                             sbo,
                             &batch->suballoc_bos,
                             link) {
      list_del(&sbo->link);
      pvr_bo_suballoc_free(sbo);
   }
   vk_free(&device->vk.alloc, batch);
}

static void pvr_volcanic_retain_cmd_bo_batch(
   struct pvr_device *device,
   struct pvr_volcanic_deferred_bo_batch *batch)
{
   pvr_volcanic_mark_unquiesced_loss(device);
   if (batch->sync_fd >= 0) {
      close(batch->sync_fd);
   }
   batch->sync_fd = -1;
   simple_mtx_lock(&device->rs_mtx);
   list_addtail(&batch->link, &device->volcanic_deferred_bo_batches);
   simple_mtx_unlock(&device->rs_mtx);
}

#define PVR_VOLCANIC_RETIRE_BUSY_CACHE_SLOTS 8U
#define PVR_VOLCANIC_RETIRE_BUSY_MAX_SKIPS   8U

struct pvr_volcanic_retire_busy_entry {
   struct pvr_queue *queue;
   struct pvr_volcanic_deferred_bo_batch *head_batch;
   int head_fd;
   uint64_t head_seq;
   uint64_t lifecycle_gen;
   uint64_t retire_gen;
   uint64_t observed_completed_seq;
   uint32_t skips_left;
};

static uint64_t pvr_volcanic_retire_gen = 1ULL;
static thread_local struct pvr_volcanic_retire_busy_entry
   pvr_volcanic_retire_busy_cache[PVR_VOLCANIC_RETIRE_BUSY_CACHE_SLOTS];

static void
pvr_volcanic_retire_busy_invalidate(const struct pvr_queue *queue)
{
   for (uint32_t i = 0U; i < PVR_VOLCANIC_RETIRE_BUSY_CACHE_SLOTS; i++) {
      if (pvr_volcanic_retire_busy_cache[i].queue == queue)
         pvr_volcanic_retire_busy_cache[i].queue = NULL;
   }
}

static bool
pvr_volcanic_retire_busy_lookup(struct pvr_queue *queue,
                                struct pvr_volcanic_deferred_bo_batch *head,
                                uint64_t completed_seq)
{
   const uint64_t lgen =
      __atomic_load_n(&pvr_volcanic_queue_lifecycle_gen, __ATOMIC_ACQUIRE);
   const uint64_t rgen =
      __atomic_load_n(&pvr_volcanic_retire_gen, __ATOMIC_ACQUIRE);

   const uint64_t head_seq =
      pvr_volcanic_batch_is_seq(head) ? pvr_volcanic_batch_get_seq(head) : 0ULL;

   for (uint32_t i = 0U; i < PVR_VOLCANIC_RETIRE_BUSY_CACHE_SLOTS; i++) {
      struct pvr_volcanic_retire_busy_entry *e =
         &pvr_volcanic_retire_busy_cache[i];
      if (e->queue != queue)
         continue;
      if (e->lifecycle_gen != lgen || e->retire_gen != rgen ||
          e->head_batch != head || e->head_fd != head->sync_fd ||
          e->head_seq != head_seq ||
          e->observed_completed_seq != completed_seq || e->skips_left == 0U) {
         e->queue = NULL;
         return false;
      }
      e->skips_left--;
      return true;
   }
   return false;
}

static void
pvr_volcanic_retire_busy_record(struct pvr_queue *queue,
                                struct pvr_volcanic_deferred_bo_batch *head,
                                uint64_t completed_seq)
{
   const uint64_t lgen =
      __atomic_load_n(&pvr_volcanic_queue_lifecycle_gen, __ATOMIC_ACQUIRE);
   const uint64_t rgen =
      __atomic_load_n(&pvr_volcanic_retire_gen, __ATOMIC_ACQUIRE);
   struct pvr_volcanic_retire_busy_entry *slot =
      &pvr_volcanic_retire_busy_cache[0];

   for (uint32_t i = 0U; i < PVR_VOLCANIC_RETIRE_BUSY_CACHE_SLOTS; i++) {
      struct pvr_volcanic_retire_busy_entry *e =
         &pvr_volcanic_retire_busy_cache[i];
      if (e->queue == queue) {
         slot = e;
         break;
      }
      if (e->queue == NULL || e->lifecycle_gen != lgen)
         slot = e;
   }
   slot->queue = queue;
   slot->head_batch = head;
   slot->head_fd = head->sync_fd;
   slot->head_seq =
      pvr_volcanic_batch_is_seq(head) ? pvr_volcanic_batch_get_seq(head) : 0ULL;
   slot->lifecycle_gen = lgen;
   slot->retire_gen = rgen;
   slot->observed_completed_seq = completed_seq;
   slot->skips_left = PVR_VOLCANIC_RETIRE_BUSY_MAX_SKIPS;
}

/* Reaps the completed prefix of a queue's inflight batches. With
 * force_poll, the busy-head skip cache is bypassed so the fence state is
 * always polled; freed_any_out then reports whether a batch was freed.
 * Never waits, and never frees a batch that is still running.
 */
static VkResult
pvr_volcanic_retire_queue_bo_batches(struct pvr_device *device,
                                     struct pvr_queue *queue,
                                     bool force_poll,
                                     bool *freed_any_out)
{
   struct list_head completed;
   struct list_head lost_batches;
   struct pvr_volcanic_deferred_bo_batch *busy_head = NULL;
   bool retired_any = false;
   bool lost = false;

   if (freed_any_out)
      *freed_any_out = false;
   const bool fail_closed = p_atomic_read(&device->volcanic_unquiesced_loss) ||
                            vk_device_is_lost_no_report(&device->vk);

   list_inithead(&completed);
   list_inithead(&lost_batches);

   simple_mtx_lock(&queue->volcanic_inflight_mtx);
   if (list_is_empty(&queue->volcanic_inflight_bo_batches)) {
      pvr_volcanic_retire_busy_invalidate(queue);
      simple_mtx_unlock(&queue->volcanic_inflight_mtx);
      return VK_SUCCESS;
   }

   struct pvr_volcanic_deferred_bo_batch *head =
      list_first_entry(&queue->volcanic_inflight_bo_batches,
                       struct pvr_volcanic_deferred_bo_batch,
                       link);
   const bool head_is_seq = pvr_volcanic_batch_is_seq(head);
   const uint64_t head_seq =
      head_is_seq ? pvr_volcanic_batch_get_seq(head) : 0ULL;
   if (!force_poll && !fail_closed && (head->sync_fd >= 0 || head_is_seq)) {
      const uint64_t cur_completed =
         __atomic_load_n(&queue->volcanic_completed_seq, __ATOMIC_ACQUIRE);
      if (!(head_is_seq && cur_completed >= head_seq) &&
          pvr_volcanic_retire_busy_lookup(queue, head, cur_completed)) {
         simple_mtx_unlock(&queue->volcanic_inflight_mtx);
         return VK_SUCCESS;
      }
   }

   list_for_each_entry_safe (struct pvr_volcanic_deferred_bo_batch,
                             batch,
                             &queue->volcanic_inflight_bo_batches,
                             link) {
      if (pvr_volcanic_batch_is_seq(batch)) {
         const uint64_t bseq = pvr_volcanic_batch_get_seq(batch);
         const int poll_ret =
            (__atomic_load_n(&queue->volcanic_completed_seq, __ATOMIC_ACQUIRE) >=
             bseq)
               ? 1
               : pvr_volcanic_queue_seq_poll_ready_impl(
                    device, queue->vk.index_in_family, bseq, false, 0ULL, NULL);
         if (poll_ret == 0) {
            busy_head = batch;
            break;
         }

         list_del(&batch->link);
         batch->sync_fd = -1;
         retired_any = true;
         if (poll_ret < 0) {
            list_addtail(&batch->link, &lost_batches);
            lost = true;
            break;
         }

         list_addtail(&batch->link, &completed);
         continue;
      }

      if (batch->sync_fd < 0) {
         list_del(&batch->link);
         list_addtail(&batch->link, &lost_batches);
         retired_any = true;
         lost = true;
         continue;
      }

      const int poll_ret = pvr_sync_fd_poll_ready(batch->sync_fd);
      if (poll_ret == 0) {
         busy_head = batch;
         break;
      }

      list_del(&batch->link);
      close(batch->sync_fd);
      batch->sync_fd = -1;
      retired_any = true;
      if (poll_ret < 0) {
         list_addtail(&batch->link, &lost_batches);
         lost = true;
         break;
      }

      list_addtail(&batch->link, &completed);
   }
   if (retired_any)
      __atomic_fetch_add(&pvr_volcanic_retire_gen, 1ULL, __ATOMIC_RELEASE);
   if (busy_head && !lost && !fail_closed) {
      const uint64_t cur_completed =
         __atomic_load_n(&queue->volcanic_completed_seq, __ATOMIC_ACQUIRE);
      pvr_volcanic_retire_busy_record(queue, busy_head, cur_completed);
   } else {
      pvr_volcanic_retire_busy_invalidate(queue);
   }
   simple_mtx_unlock(&queue->volcanic_inflight_mtx);

   if (freed_any_out)
      *freed_any_out = !list_is_empty(&completed);

   list_for_each_entry_safe (struct pvr_volcanic_deferred_bo_batch,
                             batch,
                             &completed,
                             link) {
      list_del(&batch->link);
      pvr_volcanic_free_cmd_bo_batch(device, batch);
   }

   if (!list_is_empty(&lost_batches)) {
      pvr_volcanic_mark_unquiesced_loss(device);
      simple_mtx_lock(&device->rs_mtx);
      list_splicetail(&lost_batches, &device->volcanic_deferred_bo_batches);
      simple_mtx_unlock(&device->rs_mtx);
   }

   if (lost) {
      return vk_device_set_lost(&device->vk,
                                "inflight command batch fence error");
   }

   return VK_SUCCESS;
}

/* Drops the BO references of batches whose GPU work already finished, on
 * every queue. Returns true if any batch was freed. Only polls fence
 * state, so it is safe to call on allocation failure paths: still-running
 * batches keep their references, and completion is never waited for.
 */
static bool
pvr_volcanic_reclaim_completed_bo_batches(struct pvr_device *device)
{
   bool reclaimed = false;

   if (!device->queues)
      return false;

   for (uint32_t q = 0U; q < device->queue_count; q++) {
      bool freed = false;

      (void)pvr_volcanic_retire_queue_bo_batches(device,
                                                 &device->queues[q],
                                                 true,
                                                 &freed);
      reclaimed |= freed;
   }

   return reclaimed;
}

/* Waits for the oldest batch of any queue. Returns false if there is none or
 * it doesn't finish by the deadline.
 */
static bool pvr_volcanic_bo_batch_wait(struct pvr_device *device,
                                       int64_t deadline)
{
   if (!device->queues)
      return false;

   for (uint32_t q = 0U; q < device->queue_count; q++) {
      struct pvr_queue *queue = &device->queues[q];
      uint64_t seq = 0ULL;
      int fd = -1;

      simple_mtx_lock(&queue->volcanic_inflight_mtx);
      if (!list_is_empty(&queue->volcanic_inflight_bo_batches)) {
         const struct pvr_volcanic_deferred_bo_batch *batch =
            list_first_entry(&queue->volcanic_inflight_bo_batches,
                             struct pvr_volcanic_deferred_bo_batch,
                             link);
         if (pvr_volcanic_batch_is_seq(batch))
            seq = pvr_volcanic_batch_get_seq(batch);
         else
            fd = os_dupfd_cloexec(batch->sync_fd);
      }
      simple_mtx_unlock(&queue->volcanic_inflight_mtx);

      if (seq > 0ULL) {
         const int64_t left_ms = (deadline - os_time_get_nano()) / 1000000LL;
         pvr_volcanic_queue_wait_seq_timeout(device, q, seq, MAX2(left_ms, 0LL));
         return pvr_volcanic_queue_seq_poll_ready(device, q, seq) > 0;
      }
      if (fd >= 0) {
         const bool done = pvr_volcanic_sync_fd_wait_until(fd, deadline);
         close(fd);
         return done;
      }
   }

   return false;
}

/* Check for a loss that has already been detected. Takes no locks. */
static VkResult pvr_volcanic_device_check_lost(struct pvr_device *device)
{
   if (vk_device_is_lost_no_report(&device->vk))
      return VK_ERROR_DEVICE_LOST;

   if (p_atomic_read(&device->volcanic_unquiesced_loss) ||
       p_atomic_read(&device->ws->device_lost)) {
      pvr_volcanic_mark_unquiesced_loss(device);
      return vk_device_set_lost(&device->vk, "Volcanic device lost");
   }

   return VK_SUCCESS;
}

VkResult pvr_volcanic_device_check_status(struct vk_device *vk_device)
{
   struct pvr_device *device = container_of(vk_device, struct pvr_device, vk);

   const VkResult lost_result = pvr_volcanic_device_check_lost(device);
   if (lost_result != VK_SUCCESS)
      return lost_result;

   if (unlikely(__atomic_load_n(&device->compute_shmem_inflight_count,
                                __ATOMIC_ACQUIRE) > 0U)) {
      simple_mtx_lock(&device->compute_shmem_pool_mtx);
      for (unsigned q = 0U; q < ARRAY_SIZE(device->compute_shmem_inflight_slots); q++) {
         list_for_each_entry (struct pvr_volcanic_shmem_slot,
                              slot,
                              &device->compute_shmem_inflight_slots[q],
                              link) {
            if (slot->sync_fd >= 0) {
               int poll_ret = pvr_sync_fd_poll_ready(slot->sync_fd);
               if (poll_ret == 0)
                  break;
               if (poll_ret < 0) {
                  simple_mtx_unlock(&device->compute_shmem_pool_mtx);
                  pvr_volcanic_mark_unquiesced_loss(device);
                  return vk_device_set_lost(vk_device,
                                            "compute shared-memory slot fence error");
               }
            }
         }
      }
      simple_mtx_unlock(&device->compute_shmem_pool_mtx);
   }

   if (device->queues) {
      for (uint32_t q = 0U; q < device->queue_count; q++) {
         struct pvr_queue *queue = &device->queues[q];

         simple_mtx_lock(&queue->volcanic_inflight_mtx);
         list_for_each_entry (struct pvr_volcanic_deferred_bo_batch,
                              batch,
                              &queue->volcanic_inflight_bo_batches,
                              link) {
            if (pvr_volcanic_batch_is_seq(batch)) {
               const uint64_t bseq = pvr_volcanic_batch_get_seq(batch);
               if (__atomic_load_n(&queue->volcanic_completed_seq,
                                   __ATOMIC_ACQUIRE) < bseq) {
                  int poll_ret = pvr_volcanic_queue_seq_poll_ready_impl(
                     device, queue->vk.index_in_family, bseq, false, 0ULL, NULL);
                  if (poll_ret == 0)
                     break;
                  if (poll_ret < 0) {
                     simple_mtx_unlock(&queue->volcanic_inflight_mtx);
                     pvr_volcanic_mark_unquiesced_loss(device);
                     return vk_device_set_lost(vk_device,
                                               "inflight command batch fence error");
                  }
               }
            } else if (batch->sync_fd >= 0) {
               int poll_ret = pvr_sync_fd_poll_ready(batch->sync_fd);
               if (poll_ret == 0)
                  break;
               if (poll_ret < 0) {
                  simple_mtx_unlock(&queue->volcanic_inflight_mtx);
                  pvr_volcanic_mark_unquiesced_loss(device);
                  return vk_device_set_lost(vk_device,
                                            "inflight command batch fence error");
               }
            }
         }
         simple_mtx_unlock(&queue->volcanic_inflight_mtx);
      }
   }

   return VK_SUCCESS;
}

/* UINT64_MAX = uninitialized; 0 = unlimited; >0 = max timeout in ms. */
static uint64_t pvr_volcanic_max_timeout_ms = UINT64_MAX;

static uint64_t
pvr_volcanic_get_max_abs_timeout_ns(void)
{
   uint64_t ms = __atomic_load_n(&pvr_volcanic_max_timeout_ms, __ATOMIC_ACQUIRE);
   if (unlikely(ms == UINT64_MAX)) {
      int64_t val = debug_get_num_option("MESA_VK_MAX_TIMEOUT", 0);
      ms = val > 0 ? (uint64_t)val : 0ULL;
      __atomic_store_n(&pvr_volcanic_max_timeout_ms, ms, __ATOMIC_RELEASE);
   }

   if (ms == 0ULL || ms > UINT64_MAX / 1000000ULL)
      return UINT64_MAX;

   return (uint64_t)os_time_get_absolute_timeout(ms * 1000000ULL);
}

static VkResult
pvr_volcanic_wait_sync_with_timeout(struct pvr_queue *queue,
                                    struct vk_sync *wait_sync,
                                    bool advance_seq,
                                    uint64_t wait_seq)
{
   struct pvr_device *device = queue->device;
   if (!wait_sync)
      return VK_SUCCESS;

   struct pvr_diag_op_token diag_tok =
      PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
   VkResult res = VK_SUCCESS;
   const uint64_t overall_deadline = pvr_volcanic_get_max_abs_timeout_ns();
   for (;;) {
      VkResult interrupt_res = pvr_volcanic_queue_check_wait_interrupt(queue);
      if (interrupt_res != VK_SUCCESS) {
         res = interrupt_res;
         break;
      }

      const uint64_t poll_deadline =
         (uint64_t)os_time_get_absolute_timeout(10ULL * 1000ULL * 1000ULL);
      const uint64_t step_deadline = MIN2(poll_deadline, overall_deadline);
      VkResult result;
      {
         PVR_DIAG_SUPPRESS_FENCE_WAIT_SCOPE();
         result = vk_sync_wait(&device->vk,
                               wait_sync,
                               0,
                               VK_SYNC_WAIT_COMPLETE,
                               step_deadline);
      }
      if (result != VK_TIMEOUT) {
         res = result;
         break;
      }

      if (overall_deadline != UINT64_MAX &&
          (step_deadline == overall_deadline ||
           (uint64_t)os_time_get_nano() >= overall_deadline)) {
         res = vk_device_set_lost(&device->vk, "Maximum timeout exceeded!");
         break;
      }
   }
   if (res == VK_SUCCESS && advance_seq)
      pvr_volcanic_queue_advance_completed_seq(queue, wait_seq);
   PVR_DIAG_OP_END(diag_tok);
   return res;
}

VkResult
pvr_volcanic_wait_queue_sync_complete(struct pvr_queue *queue)
{
   struct pvr_device *device = queue->device;

   VkResult flush_res = pvr_volcanic_queue_ensure_wait_sync(device, queue);
   if (flush_res != VK_SUCCESS)
      return flush_res;

   simple_mtx_lock(&queue->volcanic_wait_sync_mtx);
   struct vk_sync *wait_sync = queue->volcanic_wait_sync;
   const uint64_t wait_seq = queue->volcanic_wait_sync_seq;
   simple_mtx_unlock(&queue->volcanic_wait_sync_mtx);
   VkResult res =
      pvr_volcanic_wait_sync_with_timeout(queue, wait_sync, true, wait_seq);
   if (res == VK_SUCCESS && queue->gfx_ctx) {
      struct pvr_volcanic_render_ctx *render_ctx =
         (struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
      pvr_volcanic_frag_write_set_clear(&render_ctx->pending_frag_writes);
      pvr_volcanic_render_ctx_clear_pre_gfx_compute_sync(device, queue);
   }
   return res;
}

static VkResult
pvr_volcanic_wait_geom_sync_complete(struct pvr_queue *queue)
{
   struct pvr_device *device = queue->device;
   struct vk_sync *geom_sync = queue->volcanic_geom_wait_sync;
   VkResult res =
      pvr_volcanic_wait_sync_with_timeout(queue, geom_sync, false, 0ULL);
   if (res == VK_SUCCESS && queue->volcanic_geom_wait_sync == geom_sync &&
       geom_sync != NULL) {
      pvr_volcanic_queue_release_sync(device, queue, geom_sync);
      queue->volcanic_geom_wait_sync = NULL;
      pvr_kick_prof_set_geom_wait_comp(queue->kick_prof, false);
   }
   return res;
}

static bool
pvr_volcanic_sub_cmd_only_needs_tess_cdm_wait(
   const struct pvr_queue *queue,
   const struct pvr_volcanic_sub_cmd *source)
{
   if (!queue->volcanic_geom_wait_sync ||
       !queue->volcanic_wait_sync_is_frag_only ||
       !queue->volcanic_wait_sync)
      return false;

   if (!source->gs_pre_compute_sub_cmd ||
       pvr_volcanic_effective_geom_wait_frag(queue, source) ||
       pvr_volcanic_effective_geom_wait_frag(queue,
                                             source->gs_pre_compute_sub_cmd) ||
       source->has_xfb_writes ||
       source->link.prev != &source->gs_pre_compute_sub_cmd->link ||
       source->gs_pre_compute_sub_cmd->writes_external_bo ||
       source->gs_pre_compute_sub_cmd->writes_imported_bo ||
       pvr_csb_is_empty(&source->gs_pre_compute_sub_cmd->control_stream))
      return false;

   return pvr_volcanic_sub_cmd_only_needs_tess_cdm_draws(source);
}

#define PVR_VOLCANIC_MAX_WRITTEN_IMPORTED_BOS 64U

struct pvr_volcanic_imp_sync_set {
   struct pvr_winsys_bo *bos[PVR_VOLCANIC_MAX_WRITTEN_IMPORTED_BOS];
   uint32_t count;
   bool fallback;
};

static inline void
pvr_volcanic_imp_sync_reset(struct pvr_volcanic_imp_sync_set *set)
{
   set->count = 0U;
   set->fallback = false;
}

static void
pvr_volcanic_imp_sync_collect(struct pvr_volcanic_imp_sync_set *set,
                              const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (!set || !sub_cmd || !sub_cmd->writes_imported_bo)
      return;
   if (sub_cmd->imp_sync_fallback || sub_cmd->written_imported_bos.size == 0U) {
      set->fallback = true;
      return;
   }
   util_dynarray_foreach(&sub_cmd->written_imported_bos,
                         struct pvr_winsys_bo *,
                         entry) {
      struct pvr_winsys_bo *bo = *entry;
      bool found = false;
      for (uint32_t i = 0U; i < set->count; i++) {
         if (set->bos[i] == bo) {
            found = true;
            break;
         }
      }
      if (found)
         continue;
      if (set->count >= ARRAY_SIZE(set->bos)) {
         set->fallback = true;
         return;
      }
      set->bos[set->count++] = bo;
   }
}

static VkResult pvr_volcanic_submit_indirect(struct pvr_queue *queue,
                                             struct pvr_volcanic_cmd_buffer *recorded,
                                             struct pvr_volcanic_sub_cmd *source,
                                             bool wait_for_args,
                                             bool request_geom_sync,
                                             uint32_t xfb_offsets[PVR_XFB_MAX_BUFFERS],
                                             struct pvr_volcanic_xfb_query_state *xfb_query,
                                             bool *ext_wait_pending_out,
                                             bool *imp_wait_pending_out,
                                             struct pvr_volcanic_imp_sync_set *imp_sync_out,
                                             bool *accepted_out)
{
   struct pvr_device *device = queue->device;
   /* Reclaim any completed work batches before expanding so repeated indirect
    * draws inside a single submit reuse cached tessellation scratch BOs.
    */
   VkResult retire_res =
      pvr_volcanic_retire_queue_bo_batches(device, queue, false, NULL);
   if (retire_res != VK_SUCCESS)
      return retire_res;
   bool cdm_only_wait = false;
   if (wait_for_args) {
      cdm_only_wait =
         pvr_volcanic_sub_cmd_only_needs_tess_cdm_wait(queue, source);
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INDIRECT);
      if (cdm_only_wait) {
         PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_ARGS);
         VkResult result = pvr_volcanic_wait_geom_sync_complete(queue);
         if (result != VK_SUCCESS)
            return result;
         /* Preserve volcanic_wait_sync, volcanic_wait_sync_is_frag_only,
          * ext_wait_pending_out, imp_wait_pending_out, and imp_sync_out so
          * Pass N stays chained behind Pass N-1's fragment work on the GPU.
          */
      } else {
         if (queue->volcanic_wait_sync)
            PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_ARGS);
         VkResult result = pvr_volcanic_wait_queue_sync_complete(queue);
         if (result != VK_SUCCESS)
            return result;
         if (ext_wait_pending_out)
            *ext_wait_pending_out = false;
         if (imp_wait_pending_out)
            *imp_wait_pending_out = false;
         if (imp_sync_out)
            pvr_volcanic_imp_sync_reset(imp_sync_out);
         pvr_volcanic_clear_geom_wait_sync(device, queue);
      }
   }
   struct pvr_volcanic_deferred_bo_batch *recorded_batch = NULL;
   VkResult batch_res =
      pvr_volcanic_alloc_cmd_bo_batch(device, recorded, &recorded_batch);
   if (batch_res != VK_SUCCESS)
      return batch_res;

   struct pvr_volcanic_cmd_buffer work = { 0 };
   memcpy(work.xfb.offsets, xfb_offsets, sizeof(work.xfb.offsets));
   if (xfb_query)
      work.xfb_query = *xfb_query;
   work.expand_queue = queue;
   work.expand_accepted = false;
   /* The large host-side draw caches are scratch, not part of the recorded
    * stream. An exclusively pending command buffer can lend their storage to
    * each expansion. Never reuse entries: their GPU addresses belong to the
    * previous pass. On generation wrap let the normal reset invalidate them.
    */
   const bool reuse_caches = !source->simultaneous_use &&
                             recorded->cache_gen != UINT32_MAX;
   work.cache_gen = 1U;
   if (reuse_caches) {
      work.cache_gen = ++recorded->cache_gen;
      work.caches = recorded->caches;
   }
   VkResult result = pvr_volcanic_expand_indirect_draws(&work, recorded, source);
   if (work.expand_accepted)
      *accepted_out = true;
   struct pvr_volcanic_deferred_bo_batch *work_batch = NULL;
   struct pvr_volcanic_sub_cmd *submitted_sub = NULL;
   struct pvr_volcanic_deferred_rt *deferred_rt = NULL;
   bool submitted = false;
   bool waited = false;
   if (result == VK_SUCCESS) {
      struct pvr_volcanic_sub_cmd *sub =
         list_last_entry(&work.sub_cmds, struct pvr_volcanic_sub_cmd, link);
      assert(sub->type == PVR_SUB_CMD_TYPE_GRAPHICS);
      if (sub->dce_handle_map) {
         result = pvr_volcanic_alloc_indirect_work_bo_batch(
            device, &work, sub->rt_dataset, &work_batch);
         if (result == VK_SUCCESS && sub->rt_dataset) {
            deferred_rt = vk_zalloc(&device->vk.alloc,
                                    sizeof(*deferred_rt),
                                    8,
                                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
            if (!deferred_rt)
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         /* The work batch already references the replay CSB. Chain CDM to
          * geometry through queue->volcanic_wait_sync, without a host wait.
          */
         bool replay = false;
         if (result == VK_SUCCESS && sub->gs_pre_compute_sub_cmd) {
            assert(sub->gs_pre_compute_sub_cmd->cdm_terminated);
            result = pvr_volcanic_submit_compute_sub_cmd_opts(
               device, queue, sub->gs_pre_compute_sub_cmd, cdm_only_wait,
               false);
            if (result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST) {
               *accepted_out = true;
               submitted = true;
               replay = true;
            }
         }
         if (result == VK_SUCCESS) {
            bool kicked = false;
            result = pvr_volcanic_submit_graphics_sub_cmd(device,
                                                          queue,
                                                          sub,
                                                          true,
                                                          request_geom_sync,
                                                          false,
                                                          ext_wait_pending_out,
                                                          imp_wait_pending_out,
                                                          &kicked);
            if (kicked) {
               submitted = true;
               *accepted_out = true;
               submitted_sub = sub;
            }
            if (result == VK_SUCCESS && (kicked || replay)) {
               bool deferred_ok = false;
               if (work.xfb_counter_writes.size == 0U &&
                   work.xfb_query_writes.size == 0U &&
                   queue->volcanic_wait_sync) {
                  int batch_fd = -1;
                  if (vk_sync_export_sync_file(&device->vk,
                                               queue->volcanic_wait_sync,
                                               &batch_fd) == VK_SUCCESS) {
                     if (batch_fd < 0) {
                        deferred_ok = true;
                     } else {
                        int rec_fd = -1;
                        if (recorded_batch && work_batch)
                           rec_fd = dup(batch_fd);
                        if (!recorded_batch || !work_batch || rec_fd >= 0) {
                           if (work_batch) {
                              list_splicetail(&work.suballoc_bo_list,
                                              &work_batch->suballoc_bos);
                              list_inithead(&work.suballoc_bo_list);
                              work_batch->sync_fd = batch_fd;
                              batch_fd = -1;
                           }
                           if (recorded_batch) {
                              recorded_batch->sync_fd =
                                 (rec_fd >= 0) ? rec_fd : batch_fd;
                              if (rec_fd < 0)
                                 batch_fd = -1;
                           }
                           if (batch_fd >= 0)
                              close(batch_fd);
                           simple_mtx_lock(&queue->volcanic_inflight_mtx);
                           if (recorded_batch) {
                              list_addtail(&recorded_batch->link,
                                           &queue->volcanic_inflight_bo_batches);
                              recorded_batch = NULL;
                           }
                           if (work_batch) {
                              list_addtail(&work_batch->link,
                                           &queue->volcanic_inflight_bo_batches);
                              work_batch = NULL;
                           }
                           simple_mtx_unlock(&queue->volcanic_inflight_mtx);
                           deferred_ok = true;
                        } else {
                           close(batch_fd);
                        }
                     }
                  }
               }
               if (deferred_ok) {
                  if (imp_sync_out && imp_wait_pending_out &&
                      *imp_wait_pending_out && sub->writes_imported_bo) {
                     pvr_volcanic_imp_sync_collect(imp_sync_out, sub);
                  }
                  waited = true;
               } else {
                  PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INDIRECT);
                  if (queue->volcanic_wait_sync)
                     PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_TAIL);
                  result = pvr_volcanic_wait_queue_sync_complete(queue);
                  if (result == VK_SUCCESS) {
                     if (ext_wait_pending_out)
                        *ext_wait_pending_out = false;
                     if (imp_wait_pending_out)
                        *imp_wait_pending_out = false;
                     if (imp_sync_out)
                        pvr_volcanic_imp_sync_reset(imp_sync_out);
                     waited = true;
                  }
               }
            } else if (replay && !kicked) {
               /* Graphics submit failed after replay compute was accepted. */
               PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INDIRECT);
               if (queue->volcanic_wait_sync)
                  PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_ERR);
               VkResult wait = pvr_volcanic_wait_queue_sync_complete(queue);
               waited = wait == VK_SUCCESS;
               if (waited) {
                  if (ext_wait_pending_out)
                     *ext_wait_pending_out = false;
                  if (imp_wait_pending_out)
                     *imp_wait_pending_out = false;
                  if (imp_sync_out)
                     pvr_volcanic_imp_sync_reset(imp_sync_out);
               } else {
                  result = wait;
               }
            } else if (result == VK_SUCCESS) {
               waited = true;
            }
         }
      }
   }
   if (result == VK_SUCCESS)
      result = pvr_volcanic_write_xfb_counters(&work, accepted_out);
   memcpy(xfb_offsets, work.xfb.offsets, sizeof(work.xfb.offsets));
   if (xfb_query)
      *xfb_query = work.xfb_query;
   if (submitted && !waited) {
      /* GPU may still be reading expanded streams/tables, direct-draw state
       * referenced from recorded, or the render-target dataset; retain all
       * backing allocations (without mutating recorded) until teardown.
       */
      pvr_volcanic_mark_unquiesced_loss(device);
      if (recorded_batch) {
         pvr_volcanic_retain_cmd_bo_batch(device, recorded_batch);
         recorded_batch = NULL;
      }
      if (work_batch) {
         pvr_volcanic_retain_cmd_bo_batch(device, work_batch);
         work_batch = NULL;
      }
      simple_mtx_lock(&device->rs_mtx);
      list_splicetail(&work.bo_list, &device->volcanic_deferred_bos);
      list_splicetail(&work.suballoc_bo_list,
                      &device->volcanic_deferred_suballoc_bos);
      list_inithead(&work.bo_list);
      list_inithead(&work.suballoc_bo_list);
      if (submitted_sub && submitted_sub->rt_dataset && deferred_rt) {
         deferred_rt->rt_dataset = submitted_sub->rt_dataset;
         list_addtail(&deferred_rt->link,
                      &device->volcanic_deferred_rt_datasets);
         submitted_sub->rt_dataset = NULL;
         deferred_rt = NULL;
      }
      simple_mtx_unlock(&device->rs_mtx);
      result = vk_device_set_lost(&device->vk,
                                  "indirect draw fence wait failed (%d)",
                                  result);
   }
   pvr_volcanic_free_cmd_bo_batch(device, work_batch);
   pvr_volcanic_free_cmd_bo_batch(device, recorded_batch);
   if (deferred_rt)
      vk_free(&device->vk.alloc, deferred_rt);
   if (reuse_caches) {
      recorded->caches = work.caches;
      work.caches = NULL;
   }
   pvr_volcanic_cmd_buffer_reset_state(&work);
   return result;
}

static VkResult pvr_volcanic_submit_transfer_sub_cmd(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   bool *accepted_out)
{
   /* The previous GPU job or merged semaphore wait owns this dependency.
    * vk_sync_wait handles DRM syncobjs that implement only wait_many.
    */
   if (queue->volcanic_wait_sync ||
       __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE) <
          __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_ACQUIRE)) {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_TRANSFER);
      VkResult result = pvr_volcanic_wait_queue_sync_complete(queue);
      if (result != VK_SUCCESS)
         return result;
   }
   pvr_volcanic_clear_geom_wait_sync(device, queue);
   pvr_volcanic_render_ctx_mark_frag_writes_unknown(queue);
   return pvr_volcanic_execute_transfer_sub_cmd(device, queue, sub_cmd, accepted_out);
}

static VkResult pvr_volcanic_wait_prior_gpu_for_query(struct pvr_device *device,
                                                      struct pvr_queue *queue)
{
   if (queue->volcanic_wait_sync) {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_QUERY);
      VkResult result = pvr_volcanic_wait_queue_sync_complete(queue);
      if (result != VK_SUCCESS)
         return result;
   }
   pvr_volcanic_clear_geom_wait_sync(device, queue);
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_copy_query_results_to_buffer(
   struct pvr_device *device,
   struct pvr_queue *queue,
   const struct pvr_volcanic_query_op *op,
   bool *accepted_out)
{
   VK_FROM_HANDLE(pvr_query_pool, pool, op->query_pool);
   VK_FROM_HANDLE(pvr_buffer, dst, op->dst_buffer);
   if (!pool || !dst || !dst->vma || !dst->vma->bo)
      return VK_ERROR_MEMORY_MAP_FAILED;

   const uint32_t value_count = MAX2(1U, pool->query_report_count);
   const VkDeviceSize elem_size =
      ((op->flags & VK_QUERY_RESULT_64_BIT) ? sizeof(uint64_t)
                                           : sizeof(uint32_t)) *
      (value_count + ((op->flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ? 1U : 0U));
   const VkDeviceSize copy_span =
      op->query_count > 1U ? (op->query_count - 1U) * op->stride + elem_size
                           : elem_size;
   if (op->dst_offset > dst->vk.size ||
       copy_span > dst->vk.size - op->dst_offset)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   const bool preserve =
      (op->query_count > 1U && op->stride > elem_size) ||
      !(op->flags & VK_QUERY_RESULT_PARTIAL_BIT);
   struct pvr_volcanic_bo_cpu_view view = { 0 };
   VkResult result = pvr_volcanic_bo_cpu_view_map(
      device,
      queue,
      dst->vma->bo,
      dst->dev_addr.addr + op->dst_offset,
      dst->vma->bo_offset + op->dst_offset,
      copy_span,
      true,
      preserve,
      &view);
   if (result != VK_SUCCESS)
      return result;

   uint8_t *out = (uint8_t *)view.data;
   for (uint32_t i = 0U; i < op->query_count; i++) {
      const uint32_t query_idx = op->first_query + i;
      uint64_t values[2] = { 0ULL, 0ULL };
      uint32_t got_count = 0U;
      bool available = false;
      result = pvr_query_get_results(
         device,
         pool,
         query_idx,
         (op->flags & VK_QUERY_RESULT_WAIT_BIT) != 0U,
         values,
         &got_count,
         &available);
      if (result != VK_SUCCESS)
         break;

      if (available || (op->flags & VK_QUERY_RESULT_PARTIAL_BIT)) {
         for (uint32_t r = 0U; r < got_count; r++)
            pvr_write_query_to_buffer(out, op->flags, r, values[r]);
      }
      if (op->flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
         pvr_write_query_to_buffer(out, op->flags, got_count, available ? 1ULL : 0ULL);

      out += op->stride;
   }

   VkResult unmap_res =
      pvr_volcanic_bo_cpu_view_unmap(device, queue, &view, accepted_out);
   return result != VK_SUCCESS ? result : unmap_res;
}

/* Write a timestamp once all prior work on the queue has completed.
 *
 * Neither kernel interface has a known way to attach a timestamp write to a
 * job. The Services timer query keeps device-wide state and applies to the next
 * kick from any process, so it cannot back queries. The value is instead the
 * time at which the kernel signaled the fence covering the prior work, in
 * CLOCK_MONOTONIC nanoseconds. Every stage uses that point, because an
 * implementation may latch a timestamp at any later stage than requested.
 *
 * A fence time is only meaningful if the GPU was the last to do work for this
 * submission. kick_floor_ns is then a host time preceding that kick. It is zero
 * if the host was last, in which case the prior GPU work may have finished long
 * ago and the timestamp cannot precede the current time.
 */
static VkResult pvr_volcanic_write_timestamp(struct pvr_device *device,
                                             struct pvr_queue *queue,
                                             struct pvr_query_pool *pool,
                                             uint32_t query,
                                             uint64_t kick_floor_ns)
{
   VkResult result = pvr_volcanic_queue_ensure_wait_sync(device, queue);
   if (result != VK_SUCCESS)
      return result;

   int sync_fd = -1;
   if (queue->volcanic_wait_sync &&
       vk_sync_export_sync_file(&device->vk,
                                queue->volcanic_wait_sync,
                                &sync_fd) != VK_SUCCESS) {
      sync_fd = -1;
      result = pvr_volcanic_wait_prior_gpu_for_query(device, queue);
      if (result != VK_SUCCESS)
         return result;
   }

   /* Polling also makes the kernel signal the fence from its completion
    * interrupt, rather than when something next looks at it.
    */
   const int ready = sync_fd >= 0 ? pvr_sync_fd_poll_ready(sync_fd) : 1;
   if (ready < 0)
      goto err_fence;

   if (queue->volcanic_ts_order_fd >= 0 &&
       pvr_sync_fd_poll_ready(queue->volcanic_ts_order_fd) != 0) {
      uint64_t prior_ns;
      (void)pvr_sync_fd_get_signal_time(queue->volcanic_ts_order_fd, &prior_ns);
      queue->volcanic_ts_floor_ns = MAX2(queue->volcanic_ts_floor_ns, prior_ns);
      close(queue->volcanic_ts_order_fd);
      queue->volcanic_ts_order_fd = -1;
   }

   uint64_t now_ns = (uint64_t)os_time_get_nano();

   if (sync_fd >= 0 && (ready == 0 || queue->volcanic_ts_order_fd >= 0)) {
      const uint64_t floor_ns =
         MAX2(queue->volcanic_ts_floor_ns,
              kick_floor_ns != 0ULL ? kick_floor_ns : now_ns);
      const int next_fd = os_dupfd_cloexec(sync_fd);
      const int order_fd = queue->volcanic_ts_order_fd >= 0
                              ? os_dupfd_cloexec(queue->volcanic_ts_order_fd)
                              : -1;

      if (pvr_query_pool_defer_volcanic_ts(
             device, pool, query, sync_fd, order_fd, floor_ns)) {
         queue->volcanic_ts_floor_ns = floor_ns;
         if (next_fd >= 0) {
            if (sync_accumulate("pvr-ts",
                                &queue->volcanic_ts_order_fd,
                                next_fd) != 0) {
               close(queue->volcanic_ts_order_fd);
               queue->volcanic_ts_order_fd = os_dupfd_cloexec(next_fd);
            }
            close(next_fd);
         }
         return VK_SUCCESS;
      }

      if (next_fd >= 0)
         close(next_fd);
      if (order_fd >= 0)
         close(order_fd);
      result = pvr_volcanic_wait_prior_gpu_for_query(device, queue);
      if (result != VK_SUCCESS) {
         close(sync_fd);
         return result;
      }
      now_ns = (uint64_t)os_time_get_nano();
   }

   uint64_t value_ns = 0ULL;
   if (sync_fd >= 0) {
      if (pvr_sync_fd_get_signal_time(sync_fd, &value_ns) < 0)
         goto err_fence;
      close(sync_fd);
   }
   /* Work kicked by this submission cannot have completed before it, so an
    * older time comes from a fence that lost its own, such as a merged one.
    */
   if (kick_floor_ns == 0ULL || value_ns < kick_floor_ns)
      value_ns = now_ns;
   value_ns = MAX2(value_ns, queue->volcanic_ts_floor_ns);
   queue->volcanic_ts_floor_ns = value_ns;

   pvr_query_pool_clear_volcanic_ts(pool, query, 1U);
   volatile uint64_t *ts_out = pvr_bo_suballoc_get_map_addr(pool->result_buffer);
   volatile uint32_t *avail_out =
      pvr_bo_suballoc_get_map_addr(pool->availability_buffer);
   ts_out[query] = value_ns;
   __sync_synchronize();
   avail_out[query] = 1U;
   return VK_SUCCESS;

err_fence:
   close(sync_fd);
   pvr_volcanic_mark_unquiesced_loss(device);
   return vk_device_set_lost(&device->vk, "query timestamp fence error");
}

static VkResult pvr_volcanic_execute_query_ops(
   struct pvr_device *device,
   struct pvr_queue *queue,
   const struct util_dynarray *ops_arr,
   uint64_t *kick_floor_ns,
   struct pvr_volcanic_xfb_query_state *xfb_query,
   bool *accepted_out)
{
   bool waited_for_visibility = false;
   util_dynarray_foreach (ops_arr, struct pvr_volcanic_query_op, op) {
      switch (op->kind) {
      case PVR_VOLCANIC_QUERY_OP_BEGIN_XFB: {
         VK_FROM_HANDLE(pvr_query_pool, pool, op->query_pool);
         if (xfb_query && pool && op->query_stream < PVR_VOLCANIC_XFB_MAX_STREAMS &&
             op->first_query < pool->query_count) {
            xfb_query->streams[op->query_stream] = (struct pvr_volcanic_xfb_query_slot){
               .pool = pool,
               .query = op->first_query,
            };
            xfb_query->active_mask |= BITFIELD_BIT(op->query_stream);
         }
         break;
      }
      case PVR_VOLCANIC_QUERY_OP_END_XFB: {
         VK_FROM_HANDLE(pvr_query_pool, pool, op->query_pool);
         if (xfb_query && pool && op->query_stream < PVR_VOLCANIC_XFB_MAX_STREAMS &&
             (xfb_query->active_mask & BITFIELD_BIT(op->query_stream))) {
            VkResult result = pvr_volcanic_wait_prior_gpu_for_query(device, queue);
            if (result != VK_SUCCESS)
               return result;
            const struct pvr_volcanic_xfb_query_slot *slot =
               &xfb_query->streams[op->query_stream];
            pvr_query_pool_write_xfb_result(slot->pool,
                                            slot->query,
                                            slot->prims_written,
                                            slot->prims_needed);
            xfb_query->active_mask &= ~BITFIELD_BIT(op->query_stream);
            xfb_query->streams[op->query_stream].pool = NULL;
            if (accepted_out)
               *accepted_out = true;
         }
         break;
      }
      case PVR_VOLCANIC_QUERY_OP_END_OCCLUSION: {
         VK_FROM_HANDLE(pvr_query_pool, pool, op->query_pool);
         if (!pool || !pool->availability_buffer ||
             op->first_query >= pool->query_count || op->query_count == 0U)
            continue;
         const uint32_t count =
            MIN2(op->query_count, pool->query_count - op->first_query);
         /* The fragment fence covers all ISP writes in this render. Defer
          * availability behind its sync_file so submission does not stall.
          */
         if (!waited_for_visibility &&
             (queue->volcanic_wait_sync ||
              __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE) <
                 __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_ACQUIRE))) {
            VkResult flush_res =
               pvr_volcanic_queue_ensure_wait_sync(device, queue);
            if (flush_res != VK_SUCCESS)
               return flush_res;
            if (device->ws->features.volcanic_direct_kmd_info &&
                queue->volcanic_wait_sync) {
               /* Fast zero-timeout poll avoids export_sync_file() dup()/close()
                * when the preceding render fence has already signaled.
                */
               VkResult ready_res = vk_sync_wait(&device->vk,
                                                 queue->volcanic_wait_sync,
                                                 0,
                                                 VK_SYNC_WAIT_COMPLETE,
                                                 0);
               if (ready_res == VK_SUCCESS) {
                  pvr_query_pool_clear_volcanic_ts(pool, op->first_query, count);
                  uint32_t *available =
                     pvr_bo_suballoc_get_map_addr(pool->availability_buffer);
                  __sync_synchronize();
                  for (uint32_t i = 0; i < count; i++)
                     p_atomic_set(&available[op->first_query + i], 1U);
                  break;
               }
               if (ready_res != VK_TIMEOUT)
                  return ready_res;
            }
            int sync_fd = -1;
            VkResult exp_res = vk_sync_export_sync_file(
               &device->vk, queue->volcanic_wait_sync, &sync_fd);
            if (exp_res != VK_SUCCESS) {
               VkResult wait_res =
                  pvr_volcanic_wait_prior_gpu_for_query(device, queue);
               if (wait_res != VK_SUCCESS)
                  return wait_res;
               waited_for_visibility = true;
            } else if (sync_fd >= 0) {
               const int poll_ret = pvr_sync_fd_poll_ready(sync_fd);
               if (poll_ret == 0) {
                  if (pvr_query_pool_defer_volcanic_occlusion(
                         device, pool, op->first_query, count, sync_fd)) {
                     break;
                  }
                  close(sync_fd);
                  VkResult wait_res =
                     pvr_volcanic_wait_prior_gpu_for_query(device, queue);
                  if (wait_res != VK_SUCCESS)
                     return wait_res;
                  waited_for_visibility = true;
               } else {
                  close(sync_fd);
                  if (poll_ret < 0) {
                     pvr_volcanic_mark_unquiesced_loss(device);
                     return vk_device_set_lost(&device->vk,
                                               "query occlusion fence error");
                  }
               }
            }
         }
         pvr_query_pool_clear_volcanic_ts(pool, op->first_query, count);
         uint32_t *available =
            pvr_bo_suballoc_get_map_addr(pool->availability_buffer);
         __sync_synchronize();
         for (uint32_t i = 0; i < count; i++)
            p_atomic_set(&available[op->first_query + i], 1U);
         break;
      }
      case PVR_VOLCANIC_QUERY_OP_WRITE_TIMESTAMP: {
         VK_FROM_HANDLE(pvr_query_pool, pool, op->query_pool);
         if (!pool || op->first_query >= pool->query_count ||
             !pool->result_buffer || !pool->availability_buffer)
            continue;
         VkResult ts_res = pvr_volcanic_write_timestamp(device,
                                                        queue,
                                                        pool,
                                                        op->first_query,
                                                        *kick_floor_ns);
         if (ts_res != VK_SUCCESS)
            return ts_res;
         if (accepted_out)
            *accepted_out = true;
         break;
      }
      case PVR_VOLCANIC_QUERY_OP_RESET_POOL: {
         VK_FROM_HANDLE(pvr_query_pool, pool, op->query_pool);
         if (pool && (pool->query_type == VK_QUERY_TYPE_TIMESTAMP ||
                      pool->query_type == VK_QUERY_TYPE_OCCLUSION)) {
            uint32_t pending = p_atomic_read(&pool->volcanic_gpu_copy_pending);
            if (pending != 0U) {
               VkResult wait_res =
                  pvr_volcanic_wait_prior_gpu_for_query(device, queue);
               if (wait_res != VK_SUCCESS)
                  return wait_res;
               p_atomic_cmpxchg(&pool->volcanic_gpu_copy_pending, pending, 0U);
            }
            if (pool->query_type == VK_QUERY_TYPE_OCCLUSION) {
               VkResult pend_res = pvr_query_pool_wait_volcanic_pending(
                  device, pool, op->first_query, op->query_count);
               if (pend_res != VK_SUCCESS)
                  return pend_res;
            }
         } else {
            VkResult wait_res =
               pvr_volcanic_wait_prior_gpu_for_query(device, queue);
            if (wait_res != VK_SUCCESS)
               return wait_res;
         }
         pvr_ResetQueryPool(pvr_device_to_handle(device),
                            op->query_pool,
                            op->first_query,
                            op->query_count);
         if (accepted_out)
            *accepted_out = true;
         break;
      }
      case PVR_VOLCANIC_QUERY_OP_FLUSH_TIMESTAMPS: {
         VK_FROM_HANDLE(pvr_query_pool, pool, op->query_pool);
         if (!pool || op->first_query >= pool->query_count)
            continue;
         if (pool->query_type == VK_QUERY_TYPE_TIMESTAMP) {
            const uint32_t end =
               MIN2(pool->query_count, op->first_query + op->query_count);
            const bool wait = (op->flags & VK_QUERY_RESULT_WAIT_BIT) != 0U ||
                              op->gpu_copy_pending;
            for (uint32_t q = op->first_query; q < end; q++) {
               VkResult res =
                  pvr_query_pool_resolve_volcanic_ts(device, pool, q, wait);
               if (res != VK_SUCCESS)
                  return res;
            }
         }
         if (op->gpu_copy_pending)
            p_atomic_inc(&pool->volcanic_gpu_copy_pending);
         if (accepted_out)
            *accepted_out = true;
         break;
      }
      case PVR_VOLCANIC_QUERY_OP_COPY_RESULTS: {
         VkResult wait_res =
            pvr_volcanic_wait_prior_gpu_for_query(device, queue);
         if (wait_res != VK_SUCCESS)
            return wait_res;
         VkResult copy_res =
            pvr_volcanic_copy_query_results_to_buffer(device, queue, op, accepted_out);
         if (copy_res != VK_SUCCESS)
            return copy_res;
         *kick_floor_ns = 0ULL;
         if (accepted_out)
            *accepted_out = true;
         break;
      }
      }
   }
   return VK_SUCCESS;
}

struct pvr_volcanic_tess_ovf_guard {
   struct list_head link;
   struct pvr_volcanic_cmd_buffer *recorded;
   struct pvr_volcanic_sub_cmd *source;
   struct pvr_volcanic_deferred_bo_batch *recorded_batch;
   uint64_t submit_id;
   uint32_t submit_cb_idx;
   int cdm_sync_fd;
   int done_sync_fd;
   bool cdm_sync_is_fallback;
   uint32_t draw_cmd_count;
   struct pvr_volcanic_tess_draw_cmd **draw_cmds;
};

static bool
pvr_volcanic_range_sets_overlap(
   uint8_t count_a,
   const uint64_t addrs_a[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES],
   const uint64_t ends_a[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES],
   uint8_t count_b,
   const uint64_t addrs_b[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES],
   const uint64_t ends_b[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES])
{
   for (uint8_t i = 0U; i < count_a; i++) {
      for (uint8_t j = 0U; j < count_b; j++) {
         if (addrs_a[i] < ends_b[j] && addrs_b[j] < ends_a[i])
            return true;
      }
   }
   return false;
}

static bool
pvr_volcanic_sub_cmd_is_guard_ordered(
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   return (sub_cmd->type != PVR_SUB_CMD_TYPE_COMPUTE &&
           sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS) ||
          sub_cmd->query_ops.size != 0U ||
          !pvr_volcanic_timestamp_ops_spec_safe(&sub_cmd->pre_timestamp_ops) ||
          !pvr_volcanic_timestamp_ops_spec_safe(&sub_cmd->post_timestamp_ops);
}

static bool
pvr_volcanic_tess_guard_conflicts_sub_cmd(
   const struct pvr_volcanic_tess_ovf_guard *guard,
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_sub_cmd *sub_cmd,
   bool ordered,
   bool needs_cpu_arg_wait,
   uint64_t submit_id,
   uint32_t submit_cb_idx,
   bool same_queue)
{
   if (guard->recorded == cmd_buffer &&
       (!same_queue ||
        guard->submit_id != submit_id ||
        guard->submit_cb_idx != submit_cb_idx)) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_SAME_CB);
      return true;
   }

   if (ordered) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_ORDERED);
      return true;
   }
   if (sub_cmd->has_mem_write || sub_cmd->has_storage_image_write ||
       sub_cmd->has_xfb_writes || sub_cmd->writes_external_bo ||
       sub_cmd->writes_imported_bo) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_MEM_WRITE);
      return true;
   }

   /* Geometry/tess pre-compute passes write only their own fresh scratch BOs
    * (never app memory or attachments), so they cannot race with a replay.
    */
   if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
       sub_cmd->is_gs_pre_compute &&
       sub_cmd->tess_grid_vbos == 0U &&
       !sub_cmd->wait_idle_before && !sub_cmd->wait_idle_after)
      return false;

   /* A graphics pass may pass a pending guard only when its written
    * attachments AND all sampled/texel descriptor reads are proven disjoint
    * from the guarded pass's written attachments (fail-closed on any unknown).
    */
   if (sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_NON_GFX);
      return true;
   }
   if (sub_cmd->wait_idle_before || sub_cmd->wait_idle_after) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_WAIT_IDLE);
      return true;
   }
   if (needs_cpu_arg_wait) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_CPU_ARG);
      return true;
   }
   if (sub_cmd->vis_test_base.addr != 0ULL) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_VIS_TEST);
      return true;
   }
   if (!sub_cmd->frag_writes_recorded || sub_cmd->frag_writes_unknown) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_NO_FRAG_WR);
      return true;
   }
   if (sub_cmd->gfx_read_unknown) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_GFX_RD_UNK);
      return true;
   }
   if (!guard->source || !guard->source->frag_writes_recorded ||
       guard->source->frag_writes_unknown) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_SRC_WR_UNK);
      return true;
   }

   const struct pvr_volcanic_sub_cmd *src = guard->source;
   if (pvr_volcanic_range_sets_overlap(src->frag_writes_count,
                                       src->frag_writes_addrs,
                                       src->frag_writes_ends,
                                       sub_cmd->frag_writes_count,
                                       sub_cmd->frag_writes_addrs,
                                       sub_cmd->frag_writes_ends)) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_OVL_WW);
      return true;
   }

   if (pvr_volcanic_range_sets_overlap(src->frag_writes_count,
                                       src->frag_writes_addrs,
                                       src->frag_writes_ends,
                                       sub_cmd->gfx_read_count,
                                       sub_cmd->gfx_read_addrs,
                                       sub_cmd->gfx_read_ends)) {
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_OVL_RW);
      return true;
   }

   return false;
}

static bool
pvr_volcanic_sync_fd_is_ready(int fd)
{
   if (fd < 0)
      return true;
   struct pollfd pfd = {
      .fd = fd,
      .events = POLLIN,
   };
   int ret;
   do {
      ret = poll(&pfd, 1, 0);
   } while (ret < 0 && errno == EINTR);
   return ret > 0;
}

static VkResult
pvr_volcanic_wait_sync_fd_blocking(struct pvr_device *device, int fd)
{
   if (fd < 0)
      return VK_SUCCESS;
   /* Only used to resolve speculative indirect tessellation draws. */
   PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INDIRECT);
   struct pvr_diag_op_token diag_tok =
      PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
   struct pollfd pfd = {
      .fd = fd,
      .events = POLLIN,
   };
   int ret;
   do {
      ret = poll(&pfd, 1, -1);
   } while (ret < 0 && errno == EINTR);
   PVR_DIAG_OP_END(diag_tok);
   if (ret <= 0 || pvr_sync_fd_check_revents(fd, pfd.revents) < 0) {
      const int err = errno;
      pvr_volcanic_mark_unquiesced_loss(device);
      return vk_device_set_lost(&device->vk,
                                "speculative tess sync_file wait failed (%d)",
                                err);
   }
   return VK_SUCCESS;
}

static void
pvr_volcanic_free_tess_guard(struct pvr_device *device,
                             struct pvr_volcanic_tess_ovf_guard *guard)
{
   if (!guard)
      return;
   if (guard->cdm_sync_fd >= 0)
      close(guard->cdm_sync_fd);
   if (guard->done_sync_fd >= 0)
      close(guard->done_sync_fd);
   if (guard->recorded_batch)
      pvr_volcanic_free_cmd_bo_batch(device, guard->recorded_batch);
   vk_free(&device->vk.alloc, guard->draw_cmds);
   vk_free(&device->vk.alloc, guard);
}

static bool
pvr_volcanic_tess_guard_overflowed(
   const struct pvr_volcanic_tess_ovf_guard *guard)
{
   for (uint32_t i = 0U; i < guard->draw_cmd_count; i++) {
      if (guard->draw_cmds[i] && guard->draw_cmds[i]->overflow != 0U)
         return true;
   }
   return false;
}

static VkResult
pvr_volcanic_replay_tess_guard(struct pvr_queue *queue,
                               struct pvr_volcanic_tess_ovf_guard *guard)
{
   struct pvr_device *device = queue->device;
   VkResult res = pvr_volcanic_wait_sync_fd_blocking(device, guard->done_sync_fd);
   if (res != VK_SUCCESS)
      return res;

   uint32_t xfb_offsets[PVR_XFB_MAX_BUFFERS] = { 0 };
   bool ext_wait_pending = false;
   bool imp_wait_pending = false;
   bool accepted = false;
   res = pvr_volcanic_submit_indirect(queue,
                                      guard->recorded,
                                      guard->source,
                                      false,
                                      false,
                                      xfb_offsets,
                                      NULL,
                                      &ext_wait_pending,
                                      &imp_wait_pending,
                                      NULL,
                                      &accepted);
   if (res == VK_SUCCESS) {
      /* Wait for the overflow replay and immediately retire its work batch so
       * consecutive overflow replays reuse cached tessellation scratch BOs
       * instead of stacking multiple replays in flight.
       */
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INDIRECT);
      res = pvr_volcanic_wait_queue_sync_complete(queue);
      if (res == VK_SUCCESS) {
         VkResult retire_res =
            pvr_volcanic_retire_queue_bo_batches(device, queue, true, NULL);
         if (retire_res != VK_SUCCESS)
            res = retire_res;
      }
   }
   return res;
}

static VkResult
pvr_volcanic_drain_tess_guard_lists(struct pvr_queue *queue,
                                    bool wait,
                                    bool cdm_only,
                                    bool submit_mtx_held,
                                    struct list_head *to_replay,
                                    struct list_head *to_free)
{
   struct pvr_device *device = queue->device;
   VkResult result = VK_SUCCESS;
   if (!list_is_empty(to_replay)) {
      if (!submit_mtx_held)
         simple_mtx_lock(&queue->volcanic_tess_submit_mtx);
      list_for_each_entry_safe (struct pvr_volcanic_tess_ovf_guard,
                                guard,
                                to_replay,
                                link) {
         if (result == VK_SUCCESS) {
            if (wait) {
               const int fd = cdm_only ? guard->cdm_sync_fd : guard->done_sync_fd;
               if (cdm_only && PVR_DIAG_ENABLED()) {
                  if (guard->cdm_sync_is_fallback)
                     PVR_DIAG_TESS_CDM_FALLBACK_ADD();
                  const bool ready = pvr_volcanic_sync_fd_is_ready(fd);
                  const uint64_t t0 = ready ? 0U : (uint64_t)os_time_get_nano();
                  result = pvr_volcanic_wait_sync_fd_blocking(device, fd);
                  if (ready) {
                     PVR_DIAG_TESS_CDM_READY_ADD();
                  } else {
                     const uint64_t t1 = (uint64_t)os_time_get_nano();
                     PVR_DIAG_TESS_CDM_BLOCKED_ADD(t1 > t0 ? t1 - t0 : 0U);
                  }
               } else {
                  result = pvr_volcanic_wait_sync_fd_blocking(device, fd);
               }
            }
            if (result == VK_SUCCESS &&
                pvr_volcanic_tess_guard_overflowed(guard)) {
               PVR_DIAG_TESS_OVF_TRUE_ADD();
               PVR_DIAG_TESS_REPLAY_ADD();
               result = pvr_volcanic_replay_tess_guard(queue, guard);
            }
         }
         list_del(&guard->link);
         __atomic_sub_fetch(&queue->volcanic_tess_ovf_guard_count, 1,
                            __ATOMIC_RELEASE);
         pvr_volcanic_free_tess_guard(device, guard);
      }
      if (!submit_mtx_held)
         simple_mtx_unlock(&queue->volcanic_tess_submit_mtx);
   }

   list_for_each_entry_safe (struct pvr_volcanic_tess_ovf_guard,
                             guard,
                             to_free,
                             link) {
      if (cdm_only && PVR_DIAG_ENABLED())
         PVR_DIAG_TESS_CDM_READY_ADD();
      list_del(&guard->link);
      __atomic_sub_fetch(&queue->volcanic_tess_ovf_guard_count, 1,
                         __ATOMIC_RELEASE);
      pvr_volcanic_free_tess_guard(device, guard);
   }
   return result;
}

static VkResult
pvr_volcanic_queue_resolve_tess_guards_ex(struct pvr_queue *queue,
                                          bool wait,
                                          bool cdm_only,
                                          bool submit_mtx_held)
{
   if (__atomic_load_n(&queue->volcanic_tess_ovf_guard_count,
                       __ATOMIC_ACQUIRE) == 0)
      return VK_SUCCESS;

   struct list_head to_free;
   struct list_head to_replay;
   list_inithead(&to_free);
   list_inithead(&to_replay);

   simple_mtx_lock(&queue->volcanic_tess_ovf_guard_mtx);
   list_for_each_entry_safe (struct pvr_volcanic_tess_ovf_guard,
                             guard,
                             &queue->volcanic_tess_ovf_guards,
                             link) {
      const int fd = cdm_only ? guard->cdm_sync_fd : guard->done_sync_fd;
      if (!wait && !pvr_volcanic_sync_fd_is_ready(fd))
         continue;
      list_del(&guard->link);
      if (wait)
         list_addtail(&guard->link, &to_replay);
      else if (pvr_volcanic_tess_guard_overflowed(guard))
         list_addtail(&guard->link, &to_replay);
      else
         list_addtail(&guard->link, &to_free);
   }
   simple_mtx_unlock(&queue->volcanic_tess_ovf_guard_mtx);

   return pvr_volcanic_drain_tess_guard_lists(queue,
                                              wait,
                                              cdm_only,
                                              submit_mtx_held,
                                              &to_replay,
                                              &to_free);
}

static VkResult
pvr_volcanic_queue_resolve_tess_guards(struct pvr_queue *queue, bool wait)
{
   return pvr_volcanic_queue_resolve_tess_guards_ex(queue, wait, false, false);
}

static VkResult
pvr_volcanic_device_resolve_tess_guards(struct pvr_device *device, bool wait)
{
   VkResult result = VK_SUCCESS;
   for (uint32_t i = 0U; i < device->queue_count; i++) {
      VkResult qres =
         pvr_volcanic_queue_resolve_tess_guards(&device->queues[i], wait);
      if (result == VK_SUCCESS && qres != VK_SUCCESS)
         result = qres;
   }
   return result;
}

static VkResult
pvr_volcanic_export_sync_fd_dup(struct pvr_device *device,
                                struct vk_sync *sync,
                                int *fd_out)
{
   *fd_out = -1;
   if (!sync)
      return VK_SUCCESS;
   return vk_sync_export_sync_file(&device->vk, sync, fd_out);
}

static VkResult
pvr_volcanic_queue_resolve_tess_guards_for_submit(
   struct pvr_queue *other,
   const struct vk_queue_submit *submit,
   bool has_wait_semaphores)
{
   if (__atomic_load_n(&other->volcanic_tess_ovf_guard_count,
                       __ATOMIC_ACQUIRE) == 0)
      return VK_SUCCESS;

   /* Wait semaphores may order this submit after a guard on `other` without
    * exposing the producer queue; fail closed and drain `other`.
    */
   if (has_wait_semaphores)
      return pvr_volcanic_queue_resolve_tess_guards_ex(other, true, false, false);

   struct list_head to_replay;
   struct list_head to_free;
   list_inithead(&to_replay);
   list_inithead(&to_free);

   simple_mtx_lock(&other->volcanic_tess_ovf_guard_mtx);
   list_for_each_entry_safe (struct pvr_volcanic_tess_ovf_guard,
                             guard,
                             &other->volcanic_tess_ovf_guards,
                             link) {
      bool conflicts = false;
      for (uint32_t i = 0U; !conflicts && i < submit->command_buffer_count; i++) {
         const struct pvr_volcanic_cmd_buffer *cmd_buffer =
            container_of(submit->command_buffers[i],
                         struct pvr_volcanic_cmd_buffer,
                         vk);
         list_for_each_entry (const struct pvr_volcanic_sub_cmd,
                              sub_cmd,
                              &cmd_buffer->sub_cmds,
                              link) {
            const bool guard_ordered =
               pvr_volcanic_sub_cmd_is_guard_ordered(sub_cmd);
            const bool needs_cpu_arg_wait =
               sub_cmd->indirect_draws.size != 0U &&
               pvr_volcanic_sub_cmd_needs_cpu_arg_wait(sub_cmd) &&
               !pvr_volcanic_sub_cmd_can_speculate_tess(sub_cmd);
            if (pvr_volcanic_tess_guard_conflicts_sub_cmd(guard,
                                                          cmd_buffer,
                                                          sub_cmd,
                                                          guard_ordered,
                                                          needs_cpu_arg_wait,
                                                          0ULL,
                                                          0U,
                                                          false)) {
               conflicts = true;
               break;
            }
         }
      }
      if (conflicts) {
         list_del(&guard->link);
         list_addtail(&guard->link, &to_replay);
      } else {
         const int poll_ret = guard->cdm_sync_fd < 0
                                 ? 1
                                 : pvr_sync_fd_poll_ready(guard->cdm_sync_fd);
         if (poll_ret < 0) {
            list_del(&guard->link);
            list_addtail(&guard->link, &to_replay);
         } else if (poll_ret > 0 && !pvr_volcanic_tess_guard_overflowed(guard)) {
            list_del(&guard->link);
            list_addtail(&guard->link, &to_free);
         }
      }
   }
   simple_mtx_unlock(&other->volcanic_tess_ovf_guard_mtx);

   return pvr_volcanic_drain_tess_guard_lists(other,
                                              true,
                                              false,
                                              false,
                                              &to_replay,
                                              &to_free);
}

static VkResult
pvr_volcanic_queue_resolve_tess_guards_for_sub_cmd(
   struct pvr_queue *queue,
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_sub_cmd *sub_cmd,
   bool ordered,
   bool needs_cpu_arg_wait,
   uint64_t submit_id,
   uint32_t submit_cb_idx)
{
   if (__atomic_load_n(&queue->volcanic_tess_ovf_guard_count,
                       __ATOMIC_ACQUIRE) == 0)
      return VK_SUCCESS;

   /* Resolve only guards that conflict with sub_cmd, opportunistically reap
    * any already-signaled non-overflowed guard (even behind a pending guard),
    * and if still at the deferral cap retire only the oldest guard(s) needed
    * to free a slot.
    */
   struct list_head to_replay;
   struct list_head to_evict;
   struct list_head to_free;
   list_inithead(&to_replay);
   list_inithead(&to_evict);
   list_inithead(&to_free);
   uint32_t remaining = 0U;

   simple_mtx_lock(&queue->volcanic_tess_ovf_guard_mtx);
   list_for_each_entry_safe (struct pvr_volcanic_tess_ovf_guard,
                             guard,
                             &queue->volcanic_tess_ovf_guards,
                             link) {
      if (pvr_volcanic_tess_guard_conflicts_sub_cmd(guard,
                                                    cmd_buffer,
                                                    sub_cmd,
                                                    ordered,
                                                    needs_cpu_arg_wait,
                                                    submit_id,
                                                    submit_cb_idx,
                                                    true)) {
         list_del(&guard->link);
         list_addtail(&guard->link, &to_replay);
      } else {
         const int poll_ret = guard->cdm_sync_fd < 0
                                 ? 1
                                 : pvr_sync_fd_poll_ready(guard->cdm_sync_fd);
         if (poll_ret < 0) {
            PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_POLL_ERR);
            list_del(&guard->link);
            list_addtail(&guard->link, &to_replay);
         } else if (poll_ret > 0 && !pvr_volcanic_tess_guard_overflowed(guard)) {
            list_del(&guard->link);
            list_addtail(&guard->link, &to_free);
         } else {
            remaining++;
         }
      }
   }
   while (remaining >= PVR_VOLCANIC_TESS_OVF_GUARD_MAX_DEFER &&
          !list_is_empty(&queue->volcanic_tess_ovf_guards)) {
      struct pvr_volcanic_tess_ovf_guard *oldest =
         list_first_entry(&queue->volcanic_tess_ovf_guards,
                          struct pvr_volcanic_tess_ovf_guard,
                          link);
      PVR_DIAG_TESS_GUARD_BLK_ADD(PVR_DIAG_TG_EVICT_CAP);
      list_del(&oldest->link);
      list_addtail(&oldest->link, &to_evict);
      remaining--;
   }
   if (!list_is_empty(&to_evict))
      list_splice(&to_evict, &to_replay);
   simple_mtx_unlock(&queue->volcanic_tess_ovf_guard_mtx);

   return pvr_volcanic_drain_tess_guard_lists(queue,
                                              true,
                                              true,
                                              true,
                                              &to_replay,
                                              &to_free);
}

static VkResult
pvr_volcanic_submit_speculative_tess(struct pvr_queue *queue,
                                     struct pvr_volcanic_cmd_buffer *recorded,
                                     struct pvr_volcanic_sub_cmd *sub_cmd,
                                     bool request_geom_sync,
                                     uint64_t submit_id,
                                     uint32_t submit_cb_idx,
                                     bool *ext_wait_pending_out,
                                     bool *imp_wait_pending_out,
                                     bool *any_work_accepted_out,
                                     bool *any_gpu_kick_out,
                                     bool *last_kick_was_gfx_out)
{
   struct pvr_device *device = queue->device;
   assert(sub_cmd->gs_pre_compute_sub_cmd &&
          sub_cmd->gs_pre_compute_sub_cmd->cdm_terminated);

   /* gs_pre_compute_sub_cmd is linked immediately before sub_cmd in
    * cmd_buffer->sub_cmds and was already submitted by the preceding
    * PVR_SUB_CMD_TYPE_COMPUTE loop iteration. Capture its completion fence.
    */
   int cdm_sync_fd = -1;
   const bool cdm_sync_is_fallback =
      (queue->volcanic_geom_wait_sync == NULL &&
       !queue->volcanic_wait_sync_is_cdm_only);
   struct vk_sync *cdm_sync =
      queue->volcanic_geom_wait_sync ? queue->volcanic_geom_wait_sync
                                     : queue->volcanic_wait_sync;
   VkResult exp_res =
      pvr_volcanic_export_sync_fd_dup(device, cdm_sync, &cdm_sync_fd);
   if (exp_res != VK_SUCCESS)
      return exp_res;

   bool kicked = false;
   VkResult result = pvr_volcanic_submit_graphics_sub_cmd(device,
                                                 queue,
                                                 sub_cmd,
                                                 true,
                                                 request_geom_sync,
                                                 false,
                                                 ext_wait_pending_out,
                                                 imp_wait_pending_out,
                                                 &kicked);
   if (kicked) {
      *any_work_accepted_out = true;
      *any_gpu_kick_out = true;
      *last_kick_was_gfx_out = false;
   }
   if (result != VK_SUCCESS) {
      if (cdm_sync_fd >= 0)
         close(cdm_sync_fd);
      return result;
   }

   int done_sync_fd = -1;
   exp_res = pvr_volcanic_export_sync_fd_dup(device,
                                             queue->volcanic_wait_sync,
                                             &done_sync_fd);
   if (exp_res != VK_SUCCESS) {
      if (cdm_sync_fd >= 0)
         close(cdm_sync_fd);
      return exp_res;
   }

   const uint32_t n_cmds =
      pvr_volcanic_sub_cmd_collect_tess_draw_cmds(sub_cmd, NULL, 0U);
   struct pvr_volcanic_tess_ovf_guard *guard = vk_zalloc(
      &device->vk.alloc, sizeof(*guard), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   struct pvr_volcanic_tess_draw_cmd **draw_cmds =
      n_cmds ? vk_alloc(&device->vk.alloc,
                        n_cmds * sizeof(*draw_cmds),
                        8,
                        VK_SYSTEM_ALLOCATION_SCOPE_DEVICE)
             : NULL;
   struct pvr_volcanic_deferred_bo_batch *recorded_batch = NULL;
   VkResult batch_res =
      pvr_volcanic_alloc_cmd_bo_batch(device, recorded, &recorded_batch);
   if (!guard || (n_cmds && !draw_cmds) || batch_res != VK_SUCCESS) {
      if (recorded_batch)
         pvr_volcanic_free_cmd_bo_batch(device, recorded_batch);
      vk_free(&device->vk.alloc, draw_cmds);
      vk_free(&device->vk.alloc, guard);
      if (cdm_sync_fd >= 0)
         close(cdm_sync_fd);
      VkResult wres = pvr_volcanic_wait_sync_fd_blocking(device, done_sync_fd);
      if (done_sync_fd >= 0)
         close(done_sync_fd);
      if (wres != VK_SUCCESS)
         return wres;
      const bool any_ovf = pvr_volcanic_sub_cmd_has_tess_overflow(sub_cmd);
      if (any_ovf) {
         uint32_t xfb_offsets[PVR_XFB_MAX_BUFFERS] = { 0 };
         bool ext_w = false, imp_w = false, acc = false;
         result = pvr_volcanic_submit_indirect(queue, recorded, sub_cmd, false,
                                               false, xfb_offsets, NULL,
                                               &ext_w, &imp_w, NULL, &acc);
         if (result == VK_SUCCESS)
            result = pvr_volcanic_wait_queue_sync_complete(queue);
      }
      return result;
   }

   pvr_volcanic_sub_cmd_collect_tess_draw_cmds(sub_cmd, draw_cmds, n_cmds);
   *guard = (struct pvr_volcanic_tess_ovf_guard){
      .recorded = recorded,
      .source = sub_cmd,
      .recorded_batch = recorded_batch,
      .submit_id = submit_id,
      .submit_cb_idx = submit_cb_idx,
      .cdm_sync_fd = cdm_sync_fd,
      .done_sync_fd = done_sync_fd,
      .cdm_sync_is_fallback = cdm_sync_is_fallback,
      .draw_cmd_count = n_cmds,
      .draw_cmds = draw_cmds,
   };
   simple_mtx_lock(&queue->volcanic_tess_ovf_guard_mtx);
   list_addtail(&guard->link, &queue->volcanic_tess_ovf_guards);
   __atomic_add_fetch(&queue->volcanic_tess_ovf_guard_count, 1,
                      __ATOMIC_RELEASE);
   simple_mtx_unlock(&queue->volcanic_tess_ovf_guard_mtx);
   return VK_SUCCESS;
}

static VkResult
wait_idle_for_3d_copy(struct pvr_queue *queue,
                      bool *ext_wait_pending,
                      bool *imp_wait_pending,
                      struct pvr_volcanic_imp_sync_set *imp_sync)
{
   PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_TRANSFER);
   VkResult result = pvr_volcanic_wait_queue_sync_complete(queue);
   if (result != VK_SUCCESS)
      return result;

   *ext_wait_pending = false;
   *imp_wait_pending = false;
   pvr_volcanic_imp_sync_reset(imp_sync);
   return VK_SUCCESS;
}

/* Copies between FBCDC images and their storage shadows may write to images that
 * other queues are allowed to read at the same time. Wait for the queues that
 * could conflict with a submission, with storage_submit_mtx held until it is done.
 */
static VkResult
pvr_volcanic_fbcdc_storage_idle_queues(struct pvr_queue *queue,
                                       struct pvr_volcanic_fbcdc_table *table,
                                       bool has_copies)
{
   struct pvr_device *device = queue->device;

   simple_mtx_assert_locked(&table->storage_submit_mtx);

   /* Before looking at the other queues: whoever submits without our lock either
    * sees this with their volcanic_tess_submit_mtx held, or has already submitted
    * when we get that.
    */
   if (has_copies) {
      p_atomic_set(&table->storage_active_queues,
                   table->storage_active_queues |
                      BITFIELD_BIT(queue - device->queues));
   }

   for (uint32_t qi = 0U; qi < device->queue_count; qi++) {
      struct pvr_queue *other = &device->queues[qi];
      if (other == queue ||
          (!has_copies && !(table->storage_active_queues & BITFIELD_BIT(qi))))
         continue;

      simple_mtx_lock(&other->volcanic_tess_submit_mtx);
      VkResult result =
         pvr_volcanic_queue_resolve_tess_guards_ex(other, true, false, true);
      if (result == VK_SUCCESS)
         result = pvr_volcanic_wait_queue_sync_complete(other);
      simple_mtx_unlock(&other->volcanic_tess_submit_mtx);
      if (result != VK_SUCCESS)
         return result;
      p_atomic_set(&table->storage_active_queues,
                   table->storage_active_queues & ~BITFIELD_BIT(qi));
   }
   return VK_SUCCESS;
}

static inline void
pvr_volcanic_desc_write_flush(struct pvr_device *device)
{
   if (__atomic_load_n(&device->volcanic.desc_write_pending,
                       __ATOMIC_ACQUIRE) &&
       __atomic_exchange_n(&device->volcanic.desc_write_pending, 0U,
                           __ATOMIC_ACQ_REL)) {
#if defined(__aarch64__)
      __asm__ volatile("dsb ishst" ::: "memory");
#else
      __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
   }
}

static VkResult pvr_volcanic_driver_queue_submit(struct vk_queue *vk_queue,
                                                 struct vk_queue_submit *submit)
{
   struct pvr_queue *queue = container_of(vk_queue, struct pvr_queue, vk);
   struct pvr_device *device = queue->device;
   struct pvr_volcanic_deferred_bo_batch *submit_batch = NULL;
   bool any_work_accepted = false;
   bool any_gpu_kick_submitted = false;
   bool any_indirect_kicked = false;
   bool last_kick_was_gfx = false;
   uint64_t last_gfx_seq = 0ULL;
   bool has_detached_wait_payload = false;
   if (submit->command_buffer_count > 0U || submit->signal_count > 0U)
      pvr_volcanic_desc_write_flush(device);
   for (uint32_t i = 0U; i < submit->wait_count; i++) {
      if (submit->_wait_temps[i] != NULL) {
         has_detached_wait_payload = true;
         break;
      }
   }
   VkResult result = VK_SUCCESS;
   bool submit_mtx_locked = false;
   struct pvr_volcanic_fbcdc_table *const fbcdc_table =
      submit->command_buffer_count > 0U ? device->volcanic.fbcdc_table : NULL;
   struct pvr_volcanic_fbcdc_moves fbcdc_moves = { 0 };
   bool shadow_submit_mtx_locked = false;
   const uint64_t submit_start_ns = (uint64_t)os_time_get_nano();
   /* See pvr_volcanic_write_timestamp(). */
   uint64_t kick_floor_ns = 0ULL;
   struct pvr_diag_op_token diag_tok = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_SUBMIT);

   if (unlikely(queue->kick_prof))
      pvr_kick_prof_begin_submit(queue->kick_prof);

   if (device->queue_count > 1U) {
      const bool has_wait_semaphores = submit->wait_count > 0U;
      for (uint32_t qi = 0U; qi < device->queue_count; qi++) {
         if (&device->queues[qi] == queue)
            continue;
         result = pvr_volcanic_queue_resolve_tess_guards_for_submit(
            &device->queues[qi], submit, has_wait_semaphores);
         if (result != VK_SUCCESS)
            goto out;
      }
   }

   bool has_fbcdc_shadow = false;
   for (uint32_t i = 0U;
        fbcdc_table && device->queue_count > 1U && i < submit->command_buffer_count;
        i++) {
      has_fbcdc_shadow |= container_of(submit->command_buffers[i],
                                       struct pvr_volcanic_cmd_buffer,
                                       vk)->has_fbcdc_shadow_copies;
   }
   const uint32_t other_queues = ~BITFIELD_BIT(queue - device->queues);
   bool cached_needs_moves =
      !has_fbcdc_shadow && fbcdc_table &&
      pvr_volcanic_fbcdc_storage_needs_moves(device, submit);
   for (bool idle_queues = has_fbcdc_shadow;; idle_queues = true) {
      if (idle_queues || cached_needs_moves) {
         simple_mtx_lock(&fbcdc_table->storage_submit_mtx);
         shadow_submit_mtx_locked = true;
         const bool needs_moves =
            pvr_volcanic_fbcdc_storage_needs_moves(device, submit);
         if (device->queue_count > 1U) {
            result = pvr_volcanic_fbcdc_storage_idle_queues(
               queue, fbcdc_table, has_fbcdc_shadow || needs_moves);
            if (result != VK_SUCCESS)
               goto out;
         }
         if (needs_moves) {
            result = pvr_volcanic_fbcdc_storage_begin_moves(queue, submit,
                                                            &fbcdc_moves);
            if (result != VK_SUCCESS)
               goto out;
         }
      }

      simple_mtx_lock(&queue->volcanic_tess_submit_mtx);
      submit_mtx_locked = true;
      if (!fbcdc_table || shadow_submit_mtx_locked ||
          (!(p_atomic_read(&fbcdc_table->storage_active_queues) & other_queues) &&
           !pvr_volcanic_fbcdc_storage_needs_moves(device, submit)))
         break;

      /* Start over, to take the locks in the right order. */
      simple_mtx_unlock(&queue->volcanic_tess_submit_mtx);
      submit_mtx_locked = false;
      cached_needs_moves = true;
   }

   result = pvr_volcanic_retire_queue_bo_batches(device, queue, false, NULL);
   if (result != VK_SUCCESS)
      goto out;

   result = pvr_volcanic_alloc_submit_bo_batch(device, submit, &submit_batch);
   if (result != VK_SUCCESS)
      goto out;

   if (submit->wait_count > 0U) {
      result = pvr_volcanic_process_queue_waits(queue,
                                                submit->waits,
                                                submit->wait_count);
      if (result != VK_SUCCESS) {
         mesa_loge("pvr_volcanic_driver_queue_submit: process_queue_waits failed "
                   "(res=%d, wait_count=%u)",
                   result,
                   submit->wait_count);
         goto out;
      }
      if (unlikely(queue->kick_prof) && queue->volcanic_wait_sync) {
         const struct pvr_kick_info wait_info = { .kind = PVR_KICK_WAIT };
         pvr_volcanic_prof_track_kick(device,
                                      queue->kick_prof,
                                      &wait_info,
                                      queue->volcanic_wait_sync);
      }
      any_work_accepted = true;
   }

   bool ext_wait_pending = false;
   bool imp_wait_pending = false;
   struct pvr_volcanic_imp_sync_set imp_sync = { 0 };
   const uint64_t tess_submit_id = ++queue->volcanic_tess_submit_id;
   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      struct pvr_volcanic_cmd_buffer *cmd_buffer =
         container_of(submit->command_buffers[i],
                      struct pvr_volcanic_cmd_buffer,
                      vk);
      if (unlikely(cmd_buffer->has_fbcdc_shadow_copies ||
                   cmd_buffer->fbcdc_shadows.size))
         pvr_volcanic_fbcdc_storage_submit(cmd_buffer);
   }
   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      struct pvr_volcanic_cmd_buffer *cmd_buffer =
         container_of(submit->command_buffers[i],
                      struct pvr_volcanic_cmd_buffer,
                      vk);

      uint32_t xfb_offsets[PVR_XFB_MAX_BUFFERS] = { 0 };
      struct pvr_volcanic_xfb_query_state xfb_query = { 0 };
      bool previous_plain_indirect = false;
      list_for_each_entry (struct pvr_volcanic_sub_cmd,
                           sub_cmd,
                           &cmd_buffer->sub_cmds,
                           link) {
         /* Wait once before reading a run of independent argument buffers.
          * A write consumed by DRAW_INDIRECT requires a dependency into
          * geometry, not just fragment ordering. Keep the GPU fence chain
          * intact between passes. Any intervening compute, copy, event or
          * query, or an expansion with its own producers, ends the run.
          */
         const bool needs_cpu_arg_wait =
            sub_cmd->indirect_draws.size != 0U &&
            pvr_volcanic_sub_cmd_needs_cpu_arg_wait(sub_cmd);
         const bool plain_indirect = sub_cmd->indirect_draws.size &&
            !sub_cmd->serial_indirect && !sub_cmd->uses_barrier &&
            !sub_cmd->gs_pre_compute_sub_cmd && !sub_cmd->pre_timestamp_ops.size &&
            !sub_cmd->post_timestamp_ops.size && !sub_cmd->query_ops.size;
         const bool wait_for_args =
            needs_cpu_arg_wait &&
            (!previous_plain_indirect || !plain_indirect ||
             sub_cmd->geom_wait_frag);
         previous_plain_indirect = plain_indirect;
         const bool ordered =
            (sub_cmd->type != PVR_SUB_CMD_TYPE_COMPUTE &&
             sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS) ||
            sub_cmd->query_ops.size || sub_cmd->pre_timestamp_ops.size ||
            sub_cmd->post_timestamp_ops.size;
         /* An overflowed pass is replayed in full, so wait before any
          * sub-command that could alias its attachments, read its outputs,
          * mutate app memory/images, or resubmit its command buffer.
          * Independent pre-compute passes, disjoint speculative tess passes
          * (which never perform the CPU arg wait), and provably disjoint
          * graphics passes continue without stalling on cdm_sync_fd.
          */
         if (__atomic_load_n(&queue->volcanic_tess_ovf_guard_count,
                             __ATOMIC_ACQUIRE) > 0) {
            const bool guard_ordered =
               pvr_volcanic_sub_cmd_is_guard_ordered(sub_cmd);
            const bool guard_needs_cpu_arg_wait =
               needs_cpu_arg_wait &&
               !pvr_volcanic_sub_cmd_can_speculate_tess(sub_cmd);
            result = pvr_volcanic_queue_resolve_tess_guards_for_sub_cmd(
               queue, cmd_buffer, sub_cmd, guard_ordered,
               guard_needs_cpu_arg_wait, tess_submit_id, i);
            if (result != VK_SUCCESS)
               goto out;
         }
         const bool da_on = unlikely(device->volcanic.draw_attr != NULL);
         uint32_t da_join_reasons = da_on ? sub_cmd->da_wait_reasons : 0U;
         if (da_on && ordered) {
            if (sub_cmd->type == PVR_SUB_CMD_TYPE_EVENT)
               da_join_reasons |= PVR_DA_BLK_EVENT;
            else if (sub_cmd->type == PVR_SUB_CMD_TYPE_TRANSFER)
               da_join_reasons |= PVR_DA_BLK_TRANSFER;
            else if (sub_cmd->type != PVR_SUB_CMD_TYPE_COMPUTE &&
                     sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS)
               da_join_reasons |= PVR_DA_BLK_OTHER_SUB_CMD;
            if (sub_cmd->query_ops.size)
               da_join_reasons |= PVR_DA_BLK_QUERY;
            if (sub_cmd->pre_timestamp_ops.size || sub_cmd->post_timestamp_ops.size)
               da_join_reasons |= PVR_DA_BLK_TIMESTAMP;
         }
         uint8_t wait_lanes = ordered ? PVR_VOLCANIC_LANE_ALL : sub_cmd->wait_lanes;
         /* Only the render right after a pre-pass knows what both depend on.
          * Join the graphics lane when the render's dependency on prior
          * graphics reaches geometry/pre-pass stages or is unproven (e.g. a
          * bare wait_lanes flag). When every dependency adding LANE_GFX was
          * fragment-only (or compute->gfx) and no draw check hit prior
          * fragment writes, keep the lanes open so submit_compute_sub_cmd_opts
          * waits on (geom_wait_sync, compute_sync) and overlaps prior frag.
          */
         if (sub_cmd->is_gs_pre_compute &&
             (queue->volcanic_compute_sync || queue->volcanic_gfx_sync))
            pvr_volcanic_queue_reap_completed_compute_sync(device, queue);
         if (sub_cmd->is_gs_pre_compute &&
             sub_cmd->link.next != &cmd_buffer->sub_cmds) {
            const struct pvr_volcanic_sub_cmd *render =
               list_entry(sub_cmd->link.next, struct pvr_volcanic_sub_cmd, link);
            if ((render->wait_lanes & PVR_VOLCANIC_LANE_GFX) &&
                (!render->wait_gfx_geom_safe ||
                 pvr_volcanic_effective_geom_wait_frag(queue, render)))
               wait_lanes |= PVR_VOLCANIC_LANE_GFX;
         }
         pvr_volcanic_queue_join_lanes_reason(
            device, queue, wait_lanes, da_join_reasons,
            da_on ? sub_cmd->da_wait_src_stage : 0ULL,
            da_on ? sub_cmd->da_wait_dst_stage : 0ULL,
            da_on ? sub_cmd->da_wait_src_access : 0ULL,
            da_on ? sub_cmd->da_wait_dst_access : 0ULL);
         if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE) {
            /* Pass 1.5 resets draw_cmd headers (including chunk_patch_start/end)
             * on the GPU ahead of Pass 2 via the CDM fence, so resubmitting a
             * recorded tessellation CB needs no host queue drain or CPU memcpy.
             */
            const bool non_empty = !pvr_csb_is_empty(&sub_cmd->control_stream);
            if (unlikely(sub_cmd->wait_idle_before)) {
               result = wait_idle_for_3d_copy(queue, &ext_wait_pending,
                                              &imp_wait_pending, &imp_sync);
               if (result != VK_SUCCESS)
                  goto out;
            }
            result =
               pvr_volcanic_sub_cmd_can_overlap_gfx(sub_cmd)
                  ? pvr_volcanic_submit_app_compute_sub_cmd(device, queue, sub_cmd)
                  : pvr_volcanic_submit_compute_sub_cmd_opts(
                       device, queue, sub_cmd, false,
                       pvr_volcanic_pre_compute_is_indep_of_geom(cmd_buffer,
                                                                 sub_cmd));
            if (result == VK_SUCCESS) {
               if (non_empty) {
                  any_work_accepted = true;
                  any_gpu_kick_submitted = true;
                  last_kick_was_gfx = false;
                  kick_floor_ns = submit_start_ns;
                  PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_COMP);
                  /* CDM copies need the same external completion guarantee as
                   * PBE stores. Defer draining across split segments and wait
                   * once before transfer, signal semaphores/fences, or return.
                   */
                  if (sub_cmd->writes_external_bo)
                     ext_wait_pending = true;
                  if (sub_cmd->writes_imported_bo) {
                     imp_wait_pending = true;
                     pvr_volcanic_imp_sync_collect(&imp_sync, sub_cmd);
                  }
               }
               if (unlikely(sub_cmd->wait_idle_after)) {
                  result = wait_idle_for_3d_copy(queue, &ext_wait_pending,
                                                 &imp_wait_pending, &imp_sync);
                  if (result != VK_SUCCESS)
                     goto out;
               }
               if (sub_cmd->query_ops.size) {
                  result = pvr_volcanic_execute_query_ops(device,
                                                          queue,
                                                          &sub_cmd->query_ops,
                                                          &kick_floor_ns,
                                                          &xfb_query,
                                                          &any_work_accepted);
                  if (result != VK_SUCCESS)
                     goto out;
               }
            } else {
               if (non_empty && result == VK_ERROR_DEVICE_LOST) {
                  any_work_accepted = true;
                  any_gpu_kick_submitted = true;
               }
               mesa_loge("pvr_volcanic_driver_queue_submit: submit_compute failed "
                         "(res=%d, dispatches=%u, uses_barrier=%d, shared_regs=%u)",
                         result,
                         sub_cmd->dispatch_count,
                         sub_cmd->uses_barrier ? 1 : 0,
                         sub_cmd->num_shared_regs);
               goto out;
            }
         } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_EVENT) {
            result = pvr_volcanic_process_event_sub_cmd(device, queue, sub_cmd);
            if (result != VK_SUCCESS) {
               mesa_loge("pvr_volcanic_driver_queue_submit: process_event failed "
                         "(res=%d)",
                         result);
               goto out;
            }
            any_work_accepted = true;
            kick_floor_ns = 0ULL;
         } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_TRANSFER) {
            result = pvr_volcanic_submit_transfer_sub_cmd(device,
                                                          queue,
                                                          sub_cmd,
                                                          &any_work_accepted);
            if (result != VK_SUCCESS)
               goto out;
            PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_XFER);
            last_kick_was_gfx = false;
            kick_floor_ns = 0ULL;
            ext_wait_pending = false;
            imp_wait_pending = false;
            pvr_volcanic_imp_sync_reset(&imp_sync);
         } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_QUERY) {
            result = pvr_volcanic_execute_query_ops(device,
                                                    queue,
                                                    &sub_cmd->query_ops,
                                                    &kick_floor_ns,
                                                    &xfb_query,
                                                    &any_work_accepted);
            if (result != VK_SUCCESS)
               goto out;
            PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_QUERY);
         } else if (sub_cmd->indirect_draws.size ||
                    sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
            if (sub_cmd->pre_timestamp_ops.size) {
               result = pvr_volcanic_execute_query_ops(
                  device,
                  queue,
                  &sub_cmd->pre_timestamp_ops,
                  &kick_floor_ns,
                  NULL,
                  &any_work_accepted);
               if (result != VK_SUCCESS)
                  goto out;
            }
            if (sub_cmd->indirect_draws.size) {
               const bool keep_tail_geom =
                  queue->volcanic_saw_gs_pre_compute &&
                  (submit->signal_count > 0U ||
                   device->ws->features.volcanic_direct_kmd_info) &&
                  pvr_volcanic_sub_cmd_is_submit_tail(submit, i, cmd_buffer,
                                                      sub_cmd);
               const bool request_geom_sync =
                  pvr_volcanic_sub_cmd_precedes_indep_gs_pre_compute(submit,
                                                                     i,
                                                                     cmd_buffer,
                                                                     sub_cmd) ||
                  keep_tail_geom;
               if (pvr_volcanic_sub_cmd_can_speculate_tess(sub_cmd)) {
                  result = pvr_volcanic_submit_speculative_tess(
                     queue,
                     cmd_buffer,
                     sub_cmd,
                     request_geom_sync,
                     tess_submit_id,
                     i,
                     &ext_wait_pending,
                     &imp_wait_pending,
                     &any_work_accepted,
                     &any_gpu_kick_submitted,
                     &last_kick_was_gfx);
                  if (result != VK_SUCCESS)
                     goto out;
                  kick_floor_ns = submit_start_ns;
                  PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_GFX);
               } else {
#ifdef PVR_VOLCANIC_DIAG_TELEMETRY
                  if (PVR_DIAG_ENABLED()) {
                     const uint32_t spec_rej =
                        pvr_volcanic_sub_cmd_spec_reject_mask(sub_cmd);
                     if (spec_rej != 0U)
                        PVR_DIAG_SPEC_REJ_ADD(spec_rej);
                  }
#endif
                  bool indirect_accepted = false;
                  result = pvr_volcanic_submit_indirect(queue,
                                                        cmd_buffer,
                                                        sub_cmd,
                                                        wait_for_args,
                                                        request_geom_sync,
                                                        xfb_offsets,
                                                        &xfb_query,
                                                        &ext_wait_pending,
                                                        &imp_wait_pending,
                                                        &imp_sync,
                                                        &indirect_accepted);
                  if (indirect_accepted) {
                     any_work_accepted = true;
                     kick_floor_ns = submit_start_ns;
                  }
                  if (result != VK_SUCCESS)
                     goto out;
                  any_indirect_kicked = true;
                  last_kick_was_gfx = false;
                  PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_INDIRECT);
               }
            } else if (!sub_cmd->fbcdc_storage_skip &&
                       (sub_cmd->draw_count > 0U ||
                        sub_cmd->color_clear_mask != 0U ||
                        sub_cmd->depth_clear || sub_cmd->stencil_clear)) {
               bool kicked = false;
               if (unlikely(queue->volcanic_compute_sync ||
                            queue->volcanic_gfx_sync))
                  pvr_volcanic_queue_reap_completed_compute_sync(device, queue);
               const bool allow_elide_frag_signal =
                  pvr_volcanic_sub_cmd_can_elide_frag_signal(device,
                                                             queue,
                                                             submit,
                                                             i,
                                                             cmd_buffer,
                                                             sub_cmd);
               const bool keep_tail_geom =
                  queue->volcanic_saw_gs_pre_compute &&
                  !allow_elide_frag_signal &&
                  (submit->signal_count > 0U ||
                   device->ws->features.volcanic_direct_kmd_info) &&
                  pvr_volcanic_sub_cmd_is_submit_tail(submit, i, cmd_buffer,
                                                      sub_cmd);
               const bool request_geom_sync =
                  pvr_volcanic_sub_cmd_precedes_indep_gs_pre_compute(submit,
                                                                     i,
                                                                     cmd_buffer,
                                                                     sub_cmd) ||
                  keep_tail_geom;
               result = pvr_volcanic_submit_graphics_sub_cmd(device,
                                                             queue,
                                                             sub_cmd,
                                                             true,
                                                             request_geom_sync,
                                                             allow_elide_frag_signal,
                                                             &ext_wait_pending,
                                                             &imp_wait_pending,
                                                             &kicked);
               if (kicked) {
                  any_work_accepted = true;
                  any_gpu_kick_submitted = true;
                  last_kick_was_gfx = true;
                  kick_floor_ns = submit_start_ns;
                  last_gfx_seq =
                     __atomic_load_n(&queue->volcanic_submit_seq,
                                     __ATOMIC_RELAXED);
                  PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_GFX);
               }
               if (result == VK_SUCCESS && imp_wait_pending &&
                   sub_cmd->writes_imported_bo) {
                  pvr_volcanic_imp_sync_collect(&imp_sync, sub_cmd);
               }
               if (result != VK_SUCCESS) {
                  if (result == VK_ERROR_DEVICE_LOST) {
                     any_work_accepted = true;
                     any_gpu_kick_submitted = true;
                  }
                  goto out;
               }
            }
            if (sub_cmd->query_ops.size) {
               result = pvr_volcanic_execute_query_ops(device,
                                                       queue,
                                                       &sub_cmd->query_ops,
                                                       &kick_floor_ns,
                                                       &xfb_query,
                                                       &any_work_accepted);
               if (result != VK_SUCCESS)
                  goto out;
            }
            if (sub_cmd->post_timestamp_ops.size) {
               result = pvr_volcanic_execute_query_ops(
                  device,
                  queue,
                  &sub_cmd->post_timestamp_ops,
                  &kick_floor_ns,
                  NULL,
                  &any_work_accepted);
               if (result != VK_SUCCESS)
                  goto out;
            }
         }
      }
      if (cmd_buffer->geom_wait_frag_pending)
         pvr_volcanic_clear_geom_wait_sync(device, queue);
      pvr_volcanic_queue_join_lanes_reason(
         device, queue, cmd_buffer->wait_lanes_pending,
         cmd_buffer->da_wait_reasons_pending,
         cmd_buffer->da_wait_src_stage_pending,
         cmd_buffer->da_wait_dst_stage_pending,
         cmd_buffer->da_wait_src_access_pending,
         cmd_buffer->da_wait_dst_access_pending);
   }

   /* Explicit-sync exported-only BOs inherit queue->volcanic_wait_sync on every
    * submit signal (VkFence/VkSemaphore) via null_job_submit. For imported
    * dma-buf BOs with a submit signal, attach queue->volcanic_wait_sync as a
    * DMA_BUF_SYNC_WRITE implicit-sync fence so cross-process readers stay
    * coherent without blocking the CPU. Fall back to a synchronous drain on any
    * missing fd, display buffer, overflow, ioctl failure, or signal_count == 0.
    */
   if (imp_wait_pending && submit->signal_count > 0U &&
       !imp_sync.fallback && imp_sync.count > 0U &&
       (queue->volcanic_wait_sync ||
        __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE) <
           __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_ACQUIRE)) &&
       device->ws->ops->buffer_import_sync_file) {
      result = pvr_volcanic_queue_ensure_wait_sync(device, queue);
      if (result != VK_SUCCESS)
         goto out;
      int sync_fd = -1;
      VkResult exp_res = vk_sync_export_sync_file(&device->vk,
                                                  queue->volcanic_wait_sync,
                                                  &sync_fd);
      if (exp_res == VK_SUCCESS) {
         if (sync_fd < 0) {
            /* Already signaled: GPU work is complete. */
            pvr_volcanic_queue_advance_completed_seq(
               queue, queue->volcanic_wait_sync_seq);
            ext_wait_pending = false;
            imp_wait_pending = false;
         } else {
            bool all_ok = true;
            for (uint32_t i = 0U; i < imp_sync.count; i++) {
               if (!device->ws->ops->buffer_import_sync_file(imp_sync.bos[i],
                                                             sync_fd,
                                                             true)) {
                  all_ok = false;
                  break;
               }
            }
            close(sync_fd);
            if (all_ok)
               imp_wait_pending = false;
         }
      }
   }

   if (queue->volcanic_wait_sync &&
       (imp_wait_pending ||
        (ext_wait_pending && submit->signal_count == 0U))) {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_EXT);
      result = pvr_volcanic_wait_queue_sync_complete(queue);
      if (result != VK_SUCCESS)
         goto out;
      ext_wait_pending = false;
      imp_wait_pending = false;
   }

   if (any_gpu_kick_submitted && submit_batch) {
      pvr_volcanic_queue_reap_completed_compute_sync(device, queue);
      /* For graphics submits whose trailing kick published a fresh
       * monotonic volcanic_wait_sync_seq and closed any open compute lane,
       * retire submit_batch via the queue's checkpoint sequence instead of
       * calling vk_sync_export_sync_file() (__fcntl dup) + ppoll + close.
       */
      const bool can_use_seq =
         !any_indirect_kicked && last_kick_was_gfx &&
         !queue->volcanic_compute_sync && !queue->volcanic_gfx_sync &&
         !ext_wait_pending && !imp_wait_pending &&
         last_gfx_seq > 0ULL &&
         queue->volcanic_wait_sync != NULL &&
         __atomic_load_n(&queue->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE) <=
            last_gfx_seq &&
         !p_atomic_read(&device->volcanic_unquiesced_loss);
      if (can_use_seq) {
         if (__atomic_load_n(&queue->volcanic_completed_seq,
                             __ATOMIC_ACQUIRE) >= last_gfx_seq) {
            pvr_volcanic_free_cmd_bo_batch(device, submit_batch);
            submit_batch = NULL;
         } else {
            pvr_volcanic_batch_set_seq(submit_batch, last_gfx_seq);
         }
      } else {
         result = pvr_volcanic_queue_ensure_wait_sync(device, queue);
         if (result != VK_SUCCESS) {
            pvr_volcanic_retain_cmd_bo_batch(device, submit_batch);
            submit_batch = NULL;
            goto out;
         }
         int batch_fd = -1;
         VkResult exp_res = VK_ERROR_DEVICE_LOST;
         if (queue->volcanic_wait_sync) {
            exp_res = vk_sync_export_sync_file(&device->vk,
                                               queue->volcanic_wait_sync,
                                               &batch_fd);
         }
         if (exp_res == VK_SUCCESS && batch_fd >= 0) {
            submit_batch->sync_fd = batch_fd;
         } else if (exp_res == VK_SUCCESS) {
            /* Already-signaled sync_file (-1): GPU kick is already complete. */
            pvr_volcanic_queue_advance_completed_seq(
               queue, queue->volcanic_wait_sync_seq);
            pvr_volcanic_free_cmd_bo_batch(device, submit_batch);
            submit_batch = NULL;
         } else {
            pvr_volcanic_retain_cmd_bo_batch(device, submit_batch);
            submit_batch = NULL;
            result = vk_device_set_lost(&device->vk,
                                        "GPU kick batch sync export failed (%d)",
                                        exp_res);
            goto out;
         }
      }
   }

   if (submit->signal_count > 0U) {
      result = pvr_volcanic_queue_ensure_wait_sync(device, queue);
      if (result != VK_SUCCESS)
         goto out;
   }
   for (uint32_t i = 0U; i < submit->signal_count; i++) {
      struct vk_sync_wait signal_waits[1];
      unsigned wait_count = 0;
      if (queue->volcanic_wait_sync) {
         signal_waits[wait_count++] = (struct vk_sync_wait){
            .sync = queue->volcanic_wait_sync,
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
         goto out;
      }
      any_work_accepted = true;
   }

out:
   if (submit_mtx_locked)
      simple_mtx_unlock(&queue->volcanic_tess_submit_mtx);
   if (shadow_submit_mtx_locked) {
      pvr_volcanic_fbcdc_storage_end_moves(queue, submit, &fbcdc_moves,
                                           result == VK_SUCCESS);
      simple_mtx_unlock(&fbcdc_table->storage_submit_mtx);
   }
   if (any_work_accepted && pvr_volcanic_submit_scope_tls &&
       pvr_volcanic_submit_scope_tls->queue == queue) {
      pvr_volcanic_submit_scope_tls->accepted = true;
   }

   if (result == VK_SUCCESS) {
      if (any_gpu_kick_submitted && submit_batch) {
         simple_mtx_lock(&queue->volcanic_inflight_mtx);
         list_addtail(&submit_batch->link,
                      &queue->volcanic_inflight_bo_batches);
         simple_mtx_unlock(&queue->volcanic_inflight_mtx);
         submit_batch = NULL;
      }
   } else {
      if (any_gpu_kick_submitted)
         pvr_volcanic_mark_unquiesced_loss(device);
      if (any_gpu_kick_submitted && submit_batch &&
          (any_work_accepted || result == VK_ERROR_DEVICE_LOST)) {
         pvr_volcanic_retain_cmd_bo_batch(device, submit_batch);
         submit_batch = NULL;
      }
      if (result == VK_ERROR_DEVICE_LOST || any_work_accepted ||
          has_detached_wait_payload) {
         result = vk_device_set_lost(&device->vk,
                                     "queue submission failed (%d)",
                                     result);
      }
   }

   pvr_volcanic_free_cmd_bo_batch(device, submit_batch);

   PVR_DIAG_OP_END(diag_tok);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
PVR_PER_ARCH(QueueSubmit2)(VkQueue _queue,
                           uint32_t submitCount,
                           const VkSubmitInfo2 *pSubmits,
                           VkFence _fence)
{
   VK_FROM_HANDLE(pvr_queue, queue, _queue);
   struct pvr_volcanic_submit_scope scope = {
      .queue = queue,
      .accepted = false,
   };

   if (queue->vk.internally_synchronized)
      simple_mtx_lock(&queue->volcanic_submit_mtx);

   struct pvr_volcanic_submit_scope *prev_scope = pvr_volcanic_submit_scope_tls;
   pvr_volcanic_submit_scope_tls = &scope;
   VkResult result = VK_SUCCESS;

   if (submitCount > 1U) {
      bool any_submitted = false;
      for (uint32_t i = 0U; i < submitCount; i++) {
         const bool is_last = (i == submitCount - 1U);
         const bool non_empty =
            pSubmits[i].commandBufferInfoCount > 0U ||
            pSubmits[i].waitSemaphoreInfoCount > 0U ||
            pSubmits[i].signalSemaphoreInfoCount > 0U;
         if (!is_last && !non_empty)
            continue;

         result = vk_common_QueueSubmit2(
            _queue, 1U, &pSubmits[i], is_last ? _fence : VK_NULL_HANDLE);
         if (result != VK_SUCCESS) {
            if (any_submitted || scope.accepted ||
                result == VK_ERROR_DEVICE_LOST) {
               result = vk_device_set_lost(&queue->device->vk,
                                           "queue submission failed (%d)",
                                           result);
            }
            goto out;
         }
         if (non_empty)
            any_submitted = true;
      }
      goto out;
   }

   result = vk_common_QueueSubmit2(_queue, submitCount, pSubmits, _fence);
   if (result != VK_SUCCESS &&
       (result == VK_ERROR_DEVICE_LOST || scope.accepted)) {
      result = vk_device_set_lost(
         &queue->device->vk,
         "queue submission failed after work was accepted (%d)",
         result);
   }

out:
   pvr_volcanic_submit_scope_tls = prev_scope;
   if (queue->vk.internally_synchronized)
      simple_mtx_unlock(&queue->volcanic_submit_mtx);
   return result;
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

   *queue = (struct pvr_queue){ .volcanic_ts_order_fd = -1 };
   list_inithead(&queue->volcanic_inflight_bo_batches);
   list_inithead(&queue->volcanic_tess_ovf_guards);
   simple_mtx_init(&queue->volcanic_inflight_mtx, mtx_plain);
   simple_mtx_init(&queue->volcanic_submit_mtx, mtx_plain);
   simple_mtx_init(&queue->volcanic_wait_sync_mtx, mtx_plain);
   simple_mtx_init(&queue->volcanic_tess_ovf_guard_mtx, mtx_plain);
   simple_mtx_init(&queue->volcanic_tess_submit_mtx, mtx_plain);
   queue->volcanic_tess_ovf_guard_count = 0;
   queue->volcanic_resolve_tess_guards =
      pvr_volcanic_queue_resolve_tess_guards;

   result =
      vk_queue_init(&queue->vk, &device->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS) {
      simple_mtx_destroy(&queue->volcanic_tess_submit_mtx);
      simple_mtx_destroy(&queue->volcanic_tess_ovf_guard_mtx);
      simple_mtx_destroy(&queue->volcanic_wait_sync_mtx);
      simple_mtx_destroy(&queue->volcanic_inflight_mtx);
      simple_mtx_destroy(&queue->volcanic_submit_mtx);
      return result;
   }

   if (device->ws->features.supports_threaded_submit) {
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto err_vk_queue_finish;
   }

   result = pvr_volcanic_transfer_ctx_create(device, ws_priority, &transfer_ctx);
   if (result != VK_SUCCESS)
      goto err_vk_queue_finish;

   queue->kick_prof = pvr_kick_prof_create();
   result = pvr_volcanic_compute_ctx_create(device,
                                            ws_priority,
                                            queue->kick_prof != NULL,
                                            &compute_ctx);
   if (result != VK_SUCCESS)
      goto err_kick_prof_destroy;

   result = pvr_volcanic_render_ctx_create(device,
                                           ws_priority,
                                           queue->kick_prof != NULL,
                                           &gfx_ctx);
   if (result != VK_SUCCESS)
      goto err_compute_ctx_destroy;
   if (queue->kick_prof) {
      pvr_kick_prof_set_reset_status(queue->kick_prof,
                                     PVR_KICK_CTX_RENDER,
                                     gfx_ctx->reset_status_bo->bo->map);
      pvr_kick_prof_set_reset_status(queue->kick_prof,
                                     PVR_KICK_CTX_COMPUTE,
                                     compute_ctx->reset_status_bo->bo->map);
   }

   queue->device = device;
   queue->transfer_ctx = (struct pvr_transfer_ctx *)transfer_ctx;
   queue->compute_ctx = (struct pvr_compute_ctx *)compute_ctx;
   queue->gfx_ctx = (struct pvr_render_ctx *)gfx_ctx;
   queue->vk.driver_submit = pvr_volcanic_driver_queue_submit;

   return VK_SUCCESS;

err_compute_ctx_destroy:
   pvr_volcanic_compute_ctx_destroy(compute_ctx);
err_kick_prof_destroy:
   pvr_kick_prof_destroy(queue->kick_prof);
   queue->kick_prof = NULL;
   pvr_volcanic_transfer_ctx_destroy(transfer_ctx);
err_vk_queue_finish:
   vk_queue_finish(&queue->vk);
   simple_mtx_destroy(&queue->volcanic_tess_submit_mtx);
   simple_mtx_destroy(&queue->volcanic_tess_ovf_guard_mtx);
   simple_mtx_destroy(&queue->volcanic_wait_sync_mtx);
   simple_mtx_destroy(&queue->volcanic_inflight_mtx);
   simple_mtx_destroy(&queue->volcanic_submit_mtx);
   return result;
}

static void pvr_volcanic_queue_finish(struct pvr_queue *queue)
{
   struct pvr_device *device = queue->device;

   __atomic_fetch_add(&pvr_volcanic_queue_lifecycle_gen, 1ULL, __ATOMIC_RELEASE);
   __atomic_fetch_add(&pvr_volcanic_retire_gen, 1ULL, __ATOMIC_RELEASE);
   (void)pvr_volcanic_queue_resolve_tess_guards(queue, true);
   if (queue->volcanic_ts_order_fd >= 0) {
      close(queue->volcanic_ts_order_fd);
      queue->volcanic_ts_order_fd = -1;
   }
   pvr_kick_prof_destroy(queue->kick_prof);
   queue->kick_prof = NULL;
   pvr_volcanic_busy_ckpt_invalidate_owner(queue, UINT64_MAX);
   pvr_volcanic_retire_busy_invalidate(queue);

   /* Jobs may still run. All of the waits below end at the same time, and there
    * is no point in waiting if the memory can't be freed anyway.
    */
   const uint64_t deadline =
      device->ws->compute_teardown_unquiesced ||
            p_atomic_read(&device->volcanic_unquiesced_loss)
         ? 0ULL
         : (uint64_t)PVR_VOLCANIC_JOB_WAIT_DEADLINE();

   /* volcanic_wait_sync also covers these. */
   if (queue->volcanic_geom_dep_owned)
      vk_sync_destroy(&device->vk, queue->volcanic_geom_dep_sync);
   queue->volcanic_geom_dep_sync = NULL;
   queue->volcanic_geom_dep_valid = false;
   queue->volcanic_geom_dep_owned = false;
   if (queue->volcanic_compute_sync)
      vk_sync_destroy(&device->vk, queue->volcanic_compute_sync);
   if (queue->volcanic_gfx_sync)
      vk_sync_destroy(&device->vk, queue->volcanic_gfx_sync);
   queue->volcanic_compute_sync = NULL;
   queue->volcanic_gfx_sync = NULL;
   if (queue->gfx_ctx) {
      struct pvr_volcanic_render_ctx *render_ctx =
         (struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
      if (render_ctx->pre_gfx_compute_sync) {
         vk_sync_destroy(&device->vk, render_ctx->pre_gfx_compute_sync);
         render_ctx->pre_gfx_compute_sync = NULL;
      }
      render_ctx->pre_gfx_compute_valid = false;
   }

   if (queue->volcanic_geom_wait_sync) {
      if (vk_sync_wait(&device->vk,
                       queue->volcanic_geom_wait_sync,
                       0,
                       VK_SYNC_WAIT_COMPLETE,
                       deadline) != VK_SUCCESS) {
         pvr_volcanic_mark_unquiesced_loss(device);
         device->ws->compute_teardown_unquiesced = true;
      }
      vk_sync_destroy(&device->vk, queue->volcanic_geom_wait_sync);
      queue->volcanic_geom_wait_sync = NULL;
   }

   if (!p_atomic_read(&device->volcanic_unquiesced_loss))
      (void)pvr_volcanic_queue_ensure_wait_sync(device, queue);

   simple_mtx_lock(&queue->volcanic_wait_sync_mtx);
   struct vk_sync *wait_sync = queue->volcanic_wait_sync;
   const uint64_t wait_seq = queue->volcanic_wait_sync_seq;
   queue->volcanic_wait_sync = NULL;
   queue->volcanic_wait_sync_seq = 0ULL;
   struct vk_sync *ckpt_syncs[PVR_VOLCANIC_RT_CKPT_MAX];
   uint64_t ckpt_seqs[PVR_VOLCANIC_RT_CKPT_MAX];
   const uint32_t ckpt_count = queue->volcanic_rt_ckpt_count;
   for (uint32_t i = 0U; i < ckpt_count; i++) {
      const uint32_t slot =
         (queue->volcanic_rt_ckpt_head + i) % PVR_VOLCANIC_RT_CKPT_MAX;
      ckpt_syncs[i] = queue->volcanic_rt_ckpt[slot].sync;
      ckpt_seqs[i] = queue->volcanic_rt_ckpt[slot].seq;
      queue->volcanic_rt_ckpt[slot].sync = NULL;
      queue->volcanic_rt_ckpt[slot].seq = 0ULL;
   }
   queue->volcanic_rt_ckpt_head = 0U;
   queue->volcanic_rt_ckpt_count = 0U;
   queue->volcanic_rt_ckpt_last_seq = 0ULL;
   simple_mtx_unlock(&queue->volcanic_wait_sync_mtx);
   for (uint32_t i = 0U; i < ckpt_count; i++) {
      if (!ckpt_syncs[i])
         continue;
      if (vk_sync_wait(&device->vk,
                       ckpt_syncs[i],
                       0,
                       VK_SYNC_WAIT_COMPLETE,
                       deadline) == VK_SUCCESS) {
         pvr_volcanic_queue_advance_completed_seq(queue, ckpt_seqs[i]);
      } else {
         pvr_volcanic_mark_unquiesced_loss(device);
         device->ws->compute_teardown_unquiesced = true;
      }
      vk_sync_destroy(&device->vk, ckpt_syncs[i]);
   }
   if (wait_sync) {
      if (vk_sync_wait(&device->vk,
                       wait_sync,
                       0,
                       VK_SYNC_WAIT_COMPLETE,
                       deadline) == VK_SUCCESS) {
         pvr_volcanic_queue_advance_completed_seq(queue, wait_seq);
      } else {
         pvr_volcanic_mark_unquiesced_loss(device);
         device->ws->compute_teardown_unquiesced = true;
      }
      vk_sync_destroy(&device->vk, wait_sync);
   }

   for (uint32_t i = 0U; i < queue->volcanic_sync_pool_count; i++) {
      vk_sync_destroy(&device->vk, queue->volcanic_sync_pool[i]);
      queue->volcanic_sync_pool[i] = NULL;
   }
   queue->volcanic_sync_pool_count = 0U;

   simple_mtx_lock(&queue->volcanic_inflight_mtx);
   const uint64_t finish_completed_seq =
      __atomic_load_n(&queue->volcanic_completed_seq, __ATOMIC_ACQUIRE);
   /* Not every job has a batch, and there may be no fence for the last ones. */
   if (p_atomic_read(&device->volcanic_unquiesced_loss) ||
       finish_completed_seq <
          __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_ACQUIRE)) {
      pvr_volcanic_mark_unquiesced_loss(device);
      device->ws->compute_teardown_unquiesced = true;
   }
   list_for_each_entry (struct pvr_volcanic_deferred_bo_batch,
                        batch,
                        &queue->volcanic_inflight_bo_batches,
                        link) {
      const bool ready =
         pvr_volcanic_batch_is_seq(batch)
            ? (finish_completed_seq >= pvr_volcanic_batch_get_seq(batch))
            : (batch->sync_fd >= 0 && pvr_sync_fd_poll_ready(batch->sync_fd) > 0);
      if (!ready) {
         pvr_volcanic_mark_unquiesced_loss(device);
         device->ws->compute_teardown_unquiesced = true;
         break;
      }
   }

   struct list_head remaining_batches;
   list_inithead(&remaining_batches);
   list_splicetail(&queue->volcanic_inflight_bo_batches, &remaining_batches);
   list_inithead(&queue->volcanic_inflight_bo_batches);
   simple_mtx_unlock(&queue->volcanic_inflight_mtx);

   list_for_each_entry_safe (struct pvr_volcanic_deferred_bo_batch,
                             batch,
                             &remaining_batches,
                             link) {
      list_del(&batch->link);
      if (batch->sync_fd >= 0)
         close(batch->sync_fd);
      batch->sync_fd = -1;
      if (device->ws->compute_teardown_unquiesced) {
         simple_mtx_lock(&device->rs_mtx);
         list_addtail(&batch->link, &device->volcanic_deferred_bo_batches);
         simple_mtx_unlock(&device->rs_mtx);
      } else {
         pvr_volcanic_free_cmd_bo_batch(device, batch);
      }
   }

   pvr_volcanic_render_ctx_destroy((struct pvr_volcanic_render_ctx *)queue->gfx_ctx);
   pvr_volcanic_compute_ctx_destroy(
      (struct pvr_volcanic_compute_ctx *)queue->compute_ctx);
   pvr_volcanic_transfer_ctx_destroy(
      (struct pvr_volcanic_transfer_ctx *)queue->transfer_ctx);
   simple_mtx_destroy(&queue->volcanic_wait_sync_mtx);
   simple_mtx_destroy(&queue->volcanic_inflight_mtx);
   simple_mtx_destroy(&queue->volcanic_submit_mtx);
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
   for (uint32_t i = 0U; i < device->queue_count; i++) {
      if (device->queues[i].vk.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED)
         vk_queue_stop_submit_thread(&device->queues[i].vk);
   }

   for (uint32_t i = 0U; i < device->queue_count; i++)
      vk_queue_finish(&device->queues[i].vk);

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

/* Shortest time between full status scans while polling fences. */
#define PVR_VOLCANIC_POLL_SCAN_INTERVAL_NS (1000ULL * 1000ULL)

/* Claim the next full status scan for a fence poll. */
static bool pvr_volcanic_poll_status_scan_due(struct pvr_device *device)
{
   const uint64_t now_ns = os_time_get_nano();
   uint64_t last_ns =
      __atomic_load_n(&device->volcanic_poll_scan_ns, __ATOMIC_RELAXED);

   if (now_ns < last_ns + PVR_VOLCANIC_POLL_SCAN_INTERVAL_NS)
      return false;

   /* If this fails, another thread has just claimed it. */
   return __atomic_compare_exchange_n(&device->volcanic_poll_scan_ns,
                                      &last_ns,
                                      now_ns,
                                      false,
                                      __ATOMIC_RELAXED,
                                      __ATOMIC_RELAXED);
}

/* vkWaitForFences() with a zero timeout. Applications may call this in a tight
 * loop, so while the fences are not ready, only look for errors in other
 * in-flight work every PVR_VOLCANIC_POLL_SCAN_INTERVAL_NS. Errors in the fences
 * themselves and an already detected loss are still reported by every call.
 */
static VkResult pvr_volcanic_poll_fences(struct pvr_device *device,
                                         uint32_t fence_count,
                                         const VkFence *fences,
                                         bool wait_all)
{
   VkResult result = wait_all ? VK_SUCCESS : VK_TIMEOUT;

   for (uint32_t i = 0U; i < fence_count; i++) {
      const VkResult status =
         vk_common_GetFenceStatus(vk_device_to_handle(&device->vk), fences[i]);

      if (status == VK_NOT_READY) {
         result = VK_TIMEOUT;
      } else if (status != VK_SUCCESS || !wait_all) {
         result = status;
         break;
      }
   }

   const VkResult device_status =
      result == VK_TIMEOUT && !pvr_volcanic_poll_status_scan_due(device)
         ? pvr_volcanic_device_check_lost(device)
         : vk_device_check_status(&device->vk);

   return device_status != VK_SUCCESS ? device_status : result;
}

VkResult PVR_PER_ARCH(WaitForFences)(VkDevice _device,
                                     uint32_t fenceCount,
                                     const VkFence *pFences,
                                     VkBool32 waitAll,
                                     uint64_t timeout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result =
      timeout == 0U && fenceCount > 0U
         ? pvr_volcanic_poll_fences(device, fenceCount, pFences, waitAll)
         : vk_common_WaitForFences(_device,
                                   fenceCount,
                                   pFences,
                                   waitAll,
                                   timeout);
   if (result == VK_SUCCESS)
      result = pvr_volcanic_device_resolve_tess_guards(device, false);
   if (result == VK_SUCCESS && PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))
      pvr_volcanic_dump_compute_spill_bo(device);
   if (result == VK_SUCCESS && pvr_volcanic_dump_rgn_enabled(device)) {
      simple_mtx_lock(&device->volcanic_rt_cache.mtx);
      pvr_volcanic_dump_rt_rgn_headers(device->volcanic_rt_cache.last_dump);
      simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
   }
   return result;
}

VkResult PVR_PER_ARCH(GetFenceStatus)(VkDevice _device, VkFence _fence)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = vk_common_GetFenceStatus(_device, _fence);
   if (result == VK_SUCCESS &&
       pvr_volcanic_device_resolve_tess_guards(device, false) != VK_SUCCESS)
      return VK_ERROR_DEVICE_LOST;
   return result;
}

VkResult PVR_PER_ARCH(GetFenceFdKHR)(VkDevice _device,
                                     const VkFenceGetFdInfoKHR *pGetFdInfo,
                                     int *pFd)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = pvr_volcanic_device_resolve_tess_guards(device, true);
   if (result != VK_SUCCESS)
      return result;
   return vk_common_GetFenceFdKHR(_device, pGetFdInfo, pFd);
}

VkResult PVR_PER_ARCH(WaitSemaphores)(VkDevice _device,
                                      const VkSemaphoreWaitInfo *pWaitInfo,
                                      uint64_t timeout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = vk_common_WaitSemaphores(_device, pWaitInfo, timeout);
   if (result == VK_SUCCESS)
      result = pvr_volcanic_device_resolve_tess_guards(device, false);
   return result;
}

VkResult PVR_PER_ARCH(GetSemaphoreCounterValue)(VkDevice _device,
                                                VkSemaphore semaphore,
                                                uint64_t *pValue)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result =
      vk_common_GetSemaphoreCounterValue(_device, semaphore, pValue);
   if (result == VK_SUCCESS &&
       pvr_volcanic_device_resolve_tess_guards(device, false) != VK_SUCCESS)
      return VK_ERROR_DEVICE_LOST;
   return result;
}

VkResult PVR_PER_ARCH(GetSemaphoreFdKHR)(
   VkDevice _device,
   const VkSemaphoreGetFdInfoKHR *pGetFdInfo,
   int *pFd)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult result = pvr_volcanic_device_resolve_tess_guards(device, true);
   if (result != VK_SUCCESS)
      return result;
   return vk_common_GetSemaphoreFdKHR(_device, pGetFdInfo, pFd);
}

VkResult PVR_PER_ARCH(QueueWaitIdle)(VkQueue _queue)
{
   VK_FROM_HANDLE(pvr_queue, queue, _queue);
   const uint64_t target_seq =
      __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_ACQUIRE);
   VkResult result = vk_common_QueueWaitIdle(_queue);
   if (result == VK_SUCCESS)
      result = pvr_volcanic_queue_resolve_tess_guards(queue, true);
   if (result == VK_SUCCESS) {
      pvr_volcanic_queue_advance_completed_seq(queue, target_seq);
      simple_mtx_lock(&queue->volcanic_tess_submit_mtx);
      pvr_volcanic_queue_join_lanes_reason(queue->device,
                                           queue,
                                           PVR_VOLCANIC_LANE_ALL,
                                           PVR_DA_BLK_NONE,
                                           0ULL,
                                           0ULL,
                                           0ULL,
                                           0ULL);
      if (__atomic_load_n(&queue->volcanic_completed_seq, __ATOMIC_ACQUIRE) >=
             __atomic_load_n(&queue->volcanic_submit_seq, __ATOMIC_ACQUIRE) &&
          !queue->volcanic_compute_sync && !queue->volcanic_gfx_sync) {
         queue->volcanic_saw_gs_pre_compute = false;
      }
      if (queue->gfx_ctx) {
         struct pvr_volcanic_render_ctx *render_ctx =
            (struct pvr_volcanic_render_ctx *)queue->gfx_ctx;
         pvr_volcanic_frag_write_set_clear(&render_ctx->pending_frag_writes);
         pvr_volcanic_render_ctx_clear_pre_gfx_compute_sync(queue->device,
                                                            queue);
      }
      simple_mtx_unlock(&queue->volcanic_tess_submit_mtx);
   }
   if (result == VK_SUCCESS && PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))
      pvr_volcanic_dump_compute_spill_bo(queue->device);
   if (result == VK_SUCCESS && pvr_volcanic_dump_rgn_enabled(queue->device)) {
      simple_mtx_lock(&queue->device->volcanic_rt_cache.mtx);
      pvr_volcanic_dump_rt_rgn_headers(queue->device->volcanic_rt_cache.last_dump);
      simple_mtx_unlock(&queue->device->volcanic_rt_cache.mtx);
   }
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
