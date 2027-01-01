/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_device.h"

#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "hwdef/volcanic_hw_utils.h"
#include "pco/pco_volcanic_isa.h"
#include "pvr_bo.h"
#include "pvr_debug.h"
#include "pvr_entrypoints.h"
#include "pvr_free_list.h"
#include "pvr_instance.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_fbcdc.h"
#include "pvr_volcanic_private.h"
#include "pvr_volcanic_diag_telemetry.h"
#include "pvr_volcanic_draw_attr.h"
#include "pvr_volcanic_shader_layout.h"
#include "pvr_winsys.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"
#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "vk_log.h"
#include "vk_pipeline_cache.h"
#include "wsi_common.h"

#define PVR_VOLCANIC_GLOBAL_FREE_LIST_INITIAL_SIZE (2U * 1024U * 1024U)
#define PVR_VOLCANIC_GLOBAL_FREE_LIST_MAX_SIZE (256U * 1024U * 1024U)
#define PVR_VOLCANIC_GLOBAL_FREE_LIST_GROW_SIZE (1U * 1024U * 1024U)
#define PVR_VOLCANIC_GLOBAL_FREE_LIST_GROW_THRESHOLD 13U

#define PVR_VOLCANIC_SUBALLOCATOR_SIZE (128U * 1024U)
#define PVR_VOLCANIC_SUBALLOC_HOT_CACHE_BYTES (2ULL * 1024ULL * 1024ULL)
#define PVR_VOLCANIC_SUBALLOC_COLD_CACHE_BYTES (512ULL * 1024ULL)
#define PVR_VOLCANIC_SUBALLOC_CSB_CACHE_BYTES (256ULL * 1024ULL)
#define PVR_VOLCANIC_COMPUTE_LOCAL_MEM_SPILL_SIZE (4U * 1024U * 1024U)

static VkResult
pvr_volcanic_init_compute_local_mem_spill_bo(struct pvr_device *device)
{
   const struct pvr_device_info *info = &device->pdevice->dev_info;
   /* The slot address uses SR9 * 128 + SR56. Keep the original allocation
    * coverage of sixteen clusters, or cover all clusters on larger parts.
    */
   const uint32_t slots = 128U * MAX2(16U,
      PVR_GET_FEATURE_VALUE(info, num_clusters, 6U));
   const char *env = getenv("PVR_VOLCANIC_SPILL_STRIDE");
   uint32_t stride = 2048U;
   if (env && env[0] >= '0' && env[0] <= '9') {
      char *end;
      errno = 0;
      unsigned long long value = strtoull(env, &end, 10);
      if (!errno && !*end && value >= 16U && !(value & 15U) &&
          value <= INT32_MAX / (slots - 1U) &&
          value <= SIZE_MAX / slots)
         stride = value;
   }
   device->volcanic.wgid_spill_stride = stride;
   device->volcanic.wgid_spill_slots = slots;
   const size_t size = MAX2(PVR_VOLCANIC_COMPUTE_LOCAL_MEM_SPILL_SIZE,
                            (size_t)slots * stride);
   VkResult result = pvr_bo_alloc(device,
                                  device->heaps.general_heap,
                                  size,
                                  128U,
                                  PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                                  &device->compute_local_mem_spill_bo);
   if (result != VK_SUCCESS)
      return result;

   memset(device->compute_local_mem_spill_bo->bo->map,
          0,
          size);

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] compute local-mem spill BO: spill_bo_va=0x%" PRIx64
              " size=%zu bytes stride=%u slots=%u\n",
              device->compute_local_mem_spill_bo->vma->dev_addr.addr,
              size, stride, slots);
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_init_null_pages(struct pvr_device *device)
{
   const uint32_t size = device->ws->page_size;
   VkResult result;

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         size,
                         size,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                         &device->null_state.zero_bo);
   if (result != VK_SUCCESS)
      return result;

   memset(device->null_state.zero_bo->bo->map, 0, size);

   const struct pvr_volcanic_tex_image_info null_image_info = {
      .width = 1U,
      .height = 1U,
      .depth = 1U,
      .texformat = VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8,
      .textype = VOLCANIC_TEXSTATE_TEXTYPE_2D,
      .texaddr = device->null_state.zero_bo->vma->dev_addr,
      .num_mip_levels = 1U,
      .has_swizzle = true,
      .swiz = {
         VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO,
         VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO,
         VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO,
         VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO,
      },
   };
   memset(&device->null_state.null_image, 0,
          sizeof(device->null_state.null_image));
   pvr_volcanic_pack_tex_image_words(&null_image_info,
                                     device->null_state.null_image.words);

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         size,
                         size,
                         0,
                         &device->null_state.null_bo);
   if (result != VK_SUCCESS) {
      pvr_bo_free(device, device->null_state.zero_bo);
      device->null_state.zero_bo = NULL;
      return result;
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_init_compute_fence_pds(struct pvr_device *device)
{
   uint32_t fence_code[4];
   uint32_t fence_data[4];
   VkResult result;

   pvr_volcanic_emit_compute_fence_pds(fence_code, fence_data);

   result = pvr_gpu_upload_pds(device,
                               fence_data,
                               ARRAY_SIZE(fence_data),
                               16U,
                               fence_code,
                               ARRAY_SIZE(fence_code),
                               16U,
                               16U,
                               &device->pds_compute_fence_program);
   if (result != VK_SUCCESS)
      return result;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] compute fence PDS: pds_data_off=0x%" PRIx32
              "(%udw) pds_code_off=0x%" PRIx32 "(%udw) code=%08x %08x %08x %08x "
              "data=%08x %08x\n",
              device->pds_compute_fence_program.data_offset,
              device->pds_compute_fence_program.data_size,
              device->pds_compute_fence_program.code_offset,
              device->pds_compute_fence_program.code_size,
              fence_code[0],
              fence_code[1],
              fence_code[2],
              fence_code[3],
              fence_data[0],
              fence_data[1]);
   }

   return VK_SUCCESS;
}

static VkResult
pvr_volcanic_init_compute_usc_drain_program(struct pvr_device *device)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   /* Emit an intra-stream MCU memory barrier and data-fence flush across both
    * VA apertures (SH[4..5]=0, SH[6..7]=BIT(47)) so prior stores (including
    * cached/bypass DMA transfer writes) are coherent in SLC before subsequent
    * dispatches read or overwrite them.
    */
   static const uint32_t flush_consts[8] = {
      1U, 0U, 0U, 0U, 0U, 0U, 0U, 0x8000U,
   };
   result = pvr_gpu_upload(device,
                           device->heaps.general_heap,
                           flush_consts,
                           sizeof(flush_consts),
                           128U,
                           &device->nop_program.consts);
   if (result != VK_SUCCESS)
      return result;

   uint32_t flush_usc[13];
   uint32_t usc_dw = 0U;
   const struct pco_volcanic_dma mbar = {
      .op = PCO_VOLCANIC_DMA_MEMBARRIER2,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = 1U,
      .fence_set = 1U,
      .cache_bypass = true,
      .cache_coherent = true,
      .persist = 2U,
      .data = pco_vreg_none(),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg_none(),
      .addr_off = pco_vreg_none(),
      .dst = pco_vreg_none(),
      .stride_src = pco_vreg_none(),
      .burst_bytes = pco_vreg_none(),
      .elem_count = pco_vreg_none(),
      .aux_state = pco_vreg_none(),
   };
   usc_dw += pco_volcanic_encode_dma(&mbar, &flush_usc[usc_dw]);

   for (unsigned i = 0U; i < 2U; i++) {
      const struct pco_volcanic_dma idf = {
         .op = PCO_VOLCANIC_DMA_IDF,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = (uint8_t)(2U + i),
         .fence_set = (uint8_t)(2U << i),
         .cache_bypass = true,
         .cache_coherent = true,
         .persist = 0U,
         .data = pco_vreg_none(),
         .index = pco_vreg_none(),
         .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, (uint16_t)(4U + i * 2U)),
         .addr_off = pco_vreg_none(),
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg_none(),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
         .aux_state = pco_vreg_none(),
      };
      usc_dw += pco_volcanic_encode_dma(&idf, &flush_usc[usc_dw]);
   }

   const struct pco_volcanic_ctrl end = {
      .op = PCO_VOLCANIC_CTRL_END,
      .min_words = 1U,
   };
   usc_dw += pco_volcanic_encode_ctrl(&end, &flush_usc[usc_dw]);
   assert(usc_dw == ARRAY_SIZE(flush_usc));

   result = pvr_gpu_upload_usc(device,
                               flush_usc,
                               usc_dw * sizeof(uint32_t),
                               cache_line_size,
                               &device->nop_program.usc);
   if (result != VK_SUCCESS)
      return result;

   const pvr_dev_addr_t usc_exec = PVR_DEV_ADDR(
      device->nop_program.usc->dev_addr.addr -
      device->heaps.usc_heap->base_addr.addr);
   const uint64_t doutu_src0 =
      pvr_volcanic_pack_pds_doutu_src0_for_dev(
         &device->pdevice->dev_info, usc_exec, 0U, false, false);

   uint64_t doutd_src0 = 0U;
   uint32_t doutd_src1 = 0U;
   pvr_volcanic_pack_pds_doutd_dma(0U,
                                   ARRAY_SIZE(flush_consts),
                                   device->nop_program.consts->dev_addr,
                                   VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                   true,
                                   &doutd_src0,
                                   &doutd_src1);

   const uint32_t pds_data[8] = {
      (uint32_t)(doutu_src0 & 0xffffffffU),
      (uint32_t)(doutu_src0 >> 32),
      0U,
      0U,
      (uint32_t)(doutd_src0 & 0xffffffffU),
      (uint32_t)(doutd_src0 >> 32),
      doutd_src1,
      0U,
   };
   const uint32_t pds_code[3] = {
      pvr_volcanic_pack_pds_inst_doutd(false, false, 2U, 6U),
      pvr_volcanic_pack_pds_inst_doutu(false, true, 0U, 2U),
      pvr_volcanic_pack_pds_inst_halt(false),
   };

   result = pvr_gpu_upload_pds(device,
                               pds_data,
                               ARRAY_SIZE(pds_data),
                               16U,
                               pds_code,
                               ARRAY_SIZE(pds_code),
                               16U,
                               16U,
                               &device->nop_program.pds);
   if (result != VK_SUCCESS)
      return result;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] compute USC MCU flush: usc_exec=0x%" PRIx64
              " consts=0x%" PRIx64 " pds_data_off=0x%" PRIx32
              "(%udw) pds_code_off=0x%" PRIx32 "(%udw)\n",
              usc_exec.addr,
              device->nop_program.consts->dev_addr.addr,
              device->nop_program.pds.data_offset,
              device->nop_program.pds.data_size,
              device->nop_program.pds.code_offset,
              device->nop_program.pds.code_size);
   }

   return VK_SUCCESS;
}

static VkResult
pvr_volcanic_init_compute_wgid_coeff_usc(struct pvr_device *device)
{
   /* Volcanic compute Coeff-Update USC stubs launched by the IF1 == 1 pass.
    *
    * PVR_VOLCANIC_COEFF_USC_MODE env selector:
    *   - unset / "dma_spill" (default): 12-dw verbatim shipping sr9/sr56 DMA.ST into
    *                                    4 MiB ComputeLocalMemorySpillBuffer at sh4:sh5
    *                                    (stride in sh6, stores vi0..vi2 or vi0)
    *   - "dma_spill_const1":            16-dw spill canary storing constant 1 (4B) via
    *                                    sr9/sr56 DMA.ST (no vi0 read, ZERO ISA_MOV)
    *   - "none":                        Shipping 5-dw IF1 PDS (no coeff_usc; DOUTW end=1)
    *   - "stmov_flat_vi" / "stmov_flat_const1": Legacy W2[7]=1 flat-local diagnostic stubs
    *   - "iidxwrite_vi" / "iidxwrite_const1": Legacy W2[7]=0 Bank 9 CS diagnostic stubs
    *   - "stmov" / "stmov_const1" / "stmov_always" / "stmov_d0": Legacy untagged W2[7]=1 stubs
    *   - "cs_bst3" / "cs_3x1" / "cf_bst3":  Legacy direct Bank 9 CS / Bank 6 CF stubs
    *
    * Optional env:
    *   - PVR_VOLCANIC_SPILL_UNCACHED=1 switches DMA.ST W3 from 0x83000004 (default cached)
    *     to 0x8f000004 (cache_bypass + cache_coherent).
    */
   const char *uncached_env = getenv("PVR_VOLCANIC_SPILL_UNCACHED");
   const bool spill_uncached =
      (uncached_env && uncached_env[0] == '1' && uncached_env[1] == '\0');
   const uint32_t spill_dma_w3 = spill_uncached ? 0x8f000004U : 0x83000004U;
   uint32_t volcanic_wgid_coeff_dma_spill[12] = {
      0x500042f0U, 0x01d0a50dU, 0x040c0c98U, 0x80000080U, /* sl0 = 128*sr9 + sr56 (sf=W0) */
      0x201f2c20U, 0x01982005U, 0x840c0a99U,              /* r1  = sh6 * sl0      (fw=1 W0, sf=W1) */
      0x0004844eU, 0x0010121cU,                           /* DMA.ST [sh4:sh5 + r1] <- vi0[..vi2] (sf=W0, fw=2 W1) */
      0x018003f0U,                                       /* 12B (vi0..vi2) */
      spill_dma_w3,
      0x8000071cU,                                        /* CTRL.END fw=1 (wait W0) */
   };
   const uint32_t volcanic_wgid_coeff_dma_spill_const1[16] = {
      0x8001019cU,                                        /* CTRL.LIMM sl0, #1 */
      0x11104020U, 0x81902000U,                           /* INT.IADD r0, sl0, sc0 (sf=W0) */
      0x8000069cU,                                        /* CTRL.NOP fw=1 (drain r0) */
      0x500042f0U, 0x01d0a50dU, 0x040c0c98U, 0x80000080U, /* sl0 = 128*sr9 + sr56 (sf=W0) */
      0x201f2c20U, 0x01982005U, 0x840c0a99U,              /* r1  = sh6 * sl0      (fw=1 W0, sf=W1) */
      0x0004844eU, 0x00101218U, 0x008003f0U,              /* DMA.ST [sh4:sh5 + r1] <- r0 (4B, sf=W0, fw=2 W1) */
      spill_dma_w3,
      0x8000071cU,                                        /* CTRL.END fw=1 (wait W0) */
   };
   static const uint32_t volcanic_wgid_coeff_stmov_flat_vi[8] = {
      0xc000019cU, /* CTRL.LIMM sl0, #0x00010000 (FLAT_ADDR_SPACE_LOCAL, bcc=0 ALWAYS) */
      0x11184020U, /* ISA_INT IADD r1, sl0, sc0 (u32, sf=W0, cc=EXEC_MASK) */
      0x81902000U,
      0x8000069cU, /* CTRL.NOP fw=1 (drain W0 before STMOV) */
      0x480b808aU, /* ISA_MOV STMOV [r1] <- vi0..vi2 (mov_mode=2, W2[7]=1, bst=3, fw=0, sf=W0, fset=1) */
      0x02080c08U,
      0x804000b0U,
      0x8000071cU, /* CTRL.END fw=1 (wait W0) */
   };
   static const uint32_t volcanic_wgid_coeff_stmov_flat_const1[12] = {
      0x8001019cU, /* CTRL.LIMM sl0, #1 (bcc=0 ALWAYS) */
      0x11104020U, /* ISA_INT IADD r0, sl0, sc0 (u32, sf=W0, cc=EXEC_MASK) */
      0x81902000U,
      0x8000069cU, /* CTRL.NOP fw=1 (drain W0) */
      0xc000019cU, /* CTRL.LIMM sl0, #0x00010000 (FLAT_ADDR_SPACE_LOCAL, bcc=0 ALWAYS) */
      0x11184020U, /* ISA_INT IADD r1, sl0, sc0 (u32, sf=W0, cc=EXEC_MASK) */
      0x81902000U,
      0x8000069cU, /* CTRL.NOP fw=1 (drain W0 before STMOV) */
      0x480b808aU, /* ISA_MOV STMOV [r1] <- r0 (mov_mode=2, W2[7]=1, bst=1, fw=0, sf=W0, fset=1) */
      0x00000c08U,
      0x804000b0U,
      0x8000071cU, /* CTRL.END fw=1 (wait W0) */
   };
   static const uint32_t volcanic_wgid_coeff_iidxwrite_vi[3] = {
      0x0008008aU, /* ISA_MOV IIDXWRITE cs[0+#0] <- vi0..vi2 (mov_mode=2, W2[7]=0, bst=3, sf=W0, fset=1) */
      0x82080c08U,
      0x8000071cU, /* CTRL.END fw=1 (wait W0) */
   };
   static const uint32_t volcanic_wgid_coeff_iidxwrite_const1[6] = {
      0x8001019cU, /* CTRL.LIMM sl0, #1 (bcc=0 ALWAYS) */
      0x11104020U, /* ISA_INT IADD r0, sl0, sc0 (u32, sf=W0, cc=EXEC_MASK) */
      0x81902000U,
      0x0018088aU, /* ISA_MOV IIDXWRITE cs[0+#0] <- r0 (mov_mode=2, W2[7]=0, bst=1, fw=1, sf=W1, fset=1) */
      0x80000c08U,
      0x80000b1cU, /* CTRL.END fw=2 (wait W1) */
   };
   static const uint32_t volcanic_wgid_coeff_stmov[4] = {
      0x4008008aU,
      0x02080c00U,
      0x804000b0U,
      0x8000071cU,
   };
   static const uint32_t volcanic_wgid_coeff_stmov_const1[7] = {
      0x8001019cU, /* CTRL.LIMM sl0, #1 (bcc=0 ALWAYS) */
      0x11104020U, /* ISA_INT IADD r0, sl0, sc0 (u32, sf=W0, cc=EXEC_MASK) */
      0x81902000U,
      0x4018088aU, /* ISA_MOV STMOV [cs+0] <- r0 (bst=1, W2[7]=1, fw=1, sf=W1, cc=EXEC_MASK) */
      0x00000c00U,
      0x804000b0U,
      0x80000b1cU, /* CTRL.END fw=2 (wait W1) */
   };
   static const uint32_t volcanic_wgid_coeff_stmov_always[4] = {
      0x4008008aU,
      0x02080c00U,
      0x804000a0U,
      0x8000071cU,
   };
   static const uint32_t volcanic_wgid_coeff_stmov_d0[4] = {
      0x4000088aU,
      0x02080c08U,
      0x804000b0U,
      0x8000031cU,
   };
   static const uint32_t volcanic_wgid_coeff_cs_bst3[3] = {
      0x000b80caU,
      0x82080800U,
      0x8000071cU,
   };
   static const uint32_t volcanic_wgid_coeff_cs_3x1[7] = {
      0x000b80caU, 0x80080800U,
      0x000f82caU, 0x80080800U,
      0x004b84caU, 0x80080800U,
      0x8000071cU,
   };
   static const uint32_t volcanic_wgid_coeff_cf_bst3[3] = {
      0x400b80caU,
      0x82080820U,
      0x8000071cU,
   };

   const uint32_t cdm_csf = PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info,
                                                  cdm_control_stream_format,
                                                  5U);
   const char *mode_env = getenv("PVR_VOLCANIC_COEFF_USC_MODE");
   if ((mode_env && strcmp(mode_env, "none") == 0) ||
       ((!mode_env || !mode_env[0]) && cdm_csf < 5U)) {
      device->usc_compute_wgid_coeff_bo = NULL;
      device->usc_compute_wgid_x_coeff_bo = NULL;
      if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
         fprintf(stderr,
                 "[pvr-volcanic] compute wgid coeff-update USC: mode=none "
                 "(5-dw shipping IF1 PDS)\n");
      }
      return VK_SUCCESS;
   }

   const char *mode_name = "dma_spill";
   const uint32_t *words = volcanic_wgid_coeff_dma_spill;
   uint32_t num_words = ARRAY_SIZE(volcanic_wgid_coeff_dma_spill);

   if (mode_env && mode_env[0]) {
      if (strcmp(mode_env, "dma_spill") == 0) {
         mode_name = "dma_spill";
         words = volcanic_wgid_coeff_dma_spill;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_dma_spill);
      } else if (strcmp(mode_env, "dma_spill_const1") == 0) {
         mode_name = "dma_spill_const1";
         words = volcanic_wgid_coeff_dma_spill_const1;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_dma_spill_const1);
      } else if (strcmp(mode_env, "stmov_flat_vi") == 0) {
         mode_name = "stmov_flat_vi";
         words = volcanic_wgid_coeff_stmov_flat_vi;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_stmov_flat_vi);
      } else if (strcmp(mode_env, "stmov_flat_const1") == 0) {
         mode_name = "stmov_flat_const1";
         words = volcanic_wgid_coeff_stmov_flat_const1;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_stmov_flat_const1);
      } else if (strcmp(mode_env, "iidxwrite_vi") == 0) {
         mode_name = "iidxwrite_vi";
         words = volcanic_wgid_coeff_iidxwrite_vi;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_iidxwrite_vi);
      } else if (strcmp(mode_env, "iidxwrite_const1") == 0) {
         mode_name = "iidxwrite_const1";
         words = volcanic_wgid_coeff_iidxwrite_const1;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_iidxwrite_const1);
      } else if (strcmp(mode_env, "stmov") == 0) {
         mode_name = "stmov";
         words = volcanic_wgid_coeff_stmov;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_stmov);
      } else if (strcmp(mode_env, "stmov_const1") == 0) {
         mode_name = "stmov_const1";
         words = volcanic_wgid_coeff_stmov_const1;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_stmov_const1);
      } else if (strcmp(mode_env, "stmov_always") == 0) {
         mode_name = "stmov_always";
         words = volcanic_wgid_coeff_stmov_always;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_stmov_always);
      } else if (strcmp(mode_env, "stmov_d0") == 0) {
         mode_name = "stmov_d0";
         words = volcanic_wgid_coeff_stmov_d0;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_stmov_d0);
      } else if (strcmp(mode_env, "cs_bst3") == 0) {
         mode_name = "cs_bst3";
         words = volcanic_wgid_coeff_cs_bst3;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_cs_bst3);
      } else if (strcmp(mode_env, "cs_3x1") == 0) {
         mode_name = "cs_3x1";
         words = volcanic_wgid_coeff_cs_3x1;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_cs_3x1);
      } else if (strcmp(mode_env, "cf_bst3") == 0) {
         mode_name = "cf_bst3";
         words = volcanic_wgid_coeff_cf_bst3;
         num_words = ARRAY_SIZE(volcanic_wgid_coeff_cf_bst3);
      }
   }

   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   result = pvr_gpu_upload_usc(device,
                               words,
                               num_words * sizeof(uint32_t),
                               cache_line_size,
                               &device->usc_compute_wgid_coeff_bo);
   if (result != VK_SUCCESS)
      return result;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      const uint64_t coeff_usc_va =
         device->usc_compute_wgid_coeff_bo->dev_addr.addr;
      const uint64_t coeff_usc_exec_off =
         coeff_usc_va - device->heaps.usc_heap->base_addr.addr;
      fprintf(stderr,
              "[pvr-volcanic] compute wgid coeff-update USC: mode=%s "
              "coeff_usc_va=0x%" PRIx64 " coeff_usc_exec_off=0x%" PRIx64
              " words=",
              mode_name,
              coeff_usc_va,
              coeff_usc_exec_off);
      for (uint32_t i = 0U; i < num_words; i++)
         fprintf(stderr, "%s%08x", i ? " " : "", words[i]);
      fprintf(stderr, "\n");
   }

   if (words != volcanic_wgid_coeff_dma_spill)
      return VK_SUCCESS;

   volcanic_wgid_coeff_dma_spill[9] = 0x008003f0U; /* 4B (vi0) */
   result = pvr_gpu_upload_usc(device,
                              words,
                              num_words * sizeof(uint32_t),
                              cache_line_size,
                              &device->usc_compute_wgid_x_coeff_bo);
   if (result == VK_SUCCESS && PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))
      fprintf(stderr,
              "[pvr-volcanic] compute wgid.x coeff-update USC: "
              "coeff_usc_va=0x%" PRIx64 " store=%08x\n",
              device->usc_compute_wgid_x_coeff_bo->dev_addr.addr,
              volcanic_wgid_coeff_dma_spill[9]);
   return result;
}

static VkResult pvr_volcanic_init_graphics_static_programs(struct pvr_device *device)
{
   /* Canonical 1-dword Volcanic 3D DOUTU PDS code (0xF4001002, end=1, mode=0)
    * used by BGND clear / load-op tasks (EOT uses DRM_PVR_STATIC_DATA_AREA_EOT).
    */
   static const uint32_t doutu_code[4] = { 0xf4001002U, 0U, 0U, 0U };
   static const uint32_t sh_dma_code[4] = { 0xf4001000U, 0U, 0U, 0U };
   static const uint32_t nop_usc[4] = { 0x8000031cU, 0U, 0U, 0U }; /* CTRL.END */
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   VkResult result;

   result = pvr_gpu_upload_pds(device,
                               NULL,
                               0U,
                               0U,
                               doutu_code,
                               ARRAY_SIZE(doutu_code),
                               16U,
                               16U,
                               &device->pds_volcanic_doutu_code);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_gpu_upload_pds(device,
                               NULL,
                               0U,
                               0U,
                               sh_dma_code,
                               ARRAY_SIZE(sh_dma_code),
                               16U,
                               16U,
                               &device->volcanic.sh_dma_pds_code);
   if (result != VK_SUCCESS) {
      pvr_bo_suballoc_free(device->pds_volcanic_doutu_code.pvr_bo);
      device->pds_volcanic_doutu_code.pvr_bo = NULL;
      return result;
   }

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         64U,
                         16U,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                         &device->volcanic.dce_arg_desc_bo);
   if (result != VK_SUCCESS) {
      pvr_bo_suballoc_free(device->volcanic.sh_dma_pds_code.pvr_bo);
      device->volcanic.sh_dma_pds_code.pvr_bo = NULL;
      pvr_bo_suballoc_free(device->pds_volcanic_doutu_code.pvr_bo);
      device->pds_volcanic_doutu_code.pvr_bo = NULL;
      return result;
   }
   memset(device->volcanic.dce_arg_desc_bo->bo->map, 0, 64U);
   uint64_t *arg_desc_words = (uint64_t *)device->volcanic.dce_arg_desc_bo->bo->map;
   arg_desc_words[0] = pvr_volcanic_dce_non_indexed_arg_desc();
   pvr_volcanic_dce_indexed_arg_desc(&arg_desc_words[2]);

   result = pvr_gpu_upload_usc(device,
                               nop_usc,
                               sizeof(nop_usc),
                               cache_line_size,
                               &device->usc_volcanic_nop_bo);
   if (result != VK_SUCCESS) {
      pvr_bo_free(device, device->volcanic.dce_arg_desc_bo);
      device->volcanic.dce_arg_desc_bo = NULL;
      pvr_bo_suballoc_free(device->volcanic.sh_dma_pds_code.pvr_bo);
      device->volcanic.sh_dma_pds_code.pvr_bo = NULL;
      pvr_bo_suballoc_free(device->pds_volcanic_doutu_code.pvr_bo);
      device->pds_volcanic_doutu_code.pvr_bo = NULL;
      return result;
   }

   const pvr_dev_addr_t nop_exec_off = PVR_DEV_ADDR(
      device->usc_volcanic_nop_bo->dev_addr.addr -
      device->heaps.usc_heap->base_addr.addr);
   struct pvr_volcanic_compute_pds_prog nop_fs_pds = { 0 };
   pvr_volcanic_emit_fragment_pds(&device->pdevice->dev_info,
                                  nop_exec_off,
                                  0U,
                                  false,
                                  &nop_fs_pds);
   assert(nop_fs_pds.data_size_dw == 3U && nop_fs_pds.code_size_dw == 1U &&
          nop_fs_pds.code[0] == 0xf4001002U);

   memset(device->volcanic.fs_nop_pds_blob,
          0,
          sizeof(device->volcanic.fs_nop_pds_blob));
   device->volcanic.fs_nop_pds_blob[0] = nop_fs_pds.data[0];
   device->volcanic.fs_nop_pds_blob[1] = nop_fs_pds.data[1];
   device->volcanic.fs_nop_pds_blob[2] = nop_fs_pds.data[2];
   device->volcanic.fs_nop_pds_blob[8] = nop_fs_pds.code[0];
   result = pvr_gpu_upload_pds(device,
                               device->volcanic.fs_nop_pds_blob,
                               ARRAY_SIZE(device->volcanic.fs_nop_pds_blob),
                               16U,
                               NULL,
                               0U,
                               0U,
                               16U,
                               &device->volcanic.fs_nop_pds);
   if (result != VK_SUCCESS) {
      pvr_bo_suballoc_free(device->usc_volcanic_nop_bo);
      device->usc_volcanic_nop_bo = NULL;
      pvr_bo_free(device, device->volcanic.dce_arg_desc_bo);
      device->volcanic.dce_arg_desc_bo = NULL;
      pvr_bo_suballoc_free(device->volcanic.sh_dma_pds_code.pvr_bo);
      device->volcanic.sh_dma_pds_code.pvr_bo = NULL;
      pvr_bo_suballoc_free(device->pds_volcanic_doutu_code.pvr_bo);
      device->pds_volcanic_doutu_code.pvr_bo = NULL;
      return result;
   }

   return VK_SUCCESS;
}

static void
pvr_volcanic_release_bo(struct pvr_device *device,
                        struct pvr_bo **bo,
                        bool unquiesced)
{
   if (!*bo)
      return;

   if (unquiesced)
      pvr_bo_free_unquiesced_host(device, *bo);
   else
      pvr_bo_free(device, *bo);
   *bo = NULL;
}

static void
pvr_volcanic_release_suballoc_bo(struct pvr_device *device,
                                 struct pvr_suballoc_bo **sbo,
                                 bool unquiesced)
{
   if (!*sbo)
      return;

   if (unquiesced) {
      pvr_bo_free_unquiesced_host(device, (*sbo)->bo);
      vk_free(&device->vk.alloc, *sbo);
   } else {
      pvr_bo_suballoc_free(*sbo);
   }
   *sbo = NULL;
}

static simple_mtx_t g_eot_usc_cache_list_mtx = SIMPLE_MTX_INITIALIZER;
static struct pvr_volcanic_eot_usc_cache *g_eot_usc_cache_list;

void pvr_volcanic_eot_usc_cache_init(struct pvr_device *device)
{
   struct pvr_volcanic_eot_usc_cache *cache =
      vk_zalloc(&device->vk.alloc, sizeof(*cache), 8U,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!cache)
      return;

   cache->device = device;
   simple_mtx_init(&cache->mtx, mtx_plain);

   simple_mtx_lock(&g_eot_usc_cache_list_mtx);
   cache->next = g_eot_usc_cache_list;
   g_eot_usc_cache_list = cache;
   simple_mtx_unlock(&g_eot_usc_cache_list_mtx);
}

struct pvr_volcanic_eot_usc_cache *
pvr_volcanic_eot_usc_cache_get(const struct pvr_device *device)
{
   if (!device)
      return NULL;

   struct pvr_volcanic_eot_usc_cache *found = NULL;
   simple_mtx_lock(&g_eot_usc_cache_list_mtx);
   for (struct pvr_volcanic_eot_usc_cache *c = g_eot_usc_cache_list;
        c; c = c->next) {
      if (c->device == device) {
         found = c;
         break;
      }
   }
   simple_mtx_unlock(&g_eot_usc_cache_list_mtx);
   return found;
}

void pvr_volcanic_eot_usc_cache_fini(struct pvr_device *device,
                                     bool unquiesced)
{
   if (!device)
      return;

   struct pvr_volcanic_eot_usc_cache *cache = NULL;
   simple_mtx_lock(&g_eot_usc_cache_list_mtx);
   struct pvr_volcanic_eot_usc_cache **link = &g_eot_usc_cache_list;
   while (*link) {
      if ((*link)->device == device) {
         cache = *link;
         *link = cache->next;
         cache->next = NULL;
         break;
      }
      link = &(*link)->next;
   }
   simple_mtx_unlock(&g_eot_usc_cache_list_mtx);

   if (!cache)
      return;

   for (unsigned i = 0U; i < ARRAY_SIZE(cache->entries); i++) {
      struct pvr_volcanic_eot_usc_cache_entry *e = &cache->entries[i];
      pvr_volcanic_release_suballoc_bo(device, &e->usc_bo, unquiesced);
      vk_free(&device->vk.alloc, e->usc_words_heap);
      e->usc_words_heap = NULL;
      e->valid = false;
   }
   pvr_volcanic_release_bo(device, &cache->pds_slab, unquiesced);
   cache->count = 0U;
   simple_mtx_destroy(&cache->mtx);
   vk_free(&device->vk.alloc, cache);
}

static void pvr_volcanic_finish_null_pages(struct pvr_device *device,
                                           bool unquiesced)
{
   for (unsigned i = 0U; i < PVR_VOLCANIC_XFER_PROG_COUNT; i++) {
      pvr_volcanic_release_suballoc_bo(
         device,
         &device->volcanic.xfer_progs[i].pds_primary.pvr_bo,
         unquiesced);
      pvr_volcanic_release_suballoc_bo(
         device,
         &device->volcanic.xfer_progs[i].usc_bo,
         unquiesced);
   }
   pvr_volcanic_release_suballoc_bo(device, &device->volcanic.fs_nop_pds.pvr_bo, unquiesced);
   pvr_volcanic_release_suballoc_bo(device, &device->usc_volcanic_nop_bo, unquiesced);
   pvr_volcanic_release_bo(device, &device->volcanic.dce_arg_desc_bo, unquiesced);
   for (unsigned i = 0U; i < ARRAY_SIZE(device->volcanic.cs_sh_load_pds); i++) {
      pvr_volcanic_release_suballoc_bo(
         device,
         &device->volcanic.cs_sh_load_pds[i].pvr_bo,
         unquiesced);
   }
   device->volcanic.cs_sh_load_pds_ready = 0U;
   for (unsigned i = 0U;
        i < ARRAY_SIZE(device->volcanic.cs_sh_load_preamble_pds);
        i++) {
      pvr_volcanic_release_suballoc_bo(
         device,
         &device->volcanic.cs_sh_load_preamble_pds[i].pvr_bo,
         unquiesced);
   }
   device->volcanic.cs_sh_load_preamble_pds_ready = 0U;
   pvr_volcanic_release_suballoc_bo(device, &device->volcanic.sh_dma_pds_code.pvr_bo, unquiesced);
   pvr_volcanic_release_suballoc_bo(device, &device->pds_volcanic_doutu_code.pvr_bo, unquiesced);
   pvr_volcanic_release_bo(device, &device->compute_local_mem_spill_bo, unquiesced);
   pvr_volcanic_release_suballoc_bo(device, &device->usc_compute_wgid_coeff_bo, unquiesced);
   pvr_volcanic_release_suballoc_bo(device, &device->usc_compute_wgid_x_coeff_bo, unquiesced);
   pvr_volcanic_release_suballoc_bo(device, &device->nop_program.pds.pvr_bo, unquiesced);
   pvr_volcanic_release_suballoc_bo(device, &device->nop_program.usc, unquiesced);
   pvr_volcanic_release_suballoc_bo(device, &device->nop_program.consts, unquiesced);
   pvr_volcanic_release_suballoc_bo(device, &device->pds_compute_fence_program.pvr_bo, unquiesced);
   pvr_volcanic_release_bo(device, &device->null_state.null_bo, unquiesced);
   pvr_volcanic_release_bo(device, &device->null_state.zero_bo, unquiesced);
   for (unsigned i = 0U; i < ARRAY_SIZE(device->volcanic.usc_prog_cache); i++) {
      pvr_volcanic_release_suballoc_bo(
         device,
         &device->volcanic.usc_prog_cache[i].bo,
         unquiesced);
      device->volcanic.usc_prog_cache[i].valid = false;
   }
   for (unsigned i = 0U; i < ARRAY_SIZE(device->volcanic.bgnd_load_cache); i++) {
      pvr_volcanic_release_suballoc_bo(
         device,
         &device->volcanic.bgnd_load_cache[i].bo,
         unquiesced);
      device->volcanic.bgnd_load_cache[i].valid = false;
   }
   __atomic_store_n(&device->volcanic.bgnd_load_cache_count,
                    0U,
                    __ATOMIC_RELEASE);
   for (unsigned i = 0U; i < ARRAY_SIZE(device->volcanic.bgnd_mrt_cache); i++) {
      pvr_volcanic_release_suballoc_bo(
         device,
         &device->volcanic.bgnd_mrt_cache[i].bo,
         unquiesced);
      vk_free(&device->vk.alloc, device->volcanic.bgnd_mrt_cache[i].usc_words);
      device->volcanic.bgnd_mrt_cache[i].usc_words = NULL;
      device->volcanic.bgnd_mrt_cache[i].valid = false;
   }
   __atomic_store_n(&device->volcanic.bgnd_mrt_cache_count,
                    0U,
                    __ATOMIC_RELEASE);
   __atomic_store_n(&device->volcanic.clear_cache.ds_fs_ready,
                    false,
                    __ATOMIC_RELEASE);
   pvr_volcanic_release_suballoc_bo(
      device, &device->volcanic.clear_cache.ds_fs_usc_bo, unquiesced);
   pvr_volcanic_release_suballoc_bo(
      device, &device->volcanic.clear_cache.ds_fs_pds_bo, unquiesced);
   pvr_volcanic_release_suballoc_bo(
      device, &device->volcanic.clear_cache.ds_fs_ps_entry_bo, unquiesced);
   for (unsigned i = 0U; i < 2U; i++) {
      __atomic_store_n(&device->volcanic.clear_cache.vs_usc_ready[i],
                       false,
                       __ATOMIC_RELEASE);
      pvr_volcanic_release_suballoc_bo(
         device, &device->volcanic.clear_cache.vs_usc_bo[i], unquiesced);
      __atomic_store_n(&device->volcanic.clear_cache.fs_vs_ready[i],
                       false,
                       __ATOMIC_RELEASE);
      pvr_volcanic_release_suballoc_bo(
         device, &device->volcanic.clear_cache.fs_vbo_bo[i], unquiesced);
      pvr_volcanic_release_suballoc_bo(
         device, &device->volcanic.clear_cache.fs_vs_pds_bo[i], unquiesced);
   }
   __atomic_store_n(&device->volcanic.clear_cache.arg_desc_ready,
                    false,
                    __ATOMIC_RELEASE);
   pvr_volcanic_release_suballoc_bo(
      device, &device->volcanic.clear_cache.arg_desc_bo, unquiesced);
   pvr_volcanic_eot_usc_cache_fini(device, unquiesced);
}

static void pvr_volcanic_drain_deferred_bos(struct pvr_device *device,
                                            bool unquiesced)
{
   pvr_volcanic_release_bo(device,
                           &device->volcanic.shared_spill.bo,
                           unquiesced);
   pvr_volcanic_release_bo(device,
                           &device->volcanic.shared_private.bo,
                           unquiesced);
   list_for_each_entry_safe (struct pvr_volcanic_deferred_bo_batch,
                             batch,
                             &device->volcanic_deferred_bo_batches,
                             link) {
      list_del(&batch->link);
      if (batch->sync_fd >= 0)
         close(batch->sync_fd);
      for (uint32_t i = 0U; i < batch->manifest_count; i++) {
         struct pvr_volcanic_bo_manifest *m = batch->manifests[i];
         if (!m || !p_atomic_dec_zero(&m->ref_count))
            continue;
         for (uint32_t b = 0U; b < m->bo_count; b++)
            pvr_volcanic_release_bo(device, &m->bos[b], unquiesced);
         for (uint32_t r = 0U; r < m->rt_dataset_count; r++) {
            if (unquiesced)
               pvr_volcanic_render_target_dataset_destroy_unquiesced_host(
                  m->rt_datasets[r]);
            else
               pvr_volcanic_render_target_dataset_destroy(m->rt_datasets[r]);
         }
         vk_free(&device->vk.alloc, m);
      }
      list_for_each_entry_safe (struct pvr_suballoc_bo,
                                deferred_sbo,
                                &batch->suballoc_bos,
                                link) {
         list_del(&deferred_sbo->link);
         pvr_volcanic_release_suballoc_bo(device, &deferred_sbo, unquiesced);
      }
      vk_free(&device->vk.alloc, batch);
   }
   list_for_each_entry_safe (struct pvr_bo,
                             deferred_bo,
                             &device->volcanic_deferred_bos,
                             link) {
      list_del(&deferred_bo->link);
      pvr_volcanic_release_bo(device, &deferred_bo, unquiesced);
   }
   list_for_each_entry_safe (struct pvr_suballoc_bo,
                             deferred_sbo,
                             &device->volcanic_deferred_suballoc_bos,
                             link) {
      list_del(&deferred_sbo->link);
      pvr_volcanic_release_suballoc_bo(device, &deferred_sbo, unquiesced);
   }
   list_for_each_entry_safe (struct pvr_winsys_vma,
                             deferred_vma,
                             &device->volcanic_deferred_vmas,
                             deferred_link) {
      list_del(&deferred_vma->deferred_link);
      if (unquiesced && device->ws->ops->bo_free_unquiesced_host) {
         device->ws->ops->bo_free_unquiesced_host(device->ws,
                                                  NULL,
                                                  deferred_vma,
                                                  false);
      } else {
         device->ws->ops->vma_unmap(deferred_vma);
         device->ws->ops->heap_free(deferred_vma);
      }
   }
   list_for_each_entry_safe (struct pvr_volcanic_deferred_mem_bo,
                             deferred_mem,
                             &device->volcanic_deferred_mem_bos,
                             link) {
      list_del(&deferred_mem->link);
      if (deferred_mem->bo) {
         if (unquiesced && device->ws->ops->bo_free_unquiesced_host) {
            device->ws->ops->bo_free_unquiesced_host(
               device->ws,
               deferred_mem->bo,
               NULL,
               deferred_mem->host_mapped);
         } else {
            if (deferred_mem->host_mapped)
               device->ws->ops->buffer_unmap(deferred_mem->bo, false);
            device->ws->ops->buffer_destroy(deferred_mem->bo);
         }
      }
      vk_free(&device->vk.alloc, deferred_mem);
   }
}

static void pvr_volcanic_finish_suballocators(struct pvr_device *device,
                                              bool unquiesced)
{
   struct pvr_suballocator *suballocs[] = {
      &device->suballoc_csb,
      &device->suballoc_vis_test,
      &device->suballoc_usc,
      &device->suballoc_transfer,
      &device->suballoc_vdm_dce,
      &device->suballoc_texture_state,
      &device->suballoc_pds_indirect,
      &device->suballoc_pds,
      &device->suballoc_general_uncached,
      &device->suballoc_tess_gpu,
      &device->suballoc_gs_scratch,
      &device->suballoc_general,
   };

   for (unsigned i = 0U; i < ARRAY_SIZE(suballocs); i++) {
      if (unquiesced)
         pvr_bo_suballocator_fini_unquiesced_host(suballocs[i]);
      else
         pvr_bo_suballocator_fini(suballocs[i]);
   }
}

static enum pvr_volcanic_cdm_fence_mode pvr_volcanic_get_cdm_fence_mode(void)
{
   static const char *const modes[] = {
      [PVR_VOLCANIC_CDM_FENCE_TIER1] = "tier1",
      [PVR_VOLCANIC_CDM_FENCE_TIER2A] = "tier2a",
      [PVR_VOLCANIC_CDM_FENCE_TIER2B] = "tier2b",
      [PVR_VOLCANIC_CDM_FENCE_TIER2B_PDS] = "tier2b_pds",
      [PVR_VOLCANIC_CDM_FENCE_TIER2B_SEQ] = "tier2b_seq",
      [PVR_VOLCANIC_CDM_FENCE_TIER3] = "tier3",
      [PVR_VOLCANIC_CDM_FENCE_TIER3_PDS] = "tier3_pds",
   };
   const char *env = getenv("PVR_VOLCANIC_CDM_FENCE_MODE");
   if (env) {
      for (unsigned i = PVR_VOLCANIC_CDM_FENCE_TIER1; i < ARRAY_SIZE(modes); ++i) {
         if (strcmp(env, modes[i]) == 0)
            return i;
      }
   }
   return PVR_VOLCANIC_CDM_FENCE_LEGACY;
}

/* PVR_VOLCANIC_GPU_3D_B2I selects how buffers are copied to twiddled 3D images:
 *    unset, 1: with a compute shader
 *    0:        on the CPU, once the queue is idle (kill-switch)
 *    pace:     like 1, but the CPU waits for the queue before each copy
 *    sync:     like 1, but the CPU waits for the queue after each copy
 * The last two are for debugging. If "sync" fixes a problem and "pace" does
 * not, work after the copy is missing a dependency on it. If "pace" fixes it
 * too, the problem depends on the CPU throttling the queue.
 */
static enum pvr_volcanic_gpu_3d_b2i pvr_volcanic_get_gpu_3d_b2i(void)
{
   const char *env = getenv("PVR_VOLCANIC_GPU_3D_B2I");
   if (!env)
      return PVR_VOLCANIC_GPU_3D_B2I_ON;
   if (strcmp(env, "0") == 0)
      return PVR_VOLCANIC_GPU_3D_B2I_OFF;
   if (strcmp(env, "1") == 0)
      return PVR_VOLCANIC_GPU_3D_B2I_ON;
   if (strcmp(env, "pace") == 0)
      return PVR_VOLCANIC_GPU_3D_B2I_PACE;
   if (strcmp(env, "sync") == 0)
      return PVR_VOLCANIC_GPU_3D_B2I_SYNC;
   return PVR_VOLCANIC_GPU_3D_B2I_ON;
}

static void pvr_volcanic_finish_pipeline_cache(struct pvr_device *device)
{
   struct pvr_volcanic_pipeline_cache *mem = &device->volcanic.mem_cache;

   /* Weak references are removed on the last unref, before cache teardown. */
   for (uint32_t i = 0; i < mem->count; i++) {
      const uint32_t idx = (mem->first + i) % ARRAY_SIZE(mem->entries);
      vk_pipeline_cache_object_unref(&device->vk, &mem->entries[idx]->base);
   }
   simple_mtx_destroy(&mem->mtx);
   if (mem->cache)
      vk_pipeline_cache_destroy(mem->cache, NULL);
}

VkResult PVR_PER_ARCH(create_device)(struct pvr_physical_device *pdevice,
                                     const VkDeviceCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkDevice *pDevice)
{
   const struct pvr_device_info *dev_info = &pdevice->dev_info;
   struct pvr_instance *instance = pdevice->instance;
   struct vk_device_dispatch_table dispatch_table;
   struct pvr_device *device;
   struct pvr_winsys *ws;
   bool unquiesced = false;
   VkResult result;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
   assert(dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC);

   result = pvr_winsys_create(pdevice->render_path,
                              pdevice->display_path,
                              false,
                              pAllocator ? pAllocator : &instance->vk.alloc,
                              &ws);
   if (result != VK_SUCCESS)
      return result;

   device = vk_zalloc2(&instance->vk.alloc,
                       pAllocator,
                       sizeof(*device),
                       8,
                       VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device) {
      result = vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_winsys_destroy;
   }

   vk_device_dispatch_table_from_entrypoints(&device->volcanic.command_dispatch,
                                             &PVR_PER_ARCH(device_entrypoints),
                                             true);
   vk_device_dispatch_table_from_entrypoints(&device->volcanic.command_dispatch,
                                             &pvr_device_entrypoints,
                                             false);
   vk_device_dispatch_table_from_entrypoints(&device->volcanic.command_dispatch,
                                             &wsi_device_entrypoints,
                                             false);

   vk_device_dispatch_table_from_entrypoints(&device->volcanic.command_dispatch,
                                             &vk_common_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &vk_cmd_enqueue_unless_primary_device_entrypoints,
                                             true);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &PVR_PER_ARCH(device_entrypoints),
                                             false);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &pvr_device_entrypoints,
                                             false);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &wsi_device_entrypoints,
                                             false);

   result = vk_device_init(&device->vk,
                           &pdevice->vk,
                           &dispatch_table,
                           pCreateInfo,
                           pAllocator);
   if (result != VK_SUCCESS)
      goto err_free_device;

   device->vk.command_dispatch_table = &device->volcanic.command_dispatch;
   device->instance = instance;
   device->pdevice = pdevice;
   device->ws = ws;
   ws->vk_device = &device->vk;
   device->vk.check_status = pvr_volcanic_device_check_status;
   simple_mtx_init(&device->volcanic.cs_sh_load_pds_mtx, mtx_plain);
   simple_mtx_init(&device->volcanic.gpu_xfer_mtx, mtx_plain);
   device->volcanic.cdm_bisect = pvr_volcanic_get_cdm_bisect_mode();
   device->volcanic.cdm_fence_mode = pvr_volcanic_get_cdm_fence_mode();
   device->volcanic.min_vtxins = pvr_volcanic_get_min_vtxins();
   const char *keep_env = getenv("PVR_VOLCANIC_KEEP_PDS_FENCE");
   device->volcanic.keep_pds_fence = !(keep_env && strcmp(keep_env, "0") == 0);
   const uint32_t cdm_csf =
      PVR_GET_FEATURE_VALUE(&pdevice->dev_info, cdm_control_stream_format, 5U);
   const char *split_env = getenv("PVR_VOLCANIC_BARRIER_SPLIT_SUBCMD");
   device->volcanic.split_barrier_subcmd =
      split_env && strcmp(split_env, "1") == 0;
   device->volcanic.split_compute_barrier_subcmd =
      split_env ? device->volcanic.split_barrier_subcmd : false;
   const char *single_doutd_env = getenv("PVR_VOLCANIC_SINGLE_DOUTD");
   device->volcanic.single_doutd =
      single_doutd_env && strcmp(single_doutd_env, "1") == 0;
   const char *cdm_item_env = getenv("PVR_VOLCANIC_CDM_ITEM");
   device->volcanic.force_linear_morton =
      !cdm_item_env || strcmp(cdm_item_env, "0") != 0;
   const char *cpu_xfer_env = getenv("PVR_VOLCANIC_CPU_TRANSFER");
   device->volcanic.cpu_transfer =
      cpu_xfer_env && strcmp(cpu_xfer_env, "1") == 0;
   device->volcanic.gpu_3d_b2i = pvr_volcanic_get_gpu_3d_b2i();
   const char *load_clip_env = getenv("PVR_VOLCANIC_LOAD_TILE_CLIP");
   device->volcanic.load_tile_clip =
      !load_clip_env || strcmp(load_clip_env, "0") != 0;
   const char *region_clip_env = getenv("PVR_VOLCANIC_REGION_CLIP");
   device->volcanic.region_clip =
      !region_clip_env || strcmp(region_clip_env, "0") != 0;
   device->volcanic.robust_gfx_ssbos = pvr_volcanic_app_needs_robust_ssbos(
      instance->vk.app_info.app_name, instance->vk.app_info.engine_name,
      device->vk.enabled_features.robustBufferAccess);
   const char *cache_env_opts_env = getenv("PVR_VOLCANIC_CACHE_ENV_OPTS");
   device->volcanic.cache_env_opts =
      !cache_env_opts_env || strcmp(cache_env_opts_env, "0") != 0;
   const char *csb_recycle_env = getenv("PVR_VOLCANIC_CSB_BO_RECYCLE");
   device->volcanic.recycle_csb_bos =
      !csb_recycle_env || strcmp(csb_recycle_env, "0") != 0;
   const char *geom_sync_env = getenv("PVR_VOLCANIC_ELIDE_GEOM_SYNC");
   device->volcanic.elide_unused_geom_sync =
      !geom_sync_env || strcmp(geom_sync_env, "0") != 0;
   const char *opaque_hsr_env = getenv("PVR_VOLCANIC_OPAQUE_BLEND_HSR");
   device->volcanic.opaque_blend_hsr =
      !(opaque_hsr_env && strcmp(opaque_hsr_env, "0") == 0);
   device->volcanic.g4a2_bisect = getenv("PVR_VOLCANIC_G4A2_BISECT");
   const char *zls_elision_env = getenv("PVR_VOLCANIC_ZLS_ELISION");
   device->volcanic.elide_noop_zls =
      !zls_elision_env || (strcmp(zls_elision_env, "0") != 0 &&
                           strcasecmp(zls_elision_env, "false") != 0);
   const char *fbcdc_env = getenv("PVR_VOLCANIC_FBCDC");
   device->volcanic.fbcdc_enable =
      !fbcdc_env || (strcmp(fbcdc_env, "0") != 0 &&
                     strcasecmp(fbcdc_env, "false") != 0);
   const char *dump_rgn_env = getenv("PVR_VOLCANIC_DUMP_RGN");
   device->volcanic.dump_rgn =
      dump_rgn_env && dump_rgn_env[0] != '\0' && dump_rgn_env[0] != '0';
   const char *debug_3d_env = getenv("PVR_VOLCANIC_DEBUG_3D");
   device->volcanic.debug_3d =
      debug_3d_env && debug_3d_env[0] != '\0' && debug_3d_env[0] != '0';
   device->volcanic.prof_split_hash = pvr_kick_prof_split_hash();
   device->volcanic.draw_attr = pvr_volcanic_draw_attr_create();

   const struct vk_pipeline_cache_create_info mem_cache_info = {
      .force_enable = true,
      .weak_ref = true,
   };
   simple_mtx_init(&device->volcanic.mem_cache.mtx, mtx_plain);
   device->volcanic.mem_cache.cache =
      vk_pipeline_cache_create(&device->vk, &mem_cache_info, NULL);

   vk_device_set_drm_fd(&device->vk, ws->render_fd);

   if (ws->features.supports_threaded_submit)
      vk_device_enable_threaded_submit(&device->vk);

   ws->ops->get_heaps_info(ws, &device->heaps);
   if (!device->heaps.vdm_dce_heap || !device->heaps.texture_state_heap) {
      result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
      goto err_vk_device_finish;
   }

   result = pvr_bo_store_create(device);
   if (result != VK_SUCCESS)
      goto err_vk_device_finish;

   pvr_bo_suballocator_init(&device->suballoc_general,
                            device->heaps.general_heap,
                            device,
                            PVR_VOLCANIC_SUBALLOCATOR_SIZE);
   device->suballoc_general.max_cached_total_bytes =
      PVR_VOLCANIC_SUBALLOC_HOT_CACHE_BYTES;
   pvr_bo_suballocator_init_flags(&device->suballoc_general_uncached,
                                  device->heaps.general_heap,
                                  device,
                                  PVR_VOLCANIC_SUBALLOCATOR_SIZE,
                                  PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                                     PVR_BO_ALLOC_FLAG_GPU_UNCACHED);
   device->suballoc_general_uncached.max_cached_total_bytes =
      PVR_VOLCANIC_SUBALLOC_HOT_CACHE_BYTES;
   pvr_bo_suballocator_init_flags(&device->suballoc_tess_gpu,
                                  device->heaps.general_heap,
                                  device,
                                  PVR_VOLCANIC_TESS_GPU_SUBALLOCATOR_SIZE,
                                  PVR_BO_ALLOC_FLAG_GPU_UNCACHED);
   device->suballoc_tess_gpu.max_cached_bo_size =
      PVR_VOLCANIC_TESS_GPU_MAX_CACHED_BO_SIZE;
   device->suballoc_tess_gpu.max_cached_total_bytes =
      PVR_VOLCANIC_TESS_GPU_MAX_CACHED_TOTAL_BYTES;
   pvr_bo_suballocator_init_flags(&device->suballoc_gs_scratch,
                                  device->heaps.general_heap,
                                  device,
                                  PVR_VOLCANIC_GS_SCRATCH_SUBALLOCATOR_SIZE,
                                  PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                                     PVR_BO_ALLOC_FLAG_GPU_UNCACHED);
   device->suballoc_gs_scratch.max_cached_bo_size =
      PVR_VOLCANIC_GS_SCRATCH_MAX_CACHED_BO_SIZE;
   device->suballoc_gs_scratch.max_cached_total_bytes =
      PVR_VOLCANIC_GS_SCRATCH_MAX_CACHED_TOTAL_BYTES;
   pvr_bo_suballocator_init(&device->suballoc_pds,
                            device->heaps.pds_heap,
                            device,
                            PVR_VOLCANIC_SUBALLOCATOR_SIZE);
   device->suballoc_pds.max_cached_total_bytes =
      PVR_VOLCANIC_SUBALLOC_HOT_CACHE_BYTES;
   pvr_bo_suballocator_init(&device->suballoc_pds_indirect,
                            device->heaps.pds_indirect_heap,
                            device,
                            PVR_VOLCANIC_SUBALLOCATOR_SIZE);
   device->suballoc_pds_indirect.max_cached_total_bytes =
      PVR_VOLCANIC_SUBALLOC_COLD_CACHE_BYTES;
   pvr_bo_suballocator_init(&device->suballoc_texture_state,
                            device->heaps.texture_state_heap,
                            device,
                            PVR_VOLCANIC_SUBALLOCATOR_SIZE);
   device->suballoc_texture_state.max_cached_total_bytes =
      PVR_VOLCANIC_SUBALLOC_HOT_CACHE_BYTES;
   pvr_bo_suballocator_init(&device->suballoc_vdm_dce,
                            device->heaps.vdm_dce_heap,
                            device,
                            PVR_VOLCANIC_SUBALLOCATOR_SIZE);
   device->suballoc_vdm_dce.max_cached_total_bytes =
      PVR_VOLCANIC_SUBALLOC_HOT_CACHE_BYTES;
   list_inithead(&device->volcanic_deferred_bos);
   list_inithead(&device->volcanic_deferred_bo_batches);
   list_inithead(&device->volcanic_deferred_suballoc_bos);
   list_inithead(&device->volcanic_deferred_rt_datasets);
   list_inithead(&device->volcanic_deferred_vmas);
   list_inithead(&device->volcanic_deferred_mem_bos);
   device->volcanic_unquiesced_loss = 0;
   pvr_bo_suballocator_init(&device->suballoc_transfer,
                            device->heaps.transfer_frag_heap,
                            device,
                            PVR_VOLCANIC_SUBALLOCATOR_SIZE);
   device->suballoc_transfer.max_cached_total_bytes =
      PVR_VOLCANIC_SUBALLOC_COLD_CACHE_BYTES;
   pvr_bo_suballocator_init(&device->suballoc_usc,
                            device->heaps.usc_heap,
                            device,
                            PVR_VOLCANIC_SUBALLOCATOR_SIZE);
   device->suballoc_usc.max_cached_total_bytes =
      PVR_VOLCANIC_SUBALLOC_HOT_CACHE_BYTES;
   pvr_bo_suballocator_init(&device->suballoc_vis_test,
                            device->heaps.vis_test_heap,
                            device,
                            PVR_VOLCANIC_SUBALLOCATOR_SIZE);
   device->suballoc_vis_test.max_cached_total_bytes =
      PVR_VOLCANIC_SUBALLOC_COLD_CACHE_BYTES;
   pvr_bo_suballocator_init(&device->suballoc_csb,
                            device->heaps.general_heap,
                            device,
                            PVR_CMD_BUFFER_CSB_BO_SIZE);
   device->suballoc_csb.max_cached_total_bytes =
      PVR_VOLCANIC_SUBALLOC_CSB_CACHE_BYTES;

   p_atomic_inc(&instance->active_device_count);

   result = pvr_volcanic_init_null_pages(device);
   if (result != VK_SUCCESS)
      goto err_dec_device_count;

   result = pvr_volcanic_border_color_table_init(device);
   if (result != VK_SUCCESS)
      goto err_finish_null_pages;

   result = pvr_volcanic_fbcdc_table_init(device);
   if (result != VK_SUCCESS)
      goto err_finish_null_pages;

   result = pvr_volcanic_init_compute_fence_pds(device);
   if (result != VK_SUCCESS)
      goto err_finish_null_pages;

   result = pvr_volcanic_init_compute_usc_drain_program(device);
   if (result != VK_SUCCESS)
      goto err_finish_null_pages;

   result = pvr_volcanic_init_compute_local_mem_spill_bo(device);
   if (result != VK_SUCCESS)
      goto err_finish_null_pages;

   result = pvr_volcanic_init_compute_wgid_coeff_usc(device);
   if (result != VK_SUCCESS)
      goto err_finish_null_pages;

   result = pvr_volcanic_init_transfer_programs(device);
   if (result != VK_SUCCESS)
      goto err_finish_null_pages;

   result = pvr_volcanic_init_graphics_static_programs(device);
   if (result != VK_SUCCESS)
      goto err_finish_null_pages;

   result = pvr_free_list_create(device,
                                 PVR_VOLCANIC_GLOBAL_FREE_LIST_INITIAL_SIZE,
                                 PVR_VOLCANIC_GLOBAL_FREE_LIST_MAX_SIZE,
                                 PVR_VOLCANIC_GLOBAL_FREE_LIST_GROW_SIZE,
                                 PVR_VOLCANIC_GLOBAL_FREE_LIST_GROW_THRESHOLD,
                                 NULL,
                                 &device->global_free_list);
   if (result != VK_SUCCESS)
      goto err_finish_null_pages;

   simple_mtx_init(&device->tile_buffer_state.mtx, mtx_plain);
   simple_mtx_init(&device->rs_mtx, mtx_plain);
   simple_mtx_init(&device->volcanic.internal_compute_mtx, mtx_plain);
   simple_mtx_init(&device->volcanic.tess_gen_mtx, mtx_plain);
   simple_mtx_init(&device->volcanic.usc_prog_cache_mtx, mtx_plain);
   simple_mtx_init(&device->volcanic.bgnd_load_cache_mtx, mtx_plain);
   simple_mtx_init(&device->volcanic.bgnd_mrt_cache_mtx, mtx_plain);
   simple_mtx_init(&device->volcanic.clear_cache_mtx, mtx_plain);
   pvr_volcanic_eot_usc_cache_init(device);
   device->volcanic.internal_compute_ctx = NULL;
   simple_mtx_init(&device->compute_shmem_pool_mtx, mtx_plain);
   simple_mtx_init(&device->volcanic.shared_scratch_mtx, mtx_plain);
   device->volcanic.scratch_wait_ms = 10000U;
   list_inithead(&device->compute_shmem_idle_slots);
   for (unsigned q = 0U; q < ARRAY_SIZE(device->compute_shmem_inflight_slots); q++)
      list_inithead(&device->compute_shmem_inflight_slots[q]);
   list_inithead(&device->compute_shmem_pinned_slots);
   device->compute_shmem_idle_count = 0U;
   simple_mtx_init(&device->volcanic_rt_cache.mtx, mtx_plain);
   device->volcanic_rt_cache.count = 0U;
   list_inithead(&device->render_states);
   list_inithead(&device->volcanic.bptc_aliases);

   result = pvr_volcanic_queues_create(device, pCreateInfo);
   if (result != VK_SUCCESS)
      goto err_free_list_destroy;

   device->global_cmd_buffer_submit_count = 0;
   device->global_queue_present_count = 0;

   *pDevice = pvr_device_to_handle(device);
   return VK_SUCCESS;

err_free_list_destroy:
   device->ws->compute_teardown_unquiesced =
      device->ws->compute_teardown_unquiesced ||
      p_atomic_read(&device->volcanic_unquiesced_loss) ||
      vk_device_is_lost_no_report(&device->vk);
   pvr_volcanic_shmem_pool_fini(device);
   unquiesced = device->ws->compute_teardown_unquiesced ||
                p_atomic_read(&device->volcanic_unquiesced_loss) ||
                vk_device_is_lost_no_report(&device->vk);
   device->ws->compute_teardown_unquiesced = unquiesced;
   if (unquiesced) {
      pvr_volcanic_shmem_pool_free_unquiesced_host(device);
      pvr_free_list_destroy_unquiesced_host(device->global_free_list);
   } else {
      pvr_free_list_destroy(device->global_free_list);
   }
   pvr_volcanic_rt_cache_fini(device, unquiesced);
   simple_mtx_destroy(&device->volcanic_rt_cache.mtx);
   simple_mtx_destroy(&device->tile_buffer_state.mtx);
   if (device->volcanic.internal_compute_ctx) {
      pvr_volcanic_compute_ctx_destroy(device->volcanic.internal_compute_ctx);
      device->volcanic.internal_compute_ctx = NULL;
   }
   for (uint32_t d = 0U; d < ARRAY_SIZE(device->volcanic.tess_gen_pipeline); d++) {
      if (device->volcanic.tess_gen_pipeline[d]) {
         PVR_PER_ARCH(DestroyPipeline)(
            pvr_device_to_handle(device),
            pvr_volcanic_pipeline_to_handle(device->volcanic.tess_gen_pipeline[d]),
            NULL);
         device->volcanic.tess_gen_pipeline[d] = NULL;
      }
   }
   if (device->volcanic.tess_prefix_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(device->volcanic.tess_prefix_pipeline),
         NULL);
      device->volcanic.tess_prefix_pipeline = NULL;
   }
   if (device->volcanic.tess_prefix_block_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.tess_prefix_block_pipeline),
         NULL);
      device->volcanic.tess_prefix_block_pipeline = NULL;
   }
   if (device->volcanic.tess_prefix_scan_blocks_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.tess_prefix_scan_blocks_pipeline),
         NULL);
      device->volcanic.tess_prefix_scan_blocks_pipeline = NULL;
   }
   if (device->volcanic.tess_prefix_add_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.tess_prefix_add_pipeline),
         NULL);
      device->volcanic.tess_prefix_add_pipeline = NULL;
   }
   if (device->volcanic.tess_pass_abort_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.tess_pass_abort_pipeline),
         NULL);
      device->volcanic.tess_pass_abort_pipeline = NULL;
   }
   if (device->volcanic.gs_prefix_block_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.gs_prefix_block_pipeline),
         NULL);
      device->volcanic.gs_prefix_block_pipeline = NULL;
   }
   if (device->volcanic.gs_prefix_scan_blocks_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.gs_prefix_scan_blocks_pipeline),
         NULL);
      device->volcanic.gs_prefix_scan_blocks_pipeline = NULL;
   }
   if (device->volcanic.gs_prefix_add_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.gs_prefix_add_pipeline),
         NULL);
      device->volcanic.gs_prefix_add_pipeline = NULL;
   }
   if (device->volcanic.gs_idx_fill_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(device->volcanic.gs_idx_fill_pipeline),
         NULL);
      device->volcanic.gs_idx_fill_pipeline = NULL;
   }
   if (device->volcanic.gs_compact_fused_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(device->volcanic.gs_compact_fused_pipeline),
         NULL);
      device->volcanic.gs_compact_fused_pipeline = NULL;
   }
   simple_mtx_destroy(&device->volcanic.tess_gen_mtx);
   simple_mtx_destroy(&device->volcanic.internal_compute_mtx);
   simple_mtx_destroy(&device->volcanic.usc_prog_cache_mtx);
   simple_mtx_destroy(&device->volcanic.bgnd_load_cache_mtx);
   simple_mtx_destroy(&device->volcanic.bgnd_mrt_cache_mtx);
   simple_mtx_destroy(&device->volcanic.clear_cache_mtx);
   pvr_volcanic_drain_deferred_bos(device, unquiesced);
   simple_mtx_destroy(&device->compute_shmem_pool_mtx);
   simple_mtx_destroy(&device->volcanic.shared_scratch_mtx);
   simple_mtx_destroy(&device->rs_mtx);
err_finish_null_pages:
   pvr_volcanic_fbcdc_table_finish(device, unquiesced);
   pvr_volcanic_border_color_table_finish(device, unquiesced);
   pvr_volcanic_finish_null_pages(device, unquiesced);
err_dec_device_count:
   p_atomic_dec(&instance->active_device_count);
   pvr_volcanic_finish_suballocators(device, unquiesced);
   pvr_bo_store_destroy(device);
err_vk_device_finish:
   pvr_volcanic_finish_pipeline_cache(device);
   vk_device_finish(&device->vk);
err_free_device:
   vk_free2(&instance->vk.alloc, pAllocator, device);
err_winsys_destroy:
   pvr_winsys_destroy(ws);
   return result;
}

void PVR_PER_ARCH(destroy_device)(struct pvr_device *device,
                                  const VkAllocationCallbacks *pAllocator)
{
   if (!device)
      return;

   device->ws->compute_teardown_unquiesced =
      device->ws->compute_teardown_unquiesced ||
      p_atomic_read(&device->volcanic_unquiesced_loss) ||
      vk_device_is_lost_no_report(&device->vk);

   pvr_volcanic_queues_destroy(device);
   for (uint32_t d = 0U; d < ARRAY_SIZE(device->volcanic.tess_gen_pipeline); d++) {
      if (device->volcanic.tess_gen_pipeline[d]) {
         PVR_PER_ARCH(DestroyPipeline)(
            pvr_device_to_handle(device),
            pvr_volcanic_pipeline_to_handle(device->volcanic.tess_gen_pipeline[d]),
            NULL);
         device->volcanic.tess_gen_pipeline[d] = NULL;
      }
   }
   if (device->volcanic.tess_prefix_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(device->volcanic.tess_prefix_pipeline),
         NULL);
      device->volcanic.tess_prefix_pipeline = NULL;
   }
   if (device->volcanic.tess_prefix_block_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.tess_prefix_block_pipeline),
         NULL);
      device->volcanic.tess_prefix_block_pipeline = NULL;
   }
   if (device->volcanic.tess_prefix_scan_blocks_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.tess_prefix_scan_blocks_pipeline),
         NULL);
      device->volcanic.tess_prefix_scan_blocks_pipeline = NULL;
   }
   if (device->volcanic.tess_prefix_add_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.tess_prefix_add_pipeline),
         NULL);
      device->volcanic.tess_prefix_add_pipeline = NULL;
   }
   if (device->volcanic.tess_pass_abort_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.tess_pass_abort_pipeline),
         NULL);
      device->volcanic.tess_pass_abort_pipeline = NULL;
   }
   if (device->volcanic.gs_prefix_block_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.gs_prefix_block_pipeline),
         NULL);
      device->volcanic.gs_prefix_block_pipeline = NULL;
   }
   if (device->volcanic.gs_prefix_scan_blocks_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.gs_prefix_scan_blocks_pipeline),
         NULL);
      device->volcanic.gs_prefix_scan_blocks_pipeline = NULL;
   }
   if (device->volcanic.gs_prefix_add_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(
            device->volcanic.gs_prefix_add_pipeline),
         NULL);
      device->volcanic.gs_prefix_add_pipeline = NULL;
   }
   if (device->volcanic.gs_idx_fill_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(device->volcanic.gs_idx_fill_pipeline),
         NULL);
      device->volcanic.gs_idx_fill_pipeline = NULL;
   }
   if (device->volcanic.gs_compact_fused_pipeline) {
      PVR_PER_ARCH(DestroyPipeline)(
         pvr_device_to_handle(device),
         pvr_volcanic_pipeline_to_handle(device->volcanic.gs_compact_fused_pipeline),
         NULL);
      device->volcanic.gs_compact_fused_pipeline = NULL;
   }
   simple_mtx_destroy(&device->volcanic.tess_gen_mtx);
   if (device->volcanic.internal_compute_ctx) {
      pvr_volcanic_compute_ctx_destroy(device->volcanic.internal_compute_ctx);
      device->volcanic.internal_compute_ctx = NULL;
   }
   simple_mtx_destroy(&device->volcanic.internal_compute_mtx);
   simple_mtx_destroy(&device->volcanic.usc_prog_cache_mtx);
   simple_mtx_destroy(&device->volcanic.bgnd_load_cache_mtx);
   simple_mtx_destroy(&device->volcanic.bgnd_mrt_cache_mtx);
   simple_mtx_destroy(&device->volcanic.clear_cache_mtx);
   pvr_volcanic_shmem_pool_fini(device);

   const bool unquiesced = device->ws->compute_teardown_unquiesced ||
                           p_atomic_read(&device->volcanic_unquiesced_loss) ||
                           vk_device_is_lost_no_report(&device->vk);
   device->ws->compute_teardown_unquiesced = unquiesced;
   pvr_volcanic_rt_cache_fini(device, unquiesced);
   for (uint32_t i = 0U; i < device->tile_buffer_state.buffer_count; i++) {
      pvr_volcanic_release_bo(device,
                              &device->tile_buffer_state.buffers[i],
                              unquiesced);
   }
   simple_mtx_destroy(&device->volcanic_rt_cache.mtx);
   simple_mtx_destroy(&device->tile_buffer_state.mtx);

   if (unquiesced) {
      pvr_free_list_destroy_unquiesced_host(device->global_free_list);
      pvr_volcanic_shmem_pool_free_unquiesced_host(device);
   } else {
      pvr_free_list_destroy(device->global_free_list);
   }
   list_for_each_entry_safe (struct pvr_volcanic_deferred_rt,
                             deferred_rt,
                             &device->volcanic_deferred_rt_datasets,
                             link) {
      list_del(&deferred_rt->link);
      if (unquiesced) {
         pvr_volcanic_render_target_dataset_destroy_unquiesced_host(
            deferred_rt->rt_dataset);
      } else {
         pvr_volcanic_render_target_dataset_destroy(deferred_rt->rt_dataset);
      }
      vk_free(&device->vk.alloc, deferred_rt);
   }

   pvr_volcanic_finish_gpu_xfer(device, unquiesced);
   pvr_volcanic_fbcdc_table_finish(device, unquiesced);
   pvr_volcanic_border_color_table_finish(device, unquiesced);
   pvr_volcanic_finish_null_pages(device, unquiesced);
   pvr_volcanic_drain_deferred_bos(device, unquiesced);
   pvr_volcanic_finish_suballocators(device, unquiesced);

   pvr_volcanic_draw_attr_destroy(device->volcanic.draw_attr);
   device->volcanic.draw_attr = NULL;

   simple_mtx_destroy(&device->volcanic.gpu_xfer_mtx);
   simple_mtx_destroy(&device->volcanic.cs_sh_load_pds_mtx);

   simple_mtx_destroy(&device->compute_shmem_pool_mtx);
   simple_mtx_destroy(&device->volcanic.shared_scratch_mtx);
   simple_mtx_destroy(&device->rs_mtx);
   pvr_bo_store_destroy(device);
   pvr_winsys_destroy(device->ws);
   p_atomic_dec(&device->instance->active_device_count);

   pvr_volcanic_finish_pipeline_cache(device);
   vk_device_finish(&device->vk);
   vk_free2(&device->instance->vk.alloc, pAllocator, device);
}
