/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "pvr_srv_job_render.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "fw-api/pvr_rogue_fwif.h"
#include "fw-api/pvr_rogue_fwif_rf.h"

#include "pvr_device_info.h"
#include "pvr_macros.h"
#include "pvr_srv.h"
#include "pvr_srv_bo.h"
#include "pvr_srv_bridge.h"
#include "pvr_srv_job_common.h"
#include "pvr_srv_sync.h"
#include "pvr_srv_sync_prim.h"
#include "pvr_types.h"
#include "pvr_winsys.h"
#include "volcanic/pvr_volcanic_csb.h"

#include "util/bitscan.h"
#include "util/compiler.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_log.h"
#include "vk_util.h"

#define PVR_VOLCANIC_PM_PAGE_SIZE 4096U
#define PVR_VOLCANIC_PM_FREELIST_STATE_SIZE 32U

/* DDK 25.3+ pvrsrvkm defaults to a 64 KiB client CCB (log2 = 16), which
 * triggers PVR_SRV_ERROR_RETRY backpressure bursts under rapid unfenced
 * render submissions. Request 256 KiB (log2 = 18) for both GEOM and FRAG
 * client CCBs; max_log2 = 0 uses init_log2 as the fixed ring size.
 */
#define PVR_SRV_RENDER_CONTEXT_INITIAL_CCB_SIZE_LOG2 18U
#define PVR_SRV_RENDER_CONTEXT_MAX_CCB_SIZE_LOG2 0U
#define PVR_VOLCANIC_PM_RENDERSTATE_SIZE 256U
#define PVR_VOLCANIC_PM_RENDERSTATE_ALIGN 128U
#define PVR_VOLCANIC_PM_ADDR_SPACES 3U
#define PVR_VOLCANIC_MLIST_ENTRY_STRIDE 4U
#define PVR_VOLCANIC_MMU_ENTRIES_PT 512U
#define PVR_VOLCANIC_MMU_ENTRIES_PD 512U
#define PVR_VOLCANIC_MMU_ENTRIES_PC 1024U

struct pvr_volcanic_srv_winsys_rt_dataset {
   struct pvr_srv_winsys_rt_dataset base_srv;

   struct pvr_srv_pm_critical_buf pm_states;
   struct pvr_srv_pm_critical_buf pm_mlists;
   struct pvr_volcanic_rt_meta meta;
};

#define to_pvr_volcanic_srv_winsys_rt_dataset(rt_dataset) \
   container_of(to_pvr_srv_winsys_rt_dataset(rt_dataset), \
                struct pvr_volcanic_srv_winsys_rt_dataset, \
                base_srv)

/* Compile-time ABI locks for Volcanic DDK 25.3+ / 26.1 FWIF commands. */
static UNUSED void pvr_volcanic_fwif_abi_checks(void)
{
   STATIC_ASSERT(sizeof(struct pvr_volcanic_geom_cswitch_rt_state) == 0x70U);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_geom_cswitch_data) ==
                 PVR_VOLCANIC_CTX_DATA_GEOM_SIZE);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_data,
                          dce_context_state_base_addr) == 0x08U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_data,
                          ta_context_state_base_addr) == 0x10U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_data,
                          rt_state) == 0x18U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_rt_state,
                          store_task1) == 0x18U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_rt_state,
                          store_stream_out) == 0x30U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_rt_state,
                          resume_task0) == 0x38U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_rt_state,
                          resume_stream_out) == 0x68U);

   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cmd_shared) == 16U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_shared, hwrt_data_fw_addr) == 0x04U);

   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cmd_ta) == 0xb0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, rgn_header_dev_addr) == 0x10U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, dce_resident_desc0) == 0x18U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, dce_resident_desc1) == 0x20U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, vheap_table_dev_addr) == 0x28U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, rtc_dev_addr) == 0x30U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, tpu_border_colour_table) == 0x38U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, tpu_yuv_csc) == 0x40U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, ppp_scissor_base) == 0x48U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, ppp_dbias_base) == 0x50U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, ppp_multisample_ctl) == 0x68U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, dce_ctrl) == 0x70U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, ta_ctrl_flags) == 0x74U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, first_and_last_kick) == 0x78U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, screen_pixel_max) == 0x84U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, te_rgn_tpc_stride) == 0x88U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, te_aa) == 0x8cU);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, flags) == 0x90U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, pr_fence_ufo_fw_addr) == 0xa0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, pr_fence_value) == 0xa4U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_ta, tail_meta) == 0xa8U);

   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cmd_3d_70) == 0x218U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, usc_pixel_output_ctrl) == 0x10U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_bgobjdepth) == 0x34U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_bgobjvals) == 0x38U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_msaa_mode) == 0x3cU);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_xtp_pipe_enable) == 0x40U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_ctl) == 0x44U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, event_pixel_pds_data) == 0x48U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, render_target_index) == 0x4cU);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_zlsctl) == 0x54U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_oclqry_stride) == 0x58U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_screen) == 0x5cU);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_rgn_stride) == 0x60U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_merge_lower_x) == 0x64U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, pm_region_slot_base) == 0x80U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_scissor_base) == 0x88U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_dbias_base) == 0x90U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_oclqry_base) == 0x98U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_zload_base) == 0xa0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_zstore_base) == 0xa8U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_sload_base) == 0xb0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_sstore_base) == 0xb8U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, pbe_word) == 0xe0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, tpu_border_colour_table) == 0x1a0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, tpu_yuv_csc) == 0x1a8U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, pds_bgnd) == 0x1b0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, pds_pr_bgnd) == 0x1c8U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, isp_multisample_ctl) == 0x1e0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, flags) == 0x1f0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, zls_z_stride) == 0x1f4U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, zls_s_stride) == 0x1f8U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, max_deadline_ms) == 0x208U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_70, context_state_3d_aux_addr) == 0x210U);

   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cmd_3d_71) == 0x248U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, usc_pixel_output_ctrl) == 0x10U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_bgobjdepth) == 0x34U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_bgobjvals) == 0x38U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_msaa_mode) == 0x3cU);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_xtp_pipe_enable) == 0x44U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_ctl) == 0x4cU);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, event_pixel_pds_data) == 0x54U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, render_target_index) == 0x58U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_zlsctl) == 0x60U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_oclqry_stride) == 0x64U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_screen) == 0x68U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_rgn_stride) == 0x70U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_merge_lower_x) == 0x74U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, pm_region_slot_base) == 0x90U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_scissor_base) == 0x98U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_dbias_base) == 0xa0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, zls_v2) == 0xb0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, pbe_word) == 0xf8U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, tpu_border_colour_table) == 0x1b8U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, tpu_yuv_csc) == 0x1c0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, pds_bgnd) == 0x1c8U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, pds_pr_bgnd) == 0x1e0U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, isp_multisample_ctl) == 0x210U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, flags) == 0x220U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, zls_z_stride) == 0x224U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, zls_s_stride) == 0x228U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, max_deadline_ms) == 0x238U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_fwif_cmd_3d_71, context_state_3d_aux_addr) == 0x240U);
}

static uint32_t pvr_volcanic_slc_cache_line_bytes(
   const struct pvr_device_info *dev_info)
{
   const uint32_t bits =
      PVR_GET_FEATURE_VALUE(dev_info, slc_cache_line_size_bits, 512U);
   return MAX2(bits / 8U, 64U);
}

static uint32_t pvr_volcanic_round_fl_pages(uint32_t num_pages,
                                            uint64_t host_page_size)
{
   const uint64_t os_page = MAX2(host_page_size, PVR_VOLCANIC_PM_PAGE_SIZE);
   const uint32_t pages_per_os_page =
      (uint32_t)(os_page / PVR_VOLCANIC_PM_PAGE_SIZE);

   if (pages_per_os_page <= 1U || num_pages == 0U)
      return num_pages;

   if (num_pages > UINT32_MAX - (pages_per_os_page - 1U))
      return 0U;

   return ALIGN_POT(num_pages, pages_per_os_page);
}

uint64_t pvr_volcanic_srv_freelist_buf_size(uint32_t max_fl_pages,
                                            uint32_t slc_cache_line_bytes,
                                            uint64_t host_page_size,
                                            uint32_t *aligned_max_pages_out)
{
   const uint32_t cache_line = MAX2(slc_cache_line_bytes, 64U);
   const uint64_t page_size = MAX2(host_page_size, PVR_VOLCANIC_PM_PAGE_SIZE);
   const uint32_t aligned_pages =
      pvr_volcanic_round_fl_pages(max_fl_pages, page_size);
   const uint64_t fl_offset =
      ALIGN_POT((uint64_t)PVR_VOLCANIC_PM_FREELIST_STATE_SIZE, cache_line);

   if (aligned_max_pages_out)
      *aligned_max_pages_out = aligned_pages;

   if (max_fl_pages == 0U || aligned_pages == 0U)
      return 0ULL;

   const uint64_t min_bytes =
      fl_offset + (uint64_t)aligned_pages * sizeof(uint32_t) + cache_line;

   return ALIGN_POT(min_bytes, page_size);
}

uint64_t pvr_volcanic_srv_pmstate_total_size(uint32_t slc_cache_line_bytes,
                                             uint64_t host_page_size)
{
   const uint64_t page_size = MAX2(host_page_size, PVR_VOLCANIC_PM_PAGE_SIZE);
   const uint64_t align =
      MAX2((uint64_t)PVR_VOLCANIC_PM_RENDERSTATE_ALIGN, slc_cache_line_bytes);
   const uint64_t per_rt =
      ALIGN_POT((uint64_t)PVR_VOLCANIC_PM_RENDERSTATE_SIZE, align);

   return ALIGN_POT(per_rt * PVR_VOLCANIC_FWIF_NUM_RTDATAS, page_size);
}

uint64_t pvr_volcanic_srv_mlist_total_size(
   const struct pvr_device_info *dev_info,
   uint32_t local_max_fl_pages,
   uint32_t global_max_fl_pages,
   uint64_t host_page_size)
{
   const uint64_t page_size = MAX2(host_page_size, PVR_VOLCANIC_PM_PAGE_SIZE);
   const uint64_t total_pages =
      (uint64_t)local_max_fl_pages + (uint64_t)global_max_fl_pages;
   const uint64_t pte_pages =
      MAX2(DIV_ROUND_UP(total_pages, PVR_VOLCANIC_MMU_ENTRIES_PT), 1ULL);
   const uint64_t pde_pages =
      MAX2(DIV_ROUND_UP(pte_pages, PVR_VOLCANIC_MMU_ENTRIES_PD), 1ULL);
   const uint64_t pce_pages =
      MAX2(DIV_ROUND_UP(pde_pages, PVR_VOLCANIC_MMU_ENTRIES_PC), 1ULL);
   uint32_t num_pipes =
      PVR_GET_FEATURE_VALUE(dev_info, num_raster_pipes, 1U);

   /* Guarantee >= kernel RGXCalcMListSize across all Volcanic pipe configs. */
   num_pipes = MAX2(num_pipes, 4U);

   const uint64_t per_rt = ALIGN_POT(
      (pce_pages + pde_pages + pte_pages) *
         PVR_VOLCANIC_PM_ADDR_SPACES * num_pipes *
         PVR_VOLCANIC_MLIST_ENTRY_STRIDE,
      PVR_VOLCANIC_PM_PAGE_SIZE);

   return ALIGN_POT(per_rt * PVR_VOLCANIC_FWIF_NUM_RTDATAS, page_size);
}

static uint64_t pvr_volcanic_get_multisample_ctl(uint32_t samples)
{
   static const struct {
      uint8_t x[8];
      uint8_t y[8];
   } sample_positions[4] = {
      { .x = { 8 }, .y = { 8 } },
      { .x = { 12, 4 }, .y = { 12, 4 } },
      { .x = { 6, 14, 2, 10 }, .y = { 2, 6, 10, 14 } },
      { .x = { 9, 7, 13, 5, 3, 1, 11, 15 },
        .y = { 5, 11, 9, 3, 13, 7, 15, 1 } },
   };
   const uint32_t clamped = CLAMP(samples, 1U, 8U);
   const uint32_t idx = MIN2(util_logbase2(clamped), 3U);
   const uint32_t count = 1U << idx;
   uint64_t ctl = 0ULL;

   for (uint32_t i = 0U; i < count; i++) {
      ctl |= ((uint64_t)(sample_positions[idx].x[i] & 0xfU)) << (i * 8U);
      ctl |= ((uint64_t)(sample_positions[idx].y[i] & 0xfU)) << (i * 8U + 4U);
   }

   return ctl;
}

static uint32_t pvr_volcanic_get_te_aa(const struct pvr_device_info *dev_info,
                                       uint32_t samples)
{
   const uint32_t spp =
      PVR_GET_FEATURE_VALUE(dev_info, isp_samples_per_pixel, 4U);
   uint32_t te_aa = 0U;

   /* Volcanic CR_TE_AA bit layout: bit0=x2, bit1=x, bit2=y, bit3=y2. */
   if (spp == 1U) {
      if (samples >= 2U)
         te_aa |= BITFIELD_BIT(2U);
      if (samples >= 4U)
         te_aa |= BITFIELD_BIT(1U);
   } else if (spp == 2U) {
      if (samples >= 2U)
         te_aa |= BITFIELD_BIT(0U);
      if (samples >= 4U)
         te_aa |= BITFIELD_BIT(2U);
      if (samples >= 8U)
         te_aa |= BITFIELD_BIT(1U);
   } else {
      /* On 4-SPP ISP cores, 2x fits within one ISP pixel without TE tile
       * splitting (x2 breaks 2x MSAA), while 4x halves TE tile height (y=1,
       * matching 32x16 TE tile geometry) and 8x halves X (x=1).
       */
      if (samples >= 4U)
         te_aa |= BITFIELD_BIT(2U);
      if (samples >= 8U)
         te_aa |= BITFIELD_BIT(1U);
   }

   return te_aa;
}

void pvr_volcanic_srv_init_rt_meta(
   const struct pvr_winsys_rt_dataset_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_volcanic_rt_meta *meta_out)
{
   memset(meta_out, 0, sizeof(*meta_out));

   meta_out->width = create_info->width;
   meta_out->height = create_info->height;
   meta_out->samples = MAX2(create_info->samples, 1U);
   meta_out->max_rts = MAX2(create_info->layers, (uint16_t)1U);
   meta_out->screen_pixel_max =
      ((create_info->height - 1U) << 16U) | (create_info->width - 1U);
   meta_out->multisample_ctl =
      pvr_volcanic_get_multisample_ctl(meta_out->samples);
   meta_out->te_aa = pvr_volcanic_get_te_aa(dev_info, meta_out->samples);
   meta_out->rgn_header_size = (uint32_t)create_info->rgn_header_size;
   meta_out->tpc_stride = create_info->tpc_stride;
   meta_out->isp_merge_lower_x = create_info->isp_merge_lower_x;
   meta_out->isp_merge_lower_y = create_info->isp_merge_lower_y;
   meta_out->isp_merge_upper_x = create_info->isp_merge_upper_x;
   meta_out->isp_merge_upper_y = create_info->isp_merge_upper_y;
   meta_out->isp_merge_scale_x = create_info->isp_merge_scale_x;
   meta_out->isp_merge_scale_y = create_info->isp_merge_scale_y;
   meta_out->vheap_table_dev_addr = create_info->vheap_table_dev_addr;
   meta_out->rtc_dev_addr = create_info->rtc_dev_addr;
   for (uint32_t i = 0U; i < PVR_VOLCANIC_FWIF_NUM_RTDATAS; i++) {
      meta_out->rgn_header_dev_addrs[i] =
         create_info->rt_datas[i].rgn_header_dev_addr;
   }
}

static VkResult pvr_srv_pm_critical_buf_alloc(
   struct pvr_srv_winsys *srv_ws,
   struct pvr_srv_winsys_heap *heap,
   uint64_t size,
   struct pvr_srv_pm_critical_buf *buf_out)
{
   const uint64_t align = MAX2(srv_ws->base.page_size, PVR_VOLCANIC_PM_PAGE_SIZE);
   const uint64_t pmr_flags =
      PVR_SRV_MEMALLOCFLAG_GPU_READABLE |
      PVR_SRV_MEMALLOCFLAG_GPU_WRITEABLE |
      PVR_SRV_MEMALLOCFLAG_GPU_UNCACHED |
      PVR_SRV_MEMALLOCFLAG_KERNEL_CPU_MAPPABLE |
      PVR_SRV_MEMALLOCFLAG_ZERO_ON_ALLOC |
      PVR_SRV_MEMALLOCFLAG_DEVICE_FLAG(PM_FW_PROTECT) |
      PVR_SRV_MEMALLOCFLAG_OS_LINUX_DENY_MOVE;
   const uint64_t map_flags =
      PVR_SRV_MEMALLOCFLAG_GPU_READABLE |
      PVR_SRV_MEMALLOCFLAG_GPU_WRITEABLE |
      PVR_SRV_MEMALLOCFLAG_GPU_UNCACHED |
      PVR_SRV_MEMALLOCFLAG_DEVICE_FLAG(PM_FW_PROTECT);
   uint64_t aligned_size;
   uint64_t va;
   VkResult result;

   memset(buf_out, 0, sizeof(*buf_out));

   if (size == 0U || size > UINT64_MAX - align)
      return vk_error(NULL, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   aligned_size = ALIGN_POT(size, align);

   pthread_mutex_lock(&heap->base.lock);
   va = util_vma_heap_alloc(&heap->base.vma_heap, aligned_size, align);
   pthread_mutex_unlock(&heap->base.lock);
   if (!va)
      return vk_error(NULL, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   p_atomic_inc(&heap->base.ref_count);

   result = pvr_srv_alloc_pmr(srv_ws->base.render_fd,
                              srv_ws->abi,
                              aligned_size,
                              aligned_size,
                              1U,
                              1U,
                              srv_ws->base.log2_page_size,
                              pmr_flags,
                              getpid(),
                              &buf_out->pmr);
   if (result != VK_SUCCESS)
      goto err_free_va;

   result = pvr_srv_devmem_int_reserve_range_and_map_pmr(
      srv_ws->base.render_fd,
      srv_ws->abi,
      heap->server_heap,
      PVR_DEV_ADDR(va),
      aligned_size,
      buf_out->pmr,
      map_flags,
      &buf_out->reservation);
   if (result != VK_SUCCESS)
      goto err_free_pmr;

   buf_out->heap = heap;
   buf_out->dev_addr = PVR_DEV_ADDR(va);
   buf_out->size = aligned_size;
   return VK_SUCCESS;

err_free_pmr:
   pvr_srv_free_pmr(srv_ws->base.render_fd, srv_ws->abi, buf_out->pmr);
   buf_out->pmr = NULL;

err_free_va:
   pthread_mutex_lock(&heap->base.lock);
   util_vma_heap_free(&heap->base.vma_heap, va, aligned_size);
   pthread_mutex_unlock(&heap->base.lock);
   p_atomic_dec(&heap->base.ref_count);
   return result;
}

static void pvr_srv_pm_critical_buf_free(struct pvr_srv_winsys *srv_ws,
                                         struct pvr_srv_pm_critical_buf *buf,
                                         bool unquiesced)
{
   if (!buf->heap)
      return;

   if (!unquiesced) {
      if (buf->reservation) {
         pvr_srv_int_unmap_pmr(srv_ws->base.render_fd,
                               srv_ws->abi,
                               buf->reservation);
         pvr_srv_devmem_int_unreserve_range(srv_ws->base.render_fd,
                                            srv_ws->abi,
                                            buf->reservation);
      }
      if (buf->pmr)
         pvr_srv_free_pmr(srv_ws->base.render_fd, srv_ws->abi, buf->pmr);

      pthread_mutex_lock(&buf->heap->base.lock);
      util_vma_heap_free(&buf->heap->base.vma_heap,
                         buf->dev_addr.addr,
                         buf->size);
      pthread_mutex_unlock(&buf->heap->base.lock);
   }

   p_atomic_dec(&buf->heap->base.ref_count);

   memset(buf, 0, sizeof(*buf));
}

VkResult pvr_srv_winsys_free_list_create(
   struct pvr_winsys *ws,
   struct pvr_winsys_vma *free_list_vma,
   uint32_t initial_num_pages,
   uint32_t max_num_pages,
   uint32_t grow_num_pages,
   uint32_t grow_threshold,
   struct pvr_winsys_free_list *parent_free_list,
   struct pvr_winsys_free_list **const free_list_out)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ws);
   struct pvr_srv_winsys_free_list *srv_free_list;
   void *parent_handle;
   VkResult result;

   srv_free_list = vk_zalloc(ws->alloc,
                             sizeof(*srv_free_list),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!srv_free_list)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (parent_free_list) {
      srv_free_list->parent = to_pvr_srv_winsys_free_list(parent_free_list);
      parent_handle = srv_free_list->parent->handle;
   } else {
      srv_free_list->parent = NULL;
      parent_handle = NULL;
   }

   if (ws->is_volcanic) {
      struct pvr_srv_winsys_heap *pm_heap = NULL;
      uint32_t aligned_init_pages;
      uint32_t aligned_grow_pages;
      uint32_t aligned_max_pages = 0U;
      uint64_t buf_size;

      if (!srv_ws->abi->is_ddk25_plus) {
         result = vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);
         goto err_vk_free_srv_free_list;
      }

      if (srv_ws->pm_only_heap_present)
         pm_heap = &srv_ws->pm_only_heap;
      else if (srv_ws->pmmeta_protect_heap_present)
         pm_heap = &srv_ws->pmmeta_protect_heap;
      else {
         result = vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
         goto err_vk_free_srv_free_list;
      }

      aligned_init_pages =
         pvr_volcanic_round_fl_pages(initial_num_pages, ws->page_size);
      aligned_grow_pages =
         pvr_volcanic_round_fl_pages(grow_num_pages, ws->page_size);
      buf_size = pvr_volcanic_srv_freelist_buf_size(
         max_num_pages,
         pvr_volcanic_slc_cache_line_bytes(&srv_ws->dev_info),
         ws->page_size,
         &aligned_max_pages);

      if (buf_size == 0ULL || aligned_init_pages == 0U ||
          aligned_max_pages == 0U || aligned_init_pages > aligned_max_pages ||
          (grow_num_pages > 0U && aligned_grow_pages == 0U)) {
         result = vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
         goto err_vk_free_srv_free_list;
      }

      if (aligned_grow_pages > aligned_max_pages - aligned_init_pages)
         aligned_grow_pages = aligned_max_pages - aligned_init_pages;

      result = pvr_srv_pm_critical_buf_alloc(srv_ws,
                                             pm_heap,
                                             buf_size,
                                             &srv_free_list->pm_buf);
      if (result != VK_SUCCESS)
         goto err_vk_free_srv_free_list;

      result = pvr_srv_rgx_create_free_list_ddk25(
         ws->render_fd,
         srv_ws->abi,
         srv_ws->server_memctx_data,
         aligned_max_pages,
         aligned_init_pages,
         aligned_grow_pages,
         grow_threshold,
         parent_handle,
         false,
         srv_free_list->pm_buf.reservation,
         &srv_free_list->handle);
      if (result != VK_SUCCESS) {
         pvr_srv_pm_critical_buf_free(srv_ws, &srv_free_list->pm_buf, false);
         goto err_vk_free_srv_free_list;
      }

      srv_free_list->max_fl_pages = aligned_max_pages;
      srv_free_list->base.ws = ws;
      *free_list_out = &srv_free_list->base;
      return VK_SUCCESS;
   }

   struct pvr_srv_winsys_bo *srv_free_list_bo =
      to_pvr_srv_winsys_bo(free_list_vma->bo);

   result = pvr_srv_rgx_create_free_list(ws->render_fd,
                                         srv_ws->server_memctx_data,
                                         max_num_pages,
                                         initial_num_pages,
                                         grow_num_pages,
                                         grow_threshold,
                                         parent_handle,
#if MESA_DEBUG
                                         PVR_SRV_TRUE /* free_list_check */,
#else
                                         PVR_SRV_FALSE /* free_list_check */,
#endif
                                         free_list_vma->dev_addr,
                                         srv_free_list_bo->pmr,
                                         0 /* pmr_offset */,
                                         &srv_free_list->handle);
   if (result != VK_SUCCESS)
      goto err_vk_free_srv_free_list;

   srv_free_list->base.ws = ws;

   *free_list_out = &srv_free_list->base;

   return VK_SUCCESS;

err_vk_free_srv_free_list:
   vk_free(ws->alloc, srv_free_list);

   return result;
}

void pvr_srv_winsys_free_list_destroy(struct pvr_winsys_free_list *free_list)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(free_list->ws);
   struct pvr_srv_winsys_free_list *srv_free_list =
      to_pvr_srv_winsys_free_list(free_list);

   if (srv_ws->base.is_volcanic) {
      if (!srv_ws->base.compute_teardown_unquiesced && srv_free_list->handle) {
         VkResult destroy_res =
            pvr_srv_rgx_destroy_free_list_abi(srv_ws->base.render_fd,
                                              srv_ws->abi,
                                              srv_free_list->handle);
         if (destroy_res != VK_SUCCESS)
            srv_ws->base.compute_teardown_unquiesced = true;
      }

      pvr_srv_pm_critical_buf_free(srv_ws,
                                   &srv_free_list->pm_buf,
                                   srv_ws->base.compute_teardown_unquiesced);
      vk_free(srv_ws->base.alloc, srv_free_list);
      return;
   }

   if (srv_free_list->handle) {
      pvr_srv_rgx_destroy_free_list(srv_ws->base.render_fd,
                                    srv_free_list->handle);
   }
   vk_free(srv_ws->base.alloc, srv_free_list);
}

void pvr_srv_render_target_dataset_destroy(
   struct pvr_winsys_rt_dataset *rt_dataset)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(rt_dataset->ws);

   if (srv_ws->base.is_volcanic) {
      struct pvr_volcanic_srv_winsys_rt_dataset *volc_rt =
         to_pvr_volcanic_srv_winsys_rt_dataset(rt_dataset);

      for (uint32_t i = 0U; i < ARRAY_SIZE(volc_rt->base_srv.rt_datas); i++) {
         if (!srv_ws->base.compute_teardown_unquiesced &&
             volc_rt->base_srv.rt_datas[i].handle) {
            VkResult destroy_res = pvr_srv_rgx_destroy_hwrt_dataset_abi(
               srv_ws->base.render_fd,
               srv_ws->abi,
               volc_rt->base_srv.rt_datas[i].handle);
            if (destroy_res != VK_SUCCESS)
               srv_ws->base.compute_teardown_unquiesced = true;
         }

         if (volc_rt->base_srv.rt_datas[i].sync_prim) {
            if (srv_ws->base.compute_teardown_unquiesced) {
               vk_free(srv_ws->base.alloc,
                       volc_rt->base_srv.rt_datas[i].sync_prim);
            } else {
               pvr_srv_sync_prim_free(srv_ws,
                                      volc_rt->base_srv.rt_datas[i].sync_prim);
            }
            volc_rt->base_srv.rt_datas[i].sync_prim = NULL;
         }
      }

      pvr_srv_pm_critical_buf_free(srv_ws,
                                   &volc_rt->pm_mlists,
                                   srv_ws->base.compute_teardown_unquiesced);
      pvr_srv_pm_critical_buf_free(srv_ws,
                                   &volc_rt->pm_states,
                                   srv_ws->base.compute_teardown_unquiesced);
      vk_free(srv_ws->base.alloc, volc_rt);
      return;
   }

   struct pvr_srv_winsys_rt_dataset *srv_rt_dataset =
      to_pvr_srv_winsys_rt_dataset(rt_dataset);

   for (uint32_t i = 0; i < ARRAY_SIZE(srv_rt_dataset->rt_datas); i++) {
      pvr_srv_sync_prim_free(srv_ws, srv_rt_dataset->rt_datas[i].sync_prim);

      if (srv_rt_dataset->rt_datas[i].handle) {
         pvr_srv_rgx_destroy_hwrt_dataset(srv_ws->base.render_fd,
                                          srv_rt_dataset->rt_datas[i].handle);
      }
   }

   vk_free(srv_ws->base.alloc, srv_rt_dataset);
}

static void pvr_srv_render_ctx_fw_static_state_init(
   enum pvr_device_arch arch,
   struct pvr_winsys_render_ctx_create_info *create_info,
   struct rogue_fwif_static_rendercontext_state *static_state)
{
   /* TODO: handle non-rogue GPUs */
   assert(arch == PVR_DEVICE_ARCH_ROGUE);
   struct pvr_rogue_winsys_render_ctx_static_state *ws_static_state =
      &create_info->static_state.rogue;

   struct rogue_fwif_ta_regs_cswitch *regs =
      &static_state->ctx_switch_geom_regs[0];

   memset(static_state, 0, sizeof(*static_state));

   regs->vdm_context_state_base_addr = ws_static_state->vdm_ctx_state_base_addr;
   regs->ta_context_state_base_addr = ws_static_state->geom_ctx_state_base_addr;

   STATIC_ASSERT(ARRAY_SIZE(regs->ta_state) ==
                 ARRAY_SIZE(ws_static_state->geom_state));
   for (uint32_t i = 0; i < ARRAY_SIZE(ws_static_state->geom_state); i++) {
      regs->ta_state[i].vdm_context_store_task0 =
         ws_static_state->geom_state[i].vdm_ctx_store_task0;
      regs->ta_state[i].vdm_context_store_task1 =
         ws_static_state->geom_state[i].vdm_ctx_store_task1;
      regs->ta_state[i].vdm_context_store_task2 =
         ws_static_state->geom_state[i].vdm_ctx_store_task2;

      regs->ta_state[i].vdm_context_resume_task0 =
         ws_static_state->geom_state[i].vdm_ctx_resume_task0;
      regs->ta_state[i].vdm_context_resume_task1 =
         ws_static_state->geom_state[i].vdm_ctx_resume_task1;
      regs->ta_state[i].vdm_context_resume_task2 =
         ws_static_state->geom_state[i].vdm_ctx_resume_task2;
   }
}

VkResult pvr_srv_winsys_render_ctx_create(
   struct pvr_winsys *ws,
   struct pvr_winsys_render_ctx_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_render_ctx **const ctx_out)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ws);
   struct rogue_fwif_rf_cmd reset_cmd = { 0 };

   struct rogue_fwif_static_rendercontext_state static_state;
   struct pvr_srv_winsys_render_ctx *srv_ctx;
   const uint32_t call_stack_depth = 1U;
   VkResult result;

   srv_ctx = vk_zalloc(ws->alloc,
                       sizeof(*srv_ctx),
                       8,
                       VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!srv_ctx)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   srv_ctx->timeline_geom = -1;
   srv_ctx->timeline_frag = -1;

   if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      struct pvr_volcanic_geom_cswitch_data geom_ctx_data = { 0 };
      uint8_t frag_ctx_data[PVR_VOLCANIC_CTX_DATA_FRAG_SIZE] = { 0 };
      uint64_t dce_state_va =
         create_info->static_state.volcanic.vdm_ctx_state_base_addr;
      uint64_t ta_state_va =
         create_info->static_state.volcanic.geom_ctx_state_base_addr;
      uint64_t ipp_state_va =
         create_info->static_state.volcanic.vdm_ctx_state_resume_addr;

      if (!srv_ws->abi->is_ddk25_plus) {
         result = vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);
         goto err_free_srv_ctx;
      }

      result = pvr_srv_create_timeline(ws->render_fd, &srv_ctx->timeline_geom);
      if (result != VK_SUCCESS)
         goto err_free_srv_ctx;

      result = pvr_srv_create_timeline(ws->render_fd, &srv_ctx->timeline_frag);
      if (result != VK_SUCCESS)
         goto err_close_timeline_geom;

      pvr_srv_set_timeline_name(srv_ws, srv_ctx->timeline_geom, "freepvr-geom");
      pvr_srv_set_timeline_name(srv_ws, srv_ctx->timeline_frag, "freepvr-frag");

      /* Allocate DCE geometry context state on Component Control when present
       * so VDM/DCE context-switch base matches the Volcanic heap layout.
       */
      if (srv_ws->vdm_dce_heap_present) {
         const uint64_t state_size =
            MAX2(ws->page_size, 65536ULL);
         pvr_dev_addr_t dce_addr = PVR_DEV_ADDR_INVALID;

         result = pvr_srv_winsys_buffer_create(
            ws,
            state_size,
            state_size,
            PVR_WINSYS_BO_TYPE_GPU,
            PVR_WINSYS_BO_FLAG_GPU_UNCACHED,
            &srv_ctx->dce_state_bo);
         if (result != VK_SUCCESS)
            goto err_close_timeline_frag;

         result = pvr_srv_winsys_heap_alloc(&srv_ws->vdm_dce_heap.base,
                                            state_size,
                                            state_size,
                                            &srv_ctx->dce_state_vma);
         if (result != VK_SUCCESS)
            goto err_destroy_dce_bo;

         result = pvr_srv_winsys_vma_map(srv_ctx->dce_state_vma,
                                         srv_ctx->dce_state_bo,
                                         0U,
                                         state_size,
                                         &dce_addr);
         if (result != VK_SUCCESS)
            goto err_free_dce_vma;

         dce_state_va = dce_addr.addr;
      }

      dce_state_va &= ~UINT64_C(0x1f);
      ta_state_va &= ~UINT64_C(0xf);
      geom_ctx_data.dce_context_state_base_addr = dce_state_va;
      geom_ctx_data.ta_context_state_base_addr = ta_state_va;
      STATIC_ASSERT(ARRAY_SIZE(geom_ctx_data.rt_state) ==
                    ARRAY_SIZE(create_info->static_state.volcanic.dce_cswitch));
      for (uint32_t i = 0U; i < ARRAY_SIZE(geom_ctx_data.rt_state); i++) {
         const struct pvr_volcanic_winsys_dce_cswitch_state *src =
            &create_info->static_state.volcanic.dce_cswitch[i];
         struct pvr_volcanic_geom_cswitch_rt_state *dst =
            &geom_ctx_data.rt_state[i];
         memcpy(dst->store_task0, src->store_task0, sizeof(dst->store_task0));
         memcpy(dst->store_task1, src->store_task1, sizeof(dst->store_task1));
         dst->store_stream_out = src->store_stream_out;
         memcpy(dst->resume_task0, src->resume_task0, sizeof(dst->resume_task0));
         memcpy(dst->resume_task1, src->resume_task1, sizeof(dst->resume_task1));
         dst->resume_stream_out = src->resume_stream_out;
      }
      memcpy(frag_ctx_data + 0x08, &ipp_state_va, sizeof(ipp_state_va));

      const uint32_t packed_ccb_size =
         PVR_U8888_TO_U32(PVR_SRV_RENDER_CONTEXT_INITIAL_CCB_SIZE_LOG2,
                          PVR_SRV_RENDER_CONTEXT_MAX_CCB_SIZE_LOG2,
                          PVR_SRV_RENDER_CONTEXT_INITIAL_CCB_SIZE_LOG2,
                          PVR_SRV_RENDER_CONTEXT_MAX_CCB_SIZE_LOG2);
      result = pvr_srv_rgx_create_render_context_ddk25(
         ws->render_fd,
         srv_ws->abi,
         pvr_srv_from_winsys_priority(create_info->priority),
         0U,
         NULL,
         srv_ws->server_memctx_data,
         sizeof(geom_ctx_data),
         (const uint8_t *)&geom_ctx_data,
         sizeof(frag_ctx_data),
         frag_ctx_data,
         packed_ccb_size,
         RGX_CONTEXT_FLAG_DISABLESLR,
         create_info->reset_status_addr,
         UINT_MAX,
         UINT_MAX,
         &srv_ctx->handle);
      if (result != VK_SUCCESS) {
         /* Fall back to kernel-default CCB sizing on older/stricter kernels. */
         result = pvr_srv_rgx_create_render_context_ddk25(
            ws->render_fd,
            srv_ws->abi,
            pvr_srv_from_winsys_priority(create_info->priority),
            0U,
            NULL,
            srv_ws->server_memctx_data,
            sizeof(geom_ctx_data),
            (const uint8_t *)&geom_ctx_data,
            sizeof(frag_ctx_data),
            frag_ctx_data,
            0U,
            RGX_CONTEXT_FLAG_DISABLESLR,
            create_info->reset_status_addr,
            UINT_MAX,
            UINT_MAX,
            &srv_ctx->handle);
      }
      if (result != VK_SUCCESS)
         goto err_unmap_dce_vma;

      srv_ctx->base.ws = ws;
      /* On pvrsrvkm DDK 25.3+, RGXKICKTA3D2 rejects zero-kick and NULL-command
       * sync-only calls with PVR_SRV_ERROR 203. Leave export_timeline_frag
       * NULL so the Volcanic queue signals signal_sync_frag inline instead of
       * eliding it and falling back to a dummy 16x16 zero-write render flush
       * barrier kick.
       */
      srv_ctx->base.export_timeline_frag = NULL;
      *ctx_out = &srv_ctx->base;
      return VK_SUCCESS;
   }

   result = pvr_srv_create_timeline(ws->render_fd, &srv_ctx->timeline_geom);
   if (result != VK_SUCCESS)
      goto err_free_srv_ctx;

   result = pvr_srv_create_timeline(ws->render_fd, &srv_ctx->timeline_frag);
   if (result != VK_SUCCESS)
      goto err_close_timeline_geom;

   pvr_srv_render_ctx_fw_static_state_init(dev_info->ident.arch,
                                           create_info,
                                           &static_state);

   /* TODO: Add support for reset framework. Currently we subtract
    * reset_cmd.regs size from reset_cmd size to only pass empty flags field.
    */
   result = pvr_srv_rgx_create_render_context(
      ws->render_fd,
      pvr_srv_from_winsys_priority(create_info->priority),
      create_info->vdm_callstack_addr,
      call_stack_depth,
      sizeof(reset_cmd) - sizeof(reset_cmd.regs),
      (uint8_t *)&reset_cmd,
      srv_ws->server_memctx_data,
      sizeof(static_state),
      (uint8_t *)&static_state,
      0,
      RGX_CONTEXT_FLAG_DISABLESLR,
      0,
      UINT_MAX,
      UINT_MAX,
      &srv_ctx->handle);
   if (result != VK_SUCCESS)
      goto err_close_timeline_frag;

   srv_ctx->base.ws = ws;

   *ctx_out = &srv_ctx->base;

   return VK_SUCCESS;

err_unmap_dce_vma:
   if (srv_ctx->dce_state_vma && srv_ctx->dce_state_vma->bo)
      pvr_srv_winsys_vma_unmap(srv_ctx->dce_state_vma);
err_free_dce_vma:
   if (srv_ctx->dce_state_vma)
      pvr_srv_winsys_heap_free(srv_ctx->dce_state_vma);
err_destroy_dce_bo:
   if (srv_ctx->dce_state_bo)
      pvr_srv_winsys_buffer_destroy(srv_ctx->dce_state_bo);
err_close_timeline_frag:
   if (srv_ctx->timeline_frag >= 0)
      close(srv_ctx->timeline_frag);

err_close_timeline_geom:
   if (srv_ctx->timeline_geom >= 0)
      close(srv_ctx->timeline_geom);

err_free_srv_ctx:
   vk_free(ws->alloc, srv_ctx);

   return result != VK_SUCCESS ? result : vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
}

void pvr_srv_winsys_render_ctx_destroy(struct pvr_winsys_render_ctx *ctx)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ctx->ws);
   struct pvr_srv_winsys_render_ctx *srv_ctx =
      to_pvr_srv_winsys_render_ctx(ctx);

   if (srv_ctx->handle) {
      VkResult destroy_res;
      if (srv_ws->base.is_volcanic) {
         destroy_res =
            pvr_srv_rgx_destroy_render_context_abi(srv_ws->base.render_fd,
                                                   srv_ws->abi,
                                                   srv_ctx->handle);
      } else {
         destroy_res =
            pvr_srv_rgx_destroy_render_context(srv_ws->base.render_fd,
                                               srv_ctx->handle);
      }
      if (destroy_res != VK_SUCCESS)
         srv_ws->base.compute_teardown_unquiesced = true;
   }

   if (srv_ctx->dce_state_bo || srv_ctx->dce_state_vma) {
      if (srv_ws->base.compute_teardown_unquiesced) {
         pvr_srv_winsys_bo_free_unquiesced_host(&srv_ws->base,
                                                srv_ctx->dce_state_bo,
                                                srv_ctx->dce_state_vma,
                                                false);
      } else {
         if (srv_ctx->dce_state_vma && srv_ctx->dce_state_vma->bo)
            pvr_srv_winsys_vma_unmap(srv_ctx->dce_state_vma);
         if (srv_ctx->dce_state_vma)
            pvr_srv_winsys_heap_free(srv_ctx->dce_state_vma);
         if (srv_ctx->dce_state_bo)
            pvr_srv_winsys_buffer_destroy(srv_ctx->dce_state_bo);
      }
   }

   if (srv_ctx->timeline_frag >= 0)
      close(srv_ctx->timeline_frag);
   if (srv_ctx->timeline_geom >= 0)
      close(srv_ctx->timeline_geom);
   vk_free(srv_ws->base.alloc, srv_ctx);
}

VkResult pvr_volcanic_srv_render_target_dataset_create(
   struct pvr_winsys *ws,
   const struct pvr_winsys_rt_dataset_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_rt_dataset **const rt_dataset_out)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ws);
   struct pvr_volcanic_srv_winsys_rt_dataset *volc_rt;
   struct pvr_srv_winsys_free_list *local_fl;
   void *free_lists[2] = { NULL, NULL };
   void *handles[PVR_VOLCANIC_FWIF_NUM_RTDATAS] = { NULL, NULL };
   pvr_dev_addr_t tail_ptrs[1];
   uint64_t pmstate_size;
   uint64_t mlist_size;
   bool unquiesced = false;
   VkResult result;

   STATIC_ASSERT(ROGUE_FWIF_NUM_RTDATAS == PVR_VOLCANIC_FWIF_NUM_RTDATAS);

   if (!srv_ws->abi->is_ddk25_plus || !srv_ws->abi->has_sync_prim_bridge ||
       !srv_ws->sync_prim_ctx.block_handle ||
       !srv_ws->pmmeta_protect_heap_present) {
      return vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);
   }

   if (!create_info || !create_info->local_free_list ||
       create_info->width == 0U || create_info->width > 65536U ||
       create_info->height == 0U || create_info->height > 65536U ||
       create_info->layers == 0U ||
       create_info->rgn_header_size >
          (UINT32_MAX - PVR_VOLCANIC_PM_PAGE_SIZE) / 64U) {
      return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
   }

   local_fl = to_pvr_srv_winsys_free_list(create_info->local_free_list);
   if (!local_fl->handle || !local_fl->parent || !local_fl->parent->handle)
      return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);

   free_lists[0] = local_fl->handle;
   free_lists[1] = local_fl->parent->handle;

   volc_rt = vk_zalloc(ws->alloc,
                       sizeof(*volc_rt),
                       8,
                       VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!volc_rt)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   pmstate_size = pvr_volcanic_srv_pmstate_total_size(
      pvr_volcanic_slc_cache_line_bytes(dev_info),
      ws->page_size);
   mlist_size = pvr_volcanic_srv_mlist_total_size(dev_info,
                                                  local_fl->max_fl_pages,
                                                  local_fl->parent->max_fl_pages,
                                                  ws->page_size);

   result = pvr_srv_pm_critical_buf_alloc(srv_ws,
                                          &srv_ws->pmmeta_protect_heap,
                                          pmstate_size,
                                          &volc_rt->pm_states);
   if (result != VK_SUCCESS)
      goto err_free_rt;

   result = pvr_srv_pm_critical_buf_alloc(srv_ws,
                                          &srv_ws->pmmeta_protect_heap,
                                          mlist_size,
                                          &volc_rt->pm_mlists);
   if (result != VK_SUCCESS)
      goto err_free_pm_states;

   tail_ptrs[0] = create_info->tpc_dev_addr;
   result = pvr_srv_rgx_create_hwrt_dataset_ddk25(
      ws->render_fd,
      srv_ws->abi,
      create_info->vheap_table_dev_addr,
      volc_rt->pm_mlists.reservation,
      volc_rt->pm_states.reservation,
      tail_ptrs,
      free_lists,
      create_info->layers,
      handles);
   if (result != VK_SUCCESS)
      goto err_free_pm_mlists;

   for (uint32_t i = 0U; i < PVR_VOLCANIC_FWIF_NUM_RTDATAS; i++)
      volc_rt->base_srv.rt_datas[i].handle = handles[i];

   for (uint32_t i = 0U; i < PVR_VOLCANIC_FWIF_NUM_RTDATAS; i++) {
      volc_rt->base_srv.rt_datas[i].sync_prim =
         pvr_srv_sync_prim_alloc(srv_ws);
      if (!volc_rt->base_srv.rt_datas[i].sync_prim) {
         result = vk_error(NULL, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto err_destroy_hwrt;
      }
   }

   pvr_volcanic_srv_init_rt_meta(create_info, dev_info, &volc_rt->meta);
   volc_rt->base_srv.base.ws = ws;

   *rt_dataset_out = &volc_rt->base_srv.base;
   return VK_SUCCESS;

err_destroy_hwrt:
   for (uint32_t i = 0U; i < PVR_VOLCANIC_FWIF_NUM_RTDATAS; i++) {
      if (!unquiesced && volc_rt->base_srv.rt_datas[i].handle) {
         if (pvr_srv_rgx_destroy_hwrt_dataset_abi(
                ws->render_fd,
                srv_ws->abi,
                volc_rt->base_srv.rt_datas[i].handle) != VK_SUCCESS) {
            unquiesced = true;
            srv_ws->base.compute_teardown_unquiesced = true;
         }
      }
      if (volc_rt->base_srv.rt_datas[i].sync_prim) {
         if (unquiesced) {
            vk_free(ws->alloc, volc_rt->base_srv.rt_datas[i].sync_prim);
         } else {
            pvr_srv_sync_prim_free(srv_ws,
                                   volc_rt->base_srv.rt_datas[i].sync_prim);
         }
         volc_rt->base_srv.rt_datas[i].sync_prim = NULL;
      }
   }

err_free_pm_mlists:
   pvr_srv_pm_critical_buf_free(srv_ws, &volc_rt->pm_mlists, unquiesced);

err_free_pm_states:
   pvr_srv_pm_critical_buf_free(srv_ws, &volc_rt->pm_states, unquiesced);

err_free_rt:
   vk_free(ws->alloc, volc_rt);
   return result;
}

struct pvr_volcanic_parsed_geom {
   uint64_t vdm_ctrl_stream_base;
   uint64_t tpu_border_colour_table;
   uint32_t ppp_ctrl;
   uint32_t te_psg;
   uint32_t vdm_context_resume_task0_size;
   uint32_t vdm_context_resume_task3_size;
   uint32_t view_idx;
};

struct pvr_volcanic_parsed_frag {
   uint64_t isp_scissor_base;
   uint64_t isp_dbias_base;
   uint64_t isp_oclqry_base;
   uint64_t isp_zlsctl;
   uint64_t zls_words[3];
   uint64_t isp_zload_store_base;
   uint64_t isp_stencil_load_store_base;
   uint64_t fb_cdc_zls;
   uint64_t pbe_word[8][3];
   uint64_t tpu_border_colour_table;
   uint64_t pds_bgnd[3];
   uint64_t pds_pr_bgnd[3];
   uint32_t usc_clear_register[8];
   uint32_t usc_pixel_output_ctrl;
   uint32_t isp_bgobjdepth;
   uint32_t isp_bgobjvals;
   uint32_t isp_aa;
   uint32_t isp_xtp_pipe_enable;
   uint32_t isp_ctl;
   uint32_t event_pixel_pds_info;
   uint32_t pixel_phantom;
   uint32_t view_idx;
   uint32_t event_pixel_pds_data;
   uint32_t isp_oclqry_stride;
   uint32_t isp_zls_pixels;
   uint32_t zls_stride;
   uint32_t sls_stride;
   uint32_t execute_count;
};

static bool pvr_stream_read(const uint8_t *stream,
                            uint32_t limit,
                            uint32_t *off_io,
                            void *dst,
                            uint32_t len)
{
   if (*off_io > limit || len > limit - *off_io)
      return false;

   memcpy(dst, stream + *off_io, len);
   *off_io += len;
   return true;
}

static bool pvr_volcanic_parse_kmd_geom_stream(
   const struct pvr_device_info *dev_info,
   const uint8_t *stream,
   uint32_t stream_len,
   struct pvr_volcanic_parsed_geom *out)
{
   uint64_t hdr = 0ULL;
   uint32_t off = 0U;
   uint32_t main_len;

   memset(out, 0, sizeof(*out));

   if (!pvr_stream_read(stream, stream_len, &off, &hdr, sizeof(hdr)))
      return false;

   main_len = (uint32_t)(hdr & 0xffffffffULL);
   if (main_len < off || main_len > stream_len)
      return false;

   if (!pvr_stream_read(stream, main_len, &off, &out->vdm_ctrl_stream_base, 8U) ||
       !pvr_stream_read(stream, main_len, &off, &out->tpu_border_colour_table, 8U) ||
       !pvr_stream_read(stream, main_len, &off, &out->ppp_ctrl, 4U) ||
       !pvr_stream_read(stream, main_len, &off, &out->te_psg, 4U) ||
       !pvr_stream_read(stream, main_len, &off, &out->vdm_context_resume_task0_size, 4U)) {
      return false;
   }

   if (PVR_HAS_FEATURE(dev_info, vdm_object_level_lls)) {
      if (!pvr_stream_read(stream, main_len, &off,
                           &out->vdm_context_resume_task3_size, 4U)) {
         return false;
      }
   }

   if (!pvr_stream_read(stream, main_len, &off, &out->view_idx, 4U))
      return false;

   return off == main_len;
}

static bool pvr_volcanic_parse_kmd_frag_stream(
   const struct pvr_device_info *dev_info,
   const uint8_t *stream,
   uint32_t stream_len,
   struct pvr_volcanic_parsed_frag *out)
{
   uint64_t hdr = 0ULL;
   uint32_t off = 0U;
   uint32_t main_len;

   memset(out, 0, sizeof(*out));

   if (!pvr_stream_read(stream, stream_len, &off, &hdr, sizeof(hdr)))
      return false;

   main_len = (uint32_t)(hdr & 0xffffffffULL);
   if (main_len < off || main_len > stream_len)
      return false;

   if (!pvr_stream_read(stream, main_len, &off, &out->isp_scissor_base, 8U) ||
       !pvr_stream_read(stream, main_len, &off, &out->isp_dbias_base, 8U) ||
       !pvr_stream_read(stream, main_len, &off, &out->isp_oclqry_base, 8U) ||
       !pvr_stream_read(stream, main_len, &off, &out->isp_zlsctl, 8U) ||
       !pvr_stream_read(stream, main_len, &off, &out->isp_zload_store_base, 8U) ||
       !pvr_stream_read(stream, main_len, &off, &out->isp_stencil_load_store_base, 8U)) {
      return false;
   }

   if (PVR_HAS_FEATURE(dev_info, requires_fb_cdc_zls_setup)) {
      if (!pvr_stream_read(stream, main_len, &off, &out->fb_cdc_zls, 8U))
         return false;
   }

   if (!pvr_stream_read(stream, main_len, &off, out->pbe_word, sizeof(out->pbe_word)) ||
       !pvr_stream_read(stream, main_len, &off, &out->tpu_border_colour_table, 8U) ||
       !pvr_stream_read(stream, main_len, &off, out->pds_bgnd, sizeof(out->pds_bgnd)) ||
       !pvr_stream_read(stream, main_len, &off, out->pds_pr_bgnd, sizeof(out->pds_pr_bgnd)) ||
       !pvr_stream_read(stream, main_len, &off, out->usc_clear_register, sizeof(out->usc_clear_register)) ||
       !pvr_stream_read(stream, main_len, &off, &out->usc_pixel_output_ctrl, 4U) ||
       !pvr_stream_read(stream, main_len, &off, &out->isp_bgobjdepth, 4U) ||
       !pvr_stream_read(stream, main_len, &off, &out->isp_bgobjvals, 4U) ||
       !pvr_stream_read(stream, main_len, &off, &out->isp_aa, 4U)) {
      return false;
   }

   if (PVR_HAS_FEATURE(dev_info, s7_top_infrastructure)) {
      if (!pvr_stream_read(stream, main_len, &off, &out->isp_xtp_pipe_enable, 4U))
         return false;
   }

   if (!pvr_stream_read(stream, main_len, &off, &out->isp_ctl, 4U) ||
       !pvr_stream_read(stream, main_len, &off, &out->event_pixel_pds_info, 4U)) {
      return false;
   }

   if (PVR_HAS_FEATURE(dev_info, cluster_grouping)) {
      if (!pvr_stream_read(stream, main_len, &off, &out->pixel_phantom, 4U))
         return false;
   }

   if (!pvr_stream_read(stream, main_len, &off, &out->view_idx, 4U) ||
       !pvr_stream_read(stream, main_len, &off, &out->event_pixel_pds_data, 4U)) {
      return false;
   }

   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      if (!pvr_stream_read(stream, main_len, &off, &out->isp_oclqry_stride, 4U))
         return false;
   }

   if (PVR_HAS_FEATURE(dev_info, zls_subtile)) {
      if (!pvr_stream_read(stream, main_len, &off, &out->isp_zls_pixels, 4U))
         return false;
   }

   if (!pvr_stream_read(stream, main_len, &off, &out->zls_stride, 4U) ||
       !pvr_stream_read(stream, main_len, &off, &out->sls_stride, 4U)) {
      return false;
   }

   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      if (!pvr_stream_read(stream, main_len, &off, &out->execute_count, 4U))
         return false;
   }

   if (off != main_len)
      return false;

   if (stream_len > main_len) {
      if (stream_len - main_len != sizeof(out->zls_words))
         return false;
      memcpy(out->zls_words, stream + main_len, sizeof(out->zls_words));
   }

   return true;
}

static uint32_t pvr_volcanic_frag_flags(
   const struct pvr_winsys_fragment_state *state)
{
   uint32_t flags = 0U;

   if (state->flags.get_vis_results)
      flags |= PVR_VOLCANIC_3DFLAG_GETVISRESULTS;
   if (state->flags.has_depth_buffer)
      flags |= PVR_VOLCANIC_3DFLAG_DEPTHBUFFER;
   if (state->flags.has_stencil_buffer)
      flags |= PVR_VOLCANIC_3DFLAG_STENCILBUFFER;
   if (state->flags.disable_pixel_merging)
      flags |= PVR_VOLCANIC_3DFLAG_DISABLE_PIXELMERGE;
   if (state->flags.has_spm_scratch_buffer)
      flags |= PVR_VOLCANIC_3DFLAG_SCRATCHBUFFER;
   if (state->flags.prevent_cdm_overlap)
      flags |= PVR_VOLCANIC_3DFLAG_PREVENT_CDM_OVERLAP;

   return flags;
}

struct pvr_volcanic_cmd_3d_common {
   uint64_t multisample_ctl;
   uint32_t isp_xtp_pipe_enable;
   uint32_t msaa_mode;
   uint32_t isp_ctl;
   uint32_t isp_rgn_stride;
   uint64_t tpu_yuv_csc;
   uint32_t flags;
};

struct pvr_volcanic_frag_view {
   uint64_t isp_scissor_base;
   uint64_t isp_dbias_base;
   uint64_t isp_oclqry_base;
   uint64_t isp_zlsctl;
   const uint64_t *zls_words;
   uint64_t isp_zload_store_base;
   uint64_t isp_stencil_load_store_base;
   const uint64_t (*pbe_word)[3];
   uint64_t tpu_border_colour_table;
   const uint64_t *pds_bgnd;
   const uint64_t *pds_pr_bgnd;
   const uint32_t *usc_clear_register;
   uint32_t usc_pixel_output_ctrl;
   uint32_t isp_bgobjdepth;
   uint32_t isp_bgobjvals;
   uint32_t isp_aa;
   uint32_t isp_xtp_pipe_enable;
   uint32_t isp_ctl;
   uint32_t view_idx;
   uint32_t event_pixel_pds_data;
   uint32_t isp_oclqry_stride;
   uint32_t zls_stride;
   uint32_t sls_stride;
};

static struct pvr_volcanic_frag_view pvr_volcanic_frag_view_from_parsed(
   const struct pvr_volcanic_parsed_frag *parsed)
{
   return (struct pvr_volcanic_frag_view){
      .isp_scissor_base = parsed->isp_scissor_base,
      .isp_dbias_base = parsed->isp_dbias_base,
      .isp_oclqry_base = parsed->isp_oclqry_base,
      .isp_zlsctl = parsed->isp_zlsctl,
      .zls_words = parsed->zls_words,
      .isp_zload_store_base = parsed->isp_zload_store_base,
      .isp_stencil_load_store_base = parsed->isp_stencil_load_store_base,
      .pbe_word = parsed->pbe_word,
      .tpu_border_colour_table = parsed->tpu_border_colour_table,
      .pds_bgnd = parsed->pds_bgnd,
      .pds_pr_bgnd = parsed->pds_pr_bgnd,
      .usc_clear_register = parsed->usc_clear_register,
      .usc_pixel_output_ctrl = parsed->usc_pixel_output_ctrl,
      .isp_bgobjdepth = parsed->isp_bgobjdepth,
      .isp_bgobjvals = parsed->isp_bgobjvals,
      .isp_aa = parsed->isp_aa,
      .isp_xtp_pipe_enable = parsed->isp_xtp_pipe_enable,
      .isp_ctl = parsed->isp_ctl,
      .view_idx = parsed->view_idx,
      .event_pixel_pds_data = parsed->event_pixel_pds_data,
      .isp_oclqry_stride = parsed->isp_oclqry_stride,
      .zls_stride = parsed->zls_stride,
      .sls_stride = parsed->sls_stride,
   };
}

static struct pvr_volcanic_frag_view pvr_volcanic_frag_view_from_info(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_kmd_frag_stream_info *info)
{
   /* Match volcanic csbgen KMD stream packing field widths and shifts. */
   assert(info->view_idx <= 0xffU);
   return (struct pvr_volcanic_frag_view){
      .isp_scissor_base = info->isp_scissor_base.addr & UINT64_C(0xfffffffffc),
      .isp_dbias_base = info->isp_dbias_base.addr & UINT64_C(0xfffffffffc),
      .isp_oclqry_base = info->isp_oclqry_base.addr & UINT64_C(0xfffffffff0),
      .isp_zlsctl = info->isp_zlsctl,
      .zls_words = info->zls_words,
      .isp_zload_store_base =
         info->isp_zload_store_base.addr & UINT64_C(0xfffffffffff0),
      .isp_stencil_load_store_base =
         info->isp_stencil_load_store_base.addr & UINT64_C(0xfffffffffff0),
      .pbe_word = info->pbe_word,
      .tpu_border_colour_table =
         (info->border_color_table_addr.addr >> 2U) & UINT64_C(0x3fffffffff),
      .pds_bgnd = info->pds_bgnd,
      .pds_pr_bgnd = info->pds_pr_bgnd,
      .usc_clear_register = info->usc_clear_register,
      .usc_pixel_output_ctrl = info->usc_pixel_output_ctrl,
      .isp_bgobjdepth = info->isp_bgobjdepth,
      .isp_bgobjvals = info->isp_bgobjvals,
      .isp_aa = info->isp_aa,
      .isp_xtp_pipe_enable = PVR_HAS_FEATURE(dev_info, s7_top_infrastructure)
                                ? info->isp_xtp_pipe_enable
                                : 0U,
      .isp_ctl = info->isp_ctl,
      .view_idx = info->view_idx,
      .event_pixel_pds_data = info->event_pixel_pds_data,
      .isp_oclqry_stride = 0U,
      .zls_stride = info->zls_stride,
      .sls_stride = info->sls_stride,
   };
}

static struct pvr_volcanic_cmd_3d_common pvr_volcanic_compute_cmd_3d_common(
   const struct pvr_volcanic_rt_meta *meta,
   const struct pvr_volcanic_frag_view *parsed,
   const struct pvr_winsys_fragment_state *state,
   uint64_t yuv_csc_va)
{
   struct pvr_volcanic_cmd_3d_common c = {
      .multisample_ctl = meta->multisample_ctl ? meta->multisample_ctl : 0x88ULL,
      .msaa_mode = parsed->isp_aa
                      ? (parsed->isp_aa & 0x3U)
                      : MIN2(util_logbase2(MAX2(meta->samples, 1U)), 3U),
      /* Keep bit 0 clear. Only 8DW width and integer bias vary. */
      .isp_xtp_pipe_enable = PVR_VOLCANIC_3D_ISP_CTL_BASE_MASK |
         (parsed->isp_xtp_pipe_enable & (BITFIELD_BIT(1) | BITFIELD_BIT(11))),
      .isp_ctl = parsed->isp_ctl,
      .flags = pvr_volcanic_frag_flags(state),
   };

   if (meta->max_rts > 1U) {
      c.isp_rgn_stride = (uint32_t)ALIGN_POT(
         (uint64_t)meta->rgn_header_size * 64ULL,
         PVR_VOLCANIC_PM_PAGE_SIZE);
   }

   if (yuv_csc_va)
      c.tpu_yuv_csc = yuv_csc_va >> 2;
   else if (parsed->tpu_border_colour_table)
      c.tpu_yuv_csc = parsed->tpu_border_colour_table + (0x80ULL >> 2);

   return c;
}

static void pvr_volcanic_fill_cmd_3d_70(
   const struct pvr_volcanic_rt_meta *meta,
   const struct pvr_volcanic_frag_view *parsed,
   const struct pvr_winsys_fragment_state *state,
   uint32_t rt_data_idx,
   uint32_t frame_num,
   uint64_t yuv_csc_va,
   struct pvr_volcanic_fwif_cmd_3d_70 *dst)
{
   const struct pvr_volcanic_cmd_3d_common c =
      pvr_volcanic_compute_cmd_3d_common(meta, parsed, state, yuv_csc_va);

   memset(dst, 0, sizeof(*dst));

   dst->cmd_shared.frame_num = frame_num;
   dst->usc_pixel_output_ctrl = parsed->usc_pixel_output_ctrl;
   memcpy(dst->usc_clear_register,
          parsed->usc_clear_register,
          sizeof(dst->usc_clear_register));
   dst->isp_bgobjdepth = parsed->isp_bgobjdepth;
   dst->isp_bgobjvals = parsed->isp_bgobjvals;
   dst->isp_msaa_mode = c.msaa_mode;
   dst->isp_xtp_pipe_enable = c.isp_xtp_pipe_enable;
   dst->isp_ctl = c.isp_ctl;
   dst->event_pixel_pds_data = parsed->event_pixel_pds_data;
   dst->render_target_index = parsed->view_idx;
   dst->isp_zlsctl = (uint32_t)parsed->isp_zlsctl;
   dst->isp_oclqry_stride = parsed->isp_oclqry_stride;
   dst->isp_screen = meta->screen_pixel_max;
   dst->isp_rgn_stride = c.isp_rgn_stride;
   dst->isp_merge_lower_x = meta->isp_merge_lower_x;
   dst->isp_merge_lower_y = meta->isp_merge_lower_y;
   dst->isp_merge_upper_x = meta->isp_merge_upper_x;
   dst->isp_merge_upper_y = meta->isp_merge_upper_y;
   dst->isp_merge_scale_x = meta->isp_merge_scale_x;
   dst->isp_merge_scale_y = meta->isp_merge_scale_y;
   dst->pm_region_slot_base = meta->rgn_header_dev_addrs[rt_data_idx].addr;
   dst->isp_scissor_base = parsed->isp_scissor_base;
   dst->isp_dbias_base = parsed->isp_dbias_base;
   dst->isp_oclqry_base = parsed->isp_oclqry_base;
   dst->isp_zload_base = parsed->isp_zload_store_base;
   dst->isp_zstore_base = parsed->isp_zload_store_base;
   dst->isp_sload_base = parsed->isp_stencil_load_store_base;
   dst->isp_sstore_base = parsed->isp_stencil_load_store_base;
   dst->zls_ext[0] = 0ULL;
   memcpy(&dst->zls_ext[1], parsed->zls_words, sizeof(uint64_t) * 3U);
   memcpy(dst->pbe_word, parsed->pbe_word, sizeof(dst->pbe_word));
   dst->tpu_border_colour_table = parsed->tpu_border_colour_table;
   dst->tpu_yuv_csc = c.tpu_yuv_csc;
   memcpy(dst->pds_bgnd, parsed->pds_bgnd, sizeof(dst->pds_bgnd));
   memcpy(dst->pds_pr_bgnd, parsed->pds_pr_bgnd, sizeof(dst->pds_pr_bgnd));
   dst->isp_multisample_ctl = c.multisample_ctl;
   dst->flags = c.flags;
   dst->zls_z_stride = parsed->zls_stride;
   dst->zls_s_stride = parsed->sls_stride;
}

static void pvr_volcanic_fill_cmd_3d_71(
   const struct pvr_volcanic_rt_meta *meta,
   const struct pvr_volcanic_frag_view *parsed,
   const struct pvr_winsys_fragment_state *state,
   uint32_t rt_data_idx,
   uint32_t frame_num,
   uint64_t yuv_csc_va,
   struct pvr_volcanic_fwif_cmd_3d_71 *dst)
{
   const struct pvr_volcanic_cmd_3d_common c =
      pvr_volcanic_compute_cmd_3d_common(meta, parsed, state, yuv_csc_va);

   memset(dst, 0, sizeof(*dst));

   dst->cmd_shared.frame_num = frame_num;
   dst->usc_pixel_output_ctrl = parsed->usc_pixel_output_ctrl;
   memcpy(dst->usc_clear_register,
          parsed->usc_clear_register,
          sizeof(dst->usc_clear_register));
   dst->isp_bgobjdepth = parsed->isp_bgobjdepth;
   dst->isp_bgobjvals = parsed->isp_bgobjvals;
   dst->isp_msaa_mode[0] = c.msaa_mode;
   dst->isp_msaa_mode[1] = c.msaa_mode;
   dst->isp_xtp_pipe_enable[0] = c.isp_xtp_pipe_enable;
   dst->isp_xtp_pipe_enable[1] = c.isp_xtp_pipe_enable;
   dst->isp_ctl[0] = c.isp_ctl;
   dst->isp_ctl[1] = c.isp_ctl;
   dst->event_pixel_pds_data = parsed->event_pixel_pds_data;
   dst->render_target_index = parsed->view_idx;
   dst->isp_zlsctl = (uint32_t)parsed->isp_zlsctl;
   dst->isp_oclqry_stride = parsed->isp_oclqry_stride;
   dst->isp_screen[0] = meta->screen_pixel_max;
   dst->isp_screen[1] = meta->screen_pixel_max;
   dst->isp_rgn_stride = c.isp_rgn_stride;
   dst->isp_merge_lower_x = meta->isp_merge_lower_x;
   dst->isp_merge_lower_y = meta->isp_merge_lower_y;
   dst->isp_merge_upper_x = meta->isp_merge_upper_x;
   dst->isp_merge_upper_y = meta->isp_merge_upper_y;
   dst->isp_merge_scale_x = meta->isp_merge_scale_x;
   dst->isp_merge_scale_y = meta->isp_merge_scale_y;
   dst->pm_region_slot_base = meta->rgn_header_dev_addrs[rt_data_idx].addr;
   dst->isp_scissor_base = parsed->isp_scissor_base;
   dst->isp_dbias_base[0] = parsed->isp_dbias_base;
   dst->isp_dbias_base[1] = parsed->isp_dbias_base;
   dst->zls_v2[0] = parsed->isp_oclqry_base;
   dst->zls_v2[1] = parsed->isp_zload_store_base;
   dst->zls_v2[2] = parsed->isp_zload_store_base;
   dst->zls_v2[3] = parsed->isp_stencil_load_store_base;
   dst->zls_v2[4] = parsed->isp_stencil_load_store_base;
   dst->zls_ext[0] = 0ULL;
   memcpy(&dst->zls_ext[1], parsed->zls_words, sizeof(uint64_t) * 3U);
   memcpy(dst->pbe_word, parsed->pbe_word, sizeof(dst->pbe_word));
   dst->tpu_border_colour_table = parsed->tpu_border_colour_table;
   dst->tpu_yuv_csc = c.tpu_yuv_csc;
   memcpy(dst->pds_bgnd, parsed->pds_bgnd, sizeof(dst->pds_bgnd));
   memcpy(dst->pds_pr_bgnd, parsed->pds_pr_bgnd, sizeof(dst->pds_pr_bgnd));
   dst->isp_multisample_ctl = c.multisample_ctl;
   dst->flags = c.flags;
   dst->zls_z_stride = parsed->zls_stride;
   dst->zls_s_stride = parsed->sls_stride;
}

static VkResult pvr_volcanic_srv_translate_render_cmds_ex(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_rt_meta *meta,
   const struct pvr_winsys_render_submit_info *submit_info,
   uint64_t yuv_csc_va,
   uint32_t pr_fence_ufo_fw_addr,
   uint32_t pr_fence_value,
   struct pvr_volcanic_fwif_cmd_ta *geom_cmd_out,
   union pvr_volcanic_fwif_cmd_3d *pr_cmd_out,
   union pvr_volcanic_fwif_cmd_3d *frag_cmd_out,
   uint32_t *cmd_3d_size_out,
   bool *frag_eq_pr_out)
{
   struct pvr_volcanic_parsed_geom geom;
   struct pvr_volcanic_parsed_frag pr_parsed;
   struct pvr_volcanic_parsed_frag frag_parsed;
   struct pvr_volcanic_frag_view pr_view;
   struct pvr_volcanic_frag_view frag_view;
   const uint32_t rt_idx = submit_info->rt_data_idx;
   const uint64_t multisample_ctl =
      meta->multisample_ctl ? meta->multisample_ctl : 0x88ULL;
   uint32_t ta_flags = 0U;

   if (rt_idx >= PVR_VOLCANIC_FWIF_NUM_RTDATAS)
      return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);

   if (dev_info->ident.b != 70U && dev_info->ident.b != 71U)
      return vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);

   if (submit_info->geometry.volcanic_info) {
      const struct pvr_volcanic_kmd_geom_stream_info *ginfo =
         submit_info->geometry.volcanic_info;
      geom.vdm_ctrl_stream_base = ginfo->vdm_ctrl_stream_base;
      geom.tpu_border_colour_table =
         (ginfo->border_color_table_addr.addr >> 2U) & UINT64_C(0x3fffffffff);
      assert(ginfo->view_idx <= 0xffU);
      geom.view_idx = ginfo->view_idx;
   } else if (!pvr_volcanic_parse_kmd_geom_stream(
                 dev_info,
                 submit_info->geometry.fw_stream,
                 submit_info->geometry.fw_stream_len,
                 &geom)) {
      return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
   }

   const bool pr_direct = submit_info->fragment_pr.volcanic_info != NULL;
   const bool frag_direct = submit_info->fragment.volcanic_info != NULL;

   if (pr_direct) {
      pr_view = pvr_volcanic_frag_view_from_info(
         dev_info, submit_info->fragment_pr.volcanic_info);
   } else {
      if (!pvr_volcanic_parse_kmd_frag_stream(
             dev_info,
             submit_info->fragment_pr.fw_stream,
             submit_info->fragment_pr.fw_stream_len,
             &pr_parsed)) {
         return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
      }
      pr_view = pvr_volcanic_frag_view_from_parsed(&pr_parsed);
   }

   bool frag_stream_eq_pr = false;
   if (submit_info->has_fragment_job) {
      if (pr_direct && frag_direct) {
         frag_stream_eq_pr = (submit_info->fragment.volcanic_info ==
                              submit_info->fragment_pr.volcanic_info);
      } else if (!pr_direct && !frag_direct) {
         frag_stream_eq_pr =
            submit_info->fragment.fw_stream_len ==
               submit_info->fragment_pr.fw_stream_len &&
            memcmp(submit_info->fragment.fw_stream,
                   submit_info->fragment_pr.fw_stream,
                   submit_info->fragment_pr.fw_stream_len) == 0;
      }
   }

   if (submit_info->has_fragment_job && !frag_stream_eq_pr) {
      if (frag_direct) {
         frag_view = pvr_volcanic_frag_view_from_info(
            dev_info, submit_info->fragment.volcanic_info);
      } else {
         if (!pvr_volcanic_parse_kmd_frag_stream(
                dev_info,
                submit_info->fragment.fw_stream,
                submit_info->fragment.fw_stream_len,
                &frag_parsed)) {
            return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
         }
         frag_view = pvr_volcanic_frag_view_from_parsed(&frag_parsed);
      }
   } else {
      frag_view = pr_view;
   }

   memset(geom_cmd_out, 0, sizeof(*geom_cmd_out));

   geom_cmd_out->cmd_shared.frame_num = submit_info->frame_num;
   geom_cmd_out->rgn_header_dev_addr = meta->rgn_header_dev_addrs[rt_idx].addr;
   geom_cmd_out->dce_resident_desc0 = geom.vdm_ctrl_stream_base;
   geom_cmd_out->dce_resident_desc1 = PVR_VOLCANIC_CMDTA_DCE_DESC1_DEFAULT;
   if (meta->max_rts > 1U) {
      geom_cmd_out->vheap_table_dev_addr = meta->vheap_table_dev_addr.addr;
      geom_cmd_out->rtc_dev_addr = meta->rtc_dev_addr.addr;
      const uint32_t rgn_pages = (uint32_t)DIV_ROUND_UP(
         (uint64_t)meta->rgn_header_size * 64ULL,
         PVR_VOLCANIC_PM_PAGE_SIZE);
      geom_cmd_out->te_rgn_tpc_stride =
         (rgn_pages << 16U) | (meta->tpc_stride & 0xffffU);
   }
   geom_cmd_out->tpu_border_colour_table = geom.tpu_border_colour_table;
   if (yuv_csc_va)
      geom_cmd_out->tpu_yuv_csc = yuv_csc_va >> 2;
   else if (geom.tpu_border_colour_table)
      geom_cmd_out->tpu_yuv_csc = geom.tpu_border_colour_table + (0x80ULL >> 2);
   /* Propagate fragment scissor & depth-bias table bases to geometry PPP. */
   geom_cmd_out->ppp_scissor_base = frag_view.isp_scissor_base;
   geom_cmd_out->ppp_dbias_base = frag_view.isp_dbias_base;
   geom_cmd_out->ppp_multisample_ctl = multisample_ctl;
   geom_cmd_out->dce_ctrl = 1U;
   geom_cmd_out->ta_ctrl_flags = PVR_VOLCANIC_CMDTA_CTRL_FLAGS_DEFAULT;
   geom_cmd_out->render_target_index_0 = geom.view_idx;
   geom_cmd_out->render_target_index_1 = geom.view_idx;
   geom_cmd_out->screen_pixel_max = meta->screen_pixel_max;
   geom_cmd_out->te_aa = meta->te_aa;

   if (submit_info->geometry.flags.is_first_geometry)
      ta_flags |= PVR_VOLCANIC_TAFLAG_FIRSTKICK;
   if (submit_info->geometry.flags.is_last_geometry)
      ta_flags |= PVR_VOLCANIC_TAFLAG_LASTKICK;
   geom_cmd_out->flags = ta_flags;
   if ((ta_flags & (PVR_VOLCANIC_TAFLAG_FIRSTKICK |
                    PVR_VOLCANIC_TAFLAG_LASTKICK)) ==
       (PVR_VOLCANIC_TAFLAG_FIRSTKICK | PVR_VOLCANIC_TAFLAG_LASTKICK)) {
      geom_cmd_out->first_and_last_kick = 1U;
   }

   geom_cmd_out->pr_fence_ufo_fw_addr = pr_fence_ufo_fw_addr;
   geom_cmd_out->pr_fence_value = pr_fence_value;

   const bool frag_cmd_eq_pr =
      frag_stream_eq_pr &&
      pvr_volcanic_frag_flags(&submit_info->fragment) ==
         pvr_volcanic_frag_flags(&submit_info->fragment_pr);

   if (frag_eq_pr_out)
      *frag_eq_pr_out = frag_cmd_eq_pr;

   if (dev_info->ident.b == 70U) {
      pvr_volcanic_fill_cmd_3d_70(meta,
                                  &pr_view,
                                  &submit_info->fragment_pr,
                                  rt_idx,
                                  submit_info->frame_num,
                                  yuv_csc_va,
                                  &pr_cmd_out->v70);
      if (submit_info->has_fragment_job) {
         if (frag_cmd_eq_pr) {
            if (frag_cmd_out && !frag_eq_pr_out)
               memcpy(&frag_cmd_out->v70, &pr_cmd_out->v70, sizeof(pr_cmd_out->v70));
         } else {
            pvr_volcanic_fill_cmd_3d_70(meta,
                                        &frag_view,
                                        &submit_info->fragment,
                                        rt_idx,
                                        submit_info->frame_num,
                                        yuv_csc_va,
                                        &frag_cmd_out->v70);
         }
      }
      *cmd_3d_size_out = sizeof(struct pvr_volcanic_fwif_cmd_3d_70);
   } else {
      pvr_volcanic_fill_cmd_3d_71(meta,
                                  &pr_view,
                                  &submit_info->fragment_pr,
                                  rt_idx,
                                  submit_info->frame_num,
                                  yuv_csc_va,
                                  &pr_cmd_out->v71);
      if (submit_info->has_fragment_job) {
         if (frag_cmd_eq_pr) {
            if (frag_cmd_out && !frag_eq_pr_out)
               memcpy(&frag_cmd_out->v71, &pr_cmd_out->v71, sizeof(pr_cmd_out->v71));
         } else {
            pvr_volcanic_fill_cmd_3d_71(meta,
                                        &frag_view,
                                        &submit_info->fragment,
                                        rt_idx,
                                        submit_info->frame_num,
                                        yuv_csc_va,
                                        &frag_cmd_out->v71);
         }
      }
      *cmd_3d_size_out = sizeof(struct pvr_volcanic_fwif_cmd_3d_71);
   }

   return VK_SUCCESS;
}

VkResult pvr_volcanic_srv_translate_render_cmds(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_rt_meta *meta,
   const struct pvr_winsys_render_submit_info *submit_info,
   uint64_t yuv_csc_va,
   uint32_t pr_fence_ufo_fw_addr,
   uint32_t pr_fence_value,
   struct pvr_volcanic_fwif_cmd_ta *geom_cmd_out,
   union pvr_volcanic_fwif_cmd_3d *pr_cmd_out,
   union pvr_volcanic_fwif_cmd_3d *frag_cmd_out,
   uint32_t *cmd_3d_size_out)
{
   return pvr_volcanic_srv_translate_render_cmds_ex(dev_info,
                                                    meta,
                                                    submit_info,
                                                    yuv_csc_va,
                                                    pr_fence_ufo_fw_addr,
                                                    pr_fence_value,
                                                    geom_cmd_out,
                                                    pr_cmd_out,
                                                    frag_cmd_out,
                                                    cmd_3d_size_out,
                                                    NULL);
}

VkResult pvr_volcanic_srv_winsys_render_submit(
   const struct pvr_winsys_render_ctx *ctx,
   const struct pvr_winsys_render_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync_geom,
   struct vk_sync *signal_sync_frag)
{
   const struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ctx->ws);
   const struct pvr_srv_winsys_render_ctx *srv_ctx =
      to_pvr_srv_winsys_render_ctx(ctx);
   const struct pvr_volcanic_srv_winsys_rt_dataset *volc_rt;
   struct pvr_srv_sync_prim *sync_prim;
   void *rt_data_handle;
   struct pvr_volcanic_fwif_cmd_ta geom_cmd;
   union pvr_volcanic_fwif_cmd_3d pr_cmd;
   union pvr_volcanic_fwif_cmd_3d frag_cmd;
   uint32_t cmd_3d_size = 0U;
   uint8_t *frag_cmd_ptr = NULL;
   uint32_t frag_cmd_size = 0U;
   uint32_t current_sync_value;
   uint32_t geom_sync_update_value;
   uint32_t frag_to_geom_fence_count = 0U;
   uint32_t frag_to_geom_fence_value = 0U;
   uint32_t frag_sync_update_count = 0U;
   uint32_t frag_sync_update_value = 0U;
   int fence_geom = -1;
   int fence_frag = -1;
   VkResult result;

   if (!srv_ws->abi->is_ddk25_plus || !srv_ctx->handle ||
       !submit_info || !submit_info->rt_dataset ||
       submit_info->rt_data_idx >= PVR_VOLCANIC_FWIF_NUM_RTDATAS) {
      return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
   }

   volc_rt = to_pvr_volcanic_srv_winsys_rt_dataset(submit_info->rt_dataset);
   sync_prim = volc_rt->base_srv.rt_datas[submit_info->rt_data_idx].sync_prim;
   rt_data_handle = volc_rt->base_srv.rt_datas[submit_info->rt_data_idx].handle;
   if (!sync_prim || !rt_data_handle)
      return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);

   const uint64_t yuv_csc_va =
      srv_ws->general_heap.base.static_data_carveout_addr.addr
         ? (srv_ws->general_heap.base.static_data_carveout_addr.addr +
            FWIF_GENERAL_HEAP_YUV_CSC_OFFSET_BYTES)
         : 0ULL;

   bool frag_eq_pr = false;
   result = pvr_volcanic_srv_translate_render_cmds_ex(
      dev_info,
      &volc_rt->meta,
      submit_info,
      yuv_csc_va,
      pvr_srv_sync_prim_get_fw_addr(sync_prim),
      sync_prim->value,
      &geom_cmd,
      &pr_cmd,
      &frag_cmd,
      &cmd_3d_size,
      &frag_eq_pr);
   if (result != VK_SUCCESS)
      return result;

   if (submit_info->has_fragment_job) {
      frag_cmd_ptr = frag_eq_pr ? (uint8_t *)&pr_cmd : (uint8_t *)&frag_cmd;
      frag_cmd_size = cmd_3d_size;
   }

   const int in_geom_fd = pvr_srv_borrow_queue_wait_fd(submit_info->geometry.wait);
   const int in_frag_fd = pvr_srv_borrow_queue_wait_fd(submit_info->fragment.wait);

   current_sync_value = sync_prim->value;

   if (submit_info->geometry.flags.is_first_geometry) {
      frag_to_geom_fence_count = 1U;
      frag_to_geom_fence_value = current_sync_value;
   }

   geom_sync_update_value = ++current_sync_value;

   if (submit_info->has_fragment_job) {
      frag_sync_update_count = 1U;
      frag_sync_update_value = ++current_sync_value;
   }

   pvr_cpu_to_device_barrier();

   const uint64_t retry_deadline = pvr_srv_kick_retry_deadline_ns();
   do {
      fence_geom = -1;
      fence_frag = -1;
      result = pvr_srv_rgx_kick_render2_ddk25(
         srv_ws->base.render_fd,
         srv_ws->abi,
         srv_ctx->handle,
         frag_to_geom_fence_count,
         &sync_prim->ctx->block_handle,
         &sync_prim->offset,
         &frag_to_geom_fence_value,
         1U,
         &sync_prim->ctx->block_handle,
         &sync_prim->offset,
         &geom_sync_update_value,
         frag_sync_update_count,
         &sync_prim->ctx->block_handle,
         &sync_prim->offset,
         &frag_sync_update_value,
         sync_prim->ctx->block_handle,
         sync_prim->offset,
         geom_sync_update_value,
         in_geom_fd,
         signal_sync_geom ? srv_ctx->timeline_geom : -1,
         &fence_geom,
         "GEOM",
         in_frag_fd,
         signal_sync_frag ? srv_ctx->timeline_frag : -1,
         &fence_frag,
         "FRAG",
         sizeof(geom_cmd),
         (uint8_t *)&geom_cmd,
         cmd_3d_size,
         (uint8_t *)&pr_cmd,
         frag_cmd_size,
         frag_cmd_ptr,
         submit_info->job_num,
         true,
         true,
         submit_info->has_fragment_job,
         false,
         0U,
         rt_data_handle,
         NULL,
         NULL,
         0U,
         NULL,
         NULL,
         0U,
         0U,
         0U,
         0U,
         0ULL);
      if (result == VK_NOT_READY) {
         if (pvr_winsys_is_device_lost(&srv_ws->base) ||
             (retry_deadline != UINT64_MAX &&
              (uint64_t)os_time_get_nano() >= retry_deadline)) {
            mesa_loge("render kick: gave up, the kernel still wants a retry");
            result = vk_error(NULL, VK_ERROR_DEVICE_LOST);
            break;
         }
         pvr_srv_wait_kick_retry(srv_ws);
      }
   } while (result == VK_NOT_READY);

   if (result != VK_SUCCESS)
      return result;

   sync_prim->value = current_sync_value;

   if (signal_sync_geom) {
      pvr_srv_set_sync_payload(to_srv_sync(signal_sync_geom), fence_geom);
   } else if (fence_geom >= 0) {
      close(fence_geom);
   }

   if (signal_sync_frag) {
      pvr_srv_set_sync_payload(to_srv_sync(signal_sync_frag), fence_frag);
   } else if (fence_frag >= 0) {
      close(fence_frag);
   }

   return result;
}
