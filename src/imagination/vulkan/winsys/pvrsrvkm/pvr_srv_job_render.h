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

#ifndef PVR_SRV_JOB_RENDER_H
#define PVR_SRV_JOB_RENDER_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "pvr_macros.h"
#include "pvr_types.h"
#include "pvr_winsys.h"
#include "util/macros.h"

struct rogue_fwif_cmd_3d;
struct rogue_fwif_cmd_ta;
struct pvr_device_info;
struct pvr_srv_sync_prim;
struct pvr_srv_winsys_heap;
struct vk_sync;

/*******************************************
   Volcanic DDK 25.3+ / 26.1 FWIF structs
 *******************************************/

#define PVR_VOLCANIC_TAFLAG_FIRSTKICK BITFIELD_BIT(0U)
#define PVR_VOLCANIC_TAFLAG_LASTKICK BITFIELD_BIT(1U)

#define PVR_VOLCANIC_CMDTA_DCE_DESC1_DEFAULT 0x3b9ed528ULL
#define PVR_VOLCANIC_CMDTA_CTRL_FLAGS_DEFAULT \
   (BITFIELD_BIT(1U) | BITFIELD_BIT(9U))

#define PVR_VOLCANIC_3DFLAG_GETVISRESULTS BITFIELD_BIT(5U)
#define PVR_VOLCANIC_3DFLAG_DEPTHBUFFER BITFIELD_BIT(7U)
#define PVR_VOLCANIC_3DFLAG_STENCILBUFFER BITFIELD_BIT(8U)
#define PVR_VOLCANIC_3DFLAG_DISABLE_PIXELMERGE BITFIELD_BIT(15U)
#define PVR_VOLCANIC_3DFLAG_SCRATCHBUFFER BITFIELD_BIT(19U)
#define PVR_VOLCANIC_3DFLAG_PREVENT_CDM_OVERLAP BITFIELD_BIT(26U)
#define PVR_VOLCANIC_3D_ISP_CTL_BASE_MASK 0x00784000U

#define PVR_VOLCANIC_CTX_DATA_GEOM_SIZE 248U
#define PVR_VOLCANIC_CTX_DATA_FRAG_SIZE 120U
#define PVR_VOLCANIC_FWIF_NUM_RTDATAS 2U

struct pvr_volcanic_geom_cswitch_rt_state {
   uint64_t store_task0[3];
   uint64_t store_task1[3];
   uint64_t store_stream_out;
   uint64_t resume_task0[3];
   uint64_t resume_task1[3];
   uint64_t resume_stream_out;
} __attribute__((aligned(8)));

struct pvr_volcanic_geom_cswitch_data {
   uint64_t reserved_00;
   uint64_t dce_context_state_base_addr;
   uint64_t ta_context_state_base_addr;
   struct pvr_volcanic_geom_cswitch_rt_state
      rt_state[PVR_VOLCANIC_FWIF_NUM_RTDATAS];
} __attribute__((aligned(8)));

struct pvr_volcanic_fwif_cmd_shared {
   uint32_t frame_num;
   uint32_t hwrt_data_fw_addr;
   uint32_t zbuffer_fw_addr;
   uint32_t sbuffer_fw_addr;
} __attribute__((aligned(8)));

struct pvr_volcanic_fwif_cmd_ta {
   struct pvr_volcanic_fwif_cmd_shared cmd_shared;
   uint64_t rgn_header_dev_addr;
   uint64_t dce_resident_desc0;
   uint64_t dce_resident_desc1;
   uint64_t vheap_table_dev_addr;
   uint64_t rtc_dev_addr;
   uint64_t tpu_border_colour_table;
   uint64_t tpu_yuv_csc;
   uint64_t ppp_scissor_base;
   uint64_t ppp_dbias_base;
   uint64_t usc_shared_alloc_0;
   uint64_t usc_shared_alloc_1;
   uint64_t ppp_multisample_ctl;
   uint32_t dce_ctrl;
   uint32_t ta_ctrl_flags;
   uint32_t first_and_last_kick;
   uint32_t render_target_index_0;
   uint32_t render_target_index_1;
   uint32_t screen_pixel_max;
   uint32_t te_rgn_tpc_stride;
   uint32_t te_aa;
   uint32_t flags;
   uint32_t pr_ctrl[3];
   uint32_t pr_fence_ufo_fw_addr;
   uint32_t pr_fence_value;
   uint64_t tail_meta;
} __attribute__((aligned(8)));

/* Volcanic C-Series (BVNC 70.x, single-pipe 3D command, 536 B). */
struct pvr_volcanic_fwif_cmd_3d_70 {
   struct pvr_volcanic_fwif_cmd_shared cmd_shared;
   uint32_t usc_pixel_output_ctrl;
   uint32_t usc_clear_register[8];
   uint32_t isp_bgobjdepth;
   uint32_t isp_bgobjvals;
   uint32_t isp_msaa_mode;
   uint32_t isp_xtp_pipe_enable;
   uint32_t isp_ctl;
   uint32_t event_pixel_pds_data;
   uint32_t render_target_index;
   uint32_t reserved_50;
   uint32_t isp_zlsctl;
   uint32_t isp_oclqry_stride;
   uint32_t isp_screen;
   uint32_t isp_rgn_stride;
   uint32_t isp_merge_lower_x;
   uint32_t isp_merge_lower_y;
   uint32_t isp_merge_upper_x;
   uint32_t isp_merge_upper_y;
   uint32_t isp_merge_scale_x;
   uint32_t isp_merge_scale_y;
   uint32_t reserved_7c;
   uint64_t pm_region_slot_base;
   uint64_t isp_scissor_base;
   uint64_t isp_dbias_base;
   uint64_t isp_oclqry_base;
   uint64_t isp_zload_base;
   uint64_t isp_zstore_base;
   uint64_t isp_sload_base;
   uint64_t isp_sstore_base;
   uint64_t zls_ext[4];
   uint64_t pbe_word[8][3];
   uint64_t tpu_border_colour_table;
   uint64_t tpu_yuv_csc;
   uint64_t pds_bgnd[3];
   uint64_t pds_pr_bgnd[3];
   uint64_t isp_multisample_ctl;
   uint64_t reserved_1e8;
   uint32_t flags;
   uint32_t zls_z_stride;
   uint32_t zls_s_stride;
   uint32_t reserved_1fc;
   uint32_t usc_task_throttle[2];
   uint32_t max_deadline_ms;
   uint32_t reserved_20c;
   uint64_t context_state_3d_aux_addr;
} __attribute__((aligned(8)));

/* Volcanic D-Series (BVNC 71.x, dual-pipe 3D command, 584 B). */
struct pvr_volcanic_fwif_cmd_3d_71 {
   struct pvr_volcanic_fwif_cmd_shared cmd_shared;
   uint32_t usc_pixel_output_ctrl;
   uint32_t usc_clear_register[8];
   uint32_t isp_bgobjdepth;
   uint32_t isp_bgobjvals;
   uint32_t isp_msaa_mode[2];
   uint32_t isp_xtp_pipe_enable[2];
   uint32_t isp_ctl[2];
   uint32_t event_pixel_pds_data;
   uint32_t render_target_index;
   uint32_t reserved_5c;
   uint32_t isp_zlsctl;
   uint32_t isp_oclqry_stride;
   uint32_t isp_screen[2];
   uint32_t isp_rgn_stride;
   uint32_t isp_merge_lower_x;
   uint32_t isp_merge_lower_y;
   uint32_t isp_merge_upper_x;
   uint32_t isp_merge_upper_y;
   uint32_t isp_merge_scale_x;
   uint32_t isp_merge_scale_y;
   uint32_t reserved_8c;
   uint64_t pm_region_slot_base;
   uint64_t isp_scissor_base;
   uint64_t isp_dbias_base[2];
   uint64_t zls_v2[5];
   uint64_t zls_ext[4];
   uint64_t pbe_word[8][3];
   uint64_t tpu_border_colour_table;
   uint64_t tpu_yuv_csc;
   uint64_t pds_bgnd[3];
   uint64_t pds_pr_bgnd[3];
   uint64_t aux_desc[3];
   uint64_t isp_multisample_ctl;
   uint64_t reserved_218;
   uint32_t flags;
   uint32_t zls_z_stride;
   uint32_t zls_s_stride;
   uint32_t reserved_22c;
   uint32_t usc_task_throttle[2];
   uint32_t max_deadline_ms;
   uint32_t reserved_23c;
   uint64_t context_state_3d_aux_addr;
} __attribute__((aligned(8)));

struct pvr_volcanic_rt_meta {
   uint32_t width;
   uint32_t height;
   uint32_t samples;
   uint16_t max_rts;
   uint32_t screen_pixel_max;
   uint64_t multisample_ctl;
   uint32_t te_aa;
   uint32_t rgn_header_size;
   uint32_t tpc_stride;
   uint32_t isp_merge_lower_x;
   uint32_t isp_merge_lower_y;
   uint32_t isp_merge_upper_x;
   uint32_t isp_merge_upper_y;
   uint32_t isp_merge_scale_x;
   uint32_t isp_merge_scale_y;
   pvr_dev_addr_t rgn_header_dev_addrs[PVR_VOLCANIC_FWIF_NUM_RTDATAS];
   pvr_dev_addr_t vheap_table_dev_addr;
   pvr_dev_addr_t rtc_dev_addr;
};

union pvr_volcanic_fwif_cmd_3d {
   struct pvr_volcanic_fwif_cmd_3d_70 v70;
   struct pvr_volcanic_fwif_cmd_3d_71 v71;
};

struct pvr_srv_pm_critical_buf {
   struct pvr_srv_winsys_heap *heap;
   pvr_dev_addr_t dev_addr;
   uint64_t size;
   void *pmr;
   void *reservation;
};

struct pvr_srv_winsys_free_list {
   struct pvr_winsys_free_list base;

   void *handle;

   struct pvr_srv_winsys_free_list *parent;

   /* Volcanic DDK 25.3+ fields. */
   uint32_t max_fl_pages;
   struct pvr_srv_pm_critical_buf pm_buf;
};

#define to_pvr_srv_winsys_free_list(free_list) \
   container_of(free_list, struct pvr_srv_winsys_free_list, base)

struct pvr_srv_winsys_rt_dataset {
   struct pvr_winsys_rt_dataset base;

   struct {
      void *handle;
      struct pvr_srv_sync_prim *sync_prim;
   } rt_datas[PVR_VOLCANIC_FWIF_NUM_RTDATAS];
};

#define to_pvr_srv_winsys_rt_dataset(rt_dataset) \
   container_of(rt_dataset, struct pvr_srv_winsys_rt_dataset, base)

struct pvr_srv_winsys_render_ctx {
   struct pvr_winsys_render_ctx base;

   /* Handle to kernel context. */
   void *handle;

   int timeline_geom;
   int timeline_frag;

   /* Volcanic DDK 25.3+ optional DCE context state allocation. */
   struct pvr_winsys_bo *dce_state_bo;
   struct pvr_winsys_vma *dce_state_vma;
};

#define to_pvr_srv_winsys_render_ctx(ctx) \
   container_of(ctx, struct pvr_srv_winsys_render_ctx, base)

/*******************************************
   Function prototypes
 *******************************************/

VkResult pvr_srv_winsys_free_list_create(
   struct pvr_winsys *ws,
   struct pvr_winsys_vma *free_list_vma,
   uint32_t initial_num_pages,
   uint32_t max_num_pages,
   uint32_t grow_num_pages,
   uint32_t grow_threshold,
   struct pvr_winsys_free_list *parent_free_list,
   struct pvr_winsys_free_list **const free_list_out);
void pvr_srv_winsys_free_list_destroy(struct pvr_winsys_free_list *free_list);

void pvr_srv_render_target_dataset_destroy(
   struct pvr_winsys_rt_dataset *rt_dataset);

VkResult pvr_srv_winsys_render_ctx_create(
   struct pvr_winsys *ws,
   struct pvr_winsys_render_ctx_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_render_ctx **const ctx_out);
void pvr_srv_winsys_render_ctx_destroy(struct pvr_winsys_render_ctx *ctx);

#ifdef PVR_PER_ARCH
VkResult PVR_PER_ARCH(srv_winsys_render_submit)(
   const struct pvr_winsys_render_ctx *ctx,
   const struct pvr_winsys_render_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync_geom,
   struct vk_sync *signal_sync_frag);

VkResult PVR_PER_ARCH(srv_render_target_dataset_create)(
   struct pvr_winsys *ws,
   const struct pvr_winsys_rt_dataset_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_rt_dataset **const rt_dataset_out);

void PVR_PER_ARCH(srv_fragment_cmd_init)(
   struct rogue_fwif_cmd_3d *cmd,
   const struct pvr_winsys_fragment_state *state,
   const struct pvr_device_info *dev_info,
   uint32_t frame_num);

void PVR_PER_ARCH(srv_geometry_cmd_init)(
   const struct pvr_winsys_render_submit_info *submit_info,
   const struct pvr_srv_sync_prim *sync_prim,
   struct rogue_fwif_cmd_ta *cmd,
   const struct pvr_device_info *const dev_info);
#endif

VkResult pvr_volcanic_srv_winsys_render_submit(
   const struct pvr_winsys_render_ctx *ctx,
   const struct pvr_winsys_render_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync_geom,
   struct vk_sync *signal_sync_frag);

VkResult pvr_volcanic_srv_render_target_dataset_create(
   struct pvr_winsys *ws,
   const struct pvr_winsys_rt_dataset_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_rt_dataset **const rt_dataset_out);

uint64_t pvr_volcanic_srv_freelist_buf_size(uint32_t max_fl_pages,
                                            uint32_t slc_cache_line_bytes,
                                            uint64_t host_page_size,
                                            uint32_t *aligned_max_pages_out);

uint64_t pvr_volcanic_srv_pmstate_total_size(uint32_t slc_cache_line_bytes,
                                             uint64_t host_page_size);

uint64_t pvr_volcanic_srv_mlist_total_size(
   const struct pvr_device_info *dev_info,
   uint32_t local_max_fl_pages,
   uint32_t global_max_fl_pages,
   uint64_t host_page_size);

void pvr_volcanic_srv_init_rt_meta(
   const struct pvr_winsys_rt_dataset_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_volcanic_rt_meta *meta_out);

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
   uint32_t *cmd_3d_size_out);

#endif /* PVR_SRV_JOB_RENDER_H */
