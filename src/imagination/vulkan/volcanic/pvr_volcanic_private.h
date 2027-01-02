/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_VOLCANIC_PRIVATE_H
#define PVR_VOLCANIC_PRIVATE_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "pco/pco.h"
#include "pco/pco_data.h"
#include "pvr_bo.h"
#include "pvr_common.h"
#include "pvr_csb.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_limits.h"
#include "pvr_macros.h"
#include "pvr_types.h"
#include "pvr_winsys.h"
#include "pvr_volcanic_csb.h"
#include "util/list.h"
#include "util/u_dynarray.h"
#include "vk_command_buffer.h"
#include "vk_object.h"
#include "vk_pipeline_layout.h"
#include "vk_synchronization.h"

#define PVR_VOLCANIC_MAX_VERTEX_BINDINGS 16U
#define PVR_VOLCANIC_MAX_VERTEX_ATTRIBS 32U
#define PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS 8U

/* Bitmask of fullscreen NDC coverage proven statically from VS gl_Position.
 * POS_AREA means 2x signed NDC area (x1-x0)*(y2-y0)-(y1-y0)*(x2-x0) > 0
 * (CW in Y-down framebuffer when vp.width * vp.height > 0).
 */
#define PVR_VOLCANIC_FS_COVER_TRI_POS_AREA       (1U << 0)
#define PVR_VOLCANIC_FS_COVER_TRI_NEG_AREA       (1U << 1)
#define PVR_VOLCANIC_FS_COVER_QUAD_POS_AREA      (1U << 2)
#define PVR_VOLCANIC_FS_COVER_QUAD_NEG_AREA      (1U << 3)
#define PVR_VOLCANIC_FS_COVER_QUAD_LIST_POS_AREA (1U << 4)
#define PVR_VOLCANIC_FS_COVER_QUAD_LIST_NEG_AREA (1U << 5)
#define PVR_VOLCANIC_FS_COVER_QUAD_FAN_POS_AREA  (1U << 6)
#define PVR_VOLCANIC_FS_COVER_QUAD_FAN_NEG_AREA  (1U << 7)
#define PVR_VOLCANIC_FS_COVER_MASK               0xffU
/* Bindings at or above this index fail closed to used+writable. */
#define PVR_VOLCANIC_STORAGE_BINDING_BITS 64U
/* Limit of the shared registers used by one vertex or fragment shader. */
#define PVR_VOLCANIC_MAX_STAGE_SHAREDS 512U
#define PVR_VOLCANIC_RESOLVE_DEPTH PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS
#define PVR_VOLCANIC_RESOLVE_STENCIL (PVR_VOLCANIC_RESOLVE_DEPTH + 1U)
#define PVR_VOLCANIC_MAX_GPL_VARYINGS 32U
#define PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES 16U

struct pvr_volcanic_frag_write_set {
   bool unknown;
   uint8_t count;
   uint64_t addrs[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES];
   uint64_t ends[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES];
};

static inline uint64_t
pvr_volcanic_frag_addr_bits(uint64_t addr)
{
   return addr & (((UINT64_C(1) << 45) - 1U) | (UINT64_C(1) << 47));
}

static inline void
pvr_volcanic_frag_range_add_bounds(
   bool *unknown,
   uint8_t *count,
   uint64_t addrs[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES],
   uint64_t ends[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES],
   uint64_t start,
   uint64_t end)
{
   if (*unknown)
      return;
   if (!start || end <= start) {
      *unknown = true;
      return;
   }
   for (uint8_t i = 0U; i < *count; i++) {
      if (addrs[i] == start) {
         if (end > ends[i])
            ends[i] = end;
         return;
      }
   }
   if (*count >= PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES) {
      *unknown = true;
      return;
   }
   const uint8_t idx = (*count)++;
   addrs[idx] = start;
   ends[idx] = end;
}

static inline void
pvr_volcanic_frag_range_add(
   bool *unknown,
   uint8_t *count,
   uint64_t addrs[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES],
   uint64_t ends[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES],
   uint64_t start,
   uint64_t size)
{
   if (*unknown)
      return;
   start = pvr_volcanic_frag_addr_bits(start);
   if (!start || !size || size > UINT64_MAX - start) {
      *unknown = true;
      return;
   }
   pvr_volcanic_frag_range_add_bounds(unknown, count, addrs, ends,
                                      start, start + size);
}

static inline void
pvr_volcanic_frag_write_set_clear(struct pvr_volcanic_frag_write_set *set)
{
   set->unknown = false;
   set->count = 0U;
}

static inline void
pvr_volcanic_frag_write_set_add_bounds(struct pvr_volcanic_frag_write_set *set,
                                       uint64_t start,
                                       uint64_t end)
{
   pvr_volcanic_frag_range_add_bounds(&set->unknown, &set->count,
                                      set->addrs, set->ends, start, end);
}

static inline bool
pvr_volcanic_frag_ranges_overlap(uint8_t a_count,
                                 const uint64_t *a_addrs,
                                 const uint64_t *a_ends,
                                 uint8_t b_count,
                                 const uint64_t *b_addrs,
                                 const uint64_t *b_ends)
{
   for (uint8_t i = 0U; i < a_count; i++) {
      for (uint8_t j = 0U; j < b_count; j++) {
         if (a_addrs[i] < b_ends[j] && b_addrs[j] < a_ends[i])
            return true;
      }
   }
   return false;
}

struct pvr_volcanic_gpl_vs_input {
   bool used;
   uint8_t vi_start;
   uint8_t comps;     /* 1..4 */
   uint8_t base_type; /* 0=float32, 1=int32, 2=uint32 */
};

struct pvr_volcanic_gpl_vs_output {
   uint8_t slot;       /* gl_varying_slot */
   uint8_t vtxout_off; /* offset after POS */
   uint8_t comps;      /* 1..4 */
   uint8_t interp;     /* enum glsl_interp_mode */
};

struct pvr_volcanic_gpl_fs_input {
   uint8_t slot;      /* gl_varying_slot */
   uint16_t cf_start; /* coefficient register start (multiple of 3) */
   uint8_t comps;     /* 1..4 */
   uint8_t interp;    /* enum glsl_interp_mode */
};

struct pvr_volcanic_compute_ctx {
   struct pvr_device *device;
   struct pvr_winsys_compute_ctx *ws_ctx;
   struct pvr_bo *context_state_bo;
   struct pvr_bo *reset_status_bo; /* Only allocated for the kick profiler. */
};

struct pvr_volcanic_bo_manifest {
   int32_t ref_count;
   uint32_t bo_count;
   uint32_t rt_dataset_count;
   struct pvr_rt_dataset **rt_datasets;
   struct pvr_bo *bos[];
};

struct pvr_volcanic_deferred_bo_batch {
   struct list_head link;
   struct list_head suballoc_bos;
   int sync_fd;
   uint64_t seq;
   uint32_t manifest_count;
   struct pvr_volcanic_bo_manifest *manifests[];
};

struct pvr_volcanic_render_ctx {
   struct pvr_device *device;
   struct pvr_winsys_render_ctx *ws_ctx;
   struct pvr_bo *vdm_callstack_bo;
   struct pvr_bo *vdm_state_bo;
   struct pvr_bo *geom_state_bo;
   struct pvr_bo *context_state_3d_bo;
   struct pvr_bo *sr_state_bo;
   struct pvr_bo *reset_status_bo; /* Only allocated for the kick profiler. */
   struct pvr_suballoc_bo *csw_store_usc_bo[2];
   struct pvr_pds_upload csw_store_pds[2];
   struct pvr_pds_upload csw_resume_pds[2];
   struct pvr_suballoc_bo *csw_noop_usc_bo;
   struct pvr_pds_upload csw_noop_pds;
   /* Lazy 16x16 zero-write render flush barrier for cross-submit frag sync. */
   struct pvr_rt_dataset *frag_flush_rt;
   struct pvr_bo *frag_flush_stream_bo;
   struct pvr_bo *frag_flush_meta_bo;
   struct pvr_bo *frag_flush_eot_pds_bo;
   uint64_t frag_flush_rdesc_va;
   uint32_t frag_flush_eot_pds_data_off;
   /* Cross-CB pending fragment write ranges for submit-time VS hazard check. */
   struct pvr_volcanic_frag_write_set pending_frag_writes;
   /* Sync covering all work before the current internal graphics run, used by
    * independent app compute jobs to overlap in-flight fragment passes when
    * volcanic_compute_sync is NULL.
    */
   struct vk_sync *pre_gfx_compute_sync;
   bool pre_gfx_compute_valid;
   uint64_t pre_gfx_compute_min_seq;
};

struct pvr_volcanic_transfer_ctx {
   struct pvr_device *device;
   struct pvr_winsys_transfer_ctx *ws_ctx;
};

/* Single per-vertex DDMAD followed by DOUTU, with no system values. */
struct pvr_volcanic_vertex_span {
   uint32_t binding;
   uint32_t offset;
   uint32_t bytes; /* Zero if the layout needs the general builder. */
   uint32_t data[8];
   uint32_t code[2];
};

struct pvr_volcanic_pipeline {
   struct vk_object_base base;
   enum pvr_pipeline_type type;
   struct vk_pipeline_layout *layout;
   VkPipelineCreateFlags2KHR pipeline_flags;

   struct pco_target_info target_info;
   bool binary_encoded;

   union {
      struct {
         uint32_t workgroup_size[PVR_WORKGROUP_DIMENSIONS];
         uint32_t subgroup_size;
         uint32_t max_instances;
         uint32_t shared_size;
         uint32_t nir_instr_count;

         struct pvr_suballoc_bo *shader_bo;
         struct pvr_pds_upload pds_primary;
         uint32_t pds_primary_data_size_dw;
         uint32_t pds_primary_temps;

         uint32_t usc_temps;
         uint32_t usc_vtxins;
         uint32_t usc_coeffs;
         uint32_t usc_shareds;
         uint32_t usc_base_shareds;
         uint32_t entry_offset;
         uint32_t preamble_offset;
         uint32_t preamble_temps;
         bool has_preamble;
         bool has_workgroup_id;
         bool global_shmem;
         bool local_shmem;
         bool uses_barriers;
         uint32_t global_shmem_sh_start;
         uint32_t global_shmem_size;

         uint32_t desc_set_used_mask;
         uint32_t desc_set_in_memory_mask;
         /* Per-binding STORAGE_IMAGE use. Bit b of used[s] is set when the
          * shader accesses binding b of set s. writable is the subset that
          * may store or use atomics. unknown means fail closed.
          */
         uint64_t storage_image_used[PVR_MAX_DESCRIPTOR_SETS];
         uint64_t storage_image_writable[PVR_MAX_DESCRIPTOR_SETS];
         bool storage_image_unknown;
         pco_range desc_set_ranges[PVR_MAX_DESCRIPTOR_SETS];
         pco_range dynamic_desc_set_ranges[PVR_MAX_DESCRIPTOR_SETS];
         pco_range scratch_info;
         unsigned scratch_size;
         pco_range spill_info;
         unsigned spill_size;
         pco_range point_sampler;
         pco_range push_consts_range;
         pco_range num_workgroups_range;
         uint32_t ubo_sh_span_count;
         pco_ubo_sh_span ubo_sh_spans[PCO_VOLCANIC_MAX_UBO_SH_SPANS];
         uint32_t const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
         uint32_t const_pool_count;
         uint32_t const_pool_sh_start;
         uint32_t gs_params_sh_start;
         uint32_t gs_params_sh_count;
         bool has_local_id;
         uint32_t local_id_reg;
         uint32_t workgroup_id_reg;
         uint8_t wgid_comps;

         /* SPIR-V hash, only set while the kick profiler is enabled. */
         uint32_t prof_hash;

         uint8_t *binary_copy;
         uint32_t binary_size;
         char *nir_str;
      } compute;
      struct {
         uint32_t stage_mask;
         uint32_t vs_nir_instr_count;
         uint32_t fs_nir_instr_count;
         uint32_t color_attachment_count;
         VkFormat color_formats[8];
         uint8_t color_attachment_locations[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         uint32_t union_color_count;
         VkFormat union_color_formats[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         int8_t color_to_union_slot[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         VkFormat ia_formats[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         int8_t input_to_union_slot[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         bool has_onchip_ia;

         VkSampleMask sample_mask;
         bool alpha_to_coverage;
         bool alpha_to_one;
         bool sample_shading_enable;
         bool fs_sample_rate;
         VkPrimitiveTopology topology;
         bool provoking_last;
         VkPolygonMode polygon_mode;
         VkCullModeFlags cull_mode;
         VkFrontFace front_face;
         float line_width;
         bool rasterizer_discard;
         bool depth_bias_enable;
         float depth_bias_constant_factor;
         float depth_bias_clamp;
         float depth_bias_slope_factor;
         bool depth_clamp_enable;
         enum vk_mesa_depth_clip_enable depth_clip_enable;
         bool depth_test_enable;
         bool depth_write_enable;
         VkCompareOp depth_compare_op;
         bool stencil_test_enable;
         VkStencilOpState stencil_front;
         VkStencilOpState stencil_back;
         bool has_static_viewport;
         uint32_t static_viewport_count;
         VkViewport static_viewports[PVR_VOLCANIC_MAX_VIEWPORTS];
         bool primitive_restart;
         bool dynamic_stride;
         BITSET_DECLARE(dynamic_states, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
         bool split_instances;
         bool has_zero_divisor_instance;
         bool has_xfb;
         uint8_t xfb_buffers_written;
         uint32_t xfb_strides[PVR_XFB_MAX_BUFFERS];
         pco_range vs_xfb_range;
         uint8_t gs_xfb_streams_written;
         uint8_t gs_xfb_buffers[PVR_VOLCANIC_XFB_MAX_STREAMS];
         uint32_t gs_xfb_strides[PVR_XFB_MAX_BUFFERS];
         uint32_t gs_xfb_stream_dwords[PVR_VOLCANIC_XFB_MAX_STREAMS];
         uint32_t gs_xfb_output_count;
         struct pvr_volcanic_gs_xfb_output {
            uint8_t stream;
            uint8_t buffer;
            uint16_t src_dword;
            uint16_t dst_byte_offset;
            uint8_t num_components;
         } gs_xfb_outputs[PVR_XFB_MAX_TOTAL_VARYINGS];
         bool has_static_scissor;
         uint32_t static_scissor_count;
         VkRect2D static_scissors[PVR_VOLCANIC_MAX_VIEWPORTS];
         bool vs_has_psiz;
         bool vs_has_viewport;
         bool vs_has_layer;
         uint16_t vs_clip_cull_planes;
         uint32_t vs_output_clip_planes;
         uint8_t vs_fullscreen_cover;
         bool fs_has_discard_or_mask;
         bool fs_cb_dyn_unsafe;
         uint8_t fs_cb_opaque_full_mask;
         uint8_t fs_uncond_color_mask;
         uint8_t fs_uncond_comp_masks[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];

         struct pvr_suballoc_bo *vs_shader_bo;
         struct pvr_suballoc_bo *fs_shader_bo;
         struct pvr_pds_upload vs_pds_primary;
         uint32_t vs_pds_data_size_dw;
         uint32_t vs_pds_temps;
         struct pvr_pds_upload fs_pds_primary;
         uint32_t fs_pds_blob[9];
         uint32_t fs_pds_data_size_dw;
         uint32_t fs_pds_temps;

         struct pvr_pds_upload fs_coeff_pds;
         struct pvr_pds_upload fs_coeff_pds_fan;
         struct pvr_pds_upload fs_tex_pds;

         uint32_t vertex_binding_count;
         struct {
            uint32_t binding;
            uint32_t stride;
            VkVertexInputRate input_rate;
            uint32_t divisor;
         } vertex_bindings[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];

         uint32_t vertex_attrib_count;
         struct pvr_volcanic_vertex_attrib {
            uint32_t location;
            uint32_t binding;
            uint32_t offset;
            VkFormat format;
            /* Per-attribute vi[] destination assigned by
             * pvr_volcanic_setup_vertex_data() (Packet 55 §2). */
            uint32_t vi_start;
            uint32_t vi_dwords;
         } vertex_attribs[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];

         bool is_translucent;
         float blend_constants[4];
         bool dynamic_blend_constants;
         bool dynamic_color_write_enable;
         uint8_t color_write_enables;
         uint32_t fs_fragcoord_vp_start;
         uint32_t fs_fragcoord_vp_count;
         uint32_t fs_blend_consts_start;
         uint32_t fs_blend_consts_count;
         uint8_t fs_blend_consts_needed;
         pco_range vs_view_index;
         pco_range fs_view_index;
         pco_range vs_point_sampler;
         pco_range fs_point_sampler;
         pco_range fs_ia_sampler;

         uint32_t vs_usc_temps;
         uint32_t vs_usc_vtxins;
         uint32_t vs_usc_vtxouts;
         uint32_t vs_usc_shareds;
         pco_gfx_ubo_sh vs_ubo_sh;
         uint32_t vs_const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
         uint32_t vs_const_pool_count;
         uint32_t vs_const_pool_sh_start;
         uint32_t vs_entry_offset;
         uint32_t vs_preamble_offset;
         uint32_t vs_preamble_temps;
         bool vs_has_preamble;
         struct pvr_volcanic_vertex_pds_info vertex_pds_info;
         struct pvr_volcanic_vertex_span vertex_span;

         uint32_t fs_usc_temps;
         uint32_t fs_usc_coeffs;
         uint32_t fs_usc_shareds;
         pco_gfx_ubo_sh fs_ubo_sh;
         uint32_t fs_const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
         uint32_t fs_const_pool_count;
         uint32_t fs_const_pool_sh_start;
         uint32_t fs_entry_offset;
         uint32_t fs_preamble_offset;
         uint32_t fs_preamble_temps;
         bool fs_has_preamble;
         bool fs_uses_w;
         bool fs_uses_z;
         bool generate_prim_id;
         bool fs_uses_depth_feedback;
         bool fs_uses_discard;
         bool fs_writes_memory;
         bool vs_writes_memory;
         bool pre_raster_writes_memory;
         bool vs_reads_global_mem;
         /* The vertex shader uses descriptors other than uniform buffers. */
         bool vs_uses_non_ubo_desc;
         /* Per-set VS non-UBO binding bits. Bit 63 also marks unknown usage. */
         uint64_t vs_non_ubo_bindings[PVR_MAX_DESCRIPTOR_SETS];
         uint8_t fs_color_write_mask;

         /* Per-set FS shared-register descriptor ranges (from
          * fs_data.common.desc_sets[s], copied at FS upload). The draw-time
          * SH upload places each bound set's descriptors at its recorded
          * range.start so fs.meta (sh[0], when present) does not alias the
          * descriptor words. */
         bool fs_desc_set_used[PVR_MAX_DESCRIPTOR_SETS];
         bool fs_desc_set_in_memory[PVR_MAX_DESCRIPTOR_SETS];
         /* Per-set FS non-UBO binding bits. Bit 63 also marks unknown usage. */
         uint64_t fs_non_ubo_bindings[PVR_MAX_DESCRIPTOR_SETS];
         /* Bitmask of descriptor sets with non-UBO bindings in VS or FS. */
         uint8_t gfx_non_ubo_set_mask;
         uint32_t fs_desc_set_sh_start[PVR_MAX_DESCRIPTOR_SETS];
         uint32_t fs_desc_set_sh_count[PVR_MAX_DESCRIPTOR_SETS];
         uint32_t fs_desc_set_dyn_sh_start[PVR_MAX_DESCRIPTOR_SETS];
         uint32_t fs_desc_set_dyn_sh_count[PVR_MAX_DESCRIPTOR_SETS];
         /* Per-set VS shared-register descriptor ranges (mirrors fs). */
         bool vs_desc_set_used[PVR_MAX_DESCRIPTOR_SETS];
         bool vs_desc_set_in_memory[PVR_MAX_DESCRIPTOR_SETS];
         uint32_t vs_desc_set_sh_start[PVR_MAX_DESCRIPTOR_SETS];
         uint32_t vs_desc_set_sh_count[PVR_MAX_DESCRIPTOR_SETS];
         uint32_t vs_desc_set_dyn_sh_start[PVR_MAX_DESCRIPTOR_SETS];
         uint32_t vs_desc_set_dyn_sh_count[PVR_MAX_DESCRIPTOR_SETS];
         uint64_t storage_image_used[PVR_MAX_DESCRIPTOR_SETS];
         uint64_t storage_image_writable[PVR_MAX_DESCRIPTOR_SETS];
         bool storage_image_unknown;
         bool storage_image_scanned;
         /* Per-stage push-constant shared-register range. */
         uint32_t fs_push_const_start;
         uint32_t fs_push_const_count;
         uint32_t vs_push_const_start;
         uint32_t vs_push_const_count;
         /* fs.meta shared-register range (from fs_data.fs.meta). */
         uint32_t fs_meta_start;
         uint32_t fs_meta_count;
         /* Spill tile-buffer VA pairs in SH (2 dwords per tile buffer). */
         uint32_t fs_tile_buffers_start;
         uint32_t fs_tile_buffers_count;
         /* gl_FrontFacing op shared register (from sys_vals[FRONT_FACE]). */
         uint32_t fs_front_face_op_start;
         uint32_t fs_front_face_op_count;
         /* Per-stage scratch memory info (from sdata->common.scratch{,_info}). */
         uint32_t fs_scratch_size;
         uint32_t fs_scratch_start;
         uint32_t fs_scratch_count;
         uint32_t vs_scratch_size;
         uint32_t vs_scratch_start;
         uint32_t vs_scratch_count;
         /* Per-stage register spill info (from sdata->common.spilled_temps / spill_info). */
         uint32_t fs_spill_size;
         uint32_t fs_spill_start;
         uint32_t fs_spill_count;
         uint32_t fs_subgroup_size;
         uint32_t fs_sg_shmem_size;
         uint32_t fs_sg_shmem_start;
         uint32_t fs_sg_shmem_count;
         uint32_t vs_spill_size;
         uint32_t vs_spill_start;
         uint32_t vs_spill_count;
         uint32_t vs_subgroup_size;
         uint32_t vs_sg_shmem_size;
         uint32_t vs_sg_shmem_start;
         uint32_t vs_sg_shmem_count;
         uint32_t tcs_subgroup_size;
         uint32_t tes_subgroup_size;
         uint32_t gs_subgroup_size;
         uint32_t vs_f32_linear;
         uint32_t vs_f32_npc;
         uint32_t vs_f32_flat;

         /* Compute-lowered geometry shader state (VK_SHADER_STAGE_GEOMETRY_BIT). */
         bool has_gs;
         VkPrimitiveTopology gs_input_topology;
         VkPrimitiveTopology gs_output_topology;
         uint32_t gs_invocations;
         uint32_t gs_out_dwords;
         /* Stream-zero record offset plus one, or zero without ViewportIndex. */
         uint32_t gs_viewport_dw_plus_one;
         uint32_t gs_out_verts_per_prim;
         uint32_t gs_slot_capacity;
         uint32_t vs_gs_out_va_start;
         uint32_t vs_gs_out_va_count;
         struct pvr_volcanic_pipeline *gs_cs_pipeline;

         /* Compute-lowered tessellation state (TCS / TES -> CDM prepass). */
         bool is_tess;
         bool tess_ccw;
         bool tess_point_mode;
         bool tess_has_gs;
         bool tess_eval_vs; /* Pure TES evaluated directly by the indexed VS. */
         bool tess_use_global_vs;
         uint8_t tess_domain;  /* 0 = triangles, 1 = quads, 2 = isolines */
         uint8_t tess_spacing; /* 0 = equal, 1 = frac_odd, 2 = frac_even */
         uint8_t tess_grid_level; /* Proven uniform, equal-spaced quad grid, or 0. */
         uint8_t tess_max_level;  /* Proven upper bound in [1, 64], or 0/64 = unbounded. */
         uint8_t tess_tcs_out_cp;
         uint8_t tess_patch_cp_static;
         uint8_t tess_domain_origin_static;
         uint32_t tess_vs_out_dwords;
         uint32_t tess_vtx_out_dwords;
         uint32_t tess_patch_out_dwords;
         uint32_t tess_patch_stride_dw;
         uint32_t tess_tes_out_dwords;
         uint32_t tess_patch_buf_total_dw;
         struct pvr_volcanic_pipeline *tcs_cs_pipeline;
         struct pvr_volcanic_pipeline *tess_gen_pipeline;
         struct pvr_volcanic_pipeline *tes_cs_pipeline;

         /* SPIR-V hashes, only set while the kick profiler is enabled. */
         uint32_t prof_geom_hash;
         uint32_t prof_frag_hash;

         uint8_t *vs_binary_copy;
         uint32_t vs_binary_size;
         uint8_t *fs_binary_copy;
         uint32_t fs_binary_size;
         char *vs_nir_str;
         char *fs_nir_str;

         /* VK_EXT_graphics_pipeline_library state */
         bool is_library;
         VkGraphicsPipelineLibraryFlagsEXT lib_flags;
         BITSET_DECLARE(vi_dynamic_states, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
         BITSET_DECLARE(pre_rast_dynamic_states, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
         BITSET_DECLARE(fs_dynamic_states, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
         BITSET_DECLARE(fout_dynamic_states, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
         struct vk_pipeline_layout *vs_layout;
         struct vk_pipeline_layout *fs_layout;

         bool vs_gpl_decoupled;
         bool vs_gpl_has_clip_xy;
         uint8_t vs_gpl_clip_xy_off;
         struct pvr_volcanic_gpl_vs_input vs_gpl_inputs[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
         uint8_t vs_gpl_output_count;
         struct pvr_volcanic_gpl_vs_output vs_gpl_outputs[PVR_VOLCANIC_MAX_GPL_VARYINGS];

         bool fs_gpl_decoupled;
         bool fs_gpl_has_outputs;
         bool fs_gpl_olchk_emitted;
         bool fs_gpl_uses_clip_xy;
         uint16_t fs_gpl_clip_xy_cf;
         uint8_t fs_gpl_abi_temps;
         uint8_t fs_gpl_output_mask;
         bool fs_gpl_dual_src;
         uint8_t fs_gpl_output_comps[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         uint8_t fs_gpl_output_types[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         uint8_t fs_gpl_dual_src_comps;
         uint8_t fs_gpl_dual_src_type;
         uint8_t fs_gpl_input_count;
         struct pvr_volcanic_gpl_fs_input fs_gpl_inputs[PVR_VOLCANIC_MAX_GPL_VARYINGS];

         uint16_t fout_rasterization_samples;
         bool fout_has_depth_stencil;
         bool fout_single_sampled_pass;
         nir_lower_blend_options fout_blend_opts;

         uint8_t *lto_vs_nir_blob;
         size_t lto_vs_nir_size;
         bool lto_vs_robust;
         uint8_t *lto_tcs_nir_blob;
         size_t lto_tcs_nir_size;
         bool lto_tcs_robust;
         uint8_t *lto_tes_nir_blob;
         size_t lto_tes_nir_size;
         bool lto_tes_robust;
         uint8_t *lto_gs_nir_blob;
         size_t lto_gs_nir_size;
         bool lto_gs_robust;
         uint8_t *lto_fs_nir_blob;
         size_t lto_fs_nir_size;
         bool lto_fs_robust;

         /* Lazy clamped-FS variant for dynamic DEPTH_CLAMP_ENABLE pipelines. */
         struct pvr_volcanic_clamp_state *clamp_state;
      } graphics;
   };
};

struct pvr_volcanic_pipeline *
pvr_volcanic_get_clamp_pipeline(struct pvr_device *device,
                                const struct pvr_volcanic_pipeline *pipe);

/* The first four viewport words reconstruct FragCoord.xy. Clamped shaders
 * also consume the ordered depth bounds. DOUTI must apply any raster bias
 * to the interpolated Z before the shader clamps it.
 */
#define PVR_VOLCANIC_FS_VIEWPORT_XYZ_DWORDS 6U

static inline bool
pvr_volcanic_bias_feedback_z(const struct pvr_volcanic_pipeline *pipe)
{
   return pipe->graphics.fs_fragcoord_vp_count == PVR_VOLCANIC_FS_VIEWPORT_XYZ_DWORDS &&
          pipe->graphics.fs_uses_z && pipe->graphics.fs_uses_depth_feedback &&
          (pipe->graphics.depth_bias_enable ||
           BITSET_TEST(pipe->graphics.dynamic_states, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE));
}

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_volcanic_pipeline,
                               base,
                               VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)

struct pvr_rt_dataset;

static inline void
pvr_volcanic_refresh_gfx_non_ubo_set_mask(struct pvr_volcanic_pipeline *pipe)
{
   uint8_t mask = 0U;
   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      const bool fs_used = pipe->graphics.fs_desc_set_used[s] &&
                           pipe->graphics.fs_non_ubo_bindings[s] != 0ULL;
      const bool vs_used = pipe->graphics.vs_uses_non_ubo_desc &&
                           pipe->graphics.vs_non_ubo_bindings[s] != 0ULL;
      if (fs_used || vs_used)
         mask |= (uint8_t)BITFIELD_BIT(s);
   }
   pipe->graphics.gfx_non_ubo_set_mask = mask;
}

struct pvr_volcanic_render_pass_attachment {
   VkFormat format;
   VkSampleCountFlagBits samples;
   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkAttachmentLoadOp stencil_load_op;
   VkAttachmentStoreOp stencil_store_op;
   VkImageLayout initial_layout;
   VkImageLayout final_layout;
   uint32_t last_subpass;
   bool is_depth_stencil;
};

#define PVR_VOLCANIC_DEFER_ATT_STAGES \
   (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)

#define PVR_VOLCANIC_DEFER_ATT_ACCESS \
   (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | \
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)

static inline bool
pvr_volcanic_deferred_render_scope_ok(VkPipelineStageFlags2 src_stages,
                                      VkAccessFlags2 src_access,
                                      VkPipelineStageFlags2 dst_stages,
                                      VkAccessFlags2 dst_access)
{
   return !(src_stages & ~(PVR_VOLCANIC_DEFER_ATT_STAGES |
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)) &&
          !(dst_stages & ~(PVR_VOLCANIC_DEFER_ATT_STAGES |
                           VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)) &&
          !(src_access & ~PVR_VOLCANIC_DEFER_ATT_ACCESS) &&
          !(dst_access & ~PVR_VOLCANIC_DEFER_ATT_ACCESS);
}

static inline bool
pvr_volcanic_color_layout_is_compatible(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_GENERAL:
      return true;
   default:
      return false;
   }
}

static inline bool
pvr_volcanic_ds_att_layout_is_compatible(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_GENERAL:
      return true;
   default:
      return false;
   }
}

struct pvr_volcanic_subpass {
   uint32_t view_mask;
   uint32_t color_attachment_count;
   uint32_t color_attachments[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   VkImageLayout color_layouts[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint32_t resolve_attachments[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint32_t depth_stencil_attachment;
   VkImageLayout ds_layout;
   uint32_t ds_resolve_attachment;
   VkImageAspectFlags ds_resolve_aspects;
   VkResolveModeFlagBits depth_mode, stencil_mode;
   uint32_t input_attachment_count;
   uint32_t input_attachments[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint32_t union_color_attachment_count;
   uint32_t union_color_attachments[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   int8_t color_to_union_slot[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   int8_t input_to_union_slot[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   bool has_onchip_ia_merge;
   bool merges_with_prev;
};

struct pvr_volcanic_render_pass {
   struct vk_object_base base;
   uint32_t attachment_count;
   VkFormat *attachment_formats;
   struct pvr_volcanic_render_pass_attachment *attachments;
   uint32_t subpass_count;
   struct pvr_volcanic_subpass *subpasses;
   VkSampleCountFlagBits max_samples;
   bool has_dependencies;
   bool has_clear_load_op;
   bool has_load_load_op;
   bool has_unabsorbable_ext_before;
   bool has_unabsorbable_ext_after;
   bool can_defer_end;
   bool geom_wait_frag;
   bool external_geom_wait_frag;
   /* Like external_geom_wait_frag, but only for draws that may access memory
    * through descriptors or pointers before rasterization.
    */
   bool external_geom_hazard_check;
   /* A dependency that doesn't name fragment work itself, but may continue one
    * that does with accesses that aren't checked per draw.
    */
   bool geom_chain_dep;
   /* PVR_VOLCANIC_LANE_* that external dependencies make wait, before and
    * after the render pass.
    */
   uint8_t lanes_before;
   uint8_t lanes_after;
   bool lanes_before_geom_safe;
   bool lanes_after_geom_safe;
   /* Opt-in draw attribution stage/access masks for external deps. */
   uint64_t da_before_src_stage;
   uint64_t da_before_dst_stage;
   uint64_t da_before_src_access;
   uint64_t da_before_dst_access;
   uint64_t da_after_src_stage;
   uint64_t da_after_dst_stage;
   uint64_t da_after_src_access;
   uint64_t da_after_dst_access;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_volcanic_render_pass,
                               base,
                               VkRenderPass,
                               VK_OBJECT_TYPE_RENDER_PASS)

struct pvr_volcanic_framebuffer {
   struct vk_object_base base;
   uint32_t width;
   uint32_t height;
   uint32_t layers;
   VkSampleCountFlagBits samples;
   bool has_depth_stencil;
   uint32_t attachment_count;
   struct pvr_image_view **attachments;
   struct pvr_rt_dataset *rt_dataset;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_volcanic_framebuffer,
                               base,
                               VkFramebuffer,
                               VK_OBJECT_TYPE_FRAMEBUFFER)

enum pvr_volcanic_cdm_bisect_mode {
   PVR_VOLCANIC_CDM_BISECT_FULL = 0,
   PVR_VOLCANIC_CDM_BISECT_TERM_ONLY,
   PVR_VOLCANIC_CDM_BISECT_TERM_FW,
   PVR_VOLCANIC_CDM_BISECT_TERM_8000,
   PVR_VOLCANIC_CDM_BISECT_SHLOAD_ONLY,
   PVR_VOLCANIC_CDM_BISECT_NOP_PDS,
   PVR_VOLCANIC_CDM_BISECT_NOP_USC,
   PVR_VOLCANIC_CDM_BISECT_NOP_USC_T6,
   PVR_VOLCANIC_CDM_BISECT_MIN_DMA_ST,
   PVR_VOLCANIC_CDM_BISECT_DUMP_VI0,
   PVR_VOLCANIC_CDM_BISECT_DUMP_VI1,
   PVR_VOLCANIC_CDM_BISECT_DUMP_VI2,
   PVR_VOLCANIC_CDM_BISECT_DUMP_VI3,
   PVR_VOLCANIC_CDM_BISECT_DUMP_CF0,
   PVR_VOLCANIC_CDM_BISECT_DUMP_CF1,
   PVR_VOLCANIC_CDM_BISECT_DUMP_SH0,
   PVR_VOLCANIC_CDM_BISECT_DUMP_CS0,
   PVR_VOLCANIC_CDM_BISECT_FULL_8000,
};

#define PVR_VOLCANIC_FRAG_ONLY_STAGES \
   (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | \
    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)

#define PVR_VOLCANIC_ALL_GRAPHICS_STAGES                  \
   (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |               \
    VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |                \
    VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |                 \
    VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |      \
    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |               \
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |             \
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |   \
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |        \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |             \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |         \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |     \
    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |                \
    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)

#define PVR_VOLCANIC_ATTACHMENT_ONLY_ACCESS               \
   (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |               \
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |              \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |       \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |      \
    VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)

static inline bool
pvr_volcanic_stages_are_frag_only(VkPipelineStageFlags2 dst_stage_mask)
{
   return dst_stage_mask != 0ULL &&
          (dst_stage_mask & ~PVR_VOLCANIC_FRAG_ONLY_STAGES) == 0ULL;
}

static inline bool
pvr_volcanic_stages_are_graphics_only(VkPipelineStageFlags2 stage_mask)
{
   return stage_mask != 0ULL &&
          (stage_mask & ~PVR_VOLCANIC_ALL_GRAPHICS_STAGES) == 0ULL;
}

static inline bool
pvr_volcanic_barrier_src_includes_frag(VkPipelineStageFlags2 src_stages)
{
   if (src_stages == VK_PIPELINE_STAGE_2_NONE ||
       src_stages == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)
      return false;

   /* GPU image clears, blits, resolves, and 3D FBCDC copies execute as 3D
    * fragment passes, so transfer source stages must also order subsequent
    * geometry and pre-pass stages after fragment completion.
    */
   const VkPipelineStageFlags2 expanded = vk_expand_src_stage_flags2(src_stages);
   return (expanded & (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_2_COPY_BIT |
                       VK_PIPELINE_STAGE_2_BLIT_BIT |
                       VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                       VK_PIPELINE_STAGE_2_CLEAR_BIT)) != 0ULL;
}

/* Whether draws can be checked one by one for accesses that a dependency from
 * fragment work covers. The accesses matter here, not the stages: a dependency
 * only makes memory visible to the accesses it names, and all shader accesses
 * except uniform buffer reads are known per pipeline. Attachments are only
 * accessed by fragment work. Compute and transfer work gets its own
 * sub-command, before which a pending check turns into a wait.
 *
 * Fail closed on vertex, index, indirect, uniform, transform feedback and
 * generic memory accesses, and if there are none, as the dependency may be
 * part of a chain.
 */
static inline bool
pvr_volcanic_access_allows_geom_hazard_check(VkAccessFlags2 dst_access)
{
   const VkAccessFlags2 allowed = PVR_VOLCANIC_ATTACHMENT_ONLY_ACCESS |
                                  VK_ACCESS_2_TRANSFER_READ_BIT |
                                  VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                  VK_ACCESS_2_SHADER_READ_BIT |
                                  VK_ACCESS_2_SHADER_WRITE_BIT |
                                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

   return dst_access != 0ULL && (dst_access & ~allowed) == 0ULL;
}

/* How geometry depends on earlier fragments because of a dependency:
 * only if it continues one that is still checked per draw,
 */
#define PVR_VOLCANIC_GEOM_DEP_CHAIN BITFIELD_BIT(0)
/* only for draws that may access memory in their shaders, */
#define PVR_VOLCANIC_GEOM_DEP_CHECK BITFIELD_BIT(1)
/* or always. */
#define PVR_VOLCANIC_GEOM_DEP_WAIT BITFIELD_BIT(2)

static inline uint8_t
pvr_volcanic_geom_dependency(VkPipelineStageFlags2 src_stages,
                             VkPipelineStageFlags2 dst_stages,
                             VkAccessFlags2 dst_access)
{
   if (dst_stages == VK_PIPELINE_STAGE_2_NONE ||
       pvr_volcanic_stages_are_frag_only(dst_stages))
      return 0U;

   const bool check = pvr_volcanic_access_allows_geom_hazard_check(dst_access);
   if (pvr_volcanic_barrier_src_includes_frag(src_stages))
      return check ? PVR_VOLCANIC_GEOM_DEP_CHECK : PVR_VOLCANIC_GEOM_DEP_WAIT;

   /* E.g. fragment to compute, then compute to indirect draw. The per-draw
    * check for the first doesn't know about the arguments.
    */
   if (check || src_stages == VK_PIPELINE_STAGE_2_NONE ||
       src_stages == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)
      return 0U;
   return PVR_VOLCANIC_GEOM_DEP_CHAIN;
}

/* Jobs of the same lane always run in order. Application dispatches and
 * graphics only wait for each other if a dependency asks for it.
 */
#define PVR_VOLCANIC_LANE_GFX BITFIELD_BIT(0)
#define PVR_VOLCANIC_LANE_COMPUTE BITFIELD_BIT(1)
#define PVR_VOLCANIC_LANE_ALL BITFIELD_MASK(2)

/* Lanes with work in these stages, or all if that isn't certain. Indirect
 * dispatches fail closed out of the async app-compute lane, so DRAW_INDIRECT
 * and ALL_GRAPHICS only apply to the graphics lane.
 */
static inline uint8_t
pvr_volcanic_stage_lanes(VkPipelineStageFlags2 stages)
{
   const VkPipelineStageFlags2 gfx =
      PVR_VOLCANIC_ALL_GRAPHICS_STAGES &
      ~VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;

   if (stages == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
      return PVR_VOLCANIC_LANE_COMPUTE;
   if (stages && !(stages & ~gfx))
      return PVR_VOLCANIC_LANE_GFX;
   return PVR_VOLCANIC_LANE_ALL;
}

/* Lanes that have to wait for the other one because of a dependency. */
static inline uint8_t
pvr_volcanic_dependency_lanes(VkPipelineStageFlags2 src_stages,
                              VkPipelineStageFlags2 dst_stages)
{
   if (src_stages == VK_PIPELINE_STAGE_2_NONE ||
       src_stages == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT ||
       dst_stages == VK_PIPELINE_STAGE_2_NONE ||
       dst_stages == VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)
      return 0U;

   const uint8_t src = pvr_volcanic_stage_lanes(src_stages);
   const uint8_t dst = pvr_volcanic_stage_lanes(dst_stages);

   return src == PVR_VOLCANIC_LANE_ALL ? dst : dst & ~src;
}

static inline void
pvr_volcanic_add_wait_lanes(uint8_t *lanes,
                            bool *gfx_geom_safe,
                            uint8_t add_lanes,
                            bool add_gfx_geom_safe)
{
   if (add_lanes & PVR_VOLCANIC_LANE_GFX) {
      if (!(*lanes & PVR_VOLCANIC_LANE_GFX))
         *gfx_geom_safe = add_gfx_geom_safe;
      else
         *gfx_geom_safe &= add_gfx_geom_safe;
   }
   *lanes |= add_lanes;
}

static inline enum pvr_volcanic_cdm_bisect_mode
pvr_volcanic_get_cdm_bisect_mode(void)
{
   const char *env = getenv("PVR_VOLCANIC_CDM_BISECT");
   if (!env || !env[0] || strcmp(env, "full") == 0)
      return PVR_VOLCANIC_CDM_BISECT_FULL;
   if (strcmp(env, "term_only") == 0)
      return PVR_VOLCANIC_CDM_BISECT_TERM_ONLY;
   if (strcmp(env, "term_fw") == 0)
      return PVR_VOLCANIC_CDM_BISECT_TERM_FW;
   if (strcmp(env, "term_8000") == 0)
      return PVR_VOLCANIC_CDM_BISECT_TERM_8000;
   if (strcmp(env, "shload_only") == 0)
      return PVR_VOLCANIC_CDM_BISECT_SHLOAD_ONLY;
   if (strcmp(env, "nop_pds") == 0)
      return PVR_VOLCANIC_CDM_BISECT_NOP_PDS;
   if (strcmp(env, "nop_usc") == 0)
      return PVR_VOLCANIC_CDM_BISECT_NOP_USC;
   if (strcmp(env, "nop_usc_t6") == 0)
      return PVR_VOLCANIC_CDM_BISECT_NOP_USC_T6;
   if (strcmp(env, "min_dma_st") == 0)
      return PVR_VOLCANIC_CDM_BISECT_MIN_DMA_ST;
   if (strcmp(env, "dump_vi0") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_VI0;
   if (strcmp(env, "dump_vi1") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_VI1;
   if (strcmp(env, "dump_vi2") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_VI2;
   if (strcmp(env, "dump_vi3") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_VI3;
   if (strcmp(env, "dump_cf0") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_CF0;
   if (strcmp(env, "dump_cf1") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_CF1;
   if (strcmp(env, "dump_sh0") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_SH0;
   if (strcmp(env, "dump_cs0") == 0)
      return PVR_VOLCANIC_CDM_BISECT_DUMP_CS0;
   if (strcmp(env, "full_8000") == 0)
      return PVR_VOLCANIC_CDM_BISECT_FULL_8000;
   return PVR_VOLCANIC_CDM_BISECT_FULL;
}

static inline const char *
pvr_volcanic_cdm_bisect_mode_name(enum pvr_volcanic_cdm_bisect_mode mode)
{
   switch (mode) {
   case PVR_VOLCANIC_CDM_BISECT_TERM_ONLY:
      return "term_only";
   case PVR_VOLCANIC_CDM_BISECT_TERM_FW:
      return "term_fw";
   case PVR_VOLCANIC_CDM_BISECT_TERM_8000:
      return "term_8000";
   case PVR_VOLCANIC_CDM_BISECT_SHLOAD_ONLY:
      return "shload_only";
   case PVR_VOLCANIC_CDM_BISECT_NOP_PDS:
      return "nop_pds";
   case PVR_VOLCANIC_CDM_BISECT_NOP_USC:
      return "nop_usc";
   case PVR_VOLCANIC_CDM_BISECT_NOP_USC_T6:
      return "nop_usc_t6";
   case PVR_VOLCANIC_CDM_BISECT_MIN_DMA_ST:
      return "min_dma_st";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_VI0:
      return "dump_vi0";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_VI1:
      return "dump_vi1";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_VI2:
      return "dump_vi2";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_VI3:
      return "dump_vi3";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_CF0:
      return "dump_cf0";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_CF1:
      return "dump_cf1";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_SH0:
      return "dump_sh0";
   case PVR_VOLCANIC_CDM_BISECT_DUMP_CS0:
      return "dump_cs0";
   case PVR_VOLCANIC_CDM_BISECT_FULL_8000:
      return "full_8000";
   case PVR_VOLCANIC_CDM_BISECT_FULL:
   default:
      return "full";
   }
}

static inline uint32_t
pvr_volcanic_get_min_vtxins(void)
{
   const char *env = getenv("PVR_VOLCANIC_MIN_VTXINS");
   if (!env || !env[0])
      return 0U;
   char *endp = NULL;
   unsigned long val = strtoul(env, &endp, 0);
   if (endp == env || *endp != '\0')
      return 0U;
   if (val > 128UL)
      val = 128UL;
   return (uint32_t)val;
}

enum pvr_volcanic_transfer_op_kind {
   PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER = 0,
   PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE,
   PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE,
   PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER,
   PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE,
   PVR_VOLCANIC_TRANSFER_OP_CLEAR_DEPTH_STENCIL_IMAGE,
   PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER,
   PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER,
   PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE,
};

enum pvr_volcanic_query_op_kind {
   PVR_VOLCANIC_QUERY_OP_WRITE_TIMESTAMP = 0,
   PVR_VOLCANIC_QUERY_OP_FLUSH_TIMESTAMPS,
   PVR_VOLCANIC_QUERY_OP_END_OCCLUSION,
   PVR_VOLCANIC_QUERY_OP_BEGIN_XFB,
   PVR_VOLCANIC_QUERY_OP_END_XFB,
   PVR_VOLCANIC_QUERY_OP_RESET_POOL,
   PVR_VOLCANIC_QUERY_OP_COPY_RESULTS,
};

struct pvr_volcanic_query_op {
   enum pvr_volcanic_query_op_kind kind;
   VkPipelineStageFlags2 stage;
   VkQueryPool query_pool;
   uint32_t first_query;
   uint32_t query_count;
   uint32_t query_stream;
   VkBuffer dst_buffer;
   VkDeviceSize dst_offset;
   VkDeviceSize stride;
   VkQueryResultFlags flags;
   bool gpu_copy_pending;
};

struct pvr_volcanic_xfb_query_slot {
   struct pvr_query_pool *pool;
   uint32_t query;
   uint64_t prims_written;
   uint64_t prims_needed;
};

struct pvr_volcanic_xfb_query_state {
   struct pvr_volcanic_xfb_query_slot streams[PVR_VOLCANIC_XFB_MAX_STREAMS];
   uint32_t active_mask;
};

struct pvr_volcanic_transfer_op {
   enum pvr_volcanic_transfer_op_kind kind;
   VkBuffer src_buffer;
   VkBuffer dst_buffer;
   VkImage src_image;
   VkImage dst_image;
   VkBufferCopy2 buffer_region;
   VkImageCopy2 image_region;
   VkBufferImageCopy2 buffer_image_region;
   VkClearColorValue clear_color;
   VkClearDepthStencilValue clear_ds;
   VkImageSubresourceRange clear_range;
   VkDeviceSize fill_offset;
   VkDeviceSize fill_size;
   uint32_t fill_data;
   VkDeviceSize update_offset;
   uint32_t update_size;
   void *update_data;
   VkImageBlit2 blit_region;
   VkFilter blit_filter;
};

struct pvr_volcanic_shmem_patch {
   uint32_t *sh_img;
   uint32_t sh_start;
   uint32_t sh_dwords;
   uint32_t doutd_chunk_limit;
   uint64_t orig_sh_addr;
   const uint32_t *pds_data_ptr;
   uint32_t burst_count;
   struct pvr_bo *csb_bo;
   uint32_t csb_kernel_dword_off;
   uint32_t sd_type;
   bool usc_common_shared;
   bool has_preamble;
   uint64_t preamble_doutu_src0;
};

#define PVR_VOLCANIC_TESS_GPU_SUBALLOCATOR_SIZE (2U * 1024U * 1024U)
#define PVR_VOLCANIC_TESS_GPU_MAX_CACHED_BO_SIZE (24ULL * 1024ULL * 1024ULL)
#define PVR_VOLCANIC_TESS_GPU_MAX_CACHED_TOTAL_BYTES (96ULL * 1024ULL * 1024ULL)
#define PVR_VOLCANIC_TESS_MAX_VERTICES 262144U
#define PVR_VOLCANIC_TESS_MAX_INDICES 1572864U
#define PVR_VOLCANIC_TESS_HW_IND_MAX_CHUNKS 12U
#define PVR_VOLCANIC_TESS_HW_IND_MAX_DRAW_BYTES (160ULL * 1024ULL * 1024ULL)
#define PVR_VOLCANIC_TESS_OVF_GUARD_MAX_DEFER 8U
#define PVR_VOLCANIC_GS_SCRATCH_SUBALLOCATOR_SIZE (4U * 1024U * 1024U)
#define PVR_VOLCANIC_GS_SCRATCH_MAX_CACHED_BO_SIZE (16ULL * 1024ULL * 1024ULL)
#define PVR_VOLCANIC_GS_SCRATCH_MAX_CACHED_TOTAL_BYTES (16ULL * 1024ULL * 1024ULL)
#define PVR_VOLCANIC_TESS_POINT_MODE_BIT BITFIELD_BIT(2)
#define PVR_VOLCANIC_TESS_GRID_BIT BITFIELD_BIT(4)
#define PVR_VOLCANIC_TESS_COUNT_ONLY_BIT BITFIELD_BIT(5)
#define PVR_VOLCANIC_TESS_KICK_TRIANGLES (2U * 1024U * 1024U)

struct pvr_volcanic_tess_limits {
   uint32_t vertices;
   uint32_t indices;
};

/* Exact worst-case per-patch output counts across all Vulkan tessellation
 * spacings (equal, fractional_odd, fractional_even) and factors in [1, 64].
 */
static inline void
pvr_volcanic_tess_max_per_patch(uint32_t domain,
                                bool point_mode,
                                uint32_t *max_vtx_out,
                                uint32_t *max_idx_out)
{
   uint32_t max_vtx;
   uint32_t max_idx;
   if (domain == 0U) {
      max_vtx = 3169U;
      max_idx = 18432U;
   } else if (domain == 1U) {
      max_vtx = 4225U;
      max_idx = 24576U;
   } else {
      max_vtx = 4160U;
      max_idx = 8192U;
   }
   *max_vtx_out = max_vtx;
   *max_idx_out = point_mode ? 0U : max_idx;
}

static inline void
pvr_volcanic_tess_tri_counts(uint32_t n012,
                             uint32_t nin,
                             bool in_odd,
                             uint32_t *vtx_out,
                             uint32_t *idx_out)
{
   const int32_t n_in = (int32_t)nin;
   const int32_t interior_rings = (n_in >> 1) - 1;
   const int32_t even = in_odd ? 0 : 1;
   const int32_t outer_sum = (int32_t)(n012 * 3U);
   const int32_t num_pts =
      outer_sum - 3 + 3 * (interior_rings * (interior_rings + even)) + even;
   const int32_t num_rings = (n_in + 1) >> 1;
   const int32_t rings18 = num_rings * 18;
   const int32_t num_idx =
      ((rings18 - 27) * n_in) + (3 * outer_sum) -
      (rings18 * (num_rings - 1)) + (in_odd ? 3 : 0);
   *vtx_out = (uint32_t)MAX2(num_pts, 0);
   *idx_out = (uint32_t)MAX2(num_idx, 0);
}

static inline void
pvr_volcanic_tess_quad_counts(uint32_t n_outer,
                              uint32_t niu,
                              uint32_t niv,
                              bool in_odd_u,
                              bool in_odd_v,
                              uint32_t *vtx_out,
                              uint32_t *idx_out)
{
   const int32_t outer_pts = (int32_t)(n_outer * 4U);
   const int32_t n_iu = (int32_t)niu;
   const int32_t n_iv = (int32_t)niv;
   const int32_t num_pts = outer_pts - 4 + (n_iu - 2) * (n_iv - 2);
   const int32_t rows_u = (n_iu + 1) >> 1;
   const int32_t rows_v = (n_iv + 1) >> 1;
   const int32_t num_rings = MIN2(rows_u, rows_v);
   const int32_t inner_pts = n_iu + n_iv;
   int32_t num_idx = (outer_pts * 3) + (12 * num_rings * inner_pts) -
                     (inner_pts * 18) - (24 * num_rings * (num_rings - 1));
   const bool u_major = n_iu > n_iv;
   const int32_t maj_n = u_major ? n_iu : n_iv;
   const int32_t min_n = u_major ? n_iv : n_iu;
   const bool maj_odd = u_major ? in_odd_u : in_odd_v;
   const bool min_odd = u_major ? in_odd_v : in_odd_u;
   if (min_odd) {
      num_idx += 12 * ((maj_n >> 1) - (min_n >> 1));
      num_idx += maj_odd ? 6 : 12;
   }
   *vtx_out = (uint32_t)MAX2(num_pts, 0);
   *idx_out = (uint32_t)MAX2(num_idx, 0);
}

/* Sound upper bound on per-patch vertex/index output counts when every active
 * outer and inner tessellation factor is proven to be NaN, <= 0, or <= max_level.
 */
static inline void
pvr_volcanic_tess_max_per_patch_level(uint32_t domain,
                                      uint32_t spacing,
                                      bool point_mode,
                                      uint32_t max_level,
                                      uint32_t *max_vtx_out,
                                      uint32_t *max_idx_out)
{
   if (spacing > 2U) {
      pvr_volcanic_tess_max_per_patch(domain, point_mode, max_vtx_out, max_idx_out);
      return;
   }
   if (max_level == 0U || max_level > 64U)
      max_level = 64U;

   uint32_t max_n;
   if (spacing == 0U) {
      max_n = max_level + 1U;
   } else if (spacing == 1U) {
      const uint32_t ul = MIN2(max_level, 63U);
      max_n = ((ul >> 1) + 1U) * 2U;
   } else {
      const uint32_t ul = MAX2(max_level, 2U);
      max_n = (((ul + 1U) >> 1) * 2U) + 1U;
   }

   if (domain == 2U) {
      *max_vtx_out = max_level * max_n;
      *max_idx_out = point_mode ? 0U : (max_level * (max_n - 1U) * 2U);
      return;
   }

   uint32_t c_n[2];
   bool c_odd[2];
   uint32_t n_cands = 0U;
   if (spacing == 0U) {
      const uint32_t even_k = (max_level & 1U) == 0U ? max_level : (max_level - 1U);
      c_n[n_cands] = MAX2(3U, even_k + 1U);
      c_odd[n_cands] = false;
      n_cands++;
      if (max_level >= 3U) {
         const uint32_t odd_k = (max_level & 1U) == 1U ? max_level : (max_level - 1U);
         c_n[n_cands] = MAX2(4U, odd_k + 1U);
         c_odd[n_cands] = true;
         n_cands++;
      }
   } else if (spacing == 1U) {
      c_n[0] = MAX2(4U, max_n);
      c_odd[0] = true;
      n_cands = 1U;
   } else {
      c_n[0] = MAX2(3U, max_n);
      c_odd[0] = false;
      n_cands = 1U;
   }

   if (domain == 0U) {
      uint32_t best_v = 3U, best_i = 3U;
      for (uint32_t a = 0U; a < n_cands; a++) {
         uint32_t v = 0U, idx = 0U;
         pvr_volcanic_tess_tri_counts(max_n, c_n[a], c_odd[a], &v, &idx);
         best_v = MAX2(best_v, v);
         best_i = MAX2(best_i, idx);
      }
      *max_vtx_out = best_v;
      *max_idx_out = point_mode ? 0U : best_i;
   } else {
      uint32_t best_v = 4U, best_i = 6U;
      for (uint32_t a = 0U; a < n_cands; a++) {
         for (uint32_t b = 0U; b < n_cands; b++) {
            uint32_t v = 0U, idx = 0U;
            pvr_volcanic_tess_quad_counts(max_n, c_n[a], c_n[b],
                                          c_odd[a], c_odd[b], &v, &idx);
            best_v = MAX2(best_v, v);
            best_i = MAX2(best_i, idx);
         }
      }
      *max_vtx_out = best_v;
      *max_idx_out = point_mode ? 0U : best_i;
   }
}

static inline uint32_t
pvr_volcanic_tess_idx_cap(uint32_t vtx_cap)
{
   return (uint32_t)MIN2((uint64_t)PVR_VOLCANIC_TESS_MAX_INDICES,
                         (uint64_t)vtx_cap * 6ULL);
}

static inline struct pvr_volcanic_tess_limits
pvr_volcanic_tess_limits(uint32_t patches, uint32_t stride, uint32_t level,
                         bool points)
{
   /* Unknown factors: cover a full 16x16 quad per patch, and always
    * accommodate at least one maximum-size patch for overflow replay.
    * Quad tessellation emits up to 6 indices per vertex (6:1 ratio).
    */
   const uint64_t n = level ? level : 16U;
   const uint64_t vertices = patches * (n + 1) * (n + 1);
   const uint64_t indices = patches * 6ULL * n * n;
   const uint32_t cap =
      MAX2(4225U, MIN2(PVR_VOLCANIC_TESS_MAX_VERTICES,
                       (16U << 20) / MAX2(stride, 16U)));
   const uint32_t idx_cap = pvr_volcanic_tess_idx_cap(cap);
   return (struct pvr_volcanic_tess_limits){
      .vertices = MIN2(MAX2(vertices, 4225U), cap),
      .indices = points ? 0 : MIN2(MAX2(indices, 24576U), idx_cap),
   };
}

struct pvr_volcanic_tess_reset {
   void *draw_cmd_map;
   uint32_t patch_count;
};

#define PVR_VOLCANIC_EOT_USC_MAX_DW 1024U
#define PVR_VOLCANIC_BGND_USC_MAX_DW 2048U

enum pvr_volcanic_spec_load_mode {
   PVR_VOLCANIC_SPEC_LOAD_UNSET = 0,
   PVR_VOLCANIC_SPEC_LOAD_DEPTH_MIN,
   PVR_VOLCANIC_SPEC_LOAD_DEPTH_MAX,
   PVR_VOLCANIC_SPEC_LOAD_LEQUAL_OPAQUE,
   PVR_VOLCANIC_SPEC_LOAD_GEQUAL_OPAQUE,
   PVR_VOLCANIC_SPEC_LOAD_ALWAYS_OPAQUE,
   PVR_VOLCANIC_SPEC_LOAD_BLOCKED,
};

enum pvr_volcanic_write_src_bit {
   PVR_VOLCANIC_WRITE_SRC_VS         = BITFIELD_BIT(0),
   PVR_VOLCANIC_WRITE_SRC_PRE_RASTER = BITFIELD_BIT(1),
   PVR_VOLCANIC_WRITE_SRC_FS         = BITFIELD_BIT(2),
   PVR_VOLCANIC_WRITE_SRC_XFB        = BITFIELD_BIT(3),
   PVR_VOLCANIC_WRITE_SRC_UNKNOWN    = BITFIELD_BIT(4),
};

struct pvr_volcanic_sub_cmd {
   struct list_head link;
   struct pvr_csb control_stream;
   struct util_dynarray shmem_patches;
   struct util_dynarray transfer_ops;
   struct util_dynarray indirect_draws;
   struct util_dynarray query_ops;
   struct util_dynarray pre_timestamp_ops;
   struct util_dynarray post_timestamp_ops;
   struct util_dynarray tess_resets;
   /* Deduplicated list of imported BOs written by this sub-command. */
   struct util_dynarray written_imported_bos;
   struct util_dynarray gs_compact_ops;
   struct util_dynarray tess_batch_ops;

   size_t global_shmem_size;
   pvr_dev_addr_t vis_test_base;
   uint64_t tess_triangles;
   /* Volcanic graphics DCE / PPP / PBE / ISP & render-pass state tracking */
   struct pvr_rt_dataset *rt_dataset;
   pvr_dev_addr_t scissor_base;
   pvr_dev_addr_t dbias_base;
   pvr_dev_addr_t dce_handle_addr;
   const void *dce_handle_map;
   pvr_dev_addr_t dce_resident_desc_addr;
   const void *dce_resident_desc_map;
   pvr_dev_addr_t dce_abort_handle_addr;
   struct pvr_volcanic_sub_cmd *next_view;
   pvr_dev_addr_t bgnd_tex_state_addr;
   uint64_t last_ps_entry_va;
   uint64_t prev_ps_entry_va;
   /* Pre-pass compute sub-command for compute-lowered GS draws in this pass. */
   struct pvr_volcanic_sub_cmd *gs_pre_compute_sub_cmd;

   enum pvr_sub_cmd_type type;
   uint32_t dispatch_count;
   uint32_t num_shared_regs;
   /* Number of dispatches before the first API barrier. */
   uint32_t barrier_dispatch_count;
   uint32_t tess_grid_vbos;
   uint32_t indirect_cs_end;
   uint32_t spec_rej_rec_mask;
   uint32_t dce_handle_count;
   uint32_t fb_width;
   uint32_t fb_height;
   VkRect2D render_area;
   VkSampleCountFlagBits samples;
   uint32_t layers;
   uint32_t view_index;
   uint32_t pout_dwords;
   uint32_t max_fs_shared_dwords;
   uint32_t usc_pixel_output_ctrl;
   uint32_t color_clear_mask;
   uint32_t color_load_mask;
   uint32_t color_store_mask;
   VkFormat ds_format;
   uint32_t clear_value_count;
   uint32_t isp_ctl;
   uint32_t isp_xtp_pipe_enable;
   uint32_t eot_pds_data_offset;
   uint32_t eot_usc_dwords;
   uint32_t bgnd_usc_dwords;
   /* Copy between this FBCDC image and its storage shadow, or 0. Skipped if, when
    * the command buffer is submitted, the image is gone or never had a storage
    * descriptor: then no shader can store to it.
    */
   uint32_t fbcdc_storage_id;
   uint32_t global_shmem_active_stride;

   uint16_t load_tile_clip_align_x;
   uint16_t load_tile_clip_align_y;

   /* Set by API barriers, shaders with barriers and transfer dispatches. */
   bool uses_barrier;
   /* Set by API barriers only, unlike barriers within a workgroup. */
   bool has_api_barrier;
   /* PVR_VOLCANIC_LANE_* that wait for all work before this sub-command. */
   uint8_t wait_lanes;
   /* True only when every dependency that added PVR_VOLCANIC_LANE_GFX to
    * wait_lanes was proven not to order prior fragments/3D transfers into
    * geometry/pre-pass stages (or is tracked by geom_wait_frag / draw checks).
    */
   bool wait_gfx_geom_safe;
   bool copy_to_copy_barrier;
   bool copy_barrier_overflow;
   uint8_t copy_barrier_count;
   /* A barrier made shader writes visible to copies. Only a dispatch that
    * uses nothing but buffers may still join the job.
    */
   bool copy_release_pending;
   bool uses_global_shmem;
   bool simultaneous_use;
   bool last_was_fence;
   bool barrier_pending;
   bool has_compute_dispatch;
   bool has_transfer_dispatch;
   bool has_internal_transfer_dispatch;
   bool uses_texels;
   bool copied_to_shader_image;
   /* Debug modes of the GPU 3D copy: wait for the queue on the CPU. */
   bool wait_idle_before;
   bool wait_idle_after;
   bool has_storage_image_write;
   bool written_images_overflow;
   uint8_t written_image_count;
   bool cdm_terminated;
   bool has_xfb_writes;
   bool has_mem_write;
   uint8_t write_src_mask;
   uint8_t color_written_mask;
   bool has_mid_rp_barrier;
   bool serial_indirect;
   bool spec_tess_hw_ind;
   bool spec_tess_pass_abort_guarded;
   uint8_t spec_load_replay_mode;
   uint8_t spec_stencil_write_mask;
   uint8_t spec_stencil_read_mask;
   bool has_resolve_attachment;
   bool has_active_draw_bbox;
   bool load_tile_clip_uncertain;
   bool depth_clear;
   bool stencil_clear;
   bool depth_load;
   bool depth_store;
   bool depth_dont_care;
   bool stencil_load;
   bool stencil_store;
   bool stencil_dont_care;
   bool has_depth_buffer;
   bool has_stencil_buffer;
   bool zls_configured;
   bool zls_packed_ds;
   bool zls_has_depth;
   bool zls_has_stencil;
   bool any_draw_reads_depth;
   bool any_draw_writes_depth;
   bool any_draw_reads_stencil;
   bool any_draw_writes_stencil;
   bool has_inline_clear;
   bool disable_pixel_merging;
   bool geom_wait_frag;
   bool geom_wait_frag_defer_to_queue;
   bool check_geom_hazard;
   bool is_gs_pre_compute;
   bool has_indirect_dispatch;
   bool has_app_indirect_draw;
   bool frag_writes_recorded;
   bool frag_writes_unknown;
   uint8_t frag_writes_count;
   bool vs_read_unknown;
   uint8_t vs_read_count;
   bool gfx_read_unknown;
   uint8_t gfx_read_count;
   bool hw_color_clear_active;
   bool needs_bgnd_color_clear;
   /* The kick writes an imported/exported BO (attachment or CDM destination). */
   bool writes_external_bo;
   /* The kick writes an imported BO (implicit-sync AHB/dma-buf). */
   bool writes_imported_bo;
   /* Set if written_imported_bos overflowed or failed to allocate. */
   bool imp_sync_fallback;
   uint8_t fbcdc_storage_flags;
   bool fbcdc_storage_skip;
   bool has_fused_fbcdc_recompress;
   bool gs_prev_may_alias_mem;
   bool cdm_batch_independent;
   /* Hot draw-loop control fields kept right before the unzeroed suffix so
    * clean-gen / draw_mru checks share contiguous cache lines with
    * last_clean_* and last_vs_* immediately below.
    */
   uint32_t draw_count;
   uint32_t last_ppp_count;
   uint32_t last_sc_vp_count;
   uint32_t last_sample_mask;
   uint32_t last_clean_draw_gen;
   uint32_t ppp_state_count;
   uint32_t scissor_emit_count;
   bool last_ppp_valid;
   bool last_dce_sc_valid;
   bool last_db_enable;
   bool last_vs_sh_valid;
   bool last_vs_qws_valid;
   bool last_ppp_cache_valid;
   bool last_clean_sc_fast_ok;

   /* Cold scratch arrays and strictly guarded/conditionally initialized fields
    * kept past last_clean_vbo_gen so alloc_sub_cmd() only zeroes the prefix
    * above. Hot guarded draw-state fields (last_clean_*, last_vs_*, last_ppp_*)
    * sit first for tight L1d cache-line locality on every draw.
    */
   uint32_t last_clean_vbo_gen;
   uint32_t last_clean_occ_query;
   const struct pvr_volcanic_pipeline *last_clean_pipe;
   const struct pvr_query_pool *last_clean_occ_pool;
   uint32_t last_clean_desc_mask;
   uint32_t last_clean_max_safe_vtx_offset;
   int64_t last_clean_raw_vtx_offset;
   uint32_t last_clean_raw_first_instance;
   uint32_t last_clean_instance;
   uint32_t last_clean_draw_id;
   uint32_t last_clean_topology;
   bool last_clean_has_safe_vtx_range;
   bool last_clean_ignore_first_instance;
   bool last_clean_has_draw_id;
   bool last_clean_primitive_restart;
   bool last_clean_generate_prim_id;
   bool last_clean_is_tri;
   bool last_clean_rasterizer_discard;
   bool last_clean_cull_all_tris;
   uint8_t last_clean_rc_idx;
   bool last_clean_rc_32x32;
   uint32_t last_clean_rc_delta_hdr;
   uint32_t last_clean_fb_w;
   uint32_t last_clean_fb_h;
   uint16_t last_clean_vp_min_x;
   uint16_t last_clean_vp_max_x;
   uint16_t last_clean_vp_min_y;
   uint16_t last_clean_vp_max_y;
   uint16_t last_clean_rc_full_r;
   uint16_t last_clean_rc_full_b;
   uint16_t last_clean_rc_left;
   uint16_t last_clean_rc_right;
   uint16_t last_clean_rc_top;
   uint16_t last_clean_rc_bottom;
   VkRect2D last_clean_area;
   const struct pvr_descriptor_set *last_clean_desc_sets[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t last_clean_desc_gens[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t last_clean_dyn_offset_gens[PVR_MAX_DESCRIPTOR_SETS];

   /* Guarded by last_vs_qws_valid. */
   uint64_t last_vs_qws[3];
   const struct pvr_volcanic_pipeline *last_vs_pipe;
   uint32_t last_vs_vtxins;
   uint32_t last_vs_vtxouts;
   uint32_t last_vs_flat_vertex;
   uint32_t last_vs_pds_data_size;
   uint32_t last_vs_pds_temp_size;
   uint64_t last_vs_pds_code_addr;
   uint64_t last_vs_pds_data_addr;

   /* Guarded by last_vs_sh_valid. */
   uint64_t last_vs_sh_qws[3];
   const struct pvr_volcanic_pipeline *last_vs_sh_pipe;
   uint64_t last_vs_sh_code;
   uint64_t last_vs_sh_data;
   uint32_t last_vs_sh_data_dw;

   /* Guarded by last_ppp_count / last_ppp_valid / last_ppp_cache_valid. */
   uint64_t last_ps_entry[2];
   uint64_t prev_ps_entry[2];
   uint32_t last_fs_pds_blob[9];
   bool last_ppp_has_ds;
   bool last_ppp_has_fs_pds;
   uint8_t last_ppp_pds_idx;
   uint32_t last_ppp_delta_hdr;
   const struct pvr_volcanic_pipeline *last_ppp_pipe;
   const struct pvr_query_pool *last_ppp_occ_pool;
   uint32_t last_ppp_occ_query;
   uint32_t last_ppp_fb_w;
   uint32_t last_ppp_fb_h;
   uint32_t last_ppp_gs_viewport;
   uint64_t last_ppp_fs_pds_blob_off;
   uint64_t last_ppp_fs_tex_pds_code;
   uint64_t last_ppp_fs_tex_pds_data;
   uint32_t last_ppp_fs_tex_pds_dw;
   uint64_t last_ppp_fs_coeff_off;
   uint32_t last_ppp_fs_usc_bytes;

   /* Guarded by last_db_enable. */
   float last_db_const;
   float last_db_slope;
   float last_db_clamp;

   /* Guarded by has_active_draw_bbox. */
   uint16_t draw_bbox_min_x;
   uint16_t draw_bbox_min_y;
   uint16_t draw_bbox_max_x;
   uint16_t draw_bbox_max_y;

   /* Guarded by depth_clear / stencil_clear. */
   VkClearDepthStencilValue ds_clear_value;

   /* Guarded by zls_configured / zls_has_depth / zls_has_stencil. */
   uint64_t isp_zlsctl;
   uint64_t zls_words[3];
   uint64_t pr_isp_zlsctl;
   pvr_dev_addr_t zls_ds_addr;
   uint32_t zls_array_pitch;
   pvr_dev_addr_t sls_ds_addr;
   uint32_t sls_array_pitch;
   pvr_dev_addr_t isp_zload_store_base;
   pvr_dev_addr_t isp_stencil_load_store_base;
   uint32_t zls_stride;
   uint32_t sls_stride;

   /* Unconditionally written by pvr_volcanic_setup_render_pass_pbe_isp(). */
   uint64_t pds_bgnd[3];
   uint64_t pds_pr_bgnd[3];

   /* Kick profiler fields: zeroed in alloc_sub_cmd() when kick_prof/draw_attr/prof_split_hash active. */
   uint32_t prof_geom_hash[2];
   uint32_t prof_frag_hash[2];
   uint32_t prof_origins;
   uint64_t prof_xfer_bytes;
   uint32_t prof_xfer_w;
   uint32_t prof_xfer_h;
   uint32_t prof_part;
   uint32_t prof_part_hash;
   bool prof_tess;
   bool prof_started;

   /* Opt-in draw/dispatch/barrier attribution: initialized in alloc_sub_cmd() when draw_attr != NULL. */
   uint32_t da_sub_id;
   uint8_t da_kick_reason;
   bool da_has_shader_barrier;
   uint32_t da_wait_reasons;
   uint64_t da_wait_src_stage;
   uint64_t da_wait_dst_stage;
   uint64_t da_wait_src_access;
   uint64_t da_wait_dst_access;

   /* Volcanic event tracking: initialized in alloc_sub_cmd() when type == PVR_SUB_CMD_TYPE_EVENT. */
   enum pvr_event_type event_type;
   struct pvr_event *event;
   struct pvr_event **wait_events;
   uint32_t wait_event_count;

   uint64_t written_image_addrs[8];
   uint64_t written_image_ends[8];

   VkFormat color_formats[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   VkClearValue clear_values[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint32_t pbe_state_words[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS][3];
   uint64_t pbe_reg_words[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS][3];
   uint32_t usc_clear_register[8];
   uint32_t bgnd_pds_blob[9];
   uint64_t pr_zls_words[3];
   uint32_t eot_usc_words[PVR_VOLCANIC_EOT_USC_MAX_DW];
   uint32_t bgnd_usc_words[PVR_VOLCANIC_BGND_USC_MAX_DW];
   uint32_t last_ppp_words[PVR_VOLCANIC_MAX_PPP_DWORDS];
   uint64_t last_sc_rects[PVR_VOLCANIC_MAX_VIEWPORTS];
   uint64_t last_vp_rects[PVR_VOLCANIC_MAX_VIEWPORTS];
   uint64_t frag_writes_addrs[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES];
   uint64_t frag_writes_ends[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES];
   uint64_t vs_read_addrs[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES];
   uint64_t vs_read_ends[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES];
   uint64_t gfx_read_addrs[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES];
   uint64_t gfx_read_ends[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES];
   uint64_t copy_barrier_addrs[8];
   uint64_t copy_barrier_ends[8];
};

struct pvr_volcanic_vertex_binding_state {
   pvr_dev_addr_t dev_addr;
   VkDeviceSize size;
   uint32_t stride;
   bool valid;
};

static inline bool
pvr_volcanic_patch_vertex_span(const struct pvr_volcanic_vertex_span *span,
                               const struct pvr_volcanic_vertex_binding_state *bindings,
                               uint32_t mask,
                               int64_t vertex,
                               struct pvr_volcanic_compute_pds_prog *prog)
{
   if (!span->bytes || !(mask & BITFIELD_BIT(span->binding)) ||
       vertex < 0 || vertex > UINT32_MAX)
      return false;

   const struct pvr_volcanic_vertex_binding_state *vb = &bindings[span->binding];
   /* For one DDMAD, data[1] is the stride and data[2:3] the address.
    * Two 32-bit factors plus a 32-bit offset fit in uint64_t. If even
    * part of the span is outside the binding, resolve each input as usual.
    */
   const uint64_t offset = (uint64_t)vertex * span->data[1] + span->offset;
   if (!vb->valid || !vb->dev_addr.addr || offset > vb->size ||
       span->bytes > vb->size - offset)
      return false;

   const uint64_t addr = vb->dev_addr.addr + offset;
   memcpy(prog->data, span->data, sizeof(span->data));
   memcpy(prog->code, span->code, sizeof(span->code));
   prog->data[2] = (uint32_t)addr;
   prog->data[3] = addr >> 32;
   prog->data_size_dw = ARRAY_SIZE(span->data);
   prog->code_size_dw = ARRAY_SIZE(span->code);
   prog->temps_used = 2;
   return true;
}

struct pvr_volcanic_deferred_rt {
   struct list_head link;
   struct pvr_rt_dataset *rt_dataset;
};

struct pvr_volcanic_upload_chunk {
   struct pvr_suballoc_bo *bo;
   void *map_base;
   uint32_t bo_size;
   uint32_t next_offset;
};

struct pvr_volcanic_xfb_binding {
   struct pvr_buffer *buffer;
   VkDeviceSize offset;
   VkDeviceSize size;
};

/* Each binding has a 64-bit buffer address, vertex limit and starting byte
 * offset. Indexed draws, strips and fans also use a table address and mask.
 */
#define PVR_VOLCANIC_XFB_MAP_SH (4 * PVR_XFB_MAX_BUFFERS)
#define PVR_VOLCANIC_XFB_SH_COUNT (PVR_VOLCANIC_XFB_MAP_SH + 3)

struct pvr_volcanic_draw_state {
   struct pvr_query_pool *occlusion_pool;
   uint32_t occlusion_query;
   const struct pvr_volcanic_pipeline *gfx_pipeline;
   const struct pvr_volcanic_framebuffer *framebuffer;
   const struct pvr_descriptor_set *gfx_desc_sets[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t gfx_dynamic_offsets[PVR_MAX_DESCRIPTOR_SETS][PVR_MAX_DYNAMIC_BUFFERS];
   struct pvr_buffer *index_buffer;
   VkDeviceSize index_buffer_offset;
   pvr_dev_addr_t index_buffer_va;
   VkDeviceSize index_buffer_size;
   uint32_t index_type;
   struct pvr_volcanic_vertex_binding_state
      vertex_bindings[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
   uint32_t vertex_bindings_mask;
   uint32_t vertex_bindings_gen;
   uint8_t push_constants[PVR_MAX_PUSH_CONSTANTS_SIZE];
   uint32_t push_constants_size;
   uint32_t vs_push_const_gen;
   uint32_t fs_push_const_gen;
   uint64_t vs_pc_stale_mask;
   uint64_t fs_pc_stale_mask;
   uint32_t dyn_offset_gen[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t gs_out_vbo_va;
   uint32_t gs_viewport;
   uint64_t tess_patch_buf_va; /* Second VA for the fused TES vertex shader. */
   bool is_tess_ibo;
   void *tess_ibo_map;
};

struct pvr_volcanic_attachment_state {
   const struct pvr_image_view *view;
   VkClearValue clear;
   uint32_t used_views;
};

#define PVR_VOLCANIC_TEX_STATE_CACHE_WAYS 4U
#define PVR_VOLCANIC_TEX_STATE_CACHE_SIZE 512U
#define PVR_VOLCANIC_TEX_STATE_CACHE_BUCKETS \
   (PVR_VOLCANIC_TEX_STATE_CACHE_SIZE / PVR_VOLCANIC_TEX_STATE_CACHE_WAYS)

static_assert((PVR_VOLCANIC_TEX_STATE_CACHE_WAYS &
               (PVR_VOLCANIC_TEX_STATE_CACHE_WAYS - 1U)) == 0U,
              "tex_state_cache ways must be a power of two");
static_assert((PVR_VOLCANIC_TEX_STATE_CACHE_BUCKETS &
               (PVR_VOLCANIC_TEX_STATE_CACHE_BUCKETS - 1U)) == 0U,
              "tex_state_cache buckets must be a power of two");

struct pvr_volcanic_tex_state_cache_entry {
   uint32_t valid_gen;
   uint64_t words[6];
   uint32_t size;
   uint32_t base_idx;
};

struct pvr_volcanic_combined_cache_entry {
   struct pvr_combined_image_sampler_descriptor desc;
   uint32_t valid_gen;
   uint32_t image_idx;
   uint32_t gather_idx;
};

#define PVR_VOLCANIC_COMBINED_CACHE_BITS 7U
#define PVR_VOLCANIC_COMBINED_CACHE_WAYS 4U
#define PVR_VOLCANIC_COMBINED_CACHE_BUCKETS \
   (1U << PVR_VOLCANIC_COMBINED_CACHE_BITS)
#define PVR_VOLCANIC_COMBINED_CACHE_SIZE \
   (PVR_VOLCANIC_COMBINED_CACHE_BUCKETS * PVR_VOLCANIC_COMBINED_CACHE_WAYS)

static_assert((PVR_VOLCANIC_COMBINED_CACHE_WAYS &
               (PVR_VOLCANIC_COMBINED_CACHE_WAYS - 1U)) == 0U,
              "combined_cache ways must be a power of two");

struct pvr_volcanic_combined_cache {
   struct pvr_volcanic_combined_cache_entry
      entries[PVR_VOLCANIC_COMBINED_CACHE_SIZE];
   uint32_t next;
};

static inline uint64_t
pvr_volcanic_mix64(uint64_t h)
{
   h ^= h >> 30;
   h *= UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 27;
   h *= UINT64_C(0x94d049bb133111eb);
   return h ^ (h >> 31);
}

static inline uint64_t
pvr_volcanic_tex_state_cache_hash(const uint64_t *words, uint32_t size)
{
   uint64_t h = (uint64_t)size * UINT64_C(0x9e3779b97f4a7c15);
   const uint32_t nq = size / 8U;
   for (uint32_t i = 0U; i < nq; i++) {
      h ^= words[i] + (uint64_t)(i + 1U) * UINT64_C(0x9e3779b97f4a7c15);
      h *= UINT64_C(0xbf58476d1ce4e5b9);
   }
   return pvr_volcanic_mix64(h);
}

/* Return the replacement slot on a miss, preferring an invalid way before
 * round-robin eviction. Exact size and bytes distinguish 16B gather/default
 * samplers, 32B image/texel descriptors, and 48B combined TPU states.
 */
static inline bool
pvr_volcanic_tex_state_cache_lookup(
   struct pvr_volcanic_tex_state_cache_entry *entries,
   uint32_t *next,
   uint32_t gen,
   const uint64_t *words,
   uint32_t size,
   struct pvr_volcanic_tex_state_cache_entry **slot)
{
   const uint64_t h = pvr_volcanic_tex_state_cache_hash(words, size);
   const uint32_t bucket =
      (uint32_t)h & (PVR_VOLCANIC_TEX_STATE_CACHE_BUCKETS - 1U);
   const uint32_t base = bucket * PVR_VOLCANIC_TEX_STATE_CACHE_WAYS;
   struct pvr_volcanic_tex_state_cache_entry *free_slot = NULL;
   for (uint32_t w = 0U; w < PVR_VOLCANIC_TEX_STATE_CACHE_WAYS; w++) {
      struct pvr_volcanic_tex_state_cache_entry *cand = &entries[base + w];
      if (gen && cand->valid_gen == gen && cand->size == size &&
          memcmp(cand->words, words, size) == 0) {
         *slot = cand;
         return true;
      }
      if (!free_slot && (!gen || cand->valid_gen != gen))
         free_slot = cand;
   }
   if (free_slot) {
      *slot = free_slot;
   } else {
      *slot = &entries[base + ((*next)++ &
                               (PVR_VOLCANIC_TEX_STATE_CACHE_WAYS - 1U))];
   }
   return false;
}

/* Return the replacement slot on a miss, preferring an invalid way before
 * round-robin eviction. Every byte of the descriptor (image, sampler,
 * metadata, and gather state) participates in hashing and equality.
 */
static inline bool pvr_volcanic_combined_cache_lookup(
   struct pvr_volcanic_combined_cache *cache,
   uint32_t gen,
   const struct pvr_combined_image_sampler_descriptor *desc,
   struct pvr_volcanic_combined_cache_entry **slot)
{
   uint64_t words[sizeof(*desc) / sizeof(uint64_t)];
   static_assert(sizeof(*desc) == sizeof(words),
                 "combined descriptor must be a multiple of 8 bytes");
   memcpy(words, desc, sizeof(words));
   const uint64_t h = pvr_volcanic_tex_state_cache_hash(words, sizeof(words));
   const uint32_t bucket =
      (uint32_t)h & (PVR_VOLCANIC_COMBINED_CACHE_BUCKETS - 1U);
   const uint32_t base = bucket * PVR_VOLCANIC_COMBINED_CACHE_WAYS;
   struct pvr_volcanic_combined_cache_entry *free_slot = NULL;
   for (uint32_t w = 0U; w < PVR_VOLCANIC_COMBINED_CACHE_WAYS; w++) {
      struct pvr_volcanic_combined_cache_entry *cand =
         &cache->entries[base + w];
      if (gen && cand->valid_gen == gen &&
          memcmp(&cand->desc, desc, sizeof(*desc)) == 0) {
         *slot = cand;
         return true;
      }
      if (!free_slot && (!gen || cand->valid_gen != gen))
         free_slot = cand;
   }
   if (free_slot) {
      *slot = free_slot;
   } else {
      *slot = &cache->entries[base + (cache->next++ &
                                      (PVR_VOLCANIC_COMBINED_CACHE_WAYS - 1U))];
   }
   return false;
}

struct pvr_volcanic_stage_sh_cache {
   const pco_gfx_ubo_sh *ubo_sh;
   uint32_t valid_gen;
   uint32_t total_dw;
   uint64_t hash;
   uint32_t *words;
   uint32_t words_cap;
   uint32_t data_dw;
   uint64_t tmpl_static_gen;
   pvr_dev_addr_t code_off;
   pvr_dev_addr_t data_off;
};

struct pvr_volcanic_dyn_sh_patch {
   struct pvr_buffer_descriptor desc; /* Without the dynamic offset. */
   uint32_t dst_dw;
   uint8_t set_idx;
   uint8_t dyn_idx;
   bool active;
};

#define PVR_VOLCANIC_TMPL_FAST_DYN_MAX 4U

struct pvr_volcanic_stage_desc_template {
   uint32_t valid_gen;
   uint32_t push_gen;
   uint32_t code_offset;
   uint32_t data_offset;
   uint32_t data_dw;
   uint32_t total_dw;
   const struct pvr_volcanic_pipeline *pipe;
   const struct pvr_descriptor_set *sets[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t set_gens[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t dyn_gens[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t dyn_offsets[PVR_VOLCANIC_TMPL_FAST_DYN_MAX];
   uint32_t front_face_op;
   uint32_t fs_meta;
   VkViewport viewport;
   float blend_consts[4];
   uint32_t dyn_patch_count;
   uint32_t dyn_patches_cap;
   struct pvr_volcanic_dyn_sh_patch *dyn_patches;
   uint32_t *words;
   uint32_t words_cap;
   uint8_t used_mask;
   uint8_t check_gen_mask;
   uint8_t dyn_set_mask;
   bool xfb_active : 1;
   bool dyn_patches_sorted_valid : 1;
   bool dyn_offsets_valid : 1;
   bool fast_mru_ok : 1;
   bool pipe_has_xfb : 1;
   uint64_t static_gen;
   uint64_t scratch_addr;
   uint64_t spill_addr;
   uint64_t sg_shmem_addr;
   uint32_t scratch_stride;
   uint32_t spill_stride;
};

static_assert(PVR_MAX_DESCRIPTOR_SETS <= 8U,
              "uint8_t descriptor set masks require <= 8 sets");

struct pvr_volcanic_vbo_pds_cache {
   uint32_t valid_gen;
   uint32_t bindings_mask;
   const struct pvr_volcanic_pipeline *pipe;
   uint64_t binding_addrs[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
   VkDeviceSize binding_sizes[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
   uint32_t binding_strides[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
   int64_t vtx_offset;
   uint32_t first_instance;
   uint32_t instance;
   uint32_t draw_id;
   uint32_t data_size;
   pvr_dev_addr_t code_addr;
   pvr_dev_addr_t data_addr;
   uint32_t temp_size;
};

struct pvr_volcanic_push_set {
   struct pvr_descriptor_set *set;
   uint8_t *storage;
   size_t storage_cap;
   bool bound;
   uint32_t bound_set;
   /* Immutable copy shared by the draws deferred since the last push. */
   const struct pvr_descriptor_set *snapshot;
};

/* Subgroup scratch for all shaders of a stage which use this many bytes per
 * task.
 */
struct pvr_volcanic_slot_bo {
   struct pvr_bo *bo;
   uint32_t stride;
};

#define PVR_VOLCANIC_STAGE_SH_CACHE_WAYS 4U
#define PVR_VOLCANIC_STAGE_SH_CACHE_SIZE 1024U
#define PVR_VOLCANIC_STAGE_SH_CACHE_BUCKETS (PVR_VOLCANIC_STAGE_SH_CACHE_SIZE / PVR_VOLCANIC_STAGE_SH_CACHE_WAYS)
#define PVR_VOLCANIC_STAGE_TMPL_CACHE_WAYS 4U
#define PVR_VOLCANIC_STAGE_TMPL_CACHE_SIZE 1024U
#define PVR_VOLCANIC_STAGE_TMPL_CACHE_BUCKETS (PVR_VOLCANIC_STAGE_TMPL_CACHE_SIZE / PVR_VOLCANIC_STAGE_TMPL_CACHE_WAYS)
#define PVR_VOLCANIC_VBO_PDS_CACHE_WAYS 4U
#define PVR_VOLCANIC_VBO_PDS_CACHE_SIZE 512U
#define PVR_VOLCANIC_VBO_PDS_CACHE_BUCKETS (PVR_VOLCANIC_VBO_PDS_CACHE_SIZE / PVR_VOLCANIC_VBO_PDS_CACHE_WAYS)
#define PVR_VOLCANIC_PS_ENTRY_CACHE_WAYS 4U
#define PVR_VOLCANIC_PS_ENTRY_CACHE_SIZE 256U
#define PVR_VOLCANIC_PS_ENTRY_CACHE_BUCKETS (PVR_VOLCANIC_PS_ENTRY_CACHE_SIZE / PVR_VOLCANIC_PS_ENTRY_CACHE_WAYS)
#define PVR_VOLCANIC_DRAW_DATA_CACHE_WAYS 2U
#define PVR_VOLCANIC_DRAW_DATA_CACHE_SIZE 256U
#define PVR_VOLCANIC_DRAW_DATA_CACHE_BUCKETS (PVR_VOLCANIC_DRAW_DATA_CACHE_SIZE / PVR_VOLCANIC_DRAW_DATA_CACHE_WAYS)
#define PVR_VOLCANIC_NON_IDX_CACHE_SIZE 256U
#define PVR_VOLCANIC_NON_IDX_CACHE_BUCKETS (PVR_VOLCANIC_NON_IDX_CACHE_SIZE / PVR_VOLCANIC_DRAW_DATA_CACHE_WAYS)
#define PVR_VOLCANIC_RECORDED_BO_CACHE_SIZE 512U
#define PVR_VOLCANIC_RECORDED_BO_CACHE_BUCKETS (PVR_VOLCANIC_RECORDED_BO_CACHE_SIZE / 2U)
#define PVR_VOLCANIC_RECORDED_PIPE_CACHE_SIZE 512U
#define PVR_VOLCANIC_RECORDED_PIPE_CACHE_BUCKETS (PVR_VOLCANIC_RECORDED_PIPE_CACHE_SIZE / 2U)
#define PVR_VOLCANIC_BGND_LOAD_PDS_CACHE_BUCKETS 16U
#define PVR_VOLCANIC_BGND_LOAD_PDS_CACHE_WAYS 2U
#define PVR_VOLCANIC_BGND_LOAD_PDS_CACHE_SIZE \
   (PVR_VOLCANIC_BGND_LOAD_PDS_CACHE_BUCKETS * \
    PVR_VOLCANIC_BGND_LOAD_PDS_CACHE_WAYS)
#define PVR_VOLCANIC_RC_PPP_CACHE_SIZE 16U

struct pvr_volcanic_rc_ppp_cache_entry {
   pvr_dev_addr_t addr;
   uint32_t hdr;
   uint32_t rc0;
   uint32_t rc1;
   uint32_t valid_gen;
};

struct pvr_volcanic_bgnd_load_pds_cache_entry {
   uint32_t valid_gen;
   VkFormat format;
   uint64_t img_words[4];
   pvr_dev_addr_t tex_state_addr;
   uint64_t pds_bgnd[3];
   uint32_t pds_blob[9];
};

struct pvr_volcanic_vs_push_upload {
   uint32_t valid_gen;
   uint32_t push_gen;
   uint32_t push_dw, total_dw;
   const struct pvr_volcanic_pipeline *pipe;
   uint32_t const_pool_sh_start;
   uint32_t const_pool_count;
   uint32_t words[PVR_VOLCANIC_MAX_STAGE_SHAREDS];
   uint32_t code_offset, data_offset;
   bool has_preamble;
};

#define PVR_VOLCANIC_CS_SH_TMPL_CACHE_WAYS 4U
#define PVR_VOLCANIC_CS_SH_TMPL_CACHE_SIZE 256U
#define PVR_VOLCANIC_CS_SH_TMPL_CACHE_BUCKETS \
   (PVR_VOLCANIC_CS_SH_TMPL_CACHE_SIZE / PVR_VOLCANIC_CS_SH_TMPL_CACHE_WAYS)

#define PVR_VOLCANIC_CS_SH_TMPL_HAS_STORAGE_IMAGE_WRITE BITFIELD_BIT(0)
#define PVR_VOLCANIC_CS_SH_TMPL_WRITTEN_IMAGES_OVERFLOW BITFIELD_BIT(1)
#define PVR_VOLCANIC_CS_SH_TMPL_USE_GFX_SETS            BITFIELD_BIT(2)

struct pvr_volcanic_cs_sh_tmpl {
   uint64_t sh_addr;
   uint64_t gs_params_va;
   uint64_t indirect_addr;
   uint64_t wgid_spill_va;
   uint64_t scratch_addr;
   uint64_t spill_addr;
   uint64_t written_image_addrs[8];
   uint64_t written_image_ends[8];
   const struct pvr_volcanic_pipeline *pipe;
   uint32_t *sh_img;
   const uint32_t *pds_data_ptr;
   const struct pvr_descriptor_set *sets[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t set_gens[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t *extra;
   uint32_t valid_gen;
   uint32_t data_offset;
   uint32_t sh_dwords;
   uint32_t chunk_idx;
   uint32_t doutd_chunk_limit;
   uint32_t wgid_spill_stride;
   uint32_t scratch_stride;
   uint32_t spill_stride;
   uint32_t num_wgs[3];
   uint32_t extra_cap;
   uint16_t push_consts_dw;
   uint16_t dyn_offsets_count;
   uint8_t used_mask;
   uint8_t dyn_offset_set_mask;
   uint8_t written_image_count;
   uint8_t flags;
};

struct pvr_volcanic_ps_entry_cache_entry {
   uint64_t ps_entry[2];
   uint64_t va;
   uint32_t valid_gen;
   uint32_t pad;
};

struct pvr_volcanic_indexed_draw_cache_entry {
   /* Store only the 36 live bytes (index_buffer_va .. first_instance),
    * excluding trailing 4-byte padding in pvr_volcanic_dce_indexed_draw_data.
    * Place valid_gen before addr so the entry packs cleanly to 48 bytes.
    */
   uint32_t draw_words[9];
   uint32_t valid_gen;
   pvr_dev_addr_t addr;
};

struct pvr_volcanic_non_indexed_draw_cache_entry {
   struct pvr_volcanic_dce_non_indexed_draw_data draw;
   pvr_dev_addr_t addr;
   uint32_t valid_gen;
   uint32_t pad;
};

struct pvr_volcanic_cmd_draw_data_caches {
   struct pvr_volcanic_indexed_draw_cache_entry
      indexed_draw_cache[PVR_VOLCANIC_DRAW_DATA_CACHE_SIZE];
   uint32_t indexed_draw_cache_next;
   struct pvr_volcanic_non_indexed_draw_cache_entry
      non_indexed_draw_cache[PVR_VOLCANIC_NON_IDX_CACHE_SIZE];
   uint32_t non_indexed_draw_cache_next;
};

struct pvr_volcanic_last_vbo_pds {
   uint32_t valid_gen;
   uint32_t bindings_gen;
   const struct pvr_volcanic_pipeline *pipe;
   int64_t raw_vtx_offset;
   uint32_t raw_first_instance;
   uint32_t instance;
   uint32_t draw_id;
   uint32_t max_safe_vtx_offset;
   pvr_dev_addr_t code_addr;
   pvr_dev_addr_t data_addr;
   uint16_t data_size;
   uint16_t temp_size;
   bool has_draw_id;
   bool has_safe_vtx_range;
   bool ignore_first_instance;
   uint8_t pad;
};

struct pvr_volcanic_cmd_stage_caches {
   struct pvr_volcanic_vs_push_upload push[2];
   uint8_t push_mru;
   struct pvr_volcanic_stage_sh_cache
      sh_cache[PVR_VOLCANIC_STAGE_SH_CACHE_SIZE];
   uint32_t sh_cache_next;
   struct pvr_volcanic_stage_desc_template
      desc_tmpl[PVR_VOLCANIC_STAGE_TMPL_CACHE_SIZE];
   uint32_t desc_tmpl_next;
};

struct pvr_volcanic_cmd_vbo_caches {
   struct pvr_volcanic_last_vbo_pds last_vbo_pds;
   struct pvr_volcanic_vbo_pds_cache
      vbo_pds_cache[PVR_VOLCANIC_VBO_PDS_CACHE_SIZE];
   uint32_t vbo_pds_cache_next;
};

#define PVR_VOLCANIC_DRAW_MRU_ENTRIES 4U
#define PVR_VOLCANIC_DRAW_MRU_MAX_PPP_DWORDS 32U

struct pvr_volcanic_draw_mru_entry {
   /* Hot lookup key packed contiguously with zero alignment holes. */
   uint32_t valid_gen;
   uint32_t mru_gen;
   const struct pvr_volcanic_sub_cmd *sub;
   const struct pvr_volcanic_pipeline *pipe;
   const struct pvr_query_pool *occ_pool;
   uint32_t occ_query;
   uint32_t vbo_gen;
   uint32_t vs_push_gen;
   uint32_t fs_push_gen;
   uint32_t desc_mask;
   uint32_t max_safe_vtx_offset;
   int64_t raw_vtx_offset;
   uint32_t raw_first_instance;
   uint32_t instance;
   uint32_t draw_id;
   uint32_t ppp_ver;
   uint32_t delta_from_ver;
   uint32_t sample_mask;
   uint8_t dyn_set_mask;
   uint8_t ppp_count;
   uint8_t ppp_pds_idx;
   uint8_t delta_from_slot;
   uint8_t delta_count;
   uint8_t dyn_offset_count;
   bool has_vs_sh : 1;
   bool has_fs_pds : 1;
   bool has_ds : 1;
   bool has_vs_push : 1;
   bool has_fs_push : 1;
   bool dyn_offsets_valid : 1;
   bool has_safe_vtx_range : 1;
   bool ignore_first_instance : 1;
   bool has_draw_id : 1;
   bool primitive_restart : 1;
   bool generate_prim_id : 1;
   bool delta_valid : 1;
   bool delta_pds_only : 1;
   pvr_dev_addr_t delta_addr;
   const struct pvr_descriptor_set *desc_sets[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t desc_gens[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t dyn_offset_gens[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t dyn_offsets[PVR_VOLCANIC_TMPL_FAST_DYN_MAX];
   /* Emit payload packed with all 64-bit fields grouped before 32-bit fields
    * so sizeof(struct pvr_volcanic_draw_mru_entry) == 512 (exact 1 << 9).
    */
   uint64_t sc_rect;
   uint64_t vp_rect;
   uint64_t ps_entry[2];
   uint64_t ps_entry_va;
   uint64_t fs_pds_blob_off;
   uint64_t fs_tex_pds_code;
   uint64_t fs_tex_pds_data;
   uint64_t fs_coeff_off;
   uint64_t vs_sh_qws[3];
   uint64_t vs_sh_code;
   uint64_t vs_sh_data;
   uint64_t vs_qws[3];
   uint64_t vs_pds_code_addr;
   uint64_t vs_pds_data_addr;
   uint32_t topology;
   uint32_t fb_w;
   uint32_t fb_h;
   uint32_t ppp_delta_hdr;
   uint32_t fs_tex_pds_dw;
   uint32_t fs_usc_bytes;
   uint32_t vs_sh_data_dw;
   uint32_t vs_vtxins;
   uint32_t vs_vtxouts;
   uint32_t flat_vertex;
   uint32_t vs_pds_data_size;
   uint32_t vs_pds_temp_size;
   uint32_t ppp_words[PVR_VOLCANIC_DRAW_MRU_MAX_PPP_DWORDS];
};

#define PVR_VOLCANIC_RP_PBE_ISP_USC_CACHE_DW 64U
#define PVR_VOLCANIC_RP_PBE_ISP_CACHE_SIZE 4U

struct pvr_volcanic_rp_pbe_isp_cache_entry {
   /* Hot fast-filter key fields packed into the first cache line (bytes 0..31). */
   uint32_t valid_gen;
   uint32_t mru_gen;
   uint64_t dims_key; /* width | ((uint64_t)height << 32) */
   uint32_t mask_key; /* view | (load << 8) | (store << 16) | (clear << 24) */
   uint32_t view_index;
   const struct pvr_image_view *color_views[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint64_t img_dev_addr[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint64_t fbcdc_encoded_addr[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint64_t pbe_reg_words[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS][3];
   uint64_t pds_bgnd[3];
   uint64_t pds_pr_bgnd[3];
   pvr_dev_addr_t bgnd_tex_state_addr;
   VkFormat img_format[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   VkExtent3D img_extent[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint32_t img_base_layer[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   VkClearColorValue clear_color[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   VkRect2D render_area;
   VkFormat ds_format;
   uint32_t samples;
   uint32_t max_fs_shared_dwords;
   uint32_t pout_dwords;
   /* Cached outputs */
   uint32_t isp_xtp_pipe_enable;
   uint32_t pbe_state_words[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS][3];
   uint32_t eot_pds_data_offset;
   uint32_t eot_usc_words[PVR_VOLCANIC_RP_PBE_ISP_USC_CACHE_DW];
   uint32_t usc_clear_register[8];
   uint32_t bgnd_pds_blob[9];
   uint16_t load_tile_clip_align_x;
   uint16_t load_tile_clip_align_y;
   uint8_t img_base_mip[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint8_t fbcdc_bound[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint8_t fbcdc_tile_shape[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint8_t rt_pout_or_tb[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint8_t mrt_tile_buffer_regs;
   uint8_t eot_usc_dwords;
   bool has_color_views;
   bool mrt_is_default;
   bool hw_color_clear_active;
};

struct pvr_volcanic_cmd_gfx_caches {
   struct pvr_volcanic_bgnd_load_pds_cache_entry
      bgnd_load_pds_cache[PVR_VOLCANIC_BGND_LOAD_PDS_CACHE_SIZE];
   uint32_t bgnd_load_pds_cache_next;
   struct pvr_volcanic_ps_entry_cache_entry
      ps_entry_cache[PVR_VOLCANIC_PS_ENTRY_CACHE_SIZE];
   uint32_t ps_entry_cache_next;
   struct pvr_volcanic_rc_ppp_cache_entry
      rc_ppp_cache[PVR_VOLCANIC_RC_PPP_CACHE_SIZE];
   struct pvr_volcanic_dce_non_indexed_draw_data last_non_indexed_draw;
   pvr_dev_addr_t last_non_indexed_draw_addr;
   uint32_t last_non_indexed_draw_valid_gen;
   struct pvr_volcanic_draw_mru_entry draw_mru[PVR_VOLCANIC_DRAW_MRU_ENTRIES];
   uint32_t draw_mru_ppp_ver_next;
   uint32_t draw_mru_last_ver;
   uint8_t draw_mru_last_slot;
   uint8_t draw_mru_next;
   /* Cold per-render-pass memo placed after hot draw_mru fields. */
   struct pvr_volcanic_rp_pbe_isp_cache_entry
      rp_pbe_isp_cache[PVR_VOLCANIC_RP_PBE_ISP_CACHE_SIZE];
   uint32_t rp_pbe_isp_cache_mru_gen;
   uint8_t rp_pbe_isp_cache_last_slot;
};

struct pvr_volcanic_cmd_tex_caches {
   struct pvr_volcanic_tex_state_cache_entry
      tex_state_cache[PVR_VOLCANIC_TEX_STATE_CACHE_SIZE];
   struct pvr_volcanic_combined_cache combined_cache;
   uint32_t tex_state_cache_next;
};

struct pvr_volcanic_cmd_cs_caches {
   uint32_t cs_sh_tmpl_next;
   struct pvr_volcanic_cs_sh_tmpl
      cs_sh_tmpl[PVR_VOLCANIC_CS_SH_TMPL_CACHE_SIZE];
};

struct pvr_volcanic_cmd_draw_caches {
   struct pvr_volcanic_cmd_gfx_caches *gfx;
   struct pvr_volcanic_cmd_draw_data_caches *draw_data;
   struct pvr_volcanic_cmd_stage_caches *vs_stage;
   struct pvr_volcanic_cmd_stage_caches *fs_stage;
   struct pvr_volcanic_cmd_vbo_caches *vbo;
   struct pvr_volcanic_cmd_tex_caches *tex;
   struct pvr_volcanic_cmd_cs_caches *cs;
   struct pvr_volcanic_stage_desc_template *last_fs_desc_tmpl;
   struct pvr_volcanic_stage_desc_template *prev_fs_desc_tmpl;
   struct pvr_volcanic_stage_desc_template *last_vs_desc_tmpl;
   struct pvr_volcanic_stage_desc_template *prev_vs_desc_tmpl;
   struct pvr_volcanic_cs_sh_tmpl *last_cs_sh_tmpl;
   struct {
      const struct pvr_volcanic_sub_cmd *sub;
      const struct pvr_volcanic_pipeline *pipe;
      const struct pvr_descriptor_set *sets[PVR_MAX_DESCRIPTOR_SETS];
      uint32_t gens[PVR_MAX_DESCRIPTOR_SETS];
      uint32_t used_mask;
      uint32_t valid_gen;
   } gfx_read_memo[4];
   uint32_t gfx_read_memo_next;
   uint64_t sh_tmpl_static_gen_next;
   struct {
      struct pvr_bo *bo;
      uint32_t valid_gen;
   } recorded_bo_cache[PVR_VOLCANIC_RECORDED_BO_CACHE_SIZE];
   uint32_t recorded_bo_cache_next;
   struct {
      const struct pvr_volcanic_pipeline *pipe;
      uint32_t valid_gen;
   } recorded_pipe_cache[PVR_VOLCANIC_RECORDED_PIPE_CACHE_SIZE];
   uint32_t recorded_pipe_cache_next;
};

#define PVR_VOLCANIC_MAX_DOUTD_BURSTS 32U

#define PVR_VOLCANIC_EOT_USC_CACHE_SIZE 64U
#define PVR_VOLCANIC_EOT_PDS_SLOT_BYTES 16U
/* Key layout: header (4 words: rt_count, tile_buffer_regs, samples, flags) +
 * per-RT (9 words: state_words[0..2], layer_stride lo/hi, packed
 * in_tile_buffer/tile_buffer_idx/dwords, pout_offset, tile_buffer_addr lo/hi).
 */
#define PVR_VOLCANIC_EOT_USC_KEY_WORDS \
   (4U + 9U * PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
#define PVR_VOLCANIC_EOT_USC_INLINE_DW 16U

struct pvr_volcanic_eot_usc_cache_entry {
   bool valid;
   uint64_t hash;
   uint32_t key_len;
   uint32_t key_words[PVR_VOLCANIC_EOT_USC_KEY_WORDS];
   struct pvr_suballoc_bo *usc_bo;
   pvr_dev_addr_t usc_dev_addr;
   uint32_t pds_data_offset;
   uint32_t usc_dwords;
   uint32_t usc_words_inline[PVR_VOLCANIC_EOT_USC_INLINE_DW];
   uint32_t *usc_words_heap;
};

struct pvr_volcanic_eot_usc_cache {
   struct pvr_volcanic_eot_usc_cache *next;
   const struct pvr_device *device;
   simple_mtx_t mtx;
   struct pvr_bo *pds_slab;
   struct pvr_volcanic_eot_usc_cache_entry
      entries[PVR_VOLCANIC_EOT_USC_CACHE_SIZE];
   uint32_t count;
};

void pvr_volcanic_eot_usc_cache_init(struct pvr_device *device);
struct pvr_volcanic_eot_usc_cache *
pvr_volcanic_eot_usc_cache_get(const struct pvr_device *device);
void pvr_volcanic_eot_usc_cache_fini(struct pvr_device *device,
                                     bool unquiesced);

#define PVR_VOLCANIC_EOT_L1_CACHE_SLOTS 4U

struct pvr_volcanic_eot_cache {
   uint32_t state_words[3];
   uint32_t usc_words[11]; /* Three LIMMs, WOP, EMITPIX and END. */
   uint32_t usc_dwords; /* Zero invalidates the PDS offset. */
   uint32_t pds_data_offset;
};

/* A dynamic rendering attachment, by value. It is only compared, never used. */
struct pvr_volcanic_dyn_render_att {
   VkImageView view;
   const struct vk_image *image;
   VkFormat format;
   VkImageLayout layout;
   VkImageAspectFlags aspects;
   uint32_t base_mip_level;
   uint32_t base_array_layer;
   uint32_t layer_count;
};

struct pvr_volcanic_dyn_render_desc {
   VkRect2D render_area;
   uint32_t fb_width;
   uint32_t fb_height;
   uint32_t layer_count;
   uint32_t color_count;
   struct pvr_volcanic_dyn_render_att color[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   struct pvr_volcanic_dyn_render_att depth;
   struct pvr_volcanic_dyn_render_att stencil;
};

/* CmdEndRendering() and CmdEndRenderPass2() can leave the job of a render
 * open, so that a compatible following Begin continues it instead of storing
 * and loading the attachments again. See pvr_volcanic_flush_deferred_render().
 */
struct pvr_volcanic_dyn_render_defer {
   /* The open render can be continued by a matching Begin. */
   bool eligible;
   /* End left its job open. */
   bool pending;
   /* True for legacy VkRenderPass deferral, false for dynamic rendering. */
   bool is_legacy_rp;
   struct pvr_volcanic_dyn_render_desc desc;
   /* The render state that closing the job needs. */
   const struct pvr_volcanic_sub_cmd *sub;
   const struct pvr_image_view *color_views[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   const struct pvr_image_view *ds_view;
   uint32_t color_store_mask;
   bool depth_store;
   bool stencil_store;
};

struct pvr_volcanic_cmd_buffer {
   struct vk_command_buffer vk;
   struct pvr_device *device;

   VkCommandBufferUsageFlags usage_flags;
   VkResult status;
   struct pvr_volcanic_draw_state draw;
   struct {
      struct pvr_volcanic_xfb_binding buffers[PVR_XFB_MAX_BUFFERS];
      uint32_t offsets[PVR_XFB_MAX_BUFFERS];
      bool active;
      uint32_t shared[PVR_VOLCANIC_XFB_SH_COUNT];
   } xfb;
   struct pvr_volcanic_xfb_query_state xfb_query;
   struct util_dynarray xfb_counter_writes;
   struct util_dynarray xfb_query_writes;

   struct list_head sub_cmds;
   struct list_head free_sub_cmds;
   struct list_head bo_list;
   struct list_head suballoc_bo_list;
   struct list_head free_csb_bos;
   struct util_dynarray compute_pipeline_bos;
   struct pvr_volcanic_bo_manifest *submit_bo_manifest;
   bool submit_bo_cache_valid;
   bool submit_bo_cache_has_gpu_work;
   struct util_dynarray deferred_cs_scratch;
   struct pvr_volcanic_upload_chunk shared_regs_upload;
   struct pvr_volcanic_upload_chunk shared_pds_upload;
   struct pvr_volcanic_upload_chunk usc_upload;
   struct pvr_volcanic_upload_chunk pds_indirect_upload;
   struct pvr_volcanic_upload_chunk general_uncached_upload;
   struct pvr_volcanic_upload_chunk tess_gpu_upload;
   struct pvr_volcanic_upload_chunk gs_scratch_upload;
   struct pvr_volcanic_upload_chunk tex_state_upload;
   struct pvr_volcanic_upload_chunk vdm_dce_upload;
   /* Immutable shared-load PDS code for up to 32 DOUTD packets. */
   uint32_t shared_load_code_offsets[PVR_VOLCANIC_MAX_DOUTD_BURSTS];
   uint32_t shared_load_preamble_code_offsets[PVR_VOLCANIC_MAX_DOUTD_BURSTS];
   uint32_t gfx_load_code_offsets[PVR_VOLCANIC_MAX_DOUTD_BURSTS];
   uint32_t gfx_load_preamble_code_offsets[PVR_VOLCANIC_MAX_DOUTD_BURSTS];
   struct pvr_volcanic_eot_cache last_eot[PVR_VOLCANIC_EOT_L1_CACHE_SLOTS];
   uint8_t last_eot_next;
   struct pvr_volcanic_eot_usc_cache *eot_cache;
   struct pvr_volcanic_dce_indexed_draw_data last_indexed_draw;
   pvr_dev_addr_t last_indexed_draw_addr;
   const struct pvr_volcanic_pipeline *last_recorded_gfx_pipeline;

   struct pvr_volcanic_sub_cmd *current_sub_cmd;
   const struct pvr_volcanic_pipeline *compute_pipeline;
   /* enum pvr_kick_origin of the transfer command being recorded, or 0. */
   uint32_t prof_origin;
   const struct pvr_volcanic_render_pass *render_pass;
   bool in_render_pass;
   bool in_dynamic_rendering;
   bool dyn_local_read_split_pending;
   uint32_t dyn_view_mask;
   uint32_t dyn_color_store_mask;
   bool dyn_depth_store;
   bool dyn_stencil_store;
   struct pvr_volcanic_dyn_render_defer dyn_defer;
   /* Nonzero while CmdEndRendering() must close its job, e.g. while the
    * commands of secondary command buffers are replayed.
    */
   uint8_t dyn_defer_block;
   /* Per-stage shader/XFB write mask from earlier jobs of the current dynamic
    * render, without a wait before the geometry of the open job.
    */
   uint8_t render_write_src_mask;
   /* struct pvr_volcanic_query_op, to write once the deferred render ends. */
   struct util_dynarray deferred_timestamps;
   bool geom_wait_frag_pending;
   bool geom_hazard_check_pending;
   /* Fragment writes still in flight for geom_hazard_check_pending draws.
    * prior_cb_frag_write_pending tracks whether earlier command buffers may
    * still have unwaited fragment writes; local writes are tracked in
    * pending_frag_write_* and cross-CB ranges are resolved at vkQueueSubmit.
    */
   bool pending_frag_write_unknown;
   bool prior_cb_frag_write_pending;
   uint8_t pending_frag_write_count;
   uint64_t pending_frag_write_addrs[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES];
   uint64_t pending_frag_write_ends[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES];
   /* wait_lanes for the next sub-command or dispatch. */
   uint8_t wait_lanes_pending;
   bool wait_gfx_geom_safe_pending;
   uint32_t da_wait_reasons_pending;
   uint64_t da_wait_src_stage_pending;
   uint64_t da_wait_dst_stage_pending;
   uint64_t da_wait_src_access_pending;
   uint64_t da_wait_dst_access_pending;
   uint32_t subpass_idx;
   VkRect2D render_area;
   struct pvr_volcanic_attachment_state *attachments;
   const struct pvr_volcanic_sub_cmd *render_sub_cmd;
   const struct pvr_image_view *color_views[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   const struct pvr_image_view *resolve_views[PVR_VOLCANIC_RESOLVE_STENCIL + 1U];
   uint32_t resolve_mask;
   VkResolveModeFlagBits resolve_modes[PVR_VOLCANIC_RESOLVE_STENCIL + 1U];
   const struct pvr_image_view *ds_view;

   const struct pvr_descriptor_set *compute_desc_sets[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t compute_dynamic_offsets[PVR_MAX_DESCRIPTOR_SETS][PVR_MAX_DYNAMIC_BUFFERS];
   struct pvr_volcanic_push_set push_set_gfx;
   struct pvr_volcanic_push_set push_set_compute;
   struct util_dynarray push_set_snapshots;

   /* References to the device's memory for shaders with common.scratch > 0 and
    * with spilled_temps > 0. Other command buffers use the same memory, see
    * pvr_volcanic_shared_scratch_get().
    */
   struct pvr_volcanic_shared_scratch scratch;
   struct pvr_volcanic_shared_scratch spill;
   /* What earlier shaders in this command buffer use, if later ones need more.
    * These are also shared, so they can't be on bo_list.
    */
   struct util_dynarray outgrown_scratch_bos;

   /* Cached per-command-buffer per-slot BOs for FS/VS subgroup cross-lane scratch,
    * as struct pvr_volcanic_slot_bo. There is one for each stride: unlike for the
    * buffers above, the stride is a constant in the shader.
    */
   struct util_dynarray fs_sg_shmem_bos;
   struct util_dynarray vs_sg_shmem_bos;

   /* Large grid outputs can be recycled only after the consuming graphics
    * job. A following CDM kick waits on that job's fragment fence.
    */
   struct {
      uint64_t va;
      uint32_t size;
   } tess_grid_vbos[8];

   /* Immutable topology can be shared even within a single kick. */
   struct {
      uint64_t va;
      uint32_t patches;
      uint32_t level;
      bool swap;
   } tess_grid;

   /* Read-only regular quad template, local to one submit-time expansion. */
   struct {
      uint64_t coords, indices;
      unsigned count;
      bool swap;
      uint8_t levels[256];
   } tess_template;

   /* Lazily allocated per-command-buffer draw-path caches (zero stack footprint). */
   uint32_t cache_gen;
   uint32_t desc_tmpl_gen_next;
   /* Meta draws restore draw.{vs,fs}_push_const_gen with the application bytes,
    * but their cached uploads survive. Never restore the allocator with it.
    */
   uint32_t push_const_gen_next;
   uint32_t vertex_bindings_gen_next;
   uint32_t draw_state_clean_gen;
   uint32_t draw_state_clean_gen_next;
   uint32_t draw_mru_gen;
   uint32_t draw_mru_gen_next;
   struct pvr_volcanic_cmd_draw_caches *caches;
   uint32_t reset_dirty_flags;

   /* FBCDC images whose storage shadow this command buffer knows about, as
    * struct pvr_volcanic_fbcdc_shadow_state.
    */
   struct util_dynarray fbcdc_shadows;
   uint32_t dirty_fbcdc_shadows;
   bool syncing_fbcdc_shadows;
   bool in_internal_xfer;
   bool has_fbcdc_shadow_copies;
   /* Which images have moved to their shadow for this command buffer. */
   uint32_t fbcdc_home_gen;

   struct pvr_queue *expand_queue;
   bool expand_accepted;
};

#define PVR_VOLCANIC_RESET_SHARED_LOAD_OFFSETS BITFIELD_BIT(0)
#define PVR_VOLCANIC_RESET_GFX_LOAD_OFFSETS    BITFIELD_BIT(1)
#define PVR_VOLCANIC_RESET_VERTEX_BINDINGS    BITFIELD_BIT(2)
#define PVR_VOLCANIC_RESET_XFB_QUERY           BITFIELD_BIT(3)
#define PVR_VOLCANIC_RESET_TESS_GRID           BITFIELD_BIT(4)
#define PVR_VOLCANIC_RESET_COLOR_VIEWS         BITFIELD_BIT(5)
#define PVR_VOLCANIC_RESET_XFB                 BITFIELD_BIT(6)
#define PVR_VOLCANIC_RESET_COMPUTE_DESCS       BITFIELD_BIT(7)

VK_DEFINE_HANDLE_CASTS(pvr_volcanic_cmd_buffer,
                       vk.base,
                       VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

static inline bool
pvr_volcanic_env_flag_is_set(const char *env)
{
   return env && env[0] != '\0' && env[0] != '0';
}

static inline const char *
pvr_volcanic_g4a2_bisect(const struct pvr_device *device)
{
   if (device && device->volcanic.cache_env_opts)
      return device->volcanic.g4a2_bisect;
   return getenv("PVR_VOLCANIC_G4A2_BISECT");
}

static inline bool
pvr_volcanic_dump_rgn_enabled(const struct pvr_device *device)
{
   if (device && device->volcanic.cache_env_opts)
      return device->volcanic.dump_rgn;
   return pvr_volcanic_env_flag_is_set(getenv("PVR_VOLCANIC_DUMP_RGN"));
}

static inline bool
pvr_volcanic_debug_3d_enabled(const struct pvr_device *device)
{
   if (device && device->volcanic.cache_env_opts)
      return device->volcanic.debug_3d;
   return pvr_volcanic_env_flag_is_set(getenv("PVR_VOLCANIC_DEBUG_3D"));
}

VkResult pvr_volcanic_queues_create(struct pvr_device *device,
                                    const VkDeviceCreateInfo *pCreateInfo);
void pvr_volcanic_queues_destroy(struct pvr_device *device);

VkResult pvr_volcanic_init_transfer_programs(struct pvr_device *device);

void pvr_volcanic_record_copy_buffer(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                     const VkCopyBufferInfo2 *pCopyBufferInfo);
void pvr_volcanic_record_copy_buffer_region(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkBuffer srcBuffer,
   VkBuffer dstBuffer,
   const VkBufferCopy2 *region);
void pvr_volcanic_record_copy_image_region(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkImage srcImage,
   VkImage dstImage,
   const VkImageCopy2 *region);
void pvr_volcanic_record_copy_buffer_to_image_region(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkBuffer srcBuffer,
   VkImage dstImage,
   const VkBufferImageCopy2 *region);
void pvr_volcanic_record_copy_image_to_buffer_region(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkImage srcImage,
   VkBuffer dstBuffer,
   const VkBufferImageCopy2 *region);
void pvr_volcanic_record_fill_buffer(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                     VkBuffer dstBuffer,
                                     VkDeviceSize dstOffset,
                                     VkDeviceSize fillSize,
                                     uint32_t data);
void pvr_volcanic_record_update_buffer(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkBuffer dstBuffer,
   VkDeviceSize dstOffset,
   VkDeviceSize dataSize,
   const void *pData);

void pvr_volcanic_split_render(struct pvr_volcanic_cmd_buffer *cmd);
void pvr_volcanic_flush_deferred_render(struct pvr_volcanic_cmd_buffer *cmd);
void pvr_volcanic_cmd_end_rendering_now(struct pvr_volcanic_cmd_buffer *cmd);
VkResult
pvr_volcanic_cmd_buffer_end_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd);
struct pvr_volcanic_sub_cmd *
pvr_volcanic_cmd_buffer_start_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                      enum pvr_sub_cmd_type type);
struct pvr_buffer;
struct pvr_image;
struct pvr_query_pool;

VkResult
pvr_volcanic_execute_transfer_sub_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_volcanic_sub_cmd *sub_cmd,
                                      bool *modified_out);
bool pvr_volcanic_gpu_transfer_enabled(const struct pvr_device *device);
void pvr_volcanic_emit_cdm_fence(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                 struct pvr_volcanic_sub_cmd *sub_cmd);
void pvr_volcanic_finish_gpu_xfer(struct pvr_device *device, bool unquiesced);
bool pvr_volcanic_try_gpu_clear_color(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                      VkImage imageHandle,
                                      const VkClearColorValue *pClearColor,
                                      const VkImageSubresourceRange *range);
bool pvr_volcanic_try_gpu_clear_ds(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                   VkImage imageHandle,
                                   const VkClearDepthStencilValue *pDepthStencil,
                                   const VkImageSubresourceRange *range);
void pvr_volcanic_resolve_image(struct pvr_volcanic_cmd_buffer *cmd,
                                 VkImage src, VkImage dst, VkFormat format,
                                 const VkImageResolve2 *region,
                                 VkResolveModeFlagBits mode);
bool pvr_volcanic_try_gpu_blit_2d(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                  VkImage srcImage,
                                  VkImage dstImage,
                                  const VkImageBlit2 *region,
                                  VkFilter filter,
                                  VkFormat resolve_format,
                                  VkResolveModeFlagBits mode);
bool pvr_volcanic_try_gpu_twiddle_b2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *region,
   bool to_image,
   uint64_t *rej_mask_out);
bool pvr_volcanic_try_gpu_twiddle3d_b2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *region,
   uint64_t *rej_mask_out);
bool pvr_volcanic_try_gpu_bptc_b2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *region,
   uint64_t *rej_mask_out);
bool pvr_volcanic_try_gpu_d32s8_b2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *region,
   bool to_image,
   uint64_t *rej_mask_out);
bool pvr_volcanic_try_gpu_bptc_i2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img,
   const VkImageCopy2 *region);
bool pvr_volcanic_try_gpu_twiddle_i2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img,
   const VkImageCopy2 *region);
bool pvr_volcanic_try_gpu_packed_ds_i2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img,
   const VkImageCopy2 *region);
bool pvr_volcanic_try_gpu_fbcdc_i2b(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *region);
bool pvr_volcanic_try_gpu_fbcdc_b2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *region);
void pvr_volcanic_prof_xfer(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                            uint32_t width,
                            uint32_t height,
                            uint64_t bytes);

VkResult pvr_volcanic_emit_gpu_linear_copy(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   uint64_t src_va,
   uint64_t dst_va,
   uint64_t size);

VkResult pvr_volcanic_emit_gpu_fbcdc_raw_copy(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   uint64_t src_va,
   uint64_t dst_va,
   uint32_t header_size,
   uint32_t occ_tx,
   uint32_t occ_ty,
   uint32_t tw_tx,
   uint32_t tw_ty);

bool pvr_volcanic_try_gpu_fbcdc_i2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img,
   const VkImageCopy2 *region);
bool pvr_volcanic_can_gpu_fbcdc_i2i_color_in_pass(
   struct pvr_device *device,
   const struct pvr_image *src_img,
   const struct pvr_image *dst_img,
   VkFormat dst_att_fmt);
bool pvr_volcanic_emit_fbcdc_i2i_color_in_pass(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img);
VkResult pvr_volcanic_emit_gpu_fill_buffer(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   uint64_t dst_va,
   uint64_t fill_size,
   uint32_t data);

bool pvr_volcanic_gpu_transfer_enabled(const struct pvr_device *device);
VkResult pvr_volcanic_run_internal_compute(struct pvr_device *device,
                                           struct pvr_queue *queue_opt,
                                           struct pvr_volcanic_sub_cmd *sub_cmd);
VkResult pvr_volcanic_run_internal_cmd_buffer(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_cmd_buffer *cmd_buffer);
VkResult pvr_volcanic_gpu_copy_range(struct pvr_device *device,
                                     struct pvr_queue *queue_opt,
                                     uint64_t src_va,
                                     uint64_t dst_va,
                                     uint64_t size);
VkResult pvr_volcanic_gpu_fill_range(struct pvr_device *device,
                                     struct pvr_queue *queue_opt,
                                     uint64_t dst_va,
                                     uint64_t size,
                                     uint32_t data);

struct pvr_volcanic_bo_cpu_view {
   struct pvr_winsys_bo *bo;
   struct pvr_bo *staging_bo;
   uint64_t dev_addr;
   uint64_t size;
   void *data;
   bool read;
   bool write;
};

void pvr_volcanic_mark_bo_write(struct pvr_volcanic_sub_cmd *sub,
                                const struct pvr_winsys_vma *vma);

VkResult pvr_volcanic_bo_cpu_view_map(struct pvr_device *device,
                                      struct pvr_queue *queue_opt,
                                      struct pvr_winsys_bo *bo,
                                      uint64_t dev_addr,
                                      uint64_t bo_offset,
                                      uint64_t size,
                                      bool write,
                                      bool preserve_existing,
                                      struct pvr_volcanic_bo_cpu_view *view);
VkResult pvr_volcanic_bo_cpu_view_unmap(struct pvr_device *device,
                                        struct pvr_queue *queue_opt,
                                        struct pvr_volcanic_bo_cpu_view *view,
                                        bool *accepted_out);

struct pvr_volcanic_tess_draw_cmd;

bool pvr_volcanic_sub_cmd_needs_cpu_arg_wait(
   const struct pvr_volcanic_sub_cmd *sub_cmd);
bool pvr_volcanic_sub_cmd_only_needs_tess_cdm_draws(
   const struct pvr_volcanic_sub_cmd *sub_cmd);
bool pvr_volcanic_sub_cmd_can_speculate_tess(
   const struct pvr_volcanic_sub_cmd *sub_cmd);
static inline bool
pvr_volcanic_timestamp_ops_spec_safe(const struct util_dynarray *ops)
{
   util_dynarray_foreach (ops, const struct pvr_volcanic_query_op, op) {
      if (op->kind != PVR_VOLCANIC_QUERY_OP_WRITE_TIMESTAMP)
         return false;
   }
   return true;
}
#ifdef PVR_VOLCANIC_DIAG_TELEMETRY
uint32_t pvr_volcanic_sub_cmd_spec_reject_mask(
   const struct pvr_volcanic_sub_cmd *sub_cmd);
#endif
uint32_t pvr_volcanic_sub_cmd_collect_tess_draw_cmds(
   const struct pvr_volcanic_sub_cmd *sub_cmd,
   struct pvr_volcanic_tess_draw_cmd **out,
   uint32_t max_out);
bool pvr_volcanic_sub_cmd_has_tess_overflow(
   const struct pvr_volcanic_sub_cmd *sub_cmd);
VkResult pvr_volcanic_expand_indirect_draws(
   struct pvr_volcanic_cmd_buffer *work,
   const struct pvr_volcanic_cmd_buffer *recorded,
   const struct pvr_volcanic_sub_cmd *source);
VkResult pvr_volcanic_submit_compute_sub_cmd(
   struct pvr_device *device,
   struct pvr_queue *queue,
   struct pvr_volcanic_sub_cmd *sub_cmd);
VkResult pvr_volcanic_wait_queue_sync_complete(struct pvr_queue *queue);
int pvr_volcanic_queue_seq_poll_ready(struct pvr_device *device,
                                      uint32_t queue_idx,
                                      uint64_t seq);
void pvr_volcanic_queue_wait_seq_timeout(struct pvr_device *device,
                                         uint32_t queue_idx,
                                         uint64_t seq,
                                         uint64_t timeout_ms);
VkResult pvr_volcanic_write_xfb_counters(struct pvr_volcanic_cmd_buffer *work,
                                         bool *modified_out);
void pvr_volcanic_cmd_buffer_reset_state(struct pvr_volcanic_cmd_buffer *cmd_buffer);

VkResult pvr_volcanic_compute_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   bool track_resets,
   struct pvr_volcanic_compute_ctx **ctx_out);
void pvr_volcanic_compute_ctx_destroy(struct pvr_volcanic_compute_ctx *ctx);
VkResult pvr_volcanic_scratch_bo_alloc(struct pvr_device *device,
                                       uint64_t size,
                                       struct pvr_bo **bo_out);
VkResult pvr_volcanic_scratch_bo_alloc_wait(struct pvr_device *device,
                                            uint64_t size,
                                            struct pvr_bo **bo_out);
VkResult
pvr_volcanic_shared_scratch_get(struct pvr_device *device,
                                struct pvr_volcanic_shared_scratch *shared,
                                uint32_t min_stride,
                                struct pvr_volcanic_shared_scratch *out);
bool pvr_volcanic_shared_scratch_is_current(
   struct pvr_device *device,
   const struct pvr_volcanic_shared_scratch *shared,
   const struct pvr_bo *bo);
void pvr_volcanic_shmem_pool_fini(struct pvr_device *device);
void pvr_volcanic_shmem_pool_free_unquiesced_host(struct pvr_device *device);

VkResult pvr_volcanic_render_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   bool track_resets,
   struct pvr_volcanic_render_ctx **ctx_out);
void pvr_volcanic_render_ctx_destroy(struct pvr_volcanic_render_ctx *ctx);

VkResult pvr_volcanic_transfer_ctx_create(
   struct pvr_device *device,
   enum pvr_winsys_ctx_priority priority,
   struct pvr_volcanic_transfer_ctx **ctx_out);
void pvr_volcanic_transfer_ctx_destroy(struct pvr_volcanic_transfer_ctx *ctx);

void pvr_volcanic_dump_rt_rgn_headers(const struct pvr_rt_dataset *rt);

bool pvr_volcanic_ds_zls_format(VkFormat format, uint32_t *zformat_out);
bool pvr_volcanic_rt_dataset_is_idle(struct pvr_rt_dataset *rt_dataset);
void pvr_volcanic_rt_cache_promote_mru_locked(struct pvr_device *device,
                                              uint32_t idx);
VkResult pvr_volcanic_rt_cache_get(struct pvr_device *device,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t samples,
                                   uint32_t layers,
                                   struct pvr_rt_dataset **rt_dataset_out);
void pvr_volcanic_rt_cache_fini(struct pvr_device *device, bool unquiesced);

VkResult pvr_volcanic_render_target_dataset_create(
   struct pvr_device *device,
   uint32_t width,
   uint32_t height,
   uint32_t samples,
   uint32_t layers,
   struct pvr_rt_dataset **rt_dataset_out);
void pvr_volcanic_render_target_dataset_destroy(
   struct pvr_rt_dataset *rt_dataset);
void pvr_volcanic_render_target_dataset_destroy_unquiesced_host(
   struct pvr_rt_dataset *rt_dataset);

unsigned pvr_volcanic_border_bank(VkFormat format);
uint32_t pvr_volcanic_border_index(const struct pvr_sampler *sampler,
                                   unsigned bank);
VkResult pvr_volcanic_border_color_table_init(struct pvr_device *device);
void pvr_volcanic_border_color_table_finish(struct pvr_device *device,
                                            bool unquiesced);
VkResult pvr_volcanic_border_color_table_get_or_create_entry(
   struct pvr_device *device,
   const struct pvr_sampler *sampler,
   uint32_t *index_out);
void pvr_volcanic_border_color_table_release_entry(struct pvr_device *device,
                                                   uint32_t index);
static inline pvr_dev_addr_t
pvr_volcanic_border_color_table_addr(const struct pvr_device *device)
{
   if (likely(device->volcanic_border_table_addr.addr))
      return device->volcanic_border_table_addr;
   if (device->null_state.zero_bo)
      return device->null_state.zero_bo->vma->dev_addr;
   return PVR_DEV_ADDR_INVALID;
}

/* PCO samples through a heap index at +0 but reads the STRIDE words at
 * +1 for buffer atomics. The last address dword replaces the unused layer
 * size. Keep the element count and pack info at their normal meta offsets.
 */
static inline void pvr_volcanic_pack_texel_buffer_shared(
   uint32_t *shared,
   const struct pvr_image_descriptor *desc,
   uint32_t index)
{
   static_assert(PCO_IMAGE_META_LAYER_SIZE == 0, "Expected layer size first");
   shared[0] = index;
   memcpy(shared + 1, desc->words, sizeof(desc->words));
   memcpy(shared + ROGUE_NUM_TEXSTATE_DWORDS + 1,
          desc->meta + 1,
          sizeof(desc->meta) - sizeof(uint32_t));
}

struct vk_descriptor_update_template;

bool pvr_volcanic_write_descriptor_set(struct pvr_device *device,
                                       struct pvr_descriptor_set *set,
                                       const VkWriteDescriptorSet *write);
bool pvr_volcanic_update_descriptor_set_with_template(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct vk_descriptor_update_template *templ,
   const void *pData);

VkResult pvr_volcanic_device_check_status(struct vk_device *vk_device);

/* Shared register slot for compute-lowered GS/Tess runtime parameter pointer. */
#define PVR_VOLCANIC_GS_PARAMS_SH_START  8U
#define PVR_VOLCANIC_GS_WORKGROUP_SIZE   64U
#define PVR_VOLCANIC_GS_PREFIX_BLOCK_SLOTS PVR_VOLCANIC_GS_WORKGROUP_SIZE
#define PVR_VOLCANIC_GS_PREFIX_SCAN_ITEMS 8U
#define PVR_VOLCANIC_GS_PREFIX_SCAN_CHUNK \
   (PVR_VOLCANIC_GS_WORKGROUP_SIZE * PVR_VOLCANIC_GS_PREFIX_SCAN_ITEMS)
#define PVR_VOLCANIC_TESS_WORKGROUP_SIZE 64U
#define PVR_VOLCANIC_TESS_PREFIX_ITEMS 8U
#define PVR_VOLCANIC_TESS_PREFIX_BLOCK_PATCHES \
   (PVR_VOLCANIC_TESS_WORKGROUP_SIZE * PVR_VOLCANIC_TESS_PREFIX_ITEMS)
#define PVR_VOLCANIC_TESS_PREFIX_THRESHOLD 1024U
#define PVR_GS_MAX_SLOTS                 48U

struct pvr_gs_slot_info {
   gl_varying_slot location;
   uint8_t comps;
   uint16_t offset_dw;
   enum glsl_base_type base_type;
   enum glsl_interp_mode interp;
};

struct pvr_gs_slot_table {
   struct pvr_gs_slot_info slots[PVR_GS_MAX_SLOTS];
   uint32_t count;
   uint32_t total_dwords;
};

/* The compute pass expands strips to lists. Use the first vertex of
 * each complete primitive and return the exclusive end of this run.
 */
static inline uint32_t
pvr_volcanic_gs_viewport_run(const struct pvr_volcanic_pipeline *pipe,
                             const uint32_t *map, uint32_t first,
                             uint32_t count, uint32_t *viewport)
{
   const uint32_t slot = pipe->graphics.gs_viewport_dw_plus_one;
   const uint32_t stride = pipe->graphics.gs_out_dwords;
   const uint32_t vertices = pipe->graphics.gs_out_verts_per_prim;
   assert(first < count && vertices && (count - first) % vertices == 0);
   if (!slot) {
      *viewport = 0;
      return count;
   }

   assert(map && slot <= stride);
   const uint32_t *indices = map + (slot - 1);
   *viewport = indices[first * stride];
   uint32_t end = first + vertices;
   while (end < count && indices[end * stride] == *viewport)
      end += vertices;
   return end;
}

struct pvr_volcanic_gs_vbo_desc {
   uint64_t addr;
   uint32_t stride;
   uint32_t size;
};

struct pvr_volcanic_gs_counts {
   uint32_t vertices[PVR_VOLCANIC_XFB_MAX_STREAMS];
};

struct pvr_volcanic_gs_compact_params {
   uint64_t counts_va;
   uint64_t offsets_va;
   uint64_t ibo_va;
   uint64_t draw_cmd_va;
   uint32_t slot_count;
   uint32_t capacity;
   uint32_t width;
   uint32_t ibo_cap_verts;
   uint32_t ibo_size_bytes;
   uint32_t block_count;
   uint64_t prefix_blocks_va;
};

/* The compute job owns disjoint slots in logical invocation order. Once
 * it completes the dense prefix never extends into an unread slot.
 */
static inline uint32_t
pvr_volcanic_compact_gs_stream(void *map, uint32_t stride, uint32_t stream,
                               const struct pvr_volcanic_gs_counts *counts,
                               uint32_t slots, uint32_t capacity, uint32_t width)
{
   uint8_t *data = map;
   uint32_t end = 0;
   for (uint32_t i = 0; i < slots; i++) {
      uint32_t n = MIN2(counts[i].vertices[stream], capacity);
      n -= n % width;
      const uint32_t start = i * capacity;
      if (n && start != end)
         memmove(data + (size_t)end * stride, data + (size_t)start * stride,
                 (size_t)n * stride);
      end += n;
   }
   return end;
}

struct pvr_volcanic_gs_params {
   uint64_t stream_va[PVR_VOLCANIC_XFB_MAX_STREAMS];
   uint64_t counts_va;
   uint64_t index_buf_va;
   uint64_t tes_vbo_va;
   uint64_t tess_coord_va;
   uint32_t slot_count;
   uint32_t first_prim;
   uint32_t instance_offset;
   uint32_t prim_count; /* Input primitives (patches after tessellation) per instance. */
   uint32_t first_patch;
   uint32_t first_vertex_or_index;
   int32_t vertex_offset;
   uint32_t first_instance;
   uint32_t input_topology;
   uint32_t index_type; /* 0=none, 1=u16, 2=u32, 3=u8 */
   uint32_t prim_restart;
   uint32_t index_count;
   uint32_t draw_id;
   struct pvr_volcanic_gs_vbo_desc vbos[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
};

struct pvr_volcanic_tess_patch_desc {
   uint32_t vtx_base;
   uint32_t idx_base;
   uint32_t vtx_count;
   uint32_t idx_count;
   uint32_t outer[4];
   uint32_t inner[2];
   uint32_t pad[2];
};

struct pvr_volcanic_tess_draw_cmd {
   uint32_t vtx_count;
   uint32_t idx_count;
   uint32_t overflow;
   uint32_t cpu_chunk_mode;
   uint32_t chunk_patch_start;
   uint32_t chunk_patch_end;
   union {
      struct pvr_volcanic_dce_non_indexed_draw_data ni;
      struct pvr_volcanic_dce_indexed_draw_data idx;
   } hw_draw;
};

/* Layout of bytes 0..35 MUST match TESS_PARAM_* in pvr_volcanic_tess_gen.cl. */
struct pvr_volcanic_tess_params {
   uint64_t draw_cmd_va;       /* offset 0 */
   uint64_t patch_desc_va;     /* offset 8 */
   uint64_t tess_coord_va;     /* offset 16 */
   uint64_t tess_ibo_va;       /* offset 24 */
   uint32_t tess_flags;        /* offset 32: spacing[1:0] | point<<2 | swap<<3 | grid<<4 | count_only<<5 */

   uint32_t patch_count;
   uint32_t prims_per_instance;
   uint32_t first_patch;
   uint32_t patch_cp;
   uint32_t first_vertex_or_index;
   int32_t vertex_offset;
   uint32_t first_instance;
   uint32_t index_type; /* 0=none, 1=u16, 2=u32, 3=u8 */
   uint32_t prim_restart;
   uint32_t index_count;
   uint32_t draw_id;
   uint32_t chunk_vtx_limit;
   uint32_t chunk_idx_limit;
   uint32_t tes_threads;

   uint64_t index_buf_va;
   uint64_t vs_scratch_va;
   uint64_t patch_buf_va;
   uint64_t tes_vbo_va;
   struct pvr_volcanic_gs_vbo_desc vbos[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
   uint64_t prefix_blocks_va;
};

struct pvr_volcanic_tess_pass_abort_entry {
   uint64_t draw_cmd_va;
   uint32_t hw_cnt_offset;
   uint32_t pad;
};

struct pvr_volcanic_tess_pass_abort_params {
   uint32_t draw_count;
   uint32_t normal_handle_count; /* 0: pure-tess hw_draw-zero only; >0: also switch DCE rdesc */
   uint64_t dce_rdesc_va;        /* VA of rdesc[0..7] when normal_handle_count > 0 */
   uint64_t normal_rdesc0;       /* DCE_RESIDENT_DESC0 for full handle table */
   uint64_t abort_rdesc0;        /* DCE_RESIDENT_DESC0 for 1-entry PPP_TERMINATE handle table */
   /* Followed immediately at offset 32 by draw_count entries. */
};

struct pvr_gs_vs_rewrite_ctx {
   const struct pvr_volcanic_pipeline *pipeline;
   const struct pvr_gs_slot_table *vs_to_gs;
   nir_variable *vs_out_var;
   nir_def *vs_out_patch; /* Outer index of vs_out_var if it is a 2D array. */
   nir_def *vs_out_global_va;
   nir_def *params_va;
   uint32_t vbos_param_off;
   nir_def *v_idx;
   nir_def *base_v;
   nir_def *inst_idx;
   nir_def *first_inst;
   nir_def *draw_id;
   nir_def *k_idx;
   nir_def *vbo_addr[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
   nir_def *vbo_stride[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
   nir_def *vbo_size[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
   nir_def *vbo_has[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
};

struct pvr_gs_body_rewrite_ctx {
   const struct pvr_gs_slot_table *vs_to_gs;
   const struct pvr_gs_slot_table *stream_out[PVR_VOLCANIC_XFB_MAX_STREAMS];
   nir_variable *vs_out_var;
   nir_variable *stream_count[PVR_VOLCANIC_XFB_MAX_STREAMS];
   nir_variable *stream_cur_var[PVR_VOLCANIC_XFB_MAX_STREAMS];
   nir_variable *stream_prev0_var[PVR_VOLCANIC_XFB_MAX_STREAMS];
   nir_variable *stream_prev1_var[PVR_VOLCANIC_XFB_MAX_STREAMS];
   nir_variable *stream_strip_len_var[PVR_VOLCANIC_XFB_MAX_STREAMS];
   nir_variable *emitted_verts_var;
   nir_def *prim_id;
   nir_def *invocation_id;
   nir_def *slot_base;
   nir_def *stream_vbo_va[PVR_VOLCANIC_XFB_MAX_STREAMS];
   enum mesa_prim output_prim;
   uint32_t max_vertices;
};

uint32_t pvr_gs_input_prim_verts(enum mesa_prim prim);
bool pvr_gs_output_prim_info(enum mesa_prim prim,
                             VkPrimitiveTopology *topo_out,
                             uint32_t *verts_per_prim_out);
const struct pvr_gs_slot_info *pvr_gs_find_slot(const struct pvr_gs_slot_table *tbl,
                                                gl_varying_slot loc);
void pvr_gs_add_slot(struct pvr_gs_slot_table *tbl,
                     gl_varying_slot loc,
                     uint8_t comps,
                     enum glsl_base_type base_type,
                     enum glsl_interp_mode interp);
void pvr_gs_add_var_slots(struct pvr_gs_slot_table *tbl,
                          const nir_variable *var,
                          bool arrayed_io);
void pvr_gs_finalize_slot_table(struct pvr_gs_slot_table *tbl);
static inline bool
pvr_volcanic_pre_rast_preserve_outputs(const struct pvr_volcanic_pipeline *pipeline,
                                       const nir_shader *fs_nir)
{
   if (fs_nir)
      return false;
   if (pipeline->graphics.is_library)
      return true;
   const bool static_rast_discard =
      pipeline->graphics.rasterizer_discard &&
      !BITSET_TEST(pipeline->graphics.dynamic_states,
                   MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE);
   return !static_rast_discard &&
          (pipeline->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) != 0U;
}

void pvr_gs_prune_dead_output_slots(struct pvr_gs_slot_table *tbl,
                                    nir_shader *fs_nir,
                                    const nir_shader *producer_nir,
                                    bool preserve_outputs);
void pvr_gs_collect_intrinsics(nir_function_impl *impl, struct util_dynarray *out);
void pvr_gs_coalesce_vs_load_inputs(nir_function_impl *vs_impl);
void pvr_gs_collect_slots_from_shader_inputs(const nir_shader *nir,
                                             struct pvr_gs_slot_table *tbl,
                                             bool include_pos_fallback,
                                             bool skip_patch);
void pvr_gs_collect_slots_from_shader_outputs(const nir_shader *nir,
                                              struct pvr_gs_slot_table *tbl,
                                              bool skip_patch);
unsigned pvr_gs_type_size_vec4(const struct glsl_type *type, bool bindless);
nir_def *pvr_gs_addr_add(nir_builder *b, nir_def *base_va, nir_def *byte_off);
nir_def *pvr_gs_addr_add_imm(nir_builder *b, nir_def *base_va, uint32_t byte_off);
nir_def *pvr_gs_load_u32(nir_builder *b, nir_def *base_va, uint32_t byte_off);
nir_def *pvr_gs_load_u64(nir_builder *b, nir_def *base_va, uint32_t byte_off);
nir_def *pvr_gs_load_va_preamble(nir_builder *b, uint32_t sh_start);
bool pvr_gs_rewrite_vs_intrinsics(nir_builder *b,
                                  nir_intrinsic_instr *intr,
                                  void *data);
bool pvr_gs_lower_body(nir_function_impl *impl, nir_variable *inputs,
                       const struct pvr_gs_slot_table *vs_to_gs,
                       const struct pvr_gs_slot_table *gs_out,
                       struct pvr_volcanic_pipeline *pipeline);
nir_def *pvr_gs_fetch_vertex_index(nir_builder *b,
                                   nir_def *raw_idx,
                                   nir_def *first_v,
                                   nir_def *vertex_offset,
                                   nir_def *index_buf_va,
                                   nir_def *index_type,
                                   nir_def *prim_restart,
                                   nir_def *index_count,
                                   nir_variable *valid_var);
void pvr_gs_copy_stream0_xfb_info(nir_shader *dst, const nir_shader *src);
nir_shader *pvr_gs_build_post_gs_vs(pco_ctx *ctx,
                                    struct pvr_volcanic_pipeline *pipeline,
                                    const struct pvr_gs_slot_table *gs_out,
                                    const nir_shader *gs_nir,
                                    void *mem_ctx,
                                    uint32_t out_va_sh_start);

VkResult pvr_volcanic_compile_compute_nir_ex(
   struct pvr_device *device,
   struct vk_pipeline_layout *layout,
   VkShaderStageFlags desc_stage_mask,
   nir_shader *cs_nir,
   pco_data cs_data,
   uint32_t gs_params_sh_start,
   uint32_t gs_params_sh_count,
   const VkAllocationCallbacks *allocator,
   void *mem_ctx,
   struct pvr_volcanic_pipeline **pipeline_out);

VkResult pvr_volcanic_compile_compute_nir(
   struct pvr_device *device,
   struct vk_pipeline_layout *layout,
   nir_shader *cs_nir,
   pco_data cs_data,
   uint32_t gs_params_sh_start,
   uint32_t gs_params_sh_count,
   const VkAllocationCallbacks *allocator,
   void *mem_ctx,
   struct pvr_volcanic_pipeline **pipeline_out);

VkResult pvr_volcanic_build_gs_shaders(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   const VkGraphicsPipelineCreateInfo *info,
   nir_shader *vs_nir,
   nir_shader *gs_nir,
   nir_shader *fs_nir,
   bool vs_robust,
   bool gs_robust,
   const VkAllocationCallbacks *allocator,
   void *mem_ctx,
   nir_shader **post_gs_vs_out,
   pco_data *post_gs_vs_data_out);

VkResult pvr_volcanic_get_gs_compact_pipelines(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline **prefix_block_out,
   struct pvr_volcanic_pipeline **prefix_scan_blocks_out,
   struct pvr_volcanic_pipeline **prefix_add_out,
   struct pvr_volcanic_pipeline **idx_fill_out);

VkResult pvr_volcanic_get_gs_compact_fused_pipeline(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline **pipeline_out);

VkResult pvr_volcanic_get_tess_gen_pipeline(
   struct pvr_device *device,
   uint32_t tess_domain,
   struct pvr_volcanic_pipeline **pipeline_out);
VkResult pvr_volcanic_get_tess_prefix_pipeline(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline **pipeline_out);
VkResult pvr_volcanic_get_tess_prefix_parallel_pipelines(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline **block_out,
   struct pvr_volcanic_pipeline **scan_blocks_out,
   struct pvr_volcanic_pipeline **add_out);
VkResult pvr_volcanic_get_tess_pass_abort_pipeline(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline **pipeline_out);

VkResult pvr_volcanic_build_tess_shaders(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   const VkGraphicsPipelineCreateInfo *info,
   nir_shader *vs_nir,
   nir_shader *tcs_nir,
   nir_shader *tes_nir,
   nir_shader *gs_nir,
   nir_shader *fs_nir,
   bool vs_robust,
   bool tcs_robust,
   bool tes_robust,
   bool gs_robust,
   const VkAllocationCallbacks *allocator,
   void *mem_ctx,
   nir_shader **post_tess_vs_out,
   pco_data *post_tess_vs_data_out);

struct pvr_volcanic_clear_targets {
   const VkClearColorValue *colors[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint32_t color_mask;
   bool opaque;
};

static inline struct pvr_volcanic_clear_targets
pvr_volcanic_select_clear_targets(const VkFormat *formats,
                                  unsigned count,
                                  const VkClearAttachment *attachments)
{
   struct pvr_volcanic_clear_targets targets = { 0 };
   uint32_t bound = 0;

   /* Both render paths have already mapped views into subpass color slots. */
   for (unsigned i = 0; i < ARRAY_SIZE(targets.colors); i++) {
      if (formats[i] != VK_FORMAT_UNDEFINED)
         bound |= BITFIELD_BIT(i);
   }
   for (unsigned a = 0; a < count; a++) {
      if (!(attachments[a].aspectMask & VK_IMAGE_ASPECT_COLOR_BIT))
         continue;
      const unsigned i = attachments[a].colorAttachment;
      if (i < ARRAY_SIZE(targets.colors) && (bound & BITFIELD_BIT(i))) {
         targets.colors[i] = &attachments[a].clearValue.color;
         targets.color_mask |= BITFIELD_BIT(i);
      }
   }

   /* An opaque tag can discard earlier shading for *all* outputs. */
   targets.opaque = bound && targets.color_mask == bound;
   return targets;
}

static inline struct pvr_volcanic_dce_non_indexed_draw_data
pvr_volcanic_clear_draw(const VkClearRect *rect)
{
   /* One triangle per view-relative layer. Multiview already has a separate
    * render per view and uses baseArrayLayer = 0, layerCount = 1.
    */
   return (struct pvr_volcanic_dce_non_indexed_draw_data){
      .first_vertex = 3 * rect->baseArrayLayer,
      .vertex_count = 3 * rect->layerCount,
      .instance_count = 1,
   };
}

struct pvr_volcanic_mrt_rt {
   bool in_tile_buffer;
   uint8_t pout_or_tb;
   uint8_t offset_dw;
   uint8_t dwords;
};

struct pvr_volcanic_mrt_layout {
   struct pvr_volcanic_mrt_rt rts[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint32_t onchip_dwords;
   uint32_t tile_buffer_regs;
   uint32_t num_tile_buffers;
};

static inline uint32_t
pvr_volcanic_clear_preserve_pouts(const struct pvr_volcanic_mrt_layout *mrt,
                                  uint32_t color_mask)
{
   uint32_t preserve = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(mrt->rts); i++) {
      const struct pvr_volcanic_mrt_rt *rt = &mrt->rts[i];
      if (!(color_mask & BITFIELD_BIT(i)) && !rt->in_tile_buffer && rt->dwords)
         preserve |= BITFIELD_MASK(rt->dwords) << rt->pout_or_tb;
   }
   return preserve;
}

static inline int
pvr_volcanic_mrt_alloc_slot(uint32_t *mask,
                            uint32_t max_out_regs,
                            uint32_t dwords)
{
   const uint32_t align = (dwords >= 2U) ? 2U : 1U;
   const uint32_t span_mask = BITFIELD_MASK(dwords);

   if (dwords > max_out_regs)
      return -1;

   for (uint32_t pos = 0U; pos <= (max_out_regs - dwords); pos += align) {
      if (((*mask >> pos) & span_mask) == 0U) {
         *mask |= span_mask << pos;
         return (int)pos;
      }
   }

   return -1;
}

static inline uint32_t
pvr_volcanic_get_pbe_accum_dwords_fast(VkFormat fmt)
{
   enum { PVR_VOLCANIC_ACCUM_DW_LUT_SIZE = 192U };
   static uint8_t lut[PVR_VOLCANIC_ACCUM_DW_LUT_SIZE];
   const uint32_t idx = (uint32_t)fmt;
   if (likely(idx < PVR_VOLCANIC_ACCUM_DW_LUT_SIZE)) {
      const uint8_t cached = __atomic_load_n(&lut[idx], __ATOMIC_RELAXED);
      if (likely(cached != 0U))
         return cached;
   }
   const uint32_t dw =
      DIV_ROUND_UP(pvr_get_pbe_accum_format_size_in_bytes(fmt), 4U);
   if (idx < PVR_VOLCANIC_ACCUM_DW_LUT_SIZE && dw > 0U && dw <= 255U)
      __atomic_store_n(&lut[idx], (uint8_t)dw, __ATOMIC_RELAXED);
   return dw;
}

static inline void
pvr_volcanic_alloc_mrt_layout(const struct pvr_device_info *dev_info,
                              const VkFormat *formats,
                              unsigned rt_count,
                              struct pvr_volcanic_mrt_layout *out)
{
   memset(out, 0, sizeof(*out));
   const uint32_t max_out_regs =
      (dev_info && PVR_HAS_FEATURE(dev_info, eight_output_registers)) ? 8U : 4U;
   if (likely(rt_count == 1U)) {
      const VkFormat fmt = formats[0];
      if (likely(fmt != VK_FORMAT_UNDEFINED)) {
         const uint32_t fmt_dwords = pvr_volcanic_get_pbe_accum_dwords_fast(fmt);
         const uint32_t dwords = CLAMP(fmt_dwords, 1U, max_out_regs);
         out->rts[0] = (struct pvr_volcanic_mrt_rt){
            .in_tile_buffer = false,
            .pout_or_tb = 0U,
            .offset_dw = 0U,
            .dwords = (uint8_t)dwords,
         };
         out->onchip_dwords = dwords;
         out->tile_buffer_regs = dwords;
      }
      return;
   }
   const unsigned count = MIN2(rt_count, PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);

   uint32_t onchip_mask = 0U;
   uint32_t tb_masks[PVR_MAX_TILE_BUFFER_COUNT] = { 0U };

   for (unsigned a = 0U; a < count; a++) {
      const VkFormat fmt = formats[a];
      if (fmt == VK_FORMAT_UNDEFINED)
         continue;
      const uint32_t fmt_dwords = pvr_volcanic_get_pbe_accum_dwords_fast(fmt);
      const uint32_t dwords = CLAMP(fmt_dwords, 1U, max_out_regs);

      int pos = pvr_volcanic_mrt_alloc_slot(&onchip_mask, max_out_regs, dwords);
      if (pos >= 0) {
         out->rts[a] = (struct pvr_volcanic_mrt_rt){
            .in_tile_buffer = false,
            .pout_or_tb = (uint8_t)pos,
            .offset_dw = 0U,
            .dwords = (uint8_t)dwords,
         };
         out->onchip_dwords = MAX2(out->onchip_dwords, (uint32_t)pos + dwords);
         out->tile_buffer_regs =
            MAX2(out->tile_buffer_regs, (uint32_t)pos + dwords);
         continue;
      }

      uint32_t tb = 0U;
      for (; tb < out->num_tile_buffers; tb++) {
         pos = pvr_volcanic_mrt_alloc_slot(&tb_masks[tb], max_out_regs, dwords);
         if (pos >= 0)
            break;
      }

      if (tb == out->num_tile_buffers) {
         assert(out->num_tile_buffers < PVR_MAX_TILE_BUFFER_COUNT);
         tb = MIN2(out->num_tile_buffers, PVR_MAX_TILE_BUFFER_COUNT - 1U);
         if (out->num_tile_buffers < PVR_MAX_TILE_BUFFER_COUNT)
            out->num_tile_buffers++;
         pos = pvr_volcanic_mrt_alloc_slot(&tb_masks[tb], max_out_regs, dwords);
         assert(pos >= 0);
      }

      const uint32_t off = (pos >= 0) ? (uint32_t)pos : 0U;
      out->rts[a] = (struct pvr_volcanic_mrt_rt){
         .in_tile_buffer = true,
         .pout_or_tb = (uint8_t)tb,
         .offset_dw = (uint8_t)off,
         .dwords = (uint8_t)dwords,
      };
      out->tile_buffer_regs = MAX2(out->tile_buffer_regs, off + dwords);
   }
}

void pvr_volcanic_cmd_buffer_build_submit_bo_cache(
   struct pvr_volcanic_cmd_buffer *cmd_buffer);
void pvr_volcanic_bo_manifest_unref(
   struct pvr_device *device,
   struct pvr_volcanic_bo_manifest *manifest);

bool pvr_volcanic_image_view_byte_range(const struct pvr_image *image,
                                        const struct pvr_image_view *iview,
                                        bool single_subresource,
                                        uint64_t *addr_out,
                                        uint64_t *size_out);

#endif /* PVR_VOLCANIC_PRIVATE_H */
