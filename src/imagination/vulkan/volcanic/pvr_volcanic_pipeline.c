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

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_deref.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/shader_enums.h"
#include "hwdef/pvr_hw_utils.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pco/pco.h"
#include "pco/pco_data.h"
#include "pco/pco_volcanic_isa.h"
#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_debug.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_diag_telemetry.h"
#include "pvr_volcanic_private.h"
#include "pvr_volcanic_shader_layout.h"
#include "util/bitset.h"
#include "util/blob.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/u_debug.h"
#include "vk_blend.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_shader_module.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"
#include "vk_pipeline_layout.h"
#include "vk_util.h"

#define PVR_VOLCANIC_GFX_CACHE_MAGIC        0x50564731U /* "PVG1" */
#define PVR_VOLCANIC_GFX_AUX_CACHE_MAGIC    0x50564741U /* "PVGA" */
#define PVR_VOLCANIC_CS_CACHE_MAGIC         0x50564331U /* "PVC1" */
#define PVR_VOLCANIC_GPL_VS_CACHE_MAGIC     0x50564756U /* "PVGV" */
#define PVR_VOLCANIC_GPL_FS_CACHE_MAGIC     0x50564746U /* "PVGF" */
#define PVR_VOLCANIC_GPL_PROLOG_CACHE_MAGIC    0x50564750U /* "PVGP" */
#define PVR_VOLCANIC_GPL_EPILOG_CACHE_MAGIC    0x50564745U /* "PVGE" */
#define PVR_VOLCANIC_GPL_DEPTH_LTO_CACHE_MAGIC 0x50564744U /* "PVGD" */
#define PVR_VOLCANIC_CACHE_VERSION             55U

/* Take ownership of the returned reference, which may be an existing
 * binary after a concurrent insertion. Readers hold independent references.
 */
static void pvr_volcanic_retain_binary(struct pvr_device *device,
                                       struct vk_pipeline_cache *cache,
                                       struct vk_pipeline_cache_object *obj)
{
   struct pvr_volcanic_pipeline_cache *mem = &device->volcanic.mem_cache;
   struct vk_raw_data_cache_object *raw =
      container_of(obj, struct vk_raw_data_cache_object, base);

   if (cache != mem->cache || raw->data_size > PVR_VOLCANIC_PIPELINE_CACHE_BYTES) {
      vk_pipeline_cache_object_unref(&device->vk, obj);
      return;
   }

   simple_mtx_lock(&mem->mtx);
   while (mem->count == ARRAY_SIZE(mem->entries) ||
          mem->bytes + raw->data_size > PVR_VOLCANIC_PIPELINE_CACHE_BYTES) {
      struct vk_raw_data_cache_object *old = mem->entries[mem->first];
      mem->first = (mem->first + 1) % ARRAY_SIZE(mem->entries);
      mem->count--;
      mem->bytes -= old->data_size;
      vk_pipeline_cache_object_unref(&device->vk, &old->base);
   }
   mem->entries[(mem->first + mem->count) % ARRAY_SIZE(mem->entries)] = raw;
   mem->count++;
   mem->bytes += raw->data_size;
   simple_mtx_unlock(&mem->mtx);
}

static void pvr_volcanic_cache_binary(struct pvr_device *device,
                                      struct vk_pipeline_cache *cache,
                                      const blake3_hash key,
                                      const void *data,
                                      size_t size)
{
   struct vk_raw_data_cache_object *raw = vk_raw_data_cache_object_create(
      &device->vk, key, sizeof(blake3_hash), data, size);
   if (raw)
      pvr_volcanic_retain_binary(device, cache,
                                 vk_pipeline_cache_add_object(cache, &raw->base));
}

static struct vk_pipeline_cache_object *
pvr_volcanic_lookup_binary(struct pvr_device *device,
                           struct vk_pipeline_cache *cache,
                           const blake3_hash key,
                           bool *hit)
{
   struct vk_pipeline_cache_object *obj = vk_pipeline_cache_lookup_object(
      cache, key, sizeof(blake3_hash), &vk_raw_data_cache_object_ops, hit);

   /* A disk hit is also an insertion into the weak cache. */
   if (obj && !*hit && cache == device->volcanic.mem_cache.cache)
      pvr_volcanic_retain_binary(device, cache, vk_pipeline_cache_object_ref(obj));

   return obj;
}

struct pvr_volcanic_gfx_cache_header {
   uint32_t magic;
   uint32_t version;
   uint32_t stage_mask;
   uint32_t vs_nir_instr_count;
   uint32_t fs_nir_instr_count;
   uint32_t vs_binary_size;
   uint32_t fs_binary_size;
   uint32_t aux_size;

   pco_gfx_ubo_sh vs_ubo_sh;
   pco_gfx_ubo_sh fs_ubo_sh;
   uint32_t vs_const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
   uint32_t vs_const_pool_count;
   uint32_t vs_const_pool_sh_start;
   uint32_t fs_const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
   uint32_t fs_const_pool_count;
   uint32_t fs_const_pool_sh_start;
   pco_range vs_view_index;
   pco_range fs_view_index;

   /* Vertex stage metadata */
   bool has_xfb;
   uint8_t xfb_buffers_written;
   uint32_t xfb_strides[PVR_XFB_MAX_BUFFERS];
   pco_range vs_xfb_range;
   uint32_t vs_attrib_vi_start[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
   uint32_t vs_attrib_vi_dwords[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
   bool vs_has_psiz;
   bool vs_has_viewport;
   bool vs_has_layer;
   bool vs_writes_memory;
   bool pre_raster_writes_memory;
   bool vs_reads_global_mem;
   bool vs_uses_non_ubo_desc;
   uint64_t vs_non_ubo_bindings[PVR_MAX_DESCRIPTOR_SETS];
   uint16_t vs_clip_cull_planes;
   uint32_t vs_output_clip_planes;
   uint8_t vs_fullscreen_cover;
   pco_range vs_point_sampler;
   uint32_t vs_usc_temps;
   uint32_t vs_usc_vtxins;
   uint32_t vs_usc_vtxouts;
   uint32_t vs_usc_shareds;
   uint32_t vs_entry_offset;
   uint32_t vs_preamble_offset;
   uint32_t vs_preamble_temps;
   bool vs_has_preamble;
   struct pvr_volcanic_vertex_pds_info vertex_pds_info;
   bool vs_desc_set_used[PVR_MAX_DESCRIPTOR_SETS];
   bool vs_desc_set_in_memory[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_dyn_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_dyn_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t storage_image_used[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t storage_image_writable[PVR_MAX_DESCRIPTOR_SETS];
   bool storage_image_unknown;
   uint32_t vs_push_const_start;
   uint32_t vs_push_const_count;
   uint32_t vs_scratch_size;
   uint32_t vs_scratch_start;
   uint32_t vs_scratch_count;
   uint32_t vs_spill_size;
   uint32_t vs_spill_start;
   uint32_t vs_spill_count;
   uint32_t vs_f32_linear;
   uint32_t vs_f32_npc;
   uint32_t vs_f32_flat;

   /* Fragment stage metadata */
   bool generate_prim_id;
   bool fs_uses_fbfetch;
   uint32_t fs_fragcoord_vp_start;
   uint32_t fs_fragcoord_vp_count;
   uint32_t fs_blend_consts_start;
   uint32_t fs_blend_consts_count;
   uint8_t fs_blend_consts_needed;
   pco_range fs_point_sampler;
   pco_range fs_ia_sampler;
   uint32_t fs_usc_temps;
   uint32_t fs_usc_coeffs;
   uint32_t fs_usc_shareds;
   uint32_t fs_entry_offset;
   uint32_t fs_preamble_offset;
   uint32_t fs_preamble_temps;
   bool fs_has_preamble;
   bool fs_uses_w;
   bool fs_uses_z;
   bool fs_uses_depth_feedback;
   bool fs_uses_discard;
   bool fs_has_discard_or_mask;
   bool fs_cb_dyn_unsafe;
   bool fs_writes_memory;
   uint8_t fs_color_write_mask;
   uint8_t fs_cb_opaque_full_mask;
   uint8_t fs_uncond_color_mask;
   bool fs_sample_rate;
   bool fs_desc_set_used[PVR_MAX_DESCRIPTOR_SETS];
   bool fs_desc_set_in_memory[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t fs_non_ubo_bindings[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_dyn_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_dyn_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_push_const_start;
   uint32_t fs_push_const_count;
   uint32_t fs_meta_start;
   uint32_t fs_meta_count;
   uint32_t fs_tile_buffers_start;
   uint32_t fs_tile_buffers_count;
   uint32_t fs_front_face_op_start;
   uint32_t fs_front_face_op_count;
   uint32_t fs_scratch_size;
   uint32_t fs_scratch_start;
   uint32_t fs_scratch_count;
   uint32_t fs_spill_size;
   uint32_t fs_spill_start;
   uint32_t fs_spill_count;
};

struct pvr_volcanic_cs_cache_header {
   uint32_t magic;
   uint32_t version;
   uint32_t binary_size;
   uint32_t workgroup_size[3];
   uint32_t subgroup_size;
   uint32_t shared_size;
   uint32_t nir_instr_count;
   uint32_t usc_temps;
   uint32_t usc_vtxins;
   uint32_t usc_coeffs;
   uint32_t usc_shareds;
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
   uint64_t storage_image_used[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t storage_image_writable[PVR_MAX_DESCRIPTOR_SETS];
   bool storage_image_unknown;
   pco_range desc_set_ranges[PVR_MAX_DESCRIPTOR_SETS];
   pco_range dynamic_desc_set_ranges[PVR_MAX_DESCRIPTOR_SETS];
   pco_range scratch_info;
   uint32_t scratch_size;
   pco_range spill_info;
   uint32_t spill_size;
   pco_range point_sampler;
   pco_range push_consts_range;
   pco_range num_workgroups_range;
   uint32_t usc_base_shareds;
   uint32_t ubo_sh_span_count;
   pco_ubo_sh_span ubo_sh_spans[PCO_VOLCANIC_MAX_UBO_SH_SPANS];
   uint32_t const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
   uint32_t const_pool_count;
   uint32_t const_pool_sh_start;
   bool has_local_id;
   uint32_t local_id_reg;
   uint32_t workgroup_id_reg;
   uint8_t wgid_comps;
   uint32_t gs_params_sh_start;
   uint32_t gs_params_sh_count;
};

enum pvr_volcanic_gfx_aux_pipe_slot {
   PVR_VOLCANIC_GFX_AUX_TCS_CS = 0,
   PVR_VOLCANIC_GFX_AUX_TESS_GEN = 1,
   PVR_VOLCANIC_GFX_AUX_TES_CS = 2,
   PVR_VOLCANIC_GFX_AUX_GS_CS = 3,
   PVR_VOLCANIC_GFX_AUX_PIPE_COUNT = 4,
};

struct pvr_volcanic_gfx_aux_cache_header {
   uint32_t magic;
   uint32_t total_size;

   VkPrimitiveTopology topology;

   bool has_gs;
   VkPrimitiveTopology gs_input_topology;
   VkPrimitiveTopology gs_output_topology;
   uint32_t gs_invocations;
   uint32_t gs_out_dwords;
   uint32_t gs_viewport_dw_plus_one;
   uint32_t gs_out_verts_per_prim;
   uint32_t gs_slot_capacity;
   uint32_t vs_gs_out_va_start;
   uint32_t vs_gs_out_va_count;
   uint8_t gs_xfb_streams_written;
   uint8_t gs_xfb_buffers[PVR_VOLCANIC_XFB_MAX_STREAMS];
   uint32_t gs_xfb_strides[PVR_XFB_MAX_BUFFERS];
   uint32_t gs_xfb_stream_dwords[PVR_VOLCANIC_XFB_MAX_STREAMS];
   uint32_t gs_xfb_output_count;
   struct pvr_volcanic_gs_xfb_output gs_xfb_outputs[PVR_XFB_MAX_TOTAL_VARYINGS];

   bool is_tess;
   bool tess_ccw;
   bool tess_point_mode;
   bool tess_has_gs;
   bool tess_eval_vs;
   bool tess_use_global_vs;
   uint8_t tess_domain;
   uint8_t tess_spacing;
   uint8_t tess_grid_level;
   uint8_t tess_max_level;
   uint8_t tess_tcs_out_cp;
   uint8_t tess_patch_cp_static;
   uint8_t tess_domain_origin_static;
   uint32_t tess_vs_out_dwords;
   uint32_t tess_vtx_out_dwords;
   uint32_t tess_patch_out_dwords;
   uint32_t tess_patch_stride_dw;
   uint32_t tess_tes_out_dwords;
   uint32_t tess_patch_buf_total_dw;

   uint32_t sub_pipe_mask;
   uint32_t sub_pipe_blob_size[PVR_VOLCANIC_GFX_AUX_PIPE_COUNT];
};

static void
pvr_volcanic_hash_pipeline_layout(struct mesa_blake3 *ctx,
                                  const struct vk_pipeline_layout *layout)
{
   uint32_t has_layout = layout != NULL ? 1U : 0U;
   _mesa_blake3_update(ctx, &has_layout, sizeof(has_layout));
   if (!layout)
      return;

   const bool null_descriptor = layout->base.device->enabled_features.nullDescriptor;
   const bool robust_image_access2 =
      layout->base.device->enabled_features.robustImageAccess2;
   const bool robust_gfx_ssbos =
      container_of(layout->base.device, struct pvr_device, vk)->volcanic.robust_gfx_ssbos;
   _mesa_blake3_update(ctx, &null_descriptor, sizeof(null_descriptor));
   _mesa_blake3_update(ctx, &robust_image_access2, sizeof(robust_image_access2));
   _mesa_blake3_update(ctx, &robust_gfx_ssbos, sizeof(robust_gfx_ssbos));
   _mesa_blake3_update(ctx, &layout->set_count, sizeof(layout->set_count));
   _mesa_blake3_update(ctx, &layout->push_range_count,
                       sizeof(layout->push_range_count));
   for (uint32_t u = 0U; u < layout->push_range_count; u++) {
      const VkPushConstantRange *r = &layout->push_ranges[u];
      uint32_t pr[3] = { r->stageFlags, r->offset, r->size };
      _mesa_blake3_update(ctx, pr, sizeof(pr));
   }

   for (uint32_t s = 0U; s < layout->set_count; s++) {
      uint32_t present = layout->set_layouts[s] != NULL ? 1U : 0U;
      _mesa_blake3_update(ctx, &present, sizeof(present));
      if (!present)
         continue;

      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
      uint32_t sl_meta[] = {
         set_layout->stage_flags,
         set_layout->size,
         set_layout->dynamic_buffer_count,
         set_layout->binding_count,
         set_layout->in_memory,
         set_layout->in_memory_for_size,
      };
      _mesa_blake3_update(ctx, sl_meta, sizeof(sl_meta));
      for (uint32_t b = 0U; b < set_layout->binding_count; b++) {
         const struct pvr_descriptor_set_layout_binding *lb =
            &set_layout->bindings[b];
         /* Shaders also embed texture heap slots. The descriptor buffer
          * stride alone does not distinguish banked sampler layouts.
          */
         uint32_t lb_meta[] = {
            (uint32_t)lb->type,
            lb->offset,
            lb->stride,
            lb->descriptor_count,
            lb->dynamic_buffer_idx,
            lb->tex_state_offset,
            lb->tex_state_stride,
            lb->mutable_types_mask,
            lb->flags,
         };
         _mesa_blake3_update(ctx, lb_meta, sizeof(lb_meta));
      }
   }
}

static bool
pvr_volcanic_stage_can_hash(const VkPipelineShaderStageCreateInfo *info)
{
   if (!info)
      return false;
   if (info->module != VK_NULL_HANDLE)
      return true;
   if (vk_find_struct_const(info->pNext, SHADER_MODULE_CREATE_INFO) != NULL)
      return true;
   if (vk_find_struct_const(info->pNext,
                            PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT) != NULL)
      return true;
   return false;
}

static bool
pvr_volcanic_pipeline_robust_buffer_access(const struct pvr_device *device,
                                           const void *pipeline_pNext,
                                           const void *stage_pNext)
{
   struct vk_pipeline_robustness_state rs;
   vk_pipeline_robustness_state_fill(&device->vk.robustness_state,
                                     &rs,
                                     pipeline_pNext,
                                     stage_pNext);
   return rs.storage_buffers !=
             VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
          rs.uniform_buffers !=
             VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
}

static bool pvr_volcanic_needs_depth_clamp(const struct pvr_volcanic_pipeline *pipeline)
{
   /* Dynamic DEPTH_CLAMP_ENABLE compiles the fast unclamped FS by default
    * and lazily builds a clamped FS variant only if a draw actually enables
    * depth clamping without depth clipping on a depth/stencil attachment.
    */
   return !BITSET_TEST(pipeline->graphics.dynamic_states,
                       MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE) &&
          pipeline->graphics.depth_clamp_enable;
}

static bool
pvr_volcanic_can_lazy_depth_clamp(const struct pvr_volcanic_pipeline *pipeline,
                                  const nir_shader *vs,
                                  const nir_shader *fs)
{
   if (!fs ||
       !BITSET_TEST(pipeline->graphics.dynamic_states,
                    MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE) ||
       fs->info.fs.early_fragment_tests ||
       (vs && (vs->info.outputs_written & VARYING_BIT_VIEWPORT)))
      return false;

   if (!BITSET_TEST(pipeline->graphics.dynamic_states,
                    MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE) &&
       pipeline->graphics.depth_clip_enable == VK_MESA_DEPTH_CLIP_ENABLE_TRUE)
      return false;

   return true;
}

struct pvr_volcanic_clamp_state {
   mtx_t lock;
   struct pvr_volcanic_pipeline *pipe;
   bool failed;
   void *mem_ctx;
   uint8_t *fs_nir_blob;
   size_t fs_nir_size;
   pco_data fs_data;
   pco_data vs_data;
   struct vk_pipeline_layout *layout;
   unsigned clip_xy_loc;
   uint32_t fs_vp_start;
   uint32_t fs_vp_count;
};

static uint32_t
pvr_volcanic_compute_cache_flags(bool cs_robust)
{
   return (cs_robust ? 1U : 0U) |
          (debug_get_bool_option("PVR_VOLCANIC_WIDE_SHMEM", true) ? 2U : 0U) |
          (pco_volcanic_paired_mma_enabled() ? 4U : 0U) |
          (pco_volcanic_address_ivs_enabled() ? 8U : 0U) |
          (pco_volcanic_dual_batch_enabled() ? 16U : 0U) |
          (debug_get_bool_option("PVR_VOLCANIC_DMA_LD_BATCH", true) ? 32U : 0U) |
          (pco_volcanic_elide_array_tao() ? 64U : 0U) |
          ((pco_volcanic_dot_tree_width() & 0xfU) << 8);
}

static inline bool
pvr_cache_add_size(size_t *total, size_t add)
{
   if (add > SIZE_MAX - *total)
      return false;
   *total += add;
   return true;
}

static inline bool
pvr_cache_add_array_size(size_t *total, size_t count, size_t max_count,
                         size_t elem_size)
{
   if (count > max_count)
      return false;
   if (elem_size != 0U && count > (SIZE_MAX - *total) / elem_size)
      return false;
   *total += count * elem_size;
   return true;
}

static inline bool
pvr_cache_range_nonzero(pco_range r)
{
   return r.start != 0U || r.count != 0U || r.stride != 0U;
}

struct pvr_cache_reader {
   const uint8_t *data;
   size_t size;
   size_t off;
};

static inline bool
pvr_cache_read_bytes(struct pvr_cache_reader *r, void *dst, size_t len)
{
   if (len > r->size - r->off)
      return false;
   if (len > 0U)
      memcpy(dst, r->data + r->off, len);
   r->off += len;
   return true;
}

static inline bool
pvr_cache_read_array(struct pvr_cache_reader *r, void *dst,
                     size_t count, size_t max_count, size_t elem_size)
{
   if (count > max_count)
      return false;
   const size_t rem = r->size - r->off;
   if (elem_size != 0U && count > rem / elem_size)
      return false;
   const size_t bytes = count * elem_size;
   if (bytes > 0U)
      memcpy(dst, r->data + r->off, bytes);
   r->off += bytes;
   return true;
}

static inline void
pvr_cache_write_bytes(uint8_t *dst, size_t *off, const void *src, size_t len)
{
   if (len > 0U)
      memcpy(dst + *off, src, len);
   *off += len;
}

/* Compact wire header for CS cache entries (PVC1). Variable-length active
 * descriptor ranges, optional pco_range fields, ubo_sh_spans, and const_pool
 * follow immediately in order. */
#define PVR_VOLCANIC_CS_CACHE_FLAG_HAS_WGID       (1U << 0)
#define PVR_VOLCANIC_CS_CACHE_FLAG_GLOBAL_SHMEM   (1U << 1)
#define PVR_VOLCANIC_CS_CACHE_FLAG_LOCAL_SHMEM    (1U << 2)
#define PVR_VOLCANIC_CS_CACHE_FLAG_USES_BARRIERS  (1U << 3)
#define PVR_VOLCANIC_CS_CACHE_FLAG_HAS_LOCAL_ID   (1U << 4)
#define PVR_VOLCANIC_CS_CACHE_FLAG_SG_SHIFT       5U
#define PVR_VOLCANIC_CS_CACHE_FLAG_SG_MASK        (0x3U << PVR_VOLCANIC_CS_CACHE_FLAG_SG_SHIFT)
#define PVR_VOLCANIC_CS_CACHE_FLAG_SG_32          (1U << PVR_VOLCANIC_CS_CACHE_FLAG_SG_SHIFT)
#define PVR_VOLCANIC_CS_CACHE_FLAG_SG_64          (2U << PVR_VOLCANIC_CS_CACHE_FLAG_SG_SHIFT)
#define PVR_VOLCANIC_CS_CACHE_FLAG_SG_128         (3U << PVR_VOLCANIC_CS_CACHE_FLAG_SG_SHIFT)
#define PVR_VOLCANIC_CS_CACHE_FLAG_HAS_PREAMBLE   (1U << 7)
#define PVR_VOLCANIC_CS_CACHE_FLAG_MASK           0xffU

#define PVR_VOLCANIC_CS_CACHE_RANGE_SCRATCH       (1U << 0)
#define PVR_VOLCANIC_CS_CACHE_RANGE_SPILL         (1U << 1)
#define PVR_VOLCANIC_CS_CACHE_RANGE_POINT_SAMPLER (1U << 2)
#define PVR_VOLCANIC_CS_CACHE_RANGE_PUSH_CONSTS   (1U << 3)
#define PVR_VOLCANIC_CS_CACHE_RANGE_NUM_WG        (1U << 4)
#define PVR_VOLCANIC_CS_CACHE_RANGE_MASK          0x1fU

#define PVR_VOLCANIC_CS_DESC_MASK_ALL ((1U << PVR_MAX_DESCRIPTOR_SETS) - 1U)

struct pvr_volcanic_cs_cache_wire_header {
   uint32_t magic;
   uint32_t version;
   uint32_t binary_size;
   uint32_t workgroup_size[3];
   uint32_t shared_size;
   uint32_t nir_instr_count;
   uint32_t usc_temps;
   uint32_t usc_vtxins;
   uint32_t usc_coeffs;
   uint32_t usc_shareds;
   uint32_t entry_offset;
   uint32_t global_shmem_sh_start;
   uint32_t global_shmem_size;
   uint32_t desc_set_used_mask;
   uint32_t desc_set_in_memory_mask;
   uint32_t scratch_size;
   uint32_t spill_size;
   uint32_t usc_base_shareds;
   uint32_t ubo_sh_span_count;
   uint32_t const_pool_count;
   uint32_t const_pool_sh_start;
   uint32_t local_id_reg;
   uint32_t workgroup_id_reg;
   uint32_t gs_params_sh_start;
   uint32_t gs_params_sh_count;
   uint8_t flags;
   uint8_t wgid_comps;
   uint8_t range_mask;
   uint8_t desc_set_masks; /* low 4: static range, high 4: dynamic range */
};

#define PVR_VOLCANIC_GFX_VALID_STAGE_MASK              \
   (VK_SHADER_STAGE_VERTEX_BIT |                       \
    VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |         \
    VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |      \
    VK_SHADER_STAGE_GEOMETRY_BIT |                     \
    VK_SHADER_STAGE_FRAGMENT_BIT)

#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_XFB               (1U << 0)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_PSIZ              (1U << 1)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_VIEWPORT          (1U << 2)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_LAYER             (1U << 3)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_VERTEX_ID         (1U << 4)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_INSTANCE_ID       (1U << 5)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_BASE_VERTEX       (1U << 6)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_BASE_INSTANCE     (1U << 7)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_DRAW_ID           (1U << 8)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_SCRATCH           (1U << 9)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_SPILL             (1U << 10)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_PUSH_CONST        (1U << 11)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_F32_MASKS         (1U << 12)
#define PVR_VOLCANIC_GFX_VS_FLAG_WRITES_MEM            (1U << 13)
#define PVR_VOLCANIC_GFX_VS_FLAG_READS_GLOBAL_MEM      (1U << 14)
#define PVR_VOLCANIC_GFX_VS_FLAG_NON_UBO_DESC          (1U << 15)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_CONST_POOL        (1U << 16)
#define PVR_VOLCANIC_GFX_VS_FLAG_HAS_PREAMBLE          (1U << 17)
#define PVR_VOLCANIC_GFX_VS_FLAG_PRE_RAST_WRITES_MEM   (1U << 18)
#define PVR_VOLCANIC_GFX_VS_FLAG_MASK                  0x7ffffU

#define PVR_VOLCANIC_GFX_VS_RANGE_VIEW_INDEX           (1U << 0)
#define PVR_VOLCANIC_GFX_VS_RANGE_XFB                  (1U << 1)
#define PVR_VOLCANIC_GFX_VS_RANGE_POINT_SAMPLER        (1U << 2)
#define PVR_VOLCANIC_GFX_VS_RANGE_MASK                 0x07U

#define PVR_VOLCANIC_GFX_FS_FLAG_GEN_PRIM_ID           (1U << 0)
#define PVR_VOLCANIC_GFX_FS_FLAG_USES_FBFETCH          (1U << 1)
#define PVR_VOLCANIC_GFX_FS_FLAG_USES_W                (1U << 2)
#define PVR_VOLCANIC_GFX_FS_FLAG_USES_Z                (1U << 3)
#define PVR_VOLCANIC_GFX_FS_FLAG_USES_DEPTH_FB         (1U << 4)
#define PVR_VOLCANIC_GFX_FS_FLAG_USES_DISCARD          (1U << 5)
#define PVR_VOLCANIC_GFX_FS_FLAG_WRITES_MEM            (1U << 6)
#define PVR_VOLCANIC_GFX_FS_FLAG_SAMPLE_RATE           (1U << 7)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_FRAGCOORD_VP      (1U << 8)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_BLEND_CONSTS      (1U << 9)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_PUSH_CONST        (1U << 10)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_META              (1U << 11)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_TILE_BUFS         (1U << 12)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_FRONT_FACE        (1U << 13)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_SCRATCH           (1U << 14)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_SPILL             (1U << 15)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_CONST_POOL        (1U << 16)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_DISCARD_OR_MASK   (1U << 17)
#define PVR_VOLCANIC_GFX_FS_FLAG_CB_DYN_UNSAFE         (1U << 18)
#define PVR_VOLCANIC_GFX_FS_FLAG_HAS_PREAMBLE          (1U << 19)
#define PVR_VOLCANIC_GFX_FS_FLAG_MASK                  0xfffffU

#define PVR_VOLCANIC_GFX_FS_RANGE_VIEW_INDEX           (1U << 0)
#define PVR_VOLCANIC_GFX_FS_RANGE_POINT_SAMPLER        (1U << 1)
#define PVR_VOLCANIC_GFX_FS_RANGE_IA_SAMPLER           (1U << 2)
#define PVR_VOLCANIC_GFX_FS_RANGE_MASK                 0x07U

struct pvr_volcanic_gfx_cache_wire_header {
   uint32_t magic;
   uint32_t version;
   uint32_t stage_mask;
   uint32_t vs_nir_instr_count;
   uint32_t fs_nir_instr_count;
   uint32_t vs_binary_size;
   uint32_t fs_binary_size;
   uint32_t aux_size;
};

struct pvr_volcanic_gfx_vs_wire_header {
   uint32_t flags;
   uint32_t vs_attrib_vi_mask;
   uint32_t vs_output_clip_planes;
   uint32_t vs_usc_temps;
   uint32_t vs_usc_vtxins;
   uint32_t vs_usc_vtxouts;
   uint32_t vs_usc_shareds;
   uint32_t vs_entry_offset;
   uint32_t vpds_instance_id;
   uint32_t vpds_draw_id;
   uint32_t vpds_usc_temps;
   uint16_t vs_clip_cull_planes;
   uint8_t xfb_buffers_written;
   uint8_t vs_range_mask;
   uint8_t vs_desc_used_mask;
   uint8_t vs_desc_in_memory_mask;
   uint8_t vs_desc_dyn_mask;
   uint8_t vs_ubo_sh_count;
   uint8_t vs_desc_sh_count;
   uint8_t vs_fullscreen_cover;
   uint8_t pad[2];
};

struct pvr_volcanic_gfx_fs_wire_header {
   uint32_t flags;
   uint32_t fs_usc_temps;
   uint32_t fs_usc_coeffs;
   uint32_t fs_usc_shareds;
   uint32_t fs_entry_offset;
   uint8_t fs_blend_consts_needed;
   uint8_t fs_color_write_mask;
   uint8_t fs_cb_opaque_full_mask;
   uint8_t fs_uncond_color_mask;
   uint8_t fs_range_mask;
   uint8_t fs_desc_used_mask;
   uint8_t fs_desc_in_memory_mask;
   uint8_t fs_desc_dyn_mask;
   uint8_t fs_ubo_sh_count;
   uint8_t fs_desc_sh_count;
   uint8_t pad[2];
};

#define PVR_VOLCANIC_GFX_AUX_FLAG_HAS_GS               (1U << 0)
#define PVR_VOLCANIC_GFX_AUX_FLAG_HAS_GS_XFB           (1U << 1)
#define PVR_VOLCANIC_GFX_AUX_FLAG_IS_TESS              (1U << 2)
#define PVR_VOLCANIC_GFX_AUX_FLAG_TESS_CCW             (1U << 3)
#define PVR_VOLCANIC_GFX_AUX_FLAG_TESS_POINT_MODE      (1U << 4)
#define PVR_VOLCANIC_GFX_AUX_FLAG_TESS_HAS_GS          (1U << 5)
#define PVR_VOLCANIC_GFX_AUX_FLAG_TESS_EVAL_VS         (1U << 6)
#define PVR_VOLCANIC_GFX_AUX_FLAG_TESS_USE_GLOBAL_VS   (1U << 7)
#define PVR_VOLCANIC_GFX_AUX_FLAG_MASK                 0xffU

struct pvr_volcanic_gfx_aux_cache_wire_header {
   uint32_t magic;
   uint32_t total_size;
   uint32_t topology;
   uint32_t sub_pipe_mask;
   uint32_t sub_pipe_blob_size[PVR_VOLCANIC_GFX_AUX_PIPE_COUNT];
   uint32_t gs_out_dwords;
   uint32_t vs_gs_out_va_start;
   uint32_t vs_gs_out_va_count;
   uint8_t flags;
   uint8_t pad[3];
};

struct pvr_volcanic_gfx_aux_gs_wire {
   uint32_t gs_input_topology;
   uint32_t gs_output_topology;
   uint32_t gs_invocations;
   uint32_t gs_viewport_dw_plus_one;
   uint32_t gs_out_verts_per_prim;
   uint32_t gs_slot_capacity;
   uint32_t gs_xfb_output_count;
};

struct pvr_volcanic_gfx_aux_tess_wire {
   uint8_t tess_domain;
   uint8_t tess_spacing;
   uint8_t tess_grid_level;
   uint8_t tess_max_level;
   uint8_t tess_tcs_out_cp;
   uint8_t tess_patch_cp_static;
   uint8_t tess_domain_origin_static;
   uint8_t pad;
   uint32_t tess_vs_out_dwords;
   uint32_t tess_vtx_out_dwords;
   uint32_t tess_patch_out_dwords;
   uint32_t tess_patch_stride_dw;
   uint32_t tess_tes_out_dwords;
   uint32_t tess_patch_buf_total_dw;
};

static bool
pvr_volcanic_cs_cache_header_size(const struct pvr_volcanic_cs_cache_header *hdr,
                                  size_t *out_size)
{
   size_t sz = sizeof(struct pvr_volcanic_cs_cache_wire_header);

   if (hdr->ubo_sh_span_count > PCO_VOLCANIC_MAX_UBO_SH_SPANS ||
       hdr->const_pool_count > PCO_VOLCANIC_MAX_CONST_POOL)
      return false;
   if ((hdr->desc_set_used_mask & ~PVR_VOLCANIC_CS_DESC_MASK_ALL) != 0U ||
       (hdr->desc_set_in_memory_mask & ~hdr->desc_set_used_mask) != 0U)
      return false;

   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      if (!(hdr->desc_set_used_mask & BITFIELD_BIT(s)))
         continue;
      if (pvr_cache_range_nonzero(hdr->desc_set_ranges[s]) &&
          !pvr_cache_add_size(&sz, sizeof(pco_range)))
         return false;
      if (pvr_cache_range_nonzero(hdr->dynamic_desc_set_ranges[s]) &&
          !pvr_cache_add_size(&sz, sizeof(pco_range)))
         return false;
   }

   if (pvr_cache_range_nonzero(hdr->scratch_info) &&
       !pvr_cache_add_size(&sz, sizeof(pco_range)))
      return false;
   if (pvr_cache_range_nonzero(hdr->spill_info) &&
       !pvr_cache_add_size(&sz, sizeof(pco_range)))
      return false;
   if (pvr_cache_range_nonzero(hdr->point_sampler) &&
       !pvr_cache_add_size(&sz, sizeof(pco_range)))
      return false;
   if (pvr_cache_range_nonzero(hdr->push_consts_range) &&
       !pvr_cache_add_size(&sz, sizeof(pco_range)))
      return false;
   if (pvr_cache_range_nonzero(hdr->num_workgroups_range) &&
       !pvr_cache_add_size(&sz, sizeof(pco_range)))
      return false;

   if (!pvr_cache_add_array_size(&sz, hdr->ubo_sh_span_count,
                                 PCO_VOLCANIC_MAX_UBO_SH_SPANS,
                                 sizeof(pco_ubo_sh_span)))
      return false;
   if (!pvr_cache_add_array_size(&sz, hdr->const_pool_count,
                                 PCO_VOLCANIC_MAX_CONST_POOL,
                                 sizeof(uint32_t)))
      return false;
   if (!pvr_cache_add_size(&sz, sizeof(uint32_t) +
                                  sizeof(hdr->storage_image_used) +
                                  sizeof(hdr->storage_image_writable)))
      return false;
   if (hdr->has_preamble && !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
      return false;

   *out_size = sz;
   return true;
}

static size_t
pvr_volcanic_serialize_cs_cache_header(uint8_t *dst,
                                       const struct pvr_volcanic_cs_cache_header *hdr)
{
   struct pvr_volcanic_cs_cache_wire_header wire = {
      .magic = hdr->magic,
      .version = hdr->version,
      .binary_size = hdr->binary_size,
      .workgroup_size = {
         hdr->workgroup_size[0],
         hdr->workgroup_size[1],
         hdr->workgroup_size[2],
      },
      .shared_size = hdr->shared_size,
      .nir_instr_count = hdr->nir_instr_count,
      .usc_temps = hdr->usc_temps,
      .usc_vtxins = hdr->usc_vtxins,
      .usc_coeffs = hdr->usc_coeffs,
      .usc_shareds = hdr->usc_shareds,
      .entry_offset = hdr->entry_offset,
      .global_shmem_sh_start = hdr->global_shmem_sh_start,
      .global_shmem_size = hdr->global_shmem_size,
      .desc_set_used_mask = hdr->desc_set_used_mask,
      .desc_set_in_memory_mask = hdr->desc_set_in_memory_mask,
      .scratch_size = hdr->scratch_size,
      .spill_size = hdr->spill_size,
      .usc_base_shareds = hdr->usc_base_shareds,
      .ubo_sh_span_count = hdr->ubo_sh_span_count,
      .const_pool_count = hdr->const_pool_count,
      .const_pool_sh_start = hdr->const_pool_sh_start,
      .local_id_reg = hdr->local_id_reg,
      .workgroup_id_reg = hdr->workgroup_id_reg,
      .gs_params_sh_start = hdr->gs_params_sh_start,
      .gs_params_sh_count = hdr->gs_params_sh_count,
      .wgid_comps = hdr->wgid_comps,
   };

   if (hdr->has_workgroup_id)
      wire.flags |= PVR_VOLCANIC_CS_CACHE_FLAG_HAS_WGID;
   if (hdr->global_shmem)
      wire.flags |= PVR_VOLCANIC_CS_CACHE_FLAG_GLOBAL_SHMEM;
   if (hdr->local_shmem)
      wire.flags |= PVR_VOLCANIC_CS_CACHE_FLAG_LOCAL_SHMEM;
   if (hdr->uses_barriers)
      wire.flags |= PVR_VOLCANIC_CS_CACHE_FLAG_USES_BARRIERS;
   if (hdr->has_local_id)
      wire.flags |= PVR_VOLCANIC_CS_CACHE_FLAG_HAS_LOCAL_ID;
   if (hdr->has_preamble)
      wire.flags |= PVR_VOLCANIC_CS_CACHE_FLAG_HAS_PREAMBLE;
   switch (hdr->subgroup_size) {
   case 32U:
      wire.flags |= PVR_VOLCANIC_CS_CACHE_FLAG_SG_32;
      break;
   case 64U:
      wire.flags |= PVR_VOLCANIC_CS_CACHE_FLAG_SG_64;
      break;
   case 128U:
      wire.flags |= PVR_VOLCANIC_CS_CACHE_FLAG_SG_128;
      break;
   default:
      assert(hdr->subgroup_size == 0U);
      break;
   }

   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      if (!(hdr->desc_set_used_mask & BITFIELD_BIT(s)))
         continue;
      if (pvr_cache_range_nonzero(hdr->desc_set_ranges[s]))
         wire.desc_set_masks |= (uint8_t)BITFIELD_BIT(s);
      if (pvr_cache_range_nonzero(hdr->dynamic_desc_set_ranges[s]))
         wire.desc_set_masks |= (uint8_t)BITFIELD_BIT(s + 4U);
   }

   if (pvr_cache_range_nonzero(hdr->scratch_info))
      wire.range_mask |= PVR_VOLCANIC_CS_CACHE_RANGE_SCRATCH;
   if (pvr_cache_range_nonzero(hdr->spill_info))
      wire.range_mask |= PVR_VOLCANIC_CS_CACHE_RANGE_SPILL;
   if (pvr_cache_range_nonzero(hdr->point_sampler))
      wire.range_mask |= PVR_VOLCANIC_CS_CACHE_RANGE_POINT_SAMPLER;
   if (pvr_cache_range_nonzero(hdr->push_consts_range))
      wire.range_mask |= PVR_VOLCANIC_CS_CACHE_RANGE_PUSH_CONSTS;
   if (pvr_cache_range_nonzero(hdr->num_workgroups_range))
      wire.range_mask |= PVR_VOLCANIC_CS_CACHE_RANGE_NUM_WG;

   size_t off = 0U;
   pvr_cache_write_bytes(dst, &off, &wire, sizeof(wire));

   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      if (wire.desc_set_masks & BITFIELD_BIT(s))
         pvr_cache_write_bytes(dst, &off, &hdr->desc_set_ranges[s],
                               sizeof(pco_range));
      if (wire.desc_set_masks & BITFIELD_BIT(s + 4U))
         pvr_cache_write_bytes(dst, &off, &hdr->dynamic_desc_set_ranges[s],
                               sizeof(pco_range));
   }

   if (wire.range_mask & PVR_VOLCANIC_CS_CACHE_RANGE_SCRATCH)
      pvr_cache_write_bytes(dst, &off, &hdr->scratch_info, sizeof(pco_range));
   if (wire.range_mask & PVR_VOLCANIC_CS_CACHE_RANGE_SPILL)
      pvr_cache_write_bytes(dst, &off, &hdr->spill_info, sizeof(pco_range));
   if (wire.range_mask & PVR_VOLCANIC_CS_CACHE_RANGE_POINT_SAMPLER)
      pvr_cache_write_bytes(dst, &off, &hdr->point_sampler, sizeof(pco_range));
   if (wire.range_mask & PVR_VOLCANIC_CS_CACHE_RANGE_PUSH_CONSTS)
      pvr_cache_write_bytes(dst, &off, &hdr->push_consts_range, sizeof(pco_range));
   if (wire.range_mask & PVR_VOLCANIC_CS_CACHE_RANGE_NUM_WG)
      pvr_cache_write_bytes(dst, &off, &hdr->num_workgroups_range, sizeof(pco_range));

   if (hdr->ubo_sh_span_count > 0U) {
      pvr_cache_write_bytes(dst, &off, hdr->ubo_sh_spans,
                            hdr->ubo_sh_span_count * sizeof(pco_ubo_sh_span));
   }
   if (hdr->const_pool_count > 0U) {
      pvr_cache_write_bytes(dst, &off, hdr->const_pool,
                            hdr->const_pool_count * sizeof(uint32_t));
   }
   const uint32_t storage_unknown = hdr->storage_image_unknown ? 1U : 0U;
   pvr_cache_write_bytes(dst, &off, &storage_unknown, sizeof(storage_unknown));
   pvr_cache_write_bytes(dst, &off, hdr->storage_image_used,
                         sizeof(hdr->storage_image_used));
   pvr_cache_write_bytes(dst, &off, hdr->storage_image_writable,
                         sizeof(hdr->storage_image_writable));
   if (hdr->has_preamble) {
      uint32_t pair[2] = { hdr->preamble_offset, hdr->preamble_temps };
      pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
   }
   return off;
}

static bool
pvr_volcanic_deserialize_cs_cache_entry(const uint8_t *data,
                                        size_t size,
                                        struct pvr_volcanic_cs_cache_header *hdr,
                                        const uint8_t **bin_out)
{
   struct pvr_cache_reader r = { .data = data, .size = size, .off = 0U };
   struct pvr_volcanic_cs_cache_wire_header wire;

   if (!pvr_cache_read_bytes(&r, &wire, sizeof(wire)))
      return false;
   if (wire.magic != PVR_VOLCANIC_CS_CACHE_MAGIC ||
       wire.version != PVR_VOLCANIC_CACHE_VERSION ||
       wire.binary_size == 0U)
      return false;
   if ((wire.flags & ~PVR_VOLCANIC_CS_CACHE_FLAG_MASK) != 0U ||
       (wire.range_mask & ~PVR_VOLCANIC_CS_CACHE_RANGE_MASK) != 0U)
      return false;
   if ((wire.desc_set_used_mask & ~PVR_VOLCANIC_CS_DESC_MASK_ALL) != 0U ||
       (wire.desc_set_in_memory_mask & ~wire.desc_set_used_mask) != 0U)
      return false;
   const uint32_t static_mask = wire.desc_set_masks & 0x0fU;
   const uint32_t dyn_mask = (wire.desc_set_masks >> 4) & 0x0fU;
   if ((static_mask & ~wire.desc_set_used_mask) != 0U ||
       (dyn_mask & ~wire.desc_set_used_mask) != 0U)
      return false;
   if (wire.ubo_sh_span_count > PCO_VOLCANIC_MAX_UBO_SH_SPANS ||
       wire.const_pool_count > PCO_VOLCANIC_MAX_CONST_POOL)
      return false;

   memset(hdr, 0, sizeof(*hdr));
   hdr->magic = wire.magic;
   hdr->version = wire.version;
   hdr->binary_size = wire.binary_size;
   memcpy(hdr->workgroup_size, wire.workgroup_size, sizeof(hdr->workgroup_size));
   hdr->shared_size = wire.shared_size;
   hdr->nir_instr_count = wire.nir_instr_count;
   hdr->usc_temps = wire.usc_temps;
   hdr->usc_vtxins = wire.usc_vtxins;
   hdr->usc_coeffs = wire.usc_coeffs;
   hdr->usc_shareds = wire.usc_shareds;
   hdr->entry_offset = wire.entry_offset;
   hdr->has_workgroup_id = (wire.flags & PVR_VOLCANIC_CS_CACHE_FLAG_HAS_WGID) != 0U;
   hdr->global_shmem = (wire.flags & PVR_VOLCANIC_CS_CACHE_FLAG_GLOBAL_SHMEM) != 0U;
   hdr->local_shmem = (wire.flags & PVR_VOLCANIC_CS_CACHE_FLAG_LOCAL_SHMEM) != 0U;
   hdr->uses_barriers = (wire.flags & PVR_VOLCANIC_CS_CACHE_FLAG_USES_BARRIERS) != 0U;
   hdr->has_local_id = (wire.flags & PVR_VOLCANIC_CS_CACHE_FLAG_HAS_LOCAL_ID) != 0U;
   hdr->has_preamble = (wire.flags & PVR_VOLCANIC_CS_CACHE_FLAG_HAS_PREAMBLE) != 0U;
   switch (wire.flags & PVR_VOLCANIC_CS_CACHE_FLAG_SG_MASK) {
   case PVR_VOLCANIC_CS_CACHE_FLAG_SG_32:
      hdr->subgroup_size = 32U;
      break;
   case PVR_VOLCANIC_CS_CACHE_FLAG_SG_64:
      hdr->subgroup_size = 64U;
      break;
   case PVR_VOLCANIC_CS_CACHE_FLAG_SG_128:
      hdr->subgroup_size = 128U;
      break;
   default:
      hdr->subgroup_size = 0U;
      break;
   }
   hdr->global_shmem_sh_start = wire.global_shmem_sh_start;
   hdr->global_shmem_size = wire.global_shmem_size;
   hdr->desc_set_used_mask = wire.desc_set_used_mask;
   hdr->desc_set_in_memory_mask = wire.desc_set_in_memory_mask;
   hdr->scratch_size = wire.scratch_size;
   hdr->spill_size = wire.spill_size;
   hdr->usc_base_shareds = wire.usc_base_shareds;
   hdr->ubo_sh_span_count = wire.ubo_sh_span_count;
   hdr->const_pool_count = wire.const_pool_count;
   hdr->const_pool_sh_start = wire.const_pool_sh_start;
   hdr->local_id_reg = wire.local_id_reg;
   hdr->workgroup_id_reg = wire.workgroup_id_reg;
   hdr->wgid_comps = wire.wgid_comps;
   hdr->gs_params_sh_start = wire.gs_params_sh_start;
   hdr->gs_params_sh_count = wire.gs_params_sh_count;

   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      if ((static_mask & BITFIELD_BIT(s)) &&
          !pvr_cache_read_bytes(&r, &hdr->desc_set_ranges[s], sizeof(pco_range)))
         return false;
      if ((dyn_mask & BITFIELD_BIT(s)) &&
          !pvr_cache_read_bytes(&r, &hdr->dynamic_desc_set_ranges[s], sizeof(pco_range)))
         return false;
   }

   if ((wire.range_mask & PVR_VOLCANIC_CS_CACHE_RANGE_SCRATCH) &&
       !pvr_cache_read_bytes(&r, &hdr->scratch_info, sizeof(pco_range)))
      return false;
   if ((wire.range_mask & PVR_VOLCANIC_CS_CACHE_RANGE_SPILL) &&
       !pvr_cache_read_bytes(&r, &hdr->spill_info, sizeof(pco_range)))
      return false;
   if ((wire.range_mask & PVR_VOLCANIC_CS_CACHE_RANGE_POINT_SAMPLER) &&
       !pvr_cache_read_bytes(&r, &hdr->point_sampler, sizeof(pco_range)))
      return false;
   if ((wire.range_mask & PVR_VOLCANIC_CS_CACHE_RANGE_PUSH_CONSTS) &&
       !pvr_cache_read_bytes(&r, &hdr->push_consts_range, sizeof(pco_range)))
      return false;
   if ((wire.range_mask & PVR_VOLCANIC_CS_CACHE_RANGE_NUM_WG) &&
       !pvr_cache_read_bytes(&r, &hdr->num_workgroups_range, sizeof(pco_range)))
      return false;

   if (!pvr_cache_read_array(&r, hdr->ubo_sh_spans, hdr->ubo_sh_span_count,
                             PCO_VOLCANIC_MAX_UBO_SH_SPANS,
                             sizeof(pco_ubo_sh_span)))
      return false;
   if (!pvr_cache_read_array(&r, hdr->const_pool, hdr->const_pool_count,
                             PCO_VOLCANIC_MAX_CONST_POOL,
                             sizeof(uint32_t)))
      return false;
   uint32_t storage_unknown = 0U;
   if (!pvr_cache_read_bytes(&r, &storage_unknown, sizeof(storage_unknown)) ||
       storage_unknown > 1U ||
       !pvr_cache_read_bytes(&r, hdr->storage_image_used,
                             sizeof(hdr->storage_image_used)) ||
       !pvr_cache_read_bytes(&r, hdr->storage_image_writable,
                             sizeof(hdr->storage_image_writable)))
      return false;
   hdr->storage_image_unknown = storage_unknown != 0U;
   if (hdr->has_preamble) {
      uint32_t pair[2];
      if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
         return false;
      hdr->preamble_offset = pair[0];
      hdr->preamble_temps = pair[1];
   }

   if (r.size - r.off != wire.binary_size)
      return false;
   *bin_out = r.data + r.off;
   return true;
}

static inline void
pvr_volcanic_copy_const_pool(uint32_t *dst_pool,
                             uint32_t *dst_count,
                             uint32_t *dst_sh_start,
                             const uint32_t *src_pool,
                             uint32_t src_count,
                             uint32_t src_sh_start)
{
   const uint32_t count = MIN2(src_count, PCO_VOLCANIC_MAX_CONST_POOL);
   *dst_count = count;
   *dst_sh_start = count ? src_sh_start : 0U;
   if (count > 0U)
      memcpy(dst_pool, src_pool, count * sizeof(uint32_t));
}

static inline bool
pvr_volcanic_valid_const_pool(uint32_t sh_start,
                              uint32_t count,
                              uint32_t shareds)
{
   if (count == 0U)
      return sh_start == 0U;
   if (count > PCO_VOLCANIC_MAX_CONST_POOL ||
       shareds > PVR_VOLCANIC_MAX_STAGE_SHAREDS ||
       sh_start > shareds ||
       count > shareds - sh_start)
      return false;
   return true;
}

static bool
pvr_volcanic_gfx_cache_header_size(const struct pvr_volcanic_gfx_cache_header *hdr,
                                   size_t *out_size)
{
   size_t sz = sizeof(struct pvr_volcanic_gfx_cache_wire_header);

   if ((hdr->stage_mask & ~PVR_VOLCANIC_GFX_VALID_STAGE_MASK) != 0U)
      return false;

   if (hdr->stage_mask & VK_SHADER_STAGE_VERTEX_BIT) {
      if (hdr->vs_ubo_sh.count > ARRAY_SIZE(hdr->vs_ubo_sh.spans) ||
          hdr->vs_ubo_sh.desc_count > ARRAY_SIZE(hdr->vs_ubo_sh.descs))
         return false;
      if (!pvr_cache_add_size(&sz, sizeof(struct pvr_volcanic_gfx_vs_wire_header)))
         return false;
      if (hdr->has_xfb &&
          !pvr_cache_add_size(&sz, sizeof(hdr->xfb_strides)))
         return false;
      for (uint32_t loc = 0U; loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; loc++) {
         if ((hdr->vs_attrib_vi_start[loc] != 0U ||
              hdr->vs_attrib_vi_dwords[loc] != 0U) &&
             !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
            return false;
      }
      if (hdr->vertex_pds_info.has_vertex_id && !pvr_cache_add_size(&sz, sizeof(uint32_t)))
         return false;
      if (hdr->vertex_pds_info.has_instance_id && !pvr_cache_add_size(&sz, sizeof(uint32_t)))
         return false;
      if (hdr->vertex_pds_info.has_base_vertex && !pvr_cache_add_size(&sz, sizeof(uint32_t)))
         return false;
      if (hdr->vertex_pds_info.has_base_instance && !pvr_cache_add_size(&sz, sizeof(uint32_t)))
         return false;
      if (hdr->vertex_pds_info.has_draw_id && !pvr_cache_add_size(&sz, sizeof(uint32_t)))
         return false;
      for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         if (hdr->vs_desc_set_used[s] &&
             !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
            return false;
         if (hdr->vs_desc_set_used[s] &&
             (hdr->vs_desc_set_dyn_sh_start[s] != 0U ||
              hdr->vs_desc_set_dyn_sh_count[s] != 0U) &&
             !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
            return false;
      }
      if (!pvr_cache_add_size(&sz, sizeof(hdr->vs_non_ubo_bindings)))
         return false;
      if ((hdr->vs_push_const_start != 0U || hdr->vs_push_const_count != 0U) &&
          !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
         return false;
      if ((hdr->vs_scratch_size != 0U || hdr->vs_scratch_start != 0U ||
           hdr->vs_scratch_count != 0U) &&
          !pvr_cache_add_size(&sz, 3U * sizeof(uint32_t)))
         return false;
      if ((hdr->vs_spill_size != 0U || hdr->vs_spill_start != 0U ||
           hdr->vs_spill_count != 0U) &&
          !pvr_cache_add_size(&sz, 3U * sizeof(uint32_t)))
         return false;
      if ((hdr->vs_f32_linear != 0U || hdr->vs_f32_npc != 0U ||
           hdr->vs_f32_flat != 0U) &&
          !pvr_cache_add_size(&sz, 3U * sizeof(uint32_t)))
         return false;
      if (pvr_cache_range_nonzero(hdr->vs_view_index) &&
          !pvr_cache_add_size(&sz, sizeof(pco_range)))
         return false;
      if (pvr_cache_range_nonzero(hdr->vs_xfb_range) &&
          !pvr_cache_add_size(&sz, sizeof(pco_range)))
         return false;
      if (pvr_cache_range_nonzero(hdr->vs_point_sampler) &&
          !pvr_cache_add_size(&sz, sizeof(pco_range)))
         return false;
      if (!pvr_cache_add_array_size(&sz, hdr->vs_ubo_sh.count,
                                    ARRAY_SIZE(hdr->vs_ubo_sh.spans),
                                    sizeof(pco_ubo_sh_span)) ||
          !pvr_cache_add_array_size(&sz, hdr->vs_ubo_sh.desc_count,
                                    ARRAY_SIZE(hdr->vs_ubo_sh.descs),
                                    sizeof(pco_desc_sh)))
         return false;
      if (hdr->vs_const_pool_count > 0U) {
         if (!pvr_volcanic_valid_const_pool(hdr->vs_const_pool_sh_start,
                                            hdr->vs_const_pool_count,
                                            hdr->vs_usc_shareds) ||
             !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)) ||
             !pvr_cache_add_array_size(&sz, hdr->vs_const_pool_count,
                                       PCO_VOLCANIC_MAX_CONST_POOL,
                                       sizeof(uint32_t)))
            return false;
      }
      if (hdr->vs_has_preamble && !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
         return false;
   }

   if (hdr->stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) {
      if (hdr->fs_ubo_sh.count > ARRAY_SIZE(hdr->fs_ubo_sh.spans) ||
          hdr->fs_ubo_sh.desc_count > ARRAY_SIZE(hdr->fs_ubo_sh.descs))
         return false;
      if (!pvr_cache_add_size(&sz, sizeof(struct pvr_volcanic_gfx_fs_wire_header)))
         return false;
      for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         if (hdr->fs_desc_set_used[s] &&
             !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
            return false;
         if (hdr->fs_desc_set_used[s] &&
             (hdr->fs_desc_set_dyn_sh_start[s] != 0U ||
              hdr->fs_desc_set_dyn_sh_count[s] != 0U) &&
             !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
            return false;
      }
      if (!pvr_cache_add_size(&sz, sizeof(hdr->fs_non_ubo_bindings)))
         return false;
      if ((hdr->fs_fragcoord_vp_start != 0U || hdr->fs_fragcoord_vp_count != 0U) &&
          !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
         return false;
      if ((hdr->fs_blend_consts_start != 0U || hdr->fs_blend_consts_count != 0U) &&
          !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
         return false;
      if ((hdr->fs_push_const_start != 0U || hdr->fs_push_const_count != 0U) &&
          !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
         return false;
      if ((hdr->fs_meta_start != 0U || hdr->fs_meta_count != 0U) &&
          !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
         return false;
      if ((hdr->fs_tile_buffers_start != 0U || hdr->fs_tile_buffers_count != 0U) &&
          !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
         return false;
      if ((hdr->fs_front_face_op_start != 0U || hdr->fs_front_face_op_count != 0U) &&
          !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
         return false;
      if ((hdr->fs_scratch_size != 0U || hdr->fs_scratch_start != 0U ||
           hdr->fs_scratch_count != 0U) &&
          !pvr_cache_add_size(&sz, 3U * sizeof(uint32_t)))
         return false;
      if ((hdr->fs_spill_size != 0U || hdr->fs_spill_start != 0U ||
           hdr->fs_spill_count != 0U) &&
          !pvr_cache_add_size(&sz, 3U * sizeof(uint32_t)))
         return false;
      if (pvr_cache_range_nonzero(hdr->fs_view_index) &&
          !pvr_cache_add_size(&sz, sizeof(pco_range)))
         return false;
      if (pvr_cache_range_nonzero(hdr->fs_point_sampler) &&
          !pvr_cache_add_size(&sz, sizeof(pco_range)))
         return false;
      if (pvr_cache_range_nonzero(hdr->fs_ia_sampler) &&
          !pvr_cache_add_size(&sz, sizeof(pco_range)))
         return false;
      if (!pvr_cache_add_array_size(&sz, hdr->fs_ubo_sh.count,
                                    ARRAY_SIZE(hdr->fs_ubo_sh.spans),
                                    sizeof(pco_ubo_sh_span)) ||
          !pvr_cache_add_array_size(&sz, hdr->fs_ubo_sh.desc_count,
                                    ARRAY_SIZE(hdr->fs_ubo_sh.descs),
                                    sizeof(pco_desc_sh)))
         return false;
      if (hdr->fs_const_pool_count > 0U) {
         if (!pvr_volcanic_valid_const_pool(hdr->fs_const_pool_sh_start,
                                            hdr->fs_const_pool_count,
                                            hdr->fs_usc_shareds) ||
             !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)) ||
             !pvr_cache_add_array_size(&sz, hdr->fs_const_pool_count,
                                       PCO_VOLCANIC_MAX_CONST_POOL,
                                       sizeof(uint32_t)))
            return false;
      }
      if (hdr->fs_has_preamble && !pvr_cache_add_size(&sz, 2U * sizeof(uint32_t)))
         return false;
   }

   if (!pvr_cache_add_size(&sz, sizeof(uint32_t) +
                                  sizeof(hdr->storage_image_used) +
                                  sizeof(hdr->storage_image_writable)))
      return false;

   *out_size = sz;
   return true;
}

static size_t
pvr_volcanic_serialize_gfx_cache_header(uint8_t *dst,
                                        const struct pvr_volcanic_gfx_cache_header *hdr)
{
   const struct pvr_volcanic_gfx_cache_wire_header wire = {
      .magic = hdr->magic,
      .version = hdr->version,
      .stage_mask = hdr->stage_mask,
      .vs_nir_instr_count = hdr->vs_nir_instr_count,
      .fs_nir_instr_count = hdr->fs_nir_instr_count,
      .vs_binary_size = hdr->vs_binary_size,
      .fs_binary_size = hdr->fs_binary_size,
      .aux_size = hdr->aux_size,
   };
   size_t off = 0U;
   pvr_cache_write_bytes(dst, &off, &wire, sizeof(wire));

   if (hdr->stage_mask & VK_SHADER_STAGE_VERTEX_BIT) {
      struct pvr_volcanic_gfx_vs_wire_header vw = {
         .vs_output_clip_planes = hdr->vs_output_clip_planes,
         .vs_usc_temps = hdr->vs_usc_temps,
         .vs_usc_vtxins = hdr->vs_usc_vtxins,
         .vs_usc_vtxouts = hdr->vs_usc_vtxouts,
         .vs_usc_shareds = hdr->vs_usc_shareds,
         .vs_entry_offset = hdr->vs_entry_offset,
         .vpds_instance_id = hdr->vertex_pds_info.instance_id,
         .vpds_draw_id = hdr->vertex_pds_info.draw_id,
         .vpds_usc_temps = hdr->vertex_pds_info.usc_temps,
         .vs_clip_cull_planes = hdr->vs_clip_cull_planes,
         .xfb_buffers_written = hdr->xfb_buffers_written,
         .vs_ubo_sh_count = (uint8_t)hdr->vs_ubo_sh.count,
         .vs_desc_sh_count = (uint8_t)hdr->vs_ubo_sh.desc_count,
         .vs_fullscreen_cover = hdr->vs_fullscreen_cover,
      };
      if (hdr->has_xfb)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_XFB;
      if (hdr->vs_has_psiz)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_PSIZ;
      if (hdr->vs_has_viewport)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_VIEWPORT;
      if (hdr->vs_has_layer)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_LAYER;
      if (hdr->vs_writes_memory)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_WRITES_MEM;
      if (hdr->pre_raster_writes_memory)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_PRE_RAST_WRITES_MEM;
      if (hdr->vs_reads_global_mem)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_READS_GLOBAL_MEM;
      if (hdr->vs_uses_non_ubo_desc)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_NON_UBO_DESC;
      if (hdr->vertex_pds_info.has_vertex_id)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_VERTEX_ID;
      if (hdr->vertex_pds_info.has_instance_id)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_INSTANCE_ID;
      if (hdr->vertex_pds_info.has_base_vertex)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_BASE_VERTEX;
      if (hdr->vertex_pds_info.has_base_instance)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_BASE_INSTANCE;
      if (hdr->vertex_pds_info.has_draw_id)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_DRAW_ID;
      if (hdr->vs_scratch_size || hdr->vs_scratch_start || hdr->vs_scratch_count)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_SCRATCH;
      if (hdr->vs_spill_size || hdr->vs_spill_start || hdr->vs_spill_count)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_SPILL;
      if (hdr->vs_push_const_start || hdr->vs_push_const_count)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_PUSH_CONST;
      if (hdr->vs_f32_linear || hdr->vs_f32_npc || hdr->vs_f32_flat)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_F32_MASKS;
      if (hdr->vs_const_pool_count > 0U)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_CONST_POOL;
      if (hdr->vs_has_preamble)
         vw.flags |= PVR_VOLCANIC_GFX_VS_FLAG_HAS_PREAMBLE;

      for (uint32_t loc = 0U; loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; loc++) {
         if (hdr->vs_attrib_vi_start[loc] || hdr->vs_attrib_vi_dwords[loc])
            vw.vs_attrib_vi_mask |= BITFIELD_BIT(loc);
      }
      for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         if (!hdr->vs_desc_set_used[s])
            continue;
         vw.vs_desc_used_mask |= (uint8_t)BITFIELD_BIT(s);
         if (hdr->vs_desc_set_in_memory[s])
            vw.vs_desc_in_memory_mask |= (uint8_t)BITFIELD_BIT(s);
         if (hdr->vs_desc_set_dyn_sh_start[s] || hdr->vs_desc_set_dyn_sh_count[s])
            vw.vs_desc_dyn_mask |= (uint8_t)BITFIELD_BIT(s);
      }
      if (pvr_cache_range_nonzero(hdr->vs_view_index))
         vw.vs_range_mask |= PVR_VOLCANIC_GFX_VS_RANGE_VIEW_INDEX;
      if (pvr_cache_range_nonzero(hdr->vs_xfb_range))
         vw.vs_range_mask |= PVR_VOLCANIC_GFX_VS_RANGE_XFB;
      if (pvr_cache_range_nonzero(hdr->vs_point_sampler))
         vw.vs_range_mask |= PVR_VOLCANIC_GFX_VS_RANGE_POINT_SAMPLER;

      pvr_cache_write_bytes(dst, &off, &vw, sizeof(vw));
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_XFB)
         pvr_cache_write_bytes(dst, &off, hdr->xfb_strides, sizeof(hdr->xfb_strides));
      for (uint32_t loc = 0U; loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; loc++) {
         if (vw.vs_attrib_vi_mask & BITFIELD_BIT(loc)) {
            uint32_t pair[2] = {
               hdr->vs_attrib_vi_start[loc],
               hdr->vs_attrib_vi_dwords[loc],
            };
            pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
         }
      }
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_VERTEX_ID)
         pvr_cache_write_bytes(dst, &off, &hdr->vertex_pds_info.vertex_id_reg, sizeof(uint32_t));
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_INSTANCE_ID)
         pvr_cache_write_bytes(dst, &off, &hdr->vertex_pds_info.instance_id_reg, sizeof(uint32_t));
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_BASE_VERTEX)
         pvr_cache_write_bytes(dst, &off, &hdr->vertex_pds_info.base_vertex_reg, sizeof(uint32_t));
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_BASE_INSTANCE)
         pvr_cache_write_bytes(dst, &off, &hdr->vertex_pds_info.base_instance_reg, sizeof(uint32_t));
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_DRAW_ID)
         pvr_cache_write_bytes(dst, &off, &hdr->vertex_pds_info.draw_id_reg, sizeof(uint32_t));
      for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         if (vw.vs_desc_used_mask & BITFIELD_BIT(s)) {
            uint32_t pair[2] = {
               hdr->vs_desc_set_sh_start[s],
               hdr->vs_desc_set_sh_count[s],
            };
            pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
         }
         if (vw.vs_desc_dyn_mask & BITFIELD_BIT(s)) {
            uint32_t pair[2] = {
               hdr->vs_desc_set_dyn_sh_start[s],
               hdr->vs_desc_set_dyn_sh_count[s],
            };
            pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
         }
      }
      pvr_cache_write_bytes(dst, &off, hdr->vs_non_ubo_bindings,
                            sizeof(hdr->vs_non_ubo_bindings));
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_PUSH_CONST) {
         uint32_t pair[2] = { hdr->vs_push_const_start, hdr->vs_push_const_count };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
      }
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_SCRATCH) {
         uint32_t tri[3] = {
            hdr->vs_scratch_size, hdr->vs_scratch_start, hdr->vs_scratch_count,
         };
         pvr_cache_write_bytes(dst, &off, tri, sizeof(tri));
      }
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_SPILL) {
         uint32_t tri[3] = {
            hdr->vs_spill_size, hdr->vs_spill_start, hdr->vs_spill_count,
         };
         pvr_cache_write_bytes(dst, &off, tri, sizeof(tri));
      }
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_F32_MASKS) {
         uint32_t tri[3] = {
            hdr->vs_f32_linear, hdr->vs_f32_npc, hdr->vs_f32_flat,
         };
         pvr_cache_write_bytes(dst, &off, tri, sizeof(tri));
      }
      if (vw.vs_range_mask & PVR_VOLCANIC_GFX_VS_RANGE_VIEW_INDEX)
         pvr_cache_write_bytes(dst, &off, &hdr->vs_view_index, sizeof(pco_range));
      if (vw.vs_range_mask & PVR_VOLCANIC_GFX_VS_RANGE_XFB)
         pvr_cache_write_bytes(dst, &off, &hdr->vs_xfb_range, sizeof(pco_range));
      if (vw.vs_range_mask & PVR_VOLCANIC_GFX_VS_RANGE_POINT_SAMPLER)
         pvr_cache_write_bytes(dst, &off, &hdr->vs_point_sampler, sizeof(pco_range));
      if (hdr->vs_ubo_sh.count > 0U) {
         pvr_cache_write_bytes(dst, &off, hdr->vs_ubo_sh.spans,
                               hdr->vs_ubo_sh.count * sizeof(pco_ubo_sh_span));
      }
      if (hdr->vs_ubo_sh.desc_count > 0U) {
         pvr_cache_write_bytes(dst, &off, hdr->vs_ubo_sh.descs,
                               hdr->vs_ubo_sh.desc_count * sizeof(pco_desc_sh));
      }
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_CONST_POOL) {
         uint32_t pair[2] = {
            hdr->vs_const_pool_sh_start, hdr->vs_const_pool_count,
         };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
         pvr_cache_write_bytes(dst, &off, hdr->vs_const_pool,
                               hdr->vs_const_pool_count * sizeof(uint32_t));
      }
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_PREAMBLE) {
         uint32_t pair[2] = { hdr->vs_preamble_offset, hdr->vs_preamble_temps };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
      }
   }

   if (hdr->stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) {
      struct pvr_volcanic_gfx_fs_wire_header fw = {
         .fs_usc_temps = hdr->fs_usc_temps,
         .fs_usc_coeffs = hdr->fs_usc_coeffs,
         .fs_usc_shareds = hdr->fs_usc_shareds,
         .fs_entry_offset = hdr->fs_entry_offset,
         .fs_blend_consts_needed = hdr->fs_blend_consts_needed,
         .fs_color_write_mask = hdr->fs_color_write_mask,
         .fs_cb_opaque_full_mask = hdr->fs_cb_opaque_full_mask,
         .fs_uncond_color_mask = hdr->fs_uncond_color_mask,
         .fs_ubo_sh_count = (uint8_t)hdr->fs_ubo_sh.count,
         .fs_desc_sh_count = (uint8_t)hdr->fs_ubo_sh.desc_count,
      };
      if (hdr->fs_has_discard_or_mask)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_DISCARD_OR_MASK;
      if (hdr->fs_cb_dyn_unsafe)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_CB_DYN_UNSAFE;
      if (hdr->generate_prim_id)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_GEN_PRIM_ID;
      if (hdr->fs_uses_fbfetch)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_USES_FBFETCH;
      if (hdr->fs_uses_w)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_USES_W;
      if (hdr->fs_uses_z)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_USES_Z;
      if (hdr->fs_uses_depth_feedback)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_USES_DEPTH_FB;
      if (hdr->fs_uses_discard)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_USES_DISCARD;
      if (hdr->fs_writes_memory)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_WRITES_MEM;
      if (hdr->fs_sample_rate)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_SAMPLE_RATE;
      if (hdr->fs_fragcoord_vp_start || hdr->fs_fragcoord_vp_count)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_FRAGCOORD_VP;
      if (hdr->fs_blend_consts_start || hdr->fs_blend_consts_count)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_BLEND_CONSTS;
      if (hdr->fs_push_const_start || hdr->fs_push_const_count)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_PUSH_CONST;
      if (hdr->fs_meta_start || hdr->fs_meta_count)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_META;
      if (hdr->fs_tile_buffers_start || hdr->fs_tile_buffers_count)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_TILE_BUFS;
      if (hdr->fs_front_face_op_start || hdr->fs_front_face_op_count)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_FRONT_FACE;
      if (hdr->fs_scratch_size || hdr->fs_scratch_start || hdr->fs_scratch_count)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_SCRATCH;
      if (hdr->fs_spill_size || hdr->fs_spill_start || hdr->fs_spill_count)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_SPILL;
      if (hdr->fs_const_pool_count > 0U)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_CONST_POOL;
      if (hdr->fs_has_preamble)
         fw.flags |= PVR_VOLCANIC_GFX_FS_FLAG_HAS_PREAMBLE;

      for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         if (!hdr->fs_desc_set_used[s])
            continue;
         fw.fs_desc_used_mask |= (uint8_t)BITFIELD_BIT(s);
         if (hdr->fs_desc_set_in_memory[s])
            fw.fs_desc_in_memory_mask |= (uint8_t)BITFIELD_BIT(s);
         if (hdr->fs_desc_set_dyn_sh_start[s] || hdr->fs_desc_set_dyn_sh_count[s])
            fw.fs_desc_dyn_mask |= (uint8_t)BITFIELD_BIT(s);
      }
      if (pvr_cache_range_nonzero(hdr->fs_view_index))
         fw.fs_range_mask |= PVR_VOLCANIC_GFX_FS_RANGE_VIEW_INDEX;
      if (pvr_cache_range_nonzero(hdr->fs_point_sampler))
         fw.fs_range_mask |= PVR_VOLCANIC_GFX_FS_RANGE_POINT_SAMPLER;
      if (pvr_cache_range_nonzero(hdr->fs_ia_sampler))
         fw.fs_range_mask |= PVR_VOLCANIC_GFX_FS_RANGE_IA_SAMPLER;

      pvr_cache_write_bytes(dst, &off, &fw, sizeof(fw));
      for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         if (fw.fs_desc_used_mask & BITFIELD_BIT(s)) {
            uint32_t pair[2] = {
               hdr->fs_desc_set_sh_start[s],
               hdr->fs_desc_set_sh_count[s],
            };
            pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
         }
         if (fw.fs_desc_dyn_mask & BITFIELD_BIT(s)) {
            uint32_t pair[2] = {
               hdr->fs_desc_set_dyn_sh_start[s],
               hdr->fs_desc_set_dyn_sh_count[s],
            };
            pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
         }
      }
      pvr_cache_write_bytes(dst, &off, hdr->fs_non_ubo_bindings,
                            sizeof(hdr->fs_non_ubo_bindings));
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_FRAGCOORD_VP) {
         uint32_t pair[2] = { hdr->fs_fragcoord_vp_start, hdr->fs_fragcoord_vp_count };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_BLEND_CONSTS) {
         uint32_t pair[2] = { hdr->fs_blend_consts_start, hdr->fs_blend_consts_count };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_PUSH_CONST) {
         uint32_t pair[2] = { hdr->fs_push_const_start, hdr->fs_push_const_count };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_META) {
         uint32_t pair[2] = { hdr->fs_meta_start, hdr->fs_meta_count };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_TILE_BUFS) {
         uint32_t pair[2] = { hdr->fs_tile_buffers_start, hdr->fs_tile_buffers_count };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_FRONT_FACE) {
         uint32_t pair[2] = { hdr->fs_front_face_op_start, hdr->fs_front_face_op_count };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_SCRATCH) {
         uint32_t tri[3] = {
            hdr->fs_scratch_size, hdr->fs_scratch_start, hdr->fs_scratch_count,
         };
         pvr_cache_write_bytes(dst, &off, tri, sizeof(tri));
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_SPILL) {
         uint32_t tri[3] = {
            hdr->fs_spill_size, hdr->fs_spill_start, hdr->fs_spill_count,
         };
         pvr_cache_write_bytes(dst, &off, tri, sizeof(tri));
      }
      if (fw.fs_range_mask & PVR_VOLCANIC_GFX_FS_RANGE_VIEW_INDEX)
         pvr_cache_write_bytes(dst, &off, &hdr->fs_view_index, sizeof(pco_range));
      if (fw.fs_range_mask & PVR_VOLCANIC_GFX_FS_RANGE_POINT_SAMPLER)
         pvr_cache_write_bytes(dst, &off, &hdr->fs_point_sampler, sizeof(pco_range));
      if (fw.fs_range_mask & PVR_VOLCANIC_GFX_FS_RANGE_IA_SAMPLER)
         pvr_cache_write_bytes(dst, &off, &hdr->fs_ia_sampler, sizeof(pco_range));
      if (hdr->fs_ubo_sh.count > 0U) {
         pvr_cache_write_bytes(dst, &off, hdr->fs_ubo_sh.spans,
                               hdr->fs_ubo_sh.count * sizeof(pco_ubo_sh_span));
      }
      if (hdr->fs_ubo_sh.desc_count > 0U) {
         pvr_cache_write_bytes(dst, &off, hdr->fs_ubo_sh.descs,
                               hdr->fs_ubo_sh.desc_count * sizeof(pco_desc_sh));
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_CONST_POOL) {
         uint32_t pair[2] = {
            hdr->fs_const_pool_sh_start, hdr->fs_const_pool_count,
         };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
         pvr_cache_write_bytes(dst, &off, hdr->fs_const_pool,
                               hdr->fs_const_pool_count * sizeof(uint32_t));
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_PREAMBLE) {
         uint32_t pair[2] = { hdr->fs_preamble_offset, hdr->fs_preamble_temps };
         pvr_cache_write_bytes(dst, &off, pair, sizeof(pair));
      }
   }

   const uint32_t storage_unknown = hdr->storage_image_unknown ? 1U : 0U;
   pvr_cache_write_bytes(dst, &off, &storage_unknown, sizeof(storage_unknown));
   pvr_cache_write_bytes(dst, &off, hdr->storage_image_used,
                         sizeof(hdr->storage_image_used));
   pvr_cache_write_bytes(dst, &off, hdr->storage_image_writable,
                         sizeof(hdr->storage_image_writable));
   return off;
}

static bool
pvr_volcanic_deserialize_gfx_cache_entry(const uint8_t *data,
                                         size_t size,
                                         bool has_aux_stages,
                                         struct pvr_volcanic_gfx_cache_header *hdr,
                                         const uint8_t **vs_bin_out,
                                         const uint8_t **fs_bin_out,
                                         const uint8_t **aux_bin_out)
{
   struct pvr_cache_reader r = { .data = data, .size = size, .off = 0U };
   struct pvr_volcanic_gfx_cache_wire_header wire;

   if (!pvr_cache_read_bytes(&r, &wire, sizeof(wire)))
      return false;
   if (wire.magic != PVR_VOLCANIC_GFX_CACHE_MAGIC ||
       wire.version != PVR_VOLCANIC_CACHE_VERSION ||
       (wire.stage_mask & ~PVR_VOLCANIC_GFX_VALID_STAGE_MASK) != 0U)
      return false;

   memset(hdr, 0, sizeof(*hdr));
   hdr->magic = wire.magic;
   hdr->version = wire.version;
   hdr->stage_mask = wire.stage_mask;
   hdr->vs_nir_instr_count = wire.vs_nir_instr_count;
   hdr->fs_nir_instr_count = wire.fs_nir_instr_count;
   hdr->vs_binary_size = wire.vs_binary_size;
   hdr->fs_binary_size = wire.fs_binary_size;
   hdr->aux_size = wire.aux_size;

   if (hdr->stage_mask & VK_SHADER_STAGE_VERTEX_BIT) {
      struct pvr_volcanic_gfx_vs_wire_header vw;
      if (!pvr_cache_read_bytes(&r, &vw, sizeof(vw)))
         return false;
      if ((vw.flags & ~PVR_VOLCANIC_GFX_VS_FLAG_MASK) != 0U ||
          (vw.vs_range_mask & ~PVR_VOLCANIC_GFX_VS_RANGE_MASK) != 0U ||
          (vw.vs_desc_used_mask & ~PVR_VOLCANIC_CS_DESC_MASK_ALL) != 0U ||
          (vw.vs_desc_in_memory_mask & ~vw.vs_desc_used_mask) != 0U ||
          (vw.vs_desc_dyn_mask & ~vw.vs_desc_used_mask) != 0U ||
          vw.vs_ubo_sh_count > ARRAY_SIZE(hdr->vs_ubo_sh.spans) ||
          vw.vs_desc_sh_count > ARRAY_SIZE(hdr->vs_ubo_sh.descs) ||
          (vw.vs_fullscreen_cover & ~PVR_VOLCANIC_FS_COVER_MASK) != 0U ||
          vw.pad[0] || vw.pad[1])
         return false;

      hdr->vs_fullscreen_cover = vw.vs_fullscreen_cover;

      hdr->has_xfb = (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_XFB) != 0U;
      hdr->xfb_buffers_written = vw.xfb_buffers_written;
      hdr->vs_has_psiz = (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_PSIZ) != 0U;
      hdr->vs_has_viewport = (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_VIEWPORT) != 0U;
      hdr->vs_has_layer = (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_LAYER) != 0U;
      hdr->vs_writes_memory = (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_WRITES_MEM) != 0U;
      hdr->pre_raster_writes_memory =
         (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_PRE_RAST_WRITES_MEM) != 0U;
      hdr->vs_reads_global_mem =
         (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_READS_GLOBAL_MEM) != 0U;
      hdr->vs_uses_non_ubo_desc =
         (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_NON_UBO_DESC) != 0U;
      hdr->vs_clip_cull_planes = vw.vs_clip_cull_planes;
      hdr->vs_output_clip_planes = vw.vs_output_clip_planes;
      hdr->vs_usc_temps = vw.vs_usc_temps;
      hdr->vs_usc_vtxins = vw.vs_usc_vtxins;
      hdr->vs_usc_vtxouts = vw.vs_usc_vtxouts;
      hdr->vs_usc_shareds = vw.vs_usc_shareds;
      hdr->vs_entry_offset = vw.vs_entry_offset;
      hdr->vertex_pds_info.instance_id = vw.vpds_instance_id;
      hdr->vertex_pds_info.draw_id = vw.vpds_draw_id;
      hdr->vertex_pds_info.usc_temps = vw.vpds_usc_temps;
      hdr->vertex_pds_info.has_vertex_id =
         (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_VERTEX_ID) != 0U;
      hdr->vertex_pds_info.has_instance_id =
         (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_INSTANCE_ID) != 0U;
      hdr->vertex_pds_info.has_base_vertex =
         (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_BASE_VERTEX) != 0U;
      hdr->vertex_pds_info.has_base_instance =
         (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_BASE_INSTANCE) != 0U;
      hdr->vertex_pds_info.has_draw_id =
         (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_DRAW_ID) != 0U;
      hdr->vs_ubo_sh.count = vw.vs_ubo_sh_count;
      hdr->vs_ubo_sh.desc_count = vw.vs_desc_sh_count;

      if (hdr->has_xfb &&
          !pvr_cache_read_bytes(&r, hdr->xfb_strides, sizeof(hdr->xfb_strides)))
         return false;
      for (uint32_t loc = 0U; loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; loc++) {
         if (vw.vs_attrib_vi_mask & BITFIELD_BIT(loc)) {
            uint32_t pair[2];
            if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
               return false;
            hdr->vs_attrib_vi_start[loc] = pair[0];
            hdr->vs_attrib_vi_dwords[loc] = pair[1];
         }
      }
      if (hdr->vertex_pds_info.has_vertex_id &&
          !pvr_cache_read_bytes(&r, &hdr->vertex_pds_info.vertex_id_reg, sizeof(uint32_t)))
         return false;
      if (hdr->vertex_pds_info.has_instance_id &&
          !pvr_cache_read_bytes(&r, &hdr->vertex_pds_info.instance_id_reg, sizeof(uint32_t)))
         return false;
      if (hdr->vertex_pds_info.has_base_vertex &&
          !pvr_cache_read_bytes(&r, &hdr->vertex_pds_info.base_vertex_reg, sizeof(uint32_t)))
         return false;
      if (hdr->vertex_pds_info.has_base_instance &&
          !pvr_cache_read_bytes(&r, &hdr->vertex_pds_info.base_instance_reg, sizeof(uint32_t)))
         return false;
      if (hdr->vertex_pds_info.has_draw_id &&
          !pvr_cache_read_bytes(&r, &hdr->vertex_pds_info.draw_id_reg, sizeof(uint32_t)))
         return false;
      for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         if (vw.vs_desc_used_mask & BITFIELD_BIT(s)) {
            uint32_t pair[2];
            if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
               return false;
            hdr->vs_desc_set_used[s] = true;
            hdr->vs_desc_set_in_memory[s] =
               (vw.vs_desc_in_memory_mask & BITFIELD_BIT(s)) != 0U;
            hdr->vs_desc_set_sh_start[s] = pair[0];
            hdr->vs_desc_set_sh_count[s] = pair[1];
         }
         if (vw.vs_desc_dyn_mask & BITFIELD_BIT(s)) {
            uint32_t pair[2];
            if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
               return false;
            hdr->vs_desc_set_dyn_sh_start[s] = pair[0];
            hdr->vs_desc_set_dyn_sh_count[s] = pair[1];
         }
      }
      if (!pvr_cache_read_bytes(&r, hdr->vs_non_ubo_bindings,
                                sizeof(hdr->vs_non_ubo_bindings)))
         return false;
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_PUSH_CONST) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
            return false;
         hdr->vs_push_const_start = pair[0];
         hdr->vs_push_const_count = pair[1];
      }
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_SCRATCH) {
         uint32_t tri[3];
         if (!pvr_cache_read_bytes(&r, tri, sizeof(tri)))
            return false;
         hdr->vs_scratch_size = tri[0];
         hdr->vs_scratch_start = tri[1];
         hdr->vs_scratch_count = tri[2];
      }
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_SPILL) {
         uint32_t tri[3];
         if (!pvr_cache_read_bytes(&r, tri, sizeof(tri)))
            return false;
         hdr->vs_spill_size = tri[0];
         hdr->vs_spill_start = tri[1];
         hdr->vs_spill_count = tri[2];
      }
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_F32_MASKS) {
         uint32_t tri[3];
         if (!pvr_cache_read_bytes(&r, tri, sizeof(tri)))
            return false;
         hdr->vs_f32_linear = tri[0];
         hdr->vs_f32_npc = tri[1];
         hdr->vs_f32_flat = tri[2];
      }
      if ((vw.vs_range_mask & PVR_VOLCANIC_GFX_VS_RANGE_VIEW_INDEX) &&
          !pvr_cache_read_bytes(&r, &hdr->vs_view_index, sizeof(pco_range)))
         return false;
      if ((vw.vs_range_mask & PVR_VOLCANIC_GFX_VS_RANGE_XFB) &&
          !pvr_cache_read_bytes(&r, &hdr->vs_xfb_range, sizeof(pco_range)))
         return false;
      if ((vw.vs_range_mask & PVR_VOLCANIC_GFX_VS_RANGE_POINT_SAMPLER) &&
          !pvr_cache_read_bytes(&r, &hdr->vs_point_sampler, sizeof(pco_range)))
         return false;
      if (!pvr_cache_read_array(&r, hdr->vs_ubo_sh.spans, hdr->vs_ubo_sh.count,
                                ARRAY_SIZE(hdr->vs_ubo_sh.spans),
                                sizeof(pco_ubo_sh_span)) ||
          !pvr_cache_read_array(&r, hdr->vs_ubo_sh.descs, hdr->vs_ubo_sh.desc_count,
                                ARRAY_SIZE(hdr->vs_ubo_sh.descs),
                                sizeof(pco_desc_sh)))
         return false;
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_CONST_POOL) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)) ||
             pair[1] == 0U ||
             !pvr_volcanic_valid_const_pool(pair[0], pair[1], hdr->vs_usc_shareds) ||
             !pvr_cache_read_array(&r, hdr->vs_const_pool, pair[1],
                                   PCO_VOLCANIC_MAX_CONST_POOL, sizeof(uint32_t)))
            return false;
         hdr->vs_const_pool_sh_start = pair[0];
         hdr->vs_const_pool_count = pair[1];
      }
      if (vw.flags & PVR_VOLCANIC_GFX_VS_FLAG_HAS_PREAMBLE) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
            return false;
         hdr->vs_has_preamble = true;
         hdr->vs_preamble_offset = pair[0];
         hdr->vs_preamble_temps = pair[1];
      }
   } else if (hdr->vs_binary_size != 0U) {
      return false;
   }

   if (hdr->stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) {
      struct pvr_volcanic_gfx_fs_wire_header fw;
      if (!pvr_cache_read_bytes(&r, &fw, sizeof(fw)))
         return false;
      if ((fw.flags & ~PVR_VOLCANIC_GFX_FS_FLAG_MASK) != 0U ||
          (fw.fs_range_mask & ~PVR_VOLCANIC_GFX_FS_RANGE_MASK) != 0U ||
          (fw.fs_desc_used_mask & ~PVR_VOLCANIC_CS_DESC_MASK_ALL) != 0U ||
          (fw.fs_desc_in_memory_mask & ~fw.fs_desc_used_mask) != 0U ||
          (fw.fs_desc_dyn_mask & ~fw.fs_desc_used_mask) != 0U ||
          fw.fs_ubo_sh_count > ARRAY_SIZE(hdr->fs_ubo_sh.spans) ||
          fw.fs_desc_sh_count > ARRAY_SIZE(hdr->fs_ubo_sh.descs) ||
          fw.pad[0] || fw.pad[1])
         return false;

      hdr->generate_prim_id = (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_GEN_PRIM_ID) != 0U;
      hdr->fs_uses_fbfetch = (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_USES_FBFETCH) != 0U;
      hdr->fs_uses_w = (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_USES_W) != 0U;
      hdr->fs_uses_z = (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_USES_Z) != 0U;
      hdr->fs_uses_depth_feedback = (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_USES_DEPTH_FB) != 0U;
      hdr->fs_uses_discard = (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_USES_DISCARD) != 0U;
      hdr->fs_has_discard_or_mask =
         (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_DISCARD_OR_MASK) != 0U;
      hdr->fs_cb_dyn_unsafe =
         (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_CB_DYN_UNSAFE) != 0U;
      hdr->fs_writes_memory = (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_WRITES_MEM) != 0U;
      hdr->fs_sample_rate = (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_SAMPLE_RATE) != 0U;
      hdr->fs_usc_temps = fw.fs_usc_temps;
      hdr->fs_usc_coeffs = fw.fs_usc_coeffs;
      hdr->fs_usc_shareds = fw.fs_usc_shareds;
      hdr->fs_entry_offset = fw.fs_entry_offset;
      hdr->fs_blend_consts_needed = fw.fs_blend_consts_needed;
      hdr->fs_color_write_mask = fw.fs_color_write_mask;
      hdr->fs_cb_opaque_full_mask = fw.fs_cb_opaque_full_mask;
      hdr->fs_uncond_color_mask = fw.fs_uncond_color_mask;
      hdr->fs_ubo_sh.count = fw.fs_ubo_sh_count;
      hdr->fs_ubo_sh.desc_count = fw.fs_desc_sh_count;

      for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         if (fw.fs_desc_used_mask & BITFIELD_BIT(s)) {
            uint32_t pair[2];
            if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
               return false;
            hdr->fs_desc_set_used[s] = true;
            hdr->fs_desc_set_in_memory[s] =
               (fw.fs_desc_in_memory_mask & BITFIELD_BIT(s)) != 0U;
            hdr->fs_desc_set_sh_start[s] = pair[0];
            hdr->fs_desc_set_sh_count[s] = pair[1];
         }
         if (fw.fs_desc_dyn_mask & BITFIELD_BIT(s)) {
            uint32_t pair[2];
            if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
               return false;
            hdr->fs_desc_set_dyn_sh_start[s] = pair[0];
            hdr->fs_desc_set_dyn_sh_count[s] = pair[1];
         }
      }
      if (!pvr_cache_read_bytes(&r, hdr->fs_non_ubo_bindings,
                                sizeof(hdr->fs_non_ubo_bindings)))
         return false;
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_FRAGCOORD_VP) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
            return false;
         hdr->fs_fragcoord_vp_start = pair[0];
         hdr->fs_fragcoord_vp_count = pair[1];
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_BLEND_CONSTS) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
            return false;
         hdr->fs_blend_consts_start = pair[0];
         hdr->fs_blend_consts_count = pair[1];
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_PUSH_CONST) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
            return false;
         hdr->fs_push_const_start = pair[0];
         hdr->fs_push_const_count = pair[1];
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_META) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
            return false;
         hdr->fs_meta_start = pair[0];
         hdr->fs_meta_count = pair[1];
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_TILE_BUFS) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
            return false;
         hdr->fs_tile_buffers_start = pair[0];
         hdr->fs_tile_buffers_count = pair[1];
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_FRONT_FACE) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
            return false;
         hdr->fs_front_face_op_start = pair[0];
         hdr->fs_front_face_op_count = pair[1];
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_SCRATCH) {
         uint32_t tri[3];
         if (!pvr_cache_read_bytes(&r, tri, sizeof(tri)))
            return false;
         hdr->fs_scratch_size = tri[0];
         hdr->fs_scratch_start = tri[1];
         hdr->fs_scratch_count = tri[2];
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_SPILL) {
         uint32_t tri[3];
         if (!pvr_cache_read_bytes(&r, tri, sizeof(tri)))
            return false;
         hdr->fs_spill_size = tri[0];
         hdr->fs_spill_start = tri[1];
         hdr->fs_spill_count = tri[2];
      }
      if ((fw.fs_range_mask & PVR_VOLCANIC_GFX_FS_RANGE_VIEW_INDEX) &&
          !pvr_cache_read_bytes(&r, &hdr->fs_view_index, sizeof(pco_range)))
         return false;
      if ((fw.fs_range_mask & PVR_VOLCANIC_GFX_FS_RANGE_POINT_SAMPLER) &&
          !pvr_cache_read_bytes(&r, &hdr->fs_point_sampler, sizeof(pco_range)))
         return false;
      if ((fw.fs_range_mask & PVR_VOLCANIC_GFX_FS_RANGE_IA_SAMPLER) &&
          !pvr_cache_read_bytes(&r, &hdr->fs_ia_sampler, sizeof(pco_range)))
         return false;
      if (!pvr_cache_read_array(&r, hdr->fs_ubo_sh.spans, hdr->fs_ubo_sh.count,
                                ARRAY_SIZE(hdr->fs_ubo_sh.spans),
                                sizeof(pco_ubo_sh_span)) ||
          !pvr_cache_read_array(&r, hdr->fs_ubo_sh.descs, hdr->fs_ubo_sh.desc_count,
                                ARRAY_SIZE(hdr->fs_ubo_sh.descs),
                                sizeof(pco_desc_sh)))
         return false;
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_CONST_POOL) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)) ||
             pair[1] == 0U ||
             !pvr_volcanic_valid_const_pool(pair[0], pair[1], hdr->fs_usc_shareds) ||
             !pvr_cache_read_array(&r, hdr->fs_const_pool, pair[1],
                                   PCO_VOLCANIC_MAX_CONST_POOL, sizeof(uint32_t)))
            return false;
         hdr->fs_const_pool_sh_start = pair[0];
         hdr->fs_const_pool_count = pair[1];
      }
      if (fw.flags & PVR_VOLCANIC_GFX_FS_FLAG_HAS_PREAMBLE) {
         uint32_t pair[2];
         if (!pvr_cache_read_bytes(&r, pair, sizeof(pair)))
            return false;
         hdr->fs_has_preamble = true;
         hdr->fs_preamble_offset = pair[0];
         hdr->fs_preamble_temps = pair[1];
      }
   } else if (hdr->fs_binary_size != 0U) {
      return false;
   }

   uint32_t storage_unknown = 0U;
   if (!pvr_cache_read_bytes(&r, &storage_unknown, sizeof(storage_unknown)) ||
       storage_unknown > 1U ||
       !pvr_cache_read_bytes(&r, hdr->storage_image_used,
                             sizeof(hdr->storage_image_used)) ||
       !pvr_cache_read_bytes(&r, hdr->storage_image_writable,
                             sizeof(hdr->storage_image_writable)))
      return false;
   hdr->storage_image_unknown = storage_unknown != 0U;

   const size_t rem = r.size - r.off;
   if (hdr->vs_binary_size > rem ||
       hdr->fs_binary_size > rem - hdr->vs_binary_size ||
       hdr->aux_size != rem - hdr->vs_binary_size - hdr->fs_binary_size)
      return false;
   if (has_aux_stages ? (hdr->aux_size == 0U) : (hdr->aux_size != 0U))
      return false;

   *vs_bin_out = r.data + r.off;
   *fs_bin_out = *vs_bin_out + hdr->vs_binary_size;
   *aux_bin_out = *fs_bin_out + hdr->fs_binary_size;
   return true;
}

static bool
pvr_volcanic_aux_has_gs_xfb(const struct pvr_volcanic_gfx_aux_cache_header *aux_hdr)
{
   if (aux_hdr->gs_xfb_streams_written != 0U || aux_hdr->gs_xfb_output_count != 0U)
      return true;
   for (unsigned i = 0U; i < ARRAY_SIZE(aux_hdr->gs_xfb_buffers); i++) {
      if (aux_hdr->gs_xfb_buffers[i] != 0U)
         return true;
   }
   for (unsigned i = 0U; i < ARRAY_SIZE(aux_hdr->gs_xfb_strides); i++) {
      if (aux_hdr->gs_xfb_strides[i] != 0U)
         return true;
   }
   for (unsigned i = 0U; i < ARRAY_SIZE(aux_hdr->gs_xfb_stream_dwords); i++) {
      if (aux_hdr->gs_xfb_stream_dwords[i] != 0U)
         return true;
   }
   return false;
}

static bool
pvr_volcanic_gfx_aux_header_size(const struct pvr_volcanic_gfx_aux_cache_header *aux_hdr,
                                 size_t *out_size)
{
   size_t sz = sizeof(struct pvr_volcanic_gfx_aux_cache_wire_header);

   const bool has_gs_fields = aux_hdr->has_gs || aux_hdr->tess_has_gs;
   if (has_gs_fields) {
      if (!pvr_cache_add_size(&sz, sizeof(struct pvr_volcanic_gfx_aux_gs_wire)))
         return false;
      if (pvr_volcanic_aux_has_gs_xfb(aux_hdr)) {
         if (!pvr_cache_add_size(&sz, sizeof(aux_hdr->gs_xfb_streams_written) +
                                      sizeof(aux_hdr->gs_xfb_buffers) +
                                      sizeof(aux_hdr->gs_xfb_strides) +
                                      sizeof(aux_hdr->gs_xfb_stream_dwords)))
            return false;
      }
      if (!pvr_cache_add_array_size(&sz, aux_hdr->gs_xfb_output_count,
                                    PVR_XFB_MAX_TOTAL_VARYINGS,
                                    sizeof(struct pvr_volcanic_gs_xfb_output)))
         return false;
   }
   if (aux_hdr->is_tess &&
       !pvr_cache_add_size(&sz, sizeof(struct pvr_volcanic_gfx_aux_tess_wire)))
      return false;

   *out_size = sz;
   return true;
}

static size_t
pvr_volcanic_serialize_gfx_aux_header(uint8_t *dst,
                                      const struct pvr_volcanic_gfx_aux_cache_header *aux_hdr)
{
   const bool has_gs_fields = aux_hdr->has_gs || aux_hdr->tess_has_gs;
   const bool has_gs_xfb = has_gs_fields && pvr_volcanic_aux_has_gs_xfb(aux_hdr);
   struct pvr_volcanic_gfx_aux_cache_wire_header wire = {
      .magic = aux_hdr->magic,
      .total_size = aux_hdr->total_size,
      .topology = (uint32_t)aux_hdr->topology,
      .sub_pipe_mask = aux_hdr->sub_pipe_mask,
      .gs_out_dwords = aux_hdr->gs_out_dwords,
      .vs_gs_out_va_start = aux_hdr->vs_gs_out_va_start,
      .vs_gs_out_va_count = aux_hdr->vs_gs_out_va_count,
   };
   memcpy(wire.sub_pipe_blob_size, aux_hdr->sub_pipe_blob_size,
          sizeof(wire.sub_pipe_blob_size));
   if (aux_hdr->has_gs)
      wire.flags |= PVR_VOLCANIC_GFX_AUX_FLAG_HAS_GS;
   if (has_gs_xfb)
      wire.flags |= PVR_VOLCANIC_GFX_AUX_FLAG_HAS_GS_XFB;
   if (aux_hdr->is_tess)
      wire.flags |= PVR_VOLCANIC_GFX_AUX_FLAG_IS_TESS;
   if (aux_hdr->tess_ccw)
      wire.flags |= PVR_VOLCANIC_GFX_AUX_FLAG_TESS_CCW;
   if (aux_hdr->tess_point_mode)
      wire.flags |= PVR_VOLCANIC_GFX_AUX_FLAG_TESS_POINT_MODE;
   if (aux_hdr->tess_has_gs)
      wire.flags |= PVR_VOLCANIC_GFX_AUX_FLAG_TESS_HAS_GS;
   if (aux_hdr->tess_eval_vs)
      wire.flags |= PVR_VOLCANIC_GFX_AUX_FLAG_TESS_EVAL_VS;
   if (aux_hdr->tess_use_global_vs)
      wire.flags |= PVR_VOLCANIC_GFX_AUX_FLAG_TESS_USE_GLOBAL_VS;

   size_t off = 0U;
   pvr_cache_write_bytes(dst, &off, &wire, sizeof(wire));

   if (has_gs_fields) {
      const struct pvr_volcanic_gfx_aux_gs_wire gw = {
         .gs_input_topology = (uint32_t)aux_hdr->gs_input_topology,
         .gs_output_topology = (uint32_t)aux_hdr->gs_output_topology,
         .gs_invocations = aux_hdr->gs_invocations,
         .gs_viewport_dw_plus_one = aux_hdr->gs_viewport_dw_plus_one,
         .gs_out_verts_per_prim = aux_hdr->gs_out_verts_per_prim,
         .gs_slot_capacity = aux_hdr->gs_slot_capacity,
         .gs_xfb_output_count = aux_hdr->gs_xfb_output_count,
      };
      pvr_cache_write_bytes(dst, &off, &gw, sizeof(gw));
      if (has_gs_xfb) {
         pvr_cache_write_bytes(dst, &off, &aux_hdr->gs_xfb_streams_written,
                               sizeof(aux_hdr->gs_xfb_streams_written));
         pvr_cache_write_bytes(dst, &off, aux_hdr->gs_xfb_buffers,
                               sizeof(aux_hdr->gs_xfb_buffers));
         pvr_cache_write_bytes(dst, &off, aux_hdr->gs_xfb_strides,
                               sizeof(aux_hdr->gs_xfb_strides));
         pvr_cache_write_bytes(dst, &off, aux_hdr->gs_xfb_stream_dwords,
                               sizeof(aux_hdr->gs_xfb_stream_dwords));
      }
      if (aux_hdr->gs_xfb_output_count > 0U) {
         pvr_cache_write_bytes(dst, &off, aux_hdr->gs_xfb_outputs,
                               aux_hdr->gs_xfb_output_count *
                                  sizeof(struct pvr_volcanic_gs_xfb_output));
      }
   }

   if (aux_hdr->is_tess) {
      const struct pvr_volcanic_gfx_aux_tess_wire tw = {
         .tess_domain = aux_hdr->tess_domain,
         .tess_spacing = aux_hdr->tess_spacing,
         .tess_grid_level = aux_hdr->tess_grid_level,
         .tess_max_level = aux_hdr->tess_max_level,
         .tess_tcs_out_cp = aux_hdr->tess_tcs_out_cp,
         .tess_patch_cp_static = aux_hdr->tess_patch_cp_static,
         .tess_domain_origin_static = aux_hdr->tess_domain_origin_static,
         .tess_vs_out_dwords = aux_hdr->tess_vs_out_dwords,
         .tess_vtx_out_dwords = aux_hdr->tess_vtx_out_dwords,
         .tess_patch_out_dwords = aux_hdr->tess_patch_out_dwords,
         .tess_patch_stride_dw = aux_hdr->tess_patch_stride_dw,
         .tess_tes_out_dwords = aux_hdr->tess_tes_out_dwords,
         .tess_patch_buf_total_dw = aux_hdr->tess_patch_buf_total_dw,
      };
      pvr_cache_write_bytes(dst, &off, &tw, sizeof(tw));
   }

   return off;
}

static bool
pvr_volcanic_deserialize_gfx_aux_header(const uint8_t *data,
                                        size_t aux_size,
                                        struct pvr_volcanic_gfx_aux_cache_header *aux_hdr,
                                        size_t *sub_off_out)
{
   struct pvr_cache_reader r = { .data = data, .size = aux_size, .off = 0U };
   struct pvr_volcanic_gfx_aux_cache_wire_header wire;

   if (!pvr_cache_read_bytes(&r, &wire, sizeof(wire)))
      return false;
   if (wire.magic != PVR_VOLCANIC_GFX_AUX_CACHE_MAGIC ||
       wire.total_size != aux_size ||
       wire.pad[0] != 0U || wire.pad[1] != 0U || wire.pad[2] != 0U ||
       (wire.flags & ~PVR_VOLCANIC_GFX_AUX_FLAG_MASK) != 0U ||
       (wire.sub_pipe_mask &
        ~((1U << PVR_VOLCANIC_GFX_AUX_PIPE_COUNT) - 1U)) != 0U)
      return false;

   memset(aux_hdr, 0, sizeof(*aux_hdr));
   aux_hdr->magic = wire.magic;
   aux_hdr->total_size = wire.total_size;
   aux_hdr->topology = (VkPrimitiveTopology)wire.topology;
   aux_hdr->has_gs = (wire.flags & PVR_VOLCANIC_GFX_AUX_FLAG_HAS_GS) != 0U;
   aux_hdr->is_tess = (wire.flags & PVR_VOLCANIC_GFX_AUX_FLAG_IS_TESS) != 0U;
   aux_hdr->tess_ccw = (wire.flags & PVR_VOLCANIC_GFX_AUX_FLAG_TESS_CCW) != 0U;
   aux_hdr->tess_point_mode =
      (wire.flags & PVR_VOLCANIC_GFX_AUX_FLAG_TESS_POINT_MODE) != 0U;
   aux_hdr->tess_has_gs =
      (wire.flags & PVR_VOLCANIC_GFX_AUX_FLAG_TESS_HAS_GS) != 0U;
   aux_hdr->tess_eval_vs =
      (wire.flags & PVR_VOLCANIC_GFX_AUX_FLAG_TESS_EVAL_VS) != 0U;
   aux_hdr->tess_use_global_vs =
      (wire.flags & PVR_VOLCANIC_GFX_AUX_FLAG_TESS_USE_GLOBAL_VS) != 0U;
   aux_hdr->sub_pipe_mask = wire.sub_pipe_mask;
   memcpy(aux_hdr->sub_pipe_blob_size, wire.sub_pipe_blob_size,
          sizeof(aux_hdr->sub_pipe_blob_size));
   aux_hdr->gs_out_dwords = wire.gs_out_dwords;
   aux_hdr->vs_gs_out_va_start = wire.vs_gs_out_va_start;
   aux_hdr->vs_gs_out_va_count = wire.vs_gs_out_va_count;

   const bool has_gs_fields = aux_hdr->has_gs || aux_hdr->tess_has_gs;
   const bool has_gs_xfb =
      (wire.flags & PVR_VOLCANIC_GFX_AUX_FLAG_HAS_GS_XFB) != 0U;
   if (has_gs_xfb && !has_gs_fields)
      return false;

   if (has_gs_fields) {
      struct pvr_volcanic_gfx_aux_gs_wire gw;
      if (!pvr_cache_read_bytes(&r, &gw, sizeof(gw)))
         return false;
      if (gw.gs_xfb_output_count > PVR_XFB_MAX_TOTAL_VARYINGS)
         return false;
      aux_hdr->gs_input_topology = (VkPrimitiveTopology)gw.gs_input_topology;
      aux_hdr->gs_output_topology = (VkPrimitiveTopology)gw.gs_output_topology;
      aux_hdr->gs_invocations = gw.gs_invocations;
      aux_hdr->gs_viewport_dw_plus_one = gw.gs_viewport_dw_plus_one;
      aux_hdr->gs_out_verts_per_prim = gw.gs_out_verts_per_prim;
      aux_hdr->gs_slot_capacity = gw.gs_slot_capacity;
      aux_hdr->gs_xfb_output_count = gw.gs_xfb_output_count;

      if (has_gs_xfb) {
         if (!pvr_cache_read_bytes(&r, &aux_hdr->gs_xfb_streams_written,
                                   sizeof(aux_hdr->gs_xfb_streams_written)) ||
             !pvr_cache_read_bytes(&r, aux_hdr->gs_xfb_buffers,
                                   sizeof(aux_hdr->gs_xfb_buffers)) ||
             !pvr_cache_read_bytes(&r, aux_hdr->gs_xfb_strides,
                                   sizeof(aux_hdr->gs_xfb_strides)) ||
             !pvr_cache_read_bytes(&r, aux_hdr->gs_xfb_stream_dwords,
                                   sizeof(aux_hdr->gs_xfb_stream_dwords)))
            return false;
      }
      if (!pvr_cache_read_array(&r, aux_hdr->gs_xfb_outputs,
                                aux_hdr->gs_xfb_output_count,
                                PVR_XFB_MAX_TOTAL_VARYINGS,
                                sizeof(struct pvr_volcanic_gs_xfb_output)))
         return false;
   }

   if (aux_hdr->is_tess) {
      struct pvr_volcanic_gfx_aux_tess_wire tw;
      if (!pvr_cache_read_bytes(&r, &tw, sizeof(tw)))
         return false;
      if (tw.tess_max_level > 64U || tw.pad != 0U)
         return false;
      aux_hdr->tess_domain = tw.tess_domain;
      aux_hdr->tess_spacing = tw.tess_spacing;
      aux_hdr->tess_grid_level = tw.tess_grid_level;
      aux_hdr->tess_max_level = tw.tess_max_level ? tw.tess_max_level : 64U;
      aux_hdr->tess_tcs_out_cp = tw.tess_tcs_out_cp;
      aux_hdr->tess_patch_cp_static = tw.tess_patch_cp_static;
      aux_hdr->tess_domain_origin_static = tw.tess_domain_origin_static;
      aux_hdr->tess_vs_out_dwords = tw.tess_vs_out_dwords;
      aux_hdr->tess_vtx_out_dwords = tw.tess_vtx_out_dwords;
      aux_hdr->tess_patch_out_dwords = tw.tess_patch_out_dwords;
      aux_hdr->tess_patch_stride_dw = tw.tess_patch_stride_dw;
      aux_hdr->tess_tes_out_dwords = tw.tess_tes_out_dwords;
      aux_hdr->tess_patch_buf_total_dw = tw.tess_patch_buf_total_dw;
   }

   *sub_off_out = r.off;
   return true;
}

static void
pvr_volcanic_fill_cs_cache_header(struct pvr_volcanic_cs_cache_header *hdr,
                                  const struct pvr_volcanic_pipeline *pipeline)
{
   memset(hdr, 0, sizeof(*hdr));
   hdr->magic = PVR_VOLCANIC_CS_CACHE_MAGIC;
   hdr->version = PVR_VOLCANIC_CACHE_VERSION;
   hdr->binary_size = pipeline->compute.binary_size;
   memcpy(hdr->workgroup_size, pipeline->compute.workgroup_size,
          sizeof(hdr->workgroup_size));
   hdr->subgroup_size = pipeline->compute.subgroup_size;
   hdr->shared_size = pipeline->compute.shared_size;
   hdr->nir_instr_count = pipeline->compute.nir_instr_count;
   hdr->usc_temps = pipeline->compute.usc_temps;
   hdr->usc_vtxins = pipeline->compute.usc_vtxins;
   hdr->usc_coeffs = pipeline->compute.usc_coeffs;
   hdr->usc_shareds = pipeline->compute.usc_shareds;
   hdr->entry_offset = pipeline->compute.entry_offset;
   hdr->has_preamble = pipeline->compute.has_preamble;
   hdr->preamble_offset = pipeline->compute.preamble_offset;
   hdr->preamble_temps = pipeline->compute.preamble_temps;
   hdr->has_workgroup_id = pipeline->compute.has_workgroup_id;
   hdr->global_shmem = pipeline->compute.global_shmem;
   hdr->local_shmem = pipeline->compute.local_shmem;
   hdr->uses_barriers = pipeline->compute.uses_barriers;
   hdr->global_shmem_sh_start = pipeline->compute.global_shmem_sh_start;
   hdr->global_shmem_size = pipeline->compute.global_shmem_size;
   hdr->desc_set_used_mask = pipeline->compute.desc_set_used_mask;
   hdr->desc_set_in_memory_mask = pipeline->compute.desc_set_in_memory_mask;
   memcpy(hdr->storage_image_used, pipeline->compute.storage_image_used,
          sizeof(hdr->storage_image_used));
   memcpy(hdr->storage_image_writable, pipeline->compute.storage_image_writable,
          sizeof(hdr->storage_image_writable));
   hdr->storage_image_unknown = pipeline->compute.storage_image_unknown;
   memcpy(hdr->desc_set_ranges, pipeline->compute.desc_set_ranges,
          sizeof(hdr->desc_set_ranges));
   memcpy(hdr->dynamic_desc_set_ranges,
          pipeline->compute.dynamic_desc_set_ranges,
          sizeof(hdr->dynamic_desc_set_ranges));
   hdr->scratch_info = pipeline->compute.scratch_info;
   hdr->scratch_size = pipeline->compute.scratch_size;
   hdr->spill_info = pipeline->compute.spill_info;
   hdr->spill_size = pipeline->compute.spill_size;
   hdr->point_sampler = pipeline->compute.point_sampler;
   hdr->push_consts_range = pipeline->compute.push_consts_range;
   hdr->num_workgroups_range = pipeline->compute.num_workgroups_range;
   hdr->usc_base_shareds = pipeline->compute.usc_base_shareds;
   hdr->ubo_sh_span_count = pipeline->compute.ubo_sh_span_count;
   if (hdr->ubo_sh_span_count > 0U) {
      memcpy(hdr->ubo_sh_spans, pipeline->compute.ubo_sh_spans,
             hdr->ubo_sh_span_count * sizeof(pco_ubo_sh_span));
   }
   hdr->const_pool_count = pipeline->compute.const_pool_count;
   hdr->const_pool_sh_start = pipeline->compute.const_pool_sh_start;
   if (hdr->const_pool_count > 0U) {
      memcpy(hdr->const_pool, pipeline->compute.const_pool,
             hdr->const_pool_count * sizeof(uint32_t));
   }
   hdr->has_local_id = pipeline->compute.has_local_id;
   hdr->local_id_reg = pipeline->compute.local_id_reg;
   hdr->workgroup_id_reg = pipeline->compute.workgroup_id_reg;
   hdr->wgid_comps = pipeline->compute.wgid_comps;
   hdr->gs_params_sh_start = pipeline->compute.gs_params_sh_start;
   hdr->gs_params_sh_count = pipeline->compute.gs_params_sh_count;
}

static VkResult
pvr_volcanic_upload_compute_pds_ex(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   bool has_local_id,
   uint32_t local_id_reg,
   bool has_wgid,
   uint32_t wgid_reg,
   uint8_t wgid_comps,
   bool uses_barriers,
   const VkAllocationCallbacks *allocator);

static VkResult
pvr_volcanic_restore_cs_pipeline(struct pvr_device *device,
                                 struct pvr_volcanic_pipeline *pipeline,
                                 const struct pvr_volcanic_cs_cache_header *hdr,
                                 const uint8_t *bin_data,
                                 const VkAllocationCallbacks *allocator)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);

   memcpy(pipeline->compute.workgroup_size, hdr->workgroup_size,
          sizeof(hdr->workgroup_size));
   pipeline->compute.subgroup_size =
      hdr->subgroup_size ? hdr->subgroup_size
                         : pipeline->target_info.subgroup_size;
   pipeline->compute.max_instances =
      volcanic_get_max_instances_per_task(dev_info);
   pipeline->compute.shared_size = hdr->shared_size;
   pipeline->compute.nir_instr_count = hdr->nir_instr_count;
   pipeline->compute.usc_temps = hdr->usc_temps;
   pipeline->compute.usc_vtxins = hdr->usc_vtxins;
   pipeline->compute.usc_coeffs = hdr->usc_coeffs;
   pipeline->compute.usc_shareds = hdr->usc_shareds;
   pipeline->compute.entry_offset = hdr->entry_offset;
   pipeline->compute.has_preamble = hdr->has_preamble;
   pipeline->compute.preamble_offset = hdr->preamble_offset;
   pipeline->compute.preamble_temps = hdr->preamble_temps;
   pipeline->compute.has_workgroup_id = hdr->has_workgroup_id;
   pipeline->compute.global_shmem = hdr->global_shmem;
   pipeline->compute.local_shmem = hdr->local_shmem;
   pipeline->compute.uses_barriers = hdr->uses_barriers;
   pipeline->compute.global_shmem_sh_start = hdr->global_shmem_sh_start;
   pipeline->compute.global_shmem_size = hdr->global_shmem_size;
   pipeline->compute.desc_set_used_mask = hdr->desc_set_used_mask;
   pipeline->compute.desc_set_in_memory_mask = hdr->desc_set_in_memory_mask;
   memcpy(pipeline->compute.storage_image_used, hdr->storage_image_used,
          sizeof(hdr->storage_image_used));
   memcpy(pipeline->compute.storage_image_writable, hdr->storage_image_writable,
          sizeof(hdr->storage_image_writable));
   pipeline->compute.storage_image_unknown = hdr->storage_image_unknown;
   memcpy(pipeline->compute.desc_set_ranges, hdr->desc_set_ranges,
          sizeof(hdr->desc_set_ranges));
   memcpy(pipeline->compute.dynamic_desc_set_ranges,
          hdr->dynamic_desc_set_ranges,
          sizeof(hdr->dynamic_desc_set_ranges));
   pipeline->compute.scratch_info = hdr->scratch_info;
   pipeline->compute.scratch_size = hdr->scratch_size;
   pipeline->compute.spill_info = hdr->spill_info;
   pipeline->compute.spill_size = hdr->spill_size;
   pipeline->compute.point_sampler = hdr->point_sampler;
   pipeline->compute.push_consts_range = hdr->push_consts_range;
   pipeline->compute.num_workgroups_range = hdr->num_workgroups_range;
   pipeline->compute.usc_base_shareds = hdr->usc_base_shareds;
   if (hdr->ubo_sh_span_count > PCO_VOLCANIC_MAX_UBO_SH_SPANS ||
       hdr->const_pool_count > PCO_VOLCANIC_MAX_CONST_POOL)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   pipeline->compute.ubo_sh_span_count = hdr->ubo_sh_span_count;
   if (pipeline->compute.ubo_sh_span_count > 0U) {
      memcpy(pipeline->compute.ubo_sh_spans, hdr->ubo_sh_spans,
             pipeline->compute.ubo_sh_span_count * sizeof(pco_ubo_sh_span));
   }
   pipeline->compute.const_pool_count = hdr->const_pool_count;
   pipeline->compute.const_pool_sh_start = hdr->const_pool_sh_start;
   if (pipeline->compute.const_pool_count > 0U) {
      memcpy(pipeline->compute.const_pool, hdr->const_pool,
             pipeline->compute.const_pool_count * sizeof(uint32_t));
   }
   pipeline->compute.has_local_id = hdr->has_local_id;
   pipeline->compute.local_id_reg = hdr->local_id_reg;
   pipeline->compute.workgroup_id_reg = hdr->workgroup_id_reg;
   pipeline->compute.wgid_comps = hdr->wgid_comps;
   pipeline->compute.gs_params_sh_start = hdr->gs_params_sh_start;
   pipeline->compute.gs_params_sh_count = hdr->gs_params_sh_count;

   VkResult result = pvr_gpu_upload_usc(device, bin_data, hdr->binary_size,
                                        cache_line_size,
                                        &pipeline->compute.shader_bo);
   if (result == VK_SUCCESS) {
      result = pvr_volcanic_upload_compute_pds_ex(
         device, pipeline, hdr->has_local_id, hdr->local_id_reg,
         hdr->has_workgroup_id, hdr->workgroup_id_reg,
         hdr->wgid_comps, hdr->uses_barriers, allocator);
   }
   if (result == VK_SUCCESS) {
      pipeline->compute.binary_copy = vk_alloc2(
         &device->vk.alloc, allocator, hdr->binary_size, 8,
         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline->compute.binary_copy) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else {
         memcpy(pipeline->compute.binary_copy, bin_data, hdr->binary_size);
         pipeline->compute.binary_size = hdr->binary_size;
         pipeline->binary_encoded = true;
      }
   }
   return result;
}

static bool
pvr_volcanic_hash_graphics_pipeline(struct pvr_device *device,
                                    const struct pvr_volcanic_pipeline *pipeline,
                                    const VkGraphicsPipelineCreateInfo *info,
                                    const VkPipelineShaderStageCreateInfo *vs_stage,
                                    const VkPipelineShaderStageCreateInfo *tcs_stage,
                                    const VkPipelineShaderStageCreateInfo *tes_stage,
                                    const VkPipelineShaderStageCreateInfo *gs_stage,
                                    const VkPipelineShaderStageCreateInfo *fs_stage,
                                    const pco_data *fs_data,
                                    bool color_only_discard,
                                    blake3_hash key_out)
{
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);

   uint32_t magic = PVR_VOLCANIC_GFX_CACHE_MAGIC;
   uint32_t version = PVR_VOLCANIC_CACHE_VERSION;
   uint64_t bvnc = pvr_get_packed_bvnc(&device->pdevice->dev_info);
   const bool has_aux_stages = (tcs_stage || tes_stage || gs_stage);
   uint8_t vs_robust =
      (vs_stage && pvr_volcanic_pipeline_robust_buffer_access(
                      device, info->pNext, vs_stage->pNext))
         ? 1U
         : 0U;
   uint8_t fs_robust =
      (fs_stage && pvr_volcanic_pipeline_robust_buffer_access(
                      device, info->pNext, fs_stage->pNext))
         ? 1U
         : 0U;
   uint8_t tcs_robust =
      (tcs_stage && pvr_volcanic_pipeline_robust_buffer_access(
                       device, info->pNext, tcs_stage->pNext))
         ? 1U
         : 0U;
   uint8_t tes_robust =
      (tes_stage && pvr_volcanic_pipeline_robust_buffer_access(
                       device, info->pNext, tes_stage->pNext))
         ? 1U
         : 0U;
   uint8_t gs_robust =
      (gs_stage && pvr_volcanic_pipeline_robust_buffer_access(
                      device, info->pNext, gs_stage->pNext))
         ? 1U
         : 0U;
   uint8_t robust = (uint8_t)(vs_robust | (fs_robust << 1) |
                              (tcs_robust << 2) | (tes_robust << 3) |
                              (gs_robust << 4));
   const VkPrimitiveTopology input_topology =
      (info && info->pInputAssemblyState)
         ? info->pInputAssemblyState->topology
         : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   uint8_t allow_psiz =
      (input_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ||
       BITSET_TEST(pipeline->graphics.dynamic_states,
                   MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY)) ? 1U : 0U;
   uint8_t elide_tao = pco_volcanic_elide_array_tao() ? 1U : 0U;
   uint32_t stage_mask =
      (vs_stage ? VK_SHADER_STAGE_VERTEX_BIT : 0U) |
      (tcs_stage ? VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT : 0U) |
      (tes_stage ? VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT : 0U) |
      (gs_stage ? VK_SHADER_STAGE_GEOMETRY_BIT : 0U) |
      (fs_stage ? VK_SHADER_STAGE_FRAGMENT_BIT : 0U);
   _mesa_blake3_update(&ctx, &magic, sizeof(magic));
   _mesa_blake3_update(&ctx, &version, sizeof(version));
   _mesa_blake3_update(&ctx, &bvnc, sizeof(bvnc));
   _mesa_blake3_update(&ctx, &robust, sizeof(robust));
   _mesa_blake3_update(&ctx, &allow_psiz, sizeof(allow_psiz));
   _mesa_blake3_update(&ctx, &elide_tao, sizeof(elide_tao));
   _mesa_blake3_update(&ctx, &stage_mask, sizeof(stage_mask));
   _mesa_blake3_update(&ctx,
                       pipeline->graphics.color_attachment_locations,
                       sizeof(pipeline->graphics.color_attachment_locations));

   const VkPipelineShaderStageCreateInfo *stages[5] = {
      vs_stage, tcs_stage, tes_stage, gs_stage, fs_stage,
   };
   for (unsigned s = 0U; s < ARRAY_SIZE(stages); s++) {
      if (!stages[s])
         continue;
      if (!pvr_volcanic_stage_can_hash(stages[s]))
         return false;
      blake3_hash sh;
      vk_pipeline_hash_shader_stage(pipeline->pipeline_flags, stages[s], NULL, sh);
      _mesa_blake3_update(&ctx, sh, sizeof(sh));
   }

   pvr_volcanic_hash_pipeline_layout(&ctx, pipeline->layout);

   uint32_t attrib_fmts[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS] = { 0 };
   if (info && info->pVertexInputState &&
       info->pVertexInputState->pVertexAttributeDescriptions) {
      const VkPipelineVertexInputStateCreateInfo *vi = info->pVertexInputState;
      for (uint32_t i = 0U; i < vi->vertexAttributeDescriptionCount; i++) {
         const VkVertexInputAttributeDescription *attr =
            &vi->pVertexAttributeDescriptions[i];
         if (attr->location < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS)
            attrib_fmts[attr->location] = (uint32_t)vk_format_to_pipe_format(attr->format);
      }
   }
   _mesa_blake3_update(&ctx, attrib_fmts, sizeof(attrib_fmts));

   if (has_aux_stages) {
      /* Compute-lowered TCS/TES/GS bake topology, vertex binding/offset/rate/divisor,
       * tessellation state, and compute codegen knobs into the generated CS pipelines. */
      uint32_t aux_meta[4] = {
         (uint32_t)input_topology,
         pvr_volcanic_compute_cache_flags(false),
         pco_volcanic_shmem_budget(device->pdevice->pco_ctx),
         device->volcanic.min_vtxins,
      };
      _mesa_blake3_update(&ctx, aux_meta, sizeof(aux_meta));

      uint32_t vtx_counts[2] = {
         pipeline->graphics.vertex_attrib_count,
         pipeline->graphics.vertex_binding_count,
      };
      _mesa_blake3_update(&ctx, vtx_counts, sizeof(vtx_counts));
      for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
         uint32_t aw[4] = {
            pipeline->graphics.vertex_attribs[a].location,
            pipeline->graphics.vertex_attribs[a].binding,
            pipeline->graphics.vertex_attribs[a].offset,
            (uint32_t)pipeline->graphics.vertex_attribs[a].format,
         };
         _mesa_blake3_update(&ctx, aw, sizeof(aw));
      }
      for (uint32_t b = 0U; b < pipeline->graphics.vertex_binding_count; b++) {
         uint32_t bw[3] = {
            pipeline->graphics.vertex_bindings[b].binding,
            (uint32_t)pipeline->graphics.vertex_bindings[b].input_rate,
            pipeline->graphics.vertex_bindings[b].divisor,
         };
         _mesa_blake3_update(&ctx, bw, sizeof(bw));
      }

      if (tcs_stage || tes_stage) {
         uint32_t static_cp = 1U;
         uint32_t domain_origin = 0U;
         if (info && info->pTessellationState) {
            if (info->pTessellationState->patchControlPoints)
               static_cp = info->pTessellationState->patchControlPoints;
            const VkPipelineTessellationDomainOriginStateCreateInfo *do_info =
               vk_find_struct_const(
                  info->pTessellationState->pNext,
                  PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO);
            if (do_info)
               domain_origin = do_info->domainOrigin;
         }
         uint32_t tess_meta[2] = { CLAMP(static_cp, 1U, 32U), domain_origin };
         _mesa_blake3_update(&ctx, tess_meta, sizeof(tess_meta));
      }
   }

   if (fs_stage) {
      uint32_t fs_meta[4] = {
         fs_data->fs.rasterization_samples,
         (fs_data->fs.uses.alpha_to_coverage ? 1U : 0U) |
            (fs_data->fs.uses.alpha_to_one ? 2U : 0U) |
            (color_only_discard ? 4U : 0U) |
            (pipeline->graphics.sample_shading_enable ? 8U : 0U) |
            (fs_data->fs.blend_opts.logicop_enable ? 16U : 0U) |
            (pvr_volcanic_needs_depth_clamp(pipeline) ? 32U : 0U) |
            (fs_data->fs.meta_present.color_write_enable ? 64U : 0U),
         (uint32_t)fs_data->fs.blend_opts.logicop_func,
         pipeline->graphics.color_attachment_count,
      };
      _mesa_blake3_update(&ctx, fs_meta, sizeof(fs_meta));
      const uint32_t rt_count = MIN2(pipeline->graphics.color_attachment_count,
                                     PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
      for (uint32_t a = 0U; a < rt_count; a++) {
         const uint8_t loc_idx = pipeline->graphics.color_attachment_locations[a];
         if (loc_idx >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
            continue;
         const nir_lower_blend_rt *rt = &fs_data->fs.blend_opts.rt[loc_idx];
         uint32_t rt_words[9] = {
            (uint32_t)fs_data->fs.output_formats[FRAG_RESULT_DATA0 + loc_idx],
            (uint32_t)rt->format,
            (uint32_t)rt->rgb.func,
            (uint32_t)rt->rgb.src_factor,
            (uint32_t)rt->rgb.dst_factor,
            (uint32_t)rt->alpha.func,
            (uint32_t)rt->alpha.src_factor,
            (uint32_t)rt->alpha.dst_factor,
            (uint32_t)rt->colormask,
         };
         _mesa_blake3_update(&ctx, rt_words, sizeof(rt_words));
      }
      if (pipeline->graphics.has_onchip_ia) {
         const uint32_t ia_tag[2] = {
            1U,
            pipeline->graphics.union_color_count,
         };
         _mesa_blake3_update(&ctx, ia_tag, sizeof(ia_tag));
         _mesa_blake3_update(&ctx, pipeline->graphics.union_color_formats,
                             sizeof(pipeline->graphics.union_color_formats));
         _mesa_blake3_update(&ctx, pipeline->graphics.color_to_union_slot,
                             sizeof(pipeline->graphics.color_to_union_slot));
         _mesa_blake3_update(&ctx, pipeline->graphics.ia_formats,
                             sizeof(pipeline->graphics.ia_formats));
         _mesa_blake3_update(&ctx, pipeline->graphics.input_to_union_slot,
                             sizeof(pipeline->graphics.input_to_union_slot));
      }
   }

   _mesa_blake3_final(&ctx, key_out);
   return true;
}

static bool
pvr_volcanic_hash_compute_pipeline(struct pvr_device *device,
                                   const struct pvr_volcanic_pipeline *pipeline,
                                   const VkComputePipelineCreateInfo *info,
                                   blake3_hash key_out)
{
   if (!pvr_volcanic_stage_can_hash(&info->stage))
      return false;

   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);

   uint32_t magic = PVR_VOLCANIC_CS_CACHE_MAGIC;
   uint32_t version = PVR_VOLCANIC_CACHE_VERSION;
   uint64_t bvnc = pvr_get_packed_bvnc(&device->pdevice->dev_info);
   const bool cs_robust =
      pvr_volcanic_pipeline_robust_buffer_access(device, info->pNext, info->stage.pNext);
   uint32_t cs_flags = pvr_volcanic_compute_cache_flags(cs_robust);
   _mesa_blake3_update(&ctx, &magic, sizeof(magic));
   _mesa_blake3_update(&ctx, &version, sizeof(version));
   _mesa_blake3_update(&ctx, &bvnc, sizeof(bvnc));
   _mesa_blake3_update(&ctx, &cs_flags, sizeof(cs_flags));
   /* A diagnostic local-memory opt-in must not seed default dispatches. */
   const uint32_t shmem_budget = pco_volcanic_shmem_budget(device->pdevice->pco_ctx);
   _mesa_blake3_update(&ctx, &shmem_budget, sizeof(shmem_budget));
   _mesa_blake3_update(&ctx, &device->volcanic.min_vtxins,
                       sizeof(device->volcanic.min_vtxins));

   blake3_hash sh;
   vk_pipeline_hash_shader_stage(pipeline->pipeline_flags, &info->stage, NULL, sh);
   _mesa_blake3_update(&ctx, sh, sizeof(sh));
   pvr_volcanic_hash_pipeline_layout(&ctx, pipeline->layout);

   _mesa_blake3_final(&ctx, key_out);
   return true;
}

/* Shared registers that a descriptor takes in a draw. The upload writes the
 * heap index, then the state and metadata the compiler stages from it. A
 * sampler also keeps the gather index. Combined descriptors keep both.
 */
static unsigned
pvr_volcanic_desc_sh_dwords(const struct pvr_descriptor_set_layout_binding *lb)
{
   const unsigned sampler_dw =
      ROGUE_NUM_TEXSTATE_DWORDS + PCO_VOLCANIC_SAMPLER_SH_META_COUNT + 1U;

   if (lb->type == VK_DESCRIPTOR_TYPE_SAMPLER)
      return sampler_dw;

   if (lb->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      return sampler_dw + ROGUE_NUM_TEXSTATE_DWORDS + PCO_IMAGE_META_COUNT;

   return lb->stride / sizeof(uint32_t);
}

static unsigned
pvr_volcanic_binding_sh_dwords(const struct pvr_descriptor_set_layout_binding *lb,
                               unsigned dwords)
{
   if (lb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
      return DIV_ROUND_UP(lb->descriptor_count, sizeof(uint32_t));

   /* Buffer addresses have to be aligned. */
   return ALIGN_POT(dwords * lb->descriptor_count, 2U);
}

/* Descriptors of a draw go to shared registers, except those of the sets that
 * take the total above this. It leaves room for four sets of the size that a
 * dispatch puts there, with half of the registers for everything else.
 * Dynamic buffers and later UBO copies are outside this count.
 */
#define PVR_VOLCANIC_MAX_DESC_SHAREDS 256U
/* Same idea for dispatches: a set that is only in memory because of its size
 * is promoted only while the descriptors before it leave this much room.
 * Sets small enough to always have been in shared registers keep their old
 * behaviour either way; push constants, spill and scratch slots, the
 * constant pool and UBO preload spans are allocated around them and stay
 * inside the 512 shared-register limit.
 */
#define PVR_VOLCANIC_MAX_COMPUTE_DESC_SHAREDS 384U

/* Which bindings the shader reads. Later passes can remove uses, but not
 * add any. Sets with an indexed binding are moved to memory once the index
 * is known not to be constant.
 */
static void
pvr_volcanic_scan_desc_uses(nir_shader *nir,
                            const struct vk_pipeline_layout *layout,
                            void *mem_ctx,
                            uint8_t *uses[PVR_MAX_DESCRIPTOR_SETS])
{
   for (unsigned s = 0; s < layout->set_count; s++) {
      if (layout->set_layouts[s])
         uses[s] = rzalloc_array(
            mem_ctx, uint8_t,
            vk_to_pvr_descriptor_set_layout(layout->set_layouts[s])->binding_count);
   }

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            unsigned set, binding;
            const nir_variable *var = NULL;
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *deref = nir_instr_as_deref(instr);
               if (deref->deref_type == nir_deref_type_var &&
                   nir_deref_mode_is_one_of(deref, nir_var_uniform | nir_var_image))
                  var = deref->var;
            } else if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               nir_def *smp = nir_get_tex_src(tex, nir_tex_src_sampler_deref);
               if (smp)
                  var = nir_deref_instr_get_variable(nir_def_as_deref(smp));
            } else if (instr->type == nir_instr_type_intrinsic &&
                       nir_instr_as_intrinsic(instr)->intrinsic ==
                          nir_intrinsic_vulkan_resource_index) {
               set = nir_intrinsic_desc_set(nir_instr_as_intrinsic(instr));
               binding = nir_intrinsic_binding(nir_instr_as_intrinsic(instr));
               if (set < layout->set_count && uses[set] &&
                   binding < vk_to_pvr_descriptor_set_layout(layout->set_layouts[set])->binding_count)
                  uses[set][binding] = 1;
               continue;
            }

            if (!var)
               continue;
            set = var->data.descriptor_set;
            binding = var->data.binding;
            if (set < layout->set_count && uses[set] &&
                binding < vk_to_pvr_descriptor_set_layout(layout->set_layouts[set])->binding_count)
               uses[set][binding] = 1;
         }
      }
   }
}

struct pvr_volcanic_storage_image_usage {
   uint64_t used[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t writable[PVR_MAX_DESCRIPTOR_SETS];
   bool unknown;
};

static bool
pvr_volcanic_storage_deref_dynamic(nir_deref_instr *deref)
{
   for (nir_deref_instr *d = deref; d; d = nir_deref_instr_parent(d)) {
      if (d->deref_type == nir_deref_type_array &&
          !nir_src_is_const(d->arr.index))
         return true;
      if (d->deref_type == nir_deref_type_var)
         break;
   }
   return false;
}

static void
pvr_volcanic_mark_storage_binding(struct pvr_volcanic_storage_image_usage *usage,
                                  const struct vk_pipeline_layout *layout,
                                  unsigned set,
                                  unsigned binding,
                                  bool writable)
{
   if (!layout || set >= PVR_MAX_DESCRIPTOR_SETS ||
       set >= layout->set_count || !layout->set_layouts[set]) {
      usage->unknown = true;
      return;
   }

   const struct pvr_descriptor_set_layout *set_layout =
      vk_to_pvr_descriptor_set_layout(layout->set_layouts[set]);
   if (binding >= set_layout->binding_count ||
       binding >= PVR_VOLCANIC_STORAGE_BINDING_BITS) {
      usage->unknown = true;
      return;
   }

   const VkDescriptorType type = set_layout->bindings[binding].type;
   if (type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
      usage->unknown = true;
      return;
   }
   if (type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
      return;

   usage->used[set] |= BITFIELD64_BIT(binding);
   if (writable)
      usage->writable[set] |= BITFIELD64_BIT(binding);
}

static bool
pvr_volcanic_storage_intrinsic_write(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_texel_address:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
      return true;
   default:
      return false;
   }
}

static bool
pvr_volcanic_storage_intrinsic_access(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_levels:
   case nir_intrinsic_image_deref_format:
   case nir_intrinsic_image_deref_order:
   case nir_intrinsic_image_deref_texel_address:
   case nir_intrinsic_image_deref_samples_identical:
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_sparse_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_samples:
   case nir_intrinsic_image_levels:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_samples:
      return true;
   default:
      return false;
   }
}

static bool
pvr_volcanic_trace_res_index(nir_src src,
                             unsigned depth,
                             unsigned *set_out,
                             unsigned *binding_out)
{
   if (depth > 8U || !src.ssa)
      return false;

   nir_instr *instr = nir_def_instr(src.ssa);
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_vulkan_descriptor:
      return pvr_volcanic_trace_res_index(intrin->src[0], depth + 1U,
                                          set_out, binding_out);
   case nir_intrinsic_vulkan_resource_reindex:
      if (!nir_src_is_const(intrin->src[1]))
         return false;
      return pvr_volcanic_trace_res_index(intrin->src[0], depth + 1U,
                                          set_out, binding_out);
   case nir_intrinsic_vulkan_resource_index:
      if (!nir_src_is_const(intrin->src[0]))
         return false;
      *set_out = nir_intrinsic_desc_set(intrin);
      *binding_out = nir_intrinsic_binding(intrin);
      return true;
   default:
      return false;
   }
}

/* Conservatively determine whether a constant-index STORAGE_IMAGE
 * vulkan_resource_index can be written through any use chain. Any dynamic,
 * aliased, or unrecognized use fails closed (returns true).
 */
static bool
pvr_volcanic_res_index_may_write(nir_def *def, unsigned depth)
{
   if (depth > 8U)
      return true;

   nir_foreach_use_including_if (use, def) {
      if (nir_src_is_if(use))
         return true;

      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type == nir_instr_type_deref) {
         nir_deref_instr *d = nir_instr_as_deref(parent);
         if (d->deref_type == nir_deref_type_array &&
             !nir_src_is_const(d->arr.index))
            return true;
         if (pvr_volcanic_res_index_may_write(&d->def, depth + 1U))
            return true;
         continue;
      }
      if (parent->type != nir_instr_type_intrinsic)
         return true;

      nir_intrinsic_instr *u = nir_instr_as_intrinsic(parent);
      switch (u->intrinsic) {
      case nir_intrinsic_load_vulkan_descriptor:
         if (pvr_volcanic_res_index_may_write(&u->def, depth + 1U))
            return true;
         break;
      case nir_intrinsic_vulkan_resource_reindex:
         if (!nir_src_is_const(u->src[1]) ||
             pvr_volcanic_res_index_may_write(&u->def, depth + 1U))
            return true;
         break;
      case nir_intrinsic_bindless_image_load:
      case nir_intrinsic_bindless_image_sparse_load:
      case nir_intrinsic_bindless_image_size:
      case nir_intrinsic_bindless_image_samples:
      case nir_intrinsic_image_load:
      case nir_intrinsic_image_sparse_load:
      case nir_intrinsic_image_size:
      case nir_intrinsic_image_samples:
      case nir_intrinsic_image_levels:
      case nir_intrinsic_image_deref_load:
      case nir_intrinsic_image_deref_sparse_load:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_image_deref_samples:
      case nir_intrinsic_image_deref_levels:
      case nir_intrinsic_image_deref_format:
      case nir_intrinsic_image_deref_order:
      case nir_intrinsic_image_deref_samples_identical:
         if (use != &u->src[0])
            return true;
         break;
      default:
         return true;
      }
   }
   return false;
}

/* Record which STORAGE_IMAGE bindings a shader uses, and which of those it
 * may write. Dynamic indices, bindless handles, mutable types, and bindings
 * at or above 64 fail closed.
 */
static void
pvr_volcanic_scan_storage_images(nir_shader *nir,
                                 const struct vk_pipeline_layout *layout,
                                 struct pvr_volcanic_storage_image_usage *usage)
{
   memset(usage, 0, sizeof(*usage));
   if (!nir || !layout) {
      usage->unknown = true;
      return;
   }

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic == nir_intrinsic_vulkan_resource_index) {
               const unsigned set = nir_intrinsic_desc_set(intrin);
               const unsigned binding = nir_intrinsic_binding(intrin);
               if (set >= layout->set_count || !layout->set_layouts[set]) {
                  usage->unknown = true;
                  continue;
               }
               const struct pvr_descriptor_set_layout *set_layout =
                  vk_to_pvr_descriptor_set_layout(layout->set_layouts[set]);
               if (binding >= set_layout->binding_count) {
                  usage->unknown = true;
                  continue;
               }
               const VkDescriptorType type =
                  set_layout->bindings[binding].type;
               if (type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                   type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
                  continue;
               if (!nir_src_is_const(intrin->src[0])) {
                  usage->unknown = true;
                  continue;
               }
               const bool writable =
                  type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT ||
                  pvr_volcanic_res_index_may_write(&intrin->def, 0U);
               pvr_volcanic_mark_storage_binding(usage, layout, set, binding,
                                                 writable);
               continue;
            }

            if (!pvr_volcanic_storage_intrinsic_access(intrin->intrinsic))
               continue;

            if (intrin->intrinsic == nir_intrinsic_bindless_image_load ||
                intrin->intrinsic == nir_intrinsic_bindless_image_sparse_load ||
                intrin->intrinsic == nir_intrinsic_bindless_image_store ||
                intrin->intrinsic == nir_intrinsic_bindless_image_atomic ||
                intrin->intrinsic == nir_intrinsic_bindless_image_atomic_swap ||
                intrin->intrinsic == nir_intrinsic_bindless_image_size ||
                intrin->intrinsic == nir_intrinsic_bindless_image_samples ||
                intrin->intrinsic == nir_intrinsic_image_load ||
                intrin->intrinsic == nir_intrinsic_image_sparse_load ||
                intrin->intrinsic == nir_intrinsic_image_store ||
                intrin->intrinsic == nir_intrinsic_image_atomic ||
                intrin->intrinsic == nir_intrinsic_image_atomic_swap ||
                intrin->intrinsic == nir_intrinsic_image_size ||
                intrin->intrinsic == nir_intrinsic_image_samples ||
                intrin->intrinsic == nir_intrinsic_image_levels) {
               unsigned set = 0U;
               unsigned binding = 0U;
               if (pvr_volcanic_trace_res_index(intrin->src[0], 0U,
                                                &set, &binding)) {
                  const bool writable =
                     pvr_volcanic_storage_intrinsic_write(intrin->intrinsic);
                  pvr_volcanic_mark_storage_binding(usage, layout, set, binding,
                                                    writable);
               } else {
                  usage->unknown = true;
               }
               continue;
            }

            nir_deref_instr *deref = nir_src_as_deref(intrin->src[0]);
            nir_variable *var =
               deref ? nir_deref_instr_get_variable(deref) : NULL;
            if (!var ||
                !glsl_type_is_image(glsl_without_array(var->type))) {
               usage->unknown = true;
               continue;
            }
            if (pvr_volcanic_storage_deref_dynamic(deref)) {
               usage->unknown = true;
               continue;
            }

            bool writable =
               pvr_volcanic_storage_intrinsic_write(intrin->intrinsic);
            pvr_volcanic_mark_storage_binding(usage, layout,
                                              var->data.descriptor_set,
                                              var->data.binding, writable);
         }
      }
   }
}

static void
pvr_volcanic_merge_storage_usage(uint64_t *used,
                                 uint64_t *writable,
                                 bool *unknown,
                                 const struct pvr_volcanic_storage_image_usage *usage)
{
   *unknown |= usage->unknown;
   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      used[s] |= usage->used[s];
      writable[s] |= usage->writable[s];
   }
}

static void
pvr_volcanic_scan_compute_storage(struct pvr_volcanic_pipeline *pipeline,
                                  nir_shader *nir,
                                  const struct vk_pipeline_layout *layout)
{
   struct pvr_volcanic_storage_image_usage usage;
   pvr_volcanic_scan_storage_images(nir, layout, &usage);
   memcpy(pipeline->compute.storage_image_used, usage.used,
          sizeof(usage.used));
   memcpy(pipeline->compute.storage_image_writable, usage.writable,
          sizeof(usage.writable));
   pipeline->compute.storage_image_unknown = usage.unknown;
}

static void
pvr_volcanic_apply_storage_usage(struct pvr_volcanic_pipeline *pipeline,
                                 const uint64_t *used,
                                 const uint64_t *writable,
                                 bool unknown)
{
   if (!pipeline->graphics.storage_image_scanned) {
      memcpy(pipeline->graphics.storage_image_used, used,
             sizeof(pipeline->graphics.storage_image_used));
      memcpy(pipeline->graphics.storage_image_writable, writable,
             sizeof(pipeline->graphics.storage_image_writable));
      pipeline->graphics.storage_image_unknown = unknown;
      pipeline->graphics.storage_image_scanned = true;
      return;
   }
   struct pvr_volcanic_storage_image_usage usage = { .unknown = unknown };
   memcpy(usage.used, used, sizeof(usage.used));
   memcpy(usage.writable, writable, sizeof(usage.writable));
   pvr_volcanic_merge_storage_usage(pipeline->graphics.storage_image_used,
                                    pipeline->graphics.storage_image_writable,
                                    &pipeline->graphics.storage_image_unknown,
                                    &usage);
}

static void
pvr_volcanic_scan_graphics_storage(struct pvr_volcanic_pipeline *pipeline,
                                   nir_shader *nir,
                                   const struct vk_pipeline_layout *layout)
{
   struct pvr_volcanic_storage_image_usage usage;
   pvr_volcanic_scan_storage_images(nir, layout, &usage);
   pvr_volcanic_apply_storage_usage(pipeline, usage.used, usage.writable,
                                    usage.unknown);
}

/* Decide which sets a vertex or fragment shader reads from memory. */
static void pvr_volcanic_place_descriptor_sets(pco_data *data,
                                               nir_shader *nir,
                                               const struct vk_pipeline_layout *layout)
{
   void *mem_ctx = ralloc_context(NULL);
   uint8_t *uses[PVR_MAX_DESCRIPTOR_SETS] = { NULL };
   pvr_volcanic_scan_desc_uses(nir, layout, mem_ctx, uses);

   unsigned total = 0U, total_bindings = 0U;
   for (unsigned s = 0; s < layout->set_count; s++) {
      if (!layout->set_layouts[s])
         continue;

      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
      if (set_layout->in_memory && !set_layout->in_memory_for_size) {
         data->common.desc_sets[s].in_memory = true;
         continue;
      }

      unsigned dwords = 0U, bindings = 0U;
      for (unsigned b = 0; b < set_layout->binding_count; b++) {
         const struct pvr_descriptor_set_layout_binding *lb = &set_layout->bindings[b];
         if (!uses[s][b] || lb->offset == ~0U)
            continue;
         dwords += pvr_volcanic_binding_sh_dwords(
            lb, pvr_volcanic_desc_sh_dwords(lb));
         bindings++;
      }

      if (total + dwords > PVR_VOLCANIC_MAX_DESC_SHAREDS ||
          total_bindings + bindings > PCO_VOLCANIC_MAX_DESC_SH) {
         data->common.desc_sets[s].in_memory = true;
      } else {
         total += dwords;
         total_bindings += bindings;
      }
   }

   ralloc_free(mem_ctx);
}

/* Decide which sets a compute shader (including the tessellation and
 * geometry pre-passes, which compile as compute) reads from memory.
 * Dispatches keep the set's own offsets and full array extents in shared
 * registers, through the last binding the shader reads, so the upload in
 * pvr_volcanic_emit_compute_shared_load() copies one prefix and dynamic
 * indexing keeps working. Sets that can change after recording stay in
 * memory, and a set that is only in memory because of its size is promoted
 * only while its prefix (plus its dynamic buffers) fits the cap above.
 * Sets that were always in shared registers are never demoted.
 */
static void
pvr_volcanic_place_compute_descriptor_sets(pco_data *data,
                                           nir_shader *nir,
                                           const struct vk_pipeline_layout *layout)
{
   void *mem_ctx = ralloc_context(NULL);
   uint8_t *uses[PVR_MAX_DESCRIPTOR_SETS] = { NULL };
   pvr_volcanic_scan_desc_uses(nir, layout, mem_ctx, uses);

   unsigned total = 0U;
   for (unsigned s = 0; s < layout->set_count; s++) {
      if (!layout->set_layouts[s])
         continue;

      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
      if (set_layout->in_memory && !set_layout->in_memory_for_size) {
         data->common.desc_sets[s].in_memory = true;
         continue;
      }

      unsigned prefix_dw = 0U;
      for (unsigned b = 0; b < set_layout->binding_count; b++) {
         const struct pvr_descriptor_set_layout_binding *lb = &set_layout->bindings[b];
         if (!uses[s][b] || lb->offset == ~0U)
            continue;
         prefix_dw = MAX2(prefix_dw,
                          (lb->offset + lb->stride * lb->descriptor_count) /
                             sizeof(uint32_t));
      }
      const unsigned dyn_dw =
         (set_layout->dynamic_buffer_count *
          sizeof(struct pvr_buffer_descriptor)) /
         sizeof(uint32_t);
      const unsigned cost = ALIGN_POT(prefix_dw, 2U) + dyn_dw;

      if (set_layout->in_memory &&
          total + cost > PVR_VOLCANIC_MAX_COMPUTE_DESC_SHAREDS) {
         data->common.desc_sets[s].in_memory = true;
      } else {
         total += cost;
      }
   }

   ralloc_free(mem_ctx);
}

static bool
pvr_volcanic_draw_desc_promoted(const pco_data *data)
{
   for (unsigned s = 0; s < ARRAY_SIZE(data->common.desc_sets); s++) {
      if (data->common.desc_sets[s].bindings &&
          !data->common.desc_sets[s].in_memory)
         return true;
   }
   return false;
}

static void
pvr_volcanic_save_draw_desc_data(pco_data *dst, const pco_data *src, void *mem_ctx)
{
   *dst = *src;
   for (unsigned s = 0; s < ARRAY_SIZE(src->common.desc_sets); s++) {
      const pco_binding_data *bindings = src->common.desc_sets[s].bindings;
      if (!bindings)
         continue;
      dst->common.desc_sets[s].bindings =
         ralloc_memdup(mem_ctx, bindings,
                       src->common.desc_sets[s].binding_count * sizeof(*bindings));
   }
}

static void
pvr_volcanic_keep_draw_desc_in_memory(pco_data *data)
{
   for (unsigned s = 0; s < ARRAY_SIZE(data->common.desc_sets); s++) {
      pco_descriptor_set_data *ds = &data->common.desc_sets[s];
      if (!ds->bindings)
         continue;
      ds->in_memory = true;
      for (unsigned b = 0; b < ds->binding_count; b++) {
         pco_binding_data *binding = &ds->bindings[b];
         const bool is_dynamic = binding->offset == ~0U;
         binding->ubo_sh_eligible =
            is_dynamic && binding->is_ubo && !binding->is_inline_ubo;
      }
   }
}

static void pvr_volcanic_init_descriptors_for_stages(
   pco_data *data,
   nir_shader *nir,
   VkShaderStageFlags desc_stage_mask,
   struct vk_pipeline_layout *layout,
   void *mem_ctx)
{
   if (!layout)
      return;

   data->common.null_descriptor = layout->base.device->enabled_features.nullDescriptor;
   data->common.robust_image_access2 =
      layout->base.device->enabled_features.robustImageAccess2;
   /* Pre-passes for tessellation and geometry shaders are compute shaders, but
    * use the descriptors of graphics stages.
    */
   data->common.robust_ssbo_access =
      !(desc_stage_mask & VK_SHADER_STAGE_COMPUTE_BIT) &&
      container_of(layout->base.device, struct pvr_device, vk)->volcanic.robust_gfx_ssbos;
   const bool draw = nir->info.stage == MESA_SHADER_VERTEX ||
                     nir->info.stage == MESA_SHADER_FRAGMENT;
   const bool compute = nir->info.stage == MESA_SHADER_COMPUTE;
   if (draw)
      pvr_volcanic_place_descriptor_sets(data, nir, layout);
   else if (compute)
      pvr_volcanic_place_compute_descriptor_sets(data, nir, layout);

   for (unsigned s = 0; s < layout->set_count; ++s) {
      if (!layout->set_layouts[s])
         continue;
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
      pco_descriptor_set_data *desc_set_data = &data->common.desc_sets[s];

      if (!(desc_stage_mask & set_layout->stage_flags))
         continue;

      if (!draw && !compute)
         desc_set_data->in_memory = set_layout->in_memory;
      desc_set_data->binding_count = set_layout->binding_count;
      desc_set_data->bindings =
         rzalloc_array_size(mem_ctx,
                            sizeof(*desc_set_data->bindings),
                            set_layout->binding_count);

      for (unsigned b = 0; b < set_layout->binding_count; ++b) {
         const struct pvr_descriptor_set_layout_binding *lb =
            &set_layout->bindings[b];
         const bool is_mutable = lb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
         const bool is_dynamic = lb->dynamic_buffer_idx != ~0U;
         desc_set_data->bindings[b].is_mutable = is_mutable;
         desc_set_data->bindings[b].is_img_smp =
            lb->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
            (is_mutable &&
             (lb->mutable_types_mask &
              BITFIELD_BIT((uint32_t)VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)));
         desc_set_data->bindings[b].is_separate_sampler =
            lb->type == VK_DESCRIPTOR_TYPE_SAMPLER ||
            (is_mutable &&
             (lb->mutable_types_mask &
              BITFIELD_BIT((uint32_t)VK_DESCRIPTOR_TYPE_SAMPLER)));
         /* Dispatches add the dynamic offset to the address, see
          * pvr_volcanic_dynamic_buffer(). Draws leave it to the shader.
          */
         desc_set_data->bindings[b].buffer_offset_is_zero =
            lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
            lb->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
            (is_dynamic && nir->info.stage == MESA_SHADER_COMPUTE) ||
            is_mutable;
         /* Dynamic buffers are in shared registers even if the rest of the
          * set is in memory, and can't change once they are bound. Compute,
          * which includes tessellation and geometry pre-passes, preloads from
          * them. Vertex and fragment shaders only get loads which are bounds
          * checked without branches, see pvr_volcanic_setup_ubo_sh_spans():
          * more shared registers per draw make draws with new offsets slower.
          */
         desc_set_data->bindings[b].ubo_sh_eligible =
            (!desc_set_data->in_memory || is_dynamic) &&
            (lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
             lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) &&
            lb->descriptor_count == 1 &&
            !(lb->flags & (VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                           VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT));
         desc_set_data->bindings[b].is_inline_ubo =
            lb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
         desc_set_data->bindings[b].is_ubo =
            lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
            lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
            lb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
         if (lb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
            desc_set_data->bindings[b].inline_ubo_size = lb->descriptor_count;
         desc_set_data->bindings[b].offset = lb->offset;
         desc_set_data->bindings[b].stride = lb->stride;
         desc_set_data->bindings[b].tex_slot_offset =
            (lb->tex_state_offset != ~0U) ? (lb->tex_state_offset >> 4) : ~0U;
         desc_set_data->bindings[b].tex_slot_stride = lb->tex_state_stride >> 4;
         /* Draws add the dynamic offset to the address, see
          * pvr_volcanic_write_dynamic_desc().
          */
         if (is_dynamic && nir->info.stage != MESA_SHADER_COMPUTE)
            desc_set_data->bindings[b].buffer_offset_is_zero = true;
      }
   }
}

/* The compiler indexes the bindings of the layout without a bounds check. A
 * shader that uses a binding which the layout doesn't have is invalid, but must
 * not corrupt the heap.
 */
static VkResult pvr_volcanic_check_descriptors(struct pvr_device *device,
                                               const pco_data *data,
                                               nir_shader *nir)
{
   unsigned desc_set, binding;
   if (!pco_nir_find_missing_binding(nir, data, &desc_set, &binding))
      return VK_SUCCESS;

   return vk_errorf(device,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "%s shader uses set %u binding %u, which the pipeline "
                    "layout does not have for this stage",
                    _mesa_shader_stage_to_string(nir->info.stage),
                    desc_set, binding);
}

static VkResult pvr_volcanic_init_descriptors(struct pvr_device *device,
                                              pco_data *data,
                                              nir_shader *nir,
                                              struct vk_pipeline_layout *layout,
                                              void *mem_ctx)
{
   pvr_volcanic_init_descriptors_for_stages(
      data, nir, mesa_to_vk_shader_stage(nir->info.stage), layout, mem_ctx);
   return pvr_volcanic_check_descriptors(device, data, nir);
}

static void
pvr_volcanic_setup_dynamic_descriptors(pco_data *data,
                                       struct vk_pipeline_layout *layout)
{
   /* Allocate shared registers for dynamic UBO/SSBO descriptors (which have
    * lb->offset == ~0U and live in set->dynamic_buffers[]). */
   for (unsigned s = 0; s < layout->set_count; ++s) {
      if (!layout->set_layouts[s])
         continue;
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
      const unsigned dyn_size_dw =
         (set_layout->dynamic_buffer_count *
          sizeof(struct pvr_buffer_descriptor)) /
         sizeof(uint32_t);
      pco_descriptor_set_data *desc_set_data = &data->common.desc_sets[s];

      if (!dyn_size_dw || !desc_set_data->used)
         continue;

      data->common.shareds = ALIGN_POT(data->common.shareds, 2U);
      desc_set_data->dynamic_range.start = data->common.shareds;
      desc_set_data->dynamic_range.count = dyn_size_dw;
      data->common.shareds += dyn_size_dw;

      for (unsigned b = 0; b < set_layout->binding_count; ++b) {
         const struct pvr_descriptor_set_layout_binding *lb =
            &set_layout->bindings[b];
         if (lb->dynamic_buffer_idx == ~0U)
            continue;
         desc_set_data->bindings[b].range = (pco_range){
            .start = desc_set_data->dynamic_range.start +
                     ((lb->dynamic_buffer_idx *
                       sizeof(struct pvr_buffer_descriptor)) /
                      sizeof(uint32_t)),
            .count = (lb->stride * lb->descriptor_count) / sizeof(uint32_t),
            .stride = lb->stride / sizeof(uint32_t),
         };
      }
   }
}

static bool
pvr_volcanic_stage_has_custom_sg(const VkPipelineShaderStageCreateInfo *stage)
{
   if (!stage)
      return false;
   const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *rss =
      vk_find_struct_const(stage->pNext,
                           PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
   return (rss && rss->requiredSubgroupSize != 0U) ||
          (stage->flags &
           (VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT |
            VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT));
}

static void pvr_volcanic_setup_vs_sg_shmem(pco_data *data)
{
   if (data->vs.global_shmem && data->vs.global_shmem_size > 0U) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 2U);
      data->vs.shmem = (pco_range){
         .start = data->common.shareds,
         .count = 2U,
      };
      data->common.shareds += 2U;
   }
}

static void pvr_volcanic_setup_fs_sg_shmem(pco_data *data)
{
   if (data->fs.global_shmem && data->fs.global_shmem_size > 0U) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 2U);
      data->fs.shmem = (pco_range){
         .start = data->common.shareds,
         .count = 2U,
      };
      data->common.shareds += 2U;
   }
}

static void pvr_volcanic_setup_scratch(pco_data *data)
{
   if (data->common.scratch) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 2U);
      data->common.scratch_info = (pco_range){
         .start = data->common.shareds,
         .count = 3U,
      };
      data->common.shareds += 3U;
   }
}

static void pvr_volcanic_setup_descriptors(pco_data *data,
                                           mesa_shader_stage stage,
                                           struct vk_pipeline_layout *layout)
{
   if (layout) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 4);
      for (unsigned s = 0; s < layout->set_count; ++s) {
         if (!layout->set_layouts[s])
            continue;
         const struct pvr_descriptor_set_layout *set_layout =
            vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
         pco_descriptor_set_data *desc_set_data = &data->common.desc_sets[s];

         if (!desc_set_data->used)
            continue;

         if (desc_set_data->in_memory) {
            desc_set_data->range = (pco_range){
               .start = data->common.shareds,
               .count = 4U,
            };
            data->common.shareds += 4U;
            continue;
         }

         /* Only the bindings that the shader uses, one after the other. */
         desc_set_data->range.start = data->common.shareds;
         for (unsigned b = 0; b < set_layout->binding_count; ++b) {
            const struct pvr_descriptor_set_layout_binding *lb =
               &set_layout->bindings[b];
            pco_binding_data *binding = &desc_set_data->bindings[b];
            if (lb->offset == ~0U || !binding->used)
               continue;
            const unsigned dwords = pvr_volcanic_desc_sh_dwords(lb);
            binding->range = (pco_range){
               .start = data->common.shareds,
               .count = pvr_volcanic_binding_sh_dwords(lb, dwords),
               .stride = dwords,
            };
            data->common.shareds += binding->range.count;
         }
         desc_set_data->range.count = data->common.shareds - desc_set_data->range.start;
      }

      pvr_volcanic_setup_dynamic_descriptors(data, layout);
   }

   if (data->common.push_consts.used > 0U) {
      unsigned count = data->common.push_consts.used;
      if (count == ~0U) {
         count = 0U;
         if (layout) {
            for (unsigned u = 0; u < layout->push_range_count; ++u) {
               const VkPushConstantRange *range = &layout->push_ranges[u];
               if (!(mesa_to_vk_shader_stage(stage) & range->stageFlags))
                  continue;
               count = MAX2(count, range->offset + range->size);
            }
         }
         count = DIV_ROUND_UP(count, 4U);
      }
      data->common.push_consts.range = (pco_range){
         .start = data->common.shareds,
         .count = count,
      };
      data->common.shareds += count;
   }

   /* Reserve spill_info (addr_lo, addr_hi, block_size) only when RA requires
    * spilling (via retry with spill_info.count preset), matching compute's
    * lazy reservation.
    */
   if (data->common.spill_info.count > 0U || data->common.spilled_temps) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 2U);
      data->common.spill_info = (pco_range){
         .start = data->common.shareds,
         .count = 3U,
      };
      data->common.shareds += 3U;
   }

   pvr_volcanic_setup_scratch(data);
}

static void pvr_volcanic_setup_compute_data(const struct pvr_device_info *dev_info,
                                            pco_data *data,
                                            nir_shader *nir,
                                            struct vk_pipeline_layout *layout)
{
   static const gl_system_value vtxin_sys_vals[] = {
      SYSTEM_VALUE_LOCAL_INVOCATION_INDEX,
   };
   static const gl_system_value coeff_sys_vals[] = {
      SYSTEM_VALUE_WORKGROUP_ID,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(vtxin_sys_vals); i++) {
      gl_system_value sv = vtxin_sys_vals[i];
      if (BITSET_TEST(nir->info.system_values_read, sv)) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sv);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         data->common.sys_vals[sv].start = data->common.vtxins;
         data->common.sys_vals[sv].count = dwords;
         data->common.vtxins += dwords;
      }
   }

   /* The local-ID-only primary PDS path stalls the CSF4 CDM before launching
    * USC work (no IF1/coeff-update task and usc_common_size == 0). Keep the
    * WorkGroupID task and its Common Store allocation for CSF4 dispatches that
    * read the local index.
    */
   const uint32_t cdm_csf =
      dev_info ? PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U)
               : 5U;
   const bool keep_wgid =
      cdm_csf == 4U &&
      data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count > 0U;
   for (unsigned i = 0; i < ARRAY_SIZE(coeff_sys_vals); i++) {
      gl_system_value sv = coeff_sys_vals[i];
      if (BITSET_TEST(nir->info.system_values_read, sv) ||
          (sv == SYSTEM_VALUE_WORKGROUP_ID && keep_wgid)) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sv);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         if (dwords > 1U && (data->common.coeffs & 1U))
            data->common.coeffs++;
         data->common.sys_vals[sv].start = data->common.coeffs;
         data->common.sys_vals[sv].count = dwords;
         data->common.coeffs += dwords;
      }
   }

   const bool has_wgid =
      data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count > 0U;
   const bool uses_num_wgs =
      BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_NUM_WORKGROUPS);
   const bool uses_push_consts = data->common.push_consts.used > 0U;

   /* Calculate total descriptor dwords to decide whether the compact Commit #70
    * 8-SH layout (sh0..sh3 = desc set 0, sh4..sh7 = spill BO) applies, or
    * whether sh4..sh7 must be reserved before placing larger descriptors /
    * push constants / global shmem base pointers starting at sh8.
    */
   unsigned total_desc_dw = 0U;
   if (layout) {
      for (unsigned s = 0; s < layout->set_count; ++s) {
         if (!layout->set_layouts[s])
            continue;
         const struct pvr_descriptor_set_layout *set_layout =
            vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
         if (data->common.desc_sets[s].used) {
            total_desc_dw += (data->common.desc_sets[s].in_memory
                                 ? 4U
                                 : (set_layout->size / sizeof(uint32_t))) +
                             (set_layout->dynamic_buffer_count *
                              sizeof(struct pvr_buffer_descriptor)) /
                                sizeof(uint32_t);
         }
      }
   }

   const bool compact_8sh =
      !data->common.spill_info.count &&
      has_wgid && total_desc_dw <= 4U && !uses_push_consts &&
      !uses_num_wgs && !data->cs.global_shmem && !data->common.uses.point_sampler &&
      !data->common.scratch && !data->common.preamble.count;

   if (data->common.preamble.count > 0U)
      data->common.shareds = MAX2(data->common.shareds, data->common.preamble.count);

   if (has_wgid && !compact_8sh) {
      /* Reserve sh0..sh7 (sh4:sh5 = spill BO VA, sh6 = spill stride)
       * so multi-SSBO descriptors and push constants never collide with
       * coeff_usc's fixed sh4..sh7 spill layout.
       */
      data->common.shareds = MAX2(data->common.shareds, 8U);
   }

   if (cdm_csf < 5U && data->common.uses.barriers)
      data->common.coeffs = MAX2(data->common.coeffs,
                                 PCO_VOLCANIC_CSF4_BARRIER_CS_REG + 1U);

   if (nir->info.shared_size > 0U) {
      data->cs.zero_shmem = nir->info.zero_initialize_shared_memory;
      if (data->cs.global_shmem) {
         if (data->cs.multislot_slot_cs)
            data->common.coeffs = MAX2(data->common.coeffs,
                                       PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG + 1U);
         /* Even-aligned 64-bit base VA pair in SHARED registers for DMA. */
         data->common.shareds = ALIGN_POT(data->common.shareds, 2U);
         data->cs.shmem.start = data->common.shareds;
         data->cs.shmem.count = 2U;
         data->common.shareds += 2U;
      }
   }

   if (uses_num_wgs) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 4U);
      data->common.sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].start =
         data->common.shareds;
      data->common.sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].count = 3U;
      data->common.shareds += 4U;
   }

   if (uses_push_consts) {
      unsigned max_pc_dw = PVR_MAX_PUSH_CONSTANTS_SIZE / sizeof(uint32_t);
      unsigned pc_dw = (data->common.push_consts.used == ~0U)
                          ? max_pc_dw
                          : MIN2(data->common.push_consts.used, max_pc_dw);
      data->common.shareds = ALIGN_POT(data->common.shareds, 4U);
      data->common.push_consts.range = (pco_range){
         .start = data->common.shareds,
         .count = pc_dw,
      };
      data->common.shareds += ALIGN_POT(pc_dw, 4U);
   }

   if (!layout)
      return;

   data->common.shareds = ALIGN_POT(data->common.shareds, 4);
   for (unsigned s = 0; s < layout->set_count; ++s) {
      if (!layout->set_layouts[s])
         continue;
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
      pco_descriptor_set_data *desc_set_data = &data->common.desc_sets[s];

      if (!desc_set_data->used)
         continue;

      if (desc_set_data->in_memory) {
         desc_set_data->range = (pco_range){
            .start = data->common.shareds,
            .count = 4U,
         };
         data->common.shareds += 4U;
         continue;
      }

      /* Upload the prefix through the last live binding. Keeping the
       * original offsets and full array extents preserves dynamic indexing.
       */
      desc_set_data->range.start = data->common.shareds;
      unsigned prefix_dw = 0;

      for (unsigned b = 0; b < set_layout->binding_count; ++b) {
         const struct pvr_descriptor_set_layout_binding *lb =
            &set_layout->bindings[b];
         if (lb->offset == ~0U || !desc_set_data->bindings[b].used)
            continue;
         desc_set_data->bindings[b].range = (pco_range){
            .start = desc_set_data->range.start + (lb->offset / sizeof(uint32_t)),
            .count = (lb->stride * lb->descriptor_count) / sizeof(uint32_t),
            .stride = lb->stride / sizeof(uint32_t),
         };
         prefix_dw = MAX2(prefix_dw, (lb->offset + lb->stride * lb->descriptor_count) /
                                     sizeof(uint32_t));
      }
      desc_set_data->range.count = prefix_dw;
      data->common.shareds += ALIGN_POT(prefix_dw, 2U);
   }

   pvr_volcanic_setup_dynamic_descriptors(data, layout);

   /* Reserve spill_info (addr_lo, addr_hi, block_size) after descriptors on
    * non-compact pipelines so large register-pressure kernels can spill safely.
    */
   if (!compact_8sh) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 2U);
      data->common.spill_info = (pco_range){
         .start = data->common.shareds,
         .count = 3U,
      };
      data->common.shareds += 4U;
   }
}

static void pvr_volcanic_init_vertex_data(
   pco_data *data,
   const VkGraphicsPipelineCreateInfo *info)
{
   if (!info || !info->pVertexInputState ||
       !info->pVertexInputState->pVertexAttributeDescriptions)
      return;

   const VkPipelineVertexInputStateCreateInfo *vi = info->pVertexInputState;
   for (uint32_t i = 0; i < vi->vertexAttributeDescriptionCount; i++) {
      const VkVertexInputAttributeDescription *attr =
         &vi->pVertexAttributeDescriptions[i];
      if (attr->location < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS) {
         data->vs.attrib_formats[VERT_ATTRIB_GENERIC0 + attr->location] =
            vk_format_to_pipe_format(attr->format);
      }
   }
}

static void pvr_volcanic_strip_output(nir_shader *nir, gl_varying_slot slot)
{
   bool removed = false;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_deref) {
               nir_variable *var = nir_intrinsic_get_var(intr, 0);
               if (var && var->data.mode == nir_var_shader_out &&
                   var->data.location == slot) {
                  nir_instr_remove(instr);
                  removed = true;
               }
            } else if (intr->intrinsic == nir_intrinsic_store_output) {
               if (nir_intrinsic_io_semantics(intr).location == slot) {
                  nir_instr_remove(instr);
                  removed = true;
               }
            }
         }
      }
   }

   nir_foreach_shader_out_variable_safe (var, nir) {
      if (var->data.location == slot) {
         exec_node_remove(&var->node);
         removed = true;
      }
   }

   if (removed) {
      nir->info.outputs_written &= ~BITFIELD64_BIT(slot);
      nir_opt_dce(nir);
   }
}

static inline bool
pvr_volcanic_pipeline_allow_psiz(const struct pvr_volcanic_pipeline *pipeline)
{
   return pipeline->graphics.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST ||
          BITSET_TEST(pipeline->graphics.dynamic_states,
                      MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
}

static bool
pvr_volcanic_is_dead_depth_only_vs_output(int loc, bool allow_psiz)
{
   if (loc >= VARYING_SLOT_VAR0 ||
       loc == VARYING_SLOT_COL0 ||
       loc == VARYING_SLOT_COL1 ||
       loc == VARYING_SLOT_PRIMITIVE_ID)
      return true;
   return loc == VARYING_SLOT_PSIZ && !allow_psiz;
}

static bool
pvr_volcanic_strip_depth_only_vs_outputs(pco_ctx *ctx,
                                         nir_shader *vs_nir,
                                         pco_data *vs_data,
                                         bool allow_psiz)
{
   bool progress = false;
   nir_foreach_shader_out_variable_safe (var, vs_nir) {
      if (!pvr_volcanic_is_dead_depth_only_vs_output(var->data.location, allow_psiz))
         continue;
      var->data.mode = nir_var_shader_temp;
      progress = true;
   }

   nir_foreach_function_impl (impl, vs_nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_output) {
               const int loc = (int)nir_intrinsic_io_semantics(intr).location;
               if (pvr_volcanic_is_dead_depth_only_vs_output(loc, allow_psiz)) {
                  nir_instr_remove(instr);
                  progress = true;
               }
            }
         }
      }
   }

   if (!progress)
      return false;

   NIR_PASS(_, vs_nir, nir_fixup_deref_modes);
   NIR_PASS(_, vs_nir, nir_remove_dead_variables, nir_var_shader_temp, NULL);
   NIR_PASS(_, vs_nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, vs_nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp | nir_var_shader_temp, UINT32_MAX);
   pco_nir_opt(ctx, vs_nir, vs_data, true);
   NIR_PASS(_, vs_nir, nir_remove_dead_derefs);
   NIR_PASS(_, vs_nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out |
               nir_var_function_temp | nir_var_shader_temp,
            NULL);
   nir_shader_gather_info(vs_nir, nir_shader_get_entrypoint(vs_nir));
   return true;
}

static void xfb_slot_size(const struct glsl_type *type, unsigned *size,
                          unsigned *alignment)
{
   *size = glsl_count_attribute_slots(type, false);
   *alignment = 1;
}

static nir_def *xfb_address(nir_builder *b, nir_def *base, nir_def *bytes)
{
   return nir_build_addr_iadd(b, base, nir_address_format_2x32bit_global,
                              nir_var_mem_global, bytes);
}

static void emit_xfb_store(nir_builder *b, nir_def *desc, nir_def *index,
                           uint32_t stride, uint32_t offset, nir_def *value)
{
   nir_def *base = nir_channel(b, desc, 3);
   nir_def *limit = nir_channel(b, desc, 2);
   assert(offset + value->num_components * sizeof(uint32_t) <= stride);
   /* Test the quotient before multiplying. A large vertex ID or resume
    * offset must never wrap into an otherwise valid byte address.
    */
   nir_push_if(b, nir_ult(b, index, limit));
   nir_def *byte_offset = nir_iadd(b, base, nir_iadd_imm(b, nir_imul_imm(b, index, stride), offset));
   nir_store_global_2x32(b, value, xfb_address(b, nir_trim_vector(b, desc, 2), byte_offset),
                         .write_mask = BITFIELD_MASK(value->num_components),
                         .access = ACCESS_COHERENT, .align_mul = 4);
   nir_pop_if(b, NULL);
}

static void emit_xfb_output(nir_builder *b, unsigned slot, unsigned stride,
                            unsigned offset, nir_def *value)
{
   nir_def *desc = nir_load_preamble(b, 4, 32, .base = 4 * slot);
   nir_def *vertex = nir_isub(b, nir_load_vertex_id(b), nir_load_base_vertex(b));
   nir_def *map = nir_load_preamble(b, 2, 32, .base = PVR_VOLCANIC_XFB_MAP_SH);
   nir_def *mask = nir_load_preamble(b, 1, 32, .base = PVR_VOLCANIC_XFB_MAP_SH + 2);

   nir_push_if(b, nir_ine_imm(b, nir_channel(b, desc, 2), 0));
   nir_push_if(b, nir_ieq_imm(b, mask, 0));
   emit_xfb_store(b, desc, vertex, stride, offset, value);
   nir_push_else(b, NULL);
   /* One raw vertex may appear in several assembled primitives. Bucket
    * heads and links are one-based ordinals, with zero terminating a list.
    */
   nir_def *bucket = nir_iand(b, vertex, mask);
   nir_def *head = nir_load_global_2x32(b, 1, 32,
      xfb_address(b, map, nir_ishl_imm(b, bucket, 2)), .access = ACCESS_COHERENT, .align_mul = 4);
   nir_variable *link = nir_local_variable_create(b->impl, glsl_uint_type(), "xfb_link");
   nir_store_var(b, link, head, 1);
   nir_push_loop(b);
   nir_def *entry = nir_load_var(b, link);
   nir_break_if(b, nir_ieq_imm(b, entry, 0));
   nir_def *ordinal = nir_iadd_imm(b, entry, -1);
   nir_def *word = nir_iadd(b, nir_iadd_imm(b, mask, 1), nir_ishl_imm(b, ordinal, 1));
   nir_def *node = nir_load_global_2x32(b, 2, 32,
      xfb_address(b, map, nir_ishl_imm(b, word, 2)), .access = ACCESS_COHERENT, .align_mul = 4);
   nir_push_if(b, nir_ieq(b, vertex, nir_channel(b, node, 0)));
   emit_xfb_store(b, desc, ordinal, stride, offset, value);
   nir_pop_if(b, NULL);
   nir_store_var(b, link, nir_channel(b, node, 1), 1);
   nir_pop_loop(b, NULL);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
}

static bool lower_xfb_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const nir_xfb_info *xfb = data;
   unsigned location, component;
   nir_def *value;
   if (intr->intrinsic == nir_intrinsic_store_deref) {
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (!nir_deref_mode_is(deref, nir_var_shader_out))
         return false;
      nir_variable *var = nir_deref_instr_get_variable(deref);
      location = var->data.location;
      component = var->data.location_frac;
      unsigned slot = nir_deref_instr_get_const_offset(deref, xfb_slot_size);
      if (var->data.compact) {
         component += slot;
         location += component / 4;
         component %= 4;
      } else {
         location += slot;
      }
      value = intr->src[1].ssa;
   } else if (intr->intrinsic == nir_intrinsic_store_output) {
      location = nir_intrinsic_io_semantics(intr).location + nir_src_as_uint(intr->src[1]);
      component = nir_intrinsic_component(intr);
      value = intr->src[0].ssa;
   } else {
      return false;
   }

   bool progress = false;
   b->cursor = nir_before_instr(&intr->instr);
   for (unsigned i = 0; i < xfb->output_count; ++i) {
      const nir_xfb_output_info *out = &xfb->outputs[i];
      if (out->location != location)
         continue;
      unsigned mask = (nir_intrinsic_write_mask(intr) << component) & out->component_mask;
      while (mask) {
         int first, count;
         u_bit_scan_consecutive_range(&mask, &first, &count);
         unsigned channels = BITFIELD_RANGE(first, count);
         unsigned byte_off = out->offset + (first - out->component_offset) * 4;
         emit_xfb_output(b, out->buffer, xfb->buffers[out->buffer].stride,
                         byte_off, nir_channels(b, value, channels >> component));
         progress = true;
      }
   }
   return progress;
}

static VkResult pvr_volcanic_lower_xfb(nir_shader *nir, pco_data *data,
                                       struct pvr_volcanic_pipeline *pipeline)
{
   if (!nir->xfb_info || !nir->xfb_info->output_count)
      nir_gather_xfb_info_from_intrinsics(nir);
   nir_xfb_info *xfb = nir->xfb_info;
   if (!xfb || !xfb->output_count)
      return VK_SUCCESS;
   for (unsigned i = 0; i < xfb->output_count; ++i) {
      const nir_xfb_output_info *out = &xfb->outputs[i];
      if (!out->component_mask)
         continue;
      unsigned words = util_last_bit(out->component_mask) - out->component_offset;
      if (out->buffer >= PVR_XFB_MAX_BUFFERS ||
          (uint64_t)out->offset + words * 4 > xfb->buffers[out->buffer].stride)
         return VK_ERROR_INITIALIZATION_FAILED;
   }

   pipeline->graphics.has_xfb = true;
   pipeline->graphics.xfb_buffers_written = xfb->buffers_written;
   u_foreach_bit (i, xfb->buffers_written)
      pipeline->graphics.xfb_strides[i] = xfb->buffers[i].stride;
   pipeline->graphics.vs_xfb_range = (pco_range){ .count = PVR_VOLCANIC_XFB_MAP_SH };
   data->common.preamble.count = MAX2(data->common.preamble.count, PVR_VOLCANIC_XFB_SH_COUNT);
   data->common.shareds = MAX2(data->common.shareds, data->common.preamble.count);
   nir_shader_intrinsics_pass(nir, lower_xfb_store, nir_metadata_none, xfb);
   nir_lower_vars_to_ssa(nir);
   nir_opt_idiv_const(nir, 32);

   /* The stores now keep captured values live across VS/FS linking. */
   nir->xfb_info = NULL;
   ralloc_free(xfb);
   return VK_SUCCESS;
}

/* POS loads are scalar after pco_lower_nir, including those generated for
 * input attachments. Link the private varying here so application linkage
 * and dead-component elimination have already finished.
 */
struct fragcoord_state {
   unsigned location;
   unsigned vp_start;
   bool pixel_center;
};

static bool is_fragcoord_xy(nir_intrinsic_instr *intr)
{
   return (intr->intrinsic == nir_intrinsic_load_input ||
           intr->intrinsic == nir_intrinsic_load_interpolated_input) &&
          nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS &&
          nir_intrinsic_component(intr) < 2;
}

static bool reads_fragcoord_xy(nir_shader *fs)
{
   nir_foreach_block (block, nir_shader_get_entrypoint(fs)) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             is_fragcoord_xy(nir_instr_as_intrinsic(instr)))
            return true;
      }
   }
   return false;
}

static bool lower_fragcoord_xy(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct fragcoord_state *state = data;
   if (!is_fragcoord_xy(intr))
      return false;

   unsigned axis = nir_intrinsic_component(intr);
   assert(intr->def.num_components == 1);
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *clip = nir_load_input(b, 1, 32, zero,
      .component = axis, .dest_type = nir_type_float32,
      .io_semantics = { .location = state->location, .num_slots = 1 });
   /* FITRP returns sum(lambda * clip / w) / sum(lambda / w).
    * POS.w is sum(lambda / w), so their product is the screen-linear NDC.
    */
   nir_def *rhw = nir_load_input(b, 1, 32, zero,
      .component = 3, .dest_type = nir_type_float32,
      .io_semantics = { .location = VARYING_SLOT_POS, .num_slots = 1 });
   nir_def *center = nir_load_preamble(b, 1, 32, .base = state->vp_start + axis);
   nir_def *half = nir_load_preamble(b, 1, 32, .base = state->vp_start + 2 + axis);
   nir_def *coord = nir_ffma(b, nir_fmul(b, clip, rhw), half, center);
   /* Cancel interpolation error before e.g. converting x + y to a UBO
    * index. Single-sample fragment coordinates are exact pixel centers.
    */
   if (state->pixel_center)
      coord = nir_fadd_imm(b, nir_ffloor(b, coord), 0.5f);
   nir_def_replace(&intr->def, coord);
   return true;
}

/* Without room for the varying, take the sample position. The registers with the
 * pixel position are relative to the tile. Go back to the center of the pixel.
 */
static bool center_fragcoord_xy(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!is_fragcoord_xy(intr))
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *center = nir_fadd_imm(b, nir_ffloor(b, &intr->def), 0.5f);
   nir_def_rewrite_uses_after(&intr->def, center);
   return true;
}

static bool export_clip_xy(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct fragcoord_state *state = data;
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
      return false;

   unsigned component = nir_intrinsic_component(intr);
   unsigned mask = nir_intrinsic_write_mask(intr) & (3u >> component);
   if (!mask)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   u_foreach_bit (i, mask) {
      nir_store_output(b, nir_channel(b, intr->src[0].ssa, i), intr->src[1].ssa,
         .write_mask = 1, .component = component + i, .src_type = nir_type_float32,
         .io_semantics = { .location = state->location, .num_slots = 1 });
   }
   return true;
}

static uint32_t generic_varying_slots(const nir_variable *var)
{
   const unsigned slot = var->data.location - VARYING_SLOT_VAR0;
   if (slot >= MAX_VARYING)
      return 0;

   const unsigned count = glsl_count_attribute_slots(var->type, false);
   return BITFIELD_RANGE(slot, MIN2(count, MAX_VARYING - slot));
}

static uint32_t generic_varying_mask(nir_shader *nir, nir_variable_mode mode)
{
   uint32_t mask = 0;
   nir_foreach_variable_with_modes (var, nir, mode)
      mask |= generic_varying_slots(var);
   return mask;
}

static void lower_fragment_ex(struct pvr_volcanic_pipeline *pipeline,
                              pco_ctx *ctx, nir_shader *vs, nir_shader *fs,
                              pco_data *data, bool force_depth_clamp)
{
   /* With Z clipping off, the ISP interpolates clamped vertex depths.
    * Use unclamped Z and depth feedback instead. Share the viewport upload
    * with FragCoord.xy. Leave early tests and shader-selected viewports
    * to the clipper: they can't use a single late depth range.
    */
   if ((force_depth_clamp || pvr_volcanic_needs_depth_clamp(pipeline)) &&
       !fs->info.fs.early_fragment_tests &&
       !(vs && (vs->info.outputs_written & VARYING_BIT_VIEWPORT))) {
      const unsigned start = MAX2(data->common.preamble.count, data->common.shareds);
      const unsigned count = PVR_VOLCANIC_FS_VIEWPORT_XYZ_DWORDS;
      pipeline->graphics.fs_fragcoord_vp_start = start;
      pipeline->graphics.fs_fragcoord_vp_count = count;
      data->fs.depth_clamp = (pco_range){ .start = start + 4, .count = 2 };
      data->common.shareds = data->common.preamble.count = start + count;
   }
   pco_lower_nir(ctx, fs, data);
}

static bool pvr_volcanic_fs_analyze_uncond_color_and_discard(
   const nir_shader *nir,
   uint8_t comp_masks_out[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS]);
static uint8_t pvr_volcanic_compute_fs_uncond_color_mask(
   const struct pvr_volcanic_pipeline *pipeline,
   const nir_shader *fs_nir,
   bool has_discard_or_mask);

static void lower_fragment(struct pvr_volcanic_pipeline *pipeline,
                           pco_ctx *ctx, nir_shader *vs, nir_shader *fs,
                           pco_data *data)
{
   if (pipeline && fs && !fs->info.internal) {
      const bool pre_disc =
         pipeline->graphics.alpha_to_coverage ||
         pvr_volcanic_fs_analyze_uncond_color_and_discard(
            fs, (uint8_t[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS]){ 0 });
      pipeline->graphics.fs_has_discard_or_mask = pre_disc;
      pipeline->graphics.fs_uncond_color_mask =
         pvr_volcanic_compute_fs_uncond_color_mask(pipeline, fs, pre_disc);
   }
   lower_fragment_ex(pipeline, ctx, vs, fs, data, false);
}

/* Vertices of up to 128 components work. Beyond that the fragment job locks
 * up. Applications can use all of them, so only take two if they are free.
 */
#define PVR_VOLCANIC_MAX_VERTEX_OUTPUT_COMPONENTS 128U

static bool has_room_for_clip_xy(nir_shader *vs)
{
   unsigned comps = 0U;
   nir_foreach_shader_out_variable (var, vs)
      comps += glsl_get_component_slots(var->type);
   return comps + 2U <= PVR_VOLCANIC_MAX_VERTEX_OUTPUT_COMPONENTS;
}

static VkResult link_fragcoord_xy(struct pvr_volcanic_pipeline *pipeline,
                                  nir_shader *vs, nir_shader *fs, pco_data *fs_data)
{
   if (!reads_fragcoord_xy(fs))
      return VK_SUCCESS;
   /* Per-sample MSAA shading reads hardware POSITIONSAMPLE.{x,y} (SR 28/30)
    * directly via PCO_SR_X_S/Y_S; pixel-center clip_xy lowering loses subpixel
    * sample offsets.
    */
   if (fs_data->fs.uses.sample_shading && fs_data->fs.rasterization_samples > 1U)
      return VK_SUCCESS;

   uint32_t free_slots = ~(generic_varying_mask(vs, nir_var_shader_out) |
                           generic_varying_mask(fs, nir_var_shader_in));
   if (!free_slots || !has_room_for_clip_xy(vs)) {
      fs_data->fs.fragcoord_from_sample = true;
      nir_shader_intrinsics_pass(fs, center_fragcoord_xy,
                                 nir_metadata_control_flow, NULL);
      return VK_SUCCESS;
   }
   struct fragcoord_state state = {
      .location = VARYING_SLOT_VAR0 + u_bit_scan(&free_slots),
      .vp_start = MAX2(fs_data->common.preamble.count, fs_data->common.shareds),
      .pixel_center = fs_data->fs.rasterization_samples == 1,
   };

   nir_variable *out = nir_variable_create(vs, nir_var_shader_out, glsl_vec2_type(), "clip_xy");
   nir_variable *in = nir_variable_create(fs, nir_var_shader_in, glsl_vec2_type(), "clip_xy");
   out->data.location = in->data.location = state.location;
   out->data.interpolation = in->data.interpolation = INTERP_MODE_SMOOTH;

   if (fs_data->fs.depth_clamp.count) {
      state.vp_start = pipeline->graphics.fs_fragcoord_vp_start;
   } else {
      fs_data->common.shareds = fs_data->common.preamble.count = state.vp_start + 4;
      pipeline->graphics.fs_fragcoord_vp_start = state.vp_start;
      pipeline->graphics.fs_fragcoord_vp_count = 4;
   }
   nir_shader_intrinsics_pass(vs, export_clip_xy, nir_metadata_control_flow, &state);
   nir_shader_intrinsics_pass(fs, lower_fragcoord_xy, nir_metadata_control_flow, &state);
   return VK_SUCCESS;
}

static unsigned
pvr_volcanic_fs_clip_xy_loc(const nir_shader *fs)
{
   nir_foreach_shader_in_variable (in, fs) {
      if (in->name && strcmp(in->name, "clip_xy") == 0)
         return in->data.location;
   }
   return ~0U;
}

/* The vertex shader already exports clip_xy. Rebuild only the fragment side. */
static void
pvr_volcanic_reapply_fs_fragcoord_xy(struct pvr_volcanic_pipeline *pipeline,
                                     nir_shader *fs, pco_data *fs_data,
                                     unsigned clip_xy_loc)
{
   if (!reads_fragcoord_xy(fs))
      return;
   if (fs_data->fs.uses.sample_shading && fs_data->fs.rasterization_samples > 1U)
      return;
   if (clip_xy_loc == ~0U) {
      fs_data->fs.fragcoord_from_sample = true;
      nir_shader_intrinsics_pass(fs, center_fragcoord_xy,
                                 nir_metadata_control_flow, NULL);
      return;
   }

   nir_variable *in =
      nir_variable_create(fs, nir_var_shader_in, glsl_vec2_type(), "clip_xy");
   in->data.location = clip_xy_loc;
   in->data.interpolation = INTERP_MODE_SMOOTH;

   struct fragcoord_state state = {
      .location = clip_xy_loc,
      .vp_start = pipeline->graphics.fs_fragcoord_vp_start,
      .pixel_center = fs_data->fs.rasterization_samples == 1,
   };
   if (!fs_data->fs.depth_clamp.count) {
      state.vp_start = MAX2(fs_data->common.preamble.count, fs_data->common.shareds);
      fs_data->common.shareds = fs_data->common.preamble.count = state.vp_start + 4U;
      pipeline->graphics.fs_fragcoord_vp_start = state.vp_start;
      pipeline->graphics.fs_fragcoord_vp_count = 4U;
   }
   nir_shader_intrinsics_pass(fs, lower_fragcoord_xy, nir_metadata_control_flow,
                              &state);
}

/* The fragment shader already reads clip_xy at clip_xy_loc. Rebuild only the
 * vertex side.
 */
static void
pvr_volcanic_reapply_vs_fragcoord_xy(nir_shader *vs, unsigned clip_xy_loc)
{
   if (clip_xy_loc == ~0U)
      return;

   nir_variable *out =
      nir_variable_create(vs, nir_var_shader_out, glsl_vec2_type(), "clip_xy");
   out->data.location = clip_xy_loc;
   out->data.interpolation = INTERP_MODE_SMOOTH;
   struct fragcoord_state state = { .location = clip_xy_loc };
   nir_shader_intrinsics_pass(vs, export_clip_xy, nir_metadata_control_flow,
                              &state);
}

static bool
pvr_volcanic_draw_shareds_over_budget(const pco_data *data)
{
   return data->common.shareds > PVR_VOLCANIC_MAX_DRAW_SHAREDS &&
          pvr_volcanic_draw_desc_promoted(data);
}

static void pvr_volcanic_setup_vertex_data(
   pco_data *data,
   nir_shader *nir,
   struct vk_pipeline_layout *layout,
   struct pvr_volcanic_pipeline *pipeline,
   nir_shader *fs,
   bool allow_psiz)
{
   /* Replay selects the viewport before rasterization. Keep the original
    * store through XFB lowering, but don't ask the TA to select it again.
    */
   if (pipeline->graphics.gs_viewport_dw_plus_one)
      pvr_volcanic_strip_output(nir, VARYING_SLOT_VIEWPORT);

   static const gl_system_value vs_vtxin_sys_vals[] = {
      SYSTEM_VALUE_VERTEX_ID_ZERO_BASE,
      SYSTEM_VALUE_VERTEX_ID,
      SYSTEM_VALUE_INSTANCE_ID,
      SYSTEM_VALUE_BASE_VERTEX,
      SYSTEM_VALUE_BASE_INSTANCE,
      SYSTEM_VALUE_DRAW_ID,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(vs_vtxin_sys_vals); i++) {
      gl_system_value sv = vs_vtxin_sys_vals[i];
      if (BITSET_TEST(nir->info.system_values_read, sv)) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sv);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;
         data->common.sys_vals[sv].start = data->common.vtxins;
         data->common.sys_vals[sv].count = dwords;
         data->common.vtxins += dwords;
      }
   }

   /* Assign VBO vertex inputs in deterministic ascending location order
    * (VERT_ATTRIB_GENERIC0..VERT_ATTRIB_GENERIC0 + MAX) rather than arbitrary
    * NIR variable declaration order. Note that Zink binds each attribute in its
    * own binding slot with attr.offset == 0 (passing per-attribute byte
    * offsets in vkCmdBindVertexBuffers), so we must NOT alias distinct
    * bindings to the same vi[] slot. */
   for (unsigned loc = VERT_ATTRIB_GENERIC0;
        loc < VERT_ATTRIB_GENERIC0 + PVR_VOLCANIC_MAX_VERTEX_ATTRIBS;
        loc++) {
      nir_variable *var =
         nir_find_variable_with_location(nir, nir_var_shader_in, loc);
      if (!var)
         continue;
      const unsigned comps = glsl_get_components(var->type);
      data->vs.attribs[loc].start = data->common.vtxins;
      data->vs.attribs[loc].count = comps;
      data->common.vtxins += comps;
   }

   /* Record per-attribute vi[] destination for multi-VBO DDMAD (Packet 55
    * §2). Vulkan attribute locations map to NIR VERT_ATTRIB_GENERIC0 +
    * location. */
   if (pipeline) {
      for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
         const uint32_t vk_loc = pipeline->graphics.vertex_attribs[a].location;
         const uint32_t loc = VERT_ATTRIB_GENERIC0 + vk_loc;
         if (vk_loc >= PVR_VOLCANIC_MAX_VERTEX_ATTRIBS) {
            pipeline->graphics.vertex_attribs[a].vi_start = 0U;
            pipeline->graphics.vertex_attribs[a].vi_dwords = 0U;
            continue;
         }
         pipeline->graphics.vertex_attribs[a].vi_start =
            data->vs.attribs[loc].start;
         pipeline->graphics.vertex_attribs[a].vi_dwords =
            data->vs.attribs[loc].count;
      }
   }

   /* Allocate UVSW output slots: VARYING_SLOT_POS first (slots 0..3). */
   nir_variable *pos_var =
      nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS);
   if (pos_var) {
      const unsigned comps = glsl_get_components(pos_var->type);
      data->vs.varyings[VARYING_SLOT_POS].start = data->vs.vtxouts;
      data->vs.varyings[VARYING_SLOT_POS].count = comps;
      data->vs.vtxouts += comps;
   }

   /* PPP describes contiguous smooth, flat, noperspective and tail built-in
    * spans. Match the consumer's interpolation mode, even when VS lowering
    * cleared it, then place special TA_OUTPUT_SEL slots last.
    */
   const enum glsl_interp_mode modes[] = {
      INTERP_MODE_SMOOTH, INTERP_MODE_FLAT, INTERP_MODE_NOPERSPECTIVE,
   };
   for (unsigned group = 0; group < ARRAY_SIZE(modes); group++) {
      /* The replay VS exports the patch or GS PrimitiveId as a flat varying. */
      for (unsigned loc = VARYING_SLOT_PRIMITIVE_ID; loc < VARYING_SLOT_MAX; loc++) {
         if (loc != VARYING_SLOT_PRIMITIVE_ID && loc < VARYING_SLOT_VAR0)
            continue;
         nir_variable *out =
            nir_find_variable_with_location(nir, nir_var_shader_out, loc);
         if (!out)
            continue;
         nir_variable *in = fs
            ? nir_find_variable_with_location(fs, nir_var_shader_in, loc) : NULL;
         enum glsl_interp_mode mode = in ? in->data.interpolation : out->data.interpolation;
         if (mode == INTERP_MODE_NONE)
            mode = INTERP_MODE_SMOOTH;
         if (mode != modes[group])
            continue;

         unsigned comps = glsl_get_components(out->type);
         data->vs.varyings[loc] = (pco_range){
            .start = data->vs.vtxouts, .count = comps,
         };
         data->vs.vtxouts += comps;
         if (mode == INTERP_MODE_SMOOTH)
            data->vs.f32_smooth += comps;
         else if (mode == INTERP_MODE_FLAT)
            data->vs.f32_flat += comps;
         else if (mode == INTERP_MODE_NOPERSPECTIVE)
            data->vs.f32_npc += comps;
      }
   }

   const gl_varying_slot tail_slots[] = {
      VARYING_SLOT_PSIZ,       VARYING_SLOT_VIEWPORT,   VARYING_SLOT_LAYER,
      VARYING_SLOT_CLIP_DIST0, VARYING_SLOT_CLIP_DIST1,
   };
   for (unsigned u = 0; u < ARRAY_SIZE(tail_slots); u++) {
      const gl_varying_slot loc = tail_slots[u];
      if (loc == VARYING_SLOT_PSIZ && !allow_psiz)
         continue;
      nir_variable *out =
         nir_find_variable_with_location(nir, nir_var_shader_out, loc);
      if (!out)
         continue;
      unsigned comps = glsl_get_components(out->type);
      data->vs.varyings[loc] = (pco_range){
         .start = data->vs.vtxouts, .count = comps,
      };
      data->vs.vtxouts += comps;
   }

   if (pipeline) {
      const unsigned clip_count = nir->info.clip_distance_array_size;
      const unsigned cull_count = nir->info.cull_distance_array_size;
      const unsigned clip_cull = MIN2(clip_count + cull_count, 8U);
      uint16_t cc_planes = clip_cull ? (uint16_t)BITFIELD_MASK(clip_cull) : 0U;
      for (unsigned p = clip_count; p < clip_cull; p++)
         cc_planes |= (uint16_t)BITFIELD_BIT(8U + p);

      pipeline->graphics.vs_has_psiz =
         data->vs.varyings[VARYING_SLOT_PSIZ].count > 0U;
      pipeline->graphics.vs_has_viewport =
         data->vs.varyings[VARYING_SLOT_VIEWPORT].count > 0U;
      pipeline->graphics.vs_has_layer =
         data->vs.varyings[VARYING_SLOT_LAYER].count > 0U;
      pipeline->graphics.vs_clip_cull_planes = cc_planes;
      pipeline->graphics.vs_output_clip_planes =
         (fs && (fs->info.inputs_read &
                 (VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1)))
            ? clip_cull : 0U;
   }

   data->common.shareds = MAX2(data->common.shareds, data->common.preamble.count);
   pvr_volcanic_setup_descriptors(data, nir->info.stage, layout);
   pvr_volcanic_setup_vs_sg_shmem(data);
   pvr_volcanic_alloc_shader_constants(data, nir->info.stage);
   pipeline->graphics.vs_view_index = pvr_volcanic_alloc_view_index(data, nir);
}

static bool pvr_volcanic_pipeline_has_depth_stencil(
   const VkGraphicsPipelineCreateInfo *info)
{
   if (!info)
      return true;

   if (info->renderPass != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, info->renderPass);
      if (!pass || info->subpass >= pass->subpass_count || !pass->subpasses)
         return true;
      const struct pvr_volcanic_subpass *subpass = &pass->subpasses[info->subpass];
      return subpass->depth_stencil_attachment != VK_ATTACHMENT_UNUSED;
   }

   const VkPipelineRenderingCreateInfo *rendering =
      vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);
   if (!rendering)
      return true;

   return rendering->depthAttachmentFormat != VK_FORMAT_UNDEFINED ||
          rendering->stencilAttachmentFormat != VK_FORMAT_UNDEFINED;
}

static bool pvr_volcanic_pipeline_is_single_sampled_pass(
   const VkGraphicsPipelineCreateInfo *info)
{
   if (!info)
      return false;

   if (info->renderPass != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, info->renderPass);
      return pass->max_samples <= VK_SAMPLE_COUNT_1_BIT;
   }

   return true;
}

static bool pvr_volcanic_is_single_dword_unorm_rt(VkFormat format)
{
   return format == VK_FORMAT_R8G8B8A8_UNORM ||
          format == VK_FORMAT_B8G8R8A8_UNORM;
}

static uint32_t pvr_volcanic_format_color_write_mask(VkFormat vk_fmt)
{
   if (vk_fmt == VK_FORMAT_UNDEFINED)
      return 0xfU;

   const enum pipe_format pfmt = vk_format_to_pipe_format(vk_fmt);
   const struct util_format_description *desc = util_format_description(pfmt);
   if (!desc || desc->nr_channels == 0U || desc->nr_channels > 4U)
      return 0xfU;

   uint32_t mask = 0U;
   for (unsigned c = 0U; c < 4U; c++) {
      if (desc->swizzle[c] <= PIPE_SWIZZLE_W)
         mask |= 1U << c;
   }
   if (mask != BITFIELD_MASK(desc->nr_channels))
      return 0xfU;
   return mask;
}

static bool pvr_volcanic_blend_channel_is_opaque(VkBlendOp op,
                                                 VkBlendFactor src,
                                                 VkBlendFactor dst,
                                                 bool is_rgb)
{
   if (dst != VK_BLEND_FACTOR_ZERO)
      return false;
   if (op != VK_BLEND_OP_ADD && op != VK_BLEND_OP_SUBTRACT)
      return false;
   switch (src) {
   case VK_BLEND_FACTOR_DST_COLOR:
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR:
   case VK_BLEND_FACTOR_DST_ALPHA:
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:
      return false;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE:
      return !is_rgb;
   default:
      return true;
   }
}

static bool
pvr_volcanic_sample_shading_enabled(const VkPipelineMultisampleStateCreateInfo *ms)
{
   return ms && ms->sampleShadingEnable && ms->minSampleShading > 0.0f;
}

static void pvr_volcanic_init_fragment_data(
   const struct pvr_device *device,
   pco_data *data,
   struct pvr_volcanic_pipeline *pipeline,
   const VkGraphicsPipelineCreateInfo *info)
{
   data->fs.z_replicate = ~0u;
   data->fs.rasterization_samples =
      (info && info->pMultisampleState &&
       info->pMultisampleState->rasterizationSamples)
         ? (uint16_t)info->pMultisampleState->rasterizationSamples
         : 1U;
   data->fs.uses.alpha_to_coverage =
      (info && info->pMultisampleState)
         ? (info->pMultisampleState->alphaToCoverageEnable == VK_TRUE)
         : false;
   data->fs.uses.alpha_to_one =
      (info && info->pMultisampleState)
         ? (info->pMultisampleState->alphaToOneEnable == VK_TRUE)
         : false;
   pipeline->graphics.alpha_to_coverage = data->fs.uses.alpha_to_coverage;
   pipeline->graphics.alpha_to_one = data->fs.uses.alpha_to_one;
   pipeline->graphics.sample_shading_enable =
      info && pvr_volcanic_sample_shading_enabled(info->pMultisampleState);
   data->fs.uses.sample_shading = pipeline->graphics.sample_shading_enable;

   uint32_t rt_count = pipeline->graphics.color_attachment_count;
   rt_count = MIN2(rt_count, PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);

   /* Color-only discard emulation (direct demote tracking + translucent PSB_RD/PSB_WR)
    * is sound when neither depth nor stencil can be written (no D/S attachment,
    * or static D/S state with depth write and stencil test disabled), both
    * pipeline and render pass are 1x sampled, no A2C, and at most RT0 with a
    * proven single-dword packed UNORM accumulator format.
    */
   const bool has_depth_stencil = pvr_volcanic_pipeline_has_depth_stencil(info);
   bool dynamic_ds_write = false;
   if (info && info->pDynamicState && info->pDynamicState->pDynamicStates) {
      for (unsigned i = 0; i < info->pDynamicState->dynamicStateCount; i++) {
         VkDynamicState ds = info->pDynamicState->pDynamicStates[i];
         if (ds == VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE ||
             ds == VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE ||
             ds == VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE) {
            dynamic_ds_write = true;
            break;
         }
      }
   }
   const bool may_write_ds =
      has_depth_stencil &&
      (dynamic_ds_write || !info || !info->pDepthStencilState ||
       (info->pDepthStencilState->depthTestEnable &&
        info->pDepthStencilState->depthWriteEnable) ||
       info->pDepthStencilState->stencilTestEnable);
   const bool single_sampled_pass =
      pvr_volcanic_pipeline_is_single_sampled_pass(info);
   data->fs.uses.color_only_discard =
      !may_write_ds &&
      single_sampled_pass &&
      data->fs.rasterization_samples <= 1U &&
      !data->fs.uses.alpha_to_coverage &&
      rt_count <= 1U &&
      (rt_count == 0U ||
       (pipeline->graphics.color_attachment_locations[0] == 0U &&
        pvr_volcanic_is_single_dword_unorm_rt(pipeline->graphics.color_formats[0])));

   pipeline->graphics.dynamic_color_write_enable = false;
   pipeline->graphics.color_write_enables = 0xffU;
   if (info && info->pDynamicState && info->pDynamicState->pDynamicStates) {
      for (unsigned i = 0; i < info->pDynamicState->dynamicStateCount; i++) {
         const VkDynamicState ds = info->pDynamicState->pDynamicStates[i];
         if (ds == VK_DYNAMIC_STATE_BLEND_CONSTANTS)
            pipeline->graphics.dynamic_blend_constants = true;
         else if (ds == VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT)
            pipeline->graphics.dynamic_color_write_enable = true;
      }
   }
   if (info && info->pColorBlendState) {
      const VkPipelineColorWriteCreateInfoEXT *cw_info =
         vk_find_struct_const(info->pColorBlendState->pNext,
                              PIPELINE_COLOR_WRITE_CREATE_INFO_EXT);
      if (cw_info && cw_info->pColorWriteEnables) {
         const uint32_t count = MIN3(cw_info->attachmentCount, rt_count,
                                     PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
         for (uint32_t a = 0U; a < count; a++) {
            if (!cw_info->pColorWriteEnables[a])
               pipeline->graphics.color_write_enables &= ~BITFIELD_BIT(a);
         }
      }
   }
   data->fs.meta_present.color_write_enable =
      pipeline->graphics.dynamic_color_write_enable ||
      pipeline->graphics.color_write_enables != 0xffU;

   data->fs.blend_opts.scalar_blend_const = true;
   data->fs.blend_opts.logicop_enable = false;
   const nir_lower_blend_channel replace = {
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };

   /* Packet 54 §2: translate Vulkan color-blend state into blend_opts. */
   bool translucent = false;
   if (info && info->pColorBlendState) {
      data->fs.blend_opts.logicop_enable = info->pColorBlendState->logicOpEnable == VK_TRUE;
      data->fs.blend_opts.logicop_func =
         vk_logic_op_to_pipe(info->pColorBlendState->logicOp);
      for (uint32_t i = 0U; i < 4U; i++)
         pipeline->graphics.blend_constants[i] =
            info->pColorBlendState->blendConstants[i];
      if (data->fs.blend_opts.logicop_enable) {
         if (data->fs.blend_opts.logicop_func != PIPE_LOGICOP_COPY)
            translucent = true;
      } else if (device->volcanic.opaque_blend_hsr) {
         for (uint32_t u = 0U;
              info->pColorBlendState->pAttachments &&
              u < rt_count &&
                u < info->pColorBlendState->attachmentCount &&
                u < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS;
              u++) {
            if (pipeline->graphics.color_formats[u] == VK_FORMAT_UNDEFINED)
               continue;
            const uint32_t fmt_mask =
               pvr_volcanic_format_color_write_mask(
                  pipeline->graphics.color_formats[u]);
            const VkPipelineColorBlendAttachmentState *att =
               &info->pColorBlendState->pAttachments[u];
            if ((att->colorWriteMask & fmt_mask) != fmt_mask) {
               translucent = true;
               continue;
            }
            const bool has_rgb = (fmt_mask & (VK_COLOR_COMPONENT_R_BIT |
                                              VK_COLOR_COMPONENT_G_BIT |
                                              VK_COLOR_COMPONENT_B_BIT)) != 0U;
            const bool has_a = (fmt_mask & VK_COLOR_COMPONENT_A_BIT) != 0U;
            if (att->blendEnable == VK_TRUE &&
                ((has_rgb &&
                  !pvr_volcanic_blend_channel_is_opaque(att->colorBlendOp,
                                                        att->srcColorBlendFactor,
                                                        att->dstColorBlendFactor,
                                                        true)) ||
                 (has_a &&
                  !pvr_volcanic_blend_channel_is_opaque(att->alphaBlendOp,
                                                        att->srcAlphaBlendFactor,
                                                        att->dstAlphaBlendFactor,
                                                        false)))) {
               translucent = true;
            }
         }
      } else {
         for (uint32_t u = 0U;
              info->pColorBlendState->pAttachments &&
              u < info->pColorBlendState->attachmentCount &&
              u < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS;
              u++) {
            const uint32_t fmt_mask =
               u < rt_count
                  ? pvr_volcanic_format_color_write_mask(
                       pipeline->graphics.color_formats[u])
                  : 0xfU;
            const VkPipelineColorBlendAttachmentState *att =
               &info->pColorBlendState->pAttachments[u];
            if (att->blendEnable == VK_TRUE ||
                (att->colorWriteMask & fmt_mask) != fmt_mask)
               translucent = true;
         }
      }
   }
   bool has_onchip_ia_read = false;
   if (pipeline->graphics.has_onchip_ia) {
      for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
         if (pipeline->graphics.input_to_union_slot[i] >= 0 &&
             pipeline->graphics.ia_formats[i] != VK_FORMAT_UNDEFINED) {
            has_onchip_ia_read = true;
            break;
         }
      }
   }
   /* On-chip input-attachment consumers read PIXOUT values produced by an
    * earlier subpass in the same hardware render. Mark them translucent so
    * ISP HSR never culls the producer subpass draws underneath them.
    */
   if (has_onchip_ia_read)
      translucent = true;
   pipeline->graphics.is_translucent = translucent;
   bool cb_dyn_unsafe = false;
   if (info && info->pDynamicState && info->pDynamicState->pDynamicStates) {
      for (unsigned i = 0U; i < info->pDynamicState->dynamicStateCount; i++) {
         switch (info->pDynamicState->pDynamicStates[i]) {
         case VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT:
         case VK_DYNAMIC_STATE_LOGIC_OP_EXT:
         case VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT:
         case VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT:
         case VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT:
         case VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT:
         case VK_DYNAMIC_STATE_SAMPLE_MASK_EXT:
         case VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT:
            cb_dyn_unsafe = true;
            break;
         default:
            break;
         }
      }
   }
   uint8_t cb_opaque_full_mask = 0U;
   if (!has_onchip_ia_read && !cb_dyn_unsafe && info && info->pColorBlendState &&
       (!info->pColorBlendState->logicOpEnable ||
        info->pColorBlendState->logicOp == VK_LOGIC_OP_COPY) &&
       info->pColorBlendState->pAttachments) {
      const uint32_t cb_count =
         MIN3(rt_count, info->pColorBlendState->attachmentCount,
              PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
      for (uint32_t u = 0U; u < cb_count; u++) {
         const VkFormat fmt = pipeline->graphics.color_formats[u];
         if (fmt == VK_FORMAT_UNDEFINED)
            continue;
         const uint32_t fmt_mask = pvr_volcanic_format_color_write_mask(fmt);
         const VkPipelineColorBlendAttachmentState *att =
            &info->pColorBlendState->pAttachments[u];
         if (att->blendEnable == VK_FALSE &&
             (att->colorWriteMask & fmt_mask) == fmt_mask &&
             (pipeline->graphics.color_write_enables & BITFIELD_BIT(u)))
            cb_opaque_full_mask |= (uint8_t)BITFIELD_BIT(u);
      }
   }
   pipeline->graphics.fs_cb_dyn_unsafe = cb_dyn_unsafe;
   pipeline->graphics.fs_cb_opaque_full_mask = cb_opaque_full_mask;

   if (pipeline->graphics.has_onchip_ia) {
      for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
         if (pipeline->graphics.input_to_union_slot[i] >= 0 &&
             pipeline->graphics.ia_formats[i] != VK_FORMAT_UNDEFINED) {
            data->fs.ia_formats[i] =
               vk_format_to_pipe_format(pipeline->graphics.ia_formats[i]);
         }
      }
   }

   for (uint32_t a = 0; a < rt_count; a++) {
      const uint8_t loc_idx = pipeline->graphics.color_attachment_locations[a];
      if (loc_idx >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
         continue;

      const VkFormat vk_fmt = pipeline->graphics.color_formats[a];
      const enum pipe_format pfmt = vk_format_to_pipe_format(vk_fmt);
      const gl_frag_result loc = FRAG_RESULT_DATA0 + loc_idx;

      data->fs.output_formats[loc] = pfmt;
      data->fs.blend_opts.rt[loc_idx].format = pfmt;
      data->fs.blend_opts.rt[loc_idx].rgb = replace;
      data->fs.blend_opts.rt[loc_idx].alpha = replace;
      data->fs.blend_opts.rt[loc_idx].colormask = 0xfU;

      if (info && info->pColorBlendState &&
          a < info->pColorBlendState->attachmentCount &&
          info->pColorBlendState->pAttachments) {
         const uint32_t fmt_mask = pvr_volcanic_format_color_write_mask(vk_fmt);
         const bool has_rgb = (fmt_mask & (VK_COLOR_COMPONENT_R_BIT |
                                           VK_COLOR_COMPONENT_G_BIT |
                                           VK_COLOR_COMPONENT_B_BIT)) != 0U;
         const bool has_a = (fmt_mask & VK_COLOR_COMPONENT_A_BIT) != 0U;
         const VkPipelineColorBlendAttachmentState *att =
            &info->pColorBlendState->pAttachments[a];
         const uint32_t eff_mask = att->colorWriteMask & fmt_mask;
         data->fs.blend_opts.rt[loc_idx].colormask =
            (eff_mask == fmt_mask) ? 0xfU : eff_mask;
         if (!data->fs.blend_opts.logicop_enable && att->blendEnable == VK_TRUE) {
            if (has_rgb) {
               data->fs.blend_opts.rt[loc_idx].rgb.func =
                  vk_blend_op_to_pipe(att->colorBlendOp);
               data->fs.blend_opts.rt[loc_idx].rgb.src_factor =
                  vk_blend_factor_to_pipe(att->srcColorBlendFactor);
               data->fs.blend_opts.rt[loc_idx].rgb.dst_factor =
                  vk_blend_factor_to_pipe(att->dstColorBlendFactor);
            }
            if (has_a) {
               data->fs.blend_opts.rt[loc_idx].alpha.func =
                  vk_blend_op_to_pipe(att->alphaBlendOp);
               data->fs.blend_opts.rt[loc_idx].alpha.src_factor =
                  vk_blend_factor_to_pipe(att->srcAlphaBlendFactor);
               data->fs.blend_opts.rt[loc_idx].alpha.dst_factor =
                  vk_blend_factor_to_pipe(att->dstAlphaBlendFactor);
            }
         }
      }
   }
}

static bool
pvr_volcanic_nir_uses_global_mem(const nir_shader *nir)
{
   if (!nir)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_global:
            case nir_intrinsic_load_global_bounded:
            case nir_intrinsic_load_global_2x32:
            case nir_intrinsic_load_global_offset:
            case nir_intrinsic_load_global_constant:
            case nir_intrinsic_load_global_constant_offset:
            case nir_intrinsic_load_global_constant_bounded:
            case nir_intrinsic_store_global:
            case nir_intrinsic_store_global_2x32:
            case nir_intrinsic_store_global_offset:
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_2x32:
            case nir_intrinsic_global_atomic_pco:
            case nir_intrinsic_global_atomic_swap:
            case nir_intrinsic_global_atomic_swap_2x32:
            case nir_intrinsic_global_atomic_swap_pco:
               return true;
            case nir_intrinsic_load_deref:
            case nir_intrinsic_store_deref:
            case nir_intrinsic_deref_atomic:
            case nir_intrinsic_deref_atomic_swap:
            case nir_intrinsic_deref_buffer_array_length: {
               const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
               if (deref && nir_deref_mode_may_be(deref, nir_var_mem_global))
                  return true;
               break;
            }
            case nir_intrinsic_copy_deref: {
               const nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
               const nir_deref_instr *src = nir_src_as_deref(intr->src[1]);
               if ((dst && nir_deref_mode_may_be(dst, nir_var_mem_global)) ||
                   (src && nir_deref_mode_may_be(src, nir_var_mem_global)))
                  return true;
               break;
            }
            default:
               break;
            }
         }
      }
   }
   return false;
}

/* Whether a shader uses any descriptor other than uniform buffers, so that it
 * could read an image or a buffer written by a fragment shader.
 */
static bool pvr_volcanic_uses_non_ubo_descriptors(const pco_common_data *common)
{
   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      const pco_descriptor_set_data *set = &common->desc_sets[s];
      if (!set->used)
         continue;
      if (!set->bindings)
         return true;
      for (unsigned b = 0U; b < set->binding_count; b++) {
         if (set->bindings[b].used && !set->bindings[b].is_ubo)
            return true;
      }
   }
   return false;
}

/* Bit 63 marks a set whose non-UBO bindings cannot be named exactly. */
#define PVR_VOLCANIC_VS_NON_UBO_UNKNOWN BITFIELD64_BIT(63)

static void
pvr_volcanic_fill_vs_non_ubo_bindings(uint64_t masks[PVR_MAX_DESCRIPTOR_SETS],
                                      const pco_common_data *common)
{
   memset(masks, 0, sizeof(uint64_t) * PVR_MAX_DESCRIPTOR_SETS);
   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      const pco_descriptor_set_data *set = &common->desc_sets[s];
      if (!set->used)
         continue;
      if (!set->bindings || set->dynamic_access) {
         masks[s] = PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
         continue;
      }
      for (unsigned b = 0U; b < set->binding_count; b++) {
         if (!set->bindings[b].used || set->bindings[b].is_ubo)
            continue;
         if (b >= 63U) {
            masks[s] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
            break;
         }
         masks[s] |= BITFIELD64_BIT(b);
      }
   }
}

static bool
pvr_volcanic_deref_has_dynamic_index(const nir_deref_instr *deref)
{
   for (const nir_deref_instr *d = deref; d; d = nir_deref_instr_parent(d)) {
      if (d->deref_type == nir_deref_type_array) {
         if (!nir_scalar_is_const(nir_scalar_resolved(d->arr.index.ssa, 0)))
            return true;
      } else if (d->deref_type == nir_deref_type_var) {
         return false;
      } else if (d->deref_type != nir_deref_type_struct) {
         return true;
      }
   }
   return true;
}

static void
pvr_volcanic_mark_pre_rast_non_ubo(bool *uses_non_ubo,
                                   uint64_t masks[PVR_MAX_DESCRIPTOR_SETS],
                                   const struct vk_pipeline_layout *layout,
                                   unsigned set,
                                   unsigned binding,
                                   bool dynamic_index)
{
   if (!layout || set >= PVR_MAX_DESCRIPTOR_SETS ||
       set >= layout->set_count || !layout->set_layouts[set]) {
      *uses_non_ubo = true;
      masks[0] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
      return;
   }
   const struct pvr_descriptor_set_layout *set_layout =
      vk_to_pvr_descriptor_set_layout(layout->set_layouts[set]);
   if (binding >= set_layout->binding_count) {
      *uses_non_ubo = true;
      masks[set] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
      return;
   }
   const VkDescriptorType type = set_layout->bindings[binding].type;
   const bool is_non_mem =
      type == VK_DESCRIPTOR_TYPE_SAMPLER ||
      type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
      type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
      type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
   if (is_non_mem)
      return;

   *uses_non_ubo = true;
   if (dynamic_index || binding >= 63U) {
      masks[set] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
      return;
   }
   masks[set] |= BITFIELD64_BIT(binding);
}

static bool
pvr_volcanic_trace_vk_resource_index(const nir_def *def,
                                     const nir_intrinsic_instr **res_idx_out,
                                     bool *dynamic_out)
{
   bool dyn = false;
   const nir_def *cur = def;
   for (unsigned depth = 0U; depth < 64U && cur; depth++) {
      const nir_instr *def_instr = nir_def_instr(cur);
      if (def_instr->type != nir_instr_type_intrinsic)
         return false;
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(def_instr);
      if (intr->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
         if (!nir_scalar_is_const(nir_scalar_resolved(intr->src[1].ssa, 0)))
            dyn = true;
         cur = intr->src[0].ssa;
      } else if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor) {
         cur = intr->src[0].ssa;
      } else if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
         if (!nir_scalar_is_const(nir_scalar_resolved(intr->src[0].ssa, 0)))
            dyn = true;
         *res_idx_out = intr;
         *dynamic_out = dyn;
         return true;
      } else {
         return false;
      }
   }
   return false;
}

/* Scan a pre-lowered application pre-rasterization NIR stage (VS/TCS/TES/GS)
 * before tess/GS compute lowering injects internal global-memory scratch and
 * out_vbo accesses. Dynamic descriptor indexing, bindless handles, and
 * bindings >= 63 fail closed to PVR_VOLCANIC_VS_NON_UBO_UNKNOWN.
 */
static void
pvr_volcanic_scan_pre_rast_nir_stage(const nir_shader *nir,
                                     const struct vk_pipeline_layout *layout,
                                     bool *writes_mem,
                                     bool *pre_raster_writes_mem,
                                     bool *reads_global,
                                     bool *uses_non_ubo,
                                     uint64_t masks[PVR_MAX_DESCRIPTOR_SETS])
{
   if (!nir)
      return;

   *writes_mem |= nir->info.writes_memory;
   if (pre_raster_writes_mem && nir->info.stage != MESA_SHADER_VERTEX)
      *pre_raster_writes_mem |= nir->info.writes_memory;
   *reads_global |= pvr_volcanic_nir_uses_global_mem(nir);
   if (nir->info.uses_bindless) {
      *uses_non_ubo = true;
      masks[0] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
   }

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               const nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
                   nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0 ||
                   nir_tex_instr_src_index(tex, nir_tex_src_texture_offset) >= 0 ||
                   nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset) >= 0) {
                  *uses_non_ubo = true;
                  masks[0] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
               }
               bool saw_deref = false;
               const nir_tex_src_type deref_srcs[2] = {
                  nir_tex_src_texture_deref,
                  nir_tex_src_sampler_deref,
               };
               for (unsigned i = 0U; i < ARRAY_SIZE(deref_srcs); i++) {
                  const int idx = nir_tex_instr_src_index(tex, deref_srcs[i]);
                  if (idx < 0)
                     continue;
                  saw_deref = true;
                  const nir_deref_instr *deref = nir_src_as_deref(tex->src[idx].src);
                  const nir_variable *var =
                     deref ? nir_deref_instr_get_variable(deref) : NULL;
                  if (!var) {
                     *uses_non_ubo = true;
                     masks[0] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
                     continue;
                  }
                  pvr_volcanic_mark_pre_rast_non_ubo(
                     uses_non_ubo, masks, layout,
                     var->data.descriptor_set, var->data.binding,
                     pvr_volcanic_deref_has_dynamic_index(deref));
               }
               if (!saw_deref) {
                  *uses_non_ubo = true;
                  masks[0] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
               }
               continue;
            }

            if (instr->type != nir_instr_type_intrinsic)
               continue;

            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            bool instr_writes_mem = false;
            if (nir_intrinsic_writes_external_memory(intr)) {
               instr_writes_mem = true;
            } else if (intr->intrinsic == nir_intrinsic_copy_deref) {
               const nir_deref_instr *dst = nir_src_as_deref(intr->src[0]);
               if (dst && nir_deref_mode_may_be(dst, nir_var_mem_ssbo |
                                                     nir_var_mem_global))
                  instr_writes_mem = true;
            } else if (intr->intrinsic == nir_intrinsic_store_global_2x32 ||
                       intr->intrinsic == nir_intrinsic_global_atomic_2x32 ||
                       intr->intrinsic == nir_intrinsic_global_atomic_pco ||
                       intr->intrinsic == nir_intrinsic_global_atomic_swap_2x32 ||
                       intr->intrinsic == nir_intrinsic_global_atomic_swap_pco) {
               instr_writes_mem = true;
            }
            if (instr_writes_mem) {
               *writes_mem = true;
               if (pre_raster_writes_mem &&
                   nir->info.stage != MESA_SHADER_VERTEX)
                  *pre_raster_writes_mem = true;
            }

            switch (intr->intrinsic) {
            case nir_intrinsic_vulkan_resource_index: {
               const bool dyn =
                  !nir_scalar_is_const(nir_scalar_resolved(intr->src[0].ssa, 0));
               pvr_volcanic_mark_pre_rast_non_ubo(
                  uses_non_ubo, masks, layout,
                  nir_intrinsic_desc_set(intr), nir_intrinsic_binding(intr), dyn);
               break;
            }
            case nir_intrinsic_vulkan_resource_reindex: {
               const nir_intrinsic_instr *res_idx = NULL;
               bool dyn = false;
               if (pvr_volcanic_trace_vk_resource_index(&intr->def, &res_idx, &dyn)) {
                  pvr_volcanic_mark_pre_rast_non_ubo(
                     uses_non_ubo, masks, layout,
                     nir_intrinsic_desc_set(res_idx),
                     nir_intrinsic_binding(res_idx), dyn);
               } else {
                  *uses_non_ubo = true;
                  masks[0] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
               }
               break;
            }
            case nir_intrinsic_load_vulkan_descriptor: {
               const VkDescriptorType dtype = nir_intrinsic_desc_type(intr);
               const bool is_ubo =
                  dtype == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                  dtype == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                  dtype == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
               if (!is_ubo) {
                  const nir_intrinsic_instr *res_idx = NULL;
                  bool dyn = false;
                  if (pvr_volcanic_trace_vk_resource_index(intr->src[0].ssa,
                                                           &res_idx, &dyn)) {
                     pvr_volcanic_mark_pre_rast_non_ubo(
                        uses_non_ubo, masks, layout,
                        nir_intrinsic_desc_set(res_idx),
                        nir_intrinsic_binding(res_idx), dyn);
                  } else {
                     *uses_non_ubo = true;
                     masks[0] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
                  }
               }
               break;
            }
            case nir_intrinsic_image_deref_load:
            case nir_intrinsic_image_deref_sparse_load:
            case nir_intrinsic_image_deref_store:
            case nir_intrinsic_image_deref_atomic:
            case nir_intrinsic_image_deref_atomic_swap:
            case nir_intrinsic_image_deref_size:
            case nir_intrinsic_image_deref_samples:
            case nir_intrinsic_image_deref_levels:
            case nir_intrinsic_image_deref_format:
            case nir_intrinsic_image_deref_order:
            case nir_intrinsic_image_deref_texel_address:
            case nir_intrinsic_image_deref_samples_identical:
            case nir_intrinsic_image_deref_input_attachment_load:
            case nir_intrinsic_image_deref_depth_input_attachment_load:
            case nir_intrinsic_image_deref_stencil_input_attachment_load: {
               const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
               const nir_variable *var =
                  deref ? nir_deref_instr_get_variable(deref) : NULL;
               if (!var) {
                  *uses_non_ubo = true;
                  masks[0] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
                  break;
               }
               pvr_volcanic_mark_pre_rast_non_ubo(
                  uses_non_ubo, masks, layout,
                  var->data.descriptor_set, var->data.binding,
                  pvr_volcanic_deref_has_dynamic_index(deref));
               break;
            }
            case nir_intrinsic_image_load:
            case nir_intrinsic_image_sparse_load:
            case nir_intrinsic_image_store:
            case nir_intrinsic_image_atomic:
            case nir_intrinsic_image_atomic_swap:
            case nir_intrinsic_image_size:
            case nir_intrinsic_image_samples:
            case nir_intrinsic_image_levels:
            case nir_intrinsic_bindless_image_load:
            case nir_intrinsic_bindless_image_sparse_load:
            case nir_intrinsic_bindless_image_store:
            case nir_intrinsic_bindless_image_atomic:
            case nir_intrinsic_bindless_image_atomic_swap:
            case nir_intrinsic_bindless_image_size:
            case nir_intrinsic_bindless_image_samples:
            case nir_intrinsic_image_heap_load:
            case nir_intrinsic_image_heap_sparse_load:
            case nir_intrinsic_image_heap_store:
            case nir_intrinsic_image_heap_atomic:
            case nir_intrinsic_image_heap_atomic_swap:
            case nir_intrinsic_image_heap_size:
            case nir_intrinsic_image_heap_samples:
            case nir_intrinsic_image_heap_levels:
               *uses_non_ubo = true;
               masks[0] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
               break;
            case nir_intrinsic_load_ssbo:
            case nir_intrinsic_store_ssbo:
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
            case nir_intrinsic_get_ssbo_size: {
               const unsigned idx_src =
                  intr->intrinsic == nir_intrinsic_store_ssbo ? 1U : 0U;
               const nir_intrinsic_instr *res_idx = NULL;
               bool dyn = false;
               if (pvr_volcanic_trace_vk_resource_index(intr->src[idx_src].ssa,
                                                        &res_idx, &dyn)) {
                  pvr_volcanic_mark_pre_rast_non_ubo(
                     uses_non_ubo, masks, layout,
                     nir_intrinsic_desc_set(res_idx),
                     nir_intrinsic_binding(res_idx), dyn);
               } else {
                  *uses_non_ubo = true;
                  masks[0] |= PVR_VOLCANIC_VS_NON_UBO_UNKNOWN;
               }
               break;
            }
            default:
               break;
            }
         }
      }
   }
}

static void
pvr_volcanic_gather_pre_rast_hazard_info(
   struct pvr_volcanic_pipeline *pipeline,
   const nir_shader *const *stages,
   unsigned stage_count,
   const struct vk_pipeline_layout *layout)
{
   bool writes_mem = false;
   bool pre_raster_writes_mem = false;
   bool reads_global = false;
   bool uses_non_ubo = false;
   uint64_t masks[PVR_MAX_DESCRIPTOR_SETS] = { 0 };

   for (unsigned i = 0U; i < stage_count; i++) {
      pvr_volcanic_scan_pre_rast_nir_stage(stages[i], layout,
                                           &writes_mem, &pre_raster_writes_mem,
                                           &reads_global, &uses_non_ubo, masks);
   }

   pipeline->graphics.vs_writes_memory = writes_mem;
   pipeline->graphics.pre_raster_writes_memory = pre_raster_writes_mem;
   pipeline->graphics.vs_reads_global_mem = reads_global;
   pipeline->graphics.vs_uses_non_ubo_desc = uses_non_ubo;
   memcpy(pipeline->graphics.vs_non_ubo_bindings, masks,
          sizeof(pipeline->graphics.vs_non_ubo_bindings));
   pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);
}

static bool pvr_volcanic_nir_uses_intrinsic(const nir_shader *nir,
                                            nir_intrinsic_op op)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == op)
               return true;
         }
      }
   }
   return false;
}

static bool pvr_volcanic_nir_uses_fs_meta(const nir_shader *nir)
{
   return pvr_volcanic_nir_uses_intrinsic(nir, nir_intrinsic_load_fs_meta_pco);
}

/* Both coefficient programs issue Z/W and generated PrimitiveId before
 * vertex exports. Unlike a replay export the ID consumes no TSP vertex slot.
 */
static void pvr_volcanic_setup_builtin_coeffs(struct pvr_volcanic_pipeline *pipeline,
                                              pco_data *data,
                                              const pco_data *vs,
                                              nir_shader *fs)
{
   const unsigned zw_count = data->fs.uses.z + data->fs.uses.w;
   if (zw_count) {
      data->fs.varyings[VARYING_SLOT_POS] = (pco_range){
         .start = data->common.coeffs,
         .count = zw_count * 3U,
      };
      data->common.coeffs += zw_count * 3U;
   }

   const bool generated =
      (!vs || !vs->vs.varyings[VARYING_SLOT_PRIMITIVE_ID].count) &&
      nir_find_variable_with_location(fs, nir_var_shader_in,
                                      VARYING_SLOT_PRIMITIVE_ID);
   pipeline->graphics.generate_prim_id = generated;
   data->fs.uses.generated_prim_id = generated;
   if (generated) {
      data->fs.varyings[VARYING_SLOT_PRIMITIVE_ID] = (pco_range){
         .start = data->common.coeffs,
         .count = 3,
      };
      data->common.coeffs += 3;
   }
}

static void pvr_volcanic_setup_fragment_data(
   const struct pvr_device_info *dev_info,
   struct pvr_volcanic_pipeline *pipeline,
   pco_data *data,
   const pco_data *vs,
   nir_shader *nir,
   struct vk_pipeline_layout *layout)
{
   const unsigned rt_count = MIN2(pipeline->graphics.color_attachment_count,
                                  PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
   struct pvr_volcanic_mrt_layout mrt;
   if (pipeline->graphics.has_onchip_ia) {
      const unsigned union_count = MIN2(pipeline->graphics.union_color_count,
                                        PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
      pvr_volcanic_alloc_mrt_layout(dev_info,
                                    pipeline->graphics.union_color_formats,
                                    union_count,
                                    &mrt);
      for (unsigned i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
         const int8_t u = pipeline->graphics.input_to_union_slot[i];
         if (u >= 0 && (unsigned)u < union_count &&
             pipeline->graphics.ia_formats[i] != VK_FORMAT_UNDEFINED) {
            const struct pvr_volcanic_mrt_rt *ia_loc = &mrt.rts[u];
            data->fs.ia_formats[i] =
               vk_format_to_pipe_format(pipeline->graphics.ia_formats[i]);
            if (ia_loc->in_tile_buffer) {
               data->fs.ia_tile_buffers |= BITFIELD_BIT(i);
               data->fs.num_tile_buffers =
                  MAX2(data->fs.num_tile_buffers,
                       (unsigned)ia_loc->pout_or_tb + 1U);
               data->fs.ias_onchip[i] = (pco_range){
                  .start = ia_loc->pout_or_tb,
                  .offset = ia_loc->offset_dw,
                  .count = ia_loc->dwords,
               };
            } else {
               data->fs.ias_onchip[i] = (pco_range){
                  .start = ia_loc->pout_or_tb,
                  .count = ia_loc->dwords,
               };
            }
         }
      }
      if (data->fs.ia_tile_buffers != 0U) {
         data->fs.num_tile_buffers =
            MAX2(data->fs.num_tile_buffers, mrt.num_tile_buffers);
      }
   } else {
      pvr_volcanic_alloc_mrt_layout(dev_info,
                                    pipeline->graphics.color_formats,
                                    rt_count,
                                    &mrt);
   }

   for (unsigned a = 0; a < rt_count; a++) {
      const int8_t slot = pipeline->graphics.has_onchip_ia
                             ? pipeline->graphics.color_to_union_slot[a]
                             : (int8_t)a;
      if (slot < 0 || (unsigned)slot >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
         continue;
      const struct pvr_volcanic_mrt_rt *rt_loc = &mrt.rts[slot];
      const uint8_t loc_idx = pipeline->graphics.color_attachment_locations[a];
      if (loc_idx >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
         continue;
      gl_frag_result loc = FRAG_RESULT_DATA0 + loc_idx;
      nir_variable *var = NULL;
      nir_foreach_shader_out_variable (candidate, nir) {
         if (candidate->data.location == loc && candidate->data.index == 0U) {
            var = candidate;
            break;
         }
      }
      if (!var)
         var = nir_find_variable_with_location(nir, nir_var_shader_out, loc);
      if (!var)
         continue;
      /* Output lowering has already packed the accumulator into dwords. */
      const unsigned dwords = glsl_get_components(var->type);
      if (rt_loc->in_tile_buffer) {
         data->fs.num_tile_buffers =
            MAX2(data->fs.num_tile_buffers, (unsigned)rt_loc->pout_or_tb + 1U);
         data->fs.output_tile_buffers |= BITFIELD_BIT(loc_idx);
         data->fs.outputs[loc] = (pco_range){
            .start = rt_loc->pout_or_tb,
            .offset = rt_loc->offset_dw,
            .count = dwords,
         };
      } else {
         data->fs.outputs[loc] = (pco_range){
            .start = rt_loc->pout_or_tb,
            .count = dwords,
         };
      }
   }

   pvr_volcanic_setup_builtin_coeffs(pipeline, data, vs, nir);

   /* Coefficients follow the VS export spans. An output with unused trailing
    * components still occupies its full width in the TSP vertex.
    */
   const unsigned first_varying = data->common.coeffs;
   const unsigned pos_count = vs->vs.varyings[VARYING_SLOT_POS].count;
   const unsigned exports = vs->vs.f32_smooth + vs->vs.f32_flat + vs->vs.f32_npc;
   for (unsigned loc = VARYING_SLOT_PRIMITIVE_ID; loc < VARYING_SLOT_MAX; loc++) {
      if (loc < VARYING_SLOT_VAR0 &&
          (loc != VARYING_SLOT_PRIMITIVE_ID || data->fs.uses.generated_prim_id))
         continue;
      nir_variable *var =
         nir_find_variable_with_location(nir, nir_var_shader_in, loc);
      if (!var)
         continue;
      const pco_range out = vs->vs.varyings[loc];
      /* An unwritten input may read undefined coefficients after the exports. */
      const unsigned slot = out.count ? out.start - pos_count : exports;
      pco_range range = {
         .start = first_varying + slot * 3U,
         .count = glsl_get_components(var->type) * 3U,
      };
      data->fs.varyings[loc] = range;
      data->common.coeffs = MAX2(data->common.coeffs, range.start + range.count);
   }
   if (data->common.coeffs)
      data->common.coeffs = MAX2(data->common.coeffs, first_varying + exports * 3U);


   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_FRONT_FACE)) {
      data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE] = (pco_range){
         .start = data->common.shareds,
         .count = 1U,
      };
      data->common.shareds += 1U;
   }

   /* Allocate fs.meta shared register whenever ISP feedback, meta flags,
    * gl_FragCoord/VARYING_BIT_POS, or sample queries read fs_is_single_sampled_meta.
    */
   if (!data->fs.uses.no_isp_feedback ||
       data->fs.meta_present.color_write_enable ||
       pvr_volcanic_nir_uses_fs_meta(nir) ||
       (nir->info.inputs_read & VARYING_BIT_POS) ||
       BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_FRAG_COORD) ||
       BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_POS) ||
       BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN)) {
      data->fs.meta = (pco_range){
         .start = data->common.shareds,
         .count = 1U,
      };
      data->common.shareds += 1U;
   }

   pvr_volcanic_setup_descriptors(data, nir->info.stage, layout);
   pvr_volcanic_setup_fs_sg_shmem(data);
   pvr_volcanic_alloc_shader_constants(data, nir->info.stage);
   pipeline->graphics.fs_view_index = pvr_volcanic_alloc_view_index(data, nir);
}

static uint8_t pvr_volcanic_fs_color_output_mask(const nir_shader *nir)
{
   uint8_t mask = 0U;
   if (!nir)
      return 0U;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;
            const unsigned loc = nir_intrinsic_io_semantics(intr).location;
            if (loc >= FRAG_RESULT_DATA0 &&
                loc < FRAG_RESULT_DATA0 + PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
               mask |= BITFIELD_BIT(loc - FRAG_RESULT_DATA0);
         }
      }
   }
   return mask;
}

static uint8_t pvr_volcanic_map_color_write_mask(
   const struct pvr_volcanic_pipeline *pipeline,
   uint8_t loc_mask)
{
   const uint32_t rt_count = MIN2(pipeline->graphics.color_attachment_count,
                                  PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
   uint8_t att_mask = 0U;
   for (uint32_t a = 0U; a < rt_count; a++) {
      const uint8_t loc_idx = pipeline->graphics.color_attachment_locations[a];
      if (loc_idx < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS &&
          (loc_mask & BITFIELD_BIT(loc_idx)))
         att_mask |= BITFIELD_BIT(a);
   }
   return att_mask;
}

static bool pvr_fs_comp_may_be_undef(const nir_def *def, unsigned comp,
                                     unsigned depth)
{
   if (!def || comp >= def->num_components || depth > 8U)
      return true;
   const nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_phi: {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src (psrc, phi) {
         if (pvr_fs_comp_may_be_undef(psrc->src.ssa, comp, depth + 1U))
            return true;
      }
      return false;
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov) {
         return pvr_fs_comp_may_be_undef(alu->src[0].src.ssa,
                                         alu->src[0].swizzle[comp], depth + 1U);
      }
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 ||
          alu->op == nir_op_vec4) {
         if (comp >= nir_op_infos[alu->op].num_inputs)
            return true;
         return pvr_fs_comp_may_be_undef(alu->src[comp].src.ssa,
                                         alu->src[comp].swizzle[0], depth + 1U);
      }
      if (alu->op == nir_op_bcsel) {
         return pvr_fs_comp_may_be_undef(alu->src[1].src.ssa,
                                         alu->src[1].swizzle[comp], depth + 1U) ||
                pvr_fs_comp_may_be_undef(alu->src[2].src.ssa,
                                         alu->src[2].swizzle[comp], depth + 1U);
      }
      return false;
   }
   default:
      return false;
   }
}

static void pvr_fs_analyze_cf_list(
   const struct exec_list *cf_list,
   unsigned depth,
   uint8_t comp_masks_out[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS])
{
   memset(comp_masks_out, 0, PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
   if (depth > 4U)
      return;

   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         uint8_t then_masks[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         uint8_t else_masks[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         pvr_fs_analyze_cf_list(&nif->then_list, depth + 1U, then_masks);
         pvr_fs_analyze_cf_list(&nif->else_list, depth + 1U, else_masks);
         for (unsigned s = 0U; s < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; s++)
            comp_masks_out[s] |= (uint8_t)(then_masks[s] & else_masks[s]);
         continue;
      }
      if (node->type != nir_cf_node_block)
         continue;
      const nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         unsigned slot = ~0U;
         unsigned base_comp = 0U;
         const nir_def *src_def = NULL;
         if (intr->intrinsic == nir_intrinsic_store_output) {
            if (!nir_src_is_const(intr->src[1]) ||
                nir_src_as_uint(intr->src[1]) != 0U ||
                nir_intrinsic_io_semantics(intr).dual_source_blend_index != 0U)
               continue;
            const unsigned loc = nir_intrinsic_io_semantics(intr).location;
            if (loc >= FRAG_RESULT_DATA0 &&
                loc < FRAG_RESULT_DATA0 + PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS) {
               slot = loc - FRAG_RESULT_DATA0;
               base_comp = nir_intrinsic_component(intr);
               src_def = intr->src[0].ssa;
            }
         } else if (intr->intrinsic == nir_intrinsic_store_deref) {
            const nir_variable *var = nir_intrinsic_get_var(intr, 0);
            const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (var && deref && deref->deref_type == nir_deref_type_var &&
                var->data.mode == nir_var_shader_out &&
                var->data.index == 0U &&
                var->data.location >= FRAG_RESULT_DATA0 &&
                var->data.location < FRAG_RESULT_DATA0 + PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS) {
               slot = var->data.location - FRAG_RESULT_DATA0;
               base_comp = 0U;
               src_def = intr->src[1].ssa;
            }
         }
         if (slot >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS || !src_def)
            continue;
         const unsigned wm = nir_intrinsic_write_mask(intr);
         for (unsigned c = 0U; c < 4U; c++) {
            if (!(wm & BITFIELD_BIT(c)) || base_comp + c >= 4U)
               continue;
            if (!pvr_fs_comp_may_be_undef(src_def, c, 0U))
               comp_masks_out[slot] |= (uint8_t)BITFIELD_BIT(base_comp + c);
         }
      }
   }
}

static bool pvr_volcanic_fs_analyze_uncond_color_and_discard(
   const nir_shader *nir,
   uint8_t comp_masks_out[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS])
{
   memset(comp_masks_out, 0, PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
   if (!nir)
      return true;

   bool has_discard_or_mask = nir->info.fs.uses_discard;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_jump) {
               const nir_jump_type jt = nir_instr_as_jump(instr)->type;
               if (jt == nir_jump_return || jt == nir_jump_halt)
                  has_discard_or_mask = true;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
               has_discard_or_mask = true;
               break;
            case nir_intrinsic_store_output:
               if (nir_intrinsic_io_semantics(intr).location ==
                   FRAG_RESULT_SAMPLE_MASK)
                  has_discard_or_mask = true;
               break;
            case nir_intrinsic_store_deref: {
               const nir_variable *var =
                  nir_intrinsic_get_var(intr, 0);
               if (var && var->data.mode == nir_var_shader_out &&
                   var->data.location == FRAG_RESULT_SAMPLE_MASK)
                  has_discard_or_mask = true;
               break;
            }
            default:
               break;
            }
         }
      }
   }
   if (has_discard_or_mask)
      return true;

   const nir_function_impl *entry = nir_shader_get_entrypoint((nir_shader *)nir);
   if (!entry)
      return true;

   pvr_fs_analyze_cf_list(&entry->body, 0U, comp_masks_out);
   return false;
}

static uint8_t pvr_volcanic_finish_fs_uncond_color_mask(
   const struct pvr_volcanic_pipeline *pipeline,
   const uint8_t comp_masks[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS])
{
   if (pipeline->graphics.fs_has_discard_or_mask ||
       pipeline->graphics.alpha_to_coverage ||
       pipeline->graphics.fs_cb_dyn_unsafe ||
       !pipeline->graphics.fs_cb_opaque_full_mask)
      return 0U;

   const uint32_t rt_count = MIN2(pipeline->graphics.color_attachment_count,
                                  PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
   uint8_t mask = 0U;
   for (uint32_t a = 0U; a < rt_count; a++) {
      if (!(pipeline->graphics.fs_cb_opaque_full_mask & BITFIELD_BIT(a)))
         continue;
      const VkFormat fmt = pipeline->graphics.color_formats[a];
      if (fmt == VK_FORMAT_UNDEFINED)
         continue;
      const uint8_t loc_idx = pipeline->graphics.color_attachment_locations[a];
      if (loc_idx >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
         continue;
      const uint32_t fmt_mask = pvr_volcanic_format_color_write_mask(fmt);
      if ((comp_masks[loc_idx] & fmt_mask) == fmt_mask)
         mask |= (uint8_t)BITFIELD_BIT(a);
   }
   return mask;
}

static uint8_t pvr_volcanic_compute_fs_uncond_color_mask(
   const struct pvr_volcanic_pipeline *pipeline,
   const nir_shader *fs_nir,
   bool has_discard_or_mask)
{
   if (has_discard_or_mask || pipeline->graphics.fs_cb_dyn_unsafe ||
       !pipeline->graphics.fs_cb_opaque_full_mask)
      return 0U;

   uint8_t comp_masks[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   if (pvr_volcanic_fs_analyze_uncond_color_and_discard(fs_nir, comp_masks))
      return 0U;

   return pvr_volcanic_finish_fs_uncond_color_mask(pipeline, comp_masks);
}

struct pvr_vs_eval_memo_entry {
   const nir_def *def;
   uint8_t comp;
   uint8_t bit_size;
   uint32_t val;
};

struct pvr_vs_eval_ctx {
   const nir_shader *nir;
   uint32_t vid;
   uint32_t count;
   struct pvr_vs_eval_memo_entry entries[256];
};

static bool pvr_vs_bits_to_f32(uint32_t bits, float *out)
{
   memcpy(out, &bits, sizeof(*out));
   return isfinite(*out);
}

static uint32_t pvr_vs_f32_to_bits(float val)
{
   uint32_t bits;
   memcpy(&bits, &val, sizeof(bits));
   return bits;
}

static bool pvr_vs_eval_scalar(const nir_def *def,
                               unsigned comp,
                               struct pvr_vs_eval_ctx *ctx,
                               unsigned depth,
                               uint32_t *val_out,
                               uint8_t *bs_out)
{
   if (!def || comp >= def->num_components || depth > 24U)
      return false;
   const uint8_t bs = def->bit_size;
   if (bs != 1U && bs != 32U)
      return false;

   for (uint32_t i = 0U; i < ctx->count; i++) {
      if (ctx->entries[i].def == def && ctx->entries[i].comp == comp) {
         *val_out = ctx->entries[i].val;
         *bs_out = ctx->entries[i].bit_size;
         return true;
      }
   }

   uint32_t res = 0U;
   const nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const: {
      const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      res = (bs == 1U) ? (lc->value[comp].b ? 1U : 0U) : lc->value[comp].u32;
      break;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if ((intr->intrinsic == nir_intrinsic_load_vertex_id ||
           intr->intrinsic == nir_intrinsic_load_vertex_id_zero_base) &&
          bs == 32U && comp == 0U) {
         res = ctx->vid;
         break;
      }
      if ((intr->intrinsic == nir_intrinsic_load_base_vertex ||
           intr->intrinsic == nir_intrinsic_load_first_vertex ||
           intr->intrinsic == nir_intrinsic_load_instance_id ||
           intr->intrinsic == nir_intrinsic_load_base_instance) &&
          bs == 32U && comp == 0U) {
         /* Draw-time guard strictly requires !indexed, first_vertex == 0,
          * instance_count == 1, and first_instance == 0.
          */
         res = 0U;
         break;
      }
      if (intr->intrinsic == nir_intrinsic_load_constant &&
          bs == 32U && ctx->nir && ctx->nir->constant_data &&
          nir_src_is_const(intr->src[0])) {
         const uint64_t off =
            (uint64_t)nir_intrinsic_base(intr) +
            (uint64_t)nir_src_as_uint(intr->src[0]) +
            (uint64_t)comp * 4ULL;
         if (off + 4ULL > ctx->nir->constant_data_size)
            return false;
         memcpy(&res, (const uint8_t *)ctx->nir->constant_data + off, 4U);
         break;
      }
      return false;
   }
   case nir_instr_type_phi: {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_block *block = instr->block;
      if (!block ||
          util_dynarray_num_elements(&block->predecessors, nir_block *) != 2U)
         return false;
      nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
      if (!prev || prev->type != nir_cf_node_if)
         return false;
      nir_if *nif = nir_cf_node_as_if(prev);
      uint32_t cond = 0U;
      uint8_t cbs = 0U;
      if (!pvr_vs_eval_scalar(nif->condition.ssa, 0U, ctx, depth + 1U,
                              &cond, &cbs) ||
          cbs != 1U)
         return false;
      const nir_block *chosen_pred =
         (cond & 1U) ? nir_if_last_then_block(nif)
                     : nir_if_last_else_block(nif);
      const nir_def *chosen_def = NULL;
      nir_foreach_phi_src (psrc, phi) {
         if (psrc->pred == chosen_pred) {
            chosen_def = psrc->src.ssa;
            break;
         }
      }
      if (!chosen_def)
         return false;
      uint8_t pbs = 0U;
      if (!pvr_vs_eval_scalar(chosen_def, comp, ctx, depth + 1U, &res, &pbs) ||
          pbs != bs)
         return false;
      break;
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 ||
          alu->op == nir_op_vec4) {
         if (comp >= nsrc)
            return false;
         uint8_t sbs = 0U;
         if (!pvr_vs_eval_scalar(alu->src[comp].src.ssa,
                                 alu->src[comp].swizzle[0],
                                 ctx, depth + 1U, &res, &sbs) ||
             sbs != bs)
            return false;
         break;
      }
      if (alu->op == nir_op_mov) {
         uint8_t sbs = 0U;
         if (!pvr_vs_eval_scalar(alu->src[0].src.ssa,
                                 alu->src[0].swizzle[comp],
                                 ctx, depth + 1U, &res, &sbs) ||
             sbs != bs)
            return false;
         break;
      }
      if (alu->op == nir_op_bcsel) {
         uint32_t c = 0U;
         uint8_t cbs = 0U;
         if (!pvr_vs_eval_scalar(alu->src[0].src.ssa,
                                 alu->src[0].swizzle[comp],
                                 ctx, depth + 1U, &c, &cbs) ||
             cbs != 1U)
            return false;
         const unsigned branch = (c & 1U) ? 1U : 2U;
         uint8_t bbs = 0U;
         if (!pvr_vs_eval_scalar(alu->src[branch].src.ssa,
                                 alu->src[branch].swizzle[comp],
                                 ctx, depth + 1U, &res, &bbs) ||
             bbs != bs)
            return false;
         break;
      }
      if (alu->op == nir_op_b32csel) {
         uint32_t c = 0U;
         uint8_t cbs = 0U;
         if (!pvr_vs_eval_scalar(alu->src[0].src.ssa,
                                 alu->src[0].swizzle[comp],
                                 ctx, depth + 1U, &c, &cbs) ||
             cbs != 32U)
            return false;
         const unsigned branch = (c != 0U) ? 1U : 2U;
         uint8_t bbs = 0U;
         if (!pvr_vs_eval_scalar(alu->src[branch].src.ssa,
                                 alu->src[branch].swizzle[comp],
                                 ctx, depth + 1U, &res, &bbs) ||
             bbs != bs)
            return false;
         break;
      }
      if (alu->op == nir_op_fcsel || alu->op == nir_op_fcsel_gt ||
          alu->op == nir_op_fcsel_ge) {
         uint32_t cb = 0U;
         uint8_t cbs = 0U;
         float cf = 0.0f;
         if (!pvr_vs_eval_scalar(alu->src[0].src.ssa,
                                 alu->src[0].swizzle[comp],
                                 ctx, depth + 1U, &cb, &cbs) ||
             cbs != 32U || !pvr_vs_bits_to_f32(cb, &cf))
            return false;
         const bool take = (alu->op == nir_op_fcsel)    ? (cf != 0.0f) :
                           (alu->op == nir_op_fcsel_gt) ? (cf > 0.0f) :
                                                          (cf >= 0.0f);
         const unsigned branch = take ? 1U : 2U;
         uint8_t bbs = 0U;
         if (!pvr_vs_eval_scalar(alu->src[branch].src.ssa,
                                 alu->src[branch].swizzle[comp],
                                 ctx, depth + 1U, &res, &bbs) ||
             bbs != bs)
            return false;
         break;
      }
      if (nsrc == 0U || nsrc > 3U)
         return false;
      uint32_t s[3] = { 0U, 0U, 0U };
      uint8_t sbs[3] = { 0U, 0U, 0U };
      for (unsigned i = 0U; i < nsrc; i++) {
         if (!pvr_vs_eval_scalar(alu->src[i].src.ssa,
                                 alu->src[i].swizzle[comp],
                                 ctx, depth + 1U, &s[i], &sbs[i]))
            return false;
      }
      switch (alu->op) {
      case nir_op_iand: res = (bs == 1U) ? ((s[0] & s[1]) & 1U) : (s[0] & s[1]); break;
      case nir_op_ior:  res = (bs == 1U) ? ((s[0] | s[1]) & 1U) : (s[0] | s[1]); break;
      case nir_op_ixor: res = (bs == 1U) ? ((s[0] ^ s[1]) & 1U) : (s[0] ^ s[1]); break;
      case nir_op_inot: res = (bs == 1U) ? ((~s[0]) & 1U) : (~s[0]); break;
      case nir_op_ishl:
         if (bs != 32U) return false;
         res = s[0] << (s[1] & 31U);
         break;
      case nir_op_ushr:
         if (bs != 32U) return false;
         res = s[0] >> (s[1] & 31U);
         break;
      case nir_op_ishr:
         if (bs != 32U) return false;
         res = (uint32_t)((int32_t)s[0] >> (s[1] & 31U));
         break;
      case nir_op_iadd: if (bs != 32U) return false; res = s[0] + s[1]; break;
      case nir_op_isub: if (bs != 32U) return false; res = s[0] - s[1]; break;
      case nir_op_imul: if (bs != 32U) return false; res = s[0] * s[1]; break;
      case nir_op_ineg: if (bs != 32U) return false; res = 0U - s[0]; break;
      case nir_op_iabs:
         if (bs != 32U || s[0] == 0x80000000U) return false;
         res = ((int32_t)s[0] < 0) ? (0U - s[0]) : s[0];
         break;
      case nir_op_udiv:
         if (bs != 32U || s[1] == 0U) return false;
         res = s[0] / s[1];
         break;
      case nir_op_umod:
         if (bs != 32U || s[1] == 0U) return false;
         res = s[0] % s[1];
         break;
      case nir_op_idiv:
         if (bs != 32U || s[1] == 0U ||
             (s[0] == 0x80000000U && s[1] == 0xffffffffU))
            return false;
         res = (uint32_t)((int32_t)s[0] / (int32_t)s[1]);
         break;
      case nir_op_irem:
         if (bs != 32U || s[1] == 0U ||
             (s[0] == 0x80000000U && s[1] == 0xffffffffU))
            return false;
         res = (uint32_t)((int32_t)s[0] % (int32_t)s[1]);
         break;
      case nir_op_imod: {
         if (bs != 32U || s[1] == 0U ||
             (s[0] == 0x80000000U && s[1] == 0xffffffffU))
            return false;
         int32_t b = (int32_t)s[1];
         int32_t r = (int32_t)s[0] % b;
         if (r != 0 && ((r < 0) != (b < 0)))
            r += b;
         res = (uint32_t)r;
         break;
      }
      case nir_op_umin: if (bs != 32U) return false; res = MIN2(s[0], s[1]); break;
      case nir_op_umax: if (bs != 32U) return false; res = MAX2(s[0], s[1]); break;
      case nir_op_imin:
         if (bs != 32U) return false;
         res = (uint32_t)MIN2((int32_t)s[0], (int32_t)s[1]);
         break;
      case nir_op_imax:
         if (bs != 32U) return false;
         res = (uint32_t)MAX2((int32_t)s[0], (int32_t)s[1]);
         break;
      case nir_op_ubfe:
      case nir_op_ibfe: {
         if (bs != 32U || sbs[0] != 32U || sbs[1] != 32U || sbs[2] != 32U ||
             s[1] >= 32U || s[2] > 32U)
            return false;
         const uint32_t offset = s[1];
         const uint32_t bits = s[2];
         if (bits == 0U) {
            res = 0U;
         } else if (offset == 0U && bits == 32U) {
            res = s[0];
         } else if (offset + bits >= 32U) {
            res = (alu->op == nir_op_ubfe)
                     ? (s[0] >> offset)
                     : (uint32_t)((int32_t)s[0] >> offset);
         } else {
            const uint32_t shift = 32U - bits;
            res = (alu->op == nir_op_ubfe)
                     ? ((s[0] << (shift - offset)) >> shift)
                     : (uint32_t)(((int32_t)(s[0] << (shift - offset))) >> shift);
         }
         break;
      }
      case nir_op_u2u32:
      case nir_op_i2i32:
         if (bs != 32U || sbs[0] != 32U) return false;
         res = s[0];
         break;
      case nir_op_b2b1:
         if (bs != 1U || sbs[0] != 1U) return false;
         res = s[0] & 1U;
         break;
      case nir_op_b2b32:
         if (bs != 32U || sbs[0] != 1U) return false;
         res = (s[0] & 1U) ? ~0U : 0U;
         break;
      case nir_op_ieq:  res = (s[0] == s[1]) ? 1U : 0U; break;
      case nir_op_ine:  res = (s[0] != s[1]) ? 1U : 0U; break;
      case nir_op_ilt:  res = ((int32_t)s[0] < (int32_t)s[1]) ? 1U : 0U; break;
      case nir_op_ige:  res = ((int32_t)s[0] >= (int32_t)s[1]) ? 1U : 0U; break;
      case nir_op_ult:  res = (s[0] < s[1]) ? 1U : 0U; break;
      case nir_op_uge:  res = (s[0] >= s[1]) ? 1U : 0U; break;
      case nir_op_i2f32:
         if (sbs[0] != 32U || bs != 32U) return false;
         res = pvr_vs_f32_to_bits((float)(int32_t)s[0]);
         break;
      case nir_op_u2f32:
         if (sbs[0] != 32U || bs != 32U) return false;
         res = pvr_vs_f32_to_bits((float)s[0]);
         break;
      case nir_op_b2f32:
         if (sbs[0] != 1U || bs != 32U) return false;
         res = pvr_vs_f32_to_bits((s[0] & 1U) ? 1.0f : 0.0f);
         break;
      case nir_op_b2i32:
         if (sbs[0] != 1U || bs != 32U) return false;
         res = s[0] & 1U;
         break;
      case nir_op_b2i1:
         if (sbs[0] != 1U || bs != 1U) return false;
         res = s[0] & 1U;
         break;
      case nir_op_bit_count:
         if (sbs[0] != 32U || bs != 32U) return false;
         res = (uint32_t)__builtin_popcount(s[0]);
         break;
      case nir_op_find_lsb:
         if (sbs[0] != 32U || bs != 32U) return false;
         res = (s[0] == 0U) ? ~0U : (uint32_t)__builtin_ctz(s[0]);
         break;
      case nir_op_ufind_msb:
         if (sbs[0] != 32U || bs != 32U) return false;
         res = (s[0] == 0U) ? ~0U : (uint32_t)(31 - __builtin_clz(s[0]));
         break;
      case nir_op_ifind_msb: {
         if (sbs[0] != 32U || bs != 32U) return false;
         const uint32_t v = ((int32_t)s[0] < 0) ? ~s[0] : s[0];
         res = (v == 0U) ? ~0U : (uint32_t)(31 - __builtin_clz(v));
         break;
      }
      case nir_op_bitfield_reverse:
         if (sbs[0] != 32U || bs != 32U) return false;
         res = util_bitreverse(s[0]);
         break;
      case nir_op_uadd_sat: {
         if (sbs[0] != 32U || sbs[1] != 32U || bs != 32U) return false;
         res = (s[0] > UINT32_MAX - s[1]) ? UINT32_MAX : (s[0] + s[1]);
         break;
      }
      case nir_op_usub_sat: {
         if (sbs[0] != 32U || sbs[1] != 32U || bs != 32U) return false;
         res = (s[0] < s[1]) ? 0U : (s[0] - s[1]);
         break;
      }
      case nir_op_iadd_sat: {
         if (sbs[0] != 32U || sbs[1] != 32U || bs != 32U) return false;
         const int64_t sum = (int64_t)(int32_t)s[0] + (int64_t)(int32_t)s[1];
         if (sum > INT32_MAX)
            res = (uint32_t)INT32_MAX;
         else if (sum < INT32_MIN)
            res = (uint32_t)INT32_MIN;
         else
            res = (uint32_t)(int32_t)sum;
         break;
      }
      case nir_op_isub_sat: {
         if (sbs[0] != 32U || sbs[1] != 32U || bs != 32U) return false;
         const int64_t diff = (int64_t)(int32_t)s[0] - (int64_t)(int32_t)s[1];
         if (diff > INT32_MAX)
            res = (uint32_t)INT32_MAX;
         else if (diff < INT32_MIN)
            res = (uint32_t)INT32_MIN;
         else
            res = (uint32_t)(int32_t)diff;
         break;
      }
      case nir_op_i2i1:
         if (sbs[0] != 32U || bs != 1U) return false;
         res = (s[0] & 1U);
         break;
      case nir_op_f2i32: {
         float f;
         if (sbs[0] != 32U || bs != 32U || !pvr_vs_bits_to_f32(s[0], &f) ||
             f < -2147483648.0f || f >= 2147483648.0f)
            return false;
         res = (uint32_t)(int32_t)f;
         break;
      }
      case nir_op_f2u32: {
         float f;
         if (sbs[0] != 32U || bs != 32U || !pvr_vs_bits_to_f32(s[0], &f) ||
             f < 0.0f || f >= 4294967296.0f)
            return false;
         res = (uint32_t)f;
         break;
      }
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmul:
      case nir_op_fdiv:
      case nir_op_fmin:
      case nir_op_fmax:
      case nir_op_feq:
      case nir_op_fequ:
      case nir_op_fneu:
      case nir_op_flt:
      case nir_op_fltu:
      case nir_op_fge:
      case nir_op_fgeu: {
         float a, b;
         if (sbs[0] != 32U || sbs[1] != 32U ||
             !pvr_vs_bits_to_f32(s[0], &a) || !pvr_vs_bits_to_f32(s[1], &b))
            return false;
         if (alu->op == nir_op_feq || alu->op == nir_op_fequ) {
            res = (a == b) ? 1U : 0U;
            break;
         }
         if (alu->op == nir_op_fneu) { res = (a != b) ? 1U : 0U; break; }
         if (alu->op == nir_op_flt || alu->op == nir_op_fltu) {
            res = (a < b) ? 1U : 0U;
            break;
         }
         if (alu->op == nir_op_fge || alu->op == nir_op_fgeu) {
            res = (a >= b) ? 1U : 0U;
            break;
         }
         float out;
         switch (alu->op) {
         case nir_op_fadd: out = a + b; break;
         case nir_op_fsub: out = a - b; break;
         case nir_op_fmul: out = a * b; break;
         case nir_op_fdiv: if (b == 0.0f) return false; out = a / b; break;
         case nir_op_fmin: out = fminf(a, b); break;
         case nir_op_fmax: out = fmaxf(a, b); break;
         default: return false;
         }
         if (!isfinite(out))
            return false;
         res = pvr_vs_f32_to_bits(out);
         break;
      }
      case nir_op_ffma: {
         float a, b, c;
         if (sbs[0] != 32U || sbs[1] != 32U || sbs[2] != 32U ||
             !pvr_vs_bits_to_f32(s[0], &a) || !pvr_vs_bits_to_f32(s[1], &b) ||
             !pvr_vs_bits_to_f32(s[2], &c))
            return false;
         float out = fmaf(a, b, c);
         if (!isfinite(out))
            return false;
         res = pvr_vs_f32_to_bits(out);
         break;
      }
      case nir_op_fneg: {
         float a;
         if (sbs[0] != 32U || !pvr_vs_bits_to_f32(s[0], &a))
            return false;
         res = pvr_vs_f32_to_bits(-a);
         break;
      }
      case nir_op_fabs: {
         float a;
         if (sbs[0] != 32U || !pvr_vs_bits_to_f32(s[0], &a))
            return false;
         res = pvr_vs_f32_to_bits(fabsf(a));
         break;
      }
      case nir_op_fsat: {
         float a;
         if (sbs[0] != 32U || !pvr_vs_bits_to_f32(s[0], &a))
            return false;
         res = pvr_vs_f32_to_bits(fminf(fmaxf(a, 0.0f), 1.0f));
         break;
      }
      case nir_op_frcp: {
         float a;
         if (sbs[0] != 32U || !pvr_vs_bits_to_f32(s[0], &a) || a == 0.0f)
            return false;
         float out = 1.0f / a;
         if (!isfinite(out))
            return false;
         res = pvr_vs_f32_to_bits(out);
         break;
      }
      case nir_op_ffloor:
      case nir_op_fceil:
      case nir_op_ftrunc:
      case nir_op_fround_even: {
         float a, out;
         if (sbs[0] != 32U || !pvr_vs_bits_to_f32(s[0], &a))
            return false;
         switch (alu->op) {
         case nir_op_ffloor:      out = floorf(a); break;
         case nir_op_fceil:       out = ceilf(a); break;
         case nir_op_ftrunc:      out = truncf(a); break;
         case nir_op_fround_even: out = rintf(a); break;
         default: return false;
         }
         if (!isfinite(out))
            return false;
         res = pvr_vs_f32_to_bits(out);
         break;
      }
      case nir_op_flrp: {
         float a, b, c;
         if (sbs[0] != 32U || sbs[1] != 32U || sbs[2] != 32U ||
             !pvr_vs_bits_to_f32(s[0], &a) || !pvr_vs_bits_to_f32(s[1], &b) ||
             !pvr_vs_bits_to_f32(s[2], &c))
            return false;
         float out = fmaf(c, b - a, a);
         if (!isfinite(out))
            return false;
         res = pvr_vs_f32_to_bits(out);
         break;
      }
      default:
         return false;
      }
      break;
   }
   default:
      return false;
   }

   if (ctx->count >= ARRAY_SIZE(ctx->entries))
      return false;
   ctx->entries[ctx->count++] = (struct pvr_vs_eval_memo_entry){
      .def = def,
      .comp = (uint8_t)comp,
      .bit_size = bs,
      .val = res,
   };
   *val_out = res;
   *bs_out = bs;
   return true;
}

static double pvr_vs_edge_cross(double ax, double ay,
                                double bx, double by,
                                double px, double py)
{
   return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

static bool pvr_vs_poly_covers_ndc_unit_square(const double (*pts)[2],
                                               unsigned npts,
                                               bool *pos_area_out)
{
   static const double corners[4][2] = {
      { -1.0, -1.0 },
      {  1.0, -1.0 },
      {  1.0,  1.0 },
      { -1.0,  1.0 },
   };
   bool have_sign = false;
   bool pos_sign = false;
   for (unsigned i = 0U; i < npts; i++) {
      const unsigned j = (i + 1U) % npts;
      const unsigned k = (i + 2U) % npts;
      const double turn = pvr_vs_edge_cross(pts[i][0], pts[i][1],
                                            pts[j][0], pts[j][1],
                                            pts[k][0], pts[k][1]);
      if (fabs(turn) <= 1e-6 || !isfinite(turn))
         return false;
      const bool cur_pos = turn > 0.0;
      if (!have_sign) {
         have_sign = true;
         pos_sign = cur_pos;
      } else if (cur_pos != pos_sign) {
         return false;
      }
   }

   for (unsigned c = 0U; c < 4U; c++) {
      for (unsigned i = 0U; i < npts; i++) {
         const unsigned j = (i + 1U) % npts;
         const double e = pvr_vs_edge_cross(pts[i][0], pts[i][1],
                                            pts[j][0], pts[j][1],
                                            corners[c][0], corners[c][1]);
         if (pos_sign ? (e < 0.0) : (e > 0.0))
            return false;
      }
   }

   *pos_area_out = pos_sign;
   return true;
}

static bool pvr_vs_pts_equal(const double a[2], const double b[2])
{
   return a[0] == b[0] && a[1] == b[1];
}

static bool pvr_vs_tri_list_quad_covers(const double ndc[6][2], bool *pos_area_out)
{
   const double t0 = pvr_vs_edge_cross(ndc[0][0], ndc[0][1],
                                       ndc[1][0], ndc[1][1],
                                       ndc[2][0], ndc[2][1]);
   const double t1 = pvr_vs_edge_cross(ndc[3][0], ndc[3][1],
                                       ndc[4][0], ndc[4][1],
                                       ndc[5][0], ndc[5][1]);
   if (fabs(t0) <= 1e-6 || fabs(t1) <= 1e-6 || !isfinite(t0) || !isfinite(t1))
      return false;
   const bool pos0 = t0 > 0.0;
   const bool pos1 = t1 > 0.0;
   if (pos0 != pos1)
      return false;

   /* Find the shared diagonal edge (exactly two vertex pairs match). */
   unsigned shared_a[2] = { 0U, 0U };
   unsigned shared_b[2] = { 0U, 0U };
   unsigned shared_count = 0U;
   bool used_a[3] = { false, false, false };
   bool used_b[3] = { false, false, false };
   for (unsigned i = 0U; i < 3U; i++) {
      for (unsigned j = 0U; j < 3U; j++) {
         if (used_b[j])
            continue;
         if (pvr_vs_pts_equal(ndc[i], ndc[3U + j])) {
            if (shared_count >= 2U)
               return false;
            shared_a[shared_count] = i;
            shared_b[shared_count] = 3U + j;
            used_a[i] = true;
            used_b[j] = true;
            shared_count++;
            break;
         }
      }
   }
   if (shared_count != 2U)
      return false;

   unsigned opp_a = 0U, opp_b = 0U;
   for (unsigned i = 0U; i < 3U; i++) {
      if (!used_a[i])
         opp_a = i;
      if (!used_b[i])
         opp_b = 3U + i;
   }

   /* Opposite corners must lie on opposite sides of the shared diagonal so the
    * union forms a non-self-intersecting quad: (s0, opp_a, s1, opp_b).
    */
   const double s0[2] = { ndc[shared_a[0]][0], ndc[shared_a[0]][1] };
   const double s1[2] = { ndc[shared_a[1]][0], ndc[shared_a[1]][1] };
   const double quad[4][2] = {
      { s0[0], s0[1] },
      { ndc[opp_a][0], ndc[opp_a][1] },
      { s1[0], s1[1] },
      { ndc[opp_b][0], ndc[opp_b][1] },
   };
   bool quad_pos = false;
   if (!pvr_vs_poly_covers_ndc_unit_square(quad, 4U, &quad_pos))
      return false;
   *pos_area_out = pos0;
   return true;
}

static uint8_t pvr_volcanic_vs_analyze_fullscreen_cover(const nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_VERTEX)
      return 0U;
   if (nir->info.clip_distance_array_size || nir->info.cull_distance_array_size)
      return 0U;
   /* Point size has no effect on filled triangles (the only topology/mode
    * accepted by pvr_volcanic_try_elide_fullscreen_color_load()).
    */
   const uint64_t bad_outputs =
      VARYING_BIT_VIEWPORT | VARYING_BIT_LAYER |
      VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1;
   if (nir->info.outputs_written & bad_outputs)
      return 0U;
   if (nir->xfb_info && nir->xfb_info->output_count > 0U)
      return 0U;

   const nir_function_impl *entry = nir_shader_get_entrypoint((nir_shader *)nir);
   if (!entry)
      return 0U;

   unsigned total_pos_stores = 0U;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_output &&
                nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS) {
               total_pos_stores++;
            } else if (intr->intrinsic == nir_intrinsic_store_deref) {
               const nir_variable *var = nir_intrinsic_get_var(intr, 0);
               if (var && var->data.mode == nir_var_shader_out &&
                   var->data.location == VARYING_SLOT_POS)
                  total_pos_stores++;
            }
         }
      }
   }
   if (total_pos_stores == 0U || total_pos_stores > 4U)
      return 0U;

   unsigned top_pos_stores = 0U;
   uint8_t pos_written = 0U;
   const nir_def *pos_def[4] = { NULL, NULL, NULL, NULL };
   uint8_t pos_comp[4] = { 0U, 0U, 0U, 0U };

   foreach_list_typed (nir_cf_node, node, node, &entry->body) {
      if (node->type != nir_cf_node_block)
         continue;
      const nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         unsigned base_comp = 0U;
         const nir_def *src_def = NULL;
         if (intr->intrinsic == nir_intrinsic_store_output) {
            if (nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
               continue;
            if (!nir_src_is_const(intr->src[1]) ||
                nir_src_as_uint(intr->src[1]) != 0U)
               return 0U;
            base_comp = nir_intrinsic_component(intr);
            src_def = intr->src[0].ssa;
         } else if (intr->intrinsic == nir_intrinsic_store_deref) {
            const nir_variable *var = nir_intrinsic_get_var(intr, 0);
            if (!var || var->data.mode != nir_var_shader_out ||
                var->data.location != VARYING_SLOT_POS)
               continue;
            const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (!deref || deref->deref_type != nir_deref_type_var)
               return 0U;
            base_comp = 0U;
            src_def = intr->src[1].ssa;
         } else {
            continue;
         }
         top_pos_stores++;
         const unsigned wm = nir_intrinsic_write_mask(intr);
         for (unsigned c = 0U; c < 4U; c++) {
            if (!(wm & BITFIELD_BIT(c)))
               continue;
            const unsigned dst_c = base_comp + c;
            if (dst_c >= 4U || c >= src_def->num_components ||
                (pos_written & BITFIELD_BIT(dst_c)))
               return 0U;
            pos_written |= (uint8_t)BITFIELD_BIT(dst_c);
            pos_def[dst_c] = src_def;
            pos_comp[dst_c] = (uint8_t)c;
         }
      }
   }

   if (top_pos_stores != total_pos_stores || pos_written != 0xfU)
      return 0U;

   double ndc[6][2];
   bool valid[6] = { false, false, false, false, false, false };
   for (uint32_t v = 0U; v < 6U; v++) {
      struct pvr_vs_eval_ctx ctx = { .nir = nir, .vid = v, .count = 0U };
      float xyzw[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      bool ok = true;
      for (unsigned c = 0U; c < 4U; c++) {
         uint32_t bits = 0U;
         uint8_t bs = 0U;
         if (!pvr_vs_eval_scalar(pos_def[c], pos_comp[c], &ctx, 0U, &bits, &bs) ||
             bs != 32U || !pvr_vs_bits_to_f32(bits, &xyzw[c])) {
            ok = false;
            break;
         }
      }
      if (!ok || xyzw[3] <= 0.0f) {
         if (v < 3U)
            return 0U;
         break;
      }
      const double w = (double)xyzw[3];
      const double nz = (double)xyzw[2] / w;
      if (!isfinite(nz) || nz < 0.0 || nz > 1.0) {
         if (v < 3U)
            return 0U;
         break;
      }
      ndc[v][0] = (double)xyzw[0] / w;
      ndc[v][1] = (double)xyzw[1] / w;
      if (!isfinite(ndc[v][0]) || !isfinite(ndc[v][1])) {
         if (v < 3U)
            return 0U;
         break;
      }
      valid[v] = true;
   }

   uint8_t cover = 0U;
   bool pos_area = false;
   if (valid[0] && valid[1] && valid[2] &&
       pvr_vs_poly_covers_ndc_unit_square(ndc, 3U, &pos_area)) {
      cover |= pos_area ? PVR_VOLCANIC_FS_COVER_TRI_POS_AREA
                        : PVR_VOLCANIC_FS_COVER_TRI_NEG_AREA;
   }

   if (valid[0] && valid[1] && valid[2] && valid[3]) {
      /* For TRIANGLE_STRIP (0,1,2) & (2,1,3), boundary loop is (0,1,3,2). */
      const double strip_quad[4][2] = {
         { ndc[0][0], ndc[0][1] },
         { ndc[1][0], ndc[1][1] },
         { ndc[3][0], ndc[3][1] },
         { ndc[2][0], ndc[2][1] },
      };
      if (pvr_vs_poly_covers_ndc_unit_square(strip_quad, 4U, &pos_area)) {
         cover |= pos_area ? PVR_VOLCANIC_FS_COVER_QUAD_POS_AREA
                           : PVR_VOLCANIC_FS_COVER_QUAD_NEG_AREA;
      }
      /* For TRIANGLE_FAN (0,1,2) & (0,2,3), boundary loop is (0,1,2,3). */
      if (pvr_vs_poly_covers_ndc_unit_square(ndc, 4U, &pos_area)) {
         cover |= pos_area ? PVR_VOLCANIC_FS_COVER_QUAD_FAN_POS_AREA
                           : PVR_VOLCANIC_FS_COVER_QUAD_FAN_NEG_AREA;
      }
   }

   if (valid[0] && valid[1] && valid[2] &&
       valid[3] && valid[4] && valid[5] &&
       pvr_vs_tri_list_quad_covers(ndc, &pos_area)) {
      cover |= pos_area ? PVR_VOLCANIC_FS_COVER_QUAD_LIST_POS_AREA
                        : PVR_VOLCANIC_FS_COVER_QUAD_LIST_NEG_AREA;
   }
   return cover;
}

static uint32_t pvr_volcanic_count_nir_instrs(const nir_shader *nir)
{
   uint32_t count = 0U;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            (void)instr;
            count++;
         }
      }
   }

   return count;
}

struct pvr_ubo_sh_cand {
   uint16_t set;
   uint16_t binding;
   uint16_t start_dw;
   uint16_t end_dw;
   uint32_t weight;
   uint32_t loads;
};

static int cmp_ubo_sh_cand_pos(const void *a, const void *b)
{
   const struct pvr_ubo_sh_cand *ca = a;
   const struct pvr_ubo_sh_cand *cb = b;
   if (ca->set != cb->set)
      return (int)ca->set - (int)cb->set;
   if (ca->binding != cb->binding)
      return (int)ca->binding - (int)cb->binding;
   if (ca->start_dw != cb->start_dw)
      return (int)ca->start_dw - (int)cb->start_dw;
   return (int)ca->end_dw - (int)cb->end_dw;
}

static int cmp_ubo_sh_cand_score(const void *a, const void *b)
{
   const struct pvr_ubo_sh_cand *ca = a;
   const struct pvr_ubo_sh_cand *cb = b;
   /* Each span consumes a burst even for a scalar. Charge one vec4 of
    * fixed overhead so isolated scalars don't crowd out longer runs.
    */
   const uint64_t dw_a = ca->end_dw - ca->start_dw + 4U;
   const uint64_t dw_b = cb->end_dw - cb->start_dw + 4U;
   const uint64_t sa = (uint64_t)ca->weight * dw_b;
   const uint64_t sb = (uint64_t)cb->weight * dw_a;
   if (sa != sb)
      return sa > sb ? -1 : 1;
   if (ca->weight != cb->weight)
      return ca->weight > cb->weight ? -1 : 1;
   return cmp_ubo_sh_cand_pos(a, b);
}

/* Tell the command buffer which descriptors to load, and where to. */
static void pvr_volcanic_list_shared_descriptors(const pco_data *data, pco_gfx_ubo_sh *gfx)
{
   gfx->desc_count = 0;
   for (unsigned s = 0; s < ARRAY_SIZE(data->common.desc_sets); s++) {
      const pco_descriptor_set_data *ds = &data->common.desc_sets[s];
      if (!ds->used || ds->in_memory)
         continue;

      for (unsigned b = 0; b < ds->binding_count; b++) {
         const pco_binding_data *binding = &ds->bindings[b];
         if (!binding->used || binding->offset == ~0U)
            continue;
         assert(gfx->desc_count < ARRAY_SIZE(gfx->descs));
         gfx->descs[gfx->desc_count++] = (pco_desc_sh){
            .set = s,
            .binding = b,
            .sh_start = binding->range.start,
            .dwords = binding->range.stride,
         };
      }
   }
}

static void pvr_volcanic_setup_ubo_sh_spans(pco_data *data,
                                             nir_shader *nir,
                                             struct vk_pipeline_layout *layout,
                                             pco_gfx_ubo_sh *gfx)
{
   pco_ubo_sh_span *spans = gfx ? gfx->spans : data->cs.ubo_sh_spans;
   unsigned *count = gfx ? &gfx->count : &data->cs.ubo_sh_span_count;
   *count = 0;
   data->volcanic.gfx_ubo_sh = gfx;
   if (gfx)
      pvr_volcanic_list_shared_descriptors(data, gfx);
   if (!gfx)
      data->cs.usc_base_shareds = data->common.shareds;

   if (!layout)
      return;

   unsigned max_ubo_sh_end = 512U - PCO_VOLCANIC_CONST_POOL_HEADROOM;
   if (gfx && data->common.uses.preamble) {
      /* Reserve trailing const-pool headroom below the graphics SH tier
       * ceilings so preamble + UBO-SH + const_pool do not cross 416/448.
       */
      const unsigned reserve =
         PCO_VOLCANIC_CONST_POOL_HEADROOM +
         MIN2(pco_volcanic_alu_const_reserve(nir), 16U);
      const unsigned fast_cap = PVR_VOLCANIC_FAST_DRAW_SHAREDS - reserve;
      const unsigned max_cap = PVR_VOLCANIC_MAX_DRAW_SHAREDS - reserve;
      if (data->common.shareds <= fast_cap)
         max_ubo_sh_end = fast_cap;
      else if (data->common.shareds <= max_cap)
         max_ubo_sh_end = max_cap;
   }
   if (data->common.shareds >= max_ubo_sh_end)
      return;

   /* Reserve base SH and worst-case constant pool chunks before selecting
    * UBO spans (+1 slack if spill/gs_params crosses a 64-dword step).
    */
   const unsigned base_bursts = DIV_ROUND_UP(MAX2(data->common.shareds, 8U), 64U);
   const unsigned const_pool_bursts =
      DIV_ROUND_UP(PCO_VOLCANIC_MAX_CONST_POOL, 64U);
   /* An indirect dispatch can split one base burst into a prefix, the
    * argument buffer's NumWorkgroups and a suffix.
    */
   const unsigned grid_bursts =
      !gfx && data->common.sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].count ? 2 : 0;
   const unsigned reserved_bursts = base_bursts + grid_bursts + const_pool_bursts + 1U;
   if (reserved_bursts + 2U > PVR_VOLCANIC_MAX_DOUTD_BURSTS)
      return;
   /* Graphics copies the base and zero-filled gaps as contiguous runs. */
   const unsigned max_spans = gfx ? ARRAY_SIZE(gfx->spans) :
                                    ARRAY_SIZE(data->cs.ubo_sh_spans);
   unsigned bursts_left = PVR_VOLCANIC_MAX_DOUTD_BURSTS - reserved_bursts;

   struct pvr_ubo_sh_cand cands[512];
   unsigned cand_count = 0U;
   unsigned requested_dw = 0U;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         unsigned weight = 1U;
         for (nir_cf_node *n = block->cf_node.parent; n != NULL; n = n->parent) {
            if (n->type == nir_cf_node_loop) {
               weight = 8U;
               break;
            }
         }
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!pco_is_ubo_sh_load(&data->common, intr->intrinsic) ||
                !nir_src_is_const(intr->src[0]) ||
                !nir_src_is_const(intr->src[1]) ||
                intr->def.bit_size != 32U ||
                intr->def.num_components > 16U)
               continue;

            const uint32_t packed_desc = nir_src_comp_as_uint(intr->src[0], 0);
            const uint32_t elem = nir_src_comp_as_uint(intr->src[0], 1);
            if (elem != 0U)
               continue;

            const unsigned set = packed_desc & 0xffffU;
            const unsigned binding = packed_desc >> 16;
            if (set >= layout->set_count || !layout->set_layouts[set])
               continue;
            const pco_descriptor_set_data *ds = &data->common.desc_sets[set];
            if (binding >= ds->binding_count || !ds->bindings ||
                (ds->in_memory && (gfx || ds->bindings[binding].offset != ~0U)) ||
                !ds->bindings[binding].ubo_sh_eligible ||
                (gfx && ds->bindings[binding].range.start + 4U > data->common.shareds))
               continue;

            const uint32_t byte_off = nir_src_as_uint(intr->src[1]);
            if (byte_off & 3U)
               continue;
            const uint32_t dw_off = byte_off >> 2;
            const uint32_t end_dw = dw_off + intr->def.num_components;
            if (end_dw > 16384U)
               continue;

            if (cand_count >= ARRAY_SIZE(cands))
               break;
            requested_dw += intr->def.num_components;
            cands[cand_count++] = (struct pvr_ubo_sh_cand){
               .set = (uint16_t)set,
               .binding = (uint16_t)binding,
               .start_dw = (uint16_t)dw_off,
               .end_dw = (uint16_t)end_dw,
               .weight = weight * intr->def.num_components,
               .loads = weight,
            };
         }
         if (cand_count >= ARRAY_SIZE(cands))
            break;
      }
      if (cand_count >= ARRAY_SIZE(cands))
         break;
   }

   if (cand_count == 0U)
      return;

   if (!gfx)
      max_ubo_sh_end -= pco_volcanic_alu_const_reserve(nir);

   qsort(cands, cand_count, sizeof(cands[0]), cmp_ubo_sh_cand_pos);

   /* On register-heavy hybrid loops the same SH budget also feeds the
    * constant pool. Don't spend a whole vec4 of it on a gap: bridge only
    * single-word holes (e.g. padded vec3s) and let the existing burst and
    * density checks select the runs. Other stages start with the old layout
    * and only try alternative merge profiles when a span is dropped.
    */
   const bool tight = !gfx && data->cs.global_shmem && data->cs.local_shmem &&
                      data->volcanic.loop_pressure &&
                      data->common.shareds + requested_dw > max_ubo_sh_end;
   const unsigned base_shareds = data->common.shareds;
   const unsigned orig_bursts_left = bursts_left;
   const struct {
      uint8_t gap;
      uint8_t max_len;
   } profiles[] = {
      { tight ? 1U : 4U, 64U },
      { 2U, 64U },
      { 1U, 64U },
      { 0U, 64U },
      { 8U, 128U },
   };

place_spans:
   {
      struct pvr_ubo_sh_cand merged_cands[512];
      pco_ubo_sh_span best_spans[PCO_VOLCANIC_MAX_UBO_SH_SPANS];
      unsigned best_count = 0U;
      unsigned best_shareds = base_shareds;
      uint64_t best_weight = 0ULL;
      uint64_t best_loads = 0ULL;
      uint64_t base_loads = 0ULL;
      bool have_best = false;

      for (unsigned p = 0U; p < ARRAY_SIZE(profiles); p++) {
         const unsigned gap = profiles[p].gap;
         const unsigned max_len = profiles[p].max_len;
         unsigned merged = 0U;
         for (unsigned i = 0U; i < cand_count; i++) {
            struct pvr_ubo_sh_cand c = cands[i];
            if (merged > 0U &&
                merged_cands[merged - 1U].set == c.set &&
                merged_cands[merged - 1U].binding == c.binding &&
                c.start_dw <= merged_cands[merged - 1U].end_dw + gap &&
                MAX2(merged_cands[merged - 1U].end_dw, c.end_dw) -
                      merged_cands[merged - 1U].start_dw <= max_len) {
               merged_cands[merged - 1U].end_dw =
                  MAX2(merged_cands[merged - 1U].end_dw, c.end_dw);
               merged_cands[merged - 1U].weight += c.weight;
               merged_cands[merged - 1U].loads += c.loads;
            } else {
               merged_cands[merged++] = c;
            }
         }

         qsort(merged_cands, merged, sizeof(merged_cands[0]),
               cmp_ubo_sh_cand_score);

         pco_ubo_sh_span cur_spans[PCO_VOLCANIC_MAX_UBO_SH_SPANS];
         unsigned cur_count = 0U;
         unsigned cur_shareds = base_shareds;
         unsigned cur_bursts_left = orig_bursts_left;
         uint64_t cur_weight = 0ULL;
         uint64_t cur_loads = 0ULL;
         bool dropped = false;
         for (unsigned i = 0U; i < merged; i++) {
            unsigned dw = merged_cands[i].end_dw - merged_cands[i].start_dw;
            if (cur_count >= max_spans) {
               dropped = true;
               continue;
            }
            if (cur_shareds + dw > max_ubo_sh_end) {
               if (gfx && data->common.uses.preamble &&
                   cur_shareds < max_ubo_sh_end) {
                  dw = max_ubo_sh_end - cur_shareds;
                  dropped = true;
               } else {
                  dropped = true;
                  continue;
               }
            }
            const pco_descriptor_set_data *ds =
               &data->common.desc_sets[merged_cands[i].set];
            const pco_ubo_sh_span span = {
               .desc_sh = ds->bindings[merged_cands[i].binding].range.start,
               .set = merged_cands[i].set,
               .binding = merged_cands[i].binding,
               .ubo_dword_offset = merged_cands[i].start_dw,
               .dword_count = (uint16_t)dw,
               .sh_start = (uint16_t)cur_shareds,
            };
            if (!gfx) {
               const unsigned bursts =
                  pvr_volcanic_ubo_span_bursts(cur_spans, cur_count, &span);
               if (bursts > cur_bursts_left) {
                  dropped = true;
                  continue;
               }
               cur_bursts_left -= bursts;
            }
            cur_spans[cur_count++] = span;
            cur_shareds += dw;
            cur_weight += merged_cands[i].weight;
            cur_loads += merged_cands[i].loads;
         }

         if (p == 0U)
            base_loads = cur_loads;
         if (p == 0U && !dropped) {
            memcpy(best_spans, cur_spans, cur_count * sizeof(cur_spans[0]));
            best_count = cur_count;
            best_shareds = cur_shareds;
            have_best = true;
            break;
         }

         /* Avoid letting an alternative profile push a draw stage across
          * FAST_DRAW_SHAREDS, or drop promoted load count (which can trade
          * away DMA-BR eliminations for extra bytes inside fewer vector loads).
          */
         const bool cur_cross =
            gfx && base_shareds <= PVR_VOLCANIC_FAST_DRAW_SHAREDS &&
            cur_shareds > PVR_VOLCANIC_FAST_DRAW_SHAREDS &&
            max_ubo_sh_end > PVR_VOLCANIC_FAST_DRAW_SHAREDS;
         if (p > 0U && (cur_cross || cur_loads < base_loads))
            continue;

         bool better = !have_best;
         if (!better) {
            if (cur_weight != best_weight)
               better = cur_weight > best_weight;
            else if (cur_loads != best_loads)
               better = cur_loads > best_loads;
            else if (cur_count != best_count)
               better = cur_count < best_count;
            else
               better = cur_shareds < best_shareds;
         }
         if (better) {
            memcpy(best_spans, cur_spans, cur_count * sizeof(cur_spans[0]));
            best_count = cur_count;
            best_shareds = cur_shareds;
            best_weight = cur_weight;
            best_loads = cur_loads;
            have_best = true;
         }
      }

      memcpy(spans, best_spans, best_count * sizeof(best_spans[0]));
      *count = best_count;
      data->common.shareds = best_shareds;
   }

   if (nir->info.stage == MESA_SHADER_VERTEX ||
       nir->info.stage == MESA_SHADER_FRAGMENT) {
      unsigned trim_limit = 0U;
      if (pvr_volcanic_draw_should_trim_ubo_sh(base_shareds, data->common.shareds)) {
         trim_limit = PVR_VOLCANIC_FAST_DRAW_SHAREDS;
      } else if (data->common.shareds > PVR_VOLCANIC_MAX_DRAW_SHAREDS &&
                 pvr_volcanic_draw_desc_promoted(data)) {
         /* Keep promoted descriptors in SH by trimming UBO copies instead of
          * letting them overflow PVR_VOLCANIC_MAX_DRAW_SHAREDS and demote the
          * whole stage back to in-memory descriptors.
          */
         if (base_shareds <= PVR_VOLCANIC_FAST_DRAW_SHAREDS)
            trim_limit = PVR_VOLCANIC_FAST_DRAW_SHAREDS;
         else if (base_shareds <= PVR_VOLCANIC_MAX_DRAW_SHAREDS)
            trim_limit = PVR_VOLCANIC_MAX_DRAW_SHAREDS;
      }
      if (trim_limit && trim_limit < max_ubo_sh_end) {
         max_ubo_sh_end = trim_limit;
         data->common.shareds = base_shareds;
         *count = 0;
         goto place_spans;
      }
   }
}

static pco_shader *pvr_volcanic_compile_compute_pass(
   pco_ctx *ctx,
   const struct pvr_device_info *dev_info,
   nir_shader *nir,
   pco_data data,
   struct vk_pipeline_layout *layout,
   void *mem_ctx)
{
   pco_data base_data = data;

   pvr_volcanic_setup_compute_data(dev_info, &data, nir, layout);
   pvr_volcanic_setup_scratch(&data);
   pvr_volcanic_alloc_shader_constants(&data, nir->info.stage);
   pvr_volcanic_setup_ubo_sh_spans(&data, nir, layout, NULL);
   pco_shader *shader = pco_trans_nir(ctx, nir, &data, mem_ctx);
   if (shader) {
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      if (pco_shader_encode_status(shader) != PCO_ENCODE_STATUS_OK &&
          pco_shader_data(shader)->common.spill_info.count == 0U) {
         /* Compact 8-SH compute pipelines omit spill_info; retry once with
          * non-compact spill_info reserved if RA required spilling.
          */
         pco_data retry_data = base_data;
         retry_data.common.spill_info.count = 3U;
         pvr_volcanic_setup_compute_data(dev_info, &retry_data, nir, layout);
         pvr_volcanic_setup_scratch(&retry_data);
         pvr_volcanic_alloc_shader_constants(&retry_data, nir->info.stage);
         pvr_volcanic_setup_ubo_sh_spans(&retry_data, nir, layout, NULL);
         pco_shader *retry_shader = pco_trans_nir(ctx, nir, &retry_data, mem_ctx);
         if (retry_shader) {
            pco_process_ir(ctx, retry_shader);
            pco_encode_ir(ctx, retry_shader);
            if (pco_shader_encode_status(retry_shader) == PCO_ENCODE_STATUS_OK) {
               ralloc_free(shader);
               return retry_shader;
            }
            ralloc_free(retry_shader);
         }
      }
   }
   return shader;
}

/* Reject a sample-scheduled (or WAR-pinned) candidate when it keeps the exact
 * same spill count, scratch count, temps-only occupancy bucket, and
 * temps+vtxins occupancy bucket as the baseline while emitting strictly more
 * CTRL.NOP instructions (wait-fence or D0-drain stalls). Higher-occupancy,
 * lower-spill, or lower-scratch candidates are never rejected by this check.
 */
static bool
pvr_volcanic_accept_sample_schedule_tight(const pco_data *baseline,
                                          const pco_data *candidate)
{
   if (!pco_volcanic_accept_vs_sample_schedule(baseline, candidate))
      return false;
   if (candidate->common.spilled_temps == baseline->common.spilled_temps &&
       candidate->common.scratch == baseline->common.scratch &&
       pco_volcanic_compute_occ_bucket(candidate->common.temps) ==
          pco_volcanic_compute_occ_bucket(baseline->common.temps) &&
       pco_volcanic_compute_occ_bucket(candidate->common.temps +
                                       candidate->common.vtxins) ==
          pco_volcanic_compute_occ_bucket(baseline->common.temps +
                                          baseline->common.vtxins) &&
       candidate->volcanic.ctrl_nops > baseline->volcanic.ctrl_nops)
      return false;
   return true;
}

/* Derive a Tier 2 (SSA-only) sample-batching temp_limit when unbatched fits
 * inside a tighter >=32-temp occupancy bucket than batched. Check both the
 * temps-only bucket and the combined temps+vtxins bucket so a shader that sits
 * in the same temps bucket (e.g. T=64 vs T=61) but crosses a temps+vtxins
 * cliff (e.g. 64+1=65 -> 72 vs 61+1=62 -> 64) still receives a tight limit.
 */
static unsigned
pvr_volcanic_sample_tier2_temp_limit(const pco_data *unbatched,
                                     const pco_data *batched)
{
   unsigned limit = 0U;
   const unsigned tgt =
      pco_volcanic_next_occ_cliff_limit(batched->common.temps);
   if (tgt >= 32U && unbatched->common.temps <= tgt)
      limit = tgt;

   const unsigned base_total =
      unbatched->common.temps + unbatched->common.vtxins;
   const unsigned bat_total =
      batched->common.temps + batched->common.vtxins;
   if (pco_volcanic_compute_occ_bucket(bat_total) <
       pco_volcanic_compute_occ_bucket(base_total)) {
      const unsigned tv_ceil = ALIGN_POT(MAX2(base_total, 1U), 8U);
      if (tv_ceil > batched->common.vtxins) {
         const unsigned tv_tgt = tv_ceil - batched->common.vtxins;
         if (tv_tgt >= 32U && unbatched->common.temps <= tv_tgt)
            limit = limit ? MIN2(limit, tv_tgt) : tv_tgt;
      }
   }
   return limit;
}

static bool
pvr_volcanic_preamble_debug_enabled(void)
{
   static const struct debug_control opts[] = {
      { "preamble", 1U },
      { NULL, 0U },
   };
   const char *env = getenv("PCO_DEBUG");
   return env && (parse_debug_string(env, opts) & 1U);
}

static pco_shader *pvr_volcanic_compile_compute_ex(pco_ctx *ctx,
                                                  const struct pvr_device_info *dev_info,
                                                  nir_shader *nir,
                                                  pco_data data,
                                                  struct vk_pipeline_layout *layout,
                                                  bool skip_sample_fallback,
                                                  void *mem_ctx)
{
   /* Reserve sh0..sh7 (sh4..sh7 = fixed WGID spill layout) before
    * pco_postprocess_nir() runs pco_nir_opt_preamble(), because
    * pvr_volcanic_setup_compute_data() has not run yet. Also leave
    * pre-allocated synthetic compute preamble ranges (e.g. tess/GS
    * gs_params_va ABI) untouched while keeping nir->info.internal = false
    * so pco_nir_compute_instance_check() still runs.
    */
   uint32_t saved_prealloc_shareds = 0U;
   bool restored_prealloc_guard = false;
   if (unlikely(pvr_volcanic_preamble_debug_enabled()) && !nir->info.internal) {
      const uint32_t pre_start = data.common.preamble.start;
      const uint32_t pre_count = data.common.preamble.count;
      if (pre_count > 0U && pre_start + pre_count >= data.common.shareds) {
         saved_prealloc_shareds = data.common.shareds;
         data.common.shareds = pre_start + pre_count + 1U;
         restored_prealloc_guard = true;
      } else {
         const uint32_t cdm_csf =
            dev_info ? PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U)
                     : 5U;
         const bool keep_wgid =
            cdm_csf == 4U &&
            (data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count > 0U ||
             pvr_volcanic_nir_uses_intrinsic(
                nir, nir_intrinsic_load_local_invocation_index));
         if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_WORKGROUP_ID) ||
             pvr_volcanic_nir_uses_intrinsic(nir, nir_intrinsic_load_workgroup_id) ||
             keep_wgid) {
            data.common.shareds = MAX2(data.common.shareds, 8U);
            data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count = 3U;
         }
      }
   }
   pco_postprocess_nir(ctx, nir, &data);
   if (restored_prealloc_guard && !data.common.uses.preamble)
      data.common.shareds = saved_prealloc_shareds;
   pco_data post_data = data;

   pco_data batched_data = post_data;
   batched_data.volcanic.disable_sample_schedule = false;
   batched_data.volcanic.disable_sample_vreg_alias = false;
   batched_data.volcanic.sample_schedule_applied = false;
   pco_shader *shader =
      pvr_volcanic_compile_compute_pass(ctx, dev_info, nir, batched_data, layout, mem_ctx);
   if (!shader || nir->info.internal ||
       !pco_shader_data(shader)->volcanic.sample_schedule_applied)
      return shader;

   const pco_data *sdata = pco_shader_data(shader);
   if (post_data.volcanic.temp_limit > 0U &&
       pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK &&
       sdata->common.spilled_temps == 0U &&
       !sdata->common.scratch &&
       sdata->common.temps <= post_data.volcanic.temp_limit)
      return shader;

   /* During speculative scheduled-compute probes, defer the unbatched sample
    * fallback until a winning variant is chosen (or skip it when batched
    * already misses an occupancy temp_limit by more than 6 registers).
    */
   if (skip_sample_fallback &&
       pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK &&
       sdata->common.spilled_temps == 0U &&
       !sdata->common.scratch &&
       (post_data.volcanic.temp_limit == 0U ||
        sdata->common.temps > post_data.volcanic.temp_limit + 6U))
      return shader;

   const bool batched_ok =
      pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK;
   pco_data unbatched_data = post_data;
   unbatched_data.volcanic.disable_sample_schedule = true;
   unbatched_data.volcanic.disable_sample_vreg_alias = false;
   unbatched_data.volcanic.sample_schedule_applied = false;
   pco_shader *unbatched =
      pvr_volcanic_compile_compute_pass(ctx, dev_info, nir, unbatched_data,
                                        layout, mem_ctx);
   if (!unbatched)
      return shader;

   if (pco_shader_encode_status(unbatched) != PCO_ENCODE_STATUS_OK ||
       (batched_ok &&
        pvr_volcanic_accept_sample_schedule_tight(pco_shader_data(unbatched),
                                                  pco_shader_data(shader)))) {
      ralloc_free(unbatched);
      return shader;
   }

   /* Tier 2: retry SSA-only sample batching before falling back to unbatched.
    * When unbatched sits inside a tighter >=40-temp occupancy bucket (by temps
    * or temps+vtxins), pass that bucket ceiling as temp_limit so RA can hold
    * the tighter bucket instead of forcing an early fallback.
    */
   pco_data ssa_data = post_data;
   ssa_data.volcanic.disable_sample_schedule = false;
   ssa_data.volcanic.disable_sample_vreg_alias = true;
   ssa_data.volcanic.sample_schedule_applied = false;
   if (!ssa_data.volcanic.temp_limit)
      ssa_data.volcanic.temp_limit =
         pvr_volcanic_sample_tier2_temp_limit(pco_shader_data(unbatched),
                                              pco_shader_data(shader));
   pco_shader *ssa_only =
      pvr_volcanic_compile_compute_pass(ctx, dev_info, nir, ssa_data,
                                        layout, mem_ctx);
   if (ssa_only) {
      const bool size_ok =
         ssa_data.volcanic.temp_limit != 32U ||
         pco_shader_binary_size(ssa_only) <=
            pco_shader_binary_size(shader) + 4U;
      if (pco_shader_encode_status(ssa_only) == PCO_ENCODE_STATUS_OK &&
          pco_shader_data(ssa_only)->volcanic.sample_schedule_applied &&
          size_ok &&
          pvr_volcanic_accept_sample_schedule_tight(pco_shader_data(unbatched),
                                                    pco_shader_data(ssa_only))) {
         ralloc_free(shader);
         ralloc_free(unbatched);
         return ssa_only;
      }
      ralloc_free(ssa_only);
   }

   ralloc_free(shader);
   return unbatched;
}

static pco_shader *pvr_volcanic_compile_compute(pco_ctx *ctx,
                                               const struct pvr_device_info *dev_info,
                                               nir_shader *nir,
                                               pco_data data,
                                               struct vk_pipeline_layout *layout,
                                               void *mem_ctx)
{
   return pvr_volcanic_compile_compute_ex(ctx, dev_info, nir, data, layout,
                                          false, mem_ctx);
}

static bool pvr_volcanic_compute_same_outcome(pco_shader *a, unsigned waves_a,
                                              pco_shader *b, unsigned waves_b)
{
   if (!a || !b)
      return a == b;
   if (pco_shader_encode_status(a) != pco_shader_encode_status(b) ||
       waves_a != waves_b ||
       pco_shader_binary_size(a) != pco_shader_binary_size(b))
      return false;
   const pco_data *da = pco_shader_data(a);
   const pco_data *db = pco_shader_data(b);
   return da->common.temps == db->common.temps &&
          da->common.vtxins == db->common.vtxins &&
          da->common.spilled_temps == db->common.spilled_temps &&
          da->common.scratch == db->common.scratch &&
          da->volcanic.dma_loads == db->volcanic.dma_loads &&
          da->volcanic.dma_load_waits == db->volcanic.dma_load_waits;
}

static unsigned pvr_volcanic_compute_waves(const struct pvr_device *device,
                                          pco_shader *shader)
{
   if (!shader || pco_shader_encode_status(shader) != PCO_ENCODE_STATUS_OK)
      return 0;

   const pco_common_data *data = &pco_shader_data(shader)->common;
   unsigned vtxins = MAX2(data->vtxins, MAX2(1U, device->volcanic.min_vtxins));
   if (data->sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count)
      vtxins = MAX2(vtxins, 4U);
   /* DXT-48-1536 with the default CDM task stride. Both allocations use
    * two dwords per region and are rounded independently by the CDM.
    */
   return 189U / (DIV_ROUND_UP(data->temps, 2U) + DIV_ROUND_UP(vtxins, 2U));
}

static size_t pvr_volcanic_schedule_cost(pco_shader *shader, unsigned waves)
{
   const pco_data *data = pco_shader_data(shader);
   size_t cost = pco_shader_binary_size(shader) / 4 +
                 8 * data->volcanic.dma_loads +
                 24 * data->volcanic.dma_load_waits +
                 4 * data->volcanic.tile_fmad_waits;
   /* Prefer more resident waves when the reduction in work is small.
    * Only packed MMA considers the extra five-wave tier.
    */
   if (waves == 5 && data->volcanic.uses_packed_mma)
      return cost + cost / 16 + cost / 32;
   return cost + (waves == 6 ? cost / 16 : 0);
}

struct pvr_volcanic_compute_variant {
   nir_shader *nir;
   pco_shader *shader;
   pco_data options;
   unsigned waves;
   unsigned coalesced_waves;
};

static void pvr_volcanic_free_compute_variant(struct pvr_volcanic_compute_variant variant)
{
   ralloc_free(variant.shader);
   ralloc_free(variant.nir);
}

static bool pvr_volcanic_try_compute_variant_ex(
   struct pvr_device *device,
   const nir_shader *nir,
   pco_data options,
   struct vk_pipeline_layout *layout,
   void *mem_ctx,
   unsigned min_waves,
   bool skip_sample_fallback,
   struct pvr_volcanic_compute_variant *best,
   bool *same_as_best_out,
   bool *accepted_out)
{
   if (same_as_best_out)
      *same_as_best_out = false;
   if (accepted_out)
      *accepted_out = false;
   struct pvr_volcanic_compute_variant trial = {
      .nir = nir_shader_clone(mem_ctx, nir),
      .options = options,
   };
   if (!trial.nir)
      return false;
   trial.shader = pvr_volcanic_compile_compute_ex(device->pdevice->pco_ctx,
                                                &device->pdevice->dev_info,
                                                trial.nir,
                                                options, layout,
                                                skip_sample_fallback, mem_ctx);
   trial.waves = pvr_volcanic_compute_waves(device, trial.shader);
   if (same_as_best_out &&
       pvr_volcanic_compute_same_outcome(trial.shader, trial.waves,
                                         best->shader, best->waves))
      *same_as_best_out = true;
   const pco_data *compiled = trial.shader ? pco_shader_data(trial.shader) : NULL;
   const pco_data *prior = best->shader ? pco_shader_data(best->shader) : NULL;
   bool coalesced = compiled && compiled->volcanic.shared_loads_coalesced;
   bool xyz = compiled && compiled->volcanic.batched_xyz_loads;
   bool hoisted = compiled && compiled->volcanic.hoist_imad_products;
   bool packed = compiled && compiled->volcanic.uses_packed_mma;
   bool applied = (!prior || !prior->volcanic.uses_packed_mma || packed) &&
                  (!options.volcanic.shared_load_pairs || coalesced) &&
                  (!options.volcanic.stream_shared_loads ||
                   (compiled && compiled->volcanic.stream_shared_loads)) &&
                  (!options.volcanic.hoist_imad_products || hoisted) &&
                  (!options.volcanic.stream_packed_mma ||
                   (packed && !compiled->common.spilled_temps)) &&
                  (!options.volcanic.reduce_address_ivs ||
                   (compiled && compiled->volcanic.reduce_address_ivs)) &&
                  (!options.volcanic.dot_tree || (compiled && compiled->volcanic.dot_tree)) &&
                  (!options.volcanic.matvec_dual_batch ||
                   (compiled && compiled->volcanic.matvec_dual_batch)) &&
                  (!options.volcanic.batch_short_reads ||
                   (compiled && compiled->volcanic.batch_short_reads));
   unsigned coalesced_waves = best->coalesced_waves;
   if (coalesced)
      coalesced_waves = MAX2(coalesced_waves, trial.waves);

   /* The XYZ experiment can use one extra TEMP allocation tier to issue
    * all three reads before unpacking the weights.
    */
   if (xyz && !options.volcanic.temp_limit && min_waves >= 12)
      min_waves--;

   bool accept = applied && trial.waves && trial.waves >= min_waves &&
                 (!options.volcanic.temp_limit || compiled->common.temps <= options.volcanic.temp_limit);
   if (accept && best->waves) {
      const bool affine = options.volcanic.reduce_address_ivs;
      size_t cost = pvr_volcanic_schedule_cost(trial.shader, trial.waves);
      size_t prior_cost = pvr_volcanic_schedule_cost(best->shader, best->waves);
      const bool lower_pressure = (packed || affine) &&
                                  compiled->common.temps < prior->common.temps;
      accept = compiled->common.spilled_temps <= prior->common.spilled_temps &&
               (cost < prior_cost || (cost == prior_cost && lower_pressure));
      if (affine)
         accept &= pco_volcanic_address_ivs_preserve_schedule(compiled, trial.waves,
                                                              prior, best->waves);
      if (options.volcanic.dot_tree)
         accept = compiled->common.spilled_temps <= prior->common.spilled_temps &&
                  compiled->volcanic.dma_load_waits <= prior->volcanic.dma_load_waits &&
                  compiled->volcanic.fop_waits < prior->volcanic.fop_waits;
      if (options.volcanic.matvec_dual_batch)
         accept = !compiled->common.spilled_temps &&
                  compiled->volcanic.dma_loads <= prior->volcanic.dma_loads &&
                  compiled->volcanic.dma_load_waits < prior->volcanic.dma_load_waits;
      if (options.volcanic.batch_short_reads)
         accept = !compiled->common.spilled_temps &&
                  compiled->volcanic.dma_loads <= prior->volcanic.dma_loads &&
                  (compiled->volcanic.dma_load_waits < prior->volcanic.dma_load_waits ||
                   (compiled->volcanic.dma_load_waits == prior->volcanic.dma_load_waits &&
                    compiled->volcanic.ctrl_nops < prior->volcanic.ctrl_nops));
      if (options.volcanic.stream_shared_loads)
         accept &= compiled->volcanic.dma_loads <= prior->volcanic.dma_loads &&
                   compiled->volcanic.dma_load_waits <= prior->volcanic.dma_load_waits;
   }
   if (accept) {
      pvr_volcanic_free_compute_variant(*best);
      *best = trial;
      if (accepted_out)
         *accepted_out = true;
   } else {
      pvr_volcanic_free_compute_variant(trial);
   }
   best->coalesced_waves = coalesced_waves;
   return applied;
}

static bool pvr_volcanic_try_compute_variant(
   struct pvr_device *device,
   const nir_shader *nir,
   pco_data options,
   struct vk_pipeline_layout *layout,
   void *mem_ctx,
   unsigned min_waves,
   struct pvr_volcanic_compute_variant *best)
{
   return pvr_volcanic_try_compute_variant_ex(device, nir, options, layout,
                                              mem_ctx, min_waves, false,
                                              best, NULL, NULL);
}

static void pvr_volcanic_try_packed_compute_variants(
   struct pvr_device *device,
   const nir_shader *nir,
   struct vk_pipeline_layout *layout,
   void *mem_ctx,
   struct pvr_volcanic_compute_variant *best)
{
   const unsigned widths[] = { 6, 5, 3, 2, 1 };
   pco_data data = best->options;
   data.volcanic.shared_load_pairs = 6;

   /* Try the full six-pair tile schedule at both TEMP limits. On small
    * dispatch grids, the fifth wave is enough to cover the available work.
    */
   for (unsigned waves = 6; waves >= 5; --waves) {
      data.volcanic.temp_limit = waves == 6 ? 58 : 70;
      for (unsigned words = 8; words >= 4; words /= 2) {
         data.volcanic.shared_load_words = words;
         for (unsigned i = 0; i < ARRAY_SIZE(widths); ++i) {
            data.volcanic.dma_batch_width = widths[i];
            data.volcanic.schedule_for_pressure = false;
            if (!pvr_volcanic_try_compute_variant(device, nir, data, layout, mem_ctx, waves, best))
               break;
            data.volcanic.schedule_for_pressure = true;
            pvr_volcanic_try_compute_variant(device, nir, data, layout, mem_ctx, waves, best);
         }
      }
   }
}

static pco_shader *pvr_volcanic_compile_scheduled_compute(
   struct pvr_device *device,
   nir_shader **nir,
   pco_data data,
   struct vk_pipeline_layout *layout,
   void *mem_ctx)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const struct pvr_device_ident *ident = &device->pdevice->dev_info.ident;
   if ((ident->device_id != 0x71244812 && ident->device_id != 0x70244810) ||
       !data.cs.global_shmem ||
       data.cs.local_shmem ||
       !(*nir)->info.shared_size ||
       (*nir)->info.shared_size >= 8192 ||
       !debug_get_bool_option("PVR_VOLCANIC_DMA_LD_BATCH", true))
      return pvr_volcanic_compile_compute(ctx, &device->pdevice->dev_info,
                                          *nir, data, layout, mem_ctx);

   /* Compare occupancy after encoding, which can allocate scratch TEMPs. */
   data.volcanic.quiet = true;
   data.volcanic.dma_batch_width = 1;
   struct pvr_volcanic_compute_variant best = {
      .nir = nir_shader_clone(mem_ctx, *nir),
      .options = data,
   };
   if (!best.nir)
      return NULL;
   best.shader = pvr_volcanic_compile_compute(ctx, &device->pdevice->dev_info,
                                            best.nir, data, layout, mem_ctx);
   best.waves = pvr_volcanic_compute_waves(device, best.shader);
   const unsigned widths[] = { 5, 3, 2, 1 };
   /* A four-wide unpack needs a contiguous destination. Try rematerializing
    * reused constants when the vector pushes a small kernel over 30 TEMPs.
    */
   if (best.waves >= 10 && best.waves < 12 && best.shader &&
       pco_shader_data(best.shader)->common.temps > 30 &&
       pco_shader_data(best.shader)->volcanic.uses_s8888_unpck) {
      struct pvr_volcanic_compute_variant compact = { 0 };
      data.volcanic.temp_limit = 30;
      data.volcanic.remat_pooled_constants = true;
      for (unsigned i = 0; i < ARRAY_SIZE(widths); i++) {
         data.volcanic.dma_batch_width = widths[i];
         pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, 11, &compact);
      }
      if (compact.shader) {
         pvr_volcanic_free_compute_variant(best);
         best = compact;
      }
      data = best.options;
   }
   unsigned base_waves = best.waves;
   const bool skip_speculative_sample =
      best.shader &&
      pco_shader_encode_status(best.shader) == PCO_ENCODE_STATUS_OK &&
      pco_shader_data(best.shader)->common.spilled_temps == 0U &&
      !pco_shader_data(best.shader)->common.scratch &&
      pco_shader_data(best.shader)->volcanic.sample_schedule_applied;
   bool best_deferred_sample = false;
   bool dma_widths_inert = false;
   for (unsigned i = 0; i + 1 < ARRAY_SIZE(widths); ++i) {
      data.volcanic.dma_batch_width = widths[i];
      bool same = false;
      bool accepted = false;
      pvr_volcanic_try_compute_variant_ex(device, *nir, data, layout, mem_ctx,
                                          base_waves, skip_speculative_sample,
                                          &best, &same, &accepted);
      if (accepted)
         best_deferred_sample = skip_speculative_sample;
      /* dma_batch_width=5 is the widest batching bound; if it produces the
       * exact same outcome as width=1, narrower widths (3, 2) are redundant.
       */
      if (i == 0 && same) {
         dma_widths_inert = true;
         break;
      }
   }

   if (base_waves >= 11) {
      /* Prefer twelve waves when the same batch fits a tighter allocation. */
      if (best.waves == 11) {
         data = best.options;
         data.volcanic.temp_limit = 26;
         bool accepted = false;
         pvr_volcanic_try_compute_variant_ex(device, *nir, data, layout, mem_ctx,
                                             12, skip_speculative_sample,
                                             &best, NULL, &accepted);
         if (accepted)
            best_deferred_sample = false;
      }
      /* Try keeping the lane displacement across the unrolled body
       * without losing another resident wave. */
      data = best.options;
      data.volcanic.keep_lane_inputs = true;
      data.volcanic.temp_limit = best.waves >= 12 ? 26 : 30;
      for (unsigned i = 0; i < ARRAY_SIZE(widths); ++i) {
         if (dma_widths_inert && (widths[i] == 3 || widths[i] == 2))
            continue;
         data.volcanic.dma_batch_width = widths[i];
         bool accepted = false;
         pvr_volcanic_try_compute_variant_ex(device, *nir, data, layout, mem_ctx,
                                             best.waves, skip_speculative_sample,
                                             &best, NULL, &accepted);
         if (accepted)
            best_deferred_sample = false;
      }
      data = best.options;
      unsigned min_waves = MIN2(best.waves, 12);
      data.volcanic.temp_limit = min_waves == 12 ? 26 : 30;
      for (unsigned mask = 7; mask > 0; --mask) {
         data.volcanic.hoist_imad_products = mask;
         if (!pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, min_waves, &best) &&
             mask == 7)
            break;
      }
   } else if (best.waves >= 6 && debug_get_bool_option("PVR_VOLCANIC_WIDE_SHMEM", true)) {
      /* Tile reads on small grids benefit from wider bursts even at six
       * resident waves. Try less lookahead when the live data is too large.
       */
      bool coalesced = true;
      for (unsigned words = 8; words >= 4 && coalesced; words /= 2) {
         data.volcanic.shared_load_words = words;
         data.volcanic.temp_limit = 58;
         unsigned min_pairs = words == 8 ? 3 : 1;
         for (unsigned pairs = 6; pairs >= min_pairs && coalesced; --pairs) {
            data.volcanic.shared_load_pairs = pairs;
            for (unsigned i = 0; i < ARRAY_SIZE(widths); i++) {
               data.volcanic.dma_batch_width = widths[i];
               coalesced = pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, 6, &best);
               if (!coalesced)
                  break;
               if (words == 4 && pairs == 6) {
                  data.volcanic.schedule_for_pressure = true;
                  pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, 6, &best);
                  data.volcanic.schedule_for_pressure = false;
               }
            }
            if (best.options.volcanic.shared_load_words == words &&
                best.options.volcanic.shared_load_pairs == pairs)
               break;
         }
      }
      if (best.options.volcanic.shared_load_pairs) {
         data = best.options;
         data.volcanic.dma_batch_width = 6;
         /* Keep a seven-wave floor if an earlier wider load schedule
          * proved it feasible, even when the cost model picked six. */
         unsigned min_waves = best.coalesced_waves >= 7 || best.waves >= 7 ? 7 : 6;
         pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, min_waves, &best);
         if (!data.volcanic.schedule_for_pressure) {
            data.volcanic.schedule_for_pressure = true;
            pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, min_waves, &best);
         }
      }
   }

   if (best.waves >= 5 && best.waves < 11 &&
       pco_shader_data(best.shader)->volcanic.uses_packed_mma &&
       debug_get_bool_option("PVR_VOLCANIC_WIDE_SHMEM", true))
      pvr_volcanic_try_packed_compute_variants(device, *nir, layout, mem_ctx, &best);

   const bool packed = best.shader && pco_shader_data(best.shader)->volcanic.uses_packed_mma;
   if (best.options.volcanic.shared_load_pairs &&
       (best.options.volcanic.shared_load_words == 4 ||
        (packed && debug_get_bool_option("PVR_VOLCANIC_WIDE_SHMEM", true)))) {
      struct pvr_volcanic_compute_variant packed_stream = { 0 };
      struct pvr_volcanic_compute_variant *stream = packed ? &packed_stream : &best;
      /* Try the streaming K step at the wave floor used by wide tile reads.
       * Limit lookahead so the next row does not compete with the live pair
       * of columns.
       */
      data = best.options;
      data.volcanic.stream_shared_loads = true;
      data.volcanic.shared_load_words = 8;
      data.volcanic.temp_limit = 58;
      /* Keep an existing six-wave one-row schedule in legacy mode if a
       * paired-row schedule would introduce more DMA loads.
       */
      if (best.shader && !pco_shader_data(best.shader)->volcanic.uses_wait_scoreboard) {
         data.volcanic.stream_legacy_schedule = true;
         for (unsigned width = 2; width > 0; width--) {
            data.volcanic.dma_batch_width = width;
            if (!pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, 6, stream))
               break;
         }
         data.volcanic.stream_legacy_schedule = false;
      }
      data.volcanic.batch_staging_loads = true;
      data.volcanic.stream_packed_mma = packed;
      const unsigned stream_widths[] = { 4, 2, 1 };
      const unsigned first = pco_shader_data(best.shader)->volcanic.uses_wait_scoreboard ? 0 : 1;
      for (unsigned rows = 2; rows > 0; rows--) {
         data.volcanic.stream_row_pairs = rows == 2;
         for (unsigned i = first; i < ARRAY_SIZE(stream_widths); i++) {
            data.volcanic.dma_batch_width = stream_widths[i];
            if (!pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, 6, stream))
               break;
         }
      }
      if (packed_stream.shader) {
         data = packed_stream.options;
         if (pco_shader_data(packed_stream.shader)->common.temps > 52) {
            struct pvr_volcanic_compute_variant compact = { 0 };
            data.volcanic.temp_limit = 52;
            data.volcanic.compact_packed_mma = true;
            data.volcanic.remat_pooled_constants = true;
            for (unsigned i = first; i < ARRAY_SIZE(stream_widths); i++) {
               data.volcanic.dma_batch_width = stream_widths[i];
               pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, 6, &compact);
            }
            if (compact.shader) {
               const pco_data *prior = pco_shader_data(packed_stream.shader);
               const pco_data *trial = pco_shader_data(compact.shader);
               if (trial->volcanic.dma_load_waits <= prior->volcanic.dma_load_waits) {
                  pvr_volcanic_free_compute_variant(packed_stream);
                  packed_stream = compact;
               } else {
                  pvr_volcanic_free_compute_variant(compact);
               }
            }
         }
      }
      if (packed && pco_volcanic_paired_mma_enabled() && first == 0) {
         struct pvr_volcanic_compute_variant paired = { 0 };
         data = packed_stream.shader ? packed_stream.options : best.options;
         data.volcanic.stream_shared_loads = true;
         data.volcanic.shared_load_words = 8;
         data.volcanic.stream_row_pairs = true;
         data.volcanic.stream_packed_mma = true;
         data.volcanic.batch_staging_loads = true;
         /* Retain the established five-wave schedule when neither
          * constant strategy fits the six-wave allocation.
          */
         for (unsigned waves = 6; waves >= 5; --waves) {
            data.volcanic.temp_limit = waves == 6 ? 58 : 70;
            for (unsigned i = first; i < ARRAY_SIZE(stream_widths); i++) {
               data.volcanic.dma_batch_width = stream_widths[i];
               for (unsigned flags = 0; flags < 4; flags++) {
                  data.volcanic.compact_packed_mma = (flags & 2) != 0;
                  data.volcanic.remat_pooled_constants = (flags & 1) != 0;
                  pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx,
                                                   waves, &paired);
               }
            }
            if (paired.shader && pco_shader_data(paired.shader)->volcanic.dma_load_waits <= 8) {
               pvr_volcanic_free_compute_variant(packed_stream);
               packed_stream = paired;
               break;
            }
            pvr_volcanic_free_compute_variant(paired);
            paired = (struct pvr_volcanic_compute_variant){ 0 };
         }
      }
      if (packed_stream.shader) {
         if (pco_shader_data(packed_stream.shader)->volcanic.uses_packed_mma &&
             !pco_shader_data(packed_stream.shader)->common.spilled_temps) {
            pvr_volcanic_free_compute_variant(best);
            best = packed_stream;
         } else {
            pvr_volcanic_free_compute_variant(packed_stream);
         }
      }
   }

   if (!packed && best.waves >= 11 && !pco_shader_data(best.shader)->volcanic.uses_s8888_unpck) {
      data = best.options;
      data.volcanic.batch_short_reads = true;
      data.volcanic.temp_limit = best.waves >= 12 ? 26 : 30;
      for (unsigned width = 4; width >= 3; width--) {
         data.volcanic.dma_batch_width = width;
         pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, best.waves, &best);
      }
   }

   const unsigned dot_width = pco_volcanic_dot_tree_width();
   if (dot_width && !packed && best.waves >= 11 &&
       pco_shader_data(best.shader)->volcanic.uses_wait_scoreboard) {
      data = best.options;
      data.volcanic.dot_tree = dot_width;
      data.volcanic.temp_limit = dot_width == 4 ? 34 : 30;
      unsigned min_waves = dot_width == 4 ? 9 : best.waves;
      bool applied = pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx,
                                                     min_waves, &best);
      if (applied && !best.options.volcanic.dot_tree) {
         /* Shorten the input lifetimes before reserving the partial sums. */
         data.volcanic.remat_pooled_constants = true;
         data.volcanic.keep_lane_inputs = false;
         data.volcanic.hoist_imad_products = 0;
         data.volcanic.dma_batch_width = 3;
         pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, min_waves, &best);
      }
   }

   if (best.waves && !packed && pco_volcanic_address_ivs_enabled()) {
      data = best.options;
      data.volcanic.reduce_address_ivs = true;
      data.volcanic.hoist_imad_products = 0;
      data.volcanic.temp_limit = pco_shader_data(best.shader)->common.temps;
      pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, best.waves, &best);
      if (data.volcanic.temp_limit <= 30) {
         for (unsigned i = 0; i < ARRAY_SIZE(widths); i++) {
            if (dma_widths_inert && (widths[i] == 3 || widths[i] == 2))
               continue;
            data.volcanic.dma_batch_width = widths[i];
            data.volcanic.remat_pooled_constants = true;
            bool accepted = false;
            pvr_volcanic_try_compute_variant_ex(device, *nir, data, layout, mem_ctx,
                                                best.waves, skip_speculative_sample,
                                                &best, NULL, &accepted);
            if (accepted)
               best_deferred_sample = false;
            data.volcanic.remat_pooled_constants = false;
            accepted = false;
            pvr_volcanic_try_compute_variant_ex(device, *nir, data, layout, mem_ctx,
                                                best.waves, skip_speculative_sample,
                                                &best, NULL, &accepted);
            if (accepted)
               best_deferred_sample = false;
         }
      }
   }

   if (!packed && best.waves >= 10 && pco_volcanic_dual_batch_enabled() &&
       pco_shader_data(best.shader)->volcanic.uses_wait_scoreboard) {
      pco_data batched = best.options;
      batched.volcanic.matvec_dual_batch = true;
      for (unsigned min_waves = 9; min_waves >= 8; min_waves--) {
         batched.volcanic.temp_limit = min_waves == 9 ? 38 : 44;
         data = batched;
         bool applied = pvr_volcanic_try_compute_variant(device, *nir, data, layout,
                                                        mem_ctx, min_waves, &best);
         if (!applied || best.options.volcanic.matvec_dual_batch)
            break;

         data.volcanic.remat_pooled_constants = true;
         data.volcanic.keep_lane_inputs = false;
         data.volcanic.hoist_imad_products = 0;
         pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, min_waves, &best);
         if (best.options.volcanic.matvec_dual_batch)
            break;
      }
   }

   /* For low-occupancy multi-slot compute (<= 4 resident waves, e.g. tiled
    * deferred lighting), trade excess register budget for extra resident waves
    * as long as the shader stays spill-free.
    */
   if (best.shader && best.waves > 0 && best.waves < 6 &&
       !pco_shader_data(best.shader)->common.spilled_temps &&
       !pco_shader_data(best.shader)->volcanic.uses_packed_mma &&
       !best.options.volcanic.shared_load_pairs) {
      static const struct {
         unsigned min_waves;
         unsigned temp_limit;
      } occ_tiers[] = {
         { 6, 58 },
         { 5, 70 },
         { 4, 90 },
      };
      for (unsigned t = 0; t < ARRAY_SIZE(occ_tiers); t++) {
         if (occ_tiers[t].min_waves <= best.waves)
            break;
         for (unsigned mode = 0; mode < 2; mode++) {
            data = best.options;
            data.volcanic.temp_limit = occ_tiers[t].temp_limit;
            data.volcanic.remat_pooled_constants = true;
            data.volcanic.schedule_for_pressure = (mode == 1);
            struct pvr_volcanic_compute_variant cand = {
               .nir = nir_shader_clone(mem_ctx, *nir),
               .options = data,
            };
            cand.shader = cand.nir
               ? pvr_volcanic_compile_compute_ex(ctx, &device->pdevice->dev_info,
                                                 cand.nir, cand.options, layout,
                                                 skip_speculative_sample, mem_ctx)
               : NULL;
            if (cand.shader)
               cand.waves = pvr_volcanic_compute_waves(device, cand.shader);
            const pco_data *cd = cand.shader ? pco_shader_data(cand.shader) : NULL;
            if (cd && !cd->common.spilled_temps &&
                !cd->common.scratch &&
                cand.waves >= occ_tiers[t].min_waves &&
                cand.waves > best.waves &&
                cd->common.temps <= occ_tiers[t].temp_limit) {
               pvr_volcanic_free_compute_variant(best);
               best = cand;
               best_deferred_sample = false;
               break;
            }
            pvr_volcanic_free_compute_variant(cand);
         }
         if (best.waves >= occ_tiers[t].min_waves)
            break;
      }
   }

   /* Keep the normal compiler dumps tied to the selected schedule. */
   if (getenv("PCO_DEBUG_PRINT")) {
      pvr_volcanic_free_compute_variant(best);
      best.options.volcanic.quiet = false;
      return pvr_volcanic_compile_compute(ctx, &device->pdevice->dev_info,
                                          *nir, best.options, layout, mem_ctx);
   }

   /* If a speculative variant replaced base without running the unbatched
    * sample-schedule fallback, finalize that check once on the winner.
    */
   if (best_deferred_sample && best.shader &&
       pco_shader_data(best.shader)->volcanic.sample_schedule_applied) {
      nir_shader *final_nir = nir_shader_clone(mem_ctx, *nir);
      if (final_nir) {
         pco_shader *final_shader =
            pvr_volcanic_compile_compute(ctx, &device->pdevice->dev_info,
                                         final_nir, best.options, layout,
                                         mem_ctx);
         if (final_shader) {
            pvr_volcanic_free_compute_variant(best);
            best.nir = final_nir;
            best.shader = final_shader;
         } else {
            ralloc_free(final_nir);
         }
      }
   }

   ralloc_free(*nir);
   *nir = best.nir;
   return best.shader;
}

static enum pvr_diag_compile_stage
pvr_volcanic_diag_stage_from_vk(VkShaderStageFlagBits stage)
{
   switch (stage) {
   case VK_SHADER_STAGE_VERTEX_BIT:
      return PVR_DIAG_STAGE_VERT;
   case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
      return PVR_DIAG_STAGE_TESC;
   case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
      return PVR_DIAG_STAGE_TESE;
   case VK_SHADER_STAGE_GEOMETRY_BIT:
      return PVR_DIAG_STAGE_GEOM;
   case VK_SHADER_STAGE_FRAGMENT_BIT:
      return PVR_DIAG_STAGE_FRAG;
   case VK_SHADER_STAGE_COMPUTE_BIT:
      return PVR_DIAG_STAGE_COMP;
   default:
      return PVR_DIAG_STAGE_NONE;
   }
}

static void
pvr_volcanic_diag_stage_hash_words(const VkPipelineShaderStageCreateInfo *stage_info,
                                   uint32_t *hash_out,
                                   uint32_t *words_out)
{
   uint32_t hash = 0U;
   uint32_t words = 0U;
   if (stage_info) {
      const void *data = NULL;
      size_t size = 0U;
      const VkShaderModuleCreateInfo *mod_ci =
         vk_find_struct_const(stage_info->pNext, SHADER_MODULE_CREATE_INFO);
      if (mod_ci && mod_ci->pCode && mod_ci->codeSize >= 4U) {
         data = mod_ci->pCode;
         size = mod_ci->codeSize;
      } else if (stage_info->module != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(vk_shader_module, mod, stage_info->module);
         if (mod && mod->size >= 4U) {
            data = mod->data;
            size = mod->size;
         }
      }
      if (data && size) {
         const uint8_t *bytes = (const uint8_t *)data;
         uint32_t h = 2166136261U;
         for (size_t i = 0U; i < size; i++) {
            h ^= bytes[i];
            h *= 16777619U;
         }
         hash = h;
         words = (uint32_t)(size / 4U);
      }
   }
   *hash_out = hash;
   *words_out = words;
}

/* Name the shaders of a pass in the kick profiler's log. */
static void
pvr_volcanic_prof_hash_shaders(const struct pvr_device *device,
                               struct pvr_volcanic_pipeline *pipeline,
                               const VkGraphicsPipelineCreateInfo *info,
                               const VkGraphicsPipelineLibraryCreateInfoEXT *gpl_info,
                               const VkPipelineLibraryCreateInfoKHR *lib_info)
{
   if (likely((!device->queues || !device->queues[0].kick_prof) &&
              !device->volcanic.draw_attr))
      return;

   /* pStages is ignored without either of the shader subsets. */
   const bool has_libs = lib_info && lib_info->libraryCount > 0U;
   const bool has_stages =
      gpl_info ? (gpl_info->flags &
                  (VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT |
                   VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT)) != 0U
               : !has_libs;

   for (uint32_t i = 0U; has_libs && i < lib_info->libraryCount; i++) {
      VK_FROM_HANDLE(pvr_volcanic_pipeline, lib, lib_info->pLibraries[i]);
      if (lib && lib->graphics.prof_geom_hash)
         pipeline->graphics.prof_geom_hash = lib->graphics.prof_geom_hash;
      if (lib && lib->graphics.prof_frag_hash)
         pipeline->graphics.prof_frag_hash = lib->graphics.prof_frag_hash;
   }

   VkShaderStageFlags last_geom_stage = 0U;
   for (uint32_t i = 0U; has_stages && i < info->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *stage = &info->pStages[i];
      uint32_t hash, words;
      if (stage->stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
         pvr_volcanic_diag_stage_hash_words(stage, &hash, &words);
         pipeline->graphics.prof_frag_hash = hash;
      } else if (stage->stage > last_geom_stage) {
         last_geom_stage = stage->stage;
         pvr_volcanic_diag_stage_hash_words(stage, &hash, &words);
         pipeline->graphics.prof_geom_hash = hash;
      }
   }
}

static void
pvr_volcanic_diag_compile_begin_stage(const VkPipelineShaderStageCreateInfo *stage_info)
{
   if (!PVR_DIAG_ENABLED())
      return;

   _Atomic uint32_t *phase_ptr = NULL;
   _Atomic uint32_t *iter_ptr = NULL;
   _Atomic uint32_t *substep_ptr = NULL;
   PVR_DIAG_COMPILE_DIAG_PTRS(&phase_ptr, &iter_ptr);
   PVR_DIAG_COMPILE_SUBSTEP_PTR(&substep_ptr);
   pco_set_compile_diag_ptrs(phase_ptr, iter_ptr);
   pco_set_compile_diag_substep_ptr(substep_ptr);

   uint32_t hash = 0U;
   uint32_t words = 0U;
   pvr_volcanic_diag_stage_hash_words(stage_info, &hash, &words);

   PVR_DIAG_COMPILE_BEGIN(stage_info ? pvr_volcanic_diag_stage_from_vk(stage_info->stage)
                                     : PVR_DIAG_STAGE_NONE,
                          hash, words);
}

static void
pvr_volcanic_diag_compile_set_link_pair(
   const VkPipelineShaderStageCreateInfo *vs_stage_info,
   const VkPipelineShaderStageCreateInfo *fs_stage_info)
{
   if (!PVR_DIAG_ENABLED())
      return;

   uint32_t vs_hash = 0U;
   uint32_t vs_words = 0U;
   uint32_t fs_hash = 0U;
   uint32_t fs_words = 0U;
   pvr_volcanic_diag_stage_hash_words(vs_stage_info, &vs_hash, &vs_words);
   pvr_volcanic_diag_stage_hash_words(fs_stage_info, &fs_hash, &fs_words);

   /* Preserve consumer FS as primary stage/hash/words, pair producer VS in aux. */
   PVR_DIAG_COMPILE_STAGE(PVR_DIAG_STAGE_FRAG, fs_hash, fs_words);
   PVR_DIAG_COMPILE_AUX(vs_hash, vs_words);
}

static void
pvr_volcanic_diag_compile_end_stage(void)
{
   PVR_DIAG_COMPILE_END();
}

static VkResult pvr_volcanic_compile_stage_nir(
   struct pvr_device *device,
   VkPipelineCreateFlags2KHR flags,
   const VkPipelineShaderStageCreateInfo *stage_info,
   bool robust_buffer_access,
   struct vk_pipeline_layout *layout,
   void *mem_ctx,
   nir_shader **nir_out,
   pco_shader **shader_out,
   uint32_t *instr_count_out,
   enum pco_encode_status *encode_status_out,
   struct pvr_volcanic_storage_image_usage *storage_usage_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   pco_data data = {
      .common = {
         .robust_buffer_access = robust_buffer_access,
      },
   };
   nir_shader *nir = NULL;
   pco_shader *shader = NULL;
   VkResult result;

   result = vk_pipeline_shader_stage_to_nir(&device->vk,
                                            flags,
                                            stage_info,
                                            pco_ctx_spirv_options(ctx),
                                            pco_ctx_nir_options(ctx),
                                            mem_ctx,
                                            &nir);
   if (result != VK_SUCCESS)
      return result;
   if (!nir)
      return VK_ERROR_INITIALIZATION_FAILED;

   pco_preprocess_nir(ctx, nir, &data);
   if (storage_usage_out)
      pvr_volcanic_scan_storage_images(nir, layout, storage_usage_out);
   result = pvr_volcanic_init_descriptors(device, &data, nir, layout, mem_ctx);
   if (result != VK_SUCCESS)
      return result;

   *instr_count_out = pvr_volcanic_count_nir_instrs(nir);
   *encode_status_out = PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA;

   if (stage_info->stage == VK_SHADER_STAGE_COMPUTE_BIT) {
      const bool try_cross_block =
         pco_volcanic_can_try_cross_block_load_merge(ctx, nir, &data);
      nir_shader *alt_nir =
         try_cross_block ? nir_shader_clone(mem_ctx, nir) : NULL;
      pco_data alt_data = data;

      pco_lower_nir(ctx, nir, &data);
      shader = pvr_volcanic_compile_scheduled_compute(device, &nir, data, layout, mem_ctx);

      if (alt_nir && data.volcanic.has_cross_block_loads &&
          shader && pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK) {
         const bool debug_print = getenv("PCO_DEBUG_PRINT") != NULL;
         nir_shader *split_nir =
            data.volcanic.has_mixed_cross_block_loads
               ? nir_shader_clone(mem_ctx, alt_nir)
               : NULL;
         pco_data split_data = alt_data;
         alt_data.volcanic.merge_cross_block_loads = true;
         alt_data.volcanic.quiet = debug_print;
         pco_lower_nir(ctx, alt_nir, &alt_data);
         pco_shader *alt_shader =
            pvr_volcanic_compile_scheduled_compute(device, &alt_nir, alt_data,
                                                   layout, mem_ctx);
         if (alt_shader &&
             pco_shader_encode_status(alt_shader) == PCO_ENCODE_STATUS_OK &&
             pco_volcanic_accept_cross_block_load_merge(pco_shader_data(shader),
                                                        pco_shader_data(alt_shader))) {
            ralloc_free(split_nir);
            if (debug_print) {
               const struct pvr_device_ident *ident =
                  &device->pdevice->dev_info.ident;
               const bool scheduled =
                  (ident->device_id == 0x71244812 ||
                   ident->device_id == 0x70244810) &&
                  alt_data.cs.global_shmem && !alt_data.cs.local_shmem &&
                  alt_nir->info.shared_size &&
                  alt_nir->info.shared_size < 8192 &&
                  debug_get_bool_option("PVR_VOLCANIC_DMA_LD_BATCH", true);
               if (!scheduled) {
                  pco_print_binary(alt_shader, stdout, "after encoding");
                  pco_print_shader_stats(alt_shader, stdout);
               }
            }
            ralloc_free(shader);
            ralloc_free(nir);
            shader = alt_shader;
            nir = alt_nir;
         } else {
            ralloc_free(alt_shader);
            ralloc_free(alt_nir);
            if (split_nir) {
               split_data.volcanic.merge_cross_block_loads = true;
               split_data.volcanic.split_cross_block_loads = true;
               split_data.volcanic.quiet = debug_print;
               pco_lower_nir(ctx, split_nir, &split_data);
               pco_shader *split_shader =
                  pvr_volcanic_compile_scheduled_compute(device, &split_nir,
                                                         split_data, layout,
                                                         mem_ctx);
               if (split_shader &&
                   pco_shader_encode_status(split_shader) == PCO_ENCODE_STATUS_OK &&
                   pco_volcanic_accept_cross_block_load_merge(pco_shader_data(shader),
                                                              pco_shader_data(split_shader))) {
                  if (debug_print) {
                     const struct pvr_device_ident *ident =
                        &device->pdevice->dev_info.ident;
                     const bool scheduled =
                        (ident->device_id == 0x71244812 ||
                         ident->device_id == 0x70244810) &&
                        split_data.cs.global_shmem && !split_data.cs.local_shmem &&
                        split_nir->info.shared_size &&
                        split_nir->info.shared_size < 8192 &&
                        debug_get_bool_option("PVR_VOLCANIC_DMA_LD_BATCH", true);
                     if (!scheduled) {
                        pco_print_binary(split_shader, stdout, "after encoding");
                        pco_print_shader_stats(split_shader, stdout);
                     }
                  }
                  ralloc_free(shader);
                  ralloc_free(nir);
                  shader = split_shader;
                  nir = split_nir;
               } else {
                  ralloc_free(split_shader);
                  ralloc_free(split_nir);
               }
            }
         }
      } else {
         ralloc_free(alt_nir);
      }
      if (shader) {
         *encode_status_out = pco_shader_encode_status(shader);
         assert(pco_shader_binary_size(shader) == 0U ||
                *encode_status_out == PCO_ENCODE_STATUS_OK);
      }
   }

   *nir_out = nir;
   if (shader_out)
      *shader_out = shader;
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_upload_compute_pds_ex(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   bool has_local_id,
   uint32_t local_id_reg,
   bool has_wgid,
   uint32_t wgid_reg,
   uint8_t wgid_comps,
   bool uses_barriers,
   const VkAllocationCallbacks *allocator)
{
   struct pvr_volcanic_compute_pds_info pds_info = { 0 };
   struct pvr_volcanic_compute_pds_prog pds_prog = { 0 };
   VkResult result;

   (void)allocator;

   const enum pvr_volcanic_cdm_bisect_mode bisect =
      device->volcanic.cdm_bisect;
   const bool strip_doutw = (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS);

   if (!strip_doutw && has_local_id) {
      pds_info.has_local_id = true;
      pds_info.local_id_reg = local_id_reg;
   }

   uint64_t coeff_usc_va = 0U;
   pvr_dev_addr_t coeff_usc_exec_offset = PVR_DEV_ADDR(0U);
   const uint32_t cdm_csf =
      PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info,
                            cdm_control_stream_format,
                            5U);

   if (!strip_doutw && cdm_csf < 5U && uses_barriers) {
      pds_info.has_barrier_counter = true;
      pds_info.barrier_counter_reg = PCO_VOLCANIC_CSF4_BARRIER_CS_REG;
   }

   if (!strip_doutw && has_wgid) {
      pds_info.has_workgroup_id = true;
      pds_info.workgroup_id_reg = wgid_reg;
      pds_info.wgid_dest =
         (cdm_csf < 5U) ? 3U : VOLCANIC_PDSINST_DOUTD_DEST_UNIFIED_STORE;
      const bool x_only = wgid_comps == 1;
      const bool narrow = x_only && (device->usc_compute_wgid_x_coeff_bo ||
         debug_get_bool_option("PVR_VOLCANIC_WGID_1COMP", false));
      struct pvr_suballoc_bo *coeff = narrow && device->usc_compute_wgid_x_coeff_bo
         ? device->usc_compute_wgid_x_coeff_bo : device->usc_compute_wgid_coeff_bo;
      pds_info.wgid_comps = narrow ? 1U : 3U;
      if (coeff) {
         pds_info.has_coeff_update = true;
         coeff_usc_va = coeff->dev_addr.addr;
         coeff_usc_exec_offset = PVR_DEV_ADDR(
            coeff_usc_va - device->heaps.usc_heap->base_addr.addr);
         /* Allocate 2 temp regs (temps_2reg=1) so r0 is legally allocated for
          * STMOV's DST_REG = TEMP[0].
          */
         pds_info.coeff_doutu_src0 = pvr_volcanic_pack_pds_doutu_src0_for_dev(
            &device->pdevice->dev_info,
            coeff_usc_exec_offset,
            2U,
            false,
            false);
      }
   }

   pvr_dev_addr_t usc_exec_offset = PVR_DEV_ADDR(
      (pipeline->compute.shader_bo->dev_addr.addr -
       device->heaps.usc_heap->base_addr.addr) +
      pipeline->compute.entry_offset);

   /* Shipping Volcanic compute shaders set DOUTU_SRC0 bit 30 (mode=1) only when
    * the shader uses workgroup barriers; non-barrier shaders default to mode=0.
    * Opt-in PVR_VOLCANIC_MAIN_DOUTU_MODE=0|1 overrides for A/B testing.
    */
   bool main_doutu_mode = uses_barriers;
   const char *doutu_mode_env = getenv("PVR_VOLCANIC_MAIN_DOUTU_MODE");
   if (doutu_mode_env && doutu_mode_env[0] != '\0' && doutu_mode_env[1] == '\0') {
      if (doutu_mode_env[0] == '0')
         main_doutu_mode = false;
      else if (doutu_mode_env[0] == '1')
         main_doutu_mode = true;
   }

   pds_info.doutu_src0 = pvr_volcanic_pack_pds_doutu_src0_for_dev(
      &device->pdevice->dev_info,
      usc_exec_offset,
      pipeline->compute.usc_temps,
      main_doutu_mode,
      false);

   pvr_volcanic_emit_compute_pds(&pds_info, &pds_prog);

   result = pvr_gpu_upload_pds(device,
                               pds_prog.data,
                               pds_prog.data_size_dw,
                               16U,
                               pds_prog.code,
                               pds_prog.code_size_dw,
                               16U,
                               16U,
                               &pipeline->compute.pds_primary);
   if (result != VK_SUCCESS)
      return result;

   pipeline->compute.pds_primary_data_size_dw = pds_prog.data_size_dw;
   pipeline->compute.pds_primary_temps = pds_prog.temps_used;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] compute PDS: usc_va=0x%" PRIx64
              " usc_exec_off=0x%" PRIx64 " coeff_usc_va=0x%" PRIx64
              " coeff_usc_exec_off=0x%" PRIx64 " temps=%u vtxins=%u coeffs=%u "
              "shareds=%u pds_data_off=0x%" PRIx32 "(%udw) pds_code_off=0x%"
              PRIx32 "(%udw)\n",
              pipeline->compute.shader_bo->dev_addr.addr,
              usc_exec_offset.addr,
              coeff_usc_va,
              coeff_usc_exec_offset.addr,
              pipeline->compute.usc_temps,
              pipeline->compute.usc_vtxins,
              pipeline->compute.usc_coeffs,
              pipeline->compute.usc_shareds,
              pipeline->compute.pds_primary.data_offset,
              pds_prog.data_size_dw,
              pipeline->compute.pds_primary.code_offset,
              pds_prog.code_size_dw);
      fprintf(stderr, "[pvr-volcanic]   pds_code:");
      for (uint32_t i = 0U; i < pds_prog.code_size_dw; i++)
         fprintf(stderr, " %08x", pds_prog.code[i]);
      fprintf(stderr, "\n[pvr-volcanic]   pds_data:");
      for (uint32_t i = 0U; i < pds_prog.data_size_dw; i++)
         fprintf(stderr, " %08x", pds_prog.data[i]);
      fprintf(stderr, "\n");
      {
         struct pvr_suballoc_bo *pbo = pipeline->compute.pds_primary.pvr_bo;
         const uint64_t code_va = device->heaps.pds_heap->base_addr.addr +
                                  pipeline->compute.pds_primary.code_offset;
         const uint32_t *code_map = (const uint32_t *)((const uint8_t *)pvr_bo_suballoc_get_map_addr(pbo) +
                                                       (code_va - pbo->dev_addr.addr));
         fprintf(stderr, "[pvr-volcanic]   pds_bo(va=0x%" PRIx64 "): %08x %08x\n",
                 code_va, code_map[0], code_map[1]);
      }
      {
         const uint64_t usc_va = pipeline->compute.shader_bo->dev_addr.addr +
                                 pipeline->compute.entry_offset;
         const uint32_t *usc_map = (const uint32_t *)((const uint8_t *)pvr_bo_suballoc_get_map_addr(pipeline->compute.shader_bo) +
                                                      pipeline->compute.entry_offset);
         fprintf(stderr, "[pvr-volcanic]   usc_bo(va=0x%" PRIx64 "): %08x %08x\n",
                 usc_va, usc_map[0], usc_map[1]);
      }
      if (pipeline->compute.const_pool_count > 0U) {
         fprintf(stderr,
                 "[pvr-volcanic]   const_pool(sh%u..sh%u, count=%u):",
                 pipeline->compute.const_pool_sh_start,
                 pipeline->compute.const_pool_sh_start +
                    pipeline->compute.const_pool_count - 1U,
                 pipeline->compute.const_pool_count);
         for (uint32_t i = 0U; i < pipeline->compute.const_pool_count; i++)
            fprintf(stderr, " %08x", pipeline->compute.const_pool[i]);
         fprintf(stderr, "\n");
      }
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_upload_compute_pds(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   const pco_data *cs_data,
   const VkAllocationCallbacks *allocator)
{
   return pvr_volcanic_upload_compute_pds_ex(
      device,
      pipeline,
      cs_data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count > 0U,
      cs_data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].start,
      cs_data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count > 0U,
      cs_data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start,
      (uint8_t)cs_data->volcanic.wgid_comps,
      cs_data->common.uses.barriers,
      allocator);
}

static void pvr_volcanic_write_pipeline_feedback(
   const void *pNext,
   uint32_t stage_count,
   int64_t pipeline_start_ns,
   const uint64_t *stage_durations,
   bool hit_app_cache,
   bool success)
{
   const VkPipelineCreationFeedbackCreateInfo *fb =
      vk_find_struct_const(pNext, PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
   if (!fb)
      return;

   const VkPipelineCreationFeedbackFlags flags =
      success ? (VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT |
                 (hit_app_cache
                     ? VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT
                     : 0U))
              : 0U;
   const uint64_t total_ns =
      success ? (uint64_t)MAX2(os_time_get_nano() - pipeline_start_ns, 0) : 0U;

   if (fb->pPipelineCreationFeedback) {
      fb->pPipelineCreationFeedback->flags = flags;
      fb->pPipelineCreationFeedback->duration = total_ns;
   }

   if (fb->pPipelineStageCreationFeedbacks) {
      const uint32_t count = MIN2(fb->pipelineStageCreationFeedbackCount, stage_count);
      for (uint32_t s = 0U; s < count; s++) {
         fb->pPipelineStageCreationFeedbacks[s].flags = flags;
         fb->pPipelineStageCreationFeedbacks[s].duration =
            (success && stage_durations) ? stage_durations[s] : 0U;
      }
   }
}

VkResult
pvr_volcanic_compile_compute_nir_ex(struct pvr_device *device,
                                    struct vk_pipeline_layout *layout,
                                    VkShaderStageFlags desc_stage_mask,
                                    nir_shader *cs_nir,
                                    pco_data cs_data,
                                    uint32_t gs_params_sh_start,
                                    uint32_t gs_params_sh_count,
                                    const VkAllocationCallbacks *allocator,
                                    void *mem_ctx,
                                    struct pvr_volcanic_pipeline **pipeline_out)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);

   *pipeline_out = NULL;
   struct pvr_volcanic_pipeline *pipe =
      vk_object_zalloc(&device->vk, allocator, sizeof(*pipe),
                       VK_OBJECT_TYPE_PIPELINE);
   if (!pipe)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pipe->type = PVR_PIPELINE_TYPE_COMPUTE;
   pipe->compute.storage_image_unknown = true;
   if (layout)
      pipe->layout = vk_pipeline_layout_ref(layout);
   pco_get_target_info(dev_info, &pipe->target_info);

   pco_preprocess_nir(ctx, cs_nir, &cs_data);
   pvr_volcanic_scan_compute_storage(pipe, cs_nir, layout);
   pvr_volcanic_init_descriptors_for_stages(&cs_data, cs_nir, desc_stage_mask,
                                            layout, mem_ctx);
   VkResult result = pvr_volcanic_check_descriptors(device, &cs_data, cs_nir);
   if (result != VK_SUCCESS) {
      PVR_PER_ARCH(DestroyPipeline)(pvr_device_to_handle(device),
                                    pvr_volcanic_pipeline_to_handle(pipe),
                                    allocator);
      return result;
   }
   pco_lower_nir(ctx, cs_nir, &cs_data);

   pipe->compute.workgroup_size[0] = cs_nir->info.workgroup_size[0];
   pipe->compute.workgroup_size[1] = cs_nir->info.workgroup_size[1];
   pipe->compute.workgroup_size[2] = cs_nir->info.workgroup_size[2];
   pipe->compute.shared_size = cs_nir->info.shared_size;
   pipe->compute.nir_instr_count = pvr_volcanic_count_nir_instrs(cs_nir);
   pipe->compute.max_instances = volcanic_get_max_instances_per_task(dev_info);
   pipe->compute.gs_params_sh_start = gs_params_sh_start;
   pipe->compute.gs_params_sh_count = gs_params_sh_count;

   pco_shader *shader =
      pvr_volcanic_compile_compute(ctx, dev_info, cs_nir, cs_data, layout, mem_ctx);
   if (!shader || pco_shader_encode_status(shader) != PCO_ENCODE_STATUS_OK) {
      PVR_PER_ARCH(DestroyPipeline)(pvr_device_to_handle(device),
                                    pvr_volcanic_pipeline_to_handle(pipe),
                                    allocator);
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   const pco_data *sdata = pco_shader_data(shader);
   const unsigned bin_size = pco_shader_binary_size(shader);
   const void *bin_data = pco_shader_binary_data(shader);
   if (!bin_size || !bin_data) {
      PVR_PER_ARCH(DestroyPipeline)(pvr_device_to_handle(device),
                                    pvr_volcanic_pipeline_to_handle(pipe),
                                    allocator);
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   const uint32_t min_vtxins = device->volcanic.min_vtxins;
   const bool has_wgid =
      sdata->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count > 0U;
   const uint32_t base_vtxins =
      MAX2(sdata->common.vtxins, has_wgid ? 4U : 0U);
   pipe->compute.usc_temps = sdata->common.temps;
   pipe->compute.usc_vtxins = MAX2(base_vtxins, min_vtxins);
   pipe->compute.usc_coeffs = sdata->common.coeffs;
   pipe->compute.has_workgroup_id = has_wgid;
   pipe->compute.global_shmem = sdata->cs.global_shmem;
   pipe->compute.local_shmem = sdata->cs.local_shmem;
   pipe->compute.global_shmem_sh_start =
      sdata->cs.global_shmem ? sdata->cs.shmem.start : 0U;
   pipe->compute.global_shmem_size =
      sdata->cs.global_shmem
         ? (sdata->cs.global_shmem_size ? sdata->cs.global_shmem_size
                                        : cs_nir->info.shared_size)
         : 0U;
   pipe->compute.uses_barriers = sdata->common.uses.barriers;
   pipe->compute.scratch_info = sdata->common.scratch_info;
   pipe->compute.scratch_size = sdata->common.scratch;
   pipe->compute.spill_info = sdata->common.spill_info;
   pipe->compute.spill_size = sdata->common.spilled_temps * sizeof(uint32_t);
   pipe->compute.point_sampler = sdata->common.point_sampler;
   pipe->compute.push_consts_range = sdata->common.push_consts.range;
   pipe->compute.num_workgroups_range =
      sdata->common.sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS];
   pipe->compute.const_pool_count =
      MIN2(sdata->common.const_pool_count, PCO_VOLCANIC_MAX_CONST_POOL);
   pipe->compute.const_pool_sh_start = sdata->common.const_pool_sh_start;
   if (pipe->compute.const_pool_count > 0U) {
      memcpy(pipe->compute.const_pool, sdata->common.const_pool,
             pipe->compute.const_pool_count * sizeof(uint32_t));
   }
   pipe->compute.usc_shareds =
      MAX2(sdata->common.shareds,
           MAX2(has_wgid ? 8U : 0U, gs_params_sh_start + gs_params_sh_count));
   pipe->compute.usc_base_shareds =
      MAX2(sdata->cs.usc_base_shareds,
           MAX2(has_wgid ? 8U : 0U, gs_params_sh_start + gs_params_sh_count));
   pipe->compute.ubo_sh_span_count =
      MIN2(sdata->cs.ubo_sh_span_count, PCO_VOLCANIC_MAX_UBO_SH_SPANS);
   if (pipe->compute.ubo_sh_span_count > 0U) {
      memcpy(pipe->compute.ubo_sh_spans, sdata->cs.ubo_sh_spans,
             pipe->compute.ubo_sh_span_count * sizeof(pco_ubo_sh_span));
   }
   pipe->compute.entry_offset = sdata->common.entry_offset;
   pipe->compute.has_preamble = sdata->common.uses.preamble;
   pipe->compute.preamble_offset = sdata->common.preamble_offset;
   pipe->compute.preamble_temps = sdata->common.preamble_temps;
   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      if (sdata->common.desc_sets[s].used &&
          (sdata->common.desc_sets[s].range.count ||
           sdata->common.desc_sets[s].dynamic_range.count)) {
         pipe->compute.desc_set_used_mask |= BITFIELD_BIT(s);
         if (sdata->common.desc_sets[s].in_memory)
            pipe->compute.desc_set_in_memory_mask |= BITFIELD_BIT(s);
         pipe->compute.desc_set_ranges[s] = sdata->common.desc_sets[s].range;
         pipe->compute.dynamic_desc_set_ranges[s] =
            sdata->common.desc_sets[s].dynamic_range;
      }
   }

   result = pvr_gpu_upload_usc(device, bin_data, bin_size,
                               cache_line_size,
                               &pipe->compute.shader_bo);
   if (result == VK_SUCCESS)
      result = pvr_volcanic_upload_compute_pds(device, pipe, sdata, allocator);
   if (result != VK_SUCCESS) {
      PVR_PER_ARCH(DestroyPipeline)(pvr_device_to_handle(device),
                                    pvr_volcanic_pipeline_to_handle(pipe),
                                    allocator);
      return result;
   }

   pipe->compute.has_local_id =
      sdata->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count > 0U;
   pipe->compute.local_id_reg =
      sdata->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].start;
   pipe->compute.workgroup_id_reg =
      sdata->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start;
   pipe->compute.wgid_comps = (uint8_t)sdata->volcanic.wgid_comps;
   pipe->compute.binary_copy =
      vk_alloc2(&device->vk.alloc, allocator, bin_size, 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pipe->compute.binary_copy) {
      PVR_PER_ARCH(DestroyPipeline)(pvr_device_to_handle(device),
                                    pvr_volcanic_pipeline_to_handle(pipe),
                                    allocator);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   memcpy(pipe->compute.binary_copy, bin_data, bin_size);
   pipe->compute.binary_size = bin_size;
   pipe->binary_encoded = true;
   *pipeline_out = pipe;
   return VK_SUCCESS;
}

VkResult
pvr_volcanic_compile_compute_nir(struct pvr_device *device,
                                 struct vk_pipeline_layout *layout,
                                 nir_shader *cs_nir,
                                 pco_data cs_data,
                                 uint32_t gs_params_sh_start,
                                 uint32_t gs_params_sh_count,
                                 const VkAllocationCallbacks *allocator,
                                 void *mem_ctx,
                                 struct pvr_volcanic_pipeline **pipeline_out)
{
   return pvr_volcanic_compile_compute_nir_ex(
      device, layout, VK_SHADER_STAGE_COMPUTE_BIT, cs_nir, cs_data,
      gs_params_sh_start, gs_params_sh_count, allocator, mem_ctx, pipeline_out);
}

VkResult PVR_PER_ARCH(CreateComputePipelines)(
   VkDevice _device,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkComputePipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   VkResult batch_result = VK_SUCCESS;

   const bool has_app_cache = (pipelineCache != VK_NULL_HANDLE);
   if (!cache)
      cache = device->volcanic.mem_cache.cache;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkComputePipelineCreateInfo *info = &pCreateInfos[i];
      const int64_t pipeline_start_ns = os_time_get_nano();
      uint64_t stage_duration_ns = 0U;
      struct pvr_volcanic_pipeline *pipeline;
      nir_shader *nir = NULL;
      pco_shader *shader = NULL;
      void *mem_ctx = NULL;
      VkResult result;

      pPipelines[i] = VK_NULL_HANDLE;

      pipeline = vk_object_zalloc(&device->vk,
                                  pAllocator,
                                  sizeof(*pipeline),
                                  VK_OBJECT_TYPE_PIPELINE);
      if (!pipeline) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }

      pipeline->type = PVR_PIPELINE_TYPE_COMPUTE;
      pipeline->compute.storage_image_unknown = true;
      pipeline->pipeline_flags = vk_compute_pipeline_create_flags(info);
      pipeline->layout = vk_pipeline_layout_from_handle(info->layout);
      if (pipeline->layout)
         vk_pipeline_layout_ref(pipeline->layout);

      pco_get_target_info(dev_info, &pipeline->target_info);
      pipeline->binary_encoded = false;
      if (unlikely((device->queues && device->queues[0].kick_prof) ||
                   device->volcanic.draw_attr)) {
         uint32_t words;
         pvr_volcanic_diag_stage_hash_words(&info->stage,
                                            &pipeline->compute.prof_hash,
                                            &words);
      }

      const bool capture_ir =
         (info->flags &
          VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) != 0 ||
         (pipeline->pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) != 0;
      const bool use_cache =
         cache != NULL && !capture_ir &&
         device->volcanic.cdm_bisect == PVR_VOLCANIC_CDM_BISECT_FULL &&
         !getenv("PCO_DEBUG_PRINT");
      blake3_hash cache_key;
      const bool has_cache_key =
         use_cache && pvr_volcanic_hash_compute_pipeline(device, pipeline, info, cache_key);

      if (has_cache_key) {
         bool cache_hit = false;
         struct vk_pipeline_cache_object *obj =
            pvr_volcanic_lookup_binary(device, cache, cache_key, &cache_hit);
         if (obj) {
            struct vk_raw_data_cache_object *raw =
               container_of(obj, struct vk_raw_data_cache_object, base);
            struct pvr_volcanic_cs_cache_header hdr;
            const uint8_t *bin_data = NULL;
            if (pvr_volcanic_deserialize_cs_cache_entry(raw->data, raw->data_size,
                                                        &hdr, &bin_data)) {
               result = pvr_volcanic_restore_cs_pipeline(
                  device, pipeline, &hdr, bin_data, pAllocator);
               vk_pipeline_cache_object_unref(&device->vk, obj);
               if (result != VK_SUCCESS)
                  goto fail;
               pvr_volcanic_write_pipeline_feedback(
                  info->pNext, 1U, pipeline_start_ns, NULL,
                  has_app_cache && cache_hit, true);
               pPipelines[i] = pvr_volcanic_pipeline_to_handle(pipeline);
               continue;
            }
            vk_pipeline_cache_evict_object(cache, obj);
            vk_pipeline_cache_object_unref(&device->vk, obj);
         }
      }

      if (pipeline->pipeline_flags &
          VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
         result = VK_PIPELINE_COMPILE_REQUIRED;
         goto fail;
      }

      mem_ctx = ralloc_context(NULL);
      if (!mem_ctx) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }

      enum pco_encode_status encode_status = PCO_ENCODE_STATUS_NOT_ENCODED;
      const bool robust_buffer_access =
         pvr_volcanic_pipeline_robust_buffer_access(device,
                                                    info->pNext,
                                                    info->stage.pNext);
      const int64_t cs_stage_start_ns = os_time_get_nano();
      struct pvr_diag_op_token diag_cs_tok =
         PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_COMPILE);
      pvr_volcanic_diag_compile_begin_stage(&info->stage);
      struct pvr_volcanic_storage_image_usage storage_usage;
      result = pvr_volcanic_compile_stage_nir(device,
                                              pipeline->pipeline_flags,
                                              &info->stage,
                                              robust_buffer_access,
                                              pipeline->layout,
                                              mem_ctx,
                                              &nir,
                                              &shader,
                                              &pipeline->compute.nir_instr_count,
                                              &encode_status,
                                              &storage_usage);
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_cs_tok);
      stage_duration_ns = (uint64_t)MAX2(os_time_get_nano() - cs_stage_start_ns, 0);
      if (result != VK_SUCCESS)
         goto fail;
      memcpy(pipeline->compute.storage_image_used, storage_usage.used,
             sizeof(storage_usage.used));
      memcpy(pipeline->compute.storage_image_writable, storage_usage.writable,
             sizeof(storage_usage.writable));
      pipeline->compute.storage_image_unknown = storage_usage.unknown;
      if (!shader || encode_status != PCO_ENCODE_STATUS_OK ||
          !pco_shader_binary_size(shader) || !pco_shader_binary_data(shader)) {
         result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
         goto fail;
      }

      assert(pco_ctx_subgroup_size(device->pdevice->pco_ctx) ==
             pipeline->target_info.subgroup_size);

      pipeline->compute.workgroup_size[0] =
         MAX2(nir->info.workgroup_size[0], 1U);
      pipeline->compute.workgroup_size[1] =
         MAX2(nir->info.workgroup_size[1], 1U);
      pipeline->compute.workgroup_size[2] =
         MAX2(nir->info.workgroup_size[2], 1U);
      pipeline->compute.subgroup_size =
         nir->info.api_subgroup_size ? nir->info.api_subgroup_size
                                     : pipeline->target_info.subgroup_size;
      pipeline->compute.max_instances =
         volcanic_get_max_instances_per_task(dev_info);
      pipeline->compute.shared_size = nir->info.shared_size;

      if (info->flags &
             VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR ||
          pipeline->pipeline_flags &
             VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) {
         pipeline->compute.nir_str = nir_shader_as_str(nir, NULL);
         if (!pipeline->compute.nir_str) {
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto fail;
         }
      }

      {
         const enum pvr_volcanic_cdm_bisect_mode bisect =
            device->volcanic.cdm_bisect;
         const bool use_nop_usc =
            (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_USC ||
             bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS ||
             bisect == PVR_VOLCANIC_CDM_BISECT_NOP_USC_T6);
         const bool use_min_dma_st =
            (bisect == PVR_VOLCANIC_CDM_BISECT_MIN_DMA_ST);
         const bool use_dump_probe =
            (bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI0 ||
             bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI1 ||
             bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI2 ||
             bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI3 ||
             bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_CF0 ||
             bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_CF1 ||
             bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_SH0 ||
             bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_CS0);
         static const uint32_t volcanic_ctrl_end_usc[1] = { 0x8000031cU };
         uint32_t min_dma_st_usc[32];
         unsigned min_dma_st_bytes = 0U;
         if (use_min_dma_st || use_dump_probe) {
            unsigned off = 0U;
            {
            /* Minimal 4-instruction (10-11 dword = 40-44 B, temps=3) clean-room
             * SSBO store shader v3 (min_dma_st) and ultra-minimal single-reg
             * dump_* probes (100% bit-identical r1=sr14*4, DMA.ST, CTRL.END):
             *   1. INT.MUL  r1 = sr14 * sc61(4)
             *   2. r2 = sr14 + 1 (min_dma_st)
             *        OR vi0/vi1/vi2/vi3 + sc0 (dump_vi0/vi1/vi2/vi3)
             *        OR MOV cf0/cf1/sh0/cs0 (sf=4 W0) + CTRL.NOP fw=1 (dump_cf0/cf1/sh0/cs0)
             *   3. DMA.ST   *(uint32_t *)(sh0:sh1 + r1) = r2 (4B, SF=4, fset=0, bypass+coh)
             *   4. CTRL.END fence_wait=1 (0x8000071c)
             */
            struct pco_volcanic_int imul = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = PCO_VOLCANIC_CC_ALWAYS,
               .sf = PCO_VOLCANIC_SF_NONE,
               .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .pred_out_en = false,
               .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
               .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_INST_NUM),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 61), /* 4 */
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
            };
            off += pco_volcanic_encode_int(&imul, min_dma_st_usc + off);

            if (use_min_dma_st ||
                bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI0 ||
                bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI1 ||
                bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI2 ||
                bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI3) {
               struct pco_volcanic_reg s0 =
                  pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_INST_NUM);
               uint16_t sc_idx = 33U; /* 1 for min_dma_st */
               if (!use_min_dma_st) {
                  uint16_t vi_idx =
                     (bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI0) ? 0U :
                     (bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI1) ? 1U :
                     (bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_VI2) ? 2U : 3U;
                  s0 = pco_vreg(PCO_VOLCANIC_BANK_VI, vi_idx);
                  sc_idx = 0U; /* + 0 */
               }
               struct pco_volcanic_int iadd = {
                  .op = PCO_VOLCANIC_INT_TEST_NONE,
                  .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
                  .cc = PCO_VOLCANIC_CC_ALWAYS,
                  .sf = PCO_VOLCANIC_SF_NONE,
                  .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
                  .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .dest_mask = true,
                  .pred_out_en = false,
                  .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
                  .dst1 = pco_vreg_none(),
                  .src0 = s0,
                  .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, sc_idx),
                  .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
                  .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
               };
               off += pco_volcanic_encode_int(&iadd, min_dma_st_usc + off);
            } else {
               struct pco_volcanic_reg mov_src =
                  (bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_CF0) ? pco_vreg(PCO_VOLCANIC_BANK_CF, 0) :
                  (bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_CF1) ? pco_vreg(PCO_VOLCANIC_BANK_CF, 1) :
                  (bisect == PVR_VOLCANIC_CDM_BISECT_DUMP_SH0) ? pco_vreg(PCO_VOLCANIC_BANK_SH, 0) :
                                                                 pco_vreg(PCO_VOLCANIC_BANK_CS, 0);
               struct pco_volcanic_mov mv = {
                  .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
                  .cc = PCO_VOLCANIC_CC_EXEC_MASK,
                  .sf = 4U, /* Wait-Fence W0 */
                  .fence_set = 0U,
                  .fence_wait = 0U,
                  .elem_size = 0U,
                  .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
                  .src = mov_src,
                  .bst_len = pco_vreg_none(),
                  .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
                  .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
                  .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
               };
               off += pco_volcanic_encode_mov(&mv, min_dma_st_usc + off);

               const struct pco_volcanic_ctrl nop_w1 = {
                  .op = PCO_VOLCANIC_CTRL_NOP,
                  .fence_wait = 1U,
               };
               off += pco_volcanic_encode_ctrl(&nop_w1, min_dma_st_usc + off);
            }

            struct pco_volcanic_dma st = {
               .op = PCO_VOLCANIC_DMA_ST,
               .cc = PCO_VOLCANIC_CC_ALWAYS,
               .sf = 4U, /* SF_SET(0): Wait-Fence 0 */
               .fence_set = 0U,
               .fence_wait = 0U,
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
            off += pco_volcanic_encode_dma(&st, min_dma_st_usc + off);

            struct pco_volcanic_ctrl end = {
               .op = PCO_VOLCANIC_CTRL_END,
               .fence_wait = 1U, /* wait on Wait-Fence 0 */
            };
            off += pco_volcanic_encode_ctrl(&end, min_dma_st_usc + off);
            }
            assert(off <= ARRAY_SIZE(min_dma_st_usc));
            min_dma_st_bytes = off * sizeof(uint32_t);
         }
         const pco_data *cs_data = pco_shader_data(shader);
         const unsigned bin_size = use_nop_usc                      ? sizeof(volcanic_ctrl_end_usc) :
                                   (use_min_dma_st || use_dump_probe) ? min_dma_st_bytes :
                                                                        pco_shader_binary_size(shader);
         const void *bin_data = use_nop_usc                      ? (const void *)volcanic_ctrl_end_usc :
                                (use_min_dma_st || use_dump_probe) ? (const void *)min_dma_st_usc :
                                                                     pco_shader_binary_data(shader);

         pipeline->compute.usc_temps =
            (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_USC ||
             bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS)
               ? 0U
               : (use_min_dma_st || use_dump_probe) ? 3U
                                                    : cs_data->common.temps;
         const uint32_t min_vtxins = device->volcanic.min_vtxins;
         const bool has_wgid =
            cs_data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count > 0U;
         const uint32_t base_vtxins =
            MAX2(cs_data->common.vtxins, has_wgid ? 4U : 0U);
         pipeline->compute.usc_vtxins =
            (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS)
               ? 0U
               : MAX2(base_vtxins, min_vtxins);
         pipeline->compute.usc_coeffs =
            (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS)
               ? 0U
               : cs_data->common.coeffs;
         pipeline->compute.has_workgroup_id =
            (bisect != PVR_VOLCANIC_CDM_BISECT_NOP_PDS) && has_wgid;
         pipeline->compute.global_shmem = cs_data->cs.global_shmem;
         pipeline->compute.local_shmem = cs_data->cs.local_shmem;
         pipeline->compute.global_shmem_sh_start =
            cs_data->cs.global_shmem ? cs_data->cs.shmem.start : 0U;
         pipeline->compute.global_shmem_size =
            cs_data->cs.global_shmem
               ? (cs_data->cs.global_shmem_size ? cs_data->cs.global_shmem_size
                                                : pipeline->compute.shared_size)
               : 0U;
         pipeline->compute.uses_barriers = cs_data->common.uses.barriers;
         pipeline->compute.scratch_info = cs_data->common.scratch_info;
         pipeline->compute.scratch_size = cs_data->common.scratch;
         pipeline->compute.spill_info = cs_data->common.spill_info;
         pipeline->compute.spill_size = cs_data->common.spilled_temps * sizeof(uint32_t);
         pipeline->compute.point_sampler = cs_data->common.point_sampler;
         pipeline->compute.push_consts_range = cs_data->common.push_consts.range;
         pipeline->compute.num_workgroups_range =
            cs_data->common.sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS];
         pipeline->compute.const_pool_count =
            MIN2(cs_data->common.const_pool_count, PCO_VOLCANIC_MAX_CONST_POOL);
         pipeline->compute.const_pool_sh_start =
            cs_data->common.const_pool_sh_start;
         if (pipeline->compute.const_pool_count > 0U) {
            memcpy(pipeline->compute.const_pool,
                   cs_data->common.const_pool,
                   pipeline->compute.const_pool_count * sizeof(uint32_t));
         }
         pipeline->compute.usc_shareds =
            MAX2(cs_data->common.shareds,
                 pipeline->compute.has_workgroup_id ? 8U : 0U);
         pipeline->compute.usc_base_shareds =
            MAX2(cs_data->cs.usc_base_shareds,
                 pipeline->compute.has_workgroup_id ? 8U : 0U);
         pipeline->compute.ubo_sh_span_count =
            MIN2(cs_data->cs.ubo_sh_span_count, PCO_VOLCANIC_MAX_UBO_SH_SPANS);
         if (pipeline->compute.ubo_sh_span_count > 0U) {
            memcpy(pipeline->compute.ubo_sh_spans, cs_data->cs.ubo_sh_spans,
                   pipeline->compute.ubo_sh_span_count * sizeof(pco_ubo_sh_span));
         }
         pipeline->compute.entry_offset =
            (use_nop_usc || use_min_dma_st || use_dump_probe)
               ? 0U
               : cs_data->common.entry_offset;
         if (!use_nop_usc && !use_min_dma_st && !use_dump_probe &&
             cs_data->common.uses.preamble) {
            pipeline->compute.has_preamble = true;
            pipeline->compute.preamble_offset = cs_data->common.preamble_offset;
            pipeline->compute.preamble_temps = cs_data->common.preamble_temps;
         }

         for (unsigned s = 0; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
            if (cs_data->common.desc_sets[s].used &&
                (cs_data->common.desc_sets[s].range.count ||
                 cs_data->common.desc_sets[s].dynamic_range.count)) {
               pipeline->compute.desc_set_used_mask |= BITFIELD_BIT(s);
               if (cs_data->common.desc_sets[s].in_memory)
                  pipeline->compute.desc_set_in_memory_mask |= BITFIELD_BIT(s);
               pipeline->compute.desc_set_ranges[s] =
                  cs_data->common.desc_sets[s].range;
               pipeline->compute.dynamic_desc_set_ranges[s] =
                  cs_data->common.desc_sets[s].dynamic_range;
            }
         }

         if (!bin_size || !bin_data) {
            result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
            goto fail;
         }
         result = pvr_gpu_upload_usc(device,
                                     bin_data,
                                     bin_size,
                                     cache_line_size,
                                     &pipeline->compute.shader_bo);
         if (result == VK_SUCCESS) {
            result = pvr_volcanic_upload_compute_pds(device,
                                                     pipeline,
                                                     cs_data,
                                                     pAllocator);
         }
         if (result != VK_SUCCESS)
            goto fail;

         pipeline->compute.binary_copy =
            vk_alloc2(&device->vk.alloc,
                      pAllocator,
                      bin_size,
                      8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!pipeline->compute.binary_copy) {
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto fail;
         }
         memcpy(pipeline->compute.binary_copy, bin_data, bin_size);
         pipeline->compute.binary_size = bin_size;
         pipeline->compute.has_local_id =
            cs_data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count > 0U;
         pipeline->compute.local_id_reg =
            cs_data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].start;
         pipeline->compute.workgroup_id_reg =
            cs_data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start;
         pipeline->compute.wgid_comps = (uint8_t)cs_data->volcanic.wgid_comps;
         pipeline->binary_encoded = true;

         if (has_cache_key) {
            struct pvr_volcanic_cs_cache_header hdr;
            pvr_volcanic_fill_cs_cache_header(&hdr, pipeline);
            size_t hdr_size = 0U;
            size_t total_size = 0U;
            if (pvr_volcanic_cs_cache_header_size(&hdr, &hdr_size)) {
               total_size = hdr_size;
               if (pvr_cache_add_size(&total_size, bin_size)) {
                  uint8_t *blob_buf = ralloc_size(mem_ctx, total_size);
                  if (blob_buf) {
                     const size_t written =
                        pvr_volcanic_serialize_cs_cache_header(blob_buf, &hdr);
                     assert(written == hdr_size);
                     memcpy(blob_buf + written, bin_data, bin_size);
                     pvr_volcanic_cache_binary(device, cache, cache_key,
                                               blob_buf, total_size);
                  }
               }
            }
         }
         if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
            const uint32_t *uw = (const uint32_t *)bin_data;
            uint32_t udw = bin_size / sizeof(uint32_t);
            fprintf(stderr, "[pvr-volcanic]   usc_bin(%uB/%udw):", bin_size, udw);
            for (uint32_t u = 0; u < udw; u++)
               fprintf(stderr, " %08x", uw[u]);
            fprintf(stderr, "\n");
         }
      }

      ralloc_free(mem_ctx);

      pvr_volcanic_write_pipeline_feedback(
         info->pNext, 1U, pipeline_start_ns, &stage_duration_ns, false, true);
      pPipelines[i] = pvr_volcanic_pipeline_to_handle(pipeline);
      continue;

fail:
      pvr_volcanic_write_pipeline_feedback(
         info->pNext, 1U, pipeline_start_ns, NULL, false, false);
      ralloc_free(mem_ctx);
      PVR_PER_ARCH(DestroyPipeline)(_device, pvr_volcanic_pipeline_to_handle(pipeline),
                                    pAllocator);
      if (batch_result == VK_SUCCESS ||
          (batch_result == VK_PIPELINE_COMPILE_REQUIRED && result < 0))
         batch_result = result;
      if (vk_compute_pipeline_create_flags(info) &
          VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT) {
         for (++i; i < createInfoCount; ++i)
            pPipelines[i] = VK_NULL_HANDLE;
         break;
      }
   }

   return batch_result;
}

/* Prepare only layouts that reduce to one static, per-vertex DMA. Do this
 * after VI assignment and USC relocation, including cache hits and GPL links.
 */
static void
pvr_volcanic_prepare_vertex_span(const struct pvr_device_info *dev_info,
                                 struct pvr_volcanic_pipeline *pipeline)
{
   struct pvr_volcanic_vertex_span *span = &pipeline->graphics.vertex_span;
   const struct pvr_volcanic_vertex_pds_info *info = &pipeline->graphics.vertex_pds_info;
   span->bytes = 0;
   if (pipeline->graphics.dynamic_stride || info->has_vertex_id ||
       info->has_instance_id || info->has_base_vertex || info->has_base_instance ||
       info->has_draw_id)
      return;

   const struct pvr_volcanic_vertex_attrib *attrs = pipeline->graphics.vertex_attribs;
   uint32_t order[8], count = 0;
   for (unsigned i = 0; i < pipeline->graphics.vertex_attrib_count; i++) {
      if (!attrs[i].vi_dwords)
         continue;
      if (count == ARRAY_SIZE(order))
         return;
      unsigned j = count++;
      while (j && attrs[order[j - 1]].vi_start > attrs[i].vi_start) {
         order[j] = order[j - 1];
         j--;
      }
      order[j] = i;
   }
   if (!count)
      return;

   const unsigned first = order[0];
   const uint32_t binding = attrs[first].binding;
   if (binding >= PVR_VOLCANIC_MAX_VERTEX_BINDINGS)
      return;
   uint32_t words = 0;
   for (unsigned i = 0; i < count; i++) {
      const unsigned a = order[i];
      if (attrs[a].binding != binding || attrs[a].vi_dwords > 8 - words ||
          attrs[a].vi_start != attrs[first].vi_start + words ||
          attrs[a].offset != (uint64_t)attrs[first].offset + 4 * words)
         return;
      words += attrs[a].vi_dwords;
   }

   for (unsigned i = 0; i < pipeline->graphics.vertex_binding_count; i++) {
      if (pipeline->graphics.vertex_bindings[i].binding != binding)
         continue;
      if (pipeline->graphics.vertex_bindings[i].input_rate != VK_VERTEX_INPUT_RATE_VERTEX)
         return;

      const struct pvr_volcanic_vertex_vbo_dma dma = {
         .stride = pipeline->graphics.vertex_bindings[i].stride,
         .copy_dwords = words,
         .dst_vi_offset = attrs[first].vi_start,
      };
      struct pvr_volcanic_compute_pds_prog prog;
      pvr_volcanic_emit_vertex_pds_vbo_multi(dev_info, &dma, 1, info, 0, 0, &prog);
      if (prog.data_size_dw != ARRAY_SIZE(span->data) ||
          prog.code_size_dw != ARRAY_SIZE(span->code))
         return;
      span->binding = binding;
      span->offset = attrs[first].offset;
      span->bytes = 4 * words;
      memcpy(span->data, prog.data, sizeof(span->data));
      memcpy(span->code, prog.code, sizeof(span->code));
      return;
   }
}

static VkResult pvr_volcanic_upload_vertex_pds_from_info(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   const struct pvr_volcanic_vertex_pds_info *in_info)
{
   struct pvr_volcanic_vertex_pds_info pds_info = *in_info;
   struct pvr_volcanic_compute_pds_prog pds_prog = { 0 };
   VkResult result;

   /* Volcanic PCO VTXIN bank encodes 0..127 (7 bits); DCE_SHADER_STATE0
    * clamps input_size_m1 at 31 while usc_unified_size allocates pairs up to
    * 254 dwords.
    */
   if (pipeline->graphics.vs_usc_vtxins > 128U)
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "Volcanic VS requires %u input dwords (maximum 128)",
                       pipeline->graphics.vs_usc_vtxins);

   const pvr_dev_addr_t usc_exec_offset = PVR_DEV_ADDR(
      (pipeline->graphics.vs_shader_bo->dev_addr.addr -
       device->heaps.usc_heap->base_addr.addr) +
      pipeline->graphics.vs_entry_offset);

   pds_info.usc_exec_offset = usc_exec_offset;
   pds_info.usc_temps = pipeline->graphics.vs_usc_temps;
   pipeline->graphics.vertex_pds_info = pds_info;
   pvr_volcanic_prepare_vertex_span(&device->pdevice->dev_info, pipeline);

   pvr_volcanic_emit_vertex_pds(&device->pdevice->dev_info, &pds_info, &pds_prog);

   result = pvr_gpu_upload_pds(device,
                               pds_prog.data,
                               pds_prog.data_size_dw,
                               16U,
                               pds_prog.code,
                               pds_prog.code_size_dw,
                               16U,
                               16U,
                               &pipeline->graphics.vs_pds_primary);
   if (result != VK_SUCCESS)
      return result;

   pipeline->graphics.vs_pds_data_size_dw = pds_prog.data_size_dw;
   pipeline->graphics.vs_pds_temps = pds_prog.temps_used;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] vertex PDS: usc_va=0x%" PRIx64
              " usc_exec_off=0x%" PRIx64 " temps=%u vtxins=%u vtxouts=%u"
              " pds_data_off=0x%" PRIx32 "(%udw) pds_code_off=0x%" PRIx32
              "(%udw) code=",
              pipeline->graphics.vs_shader_bo->dev_addr.addr,
              usc_exec_offset.addr,
              pipeline->graphics.vs_usc_temps,
              pipeline->graphics.vs_usc_vtxins,
              pipeline->graphics.vs_usc_vtxouts,
              pipeline->graphics.vs_pds_primary.data_offset,
              pds_prog.data_size_dw,
              pipeline->graphics.vs_pds_primary.code_offset,
              pds_prog.code_size_dw);
      for (uint32_t i = 0U; i < pds_prog.code_size_dw; i++)
         fprintf(stderr, "%s%08x", i ? " " : "", pds_prog.code[i]);
      fprintf(stderr, "\n");
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_upload_vertex_pds(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   const pco_data *vs_data)
{
   struct pvr_volcanic_vertex_pds_info pds_info = { 0 };

   if (vs_data->common.sys_vals[SYSTEM_VALUE_VERTEX_ID_ZERO_BASE].count > 0U) {
      pds_info.has_vertex_id = true;
      pds_info.vertex_id_reg =
         vs_data->common.sys_vals[SYSTEM_VALUE_VERTEX_ID_ZERO_BASE].start;
   } else if (vs_data->common.sys_vals[SYSTEM_VALUE_VERTEX_ID].count > 0U) {
      pds_info.has_vertex_id = true;
      pds_info.vertex_id_reg =
         vs_data->common.sys_vals[SYSTEM_VALUE_VERTEX_ID].start;
   }

   if (vs_data->common.sys_vals[SYSTEM_VALUE_INSTANCE_ID].count > 0U) {
      pds_info.has_instance_id = true;
      pds_info.instance_id_reg =
         vs_data->common.sys_vals[SYSTEM_VALUE_INSTANCE_ID].start;
   }

   pds_info.has_base_vertex = vs_data->common.sys_vals[SYSTEM_VALUE_BASE_VERTEX].count != 0;
   pds_info.base_vertex_reg = vs_data->common.sys_vals[SYSTEM_VALUE_BASE_VERTEX].start;
   pds_info.has_base_instance = vs_data->common.sys_vals[SYSTEM_VALUE_BASE_INSTANCE].count != 0;
   pds_info.base_instance_reg = vs_data->common.sys_vals[SYSTEM_VALUE_BASE_INSTANCE].start;
   pds_info.has_draw_id = vs_data->common.sys_vals[SYSTEM_VALUE_DRAW_ID].count != 0;
   pds_info.draw_id_reg = vs_data->common.sys_vals[SYSTEM_VALUE_DRAW_ID].start;

   return pvr_volcanic_upload_vertex_pds_from_info(device, pipeline, &pds_info);
}

static VkResult pvr_volcanic_upload_fragment_pds(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   bool sample_rate,
   uint32_t samples)
{
   struct pvr_volcanic_compute_pds_prog pds_prog = { 0 };
   VkResult result;

   const pvr_dev_addr_t usc_exec_offset = PVR_DEV_ADDR(
      (pipeline->graphics.fs_shader_bo->dev_addr.addr -
       device->heaps.usc_heap->base_addr.addr) +
      pipeline->graphics.fs_entry_offset);

   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t cdm_csf =
      PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U);
   uint32_t pds_temps = pipeline->graphics.fs_usc_temps;
   /* CSF4 and CSF5 encode sample rate differently, but both allocate TEMP
    * per pixel. Scale the per-invocation count before packing register pairs.
    */
   if (cdm_csf <= 5U && sample_rate && samples > 1U)
      pds_temps = MIN2(pds_temps * samples, 254U);

   pvr_volcanic_emit_fragment_pds(dev_info,
                                  usc_exec_offset,
                                  pds_temps,
                                  sample_rate,
                                  &pds_prog);
   assert(pds_prog.data_size_dw == 3U && pds_prog.code_size_dw == 1U &&
          pds_prog.code[0] == 0xf4001002U);

   /* Hardware TA_PIXEL_SHADER_TABLE_ENTRY0.pds_shader_base expects the same
    * contiguous 36B (9-dword, 16B-aligned) combined Fragment-Primary PDS blob
    * as CR_PDS_BGND0_BASE.shader_addr: fixed 32B data (dw[0..2] = DOUTU data,
    * dw[3..7] = 0) followed by DOUTU code (0xf4001002) at +0x20.
    */
   uint32_t fs_blob[9] = { 0 };
   fs_blob[0] = pds_prog.data[0];
   fs_blob[1] = pds_prog.data[1];
   fs_blob[2] = 0U;
   fs_blob[8] = pds_prog.code[0];
   memcpy(pipeline->graphics.fs_pds_blob, fs_blob, sizeof(fs_blob));

   result = pvr_gpu_upload_pds(device,
                               fs_blob,
                               ARRAY_SIZE(fs_blob),
                               16U,
                               NULL,
                               0U,
                               0U,
                               16U,
                               &pipeline->graphics.fs_pds_primary);
   if (result != VK_SUCCESS)
      return result;

   /* ENTRY1.pds_data_size and pds_temp_size describe the texture/uniform PDS
    * (ENTRY0.pds_tex_unicode_base), not the primary shader blob.
    */
   pipeline->graphics.fs_pds_data_size_dw = 0U;
   pipeline->graphics.fs_pds_temps = 0U;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] fragment PDS: usc_va=0x%" PRIx64
              " usc_exec_off=0x%" PRIx64 " temps=%u coeffs=%u shareds=%u"
              " pds_blob_off=0x%" PRIx32 "(9dw) fs_blob:",
              pipeline->graphics.fs_shader_bo->dev_addr.addr,
              usc_exec_offset.addr,
              pipeline->graphics.fs_usc_temps,
              pipeline->graphics.fs_usc_coeffs,
              pipeline->graphics.fs_usc_shareds,
              pipeline->graphics.fs_pds_primary.data_offset);
      for (uint32_t i = 0U; i < ARRAY_SIZE(fs_blob); i++)
         fprintf(stderr, " %08x", fs_blob[i]);
      fprintf(stderr, "\n");
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_upload_coeff_programs(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   struct pvr_volcanic_coeff_pds_info *info,
   struct pvr_volcanic_coeff_pds_mapped_info *mapped)
{
   assert((info != NULL) != (mapped != NULL));
   bool flat = info && info->flat;
   if (mapped) {
      for (unsigned i = 0; i < mapped->entry_count; i++)
         flat |= mapped->entries[i].flat;
   }

   /* DOUTI embeds the vertex. Only FIRST with dynamic triangle topology
    * can need two programs; keep both immutable for concurrent draws.
    */
   const VkPrimitiveTopology topology = pipeline->graphics.topology;
   const bool last = pipeline->graphics.provoking_last;
   const bool dynamic_fan =
      flat && !last &&
      BITSET_TEST(pipeline->graphics.dynamic_states,
                  MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) &&
      (topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST ||
       topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
       topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN);

   for (unsigned i = 0; i < (dynamic_fan ? 2 : 1); i++) {
      const uint32_t vertex =
         dynamic_fan ? i : pvr_volcanic_flat_vertex(topology, last);
      struct pvr_volcanic_compute_pds_prog prog;
      if (mapped) {
         mapped->flat_vertex = vertex;
         pvr_volcanic_emit_coeff_pds_mapped(mapped, &prog);
      } else {
         info->flat_vertex = vertex;
         pvr_volcanic_emit_coeff_pds(info, &prog);
      }

      /* Type-4 blob: PSTBL points at the data preceding the code. */
      struct pvr_pds_upload *upload = i ? &pipeline->graphics.fs_coeff_pds_fan
                                        : &pipeline->graphics.fs_coeff_pds;
      VkResult result = pvr_gpu_upload_pds(device,
                                           prog.data,
                                           prog.data_size_dw,
                                           16U,
                                           prog.code,
                                           prog.code_size_dw,
                                           16U,
                                           16U,
                                           upload);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_upload_coeff_pds(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline)
{
   if (!pipeline->graphics.fs_usc_coeffs)
      return VK_SUCCESS;
   struct pvr_volcanic_coeff_pds_info info = {
      .smooth = pipeline->graphics.vs_f32_linear,
      .flat = pipeline->graphics.vs_f32_flat,
      .npc = pipeline->graphics.vs_f32_npc,
      .emit_z = pipeline->graphics.fs_uses_z,
      .emit_w = pipeline->graphics.fs_uses_w,
      .emit_prim_id = pipeline->graphics.generate_prim_id,
      .bias_z = pvr_volcanic_bias_feedback_z(pipeline),
   };
   if (!info.smooth && !info.flat && !info.npc && !info.emit_z &&
       !info.emit_w && !info.emit_prim_id)
      return VK_SUCCESS;
   return pvr_volcanic_upload_coeff_programs(device, pipeline, &info, NULL);
}

static VkResult pvr_volcanic_upload_encoded_graphics_shader(
   struct pvr_device *device, const VkAllocationCallbacks *allocator, pco_shader *shader,
   struct pvr_suballoc_bo **bo, uint8_t **binary, uint32_t *size)
{
   if (!shader)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   *size = pco_shader_binary_size(shader);
   const void *data = pco_shader_binary_data(shader);
   if (pco_shader_encode_status(shader) != PCO_ENCODE_STATUS_OK || !*size || !data)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   *binary = vk_alloc2(&device->vk.alloc, allocator, *size, 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!*binary)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   memcpy(*binary, data, *size);
   return pvr_gpu_upload_usc(device, data, *size,
                             pvr_get_slc_cache_line_size(&device->pdevice->dev_info), bo);
}

static VkResult pvr_volcanic_upload_graphics_shader(
   struct pvr_device *device, const VkAllocationCallbacks *allocator, pco_shader *shader,
   struct pvr_suballoc_bo **bo, uint8_t **binary, uint32_t *size)
{
   if (!shader)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   pco_ctx *ctx = device->pdevice->pco_ctx;
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   return pvr_volcanic_upload_encoded_graphics_shader(device, allocator, shader,
                                                      bo, binary, size);
}

static void
pvr_volcanic_setup_gpl_fs_data(struct pvr_volcanic_pipeline *pipeline,
                               pco_data *fs_data,
                               nir_shader *fs_nir,
                               struct vk_pipeline_layout *stage_layout,
                               unsigned clip_xy_loc)
{
   /* Allocate independent FS coefficients, linked to the VS via PDS DOUTI. */
   pvr_volcanic_setup_builtin_coeffs(pipeline, fs_data, NULL, fs_nir);

   pipeline->graphics.fs_gpl_input_count = 0U;
   pipeline->graphics.fs_gpl_uses_clip_xy = false;
   pipeline->graphics.fs_gpl_clip_xy_cf = 0U;
   for (unsigned loc = VARYING_SLOT_VAR0; loc < VARYING_SLOT_MAX; loc++) {
      nir_variable *var = nir_find_variable_with_location(fs_nir, nir_var_shader_in, loc);
      if (!var)
         continue;
      const unsigned comps = glsl_get_components(var->type);
      const pco_range range = {
         .start = fs_data->common.coeffs,
         .count = comps * 3U,
      };
      fs_data->fs.varyings[loc] = range;
      fs_data->common.coeffs += range.count;
      if (loc == clip_xy_loc) {
         pipeline->graphics.fs_gpl_uses_clip_xy = true;
         pipeline->graphics.fs_gpl_clip_xy_cf = (uint16_t)range.start;
      } else if (pipeline->graphics.fs_gpl_input_count < PVR_VOLCANIC_MAX_GPL_VARYINGS) {
         enum glsl_interp_mode mode = var->data.interpolation;
         if (mode == INTERP_MODE_NONE)
            mode = INTERP_MODE_SMOOTH;
         pipeline->graphics.fs_gpl_inputs[pipeline->graphics.fs_gpl_input_count++] =
            (struct pvr_volcanic_gpl_fs_input){
               .slot = (uint8_t)loc,
               .cf_start = (uint16_t)range.start,
               .comps = (uint8_t)comps,
               .interp = (uint8_t)mode,
            };
      }
   }

   if (BITSET_TEST(fs_nir->info.system_values_read, SYSTEM_VALUE_FRONT_FACE)) {
      fs_data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE] = (pco_range){
         .start = fs_data->common.shareds,
         .count = 1U,
      };
      fs_data->common.shareds += 1U;
   }

   if (!fs_data->fs.uses.no_isp_feedback ||
       fs_data->fs.meta_present.color_write_enable ||
       pvr_volcanic_nir_uses_fs_meta(fs_nir) ||
       (fs_nir->info.inputs_read & VARYING_BIT_POS) ||
       BITSET_TEST(fs_nir->info.system_values_read, SYSTEM_VALUE_FRAG_COORD) ||
       BITSET_TEST(fs_nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_POS) ||
       BITSET_TEST(fs_nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN)) {
      fs_data->fs.meta = (pco_range){
         .start = fs_data->common.shareds,
         .count = 1U,
      };
      fs_data->common.shareds += 1U;
   }

   pvr_volcanic_setup_descriptors(fs_data, fs_nir->info.stage, stage_layout);
   pvr_volcanic_setup_fs_sg_shmem(fs_data);
   pvr_volcanic_alloc_shader_constants(fs_data, fs_nir->info.stage);
   pipeline->graphics.fs_view_index = pvr_volcanic_alloc_view_index(fs_data, fs_nir);
}

struct pvr_volcanic_pre_pp_src {
   nir_shader *(*rebuild)(const struct pvr_volcanic_pre_pp_src *src,
                          void *mem_ctx);
   nir_shader *cloned_nir;

   struct pvr_device *device;
   pco_ctx *ctx;
   struct pvr_volcanic_pipeline *pipeline;
   const VkGraphicsPipelineCreateInfo *info;
   VkPipelineCreateFlags2KHR pipeline_flags;

   const VkPipelineShaderStageCreateInfo *vs_stage;
   const VkPipelineShaderStageCreateInfo *fs_stage;
   struct vk_pipeline_layout *vs_layout;
   struct vk_pipeline_layout *fs_layout;

   const void *vs_blob;
   size_t vs_blob_size;
   const void *fs_blob;
   size_t fs_blob_size;

   const pco_data *fs_data_init;
   const pco_data *clamp_fs_data;
   const uint8_t *in_types;
   const uint8_t *in_comps;
   const bool *in_used;

   bool is_fs;
   bool stop_before_lower;
   bool vs_robust;
   bool fs_robust;
   bool desc_in_memory;
   bool depth_only;
   bool has_xfb;
   bool allow_psiz;
   bool sample_shading;
   uint32_t samples;
   uint32_t vp_start;
   uint32_t vp_count;
   unsigned clip_xy_loc;
   unsigned gpl_vs_clip_xy_loc;
};

static void
pvr_volcanic_save_draw_pre_pp_data(const nir_shader *nir,
                                   const pco_data *data,
                                   pco_data *pre_pp_data,
                                   void *mem_ctx)
{
   if (!nir || nir->info.internal)
      return;
   pvr_volcanic_save_draw_desc_data(pre_pp_data, data, mem_ctx);
}

static nir_shader *
pvr_volcanic_resolve_pre_pp_nir(const struct pvr_volcanic_pre_pp_src *src,
                                void *mem_ctx)
{
   if (!src)
      return NULL;
   if (src->cloned_nir)
      return src->cloned_nir;
   if (src->rebuild)
      return src->rebuild(src, mem_ctx);
   return NULL;
}

static enum pipe_format
pvr_volcanic_gpl_identity_pipe_format(uint8_t base_type, uint8_t comps);
static void
pvr_volcanic_gpl_lower_vs(pco_ctx *ctx, nir_shader *vs, pco_data *data);

static void
pvr_volcanic_apply_gpl_vs_attrib_formats(pco_data *vs_data,
                                         const uint8_t *in_types,
                                         const uint8_t *in_comps,
                                         const bool *in_used)
{
   for (unsigned vk_loc = 0U; vk_loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; vk_loc++) {
      if (!in_used[vk_loc])
         continue;
      vs_data->vs.attrib_formats[VERT_ATTRIB_GENERIC0 + vk_loc] =
         pvr_volcanic_gpl_identity_pipe_format(in_types[vk_loc], in_comps[vk_loc]);
   }
}

static void
pvr_volcanic_apply_gpl_fs_in_interp(nir_shader *fs_nir)
{
   nir_foreach_shader_in_variable (in_var, fs_nir) {
      if (in_var->data.location == VARYING_SLOT_POS ||
          in_var->data.location == VARYING_SLOT_PNTC) {
         in_var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      } else if (in_var->data.interpolation == INTERP_MODE_NONE) {
         in_var->data.interpolation = INTERP_MODE_SMOOTH;
      }
   }
}

static nir_shader *
pvr_volcanic_load_stage_nir(struct pvr_device *device,
                            pco_ctx *ctx,
                            VkPipelineCreateFlags2KHR pipeline_flags,
                            const VkPipelineShaderStageCreateInfo *stage,
                            const void *blob,
                            size_t blob_size,
                            void *mem_ctx)
{
   if (blob && blob_size) {
      struct blob_reader r;
      blob_reader_init(&r, blob, blob_size);
      return nir_deserialize(mem_ctx, pco_ctx_nir_options(ctx), &r);
   }
   if (!stage)
      return NULL;
   nir_shader *nir = NULL;
   VkResult res = vk_pipeline_shader_stage_to_nir(&device->vk,
                                                  pipeline_flags,
                                                  stage,
                                                  pco_ctx_spirv_options(ctx),
                                                  pco_ctx_nir_options(ctx),
                                                  mem_ctx,
                                                  &nir);
   return res == VK_SUCCESS ? nir : NULL;
}

static nir_shader *
pvr_volcanic_rebuild_clamp_fs_pre_pp(const struct pvr_volcanic_pre_pp_src *src,
                                     void *mem_ctx)
{
   void *tmp_ctx = ralloc_context(NULL);
   if (!tmp_ctx)
      return NULL;
   nir_shader *nir = pvr_volcanic_load_stage_nir(src->device, src->ctx, 0, NULL,
                                                 src->fs_blob, src->fs_blob_size,
                                                 mem_ctx);
   if (!nir) {
      ralloc_free(tmp_ctx);
      return NULL;
   }
   pco_data tmp_data = { 0 };
   pvr_volcanic_save_draw_desc_data(&tmp_data, src->clamp_fs_data, tmp_ctx);
   if (src->desc_in_memory)
      pvr_volcanic_keep_draw_desc_in_memory(&tmp_data);
   src->pipeline->graphics.fs_fragcoord_vp_start = src->vp_start;
   src->pipeline->graphics.fs_fragcoord_vp_count = src->vp_count;
   lower_fragment_ex(src->pipeline, src->ctx, NULL, nir, &tmp_data, true);
   if (src->clip_xy_loc != ~0U)
      pvr_volcanic_reapply_fs_fragcoord_xy(src->pipeline, nir, &tmp_data,
                                           src->clip_xy_loc);
   ralloc_free(tmp_ctx);
   return nir;
}

static nir_shader *
pvr_volcanic_rebuild_gpl_vs_pre_pp(const struct pvr_volcanic_pre_pp_src *src,
                                   void *mem_ctx)
{
   void *tmp_ctx = ralloc_context(NULL);
   if (!tmp_ctx)
      return NULL;
   nir_shader *vs_nir = pvr_volcanic_load_stage_nir(src->device, src->ctx,
                                                    src->pipeline_flags,
                                                    src->vs_stage, NULL, 0,
                                                    mem_ctx);
   if (!vs_nir) {
      ralloc_free(tmp_ctx);
      return NULL;
   }
   pco_data tmp_data = {
      .common = { .robust_buffer_access = src->vs_robust },
   };
   pco_preprocess_nir(src->ctx, vs_nir, &tmp_data);
   if (pvr_volcanic_lower_xfb(vs_nir, &tmp_data, src->pipeline) != VK_SUCCESS ||
       pvr_volcanic_init_descriptors(src->device, &tmp_data, vs_nir,
                                     src->vs_layout, tmp_ctx) != VK_SUCCESS) {
      ralloc_free(tmp_ctx);
      return NULL;
   }
   pvr_volcanic_apply_gpl_vs_attrib_formats(&tmp_data, src->in_types,
                                            src->in_comps, src->in_used);
   if (src->stop_before_lower) {
      ralloc_free(tmp_ctx);
      return vs_nir;
   }
   if (src->desc_in_memory)
      pvr_volcanic_keep_draw_desc_in_memory(&tmp_data);
   pvr_volcanic_gpl_lower_vs(src->ctx, vs_nir, &tmp_data);
   if (src->clip_xy_loc != ~0U) {
      nir_variable *out_clip =
         nir_variable_create(vs_nir, nir_var_shader_out, glsl_vec2_type(),
                             "gpl_clip_xy");
      out_clip->data.location = src->clip_xy_loc;
      out_clip->data.interpolation = INTERP_MODE_SMOOTH;
      struct fragcoord_state fc_state = { .location = src->clip_xy_loc };
      nir_shader_intrinsics_pass(vs_nir, export_clip_xy,
                                 nir_metadata_control_flow, &fc_state);
   }
   ralloc_free(tmp_ctx);
   return vs_nir;
}

static nir_shader *
pvr_volcanic_rebuild_gpl_fs_pre_pp(const struct pvr_volcanic_pre_pp_src *src,
                                   void *mem_ctx)
{
   void *tmp_ctx = ralloc_context(NULL);
   if (!tmp_ctx)
      return NULL;
   nir_shader *fs_nir = pvr_volcanic_load_stage_nir(src->device, src->ctx,
                                                    src->pipeline_flags,
                                                    src->fs_stage, NULL, 0,
                                                    mem_ctx);
   if (!fs_nir) {
      ralloc_free(tmp_ctx);
      return NULL;
   }
   pco_data tmp_data = {
      .common = { .robust_buffer_access = src->fs_robust },
      .fs = {
         .z_replicate = ~0u,
         .rasterization_samples = src->samples,
         .uses.sample_shading = src->sample_shading,
         .gpl_defer_epilogue = true,
      },
   };
   pco_preprocess_nir(src->ctx, fs_nir, &tmp_data);
   pvr_volcanic_apply_gpl_fs_in_interp(fs_nir);
   if (pvr_volcanic_init_descriptors(src->device, &tmp_data, fs_nir,
                                     src->fs_layout, tmp_ctx) != VK_SUCCESS) {
      ralloc_free(tmp_ctx);
      return NULL;
   }
   if (src->stop_before_lower) {
      ralloc_free(tmp_ctx);
      return fs_nir;
   }
   if (src->desc_in_memory)
      pvr_volcanic_keep_draw_desc_in_memory(&tmp_data);
   pco_lower_nir(src->ctx, fs_nir, &tmp_data);
   if (reads_fragcoord_xy(fs_nir) && src->clip_xy_loc != ~0U) {
      struct fragcoord_state fc_state = {
         .location = src->clip_xy_loc,
         .vp_start = MAX2(tmp_data.common.preamble.count, tmp_data.common.shareds),
         .pixel_center = tmp_data.fs.rasterization_samples == 1,
      };
      nir_variable *in_clip =
         nir_variable_create(fs_nir, nir_var_shader_in, glsl_vec2_type(),
                             "gpl_clip_xy");
      in_clip->data.location = src->clip_xy_loc;
      in_clip->data.interpolation = INTERP_MODE_SMOOTH;
      tmp_data.common.shareds = tmp_data.common.preamble.count = fc_state.vp_start + 4U;
      tmp_data.fs.uses.w = true;
      src->pipeline->graphics.fs_fragcoord_vp_start = fc_state.vp_start;
      src->pipeline->graphics.fs_fragcoord_vp_count = 4U;
      nir_shader_intrinsics_pass(fs_nir, lower_fragcoord_xy,
                                 nir_metadata_control_flow, &fc_state);
   }
   ralloc_free(tmp_ctx);
   return fs_nir;
}

static nir_shader *
pvr_volcanic_rebuild_linked_pre_pp(const struct pvr_volcanic_pre_pp_src *src,
                                   void *mem_ctx)
{
   void *tmp_ctx = ralloc_context(NULL);
   if (!tmp_ctx)
      return NULL;

   const bool has_vs = src->vs_stage || (src->vs_blob && src->vs_blob_size);
   const bool has_fs = src->fs_stage || (src->fs_blob && src->fs_blob_size);
   nir_shader *vs_nir = has_vs
      ? pvr_volcanic_load_stage_nir(src->device, src->ctx, src->pipeline_flags,
                                    src->vs_stage, src->vs_blob, src->vs_blob_size,
                                    src->is_fs ? tmp_ctx : mem_ctx)
      : NULL;
   nir_shader *fs_nir = has_fs
      ? pvr_volcanic_load_stage_nir(src->device, src->ctx, src->pipeline_flags,
                                    src->fs_stage, src->fs_blob, src->fs_blob_size,
                                    src->is_fs ? mem_ctx : tmp_ctx)
      : NULL;
   if ((has_vs && !vs_nir) || (has_fs && !fs_nir)) {
      ralloc_free(tmp_ctx);
      return NULL;
   }

   pco_data vs_data = {
      .common = { .robust_buffer_access = src->vs_robust },
   };
   pco_data fs_data = { 0 };
   if (src->fs_data_init)
      fs_data = *src->fs_data_init;
   fs_data.common.robust_buffer_access = src->fs_robust;

   if (fs_nir) {
      pco_preprocess_nir(src->ctx, fs_nir, &fs_data);
      if (pvr_volcanic_init_descriptors(src->device, &fs_data, fs_nir,
                                        src->fs_layout, tmp_ctx) != VK_SUCCESS) {
         ralloc_free(tmp_ctx);
         return NULL;
      }
   }
   if (vs_nir) {
      pco_preprocess_nir(src->ctx, vs_nir, &vs_data);
      if (pvr_volcanic_lower_xfb(vs_nir, &vs_data, src->pipeline) != VK_SUCCESS ||
          pvr_volcanic_init_descriptors(src->device, &vs_data, vs_nir,
                                        src->vs_layout, tmp_ctx) != VK_SUCCESS) {
         ralloc_free(tmp_ctx);
         return NULL;
      }
      if (src->info) {
         pvr_volcanic_init_vertex_data(&vs_data, src->info);
      } else {
         for (uint32_t a = 0U; a < src->pipeline->graphics.vertex_attrib_count; a++) {
            const uint32_t loc = src->pipeline->graphics.vertex_attribs[a].location;
            if (loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS) {
               vs_data.vs.attrib_formats[VERT_ATTRIB_GENERIC0 + loc] =
                  vk_format_to_pipe_format(src->pipeline->graphics.vertex_attribs[a].format);
            }
         }
      }
   }

   if (vs_nir && fs_nir) {
      pco_link_nir(src->ctx, vs_nir, fs_nir, &vs_data, &fs_data);
      pco_rev_link_nir(src->ctx, vs_nir, fs_nir);
   } else if (vs_nir && src->depth_only && !src->has_xfb) {
      if (pvr_volcanic_strip_depth_only_vs_outputs(src->ctx, vs_nir, &vs_data,
                                                   src->allow_psiz)) {
         memset(vs_data.common.desc_sets, 0, sizeof(vs_data.common.desc_sets));
         if (pvr_volcanic_init_descriptors(src->device, &vs_data, vs_nir,
                                           src->vs_layout, tmp_ctx) != VK_SUCCESS) {
            ralloc_free(tmp_ctx);
            return NULL;
         }
      }
   }

   if (src->stop_before_lower) {
      ralloc_free(tmp_ctx);
      return src->is_fs ? fs_nir : vs_nir;
   }

   if (src->is_fs) {
      if (src->desc_in_memory)
         pvr_volcanic_keep_draw_desc_in_memory(&fs_data);
      src->pipeline->graphics.fs_fragcoord_vp_start = src->vp_start;
      src->pipeline->graphics.fs_fragcoord_vp_count = src->vp_count;
      lower_fragment(src->pipeline, src->ctx, vs_nir, fs_nir, &fs_data);
      if (vs_nir)
         pvr_volcanic_reapply_fs_fragcoord_xy(src->pipeline, fs_nir, &fs_data,
                                              src->clip_xy_loc);
      ralloc_free(tmp_ctx);
      return fs_nir;
   }

   if (src->desc_in_memory)
      pvr_volcanic_keep_draw_desc_in_memory(&vs_data);
   if (fs_nir || src->depth_only)
      pco_lower_nir(src->ctx, vs_nir, &vs_data);
   else
      pvr_volcanic_gpl_lower_vs(src->ctx, vs_nir, &vs_data);
   if (fs_nir) {
      pvr_volcanic_reapply_vs_fragcoord_xy(vs_nir, src->clip_xy_loc);
   } else if (!src->depth_only && src->gpl_vs_clip_xy_loc != ~0U) {
      nir_variable *out_clip =
         nir_variable_create(vs_nir, nir_var_shader_out, glsl_vec2_type(),
                             "gpl_clip_xy");
      out_clip->data.location = src->gpl_vs_clip_xy_loc;
      out_clip->data.interpolation = INTERP_MODE_SMOOTH;
      struct fragcoord_state fc_state = { .location = src->gpl_vs_clip_xy_loc };
      nir_shader_intrinsics_pass(vs_nir, export_clip_xy,
                                 nir_metadata_control_flow, &fc_state);
   }
   ralloc_free(tmp_ctx);
   return vs_nir;
}

static pco_shader *
pvr_volcanic_compile_raw(pco_ctx *ctx,
                         nir_shader *nir,
                         const pco_data *data,
                         bool disable_sample_schedule,
                         bool disable_sample_vreg_alias,
                         bool disable_smp_war_pin,
                         void *mem_ctx)
{
   pco_data d = *data;
   d.volcanic.disable_sample_schedule = disable_sample_schedule;
   d.volcanic.disable_sample_vreg_alias = disable_sample_vreg_alias;
   d.volcanic.sample_schedule_applied = false;
   d.volcanic.disable_smp_war_pin = disable_smp_war_pin;
   d.volcanic.smp_war_pin_applied = false;

   pco_shader *shader = pco_trans_nir(ctx, nir, &d, mem_ctx);
   if (!shader)
      return NULL;
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   return shader;
}

static pco_shader *
pvr_volcanic_compile_smp_war_gated(pco_ctx *ctx,
                                   nir_shader *nir,
                                   const pco_data *data,
                                   void *mem_ctx)
{
   pco_shader *shader =
      pvr_volcanic_compile_raw(ctx, nir, data,
                               data->volcanic.disable_sample_schedule,
                               data->volcanic.disable_sample_vreg_alias,
                               false, mem_ctx);
   if (!shader)
      return NULL;

   const pco_data *sdata = pco_shader_data(shader);
   if (nir->info.internal || !sdata->volcanic.smp_war_pin_applied)
      return shader;

   const bool ok = pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK;
   if (ok && sdata->common.spilled_temps == 0U && !sdata->common.scratch)
      return shader;

   pco_shader *fallback =
      pvr_volcanic_compile_raw(ctx, nir, data,
                               data->volcanic.disable_sample_schedule,
                               data->volcanic.disable_sample_vreg_alias,
                               true, mem_ctx);
   if (!fallback)
      return shader;

   if (pco_shader_encode_status(fallback) != PCO_ENCODE_STATUS_OK) {
      ralloc_free(fallback);
      return shader;
   }
   if (ok &&
       pvr_volcanic_accept_sample_schedule_tight(pco_shader_data(fallback),
                                                 sdata)) {
      ralloc_free(fallback);
      return shader;
   }
   ralloc_free(shader);
   return fallback;
}

static pco_shader *
pvr_volcanic_compile_sample_gated_ex(pco_ctx *ctx,
                                     nir_shader *nir,
                                     const pco_data *data,
                                     unsigned occ_retry_tgt,
                                     unsigned occ_retry_base_total,
                                     void *mem_ctx)
{
   pco_shader *bat_pin =
      pvr_volcanic_compile_raw(ctx, nir, data, false, false, false, mem_ctx);
   if (!bat_pin)
      return NULL;

   const pco_data *bp = pco_shader_data(bat_pin);
   if (nir->info.internal)
      return bat_pin;

   const bool bp_ok = pco_shader_encode_status(bat_pin) == PCO_ENCODE_STATUS_OK;
   const bool bp_war = bp->volcanic.smp_war_pin_applied;
   const bool bp_smp = bp->volcanic.sample_schedule_applied;

   /* If an occupancy-cliff retry already reached its target bucket with zero
    * spills and zero scratch, skip redundant fallback compiles. Also skip
    * unbatched fallback when batched misses the target by more than 6
    * registers (unbatched did not recover a target miss past 6 regs).
    */
   if (occ_retry_tgt > 0U && bp_ok &&
       bp->common.spilled_temps == 0U && !bp->common.scratch &&
       ((bp->common.temps <= occ_retry_tgt &&
         pco_volcanic_compute_occ_bucket(bp->common.temps + bp->common.vtxins) >=
            pco_volcanic_compute_occ_bucket(occ_retry_base_total)) ||
        bp->common.temps > occ_retry_tgt + 6U))
      return bat_pin;

   /* Maximum occupancy bucket (T+VI <= 8 => bucket 60) cannot be beaten. */
   if (bp_ok && bp->common.spilled_temps == 0U && !bp->common.scratch &&
       bp->common.temps + bp->common.vtxins <= 8U)
      return bat_pin;

   if (!bp_smp) {
      if (!bp_war)
         return bat_pin;
      if (bp_ok && bp->common.spilled_temps == 0U && !bp->common.scratch)
         return bat_pin;
      pco_shader *bat_fb =
         pvr_volcanic_compile_raw(ctx, nir, data, false, false, true, mem_ctx);
      if (!bat_fb)
         return bat_pin;
      if (pco_shader_encode_status(bat_fb) != PCO_ENCODE_STATUS_OK ||
          (bp_ok &&
           pvr_volcanic_accept_sample_schedule_tight(pco_shader_data(bat_fb),
                                                     bp))) {
         ralloc_free(bat_fb);
         return bat_pin;
      }
      ralloc_free(bat_pin);
      return bat_fb;
   }

   /* Fast oracle: compare WAR-pinned batched directly against unpinned
    * unbatched. When batched satisfies the acceptance gate, avoid both
    * batched_fb and unbatched_pin (cutting 4 compiles down to 2).
    */
   pco_shader *unb_fb =
      pvr_volcanic_compile_raw(ctx, nir, data, true, false, true, mem_ctx);
   if (!unb_fb)
      return bat_pin;

   const bool unb_fb_ok = pco_shader_encode_status(unb_fb) == PCO_ENCODE_STATUS_OK;
   if (bp_ok &&
       (!unb_fb_ok ||
        pvr_volcanic_accept_sample_schedule_tight(pco_shader_data(unb_fb),
                                                  bp))) {
      ralloc_free(unb_fb);
      return bat_pin;
   }

   /* Slow path: resolve batched_fb (if WAR pin applied), unbatched_pin, and
    * SSA-only tier 2 using the original acceptance criteria.
    */
   pco_shader *shader = bat_pin;
   if (bp_war) {
      pco_shader *bat_fb =
         pvr_volcanic_compile_raw(ctx, nir, data, false, false, true, mem_ctx);
      if (bat_fb) {
         if (pco_shader_encode_status(bat_fb) == PCO_ENCODE_STATUS_OK &&
             (!bp_ok ||
              !pvr_volcanic_accept_sample_schedule_tight(pco_shader_data(bat_fb),
                                                         bp))) {
            ralloc_free(bat_pin);
            shader = bat_fb;
         } else {
            ralloc_free(bat_fb);
         }
      }
   }

   if (!unb_fb_ok) {
      ralloc_free(unb_fb);
      return shader;
   }

   const bool batched_ok = pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK;
   if (batched_ok &&
       pvr_volcanic_accept_sample_schedule_tight(pco_shader_data(unb_fb),
                                                 pco_shader_data(shader))) {
      ralloc_free(unb_fb);
      return shader;
   }

   pco_shader *unbatched = unb_fb;
   pco_shader *unb_pin =
      pvr_volcanic_compile_raw(ctx, nir, data, true, false, false, mem_ctx);
   if (unb_pin) {
      if (pco_shader_encode_status(unb_pin) == PCO_ENCODE_STATUS_OK &&
          pvr_volcanic_accept_sample_schedule_tight(pco_shader_data(unb_fb),
                                                    pco_shader_data(unb_pin))) {
         ralloc_free(unb_fb);
         unbatched = unb_pin;
      } else {
         ralloc_free(unb_pin);
      }
   }

   if (batched_ok &&
       pvr_volcanic_accept_sample_schedule_tight(pco_shader_data(unbatched),
                                                 pco_shader_data(shader))) {
      ralloc_free(unbatched);
      return shader;
   }

   /* Tier 2: retry SSA-only sample batching before falling back to unbatched.
    * When unbatched sits inside a tighter >=40-temp occupancy bucket (by temps
    * or temps+vtxins), pass that bucket ceiling as temp_limit so RA can hold
    * the tighter bucket instead of forcing an early fallback before the outer
    * retry pass runs.
    */
   pco_data ssa_data = *data;
   ssa_data.volcanic.disable_sample_schedule = false;
   ssa_data.volcanic.disable_sample_vreg_alias = true;
   ssa_data.volcanic.sample_schedule_applied = false;
   if (!ssa_data.volcanic.temp_limit)
      ssa_data.volcanic.temp_limit =
         pvr_volcanic_sample_tier2_temp_limit(pco_shader_data(unbatched),
                                              pco_shader_data(shader));
   pco_shader *ssa_only =
      pvr_volcanic_compile_smp_war_gated(ctx, nir, &ssa_data, mem_ctx);
   if (ssa_only) {
      const bool size_ok =
         ssa_data.volcanic.temp_limit != 32U ||
         pco_shader_binary_size(ssa_only) <=
            pco_shader_binary_size(shader) + 4U;
      if (pco_shader_encode_status(ssa_only) == PCO_ENCODE_STATUS_OK &&
          pco_shader_data(ssa_only)->volcanic.sample_schedule_applied &&
          size_ok &&
          pvr_volcanic_accept_sample_schedule_tight(pco_shader_data(unbatched),
                                                    pco_shader_data(ssa_only))) {
         ralloc_free(shader);
         ralloc_free(unbatched);
         return ssa_only;
      }
      ralloc_free(ssa_only);
   }

   ralloc_free(shader);
   return unbatched;
}

static pco_shader *
pvr_volcanic_compile_sample_gated(pco_ctx *ctx,
                                  nir_shader *nir,
                                  const pco_data *data,
                                  void *mem_ctx)
{
   return pvr_volcanic_compile_sample_gated_ex(ctx, nir, data, 0U, 0U, mem_ctx);
}

struct pvr_occ_live_src_ctx {
   unsigned *last_use;
   unsigned ssa_count;
   unsigned ip;
};

static bool
pvr_volcanic_occ_live_src_cb(nir_src *src, void *state)
{
   struct pvr_occ_live_src_ctx *ctx = state;
   if (src->ssa && src->ssa->index < ctx->ssa_count &&
       ctx->ip > ctx->last_use[src->ssa->index])
      ctx->last_use[src->ssa->index] = ctx->ip;
   return true;
}

/* Linear-order SSA live-range pressure estimator used solely to skip
 * occupancy-cliff retries that have no realistic chance of fitting inside
 * `tgt` registers when the baseline already misses `tgt` by >= 7 registers.
 * Fails open (returns false) on any allocation failure or small shader.
 */
static bool
pvr_volcanic_occ_retry_likely_miss(nir_shader *nir, unsigned tgt)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl || tgt == 0U)
      return false;

   nir_index_ssa_defs(impl);
   const unsigned n = impl->ssa_alloc;
   if (n == 0U)
      return false;

   unsigned *last_use = calloc(n, sizeof(unsigned));
   unsigned *def_idx = calloc(n, sizeof(unsigned));
   uint8_t *def_comps = calloc(n, sizeof(uint8_t));
   if (!last_use || !def_idx || !def_comps) {
      free(last_use);
      free(def_idx);
      free(def_comps);
      return false;
   }

   unsigned ip = 0U;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         ip++;
         nir_def *d = nir_instr_def(instr);
         if (d && d->index < n) {
            def_idx[d->index] = ip;
            def_comps[d->index] = d->num_components;
            last_use[d->index] = ip;
         }
      }
      nir_if *nif = nir_block_get_following_if(block);
      if (nif && nif->condition.ssa && nif->condition.ssa->index < n &&
          ip > last_use[nif->condition.ssa->index])
         last_use[nif->condition.ssa->index] = ip;
   }

   if (ip == 0U) {
      free(last_use);
      free(def_idx);
      free(def_comps);
      return false;
   }

   unsigned cur_ip = 0U;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         cur_ip++;
         struct pvr_occ_live_src_ctx sctx = {
            .last_use = last_use,
            .ssa_count = n,
            .ip = cur_ip,
         };
         nir_foreach_src(instr, pvr_volcanic_occ_live_src_cb, &sctx);
      }
      nir_if *nif = nir_block_get_following_if(block);
      if (nif && nif->condition.ssa && nif->condition.ssa->index < n &&
          cur_ip > last_use[nif->condition.ssa->index])
         last_use[nif->condition.ssa->index] = cur_ip;
   }

   int *delta_defs = calloc(ip + 2U, sizeof(int));
   int *delta_comps = calloc(ip + 2U, sizeof(int));
   if (!delta_defs || !delta_comps) {
      free(delta_defs);
      free(delta_comps);
      free(last_use);
      free(def_idx);
      free(def_comps);
      return false;
   }

   for (unsigned i = 0U; i < n; i++) {
      if (!def_idx[i])
         continue;
      const unsigned start = def_idx[i];
      const unsigned end = MIN2(last_use[i], ip);
      delta_defs[start]++;
      delta_defs[end + 1U]--;
      delta_comps[start] += def_comps[i];
      delta_comps[end + 1U] -= def_comps[i];
   }

   int live_defs = 0;
   int live_comps = 0;
   int max_live_defs = 0;
   uint64_t sum_live_comps = 0U;
   for (unsigned k = 1U; k <= ip; k++) {
      live_defs += delta_defs[k];
      live_comps += delta_comps[k];
      if (live_defs > max_live_defs)
         max_live_defs = live_defs;
      if (live_comps > 0)
         sum_live_comps += (uint64_t)live_comps;
   }

   free(delta_defs);
   free(delta_comps);
   free(last_use);
   free(def_idx);
   free(def_comps);

   const unsigned avg_live_comps = (unsigned)(sum_live_comps / ip);
   return (unsigned)max_live_defs > tgt * 3U || avg_live_comps >= tgt * 2U;
}

static pco_shader *
pvr_volcanic_compile_fragment_with_retry(
   pco_ctx *ctx,
   const struct pvr_device_info *dev_info,
   struct pvr_volcanic_pipeline *pipeline,
   const pco_data *vs_data,
   struct vk_pipeline_layout *layout,
   bool is_gpl,
   unsigned gpl_clip_xy_loc,
   nir_shader **fs_nir_inout,
   pco_data *fs_data,
   const struct pvr_volcanic_pre_pp_src *pre_pp_src,
   const pco_data *pre_pp_data,
   void *mem_ctx)
{
   pco_shader *shader =
      pvr_volcanic_compile_sample_gated(ctx, *fs_nir_inout, fs_data, mem_ctx);
   if (!shader)
      return NULL;

   if (!pre_pp_src || (*fs_nir_inout)->info.internal)
      return shader;

   const pco_range orig_view_index = pipeline->graphics.fs_view_index;
   const pco_gfx_ubo_sh orig_ubo_sh = pipeline->graphics.fs_ubo_sh;
   const uint32_t orig_vp_start = pipeline->graphics.fs_fragcoord_vp_start;
   const uint32_t orig_vp_count = pipeline->graphics.fs_fragcoord_vp_count;
   struct pvr_volcanic_gpl_fs_input orig_gpl_inputs[PVR_VOLCANIC_MAX_GPL_VARYINGS];
   uint32_t orig_gpl_input_count = 0U;
   bool orig_gpl_uses_clip_xy = false;
   uint16_t orig_gpl_clip_xy_cf = 0U;
   if (is_gpl) {
      orig_gpl_input_count = pipeline->graphics.fs_gpl_input_count;
      orig_gpl_uses_clip_xy = pipeline->graphics.fs_gpl_uses_clip_xy;
      orig_gpl_clip_xy_cf = pipeline->graphics.fs_gpl_clip_xy_cf;
      memcpy(orig_gpl_inputs, pipeline->graphics.fs_gpl_inputs,
             orig_gpl_input_count * sizeof(orig_gpl_inputs[0]));
   }

   if (pco_shader_encode_status(shader) != PCO_ENCODE_STATUS_OK) {
      if (pco_shader_data(shader)->common.spill_info.count == 0U) {
         /* Non-spilling graphics stages omit spill_info; retry once with
          * spill_info reserved if RA required spilling.
          */
         nir_shader *pre_pp_nir =
            pvr_volcanic_resolve_pre_pp_nir(pre_pp_src, mem_ctx);
         if (!pre_pp_nir) {
            pipeline->graphics.fs_fragcoord_vp_start = orig_vp_start;
            pipeline->graphics.fs_fragcoord_vp_count = orig_vp_count;
            return shader;
         }
         pco_data retry_data = { 0 };
         pvr_volcanic_save_draw_desc_data(&retry_data, pre_pp_data, mem_ctx);
         retry_data.common.spill_info.count = 3U;
         pco_postprocess_nir(ctx, pre_pp_nir, &retry_data);
         if (is_gpl)
            pvr_volcanic_setup_gpl_fs_data(pipeline, &retry_data, pre_pp_nir,
                                           layout, gpl_clip_xy_loc);
         else
            pvr_volcanic_setup_fragment_data(dev_info, pipeline, &retry_data,
                                             vs_data, pre_pp_nir, layout);
         pvr_volcanic_setup_ubo_sh_spans(&retry_data, pre_pp_nir, layout,
                                         &pipeline->graphics.fs_ubo_sh);

         pco_shader *retry_shader =
            pvr_volcanic_compile_sample_gated(ctx, pre_pp_nir, &retry_data,
                                              mem_ctx);
         if (retry_shader) {
            if (pco_shader_encode_status(retry_shader) == PCO_ENCODE_STATUS_OK) {
               ralloc_free(shader);
               *fs_nir_inout = pre_pp_nir;
               *fs_data = retry_data;
               return retry_shader;
            }
            ralloc_free(retry_shader);
         }

         pipeline->graphics.fs_view_index = orig_view_index;
         pipeline->graphics.fs_ubo_sh = orig_ubo_sh;
         pipeline->graphics.fs_fragcoord_vp_start = orig_vp_start;
         pipeline->graphics.fs_fragcoord_vp_count = orig_vp_count;
         if (is_gpl) {
            pipeline->graphics.fs_gpl_input_count = orig_gpl_input_count;
            pipeline->graphics.fs_gpl_uses_clip_xy = orig_gpl_uses_clip_xy;
            pipeline->graphics.fs_gpl_clip_xy_cf = orig_gpl_clip_xy_cf;
            memcpy(pipeline->graphics.fs_gpl_inputs, orig_gpl_inputs,
                   orig_gpl_input_count * sizeof(orig_gpl_inputs[0]));
         }
      }
      return shader;
   }

   const pco_data *sdata = pco_shader_data(shader);
   const unsigned base_total = sdata->common.temps + sdata->common.vtxins;
   const unsigned tgt_t = pco_volcanic_next_occ_cliff_limit(sdata->common.temps);
   const unsigned tv_lim = pco_volcanic_next_occ_cliff_limit(base_total);
   const unsigned tgt_tv =
      (tv_lim > sdata->common.vtxins) ? (tv_lim - sdata->common.vtxins) : 0U;
   unsigned tgt = 0U;
   bool need_strict_total = false;
   if (tgt_tv >= 40U && tgt_tv < sdata->common.temps &&
       (tgt_t < 40U || tgt_tv > tgt_t)) {
      tgt = tgt_tv;
      need_strict_total = true;
   } else if (tgt_t >= 40U) {
      tgt = tgt_t;
   }
   if (tgt < 40U || tgt <= sdata->volcanic.reserved_temps ||
       sdata->common.spilled_temps != 0U)
      return shader;

   /* When the baseline misses the occupancy cliff by >= 7 registers and the
    * linear SSA live-range pressure is far beyond `tgt`, retrying rarely fits
    * and burns compile time.
    */
   if (sdata->common.temps > tgt + 6U &&
       pvr_volcanic_occ_retry_likely_miss(*fs_nir_inout, tgt))
      return shader;

   const unsigned base_shareds = sdata->common.shareds;

   nir_shader *pre_pp_nir =
      pvr_volcanic_resolve_pre_pp_nir(pre_pp_src, mem_ctx);
   if (!pre_pp_nir) {
      pipeline->graphics.fs_fragcoord_vp_start = orig_vp_start;
      pipeline->graphics.fs_fragcoord_vp_count = orig_vp_count;
      return shader;
   }
   pco_data retry_data = { 0 };
   pvr_volcanic_save_draw_desc_data(&retry_data, pre_pp_data, mem_ctx);
   retry_data.volcanic.temp_limit = tgt;
   retry_data.volcanic.occ_retry_hard_limit = true;
   retry_data.volcanic.high_reg_pressure = true;
   pco_postprocess_nir(ctx, pre_pp_nir, &retry_data);
   if (is_gpl)
      pvr_volcanic_setup_gpl_fs_data(pipeline, &retry_data, pre_pp_nir, layout,
                                     gpl_clip_xy_loc);
   else
      pvr_volcanic_setup_fragment_data(dev_info, pipeline, &retry_data, vs_data,
                                       pre_pp_nir, layout);
   pvr_volcanic_setup_ubo_sh_spans(&retry_data, pre_pp_nir, layout,
                                   &pipeline->graphics.fs_ubo_sh);

   if (retry_data.common.shareds <= base_shareds ||
       !pvr_volcanic_draw_shareds_over_budget(&retry_data)) {
      pco_shader *retry_shader =
         pvr_volcanic_compile_sample_gated_ex(ctx, pre_pp_nir, &retry_data,
                                              tgt, base_total, mem_ctx);
      if (retry_shader) {
         if (pco_shader_encode_status(retry_shader) == PCO_ENCODE_STATUS_OK) {
            const pco_data *rdata = pco_shader_data(retry_shader);
            const unsigned retry_total = rdata->common.temps + rdata->common.vtxins;
            const unsigned base_bkt = pco_volcanic_compute_occ_bucket(base_total);
            const unsigned retry_bkt = pco_volcanic_compute_occ_bucket(retry_total);
            const bool occ_ok = need_strict_total ? (retry_bkt > base_bkt)
                                                  : (retry_bkt >= base_bkt);
            if (rdata->common.temps <= tgt &&
                rdata->common.spilled_temps == 0U &&
                !rdata->common.scratch &&
                occ_ok) {
               ralloc_free(shader);
               *fs_nir_inout = pre_pp_nir;
               *fs_data = retry_data;
               return retry_shader;
            }
         }
         ralloc_free(retry_shader);
      }
   }

   pipeline->graphics.fs_view_index = orig_view_index;
   pipeline->graphics.fs_ubo_sh = orig_ubo_sh;
   pipeline->graphics.fs_fragcoord_vp_start = orig_vp_start;
   pipeline->graphics.fs_fragcoord_vp_count = orig_vp_count;
   if (is_gpl) {
      pipeline->graphics.fs_gpl_input_count = orig_gpl_input_count;
      pipeline->graphics.fs_gpl_uses_clip_xy = orig_gpl_uses_clip_xy;
      pipeline->graphics.fs_gpl_clip_xy_cf = orig_gpl_clip_xy_cf;
      memcpy(pipeline->graphics.fs_gpl_inputs, orig_gpl_inputs,
             orig_gpl_input_count * sizeof(orig_gpl_inputs[0]));
   }
   return shader;
}

static pco_shader *
pvr_volcanic_compile_vertex_with_retry(
   pco_ctx *ctx,
   struct pvr_volcanic_pipeline *pipeline,
   nir_shader *fs_nir,
   struct vk_pipeline_layout *layout,
   bool strip_psiz,
   bool allow_psiz,
   bool auto_allow_psiz,
   nir_shader **vs_nir_inout,
   pco_data *vs_data_inout,
   const struct pvr_volcanic_pre_pp_src *pre_pp_src,
   const pco_data *pre_pp_data,
   void *mem_ctx)
{
   pco_shader *shader =
      pvr_volcanic_compile_sample_gated(ctx, *vs_nir_inout, vs_data_inout,
                                        mem_ctx);
   if (!shader)
      return NULL;

   if (!pre_pp_src || (*vs_nir_inout)->info.internal)
      return shader;

   const pco_range orig_view_index = pipeline->graphics.vs_view_index;
   const pco_gfx_ubo_sh orig_ubo_sh = pipeline->graphics.vs_ubo_sh;
   const bool orig_has_psiz = pipeline->graphics.vs_has_psiz;
   const bool orig_has_viewport = pipeline->graphics.vs_has_viewport;
   const bool orig_has_layer = pipeline->graphics.vs_has_layer;
   const uint16_t orig_clip_cull_planes = pipeline->graphics.vs_clip_cull_planes;
   const unsigned orig_output_clip_planes = pipeline->graphics.vs_output_clip_planes;
   const uint32_t orig_attrib_count =
      MIN2(pipeline->graphics.vertex_attrib_count, PVR_VOLCANIC_MAX_VERTEX_ATTRIBS);
   uint32_t orig_vi_start[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
   uint32_t orig_vi_dwords[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
   for (uint32_t a = 0U; a < orig_attrib_count; a++) {
      orig_vi_start[a] = pipeline->graphics.vertex_attribs[a].vi_start;
      orig_vi_dwords[a] = pipeline->graphics.vertex_attribs[a].vi_dwords;
   }

   if (pco_shader_encode_status(shader) != PCO_ENCODE_STATUS_OK) {
      if (pco_shader_data(shader)->common.spill_info.count == 0U) {
         /* Non-spilling graphics stages omit spill_info; retry once with
          * spill_info reserved if RA required spilling.
          */
         nir_shader *pre_pp_nir =
            pvr_volcanic_resolve_pre_pp_nir(pre_pp_src, mem_ctx);
         if (!pre_pp_nir)
            return shader;
         pco_data retry_data = { 0 };
         pvr_volcanic_save_draw_desc_data(&retry_data, pre_pp_data, mem_ctx);
         retry_data.common.spill_info.count = 3U;
         pco_postprocess_nir(ctx, pre_pp_nir, &retry_data);
         if (strip_psiz)
            pvr_volcanic_strip_output(pre_pp_nir, VARYING_SLOT_PSIZ);
         const bool retry_allow_psiz =
            auto_allow_psiz
               ? (pre_pp_nir->info.outputs_written &
                  BITFIELD64_BIT(VARYING_SLOT_PSIZ)) != 0
               : allow_psiz;
         pvr_volcanic_setup_vertex_data(&retry_data, pre_pp_nir, layout,
                                        pipeline, fs_nir, retry_allow_psiz);
         pvr_volcanic_setup_ubo_sh_spans(&retry_data, pre_pp_nir, layout,
                                         &pipeline->graphics.vs_ubo_sh);

         if (retry_data.common.vtxins <= 128U) {
            pco_shader *retry_shader =
               pvr_volcanic_compile_sample_gated(ctx, pre_pp_nir, &retry_data,
                                                 mem_ctx);
            if (retry_shader) {
               if (pco_shader_encode_status(retry_shader) == PCO_ENCODE_STATUS_OK) {
                  ralloc_free(shader);
                  *vs_nir_inout = pre_pp_nir;
                  *vs_data_inout = retry_data;
                  return retry_shader;
               }
               ralloc_free(retry_shader);
            }
         }

         pipeline->graphics.vs_view_index = orig_view_index;
         pipeline->graphics.vs_ubo_sh = orig_ubo_sh;
         pipeline->graphics.vs_has_psiz = orig_has_psiz;
         pipeline->graphics.vs_has_viewport = orig_has_viewport;
         pipeline->graphics.vs_has_layer = orig_has_layer;
         pipeline->graphics.vs_clip_cull_planes = orig_clip_cull_planes;
         pipeline->graphics.vs_output_clip_planes = orig_output_clip_planes;
         for (uint32_t a = 0U; a < orig_attrib_count; a++) {
            pipeline->graphics.vertex_attribs[a].vi_start = orig_vi_start[a];
            pipeline->graphics.vertex_attribs[a].vi_dwords = orig_vi_dwords[a];
         }
      }
      return shader;
   }

   const pco_data *sdata = pco_shader_data(shader);
   const unsigned base_total = sdata->common.temps + sdata->common.vtxins;
   const unsigned tgt_t = pco_volcanic_next_occ_cliff_limit(sdata->common.temps);
   const unsigned tv_lim = pco_volcanic_next_occ_cliff_limit(base_total);
   const unsigned tgt_tv =
      (tv_lim > sdata->common.vtxins) ? (tv_lim - sdata->common.vtxins) : 0U;
   unsigned tgt = 0U;
   bool need_strict_total = false;
   if (tgt_tv >= 40U && tgt_tv < sdata->common.temps &&
       (tgt_t < 40U || tgt_tv > tgt_t)) {
      tgt = tgt_tv;
      need_strict_total = true;
   } else if (tgt_t >= 40U) {
      tgt = tgt_t;
   }
   if (tgt < 40U || tgt <= sdata->volcanic.reserved_temps ||
       sdata->common.spilled_temps != 0U)
      return shader;

   if (sdata->common.temps > tgt + 6U &&
       pvr_volcanic_occ_retry_likely_miss(*vs_nir_inout, tgt))
      return shader;

   const unsigned base_shareds = sdata->common.shareds;

   nir_shader *pre_pp_nir =
      pvr_volcanic_resolve_pre_pp_nir(pre_pp_src, mem_ctx);
   if (!pre_pp_nir)
      return shader;
   pco_data retry_data = { 0 };
   pvr_volcanic_save_draw_desc_data(&retry_data, pre_pp_data, mem_ctx);
   retry_data.volcanic.temp_limit = tgt;
   retry_data.volcanic.occ_retry_hard_limit = true;
   retry_data.volcanic.high_reg_pressure = true;
   pco_postprocess_nir(ctx, pre_pp_nir, &retry_data);
   if (strip_psiz)
      pvr_volcanic_strip_output(pre_pp_nir, VARYING_SLOT_PSIZ);
   const bool retry_allow_psiz =
      auto_allow_psiz
         ? (pre_pp_nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_PSIZ)) != 0
         : allow_psiz;
   pvr_volcanic_setup_vertex_data(&retry_data, pre_pp_nir, layout, pipeline,
                                  fs_nir, retry_allow_psiz);
   pvr_volcanic_setup_ubo_sh_spans(&retry_data, pre_pp_nir, layout,
                                   &pipeline->graphics.vs_ubo_sh);

   if (retry_data.common.vtxins <= 128U &&
       (retry_data.common.shareds <= base_shareds ||
        !pvr_volcanic_draw_shareds_over_budget(&retry_data))) {
      pco_shader *retry_shader =
         pvr_volcanic_compile_sample_gated_ex(ctx, pre_pp_nir, &retry_data,
                                              tgt, base_total, mem_ctx);
      if (retry_shader) {
         if (pco_shader_encode_status(retry_shader) == PCO_ENCODE_STATUS_OK) {
            const pco_data *rdata = pco_shader_data(retry_shader);
            const unsigned retry_total = rdata->common.temps + rdata->common.vtxins;
            const unsigned base_bkt = pco_volcanic_compute_occ_bucket(base_total);
            const unsigned retry_bkt = pco_volcanic_compute_occ_bucket(retry_total);
            const bool occ_ok = need_strict_total ? (retry_bkt > base_bkt)
                                                  : (retry_bkt >= base_bkt);
            if (rdata->common.temps <= tgt &&
                rdata->common.spilled_temps == 0U &&
                !rdata->common.scratch &&
                occ_ok) {
               ralloc_free(shader);
               *vs_nir_inout = pre_pp_nir;
               *vs_data_inout = retry_data;
               return retry_shader;
            }
         }
         ralloc_free(retry_shader);
      }
   }

   pipeline->graphics.vs_view_index = orig_view_index;
   pipeline->graphics.vs_ubo_sh = orig_ubo_sh;
   pipeline->graphics.vs_has_psiz = orig_has_psiz;
   pipeline->graphics.vs_has_viewport = orig_has_viewport;
   pipeline->graphics.vs_has_layer = orig_has_layer;
   pipeline->graphics.vs_clip_cull_planes = orig_clip_cull_planes;
   pipeline->graphics.vs_output_clip_planes = orig_output_clip_planes;
   for (uint32_t a = 0U; a < orig_attrib_count; a++) {
      pipeline->graphics.vertex_attribs[a].vi_start = orig_vi_start[a];
      pipeline->graphics.vertex_attribs[a].vi_dwords = orig_vi_dwords[a];
   }
   return shader;
}

static void
pvr_volcanic_save_clamp_state(struct pvr_device *device,
                              struct pvr_volcanic_pipeline *pipeline,
                              const nir_shader *vs_nir,
                              nir_shader *fs_nir,
                              const pco_data *fs_data,
                              struct vk_pipeline_layout *layout)
{
   if (!pvr_volcanic_can_lazy_depth_clamp(pipeline, vs_nir, fs_nir))
      return;

   struct pvr_volcanic_clamp_state *cs =
      vk_zalloc(&device->vk.alloc, sizeof(*cs), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cs)
      return;

   struct blob b;
   blob_init(&b);
   nir_serialize(&b, fs_nir, false);
   if (b.out_of_memory) {
      blob_finish(&b);
      vk_free(&device->vk.alloc, cs);
      return;
   }

   cs->fs_nir_blob = vk_alloc(&device->vk.alloc, b.size, 8,
                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cs->fs_nir_blob) {
      blob_finish(&b);
      vk_free(&device->vk.alloc, cs);
      return;
   }
   memcpy(cs->fs_nir_blob, b.data, b.size);
   cs->fs_nir_size = b.size;
   blob_finish(&b);

   cs->mem_ctx = ralloc_context(NULL);
   if (!cs->mem_ctx) {
      vk_free(&device->vk.alloc, cs->fs_nir_blob);
      vk_free(&device->vk.alloc, cs);
      return;
   }

   mtx_init(&cs->lock, mtx_plain);
   pvr_volcanic_save_draw_desc_data(&cs->fs_data, fs_data, cs->mem_ctx);
   cs->layout = layout ? vk_pipeline_layout_ref(layout) : NULL;
   cs->clip_xy_loc = ~0U;
   cs->fs_vp_start = pipeline->graphics.fs_fragcoord_vp_start;
   cs->fs_vp_count = pipeline->graphics.fs_fragcoord_vp_count;
   pipeline->graphics.clamp_state = cs;
}

static void
pvr_volcanic_destroy_clamp_state(struct pvr_device *device,
                                 struct pvr_volcanic_clamp_state *cs)
{
   if (!cs)
      return;

   if (cs->pipe) {
      pvr_bo_suballoc_free(cs->pipe->graphics.fs_pds_primary.pvr_bo);
      if (cs->pipe->graphics.fs_coeff_pds.pvr_bo)
         pvr_bo_suballoc_free(cs->pipe->graphics.fs_coeff_pds.pvr_bo);
      if (cs->pipe->graphics.fs_coeff_pds_fan.pvr_bo)
         pvr_bo_suballoc_free(cs->pipe->graphics.fs_coeff_pds_fan.pvr_bo);
      pvr_bo_suballoc_free(cs->pipe->graphics.fs_shader_bo);
      vk_free(&device->vk.alloc, cs->pipe);
   }
   vk_free(&device->vk.alloc, cs->fs_nir_blob);
   ralloc_free(cs->mem_ctx);
   if (cs->layout)
      vk_pipeline_layout_unref(&device->vk, cs->layout);
   mtx_destroy(&cs->lock);
   vk_free(&device->vk.alloc, cs);
}

struct pvr_volcanic_pipeline *
pvr_volcanic_get_clamp_pipeline(struct pvr_device *device,
                                const struct pvr_volcanic_pipeline *pipe)
{
   struct pvr_volcanic_clamp_state *cs = pipe ? pipe->graphics.clamp_state : NULL;
   if (!cs)
      return NULL;

   struct pvr_volcanic_pipeline *ready = p_atomic_read(&cs->pipe);
   if (ready)
      return ready;
   if (p_atomic_read(&cs->failed))
      return NULL;

   mtx_lock(&cs->lock);
   if (cs->pipe || cs->failed) {
      struct pvr_volcanic_pipeline *out = cs->pipe;
      mtx_unlock(&cs->lock);
      return out;
   }

   struct pvr_volcanic_pipeline *cp =
      vk_zalloc(&device->vk.alloc, sizeof(*cp), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   void *mem_ctx = ralloc_context(NULL);
   if (!cp || !mem_ctx) {
      vk_free(&device->vk.alloc, cp);
      ralloc_free(mem_ctx);
      p_atomic_set(&cs->failed, true);
      mtx_unlock(&cs->lock);
      return NULL;
   }

   *cp = *pipe;
   cp->graphics.clamp_state = NULL;
   memset(&cp->graphics.fs_pds_primary, 0, sizeof(cp->graphics.fs_pds_primary));
   memset(&cp->graphics.fs_coeff_pds, 0, sizeof(cp->graphics.fs_coeff_pds));
   memset(&cp->graphics.fs_coeff_pds_fan, 0, sizeof(cp->graphics.fs_coeff_pds_fan));
   memset(&cp->graphics.fs_tex_pds, 0, sizeof(cp->graphics.fs_tex_pds));
   cp->graphics.fs_shader_bo = NULL;
   cp->graphics.fs_binary_copy = NULL;
   cp->graphics.fs_binary_size = 0U;
   cp->graphics.fs_nir_str = NULL;
   cp->graphics.lto_vs_nir_blob = NULL;
   cp->graphics.lto_tcs_nir_blob = NULL;
   cp->graphics.lto_tes_nir_blob = NULL;
   cp->graphics.lto_gs_nir_blob = NULL;
   cp->graphics.lto_fs_nir_blob = NULL;
   cp->graphics.vs_layout = NULL;
   cp->graphics.fs_layout = NULL;
   cp->graphics.tcs_cs_pipeline = NULL;
   cp->graphics.tes_cs_pipeline = NULL;
   cp->graphics.gs_cs_pipeline = NULL;
   cp->layout = NULL;

   pco_ctx *ctx = device->pdevice->pco_ctx;
   struct blob_reader r;
   blob_reader_init(&r, cs->fs_nir_blob, cs->fs_nir_size);
   nir_shader *fs_nir = nir_deserialize(mem_ctx, pco_ctx_nir_options(ctx), &r);
   if (!fs_nir)
      goto fail;

   pco_data fs_data = { 0 };
   pvr_volcanic_save_draw_desc_data(&fs_data, &cs->fs_data, mem_ctx);
   cp->graphics.fs_fragcoord_vp_start = cs->fs_vp_start;
   cp->graphics.fs_fragcoord_vp_count = cs->fs_vp_count;
   lower_fragment_ex(cp, ctx, NULL, fs_nir, &fs_data, true);
   if (cs->clip_xy_loc != ~0U)
      pvr_volcanic_reapply_fs_fragcoord_xy(cp, fs_nir, &fs_data, cs->clip_xy_loc);
   pco_data fs_pre_pp_data = { 0 };
   pvr_volcanic_save_draw_pre_pp_data(fs_nir, &fs_data, &fs_pre_pp_data, mem_ctx);
   struct pvr_volcanic_pre_pp_src fs_pre_pp_src = {
      .rebuild = pvr_volcanic_rebuild_clamp_fs_pre_pp,
      .device = device,
      .ctx = ctx,
      .pipeline = cp,
      .fs_blob = cs->fs_nir_blob,
      .fs_blob_size = cs->fs_nir_size,
      .clamp_fs_data = &cs->fs_data,
      .is_fs = true,
      .vp_start = cs->fs_vp_start,
      .vp_count = cs->fs_vp_count,
      .clip_xy_loc = cs->clip_xy_loc,
   };
   pco_postprocess_nir(ctx, fs_nir, &fs_data);
   pvr_volcanic_setup_fragment_data(&device->pdevice->dev_info,
                                    cp, &fs_data, &cs->vs_data, fs_nir, cs->layout);
   pvr_volcanic_setup_ubo_sh_spans(&fs_data, fs_nir, cs->layout,
                                   &cp->graphics.fs_ubo_sh);

   if (pvr_volcanic_draw_shareds_over_budget(&fs_data)) {
      blob_reader_init(&r, cs->fs_nir_blob, cs->fs_nir_size);
      fs_nir = nir_deserialize(mem_ctx, pco_ctx_nir_options(ctx), &r);
      if (!fs_nir)
         goto fail;
      memset(&fs_data, 0, sizeof(fs_data));
      pvr_volcanic_save_draw_desc_data(&fs_data, &cs->fs_data, mem_ctx);
      pvr_volcanic_keep_draw_desc_in_memory(&fs_data);
      fs_pre_pp_src.desc_in_memory = true;
      cp->graphics.fs_fragcoord_vp_start = cs->fs_vp_start;
      cp->graphics.fs_fragcoord_vp_count = cs->fs_vp_count;
      lower_fragment_ex(cp, ctx, NULL, fs_nir, &fs_data, true);
      if (cs->clip_xy_loc != ~0U)
         pvr_volcanic_reapply_fs_fragcoord_xy(cp, fs_nir, &fs_data, cs->clip_xy_loc);
      pvr_volcanic_save_draw_pre_pp_data(fs_nir, &fs_data, &fs_pre_pp_data, mem_ctx);
      pco_postprocess_nir(ctx, fs_nir, &fs_data);
      pvr_volcanic_setup_fragment_data(&device->pdevice->dev_info,
                                       cp, &fs_data, &cs->vs_data, fs_nir, cs->layout);
      pvr_volcanic_setup_ubo_sh_spans(&fs_data, fs_nir, cs->layout,
                                      &cp->graphics.fs_ubo_sh);
   }

   if (pvr_volcanic_nir_uses_intrinsic(fs_nir, nir_intrinsic_load_packed_sample_location_pco) &&
       fs_data.fs.sample_locations.count == 0U)
      goto fail;

   pco_shader *fs_shader = pvr_volcanic_compile_fragment_with_retry(
      ctx, &device->pdevice->dev_info, cp, &cs->vs_data, cs->layout,
      false, ~0U, &fs_nir, &fs_data, &fs_pre_pp_src, &fs_pre_pp_data, mem_ctx);
   uint8_t *tmp_bin = NULL;
   VkResult res = pvr_volcanic_upload_encoded_graphics_shader(
      device, &device->vk.alloc, fs_shader, &cp->graphics.fs_shader_bo,
      &tmp_bin, &cp->graphics.fs_binary_size);
   vk_free(&device->vk.alloc, tmp_bin);
   cp->graphics.fs_binary_copy = NULL;
   if (res != VK_SUCCESS)
      goto fail;

   const pco_data *sdata = pco_shader_data(fs_shader);
   cp->graphics.fs_usc_temps = sdata->common.temps;
   cp->graphics.fs_usc_coeffs = sdata->common.coeffs;
   cp->graphics.fs_usc_shareds = sdata->common.shareds;
   pvr_volcanic_copy_const_pool(cp->graphics.fs_const_pool,
                                &cp->graphics.fs_const_pool_count,
                                &cp->graphics.fs_const_pool_sh_start,
                                sdata->common.const_pool,
                                sdata->common.const_pool_count,
                                sdata->common.const_pool_sh_start);
   cp->graphics.fs_point_sampler = sdata->common.point_sampler;
   cp->graphics.fs_entry_offset = sdata->common.entry_offset;
   cp->graphics.fs_has_preamble = sdata->common.uses.preamble;
   cp->graphics.fs_preamble_offset = sdata->common.preamble_offset;
   cp->graphics.fs_preamble_temps = sdata->common.preamble_temps;
   cp->graphics.fs_uses_w = sdata->fs.uses.w;
   cp->graphics.fs_uses_z = sdata->fs.uses.z;
   cp->graphics.fs_uses_depth_feedback =
      !sdata->fs.uses.no_isp_feedback && sdata->fs.uses.depth_feedback;
   cp->graphics.fs_uses_discard =
      !sdata->fs.uses.no_isp_feedback && sdata->fs.uses.discard;
   cp->graphics.fs_has_discard_or_mask |=
      sdata->fs.uses.discard || sdata->fs.uses.fbfetch ||
      cp->graphics.alpha_to_coverage;
   cp->graphics.fs_writes_memory = fs_nir->info.writes_memory;
   cp->graphics.fs_color_write_mask =
      pvr_volcanic_map_color_write_mask(
         cp, pvr_volcanic_fs_color_output_mask(fs_nir));
   if (cp->graphics.fs_has_discard_or_mask)
      cp->graphics.fs_uncond_color_mask = 0U;
   cp->graphics.is_translucent |= sdata->fs.uses.fbfetch;
   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      cp->graphics.fs_desc_set_used[s] = sdata->common.desc_sets[s].used;
      cp->graphics.fs_desc_set_in_memory[s] = sdata->common.desc_sets[s].in_memory;
      cp->graphics.fs_desc_set_sh_start[s] = sdata->common.desc_sets[s].range.start;
      cp->graphics.fs_desc_set_sh_count[s] = sdata->common.desc_sets[s].range.count;
      cp->graphics.fs_desc_set_dyn_sh_start[s] = sdata->common.desc_sets[s].dynamic_range.start;
      cp->graphics.fs_desc_set_dyn_sh_count[s] = sdata->common.desc_sets[s].dynamic_range.count;
   }
   pvr_volcanic_fill_vs_non_ubo_bindings(cp->graphics.fs_non_ubo_bindings,
                                         &sdata->common);
   pvr_volcanic_refresh_gfx_non_ubo_set_mask(cp);
   cp->graphics.fs_push_const_start = sdata->common.push_consts.range.start;
   cp->graphics.fs_push_const_count = sdata->common.push_consts.range.count;
   cp->graphics.fs_ia_sampler = sdata->common.ia_sampler;
   cp->graphics.fs_blend_consts_start = sdata->fs.blend_consts.start;
   cp->graphics.fs_blend_consts_count = sdata->fs.blend_consts.count;
   cp->graphics.fs_blend_consts_needed = sdata->fs.blend_consts_needed;
   cp->graphics.fs_meta_start = sdata->fs.meta.start;
   cp->graphics.fs_meta_count = sdata->fs.meta.count;
   cp->graphics.fs_tile_buffers_start = sdata->fs.tile_buffers.start;
   cp->graphics.fs_tile_buffers_count = sdata->fs.tile_buffers.count;
   cp->graphics.fs_front_face_op_start = sdata->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].start;
   cp->graphics.fs_front_face_op_count = sdata->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count;
   cp->graphics.fs_scratch_size = sdata->common.scratch;
   cp->graphics.fs_scratch_start = sdata->common.scratch_info.start;
   cp->graphics.fs_scratch_count = sdata->common.scratch_info.count;
   cp->graphics.fs_spill_size = sdata->common.spilled_temps * sizeof(uint32_t);
   cp->graphics.fs_spill_start = sdata->common.spill_info.start;
   cp->graphics.fs_spill_count = sdata->common.spill_info.count;
   cp->graphics.fs_subgroup_size =
      fs_nir->info.api_subgroup_size ? fs_nir->info.api_subgroup_size
                                     : cp->target_info.subgroup_size;
   cp->graphics.fs_sg_shmem_size = sdata->fs.global_shmem_size;
   cp->graphics.fs_sg_shmem_start = sdata->fs.shmem.start;
   cp->graphics.fs_sg_shmem_count = sdata->fs.shmem.count;

   const bool sample_rate =
      (sdata->fs.uses.sample_shading || cp->graphics.sample_shading_enable) &&
      sdata->fs.rasterization_samples > 1;
   if (!pvr_volcanic_fs_coeff_common_fits(cp->graphics.fs_usc_coeffs,
                                          sample_rate,
                                          sdata->fs.rasterization_samples))
      goto fail;
   cp->graphics.fs_sample_rate = sample_rate;
   res = pvr_volcanic_upload_fragment_pds(
      device, cp, sample_rate, MAX2(sdata->fs.rasterization_samples, 1U));
   if (res == VK_SUCCESS)
      res = pvr_volcanic_upload_coeff_pds(device, cp);
   if (res != VK_SUCCESS)
      goto fail;

   ralloc_free(mem_ctx);
   p_atomic_set(&cs->pipe, cp);
   mtx_unlock(&cs->lock);
   return cp;

fail:
   if (cp->graphics.fs_pds_primary.pvr_bo)
      pvr_bo_suballoc_free(cp->graphics.fs_pds_primary.pvr_bo);
   if (cp->graphics.fs_coeff_pds.pvr_bo)
      pvr_bo_suballoc_free(cp->graphics.fs_coeff_pds.pvr_bo);
   if (cp->graphics.fs_coeff_pds_fan.pvr_bo)
      pvr_bo_suballoc_free(cp->graphics.fs_coeff_pds_fan.pvr_bo);
   if (cp->graphics.fs_shader_bo)
      pvr_bo_suballoc_free(cp->graphics.fs_shader_bo);
   vk_free(&device->vk.alloc, cp);
   ralloc_free(mem_ctx);
   p_atomic_set(&cs->failed, true);
   mtx_unlock(&cs->lock);
   return NULL;
}

static uint8_t pvr_volcanic_gpl_nir_base_type(nir_alu_type type)
{
   switch (nir_alu_type_get_base_type(type)) {
   case nir_type_int:
      return 1U;
   case nir_type_uint:
      return 2U;
   case nir_type_float:
   default:
      return 0U;
   }
}

static nir_alu_type pvr_volcanic_gpl_base_type_to_nir(uint8_t base_type)
{
   switch (base_type) {
   case 1U:
      return nir_type_int32;
   case 2U:
      return nir_type_uint32;
   case 0U:
   default:
      return nir_type_float32;
   }
}

static enum glsl_base_type pvr_volcanic_gpl_base_type_to_glsl(uint8_t base_type)
{
   switch (base_type) {
   case 1U:
      return GLSL_TYPE_INT;
   case 2U:
      return GLSL_TYPE_UINT;
   case 0U:
   default:
      return GLSL_TYPE_FLOAT;
   }
}

static enum pipe_format pvr_volcanic_gpl_identity_pipe_format(uint8_t base_type,
                                                              uint8_t comps)
{
   static const enum pipe_format tbl[3][4] = {
      {
         PIPE_FORMAT_R32_FLOAT,
         PIPE_FORMAT_R32G32_FLOAT,
         PIPE_FORMAT_R32G32B32_FLOAT,
         PIPE_FORMAT_R32G32B32A32_FLOAT,
      },
      {
         PIPE_FORMAT_R32_SINT,
         PIPE_FORMAT_R32G32_SINT,
         PIPE_FORMAT_R32G32B32_SINT,
         PIPE_FORMAT_R32G32B32A32_SINT,
      },
      {
         PIPE_FORMAT_R32_UINT,
         PIPE_FORMAT_R32G32_UINT,
         PIPE_FORMAT_R32G32B32_UINT,
         PIPE_FORMAT_R32G32B32A32_UINT,
      },
   };
   const unsigned row = base_type < 3U ? base_type : 0U;
   const unsigned col = CLAMP(comps, 1U, 4U) - 1U;
   return tbl[row][col];
}

static bool pvr_volcanic_gpl_format_is_identity(VkFormat vk_fmt,
                                                uint8_t vs_comps,
                                                uint8_t base_type)
{
   const enum pipe_format pfmt = vk_format_to_pipe_format(vk_fmt);
   if (pfmt == PIPE_FORMAT_NONE)
      return false;

   unsigned fmt_comps = 0U;
   uint8_t fmt_type = 0xffU;
   switch (pfmt) {
   case PIPE_FORMAT_R32_FLOAT:
      fmt_comps = 1U; fmt_type = 0U; break;
   case PIPE_FORMAT_R32G32_FLOAT:
      fmt_comps = 2U; fmt_type = 0U; break;
   case PIPE_FORMAT_R32G32B32_FLOAT:
      fmt_comps = 3U; fmt_type = 0U; break;
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      fmt_comps = 4U; fmt_type = 0U; break;
   case PIPE_FORMAT_R32_SINT:
      fmt_comps = 1U; fmt_type = 1U; break;
   case PIPE_FORMAT_R32G32_SINT:
      fmt_comps = 2U; fmt_type = 1U; break;
   case PIPE_FORMAT_R32G32B32_SINT:
      fmt_comps = 3U; fmt_type = 1U; break;
   case PIPE_FORMAT_R32G32B32A32_SINT:
      fmt_comps = 4U; fmt_type = 1U; break;
   case PIPE_FORMAT_R32_UINT:
      fmt_comps = 1U; fmt_type = 2U; break;
   case PIPE_FORMAT_R32G32_UINT:
      fmt_comps = 2U; fmt_type = 2U; break;
   case PIPE_FORMAT_R32G32B32_UINT:
      fmt_comps = 3U; fmt_type = 2U; break;
   case PIPE_FORMAT_R32G32B32A32_UINT:
      fmt_comps = 4U; fmt_type = 2U; break;
   default:
      return false;
   }

   return fmt_type == base_type && fmt_comps >= vs_comps;
}

static bool pvr_volcanic_blend_opts_uses_consts(const nir_lower_blend_options *opts,
                                                uint32_t rt_count)
{
   if (opts->logicop_enable)
      return false;
   for (uint32_t u = 0U; u < rt_count && u < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; u++) {
      const enum pipe_blendfactor fs[4] = {
         opts->rt[u].rgb.src_factor,
         opts->rt[u].rgb.dst_factor,
         opts->rt[u].alpha.src_factor,
         opts->rt[u].alpha.dst_factor,
      };
      for (unsigned k = 0U; k < 4U; k++) {
         if (fs[k] == PIPE_BLENDFACTOR_CONST_COLOR ||
             fs[k] == PIPE_BLENDFACTOR_INV_CONST_COLOR ||
             fs[k] == PIPE_BLENDFACTOR_CONST_ALPHA ||
             fs[k] == PIPE_BLENDFACTOR_INV_CONST_ALPHA)
            return true;
      }
   }
   return false;
}

static void pvr_volcanic_gpl_capture_vi(struct pvr_device *device,
                                        struct pvr_volcanic_pipeline *pipeline,
                                        const VkGraphicsPipelineCreateInfo *info)
{
   pipeline->graphics.topology = info->pInputAssemblyState
                                    ? info->pInputAssemblyState->topology
                                    : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   pipeline->graphics.primitive_restart =
      info->pInputAssemblyState && info->pInputAssemblyState->primitiveRestartEnable;
   pipeline->graphics.dynamic_stride = false;
   BITSET_ZERO(pipeline->graphics.vi_dynamic_states);
   if (info->pDynamicState && info->pDynamicState->pDynamicStates) {
      vk_get_dynamic_graphics_states(pipeline->graphics.vi_dynamic_states,
                                     info->pDynamicState,
                                     &device->vk);
      for (unsigned j = 0U; j < info->pDynamicState->dynamicStateCount; j++) {
         if (info->pDynamicState->pDynamicStates[j] ==
             VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE)
            pipeline->graphics.dynamic_stride = true;
      }
   }

   pipeline->graphics.vertex_binding_count = 0U;
   pipeline->graphics.vertex_attrib_count = 0U;
   pipeline->graphics.split_instances = false;
   pipeline->graphics.has_zero_divisor_instance = false;
   if (info->pVertexInputState) {
      const VkPipelineVertexInputStateCreateInfo *vi = info->pVertexInputState;
      const VkPipelineVertexInputDivisorStateCreateInfo *divisors =
         vk_find_struct_const(vi->pNext, PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO);
      uint32_t n_bindings = vi->pVertexBindingDescriptions
                               ? MIN2(vi->vertexBindingDescriptionCount,
                                      PVR_VOLCANIC_MAX_VERTEX_BINDINGS)
                               : 0U;
      pipeline->graphics.vertex_binding_count = n_bindings;
      for (uint32_t b = 0U; b < n_bindings; b++) {
         pipeline->graphics.vertex_bindings[b].binding =
            vi->pVertexBindingDescriptions[b].binding;
         pipeline->graphics.vertex_bindings[b].stride =
            vi->pVertexBindingDescriptions[b].stride;
         pipeline->graphics.vertex_bindings[b].input_rate =
            vi->pVertexBindingDescriptions[b].inputRate;
         uint32_t divisor = 1U;
         for (uint32_t j = 0U; divisors && j < divisors->vertexBindingDivisorCount; ++j) {
            if (divisors->pVertexBindingDivisors[j].binding ==
                vi->pVertexBindingDescriptions[b].binding) {
               divisor = divisors->pVertexBindingDivisors[j].divisor;
               break;
            }
         }
         pipeline->graphics.vertex_bindings[b].divisor = divisor;
         pipeline->graphics.split_instances |=
            divisor > 1U &&
            vi->pVertexBindingDescriptions[b].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
         pipeline->graphics.has_zero_divisor_instance |=
            divisor == 0U &&
            vi->pVertexBindingDescriptions[b].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
      }
      uint32_t n_attribs = vi->pVertexAttributeDescriptions
                              ? MIN2(vi->vertexAttributeDescriptionCount,
                                     PVR_VOLCANIC_MAX_VERTEX_ATTRIBS)
                              : 0U;
      pipeline->graphics.vertex_attrib_count = n_attribs;
      for (uint32_t a = 0U; a < n_attribs; a++) {
         pipeline->graphics.vertex_attribs[a].location =
            vi->pVertexAttributeDescriptions[a].location;
         pipeline->graphics.vertex_attribs[a].binding =
            vi->pVertexAttributeDescriptions[a].binding;
         pipeline->graphics.vertex_attribs[a].offset =
            vi->pVertexAttributeDescriptions[a].offset;
         pipeline->graphics.vertex_attribs[a].format =
            vi->pVertexAttributeDescriptions[a].format;
         pipeline->graphics.vertex_attribs[a].vi_start = 0U;
         pipeline->graphics.vertex_attribs[a].vi_dwords = 0U;
      }
   }
}

static void pvr_volcanic_capture_viewports(
   struct pvr_volcanic_pipeline *pipeline,
   const VkPipelineViewportStateCreateInfo *vp,
   const BITSET_WORD *dynamic)
{
   /* Ordinary dynamic state supplies only the arrays. Only WITH_COUNT
    * moves the corresponding count out of the pipeline as well.
    */
   const uint32_t views = vp && !BITSET_TEST(dynamic, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT)
                             ? MIN2(vp->viewportCount, PVR_VOLCANIC_MAX_VIEWPORTS) : 0;
   const uint32_t scissors = vp && !BITSET_TEST(dynamic, MESA_VK_DYNAMIC_VP_SCISSOR_COUNT)
                                ? MIN2(vp->scissorCount, PVR_VOLCANIC_MAX_VIEWPORTS) : 0;
   pipeline->graphics.static_viewport_count = views;
   pipeline->graphics.static_scissor_count = scissors;
   pipeline->graphics.has_static_viewport =
      views && !BITSET_TEST(dynamic, MESA_VK_DYNAMIC_VP_VIEWPORTS) && vp->pViewports;
   pipeline->graphics.has_static_scissor =
      scissors && !BITSET_TEST(dynamic, MESA_VK_DYNAMIC_VP_SCISSORS) && vp->pScissors;
   if (pipeline->graphics.has_static_viewport)
      memcpy(pipeline->graphics.static_viewports, vp->pViewports,
             views * sizeof(VkViewport));
   if (pipeline->graphics.has_static_scissor)
      memcpy(pipeline->graphics.static_scissors, vp->pScissors,
             scissors * sizeof(VkRect2D));
}

static bool pvr_volcanic_provoking_last(const VkPipelineRasterizationStateCreateInfo *rs)
{
   const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT *pv =
      vk_find_struct_const(rs->pNext,
                           PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT);
   return pv && pv->provokingVertexMode == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
}

static void pvr_volcanic_gpl_capture_pre_rast_state(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   const VkGraphicsPipelineCreateInfo *info)
{
   if (info->pRasterizationState) {
      const VkPipelineRasterizationStateCreateInfo *rs = info->pRasterizationState;
      const VkPipelineRasterizationDepthClipStateCreateInfoEXT *dc =
         vk_find_struct_const(rs->pNext,
                              PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT);
      pipeline->graphics.rasterizer_discard = rs->rasterizerDiscardEnable == VK_TRUE;
      pipeline->graphics.provoking_last = pvr_volcanic_provoking_last(rs);
      pipeline->graphics.polygon_mode = rs->polygonMode;
      pipeline->graphics.cull_mode = rs->cullMode;
      pipeline->graphics.front_face = rs->frontFace;
      pipeline->graphics.line_width = rs->lineWidth;
      pipeline->graphics.depth_bias_enable = rs->depthBiasEnable == VK_TRUE;
      pipeline->graphics.depth_bias_constant_factor = rs->depthBiasConstantFactor;
      pipeline->graphics.depth_bias_clamp = rs->depthBiasClamp;
      pipeline->graphics.depth_bias_slope_factor = rs->depthBiasSlopeFactor;
      pipeline->graphics.depth_clamp_enable = rs->depthClampEnable == VK_TRUE;
      if (dc) {
         pipeline->graphics.depth_clip_enable = dc->depthClipEnable
            ? VK_MESA_DEPTH_CLIP_ENABLE_TRUE
            : VK_MESA_DEPTH_CLIP_ENABLE_FALSE;
      } else {
         pipeline->graphics.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP;
      }
   } else {
      pipeline->graphics.polygon_mode = VK_POLYGON_MODE_FILL;
      pipeline->graphics.cull_mode = VK_CULL_MODE_NONE;
      pipeline->graphics.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
      pipeline->graphics.line_width = 1.0f;
      pipeline->graphics.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP;
   }

   BITSET_ZERO(pipeline->graphics.pre_rast_dynamic_states);
   if (info->pDynamicState && info->pDynamicState->pDynamicStates) {
      vk_get_dynamic_graphics_states(pipeline->graphics.pre_rast_dynamic_states,
                                     info->pDynamicState,
                                     &device->vk);
   }

   pvr_volcanic_capture_viewports(pipeline, info->pViewportState,
                                  pipeline->graphics.pre_rast_dynamic_states);
   if (info->pTessellationState) {
      pipeline->graphics.tess_patch_cp_static =
         (uint8_t)CLAMP(info->pTessellationState->patchControlPoints, 1U, 32U);
      const VkPipelineTessellationDomainOriginStateCreateInfo *do_info =
         vk_find_struct_const(
            info->pTessellationState->pNext,
            PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO);
      pipeline->graphics.tess_domain_origin_static =
         (uint8_t)(do_info ? do_info->domainOrigin
                           : VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT);
   }
}

static void pvr_volcanic_gpl_capture_fs_state(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   const VkGraphicsPipelineCreateInfo *info)
{
   if (info->pDepthStencilState) {
      const VkPipelineDepthStencilStateCreateInfo *ds = info->pDepthStencilState;
      pipeline->graphics.depth_test_enable = ds->depthTestEnable == VK_TRUE;
      if (ds->depthTestEnable) {
         pipeline->graphics.depth_write_enable = ds->depthWriteEnable == VK_TRUE;
         pipeline->graphics.depth_compare_op = ds->depthCompareOp;
      } else {
         pipeline->graphics.depth_write_enable = false;
         pipeline->graphics.depth_compare_op = VK_COMPARE_OP_ALWAYS;
      }
      pipeline->graphics.stencil_test_enable = ds->stencilTestEnable == VK_TRUE;
      pipeline->graphics.stencil_front = ds->front;
      pipeline->graphics.stencil_back = ds->back;
   } else {
      const VkStencilOpState default_stencil = {
         .failOp = VK_STENCIL_OP_KEEP,
         .passOp = VK_STENCIL_OP_KEEP,
         .depthFailOp = VK_STENCIL_OP_KEEP,
         .compareOp = VK_COMPARE_OP_ALWAYS,
         .compareMask = 0xffU,
         .writeMask = 0xffU,
         .reference = 0U,
      };
      pipeline->graphics.depth_test_enable = false;
      pipeline->graphics.depth_write_enable = false;
      pipeline->graphics.depth_compare_op = VK_COMPARE_OP_ALWAYS;
      pipeline->graphics.stencil_test_enable = false;
      pipeline->graphics.stencil_front = default_stencil;
      pipeline->graphics.stencil_back = default_stencil;
   }

   BITSET_ZERO(pipeline->graphics.fs_dynamic_states);
   if (info->pDynamicState && info->pDynamicState->pDynamicStates) {
      vk_get_dynamic_graphics_states(pipeline->graphics.fs_dynamic_states,
                                     info->pDynamicState,
                                     &device->vk);
   }
}

/* Populate graphics color attachment formats and locations from renderPass or dynamic rendering. */
static void pvr_volcanic_init_color_attachments(
   const struct pvr_device_info *dev_info,
   struct pvr_volcanic_pipeline *pipeline,
   const VkGraphicsPipelineCreateInfo *info)
{
   pipeline->graphics.color_attachment_count = 0U;
   memset(pipeline->graphics.color_formats, 0,
          sizeof(pipeline->graphics.color_formats));
   memset(pipeline->graphics.color_attachment_locations,
          MESA_VK_ATTACHMENT_UNUSED,
          sizeof(pipeline->graphics.color_attachment_locations));
   pipeline->graphics.union_color_count = 0U;
   memset(pipeline->graphics.union_color_formats, 0,
          sizeof(pipeline->graphics.union_color_formats));
   memset(pipeline->graphics.color_to_union_slot, -1,
          sizeof(pipeline->graphics.color_to_union_slot));
   memset(pipeline->graphics.ia_formats, 0,
          sizeof(pipeline->graphics.ia_formats));
   memset(pipeline->graphics.input_to_union_slot, -1,
          sizeof(pipeline->graphics.input_to_union_slot));
   pipeline->graphics.has_onchip_ia = false;

   if (info->renderPass != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, info->renderPass);
      if (pass && info->subpass < pass->subpass_count && pass->subpasses) {
         const struct pvr_volcanic_subpass *subpass =
            &pass->subpasses[info->subpass];
         pipeline->graphics.color_attachment_count =
            MIN2(subpass->color_attachment_count,
                 ARRAY_SIZE(pipeline->graphics.color_formats));
         for (uint32_t a = 0U; a < pipeline->graphics.color_attachment_count; ++a) {
            uint32_t index = subpass->color_attachments[a];
            if (index != VK_ATTACHMENT_UNUSED && pass->attachment_formats &&
                index < pass->attachment_count)
               pipeline->graphics.color_formats[a] =
                  pass->attachment_formats[index];
            pipeline->graphics.color_attachment_locations[a] = (uint8_t)a;
            pipeline->graphics.color_to_union_slot[a] =
               subpass->has_onchip_ia_merge ? subpass->color_to_union_slot[a]
                                            : (int8_t)a;
         }
         if (subpass->has_onchip_ia_merge) {
            pipeline->graphics.has_onchip_ia = true;
            pipeline->graphics.union_color_count =
               MIN2(subpass->union_color_attachment_count,
                    PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
            for (uint32_t u = 0U; u < pipeline->graphics.union_color_count; ++u) {
               uint32_t index = subpass->union_color_attachments[u];
               if (index != VK_ATTACHMENT_UNUSED && pass->attachment_formats &&
                   index < pass->attachment_count)
                  pipeline->graphics.union_color_formats[u] =
                     pass->attachment_formats[index];
            }
            const uint32_t icount = MIN2(subpass->input_attachment_count,
                                         PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
            for (uint32_t i = 0U; i < icount; ++i) {
               const int8_t u = subpass->input_to_union_slot[i];
               if (u >= 0 && (uint32_t)u < pipeline->graphics.union_color_count) {
                  pipeline->graphics.input_to_union_slot[i] = u;
                  pipeline->graphics.ia_formats[i] =
                     pipeline->graphics.union_color_formats[u];
               }
            }
         }
      }
      return;
   }

   const VkPipelineRenderingCreateInfo *rendering =
      vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);
   if (rendering && rendering->colorAttachmentCount &&
       rendering->pColorAttachmentFormats) {
      pipeline->graphics.color_attachment_count =
         MIN2(rendering->colorAttachmentCount,
              ARRAY_SIZE(pipeline->graphics.color_formats));
      memcpy(pipeline->graphics.color_formats,
             rendering->pColorAttachmentFormats,
             pipeline->graphics.color_attachment_count * sizeof(VkFormat));
      for (uint32_t a = 0U; a < pipeline->graphics.color_attachment_count; a++)
         pipeline->graphics.color_attachment_locations[a] = (uint8_t)a;
   }

   const VkRenderingAttachmentLocationInfo *loc_info =
      vk_find_struct_const(info->pNext, RENDERING_ATTACHMENT_LOCATION_INFO);
   if (loc_info && loc_info->pColorAttachmentLocations) {
      const uint32_t loc_cnt =
         MIN2(loc_info->colorAttachmentCount,
              MIN2(pipeline->graphics.color_attachment_count,
                   PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS));
      for (uint32_t a = 0U; a < loc_cnt; a++) {
         const uint32_t loc = loc_info->pColorAttachmentLocations[a];
         pipeline->graphics.color_attachment_locations[a] =
            (loc < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
               ? (uint8_t)loc
               : MESA_VK_ATTACHMENT_UNUSED;
      }
   }

   /* Single-pass VK_KHR_dynamic_rendering_local_read: wire color attachments
    * whose input indices are declared in VkRenderingInputAttachmentIndexInfo
    * directly to on-chip PIXOUT registers or tile buffers.
    */
   const VkRenderingInputAttachmentIndexInfo *ia_info =
      vk_find_struct_const(info->pNext, RENDERING_INPUT_ATTACHMENT_INDEX_INFO);
   if (ia_info && ia_info->pColorAttachmentInputIndices &&
       pipeline->graphics.color_attachment_count > 0U) {
      const uint32_t rt_count =
         MIN2(pipeline->graphics.color_attachment_count,
              PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
      const uint32_t ia_cnt = MIN2(ia_info->colorAttachmentCount, rt_count);
      bool any_ia = false;
      for (uint32_t a = 0U; a < ia_cnt; a++) {
         const uint32_t idx = ia_info->pColorAttachmentInputIndices[a];
         if (idx >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS ||
             pipeline->graphics.color_formats[a] == VK_FORMAT_UNDEFINED)
            continue;
         if (pipeline->graphics.input_to_union_slot[idx] >= 0)
            continue;
         pipeline->graphics.input_to_union_slot[idx] = (int8_t)a;
         pipeline->graphics.ia_formats[idx] =
            pipeline->graphics.color_formats[a];
         any_ia = true;
      }
      if (any_ia) {
         pipeline->graphics.has_onchip_ia = true;
         pipeline->graphics.union_color_count = rt_count;
         memcpy(pipeline->graphics.union_color_formats,
                pipeline->graphics.color_formats,
                sizeof(pipeline->graphics.union_color_formats));
         for (uint32_t a = 0U; a < rt_count; a++)
            pipeline->graphics.color_to_union_slot[a] = (int8_t)a;
      }
   }
}

static void pvr_volcanic_gpl_capture_fout_state(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   const VkGraphicsPipelineCreateInfo *info)
{
   pipeline->graphics.sample_mask =
      info->pMultisampleState && info->pMultisampleState->pSampleMask
         ? info->pMultisampleState->pSampleMask[0]
         : 0xffffU;
   pipeline->graphics.fout_rasterization_samples =
      (info->pMultisampleState && info->pMultisampleState->rasterizationSamples)
         ? (uint16_t)info->pMultisampleState->rasterizationSamples
         : 1U;
   pipeline->graphics.fout_has_depth_stencil =
      pvr_volcanic_pipeline_has_depth_stencil(info);
   pipeline->graphics.fout_single_sampled_pass =
      pvr_volcanic_pipeline_is_single_sampled_pass(info);

   pvr_volcanic_init_color_attachments(&device->pdevice->dev_info, pipeline, info);

   BITSET_ZERO(pipeline->graphics.fout_dynamic_states);
   if (info->pDynamicState && info->pDynamicState->pDynamicStates) {
      vk_get_dynamic_graphics_states(pipeline->graphics.fout_dynamic_states,
                                     info->pDynamicState,
                                     &device->vk);
   }

   pco_data tmp_fs_data = { 0 };
   pvr_volcanic_init_fragment_data(device, &tmp_fs_data, pipeline, info);
   pipeline->graphics.fout_blend_opts = tmp_fs_data.fs.blend_opts;
}

static VkResult pvr_volcanic_gpl_copy_blob(struct pvr_device *device,
                                           const VkAllocationCallbacks *allocator,
                                           const uint8_t *src,
                                           size_t size,
                                           uint8_t **dst_out,
                                           size_t *size_out)
{
   vk_free2(&device->vk.alloc, allocator, *dst_out);
   *dst_out = NULL;
   *size_out = 0U;
   if (!src || !size)
      return VK_SUCCESS;
   uint8_t *copy = vk_alloc2(&device->vk.alloc, allocator, size, 8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!copy)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   memcpy(copy, src, size);
   *dst_out = copy;
   *size_out = size;
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_gpl_merge_library(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *dst,
   const struct pvr_volcanic_pipeline *src,
   const VkAllocationCallbacks *allocator)
{
   const VkGraphicsPipelineLibraryFlagsEXT lf = src->graphics.lib_flags;
   VkResult res = VK_SUCCESS;

   if (lf & VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT) {
      dst->graphics.topology = src->graphics.topology;
      dst->graphics.primitive_restart = src->graphics.primitive_restart;
      dst->graphics.dynamic_stride = src->graphics.dynamic_stride;
      dst->graphics.split_instances = src->graphics.split_instances;
      dst->graphics.has_zero_divisor_instance = src->graphics.has_zero_divisor_instance;
      dst->graphics.vertex_binding_count = src->graphics.vertex_binding_count;
      memcpy(dst->graphics.vertex_bindings, src->graphics.vertex_bindings,
             sizeof(dst->graphics.vertex_bindings));
      dst->graphics.vertex_attrib_count = src->graphics.vertex_attrib_count;
      memcpy(dst->graphics.vertex_attribs, src->graphics.vertex_attribs,
             sizeof(dst->graphics.vertex_attribs));
      BITSET_OR(dst->graphics.vi_dynamic_states, dst->graphics.vi_dynamic_states,
                src->graphics.vi_dynamic_states);
   }

   if (lf & VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT) {
      dst->graphics.rasterizer_discard = src->graphics.rasterizer_discard;
      dst->graphics.provoking_last = src->graphics.provoking_last;
      dst->graphics.polygon_mode = src->graphics.polygon_mode;
      dst->graphics.cull_mode = src->graphics.cull_mode;
      dst->graphics.front_face = src->graphics.front_face;
      dst->graphics.line_width = src->graphics.line_width;
      dst->graphics.depth_bias_enable = src->graphics.depth_bias_enable;
      dst->graphics.depth_bias_constant_factor = src->graphics.depth_bias_constant_factor;
      dst->graphics.depth_bias_clamp = src->graphics.depth_bias_clamp;
      dst->graphics.depth_bias_slope_factor = src->graphics.depth_bias_slope_factor;
      dst->graphics.depth_clamp_enable = src->graphics.depth_clamp_enable;
      dst->graphics.depth_clip_enable = src->graphics.depth_clip_enable;
      dst->graphics.has_static_viewport = src->graphics.has_static_viewport;
      dst->graphics.static_viewport_count = src->graphics.static_viewport_count;
      memcpy(dst->graphics.static_viewports, src->graphics.static_viewports,
             sizeof(dst->graphics.static_viewports));
      dst->graphics.has_static_scissor = src->graphics.has_static_scissor;
      dst->graphics.static_scissor_count = src->graphics.static_scissor_count;
      memcpy(dst->graphics.static_scissors, src->graphics.static_scissors,
             sizeof(dst->graphics.static_scissors));
      BITSET_OR(dst->graphics.pre_rast_dynamic_states,
                dst->graphics.pre_rast_dynamic_states,
                src->graphics.pre_rast_dynamic_states);

      if (src->graphics.vs_layout) {
         if (dst->graphics.vs_layout)
            vk_pipeline_layout_unref(&device->vk, dst->graphics.vs_layout);
         dst->graphics.vs_layout = vk_pipeline_layout_ref(src->graphics.vs_layout);
      }

      if (src->graphics.stage_mask & VK_SHADER_STAGE_VERTEX_BIT) {
         dst->graphics.stage_mask |= VK_SHADER_STAGE_VERTEX_BIT;
         dst->graphics.vs_nir_instr_count = src->graphics.vs_nir_instr_count;
         dst->graphics.has_xfb = src->graphics.has_xfb;
         dst->graphics.xfb_buffers_written = src->graphics.xfb_buffers_written;
         memcpy(dst->graphics.xfb_strides, src->graphics.xfb_strides,
                sizeof(dst->graphics.xfb_strides));
         dst->graphics.vs_xfb_range = src->graphics.vs_xfb_range;
         dst->graphics.gs_xfb_streams_written = src->graphics.gs_xfb_streams_written;
         memcpy(dst->graphics.gs_xfb_buffers, src->graphics.gs_xfb_buffers,
                sizeof(dst->graphics.gs_xfb_buffers));
         memcpy(dst->graphics.gs_xfb_strides, src->graphics.gs_xfb_strides,
                sizeof(dst->graphics.gs_xfb_strides));
         memcpy(dst->graphics.gs_xfb_stream_dwords, src->graphics.gs_xfb_stream_dwords,
                sizeof(dst->graphics.gs_xfb_stream_dwords));
         dst->graphics.gs_xfb_output_count = src->graphics.gs_xfb_output_count;
         memcpy(dst->graphics.gs_xfb_outputs, src->graphics.gs_xfb_outputs,
                sizeof(dst->graphics.gs_xfb_outputs));
         dst->graphics.vs_has_psiz = src->graphics.vs_has_psiz;
         dst->graphics.vs_has_viewport = src->graphics.vs_has_viewport;
         dst->graphics.vs_has_layer = src->graphics.vs_has_layer;
         dst->graphics.vs_writes_memory = src->graphics.vs_writes_memory;
         dst->graphics.pre_raster_writes_memory =
            src->graphics.pre_raster_writes_memory;
         dst->graphics.vs_reads_global_mem = src->graphics.vs_reads_global_mem;
         dst->graphics.vs_uses_non_ubo_desc = src->graphics.vs_uses_non_ubo_desc;
         memcpy(dst->graphics.vs_non_ubo_bindings, src->graphics.vs_non_ubo_bindings,
                sizeof(dst->graphics.vs_non_ubo_bindings));
         pvr_volcanic_refresh_gfx_non_ubo_set_mask(dst);
         dst->graphics.vs_clip_cull_planes = src->graphics.vs_clip_cull_planes;
         dst->graphics.vs_output_clip_planes = src->graphics.vs_output_clip_planes;
         dst->graphics.vs_fullscreen_cover = src->graphics.vs_fullscreen_cover;
         dst->graphics.vs_point_sampler = src->graphics.vs_point_sampler;
         dst->graphics.vs_usc_temps = src->graphics.vs_usc_temps;
         dst->graphics.vs_usc_vtxins = src->graphics.vs_usc_vtxins;
         dst->graphics.vs_usc_vtxouts = src->graphics.vs_usc_vtxouts;
         dst->graphics.vs_usc_shareds = src->graphics.vs_usc_shareds;
         dst->graphics.vs_ubo_sh = src->graphics.vs_ubo_sh;
         pvr_volcanic_copy_const_pool(dst->graphics.vs_const_pool,
                                      &dst->graphics.vs_const_pool_count,
                                      &dst->graphics.vs_const_pool_sh_start,
                                      src->graphics.vs_const_pool,
                                      src->graphics.vs_const_pool_count,
                                      src->graphics.vs_const_pool_sh_start);
         dst->graphics.vs_view_index = src->graphics.vs_view_index;
         dst->graphics.vs_entry_offset = src->graphics.vs_entry_offset;
         dst->graphics.vs_has_preamble = src->graphics.vs_has_preamble;
         dst->graphics.vs_preamble_offset = src->graphics.vs_preamble_offset;
         dst->graphics.vs_preamble_temps = src->graphics.vs_preamble_temps;
         dst->graphics.vertex_pds_info = src->graphics.vertex_pds_info;
         memcpy(dst->graphics.vs_desc_set_used, src->graphics.vs_desc_set_used,
                sizeof(dst->graphics.vs_desc_set_used));
         memcpy(dst->graphics.vs_desc_set_in_memory,
                src->graphics.vs_desc_set_in_memory,
                sizeof(dst->graphics.vs_desc_set_in_memory));
         memcpy(dst->graphics.vs_desc_set_sh_start, src->graphics.vs_desc_set_sh_start,
                sizeof(dst->graphics.vs_desc_set_sh_start));
         memcpy(dst->graphics.vs_desc_set_sh_count, src->graphics.vs_desc_set_sh_count,
                sizeof(dst->graphics.vs_desc_set_sh_count));
         memcpy(dst->graphics.vs_desc_set_dyn_sh_start,
                src->graphics.vs_desc_set_dyn_sh_start,
                sizeof(dst->graphics.vs_desc_set_dyn_sh_start));
         memcpy(dst->graphics.vs_desc_set_dyn_sh_count,
                src->graphics.vs_desc_set_dyn_sh_count,
                sizeof(dst->graphics.vs_desc_set_dyn_sh_count));
         dst->graphics.vs_push_const_start = src->graphics.vs_push_const_start;
         dst->graphics.vs_push_const_count = src->graphics.vs_push_const_count;
         dst->graphics.vs_scratch_size = src->graphics.vs_scratch_size;
         dst->graphics.vs_scratch_start = src->graphics.vs_scratch_start;
         dst->graphics.vs_scratch_count = src->graphics.vs_scratch_count;
         dst->graphics.vs_spill_size = src->graphics.vs_spill_size;
         dst->graphics.vs_spill_start = src->graphics.vs_spill_start;
         dst->graphics.vs_spill_count = src->graphics.vs_spill_count;
         dst->graphics.vs_subgroup_size = src->graphics.vs_subgroup_size;
         dst->graphics.vs_sg_shmem_size = src->graphics.vs_sg_shmem_size;
         dst->graphics.vs_sg_shmem_start = src->graphics.vs_sg_shmem_start;
         dst->graphics.vs_sg_shmem_count = src->graphics.vs_sg_shmem_count;
         dst->graphics.tcs_subgroup_size = src->graphics.tcs_subgroup_size;
         dst->graphics.tes_subgroup_size = src->graphics.tes_subgroup_size;
         dst->graphics.gs_subgroup_size = src->graphics.gs_subgroup_size;
         dst->graphics.vs_f32_linear = src->graphics.vs_f32_linear;
         dst->graphics.vs_f32_npc = src->graphics.vs_f32_npc;
         dst->graphics.vs_f32_flat = src->graphics.vs_f32_flat;
         dst->graphics.vs_gpl_decoupled = src->graphics.vs_gpl_decoupled;
         dst->graphics.vs_gpl_has_clip_xy = src->graphics.vs_gpl_has_clip_xy;
         dst->graphics.vs_gpl_clip_xy_off = src->graphics.vs_gpl_clip_xy_off;
         memcpy(dst->graphics.vs_gpl_inputs, src->graphics.vs_gpl_inputs,
                sizeof(dst->graphics.vs_gpl_inputs));
         dst->graphics.vs_gpl_output_count = src->graphics.vs_gpl_output_count;
         memcpy(dst->graphics.vs_gpl_outputs, src->graphics.vs_gpl_outputs,
                sizeof(dst->graphics.vs_gpl_outputs));
         size_t vs_sz = 0U;
         res = pvr_volcanic_gpl_copy_blob(device, allocator,
                                          src->graphics.vs_binary_copy,
                                          src->graphics.vs_binary_size,
                                          &dst->graphics.vs_binary_copy, &vs_sz);
         if (res != VK_SUCCESS)
            return res;
         dst->graphics.vs_binary_size = (uint32_t)vs_sz;
         pvr_volcanic_apply_storage_usage(dst,
                                          src->graphics.storage_image_used,
                                          src->graphics.storage_image_writable,
                                          src->graphics.storage_image_unknown);
         dst->graphics.lto_vs_robust = src->graphics.lto_vs_robust;
         res = pvr_volcanic_gpl_copy_blob(device, allocator,
                                          src->graphics.lto_vs_nir_blob,
                                          src->graphics.lto_vs_nir_size,
                                          &dst->graphics.lto_vs_nir_blob,
                                          &dst->graphics.lto_vs_nir_size);
         if (res != VK_SUCCESS)
            return res;
         dst->graphics.lto_tcs_robust = src->graphics.lto_tcs_robust;
         res = pvr_volcanic_gpl_copy_blob(device, allocator,
                                          src->graphics.lto_tcs_nir_blob,
                                          src->graphics.lto_tcs_nir_size,
                                          &dst->graphics.lto_tcs_nir_blob,
                                          &dst->graphics.lto_tcs_nir_size);
         if (res != VK_SUCCESS)
            return res;
         dst->graphics.lto_tes_robust = src->graphics.lto_tes_robust;
         res = pvr_volcanic_gpl_copy_blob(device, allocator,
                                          src->graphics.lto_tes_nir_blob,
                                          src->graphics.lto_tes_nir_size,
                                          &dst->graphics.lto_tes_nir_blob,
                                          &dst->graphics.lto_tes_nir_size);
         if (res != VK_SUCCESS)
            return res;
         dst->graphics.lto_gs_robust = src->graphics.lto_gs_robust;
         res = pvr_volcanic_gpl_copy_blob(device, allocator,
                                          src->graphics.lto_gs_nir_blob,
                                          src->graphics.lto_gs_nir_size,
                                          &dst->graphics.lto_gs_nir_blob,
                                          &dst->graphics.lto_gs_nir_size);
         if (res != VK_SUCCESS)
            return res;
         if (src->graphics.tess_patch_cp_static)
            dst->graphics.tess_patch_cp_static = src->graphics.tess_patch_cp_static;
         dst->graphics.tess_domain_origin_static =
            src->graphics.tess_domain_origin_static;
      }
   }

   if (lf & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) {
      dst->graphics.depth_test_enable = src->graphics.depth_test_enable;
      dst->graphics.depth_write_enable = src->graphics.depth_write_enable;
      dst->graphics.depth_compare_op = src->graphics.depth_compare_op;
      dst->graphics.stencil_test_enable = src->graphics.stencil_test_enable;
      dst->graphics.stencil_front = src->graphics.stencil_front;
      dst->graphics.stencil_back = src->graphics.stencil_back;
      BITSET_OR(dst->graphics.fs_dynamic_states, dst->graphics.fs_dynamic_states,
                src->graphics.fs_dynamic_states);

      if (src->graphics.fs_layout) {
         if (dst->graphics.fs_layout)
            vk_pipeline_layout_unref(&device->vk, dst->graphics.fs_layout);
         dst->graphics.fs_layout = vk_pipeline_layout_ref(src->graphics.fs_layout);
      }

      if (src->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) {
         dst->graphics.stage_mask |= VK_SHADER_STAGE_FRAGMENT_BIT;
         pvr_volcanic_apply_storage_usage(dst,
                                          src->graphics.storage_image_used,
                                          src->graphics.storage_image_writable,
                                          src->graphics.storage_image_unknown);
         dst->graphics.fs_nir_instr_count = src->graphics.fs_nir_instr_count;
         dst->graphics.fs_fragcoord_vp_start = src->graphics.fs_fragcoord_vp_start;
         dst->graphics.fs_fragcoord_vp_count = src->graphics.fs_fragcoord_vp_count;
         dst->graphics.fs_blend_consts_start = src->graphics.fs_blend_consts_start;
         dst->graphics.fs_blend_consts_count = src->graphics.fs_blend_consts_count;
         dst->graphics.fs_blend_consts_needed = src->graphics.fs_blend_consts_needed;
         dst->graphics.fs_point_sampler = src->graphics.fs_point_sampler;
         dst->graphics.fs_ia_sampler = src->graphics.fs_ia_sampler;
         dst->graphics.fs_usc_temps = src->graphics.fs_usc_temps;
         dst->graphics.fs_usc_coeffs = src->graphics.fs_usc_coeffs;
         dst->graphics.fs_usc_shareds = src->graphics.fs_usc_shareds;
         dst->graphics.fs_ubo_sh = src->graphics.fs_ubo_sh;
         pvr_volcanic_copy_const_pool(dst->graphics.fs_const_pool,
                                      &dst->graphics.fs_const_pool_count,
                                      &dst->graphics.fs_const_pool_sh_start,
                                      src->graphics.fs_const_pool,
                                      src->graphics.fs_const_pool_count,
                                      src->graphics.fs_const_pool_sh_start);
         dst->graphics.fs_view_index = src->graphics.fs_view_index;
         dst->graphics.fs_entry_offset = src->graphics.fs_entry_offset;
         dst->graphics.fs_has_preamble = src->graphics.fs_has_preamble;
         dst->graphics.fs_preamble_offset = src->graphics.fs_preamble_offset;
         dst->graphics.fs_preamble_temps = src->graphics.fs_preamble_temps;
         dst->graphics.fs_uses_w = src->graphics.fs_uses_w;
         dst->graphics.fs_uses_z = src->graphics.fs_uses_z;
         dst->graphics.generate_prim_id = src->graphics.generate_prim_id;
         dst->graphics.fs_uses_depth_feedback = src->graphics.fs_uses_depth_feedback;
         dst->graphics.fs_uses_discard = src->graphics.fs_uses_discard;
         dst->graphics.fs_has_discard_or_mask = src->graphics.fs_has_discard_or_mask;
         memcpy(dst->graphics.fs_uncond_comp_masks,
                src->graphics.fs_uncond_comp_masks,
                sizeof(dst->graphics.fs_uncond_comp_masks));
         dst->graphics.fs_writes_memory = src->graphics.fs_writes_memory;
         dst->graphics.fs_sample_rate = src->graphics.fs_sample_rate;
         memcpy(dst->graphics.fs_desc_set_used, src->graphics.fs_desc_set_used,
                sizeof(dst->graphics.fs_desc_set_used));
         memcpy(dst->graphics.fs_desc_set_in_memory,
                src->graphics.fs_desc_set_in_memory,
                sizeof(dst->graphics.fs_desc_set_in_memory));
         memcpy(dst->graphics.fs_non_ubo_bindings,
                src->graphics.fs_non_ubo_bindings,
                sizeof(dst->graphics.fs_non_ubo_bindings));
         pvr_volcanic_refresh_gfx_non_ubo_set_mask(dst);
         memcpy(dst->graphics.fs_desc_set_sh_start, src->graphics.fs_desc_set_sh_start,
                sizeof(dst->graphics.fs_desc_set_sh_start));
         memcpy(dst->graphics.fs_desc_set_sh_count, src->graphics.fs_desc_set_sh_count,
                sizeof(dst->graphics.fs_desc_set_sh_count));
         memcpy(dst->graphics.fs_desc_set_dyn_sh_start,
                src->graphics.fs_desc_set_dyn_sh_start,
                sizeof(dst->graphics.fs_desc_set_dyn_sh_start));
         memcpy(dst->graphics.fs_desc_set_dyn_sh_count,
                src->graphics.fs_desc_set_dyn_sh_count,
                sizeof(dst->graphics.fs_desc_set_dyn_sh_count));
         dst->graphics.fs_push_const_start = src->graphics.fs_push_const_start;
         dst->graphics.fs_push_const_count = src->graphics.fs_push_const_count;
         dst->graphics.fs_meta_start = src->graphics.fs_meta_start;
         dst->graphics.fs_meta_count = src->graphics.fs_meta_count;
         dst->graphics.fs_tile_buffers_start = src->graphics.fs_tile_buffers_start;
         dst->graphics.fs_tile_buffers_count = src->graphics.fs_tile_buffers_count;
         dst->graphics.fs_front_face_op_start = src->graphics.fs_front_face_op_start;
         dst->graphics.fs_front_face_op_count = src->graphics.fs_front_face_op_count;
         dst->graphics.fs_scratch_size = src->graphics.fs_scratch_size;
         dst->graphics.fs_scratch_start = src->graphics.fs_scratch_start;
         dst->graphics.fs_scratch_count = src->graphics.fs_scratch_count;
         dst->graphics.fs_spill_size = src->graphics.fs_spill_size;
         dst->graphics.fs_spill_start = src->graphics.fs_spill_start;
         dst->graphics.fs_spill_count = src->graphics.fs_spill_count;
         dst->graphics.fs_subgroup_size = src->graphics.fs_subgroup_size;
         dst->graphics.fs_sg_shmem_size = src->graphics.fs_sg_shmem_size;
         dst->graphics.fs_sg_shmem_start = src->graphics.fs_sg_shmem_start;
         dst->graphics.fs_sg_shmem_count = src->graphics.fs_sg_shmem_count;
         dst->graphics.fs_gpl_decoupled = src->graphics.fs_gpl_decoupled;
         dst->graphics.fs_gpl_has_outputs = src->graphics.fs_gpl_has_outputs;
         dst->graphics.fs_gpl_olchk_emitted = src->graphics.fs_gpl_olchk_emitted;
         dst->graphics.fs_gpl_uses_clip_xy = src->graphics.fs_gpl_uses_clip_xy;
         dst->graphics.fs_gpl_clip_xy_cf = src->graphics.fs_gpl_clip_xy_cf;
         dst->graphics.fs_gpl_abi_temps = src->graphics.fs_gpl_abi_temps;
         dst->graphics.fs_gpl_output_mask = src->graphics.fs_gpl_output_mask;
         dst->graphics.fs_gpl_dual_src = src->graphics.fs_gpl_dual_src;
         memcpy(dst->graphics.fs_gpl_output_comps, src->graphics.fs_gpl_output_comps,
                sizeof(dst->graphics.fs_gpl_output_comps));
         memcpy(dst->graphics.fs_gpl_output_types, src->graphics.fs_gpl_output_types,
                sizeof(dst->graphics.fs_gpl_output_types));
         dst->graphics.fs_gpl_dual_src_comps = src->graphics.fs_gpl_dual_src_comps;
         dst->graphics.fs_gpl_dual_src_type = src->graphics.fs_gpl_dual_src_type;
         dst->graphics.fs_gpl_input_count = src->graphics.fs_gpl_input_count;
         memcpy(dst->graphics.fs_gpl_inputs, src->graphics.fs_gpl_inputs,
                sizeof(dst->graphics.fs_gpl_inputs));
         size_t fs_sz = 0U;
         res = pvr_volcanic_gpl_copy_blob(device, allocator,
                                          src->graphics.fs_binary_copy,
                                          src->graphics.fs_binary_size,
                                          &dst->graphics.fs_binary_copy, &fs_sz);
         if (res != VK_SUCCESS)
            return res;
         dst->graphics.fs_binary_size = (uint32_t)fs_sz;
         dst->graphics.lto_fs_robust = src->graphics.lto_fs_robust;
         res = pvr_volcanic_gpl_copy_blob(device, allocator,
                                          src->graphics.lto_fs_nir_blob,
                                          src->graphics.lto_fs_nir_size,
                                          &dst->graphics.lto_fs_nir_blob,
                                          &dst->graphics.lto_fs_nir_size);
         if (res != VK_SUCCESS)
            return res;
      }
   }

   if (lf & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) {
      dst->graphics.color_attachment_count = src->graphics.color_attachment_count;
      memcpy(dst->graphics.color_formats, src->graphics.color_formats,
             sizeof(dst->graphics.color_formats));
      memcpy(dst->graphics.color_attachment_locations,
             src->graphics.color_attachment_locations,
             sizeof(dst->graphics.color_attachment_locations));
      dst->graphics.has_onchip_ia = src->graphics.has_onchip_ia;
      dst->graphics.union_color_count = src->graphics.union_color_count;
      memcpy(dst->graphics.union_color_formats,
             src->graphics.union_color_formats,
             sizeof(dst->graphics.union_color_formats));
      memcpy(dst->graphics.color_to_union_slot,
             src->graphics.color_to_union_slot,
             sizeof(dst->graphics.color_to_union_slot));
      memcpy(dst->graphics.ia_formats,
             src->graphics.ia_formats,
             sizeof(dst->graphics.ia_formats));
      memcpy(dst->graphics.input_to_union_slot,
             src->graphics.input_to_union_slot,
             sizeof(dst->graphics.input_to_union_slot));
      dst->graphics.sample_mask = src->graphics.sample_mask;
      dst->graphics.alpha_to_coverage = src->graphics.alpha_to_coverage;
      dst->graphics.alpha_to_one = src->graphics.alpha_to_one;
      dst->graphics.sample_shading_enable = src->graphics.sample_shading_enable;
      dst->graphics.is_translucent |= src->graphics.is_translucent;
      memcpy(dst->graphics.blend_constants, src->graphics.blend_constants,
             sizeof(dst->graphics.blend_constants));
      dst->graphics.dynamic_blend_constants = src->graphics.dynamic_blend_constants;
      dst->graphics.dynamic_color_write_enable = src->graphics.dynamic_color_write_enable;
      dst->graphics.color_write_enables = src->graphics.color_write_enables;
      dst->graphics.fs_cb_dyn_unsafe = src->graphics.fs_cb_dyn_unsafe;
      dst->graphics.fs_cb_opaque_full_mask = src->graphics.fs_cb_opaque_full_mask;
      dst->graphics.fout_rasterization_samples = src->graphics.fout_rasterization_samples;
      dst->graphics.fout_has_depth_stencil = src->graphics.fout_has_depth_stencil;
      dst->graphics.fout_single_sampled_pass = src->graphics.fout_single_sampled_pass;
      dst->graphics.fout_blend_opts = src->graphics.fout_blend_opts;
      BITSET_OR(dst->graphics.fout_dynamic_states, dst->graphics.fout_dynamic_states,
                src->graphics.fout_dynamic_states);
   }

   dst->graphics.lib_flags |= lf;
   return VK_SUCCESS;
}

struct pvr_volcanic_gpl_vs_cache_hdr {
   uint32_t magic;
   uint32_t version;
   uint32_t binary_size;
   uint32_t vs_nir_instr_count;
   pco_gfx_ubo_sh vs_ubo_sh;
   uint32_t vs_const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
   uint32_t vs_const_pool_count;
   uint32_t vs_const_pool_sh_start;
   pco_range vs_view_index;
   bool has_xfb;
   uint8_t xfb_buffers_written;
   uint32_t xfb_strides[PVR_XFB_MAX_BUFFERS];
   pco_range vs_xfb_range;
   bool vs_has_psiz;
   bool vs_has_viewport;
   bool vs_has_layer;
   bool vs_writes_memory;
   bool pre_raster_writes_memory;
   bool vs_reads_global_mem;
   bool vs_uses_non_ubo_desc;
   uint64_t vs_non_ubo_bindings[PVR_MAX_DESCRIPTOR_SETS];
   uint16_t vs_clip_cull_planes;
   uint32_t vs_output_clip_planes;
   uint8_t vs_fullscreen_cover;
   pco_range vs_point_sampler;
   uint32_t vs_usc_temps;
   uint32_t vs_usc_vtxins;
   uint32_t vs_usc_vtxouts;
   uint32_t vs_usc_shareds;
   uint32_t vs_entry_offset;
   uint32_t vs_preamble_offset;
   uint32_t vs_preamble_temps;
   bool vs_has_preamble;
   struct pvr_volcanic_vertex_pds_info vertex_pds_info;
   bool vs_desc_set_used[PVR_MAX_DESCRIPTOR_SETS];
   bool vs_desc_set_in_memory[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_dyn_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_dyn_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t storage_image_used[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t storage_image_writable[PVR_MAX_DESCRIPTOR_SETS];
   bool storage_image_unknown;
   uint32_t vs_push_const_start;
   uint32_t vs_push_const_count;
   uint32_t vs_scratch_size;
   uint32_t vs_scratch_start;
   uint32_t vs_scratch_count;
   uint32_t vs_spill_size;
   uint32_t vs_spill_start;
   uint32_t vs_spill_count;
   uint32_t vs_f32_linear;
   uint32_t vs_f32_npc;
   uint32_t vs_f32_flat;
   bool vs_gpl_decoupled;
   bool vs_gpl_has_clip_xy;
   uint8_t vs_gpl_clip_xy_off;
   struct pvr_volcanic_gpl_vs_input vs_gpl_inputs[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
   uint8_t vs_gpl_output_count;
   struct pvr_volcanic_gpl_vs_output vs_gpl_outputs[PVR_VOLCANIC_MAX_GPL_VARYINGS];
};

struct pvr_volcanic_gpl_fs_cache_hdr {
   uint32_t magic;
   uint32_t version;
   uint32_t binary_size;
   uint32_t fs_nir_instr_count;
   pco_gfx_ubo_sh fs_ubo_sh;
   uint32_t fs_const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
   uint32_t fs_const_pool_count;
   uint32_t fs_const_pool_sh_start;
   pco_range fs_view_index;
   uint32_t fs_fragcoord_vp_start;
   uint32_t fs_fragcoord_vp_count;
   uint32_t fs_blend_consts_start;
   uint32_t fs_blend_consts_count;
   uint8_t fs_blend_consts_needed;
   pco_range fs_point_sampler;
   pco_range fs_ia_sampler;
   uint32_t fs_usc_temps;
   uint32_t fs_usc_coeffs;
   uint32_t fs_usc_shareds;
   uint32_t fs_entry_offset;
   uint32_t fs_preamble_offset;
   uint32_t fs_preamble_temps;
   bool fs_has_preamble;
   bool fs_uses_w;
   bool fs_uses_z;
   bool fs_uses_depth_feedback;
   bool fs_uses_discard;
   bool fs_has_discard_or_mask;
   uint8_t fs_uncond_comp_masks[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   bool fs_writes_memory;
   bool fs_sample_rate;
   bool fs_desc_set_used[PVR_MAX_DESCRIPTOR_SETS];
   bool fs_desc_set_in_memory[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t fs_non_ubo_bindings[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_dyn_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_dyn_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t storage_image_used[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t storage_image_writable[PVR_MAX_DESCRIPTOR_SETS];
   bool storage_image_unknown;
   uint32_t fs_push_const_start;
   uint32_t fs_push_const_count;
   uint32_t fs_meta_start;
   uint32_t fs_meta_count;
   uint32_t fs_tile_buffers_start;
   uint32_t fs_tile_buffers_count;
   uint32_t fs_front_face_op_start;
   uint32_t fs_front_face_op_count;
   uint32_t fs_scratch_size;
   uint32_t fs_scratch_start;
   uint32_t fs_scratch_count;
   uint32_t fs_spill_size;
   uint32_t fs_spill_start;
   uint32_t fs_spill_count;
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
};

struct pvr_volcanic_gpl_prolog_cache_hdr {
   uint32_t magic;
   uint32_t version;
   uint32_t binary_size;
   uint32_t usc_temps;
   uint8_t packed_dwords[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
};

struct pvr_volcanic_gpl_epilog_cache_hdr {
   uint32_t magic;
   uint32_t version;
   uint32_t binary_size;
   uint32_t usc_temps;
   uint32_t usc_shareds;
   uint32_t blend_consts_start;
   uint32_t blend_consts_count;
   uint32_t tile_buffers_start;
   uint32_t tile_buffers_count;
   uint8_t blend_consts_needed;
   bool uses_fbfetch;
   uint8_t fs_color_write_mask;
};

struct pvr_volcanic_gpl_depth_lto_cache_hdr {
   struct pvr_volcanic_gpl_vs_cache_hdr base;
   uint32_t vs_subgroup_size;
   uint32_t vs_attrib_vi_start[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
   uint32_t vs_attrib_vi_dwords[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
};

static void
pvr_volcanic_gpl_fill_vs_cache_hdr(
   uint32_t magic,
   const struct pvr_volcanic_pipeline *pipeline,
   uint32_t bin_size,
   const uint64_t *storage_used,
   const uint64_t *storage_writable,
   bool storage_unknown,
   struct pvr_volcanic_gpl_vs_cache_hdr *hdr)
{
   memset(hdr, 0, sizeof(*hdr));
   hdr->magic = magic;
   hdr->version = PVR_VOLCANIC_CACHE_VERSION;
   hdr->binary_size = bin_size;
   hdr->vs_nir_instr_count = pipeline->graphics.vs_nir_instr_count;
   hdr->has_xfb = pipeline->graphics.has_xfb;
   hdr->xfb_buffers_written = pipeline->graphics.xfb_buffers_written;
   memcpy(hdr->xfb_strides, pipeline->graphics.xfb_strides, sizeof(hdr->xfb_strides));
   hdr->vs_xfb_range = pipeline->graphics.vs_xfb_range;
   hdr->vs_has_psiz = pipeline->graphics.vs_has_psiz;
   hdr->vs_has_viewport = pipeline->graphics.vs_has_viewport;
   hdr->vs_has_layer = pipeline->graphics.vs_has_layer;
   hdr->vs_writes_memory = pipeline->graphics.vs_writes_memory;
   hdr->pre_raster_writes_memory = pipeline->graphics.pre_raster_writes_memory;
   hdr->vs_reads_global_mem = pipeline->graphics.vs_reads_global_mem;
   hdr->vs_uses_non_ubo_desc = pipeline->graphics.vs_uses_non_ubo_desc;
   memcpy(hdr->vs_non_ubo_bindings, pipeline->graphics.vs_non_ubo_bindings,
          sizeof(hdr->vs_non_ubo_bindings));
   hdr->vs_clip_cull_planes = pipeline->graphics.vs_clip_cull_planes;
   hdr->vs_output_clip_planes = pipeline->graphics.vs_output_clip_planes;
   hdr->vs_fullscreen_cover = pipeline->graphics.vs_fullscreen_cover;
   hdr->vs_point_sampler = pipeline->graphics.vs_point_sampler;
   hdr->vs_usc_temps = pipeline->graphics.vs_usc_temps;
   hdr->vs_usc_vtxins = pipeline->graphics.vs_usc_vtxins;
   hdr->vs_usc_vtxouts = pipeline->graphics.vs_usc_vtxouts;
   hdr->vs_usc_shareds = pipeline->graphics.vs_usc_shareds;
   hdr->vs_ubo_sh = pipeline->graphics.vs_ubo_sh;
   pvr_volcanic_copy_const_pool(hdr->vs_const_pool,
                                &hdr->vs_const_pool_count,
                                &hdr->vs_const_pool_sh_start,
                                pipeline->graphics.vs_const_pool,
                                pipeline->graphics.vs_const_pool_count,
                                pipeline->graphics.vs_const_pool_sh_start);
   hdr->vs_view_index = pipeline->graphics.vs_view_index;
   hdr->vs_entry_offset = pipeline->graphics.vs_entry_offset;
   hdr->vs_has_preamble = pipeline->graphics.vs_has_preamble;
   hdr->vs_preamble_offset = pipeline->graphics.vs_preamble_offset;
   hdr->vs_preamble_temps = pipeline->graphics.vs_preamble_temps;
   hdr->vertex_pds_info = pipeline->graphics.vertex_pds_info;
   memcpy(hdr->vs_desc_set_used, pipeline->graphics.vs_desc_set_used,
          sizeof(hdr->vs_desc_set_used));
   memcpy(hdr->vs_desc_set_in_memory, pipeline->graphics.vs_desc_set_in_memory,
          sizeof(hdr->vs_desc_set_in_memory));
   memcpy(hdr->vs_desc_set_sh_start, pipeline->graphics.vs_desc_set_sh_start,
          sizeof(hdr->vs_desc_set_sh_start));
   memcpy(hdr->vs_desc_set_sh_count, pipeline->graphics.vs_desc_set_sh_count,
          sizeof(hdr->vs_desc_set_sh_count));
   memcpy(hdr->vs_desc_set_dyn_sh_start, pipeline->graphics.vs_desc_set_dyn_sh_start,
          sizeof(hdr->vs_desc_set_dyn_sh_start));
   memcpy(hdr->vs_desc_set_dyn_sh_count, pipeline->graphics.vs_desc_set_dyn_sh_count,
          sizeof(hdr->vs_desc_set_dyn_sh_count));
   memcpy(hdr->storage_image_used, storage_used, sizeof(hdr->storage_image_used));
   memcpy(hdr->storage_image_writable, storage_writable,
          sizeof(hdr->storage_image_writable));
   hdr->storage_image_unknown = storage_unknown;
   hdr->vs_push_const_start = pipeline->graphics.vs_push_const_start;
   hdr->vs_push_const_count = pipeline->graphics.vs_push_const_count;
   hdr->vs_scratch_size = pipeline->graphics.vs_scratch_size;
   hdr->vs_scratch_start = pipeline->graphics.vs_scratch_start;
   hdr->vs_scratch_count = pipeline->graphics.vs_scratch_count;
   hdr->vs_spill_size = pipeline->graphics.vs_spill_size;
   hdr->vs_spill_start = pipeline->graphics.vs_spill_start;
   hdr->vs_spill_count = pipeline->graphics.vs_spill_count;
   hdr->vs_f32_linear = pipeline->graphics.vs_f32_linear;
   hdr->vs_f32_npc = pipeline->graphics.vs_f32_npc;
   hdr->vs_f32_flat = pipeline->graphics.vs_f32_flat;
   hdr->vs_gpl_decoupled = pipeline->graphics.vs_gpl_decoupled;
   hdr->vs_gpl_has_clip_xy = pipeline->graphics.vs_gpl_has_clip_xy;
   hdr->vs_gpl_clip_xy_off = pipeline->graphics.vs_gpl_clip_xy_off;
   memcpy(hdr->vs_gpl_inputs, pipeline->graphics.vs_gpl_inputs,
          sizeof(hdr->vs_gpl_inputs));
   hdr->vs_gpl_output_count = pipeline->graphics.vs_gpl_output_count;
   memcpy(hdr->vs_gpl_outputs, pipeline->graphics.vs_gpl_outputs,
          sizeof(hdr->vs_gpl_outputs));
}

static void
pvr_volcanic_gpl_apply_vs_cache_hdr(
   struct pvr_volcanic_pipeline *pipeline,
   const struct pvr_volcanic_gpl_vs_cache_hdr *hdr)
{
   pipeline->graphics.vs_nir_instr_count = hdr->vs_nir_instr_count;
   pipeline->graphics.has_xfb = hdr->has_xfb;
   pipeline->graphics.xfb_buffers_written = hdr->xfb_buffers_written;
   memcpy(pipeline->graphics.xfb_strides, hdr->xfb_strides,
          sizeof(hdr->xfb_strides));
   pipeline->graphics.vs_xfb_range = hdr->vs_xfb_range;
   pipeline->graphics.vs_has_psiz = hdr->vs_has_psiz;
   pipeline->graphics.vs_has_viewport = hdr->vs_has_viewport;
   pipeline->graphics.vs_has_layer = hdr->vs_has_layer;
   pipeline->graphics.vs_writes_memory = hdr->vs_writes_memory;
   pipeline->graphics.pre_raster_writes_memory = hdr->pre_raster_writes_memory;
   pipeline->graphics.vs_reads_global_mem = hdr->vs_reads_global_mem;
   pipeline->graphics.vs_uses_non_ubo_desc = hdr->vs_uses_non_ubo_desc;
   memcpy(pipeline->graphics.vs_non_ubo_bindings, hdr->vs_non_ubo_bindings,
          sizeof(hdr->vs_non_ubo_bindings));
   pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);
   pipeline->graphics.vs_clip_cull_planes = hdr->vs_clip_cull_planes;
   pipeline->graphics.vs_output_clip_planes = hdr->vs_output_clip_planes;
   pipeline->graphics.vs_fullscreen_cover = hdr->vs_fullscreen_cover;
   pipeline->graphics.vs_point_sampler = hdr->vs_point_sampler;
   pipeline->graphics.vs_usc_temps = hdr->vs_usc_temps;
   pipeline->graphics.vs_usc_vtxins = hdr->vs_usc_vtxins;
   pipeline->graphics.vs_usc_vtxouts = hdr->vs_usc_vtxouts;
   pipeline->graphics.vs_usc_shareds = hdr->vs_usc_shareds;
   pipeline->graphics.vs_ubo_sh = hdr->vs_ubo_sh;
   pvr_volcanic_copy_const_pool(pipeline->graphics.vs_const_pool,
                                &pipeline->graphics.vs_const_pool_count,
                                &pipeline->graphics.vs_const_pool_sh_start,
                                hdr->vs_const_pool,
                                hdr->vs_const_pool_count,
                                hdr->vs_const_pool_sh_start);
   pipeline->graphics.vs_view_index = hdr->vs_view_index;
   pipeline->graphics.vs_entry_offset = hdr->vs_entry_offset;
   pipeline->graphics.vs_has_preamble = hdr->vs_has_preamble;
   pipeline->graphics.vs_preamble_offset = hdr->vs_preamble_offset;
   pipeline->graphics.vs_preamble_temps = hdr->vs_preamble_temps;
   pipeline->graphics.vertex_pds_info = hdr->vertex_pds_info;
   memcpy(pipeline->graphics.vs_desc_set_used, hdr->vs_desc_set_used,
          sizeof(hdr->vs_desc_set_used));
   memcpy(pipeline->graphics.vs_desc_set_in_memory, hdr->vs_desc_set_in_memory,
          sizeof(hdr->vs_desc_set_in_memory));
   memcpy(pipeline->graphics.vs_desc_set_sh_start, hdr->vs_desc_set_sh_start,
          sizeof(hdr->vs_desc_set_sh_start));
   memcpy(pipeline->graphics.vs_desc_set_sh_count, hdr->vs_desc_set_sh_count,
          sizeof(hdr->vs_desc_set_sh_count));
   memcpy(pipeline->graphics.vs_desc_set_dyn_sh_start,
          hdr->vs_desc_set_dyn_sh_start,
          sizeof(hdr->vs_desc_set_dyn_sh_start));
   memcpy(pipeline->graphics.vs_desc_set_dyn_sh_count,
          hdr->vs_desc_set_dyn_sh_count,
          sizeof(hdr->vs_desc_set_dyn_sh_count));
   pipeline->graphics.vs_push_const_start = hdr->vs_push_const_start;
   pipeline->graphics.vs_push_const_count = hdr->vs_push_const_count;
   pipeline->graphics.vs_scratch_size = hdr->vs_scratch_size;
   pipeline->graphics.vs_scratch_start = hdr->vs_scratch_start;
   pipeline->graphics.vs_scratch_count = hdr->vs_scratch_count;
   pipeline->graphics.vs_spill_size = hdr->vs_spill_size;
   pipeline->graphics.vs_spill_start = hdr->vs_spill_start;
   pipeline->graphics.vs_spill_count = hdr->vs_spill_count;
   pipeline->graphics.vs_subgroup_size = pipeline->target_info.subgroup_size;
   pipeline->graphics.vs_f32_linear = hdr->vs_f32_linear;
   pipeline->graphics.vs_f32_npc = hdr->vs_f32_npc;
   pipeline->graphics.vs_f32_flat = hdr->vs_f32_flat;
   pipeline->graphics.vs_gpl_decoupled = hdr->vs_gpl_decoupled;
   pipeline->graphics.vs_gpl_has_clip_xy = hdr->vs_gpl_has_clip_xy;
   pipeline->graphics.vs_gpl_clip_xy_off = hdr->vs_gpl_clip_xy_off;
   memcpy(pipeline->graphics.vs_gpl_inputs, hdr->vs_gpl_inputs,
          sizeof(hdr->vs_gpl_inputs));
   pipeline->graphics.vs_gpl_output_count = hdr->vs_gpl_output_count;
   memcpy(pipeline->graphics.vs_gpl_outputs, hdr->vs_gpl_outputs,
          sizeof(hdr->vs_gpl_outputs));
   pvr_volcanic_apply_storage_usage(pipeline,
                                    hdr->storage_image_used,
                                    hdr->storage_image_writable,
                                    hdr->storage_image_unknown);
}

/* nir_unlower_io_to_vars loses VS interpolation qualifiers. Without a
 * linked FS to restore them, the TA clipper interpolates flat exports
 * before DOUTI can select the provoking vertex. GPL requires matching
 * decorations when independent interpolation is not supported.
 */
static void pvr_volcanic_gpl_lower_vs(pco_ctx *ctx, nir_shader *vs, pco_data *data)
{
   uint32_t flat_outputs = 0;
   nir_foreach_shader_out_variable (var, vs) {
      if (var->data.interpolation == INTERP_MODE_FLAT)
         flat_outputs |= generic_varying_slots(var);
   }

   pco_lower_nir(ctx, vs, data);

   nir_foreach_shader_out_variable (var, vs) {
      if (flat_outputs & generic_varying_slots(var))
         var->data.interpolation = INTERP_MODE_FLAT;
   }
}

static VkResult pvr_volcanic_gpl_compile_vs_lib(
   struct pvr_device *device,
   struct vk_pipeline_cache *cache,
   bool has_app_cache,
   struct pvr_volcanic_pipeline *pipeline,
   const VkGraphicsPipelineCreateInfo *info,
   const VkPipelineShaderStageCreateInfo *vs_stage,
   struct vk_pipeline_layout *stage_layout,
   bool retain_lto,
   bool capture_ir,
   const VkAllocationCallbacks *allocator,
   void *mem_ctx,
   bool *hit_app_cache_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const bool stage_robust =
      pvr_volcanic_pipeline_robust_buffer_access(device, info->pNext, vs_stage->pNext);

   blake3_hash cache_key;
   const bool can_cache =
      cache != NULL && !retain_lto && !capture_ir &&
      !pvr_volcanic_stage_has_custom_sg(vs_stage) &&
      pvr_volcanic_stage_can_hash(vs_stage);
   if (can_cache) {
      struct mesa_blake3 bctx;
      _mesa_blake3_init(&bctx);
      uint32_t magic = PVR_VOLCANIC_GPL_VS_CACHE_MAGIC;
      uint32_t version = PVR_VOLCANIC_CACHE_VERSION;
      uint64_t bvnc = pvr_get_packed_bvnc(&device->pdevice->dev_info);
      uint8_t robust_u8 = stage_robust ? 1U : 0U;
      uint8_t elide_tao = pco_volcanic_elide_array_tao() ? 1U : 0U;
      blake3_hash sh;
      vk_pipeline_hash_shader_stage(pipeline->pipeline_flags, vs_stage, NULL, sh);
      _mesa_blake3_update(&bctx, &magic, sizeof(magic));
      _mesa_blake3_update(&bctx, &version, sizeof(version));
      _mesa_blake3_update(&bctx, &bvnc, sizeof(bvnc));
      _mesa_blake3_update(&bctx, &robust_u8, sizeof(robust_u8));
      _mesa_blake3_update(&bctx, &elide_tao, sizeof(elide_tao));
      _mesa_blake3_update(&bctx, sh, sizeof(sh));
      pvr_volcanic_hash_pipeline_layout(&bctx, stage_layout);
      _mesa_blake3_final(&bctx, cache_key);

      bool cache_hit = false;
      struct vk_pipeline_cache_object *obj =
         pvr_volcanic_lookup_binary(device, cache, cache_key, &cache_hit);
      if (obj) {
         struct vk_raw_data_cache_object *raw =
            container_of(obj, struct vk_raw_data_cache_object, base);
         if (raw->data_size >= sizeof(struct pvr_volcanic_gpl_vs_cache_hdr)) {
            const struct pvr_volcanic_gpl_vs_cache_hdr *hdr = raw->data;
            if (hdr->magic == PVR_VOLCANIC_GPL_VS_CACHE_MAGIC &&
                hdr->version == PVR_VOLCANIC_CACHE_VERSION &&
                hdr->binary_size > 0U &&
                pvr_volcanic_valid_const_pool(hdr->vs_const_pool_sh_start,
                                              hdr->vs_const_pool_count,
                                              hdr->vs_usc_shareds) &&
                sizeof(*hdr) + hdr->binary_size == raw->data_size) {
               const uint8_t *bin = (const uint8_t *)(hdr + 1);
               size_t out_sz = 0U;
               VkResult res = pvr_volcanic_gpl_copy_blob(
                  device, allocator, bin, hdr->binary_size,
                  &pipeline->graphics.vs_binary_copy, &out_sz);
               if (res == VK_SUCCESS) {
                  pipeline->graphics.vs_binary_size = (uint32_t)out_sz;
                  pipeline->graphics.stage_mask |= VK_SHADER_STAGE_VERTEX_BIT;
                  pvr_volcanic_gpl_apply_vs_cache_hdr(pipeline, hdr);
                  if (hit_app_cache_out)
                     *hit_app_cache_out = has_app_cache && cache_hit;
               }
               vk_pipeline_cache_object_unref(&device->vk, obj);
               return res;
            }
         }
         vk_pipeline_cache_evict_object(cache, obj);
         vk_pipeline_cache_object_unref(&device->vk, obj);
      }
   }

   if (pipeline->pipeline_flags &
       VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)
      return VK_PIPELINE_COMPILE_REQUIRED;

   struct pvr_diag_op_token diag_vs_tok =
      PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_COMPILE);
   pvr_volcanic_diag_compile_begin_stage(vs_stage);
   nir_shader *vs_nir = NULL;
   VkResult res = vk_pipeline_shader_stage_to_nir(&device->vk,
                                                  pipeline->pipeline_flags,
                                                  vs_stage,
                                                  pco_ctx_spirv_options(ctx),
                                                  pco_ctx_nir_options(ctx),
                                                  mem_ctx,
                                                  &vs_nir);
   if (res != VK_SUCCESS || !vs_nir) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_vs_tok);
      return res != VK_SUCCESS ? res : vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   if (retain_lto) {
      struct blob b;
      blob_init(&b);
      nir_serialize(&b, vs_nir, false);
      if (b.out_of_memory) {
         blob_finish(&b);
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_vs_tok);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      res = pvr_volcanic_gpl_copy_blob(device, allocator, b.data, b.size,
                                       &pipeline->graphics.lto_vs_nir_blob,
                                       &pipeline->graphics.lto_vs_nir_size);
      blob_finish(&b);
      if (res != VK_SUCCESS) {
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_vs_tok);
         return res;
      }
      pipeline->graphics.lto_vs_robust = stage_robust;
   }

   pco_data vs_data = {
      .common = {
         .robust_buffer_access = stage_robust,
      },
   };
   pco_preprocess_nir(ctx, vs_nir, &vs_data);
   struct pvr_volcanic_storage_image_usage vs_storage_usage;
   pvr_volcanic_scan_storage_images(vs_nir, stage_layout, &vs_storage_usage);
   pvr_volcanic_apply_storage_usage(pipeline,
                                    vs_storage_usage.used,
                                    vs_storage_usage.writable,
                                    vs_storage_usage.unknown);
   res = pvr_volcanic_lower_xfb(vs_nir, &vs_data, pipeline);
   if (res != VK_SUCCESS) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_vs_tok);
      return res;
   }
   res = pvr_volcanic_init_descriptors(device, &vs_data, vs_nir, stage_layout, mem_ctx);
   if (res != VK_SUCCESS) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_vs_tok);
      return res;
   }

   /* Decoupled GPL VS uses canonical 32-bit unpacked vi[] inputs so any
    * VERTEX_INPUT_INTERFACE can fast-link via a tiny Vertex Input Prolog.
    */
   uint8_t in_comps[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS] = { 0 };
   uint8_t in_types[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS] = { 0 };
   bool in_used[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS] = { false };
   nir_foreach_shader_in_variable (var, vs_nir) {
      if (var->data.location < VERT_ATTRIB_GENERIC0 ||
          var->data.location >= VERT_ATTRIB_GENERIC0 + PVR_VOLCANIC_MAX_VERTEX_ATTRIBS)
         continue;
      const unsigned vk_loc = var->data.location - VERT_ATTRIB_GENERIC0;
      const unsigned end_comp =
         MIN2(var->data.location_frac + glsl_get_components(var->type), 4U);
      in_used[vk_loc] = true;
      in_comps[vk_loc] = MAX2(in_comps[vk_loc], (uint8_t)end_comp);
      in_types[vk_loc] = pvr_volcanic_gpl_nir_base_type(
         nir_get_nir_type_for_glsl_type(var->type));
   }
   pvr_volcanic_apply_gpl_vs_attrib_formats(&vs_data, in_types, in_comps, in_used);

   pipeline->graphics.vs_nir_instr_count = pvr_volcanic_count_nir_instrs(vs_nir);
   pipeline->graphics.vs_fullscreen_cover =
      pvr_volcanic_vs_analyze_fullscreen_cover(vs_nir);

   bool vs_has_pre_lower = false;
   pco_data vs_pre_data = { 0 };
   const pco_range vs_view_index_saved = pipeline->graphics.vs_view_index;
   if (pvr_volcanic_draw_desc_promoted(&vs_data)) {
      vs_has_pre_lower = true;
      pvr_volcanic_save_draw_desc_data(&vs_pre_data, &vs_data, mem_ctx);
   }

   pvr_volcanic_gpl_lower_vs(ctx, vs_nir, &vs_data);

   /* Export clip_xy unconditionally in standalone GPL VS so any linked FS that
    * reads gl_FragCoord.xy works with zero recompilation via PDS DOUTI.
    */
   unsigned clip_xy_loc = ~0U;
   uint32_t free_slots = ~generic_varying_mask(vs_nir, nir_var_shader_out);
   if (free_slots != 0U) {
      clip_xy_loc = VARYING_SLOT_VAR0 + u_bit_scan(&free_slots);
      nir_variable *out_clip =
         nir_variable_create(vs_nir, nir_var_shader_out, glsl_vec2_type(), "gpl_clip_xy");
      out_clip->data.location = clip_xy_loc;
      out_clip->data.interpolation = INTERP_MODE_SMOOTH;
      struct fragcoord_state fc_state = { .location = clip_xy_loc };
      nir_shader_intrinsics_pass(vs_nir, export_clip_xy, nir_metadata_control_flow, &fc_state);
   }

   pco_data vs_pre_pp_data = { 0 };
   pvr_volcanic_save_draw_pre_pp_data(vs_nir, &vs_data, &vs_pre_pp_data, mem_ctx);
   struct pvr_volcanic_pre_pp_src vs_pre_pp_src = {
      .rebuild = pvr_volcanic_rebuild_gpl_vs_pre_pp,
      .device = device,
      .ctx = ctx,
      .pipeline = pipeline,
      .pipeline_flags = pipeline->pipeline_flags,
      .vs_stage = vs_stage,
      .vs_layout = stage_layout,
      .in_types = in_types,
      .in_comps = in_comps,
      .in_used = in_used,
      .vs_robust = stage_robust,
      .clip_xy_loc = clip_xy_loc,
   };
   pco_postprocess_nir(ctx, vs_nir, &vs_data);

   const bool allow_psiz =
      (vs_nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_PSIZ)) != 0;
   pvr_volcanic_setup_vertex_data(&vs_data, vs_nir, stage_layout, pipeline, NULL, allow_psiz);
   pvr_volcanic_setup_ubo_sh_spans(&vs_data, vs_nir, stage_layout,
                                   &pipeline->graphics.vs_ubo_sh);
   if (vs_has_pre_lower && pvr_volcanic_draw_shareds_over_budget(&vs_data)) {
      struct pvr_volcanic_pre_pp_src vs_pre_lower_src = vs_pre_pp_src;
      vs_pre_lower_src.stop_before_lower = true;
      vs_nir = pvr_volcanic_resolve_pre_pp_nir(&vs_pre_lower_src, mem_ctx);
      if (!vs_nir) {
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_vs_tok);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      vs_data = vs_pre_data;
      pipeline->graphics.vs_view_index = vs_view_index_saved;
      pvr_volcanic_keep_draw_desc_in_memory(&vs_data);
      vs_pre_pp_src.desc_in_memory = true;
      pvr_volcanic_gpl_lower_vs(ctx, vs_nir, &vs_data);

      clip_xy_loc = ~0U;
      uint32_t retry_free_slots = ~generic_varying_mask(vs_nir, nir_var_shader_out);
      if (retry_free_slots != 0U) {
         clip_xy_loc = VARYING_SLOT_VAR0 + u_bit_scan(&retry_free_slots);
         nir_variable *out_clip =
            nir_variable_create(vs_nir, nir_var_shader_out, glsl_vec2_type(), "gpl_clip_xy");
         out_clip->data.location = clip_xy_loc;
         out_clip->data.interpolation = INTERP_MODE_SMOOTH;
         struct fragcoord_state fc_state = { .location = clip_xy_loc };
         nir_shader_intrinsics_pass(vs_nir, export_clip_xy, nir_metadata_control_flow, &fc_state);
      }

      vs_pre_pp_src.clip_xy_loc = clip_xy_loc;
      pvr_volcanic_save_draw_pre_pp_data(vs_nir, &vs_data, &vs_pre_pp_data, mem_ctx);
      pco_postprocess_nir(ctx, vs_nir, &vs_data);
      const bool retry_allow_psiz =
         (vs_nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_PSIZ)) != 0;
      pvr_volcanic_setup_vertex_data(&vs_data, vs_nir, stage_layout, pipeline, NULL, retry_allow_psiz);
      pvr_volcanic_setup_ubo_sh_spans(&vs_data, vs_nir, stage_layout,
                                      &pipeline->graphics.vs_ubo_sh);
   }

   if (vs_data.common.vtxins > 128U) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_vs_tok);
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "Volcanic GPL VS requires %u input dwords (maximum 128)",
                       vs_data.common.vtxins);
   }

   if (capture_ir) {
      pipeline->graphics.vs_nir_str = nir_shader_as_str(vs_nir, NULL);
      if (!pipeline->graphics.vs_nir_str) {
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_vs_tok);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   nir_shader *vs_nir_before_retry = vs_nir;
   pco_shader *vs_shader = pvr_volcanic_compile_vertex_with_retry(
      ctx, pipeline, NULL, stage_layout, false, false, true,
      &vs_nir, &vs_data, &vs_pre_pp_src, &vs_pre_pp_data, mem_ctx);
   if (!vs_shader) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_vs_tok);
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }
   if (capture_ir && vs_nir != vs_nir_before_retry) {
      ralloc_free(pipeline->graphics.vs_nir_str);
      pipeline->graphics.vs_nir_str = nir_shader_as_str(vs_nir, NULL);
      if (!pipeline->graphics.vs_nir_str) {
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_vs_tok);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
   const uint32_t bin_size = pco_shader_binary_size(vs_shader);
   const void *bin_data = pco_shader_binary_data(vs_shader);
   if (pco_shader_encode_status(vs_shader) != PCO_ENCODE_STATUS_OK ||
       !bin_size || !bin_data) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_vs_tok);
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   size_t out_sz = 0U;
   res = pvr_volcanic_gpl_copy_blob(device, allocator, bin_data, bin_size,
                                    &pipeline->graphics.vs_binary_copy, &out_sz);
   if (res != VK_SUCCESS) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_vs_tok);
      return res;
   }
   pipeline->graphics.vs_binary_size = (uint32_t)out_sz;
   pipeline->graphics.stage_mask |= VK_SHADER_STAGE_VERTEX_BIT;

   const pco_data *sdata = pco_shader_data(vs_shader);
   pipeline->graphics.vs_usc_temps = sdata->common.temps;
   pipeline->graphics.vs_usc_vtxins = sdata->common.vtxins;
   pipeline->graphics.vs_usc_vtxouts = sdata->vs.vtxouts;
   pipeline->graphics.vs_usc_shareds = sdata->common.shareds;
   pvr_volcanic_copy_const_pool(pipeline->graphics.vs_const_pool,
                                &pipeline->graphics.vs_const_pool_count,
                                &pipeline->graphics.vs_const_pool_sh_start,
                                sdata->common.const_pool,
                                sdata->common.const_pool_count,
                                sdata->common.const_pool_sh_start);
   pipeline->graphics.vs_point_sampler = sdata->common.point_sampler;
   pipeline->graphics.vs_entry_offset = sdata->common.entry_offset;
   pipeline->graphics.vs_has_preamble = sdata->common.uses.preamble;
   pipeline->graphics.vs_preamble_offset = sdata->common.preamble_offset;
   pipeline->graphics.vs_preamble_temps = sdata->common.preamble_temps;
   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      pipeline->graphics.vs_desc_set_used[s] = sdata->common.desc_sets[s].used;
      pipeline->graphics.vs_desc_set_in_memory[s] =
         sdata->common.desc_sets[s].in_memory;
      pipeline->graphics.vs_desc_set_sh_start[s] = sdata->common.desc_sets[s].range.start;
      pipeline->graphics.vs_desc_set_sh_count[s] = sdata->common.desc_sets[s].range.count;
      pipeline->graphics.vs_desc_set_dyn_sh_start[s] =
         sdata->common.desc_sets[s].dynamic_range.start;
      pipeline->graphics.vs_desc_set_dyn_sh_count[s] =
         sdata->common.desc_sets[s].dynamic_range.count;
   }
   pipeline->graphics.vs_push_const_start = sdata->common.push_consts.range.start;
   pipeline->graphics.vs_push_const_count = sdata->common.push_consts.range.count;
   pipeline->graphics.vs_scratch_size = sdata->common.scratch;
   pipeline->graphics.vs_scratch_start = sdata->common.scratch_info.start;
   pipeline->graphics.vs_scratch_count = sdata->common.scratch_info.count;
   pipeline->graphics.vs_spill_size = sdata->common.spilled_temps * sizeof(uint32_t);
   pipeline->graphics.vs_spill_start = sdata->common.spill_info.start;
   pipeline->graphics.vs_spill_count = sdata->common.spill_info.count;
   pipeline->graphics.vs_subgroup_size =
      vs_nir->info.api_subgroup_size ? vs_nir->info.api_subgroup_size
                                     : pipeline->target_info.subgroup_size;
   pipeline->graphics.vs_sg_shmem_size = sdata->vs.global_shmem_size;
   pipeline->graphics.vs_sg_shmem_start = sdata->vs.shmem.start;
   pipeline->graphics.vs_sg_shmem_count = sdata->vs.shmem.count;
   pipeline->graphics.vs_f32_linear = sdata->vs.f32_smooth;
   pipeline->graphics.vs_f32_npc = sdata->vs.f32_npc;
   pipeline->graphics.vs_f32_flat = sdata->vs.f32_flat;
   pipeline->graphics.vs_writes_memory = vs_nir->info.writes_memory;
   pipeline->graphics.vs_reads_global_mem =
      pvr_volcanic_nir_uses_global_mem(vs_nir);
   pipeline->graphics.vs_uses_non_ubo_desc =
      pvr_volcanic_uses_non_ubo_descriptors(&sdata->common);
   pvr_volcanic_fill_vs_non_ubo_bindings(pipeline->graphics.vs_non_ubo_bindings,
                                         &sdata->common);
   pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);

   struct pvr_volcanic_vertex_pds_info vpds = { 0 };
   if (sdata->common.sys_vals[SYSTEM_VALUE_VERTEX_ID_ZERO_BASE].count > 0U) {
      vpds.has_vertex_id = true;
      vpds.vertex_id_reg = sdata->common.sys_vals[SYSTEM_VALUE_VERTEX_ID_ZERO_BASE].start;
   } else if (sdata->common.sys_vals[SYSTEM_VALUE_VERTEX_ID].count > 0U) {
      vpds.has_vertex_id = true;
      vpds.vertex_id_reg = sdata->common.sys_vals[SYSTEM_VALUE_VERTEX_ID].start;
   }
   if (sdata->common.sys_vals[SYSTEM_VALUE_INSTANCE_ID].count > 0U) {
      vpds.has_instance_id = true;
      vpds.instance_id_reg = sdata->common.sys_vals[SYSTEM_VALUE_INSTANCE_ID].start;
   }
   vpds.has_base_vertex = sdata->common.sys_vals[SYSTEM_VALUE_BASE_VERTEX].count != 0U;
   vpds.base_vertex_reg = sdata->common.sys_vals[SYSTEM_VALUE_BASE_VERTEX].start;
   vpds.has_base_instance = sdata->common.sys_vals[SYSTEM_VALUE_BASE_INSTANCE].count != 0U;
   vpds.base_instance_reg = sdata->common.sys_vals[SYSTEM_VALUE_BASE_INSTANCE].start;
   vpds.has_draw_id = sdata->common.sys_vals[SYSTEM_VALUE_DRAW_ID].count != 0U;
   vpds.draw_id_reg = sdata->common.sys_vals[SYSTEM_VALUE_DRAW_ID].start;
   pipeline->graphics.vertex_pds_info = vpds;

   pipeline->graphics.vs_gpl_decoupled = true;
   memset(pipeline->graphics.vs_gpl_inputs, 0, sizeof(pipeline->graphics.vs_gpl_inputs));
   for (unsigned vk_loc = 0U; vk_loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; vk_loc++) {
      const pco_range r = vs_data.vs.attribs[VERT_ATTRIB_GENERIC0 + vk_loc];
      if (!in_used[vk_loc] || r.count == 0U)
         continue;
      pipeline->graphics.vs_gpl_inputs[vk_loc] = (struct pvr_volcanic_gpl_vs_input){
         .used = true,
         .vi_start = (uint8_t)r.start,
         .comps = (uint8_t)r.count,
         .base_type = in_types[vk_loc],
      };
   }

   const unsigned pos_count = vs_data.vs.varyings[VARYING_SLOT_POS].count;
   pipeline->graphics.vs_gpl_output_count = 0U;
   pipeline->graphics.vs_gpl_has_clip_xy = false;
   for (unsigned loc = VARYING_SLOT_VAR0; loc < VARYING_SLOT_MAX; loc++) {
      const pco_range r = vs_data.vs.varyings[loc];
      if (r.count == 0U)
         continue;
      if (loc == clip_xy_loc) {
         pipeline->graphics.vs_gpl_has_clip_xy = true;
         pipeline->graphics.vs_gpl_clip_xy_off = (uint8_t)(r.start - pos_count);
         continue;
      }
      if (pipeline->graphics.vs_gpl_output_count >= PVR_VOLCANIC_MAX_GPL_VARYINGS)
         break;
      nir_variable *out = nir_find_variable_with_location(vs_nir, nir_var_shader_out, loc);
      enum glsl_interp_mode mode = out ? out->data.interpolation : INTERP_MODE_SMOOTH;
      if (mode == INTERP_MODE_NONE)
         mode = INTERP_MODE_SMOOTH;
      pipeline->graphics.vs_gpl_outputs[pipeline->graphics.vs_gpl_output_count++] =
         (struct pvr_volcanic_gpl_vs_output){
            .slot = (uint8_t)loc,
            .vtxout_off = (uint8_t)(r.start - pos_count),
            .comps = (uint8_t)r.count,
            .interp = (uint8_t)mode,
         };
   }

   if (can_cache && !pipeline->graphics.vs_sg_shmem_count) {
      const size_t total_size = sizeof(struct pvr_volcanic_gpl_vs_cache_hdr) + bin_size;
      uint8_t *blob_buf = ralloc_size(mem_ctx, total_size);
      if (blob_buf) {
         struct pvr_volcanic_gpl_vs_cache_hdr *hdr =
            (struct pvr_volcanic_gpl_vs_cache_hdr *)blob_buf;
         pvr_volcanic_gpl_fill_vs_cache_hdr(PVR_VOLCANIC_GPL_VS_CACHE_MAGIC,
                                            pipeline, bin_size,
                                            vs_storage_usage.used,
                                            vs_storage_usage.writable,
                                            vs_storage_usage.unknown, hdr);
         memcpy(blob_buf + sizeof(*hdr), bin_data, bin_size);
         pvr_volcanic_cache_binary(device, cache, cache_key, blob_buf, total_size);
      }
   }

   pvr_volcanic_diag_compile_end_stage();
   PVR_DIAG_OP_END(diag_vs_tok);
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_gpl_compile_fs_lib(
   struct pvr_device *device,
   struct vk_pipeline_cache *cache,
   bool has_app_cache,
   struct pvr_volcanic_pipeline *pipeline,
   const VkGraphicsPipelineCreateInfo *info,
   const VkPipelineShaderStageCreateInfo *fs_stage,
   struct vk_pipeline_layout *stage_layout,
   bool retain_lto,
   bool capture_ir,
   const VkAllocationCallbacks *allocator,
   void *mem_ctx,
   bool *hit_app_cache_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const bool stage_robust =
      pvr_volcanic_pipeline_robust_buffer_access(device, info->pNext, fs_stage->pNext);
   const bool sample_shading =
      pvr_volcanic_sample_shading_enabled(info->pMultisampleState);
   const uint16_t samples =
      (info->pMultisampleState && info->pMultisampleState->rasterizationSamples)
         ? (uint16_t)info->pMultisampleState->rasterizationSamples
         : 1U;

   blake3_hash cache_key;
   const bool can_cache =
      cache != NULL && !retain_lto && !capture_ir &&
      !pvr_volcanic_stage_has_custom_sg(fs_stage) &&
      pvr_volcanic_stage_can_hash(fs_stage);
   if (can_cache) {
      struct mesa_blake3 bctx;
      _mesa_blake3_init(&bctx);
      uint32_t magic = PVR_VOLCANIC_GPL_FS_CACHE_MAGIC;
      uint32_t version = PVR_VOLCANIC_CACHE_VERSION;
      uint64_t bvnc = pvr_get_packed_bvnc(&device->pdevice->dev_info);
      uint32_t meta[4] = {
         stage_robust ? 1U : 0U,
         samples,
         sample_shading,
         pco_volcanic_elide_array_tao() ? 1U : 0U,
      };
      blake3_hash sh;
      vk_pipeline_hash_shader_stage(pipeline->pipeline_flags, fs_stage, NULL, sh);
      _mesa_blake3_update(&bctx, &magic, sizeof(magic));
      _mesa_blake3_update(&bctx, &version, sizeof(version));
      _mesa_blake3_update(&bctx, &bvnc, sizeof(bvnc));
      _mesa_blake3_update(&bctx, meta, sizeof(meta));
      _mesa_blake3_update(&bctx, sh, sizeof(sh));
      pvr_volcanic_hash_pipeline_layout(&bctx, stage_layout);
      _mesa_blake3_final(&bctx, cache_key);

      bool cache_hit = false;
      struct vk_pipeline_cache_object *obj =
         pvr_volcanic_lookup_binary(device, cache, cache_key, &cache_hit);
      if (obj) {
         struct vk_raw_data_cache_object *raw =
            container_of(obj, struct vk_raw_data_cache_object, base);
         if (raw->data_size >= sizeof(struct pvr_volcanic_gpl_fs_cache_hdr)) {
            const struct pvr_volcanic_gpl_fs_cache_hdr *hdr = raw->data;
            if (hdr->magic == PVR_VOLCANIC_GPL_FS_CACHE_MAGIC &&
                hdr->version == PVR_VOLCANIC_CACHE_VERSION &&
                hdr->binary_size > 0U &&
                pvr_volcanic_valid_const_pool(hdr->fs_const_pool_sh_start,
                                              hdr->fs_const_pool_count,
                                              hdr->fs_usc_shareds) &&
                sizeof(*hdr) + hdr->binary_size == raw->data_size) {
               const uint8_t *bin = (const uint8_t *)(hdr + 1);
               size_t out_sz = 0U;
               VkResult res = pvr_volcanic_gpl_copy_blob(
                  device, allocator, bin, hdr->binary_size,
                  &pipeline->graphics.fs_binary_copy, &out_sz);
               if (res == VK_SUCCESS) {
                  pipeline->graphics.fs_binary_size = (uint32_t)out_sz;
                  pipeline->graphics.stage_mask |= VK_SHADER_STAGE_FRAGMENT_BIT;
                  pipeline->graphics.fs_nir_instr_count = hdr->fs_nir_instr_count;
                  pipeline->graphics.fs_fragcoord_vp_start = hdr->fs_fragcoord_vp_start;
                  pipeline->graphics.fs_fragcoord_vp_count = hdr->fs_fragcoord_vp_count;
                  pipeline->graphics.fs_blend_consts_start = hdr->fs_blend_consts_start;
                  pipeline->graphics.fs_blend_consts_count = hdr->fs_blend_consts_count;
                  pipeline->graphics.fs_blend_consts_needed = hdr->fs_blend_consts_needed;
                  pipeline->graphics.fs_point_sampler = hdr->fs_point_sampler;
                  pipeline->graphics.fs_ia_sampler = hdr->fs_ia_sampler;
                  pipeline->graphics.fs_usc_temps = hdr->fs_usc_temps;
                  pipeline->graphics.fs_usc_coeffs = hdr->fs_usc_coeffs;
                  pipeline->graphics.fs_usc_shareds = hdr->fs_usc_shareds;
                  pipeline->graphics.fs_ubo_sh = hdr->fs_ubo_sh;
                  pvr_volcanic_copy_const_pool(pipeline->graphics.fs_const_pool,
                                               &pipeline->graphics.fs_const_pool_count,
                                               &pipeline->graphics.fs_const_pool_sh_start,
                                               hdr->fs_const_pool,
                                               hdr->fs_const_pool_count,
                                               hdr->fs_const_pool_sh_start);
                  pipeline->graphics.fs_view_index = hdr->fs_view_index;
                  pipeline->graphics.fs_entry_offset = hdr->fs_entry_offset;
                  pipeline->graphics.fs_has_preamble = hdr->fs_has_preamble;
                  pipeline->graphics.fs_preamble_offset = hdr->fs_preamble_offset;
                  pipeline->graphics.fs_preamble_temps = hdr->fs_preamble_temps;
                  pipeline->graphics.fs_uses_w = hdr->fs_uses_w;
                  pipeline->graphics.fs_uses_z = hdr->fs_uses_z;
                  pipeline->graphics.fs_uses_depth_feedback = hdr->fs_uses_depth_feedback;
                  pipeline->graphics.fs_uses_discard = hdr->fs_uses_discard;
                  pipeline->graphics.fs_has_discard_or_mask = hdr->fs_has_discard_or_mask;
                  memcpy(pipeline->graphics.fs_uncond_comp_masks,
                         hdr->fs_uncond_comp_masks,
                         sizeof(pipeline->graphics.fs_uncond_comp_masks));
                  pipeline->graphics.fs_writes_memory = hdr->fs_writes_memory;
                  pipeline->graphics.fs_sample_rate = hdr->fs_sample_rate;
                  memcpy(pipeline->graphics.fs_desc_set_used, hdr->fs_desc_set_used,
                         sizeof(hdr->fs_desc_set_used));
                  memcpy(pipeline->graphics.fs_desc_set_in_memory,
                         hdr->fs_desc_set_in_memory,
                         sizeof(hdr->fs_desc_set_in_memory));
                  memcpy(pipeline->graphics.fs_non_ubo_bindings,
                         hdr->fs_non_ubo_bindings,
                         sizeof(hdr->fs_non_ubo_bindings));
                  pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);
                  memcpy(pipeline->graphics.fs_desc_set_sh_start, hdr->fs_desc_set_sh_start,
                         sizeof(hdr->fs_desc_set_sh_start));
                  memcpy(pipeline->graphics.fs_desc_set_sh_count, hdr->fs_desc_set_sh_count,
                         sizeof(hdr->fs_desc_set_sh_count));
                  memcpy(pipeline->graphics.fs_desc_set_dyn_sh_start,
                         hdr->fs_desc_set_dyn_sh_start,
                         sizeof(hdr->fs_desc_set_dyn_sh_start));
                  memcpy(pipeline->graphics.fs_desc_set_dyn_sh_count,
                         hdr->fs_desc_set_dyn_sh_count,
                         sizeof(hdr->fs_desc_set_dyn_sh_count));
                  pipeline->graphics.fs_push_const_start = hdr->fs_push_const_start;
                  pipeline->graphics.fs_push_const_count = hdr->fs_push_const_count;
                  pipeline->graphics.fs_meta_start = hdr->fs_meta_start;
                  pipeline->graphics.fs_meta_count = hdr->fs_meta_count;
                  pipeline->graphics.fs_tile_buffers_start = hdr->fs_tile_buffers_start;
                  pipeline->graphics.fs_tile_buffers_count = hdr->fs_tile_buffers_count;
                  pipeline->graphics.fs_front_face_op_start = hdr->fs_front_face_op_start;
                  pipeline->graphics.fs_front_face_op_count = hdr->fs_front_face_op_count;
                  pipeline->graphics.fs_scratch_size = hdr->fs_scratch_size;
                  pipeline->graphics.fs_scratch_start = hdr->fs_scratch_start;
                  pipeline->graphics.fs_scratch_count = hdr->fs_scratch_count;
                  pipeline->graphics.fs_spill_size = hdr->fs_spill_size;
                  pipeline->graphics.fs_spill_start = hdr->fs_spill_start;
                  pipeline->graphics.fs_spill_count = hdr->fs_spill_count;
                  pipeline->graphics.fs_subgroup_size =
                     pipeline->target_info.subgroup_size;
                  pipeline->graphics.fs_gpl_decoupled = hdr->fs_gpl_decoupled;
                  pipeline->graphics.fs_gpl_has_outputs = hdr->fs_gpl_has_outputs;
                  pipeline->graphics.fs_gpl_olchk_emitted = hdr->fs_gpl_olchk_emitted;
                  pipeline->graphics.fs_gpl_uses_clip_xy = hdr->fs_gpl_uses_clip_xy;
                  pipeline->graphics.fs_gpl_clip_xy_cf = hdr->fs_gpl_clip_xy_cf;
                  pipeline->graphics.fs_gpl_abi_temps = hdr->fs_gpl_abi_temps;
                  pipeline->graphics.fs_gpl_output_mask = hdr->fs_gpl_output_mask;
                  pipeline->graphics.fs_gpl_dual_src = hdr->fs_gpl_dual_src;
                  memcpy(pipeline->graphics.fs_gpl_output_comps, hdr->fs_gpl_output_comps,
                         sizeof(hdr->fs_gpl_output_comps));
                  memcpy(pipeline->graphics.fs_gpl_output_types, hdr->fs_gpl_output_types,
                         sizeof(hdr->fs_gpl_output_types));
                  pipeline->graphics.fs_gpl_dual_src_comps = hdr->fs_gpl_dual_src_comps;
                  pipeline->graphics.fs_gpl_dual_src_type = hdr->fs_gpl_dual_src_type;
                  pipeline->graphics.fs_gpl_input_count = hdr->fs_gpl_input_count;
                  memcpy(pipeline->graphics.fs_gpl_inputs, hdr->fs_gpl_inputs,
                         sizeof(hdr->fs_gpl_inputs));
                  pvr_volcanic_apply_storage_usage(pipeline,
                                                   hdr->storage_image_used,
                                                   hdr->storage_image_writable,
                                                   hdr->storage_image_unknown);
                  if (hit_app_cache_out)
                     *hit_app_cache_out = has_app_cache && cache_hit;
               }
               vk_pipeline_cache_object_unref(&device->vk, obj);
               return res;
            }
         }
         vk_pipeline_cache_evict_object(cache, obj);
         vk_pipeline_cache_object_unref(&device->vk, obj);
      }
   }

   if (pipeline->pipeline_flags &
       VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)
      return VK_PIPELINE_COMPILE_REQUIRED;

   struct pvr_diag_op_token diag_fs_tok =
      PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_COMPILE);
   pvr_volcanic_diag_compile_begin_stage(fs_stage);
   nir_shader *fs_nir = NULL;
   VkResult res = vk_pipeline_shader_stage_to_nir(&device->vk,
                                                  pipeline->pipeline_flags,
                                                  fs_stage,
                                                  pco_ctx_spirv_options(ctx),
                                                  pco_ctx_nir_options(ctx),
                                                  mem_ctx,
                                                  &fs_nir);
   if (res != VK_SUCCESS || !fs_nir) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_fs_tok);
      return res != VK_SUCCESS ? res : vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   /* Fast-link against an ordinary VS uses generated PrimitiveId. TES/GS
    * links already rebuild the pre-raster stages; retain FS NIR too so the
    * replay varying can replace the generated coefficient in that case.
    */
   const bool needs_prim_id =
      nir_find_variable_with_location(fs_nir, nir_var_system_value,
                                      SYSTEM_VALUE_PRIMITIVE_ID) ||
      pvr_volcanic_nir_uses_intrinsic(fs_nir, nir_intrinsic_load_primitive_id);
   if (retain_lto || needs_prim_id) {
      struct blob b;
      blob_init(&b);
      nir_serialize(&b, fs_nir, false);
      if (b.out_of_memory) {
         blob_finish(&b);
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_fs_tok);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      res = pvr_volcanic_gpl_copy_blob(device, allocator, b.data, b.size,
                                       &pipeline->graphics.lto_fs_nir_blob,
                                       &pipeline->graphics.lto_fs_nir_size);
      blob_finish(&b);
      if (res != VK_SUCCESS) {
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_fs_tok);
         return res;
      }
      pipeline->graphics.lto_fs_robust = stage_robust;
   }

   pco_data fs_data = {
      .common = {
         .robust_buffer_access = stage_robust,
      },
      .fs = {
         .z_replicate = ~0u,
         .rasterization_samples = samples,
         .uses.sample_shading = sample_shading,
         .gpl_defer_epilogue = true,
      },
   };
   pco_preprocess_nir(ctx, fs_nir, &fs_data);
   struct pvr_volcanic_storage_image_usage fs_storage_usage;
   pvr_volcanic_scan_storage_images(fs_nir, stage_layout, &fs_storage_usage);
   pvr_volcanic_apply_storage_usage(pipeline,
                                    fs_storage_usage.used,
                                    fs_storage_usage.writable,
                                    fs_storage_usage.unknown);
   /* Normalize FS input interpolation modes as pco_rev_link_nir does for
    * monolithic pipelines, since GPL FS libraries compile without a VS.
    */
   pvr_volcanic_apply_gpl_fs_in_interp(fs_nir);
   res = pvr_volcanic_init_descriptors(device, &fs_data, fs_nir, stage_layout, mem_ctx);
   if (res != VK_SUCCESS) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_fs_tok);
      return res;
   }
   pipeline->graphics.fs_nir_instr_count = pvr_volcanic_count_nir_instrs(fs_nir);

   /* Assign dedicated ABI temp registers r[0..4*N-1] for raw FS color outputs
    * so the link-time Fragment Blend Epilogue can blend/pack any RT format
    * without recompiling this FS.
    */
   uint8_t out_mask = 0U;
   uint8_t out_comps[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0 };
   uint8_t out_types[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0 };
   bool has_dual_src = false;
   uint8_t dual_src_comps = 0U;
   uint8_t dual_src_type = 0U;
   nir_foreach_shader_out_variable (var, fs_nir) {
      if (var->data.location < FRAG_RESULT_DATA0 ||
          var->data.location >= FRAG_RESULT_DATA0 + PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
         continue;
      const unsigned rt = var->data.location - FRAG_RESULT_DATA0;
      const uint8_t comps = (uint8_t)CLAMP(
         var->data.location_frac + glsl_get_components(var->type), 1U, 4U);
      const uint8_t btype = pvr_volcanic_gpl_nir_base_type(
         nir_get_nir_type_for_glsl_type(var->type));
      if (rt == 0U && var->data.index == 1U) {
         has_dual_src = true;
         dual_src_comps = MAX2(dual_src_comps, comps);
         dual_src_type = btype;
      } else {
         out_mask |= (uint8_t)BITFIELD_BIT(rt);
         out_comps[rt] = MAX2(out_comps[rt], comps);
         out_types[rt] = btype;
      }
   }

   unsigned next_abi_temp = 0U;
   for (unsigned rt = 0U; rt < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; rt++) {
      if (!(out_mask & BITFIELD_BIT(rt)))
         continue;
      fs_data.fs.outputs[FRAG_RESULT_DATA0 + rt] = (pco_range){
         .start = next_abi_temp,
         .count = 4U,
      };
      next_abi_temp += 4U;
   }
   if (has_dual_src) {
      fs_data.fs.gpl_dual_src_output = (pco_range){
         .start = next_abi_temp,
         .count = 4U,
      };
      next_abi_temp += 4U;
   }

   const bool has_outputs = (next_abi_temp > 0U);
   fs_data.fs.gpl_defer_epilogue = has_outputs;
   fs_data.volcanic.reserved_temps = next_abi_temp;
   fs_data.volcanic.omit_ctrl_end = has_outputs;

   bool fs_has_pre_lower = false;
   pco_data fs_pre_data = { 0 };
   const uint32_t gpl_vp_start = pipeline->graphics.fs_fragcoord_vp_start;
   const uint32_t gpl_vp_count = pipeline->graphics.fs_fragcoord_vp_count;
   if (pvr_volcanic_draw_desc_promoted(&fs_data)) {
      fs_has_pre_lower = true;
      pvr_volcanic_save_draw_desc_data(&fs_pre_data, &fs_data, mem_ctx);
   }

   pipeline->graphics.fs_has_discard_or_mask =
      pvr_volcanic_fs_analyze_uncond_color_and_discard(
         fs_nir, pipeline->graphics.fs_uncond_comp_masks);

   pco_lower_nir(ctx, fs_nir, &fs_data);

   /* Lower gl_FragCoord.xy against a private varying slot; the link-time PDS
    * DOUTI table will bind it directly to the VS library's clip_xy slot.
    */
   unsigned clip_xy_loc = ~0U;
   if (reads_fragcoord_xy(fs_nir)) {
      uint32_t free_slots = ~generic_varying_mask(fs_nir, nir_var_shader_in);
      if (!free_slots) {
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_fs_tok);
         return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      }
      clip_xy_loc = VARYING_SLOT_VAR0 + u_bit_scan(&free_slots);
      struct fragcoord_state fc_state = {
         .location = clip_xy_loc,
         .vp_start = MAX2(fs_data.common.preamble.count, fs_data.common.shareds),
         .pixel_center = fs_data.fs.rasterization_samples == 1,
      };
      nir_variable *in_clip =
         nir_variable_create(fs_nir, nir_var_shader_in, glsl_vec2_type(), "gpl_clip_xy");
      in_clip->data.location = clip_xy_loc;
      in_clip->data.interpolation = INTERP_MODE_SMOOTH;
      fs_data.common.shareds = fs_data.common.preamble.count = fc_state.vp_start + 4U;
      fs_data.fs.uses.w = true;
      pipeline->graphics.fs_fragcoord_vp_start = fc_state.vp_start;
      pipeline->graphics.fs_fragcoord_vp_count = 4U;
      nir_shader_intrinsics_pass(fs_nir, lower_fragcoord_xy,
                                 nir_metadata_control_flow, &fc_state);
   }

   pco_data fs_pre_pp_data = { 0 };
   pvr_volcanic_save_draw_pre_pp_data(fs_nir, &fs_data, &fs_pre_pp_data, mem_ctx);
   struct pvr_volcanic_pre_pp_src fs_pre_pp_src = {
      .rebuild = pvr_volcanic_rebuild_gpl_fs_pre_pp,
      .device = device,
      .ctx = ctx,
      .pipeline = pipeline,
      .pipeline_flags = pipeline->pipeline_flags,
      .fs_stage = fs_stage,
      .fs_layout = stage_layout,
      .is_fs = true,
      .fs_robust = stage_robust,
      .sample_shading = sample_shading,
      .samples = samples,
      .clip_xy_loc = clip_xy_loc,
   };
   unsigned final_clip_xy_loc = clip_xy_loc;
   pco_postprocess_nir(ctx, fs_nir, &fs_data);

   pvr_volcanic_setup_gpl_fs_data(pipeline, &fs_data, fs_nir, stage_layout,
                                  clip_xy_loc);

   if (pvr_volcanic_nir_uses_intrinsic(fs_nir, nir_intrinsic_load_packed_sample_location_pco) &&
       fs_data.fs.sample_locations.count == 0U) {
      mesa_loge("pvr/volcanic: gl_SamplePosition requires sample-location shared table");
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_fs_tok);
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   if (capture_ir) {
      pipeline->graphics.fs_nir_str = nir_shader_as_str(fs_nir, NULL);
      if (!pipeline->graphics.fs_nir_str) {
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_fs_tok);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   pvr_volcanic_setup_ubo_sh_spans(&fs_data, fs_nir, stage_layout,
                                   &pipeline->graphics.fs_ubo_sh);
   if (fs_has_pre_lower && pvr_volcanic_draw_shareds_over_budget(&fs_data)) {
      struct pvr_volcanic_pre_pp_src fs_pre_lower_src = fs_pre_pp_src;
      fs_pre_lower_src.stop_before_lower = true;
      fs_nir = pvr_volcanic_resolve_pre_pp_nir(&fs_pre_lower_src, mem_ctx);
      if (!fs_nir) {
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_fs_tok);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      fs_data = fs_pre_data;
      pvr_volcanic_keep_draw_desc_in_memory(&fs_data);
      pipeline->graphics.fs_fragcoord_vp_start = gpl_vp_start;
      pipeline->graphics.fs_fragcoord_vp_count = gpl_vp_count;
      pco_lower_nir(ctx, fs_nir, &fs_data);

      unsigned clip_xy_loc = ~0U;
      if (reads_fragcoord_xy(fs_nir)) {
         uint32_t free_slots = ~generic_varying_mask(fs_nir, nir_var_shader_in);
         if (!free_slots) {
            pvr_volcanic_diag_compile_end_stage();
            PVR_DIAG_OP_END(diag_fs_tok);
            return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
         }
         clip_xy_loc = VARYING_SLOT_VAR0 + u_bit_scan(&free_slots);
         struct fragcoord_state fc_state = {
            .location = clip_xy_loc,
            .vp_start = MAX2(fs_data.common.preamble.count, fs_data.common.shareds),
            .pixel_center = fs_data.fs.rasterization_samples == 1,
         };
         nir_variable *in_clip =
            nir_variable_create(fs_nir, nir_var_shader_in, glsl_vec2_type(), "gpl_clip_xy");
         in_clip->data.location = clip_xy_loc;
         in_clip->data.interpolation = INTERP_MODE_SMOOTH;
         fs_data.common.shareds = fs_data.common.preamble.count = fc_state.vp_start + 4U;
         fs_data.fs.uses.w = true;
         pipeline->graphics.fs_fragcoord_vp_start = fc_state.vp_start;
         pipeline->graphics.fs_fragcoord_vp_count = 4U;
         nir_shader_intrinsics_pass(fs_nir, lower_fragcoord_xy,
                                    nir_metadata_control_flow, &fc_state);
      }

      final_clip_xy_loc = clip_xy_loc;
      fs_pre_pp_src.desc_in_memory = true;
      fs_pre_pp_src.clip_xy_loc = clip_xy_loc;
      pvr_volcanic_save_draw_pre_pp_data(fs_nir, &fs_data, &fs_pre_pp_data, mem_ctx);
      pco_postprocess_nir(ctx, fs_nir, &fs_data);
      pvr_volcanic_setup_gpl_fs_data(pipeline, &fs_data, fs_nir, stage_layout,
                                     clip_xy_loc);

      if (pvr_volcanic_nir_uses_intrinsic(fs_nir, nir_intrinsic_load_packed_sample_location_pco) &&
          fs_data.fs.sample_locations.count == 0U) {
         mesa_loge("pvr/volcanic: gl_SamplePosition requires sample-location shared table");
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_fs_tok);
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
      }

      if (capture_ir) {
         pipeline->graphics.fs_nir_str = nir_shader_as_str(fs_nir, NULL);
         if (!pipeline->graphics.fs_nir_str) {
            pvr_volcanic_diag_compile_end_stage();
            PVR_DIAG_OP_END(diag_fs_tok);
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
      }

      pvr_volcanic_setup_ubo_sh_spans(&fs_data, fs_nir, stage_layout,
                                      &pipeline->graphics.fs_ubo_sh);
   }
   nir_shader *fs_nir_before_retry = fs_nir;
   pco_shader *fs_shader = pvr_volcanic_compile_fragment_with_retry(
      ctx, &device->pdevice->dev_info, pipeline, NULL, stage_layout,
      true, final_clip_xy_loc, &fs_nir, &fs_data,
      &fs_pre_pp_src, &fs_pre_pp_data, mem_ctx);
   if (!fs_shader) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_fs_tok);
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }
   if (capture_ir && fs_nir != fs_nir_before_retry) {
      ralloc_free(pipeline->graphics.fs_nir_str);
      pipeline->graphics.fs_nir_str = nir_shader_as_str(fs_nir, NULL);
      if (!pipeline->graphics.fs_nir_str) {
         pvr_volcanic_diag_compile_end_stage();
         PVR_DIAG_OP_END(diag_fs_tok);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
   const uint32_t bin_size = pco_shader_binary_size(fs_shader);
   const void *bin_data = pco_shader_binary_data(fs_shader);
   if (pco_shader_encode_status(fs_shader) != PCO_ENCODE_STATUS_OK ||
       !bin_size || !bin_data) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_fs_tok);
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   size_t out_sz = 0U;
   res = pvr_volcanic_gpl_copy_blob(device, allocator, bin_data, bin_size,
                                    &pipeline->graphics.fs_binary_copy, &out_sz);
   if (res != VK_SUCCESS) {
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_fs_tok);
      return res;
   }
   pipeline->graphics.fs_binary_size = (uint32_t)out_sz;
   pipeline->graphics.stage_mask |= VK_SHADER_STAGE_FRAGMENT_BIT;

   const pco_data *sdata = pco_shader_data(fs_shader);
   pipeline->graphics.fs_usc_temps = sdata->common.temps;
   pipeline->graphics.fs_usc_coeffs = sdata->common.coeffs;
   pipeline->graphics.fs_usc_shareds = sdata->common.shareds;
   pvr_volcanic_copy_const_pool(pipeline->graphics.fs_const_pool,
                                &pipeline->graphics.fs_const_pool_count,
                                &pipeline->graphics.fs_const_pool_sh_start,
                                sdata->common.const_pool,
                                sdata->common.const_pool_count,
                                sdata->common.const_pool_sh_start);
   pipeline->graphics.fs_point_sampler = sdata->common.point_sampler;
   pipeline->graphics.fs_entry_offset = sdata->common.entry_offset;
   pipeline->graphics.fs_has_preamble = sdata->common.uses.preamble;
   pipeline->graphics.fs_preamble_offset = sdata->common.preamble_offset;
   pipeline->graphics.fs_preamble_temps = sdata->common.preamble_temps;
   pipeline->graphics.fs_uses_w = sdata->fs.uses.w;
   pipeline->graphics.fs_uses_z = sdata->fs.uses.z;
   pipeline->graphics.fs_uses_depth_feedback =
      !sdata->fs.uses.no_isp_feedback && sdata->fs.uses.depth_feedback;
   pipeline->graphics.fs_uses_discard =
      !sdata->fs.uses.no_isp_feedback && sdata->fs.uses.discard;
   pipeline->graphics.fs_has_discard_or_mask |=
      sdata->fs.uses.discard || sdata->fs.uses.fbfetch ||
      pipeline->graphics.alpha_to_coverage;
   if (pipeline->graphics.fs_has_discard_or_mask)
      memset(pipeline->graphics.fs_uncond_comp_masks, 0,
             sizeof(pipeline->graphics.fs_uncond_comp_masks));
   pipeline->graphics.fs_writes_memory = fs_nir->info.writes_memory;
   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      pipeline->graphics.fs_desc_set_used[s] = sdata->common.desc_sets[s].used;
      pipeline->graphics.fs_desc_set_in_memory[s] =
         sdata->common.desc_sets[s].in_memory;
      pipeline->graphics.fs_desc_set_sh_start[s] = sdata->common.desc_sets[s].range.start;
      pipeline->graphics.fs_desc_set_sh_count[s] = sdata->common.desc_sets[s].range.count;
      pipeline->graphics.fs_desc_set_dyn_sh_start[s] =
         sdata->common.desc_sets[s].dynamic_range.start;
      pipeline->graphics.fs_desc_set_dyn_sh_count[s] =
         sdata->common.desc_sets[s].dynamic_range.count;
   }
   pvr_volcanic_fill_vs_non_ubo_bindings(pipeline->graphics.fs_non_ubo_bindings,
                                         &sdata->common);
   pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);
   pipeline->graphics.fs_push_const_start = sdata->common.push_consts.range.start;
   pipeline->graphics.fs_push_const_count = sdata->common.push_consts.range.count;
   pipeline->graphics.fs_ia_sampler = sdata->common.ia_sampler;
   pipeline->graphics.fs_blend_consts_start = sdata->fs.blend_consts.start;
   pipeline->graphics.fs_blend_consts_count = sdata->fs.blend_consts.count;
   pipeline->graphics.fs_blend_consts_needed = sdata->fs.blend_consts_needed;
   pipeline->graphics.fs_meta_start = sdata->fs.meta.start;
   pipeline->graphics.fs_meta_count = sdata->fs.meta.count;
   pipeline->graphics.fs_tile_buffers_start = sdata->fs.tile_buffers.start;
   pipeline->graphics.fs_tile_buffers_count = sdata->fs.tile_buffers.count;
   pipeline->graphics.fs_front_face_op_start =
      sdata->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].start;
   pipeline->graphics.fs_front_face_op_count =
      sdata->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count;
   pipeline->graphics.fs_scratch_size = sdata->common.scratch;
   pipeline->graphics.fs_scratch_start = sdata->common.scratch_info.start;
   pipeline->graphics.fs_scratch_count = sdata->common.scratch_info.count;
   pipeline->graphics.fs_spill_size = sdata->common.spilled_temps * sizeof(uint32_t);
   pipeline->graphics.fs_spill_start = sdata->common.spill_info.start;
   pipeline->graphics.fs_spill_count = sdata->common.spill_info.count;
   pipeline->graphics.fs_subgroup_size =
      fs_nir->info.api_subgroup_size ? fs_nir->info.api_subgroup_size
                                     : pipeline->target_info.subgroup_size;
   pipeline->graphics.fs_sg_shmem_size = sdata->fs.global_shmem_size;
   pipeline->graphics.fs_sg_shmem_start = sdata->fs.shmem.start;
   pipeline->graphics.fs_sg_shmem_count = sdata->fs.shmem.count;
   pipeline->graphics.fs_sample_rate = sdata->fs.uses.sample_shading;

   pipeline->graphics.fs_gpl_decoupled = true;
   pipeline->graphics.fs_gpl_has_outputs = has_outputs;
   pipeline->graphics.fs_gpl_olchk_emitted = sdata->volcanic.olchk_was_emitted;
   pipeline->graphics.fs_gpl_abi_temps = (uint8_t)next_abi_temp;
   pipeline->graphics.fs_gpl_output_mask = out_mask;
   pipeline->graphics.fs_gpl_dual_src = has_dual_src;
   memcpy(pipeline->graphics.fs_gpl_output_comps, out_comps, sizeof(out_comps));
   memcpy(pipeline->graphics.fs_gpl_output_types, out_types, sizeof(out_types));
   pipeline->graphics.fs_gpl_dual_src_comps = dual_src_comps;
   pipeline->graphics.fs_gpl_dual_src_type = dual_src_type;

   if (can_cache && !needs_prim_id && !pipeline->graphics.fs_sg_shmem_count) {
      const size_t total_size = sizeof(struct pvr_volcanic_gpl_fs_cache_hdr) + bin_size;
      uint8_t *blob_buf = ralloc_size(mem_ctx, total_size);
      if (blob_buf) {
         struct pvr_volcanic_gpl_fs_cache_hdr *hdr =
            (struct pvr_volcanic_gpl_fs_cache_hdr *)blob_buf;
         memset(hdr, 0, sizeof(*hdr));
         hdr->magic = PVR_VOLCANIC_GPL_FS_CACHE_MAGIC;
         hdr->version = PVR_VOLCANIC_CACHE_VERSION;
         hdr->binary_size = bin_size;
         hdr->fs_nir_instr_count = pipeline->graphics.fs_nir_instr_count;
         hdr->fs_fragcoord_vp_start = pipeline->graphics.fs_fragcoord_vp_start;
         hdr->fs_fragcoord_vp_count = pipeline->graphics.fs_fragcoord_vp_count;
         hdr->fs_blend_consts_start = pipeline->graphics.fs_blend_consts_start;
         hdr->fs_blend_consts_count = pipeline->graphics.fs_blend_consts_count;
         hdr->fs_blend_consts_needed = pipeline->graphics.fs_blend_consts_needed;
         hdr->fs_point_sampler = pipeline->graphics.fs_point_sampler;
         hdr->fs_ia_sampler = pipeline->graphics.fs_ia_sampler;
         hdr->fs_usc_temps = pipeline->graphics.fs_usc_temps;
         hdr->fs_usc_coeffs = pipeline->graphics.fs_usc_coeffs;
         hdr->fs_usc_shareds = pipeline->graphics.fs_usc_shareds;
         hdr->fs_ubo_sh = pipeline->graphics.fs_ubo_sh;
         pvr_volcanic_copy_const_pool(hdr->fs_const_pool,
                                      &hdr->fs_const_pool_count,
                                      &hdr->fs_const_pool_sh_start,
                                      pipeline->graphics.fs_const_pool,
                                      pipeline->graphics.fs_const_pool_count,
                                      pipeline->graphics.fs_const_pool_sh_start);
         hdr->fs_view_index = pipeline->graphics.fs_view_index;
         hdr->fs_entry_offset = pipeline->graphics.fs_entry_offset;
         hdr->fs_has_preamble = pipeline->graphics.fs_has_preamble;
         hdr->fs_preamble_offset = pipeline->graphics.fs_preamble_offset;
         hdr->fs_preamble_temps = pipeline->graphics.fs_preamble_temps;
         hdr->fs_uses_w = pipeline->graphics.fs_uses_w;
         hdr->fs_uses_z = pipeline->graphics.fs_uses_z;
         hdr->fs_uses_depth_feedback = pipeline->graphics.fs_uses_depth_feedback;
         hdr->fs_uses_discard = pipeline->graphics.fs_uses_discard;
         hdr->fs_has_discard_or_mask = pipeline->graphics.fs_has_discard_or_mask;
         memcpy(hdr->fs_uncond_comp_masks,
                pipeline->graphics.fs_uncond_comp_masks,
                sizeof(hdr->fs_uncond_comp_masks));
         hdr->fs_writes_memory = pipeline->graphics.fs_writes_memory;
         hdr->fs_sample_rate = pipeline->graphics.fs_sample_rate;
         memcpy(hdr->fs_desc_set_used, pipeline->graphics.fs_desc_set_used,
                sizeof(hdr->fs_desc_set_used));
         memcpy(hdr->fs_desc_set_in_memory, pipeline->graphics.fs_desc_set_in_memory,
                sizeof(hdr->fs_desc_set_in_memory));
         memcpy(hdr->fs_non_ubo_bindings, pipeline->graphics.fs_non_ubo_bindings,
                sizeof(hdr->fs_non_ubo_bindings));
         memcpy(hdr->fs_desc_set_sh_start, pipeline->graphics.fs_desc_set_sh_start,
                sizeof(hdr->fs_desc_set_sh_start));
         memcpy(hdr->fs_desc_set_sh_count, pipeline->graphics.fs_desc_set_sh_count,
                sizeof(hdr->fs_desc_set_sh_count));
         memcpy(hdr->fs_desc_set_dyn_sh_start, pipeline->graphics.fs_desc_set_dyn_sh_start,
                sizeof(hdr->fs_desc_set_dyn_sh_start));
         memcpy(hdr->fs_desc_set_dyn_sh_count, pipeline->graphics.fs_desc_set_dyn_sh_count,
                sizeof(hdr->fs_desc_set_dyn_sh_count));
         memcpy(hdr->storage_image_used, fs_storage_usage.used,
                sizeof(hdr->storage_image_used));
         memcpy(hdr->storage_image_writable, fs_storage_usage.writable,
                sizeof(hdr->storage_image_writable));
         hdr->storage_image_unknown = fs_storage_usage.unknown;
         hdr->fs_push_const_start = pipeline->graphics.fs_push_const_start;
         hdr->fs_push_const_count = pipeline->graphics.fs_push_const_count;
         hdr->fs_meta_start = pipeline->graphics.fs_meta_start;
         hdr->fs_meta_count = pipeline->graphics.fs_meta_count;
         hdr->fs_tile_buffers_start = pipeline->graphics.fs_tile_buffers_start;
         hdr->fs_tile_buffers_count = pipeline->graphics.fs_tile_buffers_count;
         hdr->fs_front_face_op_start = pipeline->graphics.fs_front_face_op_start;
         hdr->fs_front_face_op_count = pipeline->graphics.fs_front_face_op_count;
         hdr->fs_scratch_size = pipeline->graphics.fs_scratch_size;
         hdr->fs_scratch_start = pipeline->graphics.fs_scratch_start;
         hdr->fs_scratch_count = pipeline->graphics.fs_scratch_count;
         hdr->fs_spill_size = pipeline->graphics.fs_spill_size;
         hdr->fs_spill_start = pipeline->graphics.fs_spill_start;
         hdr->fs_spill_count = pipeline->graphics.fs_spill_count;
         hdr->fs_gpl_decoupled = pipeline->graphics.fs_gpl_decoupled;
         hdr->fs_gpl_has_outputs = pipeline->graphics.fs_gpl_has_outputs;
         hdr->fs_gpl_olchk_emitted = pipeline->graphics.fs_gpl_olchk_emitted;
         hdr->fs_gpl_uses_clip_xy = pipeline->graphics.fs_gpl_uses_clip_xy;
         hdr->fs_gpl_clip_xy_cf = pipeline->graphics.fs_gpl_clip_xy_cf;
         hdr->fs_gpl_abi_temps = pipeline->graphics.fs_gpl_abi_temps;
         hdr->fs_gpl_output_mask = pipeline->graphics.fs_gpl_output_mask;
         hdr->fs_gpl_dual_src = pipeline->graphics.fs_gpl_dual_src;
         memcpy(hdr->fs_gpl_output_comps, pipeline->graphics.fs_gpl_output_comps,
                sizeof(hdr->fs_gpl_output_comps));
         memcpy(hdr->fs_gpl_output_types, pipeline->graphics.fs_gpl_output_types,
                sizeof(hdr->fs_gpl_output_types));
         hdr->fs_gpl_dual_src_comps = pipeline->graphics.fs_gpl_dual_src_comps;
         hdr->fs_gpl_dual_src_type = pipeline->graphics.fs_gpl_dual_src_type;
         hdr->fs_gpl_input_count = pipeline->graphics.fs_gpl_input_count;
         memcpy(hdr->fs_gpl_inputs, pipeline->graphics.fs_gpl_inputs,
                sizeof(hdr->fs_gpl_inputs));
         memcpy(blob_buf + sizeof(*hdr), bin_data, bin_size);
         pvr_volcanic_cache_binary(device, cache, cache_key, blob_buf, total_size);
      }
   }

   pvr_volcanic_diag_compile_end_stage();
   PVR_DIAG_OP_END(diag_fs_tok);
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_gpl_get_vs_prolog(
   struct pvr_device *device,
   struct vk_pipeline_cache *cache,
   struct pvr_volcanic_pipeline *pipeline,
   void *mem_ctx,
   const uint8_t **prolog_bin_out,
   uint32_t *prolog_size_out,
   uint32_t *prolog_temps_out)
{
   *prolog_bin_out = NULL;
   *prolog_size_out = 0U;
   *prolog_temps_out = 0U;

   VkFormat attr_fmts[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS] = { 0 };
   bool attr_present[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS] = { false };
   for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
      const uint32_t loc = pipeline->graphics.vertex_attribs[a].location;
      if (loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS) {
         attr_fmts[loc] = pipeline->graphics.vertex_attribs[a].format;
         attr_present[loc] = true;
      }
   }

   bool needs_prolog = false;
   uint8_t packed_dwords[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS] = { 0 };
   for (uint32_t loc = 0U; loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; loc++) {
      const struct pvr_volcanic_gpl_vs_input *in = &pipeline->graphics.vs_gpl_inputs[loc];
      if (!in->used)
         continue;
      if (attr_present[loc] &&
          pvr_volcanic_gpl_format_is_identity(attr_fmts[loc], in->comps, in->base_type)) {
         packed_dwords[loc] = in->comps;
      } else {
         needs_prolog = true;
      }
   }

   if (!needs_prolog) {
      for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
         const uint32_t loc = pipeline->graphics.vertex_attribs[a].location;
         if (loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS &&
             pipeline->graphics.vs_gpl_inputs[loc].used) {
            pipeline->graphics.vertex_attribs[a].vi_start =
               pipeline->graphics.vs_gpl_inputs[loc].vi_start;
            pipeline->graphics.vertex_attribs[a].vi_dwords = packed_dwords[loc];
         } else {
            pipeline->graphics.vertex_attribs[a].vi_start = 0U;
            pipeline->graphics.vertex_attribs[a].vi_dwords = 0U;
         }
      }
      return VK_SUCCESS;
   }

   blake3_hash key;
   {
      struct mesa_blake3 bctx;
      _mesa_blake3_init(&bctx);
      uint32_t magic = PVR_VOLCANIC_GPL_PROLOG_CACHE_MAGIC;
      uint32_t version = PVR_VOLCANIC_CACHE_VERSION;
      uint64_t bvnc = pvr_get_packed_bvnc(&device->pdevice->dev_info);
      _mesa_blake3_update(&bctx, &magic, sizeof(magic));
      _mesa_blake3_update(&bctx, &version, sizeof(version));
      _mesa_blake3_update(&bctx, &bvnc, sizeof(bvnc));
      _mesa_blake3_update(&bctx, pipeline->graphics.vs_gpl_inputs,
                          sizeof(pipeline->graphics.vs_gpl_inputs));
      _mesa_blake3_update(&bctx, attr_fmts, sizeof(attr_fmts));
      _mesa_blake3_update(&bctx, attr_present, sizeof(attr_present));
      _mesa_blake3_final(&bctx, key);
   }

   if (cache) {
      bool hit = false;
      struct vk_pipeline_cache_object *obj =
         pvr_volcanic_lookup_binary(device, cache, key, &hit);
      if (obj) {
         struct vk_raw_data_cache_object *raw =
            container_of(obj, struct vk_raw_data_cache_object, base);
         bool corrupt = true;
         if (raw->data_size >= sizeof(struct pvr_volcanic_gpl_prolog_cache_hdr)) {
            const struct pvr_volcanic_gpl_prolog_cache_hdr *hdr = raw->data;
            if (hdr->magic == PVR_VOLCANIC_GPL_PROLOG_CACHE_MAGIC &&
                hdr->version == PVR_VOLCANIC_CACHE_VERSION &&
                hdr->binary_size > 0U &&
                sizeof(*hdr) + hdr->binary_size == raw->data_size) {
               corrupt = false;
               uint8_t *copy = ralloc_size(mem_ctx, hdr->binary_size);
               if (copy) {
                  memcpy(copy, (const uint8_t *)(hdr + 1), hdr->binary_size);
                  *prolog_bin_out = copy;
                  *prolog_size_out = hdr->binary_size;
                  *prolog_temps_out = hdr->usc_temps;
                  for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
                     const uint32_t loc = pipeline->graphics.vertex_attribs[a].location;
                     if (loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS &&
                         pipeline->graphics.vs_gpl_inputs[loc].used) {
                        pipeline->graphics.vertex_attribs[a].vi_start =
                           pipeline->graphics.vs_gpl_inputs[loc].vi_start;
                        pipeline->graphics.vertex_attribs[a].vi_dwords =
                           hdr->packed_dwords[loc];
                     } else {
                        pipeline->graphics.vertex_attribs[a].vi_start = 0U;
                        pipeline->graphics.vertex_attribs[a].vi_dwords = 0U;
                     }
                  }
                  vk_pipeline_cache_object_unref(&device->vk, obj);
                  return VK_SUCCESS;
               }
            }
         }
         if (corrupt)
            vk_pipeline_cache_evict_object(cache, obj);
         vk_pipeline_cache_object_unref(&device->vk, obj);
      }
   }

   pco_ctx *ctx = device->pdevice->pco_ctx;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_gpl_vs_prolog");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = true;

   pco_data prolog_data = {
      .vs = {
         .gpl_prolog = true,
      },
      .common = {
         .vtxins = pipeline->graphics.vs_usc_vtxins,
      },
      .volcanic = {
         .omit_ctrl_end = true,
      },
   };

   nir_def *vals[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS] = { NULL };
   for (uint32_t loc = 0U; loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; loc++) {
      const struct pvr_volcanic_gpl_vs_input *in = &pipeline->graphics.vs_gpl_inputs[loc];
      if (!in->used)
         continue;
      if (attr_present[loc] &&
          pvr_volcanic_gpl_format_is_identity(attr_fmts[loc], in->comps, in->base_type))
         continue;

      const enum glsl_base_type gtype = pvr_volcanic_gpl_base_type_to_glsl(in->base_type);
      const nir_alu_type ntype = pvr_volcanic_gpl_base_type_to_nir(in->base_type);
      if (attr_present[loc]) {
         const enum pipe_format pfmt = vk_format_to_pipe_format(attr_fmts[loc]);
         if (pfmt == PIPE_FORMAT_NONE)
            return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
         nir_variable *ivar = nir_variable_create(
            b.shader, nir_var_shader_in, glsl_vector_type(gtype, in->comps), NULL);
         ivar->data.location = VERT_ATTRIB_GENERIC0 + loc;
         prolog_data.vs.attrib_formats[VERT_ATTRIB_GENERIC0 + loc] = pfmt;
         vals[loc] = nir_load_input(
            &b, in->comps, 32, nir_imm_int(&b, 0),
            .dest_type = ntype,
            .io_semantics = { .location = VERT_ATTRIB_GENERIC0 + loc, .num_slots = 1 });
      } else {
         nir_def *zero = (in->base_type == 0U) ? nir_imm_float(&b, 0.0f) : nir_imm_int(&b, 0);
         nir_def *one = (in->base_type == 0U) ? nir_imm_float(&b, 1.0f) : nir_imm_int(&b, 1);
         nir_def *comps_def[4] = { zero, zero, zero, one };
         vals[loc] = nir_vec(&b, comps_def, in->comps);
      }
   }

   for (uint32_t loc = 0U; loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; loc++) {
      if (!vals[loc])
         continue;
      const struct pvr_volcanic_gpl_vs_input *in = &pipeline->graphics.vs_gpl_inputs[loc];
      const enum glsl_base_type gtype = pvr_volcanic_gpl_base_type_to_glsl(in->base_type);
      const nir_alu_type ntype = pvr_volcanic_gpl_base_type_to_nir(in->base_type);
      nir_variable *ovar = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_vector_type(gtype, in->comps), NULL);
      ovar->data.location = VARYING_SLOT_VAR0 + loc;
      for (int c = (int)in->comps - 1; c >= 0; c--) {
         nir_store_output(
            &b, nir_channel(&b, vals[loc], (unsigned)c), nir_imm_int(&b, 0),
            .write_mask = 1U,
            .component = (unsigned)c,
            .src_type = ntype,
            .io_semantics = { .location = VARYING_SLOT_VAR0 + loc, .num_slots = 1 });
      }
      prolog_data.vs.varyings[VARYING_SLOT_VAR0 + loc] = (pco_range){
         .start = in->vi_start,
         .count = in->comps,
      };
   }

   pco_preprocess_nir(ctx, b.shader, &prolog_data);
   pco_lower_nir(ctx, b.shader, &prolog_data);
   pco_postprocess_nir(ctx, b.shader, &prolog_data);

   /* Determine exact packed dwords read by each unpacked attribute. */
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_input)
            continue;
         const unsigned loc = nir_intrinsic_io_semantics(intr).location;
         if (loc < VERT_ATTRIB_GENERIC0 ||
             loc >= VERT_ATTRIB_GENERIC0 + PVR_VOLCANIC_MAX_VERTEX_ATTRIBS)
            continue;
         const unsigned vk_loc = loc - VERT_ATTRIB_GENERIC0;
         const unsigned end_dw = nir_intrinsic_component(intr) + intr->def.num_components;
         packed_dwords[vk_loc] = MAX2(packed_dwords[vk_loc], (uint8_t)end_dw);
      }
   }

   for (uint32_t loc = 0U; loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; loc++) {
      const struct pvr_volcanic_gpl_vs_input *in = &pipeline->graphics.vs_gpl_inputs[loc];
      if (!in->used || !vals[loc])
         continue;
      if (attr_present[loc] && packed_dwords[loc] > 0U) {
         prolog_data.vs.attribs[VERT_ATTRIB_GENERIC0 + loc] = (pco_range){
            .start = in->vi_start,
            .count = packed_dwords[loc],
         };
      }
   }

   pco_shader *prolog_shader = pco_trans_nir(ctx, b.shader, &prolog_data, mem_ctx);
   if (!prolog_shader)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   pco_process_ir(ctx, prolog_shader);
   pco_encode_ir(ctx, prolog_shader);
   const uint32_t bin_size = pco_shader_binary_size(prolog_shader);
   const void *bin_data = pco_shader_binary_data(prolog_shader);
   if (pco_shader_encode_status(prolog_shader) != PCO_ENCODE_STATUS_OK ||
       !bin_size || !bin_data)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   const uint32_t prolog_temps = pco_shader_data(prolog_shader)->common.temps;
   uint8_t *copy = ralloc_size(mem_ctx, bin_size);
   if (!copy)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   memcpy(copy, bin_data, bin_size);
   *prolog_bin_out = copy;
   *prolog_size_out = bin_size;
   *prolog_temps_out = prolog_temps;

   for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
      const uint32_t loc = pipeline->graphics.vertex_attribs[a].location;
      if (loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS &&
          pipeline->graphics.vs_gpl_inputs[loc].used) {
         pipeline->graphics.vertex_attribs[a].vi_start =
            pipeline->graphics.vs_gpl_inputs[loc].vi_start;
         pipeline->graphics.vertex_attribs[a].vi_dwords = packed_dwords[loc];
      } else {
         pipeline->graphics.vertex_attribs[a].vi_start = 0U;
         pipeline->graphics.vertex_attribs[a].vi_dwords = 0U;
      }
   }

   if (cache) {
      const size_t total_size = sizeof(struct pvr_volcanic_gpl_prolog_cache_hdr) + bin_size;
      uint8_t *blob_buf = ralloc_size(mem_ctx, total_size);
      if (blob_buf) {
         struct pvr_volcanic_gpl_prolog_cache_hdr *hdr =
            (struct pvr_volcanic_gpl_prolog_cache_hdr *)blob_buf;
         memset(hdr, 0, sizeof(*hdr));
         hdr->magic = PVR_VOLCANIC_GPL_PROLOG_CACHE_MAGIC;
         hdr->version = PVR_VOLCANIC_CACHE_VERSION;
         hdr->binary_size = bin_size;
         hdr->usc_temps = prolog_temps;
         memcpy(hdr->packed_dwords, packed_dwords, sizeof(packed_dwords));
         memcpy(blob_buf + sizeof(*hdr), bin_data, bin_size);
         pvr_volcanic_cache_binary(device, cache, key, blob_buf, total_size);
      }
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_gpl_get_fs_epilogue(
   struct pvr_device *device,
   struct vk_pipeline_cache *cache,
   struct pvr_volcanic_pipeline *pipeline,
   void *mem_ctx,
   const uint8_t **epilog_bin_out,
   uint32_t *epilog_size_out,
   struct pvr_volcanic_gpl_epilog_cache_hdr *meta_out)
{
   *epilog_bin_out = NULL;
   *epilog_size_out = 0U;
   memset(meta_out, 0, sizeof(*meta_out));

   const uint32_t rt_count = MIN2(pipeline->graphics.color_attachment_count,
                                  PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
   const bool uses_blend_consts =
      pvr_volcanic_blend_opts_uses_consts(&pipeline->graphics.fout_blend_opts, rt_count);
   /* A body with its own ISP feedback already tests coverage. Never
    * append a second feedback instruction to the same fragment shader.
    */
   const bool need_a2c = pipeline->graphics.alpha_to_coverage &&
                         !pipeline->graphics.fs_uses_discard &&
                         !pipeline->graphics.fs_uses_depth_feedback;
   const bool has_fout =
      (pipeline->graphics.lib_flags &
       VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) != 0;
   const bool need_cwe = has_fout &&
                         (pipeline->graphics.dynamic_color_write_enable ||
                          pipeline->graphics.color_write_enables != 0xffU);
   const bool need_meta = need_a2c || pipeline->graphics.alpha_to_one || need_cwe;
   if (need_meta && !pipeline->graphics.fs_meta_count) {
      pipeline->graphics.fs_meta_start = pipeline->graphics.fs_usc_shareds++;
      pipeline->graphics.fs_meta_count = 1U;
   }
   const uint32_t fs_meta_sh_start = need_meta ? pipeline->graphics.fs_meta_start : 0U;
   const uint32_t shareds = pipeline->graphics.fs_usc_shareds;
   const uint32_t blend_const_sh_base = uses_blend_consts ? ALIGN_POT(shareds, 4U) : 0U;

   blake3_hash key;
   {
      struct mesa_blake3 bctx;
      _mesa_blake3_init(&bctx);
      uint32_t magic = PVR_VOLCANIC_GPL_EPILOG_CACHE_MAGIC;
      uint32_t version = PVR_VOLCANIC_CACHE_VERSION;
      uint64_t bvnc = pvr_get_packed_bvnc(&device->pdevice->dev_info);
      uint32_t kmeta[] = {
         pipeline->graphics.fs_gpl_output_mask,
         pipeline->graphics.fs_gpl_dual_src ? 1U : 0U,
         pipeline->graphics.fs_gpl_dual_src_comps,
         pipeline->graphics.fs_gpl_dual_src_type,
         (pipeline->graphics.fs_gpl_olchk_emitted ? 1U : 0U) |
            (pipeline->graphics.alpha_to_one ? 2U : 0U) |
            (need_a2c ? 4U : 0U) |
            (pipeline->graphics.fout_blend_opts.logicop_enable ? 8U : 0U) |
            (need_cwe ? 16U : 0U),
         (uint32_t)pipeline->graphics.fout_blend_opts.logicop_func,
         pipeline->graphics.fout_rasterization_samples,
         blend_const_sh_base,
         fs_meta_sh_start,
         shareds,
      };
      _mesa_blake3_update(&bctx, &magic, sizeof(magic));
      _mesa_blake3_update(&bctx, &version, sizeof(version));
      _mesa_blake3_update(&bctx, &bvnc, sizeof(bvnc));
      _mesa_blake3_update(&bctx, kmeta, sizeof(kmeta));
      _mesa_blake3_update(&bctx, pipeline->graphics.fs_gpl_output_comps,
                          sizeof(pipeline->graphics.fs_gpl_output_comps));
      _mesa_blake3_update(&bctx, pipeline->graphics.fs_gpl_output_types,
                          sizeof(pipeline->graphics.fs_gpl_output_types));
      _mesa_blake3_update(&bctx, &rt_count, sizeof(rt_count));
      _mesa_blake3_update(&bctx, pipeline->graphics.color_attachment_locations,
                          sizeof(pipeline->graphics.color_attachment_locations));
      for (uint32_t u = 0U; u < rt_count; u++) {
         const uint8_t loc_idx = pipeline->graphics.color_attachment_locations[u];
         const nir_lower_blend_rt *rt =
            loc_idx < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS
               ? &pipeline->graphics.fout_blend_opts.rt[loc_idx]
               : &pipeline->graphics.fout_blend_opts.rt[u];
         uint32_t rtw[9] = {
            (uint32_t)vk_format_to_pipe_format(pipeline->graphics.color_formats[u]),
            (uint32_t)rt->format,
            (uint32_t)rt->rgb.func,
            (uint32_t)rt->rgb.src_factor,
            (uint32_t)rt->rgb.dst_factor,
            (uint32_t)rt->alpha.func,
            (uint32_t)rt->alpha.src_factor,
            (uint32_t)rt->alpha.dst_factor,
            (uint32_t)rt->colormask,
         };
         _mesa_blake3_update(&bctx, rtw, sizeof(rtw));
      }
      if (pipeline->graphics.fs_tile_buffers_count > 0U) {
         const uint32_t tb_tag[3] = {
            3U,
            pipeline->graphics.fs_tile_buffers_start,
            pipeline->graphics.fs_tile_buffers_count,
         };
         _mesa_blake3_update(&bctx, tb_tag, sizeof(tb_tag));
      }
      if (pipeline->graphics.has_onchip_ia) {
         const uint32_t ia_tag[2] = {
            2U,
            pipeline->graphics.union_color_count,
         };
         _mesa_blake3_update(&bctx, ia_tag, sizeof(ia_tag));
         _mesa_blake3_update(&bctx, pipeline->graphics.union_color_formats,
                             sizeof(pipeline->graphics.union_color_formats));
         _mesa_blake3_update(&bctx, pipeline->graphics.color_to_union_slot,
                             sizeof(pipeline->graphics.color_to_union_slot));
         _mesa_blake3_update(&bctx, pipeline->graphics.ia_formats,
                             sizeof(pipeline->graphics.ia_formats));
         _mesa_blake3_update(&bctx, pipeline->graphics.input_to_union_slot,
                             sizeof(pipeline->graphics.input_to_union_slot));
      }
      _mesa_blake3_final(&bctx, key);
   }

   if (cache) {
      bool hit = false;
      struct vk_pipeline_cache_object *obj =
         pvr_volcanic_lookup_binary(device, cache, key, &hit);
      if (obj) {
         struct vk_raw_data_cache_object *raw =
            container_of(obj, struct vk_raw_data_cache_object, base);
         bool corrupt = true;
         if (raw->data_size >= sizeof(struct pvr_volcanic_gpl_epilog_cache_hdr)) {
            const struct pvr_volcanic_gpl_epilog_cache_hdr *hdr = raw->data;
            if (hdr->magic == PVR_VOLCANIC_GPL_EPILOG_CACHE_MAGIC &&
                hdr->version == PVR_VOLCANIC_CACHE_VERSION &&
                hdr->binary_size > 0U &&
                sizeof(*hdr) + hdr->binary_size == raw->data_size) {
               corrupt = false;
               uint8_t *copy = ralloc_size(mem_ctx, hdr->binary_size);
               if (copy) {
                  memcpy(copy, (const uint8_t *)(hdr + 1), hdr->binary_size);
                  *epilog_bin_out = copy;
                  *epilog_size_out = hdr->binary_size;
                  *meta_out = *hdr;
                  vk_pipeline_cache_object_unref(&device->vk, obj);
                  return VK_SUCCESS;
               }
            }
         }
         if (corrupt)
            vk_pipeline_cache_evict_object(cache, obj);
         vk_pipeline_cache_object_unref(&device->vk, obj);
      }
   }

   pco_ctx *ctx = device->pdevice->pco_ctx;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_gpl_fs_epilogue");
   ralloc_steal(mem_ctx, b.shader);

   pco_data epilog_data = {
      .fs = {
         .z_replicate = ~0u,
         .rasterization_samples = pipeline->graphics.fout_rasterization_samples
                                     ? pipeline->graphics.fout_rasterization_samples
                                     : 1U,
         .blend_opts = pipeline->graphics.fout_blend_opts,
         .gpl_epilogue = true,
         .meta_present = {
            .color_write_enable = need_cwe,
         },
         .uses = {
            .alpha_to_coverage = need_a2c,
            .alpha_to_one = pipeline->graphics.alpha_to_one,
            .color_only_discard = false,
         },
      },
      .common = {
         .shareds = uses_blend_consts ? blend_const_sh_base : shareds,
      },
      .volcanic = {
         .reserved_temps = pipeline->graphics.fs_gpl_abi_temps,
         .olchk_pre_emitted = pipeline->graphics.fs_gpl_olchk_emitted,
      },
   };
   if (need_meta)
      epilog_data.fs.meta = (pco_range){ .start = fs_meta_sh_start, .count = 1U };
   uint32_t mapped_loc_mask = 0U;
   for (uint32_t a = 0U; a < rt_count; a++) {
      const uint8_t loc_idx = pipeline->graphics.color_attachment_locations[a];
      if (loc_idx >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
         continue;
      mapped_loc_mask |= BITFIELD_BIT(loc_idx);
      const enum pipe_format pfmt =
         vk_format_to_pipe_format(pipeline->graphics.color_formats[a]);
      epilog_data.fs.output_formats[FRAG_RESULT_DATA0 + loc_idx] = pfmt;
      epilog_data.fs.blend_opts.rt[loc_idx].format = pfmt;
   }

   unsigned slot_idx = 0U;
   unsigned next_abi_temp = 0U;
   for (unsigned rt = 0U; rt < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; rt++) {
      if (!(pipeline->graphics.fs_gpl_output_mask & BITFIELD_BIT(rt)))
         continue;
      if (!(mapped_loc_mask & BITFIELD_BIT(rt))) {
         next_abi_temp += 4U;
         continue;
      }
      const uint8_t comps = CLAMP(pipeline->graphics.fs_gpl_output_comps[rt], 1U, 4U);
      const uint8_t btype = pipeline->graphics.fs_gpl_output_types[rt];
      const enum glsl_base_type gtype = pvr_volcanic_gpl_base_type_to_glsl(btype);
      const nir_alu_type ntype = pvr_volcanic_gpl_base_type_to_nir(btype);
      const gl_varying_slot in_loc = VARYING_SLOT_VAR0 + slot_idx++;
      nir_variable *ivar = nir_variable_create(
         b.shader, nir_var_shader_in, glsl_vector_type(gtype, comps), NULL);
      ivar->data.location = in_loc;
      epilog_data.fs.varyings[in_loc] = (pco_range){
         .start = next_abi_temp,
         .count = comps,
      };
      next_abi_temp += 4U;

      nir_def *loaded = nir_load_input(
         &b, comps, 32, nir_imm_int(&b, 0),
         .dest_type = ntype,
         .io_semantics = { .location = in_loc, .num_slots = 1 });
      nir_def *zero = (btype == 0U) ? nir_imm_float(&b, 0.0f) : nir_imm_int(&b, 0);
      nir_def *one = (btype == 0U) ? nir_imm_float(&b, 1.0f) : nir_imm_int(&b, 1);
      nir_def *vec4_c[4];
      for (unsigned c = 0U; c < 4U; c++)
         vec4_c[c] = (c < comps) ? nir_channel(&b, loaded, c) : (c == 3U ? one : zero);
      nir_def *color = nir_vec4(&b, vec4_c[0], vec4_c[1], vec4_c[2], vec4_c[3]);

      nir_variable *ovar = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_vector_type(gtype, 4), NULL);
      ovar->data.location = FRAG_RESULT_DATA0 + rt;
      ovar->data.index = 0U;
      nir_store_output(
         &b, color, nir_imm_int(&b, 0),
         .write_mask = 0xfU,
         .src_type = ntype,
         .io_semantics = { .location = FRAG_RESULT_DATA0 + rt, .num_slots = 1 });
   }

   if (pipeline->graphics.fs_gpl_dual_src && (mapped_loc_mask & BITFIELD_BIT(0))) {
      const uint8_t comps = CLAMP(pipeline->graphics.fs_gpl_dual_src_comps, 1U, 4U);
      const uint8_t btype = pipeline->graphics.fs_gpl_dual_src_type;
      const enum glsl_base_type gtype = pvr_volcanic_gpl_base_type_to_glsl(btype);
      const nir_alu_type ntype = pvr_volcanic_gpl_base_type_to_nir(btype);
      const gl_varying_slot in_loc = VARYING_SLOT_VAR0 + slot_idx++;
      nir_variable *ivar = nir_variable_create(
         b.shader, nir_var_shader_in, glsl_vector_type(gtype, comps), NULL);
      ivar->data.location = in_loc;
      epilog_data.fs.varyings[in_loc] = (pco_range){
         .start = next_abi_temp,
         .count = comps,
      };
      next_abi_temp += 4U;

      nir_def *loaded = nir_load_input(
         &b, comps, 32, nir_imm_int(&b, 0),
         .dest_type = ntype,
         .io_semantics = { .location = in_loc, .num_slots = 1 });
      nir_def *zero = (btype == 0U) ? nir_imm_float(&b, 0.0f) : nir_imm_int(&b, 0);
      nir_def *one = (btype == 0U) ? nir_imm_float(&b, 1.0f) : nir_imm_int(&b, 1);
      nir_def *vec4_c[4];
      for (unsigned c = 0U; c < 4U; c++)
         vec4_c[c] = (c < comps) ? nir_channel(&b, loaded, c) : (c == 3U ? one : zero);
      nir_def *color = nir_vec4(&b, vec4_c[0], vec4_c[1], vec4_c[2], vec4_c[3]);

      nir_variable *ovar = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_vector_type(gtype, 4), NULL);
      ovar->data.location = FRAG_RESULT_DATA0;
      ovar->data.index = 1U;
      nir_store_output(
         &b, color, nir_imm_int(&b, 0),
         .write_mask = 0xfU,
         .src_type = ntype,
         .io_semantics = {
            .location = FRAG_RESULT_DATA0,
            .num_slots = 1,
            .dual_source_blend_index = 1U,
         });
   }

   pco_preprocess_nir(ctx, b.shader, &epilog_data);
   pco_lower_nir(ctx, b.shader, &epilog_data);
   pco_postprocess_nir(ctx, b.shader, &epilog_data);

   struct pvr_volcanic_mrt_layout mrt;
   if (pipeline->graphics.has_onchip_ia) {
      const unsigned union_count = MIN2(pipeline->graphics.union_color_count,
                                        PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
      pvr_volcanic_alloc_mrt_layout(&device->pdevice->dev_info,
                                    pipeline->graphics.union_color_formats,
                                    union_count,
                                    &mrt);
   } else {
      pvr_volcanic_alloc_mrt_layout(&device->pdevice->dev_info,
                                    pipeline->graphics.color_formats,
                                    rt_count,
                                    &mrt);
   }

   for (unsigned a = 0U; a < rt_count; a++) {
      const int8_t slot = pipeline->graphics.has_onchip_ia
                             ? pipeline->graphics.color_to_union_slot[a]
                             : (int8_t)a;
      if (slot < 0 || (unsigned)slot >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
         continue;
      const struct pvr_volcanic_mrt_rt *rt_loc = &mrt.rts[slot];
      const uint8_t loc_idx = pipeline->graphics.color_attachment_locations[a];
      if (loc_idx >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
         continue;
      gl_frag_result loc = FRAG_RESULT_DATA0 + loc_idx;
      nir_variable *var = NULL;
      nir_foreach_shader_out_variable (candidate, b.shader) {
         if (candidate->data.location == loc && candidate->data.index == 0U) {
            var = candidate;
            break;
         }
      }
      if (!var)
         var = nir_find_variable_with_location(b.shader, nir_var_shader_out, loc);
      if (!var)
         continue;
      const unsigned dwords = glsl_get_components(var->type);
      if (rt_loc->in_tile_buffer) {
         epilog_data.fs.num_tile_buffers =
            MAX2(epilog_data.fs.num_tile_buffers, (unsigned)rt_loc->pout_or_tb + 1U);
         epilog_data.fs.output_tile_buffers |= BITFIELD_BIT(loc_idx);
         epilog_data.fs.outputs[loc] = (pco_range){
            .start = rt_loc->pout_or_tb,
            .offset = rt_loc->offset_dw,
            .count = dwords,
         };
      } else {
         epilog_data.fs.outputs[loc] = (pco_range){
            .start = rt_loc->pout_or_tb,
            .count = dwords,
         };
      }
   }
   if (epilog_data.fs.num_tile_buffers > 0U &&
       (pipeline->graphics.fs_tile_buffers_count / 2U) >=
          epilog_data.fs.num_tile_buffers) {
      const unsigned saved_tb = epilog_data.fs.num_tile_buffers;
      epilog_data.fs.tile_buffers = (pco_range){
         .start = pipeline->graphics.fs_tile_buffers_start,
         .count = pipeline->graphics.fs_tile_buffers_count,
         .stride = 2U,
      };
      epilog_data.fs.num_tile_buffers = 0U;
      pvr_volcanic_alloc_shader_constants(&epilog_data, MESA_SHADER_FRAGMENT);
      epilog_data.fs.num_tile_buffers = saved_tb;
   } else {
      pvr_volcanic_alloc_shader_constants(&epilog_data, MESA_SHADER_FRAGMENT);
   }

   pco_shader *epilog_shader = pco_trans_nir(ctx, b.shader, &epilog_data, mem_ctx);
   if (!epilog_shader)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   pco_process_ir(ctx, epilog_shader);
   pco_encode_ir(ctx, epilog_shader);
   const uint32_t bin_size = pco_shader_binary_size(epilog_shader);
   const void *bin_data = pco_shader_binary_data(epilog_shader);
   if (pco_shader_encode_status(epilog_shader) != PCO_ENCODE_STATUS_OK ||
       !bin_size || !bin_data)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   const pco_data *sdata = pco_shader_data(epilog_shader);
   uint8_t *copy = ralloc_size(mem_ctx, bin_size);
   if (!copy)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   memcpy(copy, bin_data, bin_size);
   *epilog_bin_out = copy;
   *epilog_size_out = bin_size;

   meta_out->magic = PVR_VOLCANIC_GPL_EPILOG_CACHE_MAGIC;
   meta_out->version = PVR_VOLCANIC_CACHE_VERSION;
   meta_out->binary_size = bin_size;
   meta_out->usc_temps = sdata->common.temps;
   meta_out->usc_shareds = sdata->common.shareds;
   meta_out->blend_consts_start = sdata->fs.blend_consts.start;
   meta_out->blend_consts_count = sdata->fs.blend_consts.count;
   meta_out->tile_buffers_start = sdata->fs.tile_buffers.start;
   meta_out->tile_buffers_count = sdata->fs.tile_buffers.count;
   meta_out->blend_consts_needed = sdata->fs.blend_consts_needed;
   meta_out->uses_fbfetch = sdata->fs.uses.fbfetch;
   meta_out->fs_color_write_mask =
      pvr_volcanic_map_color_write_mask(
         pipeline, pvr_volcanic_fs_color_output_mask(b.shader));

   if (cache) {
      const size_t total_size = sizeof(*meta_out) + bin_size;
      uint8_t *blob_buf = ralloc_size(mem_ctx, total_size);
      if (blob_buf) {
         memcpy(blob_buf, meta_out, sizeof(*meta_out));
         memcpy(blob_buf + sizeof(*meta_out), bin_data, bin_size);
         pvr_volcanic_cache_binary(device, cache, key, blob_buf, total_size);
      }
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_gpl_upload_coeff_pds(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline)
{
   if (!pipeline->graphics.fs_usc_coeffs)
      return VK_SUCCESS;

   struct pvr_volcanic_coeff_pds_mapped_info info = {
      .emit_z = pipeline->graphics.fs_uses_z,
      .emit_w = pipeline->graphics.fs_uses_w,
      .emit_prim_id = pipeline->graphics.generate_prim_id,
   };
   const uint32_t vs_base = 1U + (info.emit_z ? 1U : 0U);

   for (uint32_t i = 0U; i < pipeline->graphics.fs_gpl_input_count; i++) {
      const struct pvr_volcanic_gpl_fs_input *fin = &pipeline->graphics.fs_gpl_inputs[i];
      for (uint32_t j = 0U; j < pipeline->graphics.vs_gpl_output_count; j++) {
         const struct pvr_volcanic_gpl_vs_output *vout = &pipeline->graphics.vs_gpl_outputs[j];
         if (vout->slot != fin->slot)
            continue;
         if (info.entry_count < ARRAY_SIZE(info.entries)) {
            info.entries[info.entry_count++] = (struct pvr_volcanic_coeff_map_entry){
               .dest_cf_set = (uint16_t)(fin->cf_start / 3U),
               .src_slot = (uint16_t)(vs_base + vout->vtxout_off),
               .count = (uint8_t)MIN2(fin->comps, vout->comps),
               .persp = (fin->interp == INTERP_MODE_SMOOTH),
               .flat = (fin->interp == INTERP_MODE_FLAT),
            };
         }
         break;
      }
   }

   if (pipeline->graphics.fs_gpl_uses_clip_xy &&
       pipeline->graphics.vs_gpl_has_clip_xy &&
       info.entry_count < ARRAY_SIZE(info.entries)) {
      info.entries[info.entry_count++] = (struct pvr_volcanic_coeff_map_entry){
         .dest_cf_set = (uint16_t)(pipeline->graphics.fs_gpl_clip_xy_cf / 3U),
         .src_slot = (uint16_t)(vs_base + pipeline->graphics.vs_gpl_clip_xy_off),
         .count = 2U,
         .persp = true,
         .flat = false,
      };
   }

   if (!info.emit_z && !info.emit_w && !info.emit_prim_id && info.entry_count == 0U)
      return VK_SUCCESS;

   return pvr_volcanic_upload_coeff_programs(device, pipeline, NULL, &info);
}

static VkResult pvr_volcanic_gpl_serialize_stage_nir(
   struct pvr_device *device,
   VkPipelineCreateFlags2KHR flags,
   const VkGraphicsPipelineCreateInfo *info,
   const VkPipelineShaderStageCreateInfo *stage_info,
   const VkAllocationCallbacks *allocator,
   void *mem_ctx,
   uint8_t **blob_out,
   size_t *size_out,
   bool *robust_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   nir_shader *nir = NULL;
   const bool stage_robust = pvr_volcanic_pipeline_robust_buffer_access(
      device, info ? info->pNext : NULL, stage_info->pNext);
   VkResult res = vk_pipeline_shader_stage_to_nir(&device->vk,
                                                  flags,
                                                  stage_info,
                                                  pco_ctx_spirv_options(ctx),
                                                  pco_ctx_nir_options(ctx),
                                                  mem_ctx,
                                                  &nir);
   if (res != VK_SUCCESS || !nir)
      return res != VK_SUCCESS ? res : vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   struct blob b;
   blob_init(&b);
   nir_serialize(&b, nir, false);
   if (b.out_of_memory) {
      blob_finish(&b);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   res = pvr_volcanic_gpl_copy_blob(device, allocator, b.data, b.size,
                                    blob_out, size_out);
   blob_finish(&b);
   if (res == VK_SUCCESS)
      *robust_out = stage_robust;
   return res;
}

static VkResult pvr_volcanic_gpl_finish_fast_link_fs(
   struct pvr_device *device,
   struct vk_pipeline_cache *cache,
   struct pvr_volcanic_pipeline *pipeline,
   const VkAllocationCallbacks *allocator,
   void *mem_ctx)
{
   if (pipeline->graphics.rasterizer_discard ||
       !(pipeline->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT))
      return VK_SUCCESS;

   if (!pipeline->graphics.fs_binary_copy || !pipeline->graphics.fs_binary_size)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   const uint32_t slc_align = pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   if (pipeline->graphics.fs_gpl_decoupled && pipeline->graphics.fs_gpl_has_outputs) {
      const uint8_t *epilog_bin = NULL;
      uint32_t epilog_size = 0U;
      struct pvr_volcanic_gpl_epilog_cache_hdr ep_meta;
      VkResult res = pvr_volcanic_gpl_get_fs_epilogue(
         device, cache, pipeline, mem_ctx, &epilog_bin, &epilog_size, &ep_meta);
      if (res != VK_SUCCESS)
         return res;

      pipeline->graphics.fs_uses_discard |= pipeline->graphics.alpha_to_coverage;

      const uint32_t linked_sz = pipeline->graphics.fs_binary_size + epilog_size;
      uint8_t *linked_bin = vk_alloc2(&device->vk.alloc, allocator, linked_sz, 8,
                                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!linked_bin)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      memcpy(linked_bin, pipeline->graphics.fs_binary_copy,
             pipeline->graphics.fs_binary_size);
      memcpy(linked_bin + pipeline->graphics.fs_binary_size, epilog_bin, epilog_size);
      vk_free2(&device->vk.alloc, allocator, pipeline->graphics.fs_binary_copy);
      pipeline->graphics.fs_binary_copy = linked_bin;
      pipeline->graphics.fs_binary_size = linked_sz;
      pipeline->graphics.fs_usc_temps =
         MAX2(pipeline->graphics.fs_usc_temps, ep_meta.usc_temps);
      pipeline->graphics.fs_usc_shareds =
         MAX2(pipeline->graphics.fs_usc_shareds, ep_meta.usc_shareds);
      pipeline->graphics.fs_blend_consts_start = ep_meta.blend_consts_start;
      pipeline->graphics.fs_blend_consts_count = ep_meta.blend_consts_count;
      if (ep_meta.tile_buffers_count > 0U) {
         pipeline->graphics.fs_tile_buffers_start = ep_meta.tile_buffers_start;
         pipeline->graphics.fs_tile_buffers_count = ep_meta.tile_buffers_count;
      }
      pipeline->graphics.fs_blend_consts_needed = ep_meta.blend_consts_needed;
      pipeline->graphics.fs_color_write_mask = ep_meta.fs_color_write_mask;
      pipeline->graphics.is_translucent |= ep_meta.uses_fbfetch;
      pipeline->graphics.fs_uncond_color_mask =
         ep_meta.uses_fbfetch
            ? 0U
            : pvr_volcanic_finish_fs_uncond_color_mask(
                 pipeline, pipeline->graphics.fs_uncond_comp_masks);
   }

   VkResult res = pvr_gpu_upload_usc(device,
                                     pipeline->graphics.fs_binary_copy,
                                     pipeline->graphics.fs_binary_size,
                                     slc_align,
                                     &pipeline->graphics.fs_shader_bo);
   if (res != VK_SUCCESS)
      return res;

   const uint16_t samples = pipeline->graphics.fout_rasterization_samples
                               ? pipeline->graphics.fout_rasterization_samples
                               : 1U;
   const bool sample_rate =
      (pipeline->graphics.fs_sample_rate || pipeline->graphics.sample_shading_enable ||
       pipeline->graphics.alpha_to_coverage) && samples > 1U;
   if (!pvr_volcanic_fs_coeff_common_fits(pipeline->graphics.fs_usc_coeffs,
                                          sample_rate, samples))
      return vk_errorf(device,
                       VK_ERROR_FEATURE_NOT_PRESENT,
                       "sample-rate fragment coefficients exceed the per-pixel "
                       "common-store allocation (coeffs=%u dwords samples=%u)",
                       pipeline->graphics.fs_usc_coeffs, samples);
   pipeline->graphics.fs_sample_rate = sample_rate;
   res = pvr_volcanic_upload_fragment_pds(device, pipeline, sample_rate, samples);
   if (res != VK_SUCCESS)
      return res;
   return pvr_volcanic_gpl_upload_coeff_pds(device, pipeline);
}

static void
pvr_volcanic_gpl_depth_lto_cache_key(struct pvr_device *device,
                                     const struct pvr_volcanic_pipeline *pipeline,
                                     blake3_hash key_out)
{
   struct vk_pipeline_layout *vs_layout =
      pipeline->graphics.vs_layout ? pipeline->graphics.vs_layout : pipeline->layout;
   uint32_t magic = PVR_VOLCANIC_GPL_DEPTH_LTO_CACHE_MAGIC;
   uint32_t version = PVR_VOLCANIC_CACHE_VERSION;
   uint64_t bvnc = pvr_get_packed_bvnc(&device->pdevice->dev_info);
   uint8_t robust_u8 = pipeline->graphics.lto_vs_robust ? 1U : 0U;
   uint8_t allow_psiz_u8 = pvr_volcanic_pipeline_allow_psiz(pipeline) ? 1U : 0U;
   uint8_t elide_tao_u8 = pco_volcanic_elide_array_tao() ? 1U : 0U;
   uint64_t nir_size = (uint64_t)pipeline->graphics.lto_vs_nir_size;
   uint32_t attrib_fmts[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS] = { 0 };

   for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
      const uint32_t loc = pipeline->graphics.vertex_attribs[a].location;
      if (loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS) {
         attrib_fmts[loc] = (uint32_t)vk_format_to_pipe_format(
            pipeline->graphics.vertex_attribs[a].format);
      }
   }

   struct mesa_blake3 bctx;
   _mesa_blake3_init(&bctx);
   _mesa_blake3_update(&bctx, &magic, sizeof(magic));
   _mesa_blake3_update(&bctx, &version, sizeof(version));
   _mesa_blake3_update(&bctx, &bvnc, sizeof(bvnc));
   _mesa_blake3_update(&bctx, &robust_u8, sizeof(robust_u8));
   _mesa_blake3_update(&bctx, &allow_psiz_u8, sizeof(allow_psiz_u8));
   _mesa_blake3_update(&bctx, &elide_tao_u8, sizeof(elide_tao_u8));
   _mesa_blake3_update(&bctx, &nir_size, sizeof(nir_size));
   _mesa_blake3_update(&bctx, pipeline->graphics.lto_vs_nir_blob,
                       pipeline->graphics.lto_vs_nir_size);
   pvr_volcanic_hash_pipeline_layout(&bctx, vs_layout);
   _mesa_blake3_update(&bctx, attrib_fmts, sizeof(attrib_fmts));
   _mesa_blake3_final(&bctx, key_out);
}

static VkResult
pvr_volcanic_gpl_lookup_depth_lto(struct pvr_device *device,
                                  struct vk_pipeline_cache *cache,
                                  bool has_app_cache,
                                  struct pvr_volcanic_pipeline *pipeline,
                                  const VkAllocationCallbacks *allocator,
                                  const blake3_hash key,
                                  bool *cache_hit_out,
                                  bool *hit_app_cache_out)
{
   *cache_hit_out = false;
   bool raw_hit = false;
   struct vk_pipeline_cache_object *obj =
      pvr_volcanic_lookup_binary(device, cache, key, &raw_hit);
   if (!obj)
      return VK_SUCCESS;

   struct vk_raw_data_cache_object *raw =
      container_of(obj, struct vk_raw_data_cache_object, base);
   if (raw->data_size < sizeof(struct pvr_volcanic_gpl_depth_lto_cache_hdr)) {
      vk_pipeline_cache_evict_object(cache, obj);
      vk_pipeline_cache_object_unref(&device->vk, obj);
      return VK_SUCCESS;
   }

   const struct pvr_volcanic_gpl_depth_lto_cache_hdr *hdr = raw->data;
   if (hdr->base.magic != PVR_VOLCANIC_GPL_DEPTH_LTO_CACHE_MAGIC ||
       hdr->base.version != PVR_VOLCANIC_CACHE_VERSION ||
       hdr->base.binary_size == 0U ||
       hdr->base.vs_usc_vtxins > 128U ||
       !pvr_volcanic_valid_const_pool(hdr->base.vs_const_pool_sh_start,
                                      hdr->base.vs_const_pool_count,
                                      hdr->base.vs_usc_shareds) ||
       raw->data_size - sizeof(*hdr) != hdr->base.binary_size) {
      vk_pipeline_cache_evict_object(cache, obj);
      vk_pipeline_cache_object_unref(&device->vk, obj);
      return VK_SUCCESS;
   }

   const uint8_t *bin = (const uint8_t *)(hdr + 1);
   uint8_t *new_bin = NULL;
   size_t out_sz = 0U;
   VkResult res = pvr_volcanic_gpl_copy_blob(
      device, allocator, bin, hdr->base.binary_size, &new_bin, &out_sz);
   if (res != VK_SUCCESS) {
      vk_pipeline_cache_object_unref(&device->vk, obj);
      return res;
   }

   const uint32_t slc_align = pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_suballoc_bo *new_bo = NULL;
   res = pvr_gpu_upload_usc(device, new_bin, (uint32_t)out_sz, slc_align, &new_bo);
   if (res != VK_SUCCESS) {
      vk_free2(&device->vk.alloc, allocator, new_bin);
      vk_pipeline_cache_object_unref(&device->vk, obj);
      return res;
   }

   vk_free2(&device->vk.alloc, allocator, pipeline->graphics.vs_binary_copy);
   pvr_bo_suballoc_free(pipeline->graphics.vs_shader_bo);
   pipeline->graphics.vs_binary_copy = new_bin;
   pipeline->graphics.vs_binary_size = (uint32_t)out_sz;
   pipeline->graphics.vs_shader_bo = new_bo;
   pipeline->graphics.stage_mask |= VK_SHADER_STAGE_VERTEX_BIT;

   pvr_volcanic_gpl_apply_vs_cache_hdr(pipeline, &hdr->base);
   pipeline->graphics.vs_subgroup_size =
      hdr->vs_subgroup_size ? hdr->vs_subgroup_size : pipeline->target_info.subgroup_size;
   for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
      const uint32_t vk_loc = pipeline->graphics.vertex_attribs[a].location;
      if (vk_loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS) {
         pipeline->graphics.vertex_attribs[a].vi_start =
            hdr->vs_attrib_vi_start[vk_loc];
         pipeline->graphics.vertex_attribs[a].vi_dwords =
            hdr->vs_attrib_vi_dwords[vk_loc];
      } else {
         pipeline->graphics.vertex_attribs[a].vi_start = 0U;
         pipeline->graphics.vertex_attribs[a].vi_dwords = 0U;
      }
   }

   res = pvr_volcanic_upload_vertex_pds_from_info(
      device, pipeline, &hdr->base.vertex_pds_info);
   vk_pipeline_cache_object_unref(&device->vk, obj);
   if (res == VK_SUCCESS) {
      *cache_hit_out = true;
      if (hit_app_cache_out)
         *hit_app_cache_out = has_app_cache && raw_hit;
   }
   return res;
}

static void
pvr_volcanic_gpl_store_depth_lto(struct pvr_device *device,
                                 struct vk_pipeline_cache *cache,
                                 const struct pvr_volcanic_pipeline *pipeline,
                                 const blake3_hash key,
                                 void *mem_ctx)
{
   if (!pipeline->graphics.vs_binary_copy || !pipeline->graphics.vs_binary_size ||
       pipeline->graphics.vs_sg_shmem_count)
      return;

   const size_t total_size =
      sizeof(struct pvr_volcanic_gpl_depth_lto_cache_hdr) +
      pipeline->graphics.vs_binary_size;
   uint8_t *blob_buf = ralloc_size(mem_ctx, total_size);
   if (!blob_buf)
      return;

   struct pvr_volcanic_gpl_depth_lto_cache_hdr *hdr =
      (struct pvr_volcanic_gpl_depth_lto_cache_hdr *)blob_buf;
   memset(hdr, 0, sizeof(*hdr));
   pvr_volcanic_gpl_fill_vs_cache_hdr(PVR_VOLCANIC_GPL_DEPTH_LTO_CACHE_MAGIC,
                                      pipeline, pipeline->graphics.vs_binary_size,
                                      pipeline->graphics.storage_image_used,
                                      pipeline->graphics.storage_image_writable,
                                      pipeline->graphics.storage_image_unknown,
                                      &hdr->base);
   hdr->base.vertex_pds_info.usc_exec_offset = PVR_DEV_ADDR(0U);
   hdr->vs_subgroup_size = pipeline->graphics.vs_subgroup_size;
   for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
      const uint32_t vk_loc = pipeline->graphics.vertex_attribs[a].location;
      if (vk_loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS) {
         hdr->vs_attrib_vi_start[vk_loc] =
            pipeline->graphics.vertex_attribs[a].vi_start;
         hdr->vs_attrib_vi_dwords[vk_loc] =
            pipeline->graphics.vertex_attribs[a].vi_dwords;
      }
   }
   memcpy(blob_buf + sizeof(*hdr), pipeline->graphics.vs_binary_copy,
          pipeline->graphics.vs_binary_size);
   pvr_volcanic_cache_binary(device, cache, key, blob_buf, total_size);
}

static VkResult pvr_volcanic_gpl_link_lto(
   struct pvr_device *device,
   struct vk_pipeline_cache *cache,
   struct pvr_volcanic_pipeline *pipeline,
   const VkAllocationCallbacks *allocator,
   void *mem_ctx)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   struct vk_pipeline_layout *vs_layout =
      pipeline->graphics.vs_layout ? pipeline->graphics.vs_layout : pipeline->layout;
   struct vk_pipeline_layout *fs_layout =
      pipeline->graphics.fs_layout ? pipeline->graphics.fs_layout : pipeline->layout;
   if (!pipeline->layout && vs_layout)
      pipeline->layout = vk_pipeline_layout_ref(vs_layout);

   nir_shader *vs_nir = NULL;
   nir_shader *tcs_nir = NULL;
   nir_shader *tes_nir = NULL;
   nir_shader *gs_nir = NULL;
   nir_shader *fs_nir = NULL;
   if (pipeline->graphics.lto_vs_nir_blob && pipeline->graphics.lto_vs_nir_size) {
      struct blob_reader r;
      blob_reader_init(&r, pipeline->graphics.lto_vs_nir_blob,
                       pipeline->graphics.lto_vs_nir_size);
      vs_nir = nir_deserialize(mem_ctx, pco_ctx_nir_options(ctx), &r);
      if (!vs_nir)
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }
   if (pipeline->graphics.lto_tcs_nir_blob && pipeline->graphics.lto_tcs_nir_size) {
      struct blob_reader r;
      blob_reader_init(&r, pipeline->graphics.lto_tcs_nir_blob,
                       pipeline->graphics.lto_tcs_nir_size);
      tcs_nir = nir_deserialize(mem_ctx, pco_ctx_nir_options(ctx), &r);
      if (!tcs_nir)
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }
   if (pipeline->graphics.lto_tes_nir_blob && pipeline->graphics.lto_tes_nir_size) {
      struct blob_reader r;
      blob_reader_init(&r, pipeline->graphics.lto_tes_nir_blob,
                       pipeline->graphics.lto_tes_nir_size);
      tes_nir = nir_deserialize(mem_ctx, pco_ctx_nir_options(ctx), &r);
      if (!tes_nir)
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }
   if (pipeline->graphics.lto_gs_nir_blob && pipeline->graphics.lto_gs_nir_size) {
      struct blob_reader r;
      blob_reader_init(&r, pipeline->graphics.lto_gs_nir_blob,
                       pipeline->graphics.lto_gs_nir_size);
      gs_nir = nir_deserialize(mem_ctx, pco_ctx_nir_options(ctx), &r);
      if (!gs_nir)
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }
   if (!pipeline->graphics.rasterizer_discard &&
       pipeline->graphics.lto_fs_nir_blob && pipeline->graphics.lto_fs_nir_size) {
      struct blob_reader r;
      blob_reader_init(&r, pipeline->graphics.lto_fs_nir_blob,
                       pipeline->graphics.lto_fs_nir_size);
      fs_nir = nir_deserialize(mem_ctx, pco_ctx_nir_options(ctx), &r);
      if (!fs_nir)
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   }

   pco_data vs_data = {
      .common = { .robust_buffer_access = pipeline->graphics.lto_vs_robust },
   };
   const bool has_fout =
      (pipeline->graphics.lib_flags &
       VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) != 0;
   const bool need_cwe = has_fout &&
                         (pipeline->graphics.dynamic_color_write_enable ||
                          pipeline->graphics.color_write_enables != 0xffU);
   pco_data fs_data = {
      .common = { .robust_buffer_access = pipeline->graphics.lto_fs_robust },
      .fs = {
         .z_replicate = ~0u,
         .rasterization_samples = pipeline->graphics.fout_rasterization_samples
                                     ? pipeline->graphics.fout_rasterization_samples
                                     : 1U,
         .blend_opts = pipeline->graphics.fout_blend_opts,
         .meta_present = {
            .color_write_enable = need_cwe,
         },
         .uses = {
            .sample_shading = pipeline->graphics.sample_shading_enable,
            .alpha_to_coverage = pipeline->graphics.alpha_to_coverage,
            .alpha_to_one = pipeline->graphics.alpha_to_one,
         },
      },
   };
   const uint32_t rt_count = MIN2(pipeline->graphics.color_attachment_count,
                                  PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
   for (uint32_t u = 0U; u < rt_count; u++) {
      const enum pipe_format pfmt =
         vk_format_to_pipe_format(pipeline->graphics.color_formats[u]);
      fs_data.fs.output_formats[FRAG_RESULT_DATA0 + u] = pfmt;
      fs_data.fs.blend_opts.rt[u].format = pfmt;
   }
   const pco_data lto_fs_data_init = fs_data;
   const bool lto_has_aux = tcs_nir || tes_nir || gs_nir;

   if (fs_nir) {
      pco_preprocess_nir(ctx, fs_nir, &fs_data);
      pvr_volcanic_scan_graphics_storage(pipeline, fs_nir, fs_layout);
      VkResult res =
         pvr_volcanic_init_descriptors(device, &fs_data, fs_nir, fs_layout, mem_ctx);
      if (res != VK_SUCCESS)
         return res;
   }

   if (vs_nir && (tcs_nir || tes_nir)) {
      if (!tcs_nir || !tes_nir)
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
      const nir_shader *pre_rast_nirs[4] = { vs_nir, tcs_nir, tes_nir, gs_nir };
      pvr_volcanic_gather_pre_rast_hazard_info(
         pipeline, pre_rast_nirs, ARRAY_SIZE(pre_rast_nirs), vs_layout);
      pipeline->graphics.tcs_subgroup_size =
         tcs_nir->info.api_subgroup_size ? tcs_nir->info.api_subgroup_size
                                         : pipeline->target_info.subgroup_size;
      pipeline->graphics.tes_subgroup_size =
         tes_nir->info.api_subgroup_size ? tes_nir->info.api_subgroup_size
                                         : pipeline->target_info.subgroup_size;
      if (gs_nir) {
         pipeline->graphics.gs_subgroup_size =
            gs_nir->info.api_subgroup_size ? gs_nir->info.api_subgroup_size
                                           : pipeline->target_info.subgroup_size;
      }
      nir_shader *post_tess_vs = NULL;
      pco_data post_tess_vs_data = { 0 };
      VkResult res = pvr_volcanic_build_tess_shaders(
         device, pipeline, NULL, vs_nir, tcs_nir, tes_nir, gs_nir, fs_nir,
         pipeline->graphics.lto_vs_robust, pipeline->graphics.lto_tcs_robust,
         pipeline->graphics.lto_tes_robust, pipeline->graphics.lto_gs_robust,
         allocator, mem_ctx, &post_tess_vs, &post_tess_vs_data);
      if (res != VK_SUCCESS)
         return res;
      vs_nir = post_tess_vs;
      vs_data = post_tess_vs_data;
      pco_preprocess_nir(ctx, vs_nir, &vs_data);
      pvr_volcanic_scan_graphics_storage(pipeline, vs_nir, vs_layout);
      if (tcs_nir)
         pvr_volcanic_scan_graphics_storage(pipeline, tcs_nir, vs_layout);
      if (tes_nir)
         pvr_volcanic_scan_graphics_storage(pipeline, tes_nir, vs_layout);
      if (gs_nir)
         pvr_volcanic_scan_graphics_storage(pipeline, gs_nir, vs_layout);
      res = pvr_volcanic_lower_xfb(vs_nir, &vs_data, pipeline);
      if (res != VK_SUCCESS)
         return res;
      res = pvr_volcanic_init_descriptors(device, &vs_data, vs_nir, vs_layout, mem_ctx);
      if (res != VK_SUCCESS)
         return res;
      pipeline->graphics.vs_nir_instr_count = pvr_volcanic_count_nir_instrs(vs_nir);
   } else if (vs_nir && gs_nir) {
      const nir_shader *pre_rast_nirs[2] = { vs_nir, gs_nir };
      pvr_volcanic_gather_pre_rast_hazard_info(
         pipeline, pre_rast_nirs, ARRAY_SIZE(pre_rast_nirs), vs_layout);
      pipeline->graphics.gs_subgroup_size =
         gs_nir->info.api_subgroup_size ? gs_nir->info.api_subgroup_size
                                        : pipeline->target_info.subgroup_size;
      nir_shader *post_gs_vs = NULL;
      pco_data post_gs_vs_data = { 0 };
      VkResult res = pvr_volcanic_build_gs_shaders(
         device, pipeline, NULL, vs_nir, gs_nir, fs_nir,
         pipeline->graphics.lto_vs_robust, pipeline->graphics.lto_gs_robust,
         allocator, mem_ctx, &post_gs_vs, &post_gs_vs_data);
      if (res != VK_SUCCESS)
         return res;
      vs_nir = post_gs_vs;
      vs_data = post_gs_vs_data;
      pco_preprocess_nir(ctx, vs_nir, &vs_data);
      pvr_volcanic_scan_graphics_storage(pipeline, vs_nir, vs_layout);
      pvr_volcanic_scan_graphics_storage(pipeline, gs_nir, vs_layout);
      res = pvr_volcanic_lower_xfb(vs_nir, &vs_data, pipeline);
      if (res != VK_SUCCESS)
         return res;
      res = pvr_volcanic_init_descriptors(device, &vs_data, vs_nir, vs_layout, mem_ctx);
      if (res != VK_SUCCESS)
         return res;
      pipeline->graphics.vs_nir_instr_count = pvr_volcanic_count_nir_instrs(vs_nir);
   } else if (vs_nir) {
      pco_preprocess_nir(ctx, vs_nir, &vs_data);
      pvr_volcanic_scan_graphics_storage(pipeline, vs_nir, vs_layout);
      VkResult res = pvr_volcanic_lower_xfb(vs_nir, &vs_data, pipeline);
      if (res != VK_SUCCESS)
         return res;
      res = pvr_volcanic_init_descriptors(device, &vs_data, vs_nir, vs_layout, mem_ctx);
      if (res != VK_SUCCESS)
         return res;
      for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
         const uint32_t loc = pipeline->graphics.vertex_attribs[a].location;
         if (loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS) {
            vs_data.vs.attrib_formats[VERT_ATTRIB_GENERIC0 + loc] =
               vk_format_to_pipe_format(pipeline->graphics.vertex_attribs[a].format);
         }
      }
   }
   const bool static_rast_discard =
      pipeline->graphics.rasterizer_discard &&
      !BITSET_TEST(pipeline->graphics.dynamic_states,
                   MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE);
   const bool depth_only =
      !fs_nir &&
      (static_rast_discard ||
       !(pipeline->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT));
   const bool allow_psiz = pvr_volcanic_pipeline_allow_psiz(pipeline);
   if (vs_nir && fs_nir) {
      pco_link_nir(ctx, vs_nir, fs_nir, &vs_data, &fs_data);
      PVR_DIAG_COMPILE_PHASE(PCO_COMPILE_PHASE_NIR_LINK);
      PVR_DIAG_COMPILE_SUBSTEP(19U);
      pco_rev_link_nir(ctx, vs_nir, fs_nir);
   } else if (vs_nir && depth_only && !pipeline->graphics.has_xfb) {
      if (pvr_volcanic_strip_depth_only_vs_outputs(ctx, vs_nir, &vs_data, allow_psiz)) {
         memset(vs_data.common.desc_sets, 0, sizeof(vs_data.common.desc_sets));
         VkResult res =
            pvr_volcanic_init_descriptors(device, &vs_data, vs_nir, vs_layout, mem_ctx);
         if (res != VK_SUCCESS)
            return res;
         pipeline->graphics.vs_nir_instr_count =
            pvr_volcanic_count_nir_instrs(vs_nir);
      }
   }
   bool fs_has_pre_lower = false;
   struct pvr_volcanic_pre_pp_src fs_pre_lower_src = { 0 };
   pco_data fs_pre_data = { 0 };
   unsigned fs_clip_xy_loc = ~0U;
   const uint32_t fs_vp_start = pipeline->graphics.fs_fragcoord_vp_start;
   const uint32_t fs_vp_count = pipeline->graphics.fs_fragcoord_vp_count;
   if (fs_nir && pvr_volcanic_draw_desc_promoted(&fs_data)) {
      fs_has_pre_lower = true;
      if (lto_has_aux && !fs_nir->info.internal) {
         fs_pre_lower_src.cloned_nir = nir_shader_clone(mem_ctx, fs_nir);
         if (!fs_pre_lower_src.cloned_nir)
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else {
         fs_pre_lower_src = (struct pvr_volcanic_pre_pp_src){
            .rebuild = pvr_volcanic_rebuild_linked_pre_pp,
            .device = device,
            .ctx = ctx,
            .pipeline = pipeline,
            .vs_layout = vs_layout,
            .fs_layout = fs_layout,
            .vs_blob = pipeline->graphics.lto_vs_nir_blob,
            .vs_blob_size = pipeline->graphics.lto_vs_nir_size,
            .fs_blob = pipeline->graphics.lto_fs_nir_blob,
            .fs_blob_size = pipeline->graphics.lto_fs_nir_size,
            .fs_data_init = &lto_fs_data_init,
            .is_fs = true,
            .stop_before_lower = true,
            .vs_robust = pipeline->graphics.lto_vs_robust,
            .fs_robust = pipeline->graphics.lto_fs_robust,
         };
      }
      pvr_volcanic_save_draw_desc_data(&fs_pre_data, &fs_data, mem_ctx);
   }

   if (fs_nir) {
      pvr_volcanic_save_clamp_state(device, pipeline, vs_nir, fs_nir,
                                    &fs_data, fs_layout);
      PVR_DIAG_COMPILE_PHASE(PCO_COMPILE_PHASE_NIR_LINK);
      PVR_DIAG_COMPILE_SUBSTEP(20U);
      lower_fragment(pipeline, ctx, vs_nir, fs_nir, &fs_data);
   }

   VkResult result = VK_SUCCESS;
   if (vs_nir) {
      pipeline->graphics.vs_fullscreen_cover =
         lto_has_aux ? 0U : pvr_volcanic_vs_analyze_fullscreen_cover(vs_nir);
      bool vs_has_pre_lower = false;
      struct pvr_volcanic_pre_pp_src vs_pre_lower_src = { 0 };
      pco_data vs_pre_data = { 0 };
      const pco_range vs_view_index_saved = pipeline->graphics.vs_view_index;
      if (pvr_volcanic_draw_desc_promoted(&vs_data)) {
         vs_has_pre_lower = true;
         if (lto_has_aux && !vs_nir->info.internal) {
            vs_pre_lower_src.cloned_nir = nir_shader_clone(mem_ctx, vs_nir);
            if (!vs_pre_lower_src.cloned_nir)
               return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         } else {
            vs_pre_lower_src = (struct pvr_volcanic_pre_pp_src){
               .rebuild = pvr_volcanic_rebuild_linked_pre_pp,
               .device = device,
               .ctx = ctx,
               .pipeline = pipeline,
               .vs_layout = vs_layout,
               .fs_layout = fs_layout,
               .vs_blob = pipeline->graphics.lto_vs_nir_blob,
               .vs_blob_size = pipeline->graphics.lto_vs_nir_size,
               .fs_blob = (!pipeline->graphics.rasterizer_discard)
                  ? pipeline->graphics.lto_fs_nir_blob : NULL,
               .fs_blob_size = (!pipeline->graphics.rasterizer_discard)
                  ? pipeline->graphics.lto_fs_nir_size : 0U,
               .fs_data_init = &lto_fs_data_init,
               .is_fs = false,
               .stop_before_lower = true,
               .vs_robust = pipeline->graphics.lto_vs_robust,
               .fs_robust = pipeline->graphics.lto_fs_robust,
               .depth_only = depth_only,
               .has_xfb = pipeline->graphics.has_xfb,
               .allow_psiz = allow_psiz,
            };
         }
         pvr_volcanic_save_draw_desc_data(&vs_pre_data, &vs_data, mem_ctx);
      }
      unsigned clip_xy_loc = ~0U;
      if (fs_nir || depth_only)
         pco_lower_nir(ctx, vs_nir, &vs_data);
      else
         pvr_volcanic_gpl_lower_vs(ctx, vs_nir, &vs_data);
      if (fs_nir) {
         PVR_DIAG_COMPILE_PHASE(PCO_COMPILE_PHASE_NIR_LINK);
         PVR_DIAG_COMPILE_SUBSTEP(21U);
         result = link_fragcoord_xy(pipeline, vs_nir, fs_nir, &fs_data);
         if (result != VK_SUCCESS)
            return result;
         fs_clip_xy_loc = pvr_volcanic_fs_clip_xy_loc(fs_nir);
         if (pipeline->graphics.clamp_state)
            pipeline->graphics.clamp_state->clip_xy_loc = fs_clip_xy_loc;
      } else if (!depth_only && pipeline->graphics.fs_gpl_uses_clip_xy) {
         uint32_t free_slots = ~generic_varying_mask(vs_nir, nir_var_shader_out);
         if (free_slots != 0U) {
            clip_xy_loc = VARYING_SLOT_VAR0 + u_bit_scan(&free_slots);
            nir_variable *out_clip =
               nir_variable_create(vs_nir, nir_var_shader_out, glsl_vec2_type(), "gpl_clip_xy");
            out_clip->data.location = clip_xy_loc;
            out_clip->data.interpolation = INTERP_MODE_SMOOTH;
            struct fragcoord_state fc_state = { .location = clip_xy_loc };
            nir_shader_intrinsics_pass(vs_nir, export_clip_xy, nir_metadata_control_flow, &fc_state);
         }
      }
      pco_data vs_pre_pp_data = { 0 };
      pvr_volcanic_save_draw_pre_pp_data(vs_nir, &vs_data, &vs_pre_pp_data, mem_ctx);
      struct pvr_volcanic_pre_pp_src vs_pre_pp_src = {
         .rebuild = lto_has_aux ? NULL : pvr_volcanic_rebuild_linked_pre_pp,
         .cloned_nir = (lto_has_aux && !vs_nir->info.internal)
            ? nir_shader_clone(mem_ctx, vs_nir) : NULL,
         .device = device,
         .ctx = ctx,
         .pipeline = pipeline,
         .vs_layout = vs_layout,
         .fs_layout = fs_layout,
         .vs_blob = pipeline->graphics.lto_vs_nir_blob,
         .vs_blob_size = pipeline->graphics.lto_vs_nir_size,
         .fs_blob = (!pipeline->graphics.rasterizer_discard)
            ? pipeline->graphics.lto_fs_nir_blob : NULL,
         .fs_blob_size = (!pipeline->graphics.rasterizer_discard)
            ? pipeline->graphics.lto_fs_nir_size : 0U,
         .fs_data_init = &lto_fs_data_init,
         .is_fs = false,
         .vs_robust = pipeline->graphics.lto_vs_robust,
         .fs_robust = pipeline->graphics.lto_fs_robust,
         .depth_only = depth_only,
         .has_xfb = pipeline->graphics.has_xfb,
         .allow_psiz = allow_psiz,
         .clip_xy_loc = fs_clip_xy_loc,
         .gpl_vs_clip_xy_loc = clip_xy_loc,
      };
      pco_postprocess_nir(ctx, vs_nir, &vs_data);
      if (!allow_psiz)
         pvr_volcanic_strip_output(vs_nir, VARYING_SLOT_PSIZ);
      PVR_DIAG_COMPILE_PHASE(PCO_COMPILE_PHASE_NIR_LINK);
      PVR_DIAG_COMPILE_SUBSTEP(22U);
      pvr_volcanic_setup_vertex_data(&vs_data, vs_nir, vs_layout, pipeline, fs_nir, allow_psiz);
      pvr_volcanic_setup_ubo_sh_spans(&vs_data, vs_nir, vs_layout,
                                      &pipeline->graphics.vs_ubo_sh);
      if (vs_has_pre_lower && pvr_volcanic_draw_shareds_over_budget(&vs_data)) {
         vs_nir = pvr_volcanic_resolve_pre_pp_nir(&vs_pre_lower_src, mem_ctx);
         if (!vs_nir)
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         vs_data = vs_pre_data;
         pipeline->graphics.vs_view_index = vs_view_index_saved;
         pvr_volcanic_keep_draw_desc_in_memory(&vs_data);
         if (fs_nir || depth_only)
            pco_lower_nir(ctx, vs_nir, &vs_data);
         else
            pvr_volcanic_gpl_lower_vs(ctx, vs_nir, &vs_data);
         if (fs_nir) {
            pvr_volcanic_reapply_vs_fragcoord_xy(vs_nir, fs_clip_xy_loc);
         } else if (!depth_only && pipeline->graphics.fs_gpl_uses_clip_xy) {
            clip_xy_loc = ~0U;
            uint32_t retry_free_slots = ~generic_varying_mask(vs_nir, nir_var_shader_out);
            if (retry_free_slots != 0U) {
               clip_xy_loc = VARYING_SLOT_VAR0 + u_bit_scan(&retry_free_slots);
               nir_variable *out_clip =
                  nir_variable_create(vs_nir, nir_var_shader_out, glsl_vec2_type(), "gpl_clip_xy");
               out_clip->data.location = clip_xy_loc;
               out_clip->data.interpolation = INTERP_MODE_SMOOTH;
               struct fragcoord_state fc_state = { .location = clip_xy_loc };
               nir_shader_intrinsics_pass(vs_nir, export_clip_xy, nir_metadata_control_flow, &fc_state);
            }
         }
         vs_pre_pp_src.desc_in_memory = true;
         vs_pre_pp_src.gpl_vs_clip_xy_loc = clip_xy_loc;
         if (lto_has_aux && !vs_nir->info.internal)
            vs_pre_pp_src.cloned_nir = nir_shader_clone(mem_ctx, vs_nir);
         pvr_volcanic_save_draw_pre_pp_data(vs_nir, &vs_data, &vs_pre_pp_data, mem_ctx);
         pco_postprocess_nir(ctx, vs_nir, &vs_data);
         if (!allow_psiz)
            pvr_volcanic_strip_output(vs_nir, VARYING_SLOT_PSIZ);
         pvr_volcanic_setup_vertex_data(&vs_data, vs_nir, vs_layout, pipeline, fs_nir, allow_psiz);
         pvr_volcanic_setup_ubo_sh_spans(&vs_data, vs_nir, vs_layout,
                                         &pipeline->graphics.vs_ubo_sh);
      }
      pco_shader *vs_shader = pvr_volcanic_compile_vertex_with_retry(
         ctx, pipeline, fs_nir, vs_layout, !allow_psiz, allow_psiz, false,
         &vs_nir, &vs_data, &vs_pre_pp_src, &vs_pre_pp_data, mem_ctx);
      vk_free2(&device->vk.alloc, allocator, pipeline->graphics.vs_binary_copy);
      pipeline->graphics.vs_binary_copy = NULL;
      result = pvr_volcanic_upload_encoded_graphics_shader(
         device, allocator, vs_shader, &pipeline->graphics.vs_shader_bo,
         &pipeline->graphics.vs_binary_copy, &pipeline->graphics.vs_binary_size);
      if (result != VK_SUCCESS)
         return result;
      if (!fs_nir) {
         const unsigned pos_count = vs_data.vs.varyings[VARYING_SLOT_POS].count;
         pipeline->graphics.vs_gpl_output_count = 0U;
         pipeline->graphics.vs_gpl_has_clip_xy = false;
         for (unsigned loc = VARYING_SLOT_VAR0; loc < VARYING_SLOT_MAX; loc++) {
            const pco_range r = vs_data.vs.varyings[loc];
            if (r.count == 0U)
               continue;
            if (loc == clip_xy_loc) {
               pipeline->graphics.vs_gpl_has_clip_xy = true;
               pipeline->graphics.vs_gpl_clip_xy_off = (uint8_t)(r.start - pos_count);
               continue;
            }
            if (pipeline->graphics.vs_gpl_output_count >= PVR_VOLCANIC_MAX_GPL_VARYINGS)
               break;
            nir_variable *out = nir_find_variable_with_location(vs_nir, nir_var_shader_out, loc);
            enum glsl_interp_mode mode = out ? out->data.interpolation : INTERP_MODE_SMOOTH;
            if (mode == INTERP_MODE_NONE)
               mode = INTERP_MODE_SMOOTH;
            pipeline->graphics.vs_gpl_outputs[pipeline->graphics.vs_gpl_output_count++] =
               (struct pvr_volcanic_gpl_vs_output){
                  .slot = (uint8_t)loc,
                  .vtxout_off = (uint8_t)(r.start - pos_count),
                  .comps = (uint8_t)r.count,
                  .interp = (uint8_t)mode,
               };
         }
      }
      const pco_data *sdata = pco_shader_data(vs_shader);
      pipeline->graphics.vs_usc_temps = sdata->common.temps;
      pipeline->graphics.vs_usc_vtxins = sdata->common.vtxins;
      pipeline->graphics.vs_usc_vtxouts = sdata->vs.vtxouts;
      pipeline->graphics.vs_usc_shareds = sdata->common.shareds;
      pvr_volcanic_copy_const_pool(pipeline->graphics.vs_const_pool,
                                   &pipeline->graphics.vs_const_pool_count,
                                   &pipeline->graphics.vs_const_pool_sh_start,
                                   sdata->common.const_pool,
                                   sdata->common.const_pool_count,
                                   sdata->common.const_pool_sh_start);
      pipeline->graphics.vs_point_sampler = sdata->common.point_sampler;
      pipeline->graphics.vs_entry_offset = sdata->common.entry_offset;
   pipeline->graphics.vs_has_preamble = sdata->common.uses.preamble;
   pipeline->graphics.vs_preamble_offset = sdata->common.preamble_offset;
   pipeline->graphics.vs_preamble_temps = sdata->common.preamble_temps;
      for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         pipeline->graphics.vs_desc_set_used[s] = sdata->common.desc_sets[s].used;
         pipeline->graphics.vs_desc_set_in_memory[s] =
            sdata->common.desc_sets[s].in_memory;
         pipeline->graphics.vs_desc_set_sh_start[s] = sdata->common.desc_sets[s].range.start;
         pipeline->graphics.vs_desc_set_sh_count[s] = sdata->common.desc_sets[s].range.count;
         pipeline->graphics.vs_desc_set_dyn_sh_start[s] =
            sdata->common.desc_sets[s].dynamic_range.start;
         pipeline->graphics.vs_desc_set_dyn_sh_count[s] =
            sdata->common.desc_sets[s].dynamic_range.count;
      }
      pipeline->graphics.vs_push_const_start = sdata->common.push_consts.range.start;
      pipeline->graphics.vs_push_const_count = sdata->common.push_consts.range.count;
      pipeline->graphics.vs_scratch_size = sdata->common.scratch;
      pipeline->graphics.vs_scratch_start = sdata->common.scratch_info.start;
      pipeline->graphics.vs_scratch_count = sdata->common.scratch_info.count;
      pipeline->graphics.vs_spill_size = sdata->common.spilled_temps * sizeof(uint32_t);
      pipeline->graphics.vs_spill_start = sdata->common.spill_info.start;
      pipeline->graphics.vs_spill_count = sdata->common.spill_info.count;
      pipeline->graphics.vs_subgroup_size =
         vs_nir->info.api_subgroup_size ? vs_nir->info.api_subgroup_size
                                        : pipeline->target_info.subgroup_size;
      pipeline->graphics.vs_sg_shmem_size = sdata->vs.global_shmem_size;
      pipeline->graphics.vs_sg_shmem_start = sdata->vs.shmem.start;
      pipeline->graphics.vs_sg_shmem_count = sdata->vs.shmem.count;
      pipeline->graphics.vs_f32_linear = sdata->vs.f32_smooth;
      pipeline->graphics.vs_f32_npc = sdata->vs.f32_npc;
      pipeline->graphics.vs_f32_flat = sdata->vs.f32_flat;
      if (!pipeline->graphics.is_tess && !pipeline->graphics.has_gs) {
         pipeline->graphics.vs_writes_memory |= vs_nir->info.writes_memory;
         pipeline->graphics.vs_reads_global_mem |=
            pvr_volcanic_nir_uses_global_mem(vs_nir);
         pipeline->graphics.vs_uses_non_ubo_desc =
            pvr_volcanic_uses_non_ubo_descriptors(&sdata->common);
         pvr_volcanic_fill_vs_non_ubo_bindings(pipeline->graphics.vs_non_ubo_bindings,
                                               &sdata->common);
         pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);
      }
      result = pvr_volcanic_upload_vertex_pds(device, pipeline, sdata);
      if (result != VK_SUCCESS)
         return result;
   }

   if (fs_nir) {
      if (pipeline->graphics.clamp_state)
         pipeline->graphics.clamp_state->vs_data.vs = vs_data.vs;
      pco_data fs_pre_pp_data = { 0 };
      pvr_volcanic_save_draw_pre_pp_data(fs_nir, &fs_data, &fs_pre_pp_data, mem_ctx);
      struct pvr_volcanic_pre_pp_src fs_pre_pp_src = {
         .rebuild = lto_has_aux ? NULL : pvr_volcanic_rebuild_linked_pre_pp,
         .cloned_nir = (lto_has_aux && !fs_nir->info.internal)
            ? nir_shader_clone(mem_ctx, fs_nir) : NULL,
         .device = device,
         .ctx = ctx,
         .pipeline = pipeline,
         .vs_layout = vs_layout,
         .fs_layout = fs_layout,
         .vs_blob = pipeline->graphics.lto_vs_nir_blob,
         .vs_blob_size = pipeline->graphics.lto_vs_nir_size,
         .fs_blob = pipeline->graphics.lto_fs_nir_blob,
         .fs_blob_size = pipeline->graphics.lto_fs_nir_size,
         .fs_data_init = &lto_fs_data_init,
         .is_fs = true,
         .vs_robust = pipeline->graphics.lto_vs_robust,
         .fs_robust = pipeline->graphics.lto_fs_robust,
         .vp_start = fs_vp_start,
         .vp_count = fs_vp_count,
         .clip_xy_loc = fs_clip_xy_loc,
      };
      pco_postprocess_nir(ctx, fs_nir, &fs_data);
      PVR_DIAG_COMPILE_PHASE(PCO_COMPILE_PHASE_NIR_LINK);
      PVR_DIAG_COMPILE_SUBSTEP(23U);
      pvr_volcanic_setup_fragment_data(&device->pdevice->dev_info,
                                       pipeline, &fs_data, &vs_data, fs_nir, fs_layout);
      PVR_DIAG_COMPILE_AUX(0U, 0U);
      pvr_volcanic_setup_ubo_sh_spans(&fs_data, fs_nir, fs_layout,
                                      &pipeline->graphics.fs_ubo_sh);
      if (fs_has_pre_lower && pvr_volcanic_draw_shareds_over_budget(&fs_data)) {
         fs_nir = pvr_volcanic_resolve_pre_pp_nir(&fs_pre_lower_src, mem_ctx);
         if (!fs_nir)
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         fs_data = fs_pre_data;
         pvr_volcanic_keep_draw_desc_in_memory(&fs_data);
         fs_pre_pp_src.desc_in_memory = true;
         pipeline->graphics.fs_fragcoord_vp_start = fs_vp_start;
         pipeline->graphics.fs_fragcoord_vp_count = fs_vp_count;
         lower_fragment(pipeline, ctx, vs_nir, fs_nir, &fs_data);
         if (vs_nir)
            pvr_volcanic_reapply_fs_fragcoord_xy(pipeline, fs_nir, &fs_data,
                                                 fs_clip_xy_loc);
         if (lto_has_aux && !fs_nir->info.internal)
            fs_pre_pp_src.cloned_nir = nir_shader_clone(mem_ctx, fs_nir);
         pvr_volcanic_save_draw_pre_pp_data(fs_nir, &fs_data, &fs_pre_pp_data, mem_ctx);
         pco_postprocess_nir(ctx, fs_nir, &fs_data);
         pvr_volcanic_setup_fragment_data(&device->pdevice->dev_info,
                                          pipeline, &fs_data, &vs_data, fs_nir, fs_layout);
         pvr_volcanic_setup_ubo_sh_spans(&fs_data, fs_nir, fs_layout,
                                         &pipeline->graphics.fs_ubo_sh);
      }
      pco_shader *fs_shader = pvr_volcanic_compile_fragment_with_retry(
         ctx, &device->pdevice->dev_info, pipeline, &vs_data, fs_layout,
         false, ~0U, &fs_nir, &fs_data, &fs_pre_pp_src, &fs_pre_pp_data, mem_ctx);
      vk_free2(&device->vk.alloc, allocator, pipeline->graphics.fs_binary_copy);
      pipeline->graphics.fs_binary_copy = NULL;
      result = pvr_volcanic_upload_encoded_graphics_shader(
         device, allocator, fs_shader, &pipeline->graphics.fs_shader_bo,
         &pipeline->graphics.fs_binary_copy, &pipeline->graphics.fs_binary_size);
      if (result != VK_SUCCESS)
         return result;
      const pco_data *sdata = pco_shader_data(fs_shader);
      pipeline->graphics.fs_usc_temps = sdata->common.temps;
      pipeline->graphics.fs_usc_coeffs = sdata->common.coeffs;
      pipeline->graphics.fs_usc_shareds = sdata->common.shareds;
      pvr_volcanic_copy_const_pool(pipeline->graphics.fs_const_pool,
                                   &pipeline->graphics.fs_const_pool_count,
                                   &pipeline->graphics.fs_const_pool_sh_start,
                                   sdata->common.const_pool,
                                   sdata->common.const_pool_count,
                                   sdata->common.const_pool_sh_start);
      pipeline->graphics.fs_point_sampler = sdata->common.point_sampler;
      pipeline->graphics.fs_entry_offset = sdata->common.entry_offset;
   pipeline->graphics.fs_has_preamble = sdata->common.uses.preamble;
   pipeline->graphics.fs_preamble_offset = sdata->common.preamble_offset;
   pipeline->graphics.fs_preamble_temps = sdata->common.preamble_temps;
      pipeline->graphics.fs_uses_w = sdata->fs.uses.w;
      pipeline->graphics.fs_uses_z = sdata->fs.uses.z;
      pipeline->graphics.fs_uses_depth_feedback =
         !sdata->fs.uses.no_isp_feedback && sdata->fs.uses.depth_feedback;
      pipeline->graphics.fs_uses_discard =
         !sdata->fs.uses.no_isp_feedback && sdata->fs.uses.discard;
      pipeline->graphics.fs_has_discard_or_mask |=
         sdata->fs.uses.discard || sdata->fs.uses.fbfetch ||
         pipeline->graphics.alpha_to_coverage;
      pipeline->graphics.fs_writes_memory = fs_nir->info.writes_memory;
      pipeline->graphics.fs_color_write_mask =
         pvr_volcanic_map_color_write_mask(
            pipeline, pvr_volcanic_fs_color_output_mask(fs_nir));
      if (pipeline->graphics.fs_has_discard_or_mask)
         pipeline->graphics.fs_uncond_color_mask = 0U;
      pipeline->graphics.is_translucent |= sdata->fs.uses.fbfetch;
      for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         pipeline->graphics.fs_desc_set_used[s] = sdata->common.desc_sets[s].used;
         pipeline->graphics.fs_desc_set_in_memory[s] =
            sdata->common.desc_sets[s].in_memory;
         pipeline->graphics.fs_desc_set_sh_start[s] = sdata->common.desc_sets[s].range.start;
         pipeline->graphics.fs_desc_set_sh_count[s] = sdata->common.desc_sets[s].range.count;
         pipeline->graphics.fs_desc_set_dyn_sh_start[s] =
            sdata->common.desc_sets[s].dynamic_range.start;
         pipeline->graphics.fs_desc_set_dyn_sh_count[s] =
            sdata->common.desc_sets[s].dynamic_range.count;
      }
      pvr_volcanic_fill_vs_non_ubo_bindings(
         pipeline->graphics.fs_non_ubo_bindings, &sdata->common);
      pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);
      pipeline->graphics.fs_push_const_start = sdata->common.push_consts.range.start;
      pipeline->graphics.fs_push_const_count = sdata->common.push_consts.range.count;
      pipeline->graphics.fs_ia_sampler = sdata->common.ia_sampler;
      pipeline->graphics.fs_blend_consts_start = sdata->fs.blend_consts.start;
      pipeline->graphics.fs_blend_consts_count = sdata->fs.blend_consts.count;
      pipeline->graphics.fs_blend_consts_needed = sdata->fs.blend_consts_needed;
      pipeline->graphics.fs_meta_start = sdata->fs.meta.start;
      pipeline->graphics.fs_meta_count = sdata->fs.meta.count;
      pipeline->graphics.fs_tile_buffers_start = sdata->fs.tile_buffers.start;
      pipeline->graphics.fs_tile_buffers_count = sdata->fs.tile_buffers.count;
      pipeline->graphics.fs_front_face_op_start =
         sdata->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].start;
      pipeline->graphics.fs_front_face_op_count =
         sdata->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count;
      pipeline->graphics.fs_scratch_size = sdata->common.scratch;
      pipeline->graphics.fs_scratch_start = sdata->common.scratch_info.start;
      pipeline->graphics.fs_scratch_count = sdata->common.scratch_info.count;
      pipeline->graphics.fs_spill_size = sdata->common.spilled_temps * sizeof(uint32_t);
      pipeline->graphics.fs_spill_start = sdata->common.spill_info.start;
      pipeline->graphics.fs_spill_count = sdata->common.spill_info.count;
      pipeline->graphics.fs_subgroup_size =
         fs_nir->info.api_subgroup_size ? fs_nir->info.api_subgroup_size
                                        : pipeline->target_info.subgroup_size;
      pipeline->graphics.fs_sg_shmem_size = sdata->fs.global_shmem_size;
      pipeline->graphics.fs_sg_shmem_start = sdata->fs.shmem.start;
      pipeline->graphics.fs_sg_shmem_count = sdata->fs.shmem.count;
      const bool sample_rate =
         (sdata->fs.uses.sample_shading || pipeline->graphics.sample_shading_enable) &&
         sdata->fs.rasterization_samples > 1U;
      if (!pvr_volcanic_fs_coeff_common_fits(pipeline->graphics.fs_usc_coeffs,
                                             sample_rate,
                                             sdata->fs.rasterization_samples))
         return vk_errorf(device,
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "sample-rate fragment coefficients exceed the per-pixel "
                          "common-store allocation (coeffs=%u dwords samples=%u)",
                          pipeline->graphics.fs_usc_coeffs,
                          sdata->fs.rasterization_samples);
      pipeline->graphics.fs_sample_rate = sample_rate;
      result = pvr_volcanic_upload_fragment_pds(
         device, pipeline, sample_rate, MAX2(sdata->fs.rasterization_samples, 1U));
      if (result == VK_SUCCESS)
         result = pvr_volcanic_upload_coeff_pds(device, pipeline);
   } else if (result == VK_SUCCESS) {
      result = pvr_volcanic_gpl_finish_fast_link_fs(
         device, cache, pipeline, allocator, mem_ctx);
   }

   return result;
}

static VkResult pvr_volcanic_create_gpl_pipeline(
   struct pvr_device *device,
   struct vk_pipeline_cache *cache,
   bool has_app_cache,
   struct pvr_volcanic_pipeline *pipeline,
   const VkGraphicsPipelineCreateInfo *info,
   const VkGraphicsPipelineLibraryCreateInfoEXT *gpl_info,
   const VkPipelineLibraryCreateInfoKHR *lib_info,
   const VkAllocationCallbacks *allocator,
   void *mem_ctx,
   uint64_t *stage_durations,
   bool *hit_app_cache_out)
{
   const bool is_library =
      (pipeline->pipeline_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;
   const bool retain_lto =
      (pipeline->pipeline_flags &
       VK_PIPELINE_CREATE_2_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT) != 0;
   const bool request_lto =
      (pipeline->pipeline_flags &
       VK_PIPELINE_CREATE_2_LINK_TIME_OPTIMIZATION_BIT_EXT) != 0;
   const bool capture_ir =
      (info->flags & VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) != 0 ||
      (pipeline->pipeline_flags &
       VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) != 0;

   pipeline->graphics.is_library = is_library;

   /* Merge any referenced sub-libraries first. */
   if (lib_info && lib_info->libraryCount > 0U && lib_info->pLibraries) {
      for (uint32_t l = 0U; l < lib_info->libraryCount; l++) {
         VK_FROM_HANDLE(pvr_volcanic_pipeline, lib, lib_info->pLibraries[l]);
         if (!lib)
            continue;
         VkResult res = pvr_volcanic_gpl_merge_library(device, pipeline, lib, allocator);
         if (res != VK_SUCCESS)
            return res;
      }
   }

   /* Determine which subsets are supplied inline by this CreateInfo. */
   const VkGraphicsPipelineLibraryFlagsEXT inline_flags =
      gpl_info ? gpl_info->flags : 0U;

   if (inline_flags & VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT) {
      pvr_volcanic_gpl_capture_vi(device, pipeline, info);
      pipeline->graphics.lib_flags |=
         VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;
   }

   if (inline_flags & VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT) {
      pvr_volcanic_gpl_capture_pre_rast_state(device, pipeline, info);
      pipeline->graphics.lib_flags |=
         VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
      if (pipeline->layout) {
         if (pipeline->graphics.vs_layout)
            vk_pipeline_layout_unref(&device->vk, pipeline->graphics.vs_layout);
         pipeline->graphics.vs_layout = vk_pipeline_layout_ref(pipeline->layout);
      }
      bool has_pre_rast_compute_stages = false;
      for (uint32_t s = 0U; info->pStages && s < info->stageCount; s++) {
         if (info->pStages[s].stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT ||
             info->pStages[s].stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT ||
             info->pStages[s].stage == VK_SHADER_STAGE_GEOMETRY_BIT)
            has_pre_rast_compute_stages = true;
      }
      for (uint32_t s = 0U; info->pStages && s < info->stageCount; s++) {
         const VkShaderStageFlagBits st = info->pStages[s].stage;
         if (st != VK_SHADER_STAGE_VERTEX_BIT &&
             st != VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT &&
             st != VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT &&
             st != VK_SHADER_STAGE_GEOMETRY_BIT)
            continue;
         pipeline->graphics.stage_mask |= st;
         const int64_t t0 = os_time_get_nano();
         VkResult res = VK_SUCCESS;
         if (has_pre_rast_compute_stages) {
            if (st == VK_SHADER_STAGE_VERTEX_BIT) {
               res = pvr_volcanic_gpl_serialize_stage_nir(
                  device, pipeline->pipeline_flags, info, &info->pStages[s], allocator,
                  mem_ctx, &pipeline->graphics.lto_vs_nir_blob,
                  &pipeline->graphics.lto_vs_nir_size,
                  &pipeline->graphics.lto_vs_robust);
            } else if (st == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
               res = pvr_volcanic_gpl_serialize_stage_nir(
                  device, pipeline->pipeline_flags, info, &info->pStages[s], allocator,
                  mem_ctx, &pipeline->graphics.lto_tcs_nir_blob,
                  &pipeline->graphics.lto_tcs_nir_size,
                  &pipeline->graphics.lto_tcs_robust);
            } else if (st == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
               res = pvr_volcanic_gpl_serialize_stage_nir(
                  device, pipeline->pipeline_flags, info, &info->pStages[s], allocator,
                  mem_ctx, &pipeline->graphics.lto_tes_nir_blob,
                  &pipeline->graphics.lto_tes_nir_size,
                  &pipeline->graphics.lto_tes_robust);
            } else if (st == VK_SHADER_STAGE_GEOMETRY_BIT) {
               res = pvr_volcanic_gpl_serialize_stage_nir(
                  device, pipeline->pipeline_flags, info, &info->pStages[s], allocator,
                  mem_ctx, &pipeline->graphics.lto_gs_nir_blob,
                  &pipeline->graphics.lto_gs_nir_size,
                  &pipeline->graphics.lto_gs_robust);
            }
         } else {
            res = pvr_volcanic_gpl_compile_vs_lib(
               device, cache, has_app_cache, pipeline, info, &info->pStages[s],
               pipeline->graphics.vs_layout ? pipeline->graphics.vs_layout : pipeline->layout,
               retain_lto, capture_ir, allocator, mem_ctx, hit_app_cache_out);
         }
         if (s < 8U)
            stage_durations[s] = (uint64_t)MAX2(os_time_get_nano() - t0, 0);
         if (res != VK_SUCCESS)
            return res;
      }
   }

   if (inline_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) {
      pvr_volcanic_gpl_capture_fs_state(device, pipeline, info);
      pipeline->graphics.lib_flags |=
         VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
      if (pipeline->layout) {
         if (pipeline->graphics.fs_layout)
            vk_pipeline_layout_unref(&device->vk, pipeline->graphics.fs_layout);
         pipeline->graphics.fs_layout = vk_pipeline_layout_ref(pipeline->layout);
      }
      for (uint32_t s = 0U; info->pStages && s < info->stageCount; s++) {
         if (info->pStages[s].stage != VK_SHADER_STAGE_FRAGMENT_BIT)
            continue;
         const int64_t t0 = os_time_get_nano();
         VkResult res = pvr_volcanic_gpl_compile_fs_lib(
            device, cache, has_app_cache, pipeline, info, &info->pStages[s],
            pipeline->graphics.fs_layout ? pipeline->graphics.fs_layout : pipeline->layout,
            retain_lto, capture_ir, allocator, mem_ctx, hit_app_cache_out);
         if (s < 8U)
            stage_durations[s] = (uint64_t)MAX2(os_time_get_nano() - t0, 0);
         if (res != VK_SUCCESS)
            return res;
      }
   }

   if (inline_flags & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) {
      pvr_volcanic_gpl_capture_fout_state(device, pipeline, info);
      pipeline->graphics.lib_flags |=
         VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
   }

   /* Combine dynamic states across all present subsets. */
   BITSET_ZERO(pipeline->graphics.dynamic_states);
   BITSET_OR(pipeline->graphics.dynamic_states, pipeline->graphics.dynamic_states,
             pipeline->graphics.vi_dynamic_states);
   BITSET_OR(pipeline->graphics.dynamic_states, pipeline->graphics.dynamic_states,
             pipeline->graphics.pre_rast_dynamic_states);
   BITSET_OR(pipeline->graphics.dynamic_states, pipeline->graphics.dynamic_states,
             pipeline->graphics.fs_dynamic_states);
   BITSET_OR(pipeline->graphics.dynamic_states, pipeline->graphics.dynamic_states,
             pipeline->graphics.fout_dynamic_states);
   if (info->pDynamicState && !inline_flags) {
      BITSET_DECLARE(extra_dyn, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX);
      vk_get_dynamic_graphics_states(extra_dyn, info->pDynamicState, &device->vk);
      BITSET_OR(pipeline->graphics.dynamic_states, pipeline->graphics.dynamic_states,
                extra_dyn);
   }

   if (is_library) {
      pipeline->binary_encoded = true;
      return VK_SUCCESS;
   }

   /* Executable pipeline link: choose LTO only when explicitly requested and
    * retained NIR is available; otherwise execute True Fast-Link with zero
    * VS/FS NIR/PCO shader recompilation.
    */
   const bool fail_on_compile =
      (pipeline->pipeline_flags &
       VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0;
   const bool static_rast_discard =
      pipeline->graphics.rasterizer_discard &&
      !BITSET_TEST(pipeline->graphics.dynamic_states,
                   MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE);
   const bool depth_only_lto =
      !pipeline->graphics.has_xfb &&
      (static_rast_discard ||
       !(pipeline->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT));
   const bool has_pre_rast_compute_lto =
      (pipeline->graphics.lto_tcs_nir_blob && pipeline->graphics.lto_tes_nir_blob) ||
      pipeline->graphics.lto_gs_nir_blob != NULL;
   const bool depth_only_vs_lto =
      depth_only_lto &&
      !has_pre_rast_compute_lto &&
      (pipeline->graphics.stage_mask & VK_SHADER_STAGE_VERTEX_BIT) != 0 &&
      pipeline->graphics.lto_vs_nir_blob != NULL &&
      pipeline->graphics.lto_vs_nir_size > 0U &&
      (pipeline->graphics.rasterizer_discard ||
       !(pipeline->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT));

   blake3_hash depth_lto_key;
   if (depth_only_vs_lto && cache != NULL && !capture_ir) {
      pvr_volcanic_gpl_depth_lto_cache_key(device, pipeline, depth_lto_key);
      bool depth_lto_hit = false;
      VkResult res = pvr_volcanic_gpl_lookup_depth_lto(
         device, cache, has_app_cache, pipeline, allocator, depth_lto_key,
         &depth_lto_hit, hit_app_cache_out);
      if (res != VK_SUCCESS)
         return res;
      if (depth_lto_hit) {
         pipeline->binary_encoded = true;
         return VK_SUCCESS;
      }
   }

   if ((request_lto || has_pre_rast_compute_lto || depth_only_vs_lto) &&
       pipeline->graphics.lto_vs_nir_blob &&
       (pipeline->graphics.rasterizer_discard ||
        !(pipeline->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) ||
        pipeline->graphics.lto_fs_nir_blob ||
        pipeline->graphics.fs_binary_copy)) {
      if (fail_on_compile) {
         if (request_lto || has_pre_rast_compute_lto)
            return VK_PIPELINE_COMPILE_REQUIRED;
      } else {
         VkResult res = pvr_volcanic_gpl_link_lto(device, cache, pipeline, allocator, mem_ctx);
         if (res != VK_SUCCESS)
            return res;
         if (depth_only_vs_lto && cache != NULL && !capture_ir &&
             !pipeline->graphics.has_xfb) {
            pvr_volcanic_gpl_store_depth_lto(
               device, cache, pipeline, depth_lto_key, mem_ctx);
         }
         pipeline->binary_encoded = true;
         return VK_SUCCESS;
      }
   }

   const uint32_t slc_align = pvr_get_slc_cache_line_size(&device->pdevice->dev_info);

   /* 1. Fast-Link VS: prepend cached Vertex Input Prolog (0 B on identity). */
   if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_VERTEX_BIT) {
      if (!pipeline->graphics.vs_binary_copy || !pipeline->graphics.vs_binary_size)
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

      const uint8_t *prolog_bin = NULL;
      uint32_t prolog_size = 0U;
      uint32_t prolog_temps = 0U;
      if (pipeline->graphics.vs_gpl_decoupled) {
         VkResult res = pvr_volcanic_gpl_get_vs_prolog(
            device, cache, pipeline, mem_ctx, &prolog_bin, &prolog_size, &prolog_temps);
         if (res != VK_SUCCESS)
            return res;
      }

      if (prolog_size > 0U) {
         const uint32_t entry_off = pipeline->graphics.vs_entry_offset;
         if (entry_off > pipeline->graphics.vs_binary_size)
            return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
         const uint32_t linked_sz = prolog_size + pipeline->graphics.vs_binary_size;
         uint8_t *linked_bin = vk_alloc2(&device->vk.alloc, allocator, linked_sz, 8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!linked_bin)
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         if (entry_off > 0U)
            memcpy(linked_bin, pipeline->graphics.vs_binary_copy, entry_off);
         memcpy(linked_bin + entry_off, prolog_bin, prolog_size);
         memcpy(linked_bin + entry_off + prolog_size,
                pipeline->graphics.vs_binary_copy + entry_off,
                pipeline->graphics.vs_binary_size - entry_off);
         vk_free2(&device->vk.alloc, allocator, pipeline->graphics.vs_binary_copy);
         pipeline->graphics.vs_binary_copy = linked_bin;
         pipeline->graphics.vs_binary_size = linked_sz;
         pipeline->graphics.vs_usc_temps =
            MAX2(pipeline->graphics.vs_usc_temps, prolog_temps);
      }

      VkResult res = pvr_gpu_upload_usc(device,
                                        pipeline->graphics.vs_binary_copy,
                                        pipeline->graphics.vs_binary_size,
                                        slc_align,
                                        &pipeline->graphics.vs_shader_bo);
      if (res != VK_SUCCESS)
         return res;
      res = pvr_volcanic_upload_vertex_pds_from_info(
         device, pipeline, &pipeline->graphics.vertex_pds_info);
      if (res != VK_SUCCESS)
         return res;
   }

   /* 2. Fast-Link FS: append cached Fragment Blend Epilogue + PDS DOUTI map. */
   VkResult fs_res = pvr_volcanic_gpl_finish_fast_link_fs(
      device, cache, pipeline, allocator, mem_ctx);
   if (fs_res != VK_SUCCESS)
      return fs_res;

   pipeline->binary_encoded = true;
   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(CreateGraphicsPipelines)(
   VkDevice _device,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkGraphicsPipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   pco_ctx *ctx = device->pdevice->pco_ctx;
   VkResult batch_result = VK_SUCCESS;

   const bool has_app_cache = (pipelineCache != VK_NULL_HANDLE);
   if (!cache)
      cache = device->volcanic.mem_cache.cache;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkGraphicsPipelineCreateInfo *info = &pCreateInfos[i];
      const int64_t pipeline_start_ns = os_time_get_nano();
      uint64_t stage_durations[8] = { 0 };
      struct pvr_diag_op_token diag_gfx_tok = { 0 };
      struct pvr_volcanic_pipeline *pipeline;
      void *mem_ctx = NULL;
      VkResult result = VK_SUCCESS;

      pPipelines[i] = VK_NULL_HANDLE;

      pipeline = vk_object_zalloc(&device->vk,
                                  pAllocator,
                                  sizeof(*pipeline),
                                  VK_OBJECT_TYPE_PIPELINE);
      if (!pipeline) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }

      pipeline->type = PVR_PIPELINE_TYPE_GRAPHICS;
      pipeline->graphics.storage_image_unknown = true;
      pipeline->pipeline_flags = vk_graphics_pipeline_create_flags(info);
      pipeline->layout = vk_pipeline_layout_from_handle(info->layout);
      if (pipeline->layout)
         vk_pipeline_layout_ref(pipeline->layout);

      pco_get_target_info(dev_info, &pipeline->target_info);
      pipeline->binary_encoded = false;

      const VkGraphicsPipelineLibraryCreateInfoEXT *gpl_info =
         vk_find_struct_const(info->pNext, GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT);
      const VkPipelineLibraryCreateInfoKHR *lib_info =
         vk_find_struct_const(info->pNext, PIPELINE_LIBRARY_CREATE_INFO_KHR);
      pvr_volcanic_prof_hash_shaders(device, pipeline, info, gpl_info, lib_info);
      const bool is_gpl_or_linked =
         (pipeline->pipeline_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0 ||
         (lib_info && lib_info->libraryCount > 0U);
      if (is_gpl_or_linked) {
         mem_ctx = ralloc_context(NULL);
         if (!mem_ctx) {
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto fail;
         }
         bool hit_app_cache = false;
         result = pvr_volcanic_create_gpl_pipeline(
            device, cache, has_app_cache, pipeline, info, gpl_info, lib_info,
            pAllocator, mem_ctx, stage_durations, &hit_app_cache);
         if (result != VK_SUCCESS)
            goto fail;
         ralloc_free(mem_ctx);
         pvr_volcanic_write_pipeline_feedback(
            info->pNext, info->stageCount, pipeline_start_ns, stage_durations,
            hit_app_cache, true);
         pPipelines[i] = pvr_volcanic_pipeline_to_handle(pipeline);
         continue;
      }

      pipeline->graphics.sample_mask =
         info->pMultisampleState && info->pMultisampleState->pSampleMask
            ? info->pMultisampleState->pSampleMask[0] : 0xffffU;
      pipeline->graphics.topology = info->pInputAssemblyState
                                       ? info->pInputAssemblyState->topology
                                       : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      if (info->pRasterizationState) {
         const VkPipelineRasterizationStateCreateInfo *rs =
            info->pRasterizationState;
         const VkPipelineRasterizationDepthClipStateCreateInfoEXT *dc =
            vk_find_struct_const(rs->pNext,
                                 PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT);
         pipeline->graphics.rasterizer_discard = rs->rasterizerDiscardEnable == VK_TRUE;
         pipeline->graphics.provoking_last = pvr_volcanic_provoking_last(rs);
         pipeline->graphics.polygon_mode = rs->polygonMode;
         pipeline->graphics.cull_mode = rs->cullMode;
         pipeline->graphics.front_face = rs->frontFace;
         pipeline->graphics.line_width = rs->lineWidth;
         pipeline->graphics.depth_bias_enable = rs->depthBiasEnable == VK_TRUE;
         pipeline->graphics.depth_bias_constant_factor = rs->depthBiasConstantFactor;
         pipeline->graphics.depth_bias_clamp = rs->depthBiasClamp;
         pipeline->graphics.depth_bias_slope_factor = rs->depthBiasSlopeFactor;
         pipeline->graphics.depth_clamp_enable = rs->depthClampEnable == VK_TRUE;
         if (dc) {
            pipeline->graphics.depth_clip_enable = dc->depthClipEnable
               ? VK_MESA_DEPTH_CLIP_ENABLE_TRUE
               : VK_MESA_DEPTH_CLIP_ENABLE_FALSE;
         } else {
            pipeline->graphics.depth_clip_enable =
               VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP;
         }
      } else {
         pipeline->graphics.polygon_mode = VK_POLYGON_MODE_FILL;
         pipeline->graphics.cull_mode = VK_CULL_MODE_NONE;
         pipeline->graphics.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
         pipeline->graphics.line_width = 1.0f;
         pipeline->graphics.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP;
      }
      if (info->pDepthStencilState) {
         const VkPipelineDepthStencilStateCreateInfo *ds =
            info->pDepthStencilState;
         pipeline->graphics.depth_test_enable = ds->depthTestEnable == VK_TRUE;
         if (ds->depthTestEnable) {
            pipeline->graphics.depth_write_enable = ds->depthWriteEnable == VK_TRUE;
            pipeline->graphics.depth_compare_op = ds->depthCompareOp;
         } else {
            pipeline->graphics.depth_write_enable = false;
            pipeline->graphics.depth_compare_op = VK_COMPARE_OP_ALWAYS;
         }
         pipeline->graphics.stencil_test_enable = ds->stencilTestEnable == VK_TRUE;
         pipeline->graphics.stencil_front = ds->front;
         pipeline->graphics.stencil_back = ds->back;
      } else {
         const VkStencilOpState default_stencil = {
            .failOp = VK_STENCIL_OP_KEEP,
            .passOp = VK_STENCIL_OP_KEEP,
            .depthFailOp = VK_STENCIL_OP_KEEP,
            .compareOp = VK_COMPARE_OP_ALWAYS,
            .compareMask = 0xffU,
            .writeMask = 0xffU,
            .reference = 0U,
         };
         pipeline->graphics.depth_test_enable = false;
         pipeline->graphics.depth_write_enable = false;
         pipeline->graphics.depth_compare_op = VK_COMPARE_OP_ALWAYS;
         pipeline->graphics.stencil_test_enable = false;
         pipeline->graphics.stencil_front = default_stencil;
         pipeline->graphics.stencil_back = default_stencil;
      }
      pipeline->graphics.primitive_restart =
         info->pInputAssemblyState && info->pInputAssemblyState->primitiveRestartEnable;
      if (info->pDynamicState && info->pDynamicState->pDynamicStates) {
         vk_get_dynamic_graphics_states(pipeline->graphics.dynamic_states,
                                        info->pDynamicState,
                                        &device->vk);
         for (unsigned j = 0; j < info->pDynamicState->dynamicStateCount; j++) {
            VkDynamicState state = info->pDynamicState->pDynamicStates[j];
            pipeline->graphics.dynamic_stride |= state == VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE;
         }
      }
      pvr_volcanic_capture_viewports(pipeline, info->pViewportState,
                                     pipeline->graphics.dynamic_states);

      /* G4-B Slice 0: pure Vulkan API state capture; no hardware
       * encoding reads these yet. */
      if (info->pVertexInputState) {
         const VkPipelineVertexInputStateCreateInfo *vi =
            info->pVertexInputState;
         const VkPipelineVertexInputDivisorStateCreateInfo *divisors =
            vk_find_struct_const(vi->pNext, PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO);
         uint32_t n_bindings = vi->pVertexBindingDescriptions
                                  ? MIN2(vi->vertexBindingDescriptionCount,
                                       PVR_VOLCANIC_MAX_VERTEX_BINDINGS)
                                  : 0U;
         pipeline->graphics.vertex_binding_count = n_bindings;
         for (uint32_t b = 0U; b < n_bindings; b++) {
            pipeline->graphics.vertex_bindings[b].binding =
               vi->pVertexBindingDescriptions[b].binding;
            pipeline->graphics.vertex_bindings[b].stride =
               vi->pVertexBindingDescriptions[b].stride;
            pipeline->graphics.vertex_bindings[b].input_rate =
               vi->pVertexBindingDescriptions[b].inputRate;
            uint32_t divisor = 1;
            for (uint32_t j = 0; divisors && j < divisors->vertexBindingDivisorCount; ++j) {
               if (divisors->pVertexBindingDivisors[j].binding ==
                   vi->pVertexBindingDescriptions[b].binding) {
                  divisor = divisors->pVertexBindingDivisors[j].divisor;
                  break;
               }
            }
            pipeline->graphics.vertex_bindings[b].divisor = divisor;
            pipeline->graphics.split_instances |= divisor > 1 &&
               vi->pVertexBindingDescriptions[b].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
            pipeline->graphics.has_zero_divisor_instance |= divisor == 0U &&
               vi->pVertexBindingDescriptions[b].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
         }
         uint32_t n_attribs = vi->pVertexAttributeDescriptions
                                ? MIN2(vi->vertexAttributeDescriptionCount,
                                     PVR_VOLCANIC_MAX_VERTEX_ATTRIBS)
                                : 0U;
         pipeline->graphics.vertex_attrib_count = n_attribs;
         for (uint32_t a = 0U; a < n_attribs; a++) {
            pipeline->graphics.vertex_attribs[a].location =
               vi->pVertexAttributeDescriptions[a].location;
            pipeline->graphics.vertex_attribs[a].binding =
               vi->pVertexAttributeDescriptions[a].binding;
            pipeline->graphics.vertex_attribs[a].offset =
               vi->pVertexAttributeDescriptions[a].offset;
            pipeline->graphics.vertex_attribs[a].format =
               vi->pVertexAttributeDescriptions[a].format;
         }
      }

      pvr_volcanic_init_color_attachments(&device->pdevice->dev_info, pipeline, info);

      mem_ctx = ralloc_context(NULL);
      if (!mem_ctx) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }

      const bool capture_ir =
         (info->flags &
          VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) != 0 ||
         (pipeline->pipeline_flags &
          VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) != 0;

      const VkPipelineShaderStageCreateInfo *vs_stage_info = NULL;
      const VkPipelineShaderStageCreateInfo *tcs_stage_info = NULL;
      const VkPipelineShaderStageCreateInfo *tes_stage_info = NULL;
      const VkPipelineShaderStageCreateInfo *gs_stage_info = NULL;
      const VkPipelineShaderStageCreateInfo *fs_stage_info = NULL;
      bool has_unsupported_stages = false;
      for (uint32_t s = 0; info->pStages && s < info->stageCount; s++) {
         if (info->pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT)
            vs_stage_info = &info->pStages[s];
         else if (info->pStages[s].stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT)
            tcs_stage_info = &info->pStages[s];
         else if (info->pStages[s].stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)
            tes_stage_info = &info->pStages[s];
         else if (info->pStages[s].stage == VK_SHADER_STAGE_GEOMETRY_BIT)
            gs_stage_info = &info->pStages[s];
         else if (info->pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            fs_stage_info = &info->pStages[s];
         else
            has_unsupported_stages = true;
      }
      const bool has_aux_stages =
         tcs_stage_info || tes_stage_info || gs_stage_info;

      nir_shader *vs_nir = NULL;
      nir_shader *tcs_nir = NULL;
      nir_shader *tes_nir = NULL;
      nir_shader *gs_nir = NULL;
      nir_shader *fs_nir = NULL;
      bool vs_stage_robust = device->vk.enabled_features.robustBufferAccess;
      bool tcs_stage_robust = device->vk.enabled_features.robustBufferAccess;
      bool tes_stage_robust = device->vk.enabled_features.robustBufferAccess;
      bool gs_stage_robust = device->vk.enabled_features.robustBufferAccess;
      bool fs_stage_robust = device->vk.enabled_features.robustBufferAccess;
      bool fs_uses_fbfetch = false;
      pco_data vs_data = {
         .common = {
            .robust_buffer_access = device->vk.enabled_features.robustBufferAccess,
         },
      };
      pco_data fs_data = {
         .common = {
            .robust_buffer_access = device->vk.enabled_features.robustBufferAccess,
         },
      };

      if (fs_stage_info)
         pvr_volcanic_init_fragment_data(device, &fs_data, pipeline, info);
      const pco_data gfx_fs_data_init = fs_data;
      const bool init_color_only_discard = fs_data.fs.uses.color_only_discard;

      blake3_hash cache_key;
      const bool has_cache_key =
         cache != NULL && !capture_ir && !has_unsupported_stages &&
         !pvr_volcanic_stage_has_custom_sg(vs_stage_info) &&
         !pvr_volcanic_stage_has_custom_sg(tcs_stage_info) &&
         !pvr_volcanic_stage_has_custom_sg(tes_stage_info) &&
         !pvr_volcanic_stage_has_custom_sg(gs_stage_info) &&
         !pvr_volcanic_stage_has_custom_sg(fs_stage_info) &&
         (vs_stage_info || fs_stage_info) &&
         (!has_aux_stages ||
          (device->volcanic.cdm_bisect == PVR_VOLCANIC_CDM_BISECT_FULL &&
           !getenv("PCO_DEBUG_PRINT"))) &&
         pvr_volcanic_hash_graphics_pipeline(device, pipeline, info,
                                             vs_stage_info, tcs_stage_info,
                                             tes_stage_info, gs_stage_info,
                                             fs_stage_info, &fs_data,
                                             init_color_only_discard,
                                             cache_key);

      if (has_cache_key && !pipeline->graphics.fs_sg_shmem_count) {
         bool cache_hit = false;
         struct vk_pipeline_cache_object *obj =
            pvr_volcanic_lookup_binary(device, cache, cache_key, &cache_hit);
         if (obj) {
            struct vk_raw_data_cache_object *raw =
               container_of(obj, struct vk_raw_data_cache_object, base);
            struct pvr_volcanic_gfx_cache_header hdr_val;
            const uint8_t *vs_bin = NULL;
            const uint8_t *fs_bin = NULL;
            const uint8_t *aux_bin = NULL;
            if (pvr_volcanic_deserialize_gfx_cache_entry(raw->data, raw->data_size,
                                                         has_aux_stages, &hdr_val,
                                                         &vs_bin, &fs_bin, &aux_bin)) {
               const struct pvr_volcanic_gfx_cache_header *hdr = &hdr_val;
               struct pvr_volcanic_gfx_aux_cache_header aux_hdr;
               size_t aux_sub_off = 0U;
               bool aux_valid = !has_aux_stages;
               if (has_aux_stages) {
                  aux_valid = pvr_volcanic_deserialize_gfx_aux_header(
                     aux_bin, hdr->aux_size, &aux_hdr, &aux_sub_off);
                  if (aux_valid) {
                     if (aux_hdr.is_tess && aux_hdr.tess_domain > 2U) {
                        aux_valid = false;
                     }
                     size_t off = aux_sub_off;
                     for (uint32_t p = 0U;
                          aux_valid && p < PVR_VOLCANIC_GFX_AUX_PIPE_COUNT;
                          p++) {
                        if (p == PVR_VOLCANIC_GFX_AUX_TESS_GEN) {
                           if ((aux_hdr.sub_pipe_mask & BITFIELD_BIT(p)) ||
                               aux_hdr.sub_pipe_blob_size[p] != 0U) {
                              aux_valid = false;
                              break;
                           }
                           continue;
                        }
                        if (!(aux_hdr.sub_pipe_mask & BITFIELD_BIT(p))) {
                           if (aux_hdr.sub_pipe_blob_size[p] != 0U) {
                              aux_valid = false;
                              break;
                           }
                           continue;
                        }
                        const uint32_t p_sz = aux_hdr.sub_pipe_blob_size[p];
                        if (p_sz == 0U || p_sz > hdr->aux_size - off) {
                           aux_valid = false;
                           break;
                        }
                        struct pvr_volcanic_cs_cache_header cs_hdr;
                        const uint8_t *cs_bin = NULL;
                        if (!pvr_volcanic_deserialize_cs_cache_entry(
                               aux_bin + off, p_sz, &cs_hdr, &cs_bin)) {
                           aux_valid = false;
                           break;
                        }
                        off += p_sz;
                     }
                     if (off != hdr->aux_size)
                        aux_valid = false;
                  }
               }
               if (aux_valid) {
                  const uint32_t slc_align = pvr_get_slc_cache_line_size(dev_info);

                  pipeline->graphics.stage_mask = hdr->stage_mask;
                  pipeline->graphics.vs_nir_instr_count = hdr->vs_nir_instr_count;
                  pipeline->graphics.fs_nir_instr_count = hdr->fs_nir_instr_count;

                  if (hdr->stage_mask & VK_SHADER_STAGE_VERTEX_BIT) {
                     pipeline->graphics.has_xfb = hdr->has_xfb;
                     pipeline->graphics.xfb_buffers_written = hdr->xfb_buffers_written;
                     memcpy(pipeline->graphics.xfb_strides, hdr->xfb_strides,
                            sizeof(hdr->xfb_strides));
                     pipeline->graphics.vs_xfb_range = hdr->vs_xfb_range;
                     for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
                        uint32_t vk_loc = pipeline->graphics.vertex_attribs[a].location;
                        if (vk_loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS) {
                           pipeline->graphics.vertex_attribs[a].vi_start =
                              hdr->vs_attrib_vi_start[vk_loc];
                           pipeline->graphics.vertex_attribs[a].vi_dwords =
                              hdr->vs_attrib_vi_dwords[vk_loc];
                        }
                     }
                     pipeline->graphics.vs_has_psiz = hdr->vs_has_psiz;
                     pipeline->graphics.vs_has_viewport = hdr->vs_has_viewport;
                     pipeline->graphics.vs_has_layer = hdr->vs_has_layer;
                     pipeline->graphics.vs_writes_memory = hdr->vs_writes_memory;
                     pipeline->graphics.pre_raster_writes_memory =
                        hdr->pre_raster_writes_memory;
                     pipeline->graphics.vs_reads_global_mem = hdr->vs_reads_global_mem;
                     pipeline->graphics.vs_uses_non_ubo_desc = hdr->vs_uses_non_ubo_desc;
                     memcpy(pipeline->graphics.vs_non_ubo_bindings,
                            hdr->vs_non_ubo_bindings,
                            sizeof(hdr->vs_non_ubo_bindings));
                     pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);
                     pipeline->graphics.vs_clip_cull_planes = hdr->vs_clip_cull_planes;
                     pipeline->graphics.vs_output_clip_planes = hdr->vs_output_clip_planes;
                     pipeline->graphics.vs_fullscreen_cover = hdr->vs_fullscreen_cover;
                     pipeline->graphics.vs_point_sampler = hdr->vs_point_sampler;
                     pipeline->graphics.vs_usc_temps = hdr->vs_usc_temps;
                     pipeline->graphics.vs_usc_vtxins = hdr->vs_usc_vtxins;
                     pipeline->graphics.vs_usc_vtxouts = hdr->vs_usc_vtxouts;
                     pipeline->graphics.vs_usc_shareds = hdr->vs_usc_shareds;
                     pipeline->graphics.vs_ubo_sh = hdr->vs_ubo_sh;
                     pvr_volcanic_copy_const_pool(pipeline->graphics.vs_const_pool,
                                                  &pipeline->graphics.vs_const_pool_count,
                                                  &pipeline->graphics.vs_const_pool_sh_start,
                                                  hdr->vs_const_pool,
                                                  hdr->vs_const_pool_count,
                                                  hdr->vs_const_pool_sh_start);
                     pipeline->graphics.vs_view_index = hdr->vs_view_index;
                     pipeline->graphics.vs_entry_offset = hdr->vs_entry_offset;
   pipeline->graphics.vs_has_preamble = hdr->vs_has_preamble;
   pipeline->graphics.vs_preamble_offset = hdr->vs_preamble_offset;
   pipeline->graphics.vs_preamble_temps = hdr->vs_preamble_temps;
                     memcpy(pipeline->graphics.vs_desc_set_used, hdr->vs_desc_set_used,
                            sizeof(hdr->vs_desc_set_used));
                     memcpy(pipeline->graphics.vs_desc_set_in_memory,
                            hdr->vs_desc_set_in_memory,
                            sizeof(hdr->vs_desc_set_in_memory));
                     memcpy(pipeline->graphics.vs_desc_set_sh_start, hdr->vs_desc_set_sh_start,
                            sizeof(hdr->vs_desc_set_sh_start));
                     memcpy(pipeline->graphics.vs_desc_set_sh_count, hdr->vs_desc_set_sh_count,
                            sizeof(hdr->vs_desc_set_sh_count));
                     memcpy(pipeline->graphics.vs_desc_set_dyn_sh_start,
                            hdr->vs_desc_set_dyn_sh_start,
                            sizeof(hdr->vs_desc_set_dyn_sh_start));
                     memcpy(pipeline->graphics.vs_desc_set_dyn_sh_count,
                            hdr->vs_desc_set_dyn_sh_count,
                            sizeof(hdr->vs_desc_set_dyn_sh_count));
                     pipeline->graphics.vs_push_const_start = hdr->vs_push_const_start;
                     pipeline->graphics.vs_push_const_count = hdr->vs_push_const_count;
                     pipeline->graphics.vs_scratch_size = hdr->vs_scratch_size;
                     pipeline->graphics.vs_scratch_start = hdr->vs_scratch_start;
                     pipeline->graphics.vs_scratch_count = hdr->vs_scratch_count;
                     pipeline->graphics.vs_spill_size = hdr->vs_spill_size;
                     pipeline->graphics.vs_spill_start = hdr->vs_spill_start;
                     pipeline->graphics.vs_spill_count = hdr->vs_spill_count;
                     pipeline->graphics.vs_subgroup_size =
                        pipeline->target_info.subgroup_size;
                     pipeline->graphics.tcs_subgroup_size =
                        pipeline->target_info.subgroup_size;
                     pipeline->graphics.tes_subgroup_size =
                        pipeline->target_info.subgroup_size;
                     pipeline->graphics.gs_subgroup_size =
                        pipeline->target_info.subgroup_size;
                     pipeline->graphics.vs_f32_linear = hdr->vs_f32_linear;
                     pipeline->graphics.vs_f32_npc = hdr->vs_f32_npc;
                     pipeline->graphics.vs_f32_flat = hdr->vs_f32_flat;

                     pipeline->graphics.vs_binary_copy = vk_alloc2(
                        &device->vk.alloc, pAllocator, hdr->vs_binary_size, 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
                     if (!pipeline->graphics.vs_binary_copy) {
                        result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
                     } else {
                        memcpy(pipeline->graphics.vs_binary_copy, vs_bin, hdr->vs_binary_size);
                        pipeline->graphics.vs_binary_size = hdr->vs_binary_size;
                        result = pvr_gpu_upload_usc(device, vs_bin, hdr->vs_binary_size,
                                                    slc_align,
                                                    &pipeline->graphics.vs_shader_bo);
                        if (result == VK_SUCCESS) {
                           result = pvr_volcanic_upload_vertex_pds_from_info(
                              device, pipeline, &hdr->vertex_pds_info);
                        }
                     }
                  }

                  if (result == VK_SUCCESS && (hdr->stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT)) {
                     pipeline->graphics.is_translucent |= hdr->fs_uses_fbfetch;
                     pipeline->graphics.fs_fragcoord_vp_start = hdr->fs_fragcoord_vp_start;
                     pipeline->graphics.fs_fragcoord_vp_count = hdr->fs_fragcoord_vp_count;
                     pipeline->graphics.fs_blend_consts_start = hdr->fs_blend_consts_start;
                     pipeline->graphics.fs_blend_consts_count = hdr->fs_blend_consts_count;
                     pipeline->graphics.fs_blend_consts_needed = hdr->fs_blend_consts_needed;
                     pipeline->graphics.fs_point_sampler = hdr->fs_point_sampler;
                     pipeline->graphics.fs_ia_sampler = hdr->fs_ia_sampler;
                     pipeline->graphics.fs_usc_temps = hdr->fs_usc_temps;
                     pipeline->graphics.fs_usc_coeffs = hdr->fs_usc_coeffs;
                     pipeline->graphics.fs_usc_shareds = hdr->fs_usc_shareds;
                     pipeline->graphics.fs_ubo_sh = hdr->fs_ubo_sh;
                     pvr_volcanic_copy_const_pool(pipeline->graphics.fs_const_pool,
                                                  &pipeline->graphics.fs_const_pool_count,
                                                  &pipeline->graphics.fs_const_pool_sh_start,
                                                  hdr->fs_const_pool,
                                                  hdr->fs_const_pool_count,
                                                  hdr->fs_const_pool_sh_start);
                     pipeline->graphics.fs_view_index = hdr->fs_view_index;
                     pipeline->graphics.fs_entry_offset = hdr->fs_entry_offset;
                     pipeline->graphics.fs_has_preamble = hdr->fs_has_preamble;
                     pipeline->graphics.fs_preamble_offset = hdr->fs_preamble_offset;
                     pipeline->graphics.fs_preamble_temps = hdr->fs_preamble_temps;
                     pipeline->graphics.fs_uses_w = hdr->fs_uses_w;
                     pipeline->graphics.fs_uses_z = hdr->fs_uses_z;
                     pipeline->graphics.generate_prim_id = hdr->generate_prim_id;
                     pipeline->graphics.fs_uses_depth_feedback = hdr->fs_uses_depth_feedback;
                     pipeline->graphics.fs_uses_discard = hdr->fs_uses_discard;
                     pipeline->graphics.fs_has_discard_or_mask = hdr->fs_has_discard_or_mask;
                     pipeline->graphics.fs_cb_dyn_unsafe |= hdr->fs_cb_dyn_unsafe;
                     pipeline->graphics.fs_writes_memory = hdr->fs_writes_memory;
                     pipeline->graphics.fs_color_write_mask = hdr->fs_color_write_mask;
                     pipeline->graphics.fs_cb_opaque_full_mask &= hdr->fs_cb_opaque_full_mask;
                     pipeline->graphics.fs_uncond_color_mask =
                        (pipeline->graphics.fs_cb_dyn_unsafe ||
                         pipeline->graphics.fs_has_discard_or_mask)
                           ? 0U
                           : (hdr->fs_uncond_color_mask &
                              pipeline->graphics.fs_cb_opaque_full_mask);
                     pipeline->graphics.fs_sample_rate = hdr->fs_sample_rate;
                     memcpy(pipeline->graphics.fs_desc_set_used, hdr->fs_desc_set_used,
                            sizeof(hdr->fs_desc_set_used));
                     memcpy(pipeline->graphics.fs_desc_set_in_memory,
                            hdr->fs_desc_set_in_memory,
                            sizeof(hdr->fs_desc_set_in_memory));
                     memcpy(pipeline->graphics.fs_non_ubo_bindings,
                            hdr->fs_non_ubo_bindings,
                            sizeof(hdr->fs_non_ubo_bindings));
                     pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);
                     memcpy(pipeline->graphics.fs_desc_set_sh_start, hdr->fs_desc_set_sh_start,
                            sizeof(hdr->fs_desc_set_sh_start));
                     memcpy(pipeline->graphics.fs_desc_set_sh_count, hdr->fs_desc_set_sh_count,
                            sizeof(hdr->fs_desc_set_sh_count));
                     memcpy(pipeline->graphics.fs_desc_set_dyn_sh_start,
                            hdr->fs_desc_set_dyn_sh_start,
                            sizeof(hdr->fs_desc_set_dyn_sh_start));
                     memcpy(pipeline->graphics.fs_desc_set_dyn_sh_count,
                            hdr->fs_desc_set_dyn_sh_count,
                            sizeof(hdr->fs_desc_set_dyn_sh_count));
                     pipeline->graphics.fs_push_const_start = hdr->fs_push_const_start;
                     pipeline->graphics.fs_push_const_count = hdr->fs_push_const_count;
                     pipeline->graphics.fs_meta_start = hdr->fs_meta_start;
                     pipeline->graphics.fs_meta_count = hdr->fs_meta_count;
                     pipeline->graphics.fs_tile_buffers_start = hdr->fs_tile_buffers_start;
                     pipeline->graphics.fs_tile_buffers_count = hdr->fs_tile_buffers_count;
                     pipeline->graphics.fs_front_face_op_start = hdr->fs_front_face_op_start;
                     pipeline->graphics.fs_front_face_op_count = hdr->fs_front_face_op_count;
                     pipeline->graphics.fs_scratch_size = hdr->fs_scratch_size;
                     pipeline->graphics.fs_scratch_start = hdr->fs_scratch_start;
                     pipeline->graphics.fs_scratch_count = hdr->fs_scratch_count;
                     pipeline->graphics.fs_spill_size = hdr->fs_spill_size;
                     pipeline->graphics.fs_spill_start = hdr->fs_spill_start;
                     pipeline->graphics.fs_spill_count = hdr->fs_spill_count;
                     pipeline->graphics.fs_subgroup_size =
                        pipeline->target_info.subgroup_size;

                     pipeline->graphics.fs_binary_copy = vk_alloc2(
                        &device->vk.alloc, pAllocator, hdr->fs_binary_size, 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
                     if (!pipeline->graphics.fs_binary_copy) {
                        result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
                     } else {
                        memcpy(pipeline->graphics.fs_binary_copy, fs_bin, hdr->fs_binary_size);
                        pipeline->graphics.fs_binary_size = hdr->fs_binary_size;
                        result = pvr_gpu_upload_usc(device, fs_bin, hdr->fs_binary_size,
                                                    slc_align,
                                                    &pipeline->graphics.fs_shader_bo);
                        if (result == VK_SUCCESS) {
                           const uint32_t cache_samples =
                              (info->pMultisampleState &&
                               info->pMultisampleState->rasterizationSamples)
                                 ? (uint32_t)info->pMultisampleState->rasterizationSamples
                                 : 1U;
                           result = pvr_volcanic_upload_fragment_pds(
                              device, pipeline, hdr->fs_sample_rate, cache_samples);
                        }
                        if (result == VK_SUCCESS)
                           result = pvr_volcanic_upload_coeff_pds(device, pipeline);
                     }
                  }

                  if (result == VK_SUCCESS && has_aux_stages) {
                     pipeline->graphics.topology = aux_hdr.topology;
                     pipeline->graphics.has_gs = aux_hdr.has_gs;
                     pipeline->graphics.gs_input_topology = aux_hdr.gs_input_topology;
                     pipeline->graphics.gs_output_topology = aux_hdr.gs_output_topology;
                     pipeline->graphics.gs_invocations = aux_hdr.gs_invocations;
                     pipeline->graphics.gs_out_dwords = aux_hdr.gs_out_dwords;
                     pipeline->graphics.gs_viewport_dw_plus_one =
                        aux_hdr.gs_viewport_dw_plus_one;
                     pipeline->graphics.gs_out_verts_per_prim =
                        aux_hdr.gs_out_verts_per_prim;
                     pipeline->graphics.gs_slot_capacity = aux_hdr.gs_slot_capacity;
                     pipeline->graphics.vs_gs_out_va_start = aux_hdr.vs_gs_out_va_start;
                     pipeline->graphics.vs_gs_out_va_count = aux_hdr.vs_gs_out_va_count;
                     pipeline->graphics.gs_xfb_streams_written =
                        aux_hdr.gs_xfb_streams_written;
                     memcpy(pipeline->graphics.gs_xfb_buffers, aux_hdr.gs_xfb_buffers,
                            sizeof(aux_hdr.gs_xfb_buffers));
                     memcpy(pipeline->graphics.gs_xfb_strides, aux_hdr.gs_xfb_strides,
                            sizeof(aux_hdr.gs_xfb_strides));
                     memcpy(pipeline->graphics.gs_xfb_stream_dwords,
                            aux_hdr.gs_xfb_stream_dwords,
                            sizeof(aux_hdr.gs_xfb_stream_dwords));
                     pipeline->graphics.gs_xfb_output_count =
                        aux_hdr.gs_xfb_output_count;
                     memcpy(pipeline->graphics.gs_xfb_outputs, aux_hdr.gs_xfb_outputs,
                            sizeof(aux_hdr.gs_xfb_outputs));
                     pipeline->graphics.is_tess = aux_hdr.is_tess;
                     pipeline->graphics.tess_ccw = aux_hdr.tess_ccw;
                     pipeline->graphics.tess_point_mode = aux_hdr.tess_point_mode;
                     pipeline->graphics.tess_has_gs = aux_hdr.tess_has_gs;
                     pipeline->graphics.tess_eval_vs = aux_hdr.tess_eval_vs;
                     pipeline->graphics.tess_use_global_vs = aux_hdr.tess_use_global_vs;
                     pipeline->graphics.tess_domain = aux_hdr.tess_domain;
                     pipeline->graphics.tess_spacing = aux_hdr.tess_spacing;
                     pipeline->graphics.tess_grid_level = aux_hdr.tess_grid_level;
                     pipeline->graphics.tess_max_level =
                        aux_hdr.tess_max_level ? aux_hdr.tess_max_level : 64U;
                     pipeline->graphics.tess_tcs_out_cp = aux_hdr.tess_tcs_out_cp;
                     pipeline->graphics.tess_patch_cp_static =
                        aux_hdr.tess_patch_cp_static;
                     pipeline->graphics.tess_domain_origin_static =
                        aux_hdr.tess_domain_origin_static;
                     pipeline->graphics.tess_vs_out_dwords = aux_hdr.tess_vs_out_dwords;
                     pipeline->graphics.tess_vtx_out_dwords = aux_hdr.tess_vtx_out_dwords;
                     pipeline->graphics.tess_patch_out_dwords =
                        aux_hdr.tess_patch_out_dwords;
                     pipeline->graphics.tess_patch_stride_dw =
                        aux_hdr.tess_patch_stride_dw;
                     pipeline->graphics.tess_tes_out_dwords = aux_hdr.tess_tes_out_dwords;
                     pipeline->graphics.tess_patch_buf_total_dw =
                        aux_hdr.tess_patch_buf_total_dw;

                     struct pvr_volcanic_pipeline **sub_dsts[PVR_VOLCANIC_GFX_AUX_PIPE_COUNT] = {
                        &pipeline->graphics.tcs_cs_pipeline,
                        NULL, /* tess_gen_pipeline is device-shared. */
                        &pipeline->graphics.tes_cs_pipeline,
                        &pipeline->graphics.gs_cs_pipeline,
                     };
                     size_t off = aux_sub_off;
                     for (uint32_t p = 0U;
                          result == VK_SUCCESS && p < PVR_VOLCANIC_GFX_AUX_PIPE_COUNT;
                          p++) {
                        if (!(aux_hdr.sub_pipe_mask & BITFIELD_BIT(p)))
                           continue;
                        assert(sub_dsts[p] != NULL);
                        struct pvr_volcanic_cs_cache_header cs_hdr;
                        const uint8_t *cs_bin = NULL;
                        const bool ok = pvr_volcanic_deserialize_cs_cache_entry(
                           aux_bin + off, aux_hdr.sub_pipe_blob_size[p],
                           &cs_hdr, &cs_bin);
                        if (!ok) {
                           result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
                           break;
                        }
                        struct pvr_volcanic_pipeline *sub_pipe = vk_object_zalloc(
                           &device->vk, pAllocator, sizeof(*sub_pipe),
                           VK_OBJECT_TYPE_PIPELINE);
                        if (!sub_pipe) {
                           result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
                           break;
                        }
                        sub_pipe->type = PVR_PIPELINE_TYPE_COMPUTE;
                        sub_pipe->compute.storage_image_unknown = true;
                        if (pipeline->layout)
                           sub_pipe->layout = vk_pipeline_layout_ref(pipeline->layout);
                        pco_get_target_info(dev_info, &sub_pipe->target_info);
                        result = pvr_volcanic_restore_cs_pipeline(
                           device, sub_pipe, &cs_hdr, cs_bin, pAllocator);
                        if (result != VK_SUCCESS) {
                           PVR_PER_ARCH(DestroyPipeline)(
                              _device, pvr_volcanic_pipeline_to_handle(sub_pipe),
                              pAllocator);
                           break;
                        }
                        *sub_dsts[p] = sub_pipe;
                        off += aux_hdr.sub_pipe_blob_size[p];
                     }
                     if (result == VK_SUCCESS && aux_hdr.is_tess) {
                        result = pvr_volcanic_get_tess_gen_pipeline(
                           device, aux_hdr.tess_domain,
                           &pipeline->graphics.tess_gen_pipeline);
                     }
                  }

                  vk_pipeline_cache_object_unref(&device->vk, obj);
                  if (result != VK_SUCCESS)
                     goto fail;
                  memcpy(pipeline->graphics.storage_image_used,
                         hdr->storage_image_used,
                         sizeof(hdr->storage_image_used));
                  memcpy(pipeline->graphics.storage_image_writable,
                         hdr->storage_image_writable,
                         sizeof(hdr->storage_image_writable));
                  pipeline->graphics.storage_image_unknown =
                     hdr->storage_image_unknown;
                  pipeline->graphics.storage_image_scanned = true;
                  pipeline->binary_encoded = true;
                  ralloc_free(mem_ctx);
                  pvr_volcanic_write_pipeline_feedback(
                     info->pNext, info->stageCount, pipeline_start_ns, NULL,
                     has_app_cache && cache_hit, true);
                  pPipelines[i] = pvr_volcanic_pipeline_to_handle(pipeline);
                  continue;
               }
            }
            vk_pipeline_cache_evict_object(cache, obj);
            vk_pipeline_cache_object_unref(&device->vk, obj);
         }
      }

      if (pipeline->pipeline_flags &
          VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
         result = VK_PIPELINE_COMPILE_REQUIRED;
         goto fail;
      }

      diag_gfx_tok = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_COMPILE);
      pvr_volcanic_diag_compile_begin_stage(NULL);
      for (uint32_t s = 0; info->pStages && s < info->stageCount; s++) {
         const VkPipelineShaderStageCreateInfo *stage_info = &info->pStages[s];
         const int64_t stage_start_ns = os_time_get_nano();
         const bool stage_robust =
            pvr_volcanic_pipeline_robust_buffer_access(device,
                                                       info->pNext,
                                                       stage_info->pNext);
         nir_shader *nir = NULL;
         pvr_volcanic_diag_compile_begin_stage(stage_info);
         result = vk_pipeline_shader_stage_to_nir(&device->vk,
                                                  pipeline->pipeline_flags,
                                                  stage_info,
                                                  pco_ctx_spirv_options(ctx),
                                                  pco_ctx_nir_options(ctx),
                                                  mem_ctx,
                                                  &nir);
         if (result == VK_SUCCESS && !nir)
            result = VK_ERROR_INITIALIZATION_FAILED;
         if (result != VK_SUCCESS) {
            pvr_volcanic_diag_compile_end_stage();
            break;
         }

         pipeline->graphics.stage_mask |= stage_info->stage;
         if (stage_info->stage == VK_SHADER_STAGE_VERTEX_BIT) {
            vs_stage_robust = stage_robust;
            if (gs_stage_info || tcs_stage_info || tes_stage_info) {
               /* Keep raw VS NIR for compute-lowered Tess / VS+GS fusion below. */
               vs_nir = nir;
               pvr_volcanic_scan_graphics_storage(pipeline, vs_nir,
                                                  pipeline->layout);
            } else {
               vs_data.common.robust_buffer_access = stage_robust;
               pco_preprocess_nir(ctx, nir, &vs_data);
               pvr_volcanic_scan_graphics_storage(pipeline, nir,
                                                  pipeline->layout);
               result = pvr_volcanic_lower_xfb(nir, &vs_data, pipeline);
               if (result != VK_SUCCESS) {
                  pvr_volcanic_diag_compile_end_stage();
                  break;
               }
               result = pvr_volcanic_init_descriptors(device, &vs_data, nir,
                                                      pipeline->layout, mem_ctx);
               if (result != VK_SUCCESS) {
                  pvr_volcanic_diag_compile_end_stage();
                  break;
               }
               pvr_volcanic_init_vertex_data(&vs_data, info);
               pipeline->graphics.vs_nir_instr_count =
                  pvr_volcanic_count_nir_instrs(nir);
               vs_nir = nir;
            }
         } else if (stage_info->stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
            tcs_stage_robust = stage_robust;
            tcs_nir = nir;
            pvr_volcanic_scan_graphics_storage(pipeline, tcs_nir,
                                               pipeline->layout);
         } else if (stage_info->stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
            tes_stage_robust = stage_robust;
            tes_nir = nir;
            pvr_volcanic_scan_graphics_storage(pipeline, tes_nir,
                                               pipeline->layout);
         } else if (stage_info->stage == VK_SHADER_STAGE_GEOMETRY_BIT) {
            gs_stage_robust = stage_robust;
            gs_nir = nir;
            pvr_volcanic_scan_graphics_storage(pipeline, gs_nir,
                                               pipeline->layout);
         } else if (stage_info->stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
            fs_stage_robust = stage_robust;
            fs_data.common.robust_buffer_access = stage_robust;
            pco_preprocess_nir(ctx, nir, &fs_data);
            pvr_volcanic_scan_graphics_storage(pipeline, nir, pipeline->layout);
            result = pvr_volcanic_init_descriptors(device, &fs_data, nir,
                                                   pipeline->layout, mem_ctx);
            if (result != VK_SUCCESS) {
               pvr_volcanic_diag_compile_end_stage();
               break;
            }
            pipeline->graphics.fs_nir_instr_count =
               pvr_volcanic_count_nir_instrs(nir);
            fs_nir = nir;
         }
         pvr_volcanic_diag_compile_end_stage();
         if (s < ARRAY_SIZE(stage_durations)) {
            stage_durations[s] =
               (uint64_t)MAX2(os_time_get_nano() - stage_start_ns, 0);
         }
      }

      if (result == VK_SUCCESS && (tcs_nir || tes_nir)) {
         if (!vs_nir || !tcs_nir || !tes_nir) {
            result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
            goto fail;
         }
         const nir_shader *pre_rast_nirs[4] = { vs_nir, tcs_nir, tes_nir, gs_nir };
         pvr_volcanic_gather_pre_rast_hazard_info(
            pipeline, pre_rast_nirs, ARRAY_SIZE(pre_rast_nirs), pipeline->layout);
         pipeline->graphics.tcs_subgroup_size =
            tcs_nir->info.api_subgroup_size ? tcs_nir->info.api_subgroup_size
                                            : pipeline->target_info.subgroup_size;
         pipeline->graphics.tes_subgroup_size =
            tes_nir->info.api_subgroup_size ? tes_nir->info.api_subgroup_size
                                            : pipeline->target_info.subgroup_size;
         if (gs_nir) {
            pipeline->graphics.gs_subgroup_size =
               gs_nir->info.api_subgroup_size ? gs_nir->info.api_subgroup_size
                                              : pipeline->target_info.subgroup_size;
         }
         nir_shader *post_tess_vs = NULL;
         pco_data post_tess_vs_data = { 0 };
         result = pvr_volcanic_build_tess_shaders(
            device, pipeline, info, vs_nir, tcs_nir, tes_nir, gs_nir, fs_nir,
            vs_stage_robust, tcs_stage_robust, tes_stage_robust, gs_stage_robust,
            pAllocator, mem_ctx, &post_tess_vs, &post_tess_vs_data);
         if (result != VK_SUCCESS)
            goto fail;
         vs_nir = post_tess_vs;
         vs_data = post_tess_vs_data;
         pco_preprocess_nir(ctx, vs_nir, &vs_data);
         result = pvr_volcanic_lower_xfb(vs_nir, &vs_data, pipeline);
         if (result != VK_SUCCESS)
            goto fail;
         result = pvr_volcanic_init_descriptors(device, &vs_data, vs_nir,
                                                pipeline->layout, mem_ctx);
         if (result != VK_SUCCESS)
            goto fail;
         pipeline->graphics.vs_nir_instr_count =
            pvr_volcanic_count_nir_instrs(vs_nir);
      } else if (result == VK_SUCCESS && gs_nir) {
         if (!vs_nir) {
            result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
            goto fail;
         }
         const nir_shader *pre_rast_nirs[2] = { vs_nir, gs_nir };
         pvr_volcanic_gather_pre_rast_hazard_info(
            pipeline, pre_rast_nirs, ARRAY_SIZE(pre_rast_nirs), pipeline->layout);
         pipeline->graphics.gs_subgroup_size =
            gs_nir->info.api_subgroup_size ? gs_nir->info.api_subgroup_size
                                           : pipeline->target_info.subgroup_size;
         nir_shader *post_gs_vs = NULL;
         pco_data post_gs_vs_data = { 0 };
         result = pvr_volcanic_build_gs_shaders(
            device, pipeline, info, vs_nir, gs_nir, fs_nir,
            vs_stage_robust, gs_stage_robust, pAllocator, mem_ctx,
            &post_gs_vs, &post_gs_vs_data);
         if (result != VK_SUCCESS)
            goto fail;
         vs_nir = post_gs_vs;
         vs_data = post_gs_vs_data;
         pco_preprocess_nir(ctx, vs_nir, &vs_data);
         result = pvr_volcanic_lower_xfb(vs_nir, &vs_data, pipeline);
         if (result != VK_SUCCESS)
            goto fail;
         result = pvr_volcanic_init_descriptors(device, &vs_data, vs_nir,
                                                pipeline->layout, mem_ctx);
         if (result != VK_SUCCESS)
            goto fail;
         pipeline->graphics.vs_nir_instr_count =
            pvr_volcanic_count_nir_instrs(vs_nir);
      }

      const bool allow_psiz = pvr_volcanic_pipeline_allow_psiz(pipeline);
      if (result == VK_SUCCESS && vs_nir && fs_nir) {
         pvr_volcanic_diag_compile_set_link_pair(vs_stage_info, fs_stage_info);
         pco_link_nir(ctx, vs_nir, fs_nir, &vs_data, &fs_data);
         PVR_DIAG_COMPILE_PHASE(PCO_COMPILE_PHASE_NIR_LINK);
         PVR_DIAG_COMPILE_SUBSTEP(19U);
         pco_rev_link_nir(ctx, vs_nir, fs_nir);
      } else if (result == VK_SUCCESS && vs_nir && !fs_nir && !pipeline->graphics.has_xfb) {
         if (pvr_volcanic_strip_depth_only_vs_outputs(ctx, vs_nir, &vs_data, allow_psiz)) {
            memset(vs_data.common.desc_sets, 0, sizeof(vs_data.common.desc_sets));
            result = pvr_volcanic_init_descriptors(device, &vs_data, vs_nir,
                                                   pipeline->layout, mem_ctx);
            if (result != VK_SUCCESS)
               goto fail;
            pipeline->graphics.vs_nir_instr_count =
               pvr_volcanic_count_nir_instrs(vs_nir);
         }
      }

      if (result != VK_SUCCESS)
         goto fail;

      bool fs_has_pre_lower = false;
      struct pvr_volcanic_pre_pp_src fs_pre_lower_src = { 0 };
      pco_data fs_pre_data = { 0 };
      unsigned fs_clip_xy_loc = ~0U;
      const uint32_t fs_vp_start = pipeline->graphics.fs_fragcoord_vp_start;
      const uint32_t fs_vp_count = pipeline->graphics.fs_fragcoord_vp_count;
      if (fs_nir && pvr_volcanic_draw_desc_promoted(&fs_data)) {
         fs_has_pre_lower = true;
         if (has_aux_stages && !fs_nir->info.internal) {
            fs_pre_lower_src.cloned_nir = nir_shader_clone(mem_ctx, fs_nir);
            if (!fs_pre_lower_src.cloned_nir) {
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail;
            }
         } else {
            fs_pre_lower_src = (struct pvr_volcanic_pre_pp_src){
               .rebuild = pvr_volcanic_rebuild_linked_pre_pp,
               .device = device,
               .ctx = ctx,
               .pipeline = pipeline,
               .info = info,
               .pipeline_flags = pipeline->pipeline_flags,
               .vs_stage = vs_stage_info,
               .fs_stage = fs_stage_info,
               .vs_layout = pipeline->layout,
               .fs_layout = pipeline->layout,
               .fs_data_init = &gfx_fs_data_init,
               .is_fs = true,
               .stop_before_lower = true,
               .vs_robust = vs_stage_robust,
               .fs_robust = fs_stage_robust,
            };
         }
         pvr_volcanic_save_draw_desc_data(&fs_pre_data, &fs_data, mem_ctx);
      }

      if (fs_nir) {
         pvr_volcanic_save_clamp_state(device, pipeline, vs_nir, fs_nir,
                                       &fs_data, pipeline->layout);
         PVR_DIAG_COMPILE_PHASE(PCO_COMPILE_PHASE_NIR_LINK);
         PVR_DIAG_COMPILE_SUBSTEP(20U);
         lower_fragment(pipeline, ctx, vs_nir, fs_nir, &fs_data);
      }

      if (result == VK_SUCCESS && vs_nir) {
         bool vs_has_pre_lower = false;
         struct pvr_volcanic_pre_pp_src vs_pre_lower_src = { 0 };
         pco_data vs_pre_data = { 0 };
         const pco_range vs_view_index_saved = pipeline->graphics.vs_view_index;
         if (pvr_volcanic_draw_desc_promoted(&vs_data)) {
            vs_has_pre_lower = true;
            if (has_aux_stages && !vs_nir->info.internal) {
               vs_pre_lower_src.cloned_nir = nir_shader_clone(mem_ctx, vs_nir);
               if (!vs_pre_lower_src.cloned_nir) {
                  result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
                  goto fail;
               }
            } else {
               vs_pre_lower_src = (struct pvr_volcanic_pre_pp_src){
                  .rebuild = pvr_volcanic_rebuild_linked_pre_pp,
                  .device = device,
                  .ctx = ctx,
                  .pipeline = pipeline,
                  .info = info,
                  .pipeline_flags = pipeline->pipeline_flags,
                  .vs_stage = vs_stage_info,
                  .fs_stage = fs_stage_info,
                  .vs_layout = pipeline->layout,
                  .fs_layout = pipeline->layout,
                  .fs_data_init = &gfx_fs_data_init,
                  .is_fs = false,
                  .stop_before_lower = true,
                  .vs_robust = vs_stage_robust,
                  .fs_robust = fs_stage_robust,
                  .depth_only = !fs_nir,
                  .has_xfb = pipeline->graphics.has_xfb,
                  .allow_psiz = allow_psiz,
               };
            }
            pvr_volcanic_save_draw_desc_data(&vs_pre_data, &vs_data, mem_ctx);
         }
         pipeline->graphics.vs_fullscreen_cover =
            has_aux_stages ? 0U : pvr_volcanic_vs_analyze_fullscreen_cover(vs_nir);
         pco_lower_nir(ctx, vs_nir, &vs_data);
         if (fs_nir) {
            PVR_DIAG_COMPILE_PHASE(PCO_COMPILE_PHASE_NIR_LINK);
            PVR_DIAG_COMPILE_SUBSTEP(21U);
            result = link_fragcoord_xy(pipeline, vs_nir, fs_nir, &fs_data);
            if (result != VK_SUCCESS)
               goto fail;
            fs_clip_xy_loc = pvr_volcanic_fs_clip_xy_loc(fs_nir);
            if (pipeline->graphics.clamp_state)
               pipeline->graphics.clamp_state->clip_xy_loc = fs_clip_xy_loc;
         }
         pco_data vs_pre_pp_data = { 0 };
         pvr_volcanic_save_draw_pre_pp_data(vs_nir, &vs_data, &vs_pre_pp_data, mem_ctx);
         struct pvr_volcanic_pre_pp_src vs_pre_pp_src = {
            .rebuild = has_aux_stages ? NULL : pvr_volcanic_rebuild_linked_pre_pp,
            .cloned_nir = (has_aux_stages && !vs_nir->info.internal)
               ? nir_shader_clone(mem_ctx, vs_nir) : NULL,
            .device = device,
            .ctx = ctx,
            .pipeline = pipeline,
            .info = info,
            .pipeline_flags = pipeline->pipeline_flags,
            .vs_stage = vs_stage_info,
            .fs_stage = fs_stage_info,
            .vs_layout = pipeline->layout,
            .fs_layout = pipeline->layout,
            .fs_data_init = &gfx_fs_data_init,
            .is_fs = false,
            .vs_robust = vs_stage_robust,
            .fs_robust = fs_stage_robust,
            .depth_only = !fs_nir,
            .has_xfb = pipeline->graphics.has_xfb,
            .allow_psiz = allow_psiz,
            .clip_xy_loc = fs_clip_xy_loc,
            .gpl_vs_clip_xy_loc = ~0U,
         };
         pco_postprocess_nir(ctx, vs_nir, &vs_data);
         if (!allow_psiz)
            pvr_volcanic_strip_output(vs_nir, VARYING_SLOT_PSIZ);
         PVR_DIAG_COMPILE_PHASE(PCO_COMPILE_PHASE_NIR_LINK);
         PVR_DIAG_COMPILE_SUBSTEP(22U);
         pvr_volcanic_setup_vertex_data(&vs_data, vs_nir, pipeline->layout,
                                        pipeline, fs_nir, allow_psiz);
         pvr_volcanic_setup_ubo_sh_spans(&vs_data, vs_nir, pipeline->layout,
                                         &pipeline->graphics.vs_ubo_sh);
         if (vs_has_pre_lower && pvr_volcanic_draw_shareds_over_budget(&vs_data)) {
            vs_nir = pvr_volcanic_resolve_pre_pp_nir(&vs_pre_lower_src, mem_ctx);
            if (!vs_nir) {
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail;
            }
            vs_data = vs_pre_data;
            pipeline->graphics.vs_view_index = vs_view_index_saved;
            pvr_volcanic_keep_draw_desc_in_memory(&vs_data);
            pco_lower_nir(ctx, vs_nir, &vs_data);
            if (fs_nir)
               pvr_volcanic_reapply_vs_fragcoord_xy(vs_nir, fs_clip_xy_loc);
            vs_pre_pp_src.desc_in_memory = true;
            if (has_aux_stages && !vs_nir->info.internal)
               vs_pre_pp_src.cloned_nir = nir_shader_clone(mem_ctx, vs_nir);
            pvr_volcanic_save_draw_pre_pp_data(vs_nir, &vs_data, &vs_pre_pp_data, mem_ctx);
            pco_postprocess_nir(ctx, vs_nir, &vs_data);
            if (!allow_psiz)
               pvr_volcanic_strip_output(vs_nir, VARYING_SLOT_PSIZ);
            pvr_volcanic_setup_vertex_data(&vs_data, vs_nir, pipeline->layout,
                                           pipeline, fs_nir, allow_psiz);
            pvr_volcanic_setup_ubo_sh_spans(&vs_data, vs_nir, pipeline->layout,
                                            &pipeline->graphics.vs_ubo_sh);
         }
         if (capture_ir) {
            pipeline->graphics.vs_nir_str = nir_shader_as_str(vs_nir, NULL);
            if (!pipeline->graphics.vs_nir_str) {
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail;
            }
         }

         pvr_volcanic_diag_compile_begin_stage(vs_stage_info);
         nir_shader *vs_nir_before_retry = vs_nir;
         pco_shader *vs_shader = pvr_volcanic_compile_vertex_with_retry(
            ctx, pipeline, fs_nir, pipeline->layout, !allow_psiz, allow_psiz, false,
            &vs_nir, &vs_data, &vs_pre_pp_src, &vs_pre_pp_data, mem_ctx);
         if (capture_ir && vs_nir != vs_nir_before_retry) {
            ralloc_free(pipeline->graphics.vs_nir_str);
            pipeline->graphics.vs_nir_str = nir_shader_as_str(vs_nir, NULL);
            if (!pipeline->graphics.vs_nir_str) {
               pvr_volcanic_diag_compile_end_stage();
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail;
            }
         }
         result = pvr_volcanic_upload_encoded_graphics_shader(device, pAllocator, vs_shader,
            &pipeline->graphics.vs_shader_bo, &pipeline->graphics.vs_binary_copy,
            &pipeline->graphics.vs_binary_size);
         pvr_volcanic_diag_compile_end_stage();
         if (result != VK_SUCCESS)
            goto fail;
         const pco_data *sdata = pco_shader_data(vs_shader);

         pipeline->graphics.vs_usc_temps = sdata->common.temps;
         pipeline->graphics.vs_usc_vtxins = sdata->common.vtxins;
         pipeline->graphics.vs_usc_vtxouts = sdata->vs.vtxouts;
         pipeline->graphics.vs_usc_shareds = sdata->common.shareds;
         pvr_volcanic_copy_const_pool(pipeline->graphics.vs_const_pool,
                                      &pipeline->graphics.vs_const_pool_count,
                                      &pipeline->graphics.vs_const_pool_sh_start,
                                      sdata->common.const_pool,
                                      sdata->common.const_pool_count,
                                      sdata->common.const_pool_sh_start);
         pipeline->graphics.vs_point_sampler = sdata->common.point_sampler;
         pipeline->graphics.vs_entry_offset = sdata->common.entry_offset;
   pipeline->graphics.vs_has_preamble = sdata->common.uses.preamble;
   pipeline->graphics.vs_preamble_offset = sdata->common.preamble_offset;
   pipeline->graphics.vs_preamble_temps = sdata->common.preamble_temps;
         for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
            pipeline->graphics.vs_desc_set_used[s] =
               sdata->common.desc_sets[s].used;
            pipeline->graphics.vs_desc_set_in_memory[s] =
               sdata->common.desc_sets[s].in_memory;
            pipeline->graphics.vs_desc_set_sh_start[s] =
               sdata->common.desc_sets[s].range.start;
            pipeline->graphics.vs_desc_set_sh_count[s] =
               sdata->common.desc_sets[s].range.count;
            pipeline->graphics.vs_desc_set_dyn_sh_start[s] =
               sdata->common.desc_sets[s].dynamic_range.start;
            pipeline->graphics.vs_desc_set_dyn_sh_count[s] =
               sdata->common.desc_sets[s].dynamic_range.count;
         }
         pipeline->graphics.vs_push_const_start =
            sdata->common.push_consts.range.start;
         pipeline->graphics.vs_push_const_count =
            sdata->common.push_consts.range.count;
         pipeline->graphics.vs_scratch_size = sdata->common.scratch;
         pipeline->graphics.vs_scratch_start = sdata->common.scratch_info.start;
         pipeline->graphics.vs_scratch_count = sdata->common.scratch_info.count;
         pipeline->graphics.vs_spill_size = sdata->common.spilled_temps * sizeof(uint32_t);
         pipeline->graphics.vs_spill_start = sdata->common.spill_info.start;
         pipeline->graphics.vs_spill_count = sdata->common.spill_info.count;
         pipeline->graphics.vs_subgroup_size =
            vs_nir->info.api_subgroup_size ? vs_nir->info.api_subgroup_size
                                           : pipeline->target_info.subgroup_size;
         pipeline->graphics.vs_sg_shmem_size = sdata->vs.global_shmem_size;
         pipeline->graphics.vs_sg_shmem_start = sdata->vs.shmem.start;
         pipeline->graphics.vs_sg_shmem_count = sdata->vs.shmem.count;
         pipeline->graphics.vs_f32_linear = sdata->vs.f32_smooth;
         pipeline->graphics.vs_f32_npc = sdata->vs.f32_npc;
         pipeline->graphics.vs_f32_flat = sdata->vs.f32_flat;
         if (!pipeline->graphics.is_tess && !pipeline->graphics.has_gs) {
            pipeline->graphics.vs_writes_memory |= vs_nir->info.writes_memory;
            pipeline->graphics.vs_reads_global_mem |=
               pvr_volcanic_nir_uses_global_mem(vs_nir);
            pipeline->graphics.vs_uses_non_ubo_desc =
               pvr_volcanic_uses_non_ubo_descriptors(&sdata->common);
            pvr_volcanic_fill_vs_non_ubo_bindings(
               pipeline->graphics.vs_non_ubo_bindings, &sdata->common);
            pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);
         }

         result = pvr_volcanic_upload_vertex_pds(device, pipeline, sdata);
      }

      if (result == VK_SUCCESS && fs_nir) {
         if (pipeline->graphics.clamp_state)
            pipeline->graphics.clamp_state->vs_data.vs = vs_data.vs;
         pco_data fs_pre_pp_data = { 0 };
         pvr_volcanic_save_draw_pre_pp_data(fs_nir, &fs_data, &fs_pre_pp_data, mem_ctx);
         struct pvr_volcanic_pre_pp_src fs_pre_pp_src = {
            .rebuild = has_aux_stages ? NULL : pvr_volcanic_rebuild_linked_pre_pp,
            .cloned_nir = (has_aux_stages && !fs_nir->info.internal)
               ? nir_shader_clone(mem_ctx, fs_nir) : NULL,
            .device = device,
            .ctx = ctx,
            .pipeline = pipeline,
            .info = info,
            .pipeline_flags = pipeline->pipeline_flags,
            .vs_stage = vs_stage_info,
            .fs_stage = fs_stage_info,
            .vs_layout = pipeline->layout,
            .fs_layout = pipeline->layout,
            .fs_data_init = &gfx_fs_data_init,
            .is_fs = true,
            .vs_robust = vs_stage_robust,
            .fs_robust = fs_stage_robust,
            .vp_start = fs_vp_start,
            .vp_count = fs_vp_count,
            .clip_xy_loc = fs_clip_xy_loc,
         };
         pco_postprocess_nir(ctx, fs_nir, &fs_data);
         PVR_DIAG_COMPILE_PHASE(PCO_COMPILE_PHASE_NIR_LINK);
         PVR_DIAG_COMPILE_SUBSTEP(23U);
         pvr_volcanic_setup_fragment_data(&device->pdevice->dev_info,
                                          pipeline, &fs_data, &vs_data, fs_nir,
                                          pipeline->layout);
         PVR_DIAG_COMPILE_AUX(0U, 0U);
         if (pvr_volcanic_nir_uses_intrinsic(fs_nir, nir_intrinsic_load_packed_sample_location_pco) &&
             fs_data.fs.sample_locations.count == 0U) {
            mesa_loge("pvr/volcanic: gl_SamplePosition requires sample-location shared table (unsupported)");
            result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
            goto fail;
         }
         pvr_volcanic_setup_ubo_sh_spans(&fs_data, fs_nir, pipeline->layout,
                                         &pipeline->graphics.fs_ubo_sh);
         if (fs_has_pre_lower && pvr_volcanic_draw_shareds_over_budget(&fs_data)) {
            fs_nir = pvr_volcanic_resolve_pre_pp_nir(&fs_pre_lower_src, mem_ctx);
            if (!fs_nir) {
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail;
            }
            fs_data = fs_pre_data;
            pvr_volcanic_keep_draw_desc_in_memory(&fs_data);
            pipeline->graphics.fs_fragcoord_vp_start = fs_vp_start;
            pipeline->graphics.fs_fragcoord_vp_count = fs_vp_count;
            lower_fragment(pipeline, ctx, vs_nir, fs_nir, &fs_data);
            if (vs_nir)
               pvr_volcanic_reapply_fs_fragcoord_xy(pipeline, fs_nir, &fs_data,
                                                    fs_clip_xy_loc);
            fs_pre_pp_src.desc_in_memory = true;
            if (has_aux_stages && !fs_nir->info.internal)
               fs_pre_pp_src.cloned_nir = nir_shader_clone(mem_ctx, fs_nir);
            pvr_volcanic_save_draw_pre_pp_data(fs_nir, &fs_data, &fs_pre_pp_data, mem_ctx);
            pco_postprocess_nir(ctx, fs_nir, &fs_data);
            pvr_volcanic_setup_fragment_data(&device->pdevice->dev_info,
                                             pipeline, &fs_data, &vs_data, fs_nir,
                                             pipeline->layout);
            if (pvr_volcanic_nir_uses_intrinsic(fs_nir, nir_intrinsic_load_packed_sample_location_pco) &&
                fs_data.fs.sample_locations.count == 0U) {
               mesa_loge("pvr/volcanic: gl_SamplePosition requires sample-location shared table (unsupported)");
               result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
               goto fail;
            }
            pvr_volcanic_setup_ubo_sh_spans(&fs_data, fs_nir, pipeline->layout,
                                            &pipeline->graphics.fs_ubo_sh);
         }
         if (capture_ir) {
            pipeline->graphics.fs_nir_str = nir_shader_as_str(fs_nir, NULL);
            if (!pipeline->graphics.fs_nir_str) {
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail;
            }
         }

         pvr_volcanic_diag_compile_begin_stage(fs_stage_info);
         nir_shader *fs_nir_before_retry = fs_nir;
         pco_shader *fs_shader = pvr_volcanic_compile_fragment_with_retry(
            ctx, &device->pdevice->dev_info, pipeline, &vs_data, pipeline->layout,
            false, ~0U, &fs_nir, &fs_data, &fs_pre_pp_src, &fs_pre_pp_data, mem_ctx);
         if (capture_ir && fs_nir != fs_nir_before_retry) {
            ralloc_free(pipeline->graphics.fs_nir_str);
            pipeline->graphics.fs_nir_str = nir_shader_as_str(fs_nir, NULL);
            if (!pipeline->graphics.fs_nir_str) {
               pvr_volcanic_diag_compile_end_stage();
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail;
            }
         }
         result = pvr_volcanic_upload_encoded_graphics_shader(device, pAllocator, fs_shader,
            &pipeline->graphics.fs_shader_bo, &pipeline->graphics.fs_binary_copy,
            &pipeline->graphics.fs_binary_size);
         pvr_volcanic_diag_compile_end_stage();
         if (result != VK_SUCCESS)
            goto fail;
         const pco_data *sdata = pco_shader_data(fs_shader);

         pipeline->graphics.fs_usc_temps = sdata->common.temps;
         pipeline->graphics.fs_usc_coeffs = sdata->common.coeffs;
         pipeline->graphics.fs_usc_shareds = sdata->common.shareds;
         pvr_volcanic_copy_const_pool(pipeline->graphics.fs_const_pool,
                                      &pipeline->graphics.fs_const_pool_count,
                                      &pipeline->graphics.fs_const_pool_sh_start,
                                      sdata->common.const_pool,
                                      sdata->common.const_pool_count,
                                      sdata->common.const_pool_sh_start);
         pipeline->graphics.fs_point_sampler = sdata->common.point_sampler;
         pipeline->graphics.fs_entry_offset = sdata->common.entry_offset;
   pipeline->graphics.fs_has_preamble = sdata->common.uses.preamble;
   pipeline->graphics.fs_preamble_offset = sdata->common.preamble_offset;
   pipeline->graphics.fs_preamble_temps = sdata->common.preamble_temps;
         pipeline->graphics.fs_uses_w = sdata->fs.uses.w;
         pipeline->graphics.fs_uses_z = sdata->fs.uses.z;
         pipeline->graphics.fs_uses_depth_feedback =
            !sdata->fs.uses.no_isp_feedback && sdata->fs.uses.depth_feedback;
         pipeline->graphics.fs_uses_discard =
            !sdata->fs.uses.no_isp_feedback && sdata->fs.uses.discard;
         pipeline->graphics.fs_has_discard_or_mask |=
            sdata->fs.uses.discard || sdata->fs.uses.fbfetch ||
            pipeline->graphics.alpha_to_coverage;
         pipeline->graphics.fs_writes_memory = fs_nir->info.writes_memory;
         pipeline->graphics.fs_color_write_mask =
            pvr_volcanic_map_color_write_mask(
               pipeline, pvr_volcanic_fs_color_output_mask(fs_nir));
         if (pipeline->graphics.fs_has_discard_or_mask)
            pipeline->graphics.fs_uncond_color_mask = 0U;
         fs_uses_fbfetch = sdata->fs.uses.fbfetch;
         pipeline->graphics.is_translucent |= fs_uses_fbfetch;
         /* Record per-set FS shared-register descriptor ranges and the
          * fs.meta range for the draw-time SH upload (draw walks every
          * used set 0..3, not just set 0). */
         for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
            pipeline->graphics.fs_desc_set_used[s] =
               sdata->common.desc_sets[s].used;
            pipeline->graphics.fs_desc_set_in_memory[s] =
               sdata->common.desc_sets[s].in_memory;
            pipeline->graphics.fs_desc_set_sh_start[s] =
               sdata->common.desc_sets[s].range.start;
            pipeline->graphics.fs_desc_set_sh_count[s] =
               sdata->common.desc_sets[s].range.count;
            pipeline->graphics.fs_desc_set_dyn_sh_start[s] =
               sdata->common.desc_sets[s].dynamic_range.start;
            pipeline->graphics.fs_desc_set_dyn_sh_count[s] =
               sdata->common.desc_sets[s].dynamic_range.count;
         }
         pvr_volcanic_fill_vs_non_ubo_bindings(
            pipeline->graphics.fs_non_ubo_bindings, &sdata->common);
         pvr_volcanic_refresh_gfx_non_ubo_set_mask(pipeline);
         pipeline->graphics.fs_push_const_start =
            sdata->common.push_consts.range.start;
         pipeline->graphics.fs_push_const_count =
            sdata->common.push_consts.range.count;
         pipeline->graphics.fs_ia_sampler = sdata->common.ia_sampler;
         pipeline->graphics.fs_blend_consts_start = sdata->fs.blend_consts.start;
         pipeline->graphics.fs_blend_consts_count = sdata->fs.blend_consts.count;
         pipeline->graphics.fs_blend_consts_needed = sdata->fs.blend_consts_needed;
         pipeline->graphics.fs_meta_start = sdata->fs.meta.start;
         pipeline->graphics.fs_meta_count = sdata->fs.meta.count;
         pipeline->graphics.fs_tile_buffers_start = sdata->fs.tile_buffers.start;
         pipeline->graphics.fs_tile_buffers_count = sdata->fs.tile_buffers.count;
         pipeline->graphics.fs_front_face_op_start =
            sdata->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].start;
         pipeline->graphics.fs_front_face_op_count =
            sdata->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count;
         pipeline->graphics.fs_scratch_size = sdata->common.scratch;
         pipeline->graphics.fs_scratch_start = sdata->common.scratch_info.start;
         pipeline->graphics.fs_scratch_count = sdata->common.scratch_info.count;
         pipeline->graphics.fs_spill_size = sdata->common.spilled_temps * sizeof(uint32_t);
         pipeline->graphics.fs_spill_start = sdata->common.spill_info.start;
         pipeline->graphics.fs_spill_count = sdata->common.spill_info.count;
         pipeline->graphics.fs_subgroup_size =
            fs_nir->info.api_subgroup_size ? fs_nir->info.api_subgroup_size
                                           : pipeline->target_info.subgroup_size;
         pipeline->graphics.fs_sg_shmem_size = sdata->fs.global_shmem_size;
         pipeline->graphics.fs_sg_shmem_start = sdata->fs.shmem.start;
         pipeline->graphics.fs_sg_shmem_count = sdata->fs.shmem.count;
         const bool sample_rate =
            (sdata->fs.uses.sample_shading ||
             pipeline->graphics.sample_shading_enable) &&
            sdata->fs.rasterization_samples > 1;
         if (!pvr_volcanic_fs_coeff_common_fits(pipeline->graphics.fs_usc_coeffs,
                                                sample_rate,
                                                sdata->fs.rasterization_samples)) {
            result = vk_errorf(device,
                               VK_ERROR_FEATURE_NOT_PRESENT,
                               "sample-rate fragment coefficients exceed the per-pixel "
                               "common-store allocation (coeffs=%u dwords samples=%u)",
                               pipeline->graphics.fs_usc_coeffs,
                               sdata->fs.rasterization_samples);
            goto fail;
         }
         pipeline->graphics.fs_sample_rate = sample_rate;
         result = pvr_volcanic_upload_fragment_pds(
            device, pipeline, sample_rate, MAX2(sdata->fs.rasterization_samples, 1U));
         if (result == VK_SUCCESS)
            result = pvr_volcanic_upload_coeff_pds(device, pipeline);
      }

      if (result != VK_SUCCESS)
         goto fail;

      if (has_cache_key && !pipeline->graphics.fs_sg_shmem_count &&
          !pipeline->graphics.vs_sg_shmem_count) {
         const uint32_t vs_sz = pipeline->graphics.vs_binary_size;
         const uint32_t fs_sz = pipeline->graphics.fs_binary_size;
         const struct pvr_volcanic_pipeline *sub_pipes[PVR_VOLCANIC_GFX_AUX_PIPE_COUNT] = {
            pipeline->graphics.tcs_cs_pipeline,
            NULL, /* tess_gen_pipeline is shared per device, not stored per PVGA. */
            pipeline->graphics.tes_cs_pipeline,
            pipeline->graphics.gs_cs_pipeline,
         };
         size_t aux_sz = 0U;
         struct pvr_volcanic_gfx_aux_cache_header aux_hdr = { 0 };
         struct pvr_volcanic_cs_cache_header sub_hdrs[PVR_VOLCANIC_GFX_AUX_PIPE_COUNT];
         if (has_aux_stages) {
            aux_hdr.magic = PVR_VOLCANIC_GFX_AUX_CACHE_MAGIC;
            aux_hdr.topology = pipeline->graphics.topology;
            aux_hdr.has_gs = pipeline->graphics.has_gs;
            aux_hdr.gs_input_topology = pipeline->graphics.gs_input_topology;
            aux_hdr.gs_output_topology = pipeline->graphics.gs_output_topology;
            aux_hdr.gs_invocations = pipeline->graphics.gs_invocations;
            aux_hdr.gs_out_dwords = pipeline->graphics.gs_out_dwords;
            aux_hdr.gs_viewport_dw_plus_one = pipeline->graphics.gs_viewport_dw_plus_one;
            aux_hdr.gs_out_verts_per_prim = pipeline->graphics.gs_out_verts_per_prim;
            aux_hdr.gs_slot_capacity = pipeline->graphics.gs_slot_capacity;
            aux_hdr.vs_gs_out_va_start = pipeline->graphics.vs_gs_out_va_start;
            aux_hdr.vs_gs_out_va_count = pipeline->graphics.vs_gs_out_va_count;
            aux_hdr.gs_xfb_streams_written = pipeline->graphics.gs_xfb_streams_written;
            memcpy(aux_hdr.gs_xfb_buffers, pipeline->graphics.gs_xfb_buffers,
                   sizeof(aux_hdr.gs_xfb_buffers));
            memcpy(aux_hdr.gs_xfb_strides, pipeline->graphics.gs_xfb_strides,
                   sizeof(aux_hdr.gs_xfb_strides));
            memcpy(aux_hdr.gs_xfb_stream_dwords,
                   pipeline->graphics.gs_xfb_stream_dwords,
                   sizeof(aux_hdr.gs_xfb_stream_dwords));
            aux_hdr.gs_xfb_output_count = pipeline->graphics.gs_xfb_output_count;
            if (aux_hdr.gs_xfb_output_count <= PVR_XFB_MAX_TOTAL_VARYINGS) {
               memcpy(aux_hdr.gs_xfb_outputs, pipeline->graphics.gs_xfb_outputs,
                      aux_hdr.gs_xfb_output_count *
                         sizeof(struct pvr_volcanic_gs_xfb_output));
            }
            aux_hdr.is_tess = pipeline->graphics.is_tess;
            aux_hdr.tess_ccw = pipeline->graphics.tess_ccw;
            aux_hdr.tess_point_mode = pipeline->graphics.tess_point_mode;
            aux_hdr.tess_has_gs = pipeline->graphics.tess_has_gs;
            aux_hdr.tess_eval_vs = pipeline->graphics.tess_eval_vs;
            aux_hdr.tess_use_global_vs = pipeline->graphics.tess_use_global_vs;
            aux_hdr.tess_domain = pipeline->graphics.tess_domain;
            aux_hdr.tess_spacing = pipeline->graphics.tess_spacing;
            aux_hdr.tess_grid_level = pipeline->graphics.tess_grid_level;
            aux_hdr.tess_max_level = pipeline->graphics.tess_max_level;
            aux_hdr.tess_tcs_out_cp = pipeline->graphics.tess_tcs_out_cp;
            aux_hdr.tess_patch_cp_static = pipeline->graphics.tess_patch_cp_static;
            aux_hdr.tess_domain_origin_static =
               pipeline->graphics.tess_domain_origin_static;
            aux_hdr.tess_vs_out_dwords = pipeline->graphics.tess_vs_out_dwords;
            aux_hdr.tess_vtx_out_dwords = pipeline->graphics.tess_vtx_out_dwords;
            aux_hdr.tess_patch_out_dwords = pipeline->graphics.tess_patch_out_dwords;
            aux_hdr.tess_patch_stride_dw = pipeline->graphics.tess_patch_stride_dw;
            aux_hdr.tess_tes_out_dwords = pipeline->graphics.tess_tes_out_dwords;
            aux_hdr.tess_patch_buf_total_dw = pipeline->graphics.tess_patch_buf_total_dw;
            if (!pvr_volcanic_gfx_aux_header_size(&aux_hdr, &aux_sz) ||
                aux_sz > UINT32_MAX) {
               aux_sz = 0U;
            }
            for (uint32_t p = 0U;
                 aux_sz > 0U && p < PVR_VOLCANIC_GFX_AUX_PIPE_COUNT;
                 p++) {
               if (!sub_pipes[p])
                  continue;
               if (!sub_pipes[p]->compute.binary_copy ||
                   !sub_pipes[p]->compute.binary_size) {
                  aux_sz = 0U;
                  break;
               }
               pvr_volcanic_fill_cs_cache_header(&sub_hdrs[p], sub_pipes[p]);
               size_t cs_hdr_sz = 0U;
               if (!pvr_volcanic_cs_cache_header_size(&sub_hdrs[p], &cs_hdr_sz) ||
                   !pvr_cache_add_size(&cs_hdr_sz, sub_pipes[p]->compute.binary_size) ||
                   cs_hdr_sz > UINT32_MAX ||
                   !pvr_cache_add_size(&aux_sz, cs_hdr_sz) ||
                   aux_sz > UINT32_MAX) {
                  aux_sz = 0U;
                  break;
               }
               aux_hdr.sub_pipe_mask |= BITFIELD_BIT(p);
               aux_hdr.sub_pipe_blob_size[p] = (uint32_t)cs_hdr_sz;
            }
            aux_hdr.total_size = (uint32_t)aux_sz;
         }
         struct pvr_volcanic_gfx_cache_header gfx_hdr;
         memset(&gfx_hdr, 0, sizeof(gfx_hdr));
         gfx_hdr.magic = PVR_VOLCANIC_GFX_CACHE_MAGIC;
         gfx_hdr.version = PVR_VOLCANIC_CACHE_VERSION;
         gfx_hdr.stage_mask = pipeline->graphics.stage_mask;
         gfx_hdr.vs_nir_instr_count = pipeline->graphics.vs_nir_instr_count;
         gfx_hdr.fs_nir_instr_count = pipeline->graphics.fs_nir_instr_count;
         gfx_hdr.vs_binary_size = vs_sz;
         gfx_hdr.fs_binary_size = fs_sz;
         gfx_hdr.aux_size = (uint32_t)aux_sz;
         memcpy(gfx_hdr.storage_image_used, pipeline->graphics.storage_image_used,
                sizeof(gfx_hdr.storage_image_used));
         memcpy(gfx_hdr.storage_image_writable,
                pipeline->graphics.storage_image_writable,
                sizeof(gfx_hdr.storage_image_writable));
         gfx_hdr.storage_image_unknown = pipeline->graphics.storage_image_unknown;

         if (vs_nir) {
            gfx_hdr.has_xfb = pipeline->graphics.has_xfb;
            gfx_hdr.xfb_buffers_written = pipeline->graphics.xfb_buffers_written;
            memcpy(gfx_hdr.xfb_strides, pipeline->graphics.xfb_strides,
                   sizeof(gfx_hdr.xfb_strides));
            gfx_hdr.vs_xfb_range = pipeline->graphics.vs_xfb_range;
            for (uint32_t loc = 0U; loc < PVR_VOLCANIC_MAX_VERTEX_ATTRIBS; loc++) {
               gfx_hdr.vs_attrib_vi_start[loc] =
                  vs_data.vs.attribs[VERT_ATTRIB_GENERIC0 + loc].start;
               gfx_hdr.vs_attrib_vi_dwords[loc] =
                  vs_data.vs.attribs[VERT_ATTRIB_GENERIC0 + loc].count;
            }
            gfx_hdr.vs_has_psiz = pipeline->graphics.vs_has_psiz;
            gfx_hdr.vs_has_viewport = pipeline->graphics.vs_has_viewport;
            gfx_hdr.vs_has_layer = pipeline->graphics.vs_has_layer;
            gfx_hdr.vs_writes_memory = pipeline->graphics.vs_writes_memory;
            gfx_hdr.pre_raster_writes_memory =
               pipeline->graphics.pre_raster_writes_memory;
            gfx_hdr.vs_reads_global_mem = pipeline->graphics.vs_reads_global_mem;
            gfx_hdr.vs_uses_non_ubo_desc = pipeline->graphics.vs_uses_non_ubo_desc;
            memcpy(gfx_hdr.vs_non_ubo_bindings,
                   pipeline->graphics.vs_non_ubo_bindings,
                   sizeof(gfx_hdr.vs_non_ubo_bindings));
            gfx_hdr.vs_clip_cull_planes = pipeline->graphics.vs_clip_cull_planes;
            gfx_hdr.vs_output_clip_planes = pipeline->graphics.vs_output_clip_planes;
            gfx_hdr.vs_fullscreen_cover = pipeline->graphics.vs_fullscreen_cover;
            gfx_hdr.vs_point_sampler = pipeline->graphics.vs_point_sampler;
            gfx_hdr.vs_usc_temps = pipeline->graphics.vs_usc_temps;
            gfx_hdr.vs_usc_vtxins = pipeline->graphics.vs_usc_vtxins;
            gfx_hdr.vs_usc_vtxouts = pipeline->graphics.vs_usc_vtxouts;
            gfx_hdr.vs_usc_shareds = pipeline->graphics.vs_usc_shareds;
            gfx_hdr.vs_ubo_sh = pipeline->graphics.vs_ubo_sh;
            pvr_volcanic_copy_const_pool(gfx_hdr.vs_const_pool,
                                         &gfx_hdr.vs_const_pool_count,
                                         &gfx_hdr.vs_const_pool_sh_start,
                                         pipeline->graphics.vs_const_pool,
                                         pipeline->graphics.vs_const_pool_count,
                                         pipeline->graphics.vs_const_pool_sh_start);
            gfx_hdr.vs_view_index = pipeline->graphics.vs_view_index;
            gfx_hdr.vs_entry_offset = pipeline->graphics.vs_entry_offset;
            gfx_hdr.vs_has_preamble = pipeline->graphics.vs_has_preamble;
            gfx_hdr.vs_preamble_offset = pipeline->graphics.vs_preamble_offset;
            gfx_hdr.vs_preamble_temps = pipeline->graphics.vs_preamble_temps;
            gfx_hdr.vertex_pds_info = pipeline->graphics.vertex_pds_info;
            gfx_hdr.vertex_pds_info.usc_exec_offset = PVR_DEV_ADDR(0U);
            memcpy(gfx_hdr.vs_desc_set_used, pipeline->graphics.vs_desc_set_used,
                   sizeof(gfx_hdr.vs_desc_set_used));
            memcpy(gfx_hdr.vs_desc_set_in_memory,
                   pipeline->graphics.vs_desc_set_in_memory,
                   sizeof(gfx_hdr.vs_desc_set_in_memory));
            memcpy(gfx_hdr.vs_desc_set_sh_start, pipeline->graphics.vs_desc_set_sh_start,
                   sizeof(gfx_hdr.vs_desc_set_sh_start));
            memcpy(gfx_hdr.vs_desc_set_sh_count, pipeline->graphics.vs_desc_set_sh_count,
                   sizeof(gfx_hdr.vs_desc_set_sh_count));
            memcpy(gfx_hdr.vs_desc_set_dyn_sh_start,
                   pipeline->graphics.vs_desc_set_dyn_sh_start,
                   sizeof(gfx_hdr.vs_desc_set_dyn_sh_start));
            memcpy(gfx_hdr.vs_desc_set_dyn_sh_count,
                   pipeline->graphics.vs_desc_set_dyn_sh_count,
                   sizeof(gfx_hdr.vs_desc_set_dyn_sh_count));
            gfx_hdr.vs_push_const_start = pipeline->graphics.vs_push_const_start;
            gfx_hdr.vs_push_const_count = pipeline->graphics.vs_push_const_count;
            gfx_hdr.vs_scratch_size = pipeline->graphics.vs_scratch_size;
            gfx_hdr.vs_scratch_start = pipeline->graphics.vs_scratch_start;
            gfx_hdr.vs_scratch_count = pipeline->graphics.vs_scratch_count;
            gfx_hdr.vs_spill_size = pipeline->graphics.vs_spill_size;
            gfx_hdr.vs_spill_start = pipeline->graphics.vs_spill_start;
            gfx_hdr.vs_spill_count = pipeline->graphics.vs_spill_count;
            gfx_hdr.vs_f32_linear = pipeline->graphics.vs_f32_linear;
            gfx_hdr.vs_f32_npc = pipeline->graphics.vs_f32_npc;
            gfx_hdr.vs_f32_flat = pipeline->graphics.vs_f32_flat;
         }

         if (fs_nir) {
            gfx_hdr.fs_uses_fbfetch = fs_uses_fbfetch;
            gfx_hdr.fs_fragcoord_vp_start = pipeline->graphics.fs_fragcoord_vp_start;
            gfx_hdr.fs_fragcoord_vp_count = pipeline->graphics.fs_fragcoord_vp_count;
            gfx_hdr.fs_blend_consts_start = pipeline->graphics.fs_blend_consts_start;
            gfx_hdr.fs_blend_consts_count = pipeline->graphics.fs_blend_consts_count;
            gfx_hdr.fs_blend_consts_needed = pipeline->graphics.fs_blend_consts_needed;
            gfx_hdr.fs_point_sampler = pipeline->graphics.fs_point_sampler;
            gfx_hdr.fs_ia_sampler = pipeline->graphics.fs_ia_sampler;
            gfx_hdr.fs_usc_temps = pipeline->graphics.fs_usc_temps;
            gfx_hdr.fs_usc_coeffs = pipeline->graphics.fs_usc_coeffs;
            gfx_hdr.fs_usc_shareds = pipeline->graphics.fs_usc_shareds;
            gfx_hdr.fs_ubo_sh = pipeline->graphics.fs_ubo_sh;
            pvr_volcanic_copy_const_pool(gfx_hdr.fs_const_pool,
                                         &gfx_hdr.fs_const_pool_count,
                                         &gfx_hdr.fs_const_pool_sh_start,
                                         pipeline->graphics.fs_const_pool,
                                         pipeline->graphics.fs_const_pool_count,
                                         pipeline->graphics.fs_const_pool_sh_start);
            gfx_hdr.fs_view_index = pipeline->graphics.fs_view_index;
            gfx_hdr.fs_entry_offset = pipeline->graphics.fs_entry_offset;
            gfx_hdr.fs_has_preamble = pipeline->graphics.fs_has_preamble;
            gfx_hdr.fs_preamble_offset = pipeline->graphics.fs_preamble_offset;
            gfx_hdr.fs_preamble_temps = pipeline->graphics.fs_preamble_temps;
            gfx_hdr.fs_uses_w = pipeline->graphics.fs_uses_w;
            gfx_hdr.fs_uses_z = pipeline->graphics.fs_uses_z;
            gfx_hdr.generate_prim_id = pipeline->graphics.generate_prim_id;
            gfx_hdr.fs_uses_depth_feedback = pipeline->graphics.fs_uses_depth_feedback;
            gfx_hdr.fs_uses_discard = pipeline->graphics.fs_uses_discard;
            gfx_hdr.fs_has_discard_or_mask = pipeline->graphics.fs_has_discard_or_mask;
            gfx_hdr.fs_cb_dyn_unsafe = pipeline->graphics.fs_cb_dyn_unsafe;
            gfx_hdr.fs_writes_memory = pipeline->graphics.fs_writes_memory;
            gfx_hdr.fs_color_write_mask = pipeline->graphics.fs_color_write_mask;
            gfx_hdr.fs_cb_opaque_full_mask = pipeline->graphics.fs_cb_opaque_full_mask;
            gfx_hdr.fs_uncond_color_mask = pipeline->graphics.fs_uncond_color_mask;
            gfx_hdr.fs_sample_rate = pipeline->graphics.fs_sample_rate;
            memcpy(gfx_hdr.fs_desc_set_used, pipeline->graphics.fs_desc_set_used,
                   sizeof(gfx_hdr.fs_desc_set_used));
            memcpy(gfx_hdr.fs_desc_set_in_memory,
                   pipeline->graphics.fs_desc_set_in_memory,
                   sizeof(gfx_hdr.fs_desc_set_in_memory));
            memcpy(gfx_hdr.fs_non_ubo_bindings,
                   pipeline->graphics.fs_non_ubo_bindings,
                   sizeof(gfx_hdr.fs_non_ubo_bindings));
            memcpy(gfx_hdr.fs_desc_set_sh_start, pipeline->graphics.fs_desc_set_sh_start,
                   sizeof(gfx_hdr.fs_desc_set_sh_start));
            memcpy(gfx_hdr.fs_desc_set_sh_count, pipeline->graphics.fs_desc_set_sh_count,
                   sizeof(gfx_hdr.fs_desc_set_sh_count));
            memcpy(gfx_hdr.fs_desc_set_dyn_sh_start,
                   pipeline->graphics.fs_desc_set_dyn_sh_start,
                   sizeof(gfx_hdr.fs_desc_set_dyn_sh_start));
            memcpy(gfx_hdr.fs_desc_set_dyn_sh_count,
                   pipeline->graphics.fs_desc_set_dyn_sh_count,
                   sizeof(gfx_hdr.fs_desc_set_dyn_sh_count));
            gfx_hdr.fs_push_const_start = pipeline->graphics.fs_push_const_start;
            gfx_hdr.fs_push_const_count = pipeline->graphics.fs_push_const_count;
            gfx_hdr.fs_meta_start = pipeline->graphics.fs_meta_start;
            gfx_hdr.fs_meta_count = pipeline->graphics.fs_meta_count;
            gfx_hdr.fs_tile_buffers_start = pipeline->graphics.fs_tile_buffers_start;
            gfx_hdr.fs_tile_buffers_count = pipeline->graphics.fs_tile_buffers_count;
            gfx_hdr.fs_front_face_op_start = pipeline->graphics.fs_front_face_op_start;
            gfx_hdr.fs_front_face_op_count = pipeline->graphics.fs_front_face_op_count;
            gfx_hdr.fs_scratch_size = pipeline->graphics.fs_scratch_size;
            gfx_hdr.fs_scratch_start = pipeline->graphics.fs_scratch_start;
            gfx_hdr.fs_scratch_count = pipeline->graphics.fs_scratch_count;
            gfx_hdr.fs_spill_size = pipeline->graphics.fs_spill_size;
            gfx_hdr.fs_spill_start = pipeline->graphics.fs_spill_start;
            gfx_hdr.fs_spill_count = pipeline->graphics.fs_spill_count;
         }

         size_t gfx_hdr_sz = 0U;
         size_t total_size = 0U;
         const bool can_serialize_aux = !has_aux_stages || aux_sz > 0U;
         const bool sizes_valid =
            can_serialize_aux &&
            pvr_volcanic_gfx_cache_header_size(&gfx_hdr, &gfx_hdr_sz) &&
            (total_size = gfx_hdr_sz, true) &&
            pvr_cache_add_size(&total_size, vs_sz) &&
            pvr_cache_add_size(&total_size, fs_sz) &&
            pvr_cache_add_size(&total_size, aux_sz);
         uint8_t *blob_buf = sizes_valid ? ralloc_size(mem_ctx, total_size) : NULL;
         if (blob_buf) {
            const size_t hdr_written =
               pvr_volcanic_serialize_gfx_cache_header(blob_buf, &gfx_hdr);
            assert(hdr_written == gfx_hdr_sz);
            uint8_t *dst = blob_buf + hdr_written;
            if (vs_sz && pipeline->graphics.vs_binary_copy)
               memcpy(dst, pipeline->graphics.vs_binary_copy, vs_sz);
            if (fs_sz && pipeline->graphics.fs_binary_copy)
               memcpy(dst + vs_sz, pipeline->graphics.fs_binary_copy, fs_sz);
            if (has_aux_stages) {
               uint8_t *aux_dst = dst + vs_sz + fs_sz;
               size_t off = pvr_volcanic_serialize_gfx_aux_header(aux_dst, &aux_hdr);
               for (uint32_t p = 0U; p < PVR_VOLCANIC_GFX_AUX_PIPE_COUNT; p++) {
                  if (!(aux_hdr.sub_pipe_mask & BITFIELD_BIT(p)))
                     continue;
                  const size_t cs_written =
                     pvr_volcanic_serialize_cs_cache_header(aux_dst + off,
                                                            &sub_hdrs[p]);
                  memcpy(aux_dst + off + cs_written,
                         sub_pipes[p]->compute.binary_copy,
                         sub_pipes[p]->compute.binary_size);
                  assert(cs_written + sub_pipes[p]->compute.binary_size ==
                         aux_hdr.sub_pipe_blob_size[p]);
                  off += aux_hdr.sub_pipe_blob_size[p];
               }
               assert(off == aux_sz);
            }

            pvr_volcanic_cache_binary(device, cache, cache_key,
                                      blob_buf, total_size);

            /* When the FS does not use discard/demote, color_only_discard has
             * zero effect on codegen, so alias the opposite depth-write state
             * without mutating pipeline state. */
            if (fs_nir && !fs_nir->info.fs.uses_discard) {
               blake3_hash alt_key;
               if (pvr_volcanic_hash_graphics_pipeline(device, pipeline, info,
                                                       vs_stage_info,
                                                       tcs_stage_info,
                                                       tes_stage_info,
                                                       gs_stage_info,
                                                       fs_stage_info,
                                                       &fs_data,
                                                       !init_color_only_discard,
                                                       alt_key)) {
                  pvr_volcanic_cache_binary(device, cache, alt_key,
                                            blob_buf, total_size);
               }
            }
         }
      }
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_gfx_tok);
      pipeline->binary_encoded = true;
      ralloc_free(mem_ctx);
      pvr_volcanic_write_pipeline_feedback(
         info->pNext, info->stageCount, pipeline_start_ns, stage_durations,
         false, true);
      pPipelines[i] = pvr_volcanic_pipeline_to_handle(pipeline);
      continue;

fail:
      pvr_volcanic_diag_compile_end_stage();
      PVR_DIAG_OP_END(diag_gfx_tok);
      pvr_volcanic_write_pipeline_feedback(
         info->pNext, info->stageCount, pipeline_start_ns, NULL, false, false);
      ralloc_free(mem_ctx);
      PVR_PER_ARCH(DestroyPipeline)(_device, pvr_volcanic_pipeline_to_handle(pipeline),
                                    pAllocator);
      if (batch_result == VK_SUCCESS ||
          (batch_result == VK_PIPELINE_COMPILE_REQUIRED && result < 0))
         batch_result = result;
      if (vk_graphics_pipeline_create_flags(info) &
          VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT) {
         for (++i; i < createInfoCount; ++i)
            pPipelines[i] = VK_NULL_HANDLE;
         break;
      }
   }

   return batch_result;
}

void PVR_PER_ARCH(DestroyPipeline)(VkDevice _device,
                                   VkPipeline _pipeline,
                                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, _pipeline);

   if (!pipeline)
      return;

   if (pipeline->type == PVR_PIPELINE_TYPE_COMPUTE) {
      pvr_bo_suballoc_free(pipeline->compute.pds_primary.pvr_bo);
      pvr_bo_suballoc_free(pipeline->compute.shader_bo);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->compute.binary_copy);
      ralloc_free(pipeline->compute.nir_str);
   } else if (pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS) {
      pvr_bo_suballoc_free(pipeline->graphics.vs_pds_primary.pvr_bo);
      pvr_bo_suballoc_free(pipeline->graphics.fs_pds_primary.pvr_bo);
      if (pipeline->graphics.fs_coeff_pds.pvr_bo)
         pvr_bo_suballoc_free(pipeline->graphics.fs_coeff_pds.pvr_bo);
      if (pipeline->graphics.fs_coeff_pds_fan.pvr_bo)
         pvr_bo_suballoc_free(pipeline->graphics.fs_coeff_pds_fan.pvr_bo);
      if (pipeline->graphics.fs_tex_pds.pvr_bo)
         pvr_bo_suballoc_free(pipeline->graphics.fs_tex_pds.pvr_bo);
      pvr_bo_suballoc_free(pipeline->graphics.vs_shader_bo);
      pvr_bo_suballoc_free(pipeline->graphics.fs_shader_bo);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.vs_binary_copy);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.fs_binary_copy);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.lto_vs_nir_blob);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.lto_tcs_nir_blob);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.lto_tes_nir_blob);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.lto_gs_nir_blob);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.lto_fs_nir_blob);
      pvr_volcanic_destroy_clamp_state(device, pipeline->graphics.clamp_state);
      if (pipeline->graphics.vs_layout)
         vk_pipeline_layout_unref(&device->vk, pipeline->graphics.vs_layout);
      if (pipeline->graphics.fs_layout)
         vk_pipeline_layout_unref(&device->vk, pipeline->graphics.fs_layout);
      ralloc_free(pipeline->graphics.vs_nir_str);
      ralloc_free(pipeline->graphics.fs_nir_str);
      if (pipeline->graphics.tcs_cs_pipeline) {
         PVR_PER_ARCH(DestroyPipeline)(
            _device,
            pvr_volcanic_pipeline_to_handle(pipeline->graphics.tcs_cs_pipeline),
            pAllocator);
      }
      /* tess_gen_pipeline is borrowed from device->volcanic.tess_gen_pipeline[]. */
      if (pipeline->graphics.tes_cs_pipeline) {
         PVR_PER_ARCH(DestroyPipeline)(
            _device,
            pvr_volcanic_pipeline_to_handle(pipeline->graphics.tes_cs_pipeline),
            pAllocator);
      }
      if (pipeline->graphics.gs_cs_pipeline) {
         PVR_PER_ARCH(DestroyPipeline)(
            _device,
            pvr_volcanic_pipeline_to_handle(pipeline->graphics.gs_cs_pipeline),
            pAllocator);
      }
   }

   if (pipeline->layout)
      vk_pipeline_layout_unref(&device->vk, pipeline->layout);

   vk_object_free(&device->vk, pAllocator, pipeline);
}

static VkShaderStageFlagBits pvr_volcanic_gfx_exec_stage(
   const struct pvr_volcanic_pipeline *pipeline,
   uint32_t exec_index)
{
   uint32_t idx = 0U;
   if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_VERTEX_BIT) {
      if (exec_index == idx)
         return VK_SHADER_STAGE_VERTEX_BIT;
      idx++;
   }
   if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
      if (exec_index == idx)
         return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
      idx++;
   }
   if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
      if (exec_index == idx)
         return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
      idx++;
   }
   if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_GEOMETRY_BIT) {
      if (exec_index == idx)
         return VK_SHADER_STAGE_GEOMETRY_BIT;
      idx++;
   }
   if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) {
      if (exec_index == idx)
         return VK_SHADER_STAGE_FRAGMENT_BIT;
   }
   return 0U;
}

VkResult PVR_PER_ARCH(GetPipelineExecutablePropertiesKHR)(
   VkDevice _device,
   const VkPipelineInfoKHR *pPipelineInfo,
   uint32_t *pExecutableCount,
   VkPipelineExecutablePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, pPipelineInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR,
                          out,
                          pProperties,
                          pExecutableCount);

   if (pipeline->type == PVR_PIPELINE_TYPE_COMPUTE) {
      vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR, &out, props) {
         props->stages = VK_SHADER_STAGE_COMPUTE_BIT;
         VK_COPY_STR(props->name, "compute");
         VK_COPY_STR(props->description, "Volcanic Vulkan Compute Shader");
         props->subgroupSize = pipeline->compute.subgroup_size;
      }
   } else if (pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS) {
      if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_VERTEX_BIT) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   props) {
            props->stages = VK_SHADER_STAGE_VERTEX_BIT;
            VK_COPY_STR(props->name, "vertex");
            VK_COPY_STR(props->description, "Volcanic Vulkan Vertex Shader");
            props->subgroupSize =
               pipeline->graphics.vs_subgroup_size
                  ? pipeline->graphics.vs_subgroup_size
                  : device->pdevice->vk.properties.subgroupSize;
         }
      }
      if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   props) {
            props->stages = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
            VK_COPY_STR(props->name, "tessellation_control");
            VK_COPY_STR(props->description,
                        "Volcanic Vulkan Tessellation Control Shader (compute-lowered)");
            props->subgroupSize =
               pipeline->graphics.tcs_subgroup_size
                  ? pipeline->graphics.tcs_subgroup_size
                  : device->pdevice->vk.properties.subgroupSize;
         }
      }
      if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   props) {
            props->stages = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
            VK_COPY_STR(props->name, "tessellation_evaluation");
            VK_COPY_STR(props->description,
                        "Volcanic Vulkan Tessellation Evaluation Shader (compute-lowered)");
            props->subgroupSize =
               pipeline->graphics.tes_subgroup_size
                  ? pipeline->graphics.tes_subgroup_size
                  : device->pdevice->vk.properties.subgroupSize;
         }
      }
      if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_GEOMETRY_BIT) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   props) {
            props->stages = VK_SHADER_STAGE_GEOMETRY_BIT;
            VK_COPY_STR(props->name, "geometry");
            VK_COPY_STR(props->description,
                        "Volcanic Vulkan Geometry Shader (compute-lowered)");
            props->subgroupSize =
               pipeline->graphics.gs_subgroup_size
                  ? pipeline->graphics.gs_subgroup_size
                  : device->pdevice->vk.properties.subgroupSize;
         }
      }
      if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   props) {
            props->stages = VK_SHADER_STAGE_FRAGMENT_BIT;
            VK_COPY_STR(props->name, "fragment");
            VK_COPY_STR(props->description, "Volcanic Vulkan Fragment Shader");
            props->subgroupSize =
               pipeline->graphics.fs_subgroup_size
                  ? pipeline->graphics.fs_subgroup_size
                  : device->pdevice->vk.properties.subgroupSize;
         }
      }
   }

   return vk_outarray_status(&out);
}

VkResult PVR_PER_ARCH(GetPipelineExecutableStatisticsKHR)(
   VkDevice _device,
   const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pStatisticCount,
   VkPipelineExecutableStatisticKHR *pStatistics)
{
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, pExecutableInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR,
                          out,
                          pStatistics,
                          pStatisticCount);
   (void)_device;

   if (pipeline->type == PVR_PIPELINE_TYPE_COMPUTE &&
       pExecutableInfo->executableIndex == 0U) {
      vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
         VK_COPY_STR(stat->name, "Volcanic USC Binary Size");
         VK_COPY_STR(stat->description,
                     "Encoded Volcanic USC machine code size in bytes");
         stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
         stat->value.u64 = pipeline->compute.binary_size;
      }
      vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
         VK_COPY_STR(stat->name, "USC Temps");
         VK_COPY_STR(stat->description, "Allocated USC temporary registers");
         stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
         stat->value.u64 = pipeline->compute.usc_temps;
      }
      vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
         VK_COPY_STR(stat->name, "USC Shareds");
         VK_COPY_STR(stat->description, "Allocated USC shared registers");
         stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
         stat->value.u64 = pipeline->compute.usc_shareds;
      }
      vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
         VK_COPY_STR(stat->name, "NIR Instructions");
         VK_COPY_STR(stat->description, "NIR instruction count prior to PCO");
         stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
         stat->value.u64 = pipeline->compute.nir_instr_count;
      }
   } else if (pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS) {
      const VkShaderStageFlagBits stage = pvr_volcanic_gfx_exec_stage(
         pipeline, pExecutableInfo->executableIndex);
      if (stage == VK_SHADER_STAGE_VERTEX_BIT) {
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "Volcanic USC Binary Size");
            VK_COPY_STR(stat->description,
                        "Encoded Volcanic USC machine code size in bytes");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = pipeline->graphics.vs_binary_size;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "USC Temps");
            VK_COPY_STR(stat->description, "Allocated USC temporary registers");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = pipeline->graphics.vs_usc_temps;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "USC Vertex Outputs");
            VK_COPY_STR(stat->description, "Allocated UVSW vertex output dwords");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = pipeline->graphics.vs_usc_vtxouts;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "NIR Instructions");
            VK_COPY_STR(stat->description, "NIR instruction count prior to PCO");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = pipeline->graphics.vs_nir_instr_count;
         }
      } else if ((stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT &&
                  pipeline->graphics.tcs_cs_pipeline) ||
                 (stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT &&
                  pipeline->graphics.tes_cs_pipeline) ||
                 (stage == VK_SHADER_STAGE_GEOMETRY_BIT &&
                  pipeline->graphics.gs_cs_pipeline)) {
         const struct pvr_volcanic_pipeline *cs =
            (stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT)
               ? pipeline->graphics.tcs_cs_pipeline
               : ((stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)
                     ? pipeline->graphics.tes_cs_pipeline
                     : pipeline->graphics.gs_cs_pipeline);
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "Volcanic USC Binary Size");
            VK_COPY_STR(stat->description,
                        "Encoded Volcanic USC machine code size in bytes");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = cs->compute.binary_size;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "USC Temps");
            VK_COPY_STR(stat->description, "Allocated USC temporary registers");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = cs->compute.usc_temps;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "USC Shareds");
            VK_COPY_STR(stat->description, "Allocated USC shared registers");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = cs->compute.usc_shareds;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "NIR Instructions");
            VK_COPY_STR(stat->description, "NIR instruction count prior to PCO");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = cs->compute.nir_instr_count;
         }
      } else if (stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "Volcanic USC Binary Size");
            VK_COPY_STR(stat->description,
                        "Encoded Volcanic USC machine code size in bytes");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = pipeline->graphics.fs_binary_size;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "USC Temps");
            VK_COPY_STR(stat->description, "Allocated USC temporary registers");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = pipeline->graphics.fs_usc_temps;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "USC Shareds");
            VK_COPY_STR(stat->description, "Allocated USC shared registers");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = pipeline->graphics.fs_usc_shareds;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "NIR Instructions");
            VK_COPY_STR(stat->description, "NIR instruction count prior to PCO");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = pipeline->graphics.fs_nir_instr_count;
         }
      }
   }

   return vk_outarray_status(&out);
}

static bool pvr_volcanic_write_ir_bytes(
   VkPipelineExecutableInternalRepresentationKHR *ir,
   const void *data,
   size_t data_len,
   bool is_text)
{
   ir->isText = is_text ? VK_TRUE : VK_FALSE;

   if (ir->pData == NULL) {
      ir->dataSize = data_len;
      return true;
   }

   if (ir->dataSize < data_len) {
      memcpy(ir->pData, data, ir->dataSize);
      return false;
   }

   memcpy(ir->pData, data, data_len);
   ir->dataSize = data_len;
   return true;
}

VkResult PVR_PER_ARCH(GetPipelineExecutableInternalRepresentationsKHR)(
   VkDevice _device,
   const VkPipelineExecutableInfoKHR *pExecutableInfo,
   uint32_t *pInternalRepresentationCount,
   VkPipelineExecutableInternalRepresentationKHR *pInternalRepresentations)
{
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, pExecutableInfo->pipeline);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableInternalRepresentationKHR,
                          out,
                          pInternalRepresentations,
                          pInternalRepresentationCount);
   bool incomplete = false;
   (void)_device;

   const uint8_t *bin_copy = NULL;
   uint32_t bin_size = 0U;
   const char *nir_str = NULL;

   if (pipeline->type == PVR_PIPELINE_TYPE_COMPUTE &&
       pExecutableInfo->executableIndex == 0U) {
      bin_copy = pipeline->compute.binary_copy;
      bin_size = pipeline->compute.binary_size;
      nir_str = pipeline->compute.nir_str;
   } else if (pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS) {
      const VkShaderStageFlagBits stage = pvr_volcanic_gfx_exec_stage(
         pipeline, pExecutableInfo->executableIndex);
      if (stage == VK_SHADER_STAGE_VERTEX_BIT) {
         bin_copy = pipeline->graphics.vs_binary_copy;
         bin_size = pipeline->graphics.vs_binary_size;
         nir_str = pipeline->graphics.vs_nir_str;
      } else if ((stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT &&
                  pipeline->graphics.tcs_cs_pipeline) ||
                 (stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT &&
                  pipeline->graphics.tes_cs_pipeline) ||
                 (stage == VK_SHADER_STAGE_GEOMETRY_BIT &&
                  pipeline->graphics.gs_cs_pipeline)) {
         const struct pvr_volcanic_pipeline *cs =
            (stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT)
               ? pipeline->graphics.tcs_cs_pipeline
               : ((stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)
                     ? pipeline->graphics.tes_cs_pipeline
                     : pipeline->graphics.gs_cs_pipeline);
         bin_copy = cs->compute.binary_copy;
         bin_size = cs->compute.binary_size;
         nir_str = cs->compute.nir_str;
      } else if (stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
         bin_copy = pipeline->graphics.fs_binary_copy;
         bin_size = pipeline->graphics.fs_binary_size;
         nir_str = pipeline->graphics.fs_nir_str;
      }
   }

   if (bin_copy && bin_size > 0U) {
      vk_outarray_append_typed (
         VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
         VK_COPY_STR(ir->name, "Volcanic USC Binary");
         VK_COPY_STR(ir->description,
                     "Raw encoded PowerVR Volcanic USC machine code bytes");
         if (!pvr_volcanic_write_ir_bytes(ir, bin_copy, bin_size, false))
            incomplete = true;
      }
   }

   if (nir_str) {
      vk_outarray_append_typed (
         VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
         VK_COPY_STR(ir->name, "Final NIR shader IR");
         VK_COPY_STR(ir->description,
                     "Final NIR shader IR lowered for Volcanic PCO");
         if (!pvr_volcanic_write_ir_bytes(
                ir, nir_str, strlen(nir_str) + 1U, true)) {
            incomplete = true;
         }
      }
   }

   return incomplete ? VK_INCOMPLETE : vk_outarray_status(&out);
}
