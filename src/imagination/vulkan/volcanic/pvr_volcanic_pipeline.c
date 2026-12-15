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

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_deref.h"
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
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_private.h"
#include "pvr_volcanic_shader_layout.h"
#include "util/bitset.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "vk_blend.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"
#include "vk_pipeline_layout.h"
#include "vk_util.h"

#define PVR_VOLCANIC_GFX_CACHE_MAGIC 0x50564731U /* "PVG1" */
#define PVR_VOLCANIC_CS_CACHE_MAGIC  0x50564331U /* "PVC1" */
#define PVR_VOLCANIC_CACHE_VERSION   1U

struct pvr_volcanic_gfx_cache_header {
   uint32_t magic;
   uint32_t version;
   uint32_t stage_mask;
   uint32_t vs_nir_instr_count;
   uint32_t fs_nir_instr_count;
   uint32_t vs_binary_size;
   uint32_t fs_binary_size;

   /* Vertex stage metadata */
   bool has_xfb;
   uint8_t xfb_buffers_written;
   uint32_t xfb_strides[PVR_XFB_MAX_BUFFERS];
   pco_range vs_xfb_range;
   uint32_t vs_attrib_vi_start[16];
   uint32_t vs_attrib_vi_dwords[16];
   bool vs_has_viewport;
   bool vs_has_layer;
   uint16_t vs_clip_cull_planes;
   uint32_t vs_output_clip_planes;
   pco_range vs_point_sampler;
   uint32_t vs_usc_temps;
   uint32_t vs_usc_vtxins;
   uint32_t vs_usc_vtxouts;
   uint32_t vs_usc_shareds;
   uint32_t vs_entry_offset;
   struct pvr_volcanic_vertex_pds_info vertex_pds_info;
   bool vs_desc_set_used[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_dyn_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_desc_set_dyn_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t vs_push_const_start;
   uint32_t vs_push_const_count;
   uint32_t vs_scratch_size;
   uint32_t vs_scratch_start;
   uint32_t vs_scratch_count;
   uint32_t vs_f32_linear;
   uint32_t vs_f32_npc;
   uint32_t vs_f32_flat;

   /* Fragment stage metadata */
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
   bool fs_uses_w;
   bool fs_uses_z;
   bool fs_uses_depth_feedback;
   bool fs_uses_discard;
   bool fs_writes_memory;
   bool fs_sample_rate;
   bool fs_desc_set_used[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_dyn_sh_start[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_desc_set_dyn_sh_count[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t fs_push_const_start;
   uint32_t fs_push_const_count;
   uint32_t fs_meta_start;
   uint32_t fs_meta_count;
   uint32_t fs_front_face_op_start;
   uint32_t fs_front_face_op_count;
   uint32_t fs_scratch_size;
   uint32_t fs_scratch_start;
   uint32_t fs_scratch_count;
};

struct pvr_volcanic_cs_cache_header {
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
   bool has_workgroup_id;
   bool global_shmem;
   bool uses_barriers;
   uint32_t global_shmem_sh_start;
   uint32_t desc_set_used_mask;
   pco_range desc_set_ranges[PVR_MAX_DESCRIPTOR_SETS];
   pco_range dynamic_desc_set_ranges[PVR_MAX_DESCRIPTOR_SETS];
   pco_range scratch_info;
   uint32_t scratch_size;
   pco_range spill_info;
   uint32_t spill_size;
   pco_range point_sampler;
   pco_range push_consts_range;
   pco_range num_workgroups_range;
   uint32_t const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
   uint32_t const_pool_count;
   uint32_t const_pool_sh_start;
   bool has_local_id;
   uint32_t local_id_reg;
   uint32_t workgroup_id_reg;
   uint8_t wgid_comps;
};

static void
pvr_volcanic_hash_pipeline_layout(struct mesa_blake3 *ctx,
                                  const struct vk_pipeline_layout *layout)
{
   uint32_t has_layout = layout != NULL ? 1U : 0U;
   _mesa_blake3_update(ctx, &has_layout, sizeof(has_layout));
   if (!layout)
      return;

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
      uint32_t sl_meta[4] = {
         set_layout->stage_flags,
         set_layout->size,
         set_layout->dynamic_buffer_count,
         set_layout->binding_count,
      };
      _mesa_blake3_update(ctx, sl_meta, sizeof(sl_meta));
      for (uint32_t b = 0U; b < set_layout->binding_count; b++) {
         const struct pvr_descriptor_set_layout_binding *lb =
            &set_layout->bindings[b];
         uint32_t lb_meta[5] = {
            (uint32_t)lb->type,
            lb->offset,
            lb->stride,
            lb->descriptor_count,
            lb->dynamic_buffer_idx,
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

static bool
pvr_volcanic_hash_graphics_pipeline(struct pvr_device *device,
                                    const struct pvr_volcanic_pipeline *pipeline,
                                    const VkGraphicsPipelineCreateInfo *info,
                                    const VkPipelineShaderStageCreateInfo *vs_stage,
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
   uint8_t robust = (uint8_t)(vs_robust | (fs_robust << 1));
   uint8_t allow_psiz =
      (pipeline->graphics.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) ? 1U : 0U;
   uint32_t stage_mask = (vs_stage ? VK_SHADER_STAGE_VERTEX_BIT : 0U) |
                         (fs_stage ? VK_SHADER_STAGE_FRAGMENT_BIT : 0U);
   _mesa_blake3_update(&ctx, &magic, sizeof(magic));
   _mesa_blake3_update(&ctx, &version, sizeof(version));
   _mesa_blake3_update(&ctx, &bvnc, sizeof(bvnc));
   _mesa_blake3_update(&ctx, &robust, sizeof(robust));
   _mesa_blake3_update(&ctx, &allow_psiz, sizeof(allow_psiz));
   _mesa_blake3_update(&ctx, &stage_mask, sizeof(stage_mask));

   if (vs_stage) {
      if (!pvr_volcanic_stage_can_hash(vs_stage))
         return false;
      blake3_hash sh;
      vk_pipeline_hash_shader_stage(pipeline->pipeline_flags, vs_stage, NULL, sh);
      _mesa_blake3_update(&ctx, sh, sizeof(sh));
   }
   if (fs_stage) {
      if (!pvr_volcanic_stage_can_hash(fs_stage))
         return false;
      blake3_hash sh;
      vk_pipeline_hash_shader_stage(pipeline->pipeline_flags, fs_stage, NULL, sh);
      _mesa_blake3_update(&ctx, sh, sizeof(sh));
   }

   pvr_volcanic_hash_pipeline_layout(&ctx, pipeline->layout);

   uint32_t attrib_fmts[16] = { 0 };
   if (info && info->pVertexInputState) {
      const VkPipelineVertexInputStateCreateInfo *vi = info->pVertexInputState;
      for (uint32_t i = 0U; i < vi->vertexAttributeDescriptionCount; i++) {
         const VkVertexInputAttributeDescription *attr =
            &vi->pVertexAttributeDescriptions[i];
         if (attr->location < 16U)
            attrib_fmts[attr->location] = (uint32_t)vk_format_to_pipe_format(attr->format);
      }
   }
   _mesa_blake3_update(&ctx, attrib_fmts, sizeof(attrib_fmts));

   if (fs_stage) {
      uint32_t fs_meta[4] = {
         fs_data->fs.rasterization_samples,
         (fs_data->fs.uses.alpha_to_coverage ? 1U : 0U) |
            (fs_data->fs.uses.alpha_to_one ? 2U : 0U) |
            (color_only_discard ? 4U : 0U) |
            (pipeline->graphics.sample_shading_enable ? 8U : 0U) |
            (fs_data->fs.blend_opts.logicop_enable ? 16U : 0U),
         (uint32_t)fs_data->fs.blend_opts.logicop_func,
         pipeline->graphics.color_attachment_count,
      };
      _mesa_blake3_update(&ctx, fs_meta, sizeof(fs_meta));
      const uint32_t rt_count = MIN2(pipeline->graphics.color_attachment_count,
                                     PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
      for (uint32_t u = 0U; u < rt_count; u++) {
         const nir_lower_blend_rt *rt = &fs_data->fs.blend_opts.rt[u];
         uint32_t rt_words[9] = {
            (uint32_t)fs_data->fs.output_formats[FRAG_RESULT_DATA0 + u],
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
   uint32_t cs_flags =
      (cs_robust ? 1U : 0U) |
      (debug_get_bool_option("PVR_VOLCANIC_WIDE_SHMEM", true) ? 2U : 0U) |
      (pco_volcanic_paired_mma_enabled() ? 4U : 0U) |
      (pco_volcanic_address_ivs_enabled() ? 8U : 0U) |
      (pco_volcanic_dual_batch_enabled() ? 16U : 0U) |
      (debug_get_bool_option("PVR_VOLCANIC_DMA_LD_BATCH", true) ? 32U : 0U) |
      ((pco_volcanic_dot_tree_width() & 0xfU) << 8);
   _mesa_blake3_update(&ctx, &magic, sizeof(magic));
   _mesa_blake3_update(&ctx, &version, sizeof(version));
   _mesa_blake3_update(&ctx, &bvnc, sizeof(bvnc));
   _mesa_blake3_update(&ctx, &cs_flags, sizeof(cs_flags));
   _mesa_blake3_update(&ctx, &device->volcanic.min_vtxins,
                       sizeof(device->volcanic.min_vtxins));

   blake3_hash sh;
   vk_pipeline_hash_shader_stage(pipeline->pipeline_flags, &info->stage, NULL, sh);
   _mesa_blake3_update(&ctx, sh, sizeof(sh));
   pvr_volcanic_hash_pipeline_layout(&ctx, pipeline->layout);

   _mesa_blake3_final(&ctx, key_out);
   return true;
}

static void pvr_volcanic_init_descriptors(pco_data *data,
                                          nir_shader *nir,
                                          struct vk_pipeline_layout *layout,
                                          void *mem_ctx)
{
   if (!layout)
      return;

   for (unsigned s = 0; s < layout->set_count; ++s) {
      if (!layout->set_layouts[s])
         continue;
      const struct pvr_descriptor_set_layout *set_layout =
         vk_to_pvr_descriptor_set_layout(layout->set_layouts[s]);
      pco_descriptor_set_data *desc_set_data = &data->common.desc_sets[s];

      if (!(BITFIELD_BIT(nir->info.stage) & set_layout->stage_flags))
         continue;

      desc_set_data->binding_count = set_layout->binding_count;
      desc_set_data->bindings =
         rzalloc_array_size(mem_ctx,
                            sizeof(*desc_set_data->bindings),
                            set_layout->binding_count);

      for (unsigned b = 0; b < set_layout->binding_count; ++b) {
         const struct pvr_descriptor_set_layout_binding *lb =
            &set_layout->bindings[b];
         desc_set_data->bindings[b].is_img_smp =
            lb->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
         desc_set_data->bindings[b].buffer_offset_is_zero =
            lb->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
            lb->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         desc_set_data->bindings[b].is_inline_ubo =
            lb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
      }
   }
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

         const unsigned desc_set_size_dw = set_layout->size / sizeof(uint32_t);
         desc_set_data->range.start = data->common.shareds;
         desc_set_data->range.count = desc_set_size_dw;
         data->common.shareds += desc_set_size_dw;

         for (unsigned b = 0; b < set_layout->binding_count; ++b) {
            const struct pvr_descriptor_set_layout_binding *lb =
               &set_layout->bindings[b];
            if (lb->offset == ~0U)
               continue;
            desc_set_data->bindings[b].range = (pco_range){
               .start = desc_set_data->range.start + (lb->offset / sizeof(uint32_t)),
               .count = (lb->stride * lb->descriptor_count) / sizeof(uint32_t),
               .stride = lb->stride / sizeof(uint32_t),
            };
         }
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

   if (data->common.spilled_temps) {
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

   for (unsigned i = 0; i < ARRAY_SIZE(coeff_sys_vals); i++) {
      gl_system_value sv = coeff_sys_vals[i];
      if (BITSET_TEST(nir->info.system_values_read, sv)) {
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
         if (data->common.desc_sets[s].used)
            total_desc_dw += (set_layout->size + set_layout->dynamic_buffer_count *
                              sizeof(struct pvr_buffer_descriptor)) / sizeof(uint32_t);
      }
   }

   const bool compact_8sh =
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

   const uint32_t cdm_csf =
      dev_info ? PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U)
               : 5U;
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
   if (!info || !info->pVertexInputState)
      return;

   const VkPipelineVertexInputStateCreateInfo *vi = info->pVertexInputState;
   for (uint32_t i = 0; i < vi->vertexAttributeDescriptionCount; i++) {
      const VkVertexInputAttributeDescription *attr =
         &vi->pVertexAttributeDescriptions[i];
      if (attr->location < 16U) {
         data->vs.attrib_formats[VERT_ATTRIB_GENERIC0 + attr->location] =
            vk_format_to_pipe_format(attr->format);
      }
   }
}

static void pvr_volcanic_strip_unused_psiz(nir_shader *nir)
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
                   var->data.location == VARYING_SLOT_PSIZ) {
                  nir_instr_remove(instr);
                  removed = true;
               }
            } else if (intr->intrinsic == nir_intrinsic_store_output) {
               if (nir_intrinsic_io_semantics(intr).location ==
                   VARYING_SLOT_PSIZ) {
                  nir_instr_remove(instr);
                  removed = true;
               }
            }
         }
      }
   }

   nir_foreach_shader_out_variable_safe (var, nir) {
      if (var->data.location == VARYING_SLOT_PSIZ) {
         exec_node_remove(&var->node);
         removed = true;
      }
   }

   if (removed) {
      nir->info.outputs_written &= ~BITFIELD64_BIT(VARYING_SLOT_PSIZ);
      nir_opt_dce(nir);
   }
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
   data->common.preamble.count = PVR_VOLCANIC_XFB_SH_COUNT;
   data->common.shareds = PVR_VOLCANIC_XFB_SH_COUNT;
   nir_shader_intrinsics_pass(nir, lower_xfb_store, nir_metadata_none, xfb);
   nir_lower_vars_to_ssa(nir);
   nir_opt_idiv_const(nir, 32);

   /* The stores now keep captured values live across VS/FS linking. */
   nir->xfb_info = NULL;
   ralloc_free(xfb);
   return VK_SUCCESS;
}

/* The draw packet uses zero bases. DDMAD applies the byte bias, while
 * shaders that read VertexIndex add the signed base to the raw index.
 */
static bool pvr_volcanic_lower_vertex_index(nir_builder *b,
                                            nir_intrinsic_instr *intr,
                                            UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *index = nir_iadd(b, &intr->def, nir_load_base_vertex(b));
   nir_def_rewrite_uses_after(&intr->def, index);
   return true;
}

/* POS loads are scalar after pco_lower_nir, including those generated for
 * input attachments. Link the private varying here so application linkage
 * and dead-component elimination have already finished.
 */
struct fragcoord_state {
   unsigned location;
   unsigned vp_start;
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
   nir_def_replace(&intr->def, nir_ffma(b, nir_fmul(b, clip, rhw), half, center));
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

static uint32_t generic_varying_mask(nir_shader *nir, nir_variable_mode mode)
{
   uint32_t mask = 0;
   nir_foreach_variable_with_modes (var, nir, mode) {
      int slot = var->data.location - VARYING_SLOT_VAR0;
      if (slot < 0 || slot >= MAX_VARYING)
         continue;
      unsigned count = glsl_count_attribute_slots(var->type, false);
      mask |= BITFIELD_RANGE(slot, MIN2(count, MAX_VARYING - slot));
   }
   return mask;
}

static VkResult link_fragcoord_xy(struct pvr_volcanic_pipeline *pipeline,
                                  nir_shader *vs, nir_shader *fs, pco_data *fs_data)
{
   if (!reads_fragcoord_xy(fs))
      return VK_SUCCESS;

   uint32_t free_slots = ~(generic_varying_mask(vs, nir_var_shader_out) |
                           generic_varying_mask(fs, nir_var_shader_in));
   if (!free_slots)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   struct fragcoord_state state = {
      .location = VARYING_SLOT_VAR0 + u_bit_scan(&free_slots),
      .vp_start = MAX2(fs_data->common.preamble.count, fs_data->common.shareds),
   };

   nir_variable *out = nir_variable_create(vs, nir_var_shader_out, glsl_vec2_type(), "clip_xy");
   nir_variable *in = nir_variable_create(fs, nir_var_shader_in, glsl_vec2_type(), "clip_xy");
   out->data.location = in->data.location = state.location;
   out->data.interpolation = in->data.interpolation = INTERP_MODE_SMOOTH;

   fs_data->common.shareds = fs_data->common.preamble.count = state.vp_start + 4;
   pipeline->graphics.fs_fragcoord_vp_start = state.vp_start;
   pipeline->graphics.fs_fragcoord_vp_count = 4;
   nir_shader_intrinsics_pass(vs, export_clip_xy, nir_metadata_control_flow, &state);
   nir_shader_intrinsics_pass(fs, lower_fragcoord_xy, nir_metadata_control_flow, &state);
   return VK_SUCCESS;
}

static void pvr_volcanic_setup_vertex_data(
   pco_data *data,
   nir_shader *nir,
   struct vk_pipeline_layout *layout,
   struct pvr_volcanic_pipeline *pipeline,
   nir_shader *fs,
   bool allow_psiz)
{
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
    * (VERT_ATTRIB_GENERIC0..VERT_ATTRIB_MAX) rather than arbitrary NIR
    * variable declaration order. Note that Zink binds each attribute in its
    * own binding slot with attr.offset == 0 (passing per-attribute byte
    * offsets in vkCmdBindVertexBuffers), so we must NOT alias distinct
    * bindings to the same vi[] slot. */
   for (unsigned loc = VERT_ATTRIB_GENERIC0; loc < VERT_ATTRIB_MAX; loc++) {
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
    * §2). Vulkan attribute locations (0..15) map to NIR VERT_ATTRIB_GENERIC0
    * + location. */
   if (pipeline) {
      for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
         const uint32_t vk_loc = pipeline->graphics.vertex_attribs[a].location;
         const uint32_t loc = VERT_ATTRIB_GENERIC0 + vk_loc;
         if (loc >= VERT_ATTRIB_MAX) {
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
      for (unsigned loc = VARYING_SLOT_VAR0; loc < VARYING_SLOT_MAX; loc++) {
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
   pvr_volcanic_alloc_shader_constants(data, nir->info.stage);
}

static bool pvr_volcanic_pipeline_has_depth_stencil(
   const VkGraphicsPipelineCreateInfo *info)
{
   if (!info)
      return true;

   if (info->renderPass != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, info->renderPass);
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

static void pvr_volcanic_init_fragment_data(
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
      (info && info->pMultisampleState &&
       info->pMultisampleState->sampleShadingEnable == VK_TRUE &&
       info->pMultisampleState->minSampleShading > 0.0f);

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
   if (info && info->pDynamicState) {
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
       pvr_volcanic_is_single_dword_unorm_rt(pipeline->graphics.color_formats[0]));

   if (info && info->pDynamicState) {
      for (unsigned i = 0; i < info->pDynamicState->dynamicStateCount; i++) {
         if (info->pDynamicState->pDynamicStates[i] == VK_DYNAMIC_STATE_BLEND_CONSTANTS)
            pipeline->graphics.dynamic_blend_constants = true;
      }
   }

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
      } else {
         for (uint32_t u = 0U;
              u < info->pColorBlendState->attachmentCount &&
                u < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS;
              u++) {
            const VkPipelineColorBlendAttachmentState *att =
               &info->pColorBlendState->pAttachments[u];
            if (att->blendEnable == VK_TRUE || att->colorWriteMask != 0xfU)
               translucent = true;
         }
      }
   }
   pipeline->graphics.is_translucent = translucent;

   for (uint32_t u = 0; u < rt_count; u++) {
      const VkFormat vk_fmt = pipeline->graphics.color_formats[u];
      const enum pipe_format pfmt = vk_format_to_pipe_format(vk_fmt);
      const gl_frag_result loc = FRAG_RESULT_DATA0 + u;

      data->fs.output_formats[loc] = pfmt;
      data->fs.blend_opts.rt[u].format = pfmt;
      data->fs.blend_opts.rt[u].rgb = replace;
      data->fs.blend_opts.rt[u].alpha = replace;
      data->fs.blend_opts.rt[u].colormask = 0xfU;

      if (info && info->pColorBlendState &&
          u < info->pColorBlendState->attachmentCount &&
          info->pColorBlendState->pAttachments) {
         const VkPipelineColorBlendAttachmentState *att =
            &info->pColorBlendState->pAttachments[u];
         data->fs.blend_opts.rt[u].colormask = att->colorWriteMask;
         if (!data->fs.blend_opts.logicop_enable && att->blendEnable == VK_TRUE) {
            data->fs.blend_opts.rt[u].rgb.func =
               vk_blend_op_to_pipe(att->colorBlendOp);
            data->fs.blend_opts.rt[u].rgb.src_factor =
               vk_blend_factor_to_pipe(att->srcColorBlendFactor);
            data->fs.blend_opts.rt[u].rgb.dst_factor =
               vk_blend_factor_to_pipe(att->dstColorBlendFactor);
            data->fs.blend_opts.rt[u].alpha.func =
               vk_blend_op_to_pipe(att->alphaBlendOp);
            data->fs.blend_opts.rt[u].alpha.src_factor =
               vk_blend_factor_to_pipe(att->srcAlphaBlendFactor);
            data->fs.blend_opts.rt[u].alpha.dst_factor =
               vk_blend_factor_to_pipe(att->dstAlphaBlendFactor);
         }
      }
   }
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

static void pvr_volcanic_setup_fragment_data(pco_data *data,
                                             const pco_data *vs,
                                             nir_shader *nir,
                                             struct vk_pipeline_layout *layout)
{
   /* Allocate POUT registers (1 dword per R8G8B8A8_UNORM packed RT, or N dwords
    * for wider formats) for every color output written by the shader.
    */
   unsigned next_pout = 0U;
   for (unsigned u = 0; u < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; u++) {
      gl_frag_result loc = FRAG_RESULT_DATA0 + u;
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
      if (dwords >= 2U && (next_pout & 1U))
         next_pout++;
      data->fs.outputs[loc] = (pco_range){
         .start = next_pout,
         .count = dwords,
      };
      next_pout += dwords;
   }

   /* Allocate coefficient sets (3 dwords per scalar varying) for FS inputs. */
   const unsigned zw_count = !!data->fs.uses.z + !!data->fs.uses.w;
   if (zw_count > 0U) {
      data->fs.varyings[VARYING_SLOT_POS] = (pco_range){
         .start = data->common.coeffs,
         .count = zw_count * 3U,
      };
      data->common.coeffs += zw_count * 3U;
   }

   /* Coefficients follow the VS export spans. An output with unused trailing
    * components still occupies its full width in the TSP vertex.
    */
   const unsigned first_varying = data->common.coeffs;
   const unsigned pos_count = vs->vs.varyings[VARYING_SLOT_POS].count;
   const unsigned exports = vs->vs.f32_smooth + vs->vs.f32_flat + vs->vs.f32_npc;
   for (unsigned loc = VARYING_SLOT_VAR0; loc < VARYING_SLOT_MAX; loc++) {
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
   pvr_volcanic_alloc_shader_constants(data, nir->info.stage);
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

static pco_shader *pvr_volcanic_compile_compute(pco_ctx *ctx,
                                               const struct pvr_device_info *dev_info,
                                               nir_shader *nir,
                                               pco_data data,
                                               struct vk_pipeline_layout *layout,
                                               void *mem_ctx)
{
   pco_postprocess_nir(ctx, nir, &data);
   pvr_volcanic_setup_compute_data(dev_info, &data, nir, layout);
   pvr_volcanic_setup_scratch(&data);
   pvr_volcanic_alloc_shader_constants(&data, nir->info.stage);
   pco_shader *shader = pco_trans_nir(ctx, nir, &data, mem_ctx);
   if (shader) {
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
   }
   return shader;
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

static bool pvr_volcanic_try_compute_variant(
   struct pvr_device *device,
   const nir_shader *nir,
   pco_data options,
   struct vk_pipeline_layout *layout,
   void *mem_ctx,
   unsigned min_waves,
   struct pvr_volcanic_compute_variant *best)
{
   struct pvr_volcanic_compute_variant trial = {
      .nir = nir_shader_clone(mem_ctx, nir),
      .options = options,
   };
   if (!trial.nir)
      return false;
   trial.shader = pvr_volcanic_compile_compute(device->pdevice->pco_ctx,
                                             &device->pdevice->dev_info,
                                             trial.nir,
                                             options, layout, mem_ctx);
   trial.waves = pvr_volcanic_compute_waves(device, trial.shader);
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
   } else {
      pvr_volcanic_free_compute_variant(trial);
   }
   best->coalesced_waves = coalesced_waves;
   return applied;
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
   for (unsigned i = 0; i + 1 < ARRAY_SIZE(widths); ++i) {
      data.volcanic.dma_batch_width = widths[i];
      pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, base_waves, &best);
   }

   if (base_waves >= 11) {
      /* Prefer twelve waves when the same batch fits a tighter allocation. */
      if (best.waves == 11) {
         data = best.options;
         data.volcanic.temp_limit = 26;
         pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, 12, &best);
      }
      /* Try keeping the lane displacement across the unrolled body
       * without losing another resident wave. */
      data = best.options;
      data.volcanic.keep_lane_inputs = true;
      data.volcanic.temp_limit = best.waves >= 12 ? 26 : 30;
      for (unsigned i = 0; i < ARRAY_SIZE(widths); ++i) {
         data.volcanic.dma_batch_width = widths[i];
         pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx,
                                         best.waves, &best);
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
            data.volcanic.dma_batch_width = widths[i];
            data.volcanic.remat_pooled_constants = true;
            pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, best.waves, &best);
            data.volcanic.remat_pooled_constants = false;
            pvr_volcanic_try_compute_variant(device, *nir, data, layout, mem_ctx, best.waves, &best);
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

   /* Keep the normal compiler dumps tied to the selected schedule. */
   if (getenv("PCO_DEBUG_PRINT")) {
      pvr_volcanic_free_compute_variant(best);
      best.options.volcanic.quiet = false;
      return pvr_volcanic_compile_compute(ctx, &device->pdevice->dev_info,
                                          *nir, best.options, layout, mem_ctx);
   }

   ralloc_free(*nir);
   *nir = best.nir;
   return best.shader;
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
   enum pco_encode_status *encode_status_out)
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
   pvr_volcanic_init_descriptors(&data, nir, layout, mem_ctx);

   *instr_count_out = pvr_volcanic_count_nir_instrs(nir);
   *encode_status_out = PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA;

   if (stage_info->stage == VK_SHADER_STAGE_COMPUTE_BIT) {
      pco_lower_nir(ctx, nir, &data);
      shader = pvr_volcanic_compile_scheduled_compute(device, &nir, data, layout, mem_ctx);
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
      false,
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
   if (layout)
      pipe->layout = vk_pipeline_layout_ref(layout);
   pco_get_target_info(dev_info, &pipe->target_info);

   pco_preprocess_nir(ctx, cs_nir, &cs_data);
   pvr_volcanic_init_descriptors(&cs_data, cs_nir, layout, mem_ctx);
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
   pipe->compute.global_shmem_sh_start =
      sdata->cs.global_shmem ? sdata->cs.shmem.start : 0U;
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
   pipe->compute.entry_offset = sdata->common.entry_offset;
   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      if (sdata->common.desc_sets[s].used &&
          (sdata->common.desc_sets[s].range.count ||
           sdata->common.desc_sets[s].dynamic_range.count)) {
         pipe->compute.desc_set_used_mask |= BITFIELD_BIT(s);
         pipe->compute.desc_set_ranges[s] = sdata->common.desc_sets[s].range;
         pipe->compute.dynamic_desc_set_ranges[s] =
            sdata->common.desc_sets[s].dynamic_range;
      }
   }

   VkResult result = pvr_gpu_upload_usc(device, bin_data, bin_size,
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
      cache = device->volcanic.mem_cache;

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
      pipeline->pipeline_flags = vk_compute_pipeline_create_flags(info);
      pipeline->layout = vk_pipeline_layout_from_handle(info->layout);
      if (pipeline->layout)
         vk_pipeline_layout_ref(pipeline->layout);

      pco_get_target_info(dev_info, &pipeline->target_info);
      pipeline->binary_encoded = false;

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
         struct vk_pipeline_cache_object *obj = vk_pipeline_cache_lookup_object(
            cache, cache_key, sizeof(cache_key), &vk_raw_data_cache_object_ops, &cache_hit);
         if (obj) {
            struct vk_raw_data_cache_object *raw =
               container_of(obj, struct vk_raw_data_cache_object, base);
            if (raw->data_size >= sizeof(struct pvr_volcanic_cs_cache_header)) {
               const struct pvr_volcanic_cs_cache_header *hdr = raw->data;
               if (hdr->magic == PVR_VOLCANIC_CS_CACHE_MAGIC &&
                   hdr->version == PVR_VOLCANIC_CACHE_VERSION &&
                   hdr->binary_size > 0U &&
                   sizeof(*hdr) + hdr->binary_size == raw->data_size) {
                  const uint8_t *bin_data = (const uint8_t *)(hdr + 1);
                  memcpy(pipeline->compute.workgroup_size, hdr->workgroup_size,
                         sizeof(hdr->workgroup_size));
                  pipeline->compute.subgroup_size = pipeline->target_info.subgroup_size;
                  pipeline->compute.max_instances =
                     volcanic_get_max_instances_per_task(dev_info);
                  pipeline->compute.shared_size = hdr->shared_size;
                  pipeline->compute.nir_instr_count = hdr->nir_instr_count;
                  pipeline->compute.usc_temps = hdr->usc_temps;
                  pipeline->compute.usc_vtxins = hdr->usc_vtxins;
                  pipeline->compute.usc_coeffs = hdr->usc_coeffs;
                  pipeline->compute.usc_shareds = hdr->usc_shareds;
                  pipeline->compute.entry_offset = hdr->entry_offset;
                  pipeline->compute.has_workgroup_id = hdr->has_workgroup_id;
                  pipeline->compute.global_shmem = hdr->global_shmem;
                  pipeline->compute.uses_barriers = hdr->uses_barriers;
                  pipeline->compute.global_shmem_sh_start = hdr->global_shmem_sh_start;
                  pipeline->compute.desc_set_used_mask = hdr->desc_set_used_mask;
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
                  pipeline->compute.const_pool_count =
                     MIN2(hdr->const_pool_count, PCO_VOLCANIC_MAX_CONST_POOL);
                  pipeline->compute.const_pool_sh_start = hdr->const_pool_sh_start;
                  if (pipeline->compute.const_pool_count > 0U) {
                     memcpy(pipeline->compute.const_pool, hdr->const_pool,
                            pipeline->compute.const_pool_count * sizeof(uint32_t));
                  }

                  result = pvr_gpu_upload_usc(device, bin_data, hdr->binary_size,
                                              cache_line_size,
                                              &pipeline->compute.shader_bo);
                  if (result == VK_SUCCESS) {
                     result = pvr_volcanic_upload_compute_pds_ex(
                        device, pipeline, hdr->has_local_id, hdr->local_id_reg,
                        hdr->has_workgroup_id, hdr->workgroup_id_reg,
                        hdr->wgid_comps, hdr->uses_barriers, pAllocator);
                  }
                  if (result == VK_SUCCESS) {
                     pipeline->compute.binary_copy = vk_alloc2(
                        &device->vk.alloc, pAllocator, hdr->binary_size, 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
                     if (!pipeline->compute.binary_copy) {
                        result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
                     } else {
                        memcpy(pipeline->compute.binary_copy, bin_data, hdr->binary_size);
                        pipeline->compute.binary_size = hdr->binary_size;
                        pipeline->binary_encoded = true;
                     }
                  }
                  vk_pipeline_cache_object_unref(&device->vk, obj);
                  if (result != VK_SUCCESS)
                     goto fail;
                  pvr_volcanic_write_pipeline_feedback(
                     info->pNext, 1U, pipeline_start_ns, NULL,
                     has_app_cache && cache_hit, true);
                  pPipelines[i] = pvr_volcanic_pipeline_to_handle(pipeline);
                  continue;
               }
            }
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
      result = pvr_volcanic_compile_stage_nir(device,
                                              pipeline->pipeline_flags,
                                              &info->stage,
                                              robust_buffer_access,
                                              pipeline->layout,
                                              mem_ctx,
                                              &nir,
                                              &shader,
                                              &pipeline->compute.nir_instr_count,
                                              &encode_status);
      stage_duration_ns = (uint64_t)MAX2(os_time_get_nano() - cs_stage_start_ns, 0);
      if (result != VK_SUCCESS)
         goto fail;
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
      pipeline->compute.subgroup_size = pipeline->target_info.subgroup_size;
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
         pipeline->compute.global_shmem_sh_start =
            cs_data->cs.global_shmem ? cs_data->cs.shmem.start : 0U;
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
         pipeline->compute.entry_offset =
            (use_nop_usc || use_min_dma_st || use_dump_probe)
               ? 0U
               : cs_data->common.entry_offset;

         for (unsigned s = 0; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
            if (cs_data->common.desc_sets[s].used &&
                (cs_data->common.desc_sets[s].range.count ||
                 cs_data->common.desc_sets[s].dynamic_range.count)) {
               pipeline->compute.desc_set_used_mask |= BITFIELD_BIT(s);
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
         pipeline->binary_encoded = true;

         if (has_cache_key) {
            const size_t total_size =
               sizeof(struct pvr_volcanic_cs_cache_header) + bin_size;
            uint8_t *blob_buf = ralloc_size(mem_ctx, total_size);
            if (blob_buf) {
               struct pvr_volcanic_cs_cache_header *hdr =
                  (struct pvr_volcanic_cs_cache_header *)blob_buf;
               memset(hdr, 0, sizeof(*hdr));
               hdr->magic = PVR_VOLCANIC_CS_CACHE_MAGIC;
               hdr->version = PVR_VOLCANIC_CACHE_VERSION;
               hdr->binary_size = bin_size;
               memcpy(hdr->workgroup_size, pipeline->compute.workgroup_size,
                      sizeof(hdr->workgroup_size));
               hdr->shared_size = pipeline->compute.shared_size;
               hdr->nir_instr_count = pipeline->compute.nir_instr_count;
               hdr->usc_temps = pipeline->compute.usc_temps;
               hdr->usc_vtxins = pipeline->compute.usc_vtxins;
               hdr->usc_coeffs = pipeline->compute.usc_coeffs;
               hdr->usc_shareds = pipeline->compute.usc_shareds;
               hdr->entry_offset = pipeline->compute.entry_offset;
               hdr->has_workgroup_id = pipeline->compute.has_workgroup_id;
               hdr->global_shmem = pipeline->compute.global_shmem;
               hdr->uses_barriers = pipeline->compute.uses_barriers;
               hdr->global_shmem_sh_start = pipeline->compute.global_shmem_sh_start;
               hdr->desc_set_used_mask = pipeline->compute.desc_set_used_mask;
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
               hdr->const_pool_count = pipeline->compute.const_pool_count;
               hdr->const_pool_sh_start = pipeline->compute.const_pool_sh_start;
               if (hdr->const_pool_count > 0U) {
                  memcpy(hdr->const_pool, pipeline->compute.const_pool,
                         hdr->const_pool_count * sizeof(uint32_t));
               }
               hdr->has_local_id =
                  cs_data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count > 0U;
               hdr->local_id_reg =
                  cs_data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].start;
               hdr->workgroup_id_reg =
                  cs_data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start;
               hdr->wgid_comps = (uint8_t)cs_data->volcanic.wgid_comps;
               memcpy(blob_buf + sizeof(*hdr), bin_data, bin_size);
               struct vk_raw_data_cache_object *raw_obj =
                  vk_raw_data_cache_object_create(&device->vk, cache_key,
                                                  sizeof(cache_key),
                                                  blob_buf, total_size);
               if (raw_obj) {
                  struct vk_pipeline_cache_object *inserted =
                     vk_pipeline_cache_add_object(cache, &raw_obj->base);
                  vk_pipeline_cache_object_unref(&device->vk, inserted);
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

static VkResult pvr_volcanic_upload_vertex_pds_from_info(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline,
   const struct pvr_volcanic_vertex_pds_info *in_info)
{
   struct pvr_volcanic_vertex_pds_info pds_info = *in_info;
   struct pvr_volcanic_compute_pds_prog pds_prog = { 0 };
   VkResult result;

   /* DCE_SHADER_STATE0 has five bits for input_size_m1. */
   if (pipeline->graphics.vs_usc_vtxins > 32U)
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "Volcanic VS requires %u input dwords (maximum 32)",
                       pipeline->graphics.vs_usc_vtxins);

   const pvr_dev_addr_t usc_exec_offset = PVR_DEV_ADDR(
      (pipeline->graphics.vs_shader_bo->dev_addr.addr -
       device->heaps.usc_heap->base_addr.addr) +
      pipeline->graphics.vs_entry_offset);

   pds_info.usc_exec_offset = usc_exec_offset;
   pds_info.usc_temps = pipeline->graphics.vs_usc_temps;
   pipeline->graphics.vertex_pds_info = pds_info;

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
   bool sample_rate)
{
   struct pvr_volcanic_compute_pds_prog pds_prog = { 0 };
   VkResult result;

   const pvr_dev_addr_t usc_exec_offset = PVR_DEV_ADDR(
      (pipeline->graphics.fs_shader_bo->dev_addr.addr -
       device->heaps.usc_heap->base_addr.addr) +
      pipeline->graphics.fs_entry_offset);

   pvr_volcanic_emit_fragment_pds(&device->pdevice->dev_info,
                                  usc_exec_offset,
                                  pipeline->graphics.fs_usc_temps,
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

static VkResult pvr_volcanic_upload_coeff_pds(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline *pipeline)
{
   if (!pipeline->graphics.fs_usc_coeffs)
      return VK_SUCCESS;
   const struct pvr_volcanic_coeff_pds_info info = {
      .smooth = pipeline->graphics.vs_f32_linear,
      .flat = pipeline->graphics.vs_f32_flat,
      .npc = pipeline->graphics.vs_f32_npc,
      .flat_vertex = pipeline->graphics.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
      .emit_z = pipeline->graphics.fs_uses_z,
      .emit_w = pipeline->graphics.fs_uses_w,
   };
   if (!info.smooth && !info.flat && !info.npc && !info.emit_z && !info.emit_w)
      return VK_SUCCESS;
   struct pvr_volcanic_compute_pds_prog prog = { 0 };
   pvr_volcanic_emit_coeff_pds(&info, &prog);

   /* Type-4 blob: pvr_gpu_upload_pds places data before code in one BO,
    * so data_offset points at the QW payload expected by PSTBL.
    */
   pipeline->graphics.fs_coeff_pds_data_size_dw = prog.data_size_dw;
   return pvr_gpu_upload_pds(device,
                             prog.data,
                             prog.data_size_dw,
                             16U,
                             prog.code,
                             prog.code_size_dw,
                             16U,
                             16U,
                             &pipeline->graphics.fs_coeff_pds);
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
      cache = device->volcanic.mem_cache;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkGraphicsPipelineCreateInfo *info = &pCreateInfos[i];
      const int64_t pipeline_start_ns = os_time_get_nano();
      uint64_t stage_durations[8] = { 0 };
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
      pipeline->pipeline_flags = vk_graphics_pipeline_create_flags(info);
      pipeline->layout = vk_pipeline_layout_from_handle(info->layout);
      if (pipeline->layout)
         vk_pipeline_layout_ref(pipeline->layout);

      pco_get_target_info(dev_info, &pipeline->target_info);
      pipeline->binary_encoded = false;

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
      bool dynamic_viewport = false, dynamic_scissor = false;
      if (info->pDynamicState) {
         vk_get_dynamic_graphics_states(pipeline->graphics.dynamic_states,
                                        info->pDynamicState,
                                        &device->vk);
         for (unsigned j = 0; j < info->pDynamicState->dynamicStateCount; j++) {
            VkDynamicState state = info->pDynamicState->pDynamicStates[j];
            dynamic_viewport |= state == VK_DYNAMIC_STATE_VIEWPORT ||
                                state == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT;
            dynamic_scissor |= state == VK_DYNAMIC_STATE_SCISSOR ||
                               state == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT;
            pipeline->graphics.dynamic_stride |= state == VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE;
         }
      }
      if (info->pViewportState) {
         if (!dynamic_viewport && info->pViewportState->viewportCount > 0U &&
             info->pViewportState->pViewports) {
            const uint32_t vp_count =
               MIN2(info->pViewportState->viewportCount, PVR_VOLCANIC_MAX_VIEWPORTS);
            pipeline->graphics.has_static_viewport = true;
            pipeline->graphics.static_viewport_count = vp_count;
            memcpy(pipeline->graphics.static_viewports,
                   info->pViewportState->pViewports,
                   vp_count * sizeof(VkViewport));
         }
         if (!dynamic_scissor && info->pViewportState->scissorCount > 0U &&
             info->pViewportState->pScissors) {
            const uint32_t sc_count =
               MIN2(info->pViewportState->scissorCount, PVR_VOLCANIC_MAX_VIEWPORTS);
            pipeline->graphics.has_static_scissor = true;
            pipeline->graphics.static_scissor_count = sc_count;
            memcpy(pipeline->graphics.static_scissors,
                   info->pViewportState->pScissors,
                   sc_count * sizeof(VkRect2D));
         }
      }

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

      if (info->renderPass != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, info->renderPass);
         const struct pvr_volcanic_subpass *subpass = &pass->subpasses[info->subpass];
         pipeline->graphics.color_attachment_count = subpass->color_attachment_count;
         for (uint32_t a = 0; a < subpass->color_attachment_count; ++a) {
            uint32_t index = subpass->color_attachments[a];
            if (index != VK_ATTACHMENT_UNUSED)
               pipeline->graphics.color_formats[a] = pass->attachment_formats[index];
         }
      } else {
         const VkPipelineRenderingCreateInfo *rendering =
            vk_find_struct_const(info->pNext, PIPELINE_RENDERING_CREATE_INFO);
         if (rendering && rendering->colorAttachmentCount) {
            pipeline->graphics.color_attachment_count =
               MIN2(rendering->colorAttachmentCount, ARRAY_SIZE(pipeline->graphics.color_formats));
            memcpy(pipeline->graphics.color_formats, rendering->pColorAttachmentFormats,
                   pipeline->graphics.color_attachment_count * sizeof(VkFormat));
         }
      }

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
      const VkPipelineShaderStageCreateInfo *gs_stage_info = NULL;
      const VkPipelineShaderStageCreateInfo *fs_stage_info = NULL;
      bool has_other_stages = false;
      for (uint32_t s = 0; s < info->stageCount; s++) {
         if (info->pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT)
            vs_stage_info = &info->pStages[s];
         else if (info->pStages[s].stage == VK_SHADER_STAGE_GEOMETRY_BIT) {
            gs_stage_info = &info->pStages[s];
            has_other_stages = true;
         } else if (info->pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            fs_stage_info = &info->pStages[s];
         else
            has_other_stages = true;
      }

      nir_shader *vs_nir = NULL;
      nir_shader *gs_nir = NULL;
      nir_shader *fs_nir = NULL;
      bool vs_stage_robust = device->vk.enabled_features.robustBufferAccess;
      bool gs_stage_robust = device->vk.enabled_features.robustBufferAccess;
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
         pvr_volcanic_init_fragment_data(&fs_data, pipeline, info);
      const bool init_color_only_discard = fs_data.fs.uses.color_only_discard;

      blake3_hash cache_key;
      const bool has_cache_key =
         cache != NULL && !capture_ir && !has_other_stages &&
         (vs_stage_info || fs_stage_info) &&
         pvr_volcanic_hash_graphics_pipeline(device, pipeline, info,
                                             vs_stage_info, fs_stage_info,
                                             &fs_data, init_color_only_discard,
                                             cache_key);

      if (has_cache_key) {
         bool cache_hit = false;
         struct vk_pipeline_cache_object *obj = vk_pipeline_cache_lookup_object(
            cache, cache_key, sizeof(cache_key), &vk_raw_data_cache_object_ops,
            &cache_hit);
         if (obj) {
            struct vk_raw_data_cache_object *raw =
               container_of(obj, struct vk_raw_data_cache_object, base);
            if (raw->data_size >= sizeof(struct pvr_volcanic_gfx_cache_header)) {
               const struct pvr_volcanic_gfx_cache_header *hdr = raw->data;
               if (hdr->magic == PVR_VOLCANIC_GFX_CACHE_MAGIC &&
                   hdr->version == PVR_VOLCANIC_CACHE_VERSION &&
                   sizeof(*hdr) + hdr->vs_binary_size + hdr->fs_binary_size == raw->data_size) {
                  const uint8_t *vs_bin = (const uint8_t *)(hdr + 1);
                  const uint8_t *fs_bin = vs_bin + hdr->vs_binary_size;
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
                        if (vk_loc < 16U) {
                           pipeline->graphics.vertex_attribs[a].vi_start =
                              hdr->vs_attrib_vi_start[vk_loc];
                           pipeline->graphics.vertex_attribs[a].vi_dwords =
                              hdr->vs_attrib_vi_dwords[vk_loc];
                        }
                     }
                     pipeline->graphics.vs_has_viewport = hdr->vs_has_viewport;
                     pipeline->graphics.vs_has_layer = hdr->vs_has_layer;
                     pipeline->graphics.vs_clip_cull_planes = hdr->vs_clip_cull_planes;
                     pipeline->graphics.vs_output_clip_planes = hdr->vs_output_clip_planes;
                     pipeline->graphics.vs_point_sampler = hdr->vs_point_sampler;
                     pipeline->graphics.vs_usc_temps = hdr->vs_usc_temps;
                     pipeline->graphics.vs_usc_vtxins = hdr->vs_usc_vtxins;
                     pipeline->graphics.vs_usc_vtxouts = hdr->vs_usc_vtxouts;
                     pipeline->graphics.vs_usc_shareds = hdr->vs_usc_shareds;
                     pipeline->graphics.vs_entry_offset = hdr->vs_entry_offset;
                     memcpy(pipeline->graphics.vs_desc_set_used, hdr->vs_desc_set_used,
                            sizeof(hdr->vs_desc_set_used));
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
                     pipeline->graphics.fs_entry_offset = hdr->fs_entry_offset;
                     pipeline->graphics.fs_uses_w = hdr->fs_uses_w;
                     pipeline->graphics.fs_uses_z = hdr->fs_uses_z;
                     pipeline->graphics.fs_uses_depth_feedback = hdr->fs_uses_depth_feedback;
                     pipeline->graphics.fs_uses_discard = hdr->fs_uses_discard;
                     pipeline->graphics.fs_writes_memory = hdr->fs_writes_memory;
                     pipeline->graphics.fs_sample_rate = hdr->fs_sample_rate;
                     memcpy(pipeline->graphics.fs_desc_set_used, hdr->fs_desc_set_used,
                            sizeof(hdr->fs_desc_set_used));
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
                     pipeline->graphics.fs_front_face_op_start = hdr->fs_front_face_op_start;
                     pipeline->graphics.fs_front_face_op_count = hdr->fs_front_face_op_count;
                     pipeline->graphics.fs_scratch_size = hdr->fs_scratch_size;
                     pipeline->graphics.fs_scratch_start = hdr->fs_scratch_start;
                     pipeline->graphics.fs_scratch_count = hdr->fs_scratch_count;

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
                           result = pvr_volcanic_upload_fragment_pds(
                              device, pipeline, hdr->fs_sample_rate);
                        }
                        if (result == VK_SUCCESS)
                           result = pvr_volcanic_upload_coeff_pds(device, pipeline);
                     }
                  }

                  vk_pipeline_cache_object_unref(&device->vk, obj);
                  if (result != VK_SUCCESS)
                     goto fail;
                  pipeline->binary_encoded = true;
                  ralloc_free(mem_ctx);
                  pvr_volcanic_write_pipeline_feedback(
                     info->pNext, info->stageCount, pipeline_start_ns, NULL,
                     has_app_cache && cache_hit, true);
                  pPipelines[i] = pvr_volcanic_pipeline_to_handle(pipeline);
                  continue;
               }
            }
            vk_pipeline_cache_object_unref(&device->vk, obj);
         }
      }

      if (pipeline->pipeline_flags &
          VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
         result = VK_PIPELINE_COMPILE_REQUIRED;
         goto fail;
      }

      for (uint32_t s = 0; s < info->stageCount; s++) {
         const VkPipelineShaderStageCreateInfo *stage_info = &info->pStages[s];
         const int64_t stage_start_ns = os_time_get_nano();
         const bool stage_robust =
            pvr_volcanic_pipeline_robust_buffer_access(device,
                                                       info->pNext,
                                                       stage_info->pNext);
         nir_shader *nir = NULL;

         result = vk_pipeline_shader_stage_to_nir(&device->vk,
                                                  pipeline->pipeline_flags,
                                                  stage_info,
                                                  pco_ctx_spirv_options(ctx),
                                                  pco_ctx_nir_options(ctx),
                                                  mem_ctx,
                                                  &nir);
         if (result == VK_SUCCESS && !nir)
            result = VK_ERROR_INITIALIZATION_FAILED;
         if (result != VK_SUCCESS)
            break;

         pipeline->graphics.stage_mask |= stage_info->stage;
         if (stage_info->stage == VK_SHADER_STAGE_VERTEX_BIT) {
            vs_stage_robust = stage_robust;
            if (gs_stage_info) {
               /* Keep raw VS NIR for compute-lowered VS+GS fusion below. */
               vs_nir = nir;
            } else {
               vs_data.common.robust_buffer_access = stage_robust;
               pco_preprocess_nir(ctx, nir, &vs_data);
               result = pvr_volcanic_lower_xfb(nir, &vs_data, pipeline);
               if (result != VK_SUCCESS)
                  break;
               pvr_volcanic_init_descriptors(&vs_data, nir, pipeline->layout, mem_ctx);
               pvr_volcanic_init_vertex_data(&vs_data, info);
               pipeline->graphics.vs_nir_instr_count =
                  pvr_volcanic_count_nir_instrs(nir);
               vs_nir = nir;
            }
         } else if (stage_info->stage == VK_SHADER_STAGE_GEOMETRY_BIT) {
            gs_stage_robust = stage_robust;
            gs_nir = nir;
         } else if (stage_info->stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
            fs_data.common.robust_buffer_access = stage_robust;
            pco_preprocess_nir(ctx, nir, &fs_data);
            pvr_volcanic_init_descriptors(&fs_data, nir, pipeline->layout, mem_ctx);
            pipeline->graphics.fs_nir_instr_count =
               pvr_volcanic_count_nir_instrs(nir);
            fs_nir = nir;
         }
         if (s < ARRAY_SIZE(stage_durations)) {
            stage_durations[s] =
               (uint64_t)MAX2(os_time_get_nano() - stage_start_ns, 0);
         }
      }

      if (result == VK_SUCCESS && gs_nir) {
         if (!vs_nir) {
            result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
            goto fail;
         }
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
         pipeline->graphics.vs_nir_instr_count =
            pvr_volcanic_count_nir_instrs(vs_nir);
      }

      if (result == VK_SUCCESS && vs_nir && fs_nir) {
         pco_link_nir(ctx, vs_nir, fs_nir, &vs_data, &fs_data);
         pco_rev_link_nir(ctx, vs_nir, fs_nir);
      }

      if (result != VK_SUCCESS)
         goto fail;

      if (fs_nir)
         pco_lower_nir(ctx, fs_nir, &fs_data);

      if (result == VK_SUCCESS && vs_nir) {
         const bool allow_psiz =
            (pipeline->graphics.topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST);
         pco_lower_nir(ctx, vs_nir, &vs_data);
         if (fs_nir) {
            result = link_fragcoord_xy(pipeline, vs_nir, fs_nir, &fs_data);
            if (result != VK_SUCCESS)
               goto fail;
         }
         nir_shader_intrinsics_pass(vs_nir, pvr_volcanic_lower_vertex_index,
                                    nir_metadata_control_flow, NULL);
         pco_postprocess_nir(ctx, vs_nir, &vs_data);
         if (!allow_psiz)
            pvr_volcanic_strip_unused_psiz(vs_nir);
         pvr_volcanic_setup_vertex_data(&vs_data, vs_nir, pipeline->layout,
                                        pipeline, fs_nir, allow_psiz);
         if (capture_ir) {
            pipeline->graphics.vs_nir_str = nir_shader_as_str(vs_nir, NULL);
            if (!pipeline->graphics.vs_nir_str) {
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail;
            }
         }

         pco_shader *vs_shader = pco_trans_nir(ctx, vs_nir, &vs_data, mem_ctx);
         result = pvr_volcanic_upload_graphics_shader(device, pAllocator, vs_shader,
            &pipeline->graphics.vs_shader_bo, &pipeline->graphics.vs_binary_copy,
            &pipeline->graphics.vs_binary_size);
         if (result != VK_SUCCESS)
            goto fail;
         const pco_data *sdata = pco_shader_data(vs_shader);

         pipeline->graphics.vs_usc_temps = sdata->common.temps;
         pipeline->graphics.vs_usc_vtxins = sdata->common.vtxins;
         pipeline->graphics.vs_usc_vtxouts = sdata->vs.vtxouts;
         pipeline->graphics.vs_usc_shareds = sdata->common.shareds;
         pipeline->graphics.vs_point_sampler = sdata->common.point_sampler;
         pipeline->graphics.vs_entry_offset = sdata->common.entry_offset;
         for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
            pipeline->graphics.vs_desc_set_used[s] =
               sdata->common.desc_sets[s].used;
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
         pipeline->graphics.vs_f32_linear = sdata->vs.f32_smooth;
         pipeline->graphics.vs_f32_npc = sdata->vs.f32_npc;
         pipeline->graphics.vs_f32_flat = sdata->vs.f32_flat;

         result = pvr_volcanic_upload_vertex_pds(device, pipeline, sdata);
      }

      if (result == VK_SUCCESS && fs_nir) {
         pco_postprocess_nir(ctx, fs_nir, &fs_data);
         pvr_volcanic_setup_fragment_data(&fs_data, &vs_data, fs_nir, pipeline->layout);
         if (pvr_volcanic_nir_uses_intrinsic(fs_nir, nir_intrinsic_load_packed_sample_location_pco) &&
             fs_data.fs.sample_locations.count == 0U) {
            mesa_loge("pvr/volcanic: gl_SamplePosition requires sample-location shared table (unsupported)");
            result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
            goto fail;
         }
         if (capture_ir) {
            pipeline->graphics.fs_nir_str = nir_shader_as_str(fs_nir, NULL);
            if (!pipeline->graphics.fs_nir_str) {
               result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               goto fail;
            }
         }

         pco_shader *fs_shader = pco_trans_nir(ctx, fs_nir, &fs_data, mem_ctx);
         result = pvr_volcanic_upload_graphics_shader(device, pAllocator, fs_shader,
            &pipeline->graphics.fs_shader_bo, &pipeline->graphics.fs_binary_copy,
            &pipeline->graphics.fs_binary_size);
         if (result != VK_SUCCESS)
            goto fail;
         const pco_data *sdata = pco_shader_data(fs_shader);

         pipeline->graphics.fs_usc_temps = sdata->common.temps;
         pipeline->graphics.fs_usc_coeffs = sdata->common.coeffs;
         pipeline->graphics.fs_usc_shareds = sdata->common.shareds;
         pipeline->graphics.fs_point_sampler = sdata->common.point_sampler;
         pipeline->graphics.fs_entry_offset = sdata->common.entry_offset;
         pipeline->graphics.fs_uses_w = sdata->fs.uses.w;
         pipeline->graphics.fs_uses_z = sdata->fs.uses.z;
         pipeline->graphics.fs_uses_depth_feedback =
            !sdata->fs.uses.no_isp_feedback && sdata->fs.uses.depth_feedback;
         pipeline->graphics.fs_uses_discard =
            !sdata->fs.uses.no_isp_feedback && sdata->fs.uses.discard;
         pipeline->graphics.fs_writes_memory = fs_nir->info.writes_memory;
         fs_uses_fbfetch = sdata->fs.uses.fbfetch;
         pipeline->graphics.is_translucent |= fs_uses_fbfetch;
         /* Record per-set FS shared-register descriptor ranges and the
          * fs.meta range for the draw-time SH upload (draw walks every
          * used set 0..3, not just set 0). */
         for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
            pipeline->graphics.fs_desc_set_used[s] =
               sdata->common.desc_sets[s].used;
            pipeline->graphics.fs_desc_set_sh_start[s] =
               sdata->common.desc_sets[s].range.start;
            pipeline->graphics.fs_desc_set_sh_count[s] =
               sdata->common.desc_sets[s].range.count;
            pipeline->graphics.fs_desc_set_dyn_sh_start[s] =
               sdata->common.desc_sets[s].dynamic_range.start;
            pipeline->graphics.fs_desc_set_dyn_sh_count[s] =
               sdata->common.desc_sets[s].dynamic_range.count;
         }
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
         pipeline->graphics.fs_front_face_op_start =
            sdata->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].start;
         pipeline->graphics.fs_front_face_op_count =
            sdata->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count;
         pipeline->graphics.fs_scratch_size = sdata->common.scratch;
         pipeline->graphics.fs_scratch_start = sdata->common.scratch_info.start;
         pipeline->graphics.fs_scratch_count = sdata->common.scratch_info.count;
         const bool sample_rate =
            (sdata->fs.uses.sample_shading ||
             pipeline->graphics.sample_shading_enable) &&
            sdata->fs.rasterization_samples > 1;
         pipeline->graphics.fs_sample_rate = sample_rate;
         result = pvr_volcanic_upload_fragment_pds(device, pipeline, sample_rate);
         if (result == VK_SUCCESS)
            result = pvr_volcanic_upload_coeff_pds(device, pipeline);
      }

      if (result != VK_SUCCESS)
         goto fail;

      if (has_cache_key) {
         const uint32_t vs_sz = pipeline->graphics.vs_binary_size;
         const uint32_t fs_sz = pipeline->graphics.fs_binary_size;
         const size_t total_size =
            sizeof(struct pvr_volcanic_gfx_cache_header) + vs_sz + fs_sz;
         uint8_t *blob_buf = ralloc_size(mem_ctx, total_size);
         if (blob_buf) {
            struct pvr_volcanic_gfx_cache_header *hdr =
               (struct pvr_volcanic_gfx_cache_header *)blob_buf;
            memset(hdr, 0, sizeof(*hdr));
            hdr->magic = PVR_VOLCANIC_GFX_CACHE_MAGIC;
            hdr->version = PVR_VOLCANIC_CACHE_VERSION;
            hdr->stage_mask = pipeline->graphics.stage_mask;
            hdr->vs_nir_instr_count = pipeline->graphics.vs_nir_instr_count;
            hdr->fs_nir_instr_count = pipeline->graphics.fs_nir_instr_count;
            hdr->vs_binary_size = vs_sz;
            hdr->fs_binary_size = fs_sz;

            if (vs_nir) {
               hdr->has_xfb = pipeline->graphics.has_xfb;
               hdr->xfb_buffers_written = pipeline->graphics.xfb_buffers_written;
               memcpy(hdr->xfb_strides, pipeline->graphics.xfb_strides,
                      sizeof(hdr->xfb_strides));
               hdr->vs_xfb_range = pipeline->graphics.vs_xfb_range;
               for (uint32_t loc = 0U; loc < 16U; loc++) {
                  hdr->vs_attrib_vi_start[loc] =
                     vs_data.vs.attribs[VERT_ATTRIB_GENERIC0 + loc].start;
                  hdr->vs_attrib_vi_dwords[loc] =
                     vs_data.vs.attribs[VERT_ATTRIB_GENERIC0 + loc].count;
               }
               hdr->vs_has_viewport = pipeline->graphics.vs_has_viewport;
               hdr->vs_has_layer = pipeline->graphics.vs_has_layer;
               hdr->vs_clip_cull_planes = pipeline->graphics.vs_clip_cull_planes;
               hdr->vs_output_clip_planes = pipeline->graphics.vs_output_clip_planes;
               hdr->vs_point_sampler = pipeline->graphics.vs_point_sampler;
               hdr->vs_usc_temps = pipeline->graphics.vs_usc_temps;
               hdr->vs_usc_vtxins = pipeline->graphics.vs_usc_vtxins;
               hdr->vs_usc_vtxouts = pipeline->graphics.vs_usc_vtxouts;
               hdr->vs_usc_shareds = pipeline->graphics.vs_usc_shareds;
               hdr->vs_entry_offset = pipeline->graphics.vs_entry_offset;
               hdr->vertex_pds_info = pipeline->graphics.vertex_pds_info;
               hdr->vertex_pds_info.usc_exec_offset = PVR_DEV_ADDR(0U);
               memcpy(hdr->vs_desc_set_used, pipeline->graphics.vs_desc_set_used,
                      sizeof(hdr->vs_desc_set_used));
               memcpy(hdr->vs_desc_set_sh_start, pipeline->graphics.vs_desc_set_sh_start,
                      sizeof(hdr->vs_desc_set_sh_start));
               memcpy(hdr->vs_desc_set_sh_count, pipeline->graphics.vs_desc_set_sh_count,
                      sizeof(hdr->vs_desc_set_sh_count));
               memcpy(hdr->vs_desc_set_dyn_sh_start,
                      pipeline->graphics.vs_desc_set_dyn_sh_start,
                      sizeof(hdr->vs_desc_set_dyn_sh_start));
               memcpy(hdr->vs_desc_set_dyn_sh_count,
                      pipeline->graphics.vs_desc_set_dyn_sh_count,
                      sizeof(hdr->vs_desc_set_dyn_sh_count));
               hdr->vs_push_const_start = pipeline->graphics.vs_push_const_start;
               hdr->vs_push_const_count = pipeline->graphics.vs_push_const_count;
               hdr->vs_scratch_size = pipeline->graphics.vs_scratch_size;
               hdr->vs_scratch_start = pipeline->graphics.vs_scratch_start;
               hdr->vs_scratch_count = pipeline->graphics.vs_scratch_count;
               hdr->vs_f32_linear = pipeline->graphics.vs_f32_linear;
               hdr->vs_f32_npc = pipeline->graphics.vs_f32_npc;
               hdr->vs_f32_flat = pipeline->graphics.vs_f32_flat;
            }

            if (fs_nir) {
               hdr->fs_uses_fbfetch = fs_uses_fbfetch;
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
               hdr->fs_entry_offset = pipeline->graphics.fs_entry_offset;
               hdr->fs_uses_w = pipeline->graphics.fs_uses_w;
               hdr->fs_uses_z = pipeline->graphics.fs_uses_z;
               hdr->fs_uses_depth_feedback = pipeline->graphics.fs_uses_depth_feedback;
               hdr->fs_uses_discard = pipeline->graphics.fs_uses_discard;
               hdr->fs_writes_memory = pipeline->graphics.fs_writes_memory;
               hdr->fs_sample_rate = pipeline->graphics.fs_sample_rate;
               memcpy(hdr->fs_desc_set_used, pipeline->graphics.fs_desc_set_used,
                      sizeof(hdr->fs_desc_set_used));
               memcpy(hdr->fs_desc_set_sh_start, pipeline->graphics.fs_desc_set_sh_start,
                      sizeof(hdr->fs_desc_set_sh_start));
               memcpy(hdr->fs_desc_set_sh_count, pipeline->graphics.fs_desc_set_sh_count,
                      sizeof(hdr->fs_desc_set_sh_count));
               memcpy(hdr->fs_desc_set_dyn_sh_start,
                      pipeline->graphics.fs_desc_set_dyn_sh_start,
                      sizeof(hdr->fs_desc_set_dyn_sh_start));
               memcpy(hdr->fs_desc_set_dyn_sh_count,
                      pipeline->graphics.fs_desc_set_dyn_sh_count,
                      sizeof(hdr->fs_desc_set_dyn_sh_count));
               hdr->fs_push_const_start = pipeline->graphics.fs_push_const_start;
               hdr->fs_push_const_count = pipeline->graphics.fs_push_const_count;
               hdr->fs_meta_start = pipeline->graphics.fs_meta_start;
               hdr->fs_meta_count = pipeline->graphics.fs_meta_count;
               hdr->fs_front_face_op_start = pipeline->graphics.fs_front_face_op_start;
               hdr->fs_front_face_op_count = pipeline->graphics.fs_front_face_op_count;
               hdr->fs_scratch_size = pipeline->graphics.fs_scratch_size;
               hdr->fs_scratch_start = pipeline->graphics.fs_scratch_start;
               hdr->fs_scratch_count = pipeline->graphics.fs_scratch_count;
            }

            uint8_t *dst = blob_buf + sizeof(*hdr);
            if (vs_sz && pipeline->graphics.vs_binary_copy)
               memcpy(dst, pipeline->graphics.vs_binary_copy, vs_sz);
            if (fs_sz && pipeline->graphics.fs_binary_copy)
               memcpy(dst + vs_sz, pipeline->graphics.fs_binary_copy, fs_sz);

            struct vk_raw_data_cache_object *raw_obj =
               vk_raw_data_cache_object_create(&device->vk, cache_key,
                                               sizeof(cache_key),
                                               blob_buf, total_size);
            if (raw_obj) {
               struct vk_pipeline_cache_object *inserted =
                  vk_pipeline_cache_add_object(cache, &raw_obj->base);
               vk_pipeline_cache_object_unref(&device->vk, inserted);
            }

            /* When the FS does not use discard/demote, color_only_discard has
             * zero effect on codegen, so alias the opposite depth-write state
             * without mutating pipeline state. */
            if (fs_nir && !fs_nir->info.fs.uses_discard) {
               blake3_hash alt_key;
               if (pvr_volcanic_hash_graphics_pipeline(device, pipeline, info,
                                                       vs_stage_info, fs_stage_info,
                                                       &fs_data,
                                                       !init_color_only_discard,
                                                       alt_key)) {
                  struct vk_raw_data_cache_object *alt_obj =
                     vk_raw_data_cache_object_create(&device->vk, alt_key,
                                                     sizeof(alt_key),
                                                     blob_buf, total_size);
                  if (alt_obj) {
                     struct vk_pipeline_cache_object *inserted =
                        vk_pipeline_cache_add_object(cache, &alt_obj->base);
                     vk_pipeline_cache_object_unref(&device->vk, inserted);
                  }
               }
            }
         }
      }
      pipeline->binary_encoded = true;
      ralloc_free(mem_ctx);
      pvr_volcanic_write_pipeline_feedback(
         info->pNext, info->stageCount, pipeline_start_ns, stage_durations,
         false, true);
      pPipelines[i] = pvr_volcanic_pipeline_to_handle(pipeline);
      continue;

fail:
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
      if (pipeline->graphics.fs_tex_pds.pvr_bo)
         pvr_bo_suballoc_free(pipeline->graphics.fs_tex_pds.pvr_bo);
      pvr_bo_suballoc_free(pipeline->graphics.vs_shader_bo);
      pvr_bo_suballoc_free(pipeline->graphics.fs_shader_bo);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.vs_binary_copy);
      vk_free2(&device->vk.alloc, pAllocator, pipeline->graphics.fs_binary_copy);
      ralloc_free(pipeline->graphics.vs_nir_str);
      ralloc_free(pipeline->graphics.fs_nir_str);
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
         props->subgroupSize = device->pdevice->vk.properties.subgroupSize;
      }
   } else if (pipeline->type == PVR_PIPELINE_TYPE_GRAPHICS) {
      if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_VERTEX_BIT) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   props) {
            props->stages = VK_SHADER_STAGE_VERTEX_BIT;
            VK_COPY_STR(props->name, "vertex");
            VK_COPY_STR(props->description, "Volcanic Vulkan Vertex Shader");
            props->subgroupSize = device->pdevice->vk.properties.subgroupSize;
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
            props->subgroupSize = device->pdevice->vk.properties.subgroupSize;
         }
      }
      if (pipeline->graphics.stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT) {
         vk_outarray_append_typed (VkPipelineExecutablePropertiesKHR,
                                   &out,
                                   props) {
            props->stages = VK_SHADER_STAGE_FRAGMENT_BIT;
            VK_COPY_STR(props->name, "fragment");
            VK_COPY_STR(props->description, "Volcanic Vulkan Fragment Shader");
            props->subgroupSize = device->pdevice->vk.properties.subgroupSize;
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
      } else if (stage == VK_SHADER_STAGE_GEOMETRY_BIT &&
                 pipeline->graphics.gs_cs_pipeline) {
         const struct pvr_volcanic_pipeline *gs =
            pipeline->graphics.gs_cs_pipeline;
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "Volcanic USC Binary Size");
            VK_COPY_STR(stat->description,
                        "Encoded Volcanic USC machine code size in bytes");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = gs->compute.binary_size;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "USC Temps");
            VK_COPY_STR(stat->description, "Allocated USC temporary registers");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = gs->compute.usc_temps;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "USC Shareds");
            VK_COPY_STR(stat->description, "Allocated USC shared registers");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = gs->compute.usc_shareds;
         }
         vk_outarray_append_typed (VkPipelineExecutableStatisticKHR, &out, stat) {
            VK_COPY_STR(stat->name, "NIR Instructions");
            VK_COPY_STR(stat->description, "NIR instruction count prior to PCO");
            stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            stat->value.u64 = gs->compute.nir_instr_count;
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
      } else if (stage == VK_SHADER_STAGE_GEOMETRY_BIT &&
                 pipeline->graphics.gs_cs_pipeline) {
         bin_copy = pipeline->graphics.gs_cs_pipeline->compute.binary_copy;
         bin_size = pipeline->graphics.gs_cs_pipeline->compute.binary_size;
         nir_str = pipeline->graphics.gs_cs_pipeline->compute.nir_str;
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
