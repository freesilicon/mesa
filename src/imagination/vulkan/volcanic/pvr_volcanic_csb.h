/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_VOLCANIC_CSB_H
#define PVR_VOLCANIC_CSB_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#include "pvr_device_info.h"
#include "pvr_types.h"
#include "util/macros.h"
#include "util/u_math.h"

struct pvr_volcanic_cdm_kernel_info {
   bool use_ext_block_type;
   pvr_dev_addr_t indirect_addr;
   bool event_object_present;
   bool pds_seq_dep;
   uint32_t wg_mode;
   uint32_t usc_unified_size;
   uint32_t pds_temp_size;
   uint32_t pds_data_size;
   uint32_t usc_target;
   pvr_dev_addr_t pds_data_addr;
   pvr_dev_addr_t pds_code_addr;
   uint32_t sd_type;
   bool usc_common_shared;
   uint32_t workgroup_x;
   uint32_t workgroup_y;
   uint32_t workgroup_z;
   uint32_t max_instances;
   uint32_t event_type;
   uint32_t usc_common_size;
   uint32_t workgroup_size_x;
   uint32_t workgroup_size_y;
   uint32_t workgroup_size_z;
};

#define PVR_VOLCANIC_PDS_REG64_TEMP_BASE 0x60U
#define PVR_VOLCANIC_PDS_PRED_IF0 1U
#define PVR_VOLCANIC_PDS_PRED_IF1 2U
#define PVR_VOLCANIC_PDS_PRED_AL 4U

struct pvr_volcanic_compute_pds_info {
   uint64_t doutu_src0;
   uint64_t coeff_doutu_src0;
   bool has_coeff_update;
   bool has_local_id;
   uint32_t local_id_reg;
   bool has_workgroup_id;
   uint32_t workgroup_id_reg;
   uint32_t wgid_comps;
   uint32_t wgid_dest;
   bool has_barrier_counter;
   uint32_t barrier_counter_reg;
};

struct pvr_volcanic_compute_pds_prog {
   uint32_t code[48];
   uint32_t code_size_dw;
   uint32_t data[256];
   uint32_t data_size_dw;
   uint32_t temps_used;
};

/* One DDMAD span of a multi-VBO vertex input PDS (Packet 55 §2). */
struct pvr_volcanic_vertex_vbo_dma {
   pvr_dev_addr_t buffer_addr;
   uint32_t stride;
   uint32_t copy_dwords;
   uint32_t dst_vi_offset;
   bool instanced;
};

static inline uint64_t pvr_volcanic_instance_attribute_index(
   uint32_t first_instance, uint32_t instance, uint32_t divisor)
{
   return (uint64_t)first_instance + (divisor ? instance / divisor : 0);
}

/* Only reject a fetch if its entire span starts beyond the binding.
 * A negative base vertex can be brought back in range by an index.
 */
static inline bool pvr_volcanic_vertex_base_oob(uint64_t size,
                                                uint32_t offset,
                                                int64_t index,
                                                uint32_t stride)
{
   if (!size || !stride)
      return offset >= size;
   if (index < 0)
      return false;

   /* Compare before multiplying so even a large instance index cannot wrap. */
   return offset >= size || (uint64_t)index > (size - 1 - offset) / stride;
}

struct pvr_volcanic_vertex_pds_info {
   uint32_t instance_id; /* Raw ID for a draw split into single instances. */
   uint32_t draw_id;
   pvr_dev_addr_t usc_exec_offset;
   uint32_t usc_temps;
   bool has_vertex_id;
   uint32_t vertex_id_reg;
   bool has_instance_id;
   uint32_t instance_id_reg;
   bool has_base_vertex;
   uint32_t base_vertex_reg;
   bool has_base_instance;
   uint32_t base_instance_reg;
   bool has_draw_id;
   uint32_t draw_id_reg;
};

struct pvr_volcanic_vertex_vbo_info {
   /* Base vertex address A = buffer VA + bind offset + first_vertex*stride. */
   pvr_dev_addr_t buffer_addr;
   uint32_t stride;
   /* Dwords copied per vertex by the DDMAD sequence (1..16). When 0,
    * defaults to DIV_ROUND_UP(stride, 4). */
   uint32_t copy_dwords;
   pvr_dev_addr_t usc_exec_offset;
   uint32_t usc_temps;
};

/* DCE and DOUTI use zero-based vertices; the TA clipper uses one-based
 * vertices. Vulkan FIRST skips the fan center.
 */
static inline uint32_t pvr_volcanic_flat_vertex(VkPrimitiveTopology topology,
                                                 bool provoking_last)
{
   if (provoking_last)
      return 2;

   return topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ? 1 : 0;
}

struct pvr_volcanic_coeff_pds_info {
   uint32_t smooth;
   uint32_t flat;
   uint32_t npc;
   uint32_t flat_vertex;
   bool emit_z;
   bool emit_w;
   bool emit_prim_id;
   bool bias_z;
};

struct pvr_volcanic_coeff_map_entry {
   uint16_t dest_cf_set;
   uint16_t src_slot;
   uint8_t count; /* 1..4 */
   bool persp;
   bool flat;
};

struct pvr_volcanic_coeff_pds_mapped_info {
   bool emit_z;
   bool emit_w;
   bool emit_prim_id;
   uint32_t flat_vertex;
   uint32_t entry_count;
   struct pvr_volcanic_coeff_map_entry entries[32];
};

struct pvr_volcanic_tex_image_info {
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint32_t stride;
   uint32_t texformat;
   uint32_t textype;
   uint32_t num_mip_levels;
   uint32_t baselevel;
   uint32_t smpcnt;
   uint32_t fmt_flags;
   uint32_t fbc_mode;
   bool mipmaps_present;
   bool srgb;
   bool has_swizzle;
   uint8_t swiz[4];
   pvr_dev_addr_t texaddr;
   uint32_t csc_coeff_index;
   uint32_t yuv_chroma_flags;
   pvr_dev_addr_t plane2_addr;
   pvr_dev_addr_t plane3_addr;
};

struct pvr_volcanic_pbe_info {
   pvr_dev_addr_t surface_addr;
   uint32_t packmode;
   uint32_t mrt_index;
   uint32_t source_pos;
   uint32_t source_format;
   bool emptytile;
   bool norm;
   bool gamma;
   uint32_t yuv_pack_flags;
   /* PBE channel swizzle (VOLCANIC_PBESTATE_SWIZ enum). When all zero the
    * packer uses the identity swizzle (CHAN0..CHAN3) so existing RGBA paths
    * keep byte-identical behavior. BGRA targets set (2,1,0,3). */
   uint32_t swiz_chan0;
   uint32_t swiz_chan1;
   uint32_t swiz_chan2;
   uint32_t swiz_chan3;
   uint32_t linestride;
   uint32_t size_x_log2;
   uint32_t size_y_log2;
   uint32_t size_z_log2;
   uint32_t memlayout;
   bool dither;
   uint32_t gamma_reg;
   bool downscale;
   uint32_t fbc_mode;
   uint32_t rotation;
   uint16_t minclip_x;
   uint16_t maxclip_x;
   uint16_t minclip_y;
   uint16_t maxclip_y;
   uint16_t zslice;
};

struct pvr_volcanic_dce_shader_info {
   uint32_t stage;
   uint32_t sync_or_pred_flags;
   bool stage_aux_flag;
   bool present;
   uint32_t max_instances;
   bool prim_id_enable;
   uint32_t flatshade_ctrl;
   uint32_t vertex_output_stride;
   uint32_t output_size;
   uint32_t input_size;
   uint32_t cam_vertex_count;
   uint32_t cam_size;
   uint32_t usc_unified_size;
   uint32_t usc_common_size;
   uint32_t local_mem_alloc;
   uint32_t pds_data_size;
   uint32_t pds_temp_size;
   pvr_dev_addr_t pds_code_addr;
   pvr_dev_addr_t pds_data_addr;
};

struct pvr_volcanic_dce_draw_info {
   uint32_t cut_index;
   bool cut_index_enable;
   uint32_t primitive_topology;
   uint32_t patch_count_m1;
   bool tess_enable;
   bool gs_enable;
   bool generate_prim_id;
   bool degen_cull_enable;
   bool indirect_count_present;
   bool multi_draw_present;
   uint32_t arg_desc_count;
   pvr_dev_addr_t arg_desc_addr;
   uint32_t split_count;
   pvr_dev_addr_t draw_data_addr;
   pvr_dev_addr_t indirect_count_addr;
   uint32_t draw_stride_bytes;
   uint32_t max_draw_count;
};

struct pvr_volcanic_dce_non_indexed_draw_data {
   uint32_t vertex_count;
   uint32_t instance_count;
   uint32_t first_vertex;
   uint32_t first_instance;
};

struct pvr_volcanic_dce_indexed_draw_data {
   uint64_t index_buffer_va;
   uint32_t index_buffer_size;
   uint32_t index_type;
   uint32_t index_count;
   uint32_t instance_count;
   uint32_t first_index;
   int32_t vertex_offset;
   uint32_t first_instance;
};

#define PVR_VOLCANIC_MAX_VIEWPORTS 16U
#define PVR_VOLCANIC_MAX_PPP_DWORDS 115U

struct pvr_volcanic_ppp_stencil_info {
   uint32_t cmp_mode;
   uint32_t sfail_op;
   uint32_t dpfail_op;
   uint32_t dppass_op;
   uint8_t compare_mask;
   uint8_t write_mask;
};

struct pvr_volcanic_ppp_single_vp_info {
   bool dce_scissor_active;
   uint32_t upass;
   bool two_sided;
   bool db_enable;
   bool sc_enable;
   bool stencil_test_enable;
   uint32_t objtype;
   uint32_t passtype;
   bool tag_write_disable;
   bool depth_write_disable;
   uint32_t depth_cmp_mode;
   uint32_t point_line_width;
   uint32_t stencil_ref;
   pvr_dev_addr_t pds_data_addr;
   uint32_t shader_table_index;
   bool coeff_prog_present;
   uint32_t fsr_width_log2;
   uint32_t fsr_height_log2;
   uint32_t region_clip_left;
   uint32_t region_clip_right;
   uint32_t region_clip_top;
   uint32_t region_clip_bottom;
   float viewport_a[6];
   uint32_t wclamp;
   uint32_t vtxsize;
   bool psprite_size_pres;
   bool rhw_pres;
   bool unclamped_z_pres;
   uint32_t f32_linear;
   uint32_t f32_flat;
   uint32_t f32_npc;
   bool winding_ccw;
   bool pres_prim_id_mode;
   uint32_t clip_mode;
   uint32_t flatshade_vtx;
   uint32_t cullmode;
   /* Default false (zero-init). Drops TA_STATE_STREAM_OUT1/2. */
   bool omit_stream_out_program;
   /* Default false (zero-init). Zeroes TA_STATE_STREAM_OUT0 output bit
    * (packet 45 stdin oracle); default packing is unchanged. */
   bool stream0_ta_output_zero;
};

struct pvr_volcanic_ppp_state_info {
   bool vis_test;
   uint16_t vis_reg;
   bool dce_scissor_active;
   uint32_t upass;
   bool two_sided;
   bool db_enable;
   bool sc_enable;
   bool stencil_test_enable;
   uint32_t objtype;
   uint32_t passtype;
   bool tag_write_disable;
   bool depth_write_disable;
   uint32_t depth_cmp_mode;
   uint32_t point_line_width;
   uint32_t stencil_ref;
   struct pvr_volcanic_ppp_stencil_info stencil_front;
   uint32_t stencil_back_ref;
   struct pvr_volcanic_ppp_stencil_info stencil_back;
   pvr_dev_addr_t pds_data_addr;
   uint32_t shader_table_index;
   bool coeff_prog_present;
   uint32_t fsr_width_log2;
   uint32_t fsr_height_log2;
   uint32_t region_clip_left;
   uint32_t region_clip_right;
   uint32_t region_clip_top;
   uint32_t region_clip_bottom;
   uint32_t viewport_count;
   /* Borrowed for packing; one transform per active viewport. */
   const float (*viewports)[6];
   uint32_t wclamp;
   uint32_t vtxsize;
   bool psprite_size_pres;
   bool vpt_tgt_pres;
   bool render_tgt_pres;
   bool rhw_pres;
   bool unclamped_z_pres;
   uint16_t clip_cull_planes;
   uint32_t output_clip_planes;
   uint32_t f32_linear;
   uint32_t f32_flat;
   uint32_t f32_npc;
   bool winding_ccw;
   bool pres_prim_id_mode;
   uint32_t clip_mode;
   uint32_t flatshade_vtx;
   uint32_t cullmode;
   bool omit_stream_out_program;
   bool stream0_ta_output_zero;
};

struct pvr_volcanic_zls_v2_info {
   uint32_t zformat;
   uint32_t z_resolve_mode;
   uint32_t s_resolve_mode;
   bool zloaden;
   bool zstoreen;
   bool sloaden;
   bool sstoreen;
   bool z_fbc_or_flush;
   bool s_fbc_or_flush;
   uint32_t size_x_log2;
   uint32_t size_y_log2;
   bool twiddled;
   bool fbcdc_enable;
   uint16_t min_x;
   uint16_t max_x;
   uint16_t min_y;
   uint16_t max_y;
   uint16_t stride_pixels;
};

struct pvr_volcanic_kmd_compute_stream_info {
   pvr_dev_addr_t border_color_table_addr;
   pvr_dev_addr_t cdm_ctrl_stream_base;
   pvr_dev_addr_t cdm_context_state_base;
   uint32_t cdm_resume_pds1;
   uint32_t compute_cluster_mask;
   bool force_linear_morton;
};

struct pvr_volcanic_kmd_geom_stream_info {
   uint64_t vdm_ctrl_stream_base; /* (resident_desc_va & ~7) | (handle_count << 48) */
   pvr_dev_addr_t border_color_table_addr;
   uint32_t ppp_ctrl;
   uint32_t te_psg;
   uint32_t vdm_context_resume_task0_size;
   uint32_t vdm_context_resume_task3_size;
   uint32_t view_idx;
   /* Not packed into the 44 B geom KMD stream. pvr_laguna copies
    * frag isp_scissor_base / isp_dbias_base into CMDTA ppp_scissor_base
    * and ppp_dbias_base. The bisect records the same invalid addresses.
    */
   pvr_dev_addr_t ppp_scissor_base;
   pvr_dev_addr_t ppp_dbias_base;
};

struct pvr_volcanic_kmd_frag_stream_info {
   pvr_dev_addr_t isp_scissor_base;
   pvr_dev_addr_t isp_dbias_base;
   pvr_dev_addr_t isp_oclqry_base;
   uint64_t isp_zlsctl;
   uint64_t zls_words[3];
   pvr_dev_addr_t isp_zload_store_base;
   pvr_dev_addr_t isp_stencil_load_store_base;
   uint64_t pbe_word[8][3];
   pvr_dev_addr_t border_color_table_addr;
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
   uint32_t view_idx;
   uint32_t event_pixel_pds_data;
   uint32_t zls_stride;
   uint32_t sls_stride;
};

/* CDM */
static inline unsigned
pvr_volcanic_cdm_kernel_dwords(const struct pvr_volcanic_cdm_kernel_info *info)
{
   /* KERNEL6/7 replace the three inline group counts. */
   return info->indirect_addr.addr ? 7 : 8;
}

void pvr_volcanic_pack_cdm_kernel(
   const struct pvr_volcanic_cdm_kernel_info *info,
   uint32_t *dwords_out);

void pvr_volcanic_pack_cdm_stream_link(pvr_dev_addr_t target_addr,
                                       uint32_t dwords_out[static 2]);

uint32_t pvr_volcanic_pack_cdm_terminate(void);

void pvr_volcanic_pack_cdm_usc_drain_kernel(pvr_dev_addr_t pds_data_offset,
                                            pvr_dev_addr_t pds_code_offset,
                                            uint32_t pds_data_size_chunks,
                                            uint32_t dwords_out[static 8]);

void pvr_volcanic_pack_cdm_usc_flush_kernel(pvr_dev_addr_t pds_data_offset,
                                            pvr_dev_addr_t pds_code_offset,
                                            uint32_t pds_data_size_chunks,
                                            uint32_t usc_common_size_chunks,
                                            uint32_t max_instances,
                                            uint32_t dwords_out[static 8]);

void pvr_volcanic_pack_cdm_fence_kernel(pvr_dev_addr_t pds_data_offset,
                                        pvr_dev_addr_t pds_code_offset,
                                        uint32_t pds_data_size_chunks,
                                        uint32_t dwords_out[static 8]);

void pvr_volcanic_pack_cdm_fence_kernel_dep(pvr_dev_addr_t pds_data_offset,
                                          pvr_dev_addr_t pds_code_offset,
                                          uint32_t pds_data_size_chunks,
                                          uint32_t sd_type,
                                          bool use_ext_block_type,
                                          bool pds_seq_dep,
                                          uint32_t dwords_out[static 8]);

void pvr_volcanic_pack_cdm_terminate_kernel(pvr_dev_addr_t pds_data_offset,
                                            pvr_dev_addr_t pds_code_offset,
                                            uint32_t pds_data_size_chunks,
                                            uint32_t dwords_out[static 8]);

/* PDS (Volcanic DOUTU, DOUTD, DOUTW, DOUTC, BRA, HALT & compute emitters) */
uint64_t pvr_volcanic_pack_pds_doutu_src0(pvr_dev_addr_t usc_exec_offset,
                                          uint32_t usc_temps,
                                          bool mode,
                                          bool sample_rate);

uint64_t pvr_volcanic_pack_pds_doutu_src0_for_dev(
   const struct pvr_device_info *dev_info,
   pvr_dev_addr_t usc_exec_offset,
   uint32_t usc_temps,
   bool mode,
   bool sample_rate);

void pvr_volcanic_pack_pds_doutd_dma(uint32_t dest_offset_dwords,
                                     uint32_t bsize_dwords,
                                     pvr_dev_addr_t src_addr,
                                     uint32_t dest_store,
                                     bool last,
                                     uint64_t *src0_out,
                                     uint32_t *src1_out);

uint32_t pvr_volcanic_pack_pds_doutw_src1(uint32_t dest_group_4dw,
                                          uint32_t wmask,
                                          uint32_t swizzle,
                                          uint32_t dest_store,
                                          bool last);

uint32_t pvr_volcanic_pack_pds_inst_doutd(bool cc,
                                          bool end,
                                          uint32_t src0_reg64_idx,
                                          uint32_t src1_reg32_idx);

uint32_t pvr_volcanic_pack_pds_inst_doutw(bool cc,
                                          bool end,
                                          uint32_t src0_reg64_idx,
                                          uint32_t src1_reg32_idx);

uint32_t pvr_volcanic_pack_pds_inst_doutu(bool cc,
                                          bool end,
                                          uint32_t src0_reg64_idx,
                                          uint32_t src1_reg32_idx);

uint32_t pvr_volcanic_pack_pds_inst_doutc(bool cc,
                                          bool end,
                                          uint32_t src0_reg64_idx,
                                          uint32_t src1_reg32_idx);

uint32_t pvr_volcanic_pack_pds_inst_douti(bool cc,
                                          bool end,
                                          uint32_t src0_reg64_idx,
                                          uint32_t src1_reg32_idx);

uint32_t pvr_volcanic_pack_pds_inst_bra(bool neg,
                                        uint32_t pred,
                                        int32_t rel_offset);

uint32_t pvr_volcanic_pack_pds_inst_halt(bool cc);

void pvr_volcanic_emit_compute_fence_pds(uint32_t code_out[static 4],
                                         uint32_t data_out[static 4]);

void pvr_volcanic_emit_compute_pds(
   const struct pvr_volcanic_compute_pds_info *info,
   struct pvr_volcanic_compute_pds_prog *prog_out);

void pvr_volcanic_emit_fragment_pds(
   const struct pvr_device_info *dev_info,
   pvr_dev_addr_t usc_exec_offset,
   uint32_t usc_temps,
   bool sample_rate,
   struct pvr_volcanic_compute_pds_prog *prog_out);

void pvr_volcanic_emit_eot_pds(const struct pvr_device_info *dev_info,
                               pvr_dev_addr_t usc_exec_offset,
                               uint32_t usc_temps,
                               struct pvr_volcanic_compute_pds_prog *prog_out);

void pvr_volcanic_emit_vertex_pds(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_vertex_pds_info *info,
   struct pvr_volcanic_compute_pds_prog *prog_out);

void pvr_volcanic_emit_vertex_pds_vbo(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_vertex_vbo_info *info,
   struct pvr_volcanic_compute_pds_prog *prog_out);

/* Emit the draw's vertex fetches and all system values consumed by the VS. */
void pvr_volcanic_emit_vertex_pds_vbo_multi(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_vertex_vbo_dma *dmas,
   uint32_t dma_count,
   const struct pvr_volcanic_vertex_pds_info *info,
   uint32_t base_vertex,
   uint32_t base_instance,
   struct pvr_volcanic_compute_pds_prog *prog_out);

void pvr_volcanic_emit_coeff_pds(
   const struct pvr_volcanic_coeff_pds_info *info,
   struct pvr_volcanic_compute_pds_prog *prog_out);

void pvr_volcanic_emit_coeff_pds_mapped(
   const struct pvr_volcanic_coeff_pds_mapped_info *info,
   struct pvr_volcanic_compute_pds_prog *prog_out);

void pvr_volcanic_emit_sh_dma_pds(
   pvr_dev_addr_t sh_buf_va,
   uint32_t total_dwords,
   struct pvr_volcanic_compute_pds_prog *prog_out);

void pvr_volcanic_emit_sh_dma_preamble_pds(
   const struct pvr_device_info *dev_info,
   pvr_dev_addr_t sh_buf_va,
   uint32_t total_dwords,
   pvr_dev_addr_t preamble_usc_exec_offset,
   uint32_t preamble_usc_temps,
   bool emit_halt,
   struct pvr_volcanic_compute_pds_prog *prog_out);

void pvr_volcanic_emit_texture_pds(
   pvr_dev_addr_t descriptor_va,
   struct pvr_volcanic_compute_pds_prog *prog_out);

/* TEXSTATE */
void pvr_volcanic_pack_tex_image_words(
   const struct pvr_volcanic_tex_image_info *info,
   uint64_t words_out[static 4]);

void pvr_volcanic_pack_tex_stride_image_words(
   const struct pvr_volcanic_tex_image_info *info,
   uint64_t words_out[static 4]);

uint64_t pvr_volcanic_pack_tex_image_word3(uint32_t fbc_mode,
                                           bool astc_flag,
                                           uint32_t yuv_chroma_flags,
                                           pvr_dev_addr_t plane3_addr);

uint64_t pvr_volcanic_pack_tex_sampler_point_clamp(bool non_normalized_coords);
uint64_t pvr_volcanic_pack_tex_sampler_word1(uint32_t bordercolor_index);

/* PBESTATE */
uint32_t pvr_volcanic_pack_pbe_state_word0(pvr_dev_addr_t surface_addr);

void pvr_volcanic_pack_pbe_state_words(const struct pvr_volcanic_pbe_info *info,
                                       uint32_t state_words_out[static 3]);

void pvr_volcanic_pack_pbe_reg_words(const struct pvr_volcanic_pbe_info *info,
                                     uint64_t reg_words_out[static 3]);

/* IPF */
uint32_t pvr_volcanic_pack_ipf_stream_link(pvr_dev_addr_t next_ctrl_addr);

/* DCE (Volcanic 64-bit QWORD VDM replacement) */
uint64_t pvr_volcanic_pack_dce_handle_entry(pvr_dev_addr_t stream_addr,
                                            uint32_t qword_count);

/* A handle entry holds a 16-bit QWORD count. The geometry front end locks up
 * when one component stream is longer than this.
 */
#define PVR_VOLCANIC_DCE_STREAM_MAX_QWORDS UINT16_MAX

/* Length of the next component stream to cut from the front of a DCE stream. */
uint32_t pvr_volcanic_dce_stream_split(const uint64_t *qwords, uint32_t count);

void pvr_volcanic_pack_dce_resident_desc(pvr_dev_addr_t handle_buf_addr,
                                         pvr_dev_addr_t desc_addr,
                                         uint64_t desc_out[static 2]);

uint64_t pvr_volcanic_pack_dce_ppp_state_update(pvr_dev_addr_t ppp_addr,
                                                uint32_t word_count);

uint32_t pvr_volcanic_vs_max_vertices_in_flight(uint32_t output_size);

void pvr_volcanic_pack_dce_shader_state(
   const struct pvr_volcanic_dce_shader_info *info,
   uint64_t qwords_out[static 3]);

uint32_t pvr_volcanic_pack_dce_draw(
   const struct pvr_volcanic_dce_draw_info *info,
   uint64_t qwords_out[static 5]);

uint64_t pvr_volcanic_dce_non_indexed_arg_desc(void);
uint32_t pvr_volcanic_restart_index(uint32_t index_type);
void pvr_volcanic_dce_indexed_arg_desc(uint64_t desc_out[static 2]);

void pvr_volcanic_pack_dce_depth_bias(float constant_factor,
                                      float slope_factor,
                                      float clamp,
                                      uint64_t qwords_out[static 2]);

uint64_t pvr_volcanic_pack_dce_sample_mask(uint32_t sample_mask);

uint64_t pvr_volcanic_pack_dce_scissor_hdr(uint32_t count,
                                           uint32_t table_select);

uint64_t pvr_volcanic_pack_dce_scissor_rect(uint16_t min_x,
                                            uint16_t max_x,
                                            uint16_t min_y,
                                            uint16_t max_y);

uint64_t pvr_volcanic_pack_dce_scissor_dbias_emit(uint32_t viewport_count,
                                                  bool dbias_mask_emit,
                                                  bool scissor_emit);

uint64_t pvr_volcanic_pack_dce_barrier(void);

/* PPP (Volcanic TA_STATE_* & Indirect Pixel Shader Table) */
uint32_t pvr_volcanic_pack_ppp_state(
   const struct pvr_volcanic_ppp_state_info *info,
   uint32_t *dwords_out,
   uint32_t dword_capacity);

/* Return zero for unchanged state, count for a full update, or the number
 * of words written to delta for a partial TA_STATE_HEADER update. Pass
 * prev_count = 0 when there is no previous full state.
 */
uint32_t pvr_volcanic_ppp_update(const uint32_t *words,
                                 uint32_t count,
                                 const uint32_t *prev,
                                 uint32_t prev_count,
                                 uint32_t delta[PVR_VOLCANIC_MAX_PPP_DWORDS]);

uint32_t pvr_volcanic_pack_ppp_single_viewport_state(
   const struct pvr_volcanic_ppp_single_vp_info *info,
   uint32_t *dwords_out,
   uint32_t dword_capacity);

void pvr_volcanic_pack_ppp_terminate_tiles(uint32_t tile_left,
                                           uint32_t tile_right,
                                           uint32_t tile_bottom,
                                           uint32_t dwords_out[static 3]);

void pvr_volcanic_pack_ppp_terminate(uint32_t width_px,
                                     uint32_t height_px,
                                     uint32_t dwords_out[static 3]);

uint32_t pvr_volcanic_passtype(bool run_fs,
                               bool depth_feedback,
                               bool discard,
                               bool translucent);

/* PSTBL ENTRY1 usc_common_size units for a fragment coefficient allocation:
 * one unit covers four coefficient sets (each set is 3 dwords). The field
 * is 6 bits wide.
 */
uint32_t pvr_volcanic_fs_coeff_common_units(uint32_t fs_usc_coeff_dwords);

/* At sample rate the hardware allocates one coefficient block per sample
 * from a per-pixel pool of 63 common-size units, so units * samples must
 * not exceed 63. Per-pixel shading (or a single sample) allocates once.
 */
bool pvr_volcanic_fs_coeff_common_fits(uint32_t fs_usc_coeff_dwords,
                                       bool sample_rate,
                                       uint32_t samples);

void pvr_volcanic_pack_pixel_shader_table_entry_ex(
   pvr_dev_addr_t pds_shader_base,
   pvr_dev_addr_t pds_tex_unicode_base,
   pvr_dev_addr_t pds_coeff_blob_base,
   uint32_t pds_data_dwords,
   uint32_t coeff_pds_data_dwords,
   uint32_t usc_unified_bytes,
   uint32_t fs_usc_coeff_dwords,
   bool disable_tri_merge,
   uint64_t entry_out[static 2]);

void pvr_volcanic_pack_pixel_shader_table_entry(
   pvr_dev_addr_t pds_shader_base,
   pvr_dev_addr_t pds_tex_unicode_base,
   pvr_dev_addr_t pds_coeff_blob_base,
   uint32_t pds_data_dwords,
   uint32_t coeff_pds_data_dwords,
   uint32_t usc_unified_bytes,
   uint32_t fs_usc_coeff_dwords,
   uint64_t entry_out[static 2]);

void pvr_volcanic_pack_pds_bgnd(uint64_t pds_shader_blob_offset,
                                uint64_t pds_tex_code_offset,
                                uint64_t pds_data_offset,
                                uint32_t usc_unified_bytes,
                                uint32_t pds_temp_dwords,
                                uint32_t pds_data_dwords,
                                uint64_t pds_bgnd_out[static 3]);

/* KMD_STREAM & CR */
uint32_t pvr_volcanic_pack_kmd_compute_stream(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_kmd_compute_stream_info *info,
   uint8_t *stream_out,
   uint32_t stream_capacity);

uint32_t pvr_volcanic_pack_kmd_geom_stream(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_kmd_geom_stream_info *info,
   uint8_t *stream_out,
   uint32_t stream_capacity);

uint32_t pvr_volcanic_pack_kmd_frag_stream(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_kmd_frag_stream_info *info,
   uint8_t *stream_out,
   uint32_t stream_capacity);

uint64_t pvr_volcanic_pack_cr_core_id(uint16_t b,
                                      uint16_t v,
                                      uint16_t n,
                                      uint16_t c);

uint64_t pvr_volcanic_pack_cr_soft_reset(bool garten_en);

uint32_t pvr_volcanic_pack_cr_mmu_cbase_mapping(pvr_dev_addr_t pc_phys_addr);

uint32_t pvr_volcanic_pack_cr_te_screen(uint32_t xmax_tiles,
                                        uint32_t ymax_tiles);

uint32_t pvr_volcanic_pack_cr_ppp_screen(uint32_t width_px,
                                         uint32_t height_px);

uint32_t pvr_volcanic_pack_cr_isp_mtile_size(uint32_t mtile_x,
                                             uint32_t mtile_y);

uint32_t pvr_volcanic_calc_tiles_in_flight(uint32_t max_fs_shared_dwords,
                                           uint32_t pout_dwords,
                                           uint32_t samples);

uint32_t pvr_volcanic_pack_cr_isp_ctl(uint16_t tiles_in_flight_pipe_ctl,
                                      uint16_t upass_and_mode_ctl);

uint32_t pvr_volcanic_pack_pixel_output_ctrl(const struct pvr_device_info *dev_info,
                                             unsigned output_dwords);
uint32_t pvr_volcanic_pack_cr_isp_xtp_pipe_enable(uint32_t pipe_width_mode,
                                                  bool dbias_is_int);

uint32_t pvr_volcanic_pack_cr_isp_aa(uint32_t mode);

void pvr_volcanic_pack_cr_zls_v2(const struct pvr_volcanic_zls_v2_info *info,
                                 uint32_t *zlsctl_out,
                                 uint64_t zls_words_out[static 3]);

static inline uint32_t
pvr_volcanic_compute_wg_mode(uint32_t cdm_csf,
                             uint32_t wg_invocations,
                             bool uses_barriers,
                             bool global_shmem,
                             uint32_t shared_size)
{
   /* Volcanic CDM requires KERNEL0.wg_mode=1 (BIT(20)) for 128-invocation
    * workgroups, multi-slot workgroups that are exact multiples of 128, and
    * any workgroup using barriers (even when wg_invocations < 128). Keep
    * wg_mode=1 for short (< 128) global_shmem workgroups on CSF4 and CSF5+ so
    * each workgroup gets its own USC slot/local_addr_inst and SR[INST_NUM]
    * stays workgroup-local for subgroup scratch and SETL/SAVL election.
    */
   return ((wg_invocations >= 128U && (wg_invocations % 128U) == 0U) ||
           uses_barriers ||
           (global_shmem && wg_invocations < 128U) ||
           (cdm_csf < 5U && shared_size > 0U))
             ? 1U
             : 0U;
}

static inline uint32_t
pvr_volcanic_compute_usc_common_size(uint32_t local_mem_bytes,
                                     bool has_workgroup_id)
{
   /* KERNEL8.usc_common_size counts 16-dword (64-byte) Common Store units,
    * matching shared_load (DIV_ROUND_UP(sh_dwords, 16U)). A nonzero size
    * also enables the coefficient update task used for WorkGroupID.
    */
   const uint32_t local_units = (local_mem_bytes + 63U) / 64U;
   return (local_units > 0U || !has_workgroup_id) ? local_units : 1U;
}

/* Smallest KERNEL8.usc_common_size which keeps workgroups with barriers and
 * several tasks from deadlocking, or 0 if there is no need for one.
 *
 * A workgroup keeps its Common Store allocation from its first task to its last
 * one. As long as there is space for that, a cluster starts more workgroups,
 * even if there are no temps for all of their tasks. Tasks which are resident
 * then wait at a barrier for tasks which can't start, because other waiting
 * tasks have the temps. The firmware resets the job in the end, which loses the
 * rest of the dispatch.
 *
 * Measured on DXT-48-1536: a cluster has 128 units for this, so it runs
 * 128 / usc_common_size workgroups. Temps behave like two halves of 480
 * registers, and the tasks of a workgroup don't switch to the other half if
 * theirs is full. To always make progress, one task has to fit into a half in
 * addition to the waiting ones, which are all but one of each workgroup.
 */
static inline uint32_t
pvr_volcanic_compute_barrier_common_size(uint32_t wg_invocations,
                                         uint32_t max_instances,
                                         uint32_t temps,
                                         uint32_t vtxins)
{
   const uint32_t cluster_units = 128U;
   const uint32_t half_regs = 480U;
   const uint32_t tasks = DIV_ROUND_UP(wg_invocations, max_instances);

   if (tasks <= 1U)
      return 0U;

   const uint32_t task_regs = ALIGN_POT(MAX2(temps + vtxins, 1U), 8U);
   const uint32_t half_tasks = half_regs / task_regs;
   const uint32_t workgroups =
      half_tasks > tasks ? (half_tasks - 1U) / (tasks - 1U) : 1U;

   /* The smallest size of which workgroups + 1 don't fit. */
   return cluster_units / (workgroups + 1U) + 1U;
}

#endif /* PVR_VOLCANIC_CSB_H */
