/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef DXT_48_1536_H
#define DXT_48_1536_H

#include <stdbool.h>

#include "pvr_device_info.h"

/* PowerVR Volcanic DXT-48-1536 (Tensor G5 / Laguna).
 * Packed BVNC 71.2.2448.1212 == 0x00470002099004bc.
 */
#define PVR_DEVICE_IDENT_71_V_2448_1212 \
   .device_id = 0x71244812, .series_name = "D-Series", \
   .public_name = "DXT-48-1536", .arch = PVR_DEVICE_ARCH_VOLCANIC

static const struct pvr_device_features pvr_device_features_71_V_2448_1212 = {
   .has_astc = true,
   .has_cdm_control_stream_format = true,
   .has_common_store_size_in_dwords = true,
   .has_compute = true,
   .has_compute_overlap = true,
   .has_eight_output_registers = true,
   .has_fb_cdc_v5 = true,
   .has_fbc_max_default_descriptors = true,
   .has_fbc_max_large_descriptors = true,
   .has_fbcdc_algorithm = true,
   .has_fbcdc_architecture = true,
   .has_gs_rta_support = true,
   .has_isp_max_tiles_in_flight = true,
   .has_isp_samples_per_pixel = true,
   .has_max_instances_per_pds_task = true,
   .has_max_multisample = true,
   .has_max_partitions = true,
   .has_max_usc_tasks = true,
   .has_mmu_version = true,
   .has_num_clusters = true,
   .has_num_isp_ipp_pipes = true,
   .has_num_raster_pipes = true,
   .has_num_spus = true,
   .has_pbe_filterable_f16 = true,
   .has_pbe_yuv = true,
   .has_pds_ddmadt = true,
   .has_ray_tracing_arch = true,
   .has_s7_cache_hierarchy = true,
   .has_s7_top_infrastructure = true,
   .has_screen_size8K = true,
   .has_screen_size32K = true,
   .has_slc_banks = true,
   .has_slc_cache_line_size_bits = true,
   .has_slc_size_in_kilobytes = true,
   .has_slc_vivt = true,
   .has_tdm_control_stream_format = true,
   .has_tile_size_32x32 = true,
   .has_tile_size_x = true,
   .has_tile_size_y = true,
   .has_tpu_array_textures = true,
   .has_tpu_border_colour_enhanced = true,
   .has_tpu_bptc = true,
   .has_tpu_dm_global_registers = true,
   .has_tpu_extended_integer_lookup = true,
   .has_tpu_image_state_v2 = true,
   .has_tpu_parallel_instances = true,
   .has_transform_feedback_query_bits = true,
   .has_unified_store_depth = true,
   .has_usc_alu_roundingmode_rne = true,
   .has_usc_f16sop_u8 = true,
   .has_usc_itrsmp = true,
   .has_usc_itrsmp_enhanced = true,
   .has_usc_itr_parallel_instances = true,
   .has_usc_min_output_registers_per_pix = true,
   .has_usc_pixel_partition_mask = true,
   .has_usc_slots = true,
   .has_uvs_banks = true,
   .has_uvs_pba_entries = true,
   .has_uvs_vtx_entries = true,
   .has_vdm_cam_size = true,
   .has_vdm_degenerate_culling = true,
   .has_vdm_object_level_lls = true,

   .cdm_control_stream_format = 5U,
   .common_store_size_in_dwords = 40960U,
   .fbc_max_default_descriptors = 2048U,
   .fbc_max_large_descriptors = 32U,
   .fbcdc_algorithm = 5U,
   .fbcdc_architecture = 6U,
   .isp_max_tiles_in_flight = 24U,
   .isp_samples_per_pixel = 4U,
   .max_instances_per_pds_task = 128U,
   .max_multisample = 4U,
   .max_partitions = 16U,
   .max_usc_tasks = 156U,
   .mmu_version = 4U,
   .num_clusters = 6U,
   .num_isp_ipp_pipes = 24U,
   .num_raster_pipes = 2U,
   .num_spus = 2U,
   .ray_tracing_arch = 3U,
   .slc_banks = 6U,
   .slc_cache_line_size_bits = 1024U,
   .slc_size_in_kilobytes = 1536U,
   .tdm_control_stream_format = 3U,
   .tile_size_x = 32U,
   .tile_size_y = 32U,
   .tpu_parallel_instances = 6U,
   .transform_feedback_query_bits = 32U,
   .unified_store_depth = 256U,
   .usc_itr_parallel_instances = 16U,
   .usc_min_output_registers_per_pix = 2U,
   .usc_slots = 64U,
   .uvs_banks = 8U,
   .uvs_pba_entries = 160U,
   .uvs_vtx_entries = 144U,
   .vdm_cam_size = 64U,
};

/* Aligned with Stage G1 drm/imagination ENHANCEMENTS_GET (count = 0;
 * Volcanic does not expose Rogue ERNs 35421/42064).
 */
static const struct pvr_device_enhancements
   pvr_device_enhancements_71_2_2448_1212 = { 0 };

static const struct pvr_device_quirks pvr_device_quirks_71_2_2448_1212 = {
   .has_brn65104 = true,
   .has_brn69700 = true,
   .has_brn74812 = true,
   .has_brn77899 = true,
};

static const struct pvr_device_info pvr_device_info_71_2_2448_1212 = {
   .ident = {
      PVR_DEVICE_IDENT_71_V_2448_1212,
      .b = 71,
      .v = 2,
      .n = 2448,
      .c = 1212,
   },
   .features = pvr_device_features_71_V_2448_1212,
   .enhancements = pvr_device_enhancements_71_2_2448_1212,
   .quirks = pvr_device_quirks_71_2_2448_1212,
};

#endif /* DXT_48_1536_H */
