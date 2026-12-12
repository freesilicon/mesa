/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pvr_device_info.h"
#include "pvr_limits.h"

#define DXT_48_1536_CORE_ID UINT64_C(0x00470002099004bc)

int main(void)
{
   struct pvr_device_info by_bvnc = { 0 };
   struct pvr_device_info by_name = { 0 };
   uint32_t tile_x = 0, tile_y = 0;
   uint32_t tiles_x = 0, tiles_y = 0;

   assert(PVR_BVNC_PACK(71, 2, 2448, 1212) == DXT_48_1536_CORE_ID);
   assert(pvr_device_info_init(&by_bvnc, DXT_48_1536_CORE_ID) == 0);
   assert(pvr_device_info_init_public_name(&by_name, "DXT-48-1536"));
   assert(memcmp(&by_bvnc, &by_name, sizeof(by_bvnc)) == 0);

   assert(by_bvnc.ident.arch == PVR_DEVICE_ARCH_VOLCANIC);
   assert(by_bvnc.ident.b == 71 && by_bvnc.ident.v == 2 &&
          by_bvnc.ident.n == 2448 && by_bvnc.ident.c == 1212);
   assert(pvr_get_packed_bvnc(&by_bvnc) == DXT_48_1536_CORE_ID);
   assert(strcmp(by_bvnc.ident.series_name, "D-Series") == 0);
   assert(strcmp(by_bvnc.ident.public_name, "DXT-48-1536") == 0);

   /* S7_TOP, 2 SPUs, 6 USC clusters, 32x32 tiles, 32K RT. */
   assert(PVR_HAS_FEATURE(&by_bvnc, s7_top_infrastructure));
   assert(PVR_HAS_FEATURE(&by_bvnc, s7_cache_hierarchy));
   assert(PVR_HAS_FEATURE(&by_bvnc, tile_size_32x32));
   assert(!PVR_HAS_FEATURE(&by_bvnc, tile_size_16x16));
   assert(volcanic_get_num_spus(&by_bvnc) == 2U);
   assert(volcanic_get_clusters_per_spu(&by_bvnc) == 3U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, num_clusters, 0U) == 6U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, num_raster_pipes, 0U) == 2U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, num_isp_ipp_pipes, 0U) == 24U);
   assert(pvr_get_tile_size_x(&by_bvnc) == 32U);
   assert(pvr_get_tile_size_y(&by_bvnc) == 32U);

   volcanic_get_tile_size_xy(&by_bvnc, &tile_x, &tile_y);
   assert(tile_x == 32U && tile_y == 32U);

   volcanic_get_isp_num_tiles_xy(&by_bvnc, 1080U, 2424U, &tiles_x, &tiles_y);
   assert(tiles_x == 34U && tiles_y == 76U);

   assert(volcanic_get_render_size_max(&by_bvnc) == 32768U);
   assert(rogue_get_render_size_max(&by_bvnc) == 32768U);
   assert(rogue_get_render_size_max_z(&by_bvnc) == 2048U);
   assert(rogue_get_texture_extent_max(&by_bvnc) == 16384U);
   assert(pvr_get_texture_extent_max_z(&by_bvnc) == 2048U);
   assert(pvr_get_max_user_vertex_output_components(&by_bvnc) == 128U);

   /* FBCDC v5 (alg 5, arch 6, 2048 def / 32 large desc), MMUv4 + AXCACHE [61:58],
    * 1536 KiB / 6 banks / 1024-bit SLC, 40960 dwords common store.
    */
   assert(PVR_HAS_FEATURE(&by_bvnc, fb_cdc_v5));
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, fbcdc_algorithm, 0U) == 5U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, fbcdc_architecture, 0U) == 6U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, fbc_max_default_descriptors, 0U) == 2048U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, fbc_max_large_descriptors, 0U) == 32U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, common_store_size_in_dwords, 0U) == 40960U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, mmu_version, 0U) == 4U);
   assert(VOLCANIC_MMU_PT_AXCACHE_SHIFT == 58U);
   assert(VOLCANIC_MMU_PT_AXCACHE_MASK == UINT64_C(0x3C00000000000000));
   assert(VOLCANIC_MMU_AXCACHE_UNCACHED == 0x3U);
   assert(VOLCANIC_MMU_AXCACHE_CACHED_WB_RAWA == 0xFU);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, slc_size_in_kilobytes, 0U) == 1536U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, slc_banks, 0U) == 6U);
   assert(pvr_get_slc_cache_line_size(&by_bvnc) == 128U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, ray_tracing_arch, 0U) == 3U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, cdm_control_stream_format, 0U) == 5U);
   assert(PVR_GET_FEATURE_VALUE(&by_bvnc, tdm_control_stream_format, 0U) == 3U);
   assert(!PVR_HAS_ENHANCEMENT(&by_bvnc, 35421));

   /* Subgroup & CDM resume sizing. */
   assert(pvr_get_max_instances_per_task(&by_bvnc) == 128U);
   assert(volcanic_get_max_instances_per_task(&by_bvnc) == 128U);
   assert(volcanic_get_compute_max_work_group_invocations(&by_bvnc) == 1024U);
   assert(volcanic_get_cdm_context_resume_buffer_size(&by_bvnc) == 128U);
   assert(volcanic_get_cdm_context_resume_buffer_alignment(&by_bvnc) == 128U);

   /* Volcanic errata 65104 / 69700 / 74812 / 77899. */
   assert(PVR_HAS_QUIRK(&by_bvnc, 65104));
   assert(PVR_HAS_QUIRK(&by_bvnc, 69700));
   assert(PVR_HAS_QUIRK(&by_bvnc, 74812));
   assert(PVR_HAS_QUIRK(&by_bvnc, 77899));

   printf("PASS: pvr_volcanic_device_info (DXT-48-1536 71.2.2448.1212)\n");
   return 0;
}
