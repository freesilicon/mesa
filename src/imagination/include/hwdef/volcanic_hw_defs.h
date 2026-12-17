/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef VOLCANIC_HW_DEFS_H
#define VOLCANIC_HW_DEFS_H

#include <stdint.h>

#include "util/macros.h"

/* Volcanic tile and render target limits (DXT-48-1536: 32x32 tiles, 32K RT). */
#define VOLCANIC_TILE_SIZE_X 32U
#define VOLCANIC_TILE_SIZE_Y 32U
#define VOLCANIC_MAX_RENDER_SIZE 32768U
#define VOLCANIC_MAX_TEXTURE_EXTENT 16384U
#define VOLCANIC_MAX_TEXTURE_EXTENT_Z 2048U

/* Volcanic CDM compute kernel limits (volcanic/cdm.xml KERNEL8.max_instances
 * is 7-bit [31:25], giving up to 128 instances per PDS/USC task).
 */
#define VOLCANIC_MAX_INSTANCES_PER_TASK 128U
#define VOLCANIC_MAX_COMPUTE_WORKGROUP_INVOCATIONS 1024U

/* Volcanic MMUv4 addressing constants (aligned with drm/imagination Stage G1). */
#define VOLCANIC_MMU_VERSION 4U
#define VOLCANIC_MMU_VA_BITS 40U
#define VOLCANIC_MMU_PA_BITS 40U
#define VOLCANIC_MMU_PT_AXCACHE_SHIFT 58U
#define VOLCANIC_MMU_PT_AXCACHE_MASK (UINT64_C(0xF) << VOLCANIC_MMU_PT_AXCACHE_SHIFT)
#define VOLCANIC_MMU_AXCACHE_UNCACHED 0x3U
#define VOLCANIC_MMU_AXCACHE_CACHED_WB_RAWA 0xFU

/* Volcanic FBCDC v5 / architecture 6 constants. */
#define VOLCANIC_FBCDC_VERSION 5U
#define VOLCANIC_FBCDC_ALGORITHM 5U
#define VOLCANIC_FBCDC_ARCHITECTURE 6U
#define VOLCANIC_FBCDC_DESC_SIZE 16U
#define VOLCANIC_FBCDC_DEFAULT_MAX_SLOTS 2048U
#define VOLCANIC_FBCDC_LARGE_MAX_SLOTS 32U
#define VOLCANIC_FBCDC_LARGE_THRESHOLD (UINT64_C(256) * 1024U * 1024U)
#define VOLCANIC_FBCDC_HEADER_ALIGN_BYTES 256U
#define VOLCANIC_FBCDC_TILE_BYTES 256U
#define VOLCANIC_FBCDC_INDIRECT_BIT BITFIELD64_BIT(47U)
#define VOLCANIC_FBCDC_LARGE_BIT BITFIELD64_BIT(39U)
#define VOLCANIC_FBCDC_DEFAULT_SLOT_SHIFT 28U
#define VOLCANIC_FBCDC_LARGE_SLOT_SHIFT 34U

/* Volcanic S7_TOP SLC cache line constants (1024-bit / 128-byte line). */
#define VOLCANIC_SLC_CACHE_LINE_SIZE_BITS 1024U
#define VOLCANIC_SLC_CACHE_LINE_SIZE_BYTES \
   (VOLCANIC_SLC_CACHE_LINE_SIZE_BITS / 8U)

/* Sentinel for unsupported/invalid volcanic/texstate.xml 8-bit FORMAT field. */
#define VOLCANIC_TEXSTATE_FORMAT_INVALID 0xFFU

/* Volcanic border color table capacity (matches Vulkan custom border count). */
#define VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES 128U

#endif /* VOLCANIC_HW_DEFS_H */
