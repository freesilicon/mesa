/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef VOLCANIC_HW_UTILS_H
#define VOLCANIC_HW_UTILS_H

#include <assert.h>
#include <stdint.h>

#include "pvr_types.h"

#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
/* clang-format off */
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)
/* clang-format on */

#include "csbgen/volcanic/cdm.h"
#include "csbgen/volcanic/ipf.h"
#include "csbgen/volcanic/lls.h"

#undef __pvr_make_address
#undef __pvr_get_address
#undef __pvr_address_type

#include "pvr_device_info.h"
#include "pvr_hw_utils.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "volcanic_hw_defs.h"

static_assert(VOLCANIC_MAX_INSTANCES_PER_TASK ==
                 VOLCANIC_CDMCTRL_KERNEL8_MAX_INSTANCES_MAX_SIZE + 1U,
              "VOLCANIC_MAX_INSTANCES_PER_TASK must match cdm.xml KERNEL8");

static inline void
volcanic_get_tile_size_xy(const struct pvr_device_info *dev_info,
                          uint32_t *const x_out,
                          uint32_t *const y_out)
{
   assert(dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC);
   *x_out = PVR_GET_FEATURE_VALUE(dev_info, tile_size_x, VOLCANIC_IPF_TILE_SIZE_PIXELS);
   *y_out = PVR_GET_FEATURE_VALUE(dev_info, tile_size_y, VOLCANIC_IPF_TILE_SIZE_PIXELS);
}

static inline void
volcanic_get_isp_num_tiles_xy(const struct pvr_device_info *dev_info,
                              uint32_t width,
                              uint32_t height,
                              uint32_t *const x_out,
                              uint32_t *const y_out)
{
   uint32_t tile_size_x;
   uint32_t tile_size_y;

   volcanic_get_tile_size_xy(dev_info, &tile_size_x, &tile_size_y);
   *x_out = DIV_ROUND_UP(width, tile_size_x);
   *y_out = DIV_ROUND_UP(height, tile_size_y);
}

static inline uint32_t
volcanic_get_render_size_max(const struct pvr_device_info *dev_info)
{
   assert(dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC);

   if (PVR_HAS_FEATURE(dev_info, screen_size32K))
      return VOLCANIC_MAX_RENDER_SIZE;

   return 8192U;
}

static inline uint32_t
volcanic_get_max_instances_per_task(const struct pvr_device_info *dev_info)
{
   assert(dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC);

   return PVR_GET_FEATURE_VALUE(dev_info,
                                max_instances_per_pds_task,
                                VOLCANIC_MAX_INSTANCES_PER_TASK);
}

static inline uint32_t
volcanic_get_compute_max_work_group_invocations(
   const struct pvr_device_info *dev_info)
{
   const uint32_t max_instances = volcanic_get_max_instances_per_task(dev_info);
   const uint32_t usc_slots = PVR_GET_FEATURE_VALUE(dev_info, usc_slots, 16U);

   if (usc_slots * max_instances >= VOLCANIC_MAX_COMPUTE_WORKGROUP_INVOCATIONS)
      return VOLCANIC_MAX_COMPUTE_WORKGROUP_INVOCATIONS;

   return max_instances;
}

static inline uint32_t
volcanic_get_num_spus(const struct pvr_device_info *dev_info)
{
   assert(dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC);

   return PVR_GET_FEATURE_VALUE(dev_info, num_spus, 1U);
}

static inline uint32_t
volcanic_get_clusters_per_spu(const struct pvr_device_info *dev_info)
{
   const uint32_t num_spus = volcanic_get_num_spus(dev_info);
   const uint32_t num_clusters =
      PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 1U);

   assert(num_spus > 0U);
   return DIV_ROUND_UP(num_clusters, num_spus);
}

static inline uint32_t
volcanic_get_cdm_context_resume_buffer_size(
   const struct pvr_device_info *dev_info)
{
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);

   return ALIGN_POT(VOLCANIC_LLS_CDM_CONTEXT_RESUME_BUFFER_SIZE,
                    cache_line_size);
}

static inline uint32_t
volcanic_get_cdm_context_resume_buffer_alignment(
   const struct pvr_device_info *dev_info)
{
   return MAX2(pvr_get_slc_cache_line_size(dev_info),
               (uint32_t)VOLCANIC_LLS_CDM_CONTEXT_RESUME_BUFFER_ALIGNMENT);
}

/* Fill out[6] with the ISP pixel-merge coefficients for a width x height
 * render target, in CMD3D +0x74 order: lower_x, lower_y, upper_x, upper_y,
 * scale_x, scale_y. Reference FP32 constants 0x3e89309c (~0.267949),
 * 0x3fddb3d9 (~1.732051), 0x3fbb67b2 (~1.464102).
 */
static inline void
volcanic_isp_merge_fill(uint32_t width, uint32_t height, uint32_t out[6])
{
   const float merge_lower_const = uif(0x3e89309cU);
   const float merge_upper_const = uif(0x3fddb3d9U);
   const float merge_scale_const = uif(0x3fbb67b2U);

   out[0] = fui(merge_lower_const / (float)width);
   out[1] = fui(merge_lower_const / (float)height);
   out[2] = fui(merge_upper_const / (float)width);
   out[3] = fui(merge_upper_const / (float)height);
   out[4] = fui((16.0f * (float)width) / merge_scale_const);
   out[5] = fui((16.0f * (float)height) / merge_scale_const);
}

#endif /* VOLCANIC_HW_UTILS_H */
