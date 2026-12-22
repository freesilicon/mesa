/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_VOLCANIC_FWIF_CDM_DDK25_H
#define PVR_VOLCANIC_FWIF_CDM_DDK25_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "util/macros.h"

/* Compute command of the DDK 25.3 firmware for BVNC 71.2.2448.1212. The kernel
 * passes it through without looking at it, so a successful kick doesn't imply
 * that the layout matches. Don't use it for any other DDK or core.
 */
struct pvr_volcanic_fwif_cmd_cdm_ddk25 {
   uint32_t frame_num;
   uint32_t pad_04;
   /* Device addresses in units of 4 bytes. */
   uint64_t tpu_border_colour_table;
   uint64_t tpu_yuv_csc_coeff;
   uint64_t cdm_ctrl_stream_base;
   uint64_t cdm_context_state_base;
   uint64_t usc_shared_alloc;
   uint64_t cdm_snapshot_buffer;
   uint32_t cdm_item;
   uint32_t pad_3c;
   uint32_t flags;
   uint32_t task_override;
   /* 0 selects the firmware default. */
   uint32_t usc_task_range_limit;
   uint32_t usc_task_stride;
   uint64_t reserved_50;
   /* Only used by secure kicks. */
   uint64_t secure_csw[4];
};

#define PVR_VOLCANIC_CDM_DDK25_FLAG_PREVENT_ALL_OVERLAP BITFIELD_BIT(1U)
#define PVR_VOLCANIC_CDM_DDK25_FLAG_DEFAULT BITFIELD_BIT(4U)

#define PVR_VOLCANIC_CDM_DDK25_SNAPSHOT_BUFFER_ALIGNMENT 128U

/* Shared registers are allocated in units of 64 dwords (256 bytes). This isn't
 * the unit of the common store sizes in the control stream, which is 16 dwords.
 */
#define PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_UNIT_DWORDS 64U
#define PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_SHIFT 13U
#define PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_MASK 0x3fe000U
/* Limit of the allocation itself, the 9-bit field could hold more. */
#define PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_MAX_DWORDS 2048U

#define PVR_VOLCANIC_CDM_DDK25_TASK_STRIDE_SPACE 0x4000U
#define PVR_VOLCANIC_CDM_DDK25_TASK_RANGE_LIMIT_MAX 61U

struct pvr_volcanic_cdm_ddk25_info {
   uint32_t frame_num;
   /* Already in units of 4 bytes, as packed for the command stream. */
   uint64_t border_colour_table;
   uint64_t yuv_csc_coeff_addr;
   uint64_t ctrl_stream_addr;
   uint64_t context_state_addr;
   uint64_t snapshot_buffer_addr;
   uint32_t shared_dwords;
   /* 0 leaves both the task range limit and stride to the firmware. */
   uint32_t task_stride;
   bool prevent_all_overlap;
};

/* Only valid up to PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_MAX_DWORDS. */
static inline uint32_t
pvr_volcanic_cdm_ddk25_shared_alloc(uint32_t shared_dwords)
{
   return (DIV_ROUND_UP(shared_dwords,
                        PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_UNIT_DWORDS)
           << PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_SHIFT) &
          PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_MASK;
}

/* Returns false if the job can't be expressed in the command. */
static inline bool
pvr_volcanic_cdm_ddk25_build(const struct pvr_volcanic_cdm_ddk25_info *info,
                             struct pvr_volcanic_fwif_cmd_cdm_ddk25 *cmd)
{
   if (!info->ctrl_stream_addr || !info->context_state_addr ||
       !info->snapshot_buffer_addr ||
       info->snapshot_buffer_addr %
          PVR_VOLCANIC_CDM_DDK25_SNAPSHOT_BUFFER_ALIGNMENT) {
      return false;
   }

   if (info->shared_dwords > PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_MAX_DWORDS)
      return false;

   /* The range limit would become 0, i.e. the much larger default. */
   if (info->task_stride > PVR_VOLCANIC_CDM_DDK25_TASK_STRIDE_SPACE)
      return false;

   memset(cmd, 0, sizeof(*cmd));

   cmd->frame_num = info->frame_num;
   cmd->tpu_border_colour_table = info->border_colour_table;
   cmd->tpu_yuv_csc_coeff = info->yuv_csc_coeff_addr >> 2;
   cmd->cdm_ctrl_stream_base = info->ctrl_stream_addr;
   cmd->cdm_context_state_base = info->context_state_addr;
   cmd->usc_shared_alloc =
      pvr_volcanic_cdm_ddk25_shared_alloc(info->shared_dwords);
   cmd->cdm_snapshot_buffer = info->snapshot_buffer_addr;

   cmd->flags = PVR_VOLCANIC_CDM_DDK25_FLAG_DEFAULT;
   if (info->prevent_all_overlap)
      cmd->flags |= PVR_VOLCANIC_CDM_DDK25_FLAG_PREVENT_ALL_OVERLAP;

   if (info->task_stride) {
      cmd->usc_task_range_limit =
         MIN2(PVR_VOLCANIC_CDM_DDK25_TASK_STRIDE_SPACE / info->task_stride,
              PVR_VOLCANIC_CDM_DDK25_TASK_RANGE_LIMIT_MAX);
      cmd->usc_task_stride = info->task_stride;
   }

   return true;
}

#endif /* PVR_VOLCANIC_FWIF_CDM_DDK25_H */
