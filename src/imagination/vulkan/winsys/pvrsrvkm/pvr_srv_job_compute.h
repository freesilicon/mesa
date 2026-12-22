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

#ifndef PVR_SRV_JOB_COMPUTE_H
#define PVR_SRV_JOB_COMPUTE_H

#include <stdbool.h>
#include <vulkan/vulkan.h>

#include "pvr_macros.h"
#include "pvr_winsys.h"
#include "util/list.h"

struct rogue_fwif_cmd_compute;
struct pvr_device_info;
struct pvr_srv_abi;
struct vk_sync;

struct pvr_srv_umq_slot {
   struct list_head link;
   struct pvr_winsys_bo *bo;
   struct pvr_winsys_vma *vma;
   uint64_t va;
   int sync_fd;
};

struct pvr_srv_winsys_compute_ctx {
   struct pvr_winsys_compute_ctx base;

   void *handle;

   int timeline;

   struct pvr_winsys_bo *cb_queue_bo;
   struct pvr_winsys_vma *cb_queue_vma;
   uint64_t cb_queue_va;
   struct pvr_srv_umq_slot *cb_queue_slot;
   struct list_head umq_idle_slots;
   struct list_head umq_inflight_slots;
   struct list_head umq_pinned_slots;
   unsigned umq_idle_count;
   bool umq_lost;
};

/* Firmware compute command layout. The kernel doesn't validate the command, so
 * this must only return layouts known to match the DDK and core.
 */
enum pvr_volcanic_srv_cdm_layout {
   PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED = 0,
   PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4,
   PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4_V2,
   PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF5_DDK25,
   PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF5_DDK26,
};

#define to_pvr_srv_winsys_compute_ctx(ctx) \
   container_of(ctx, struct pvr_srv_winsys_compute_ctx, base)

/*******************************************
   Function prototypes
 *******************************************/

enum pvr_volcanic_srv_cdm_layout
pvr_volcanic_srv_get_cdm_layout(const struct pvr_srv_abi *abi,
                                const struct pvr_device_info *dev_info,
                                bool ddk26_release_cdm_v2);

VkResult pvr_srv_winsys_compute_ctx_create(
   struct pvr_winsys *ws,
   const struct pvr_winsys_compute_ctx_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_compute_ctx **const ctx_out);
void pvr_srv_winsys_compute_ctx_destroy(struct pvr_winsys_compute_ctx *ctx);
void pvr_srv_umq_slot_destroy_unquiesced(struct pvr_srv_umq_slot *slot,
                                         struct pvr_winsys *ws);

#ifdef PVR_PER_ARCH
VkResult PVR_PER_ARCH(srv_winsys_compute_submit)(
   const struct pvr_winsys_compute_ctx *ctx,
   const struct pvr_winsys_compute_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync);
#endif

VkResult pvr_volcanic_srv_winsys_compute_submit(
   const struct pvr_winsys_compute_ctx *ctx,
   const struct pvr_winsys_compute_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync);

#endif /* PVR_SRV_JOB_COMPUTE_H */
