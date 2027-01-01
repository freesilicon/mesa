/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_QUEUE_H
#define PVR_QUEUE_H

#include "pvr_macros.h"
#include "util/list.h"
#include "util/simple_mtx.h"
#include "vk_queue.h"

#include "pvr_common.h"

struct vk_sync;

struct pvr_device;
struct pvr_render_ctx;
struct pvr_compute_ctx;
struct pvr_transfer_ctx;
struct pvr_kick_prof;

struct pvr_queue {
   struct vk_queue vk;

   struct pvr_device *device;

   struct pvr_render_ctx *gfx_ctx;
   struct pvr_compute_ctx *compute_ctx;
   struct pvr_compute_ctx *query_ctx;
   struct pvr_transfer_ctx *transfer_ctx;

   /* Volcanic jobs can use either the compute or render context. Chain their
    * completion and submit waits; geometry stages may advance on the prior
    * geometry sync when no fragment-to-geometry dependency requires waiting.
    */
   struct vk_sync *volcanic_wait_sync;
   struct vk_sync *volcanic_geom_wait_sync;
   bool volcanic_wait_sync_is_frag_only;
   bool volcanic_wait_sync_is_cdm_only;
   bool volcanic_geom_overlap_allowed;
   bool volcanic_saw_gs_pre_compute;
   /* What the newest geometry job with a real dependency waited for. Every
    * geometry job since only follows it in order, without side effects, so a
    * pre-pass that has none either can wait for this instead of for them. The
    * sync belongs to whoever published it, until they release it.
    */
   struct vk_sync *volcanic_geom_dep_sync;
   bool volcanic_geom_dep_valid;
   bool volcanic_geom_dep_owned;
   /* Only set while application dispatches and graphics may overlap: covers all
    * graphics jobs or all application dispatches, and what these had to wait
    * for. volcanic_wait_sync still covers everything. If NULL, the next job of
    * that kind waits for volcanic_wait_sync.
    */
   struct vk_sync *volcanic_gfx_sync;
   struct vk_sync *volcanic_compute_sync;
   /* Opt-in draw attribution: pending lane-join reasons & last barrier masks. */
   uint32_t da_compute_join_reasons;
   uint32_t da_gfx_join_reasons;
   uint64_t da_compute_src_stage;
   uint64_t da_compute_dst_stage;
   uint64_t da_compute_src_access;
   uint64_t da_compute_dst_access;
   simple_mtx_t volcanic_wait_sync_mtx;
   uint64_t volcanic_submit_seq;
   uint64_t volcanic_wait_sync_seq;
   uint64_t volcanic_completed_seq;
#define PVR_VOLCANIC_RT_CKPT_MAX 8U
#define PVR_VOLCANIC_RT_CKPT_STRIDE 8U
   struct {
      struct vk_sync *sync;
      uint64_t seq;
   } volcanic_rt_ckpt[PVR_VOLCANIC_RT_CKPT_MAX];
   uint32_t volcanic_rt_ckpt_head;
   uint32_t volcanic_rt_ckpt_count;
   uint64_t volcanic_rt_ckpt_last_seq;
#define PVR_VOLCANIC_QUEUE_SYNC_POOL_MAX 16U
   struct vk_sync *volcanic_sync_pool[PVR_VOLCANIC_QUEUE_SYNC_POOL_MAX];
   uint32_t volcanic_sync_pool_count;
   struct list_head volcanic_inflight_bo_batches;
   simple_mtx_t volcanic_inflight_mtx;
   simple_mtx_t volcanic_submit_mtx;
   struct list_head volcanic_tess_ovf_guards;
   simple_mtx_t volcanic_tess_ovf_guard_mtx;
   simple_mtx_t volcanic_tess_submit_mtx;
   int32_t volcanic_tess_ovf_guard_count;
   uint64_t volcanic_tess_submit_id;
   /* Order of timestamps written on this queue: a lower bound for the next
    * one, and the merged fences of those still pending, or -1.
    */
   uint64_t volcanic_ts_floor_ns;
   int volcanic_ts_order_fd;
   VkResult (*volcanic_resolve_tess_guards)(struct pvr_queue *queue, bool wait);
   /* NULL unless the opt-in kick profiler is enabled. */
   struct pvr_kick_prof *kick_prof;
   struct vk_sync *last_job_signal_sync[PVR_JOB_TYPE_MAX];
   struct vk_sync *next_job_wait_sync[PVR_JOB_TYPE_MAX];
};

VK_DEFINE_HANDLE_CASTS(pvr_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

#ifdef PVR_PER_ARCH
VkResult PVR_PER_ARCH(queues_create)(struct pvr_device *device,
                                     const VkDeviceCreateInfo *pCreateInfo);
#   define pvr_arch_queues_create PVR_PER_ARCH(queues_create)

void PVR_PER_ARCH(queues_destroy)(struct pvr_device *device);
#   define pvr_arch_queues_destroy PVR_PER_ARCH(queues_destroy)

#endif /* PVR_PER_ARCH */

#endif /* PVR_QUEUE_H */
