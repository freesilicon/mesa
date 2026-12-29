/*
 * Copyright © 2023 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_RT_DATASET_H
#define PVR_RT_DATASET_H

#include <stdint.h>
#include <stdbool.h>

#include "c11/threads.h"
#include "util/bitscan.h"
#include "util/cnd_monotonic.h"

#include "pvr_framebuffer.h"
#include "pvr_rogue_fw.h"
#include "pvr_types.h"

struct pvr_bo;
struct pvr_device;
struct pvr_free_list;
struct pvr_winsys_rt_dataset;

struct pvr_rt_dataset {
   int ref_count; /* Volcanic framebuffer, cache and recorded job references. */
   struct pvr_device *device;

   /* RT dataset information */
   uint32_t width;
   uint32_t height;
   uint32_t samples;
   uint32_t layers;

   struct pvr_free_list *global_free_list;
   struct pvr_free_list *local_free_list;

   struct pvr_bo *vheap_rtc_bo;
   pvr_dev_addr_t vheap_dev_addr;
   pvr_dev_addr_t rtc_dev_addr;

   struct pvr_bo *tpc_bo;
   uint64_t tpc_stride;
   uint64_t tpc_size;

   struct pvr_winsys_rt_dataset *ws_rt_dataset;

   /* RT data information */
   struct pvr_bo *mta_bo;
   struct pvr_bo *mlist_bo;

   struct pvr_bo *rgn_headers_bo;
   uint64_t rgn_headers_stride;

   bool need_frag;

   uint8_t rt_data_idx;

   /* Volcanic per-slot in-flight 3D synchronization. */
   mtx_t volcanic_slot_mtx;
   struct u_cnd_monotonic volcanic_slot_cnd;
   uint32_t volcanic_slot_waiters; /* Guarded by volcanic_slot_mtx. */
   bool volcanic_slot_sync_init;
   /* Packed atomic hint for rt_datas[rt_data_idx] used by lock-free overflow
    * scanning; authoritative state stays protected by volcanic_slot_mtx.
    * Bits [1:0]: state, [6:2]: queue_idx (0..30), [63:7]: inflight_seq.
    * When assigned a contiguous slot in device->volcanic_rt_cache.hints[],
    * volcanic_hint_ptr points there; otherwise it falls back to
    * &volcanic_next_hint.
    */
   uint64_t volcanic_next_hint;
   uint64_t *volcanic_hint_ptr;
   uint8_t volcanic_hint_idx;
   /* Relaxed advisory hint_idx of the last overflow dataset acquired for this
    * primary RT so alternating RT geometries do not ping-pong the global cursor.
    */
   uint8_t volcanic_last_ovf_hint_idx;

   struct {
      pvr_dev_addr_t mta_dev_addr;
      pvr_dev_addr_t mlist_dev_addr;
      pvr_dev_addr_t rgn_headers_dev_addr;
      int inflight_sync_fd;
      uint32_t inflight_queue_idx;
      uint64_t inflight_seq;
      bool slot_busy;
      uint64_t slot_gen;
   } rt_datas[ROGUE_NUM_RTDATAS];
};

#define PVR_RT_NEXT_HINT_FREE    0ULL
#define PVR_RT_NEXT_HINT_BUSY    1ULL
#define PVR_RT_NEXT_HINT_SEQ     2ULL
#define PVR_RT_NEXT_HINT_FD      3ULL
#define PVR_RT_NEXT_HINT_MAX_SEQ ((UINT64_C(1) << 57) - 1ULL)

static inline uint64_t
pvr_volcanic_rt_pack_hint(uint64_t state, uint32_t queue_idx, uint64_t seq)
{
   return (state & 3ULL) | ((uint64_t)(queue_idx & 0x1fU) << 2) | (seq << 7);
}

static inline uint64_t *
pvr_volcanic_rt_hint_ptr(struct pvr_rt_dataset *rt_dataset)
{
   return rt_dataset->volcanic_hint_ptr ? rt_dataset->volcanic_hint_ptr
                                        : &rt_dataset->volcanic_next_hint;
}

static inline uint64_t
pvr_volcanic_rt_update_next_hint_locked(struct pvr_rt_dataset *rt_dataset)
{
   const uint32_t idx = rt_dataset->rt_data_idx;
   uint64_t hint;

   if (rt_dataset->rt_datas[idx].slot_busy) {
      hint = PVR_RT_NEXT_HINT_BUSY;
   } else if (rt_dataset->rt_datas[idx].inflight_sync_fd >= 0) {
      hint = PVR_RT_NEXT_HINT_FD;
   } else if (rt_dataset->rt_datas[idx].inflight_seq > 0ULL) {
      const uint32_t q = rt_dataset->rt_datas[idx].inflight_queue_idx;
      const uint64_t s = rt_dataset->rt_datas[idx].inflight_seq;
      if (q < 31U && s <= PVR_RT_NEXT_HINT_MAX_SEQ)
         hint = pvr_volcanic_rt_pack_hint(PVR_RT_NEXT_HINT_SEQ, q, s);
      else
         hint = PVR_RT_NEXT_HINT_FD;
   } else {
      hint = PVR_RT_NEXT_HINT_FREE;
   }
   __atomic_store_n(pvr_volcanic_rt_hint_ptr(rt_dataset),
                    hint,
                    __ATOMIC_RELAXED);
   return hint;
}

void pvr_rt_datas_fini(struct pvr_rt_dataset *rt_dataset);
void pvr_rt_mlist_data_fini(struct pvr_rt_dataset *rt_dataset);
void pvr_rt_mta_data_fini(struct pvr_rt_dataset *rt_dataset);

void pvr_rt_tpc_data_fini(struct pvr_rt_dataset *rt_dataset);
void pvr_rt_vheap_rtc_data_fini(struct pvr_rt_dataset *rt_dataset);

void pvr_render_target_dataset_destroy(struct pvr_rt_dataset *rt_dataset);

static inline void
pvr_render_targets_datasets_destroy(struct pvr_render_target *render_target)
{
   u_foreach_bit (valid_idx, render_target->valid_mask) {
      struct pvr_rt_dataset *rt_dataset = render_target->rt_dataset[valid_idx];

      if (rt_dataset && render_target->valid_mask & BITFIELD_BIT(valid_idx))
         pvr_render_target_dataset_destroy(rt_dataset);

      render_target->rt_dataset[valid_idx] = NULL;
      render_target->valid_mask &= ~BITFIELD_BIT(valid_idx);
   }
}

#endif /* PVR_RT_DATASET_H */
