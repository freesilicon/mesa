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

#ifndef PVR_QUERY_H
#define PVR_QUERY_H

#include "vk_object.h"
#include "util/u_thread.h"

#include "pvr_common.h"

struct pvr_device;

/* A timestamp whose GPU work has not completed. The value is read from the
 * completion fence in pvr_query_pool::volcanic_pending_fds once it signals.
 */
struct pvr_volcanic_pending_ts {
   /* Earliest time this timestamp may report. */
   uint64_t floor_ns;
   /* Fences of earlier timestamps on the same queue, or -1. */
   int order_fd;
};

struct pvr_query_pool {
   struct vk_object_base base;

   /* Stride of result_buffer to get to the start of the results for the next
    * Phantom.
    */
   uint32_t result_stride;

   VkQueryType query_type;
   uint32_t query_count;
   uint32_t query_report_count;

   /* Bytes between consecutive queries' results in result_buffer. */
   uint32_t result_elem_stride;

   struct pvr_suballoc_bo *result_buffer;
   struct pvr_suballoc_bo *availability_buffer;

   mtx_t volcanic_ts_mtx;
   bool volcanic_ts_mtx_init;
   int *volcanic_pending_fds;
   struct pvr_volcanic_pending_ts *volcanic_pending_ts;
   uint32_t volcanic_gpu_copy_pending;
};

struct pvr_query_info {
   enum pvr_query_type type;

   struct {
      bool is_dynamic_render : 1;
      bool is_suspend : 1;
   };

   union {
      struct {
         uint32_t num_query_indices;
         struct pvr_suballoc_bo *index_bo;
         uint32_t num_queries;
         struct pvr_suballoc_bo *availability_bo;
      } availability_write;

      struct {
         VkQueryPool query_pool;
         uint32_t first_query;
         uint32_t query_count;
      } reset_query_pool;

      struct {
         VkQueryPool query_pool;
         uint32_t first_query;
         uint32_t query_count;
         VkBuffer dst_buffer;
         VkDeviceSize dst_offset;
         VkDeviceSize stride;
         VkQueryResultFlags flags;
      } copy_query_results;
   };
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_query_pool,
                               base,
                               VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

VkResult pvr_query_get_results(struct pvr_device *device,
                               struct pvr_query_pool *pool,
                               uint32_t query_idx,
                               bool wait,
                               uint64_t values_out[2],
                               uint32_t *value_count_out,
                               bool *available_out);

VkResult pvr_query_get_single_result(struct pvr_device *device,
                                     struct pvr_query_pool *pool,
                                     uint32_t query_idx,
                                     bool wait,
                                     uint64_t *value_out,
                                     bool *available_out);

void pvr_query_pool_write_xfb_result(struct pvr_query_pool *pool,
                                     uint32_t query_idx,
                                     uint64_t prims_written,
                                     uint64_t prims_needed);

bool pvr_query_pool_defer_volcanic_ts(struct pvr_device *device,
                                      struct pvr_query_pool *pool,
                                      uint32_t query_idx,
                                      int sync_fd,
                                      int order_fd,
                                      uint64_t floor_ns);

bool pvr_query_pool_defer_volcanic_occlusion(struct pvr_device *device,
                                             struct pvr_query_pool *pool,
                                             uint32_t first_query,
                                             uint32_t query_count,
                                             int sync_fd);

void pvr_query_pool_clear_volcanic_ts(struct pvr_query_pool *pool,
                                      uint32_t first_query,
                                      uint32_t query_count);

VkResult pvr_query_pool_resolve_volcanic_ts(struct pvr_device *device,
                                            struct pvr_query_pool *pool,
                                            uint32_t query_idx,
                                            bool wait);

VkResult pvr_query_pool_wait_volcanic_pending(struct pvr_device *device,
                                              struct pvr_query_pool *pool,
                                              uint32_t first_query,
                                              uint32_t query_count);

void pvr_write_query_to_buffer(uint8_t *buffer,
                               VkQueryResultFlags flags,
                               uint32_t idx,
                               uint64_t value);

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(device_create_compute_query_programs)(
   struct pvr_device *device);

#   define pvr_arch_device_create_compute_query_programs \
      PVR_PER_ARCH(device_create_compute_query_programs)

void PVR_PER_ARCH(device_destroy_compute_query_programs)(
   struct pvr_device *device);

#   define pvr_arch_device_destroy_compute_query_programs \
      PVR_PER_ARCH(device_destroy_compute_query_programs)

#endif

#endif /* PVR_QUERY_H*/
