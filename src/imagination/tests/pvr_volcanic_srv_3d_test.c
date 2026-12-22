/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_device_info.h"
#include "pvr_srv.h"
#include "pvr_srv_bo.h"
#include "pvr_srv_bridge.h"
#include "pvr_srv_job_common.h"
#include "pvr_srv_job_render.h"
#include "pvr_srv_sync.h"
#include "pvr_srv_sync_prim.h"
#include "pvr_winsys.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "util/vma.h"
#include "vk_alloc.h"
#include "vk_log.h"
#include "volcanic/pvr_volcanic_csb.h"

#undef NDEBUG
#include <assert.h>

/* =========================================================================
 * Minimal in-process spy harness for pvrsrvkm bridge/sync/BO calls.
 * ========================================================================= */

enum spy_event_kind {
   SPY_EV_ALLOC_PMR = 1,
   SPY_EV_FREE_PMR,
   SPY_EV_RESERVE_MAP,
   SPY_EV_UNMAP_PMR,
   SPY_EV_UNRESERVE_RANGE,
   SPY_EV_CREATE_FL,
   SPY_EV_DESTROY_FL,
   SPY_EV_CREATE_HWRT,
   SPY_EV_DESTROY_HWRT,
   SPY_EV_FREE_SYNC_PRIM,
   SPY_EV_CREATE_RCTX,
   SPY_EV_DESTROY_RCTX,
   SPY_EV_KICK_TA3D2,
};

struct spy_state {
   enum spy_event_kind events[64];
   uint32_t event_count;

   uintptr_t next_handle;
   uint32_t next_sync_offset;
   uint32_t active_pmrs;
   uint32_t active_reservations;
   uint32_t active_sync_prims;
   uint32_t active_dce_bos;
   uint32_t active_dce_vmas;
   uint64_t last_dce_bo_size;

   /* Last PMR / reserve_map parameters */
   uint64_t last_pmr_size;
   uint32_t last_pmr_log2_page_size;
   uint64_t last_pmr_flags;
   void *last_map_heap;
   uint64_t last_map_flags;
   uint64_t last_map_addr;

   /* Last free list create parameters */
   uint32_t last_fl_max;
   uint32_t last_fl_init;
   uint32_t last_fl_grow;
   void *last_fl_parent;
   VkResult fail_create_fl;

   /* Last HWRT create/destroy & sync_prim fault injection */
   uint64_t last_hwrt_vheap;
   uint64_t last_hwrt_tail_ptr;
   uint16_t last_hwrt_max_rts;
   VkResult fail_destroy_hwrt;
   uint32_t sync_prim_alloc_calls;
   uint32_t sync_prim_fail_on_call;

   /* Last render context create parameters */
   uint8_t last_rctx_geom_data[PVR_VOLCANIC_CTX_DATA_GEOM_SIZE];
   uint8_t last_rctx_frag_data[PVR_VOLCANIC_CTX_DATA_FRAG_SIZE];
   uint32_t last_rctx_flags;
   uint64_t last_rctx_robustness_addr;

   /* Last kick parameters */
   uint32_t kick_calls;
   uint32_t kick_retry_remaining;
   uint64_t retry_deadline_ns;
   uint32_t last_kick_geom_fence_cnt;
   uint32_t last_kick_geom_fence_offset;
   uint32_t last_kick_geom_fence_val;
   uint32_t last_kick_geom_update_cnt;
   uint32_t last_kick_geom_update_offset;
   uint32_t last_kick_geom_update_val;
   uint32_t last_kick_frag_update_cnt;
   uint32_t last_kick_frag_update_offset;
   uint32_t last_kick_frag_update_val;
   void *last_kick_pr_block;
   uint32_t last_kick_pr_offset;
   uint32_t last_kick_pr_val;
   void *last_kick_hwrt;
   int32_t last_kick_check_geom_fd;
   int32_t last_kick_check_frag_fd;
   int32_t last_kick_update_timeline_geom;
   int32_t last_kick_update_timeline_frag;
   uint32_t last_kick_cmd_geom_size;
   struct pvr_volcanic_fwif_cmd_ta last_kick_cmd_geom;
   uint32_t last_kick_cmd_pr_size;
   uint32_t last_kick_cmd_frag_size;
   bool last_kick_frag_ptr_nonnull;
   union pvr_volcanic_fwif_cmd_3d last_kick_cmd_frag;
   bool last_kick_geom;
   bool last_kick_pr;
   bool last_kick_frag;
   bool emit_signal_fds;
};

static struct spy_state g_spy;

static void spy_reset(void)
{
   memset(&g_spy, 0, sizeof(g_spy));
   g_spy.next_handle = 0x1000U;
   g_spy.retry_deadline_ns = UINT64_MAX;
   g_spy.last_kick_check_geom_fd = -1;
   g_spy.last_kick_check_frag_fd = -1;
   g_spy.last_kick_update_timeline_geom = -1;
   g_spy.last_kick_update_timeline_frag = -1;
}

static void spy_record(enum spy_event_kind ev)
{
   if (g_spy.event_count < ARRAY_SIZE(g_spy.events))
      g_spy.events[g_spy.event_count++] = ev;
}

static void *spy_alloc_handle(void)
{
   g_spy.next_handle += 0x10U;
   return (void *)g_spy.next_handle;
}

static int make_dummy_fd(void)
{
   int fds[2];
   assert(pipe(fds) == 0);
   close(fds[1]);
   return fds[0];
}

VkResult __vk_errorf(const void *_obj UNUSED,
                     VkResult error,
                     const char *file UNUSED,
                     int line UNUSED,
                     const char *format UNUSED,
                     ...)
{
   return error;
}

uint64_t pvr_srv_kick_retry_deadline_ns(void)
{
   return g_spy.retry_deadline_ns;
}

VkResult pvr_srv_create_timeline(int render_fd UNUSED, int *const fd_out)
{
   *fd_out = make_dummy_fd();
   return VK_SUCCESS;
}

void pvr_srv_set_timeline_name(const struct pvr_srv_winsys *srv_ws UNUSED,
                               int timeline_fd,
                               const char *name)
{
   assert(timeline_fd >= 0);
   assert(name);
}

void pvr_srv_wait_kick_retry(const struct pvr_srv_winsys *srv_ws UNUSED)
{
}

VkResult pvr_srv_alloc_pmr(int fd UNUSED,
                           const struct pvr_srv_abi *abi UNUSED,
                           uint64_t size,
                           uint64_t block_size UNUSED,
                           uint32_t phy_blocks UNUSED,
                           uint32_t virt_blocks UNUSED,
                           uint32_t log2_page_size,
                           uint64_t flags,
                           uint32_t pid UNUSED,
                           void **const pmr_out)
{
   spy_record(SPY_EV_ALLOC_PMR);
   g_spy.last_pmr_size = size;
   g_spy.last_pmr_log2_page_size = log2_page_size;
   g_spy.last_pmr_flags = flags;
   g_spy.active_pmrs++;
   *pmr_out = spy_alloc_handle();
   return VK_SUCCESS;
}

void pvr_srv_free_pmr(int fd UNUSED,
                      const struct pvr_srv_abi *abi UNUSED,
                      void *pmr)
{
   assert(pmr != NULL);
   assert(g_spy.active_pmrs > 0U);
   g_spy.active_pmrs--;
   spy_record(SPY_EV_FREE_PMR);
}

VkResult pvr_srv_devmem_int_reserve_range_and_map_pmr(
   int fd UNUSED,
   const struct pvr_srv_abi *abi UNUSED,
   void *server_heap,
   pvr_dev_addr_t addr UNUSED,
   uint64_t size UNUSED,
   void *pmr,
   uint64_t flags,
   void **const reservation_out)
{
   assert(server_heap != NULL);
   assert(pmr != NULL);
   spy_record(SPY_EV_RESERVE_MAP);
   g_spy.last_map_heap = server_heap;
   g_spy.last_map_flags = flags;
   g_spy.last_map_addr = addr.addr;
   g_spy.active_reservations++;
   *reservation_out = spy_alloc_handle();
   return VK_SUCCESS;
}

void pvr_srv_int_unmap_pmr(int fd UNUSED,
                           const struct pvr_srv_abi *abi UNUSED,
                           void *mapping)
{
   assert(mapping != NULL);
   spy_record(SPY_EV_UNMAP_PMR);
}

void pvr_srv_devmem_int_unreserve_range(int fd UNUSED,
                                        const struct pvr_srv_abi *abi UNUSED,
                                        void *reservation)
{
   assert(reservation != NULL);
   assert(g_spy.active_reservations > 0U);
   g_spy.active_reservations--;
   spy_record(SPY_EV_UNRESERVE_RANGE);
}

VkResult pvr_srv_rgx_create_free_list_ddk25(int fd UNUSED,
                                            const struct pvr_srv_abi *abi UNUSED,
                                            void *mem_ctx_priv_data UNUSED,
                                            uint32_t max_free_list_pages,
                                            uint32_t init_free_list_pages,
                                            uint32_t grow_free_list_pages,
                                            uint32_t grow_param_threshold UNUSED,
                                            void *global_free_list,
                                            bool free_list_check UNUSED,
                                            void *free_list_and_state_res UNUSED,
                                            void **const cleanup_cookie_out)
{
   spy_record(SPY_EV_CREATE_FL);
   g_spy.last_fl_max = max_free_list_pages;
   g_spy.last_fl_init = init_free_list_pages;
   g_spy.last_fl_grow = grow_free_list_pages;
   g_spy.last_fl_parent = global_free_list;
   if (g_spy.fail_create_fl != VK_SUCCESS)
      return g_spy.fail_create_fl;
   *cleanup_cookie_out = spy_alloc_handle();
   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_destroy_free_list_abi(int fd UNUSED,
                                           const struct pvr_srv_abi *abi UNUSED,
                                           void *cleanup_cookie)
{
   assert(cleanup_cookie != NULL);
   spy_record(SPY_EV_DESTROY_FL);
   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_create_hwrt_dataset_ddk25(
   int fd UNUSED,
   const struct pvr_srv_abi *abi UNUSED,
   pvr_dev_addr_t vheap_table_dev_addr,
   void *mlists_reservation UNUSED,
   void *pm_states_reservation UNUSED,
   const pvr_dev_addr_t *tail_ptrs_dev_addrs,
   void **free_lists UNUSED,
   uint16_t max_rts,
   void **hwrt_dataset_out)
{
   spy_record(SPY_EV_CREATE_HWRT);
   g_spy.last_hwrt_vheap = vheap_table_dev_addr.addr;
   g_spy.last_hwrt_tail_ptr = tail_ptrs_dev_addrs[0].addr;
   g_spy.last_hwrt_max_rts = max_rts;
   hwrt_dataset_out[0] = spy_alloc_handle();
   hwrt_dataset_out[1] = spy_alloc_handle();
   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_destroy_hwrt_dataset_abi(int fd UNUSED,
                                              const struct pvr_srv_abi *abi UNUSED,
                                              void *hwrt_dataset)
{
   assert(hwrt_dataset != NULL);
   spy_record(SPY_EV_DESTROY_HWRT);
   return g_spy.fail_destroy_hwrt;
}

VkResult pvr_srv_rgx_create_render_context_ddk25(
   int fd UNUSED,
   const struct pvr_srv_abi *abi UNUSED,
   int32_t priority UNUSED,
   uint32_t framework_cmd_size UNUSED,
   const uint8_t *framework_cmd UNUSED,
   void *priv_data UNUSED,
   uint32_t geom_context_data_size,
   const uint8_t *geom_context_data,
   uint32_t frag_context_data_size,
   const uint8_t *frag_context_data,
   uint32_t packed_ccb_size_u8888 UNUSED,
   uint32_t context_flags,
   uint64_t robustness_address,
   uint32_t max_geom_deadline_ms UNUSED,
   uint32_t max_frag_deadline_ms UNUSED,
   void **const render_context_out)
{
   spy_record(SPY_EV_CREATE_RCTX);
   assert(geom_context_data_size == PVR_VOLCANIC_CTX_DATA_GEOM_SIZE);
   assert(frag_context_data_size == PVR_VOLCANIC_CTX_DATA_FRAG_SIZE);
   memcpy(g_spy.last_rctx_geom_data, geom_context_data, geom_context_data_size);
   memcpy(g_spy.last_rctx_frag_data, frag_context_data, frag_context_data_size);
   g_spy.last_rctx_flags = context_flags;
   g_spy.last_rctx_robustness_addr = robustness_address;
   *render_context_out = spy_alloc_handle();
   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_destroy_render_context_abi(int fd UNUSED,
                                                const struct pvr_srv_abi *abi UNUSED,
                                                void *render_context)
{
   assert(render_context != NULL);
   spy_record(SPY_EV_DESTROY_RCTX);
   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_kick_render2_ddk25(
   int fd UNUSED,
   const struct pvr_srv_abi *abi UNUSED,
   void *render_ctx UNUSED,
   uint32_t client_geom_fence_count,
   void **client_geom_fence_sync_prim_block UNUSED,
   uint32_t *client_geom_fence_sync_offset,
   uint32_t *client_geom_fence_value,
   uint32_t client_geom_update_count,
   void **client_geom_update_sync_prim_block UNUSED,
   uint32_t *client_geom_update_sync_offset,
   uint32_t *client_geom_update_value,
   uint32_t client_frag_update_count,
   void **client_frag_update_sync_prim_block UNUSED,
   uint32_t *client_frag_update_sync_offset,
   uint32_t *client_frag_update_value,
   void *pr_fence_ufo_sync_prim_block,
   uint32_t client_pr_fence_ufo_sync_offset,
   uint32_t client_pr_fence_value,
   int32_t check_fence,
   int32_t update_timeline UNUSED,
   int32_t *const update_fence_out,
   char *update_fence_name UNUSED,
   int32_t check_fence_frag,
   int32_t update_timeline_frag UNUSED,
   int32_t *const update_fence_frag_out,
   char *update_fence_name_frag UNUSED,
   uint32_t cmd_geom_size,
   uint8_t *cmd_geom,
   uint32_t cmd_frag_pr_size,
   uint8_t *cmd_frag_pr UNUSED,
   uint32_t cmd_frag_size,
   uint8_t *cmd_frag,
   uint32_t ext_job_ref UNUSED,
   bool kick_geom,
   bool kick_pr,
   bool kick_frag,
   bool abort UNUSED,
   uint32_t pdump_flags UNUSED,
   void *hw_rt_dataset,
   void *zs_buffer UNUSED,
   void *msaa_scratch_buffer UNUSED,
   uint32_t sync_pmr_count UNUSED,
   uint32_t *sync_pmr_flags UNUSED,
   void **sync_pmrs UNUSED,
   uint32_t render_target_size UNUSED,
   uint32_t num_draw_calls UNUSED,
   uint32_t num_indices UNUSED,
   uint32_t num_mrts UNUSED,
   uint64_t deadline UNUSED)
{
   spy_record(SPY_EV_KICK_TA3D2);
   g_spy.kick_calls++;

   if (g_spy.kick_retry_remaining > 0U) {
      g_spy.kick_retry_remaining--;
      return VK_NOT_READY;
   }

   g_spy.last_kick_geom_fence_cnt = client_geom_fence_count;
   g_spy.last_kick_geom_fence_offset =
      client_geom_fence_count ? client_geom_fence_sync_offset[0] : 0U;
   g_spy.last_kick_geom_fence_val =
      client_geom_fence_count ? client_geom_fence_value[0] : 0U;
   g_spy.last_kick_geom_update_cnt = client_geom_update_count;
   g_spy.last_kick_geom_update_offset =
      client_geom_update_count ? client_geom_update_sync_offset[0] : 0U;
   g_spy.last_kick_geom_update_val =
      client_geom_update_count ? client_geom_update_value[0] : 0U;
   g_spy.last_kick_frag_update_cnt = client_frag_update_count;
   g_spy.last_kick_frag_update_offset =
      client_frag_update_count ? client_frag_update_sync_offset[0] : 0U;
   g_spy.last_kick_frag_update_val =
      client_frag_update_count ? client_frag_update_value[0] : 0U;
   g_spy.last_kick_pr_block = pr_fence_ufo_sync_prim_block;
   g_spy.last_kick_pr_offset = client_pr_fence_ufo_sync_offset;
   g_spy.last_kick_pr_val = client_pr_fence_value;
   g_spy.last_kick_hwrt = hw_rt_dataset;
   g_spy.last_kick_check_geom_fd = check_fence;
   g_spy.last_kick_check_frag_fd = check_fence_frag;
   g_spy.last_kick_update_timeline_geom = update_timeline;
   g_spy.last_kick_update_timeline_frag = update_timeline_frag;

   g_spy.last_kick_cmd_geom_size = cmd_geom_size;
   assert(cmd_geom_size == sizeof(g_spy.last_kick_cmd_geom));
   memcpy(&g_spy.last_kick_cmd_geom, cmd_geom, cmd_geom_size);

   g_spy.last_kick_cmd_pr_size = cmd_frag_pr_size;
   assert(cmd_frag_pr_size <= sizeof(union pvr_volcanic_fwif_cmd_3d));

   g_spy.last_kick_cmd_frag_size = cmd_frag_size;
   g_spy.last_kick_frag_ptr_nonnull = (cmd_frag != NULL);
   memset(&g_spy.last_kick_cmd_frag, 0, sizeof(g_spy.last_kick_cmd_frag));
   if (cmd_frag && cmd_frag_size > 0U) {
      assert(cmd_frag_size <= sizeof(g_spy.last_kick_cmd_frag));
      memcpy(&g_spy.last_kick_cmd_frag, cmd_frag, cmd_frag_size);
   }

   g_spy.last_kick_geom = kick_geom;
   g_spy.last_kick_pr = kick_pr;
   g_spy.last_kick_frag = kick_frag;

   if (g_spy.emit_signal_fds) {
      *update_fence_out = update_timeline >= 0 ? make_dummy_fd() : -1;
      *update_fence_frag_out =
         (kick_frag && update_timeline_frag >= 0) ? make_dummy_fd() : -1;
   } else {
      *update_fence_out = -1;
      *update_fence_frag_out = -1;
   }

   return VK_SUCCESS;
}

/* Unused Rogue bridge stubs (required to link pvr_srv_job_render.c). */
VkResult pvr_srv_rgx_create_free_list(int fd UNUSED,
                                      void *mem_ctx_priv_data UNUSED,
                                      uint32_t max_free_list_pages UNUSED,
                                      uint32_t init_free_list_pages UNUSED,
                                      uint32_t grow_free_list_pages UNUSED,
                                      uint32_t grow_param_threshold UNUSED,
                                      void *global_free_list UNUSED,
                                      enum pvr_srv_bool free_list_check UNUSED,
                                      pvr_dev_addr_t free_list_dev_addr UNUSED,
                                      void *free_list_pmr UNUSED,
                                      uint64_t pmr_offset UNUSED,
                                      void **const cleanup_cookie_out UNUSED)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

void pvr_srv_rgx_destroy_free_list(int fd UNUSED, void *cleanup_cookie UNUSED)
{
}

void pvr_srv_rgx_destroy_hwrt_dataset(int fd UNUSED, void *hwrt_dataset UNUSED)
{
}

VkResult pvr_srv_rgx_create_render_context(
   int fd UNUSED,
   uint32_t priority UNUSED,
   pvr_dev_addr_t vdm_callstack_addr UNUSED,
   uint32_t call_stack_depth UNUSED,
   uint32_t reset_framework_cmd_size UNUSED,
   uint8_t *reset_framework_cmd UNUSED,
   void *priv_data UNUSED,
   uint32_t static_render_context_state_size UNUSED,
   uint8_t *static_render_context_state UNUSED,
   uint32_t packed_ccb_size UNUSED,
   uint32_t context_flags UNUSED,
   uint64_t robustness_address UNUSED,
   uint32_t max_geom_deadline_ms UNUSED,
   uint32_t max_frag_deadline_ms UNUSED,
   void **const render_context_out UNUSED)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VkResult pvr_srv_rgx_destroy_render_context(int fd UNUSED,
                                            void *render_context UNUSED)
{
   return VK_SUCCESS;
}

/* Sync prim & sync stubs */
struct pvr_srv_sync_prim *pvr_srv_sync_prim_alloc(struct pvr_srv_winsys *srv_ws)
{
   g_spy.sync_prim_alloc_calls++;
   if (g_spy.sync_prim_fail_on_call &&
       g_spy.sync_prim_alloc_calls == g_spy.sync_prim_fail_on_call) {
      return NULL;
   }

   struct pvr_srv_sync_prim *sp = vk_zalloc(srv_ws->base.alloc,
                                            sizeof(*sp),
                                            8,
                                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   assert(sp != NULL);
   sp->ctx = &srv_ws->sync_prim_ctx;
   sp->offset = g_spy.next_sync_offset;
   g_spy.next_sync_offset += 4U;
   sp->value = 0U;
   g_spy.active_sync_prims++;
   return sp;
}

void pvr_srv_sync_prim_free(struct pvr_srv_winsys *srv_ws,
                            struct pvr_srv_sync_prim *sync_prim)
{
   if (!sync_prim)
      return;
   assert(g_spy.active_sync_prims > 0U);
   g_spy.active_sync_prims--;
   spy_record(SPY_EV_FREE_SYNC_PRIM);
   vk_free(srv_ws->base.alloc, sync_prim);
}

void pvr_srv_sync_finish(struct vk_device *device UNUSED, struct vk_sync *sync)
{
   struct pvr_srv_sync *s = container_of(sync, struct pvr_srv_sync, base);
   if (s->fd >= 0) {
      close(s->fd);
      s->fd = -1;
   }
}

void pvr_srv_set_sync_payload(struct pvr_srv_sync *srv_sync, int payload)
{
   if (srv_sync->fd >= 0)
      close(srv_sync->fd);
   srv_sync->fd = payload;
   srv_sync->signaled = (payload < 0);
}

/* DCE BO/VMA stubs */
VkResult pvr_srv_winsys_buffer_create(struct pvr_winsys *ws,
                                      uint64_t size,
                                      uint64_t alignment UNUSED,
                                      enum pvr_winsys_bo_type type UNUSED,
                                      uint32_t ws_flags UNUSED,
                                      struct pvr_winsys_bo **const bo_out)
{
   struct pvr_srv_winsys_bo *bo = vk_zalloc(ws->alloc,
                                            sizeof(*bo),
                                            8,
                                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   assert(bo != NULL);
   bo->base.ws = ws;
   bo->base.size = size;
   g_spy.last_dce_bo_size = size;
   g_spy.active_dce_bos++;
   *bo_out = &bo->base;
   return VK_SUCCESS;
}

void pvr_srv_winsys_buffer_destroy(struct pvr_winsys_bo *bo)
{
   struct pvr_winsys *ws = bo->ws;
   assert(g_spy.active_dce_bos > 0U);
   g_spy.active_dce_bos--;
   vk_free(ws->alloc, to_pvr_srv_winsys_bo(bo));
}

VkResult pvr_srv_winsys_heap_alloc(struct pvr_winsys_heap *heap,
                                   uint64_t size,
                                   uint64_t alignment,
                                   struct pvr_winsys_vma **vma_out)
{
   struct pvr_srv_winsys_vma *vma =
      vk_zalloc(heap->ws->alloc, sizeof(*vma), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   assert(vma != NULL);
   pthread_mutex_lock(&heap->lock);
   uint64_t va = util_vma_heap_alloc(&heap->vma_heap, size, alignment);
   pthread_mutex_unlock(&heap->lock);
   assert(va != 0ULL);
   vma->base.heap = heap;
   vma->base.dev_addr = PVR_DEV_ADDR(va);
   vma->base.size = size;
   p_atomic_inc(&heap->ref_count);
   g_spy.active_dce_vmas++;
   *vma_out = &vma->base;
   return VK_SUCCESS;
}

void pvr_srv_winsys_heap_free(struct pvr_winsys_vma *vma)
{
   struct pvr_winsys_heap *heap = vma->heap;
   pthread_mutex_lock(&heap->lock);
   util_vma_heap_free(&heap->vma_heap, vma->dev_addr.addr, vma->size);
   pthread_mutex_unlock(&heap->lock);
   p_atomic_dec(&heap->ref_count);
   assert(g_spy.active_dce_vmas > 0U);
   g_spy.active_dce_vmas--;
   vk_free(heap->ws->alloc, to_pvr_srv_winsys_vma(vma));
}

VkResult pvr_srv_winsys_vma_map(struct pvr_winsys_vma *vma,
                                struct pvr_winsys_bo *bo,
                                uint64_t offset UNUSED,
                                uint64_t size UNUSED,
                                pvr_dev_addr_t *dev_addr_out)
{
   vma->bo = bo;
   if (dev_addr_out)
      *dev_addr_out = vma->dev_addr;
   return VK_SUCCESS;
}

void pvr_srv_winsys_vma_unmap(struct pvr_winsys_vma *vma)
{
   vma->bo = NULL;
}

void pvr_srv_winsys_bo_free_unquiesced_host(struct pvr_winsys *ws UNUSED,
                                            struct pvr_winsys_bo *bo,
                                            struct pvr_winsys_vma *vma,
                                            bool cpu_mapped UNUSED)
{
   if (vma) {
      vma->bo = NULL;
      pvr_srv_winsys_heap_free(vma);
   }
   if (bo)
      pvr_srv_winsys_buffer_destroy(bo);
}

/* =========================================================================
 * Helper fixtures
 * ========================================================================= */

static void init_mock_heap(struct pvr_srv_winsys *srv_ws,
                           struct pvr_srv_winsys_heap *heap,
                           uint64_t base_addr,
                           uint64_t size,
                           uint32_t log2_page_size,
                           void *server_heap)
{
   memset(heap, 0, sizeof(*heap));
   heap->base.ws = &srv_ws->base;
   heap->base.base_addr = PVR_DEV_ADDR(base_addr);
   heap->base.size = size;
   heap->base.page_size = 1U << log2_page_size;
   heap->base.log2_page_size = log2_page_size;
   heap->server_heap = server_heap;
   pthread_mutex_init(&heap->base.lock, NULL);
   util_vma_heap_init(&heap->base.vma_heap, base_addr, size);
   p_atomic_set(&heap->base.ref_count, 0);
}

static void finish_mock_heap(struct pvr_srv_winsys_heap *heap)
{
   assert(p_atomic_read(&heap->base.ref_count) == 0);
   util_vma_heap_finish(&heap->base.vma_heap);
   pthread_mutex_destroy(&heap->base.lock);
}

static void init_mock_ws(struct pvr_srv_winsys *srv_ws,
                         uint32_t ddk_major,
                         uint32_t ddk_minor,
                         uint32_t ddk_build,
                         uint64_t bvnc,
                         uint32_t host_page_size,
                         bool has_pm_only,
                         bool has_vdm_dce)
{
   memset(srv_ws, 0, sizeof(*srv_ws));
   srv_ws->base.alloc = vk_default_allocator();
   srv_ws->base.render_fd = 42;
   srv_ws->base.is_volcanic = true;
   srv_ws->base.page_size = host_page_size;
   srv_ws->base.log2_page_size = util_logbase2(host_page_size);
   srv_ws->abi = pvr_srv_lookup_abi(ddk_major, ddk_minor, ddk_build);
   assert(srv_ws->abi != NULL);
   assert(pvr_device_info_init(&srv_ws->dev_info, bvnc) == 0);

   srv_ws->server_memctx = (void *)0xdead0001U;
   srv_ws->server_memctx_data = (void *)0xdead0002U;
   srv_ws->sync_prim_ctx.block_handle = (void *)0xdead0003U;
   srv_ws->sync_prim_ctx.block_fw_addr = 0xc0100000U;

   init_mock_heap(srv_ws,
                  &srv_ws->general_heap,
                  0x0010000000ULL,
                  0x0100000000ULL,
                  12U,
                  (void *)0xbeef0001U);
   srv_ws->general_heap.base.static_data_carveout_addr =
      PVR_DEV_ADDR(0x0010000000ULL);

   init_mock_heap(srv_ws,
                  &srv_ws->pmmeta_protect_heap,
                  0x0020000000ULL,
                  0x0010000000ULL,
                  12U,
                  (void *)0xbeef0002U);
   srv_ws->pmmeta_protect_heap_present = true;

   if (has_pm_only) {
      init_mock_heap(srv_ws,
                     &srv_ws->pm_only_heap,
                     0x0030000000ULL,
                     0x0010000000ULL,
                     12U,
                     (void *)0xbeef0003U);
      srv_ws->pm_only_heap_present = true;
   }

   if (has_vdm_dce) {
      init_mock_heap(srv_ws,
                     &srv_ws->vdm_dce_heap,
                     0x0040000000ULL,
                     0x0010000000ULL,
                     12U,
                     (void *)0xbeef0004U);
      srv_ws->vdm_dce_heap_present = true;
   }
}

static void finish_mock_ws(struct pvr_srv_winsys *srv_ws)
{
   finish_mock_heap(&srv_ws->general_heap);
   if (srv_ws->pmmeta_protect_heap_present)
      finish_mock_heap(&srv_ws->pmmeta_protect_heap);
   if (srv_ws->pm_only_heap_present)
      finish_mock_heap(&srv_ws->pm_only_heap);
   if (srv_ws->vdm_dce_heap_present)
      finish_mock_heap(&srv_ws->vdm_dce_heap);
}

/* =========================================================================
 * Tests
 * ========================================================================= */

static void test_abi_lookup_and_fail_closed(void)
{
   /* Compile-time ABI checks for DDK 25.3@6908880 and 26.1@6967606 bridge layouts. */
   STATIC_ASSERT(sizeof(struct pvr_srv_heap_cfg_details_ddk26_ret) == 52U);
   STATIC_ASSERT(sizeof(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd) == 56U);
   STATIC_ASSERT(offsetof(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd, flags) == 48U);
   STATIC_ASSERT(sizeof(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_ret) == 20U);
   STATIC_ASSERT(sizeof(struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_cmd) == 56U);
   STATIC_ASSERT(offsetof(struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_cmd, flags) == 0U);
   STATIC_ASSERT(sizeof(struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_ret) == 20U);
   STATIC_ASSERT(offsetof(struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_ret, out_flags) == 0U);
   STATIC_ASSERT(sizeof(struct pvr_srv_devmemx_int_map_pages_ddk25_cmd) == 36U);
   STATIC_ASSERT(offsetof(struct pvr_srv_devmemx_int_map_pages_ddk25_cmd, flags) == 28U);
   STATIC_ASSERT(sizeof(struct pvr_srv_devmemx_int_map_pages_ddk26_cmd) == 36U);
   STATIC_ASSERT(offsetof(struct pvr_srv_devmemx_int_map_pages_ddk26_cmd, flags) == 0U);
   STATIC_ASSERT(sizeof(struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk25_cmd) == 40U);
   STATIC_ASSERT(offsetof(struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk25_cmd, flags) == 32U);
   STATIC_ASSERT(sizeof(struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk26_cmd) == 40U);
   STATIC_ASSERT(offsetof(struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk26_cmd, flags) == 8U);
   STATIC_ASSERT(sizeof(struct pvr_srv_phys_mem_import_dmabuf_cmd26) == 16U + sizeof(const char *));
   STATIC_ASSERT(sizeof(struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd) == 50U);
   STATIC_ASSERT(sizeof(struct pvr_srv_rgx_create_free_list_ddk25_cmd) == 41U);
   STATIC_ASSERT(sizeof(struct pvr_srv_rgx_create_render_context_ddk25_cmd) == 72U);
   STATIC_ASSERT(sizeof(struct pvr_srv_rgx_kick_ta3d2_ddk25_cmd) == 256U);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cmd_shared) == 16U);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cmd_ta) == 0xb0U);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cmd_3d_70) == 0x218U);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cmd_3d_71) == 0x248U);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_geom_cswitch_rt_state) == 0x70U);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_geom_cswitch_data) ==
                 PVR_VOLCANIC_CTX_DATA_GEOM_SIZE);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_data,
                          dce_context_state_base_addr) == 0x08U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_data,
                          ta_context_state_base_addr) == 0x10U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_data,
                          rt_state[0]) == 0x18U);
   STATIC_ASSERT(offsetof(struct pvr_volcanic_geom_cswitch_data,
                          rt_state[1]) == 0x88U);

   const struct pvr_srv_abi *abi117 = pvr_srv_lookup_abi(1U, 17U, 0U);
   assert(abi117 != NULL);
   assert(!abi117->is_ddk25_plus);
   assert(abi117->has_sync_prim_bridge);
   assert(abi117->rgxta3d_kick_ta3d2 == PVR_SRV_BRIDGE_RGXTA3D_RGXKICKTA3D2);

   const struct pvr_srv_abi *abi25 = pvr_srv_lookup_abi(25U, 3U, 6908880U);
   assert(abi25 != NULL);
   assert(abi25->is_ddk25_plus);
   assert(abi25->ddk_major == 25U && abi25->ddk_minor == 3U);
   assert(abi25->has_sync_prim_bridge);
   assert(abi25->mm_heap_cfg_count == 22U);
   assert(abi25->mm_heap_cfg_details == 24U);
   assert(abi25->mm_reserve_range == 30U);
   assert(abi25->mm_map_pages == 32U);
   assert(abi25->mm_devmem_reserve_range_and_map_pmr == 16U);
   assert(abi25->mm_devmem_unreserve_range == 17U);
   assert(abi25->rgxta3d_create_hwrt_dataset == 11U);
   assert(abi25->rgxta3d_destroy_hwrt_dataset == 0U);
   assert(abi25->rgxta3d_create_free_list == 12U);
   assert(abi25->rgxta3d_destroy_free_list == 5U);
   assert(abi25->rgxta3d_create_render_context == 13U);
   assert(abi25->rgxta3d_destroy_render_context == 6U);
   assert(abi25->rgxta3d_kick_ta3d2 == 10U);

   const struct pvr_srv_abi *abi26 = pvr_srv_lookup_abi(26U, 1U, 6967606U);
   assert(abi26 != NULL);
   assert(abi26->is_ddk25_plus);
   assert(abi26->ddk_major == 26U && abi26->ddk_minor == 1U);
   assert(abi26->has_sync_prim_bridge);
   assert(abi26->mm_heap_cfg_count == 23U);
   assert(abi26->mm_heap_cfg_details == 25U);
   assert(abi26->mm_reserve_range == 31U);
   assert(abi26->mm_map_pages == 33U);
   assert(abi26->mm_devmem_reserve_range_and_map_pmr == 16U);
   assert(abi26->rgxta3d_create_hwrt_dataset == 11U);
   assert(abi26->rgxta3d_create_free_list == 12U);
   assert(abi26->rgxta3d_create_render_context == 13U);
   assert(abi26->rgxta3d_kick_ta3d2 == 10U);

   /* Fail-closed on unknown or mismatched DDK versions/builds. */
   assert(pvr_srv_lookup_abi(25U, 3U, 0U) == NULL);
   assert(pvr_srv_lookup_abi(25U, 3U, 6967606U) == NULL);
   assert(pvr_srv_lookup_abi(26U, 1U, 6908880U) == NULL);
   assert(pvr_srv_lookup_abi(24U, 2U, 6603887U) == NULL);
   assert(pvr_srv_lookup_abi(27U, 0U, 7000000U) == NULL);
}

static void test_sizing_4k_and_16k(void)
{
   struct pvr_device_info dev70, dev71;
   assert(pvr_device_info_init(&dev70, PVR_BVNC_PACK(70, 3, 2448, 1042)) == 0);
   assert(pvr_device_info_init(&dev71, PVR_BVNC_PACK(71, 2, 2448, 1212)) == 0);

   uint32_t aligned_4k = 0U, aligned_16k = 0U;
   uint64_t fl_4k = pvr_volcanic_srv_freelist_buf_size(513U, 64U, 4096U, &aligned_4k);
   uint64_t fl_16k = pvr_volcanic_srv_freelist_buf_size(513U, 64U, 16384U, &aligned_16k);
   assert(aligned_4k == 513U);
   assert(aligned_16k == 516U); /* rounded up to 4x 4 KiB PM pages per 16 KiB OS page */
   assert((fl_4k % 4096U) == 0U && fl_4k >= 64U + 513U * 4U + 64U);
   assert((fl_16k % 16384U) == 0U && fl_16k >= 64U + 516U * 4U + 64U);

   uint64_t pm_4k = pvr_volcanic_srv_pmstate_total_size(64U, 4096U);
   uint64_t pm_16k = pvr_volcanic_srv_pmstate_total_size(64U, 16384U);
   assert(pm_4k == 4096U);
   assert(pm_16k == 16384U);

   uint64_t ml_small_4k = pvr_volcanic_srv_mlist_total_size(&dev70, 512U, 2048U, 4096U);
   uint64_t ml_small_16k = pvr_volcanic_srv_mlist_total_size(&dev70, 512U, 2048U, 16384U);
   uint64_t ml_large_16k = pvr_volcanic_srv_mlist_total_size(&dev71, 65536U, 65536U, 16384U);
   assert((ml_small_4k % 4096U) == 0U && ml_small_4k >= 8192U);
   assert((ml_small_16k % 16384U) == 0U && ml_small_16k >= 16384U);
   assert((ml_large_16k % 16384U) == 0U && ml_large_16k >= ml_small_16k);

   /* Zero and 32-bit wrap-around free list page counts fail closed. */
   uint32_t aligned_zero = 1U, aligned_wrap = 1U;
   assert(pvr_volcanic_srv_freelist_buf_size(0U, 64U, 16384U, &aligned_zero) == 0ULL);
   assert(aligned_zero == 0U);
   assert(pvr_volcanic_srv_freelist_buf_size(UINT32_MAX, 64U, 16384U, &aligned_wrap) == 0ULL);
   assert(aligned_wrap == 0U);

   /* MList sizing uses DIV_ROUND_UP so non-multiple-of-512 page counts do not under-allocate. */
   assert(pvr_volcanic_srv_mlist_total_size(&dev70, 83U * 512U, 0U, 4096U) == 8192U);
   assert(pvr_volcanic_srv_mlist_total_size(&dev70, 83U * 512U + 1U, 0U, 4096U) == 16384U);
}

static void test_free_list_lifecycle(void)
{
   struct pvr_srv_winsys srv_ws;
   struct pvr_winsys_free_list *global_fl = NULL;
   struct pvr_winsys_free_list *local_fl = NULL;
   VkResult res;

   /* 16 KiB host with PM Only + PM Meta Protected present. */
   spy_reset();
   init_mock_ws(&srv_ws, 26U, 1U, 6967606U, PVR_BVNC_PACK(70, 3, 2448, 1042),
                16384U, true, true);

   res = pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                         100U, 200U, 150U, 50U, NULL,
                                         &global_fl);
   assert(res == VK_SUCCESS && global_fl != NULL);
   /* Preferred PM Only heap; 100/200 aligned to 4x 4 KiB pages; grow clamped to max - init. */
   assert(g_spy.last_map_heap == srv_ws.pm_only_heap.server_heap);
   assert((g_spy.last_pmr_size % 16384U) == 0U);
   assert(g_spy.last_pmr_log2_page_size == 14U);
   assert((g_spy.last_pmr_flags & PVR_SRV_MEMALLOCFLAG_DEVICE_FLAG(PM_FW_PROTECT)) != 0ULL);
   assert((g_spy.last_pmr_flags & PVR_SRV_MEMALLOCFLAG_KERNEL_CPU_MAPPABLE) != 0ULL);
   assert((g_spy.last_pmr_flags & PVR_SRV_MEMALLOCFLAG_GPU_UNCACHED) != 0ULL);
   assert((g_spy.last_pmr_flags & PVR_SRV_MEMALLOCFLAG_ZERO_ON_ALLOC) != 0ULL);
   assert((g_spy.last_pmr_flags & PVR_SRV_MEMALLOCFLAG_OS_LINUX_DENY_MOVE) != 0ULL);
   assert((g_spy.last_map_flags & PVR_SRV_MEMALLOCFLAG_DEVICE_FLAG(PM_FW_PROTECT)) != 0ULL);
   assert(g_spy.last_fl_init == 100U);
   assert(g_spy.last_fl_max == 200U);
   assert(g_spy.last_fl_grow == 100U); /* clamped from 150 to 200 - 100 */
   assert(g_spy.last_fl_parent == NULL);

   /* Child/local free list references global parent handle. */
   res = pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                         17U, 65U, 17U, 25U, global_fl,
                                         &local_fl);
   assert(res == VK_SUCCESS && local_fl != NULL);
   assert(g_spy.last_fl_init == 20U); /* 17 rounded up to multiple of 4 */
   assert(g_spy.last_fl_max == 68U);  /* 65 rounded up to multiple of 4 */
   assert(g_spy.last_fl_grow == 20U);
   assert(g_spy.last_fl_parent != NULL);

   /* Overflowing page counts on 16 KiB host are rejected before PM allocation. */
   struct pvr_winsys_free_list *bad_fl = NULL;
   res = pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                         16U, UINT32_MAX, 16U, 25U, global_fl,
                                         &bad_fl);
   assert(res == VK_ERROR_INITIALIZATION_FAILED && bad_fl == NULL);
   res = pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                         16U, 64U, UINT32_MAX, 25U, global_fl,
                                         &bad_fl);
   assert(res == VK_ERROR_INITIALIZATION_FAILED && bad_fl == NULL);
   assert(g_spy.active_pmrs == 2U && g_spy.active_reservations == 2U);

   /* Failure path cleans up PMR/reservation/VA cleanly. */
   g_spy.fail_create_fl = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   res = pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                         16U, 64U, 16U, 25U, global_fl,
                                         &bad_fl);
   assert(res == VK_ERROR_OUT_OF_DEVICE_MEMORY && bad_fl == NULL);
   assert(g_spy.active_pmrs == 2U && g_spy.active_reservations == 2U);
   g_spy.fail_create_fl = VK_SUCCESS;

   /* Teardown order check: DestroyFreeList -> UnmapPMR -> UnreserveRange -> FreePMR. */
   g_spy.event_count = 0U;
   pvr_srv_winsys_free_list_destroy(local_fl);
   assert(g_spy.event_count == 4U);
   assert(g_spy.events[0] == SPY_EV_DESTROY_FL);
   assert(g_spy.events[1] == SPY_EV_UNMAP_PMR);
   assert(g_spy.events[2] == SPY_EV_UNRESERVE_RANGE);
   assert(g_spy.events[3] == SPY_EV_FREE_PMR);

   pvr_srv_winsys_free_list_destroy(global_fl);
   assert(g_spy.active_pmrs == 0U && g_spy.active_reservations == 0U);
   finish_mock_ws(&srv_ws);

   /* Fallback to PM Meta Protected when PM Only is absent. */
   spy_reset();
   init_mock_ws(&srv_ws, 25U, 3U, 6908880U, PVR_BVNC_PACK(70, 3, 2448, 1042),
                4096U, false, false);
   res = pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                         32U, 64U, 16U, 25U, NULL,
                                         &global_fl);
   assert(res == VK_SUCCESS && global_fl != NULL);
   assert(g_spy.last_map_heap == srv_ws.pmmeta_protect_heap.server_heap);
   pvr_srv_winsys_free_list_destroy(global_fl);
   finish_mock_ws(&srv_ws);
}

static void test_render_ctx_lifecycle(void)
{
   struct pvr_srv_winsys srv_ws;
   struct pvr_winsys_render_ctx *ctx = NULL;
   struct pvr_winsys_render_ctx_create_info ci = {
      .priority = PVR_WINSYS_CTX_PRIORITY_MEDIUM,
      .static_state.volcanic = {
         .vdm_ctx_state_base_addr = 0x12345601ULL,
         .geom_ctx_state_base_addr = 0x23456707ULL,
         .vdm_ctx_state_resume_addr = 0x34567800ULL,
         .dce_cswitch = {
            [0] = {
               .store_task0 = { 0x0400000000000011ULL, 0x0000000200001010ULL, 0x0000000000001000ULL },
               .store_task1 = { 0x0400000000000022ULL, 0x0000000200001020ULL, 0x0000000000001010ULL },
               .store_stream_out = 0x0000100000001020ULL,
               .resume_task0 = { 0x0400000000000033ULL, 0x0000000200001030ULL, 0x0000000000001020ULL },
               .resume_task1 = { 0x0400000000000044ULL, 0x0000000200001040ULL, 0x0000000000001030ULL },
               .resume_stream_out = 0x0000104000001020ULL,
            },
            [1] = {
               .store_task0 = { 0x0400000000000111ULL, 0x0000000200002010ULL, 0x0000000000002000ULL },
               .store_task1 = { 0x0400000000000122ULL, 0x0000000200002020ULL, 0x0000000000002010ULL },
               .store_stream_out = 0x0000200000001020ULL,
               .resume_task0 = { 0x0400000000000133ULL, 0x0000000200002030ULL, 0x0000000000002020ULL },
               .resume_task1 = { 0x0400000000000144ULL, 0x0000000200002040ULL, 0x0000000000002030ULL },
               .resume_stream_out = 0x0000204000001020ULL,
            },
         },
      },
   };

   /* Case A: vdm_dce_heap present -> allocates DCE state BO on Component Control. */
   spy_reset();
   init_mock_ws(&srv_ws, 25U, 3U, 6908880U, PVR_BVNC_PACK(70, 3, 2448, 1042),
                16384U, true, true);
   assert(pvr_srv_winsys_render_ctx_create(&srv_ws.base, &ci, &srv_ws.dev_info, &ctx) == VK_SUCCESS);
   assert(ctx != NULL);
   assert(ctx->export_timeline_frag == NULL);
   assert(g_spy.active_dce_bos == 1U && g_spy.active_dce_vmas == 1U);
   assert(g_spy.last_dce_bo_size == 65536ULL);
   assert(g_spy.last_rctx_flags == RGX_CONTEXT_FLAG_DISABLESLR);
   assert(g_spy.last_rctx_robustness_addr == 0ULL);

   struct pvr_volcanic_geom_cswitch_data geom_data;
   uint64_t ipp_va = 0ULL;
   memcpy(&geom_data, g_spy.last_rctx_geom_data, sizeof(geom_data));
   memcpy(&ipp_va, g_spy.last_rctx_frag_data + 0x08, sizeof(ipp_va));
   assert(geom_data.reserved_00 == 0ULL);
   assert((geom_data.dce_context_state_base_addr & 0x1fULL) == 0ULL);
   assert(geom_data.dce_context_state_base_addr >=
          srv_ws.vdm_dce_heap.base.base_addr.addr);
   assert(geom_data.ta_context_state_base_addr == (0x23456707ULL & ~0xfULL));
   assert(ipp_va == 0x34567800ULL);
   for (uint32_t i = 0U; i < PVR_VOLCANIC_FWIF_NUM_RTDATAS; i++) {
      const struct pvr_volcanic_winsys_dce_cswitch_state *exp =
         &ci.static_state.volcanic.dce_cswitch[i];
      const struct pvr_volcanic_geom_cswitch_rt_state *got =
         &geom_data.rt_state[i];
      assert(memcmp(got->store_task0, exp->store_task0, sizeof(got->store_task0)) == 0);
      assert(memcmp(got->store_task1, exp->store_task1, sizeof(got->store_task1)) == 0);
      assert(got->store_stream_out == exp->store_stream_out);
      assert(memcmp(got->resume_task0, exp->resume_task0, sizeof(got->resume_task0)) == 0);
      assert(memcmp(got->resume_task1, exp->resume_task1, sizeof(got->resume_task1)) == 0);
      assert(got->resume_stream_out == exp->resume_stream_out);
   }

   pvr_srv_winsys_render_ctx_destroy(ctx);
   assert(g_spy.active_dce_bos == 0U && g_spy.active_dce_vmas == 0U);
   finish_mock_ws(&srv_ws);

   /* Case B: no vdm_dce_heap -> uses caller vdm_ctx_state_base_addr masked & ~0x1f
    * while preserving both per-HWRTData DCE context-switch state blocks.
    */
   spy_reset();
   init_mock_ws(&srv_ws, 26U, 1U, 6967606U, PVR_BVNC_PACK(71, 2, 2448, 1212),
                16384U, true, false);
   ci.reset_status_addr = 0x80456000ULL;
   assert(pvr_srv_winsys_render_ctx_create(&srv_ws.base, &ci, &srv_ws.dev_info, &ctx) == VK_SUCCESS);
   assert(ctx != NULL);
   assert(ctx->export_timeline_frag == NULL);
   assert(g_spy.active_dce_bos == 0U && g_spy.active_dce_vmas == 0U);
   assert(g_spy.last_rctx_robustness_addr == 0x80456000ULL);
   memcpy(&geom_data, g_spy.last_rctx_geom_data, sizeof(geom_data));
   assert(geom_data.dce_context_state_base_addr == (0x12345601ULL & ~0x1fULL));
   assert(geom_data.rt_state[0].store_stream_out ==
          ci.static_state.volcanic.dce_cswitch[0].store_stream_out);
   assert(geom_data.rt_state[1].resume_stream_out ==
          ci.static_state.volcanic.dce_cswitch[1].resume_stream_out);
   pvr_srv_winsys_render_ctx_destroy(ctx);
   finish_mock_ws(&srv_ws);
}

static void run_submit_scenario(uint32_t ddk_major,
                                uint32_t ddk_minor,
                                uint32_t ddk_build,
                                uint64_t bvnc,
                                uint32_t expected_cmd_3d_size,
                                uint16_t layers)
{
   struct pvr_srv_winsys srv_ws;
   struct pvr_winsys_free_list *global_fl = NULL;
   struct pvr_winsys_free_list *local_fl = NULL;
   struct pvr_winsys_render_ctx *ctx = NULL;
   struct pvr_winsys_rt_dataset *rt = NULL;

   spy_reset();
   init_mock_ws(&srv_ws, ddk_major, ddk_minor, ddk_build, bvnc, 16384U, true, true);

   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                          256U, 1024U, 128U, 50U, NULL,
                                          &global_fl) == VK_SUCCESS);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                          64U, 256U, 64U, 50U, global_fl,
                                          &local_fl) == VK_SUCCESS);

   struct pvr_winsys_render_ctx_create_info ctx_ci = {
      .priority = PVR_WINSYS_CTX_PRIORITY_MEDIUM,
      .static_state.volcanic = {
         .vdm_ctx_state_base_addr = 0x10010000ULL,
         .geom_ctx_state_base_addr = 0x10020000ULL,
         .vdm_ctx_state_resume_addr = 0x10030000ULL,
      },
   };
   assert(pvr_srv_winsys_render_ctx_create(&srv_ws.base, &ctx_ci, &srv_ws.dev_info, &ctx) == VK_SUCCESS);

   struct pvr_winsys_rt_dataset_create_info rt_ci = {
      .local_free_list = local_fl,
      .width = 128U,
      .height = 64U,
      .samples = 1U,
      .layers = layers,
      .rgn_header_size = 256U,
      .tpc_stride = 256U,
      .tpc_dev_addr = PVR_DEV_ADDR(0x10200000ULL),
      .vheap_table_dev_addr = PVR_DEV_ADDR(0x10300000ULL),
      .rtc_dev_addr = PVR_DEV_ADDR(0x10400000ULL),
      .isp_merge_lower_x = 0x3e000000U,
      .isp_merge_lower_y = 0x3e000000U,
      .isp_merge_upper_x = 0x3f800000U,
      .isp_merge_upper_y = 0x3f800000U,
      .isp_merge_scale_x = 0x3f000000U,
      .isp_merge_scale_y = 0x3f000000U,
      .rt_datas = {
         { .rgn_header_dev_addr = PVR_DEV_ADDR(0x10500000ULL) },
         { .rgn_header_dev_addr = PVR_DEV_ADDR(0x10600000ULL) },
      },
   };
   assert(pvr_volcanic_srv_render_target_dataset_create(&srv_ws.base,
                                                        &rt_ci,
                                                        &srv_ws.dev_info,
                                                        &rt) == VK_SUCCESS);
   assert(rt != NULL);
   assert(g_spy.last_hwrt_vheap == 0x10300000ULL);
   assert(g_spy.last_hwrt_tail_ptr == 0x10200000ULL);
   assert(g_spy.last_hwrt_max_rts == layers);
   assert(g_spy.active_sync_prims == 2U);

   /* Pack real Volcanic KMD geometry & fragment streams. */
   struct pvr_volcanic_kmd_geom_stream_info geom_info = {
      .vdm_ctrl_stream_base = (1ULL << 48) | 0x11000000ULL,
      .border_color_table_addr = PVR_DEV_ADDR(0x11100000ULL),
      .ppp_ctrl = 0x1234U,
      .te_psg = 0x5678U,
      .vdm_context_resume_task0_size = 0U,
      .vdm_context_resume_task3_size = 0U,
      .view_idx = 0U,
   };
   struct pvr_volcanic_kmd_frag_stream_info frag_info = {
      .isp_scissor_base = PVR_DEV_ADDR(0x11200000ULL),
      .isp_dbias_base = PVR_DEV_ADDR(0x11210000ULL),
      .isp_oclqry_base = PVR_DEV_ADDR(0x11220000ULL),
      .isp_zlsctl = 0x00000041ULL,
      .isp_zload_store_base = PVR_DEV_ADDR(0x11230000ULL),
      .isp_stencil_load_store_base = PVR_DEV_ADDR(0x11240000ULL),
      .border_color_table_addr = PVR_DEV_ADDR(0x11100000ULL),
      .usc_pixel_output_ctrl = 0x00000001U,
      .isp_bgobjdepth = 0x3f800000U,
      .isp_bgobjvals = 0x000000ffU,
      .isp_aa = 0U,
      /* Drop bit 0, but propagate integer depth bias on every pipe. */
      .isp_xtp_pipe_enable = 0x00000801U,
      .isp_ctl = 0x00000010U,
      .event_pixel_pds_info = 0x00000004U,
      .view_idx = 0U,
      .event_pixel_pds_data = 0x00000abcU,
      .zls_stride = 512U,
      .sls_stride = 128U,
   };
   frag_info.zls_words[0] = 0x1111111111111111ULL;
   frag_info.zls_words[1] = 0x2222222222222222ULL;
   frag_info.zls_words[2] = 0x3333333333333333ULL;
   frag_info.pbe_word[0][0] = 0xaa00000000000001ULL;
   frag_info.pbe_word[0][1] = 0xbb00000000000002ULL;
   frag_info.pbe_word[0][2] = 0xcc00000000000003ULL;
   frag_info.pds_bgnd[0] = 0x1010101010101010ULL;
   frag_info.pds_bgnd[1] = 0x2020202020202020ULL;
   frag_info.pds_bgnd[2] = 0x3030303030303030ULL;
   frag_info.pds_pr_bgnd[0] = 0x4040404040404040ULL;
   for (unsigned i = 0U; i < ARRAY_SIZE(frag_info.usc_clear_register); i++)
      frag_info.usc_clear_register[i] = 0x55aa0000U + i;

   uint8_t geom_stream[256] = { 0 };
   uint8_t frag_stream[512] = { 0 };
   uint32_t geom_len = pvr_volcanic_pack_kmd_geom_stream(&srv_ws.dev_info,
                                                         &geom_info,
                                                         geom_stream,
                                                         sizeof(geom_stream));
   uint32_t frag_len = pvr_volcanic_pack_kmd_frag_stream(&srv_ws.dev_info,
                                                         &frag_info,
                                                         frag_stream,
                                                         sizeof(frag_stream));
   assert(geom_len == 44U);
   assert(frag_len == 380U + 24U || frag_len == 392U + 24U);

   /* Prepare wait + signal syncs using real pipe FDs. */
   struct vk_sync_type sync_type = { .finish = pvr_srv_sync_finish };
   struct pvr_srv_sync wait_geom = { .base.type = &sync_type, .fd = make_dummy_fd() };
   struct pvr_srv_sync wait_frag = { .base.type = &sync_type, .fd = make_dummy_fd() };
   struct pvr_srv_sync sig_geom = { .base.type = &sync_type, .fd = -1 };
   struct pvr_srv_sync sig_frag = { .base.type = &sync_type, .fd = -1 };

   struct pvr_winsys_render_submit_info si = {
      .rt_dataset = rt,
      .rt_data_idx = 0U,
      .frame_num = 7U,
      .job_num = 11U,
      .has_fragment_job = true,
      .geometry = {
         .fw_stream_len = geom_len,
         .wait = &wait_geom.base,
         .flags = { .is_first_geometry = true, .is_last_geometry = true },
      },
      .fragment = {
         .fw_stream_len = frag_len,
         .wait = &wait_frag.base,
         .flags = { .has_depth_buffer = true, .disable_pixel_merging = true,
                    .get_vis_results = true },
      },
      .fragment_pr = {
         .fw_stream_len = frag_len,
      },
   };
   assert(geom_len <= sizeof(si.geometry.fw_stream));
   assert(frag_len <= sizeof(si.fragment.fw_stream));
   memcpy(si.geometry.fw_stream, geom_stream, geom_len);
   memcpy(si.fragment.fw_stream, frag_stream, frag_len);
   memcpy(si.fragment_pr.fw_stream, frag_stream, frag_len);

   /* Trigger 2 VK_NOT_READY retries before success + emit signal FDs. */
   g_spy.kick_retry_remaining = 2U;
   g_spy.emit_signal_fds = true;
   assert(pvr_volcanic_srv_winsys_render_submit(ctx,
                                                &si,
                                                &srv_ws.dev_info,
                                                &sig_geom.base,
                                                &sig_frag.base) == VK_SUCCESS);
   assert(g_spy.kick_calls == 3U);
   assert(g_spy.last_kick_geom && g_spy.last_kick_pr && g_spy.last_kick_frag);
   assert(g_spy.last_kick_cmd_geom_size == 0xb0U);
   assert(g_spy.last_kick_cmd_pr_size == expected_cmd_3d_size);
   assert(g_spy.last_kick_cmd_frag_size == expected_cmd_3d_size);
   assert(g_spy.last_kick_frag_ptr_nonnull);
   assert(g_spy.last_kick_check_geom_fd == wait_geom.fd);
   assert(g_spy.last_kick_check_frag_fd == wait_frag.fd);
   assert(fcntl(wait_geom.fd, F_GETFD) >= 0);
   assert(fcntl(wait_frag.fd, F_GETFD) >= 0);
   assert(sig_geom.fd >= 0 && sig_frag.fd >= 0);

   /* Verify sync_prim protocol (initial 0 -> geom fence 0, geom update 1, pr fence 1, frag update 2). */
   assert(g_spy.last_kick_geom_fence_cnt == 1U && g_spy.last_kick_geom_fence_val == 0U);
   assert(g_spy.last_kick_geom_update_cnt == 1U && g_spy.last_kick_geom_update_val == 1U);
   assert(g_spy.last_kick_pr_block == srv_ws.sync_prim_ctx.block_handle);
   assert(g_spy.last_kick_pr_offset == 0U && g_spy.last_kick_pr_val == 1U);
   assert(g_spy.last_kick_frag_update_cnt == 1U && g_spy.last_kick_frag_update_val == 2U);

   /* Verify CMDTA translation. */
   const struct pvr_volcanic_fwif_cmd_ta *ta = &g_spy.last_kick_cmd_geom;
   assert(ta->cmd_shared.frame_num == 7U);
   assert(ta->rgn_header_dev_addr == 0x10500000ULL);
   assert(ta->dce_resident_desc0 == geom_info.vdm_ctrl_stream_base);
   assert(ta->dce_resident_desc1 == PVR_VOLCANIC_CMDTA_DCE_DESC1_DEFAULT);
   /* Border colour table already shifted >> 2 by pvr_csb_pack; not double-shifted. */
   assert(ta->tpu_border_colour_table == (0x11100000ULL >> 2));
   assert(ta->tpu_yuv_csc == ((0x0010000000ULL + FWIF_GENERAL_HEAP_YUV_CSC_OFFSET_BYTES) >> 2));
   assert(ta->ppp_scissor_base == 0x11200000ULL);
   assert(ta->ppp_dbias_base == 0x11210000ULL);
   assert(ta->ppp_multisample_ctl == 0x88ULL);
   assert(ta->dce_ctrl == 1U);
   assert(ta->ta_ctrl_flags == PVR_VOLCANIC_CMDTA_CTRL_FLAGS_DEFAULT);
   assert(ta->first_and_last_kick == 1U);
   assert(ta->screen_pixel_max == (((64U - 1U) << 16U) | (128U - 1U)));
   assert(ta->flags == (PVR_VOLCANIC_TAFLAG_FIRSTKICK | PVR_VOLCANIC_TAFLAG_LASTKICK));
   assert(ta->pr_fence_ufo_fw_addr == srv_ws.sync_prim_ctx.block_fw_addr);
   assert(ta->pr_fence_value == 0U);
   if (layers > 1U) {
      assert(ta->vheap_table_dev_addr == 0x10300000ULL);
      assert(ta->rtc_dev_addr == 0x10400000ULL);
      assert(ta->te_rgn_tpc_stride == ((4U << 16U) | 256U));
   } else {
      assert(ta->vheap_table_dev_addr == 0ULL);
      assert(ta->rtc_dev_addr == 0ULL);
      assert(ta->te_rgn_tpc_stride == 0U);
   }

   /* Verify CMD3D translation for BVNC 70.x (536 B) vs 71.x (584 B). */
   if (expected_cmd_3d_size == sizeof(struct pvr_volcanic_fwif_cmd_3d_70)) {
      const struct pvr_volcanic_fwif_cmd_3d_70 *c3d = &g_spy.last_kick_cmd_frag.v70;
      assert(c3d->cmd_shared.frame_num == 7U);
      assert(c3d->isp_xtp_pipe_enable == (PVR_VOLCANIC_3D_ISP_CTL_BASE_MASK | 0x800U));
      assert((c3d->isp_xtp_pipe_enable & 1U) == 0U);
      assert(c3d->isp_ctl == 0x10U);
      assert(c3d->pm_region_slot_base == 0x10500000ULL);
      assert(c3d->isp_scissor_base == 0x11200000ULL);
      assert(c3d->isp_dbias_base == 0x11210000ULL);
      assert(c3d->isp_oclqry_base == 0x11220000ULL);
      assert(c3d->isp_zload_base == 0x11230000ULL);
      assert(c3d->isp_zstore_base == 0x11230000ULL);
      assert(c3d->pbe_word[0][0] == 0xaa00000000000001ULL);
      for (unsigned i = 0U; i < 8U; i++)
         assert(c3d->usc_clear_register[i] == 0x55aa0000U + i);
      assert(c3d->pbe_word[0][1] == 0xbb00000000000002ULL);
      assert(c3d->pbe_word[0][2] == 0xcc00000000000003ULL);
      assert(c3d->pds_bgnd[0] == 0x1010101010101010ULL);
      assert(c3d->pds_pr_bgnd[0] == 0x4040404040404040ULL);
      for (unsigned i = 0U; i < 8U; i++)
         assert(c3d->usc_clear_register[i] == 0x55aa0000U + i);
      assert(c3d->tpu_border_colour_table == (0x11100000ULL >> 2));
      assert(c3d->flags == (PVR_VOLCANIC_3DFLAG_DEPTHBUFFER |
                            PVR_VOLCANIC_3DFLAG_GETVISRESULTS |
                            PVR_VOLCANIC_3DFLAG_DISABLE_PIXELMERGE));
      assert(c3d->zls_z_stride == 512U && c3d->zls_s_stride == 128U);
      assert(c3d->zls_ext[0] == 0ULL &&
             c3d->zls_ext[1] == 0x1111111111111111ULL &&
             c3d->zls_ext[2] == 0x2222222222222222ULL &&
             c3d->zls_ext[3] == 0x3333333333333333ULL);
      assert(c3d->isp_rgn_stride == (layers > 1U ? 16384U : 0U));
   } else {
      const struct pvr_volcanic_fwif_cmd_3d_71 *c3d = &g_spy.last_kick_cmd_frag.v71;
      assert(c3d->cmd_shared.frame_num == 7U);
      assert(c3d->isp_xtp_pipe_enable[0] == (PVR_VOLCANIC_3D_ISP_CTL_BASE_MASK | 0x800U));
      assert(c3d->isp_xtp_pipe_enable[1] == c3d->isp_xtp_pipe_enable[0]);
      assert(c3d->isp_ctl[0] == 0x10U);
      assert(c3d->isp_ctl[1] == 0x10U);
      assert(c3d->pm_region_slot_base == 0x10500000ULL);
      assert(c3d->isp_scissor_base == 0x11200000ULL);
      assert(c3d->isp_dbias_base[0] == 0x11210000ULL);
      assert(c3d->isp_dbias_base[1] == 0x11210000ULL);
      assert(c3d->zls_v2[0] == 0x11220000ULL);
      assert(c3d->zls_v2[1] == 0x11230000ULL && c3d->zls_v2[2] == 0x11230000ULL);
      assert(c3d->zls_ext[0] == 0ULL &&
             c3d->zls_ext[1] == 0x1111111111111111ULL &&
             c3d->zls_ext[2] == 0x2222222222222222ULL &&
             c3d->zls_ext[3] == 0x3333333333333333ULL);
      assert(c3d->pbe_word[0][0] == 0xaa00000000000001ULL);
      for (unsigned i = 0U; i < 8U; i++)
         assert(c3d->usc_clear_register[i] == 0x55aa0000U + i);
      assert(c3d->flags == (PVR_VOLCANIC_3DFLAG_DEPTHBUFFER |
                            PVR_VOLCANIC_3DFLAG_GETVISRESULTS |
                            PVR_VOLCANIC_3DFLAG_DISABLE_PIXELMERGE));
      assert(c3d->isp_rgn_stride == (layers > 1U ? 16384U : 0U));
   }

   /* Second submit: geometry-only continuation (sync_prim advances 2 -> 3). */
   si.has_fragment_job = false;
   si.geometry.flags.is_first_geometry = false;
   si.geometry.flags.is_last_geometry = false;
   si.geometry.wait = NULL;
   si.fragment.wait = NULL;
   assert(pvr_volcanic_srv_winsys_render_submit(ctx, &si, &srv_ws.dev_info, NULL, NULL) == VK_SUCCESS);
   assert(g_spy.last_kick_geom_fence_cnt == 0U);
   assert(g_spy.last_kick_geom_update_val == 3U);
   assert(g_spy.last_kick_frag_update_cnt == 0U);
   assert(g_spy.last_kick_cmd_frag_size == 0U);
   assert(!g_spy.last_kick_frag_ptr_nonnull);
   assert(g_spy.last_kick_cmd_geom.first_and_last_kick == 0U);
   assert(g_spy.last_kick_cmd_geom.pr_fence_value == 2U);

   /* A retry timeout must leave the queue's wait payload intact. */
   si.geometry.wait = &wait_geom.base;
   g_spy.kick_retry_remaining = 4U;
   g_spy.retry_deadline_ns = 0ULL;
   assert(pvr_volcanic_srv_winsys_render_submit(ctx, &si, &srv_ws.dev_info, NULL, NULL) ==
          VK_ERROR_DEVICE_LOST);
   assert(fcntl(wait_geom.fd, F_GETFD) >= 0);
   g_spy.kick_retry_remaining = 0U;
   g_spy.retry_deadline_ns = UINT64_MAX;

   /* Clean up sync FDs and winsys objects. */
   pvr_srv_sync_finish(NULL, &wait_geom.base);
   pvr_srv_sync_finish(NULL, &wait_frag.base);
   pvr_srv_sync_finish(NULL, &sig_geom.base);
   pvr_srv_sync_finish(NULL, &sig_frag.base);

   /* Verify RT dataset teardown destroys HWRT before recycling sync_prim UFOs. */
   g_spy.event_count = 0U;
   pvr_srv_render_target_dataset_destroy(rt);
   assert(g_spy.event_count == 10U);
   assert(g_spy.events[0] == SPY_EV_DESTROY_HWRT);
   assert(g_spy.events[1] == SPY_EV_FREE_SYNC_PRIM);
   assert(g_spy.events[2] == SPY_EV_DESTROY_HWRT);
   assert(g_spy.events[3] == SPY_EV_FREE_SYNC_PRIM);
   assert(g_spy.events[4] == SPY_EV_UNMAP_PMR);
   assert(g_spy.events[5] == SPY_EV_UNRESERVE_RANGE);
   assert(g_spy.events[6] == SPY_EV_FREE_PMR);
   assert(g_spy.events[7] == SPY_EV_UNMAP_PMR);
   assert(g_spy.events[8] == SPY_EV_UNRESERVE_RANGE);
   assert(g_spy.events[9] == SPY_EV_FREE_PMR);

   pvr_srv_winsys_render_ctx_destroy(ctx);
   pvr_srv_winsys_free_list_destroy(local_fl);
   pvr_srv_winsys_free_list_destroy(global_fl);
   assert(g_spy.active_sync_prims == 0U);
   assert(g_spy.active_pmrs == 0U);
   assert(g_spy.active_reservations == 0U);
   finish_mock_ws(&srv_ws);
}

static void test_unquiesced_and_negative_paths(void)
{
   struct pvr_srv_winsys srv_ws;
   struct pvr_winsys_free_list *global_fl = NULL;
   struct pvr_winsys_free_list *local_fl = NULL;
   struct pvr_winsys_rt_dataset *rt = NULL;

   /* Unquiesced RT dataset teardown skips kernel calls and retains live PM VAs
    * so in-flight GPU work cannot collide with a recycled VA.
    */
   spy_reset();
   init_mock_ws(&srv_ws, 25U, 3U, 6908880U, PVR_BVNC_PACK(70, 3, 2448, 1042),
                16384U, true, false);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                          64U, 256U, 64U, 50U, NULL,
                                          &global_fl) == VK_SUCCESS);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                          64U, 256U, 64U, 50U, global_fl,
                                          &local_fl) == VK_SUCCESS);
   struct pvr_winsys_rt_dataset_create_info rt_ci = {
      .local_free_list = local_fl,
      .width = 64U,
      .height = 64U,
      .samples = 4U,
      .layers = 1U,
      .tpc_dev_addr = PVR_DEV_ADDR(0x10200000ULL),
      .vheap_table_dev_addr = PVR_DEV_ADDR(0x10300000ULL),
   };
   assert(pvr_volcanic_srv_render_target_dataset_create(&srv_ws.base,
                                                        &rt_ci,
                                                        &srv_ws.dev_info,
                                                        &rt) == VK_SUCCESS);
   const uint64_t unquiesced_pm_va = g_spy.last_map_addr;
   struct pvr_srv_winsys_heap *pm_heap =
      (g_spy.last_map_heap == srv_ws.pm_only_heap.server_heap)
         ? &srv_ws.pm_only_heap
         : &srv_ws.pmmeta_protect_heap;
   assert(unquiesced_pm_va != 0ULL);
   srv_ws.base.compute_teardown_unquiesced = true;
   g_spy.event_count = 0U;
   pvr_srv_render_target_dataset_destroy(rt);
   pvr_srv_winsys_free_list_destroy(local_fl);
   pvr_srv_winsys_free_list_destroy(global_fl);
   assert(g_spy.event_count == 0U);
   /* Confirm the unquiesced PM VA was not returned to the allocator. */
   const uint64_t probe_va =
      util_vma_heap_alloc(&pm_heap->base.vma_heap, 4096U, 4096U);
   assert(probe_va != 0ULL && probe_va != unquiesced_pm_va);
   util_vma_heap_free(&pm_heap->base.vma_heap, probe_va, 4096U);
   finish_mock_ws(&srv_ws);

   /* Mid-destroy HWRT failure marks teardown unquiesced, skips sync_prim recycle & PM teardown. */
   spy_reset();
   init_mock_ws(&srv_ws, 26U, 1U, 6967606U, PVR_BVNC_PACK(70, 3, 2448, 1042),
                16384U, true, false);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                          64U, 256U, 64U, 50U, NULL,
                                          &global_fl) == VK_SUCCESS);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                          64U, 256U, 64U, 50U, global_fl,
                                          &local_fl) == VK_SUCCESS);
   rt_ci.local_free_list = local_fl;

   /* Invalid dimensions, zero layers, and overflowing rgn_header_size fail closed. */
   struct pvr_winsys_rt_dataset_create_info bad_rt_ci = rt_ci;
   bad_rt_ci.layers = 0U;
   assert(pvr_volcanic_srv_render_target_dataset_create(&srv_ws.base,
                                                        &bad_rt_ci,
                                                        &srv_ws.dev_info,
                                                        &rt) ==
          VK_ERROR_INITIALIZATION_FAILED);
   bad_rt_ci = rt_ci;
   bad_rt_ci.width = 65537U;
   assert(pvr_volcanic_srv_render_target_dataset_create(&srv_ws.base,
                                                        &bad_rt_ci,
                                                        &srv_ws.dev_info,
                                                        &rt) ==
          VK_ERROR_INITIALIZATION_FAILED);
   bad_rt_ci = rt_ci;
   bad_rt_ci.rgn_header_size = (uint64_t)UINT32_MAX + 1ULL;
   assert(pvr_volcanic_srv_render_target_dataset_create(&srv_ws.base,
                                                        &bad_rt_ci,
                                                        &srv_ws.dev_info,
                                                        &rt) ==
          VK_ERROR_INITIALIZATION_FAILED);

   assert(pvr_volcanic_srv_render_target_dataset_create(&srv_ws.base,
                                                        &rt_ci,
                                                        &srv_ws.dev_info,
                                                        &rt) == VK_SUCCESS);
   g_spy.fail_destroy_hwrt = VK_ERROR_UNKNOWN;
   g_spy.event_count = 0U;
   pvr_srv_render_target_dataset_destroy(rt);
   assert(srv_ws.base.compute_teardown_unquiesced);
   assert(g_spy.event_count == 1U && g_spy.events[0] == SPY_EV_DESTROY_HWRT);
   assert(g_spy.active_sync_prims == 2U); /* UFO slots not returned to pool */
   pvr_srv_winsys_free_list_destroy(local_fl);
   pvr_srv_winsys_free_list_destroy(global_fl);
   finish_mock_ws(&srv_ws);

   /* RT dataset create error path propagates unquiesced if HWRT destroy fails. */
   spy_reset();
   init_mock_ws(&srv_ws, 26U, 1U, 6967606U, PVR_BVNC_PACK(70, 3, 2448, 1042),
                16384U, true, false);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                          64U, 256U, 64U, 50U, NULL,
                                          &global_fl) == VK_SUCCESS);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                          64U, 256U, 64U, 50U, global_fl,
                                          &local_fl) == VK_SUCCESS);
   rt_ci.local_free_list = local_fl;
   g_spy.sync_prim_fail_on_call = 2U; /* RT 0 succeeds, RT 1 fails -> err_destroy_hwrt */
   g_spy.fail_destroy_hwrt = VK_ERROR_UNKNOWN;
   g_spy.event_count = 0U;
   rt = NULL;
   assert(pvr_volcanic_srv_render_target_dataset_create(&srv_ws.base,
                                                        &rt_ci,
                                                        &srv_ws.dev_info,
                                                        &rt) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(rt == NULL);
   assert(srv_ws.base.compute_teardown_unquiesced);
   /* Exactly 1 destroy attempt, 0 sync_prim_free, 0 PM unmap/unreserve/free. */
   assert(g_spy.events[g_spy.event_count - 1U] == SPY_EV_DESTROY_HWRT);
   assert(g_spy.active_sync_prims == 1U);
   pvr_srv_winsys_free_list_destroy(local_fl);
   pvr_srv_winsys_free_list_destroy(global_fl);
   finish_mock_ws(&srv_ws);

   /* Fail-closed translation checks: truncated stream & unsupported BVNC. */
   struct pvr_device_info dev70;
   assert(pvr_device_info_init(&dev70, PVR_BVNC_PACK(70, 3, 2448, 1042)) == 0);
   struct pvr_volcanic_rt_meta meta;
   pvr_volcanic_srv_init_rt_meta(&rt_ci, &dev70, &meta);
   assert(meta.te_aa == BITFIELD_BIT(2U));
   assert(meta.multisample_ctl != 0x88ULL);

   struct pvr_winsys_rt_dataset_create_info rt_ci_2x = rt_ci;
   rt_ci_2x.samples = 2U;
   struct pvr_volcanic_rt_meta meta_2x;
   pvr_volcanic_srv_init_rt_meta(&rt_ci_2x, &dev70, &meta_2x);
   assert(meta_2x.te_aa == 0U);

   struct pvr_winsys_render_submit_info bad_si = {
      .rt_data_idx = 0U,
      .geometry = { .fw_stream_len = 8U },
      .fragment_pr = { .fw_stream_len = 8U },
   };
   struct pvr_volcanic_fwif_cmd_ta ta_out;
   union pvr_volcanic_fwif_cmd_3d pr_out, frag_out;
   uint32_t sz_out = 0U;
   assert(pvr_volcanic_srv_translate_render_cmds(&dev70, &meta, &bad_si, 0ULL,
                                                 0U, 0U, &ta_out, &pr_out,
                                                 &frag_out, &sz_out) ==
          VK_ERROR_INITIALIZATION_FAILED);

   struct pvr_device_info bad_dev = dev70;
   bad_dev.ident.b = 69U;
   assert(pvr_volcanic_srv_translate_render_cmds(&bad_dev, &meta, &bad_si, 0ULL,
                                                 0U, 0U, &ta_out, &pr_out,
                                                 &frag_out, &sz_out) ==
          VK_ERROR_FEATURE_NOT_PRESENT);
   /* UM static-data carveout clamps combined UM+KM reserved windows to one
    * granularity slice while leaving zero carveouts at 0.
    */
   assert(pvr_srv_heap_um_carveout_size(0ULL) == 0ULL);
   assert(pvr_srv_heap_um_carveout_size(PVR_SRV_CARVEOUT_SIZE_GRANULARITY) ==
          PVR_SRV_CARVEOUT_SIZE_GRANULARITY);
   assert(pvr_srv_heap_um_carveout_size(2ULL * PVR_SRV_CARVEOUT_SIZE_GRANULARITY) ==
          PVR_SRV_CARVEOUT_SIZE_GRANULARITY);
   assert(pvr_srv_heap_um_carveout_size(0x210000ULL) ==
          PVR_SRV_CARVEOUT_SIZE_GRANULARITY);
}

static void test_async_rt_slot_alternation(void)
{
   struct pvr_srv_winsys srv_ws;
   struct pvr_winsys_free_list *global_fl = NULL;
   struct pvr_winsys_free_list *local_fl = NULL;
   struct pvr_winsys_render_ctx *ctx = NULL;
   struct pvr_winsys_rt_dataset *rt = NULL;

   spy_reset();
   init_mock_ws(&srv_ws, 25U, 3U, 6908880U, PVR_BVNC_PACK(70, 3, 2448, 1042),
                16384U, true, true);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                          256U, 1024U, 128U, 50U, NULL,
                                          &global_fl) == VK_SUCCESS);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL,
                                          64U, 256U, 64U, 50U, global_fl,
                                          &local_fl) == VK_SUCCESS);

   struct pvr_winsys_render_ctx_create_info ctx_ci = {
      .priority = PVR_WINSYS_CTX_PRIORITY_MEDIUM,
      .static_state.volcanic = {
         .vdm_ctx_state_base_addr = 0x10010000ULL,
         .geom_ctx_state_base_addr = 0x10020000ULL,
         .vdm_ctx_state_resume_addr = 0x10030000ULL,
      },
   };
   assert(pvr_srv_winsys_render_ctx_create(&srv_ws.base, &ctx_ci,
                                           &srv_ws.dev_info, &ctx) == VK_SUCCESS);

   struct pvr_winsys_rt_dataset_create_info rt_ci = {
      .local_free_list = local_fl,
      .width = 128U,
      .height = 64U,
      .samples = 1U,
      .layers = 1U,
      .rgn_header_size = 256U,
      .tpc_stride = 256U,
      .tpc_dev_addr = PVR_DEV_ADDR(0x10200000ULL),
      .vheap_table_dev_addr = PVR_DEV_ADDR(0x10300000ULL),
      .rtc_dev_addr = PVR_DEV_ADDR(0x10400000ULL),
      .rt_datas = {
         { .rgn_header_dev_addr = PVR_DEV_ADDR(0x10500000ULL) },
         { .rgn_header_dev_addr = PVR_DEV_ADDR(0x10600000ULL) },
      },
   };
   assert(pvr_volcanic_srv_render_target_dataset_create(&srv_ws.base, &rt_ci,
                                                        &srv_ws.dev_info, &rt) ==
          VK_SUCCESS);

   struct pvr_volcanic_kmd_geom_stream_info geom_info = {
      .vdm_ctrl_stream_base = (2ULL << 48) | 0x11000000ULL,
      .border_color_table_addr = PVR_DEV_ADDR(0x11100000ULL),
      .ppp_ctrl = 0x202U,
      .te_psg = 0x20001U,
   };
   struct pvr_volcanic_kmd_frag_stream_info frag_info = {
      .border_color_table_addr = PVR_DEV_ADDR(0x11100000ULL),
      .isp_bgobjdepth = 0x3f800000U,
      .event_pixel_pds_info = (1U << 9) | 1U,
   };
   uint8_t geom_stream[256] = { 0 };
   uint8_t frag_stream[512] = { 0 };
   uint32_t geom_len = pvr_volcanic_pack_kmd_geom_stream(
      &srv_ws.dev_info, &geom_info, geom_stream, sizeof(geom_stream));
   uint32_t frag_len = pvr_volcanic_pack_kmd_frag_stream(
      &srv_ws.dev_info, &frag_info, frag_stream, sizeof(frag_stream));

   struct vk_sync_type sync_type = { .finish = pvr_srv_sync_finish };
   void *slot_hwrt[2] = { NULL, NULL };
   uint32_t slot_sync_offset[2] = { UINT32_MAX, UINT32_MAX };
   g_spy.emit_signal_fds = true;

   for (uint32_t kick = 0U; kick < 4U; kick++) {
      const uint32_t slot = kick & 1U;
      const uint32_t slot_pass = kick >> 1U;
      const uint32_t exp_base = slot_pass * 2U;
      const uint64_t exp_rgn =
         slot == 0U ? 0x10500000ULL : 0x10600000ULL;

      struct pvr_srv_sync sig_geom = { .base.type = &sync_type, .fd = -1 };
      struct pvr_srv_sync sig_frag = { .base.type = &sync_type, .fd = -1 };
      struct pvr_winsys_render_submit_info si = {
         .rt_dataset = rt,
         .rt_data_idx = (uint8_t)slot,
         .frame_num = kick,
         .job_num = kick,
         .has_fragment_job = true,
         .geometry = {
            .fw_stream_len = geom_len,
            .flags = { .is_first_geometry = true, .is_last_geometry = true },
         },
         .fragment = {
            .fw_stream_len = frag_len,
            .flags = { .disable_pixel_merging = true },
         },
         .fragment_pr = {
            .fw_stream_len = frag_len,
         },
      };
      memcpy(si.geometry.fw_stream, geom_stream, geom_len);
      memcpy(si.fragment.fw_stream, frag_stream, frag_len);
      memcpy(si.fragment_pr.fw_stream, frag_stream, frag_len);

      assert(pvr_volcanic_srv_winsys_render_submit(ctx, &si, &srv_ws.dev_info,
                                                   &sig_geom.base,
                                                   &sig_frag.base) == VK_SUCCESS);
      assert(sig_geom.fd >= 0 && sig_frag.fd >= 0);

      if (slot_pass == 0U) {
         slot_hwrt[slot] = g_spy.last_kick_hwrt;
         slot_sync_offset[slot] = g_spy.last_kick_geom_fence_offset;
         assert(slot_hwrt[slot] != NULL);
      } else {
         assert(g_spy.last_kick_hwrt == slot_hwrt[slot]);
         assert(g_spy.last_kick_geom_fence_offset == slot_sync_offset[slot]);
      }

      /* Per-slot sync_prim must track geom fence -> geom update -> pr fence -> frag update
       * independently for slot 0 and slot 1 so two 3D kicks can overlap safely.
       */
      assert(g_spy.last_kick_geom_fence_cnt == 1U);
      assert(g_spy.last_kick_geom_fence_val == exp_base);
      assert(g_spy.last_kick_geom_update_cnt == 1U);
      assert(g_spy.last_kick_geom_update_offset == slot_sync_offset[slot]);
      assert(g_spy.last_kick_geom_update_val == exp_base + 1U);
      assert(g_spy.last_kick_pr_offset == slot_sync_offset[slot]);
      assert(g_spy.last_kick_pr_val == exp_base + 1U);
      assert(g_spy.last_kick_frag_update_cnt == 1U);
      assert(g_spy.last_kick_frag_update_offset == slot_sync_offset[slot]);
      assert(g_spy.last_kick_frag_update_val == exp_base + 2U);

      assert(g_spy.last_kick_cmd_geom.rgn_header_dev_addr == exp_rgn);
      assert(g_spy.last_kick_cmd_geom.pr_fence_ufo_fw_addr ==
             srv_ws.sync_prim_ctx.block_fw_addr + slot_sync_offset[slot]);
      assert(g_spy.last_kick_cmd_geom.pr_fence_value == exp_base);
      assert(g_spy.last_kick_cmd_frag.v70.pm_region_slot_base == exp_rgn);

      pvr_srv_sync_finish(NULL, &sig_geom.base);
      pvr_srv_sync_finish(NULL, &sig_frag.base);
   }

   assert(slot_hwrt[0] != slot_hwrt[1]);
   assert(slot_sync_offset[0] != slot_sync_offset[1]);

   pvr_srv_render_target_dataset_destroy(rt);
   pvr_srv_winsys_render_ctx_destroy(ctx);
   pvr_srv_winsys_free_list_destroy(local_fl);
   pvr_srv_winsys_free_list_destroy(global_fl);
   assert(g_spy.active_sync_prims == 0U);
   assert(g_spy.active_pmrs == 0U);
   assert(g_spy.active_reservations == 0U);
   finish_mock_ws(&srv_ws);
}

static void test_tiles_in_flight_and_pixel_merge(void)
{
   /* Verify Volcanic CR_ISP_CTL tiles_in_flight sizing across shared-register
    * footprints, pixel output widths, and MSAA sample counts. The hardware
    * 3-bit tiles_in_flight field must always remain in [1, 7] (0 stalls ISP).
    */
   assert(pvr_volcanic_calc_tiles_in_flight(0U, 4U, 1U) == 4U);
   assert(pvr_volcanic_calc_tiles_in_flight(128U, 4U, 1U) == 4U);
   assert(pvr_volcanic_calc_tiles_in_flight(144U, 4U, 1U) == 3U);
   assert(pvr_volcanic_calc_tiles_in_flight(160U, 4U, 1U) == 3U);
   assert(pvr_volcanic_calc_tiles_in_flight(176U, 4U, 1U) == 2U);
   assert(pvr_volcanic_calc_tiles_in_flight(256U, 4U, 1U) == 2U);
   assert(pvr_volcanic_calc_tiles_in_flight(272U, 4U, 1U) == 1U);
   assert(pvr_volcanic_calc_tiles_in_flight(340U, 4U, 1U) == 1U);
   assert(pvr_volcanic_calc_tiles_in_flight(512U, 4U, 1U) == 1U);
   assert(pvr_volcanic_calc_tiles_in_flight(1024U, 4U, 1U) == 1U);

   /* 8 dwords/pixel output width caps tiles_in_flight at 2; 4x MSAA caps at 1. */
   assert(pvr_volcanic_calc_tiles_in_flight(32U, 8U, 1U) == 2U);
   assert(pvr_volcanic_calc_tiles_in_flight(256U, 8U, 1U) == 2U);
   assert(pvr_volcanic_calc_tiles_in_flight(340U, 8U, 1U) == 1U);
   assert(pvr_volcanic_calc_tiles_in_flight(32U, 4U, 2U) == 2U);
   assert(pvr_volcanic_calc_tiles_in_flight(32U, 4U, 4U) == 1U);
   assert(pvr_volcanic_calc_tiles_in_flight(32U, 8U, 2U) == 1U);

   const uint32_t sh_cases[] = { 0U, 16U, 64U, 128U, 160U, 256U, 340U, 512U };
   const uint32_t pout_cases[] = { 0U, 2U, 4U, 8U };
   const uint32_t samp_cases[] = { 0U, 1U, 2U, 4U };
   for (unsigned i = 0U; i < ARRAY_SIZE(sh_cases); i++) {
      for (unsigned j = 0U; j < ARRAY_SIZE(pout_cases); j++) {
         for (unsigned k = 0U; k < ARRAY_SIZE(samp_cases); k++) {
            const uint32_t tif = pvr_volcanic_calc_tiles_in_flight(
               sh_cases[i], pout_cases[j], samp_cases[k]);
            assert(tif >= 1U && tif <= 7U);
            const uint32_t isp_ctl = pvr_volcanic_pack_cr_isp_ctl(tif, 0x7540U);
            assert(((isp_ctl >> 16) & 0x7U) == tif);
         }
      }
   }

   /* Verify CMD3D disable_pixel_merging flag & dynamic isp_ctl translation. */
   struct pvr_srv_winsys srv_ws;
   struct pvr_winsys_free_list *global_fl = NULL;
   struct pvr_winsys_free_list *local_fl = NULL;
   struct pvr_winsys_render_ctx *ctx = NULL;
   struct pvr_winsys_rt_dataset *rt = NULL;
   spy_reset();
   init_mock_ws(&srv_ws, 26U, 1U, 6967606U, PVR_BVNC_PACK(71, 2, 2448, 1212),
                16384U, true, true);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL, 256U, 1024U, 128U,
                                          50U, NULL, &global_fl) == VK_SUCCESS);
   assert(pvr_srv_winsys_free_list_create(&srv_ws.base, NULL, 64U, 256U, 64U,
                                          50U, global_fl, &local_fl) == VK_SUCCESS);
   struct pvr_winsys_render_ctx_create_info ctx_ci = {
      .priority = PVR_WINSYS_CTX_PRIORITY_MEDIUM,
      .static_state.volcanic = {
         .vdm_ctx_state_base_addr = 0x10010000ULL,
         .geom_ctx_state_base_addr = 0x10020000ULL,
         .vdm_ctx_state_resume_addr = 0x10030000ULL,
      },
   };
   assert(pvr_srv_winsys_render_ctx_create(&srv_ws.base, &ctx_ci,
                                           &srv_ws.dev_info, &ctx) == VK_SUCCESS);
   struct pvr_winsys_rt_dataset_create_info rt_ci = {
      .local_free_list = local_fl,
      .width = 640U,
      .height = 528U,
      .samples = 1U,
      .layers = 1U,
      .rgn_header_size = 256U,
      .tpc_stride = 256U,
      .tpc_dev_addr = PVR_DEV_ADDR(0x10200000ULL),
      .vheap_table_dev_addr = PVR_DEV_ADDR(0x10300000ULL),
      .rtc_dev_addr = PVR_DEV_ADDR(0x10400000ULL),
      .rt_datas = {
         { .rgn_header_dev_addr = PVR_DEV_ADDR(0x10500000ULL) },
         { .rgn_header_dev_addr = PVR_DEV_ADDR(0x10600000ULL) },
      },
   };
   assert(pvr_volcanic_srv_render_target_dataset_create(&srv_ws.base, &rt_ci,
                                                        &srv_ws.dev_info, &rt) ==
          VK_SUCCESS);

   struct pvr_volcanic_kmd_geom_stream_info ginfo = {
      .vdm_ctrl_stream_base = (2ULL << 48) | 0x11000000ULL,
      .border_color_table_addr = PVR_DEV_ADDR(0x11100000ULL),
      .ppp_ctrl = 0x202U,
      .te_psg = 0x20001U,
   };
   struct pvr_volcanic_kmd_frag_stream_info finfo = {
      .border_color_table_addr = PVR_DEV_ADDR(0x11100000ULL),
      .isp_bgobjdepth = 0x3f800000U,
      .isp_ctl = pvr_volcanic_pack_cr_isp_ctl(
         pvr_volcanic_calc_tiles_in_flight(340U, 4U, 1U), 0x7540U),
      .event_pixel_pds_info = (1U << 9) | 1U,
   };
   struct pvr_winsys_render_submit_info si = {
      .rt_dataset = rt,
      .rt_data_idx = 0U,
      .frame_num = 1U,
      .job_num = 1U,
      .has_fragment_job = true,
      .geometry.flags = { .is_first_geometry = true, .is_last_geometry = true },
   };
   si.geometry.fw_stream_len = pvr_volcanic_pack_kmd_geom_stream(
      &srv_ws.dev_info, &ginfo, si.geometry.fw_stream,
      sizeof(si.geometry.fw_stream));
   si.fragment.fw_stream_len = pvr_volcanic_pack_kmd_frag_stream(
      &srv_ws.dev_info, &finfo, si.fragment.fw_stream,
      sizeof(si.fragment.fw_stream));
   si.fragment_pr = si.fragment;

   struct vk_sync_type sync_type = { .finish = pvr_srv_sync_finish };
   struct pvr_srv_sync sig_geom = { .base.type = &sync_type, .fd = -1 };
   struct pvr_srv_sync sig_frag = { .base.type = &sync_type, .fd = -1 };
   g_spy.emit_signal_fds = true;

   si.fragment.flags.disable_pixel_merging = false;
   assert(pvr_volcanic_srv_winsys_render_submit(ctx, &si, &srv_ws.dev_info,
                                                &sig_geom.base,
                                                &sig_frag.base) == VK_SUCCESS);
   assert((g_spy.last_kick_cmd_frag.v71.flags &
           PVR_VOLCANIC_3DFLAG_DISABLE_PIXELMERGE) == 0U);
   assert(((g_spy.last_kick_cmd_frag.v71.isp_ctl[0] >> 16) & 0x7U) == 1U);
   assert(((g_spy.last_kick_cmd_frag.v71.isp_ctl[1] >> 16) & 0x7U) == 1U);
   pvr_srv_sync_finish(NULL, &sig_geom.base);
   pvr_srv_sync_finish(NULL, &sig_frag.base);

   si.rt_data_idx = 1U;
   si.fragment.flags.disable_pixel_merging = true;
   assert(pvr_volcanic_srv_winsys_render_submit(ctx, &si, &srv_ws.dev_info,
                                                &sig_geom.base,
                                                &sig_frag.base) == VK_SUCCESS);
   assert((g_spy.last_kick_cmd_frag.v71.flags &
           PVR_VOLCANIC_3DFLAG_DISABLE_PIXELMERGE) != 0U);
   pvr_srv_sync_finish(NULL, &sig_geom.base);
   pvr_srv_sync_finish(NULL, &sig_frag.base);

   /* When signal_sync_geom is omitted and geom+frag share one wait sync,
    * both stages borrow the same check fd and omit the geom timeline.
    */
   struct pvr_srv_sync wait_shared = { .base.type = &sync_type, .fd = make_dummy_fd() };
   si.rt_data_idx = 0U;
   si.geometry.wait = &wait_shared.base;
   si.fragment.wait = &wait_shared.base;
   assert(pvr_volcanic_srv_winsys_render_submit(ctx, &si, &srv_ws.dev_info,
                                                NULL, &sig_frag.base) == VK_SUCCESS);
   assert(g_spy.last_kick_update_timeline_geom == -1);
   assert(g_spy.last_kick_update_timeline_frag >= 0);
   assert(g_spy.last_kick_check_geom_fd == wait_shared.fd);
   assert(g_spy.last_kick_check_frag_fd == wait_shared.fd);
   assert(fcntl(wait_shared.fd, F_GETFD) >= 0);
   assert(sig_frag.fd >= 0);
   pvr_srv_sync_finish(NULL, &wait_shared.base);
   pvr_srv_sync_finish(NULL, &sig_frag.base);

   pvr_srv_render_target_dataset_destroy(rt);
   pvr_srv_winsys_render_ctx_destroy(ctx);
   pvr_srv_winsys_free_list_destroy(local_fl);
   pvr_srv_winsys_free_list_destroy(global_fl);
   assert(g_spy.active_sync_prims == 0U);
   finish_mock_ws(&srv_ws);
}

static void test_translate_frag_pr_fast_path(void)
{
   struct pvr_winsys_rt_dataset_create_info rt_ci = {
      .width = 640U,
      .height = 528U,
      .samples = 1U,
      .layers = 1U,
      .rgn_header_size = 256U,
      .tpc_stride = 256U,
      .tpc_dev_addr = PVR_DEV_ADDR(0x10200000ULL),
      .vheap_table_dev_addr = PVR_DEV_ADDR(0x10300000ULL),
      .rtc_dev_addr = PVR_DEV_ADDR(0x10400000ULL),
      .rt_datas = {
         { .rgn_header_dev_addr = PVR_DEV_ADDR(0x10500000ULL) },
         { .rgn_header_dev_addr = PVR_DEV_ADDR(0x10600000ULL) },
      },
   };
   const uint32_t bvncs[2][4] = {
      { 70U, 3U, 2448U, 1042U },
      { 71U, 2U, 2448U, 1212U },
   };
   const uint32_t expected_sz[2] = {
      sizeof(struct pvr_volcanic_fwif_cmd_3d_70),
      sizeof(struct pvr_volcanic_fwif_cmd_3d_71),
   };

   for (unsigned i = 0U; i < 2U; i++) {
      struct pvr_device_info dev;
      assert(pvr_device_info_init(
                &dev, PVR_BVNC_PACK(bvncs[i][0], bvncs[i][1],
                                    bvncs[i][2], bvncs[i][3])) == 0);
      struct pvr_volcanic_rt_meta meta;
      pvr_volcanic_srv_init_rt_meta(&rt_ci, &dev, &meta);

      struct pvr_volcanic_kmd_geom_stream_info ginfo = {
         .vdm_ctrl_stream_base = (2ULL << 48) | 0x11000000ULL,
         .border_color_table_addr = PVR_DEV_ADDR(0x11100000ULL),
         .ppp_ctrl = 0x202U,
         .te_psg = 0x20001U,
      };
      struct pvr_volcanic_kmd_frag_stream_info finfo_a = {
         .border_color_table_addr = PVR_DEV_ADDR(0x11100000ULL),
         .isp_bgobjdepth = 0x3f800000U,
         .isp_ctl = pvr_volcanic_pack_cr_isp_ctl(
            pvr_volcanic_calc_tiles_in_flight(340U, 4U, 1U), 0x7540U),
         .event_pixel_pds_info = (1U << 9) | 1U,
      };
      struct pvr_volcanic_kmd_frag_stream_info finfo_b = finfo_a;
      finfo_b.isp_bgobjdepth = 0x3f000000U;

      struct pvr_winsys_render_submit_info si = {
         .rt_data_idx = 0U,
         .frame_num = 7U,
         .has_fragment_job = true,
         .geometry.flags = { .is_first_geometry = true, .is_last_geometry = true },
      };
      si.geometry.fw_stream_len = pvr_volcanic_pack_kmd_geom_stream(
         &dev, &ginfo, si.geometry.fw_stream, sizeof(si.geometry.fw_stream));
      si.fragment.fw_stream_len = pvr_volcanic_pack_kmd_frag_stream(
         &dev, &finfo_a, si.fragment.fw_stream, sizeof(si.fragment.fw_stream));
      si.fragment_pr = si.fragment;

      struct pvr_volcanic_fwif_cmd_ta ta_out;
      union pvr_volcanic_fwif_cmd_3d pr_out, frag_out;
      uint32_t sz_out = 0U;

      /* Case 1: identical stream and flags -> byte-identical cmd_3d_pr/cmd_3d. */
      assert(pvr_volcanic_srv_translate_render_cmds(&dev, &meta, &si, 0ULL,
                                                    0U, 0U, &ta_out, &pr_out,
                                                    &frag_out, &sz_out) ==
             VK_SUCCESS);
      assert(sz_out == expected_sz[i]);
      assert(memcmp(&pr_out, &frag_out, sz_out) == 0);

      /* Case 2: identical stream, distinct flags -> flags diverge properly. */
      si.fragment.flags.get_vis_results = true;
      si.fragment_pr.flags.get_vis_results = false;
      assert(pvr_volcanic_srv_translate_render_cmds(&dev, &meta, &si, 0ULL,
                                                    0U, 0U, &ta_out, &pr_out,
                                                    &frag_out, &sz_out) ==
             VK_SUCCESS);
      if (dev.ident.b == 70U) {
         assert((pr_out.v70.flags & PVR_VOLCANIC_3DFLAG_GETVISRESULTS) == 0U);
         assert((frag_out.v70.flags & PVR_VOLCANIC_3DFLAG_GETVISRESULTS) != 0U);
         assert(pr_out.v70.isp_bgobjdepth == 0x3f800000U);
         assert(frag_out.v70.isp_bgobjdepth == 0x3f800000U);
      } else {
         assert((pr_out.v71.flags & PVR_VOLCANIC_3DFLAG_GETVISRESULTS) == 0U);
         assert((frag_out.v71.flags & PVR_VOLCANIC_3DFLAG_GETVISRESULTS) != 0U);
         assert(pr_out.v71.isp_bgobjdepth == 0x3f800000U);
         assert(frag_out.v71.isp_bgobjdepth == 0x3f800000U);
      }

      /* Case 3: distinct stream bytes -> fallback parses and fills separately. */
      si.fragment.flags.get_vis_results = false;
      si.fragment.fw_stream_len = pvr_volcanic_pack_kmd_frag_stream(
         &dev, &finfo_b, si.fragment.fw_stream, sizeof(si.fragment.fw_stream));
      assert(pvr_volcanic_srv_translate_render_cmds(&dev, &meta, &si, 0ULL,
                                                    0U, 0U, &ta_out, &pr_out,
                                                    &frag_out, &sz_out) ==
             VK_SUCCESS);
      if (dev.ident.b == 70U) {
         assert(pr_out.v70.isp_bgobjdepth == 0x3f800000U);
         assert(frag_out.v70.isp_bgobjdepth == 0x3f000000U);
      } else {
         assert(pr_out.v71.isp_bgobjdepth == 0x3f800000U);
         assert(frag_out.v71.isp_bgobjdepth == 0x3f000000U);
      }
   }
}

static void test_translate_direct_kmd_parity(void)
{
   const struct pvr_winsys_rt_dataset_create_info rt_ci = {
      .width = 1280U,
      .height = 720U,
      .samples = 1U,
      .layers = 1U,
      .isp_merge_lower_x = 1U,
      .isp_merge_lower_y = 2U,
      .isp_merge_upper_x = 3U,
      .isp_merge_upper_y = 4U,
      .isp_merge_scale_x = 5U,
      .isp_merge_scale_y = 6U,
      .rgn_header_size = 64U,
      .tpc_stride = 256U,
      .tpc_dev_addr = PVR_DEV_ADDR(0x10200000ULL),
      .vheap_table_dev_addr = PVR_DEV_ADDR(0x10300000ULL),
      .rtc_dev_addr = PVR_DEV_ADDR(0x10400000ULL),
      .rt_datas = {
         { .rgn_header_dev_addr = PVR_DEV_ADDR(0x10000000ULL) },
         { .rgn_header_dev_addr = PVR_DEV_ADDR(0x10040000ULL) },
      },
   };
   const uint32_t bvncs[2][4] = {
      { 70U, 3U, 2448U, 1042U },
      { 71U, 2U, 2448U, 1212U },
   };
   const uint32_t expected_sz[2] = {
      sizeof(struct pvr_volcanic_fwif_cmd_3d_70),
      sizeof(struct pvr_volcanic_fwif_cmd_3d_71),
   };

   struct pvr_volcanic_kmd_geom_stream_info ginfo = {
      .vdm_ctrl_stream_base = (2ULL << 48) | 0x11000003ULL,
      /* Include unaligned low bits and bits >= 40 to verify field masking. */
      .border_color_table_addr = PVR_DEV_ADDR(0x000100011100003ULL),
      .ppp_ctrl = 0x202U,
      .te_psg = 0x20001U,
      .view_idx = 0xa5U,
   };
   struct pvr_volcanic_kmd_frag_stream_info finfo_a = {
      .isp_scissor_base = PVR_DEV_ADDR(0x00010001234567bULL),
      .isp_dbias_base = PVR_DEV_ADDR(0x00020002345678fULL),
      .isp_oclqry_base = PVR_DEV_ADDR(0x00030003456789fULL),
      .isp_zlsctl = 0x123456789abcdef0ULL,
      .zls_words = {
         0x1111111111111111ULL,
         0x2222222222222222ULL,
         0x3333333333333333ULL,
      },
      .isp_zload_store_base = PVR_DEV_ADDR(0x0010000456789abfULL),
      .isp_stencil_load_store_base = PVR_DEV_ADDR(0x002000056789abcfULL),
      .border_color_table_addr = PVR_DEV_ADDR(0x000400011100003ULL),
      .pds_bgnd = { 0xaaa1ULL, 0xaaa2ULL, 0xaaa3ULL },
      .pds_pr_bgnd = { 0xbbb1ULL, 0xbbb2ULL, 0xbbb3ULL },
      .usc_pixel_output_ctrl = 0x1234U,
      .isp_bgobjdepth = 0x3f800000U,
      .isp_bgobjvals = 0x35aU,
      .isp_aa = 2U,
      .isp_xtp_pipe_enable = BITFIELD_BIT(1) | BITFIELD_BIT(11) | 0x55U,
      .isp_ctl = pvr_volcanic_pack_cr_isp_ctl(
         pvr_volcanic_calc_tiles_in_flight(340U, 4U, 1U), 0x7540U),
      .event_pixel_pds_info = (1U << 9) | 1U,
      .view_idx = 0x5cU,
      .event_pixel_pds_data = 0xfeedfaceU,
      .zls_stride = 0x400U,
      .sls_stride = 0x100U,
   };
   for (unsigned r = 0U; r < 8U; r++) {
      finfo_a.usc_clear_register[r] = 0x55aa0000U + r;
      for (unsigned w = 0U; w < 3U; w++)
         finfo_a.pbe_word[r][w] = ((uint64_t)(r + 1U) << 32) | (w + 1U);
   }
   struct pvr_volcanic_kmd_frag_stream_info finfo_b = finfo_a;
   finfo_b.isp_scissor_base = PVR_DEV_ADDR(0x000000012340000ULL);
   finfo_b.isp_dbias_base = PVR_DEV_ADDR(0x000000023450000ULL);
   finfo_b.isp_bgobjdepth = 0x3f000000U;
   memset(finfo_b.zls_words, 0, sizeof(finfo_b.zls_words));

   for (unsigned i = 0U; i < ARRAY_SIZE(bvncs); i++) {
      struct pvr_device_info dev;
      assert(pvr_device_info_init(
                &dev, PVR_BVNC_PACK(bvncs[i][0], bvncs[i][1],
                                    bvncs[i][2], bvncs[i][3])) == 0);
      struct pvr_volcanic_rt_meta meta;
      pvr_volcanic_srv_init_rt_meta(&rt_ci, &dev, &meta);

      for (unsigned s7 = 0U; s7 < 2U; s7++) {
         struct pvr_device_info dev_var = dev;
         dev_var.features.has_s7_top_infrastructure = (s7 != 0U);

         struct pvr_winsys_render_submit_info si_pack = {
            .rt_data_idx = 1U,
            .frame_num = 13U,
            .has_fragment_job = true,
            .geometry.flags = {
               .is_first_geometry = true,
               .is_last_geometry = true,
            },
            .fragment.flags = {
               .has_depth_buffer = true,
               .has_stencil_buffer = true,
               .disable_pixel_merging = true,
            },
            .fragment_pr.flags = {
               .has_depth_buffer = true,
               .has_stencil_buffer = true,
               .disable_pixel_merging = true,
            },
         };
         si_pack.geometry.fw_stream_len = pvr_volcanic_pack_kmd_geom_stream(
            &dev_var, &ginfo, si_pack.geometry.fw_stream,
            sizeof(si_pack.geometry.fw_stream));
         si_pack.fragment.fw_stream_len = pvr_volcanic_pack_kmd_frag_stream(
            &dev_var, &finfo_a, si_pack.fragment.fw_stream,
            sizeof(si_pack.fragment.fw_stream));
         si_pack.fragment_pr.fw_stream_len = si_pack.fragment.fw_stream_len;
         memcpy(si_pack.fragment_pr.fw_stream, si_pack.fragment.fw_stream,
                si_pack.fragment.fw_stream_len);

         /* Poison fw_stream buffers to prove direct path never reads them. */
         struct pvr_winsys_render_submit_info si_dir = si_pack;
         memset(si_dir.geometry.fw_stream, 0xa5,
                sizeof(si_dir.geometry.fw_stream));
         memset(si_dir.fragment.fw_stream, 0x5a,
                sizeof(si_dir.fragment.fw_stream));
         memset(si_dir.fragment_pr.fw_stream, 0xc3,
                sizeof(si_dir.fragment_pr.fw_stream));
         si_dir.geometry.fw_stream_len = 0U;
         si_dir.geometry.volcanic_info = &ginfo;
         si_dir.fragment.fw_stream_len = 0U;
         si_dir.fragment.volcanic_info = &finfo_a;
         si_dir.fragment_pr.fw_stream_len = 0U;
         si_dir.fragment_pr.volcanic_info = &finfo_a;

         struct pvr_volcanic_fwif_cmd_ta ta_p, ta_d;
         union pvr_volcanic_fwif_cmd_3d pr_p, pr_d, frag_p, frag_d;
         uint32_t sz_p = 0U, sz_d = 0U;

         /* Case 1: identical frag/pr pointer and flags. */
         assert(pvr_volcanic_srv_translate_render_cmds(
                   &dev_var, &meta, &si_pack, 0ULL, 0x1000U, 9U,
                   &ta_p, &pr_p, &frag_p, &sz_p) == VK_SUCCESS);
         assert(pvr_volcanic_srv_translate_render_cmds(
                   &dev_var, &meta, &si_dir, 0ULL, 0x1000U, 9U,
                   &ta_d, &pr_d, &frag_d, &sz_d) == VK_SUCCESS);
         assert(sz_p == expected_sz[i] && sz_d == expected_sz[i]);
         assert(memcmp(&ta_p, &ta_d, sizeof(ta_p)) == 0);
         assert(memcmp(&pr_p, &pr_d, sz_p) == 0);
         assert(memcmp(&frag_p, &frag_d, sz_p) == 0);
         assert(memcmp(&pr_d, &frag_d, sz_d) == 0);

         /* Case 2: identical frag/pr pointer, distinct flags. */
         si_pack.fragment.flags.get_vis_results = true;
         si_dir.fragment.flags.get_vis_results = true;
         assert(pvr_volcanic_srv_translate_render_cmds(
                   &dev_var, &meta, &si_pack, 0x400000ULL, 0x1000U, 10U,
                   &ta_p, &pr_p, &frag_p, &sz_p) == VK_SUCCESS);
         assert(pvr_volcanic_srv_translate_render_cmds(
                   &dev_var, &meta, &si_dir, 0x400000ULL, 0x1000U, 10U,
                   &ta_d, &pr_d, &frag_d, &sz_d) == VK_SUCCESS);
         assert(memcmp(&ta_p, &ta_d, sizeof(ta_p)) == 0);
         assert(memcmp(&pr_p, &pr_d, sz_p) == 0);
         assert(memcmp(&frag_p, &frag_d, sz_p) == 0);

         /* Case 3: distinct frag/pr (with zero zls_words on frag). */
         si_pack.fragment.flags.get_vis_results = false;
         si_dir.fragment.flags.get_vis_results = false;
         si_pack.fragment.fw_stream_len = pvr_volcanic_pack_kmd_frag_stream(
            &dev_var, &finfo_b, si_pack.fragment.fw_stream,
            sizeof(si_pack.fragment.fw_stream));
         si_dir.fragment.volcanic_info = &finfo_b;
         assert(pvr_volcanic_srv_translate_render_cmds(
                   &dev_var, &meta, &si_pack, 0ULL, 0x1000U, 11U,
                   &ta_p, &pr_p, &frag_p, &sz_p) == VK_SUCCESS);
         assert(pvr_volcanic_srv_translate_render_cmds(
                   &dev_var, &meta, &si_dir, 0ULL, 0x1000U, 11U,
                   &ta_d, &pr_d, &frag_d, &sz_d) == VK_SUCCESS);
         assert(memcmp(&ta_p, &ta_d, sizeof(ta_p)) == 0);
         assert(memcmp(&pr_p, &pr_d, sz_p) == 0);
         assert(memcmp(&frag_p, &frag_d, sz_p) == 0);

         /* Case 4: has_fragment_job == false (geom PPP comes from pr). */
         si_pack.has_fragment_job = false;
         si_dir.has_fragment_job = false;
         assert(pvr_volcanic_srv_translate_render_cmds(
                   &dev_var, &meta, &si_pack, 0ULL, 0x1000U, 12U,
                   &ta_p, &pr_p, &frag_p, &sz_p) == VK_SUCCESS);
         assert(pvr_volcanic_srv_translate_render_cmds(
                   &dev_var, &meta, &si_dir, 0ULL, 0x1000U, 12U,
                   &ta_d, &pr_d, &frag_d, &sz_d) == VK_SUCCESS);
         assert(memcmp(&ta_p, &ta_d, sizeof(ta_p)) == 0);
         assert(memcmp(&pr_p, &pr_d, sz_p) == 0);

         /* Case 5: mixed mode (direct pr + packed frag). */
         si_pack.has_fragment_job = true;
         si_dir.has_fragment_job = true;
         si_dir.fragment.volcanic_info = NULL;
         si_dir.fragment.fw_stream_len = si_pack.fragment.fw_stream_len;
         memcpy(si_dir.fragment.fw_stream, si_pack.fragment.fw_stream,
                si_pack.fragment.fw_stream_len);
         assert(pvr_volcanic_srv_translate_render_cmds(
                   &dev_var, &meta, &si_pack, 0ULL, 0x1000U, 13U,
                   &ta_p, &pr_p, &frag_p, &sz_p) == VK_SUCCESS);
         assert(pvr_volcanic_srv_translate_render_cmds(
                   &dev_var, &meta, &si_dir, 0ULL, 0x1000U, 13U,
                   &ta_d, &pr_d, &frag_d, &sz_d) == VK_SUCCESS);
         assert(memcmp(&ta_p, &ta_d, sizeof(ta_p)) == 0);
         assert(memcmp(&pr_p, &pr_d, sz_p) == 0);
         assert(memcmp(&frag_p, &frag_d, sz_p) == 0);
      }
   }
}

int main(void)
{
   test_abi_lookup_and_fail_closed();
   test_sizing_4k_and_16k();
   test_free_list_lifecycle();
   test_render_ctx_lifecycle();
   test_async_rt_slot_alternation();
   test_tiles_in_flight_and_pixel_merge();
   run_submit_scenario(25U, 3U, 6908880U,
                       PVR_BVNC_PACK(70, 3, 2448, 1042),
                       sizeof(struct pvr_volcanic_fwif_cmd_3d_70),
                       1U);
   run_submit_scenario(26U, 1U, 6967606U,
                       PVR_BVNC_PACK(70, 3, 2448, 1042),
                       sizeof(struct pvr_volcanic_fwif_cmd_3d_70),
                       2U);
   run_submit_scenario(26U, 1U, 6967606U,
                       PVR_BVNC_PACK(71, 2, 2448, 1212),
                       sizeof(struct pvr_volcanic_fwif_cmd_3d_71),
                       2U);
   test_unquiesced_and_negative_paths();
   test_translate_frag_pr_fast_path();
   test_translate_direct_kmd_parity();

   printf("pvr_volcanic_srv_3d_test: PASS\n");
   return 0;
}
