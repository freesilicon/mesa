/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "hwdef/volcanic_hw_defs.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pvr_bo.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_free_list.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_rt_dataset.h"
#include "util/u_atomic.h"
#include "pvr_volcanic_private.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"

/* Volcanic DXT-48-1536 HWRT dataset sizing constants (32x32 tiles, 4x4
 * macrotiles, 4-byte region headers, 4 KiB PM physical pages).
 */
#define PVR_VOLCANIC_PM_PAGE_SIZE 4096U
#define PVR_VOLCANIC_PM_PAGE_SHIFT 12U
#define PVR_VOLCANIC_VHEAP_TABLE_SIZE (256U * 8U)
#define PVR_VOLCANIC_TAIL_POINTER_SIZE 16U
#define PVR_VOLCANIC_RGN_HEADER_BYTES 4U
/* Volcanic PMRenderStateBuffer: 512 B = 2 x 256 B slices, 128 B-aligned in
 * user general_heap, passed via rt_data_args[i].macrotile_array_dev_addr.
 */
#define PVR_VOLCANIC_PM_RENDER_STATE_SLICE_SIZE 256U
#define PVR_VOLCANIC_PM_RENDER_STATE_ALIGN 128U
#define PVR_VOLCANIC_PM_ADDRESS_SPACES 2U
#define PVR_VOLCANIC_MLIST_ENTRY_STRIDE 4U
/* PFN-table entry size (ROGUE_FREE_LIST_ENTRY_SIZE): 4 bytes per PM page. */
#define PVR_VOLCANIC_FL_ENTRY_SIZE 4U
#define PVR_VOLCANIC_RT_ALIGN 64U

static void
pvr_volcanic_dump_u32_rows(const char *label,
                           const uint32_t *words,
                           uint32_t count)
{
   for (uint32_t row = 0U; row * 8U < count; row++) {
      const uint32_t base = row * 8U;
      const uint32_t n = MIN2(8U, count - base);

      fprintf(stderr, "[pvr-volcanic] %s row%u:", label, row);
      for (uint32_t col = 0U; col < n; col++)
         fprintf(stderr, " %08x", words[base + col]);
      fputc('\n', stderr);
   }
}

static uint32_t
pvr_volcanic_mapped_words(const struct pvr_bo *bo,
                          uint64_t byte_off,
                          uint32_t want)
{
   if (!bo || !bo->bo || !bo->bo->map || bo->bo->size <= byte_off)
      return 0U;

   const uint64_t avail = (bo->bo->size - byte_off) / 4U;

   return avail < want ? (uint32_t)avail : want;
}

void
pvr_volcanic_dump_rt_rgn_headers(const struct pvr_rt_dataset *rt)
{
   if (!rt || !pvr_volcanic_dump_rgn_enabled(rt->device))
      return;

   /* Submit increments rt_data_idx before this dump runs. The slice that
    * just completed is the other index (two RT datas).
    */
   const uint32_t last_idx = rt->rt_data_idx ^ 1U;

   if (rt->rgn_headers_bo && rt->rgn_headers_bo->bo &&
       rt->rgn_headers_bo->bo->map) {
      const uint8_t *map = rt->rgn_headers_bo->bo->map;
      const uint64_t per_rt_total =
         rt->rgn_headers_stride * MAX2(rt->layers, 1U);
      const uint64_t off = (uint64_t)last_idx * per_rt_total;
      /* Cap the per-RT dump at the actual header extent so small
       * framebuffers (64x64/96x64 -> 16 dwords) do not read into the
       * next slice; 0x00 entries are real header words and are kept.
       */
      const uint32_t header_dwords =
         (uint32_t)MIN2(64U, rt->rgn_headers_stride / 4U);
      const uint32_t n =
         pvr_volcanic_mapped_words(rt->rgn_headers_bo, off, header_dwords);
      char label[32];

      if (n) {
         snprintf(label, sizeof(label), "rgn_hdr[rt=%u]", last_idx);
         pvr_volcanic_dump_u32_rows(label,
                                    (const uint32_t *)(map + off),
                                    n);
      }
   }

   if (rt->tpc_bo && rt->tpc_bo->bo && rt->tpc_bo->bo->map) {
      const uint32_t want = (uint32_t)(rt->tpc_size / 4U);
      const uint32_t n = pvr_volcanic_mapped_words(rt->tpc_bo, 0U, want);
      const uint32_t *words = rt->tpc_bo->bo->map;
      uint32_t nonzero_rows = 0U;

      for (uint32_t row = 0U; row * 8U < n; row++) {
         const uint32_t base = row * 8U;
         const uint32_t ncol = MIN2(8U, n - base);

         for (uint32_t col = 0U; col < ncol; col++) {
            if (words[base + col] != 0U) {
               nonzero_rows++;
               break;
            }
         }
      }

      /* Non-zero rows when the tail cache was written; otherwise the full
       * buffer (256 dwords / 32 rows at 256x256), 8 words per row.
       */
      if (nonzero_rows) {
         for (uint32_t row = 0U; row * 8U < n; row++) {
            const uint32_t base = row * 8U;
            const uint32_t ncol = MIN2(8U, n - base);
            uint32_t any = 0U;

            for (uint32_t col = 0U; col < ncol; col++)
               any |= words[base + col];
            if (!any)
               continue;

            fprintf(stderr, "[pvr-volcanic] tpc row%u:", row);
            for (uint32_t col = 0U; col < ncol; col++)
               fprintf(stderr, " %08x", words[base + col]);
            fputc('\n', stderr);
         }
      } else if (n) {
         pvr_volcanic_dump_u32_rows("tpc", words, n);
      }
   }

   if (rt->mta_bo && rt->mta_bo->bo && rt->mta_bo->bo->map) {
      const uint64_t mta_off = (uint64_t)last_idx * 256U;
      const uint32_t n = pvr_volcanic_mapped_words(rt->mta_bo, mta_off, 16U);

      if (n) {
         const char *map = (const char *)rt->mta_bo->bo->map + mta_off;
         pvr_volcanic_dump_u32_rows("mta", (const uint32_t *)map, n);
      }
   }

   fflush(stderr);
}

static void
pvr_volcanic_dump_rgn_dataset(const struct pvr_rt_dataset *rt)
{
   pvr_volcanic_dump_rt_rgn_headers(rt);
}

static void pvr_volcanic_samples_xy(uint32_t samples,
                                    uint32_t *sx_out,
                                    uint32_t *sy_out)
{
   switch (samples) {
   case 2U:
      *sx_out = 1U;
      *sy_out = 2U;
      break;
   case 4U:
      *sx_out = 2U;
      *sy_out = 2U;
      break;
   case 8U:
      *sx_out = 2U;
      *sy_out = 4U;
      break;
   case 1U:
   default:
      *sx_out = 1U;
      *sy_out = 1U;
      break;
   }
}

static void
pvr_volcanic_rt_hint_slot_alloc(struct pvr_device *device,
                                struct pvr_rt_dataset *rt)
{
   rt->volcanic_hint_idx = PVR_VOLCANIC_RT_HINT_IDX_NONE;
   rt->volcanic_last_ovf_hint_idx = PVR_VOLCANIC_RT_HINT_IDX_NONE;
   rt->volcanic_hint_ptr = &rt->volcanic_next_hint;

   for (uint32_t w = 0U;
        w < ARRAY_SIZE(device->volcanic_rt_cache.hint_used_mask);
        w++) {
      uint64_t *maskp = &device->volcanic_rt_cache.hint_used_mask[w];
      uint64_t mask = __atomic_load_n(maskp, __ATOMIC_RELAXED);
      while (mask != ~0ULL) {
         uint64_t avail = ~mask;
         const uint32_t bit = (uint32_t)u_bit_scan64(&avail);
         const uint64_t want = mask | (1ULL << bit);
         if (__atomic_compare_exchange_n(maskp,
                                         &mask,
                                         want,
                                         false,
                                         __ATOMIC_ACQUIRE,
                                         __ATOMIC_RELAXED)) {
            const uint32_t h = w * 64U + bit;
            __atomic_store_n(&device->volcanic_rt_cache.hints[h],
                             PVR_RT_NEXT_HINT_FREE,
                             __ATOMIC_RELAXED);
            __atomic_store_n(&device->volcanic_rt_cache.hint_owners[h],
                             rt,
                             __ATOMIC_RELEASE);
            rt->volcanic_hint_idx = (uint8_t)h;
            rt->volcanic_hint_ptr = &device->volcanic_rt_cache.hints[h];
            return;
         }
      }
   }
}

static void
pvr_volcanic_rt_hint_slot_free(struct pvr_device *device,
                               struct pvr_rt_dataset *rt)
{
   __atomic_store_n(pvr_volcanic_rt_hint_ptr(rt),
                    PVR_RT_NEXT_HINT_FREE,
                    __ATOMIC_RELAXED);

   const uint32_t h = rt->volcanic_hint_idx;
   rt->volcanic_hint_idx = PVR_VOLCANIC_RT_HINT_IDX_NONE;
   rt->volcanic_last_ovf_hint_idx = PVR_VOLCANIC_RT_HINT_IDX_NONE;
   rt->volcanic_hint_ptr = &rt->volcanic_next_hint;

   if (device && h < PVR_VOLCANIC_RT_CACHE_MAX) {
      const uint32_t w = h / 64U;
      const uint32_t bit = h % 64U;
      __atomic_store_n(&device->volcanic_rt_cache.hint_owners[h],
                       NULL,
                       __ATOMIC_RELEASE);
      __atomic_fetch_and(&device->volcanic_rt_cache.hint_used_mask[w],
                         ~(1ULL << bit),
                         __ATOMIC_RELEASE);
   }
}

static void pvr_volcanic_rt_dataset_fini_slot_sync(
   struct pvr_rt_dataset *rt_dataset,
   bool wait_inflight)
{
   if (!rt_dataset->volcanic_slot_sync_init)
      return;

   struct pvr_device *device = rt_dataset->device;
   const bool can_wait = wait_inflight && device && device->ws &&
                         !p_atomic_read(&device->volcanic_unquiesced_loss) &&
                         !device->ws->compute_teardown_unquiesced;

   for (uint32_t i = 0U; i < ARRAY_SIZE(rt_dataset->rt_datas); i++) {
      const int fd = rt_dataset->rt_datas[i].inflight_sync_fd;
      if (fd >= 0) {
         if (can_wait) {
            struct pollfd pfd = {
               .fd = fd,
               .events = POLLIN,
            };
            int ret;
            do {
               ret = poll(&pfd, 1, 5000);
            } while (ret < 0 && errno == EINTR);
         }
         close(fd);
         rt_dataset->rt_datas[i].inflight_sync_fd = -1;
      } else if (rt_dataset->rt_datas[i].inflight_seq > 0ULL) {
         if (can_wait) {
            pvr_volcanic_queue_wait_seq_timeout(
               device,
               rt_dataset->rt_datas[i].inflight_queue_idx,
               rt_dataset->rt_datas[i].inflight_seq,
               5000ULL);
         }
         rt_dataset->rt_datas[i].inflight_queue_idx = UINT32_MAX;
         rt_dataset->rt_datas[i].inflight_seq = 0ULL;
      }
      rt_dataset->rt_datas[i].slot_busy = false;
   }
   assert(rt_dataset->volcanic_slot_waiters == 0U);
   pvr_volcanic_rt_hint_slot_free(device, rt_dataset);
   u_cnd_monotonic_destroy(&rt_dataset->volcanic_slot_cnd);
   mtx_destroy(&rt_dataset->volcanic_slot_mtx);
   rt_dataset->volcanic_slot_sync_init = false;
}

void pvr_volcanic_render_target_dataset_destroy(
   struct pvr_rt_dataset *rt_dataset)
{
   if (!rt_dataset || !p_atomic_dec_zero(&rt_dataset->ref_count))
      return;

   struct pvr_device *device = rt_dataset->device;

   pvr_volcanic_rt_dataset_fini_slot_sync(rt_dataset, true);
   if (rt_dataset->ws_rt_dataset)
      device->ws->ops->render_target_dataset_destroy(rt_dataset->ws_rt_dataset);
   pvr_volcanic_dump_rgn_dataset(rt_dataset);
   if (rt_dataset->rgn_headers_bo)
      pvr_bo_free(device, rt_dataset->rgn_headers_bo);
   if (rt_dataset->mlist_bo)
      pvr_bo_free(device, rt_dataset->mlist_bo);
   if (rt_dataset->mta_bo)
      pvr_bo_free(device, rt_dataset->mta_bo);
   if (rt_dataset->tpc_bo)
      pvr_bo_free(device, rt_dataset->tpc_bo);
   if (rt_dataset->vheap_rtc_bo)
      pvr_bo_free(device, rt_dataset->vheap_rtc_bo);
   if (rt_dataset->local_free_list)
      pvr_free_list_destroy(rt_dataset->local_free_list);

   vk_free(&device->vk.alloc, rt_dataset);
}

void pvr_volcanic_render_target_dataset_destroy_unquiesced_host(
   struct pvr_rt_dataset *rt_dataset)
{
   if (!rt_dataset || !p_atomic_dec_zero(&rt_dataset->ref_count))
      return;

   struct pvr_device *device = rt_dataset->device;

   pvr_volcanic_rt_dataset_fini_slot_sync(rt_dataset, false);
   if (rt_dataset->ws_rt_dataset)
      vk_free(device->ws->alloc, rt_dataset->ws_rt_dataset);
   if (rt_dataset->rgn_headers_bo)
      pvr_bo_free_unquiesced_host(device, rt_dataset->rgn_headers_bo);
   if (rt_dataset->mlist_bo)
      pvr_bo_free_unquiesced_host(device, rt_dataset->mlist_bo);
   if (rt_dataset->mta_bo)
      pvr_bo_free_unquiesced_host(device, rt_dataset->mta_bo);
   if (rt_dataset->tpc_bo)
      pvr_bo_free_unquiesced_host(device, rt_dataset->tpc_bo);
   if (rt_dataset->vheap_rtc_bo)
      pvr_bo_free_unquiesced_host(device, rt_dataset->vheap_rtc_bo);
   if (rt_dataset->local_free_list)
      pvr_free_list_destroy_unquiesced_host(rt_dataset->local_free_list);

   vk_free(&device->vk.alloc, rt_dataset);
}

VkResult pvr_volcanic_render_target_dataset_create(
   struct pvr_device *device,
   uint32_t width,
   uint32_t height,
   uint32_t samples,
   uint32_t layers,
   struct pvr_rt_dataset **rt_dataset_out)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const struct pvr_device_runtime_info *runtime_info =
      &device->pdevice->dev_runtime_info;
   struct pvr_winsys_rt_dataset_create_info ws_info = { 0 };
   struct pvr_rt_dataset *rt;
   VkResult result;
   const bool dump_rgn = pvr_volcanic_dump_rgn_enabled(device);
   const uint32_t dump_map_flag =
      dump_rgn ? PVR_BO_ALLOC_FLAG_CPU_MAPPED : 0U;

   assert(device->global_free_list);
   assert(width > 0U && height > 0U);
   assert(layers >= 1U);

   rt = vk_zalloc(&device->vk.alloc,
                  sizeof(*rt),
                  8,
                  VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!rt)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   rt->device = device;
   rt->ref_count = 1;
   rt->width = width;
   rt->height = height;
   rt->samples = MAX2(samples, 1U);
   rt->layers = layers;
   rt->global_free_list = device->global_free_list;
   for (uint32_t i = 0U; i < ARRAY_SIZE(rt->rt_datas); i++) {
      rt->rt_datas[i].inflight_sync_fd = -1;
      rt->rt_datas[i].inflight_queue_idx = UINT32_MAX;
      rt->rt_datas[i].inflight_seq = 0ULL;
   }
   if (mtx_init(&rt->volcanic_slot_mtx, mtx_plain) != thrd_success) {
      vk_free(&device->vk.alloc, rt);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   if (u_cnd_monotonic_init(&rt->volcanic_slot_cnd) != thrd_success) {
      mtx_destroy(&rt->volcanic_slot_mtx);
      vk_free(&device->vk.alloc, rt);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   rt->volcanic_slot_sync_init = true;
   pvr_volcanic_rt_hint_slot_alloc(device, rt);

   const uint32_t local_fl_size =
      MAX2(runtime_info->min_free_list_size, 1024U * 1024U);
   result = pvr_free_list_create(device,
                                 local_fl_size,
                                 local_fl_size,
                                 0U,
                                 0U,
                                 rt->global_free_list,
                                 &rt->local_free_list);
   if (result != VK_SUCCESS)
      goto err_free;

   /* Volcanic 32x32 tile & 4x4 macrotile layout. */
   uint32_t tile_x, tile_y, sx, sy;
   volcanic_get_tile_size_xy(dev_info, &tile_x, &tile_y);
   pvr_volcanic_samples_xy(rt->samples, &sx, &sy);

   const uint32_t num_tiles_x = DIV_ROUND_UP(width, tile_x);
   const uint32_t num_tiles_y = DIV_ROUND_UP(height, tile_y);
   /* Volcanic 4x4 mtile rounding scaled by per-axis MSAA sample grid so
    * region headers and TPC accommodate sample/TE-expanded tile counts.
    */
   const uint32_t aligned_tiles_x = ALIGN_POT(num_tiles_x, 4U) * sx;
   const uint32_t aligned_tiles_y = ALIGN_POT(num_tiles_y, 4U) * sy;

   /* 1. VHeap table (layers == 1 skips aux sRTC/sRAA). */
   const uint64_t vheap_size = PVR_VOLCANIC_VHEAP_TABLE_SIZE;
   const uint64_t rtc_size = (layers > 1U) ? 4096U : 0U;
   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         vheap_size + rtc_size,
                         PVR_VOLCANIC_RT_ALIGN,
                         PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &rt->vheap_rtc_bo);
   if (result != VK_SUCCESS)
      goto err_free;

   rt->vheap_dev_addr = rt->vheap_rtc_bo->vma->dev_addr;
   rt->rtc_dev_addr =
      rtc_size > 0U ? PVR_DEV_ADDR_OFFSET(rt->vheap_dev_addr, vheap_size)
                    : PVR_DEV_ADDR_INVALID;

   /* 2. Tail Pointer Cache (TPC): 16 B/entry over the pow2 mtile grid
    * (256x256 -> 8x8x16 = 1024 B; 512x512 -> 16x16x16 = 4096 B).
    */
   const uint64_t max_tiles_pow2 =
      util_next_power_of_two64(MAX2(aligned_tiles_x, aligned_tiles_y));
   uint64_t tpc_layer_size =
      max_tiles_pow2 * max_tiles_pow2 * PVR_VOLCANIC_TAIL_POINTER_SIZE;
   if (layers > 1U) {
      tpc_layer_size = ALIGN_POT(tpc_layer_size, PVR_VOLCANIC_PM_PAGE_SIZE);
      rt->tpc_stride = tpc_layer_size / PVR_VOLCANIC_PM_PAGE_SIZE;
      rt->tpc_size = tpc_layer_size * layers;
   } else {
      rt->tpc_stride = 0U;
      rt->tpc_size = tpc_layer_size;
   }
   const uint64_t tpc_alloc_size =
      ALIGN_POT(rt->tpc_size, VOLCANIC_SLC_CACHE_LINE_SIZE_BYTES);
   /* Opt-in: PVR_VOLCANIC_G4A2_BISECT=tpc_uncached marks the TPC
    * GPU-uncached. Unset (or any other value) leaves the cached alloc.
    */
   const char *g4a2_bisect = pvr_volcanic_g4a2_bisect(device);
   const bool tpc_uncached =
      g4a2_bisect && strcmp(g4a2_bisect, "tpc_uncached") == 0;
   const uint64_t tpc_flags =
      dump_map_flag |
      (tpc_uncached ? PVR_BO_ALLOC_FLAG_GPU_UNCACHED : 0U);
   if (tpc_uncached)
      fprintf(stderr, "[pvr-volcanic] bisect=tpc_uncached\n");
   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         tpc_alloc_size,
                         PVR_VOLCANIC_RT_ALIGN,
                         tpc_flags,
                         &rt->tpc_bo);
   if (result != VK_SUCCESS)
      goto err_free;
   if (dump_rgn && rt->tpc_bo->bo->map)
      memset(rt->tpc_bo->bo->map, 0, tpc_alloc_size);

   /* 3. Per-RT-data PMRenderStateBuffer (2 x 256 B, 128 B-aligned in user
    *    general_heap), PM MList, and Region Headers. The render-state buffer
    *    is GPU-uncached and PM/FW protected with no CPU map; the kernel writes
    *    +0x08 (mlist VA & ~0xf) for each slice.
    */
   const uint32_t num_rt_datas = ARRAY_SIZE(rt->rt_datas);
   const uint64_t pm_rs_total_size =
      (uint64_t)PVR_VOLCANIC_PM_RENDER_STATE_SLICE_SIZE * num_rt_datas;
   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         pm_rs_total_size,
                         PVR_VOLCANIC_PM_RENDER_STATE_ALIGN,
                         PVR_BO_ALLOC_FLAG_GPU_UNCACHED |
                            PVR_BO_ALLOC_FLAG_PM_FW_PROTECT,
                         &rt->mta_bo);
   if (result != VK_SUCCESS)
      goto err_free;

   /* free_list->size is the PFN table (4 B/page), not backing PM bytes.
    * The 256 B Volcanic header is reserved in the BO only. Upstream MList
    * sizing shifts backing bytes by the PM page size, so recover the page
    * count as (size / 4) * 4096 >> 12. Shifting ->size itself by 12
    * under-counts pages by 1024x.
    */
   const uint64_t fl_pfn_bytes =
      rt->global_free_list->size + rt->local_free_list->size;
   const uint64_t total_fl_pages =
      ((fl_pfn_bytes / PVR_VOLCANIC_FL_ENTRY_SIZE) * PVR_VOLCANIC_PM_PAGE_SIZE) >>
      PVR_VOLCANIC_PM_PAGE_SHIFT;
   const uint32_t num_pte = DIV_ROUND_UP(total_fl_pages, 512U);
   const uint32_t num_pde = DIV_ROUND_UP(num_pte, 512U);
   const uint32_t num_pce = DIV_ROUND_UP(num_pde, 1024U);
   const uint32_t mlist_size =
      ALIGN_POT((num_pce + num_pde + num_pte) * PVR_VOLCANIC_PM_ADDRESS_SPACES *
                   PVR_VOLCANIC_MLIST_ENTRY_STRIDE,
                PVR_VOLCANIC_PM_PAGE_SIZE);
   if (dump_rgn || pvr_volcanic_debug_3d_enabled(device)) {
      fprintf(stderr,
              "[pvr-volcanic] mlist_size=%u total_fl_pages=%llu\n",
              mlist_size,
              (unsigned long long)total_fl_pages);
   }
   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         (uint64_t)mlist_size * num_rt_datas,
                         PVR_VOLCANIC_RT_ALIGN,
                         PVR_BO_ALLOC_FLAG_GPU_UNCACHED |
                            PVR_BO_ALLOC_FLAG_PM_FW_PROTECT,
                         &rt->mlist_bo);
   if (result != VK_SUCCESS)
      goto err_free;

   /* Region headers: aligned_tiles^2 * 4 B, 64 B-aligned
    * (256x256 -> 8x8x4 = 256 B/layer, hwrt[1] at +0x100).
    * GPU-uncached so TE writes and IPP reads use AXCACHE=0x3
    * (reference RgnHeader 0x100).
    */
   uint64_t rgn_headers_layer_size =
      ALIGN_POT((uint64_t)aligned_tiles_x * aligned_tiles_y *
                   PVR_VOLCANIC_RGN_HEADER_BYTES,
                PVR_VOLCANIC_RT_ALIGN);
   if (layers > 1U)
      rgn_headers_layer_size =
         ALIGN_POT(rgn_headers_layer_size, PVR_VOLCANIC_PM_PAGE_SIZE);
   rt->rgn_headers_stride = rgn_headers_layer_size;
   const uint64_t rgn_headers_total = rgn_headers_layer_size * layers;

   result = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         rgn_headers_total * num_rt_datas,
                         PVR_VOLCANIC_RT_ALIGN,
                         PVR_BO_ALLOC_FLAG_GPU_UNCACHED | dump_map_flag,
                         &rt->rgn_headers_bo);
   if (result != VK_SUCCESS)
      goto err_free;
   if (dump_rgn && rt->rgn_headers_bo->bo->map)
      memset(rt->rgn_headers_bo->bo->map,
             0,
             rgn_headers_total * num_rt_datas);

   for (uint32_t i = 0U; i < num_rt_datas; i++) {
      const uint64_t slice_off =
         (uint64_t)i * PVR_VOLCANIC_PM_RENDER_STATE_SLICE_SIZE;
      rt->rt_datas[i].mta_dev_addr =
         PVR_DEV_ADDR_OFFSET(rt->mta_bo->vma->dev_addr, slice_off);
      rt->rt_datas[i].mlist_dev_addr =
         PVR_DEV_ADDR_OFFSET(rt->mlist_bo->vma->dev_addr,
                             (uint64_t)i * mlist_size);
      rt->rt_datas[i].rgn_headers_dev_addr =
         PVR_DEV_ADDR_OFFSET(rt->rgn_headers_bo->vma->dev_addr,
                             (uint64_t)i * rgn_headers_total);

      assert((rt->rt_datas[i].mta_dev_addr.addr &
              (PVR_VOLCANIC_PM_RENDER_STATE_ALIGN - 1U)) == 0U);
   }

   ws_info.local_free_list = rt->local_free_list->ws_free_list;
   ws_info.width = rt->width;
   ws_info.height = rt->height;
   ws_info.samples = rt->samples;
   ws_info.layers = rt->layers;
   ws_info.vheap_table_dev_addr = rt->vheap_dev_addr;
   ws_info.rtc_dev_addr = rt->rtc_dev_addr;
   ws_info.tpc_dev_addr = rt->tpc_bo->vma->dev_addr;
   ws_info.tpc_stride = rt->tpc_stride;
   ws_info.tpc_size = rt->tpc_size;
   for (uint32_t i = 0U; i < num_rt_datas; i++) {
      ws_info.rt_datas[i].pm_mlist_dev_addr = rt->rt_datas[i].mlist_dev_addr;
      ws_info.rt_datas[i].macrotile_array_dev_addr = rt->rt_datas[i].mta_dev_addr;
      ws_info.rt_datas[i].rgn_header_dev_addr =
         rt->rt_datas[i].rgn_headers_dev_addr;
   }
   /* 4-byte region headers -> size in dwords: (aligned_tiles / 4)^2
    * (256x256 -> 4 dwords/mtile).
    */
   ws_info.rgn_header_size =
      (aligned_tiles_x / 4U) * (aligned_tiles_y / 4U);

   /* ISP pixel-merge coefficients (CMD3D +0x74..+0x88) for the framebuffer
    * size; pixel-merge stays enabled (DISABLE_PIXELMERGE=0) so these must be
    * valid FP32 bit-patterns, never zero.
    */
   uint32_t merge[6];
   volcanic_isp_merge_fill(rt->width, rt->height, merge);
   ws_info.isp_merge_lower_x = merge[0];
   ws_info.isp_merge_lower_y = merge[1];
   ws_info.isp_merge_upper_x = merge[2];
   ws_info.isp_merge_upper_y = merge[3];
   ws_info.isp_merge_scale_x = merge[4];
   ws_info.isp_merge_scale_y = merge[5];

   result = device->ws->ops->render_target_dataset_create(device->ws,
                                                          &ws_info,
                                                          dev_info,
                                                          &rt->ws_rt_dataset);
   if (result != VK_SUCCESS)
      goto err_free;

   *rt_dataset_out = rt;
   return VK_SUCCESS;

err_free:
   pvr_volcanic_render_target_dataset_destroy(rt);
   return result;
}

VkResult PVR_PER_ARCH(CreateRenderPass2)(
   VkDevice _device,
   const VkRenderPassCreateInfo2 *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkRenderPass *pRenderPass)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_volcanic_render_pass *pass;

   pass = vk_object_zalloc(&device->vk,
                           pAllocator,
                           sizeof(*pass),
                           VK_OBJECT_TYPE_RENDER_PASS);
   if (!pass)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   pass->attachment_count = pCreateInfo->attachmentCount;
   pass->subpass_count = pCreateInfo->subpassCount;
   pass->has_dependencies = pCreateInfo->dependencyCount != 0U;
   pass->max_samples = VK_SAMPLE_COUNT_1_BIT;
   pass->has_clear_load_op = false;

   if (pass->attachment_count > 0U) {
      pass->attachment_formats =
         vk_alloc2(&device->vk.alloc,
                   pAllocator,
                   pass->attachment_count * sizeof(*pass->attachment_formats),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      pass->attachments =
         vk_zalloc2(&device->vk.alloc,
                    pAllocator,
                    pass->attachment_count * sizeof(*pass->attachments),
                    8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pass->attachment_formats || !pass->attachments) {
         vk_free2(&device->vk.alloc, pAllocator, pass->attachment_formats);
         vk_free2(&device->vk.alloc, pAllocator, pass->attachments);
         vk_object_free(&device->vk, pAllocator, pass);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      for (uint32_t i = 0; i < pass->attachment_count; i++) {
         const VkAttachmentDescription2 *desc = &pCreateInfo->pAttachments[i];
         struct pvr_volcanic_render_pass_attachment *att =
            &pass->attachments[i];
         const VkSampleCountFlagBits samples =
            desc->samples ? desc->samples : VK_SAMPLE_COUNT_1_BIT;
         const bool is_ds = vk_format_is_depth_or_stencil(desc->format);

         pass->attachment_formats[i] = desc->format;
         att->format = desc->format;
         att->samples = samples;
         att->load_op = desc->loadOp;
         att->store_op = desc->storeOp;
         att->stencil_load_op = desc->stencilLoadOp;
         att->stencil_store_op = desc->stencilStoreOp;
         att->initial_layout = desc->initialLayout;
         att->final_layout = desc->finalLayout;
         att->is_depth_stencil = is_ds;

         if (samples > pass->max_samples)
            pass->max_samples = samples;
         if (desc->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
             (is_ds && desc->stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)) {
            pass->has_clear_load_op = true;
         }
         if (desc->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
            pass->has_load_load_op = true;
         }
      }
   }

   if (pass->subpass_count > 0U && pCreateInfo->pSubpasses) {
      pass->subpasses =
         vk_zalloc2(&device->vk.alloc,
                    pAllocator,
                    pass->subpass_count * sizeof(*pass->subpasses),
                    8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pass->subpasses) {
         vk_free2(&device->vk.alloc, pAllocator, pass->attachment_formats);
         vk_free2(&device->vk.alloc, pAllocator, pass->attachments);
         vk_object_free(&device->vk, pAllocator, pass);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      for (uint32_t s = 0; s < pass->subpass_count; s++) {
         const VkSubpassDescription2 *sp_desc = &pCreateInfo->pSubpasses[s];
         struct pvr_volcanic_subpass *sp = &pass->subpasses[s];
         const uint32_t ccount = MIN2(sp_desc->colorAttachmentCount,
                                      PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);

         sp->view_mask = sp_desc->viewMask;
         sp->color_attachment_count = ccount;
         for (uint32_t c = 0; c < ccount; c++) {
            sp->color_attachments[c] =
               sp_desc->pColorAttachments
                  ? sp_desc->pColorAttachments[c].attachment
                  : VK_ATTACHMENT_UNUSED;
            sp->color_layouts[c] =
               sp_desc->pColorAttachments
                  ? sp_desc->pColorAttachments[c].layout
                  : VK_IMAGE_LAYOUT_UNDEFINED;
            if (sp->color_attachments[c] != VK_ATTACHMENT_UNUSED)
               pass->attachments[sp->color_attachments[c]].last_subpass = s;
            sp->resolve_attachments[c] = sp_desc->pResolveAttachments
                                            ? sp_desc->pResolveAttachments[c].attachment
                                            : VK_ATTACHMENT_UNUSED;
         }
         sp->depth_stencil_attachment =
            sp_desc->pDepthStencilAttachment
               ? sp_desc->pDepthStencilAttachment->attachment
               : VK_ATTACHMENT_UNUSED;
         sp->ds_layout =
            sp_desc->pDepthStencilAttachment
               ? sp_desc->pDepthStencilAttachment->layout
               : VK_IMAGE_LAYOUT_UNDEFINED;
         if (sp->depth_stencil_attachment != VK_ATTACHMENT_UNUSED)
            pass->attachments[sp->depth_stencil_attachment].last_subpass = s;

         const VkSubpassDescriptionDepthStencilResolve *resolve =
            vk_find_struct_const(sp_desc->pNext, SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE);
         if (resolve && resolve->pDepthStencilResolveAttachment &&
             resolve->pDepthStencilResolveAttachment->attachment != VK_ATTACHMENT_UNUSED &&
             sp->depth_stencil_attachment != VK_ATTACHMENT_UNUSED) {
            const VkFormat format = pass->attachments[sp->depth_stencil_attachment].format;
            sp->ds_resolve_attachment = resolve->pDepthStencilResolveAttachment->attachment;
            sp->depth_mode = resolve->depthResolveMode;
            sp->stencil_mode = resolve->stencilResolveMode;
            if (vk_format_has_depth(format) && sp->depth_mode != VK_RESOLVE_MODE_NONE)
               sp->ds_resolve_aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
            if (vk_format_has_stencil(format) && sp->stencil_mode != VK_RESOLVE_MODE_NONE)
               sp->ds_resolve_aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
            if (sp->ds_resolve_aspects)
               pass->attachments[sp->ds_resolve_attachment].last_subpass = s;
         }

         /* Input reads use texture memory in a separate hardware render.
          * Keep their producers live even with a DONT_CARE final store.
          */
         sp->input_attachment_count = sp_desc->inputAttachmentCount;
         for (uint32_t i = 0; i < sp->input_attachment_count; i++) {
            const uint32_t index = sp_desc->pInputAttachments[i].attachment;
            if (i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
               sp->input_attachments[i] = index;
            if (index != VK_ATTACHMENT_UNUSED)
               pass->attachments[index].last_subpass = s;
         }
         for (uint32_t c = 0; c < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; c++) {
            sp->color_to_union_slot[c] = (int8_t)c;
            sp->input_to_union_slot[c] = -1;
         }
         sp->union_color_attachment_count = 0U;
         sp->has_onchip_ia_merge = false;
         sp->merges_with_prev = false;
      }

      /* Determine which consecutive subpasses can merge into the same
       * Volcanic on-chip TBDR hardware render pass without splitting into a
       * separate 3D kick + DRAM PBE/ZLS round-trip.
       */
      uint32_t group_start = 0U;
      uint32_t group_union_count =
         MIN2(pass->subpasses[0].color_attachment_count,
              PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
      uint32_t group_union_atts[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
      for (uint32_t c = 0U; c < group_union_count; c++)
         group_union_atts[c] = pass->subpasses[0].color_attachments[c];
      bool group_is_ia_merged = false;
      uint32_t group_ds_att = pass->subpasses[0].depth_stencil_attachment;

      for (uint32_t s = 1U; s < pass->subpass_count; s++) {
         struct pvr_volcanic_subpass *sp = &pass->subpasses[s];
         const struct pvr_volcanic_subpass *prev = &pass->subpasses[s - 1U];
         bool can_merge = false;
         bool use_ia_merge = false;
         uint32_t cand_union_count = 0U;
         uint32_t cand_union_atts[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         int8_t cand_in_slot[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
         memset(cand_in_slot, -1, sizeof(cand_in_slot));

         /* A resolve must see precisely the samples at this subpass boundary.
          * The final subpass of a merged chain may carry resolves so
          * end_render_with_resolves runs once from final tile state; a
          * resolve-bearing subpass never merges forward.
          */
         bool prev_has_resolve = prev->ds_resolve_aspects != 0;
         for (uint32_t c = 0U; c < prev->color_attachment_count; c++) {
            if (prev->resolve_attachments[c] != VK_ATTACHMENT_UNUSED) {
               prev_has_resolve = true;
               break;
            }
         }

         const bool ds_ok =
            sp->depth_stencil_attachment == group_ds_att ||
            (sp->depth_stencil_attachment == VK_ATTACHMENT_UNUSED &&
             sp->ds_resolve_aspects == 0U) ||
            group_ds_att == VK_ATTACHMENT_UNUSED;

         if (!prev_has_resolve &&
             sp->view_mask == prev->view_mask &&
             ds_ok) {
            bool same_colors =
               sp->color_attachment_count == prev->color_attachment_count;
            if (same_colors) {
               for (uint32_t c = 0U; c < sp->color_attachment_count; c++) {
                  if (sp->color_attachments[c] != prev->color_attachments[c]) {
                     same_colors = false;
                     break;
                  }
               }
            }

            const bool try_ia_merge =
               sp->input_attachment_count > 0U || group_is_ia_merged;
            if (!try_ia_merge && same_colors) {
               bool deps_mergeable = true;
               for (uint32_t d = 0U; d < pCreateInfo->dependencyCount; d++) {
                  const VkSubpassDependency2 *dep = &pCreateInfo->pDependencies[d];
                  if (dep->dstSubpass != s || dep->srcSubpass == VK_SUBPASS_EXTERNAL ||
                      dep->srcSubpass >= s)
                     continue;
                  const VkMemoryBarrier2 *mb =
                     vk_find_struct_const(dep->pNext, MEMORY_BARRIER_2);
                  const VkPipelineStageFlags2 src =
                     mb ? mb->srcStageMask : (VkPipelineStageFlags2)dep->srcStageMask;
                  const VkPipelineStageFlags2 dst =
                     mb ? mb->dstStageMask : (VkPipelineStageFlags2)dep->dstStageMask;
                  const VkAccessFlags2 dst_acc =
                     mb ? mb->dstAccessMask : (VkAccessFlags2)dep->dstAccessMask;
                  const VkPipelineStageFlags2 tile_stages =
                     VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                     VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
                  const VkAccessFlags2 tile_acc =
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                  if ((src & ~tile_stages) != 0ULL ||
                      (dst & ~tile_stages) != 0ULL ||
                      (dst_acc & ~tile_acc) != 0ULL) {
                     deps_mergeable = false;
                     break;
                  }
               }
               can_merge = deps_mergeable;
            } else if (try_ia_merge &&
                       pass->max_samples == VK_SAMPLE_COUNT_1_BIT &&
                       sp->input_attachment_count <= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS &&
                       s <= 32U) {
               /* Tile-local on-chip PIXOUT input-attachment merge (v1):
                * MSAA=1, color-only input attachments produced in this group,
                * BY_REGION tile-local dependencies, union fits in on-chip PIXOUT
                * with zero tile buffer spill.
                */
               bool ia_ok = true;
               cand_union_count = 0U;
               for (uint32_t u = 0U; u < group_union_count; u++) {
                  if (group_union_atts[u] == VK_ATTACHMENT_UNUSED)
                     continue;
                  bool dup = false;
                  for (uint32_t k = 0U; k < cand_union_count; k++) {
                     if (cand_union_atts[k] == group_union_atts[u]) {
                        dup = true;
                        break;
                     }
                  }
                  if (!dup)
                     cand_union_atts[cand_union_count++] = group_union_atts[u];
               }

               uint32_t required_src_mask = 0U;
               for (uint32_t i = 0U; i < sp->input_attachment_count; i++) {
                  const uint32_t idx = sp->input_attachments[i];
                  if (idx == VK_ATTACHMENT_UNUSED)
                     continue;
                  if (idx >= pass->attachment_count ||
                      idx == sp->depth_stencil_attachment ||
                      idx == group_ds_att ||
                      vk_format_is_depth_or_stencil(pass->attachments[idx].format)) {
                     ia_ok = false;
                     break;
                  }
                  int8_t found_u = -1;
                  for (uint32_t u = 0U; u < cand_union_count; u++) {
                     if (cand_union_atts[u] == idx) {
                        found_u = (int8_t)u;
                        break;
                     }
                  }
                  if (found_u < 0) {
                     ia_ok = false;
                     break;
                  }
                  cand_in_slot[i] = found_u;
                  int32_t prod = -1;
                  for (uint32_t p = s; p > group_start; p--) {
                     const struct pvr_volcanic_subpass *psp = &pass->subpasses[p - 1U];
                     for (uint32_t c = 0U; c < psp->color_attachment_count; c++) {
                        if (psp->color_attachments[c] == idx) {
                           prod = (int32_t)(p - 1U);
                           break;
                        }
                     }
                     if (prod >= 0)
                        break;
                  }
                  if (prod < 0) {
                     ia_ok = false;
                     break;
                  }
                  required_src_mask |= BITFIELD_BIT((uint32_t)prod);
               }

               if (ia_ok) {
                  for (uint32_t c = 0U; c < sp->color_attachment_count; c++) {
                     const uint32_t idx = sp->color_attachments[c];
                     if (idx == VK_ATTACHMENT_UNUSED)
                        continue;
                     bool dup = false;
                     for (uint32_t u = 0U; u < cand_union_count; u++) {
                        if (cand_union_atts[u] == idx) {
                           dup = true;
                           break;
                        }
                     }
                     if (!dup) {
                        if (cand_union_count >= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS) {
                           ia_ok = false;
                           break;
                        }
                        cand_union_atts[cand_union_count++] = idx;
                     }
                  }
               }

               if (ia_ok) {
                  VkFormat union_fmts[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0 };
                  for (uint32_t u = 0U; u < cand_union_count; u++)
                     union_fmts[u] = pass->attachments[cand_union_atts[u]].format;
                  struct pvr_volcanic_mrt_layout mrt;
                  pvr_volcanic_alloc_mrt_layout(&device->pdevice->dev_info,
                                                union_fmts,
                                                cand_union_count,
                                                &mrt);
                  if (mrt.num_tile_buffers > 0U)
                     ia_ok = false;
               }

               if (ia_ok) {
                  const VkPipelineStageFlags2 tile_stages =
                     VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                     VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
                  const VkAccessFlags2 tile_src_acc =
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                  const VkAccessFlags2 tile_dst_acc =
                     tile_src_acc | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
                  uint32_t covered_src_mask = 0U;
                  for (uint32_t d = 0U; d < pCreateInfo->dependencyCount; d++) {
                     const VkSubpassDependency2 *dep = &pCreateInfo->pDependencies[d];
                     if (dep->dstSubpass != s || dep->srcSubpass == VK_SUBPASS_EXTERNAL ||
                         dep->srcSubpass >= s)
                        continue;
                     const VkMemoryBarrier2 *mb =
                        vk_find_struct_const(dep->pNext, MEMORY_BARRIER_2);
                     const VkPipelineStageFlags2 src =
                        mb ? mb->srcStageMask : (VkPipelineStageFlags2)dep->srcStageMask;
                     const VkPipelineStageFlags2 dst =
                        mb ? mb->dstStageMask : (VkPipelineStageFlags2)dep->dstStageMask;
                     const VkAccessFlags2 src_acc =
                        mb ? mb->srcAccessMask : (VkAccessFlags2)dep->srcAccessMask;
                     const VkAccessFlags2 dst_acc =
                        mb ? mb->dstAccessMask : (VkAccessFlags2)dep->dstAccessMask;
                     if (!(dep->dependencyFlags & VK_DEPENDENCY_BY_REGION_BIT) ||
                         (src & ~tile_stages) != 0ULL ||
                         (dst & ~tile_stages) != 0ULL ||
                         (src_acc & ~tile_src_acc) != 0ULL ||
                         (dst_acc & ~tile_dst_acc) != 0ULL) {
                        ia_ok = false;
                        break;
                     }
                     covered_src_mask |= BITFIELD_BIT(dep->srcSubpass);
                  }
                  if ((required_src_mask & ~covered_src_mask) != 0U)
                     ia_ok = false;
               }

               if (ia_ok) {
                  can_merge = true;
                  use_ia_merge = true;
               }
            }
         }

         if (can_merge) {
            sp->merges_with_prev = true;
            if (group_ds_att == VK_ATTACHMENT_UNUSED &&
                sp->depth_stencil_attachment != VK_ATTACHMENT_UNUSED)
               group_ds_att = sp->depth_stencil_attachment;
            if (use_ia_merge) {
               group_is_ia_merged = true;
               group_union_count = cand_union_count;
               memcpy(group_union_atts, cand_union_atts,
                      cand_union_count * sizeof(cand_union_atts[0]));
               memcpy(sp->input_to_union_slot, cand_in_slot,
                      sizeof(cand_in_slot));
               for (uint32_t g = group_start; g <= s; g++) {
                  struct pvr_volcanic_subpass *gsp = &pass->subpasses[g];
                  gsp->has_onchip_ia_merge = true;
                  gsp->union_color_attachment_count = group_union_count;
                  memcpy(gsp->union_color_attachments, group_union_atts,
                         group_union_count * sizeof(group_union_atts[0]));
                  for (uint32_t c = 0U; c < gsp->color_attachment_count; c++) {
                     const uint32_t idx = gsp->color_attachments[c];
                     gsp->color_to_union_slot[c] = -1;
                     if (idx == VK_ATTACHMENT_UNUSED)
                        continue;
                     for (uint32_t u = 0U; u < group_union_count; u++) {
                        if (group_union_atts[u] == idx) {
                           gsp->color_to_union_slot[c] = (int8_t)u;
                           break;
                        }
                     }
                  }
               }
            }
         } else {
            group_start = s;
            group_is_ia_merged = false;
            group_ds_att = sp->depth_stencil_attachment;
            group_union_count = MIN2(sp->color_attachment_count,
                                     PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
            for (uint32_t c = 0U; c < group_union_count; c++)
               group_union_atts[c] = sp->color_attachments[c];
         }
      }
   }

   for (uint32_t d = 0U; d < pCreateInfo->dependencyCount; d++) {
      const VkSubpassDependency2 *dep = &pCreateInfo->pDependencies[d];
      if (dep->srcSubpass == dep->dstSubpass)
         continue;
      const VkMemoryBarrier2 *mb =
         vk_find_struct_const(dep->pNext, MEMORY_BARRIER_2);
      const VkPipelineStageFlags2 src =
         mb ? mb->srcStageMask : (VkPipelineStageFlags2)dep->srcStageMask;
      const VkPipelineStageFlags2 dst =
         mb ? mb->dstStageMask : (VkPipelineStageFlags2)dep->dstStageMask;
      const VkAccessFlags2 src_acc =
         mb ? mb->srcAccessMask : (VkAccessFlags2)dep->srcAccessMask;
      const VkAccessFlags2 dst_acc =
         mb ? mb->dstAccessMask : (VkAccessFlags2)dep->dstAccessMask;
      const bool dep_absorbable =
         !(dep->dependencyFlags &
           ~(VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_VIEW_LOCAL_BIT)) &&
         pvr_volcanic_deferred_render_scope_ok(src, src_acc, dst, dst_acc);
      const uint8_t geom_dep = pvr_volcanic_geom_dependency(src, dst, dst_acc);
      const bool attachment_only =
         dep->dstSubpass != VK_SUBPASS_EXTERNAL &&
         dst_acc != 0ULL &&
         (dst_acc & ~PVR_VOLCANIC_ATTACHMENT_ONLY_ACCESS) == 0ULL &&
         pvr_volcanic_stages_are_graphics_only(dst);
      const bool dep_lanes_geom_safe =
         !(geom_dep & (PVR_VOLCANIC_GEOM_DEP_WAIT |
                       PVR_VOLCANIC_GEOM_DEP_CHAIN)) &&
         (!(geom_dep & PVR_VOLCANIC_GEOM_DEP_CHECK) ||
          attachment_only ||
          dep->dstSubpass == VK_SUBPASS_EXTERNAL);
      const uint8_t dep_lanes = pvr_volcanic_dependency_lanes(src, dst);
      if (dep->srcSubpass == VK_SUBPASS_EXTERNAL) {
         pass->has_unabsorbable_ext_before |= !dep_absorbable;
         pvr_volcanic_add_wait_lanes(&pass->lanes_before,
                                     &pass->lanes_before_geom_safe,
                                     dep_lanes,
                                     dep_lanes_geom_safe);
         pass->da_before_src_stage |= src;
         pass->da_before_dst_stage |= dst;
         pass->da_before_src_access |= src_acc;
         pass->da_before_dst_access |= dst_acc;
      } else if (dep->dstSubpass == VK_SUBPASS_EXTERNAL) {
         pass->has_unabsorbable_ext_after |= !dep_absorbable;
         pvr_volcanic_add_wait_lanes(&pass->lanes_after,
                                     &pass->lanes_after_geom_safe,
                                     dep_lanes,
                                     dep_lanes_geom_safe);
         pass->da_after_src_stage |= src;
         pass->da_after_dst_stage |= dst;
         pass->da_after_src_access |= src_acc;
         pass->da_after_dst_access |= dst_acc;
      }

      if (geom_dep & PVR_VOLCANIC_GEOM_DEP_CHAIN) {
         pass->geom_chain_dep = true;
      } else if (dep->dstSubpass == VK_SUBPASS_EXTERNAL) {
         /* An outgoing dependency orders the next kick, not this pass's
          * geometry. A pass can have both incoming and outgoing edges.
          */
         if (geom_dep & PVR_VOLCANIC_GEOM_DEP_CHECK)
            pass->external_geom_hazard_check = true;
         if (geom_dep & PVR_VOLCANIC_GEOM_DEP_WAIT)
            pass->external_geom_wait_frag = true;
      } else if (geom_dep && !attachment_only) {
         pass->geom_wait_frag = true;
      }
   }

   if (pass->subpass_count >= 1U &&
       pass->max_samples <= VK_SAMPLE_COUNT_1_BIT &&
       !pass->has_unabsorbable_ext_after &&
       !pass->lanes_after &&
       !pass->external_geom_wait_frag &&
       !pass->external_geom_hazard_check &&
       !pass->geom_chain_dep &&
       pCreateInfo->pSubpasses) {
      const struct pvr_volcanic_subpass *sp0 = &pass->subpasses[0];
      bool ok = sp0->view_mask == 0U &&
                sp0->input_attachment_count == 0U &&
                sp0->ds_resolve_aspects == 0U &&
                !sp0->has_onchip_ia_merge &&
                pCreateInfo->pSubpasses[0].colorAttachmentCount <=
                   PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS;
      for (uint32_t s = 1U; s < pass->subpass_count && ok; s++) {
         const struct pvr_volcanic_subpass *sp = &pass->subpasses[s];
         if (!sp->merges_with_prev ||
             sp->view_mask != 0U ||
             sp->input_attachment_count != 0U ||
             sp->ds_resolve_aspects != 0U ||
             sp->has_onchip_ia_merge ||
             pCreateInfo->pSubpasses[s].colorAttachmentCount >
                PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS ||
             sp->color_attachment_count != sp0->color_attachment_count ||
             (sp->depth_stencil_attachment != sp0->depth_stencil_attachment &&
              sp->depth_stencil_attachment != VK_ATTACHMENT_UNUSED)) {
            ok = false;
            break;
         }
         for (uint32_t c = 0U; c < sp->color_attachment_count; c++) {
            if (sp->color_attachments[c] != sp0->color_attachments[c] ||
                sp->resolve_attachments[c] != VK_ATTACHMENT_UNUSED ||
                (sp->color_attachments[c] != VK_ATTACHMENT_UNUSED &&
                 !pvr_volcanic_color_layout_is_compatible(sp->color_layouts[c]))) {
               ok = false;
               break;
            }
         }
         if (ok && sp->depth_stencil_attachment != VK_ATTACHMENT_UNUSED &&
             !pvr_volcanic_ds_att_layout_is_compatible(sp->ds_layout))
            ok = false;
      }
      for (uint32_t c = 0U; c < sp0->color_attachment_count && ok; c++) {
         if (sp0->resolve_attachments[c] != VK_ATTACHMENT_UNUSED) {
            ok = false;
            break;
         }
         const uint32_t idx = sp0->color_attachments[c];
         if (idx == VK_ATTACHMENT_UNUSED)
            continue;
         if (idx >= pass->attachment_count ||
             !pvr_volcanic_color_layout_is_compatible(sp0->color_layouts[c]) ||
             !pvr_volcanic_color_layout_is_compatible(
                pass->attachments[idx].final_layout))
            ok = false;
      }
      if (ok && sp0->depth_stencil_attachment != VK_ATTACHMENT_UNUSED) {
         const uint32_t ds_idx = sp0->depth_stencil_attachment;
         if (ds_idx >= pass->attachment_count ||
             !pvr_volcanic_ds_att_layout_is_compatible(sp0->ds_layout) ||
             !pvr_volcanic_ds_att_layout_is_compatible(
                pass->attachments[ds_idx].final_layout))
            ok = false;
      }
      pass->can_defer_end = ok;
   }

   *pRenderPass = pvr_volcanic_render_pass_to_handle(pass);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(DestroyRenderPass)(VkDevice _device,
                                     VkRenderPass _pass,
                                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, _pass);

   if (!pass)
      return;

   vk_free2(&device->vk.alloc, pAllocator, pass->subpasses);
   vk_free2(&device->vk.alloc, pAllocator, pass->attachments);
   vk_free2(&device->vk.alloc, pAllocator, pass->attachment_formats);
   vk_object_free(&device->vk, pAllocator, pass);
}

void PVR_PER_ARCH(GetRenderAreaGranularity)(VkDevice _device,
                                            VkRenderPass renderPass,
                                            VkExtent2D *pGranularity)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;

   (void)renderPass;

   /* Multi-BVNC Volcanic tile granularity (32x32 on DXT-48-1536). */
   pGranularity->width =
      PVR_GET_FEATURE_VALUE(dev_info, tile_size_x, VOLCANIC_TILE_SIZE_X);
   pGranularity->height =
      PVR_GET_FEATURE_VALUE(dev_info, tile_size_y, VOLCANIC_TILE_SIZE_Y);
}

VkResult PVR_PER_ARCH(CreateFramebuffer)(
   VkDevice _device,
   const VkFramebufferCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkFramebuffer *pFramebuffer)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, pCreateInfo->renderPass);
   struct pvr_volcanic_framebuffer *fb;

   fb = vk_object_zalloc(&device->vk,
                         pAllocator,
                         sizeof(*fb),
                         VK_OBJECT_TYPE_FRAMEBUFFER);
   if (!fb)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   fb->width = pCreateInfo->width;
   fb->height = pCreateInfo->height;
   fb->layers = pCreateInfo->layers;
   fb->samples = pass ? pass->max_samples : VK_SAMPLE_COUNT_1_BIT;
   fb->has_depth_stencil = false;
   fb->attachment_count = pCreateInfo->attachmentCount;
   fb->rt_dataset = NULL;

   if (fb->attachment_count > 0U && pCreateInfo->pAttachments) {
      fb->attachments =
         vk_alloc2(&device->vk.alloc,
                   pAllocator,
                   fb->attachment_count * sizeof(*fb->attachments),
                   8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!fb->attachments) {
         vk_object_free(&device->vk, pAllocator, fb);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      for (uint32_t i = 0; i < fb->attachment_count; i++) {
         struct pvr_image_view *iview =
            pvr_image_view_from_handle(pCreateInfo->pAttachments[i]);
         fb->attachments[i] = iview;

         if (iview) {
            const struct pvr_image *img = pvr_image_view_get_image(iview);
            if (img) {
               if (img->vk.samples > fb->samples)
                  fb->samples = img->vk.samples;
               if (vk_format_is_depth_or_stencil(img->vk.format))
                  fb->has_depth_stencil = true;
            }
         }
      }
   }

   if (fb->width > 0U && fb->height > 0U) {
      VkResult rt_res = pvr_volcanic_rt_cache_get(
         device,
         fb->width,
         fb->height,
         MAX2((uint32_t)fb->samples, 1U),
         MAX2(fb->layers, 1U),
         &fb->rt_dataset);
      if (rt_res != VK_SUCCESS) {
         vk_free2(&device->vk.alloc, pAllocator, fb->attachments);
         vk_object_free(&device->vk, pAllocator, fb);
         return vk_error(device, rt_res);
      }
   }

   *pFramebuffer = pvr_volcanic_framebuffer_to_handle(fb);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(DestroyFramebuffer)(VkDevice _device,
                                      VkFramebuffer _fb,
                                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_volcanic_framebuffer, fb, _fb);

   if (!fb)
      return;

   pvr_volcanic_render_target_dataset_destroy(fb->rt_dataset);
   vk_free2(&device->vk.alloc, pAllocator, fb->attachments);
   vk_object_free(&device->vk, pAllocator, fb);
}
