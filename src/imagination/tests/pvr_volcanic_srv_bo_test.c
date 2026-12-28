/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pvr_srv.h"
#include "pvr_srv_bo.h"
#include "pvr_srv_bridge.h"
#include "pvr_winsys_helper.h"
#include "vk_alloc.h"

static struct {
   uint64_t last_pmr_flags;
   uint64_t last_map_pages_flags;
   unsigned alloc_calls;
   unsigned free_calls;
   unsigned mmap_calls;
   void *next_pmr;
} g_spy;

static void spy_reset(void)
{
   memset(&g_spy, 0, sizeof(g_spy));
   g_spy.next_pmr = (void *)1ULL;
}

VkResult pvr_srv_alloc_pmr(int fd UNUSED,
                           const struct pvr_srv_abi *abi UNUSED,
                           uint64_t size UNUSED,
                           uint64_t block_size UNUSED,
                           uint32_t phy_blocks UNUSED,
                           uint32_t virt_blocks UNUSED,
                           uint32_t log2_page_size UNUSED,
                           uint64_t flags,
                           uint32_t pid UNUSED,
                           void **const pmr_out)
{
   g_spy.alloc_calls++;
   g_spy.last_pmr_flags = flags;
   *pmr_out = g_spy.next_pmr;
   return VK_SUCCESS;
}

void pvr_srv_free_pmr(int fd UNUSED,
                      const struct pvr_srv_abi *abi UNUSED,
                      void *pmr UNUSED)
{
   g_spy.free_calls++;
}

VkResult pvr_srv_physmem_import_dmabuf(int fd UNUSED,
                                       const struct pvr_srv_abi *abi UNUSED,
                                       int buffer_fd UNUSED,
                                       uint64_t flags,
                                       void **const pmr_out,
                                       uint64_t *const size_out,
                                       uint64_t *const align_out)
{
   g_spy.last_pmr_flags = flags;
   *pmr_out = (void *)0xfeed0002ULL;
   *size_out = 4096U;
   *align_out = 4096U;
   return VK_SUCCESS;
}

VkResult pvr_srv_physmem_export_dmabuf(int fd UNUSED,
                                       const struct pvr_srv_abi *abi UNUSED,
                                       void *pmr UNUSED,
                                       int *const fd_out)
{
   *fd_out = -1;
   return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VkResult pvr_srv_int_reserve_addr(int fd UNUSED,
                                  const struct pvr_srv_abi *abi UNUSED,
                                  void *server_heap UNUSED,
                                  pvr_dev_addr_t dev_addr UNUSED,
                                  uint64_t size UNUSED,
                                  void **const reservation_out)
{
   *reservation_out = (void *)0x1111ULL;
   return VK_SUCCESS;
}

void pvr_srv_int_unreserve_addr(int fd UNUSED,
                                const struct pvr_srv_abi *abi UNUSED,
                                void *reservation UNUSED)
{
}

VkResult pvr_srv_int_map_pmr(int fd UNUSED,
                             const struct pvr_srv_abi *abi UNUSED,
                             void *server_heap UNUSED,
                             void *reservation UNUSED,
                             void *pmr UNUSED,
                             uint64_t flags UNUSED,
                             void **const mapping_out)
{
   *mapping_out = (void *)0x2222ULL;
   return VK_SUCCESS;
}

void pvr_srv_int_unmap_pmr(int fd UNUSED,
                           const struct pvr_srv_abi *abi UNUSED,
                           void *mapping UNUSED)
{
}

VkResult pvr_srv_int_map_pages(int fd UNUSED,
                               const struct pvr_srv_abi *abi UNUSED,
                               void *reservation UNUSED,
                               void *pmr UNUSED,
                               uint32_t page_count UNUSED,
                               uint32_t page_offset UNUSED,
                               uint64_t flags,
                               pvr_dev_addr_t dev_addr UNUSED)
{
   g_spy.last_map_pages_flags = flags;
   return VK_SUCCESS;
}

void pvr_srv_int_unmap_pages(int fd UNUSED,
                             const struct pvr_srv_abi *abi UNUSED,
                             void *reservation UNUSED,
                             pvr_dev_addr_t dev_addr UNUSED,
                             uint32_t page_count UNUSED)
{
}

VkResult pvr_winsys_helper_display_buffer_create(struct pvr_winsys *ws UNUSED,
                                                 uint64_t size UNUSED,
                                                 uint32_t *const handle_out)
{
   *handle_out = 1U;
   return VK_SUCCESS;
}

VkResult pvr_winsys_helper_display_buffer_destroy(struct pvr_winsys *ws UNUSED,
                                                  uint32_t handle UNUSED)
{
   return VK_SUCCESS;
}

VkResult pvr_winsys_helper_heap_alloc(struct pvr_winsys_heap *heap UNUSED,
                                      uint64_t size,
                                      uint64_t alignment UNUSED,
                                      struct pvr_winsys_vma *const vma)
{
   vma->dev_addr = PVR_DEV_ADDR(0x10000000ULL);
   vma->heap = heap;
   vma->size = size;
   return VK_SUCCESS;
}

void pvr_winsys_helper_heap_free(struct pvr_winsys_vma *const vma UNUSED)
{
}

static void init_ws(struct pvr_srv_winsys *srv_ws,
                    struct pvr_srv_abi *abi,
                    bool is_ddk25_plus,
                    int render_fd)
{
   memset(srv_ws, 0, sizeof(*srv_ws));
   memset(abi, 0, sizeof(*abi));
   abi->is_ddk25_plus = is_ddk25_plus;
   abi->ddk_major = is_ddk25_plus ? 26U : 24U;
   srv_ws->abi = abi;
   srv_ws->base.alloc = vk_default_allocator();
   srv_ws->base.render_fd = render_fd;
   srv_ws->base.page_size = 4096U;
   srv_ws->base.log2_page_size = 12U;
   srv_ws->general_heap.base.ws = &srv_ws->base;
   srv_ws->general_heap.base.page_size = 4096U;
   srv_ws->general_heap.base.size = 1ULL << 34;
}

int main(void)
{
   struct pvr_srv_winsys srv_ws;
   struct pvr_srv_abi abi;
   FILE *render_file = tmpfile();
   assert(render_file && ftruncate(fileno(render_file), 4096 + 65536) == 0);
   int render_fd = fileno(render_file);

   /* 1. DDK25+ DEVICE_LOCAL-only (no CPU_ACCESS) enables GPU SLC caching and blocks map. */
   spy_reset();
   init_ws(&srv_ws, &abi, true, render_fd);
   struct pvr_winsys_bo *dl_bo = NULL;
   assert(pvr_srv_winsys_buffer_create(&srv_ws.base, 65536U, 4096U,
                                       PVR_WINSYS_BO_TYPE_GPU, 0U,
                                       &dl_bo) == VK_SUCCESS);
   assert(!dl_bo->cpu_accessible);
   assert((g_spy.last_pmr_flags & PVR_SRV_MEMALLOCFLAG_GPU_CACHE_MODE_MASK) ==
          PVR_SRV_MEMALLOCFLAG_GPU_CACHE_INCOHERENT);
   assert((g_spy.last_pmr_flags & (PVR_SRV_MEMALLOCFLAG_CPU_READABLE |
                                   PVR_SRV_MEMALLOCFLAG_CPU_WRITEABLE)) == 0ULL);
   assert(pvr_srv_winsys_buffer_map(dl_bo, NULL) == VK_ERROR_MEMORY_MAP_FAILED);

   struct pvr_winsys_vma *dl_vma = NULL;
   assert(pvr_srv_winsys_heap_alloc(&srv_ws.general_heap.base, 65536U, 4096U, &dl_vma) ==
          VK_SUCCESS);
   assert(pvr_srv_winsys_vma_map(dl_vma, dl_bo, 0U, 65536U, NULL) == VK_SUCCESS);
   assert((g_spy.last_map_pages_flags & PVR_SRV_MEMALLOCFLAG_GPU_CACHE_MODE_MASK) ==
          PVR_SRV_MEMALLOCFLAG_GPU_CACHE_INCOHERENT);
   pvr_srv_winsys_vma_unmap(dl_vma);
   pvr_srv_winsys_heap_free(dl_vma);
   pvr_srv_winsys_buffer_destroy(dl_bo);
   assert(g_spy.free_calls == 1U);

   /* 2. DDK25+ non-imported HOST_VISIBLE (CPU_ACCESS) sets CPU_READABLE|WRITEABLE,
    * CPU_CACHE_COHERENT, and GPU_CACHE_COHERENT.
    */
   spy_reset();
   init_ws(&srv_ws, &abi, true, render_fd);
   struct pvr_winsys_bo *hv_bo = NULL;
   assert(pvr_srv_winsys_buffer_create(&srv_ws.base, 65536U, 4096U,
                                       PVR_WINSYS_BO_TYPE_GPU,
                                       PVR_WINSYS_BO_FLAG_CPU_ACCESS,
                                       &hv_bo) == VK_SUCCESS);
   assert(hv_bo->cpu_accessible);
   assert((g_spy.last_pmr_flags & PVR_SRV_MEMALLOCFLAG_CPU_CACHE_MODE_MASK) ==
          PVR_SRV_MEMALLOCFLAG_CPU_CACHE_COHERENT);
   assert((g_spy.last_pmr_flags & PVR_SRV_MEMALLOCFLAG_GPU_CACHE_MODE_MASK) ==
          PVR_SRV_MEMALLOCFLAG_GPU_CACHE_COHERENT);
   assert((g_spy.last_pmr_flags & (PVR_SRV_MEMALLOCFLAG_CPU_READABLE |
                                   PVR_SRV_MEMALLOCFLAG_CPU_WRITEABLE)) ==
          (PVR_SRV_MEMALLOCFLAG_CPU_READABLE | PVR_SRV_MEMALLOCFLAG_CPU_WRITEABLE));
   assert(pvr_srv_winsys_buffer_map(hv_bo, NULL) == VK_SUCCESS);
   assert(hv_bo->map != NULL);
   assert(pvr_srv_winsys_buffer_unmap(hv_bo, false) == VK_SUCCESS);
   pvr_srv_winsys_buffer_destroy(hv_bo);
   assert(g_spy.free_calls == 1U);

   /* 3. Pre-DDK25 CPU_ACCESS retains GPU_CACHE_INCOHERENT. */
   spy_reset();
   init_ws(&srv_ws, &abi, false, render_fd);
   struct pvr_winsys_bo *legacy_bo = NULL;
   assert(pvr_srv_winsys_buffer_create(&srv_ws.base, 4096U, 4096U,
                                       PVR_WINSYS_BO_TYPE_GPU,
                                       PVR_WINSYS_BO_FLAG_CPU_ACCESS,
                                       &legacy_bo) == VK_SUCCESS);
   assert(legacy_bo->cpu_accessible);
   assert((g_spy.last_pmr_flags & PVR_SRV_MEMALLOCFLAG_GPU_CACHE_MODE_MASK) ==
          PVR_SRV_MEMALLOCFLAG_GPU_CACHE_INCOHERENT);
   pvr_srv_winsys_buffer_destroy(legacy_bo);
   assert(g_spy.alloc_calls == 1U && g_spy.free_calls == 1U);

   /* 4. DDK25+ explicit GPU_UNCACHED on DEVICE_LOCAL-only BO still forces uncached
    * while blocking CPU map; alloc/free balance stays 1:1.
    */
   spy_reset();
   init_ws(&srv_ws, &abi, true, render_fd);
   struct pvr_winsys_bo *dl_uncached = NULL;
   assert(pvr_srv_winsys_buffer_create(&srv_ws.base, 8192U, 4096U,
                                       PVR_WINSYS_BO_TYPE_GPU,
                                       PVR_WINSYS_BO_FLAG_GPU_UNCACHED,
                                       &dl_uncached) == VK_SUCCESS);
   assert(!dl_uncached->cpu_accessible);
   assert((g_spy.last_pmr_flags & PVR_SRV_MEMALLOCFLAG_GPU_CACHE_MODE_MASK) ==
          PVR_SRV_MEMALLOCFLAG_GPU_UNCACHED);
   assert((g_spy.last_pmr_flags & (PVR_SRV_MEMALLOCFLAG_CPU_READABLE |
                                   PVR_SRV_MEMALLOCFLAG_CPU_WRITEABLE)) == 0ULL);
   assert(pvr_srv_winsys_buffer_map(dl_uncached, NULL) == VK_ERROR_MEMORY_MAP_FAILED);
   pvr_srv_winsys_buffer_destroy(dl_uncached);
   assert(g_spy.alloc_calls == 1U && g_spy.free_calls == 1U);
   fclose(render_file);

   printf("PASS: pvr_volcanic_srv_bo (DEVICE_LOCAL GPU_CACHE_INCOHERENT vs CPU_ACCESS)\n");
   return 0;
}
