/*
 * Copyright © 2026 FreeSilicon.org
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
 * following disclaimer.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "pvr_srv.h"
#include "pvr_srv_bo.h"
#include "pvr_srv_bridge.h"
#include "pvr_winsys_helper.h"
#include "vk_alloc.h"

#define GPU_CACHE_MODE_MASK (3ULL << 8U)

static struct {
   uint64_t last_import_flags;
   uint64_t last_alloc_flags;
   uint64_t last_map_pmr_flags;
   unsigned import_calls;
   unsigned alloc_calls;
   unsigned map_pmr_calls;
   unsigned free_calls;
} g_spy;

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
   g_spy.last_alloc_flags = flags;
   *pmr_out = (void *)0x1001ULL;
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
   g_spy.import_calls++;
   g_spy.last_import_flags = flags;
   *pmr_out = (void *)0x2002ULL;
   *size_out = 8192U;
   *align_out = 4096U;
   return VK_SUCCESS;
}

VkResult pvr_srv_physmem_export_dmabuf(int fd UNUSED,
                                       const struct pvr_srv_abi *abi UNUSED,
                                       void *pmr UNUSED,
                                       int *const fd_out UNUSED)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VkResult pvr_srv_int_reserve_addr(int fd UNUSED,
                                  const struct pvr_srv_abi *abi UNUSED,
                                  void *server_heap UNUSED,
                                  pvr_dev_addr_t addr UNUSED,
                                  uint64_t size UNUSED,
                                  void **const reservation_out)
{
   *reservation_out = (void *)0x3003ULL;
   return VK_SUCCESS;
}

void pvr_srv_int_unreserve_addr(int fd UNUSED,
                                const struct pvr_srv_abi *abi UNUSED,
                                void *reservation UNUSED)
{
}

VkResult pvr_srv_int_map_pages(int fd UNUSED,
                               const struct pvr_srv_abi *abi UNUSED,
                               void *reservation UNUSED,
                               void *pmr UNUSED,
                               uint32_t page_count UNUSED,
                               uint32_t page_offset UNUSED,
                               uint64_t flags,
                               pvr_dev_addr_t addr UNUSED)
{
   g_spy.map_pmr_calls++;
   g_spy.last_map_pmr_flags = flags;
   return VK_SUCCESS;
}

void pvr_srv_int_unmap_pages(int fd UNUSED,
                             const struct pvr_srv_abi *abi UNUSED,
                             void *reservation UNUSED,
                             pvr_dev_addr_t dev_addr UNUSED,
                             uint32_t page_count UNUSED)
{
}

VkResult pvr_srv_int_map_pmr(int fd UNUSED,
                             const struct pvr_srv_abi *abi UNUSED,
                             void *server_heap UNUSED,
                             void *reservation UNUSED,
                             void *pmr UNUSED,
                             uint64_t flags,
                             void **const mapping_out)
{
   g_spy.map_pmr_calls++;
   g_spy.last_map_pmr_flags = flags;
   *mapping_out = (void *)0x4004ULL;
   return VK_SUCCESS;
}

void pvr_srv_int_unmap_pmr(int fd UNUSED,
                           const struct pvr_srv_abi *abi UNUSED,
                           void *mapping UNUSED)
{
}

VkResult pvr_winsys_helper_display_buffer_create(struct pvr_winsys *ws UNUSED,
                                                 uint64_t size UNUSED,
                                                 uint32_t *const handle_out UNUSED)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VkResult pvr_winsys_helper_display_buffer_destroy(struct pvr_winsys *ws UNUSED,
                                                  uint32_t handle UNUSED)
{
   return VK_SUCCESS;
}

VkResult pvr_winsys_helper_heap_alloc(struct pvr_winsys_heap *const heap UNUSED,
                                      uint64_t size,
                                      uint64_t alignment UNUSED,
                                      struct pvr_winsys_vma *const vma)
{
   vma->heap = heap;
   vma->dev_addr = PVR_DEV_ADDR(0x10000000ULL);
   vma->size = size;
   return VK_SUCCESS;
}

void pvr_winsys_helper_heap_free(struct pvr_winsys_vma *const vma UNUSED)
{
}

static void
check_dmabuf_import_flags(bool is_ddk25_plus, uint64_t expected_gpu_cache_flag)
{
   memset(&g_spy, 0, sizeof(g_spy));

   struct pvr_srv_abi abi = {
      .ddk_major = is_ddk25_plus ? 26U : 24U,
      .is_ddk25_plus = is_ddk25_plus,
   };
   struct pvr_srv_winsys srv_ws = {
      .base = {
         .alloc = vk_default_allocator(),
         .page_size = 4096U,
         .log2_page_size = 12U,
         .render_fd = 42,
         .display_fd = -1,
      },
      .abi = &abi,
      .general_heap = {
         .base = {
            .ws = &srv_ws.base,
            .page_size = 4096U,
            .log2_page_size = 12U,
         },
         .server_heap = (void *)0x5005ULL,
      },
   };

   int fds[2];
   assert(pipe(fds) == 0);
   close(fds[1]);

   struct pvr_winsys_bo *bo = NULL;
   VkResult res = pvr_srv_winsys_buffer_create_from_fd(&srv_ws.base, fds[0], &bo);
   close(fds[0]);
   assert(res == VK_SUCCESS);
   assert(bo != NULL);
   assert(g_spy.import_calls == 1U);
   assert((g_spy.last_import_flags & GPU_CACHE_MODE_MASK) !=
          PVR_SRV_MEMALLOCFLAG_GPU_CACHE_COHERENT);
   assert((g_spy.last_import_flags & GPU_CACHE_MODE_MASK) ==
          expected_gpu_cache_flag);

   struct pvr_winsys_vma *vma = NULL;
   assert(pvr_srv_winsys_heap_alloc(&srv_ws.general_heap.base,
                                    bo->size,
                                    4096U,
                                    &vma) == VK_SUCCESS);
   pvr_dev_addr_t dev_addr = PVR_DEV_ADDR_INVALID;
   assert(pvr_srv_winsys_vma_map(vma, bo, 0U, bo->size, &dev_addr) == VK_SUCCESS);
   assert(g_spy.map_pmr_calls == 1U);
   assert((g_spy.last_map_pmr_flags & GPU_CACHE_MODE_MASK) !=
          PVR_SRV_MEMALLOCFLAG_GPU_CACHE_COHERENT);
   assert((g_spy.last_map_pmr_flags & GPU_CACHE_MODE_MASK) ==
          expected_gpu_cache_flag);

   pvr_srv_winsys_vma_unmap(vma);
   pvr_srv_winsys_heap_free(vma);

   /* Offset VMA mapping of an imported dma-buf must retain the same cache mode. */
   struct pvr_winsys_vma *off_vma = NULL;
   assert(pvr_srv_winsys_heap_alloc(&srv_ws.general_heap.base,
                                    8192U,
                                    4096U,
                                    &off_vma) == VK_SUCCESS);
   g_spy.last_map_pmr_flags = 0ULL;
   assert(pvr_srv_winsys_vma_map(off_vma, bo, 4096U, 4096U, &dev_addr) == VK_SUCCESS);
   assert(g_spy.map_pmr_calls == 2U);
   assert((g_spy.last_map_pmr_flags & GPU_CACHE_MODE_MASK) !=
          PVR_SRV_MEMALLOCFLAG_GPU_CACHE_COHERENT);
   assert((g_spy.last_map_pmr_flags & GPU_CACHE_MODE_MASK) ==
          expected_gpu_cache_flag);
   pvr_srv_winsys_vma_unmap(off_vma);
   pvr_srv_winsys_heap_free(off_vma);

   pvr_srv_winsys_buffer_destroy(bo);
   assert(g_spy.free_calls == 1U);

   /* Regular non-imported CPU-accessible BO allocation uses GPU_CACHE_COHERENT
    * on DDK25+ and GPU_CACHE_INCOHERENT on legacy.
    */
   struct pvr_winsys_bo *cpu_bo = NULL;
   res = pvr_srv_winsys_buffer_create(&srv_ws.base,
                                      4096U,
                                      4096U,
                                      PVR_WINSYS_BO_TYPE_GPU,
                                      PVR_WINSYS_BO_FLAG_CPU_ACCESS,
                                      &cpu_bo);
   assert(res == VK_SUCCESS);
   assert(g_spy.alloc_calls == 1U);
   assert((g_spy.last_alloc_flags & GPU_CACHE_MODE_MASK) ==
          (is_ddk25_plus ? PVR_SRV_MEMALLOCFLAG_GPU_CACHE_COHERENT
                         : PVR_SRV_MEMALLOCFLAG_GPU_CACHE_INCOHERENT));
   pvr_srv_winsys_buffer_destroy(cpu_bo);
   assert(g_spy.free_calls == 2U);

   /* DEVICE_LOCAL-only (!CPU_ACCESS) BO must use cached GPU_CACHE_INCOHERENT on
    * both DDK25+ and legacy, while GPU_UNCACHED forces uncached even on legacy.
    */
   struct pvr_winsys_bo *dl_bo = NULL;
   res = pvr_srv_winsys_buffer_create(&srv_ws.base,
                                      4096U,
                                      4096U,
                                      PVR_WINSYS_BO_TYPE_GPU,
                                      0U,
                                      &dl_bo);
   assert(res == VK_SUCCESS);
   assert(!dl_bo->cpu_accessible);
   assert((g_spy.last_alloc_flags & GPU_CACHE_MODE_MASK) ==
          PVR_SRV_MEMALLOCFLAG_GPU_CACHE_INCOHERENT);
   pvr_srv_winsys_buffer_destroy(dl_bo);
   assert(g_spy.free_calls == 3U);

   struct pvr_winsys_bo *uncached_bo = NULL;
   res = pvr_srv_winsys_buffer_create(&srv_ws.base,
                                      4096U,
                                      4096U,
                                      PVR_WINSYS_BO_TYPE_GPU,
                                      PVR_WINSYS_BO_FLAG_GPU_UNCACHED,
                                      &uncached_bo);
   assert(res == VK_SUCCESS);
   assert((g_spy.last_alloc_flags & GPU_CACHE_MODE_MASK) ==
          PVR_SRV_MEMALLOCFLAG_GPU_UNCACHED);
   pvr_srv_winsys_buffer_destroy(uncached_bo);
   assert(g_spy.free_calls == 4U);
}

int
main(void)
{
   check_dmabuf_import_flags(true, PVR_SRV_MEMALLOCFLAG_GPU_UNCACHED);
   check_dmabuf_import_flags(false, PVR_SRV_MEMALLOCFLAG_GPU_CACHE_INCOHERENT);
   printf("PASS: pvr_volcanic_srv_dmabuf (DDK25+ GPU_UNCACHED, legacy GPU_CACHE_INCOHERENT)\n");
   return 0;
}
