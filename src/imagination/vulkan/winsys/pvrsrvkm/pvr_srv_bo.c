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

#include <assert.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>

#include "pvr_macros.h"
#include "pvr_srv.h"
#include "pvr_srv_bo.h"
#include "pvr_srv_bridge.h"
#include "pvr_types.h"
#include "pvr_winsys_helper.h"
#include "util/u_atomic.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_log.h"

/* Note: This function does not have an associated pvr_srv_free_display_pmr
 * function, use pvr_srv_free_pmr instead.
 */
static VkResult pvr_srv_alloc_display_pmr(struct pvr_srv_winsys *srv_ws,
                                          uint64_t size,
                                          uint64_t srv_flags,
                                          void **const pmr_out,
                                          uint32_t *const handle_out)
{
   uint64_t aligment_out;
   uint64_t size_out;
   VkResult result;
   uint32_t handle;
   int ret;
   int fd;

   result =
      pvr_winsys_helper_display_buffer_create(&srv_ws->base, size, &handle);
   if (result != VK_SUCCESS)
      return result;

   ret = drmPrimeHandleToFD(srv_ws->base.display_fd, handle, DRM_CLOEXEC | DRM_RDWR, &fd);
   if (ret) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_display_buffer_destroy;
   }

   result = pvr_srv_physmem_import_dmabuf(srv_ws->base.render_fd,
                                          srv_ws->abi,
                                          fd,
                                          srv_flags,
                                          pmr_out,
                                          &size_out,
                                          &aligment_out);

   /* close fd, not needed anymore */
   close(fd);

   if (result != VK_SUCCESS)
      goto err_display_buffer_destroy;

   if (size_out < size || !util_is_power_of_two_nonzero64(aligment_out)) {
      pvr_srv_free_pmr(srv_ws->base.render_fd, srv_ws->abi, *pmr_out);
      *pmr_out = NULL;
      result = vk_error(NULL, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      goto err_display_buffer_destroy;
   }

   *handle_out = handle;

   return VK_SUCCESS;

err_display_buffer_destroy:
   pvr_winsys_helper_display_buffer_destroy(&srv_ws->base, handle);

   return result;
}

static void buffer_acquire(struct pvr_srv_winsys_bo *srv_bo)
{
   p_atomic_inc(&srv_bo->ref_count);
}

static void buffer_release(struct pvr_srv_winsys_bo *srv_bo)
{
   struct pvr_winsys *ws;

   /* If all references were dropped the pmr can be freed and unlocked */
   if (p_atomic_dec_return(&srv_bo->ref_count) != 0)
      return;

   ws = srv_bo->base.ws;
   pvr_srv_free_pmr(ws->render_fd, to_pvr_srv_winsys(ws)->abi, srv_bo->pmr);

   if (srv_bo->is_display_buffer)
      pvr_winsys_helper_display_buffer_destroy(ws, srv_bo->handle);

   if (srv_bo->dmabuf_fd >= 0) {
      close(srv_bo->dmabuf_fd);
      srv_bo->dmabuf_fd = -1;
   }

   simple_mtx_destroy(&srv_bo->base.map_mtx);
   vk_free(ws->alloc, srv_bo);
}

/**
 * Returns the GPU cacheability flag for a pvrsrvkm allocation or dma-buf import.
 *
 * Imported/external buffers on DDK25+ (including dma-buf / AHB swapchain
 * images and display/exportable allocations) must bypass the GPU SLC via
 * GPU_UNCACHED so non-snooping external consumers (display/SurfaceFlinger) never
 * observe stale GPU cache lines. Non-imported CPU-accessible allocations use
 * GPU_CACHE_COHERENT on DDK25+.
 */
static uint64_t
pvr_srv_get_gpu_cache_flag(bool is_ddk25_plus,
                           bool force_uncached,
                           bool is_imported,
                           bool cpu_access)
{
   if (force_uncached || (is_ddk25_plus && is_imported))
      return PVR_SRV_MEMALLOCFLAG_GPU_UNCACHED;

   if (is_ddk25_plus && cpu_access)
      return PVR_SRV_MEMALLOCFLAG_GPU_CACHE_COHERENT;

   return PVR_SRV_MEMALLOCFLAG_GPU_CACHE_INCOHERENT;
}

static uint64_t pvr_srv_get_alloc_flags(bool is_ddk25_plus, uint32_t ws_flags)
{
   /* TODO: For now we assume that buffers should always be accessible to the
    * kernel and that the PVR_WINSYS_BO_FLAG_CPU_ACCESS flag only applies to
    * userspace mappings. Check to see if there's any situations where we
    * wouldn't want this to be the case.
    */
   const bool cpu_access = !!(ws_flags & PVR_WINSYS_BO_FLAG_CPU_ACCESS);
   const bool force_uncached = !!(ws_flags & PVR_WINSYS_BO_FLAG_GPU_UNCACHED);
   const uint64_t gpu_cache_flag =
      pvr_srv_get_gpu_cache_flag(is_ddk25_plus, force_uncached, false, cpu_access);
   const uint64_t cpu_cache_flag =
      (gpu_cache_flag == PVR_SRV_MEMALLOCFLAG_GPU_CACHE_COHERENT)
         ? PVR_SRV_MEMALLOCFLAG_CPU_CACHE_COHERENT
         : PVR_SRV_MEMALLOCFLAG_CPU_UNCACHED_WC;
   uint64_t srv_flags =
      PVR_SRV_MEMALLOCFLAG_GPU_READABLE | PVR_SRV_MEMALLOCFLAG_GPU_WRITEABLE |
      cpu_cache_flag | gpu_cache_flag | PVR_SRV_MEMALLOCFLAG_ZERO_ON_ALLOC;

   if (!is_ddk25_plus)
      srv_flags |= PVR_SRV_MEMALLOCFLAG_KERNEL_CPU_MAPPABLE;

   if (cpu_access) {
      srv_flags |= PVR_SRV_MEMALLOCFLAG_CPU_READABLE |
                   PVR_SRV_MEMALLOCFLAG_CPU_WRITEABLE;
   }

   if (!is_ddk25_plus && (ws_flags & PVR_WINSYS_BO_FLAG_PM_FW_PROTECT))
      srv_flags |= PVR_SRV_MEMALLOCFLAG_DEVICE_FLAG(PM_FW_PROTECT);

   return srv_flags;
}

VkResult pvr_srv_winsys_buffer_create(struct pvr_winsys *ws,
                                      uint64_t size,
                                      uint64_t alignment,
                                      enum pvr_winsys_bo_type type,
                                      uint32_t ws_flags,
                                      struct pvr_winsys_bo **const bo_out)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ws);
   const uint32_t eff_ws_flags =
      type == PVR_WINSYS_BO_TYPE_DISPLAY
         ? (ws_flags | PVR_WINSYS_BO_FLAG_GPU_UNCACHED)
         : ws_flags;
   const uint64_t srv_flags =
      pvr_srv_get_alloc_flags(srv_ws->abi->is_ddk25_plus, eff_ws_flags);
   struct pvr_srv_winsys_bo *srv_bo;
   VkResult result;

   assert(util_is_power_of_two_nonzero64(alignment));

   /* Kernel will page align the size, we do the same here so we have access to
    * all the allocated memory.
    */
   alignment = MAX2(alignment, ws->page_size);
   if (size == 0 || size > UINT64_MAX - alignment + 1)
      return vk_error(NULL, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   size = ALIGN_POT(size, alignment);

   srv_bo = vk_zalloc(ws->alloc,
                      sizeof(*srv_bo),
                      8,
                      VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!srv_bo)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   srv_bo->is_display_buffer = (type == PVR_WINSYS_BO_TYPE_DISPLAY);
   if (srv_bo->is_display_buffer) {
      result = pvr_srv_alloc_display_pmr(srv_ws,
                                         size,
                                         srv_flags &
                                            PVR_SRV_MEMALLOCFLAGS_PMRFLAGSMASK,
                                         &srv_bo->pmr,
                                         &srv_bo->handle);

      srv_bo->base.is_imported = true;
   } else {
      result = pvr_srv_alloc_pmr(ws->render_fd,
                                 srv_ws->abi,
                                 size,
                                 size,
                                 1,
                                 1,
                                 ws->log2_page_size,
                                 (srv_flags & PVR_SRV_MEMALLOCFLAGS_PMRFLAGSMASK),
                                 getpid(),
                                 &srv_bo->pmr);
   }

   if (result != VK_SUCCESS)
      goto err_vk_free_srv_bo;

   srv_bo->base.size = size;
   srv_bo->base.ws = ws;
   srv_bo->base.cpu_accessible = !!(ws_flags & PVR_WINSYS_BO_FLAG_CPU_ACCESS);
   srv_bo->dmabuf_fd = -1;
   srv_bo->flags = srv_flags;

   simple_mtx_init(&srv_bo->base.map_mtx, mtx_plain);
   p_atomic_set(&srv_bo->ref_count, 1);

   *bo_out = &srv_bo->base;

   return VK_SUCCESS;

err_vk_free_srv_bo:
   vk_free(ws->alloc, srv_bo);

   return result;
}

VkResult
pvr_srv_winsys_buffer_create_from_fd(struct pvr_winsys *ws,
                                     int fd,
                                     struct pvr_winsys_bo **const bo_out)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ws);
   /* FIXME: PVR_SRV_MEMALLOCFLAG_CPU_UNCACHED_WC should be changed to
    * PVR_SRV_MEMALLOCFLAG_CPU_CACHE_INCOHERENT, as dma-buf is always mapped
    * as cacheable by the exporter. Flags are not passed to the exporter and it
    * doesn't really change the behavior, but these can be used for internal
    * checking so it should reflect the correct cachability of the buffer.
    * Ref: pvr_GetMemoryFdPropertiesKHR
    * 	    https://www.kernel.org/doc/html/latest/driver-api/dma-buf.html#c.dma_buf_ops
    */
   uint64_t srv_flags =
      PVR_SRV_MEMALLOCFLAG_CPU_READABLE | PVR_SRV_MEMALLOCFLAG_CPU_WRITEABLE |
      PVR_SRV_MEMALLOCFLAG_CPU_CACHE_INCOHERENT | PVR_SRV_MEMALLOCFLAG_GPU_READABLE |
      PVR_SRV_MEMALLOCFLAG_GPU_WRITEABLE |
      pvr_srv_get_gpu_cache_flag(srv_ws->abi->is_ddk25_plus, false, true, true);
   struct pvr_srv_winsys_bo *srv_bo;
   uint64_t aligment_out;
   uint64_t size_out;
   VkResult result;

   srv_bo = vk_zalloc(ws->alloc,
                      sizeof(*srv_bo),
                      8,
                      VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!srv_bo)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   srv_bo->dmabuf_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
   if (srv_bo->dmabuf_fd < 0) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_vk_free_srv_bo;
   }

   result = pvr_srv_physmem_import_dmabuf(ws->render_fd,
                                          srv_ws->abi,
                                          fd,
                                          srv_flags,
                                          &srv_bo->pmr,
                                          &size_out,
                                          &aligment_out);
   if (result != VK_SUCCESS)
      goto err_close_dmabuf_fd;

   /* Do not assert exact equality with host page_size: on 16 KiB host kernels
    * a GPU PMR may still report 4 KiB page alignment (or vice versa).
    */
   if (size_out == 0 || !util_is_power_of_two_nonzero64(aligment_out)) {
      pvr_srv_free_pmr(ws->render_fd, srv_ws->abi, srv_bo->pmr);
      result = vk_errorf(NULL,
                         VK_ERROR_INVALID_EXTERNAL_HANDLE,
                         "Invalid imported dma-buf PMR geometry "
                         "(size=%" PRIu64 ", align=%" PRIu64 ", page_size=%" PRIu64 ")",
                         size_out,
                         aligment_out,
                         ws->page_size);
      goto err_close_dmabuf_fd;
   }

   srv_bo->base.ws = ws;
   srv_bo->base.size = size_out;
   srv_bo->base.cpu_accessible = true;
   srv_bo->base.is_imported = true;
   srv_bo->flags = srv_flags;

   simple_mtx_init(&srv_bo->base.map_mtx, mtx_plain);
   p_atomic_set(&srv_bo->ref_count, 1);

   *bo_out = &srv_bo->base;

   return VK_SUCCESS;

err_close_dmabuf_fd:
   close(srv_bo->dmabuf_fd);
err_vk_free_srv_bo:
   vk_free(ws->alloc, srv_bo);

   return result;
}

void pvr_srv_winsys_buffer_destroy(struct pvr_winsys_bo *bo)
{
   struct pvr_srv_winsys_bo *srv_bo = to_pvr_srv_winsys_bo(bo);

   buffer_release(srv_bo);
}

static void
buffer_release_unquiesced_host(struct pvr_srv_winsys_bo *srv_bo)
{
   struct pvr_winsys *ws;

   if (p_atomic_dec_return(&srv_bo->ref_count) != 0)
      return;

   ws = srv_bo->base.ws;
   if (srv_bo->dmabuf_fd >= 0) {
      close(srv_bo->dmabuf_fd);
      srv_bo->dmabuf_fd = -1;
   }
   simple_mtx_destroy(&srv_bo->base.map_mtx);
   vk_free(ws->alloc, srv_bo);
}

void pvr_srv_winsys_bo_free_unquiesced_host(struct pvr_winsys *ws,
                                            struct pvr_winsys_bo *bo,
                                            struct pvr_winsys_vma *vma,
                                            bool cpu_mapped)
{
   bool release_map_ref = false;

   if (bo && cpu_mapped) {
      struct pvr_srv_winsys_bo *srv_bo = to_pvr_srv_winsys_bo(bo);
      simple_mtx_lock(&bo->map_mtx);
      if (bo->map_count > 0U && --bo->map_count == 0U && bo->map) {
         pvr_dmabuf_cpu_sync(srv_bo->dmabuf_fd, false, true, true);
         VG(VALGRIND_FREELIKE_BLOCK(bo->map, 0));
         munmap(bo->map, bo->size);
         bo->map = NULL;
         release_map_ref = true;
      }
      simple_mtx_unlock(&bo->map_mtx);
   }

   if (vma) {
      struct pvr_winsys_bo *vma_bo = vma->bo;
      vma->bo = NULL;
      if (vma->heap)
         p_atomic_dec(&vma->heap->ref_count);
      vk_free(ws->alloc, to_pvr_srv_winsys_vma(vma));
      if (vma_bo)
         buffer_release_unquiesced_host(to_pvr_srv_winsys_bo(vma_bo));
   }

   if (bo) {
      struct pvr_srv_winsys_bo *srv_bo = to_pvr_srv_winsys_bo(bo);
      if (release_map_ref)
         buffer_release_unquiesced_host(srv_bo);
      buffer_release_unquiesced_host(srv_bo);
   }
}

VkResult pvr_srv_winsys_buffer_get_fd(struct pvr_winsys_bo *bo,
                                      int *const fd_out)
{
   struct pvr_srv_winsys_bo *srv_bo = to_pvr_srv_winsys_bo(bo);
   struct pvr_winsys *ws = bo->ws;
   int ret;

   if (!srv_bo->is_display_buffer) {
      VkResult result = pvr_srv_physmem_export_dmabuf(ws->render_fd,
                                                      to_pvr_srv_winsys(ws)->abi,
                                                      srv_bo->pmr,
                                                      fd_out);
      if (result == VK_SUCCESS) {
         simple_mtx_lock(&bo->map_mtx);
         if (srv_bo->dmabuf_fd < 0 && *fd_out >= 0)
            srv_bo->dmabuf_fd = fcntl(*fd_out, F_DUPFD_CLOEXEC, 0);
         bo->is_exported = true;
         simple_mtx_unlock(&bo->map_mtx);
      }
      return result;
   }

   /* For display buffers, export using saved buffer handle */
   ret = drmPrimeHandleToFD(ws->display_fd, srv_bo->handle, DRM_CLOEXEC | DRM_RDWR, fd_out);
   if (ret)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   simple_mtx_lock(&bo->map_mtx);
   if (srv_bo->dmabuf_fd < 0 && *fd_out >= 0)
      srv_bo->dmabuf_fd = fcntl(*fd_out, F_DUPFD_CLOEXEC, 0);
   bo->is_exported = true;
   simple_mtx_unlock(&bo->map_mtx);
   return VK_SUCCESS;
}

VkResult pvr_srv_winsys_buffer_cpu_sync(struct pvr_winsys_bo *bo,
                                        bool start,
                                        bool read,
                                        bool write)
{
   simple_mtx_lock(&bo->map_mtx);
   VkResult result = pvr_dmabuf_cpu_sync(to_pvr_srv_winsys_bo(bo)->dmabuf_fd,
                                         start, read, write);
   simple_mtx_unlock(&bo->map_mtx);
   return result;
}

bool pvr_srv_winsys_buffer_import_sync_file(struct pvr_winsys_bo *bo,
                                            int sync_fd,
                                            bool write)
{
   if (!bo || sync_fd < 0)
      return false;

   struct pvr_srv_winsys_bo *srv_bo = to_pvr_srv_winsys_bo(bo);
   if (srv_bo->is_display_buffer || srv_bo->dmabuf_fd < 0)
      return false;

   simple_mtx_lock(&bo->map_mtx);
   const bool ok =
      pvr_dmabuf_import_sync_file(srv_bo->dmabuf_fd, sync_fd, write);
   simple_mtx_unlock(&bo->map_mtx);
   return ok;
}

VkResult pvr_srv_winsys_buffer_map(struct pvr_winsys_bo *bo, void *addr)
{
   struct pvr_srv_winsys_bo *srv_bo = to_pvr_srv_winsys_bo(bo);
   struct pvr_winsys *ws = bo->ws;
   const int prot =
      (srv_bo->flags & PVR_SRV_MEMALLOCFLAG_CPU_WRITEABLE ? PROT_WRITE : 0) |
      (srv_bo->flags & PVR_SRV_MEMALLOCFLAG_CPU_READABLE ? PROT_READ : 0);
   VkResult result;

   if (!bo->cpu_accessible || prot == 0)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   simple_mtx_lock(&bo->map_mtx);
   if (bo->map_count) {
      if ((addr && addr != bo->map) || bo->map_count == UINT32_MAX)
         result = VK_ERROR_MEMORY_MAP_FAILED;
      else {
         bo->map_count++;
         result = VK_SUCCESS;
      }
      simple_mtx_unlock(&bo->map_mtx);
      return result;
   }

   result = pvr_dmabuf_cpu_sync(srv_bo->dmabuf_fd, true, true, true);
   if (result != VK_SUCCESS) {
      simple_mtx_unlock(&bo->map_mtx);
      return result;
   }

   /* Map the full PMR to CPU space */
   result = pvr_mmap(addr,
                     bo->size,
                     prot,
                     MAP_SHARED,
                     ws->render_fd,
                     (off_t)srv_bo->pmr << ws->log2_page_size,
                     &bo->map);
   if (result != VK_SUCCESS) {
      pvr_dmabuf_cpu_sync(srv_bo->dmabuf_fd, false, true, true);
      simple_mtx_unlock(&bo->map_mtx);
      return result;
   }

   VG(VALGRIND_MALLOCLIKE_BLOCK(bo->map, bo->size, 0, true));

   buffer_acquire(srv_bo);
   bo->map_count = 1;
   simple_mtx_unlock(&bo->map_mtx);
   return VK_SUCCESS;
}

VkResult pvr_srv_winsys_buffer_unmap(struct pvr_winsys_bo *bo, bool reserve)
{
   struct pvr_srv_winsys_bo *srv_bo = to_pvr_srv_winsys_bo(bo);
   VkResult result;

   simple_mtx_lock(&bo->map_mtx);
   assert(bo->map_count);
   /* A successful reservation must already be in place on return. */
   if (reserve && bo->map_count > 1) {
      simple_mtx_unlock(&bo->map_mtx);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }
   if (--bo->map_count) {
      simple_mtx_unlock(&bo->map_mtx);
      return VK_SUCCESS;
   }

   VkResult sync = pvr_dmabuf_cpu_sync(srv_bo->dmabuf_fd, false, true, true);
   if (reserve && sync != VK_SUCCESS) {
      bo->map_count = 1;
      simple_mtx_unlock(&bo->map_mtx);
      return sync;
   }

   /* Unmap the whole PMR from CPU space */
   result = pvr_munmap(bo->map, bo->size, reserve);
   if (reserve && result != VK_SUCCESS) {
      pvr_dmabuf_cpu_sync(srv_bo->dmabuf_fd, true, true, true);
      bo->map_count = 1;
      simple_mtx_unlock(&bo->map_mtx);
      return result;
   }

   VG(VALGRIND_FREELIKE_BLOCK(bo->map, 0));

   bo->map = NULL;
   simple_mtx_unlock(&bo->map_mtx);

   buffer_release(srv_bo);

   return result == VK_SUCCESS ? sync : result;
}

/* This function must be used to allocate from a heap carveout and must only be
 * used within the winsys code. This also means whoever is using it, must know
 * what they are doing.
 */
VkResult pvr_srv_heap_alloc_carveout(struct pvr_winsys_heap *heap,
                                     const pvr_dev_addr_t carveout_dev_addr,
                                     uint64_t size,
                                     uint64_t alignment,
                                     struct pvr_winsys_vma **const vma_out)
{
   struct pvr_srv_winsys_heap *srv_heap = to_pvr_srv_winsys_heap(heap);
   struct pvr_winsys *ws = heap->ws;
   struct pvr_srv_winsys_vma *srv_vma;
   VkResult result;

   assert(util_is_power_of_two_nonzero64(alignment));

   /* pvr_srv_winsys_buffer_create() page aligns the size. We must do the same
    * here to ensure enough heap space is allocated to be able to map the
    * buffer to the GPU.
    */
   alignment = MAX2(alignment, heap->ws->page_size);
   size = ALIGN_POT(size, alignment);

   srv_vma = vk_alloc(ws->alloc,
                      sizeof(*srv_vma),
                      8,
                      VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!srv_vma) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   /* Just check address is correct and aligned, locking is not required as
    * user is responsible to provide a distinct address.
    */
   if (carveout_dev_addr.addr < heap->base_addr.addr ||
       carveout_dev_addr.addr + size >
          heap->base_addr.addr + heap->static_data_carveout_size ||
       carveout_dev_addr.addr & ((ws->page_size) - 1)) {
      result = vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
      goto err_vk_free_srv_vma;
   }

   /* Reserve the virtual range in the MMU and create a mapping structure */
   result = pvr_srv_int_reserve_addr(ws->render_fd,
                                     to_pvr_srv_winsys(ws)->abi,
                                     srv_heap->server_heap,
                                     carveout_dev_addr,
                                     size,
                                     &srv_vma->reservation);
   if (result != VK_SUCCESS)
      goto err_vk_free_srv_vma;

   srv_vma->base.dev_addr = carveout_dev_addr;
   srv_vma->base.bo = NULL;
   srv_vma->base.heap = heap;
   srv_vma->base.size = size;

   p_atomic_inc(&srv_heap->base.ref_count);

   *vma_out = &srv_vma->base;

   return VK_SUCCESS;

err_vk_free_srv_vma:
   vk_free(ws->alloc, srv_vma);

err_out:
   return result;
}

VkResult pvr_srv_winsys_heap_alloc(struct pvr_winsys_heap *heap,
                                   uint64_t size,
                                   uint64_t alignment,
                                   struct pvr_winsys_vma **const vma_out)
{
   struct pvr_srv_winsys_heap *const srv_heap = to_pvr_srv_winsys_heap(heap);
   struct pvr_srv_winsys *const srv_ws = to_pvr_srv_winsys(heap->ws);
   struct pvr_srv_winsys_vma *srv_vma;
   VkResult result;

   srv_vma = vk_alloc(srv_ws->base.alloc,
                      sizeof(*srv_vma),
                      8,
                      VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!srv_vma) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   if (srv_ws->abi->is_ddk25_plus && size >= (1ULL << 20))
      alignment = MAX2(alignment, 1ULL << 21);

   result = pvr_winsys_helper_heap_alloc(heap, size, alignment, &srv_vma->base);
   if (result != VK_SUCCESS)
      goto err_pvr_srv_free_vma;

   /* Reserve the virtual range in the MMU and create a mapping structure. */
   result = pvr_srv_int_reserve_addr(srv_ws->base.render_fd,
                                     srv_ws->abi,
                                     srv_heap->server_heap,
                                     srv_vma->base.dev_addr,
                                     srv_vma->base.size,
                                     &srv_vma->reservation);
   if (result != VK_SUCCESS)
      goto err_pvr_srv_free_allocation;

   *vma_out = &srv_vma->base;

   return VK_SUCCESS;

err_pvr_srv_free_allocation:
   pvr_winsys_helper_heap_free(&srv_vma->base);

err_pvr_srv_free_vma:
   vk_free(srv_ws->base.alloc, srv_vma);

err_out:
   return result;
}

void pvr_srv_winsys_heap_free(struct pvr_winsys_vma *vma)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(vma->heap->ws);
   struct pvr_srv_winsys_vma *srv_vma = to_pvr_srv_winsys_vma(vma);

   /* A vma with an existing device mapping should not be freed. */
   assert(!vma->bo);

   /* Remove mapping handle and underlying reservation. */
   pvr_srv_int_unreserve_addr(srv_ws->base.render_fd,
                              srv_ws->abi,
                              srv_vma->reservation);

   /* Check if we are dealing with carveout address range. */
   if (vma->dev_addr.addr <
       (vma->heap->base_addr.addr + vma->heap->static_data_carveout_size)) {
      /* For the carveout addresses just decrement the reference count. */
      p_atomic_dec(&vma->heap->ref_count);
   } else {
      /* Free allocated virtual space. */
      pvr_winsys_helper_heap_free(vma);
   }

   vk_free(srv_ws->base.alloc, srv_vma);
}

/* * We assume the vma has been allocated with extra space to accommodate the
 *   offset.
 * * The offset passed in is unchanged and can be used to calculate the extra
 *   size that needs to be mapped and final device virtual address.
 */
VkResult pvr_srv_winsys_vma_map(struct pvr_winsys_vma *vma,
                                struct pvr_winsys_bo *bo,
                                uint64_t offset,
                                uint64_t size,
                                pvr_dev_addr_t *const dev_addr_out)
{
   struct pvr_srv_winsys_vma *srv_vma = to_pvr_srv_winsys_vma(vma);
   struct pvr_srv_winsys_bo *srv_bo = to_pvr_srv_winsys_bo(bo);
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(bo->ws);
   const uint64_t srv_flags = srv_bo->flags &
                              PVR_SRV_MEMALLOCFLAGS_VIRTUAL_MASK;
   const uint32_t virt_offset = offset & (vma->heap->page_size - 1);
   const uint64_t aligned_virt_size =
      ALIGN_POT(virt_offset + size, vma->heap->page_size);
   VkResult result;

   /* Address should not be mapped already */
   assert(!vma->bo);

   if (srv_bo->is_display_buffer) {
      struct pvr_srv_winsys_heap *srv_heap = to_pvr_srv_winsys_heap(vma->heap);

      /* In case of display buffers, we only support to map whole PMR */
      if (offset != 0 || bo->size != ALIGN_POT(size, srv_ws->base.page_size) ||
          vma->size != bo->size) {
         return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);
      }

      /* Map the requested pmr */
      result = pvr_srv_int_map_pmr(srv_ws->base.render_fd,
                                   srv_ws->abi,
                                   srv_heap->server_heap,
                                   srv_vma->reservation,
                                   srv_bo->pmr,
                                   srv_flags,
                                   &srv_vma->mapping);

   } else {
      const uint32_t phys_page_offset = (offset - virt_offset) >>
                                        srv_ws->base.log2_page_size;
      const uint32_t phys_page_count = aligned_virt_size >>
                                       srv_ws->base.log2_page_size;

      /* Check if bo and vma can accommodate the given size and offset */
      if (ALIGN_POT(offset + size, vma->heap->page_size) > bo->size ||
          aligned_virt_size > vma->size) {
         return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);
      }

      /* Map the requested pages */
      result = pvr_srv_int_map_pages(srv_ws->base.render_fd,
                                     srv_ws->abi,
                                     srv_vma->reservation,
                                     srv_bo->pmr,
                                     phys_page_count,
                                     phys_page_offset,
                                     srv_flags,
                                     vma->dev_addr);
   }

   if (result != VK_SUCCESS)
      return result;

   buffer_acquire(srv_bo);

   vma->bo = bo;
   vma->bo_offset = offset;
   vma->mapped_size = aligned_virt_size;

   if (dev_addr_out)
      *dev_addr_out = PVR_DEV_ADDR_OFFSET(vma->dev_addr, virt_offset);

   return VK_SUCCESS;
}

void pvr_srv_winsys_vma_unmap(struct pvr_winsys_vma *vma)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(vma->heap->ws);
   struct pvr_srv_winsys_vma *srv_vma = to_pvr_srv_winsys_vma(vma);
   struct pvr_srv_winsys_bo *srv_bo;

   /* Address should be mapped */
   assert(vma->bo);

   srv_bo = to_pvr_srv_winsys_bo(vma->bo);

   if (srv_bo->is_display_buffer) {
      /* Unmap the requested pmr */
      pvr_srv_int_unmap_pmr(srv_ws->base.render_fd,
                            srv_ws->abi,
                            srv_vma->mapping);
   } else {
      /* Unmap requested pages */
      pvr_srv_int_unmap_pages(srv_ws->base.render_fd,
                              srv_ws->abi,
                              srv_vma->reservation,
                              vma->dev_addr,
                              vma->mapped_size >> srv_ws->base.log2_page_size);
   }

   buffer_release(srv_bo);

   vma->bo = NULL;
}
