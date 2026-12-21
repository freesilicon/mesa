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
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <vulkan/vulkan.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_drm.h"
#include "pvr_drm_bo.h"
#include "pvr_macros.h"
#include "pvr_winsys_helper.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "vk_alloc.h"
#include "vk_log.h"

static VkResult pvr_drm_create_gem_bo(struct pvr_drm_winsys *drm_ws,
                                      uint32_t drm_flags,
                                      uint64_t size,
                                      uint32_t *const handle_out)
{
   struct drm_pvr_ioctl_create_bo_args args = {
      .size = size,
      .flags = drm_flags,
   };
   VkResult result;

   result = pvr_ioctlf(drm_ws->base.render_fd,
                       DRM_IOCTL_PVR_CREATE_BO,
                       &args,
                       VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to create gem bo");
   if (result != VK_SUCCESS)
      return result;

   *handle_out = args.handle;

   return VK_SUCCESS;
}

static VkResult pvr_drm_destroy_gem_bo(struct pvr_drm_winsys *drm_ws,
                                       uint32_t handle)
{
   struct drm_gem_close args = {
      .handle = handle,
   };

   /* The kernel driver doesn't have a corresponding DRM_IOCTL_PVR_DESTROY_BO
    * IOCTL as DRM provides a common IOCTL for doing this.
    */
   return pvr_ioctlf(drm_ws->base.render_fd,
                     DRM_IOCTL_GEM_CLOSE,
                     &args,
                     VK_ERROR_UNKNOWN,
                     "Failed to destroy gem bo");
}

static VkResult pvr_drm_get_bo_mmap_offset(struct pvr_drm_winsys *drm_ws,
                                           uint32_t handle,
                                           uint64_t *const offset_out)
{
   struct drm_pvr_ioctl_get_bo_mmap_offset_args args = {
      .handle = handle,
   };
   VkResult result;

   result = pvr_ioctl(drm_ws->base.render_fd,
                      DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET,
                      &args,
                      VK_ERROR_MEMORY_MAP_FAILED);
   if (result != VK_SUCCESS)
      return result;

   *offset_out = args.offset;

   return VK_SUCCESS;
}

static void pvr_drm_buffer_acquire(struct pvr_drm_winsys_bo *drm_bo)
{
   p_atomic_inc(&drm_bo->ref_count);
}

static void pvr_drm_buffer_release(struct pvr_drm_winsys_bo *drm_bo)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(drm_bo->base.ws);

   u_rwlock_rdlock(&drm_ws->dmabuf_bo_lock);

   if (p_atomic_dec_return(&drm_bo->ref_count) == 0) {
      uint32_t handle = drm_bo->handle;

      /* Our BO structs are stored in a sparse array in the winsys structure,
       * so we don't want to free the BO pointer, instead we want to reset it
       * to 0, to signal that array entry as being free.
       *
       * We must do the reset before we actually free the BO in the kernel,
       * since otherwise there is a chance the application creates another BO in
       * a different thread and gets the same array entry, causing a race.
       */
      simple_mtx_destroy(&drm_bo->base.map_mtx);
      if (drm_bo->dmabuf_fd >= 0)
         close(drm_bo->dmabuf_fd);
      memset(drm_bo, 0, sizeof(*drm_bo));

      pvr_drm_destroy_gem_bo(drm_ws, handle);
   }

   u_rwlock_rdunlock(&drm_ws->dmabuf_bo_lock);
}

static VkResult
pvr_drm_display_buffer_create(struct pvr_drm_winsys *drm_ws,
                              uint64_t size,
                              struct pvr_winsys_bo **const bo_out)
{
   uint32_t handle;
   VkResult result;
   int ret;
   int fd;

   result =
      pvr_winsys_helper_display_buffer_create(&drm_ws->base, size, &handle);
   if (result != VK_SUCCESS)
      return result;

   ret = drmPrimeHandleToFD(drm_ws->base.display_fd, handle, DRM_CLOEXEC | DRM_RDWR, &fd);
   pvr_winsys_helper_display_buffer_destroy(&drm_ws->base, handle);
   if (ret)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = pvr_drm_winsys_buffer_create_from_fd(&drm_ws->base, fd, bo_out);
   close(fd);
   if (result != VK_SUCCESS)
      return result;

   assert((*bo_out)->size >= size);

   return VK_SUCCESS;
}

static uint64_t pvr_drm_get_alloc_flags(uint32_t ws_flags)
{
   uint64_t drm_flags = 0U;

   if (ws_flags & PVR_WINSYS_BO_FLAG_GPU_UNCACHED)
      drm_flags |= DRM_PVR_BO_BYPASS_DEVICE_CACHE;

   if (ws_flags & PVR_WINSYS_BO_FLAG_PM_FW_PROTECT)
      drm_flags |= DRM_PVR_BO_PM_FW_PROTECT;

   if (ws_flags & PVR_WINSYS_BO_FLAG_CPU_ACCESS)
      drm_flags |= DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;

   return drm_flags;
}

static inline struct pvr_drm_winsys_bo *
pvr_drm_winsys_lookup_bo(struct pvr_drm_winsys *drm_ws, uint32_t handle)
{
   return (struct pvr_drm_winsys_bo *)util_sparse_array_get(&drm_ws->bo_map,
                                                            handle);
}

VkResult pvr_drm_winsys_buffer_create(struct pvr_winsys *ws,
                                      uint64_t size,
                                      uint64_t alignment,
                                      enum pvr_winsys_bo_type type,
                                      uint32_t ws_flags,
                                      struct pvr_winsys_bo **const bo_out)
{
   const uint64_t drm_flags = pvr_drm_get_alloc_flags(ws_flags);
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   struct pvr_drm_winsys_bo *drm_bo;
   uint32_t handle = 0;
   VkResult result;

   assert(util_is_power_of_two_nonzero64(alignment));
   size = ALIGN_POT(size, alignment);
   size = ALIGN_POT(size, ws->page_size);

   if (type == PVR_WINSYS_BO_TYPE_DISPLAY)
      return pvr_drm_display_buffer_create(drm_ws, size, bo_out);

   result = pvr_drm_create_gem_bo(drm_ws, drm_flags, size, &handle);
   if (result != VK_SUCCESS)
      return result;

   drm_bo = pvr_drm_winsys_lookup_bo(drm_ws, handle);
   assert(drm_bo && drm_bo->handle == 0);

   drm_bo->base.size = size;
   drm_bo->base.ws = ws;
   drm_bo->base.cpu_accessible = !!(ws_flags & PVR_WINSYS_BO_FLAG_CPU_ACCESS);
   drm_bo->handle = handle;
   drm_bo->flags = drm_flags;
   drm_bo->dmabuf_fd = -1;
   simple_mtx_init(&drm_bo->base.map_mtx, mtx_plain);

   p_atomic_set(&drm_bo->ref_count, 1);

   *bo_out = &drm_bo->base;

   return VK_SUCCESS;
}

/* Called under map_mtx and the cache write lock. */
static VkResult retain_dmabuf_fd(struct pvr_drm_winsys_bo *bo, int fd)
{
   if (bo->dmabuf_fd >= 0)
      return VK_SUCCESS;
   int retained = fcntl(fd, F_DUPFD_CLOEXEC, 0);
   if (retained < 0)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* A local GEM mapping may already be open when its own export comes
    * back. Pair its eventual unmap with a START on the retained fd.
    */
   if (bo->base.map_count) {
      VkResult result = pvr_dmabuf_cpu_sync(retained, true, true, true);
      if (result != VK_SUCCESS) {
         close(retained);
         return result;
      }
   }
   bo->dmabuf_fd = retained;
   return VK_SUCCESS;
}

VkResult
pvr_drm_winsys_buffer_create_from_fd(struct pvr_winsys *ws,
                                     int fd,
                                     struct pvr_winsys_bo **const bo_out)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   struct pvr_drm_winsys_bo *drm_bo;
   uint32_t handle;
   off_t size;
   int ret;

   size = lseek(fd, 0, SEEK_END);
   if (size == (off_t)-1)
      return vk_error(NULL, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   /* Importing the same dma-buf several times will yield the same GEM
    * handle. Thus, there is a potential race when destroying a BO and importing
    * the same dma-buf from different threads. We must not permit the creation
    * of a dma-buf BO and its release to happen in parallel.
    */
   u_rwlock_wrlock(&drm_ws->dmabuf_bo_lock);

   ret = drmPrimeFDToHandle(ws->render_fd, fd, &handle);
   if (ret) {
      u_rwlock_wrunlock(&drm_ws->dmabuf_bo_lock);

      return vk_error(NULL, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   drm_bo = pvr_drm_winsys_lookup_bo(drm_ws, handle);

   const bool existing = p_atomic_read(&drm_bo->ref_count) != 0;
   if (!existing) {
      drm_bo->dmabuf_fd = -1;
      simple_mtx_init(&drm_bo->base.map_mtx, mtx_plain);
      drm_bo->base.ws = ws;
      drm_bo->base.size = (uint64_t)size;
      drm_bo->handle = handle;
   }

   simple_mtx_lock(&drm_bo->base.map_mtx);
   VkResult result = retain_dmabuf_fd(drm_bo, fd);
   if (result == VK_SUCCESS) {
      drm_bo->base.cpu_accessible = true;
      drm_bo->base.is_imported = true;
   }
   simple_mtx_unlock(&drm_bo->base.map_mtx);

   if (result != VK_SUCCESS) {
      if (!existing) {
         simple_mtx_destroy(&drm_bo->base.map_mtx);
         memset(drm_bo, 0, sizeof(*drm_bo));
         pvr_drm_destroy_gem_bo(drm_ws, handle);
      }
      u_rwlock_wrunlock(&drm_ws->dmabuf_bo_lock);
      return result;
   }
   pvr_drm_buffer_acquire(drm_bo);

   u_rwlock_wrunlock(&drm_ws->dmabuf_bo_lock);

   *bo_out = &drm_bo->base;

   return VK_SUCCESS;
}

void pvr_drm_winsys_buffer_destroy(struct pvr_winsys_bo *bo)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);

   pvr_drm_buffer_release(drm_bo);
}

static void
pvr_drm_buffer_release_unquiesced_host(struct pvr_drm_winsys_bo *drm_bo)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(drm_bo->base.ws);

   u_rwlock_rdlock(&drm_ws->dmabuf_bo_lock);

   if (p_atomic_dec_return(&drm_bo->ref_count) == 0) {
      simple_mtx_destroy(&drm_bo->base.map_mtx);
      if (drm_bo->dmabuf_fd >= 0)
         close(drm_bo->dmabuf_fd);
      memset(drm_bo, 0, sizeof(*drm_bo));
   }

   u_rwlock_rdunlock(&drm_ws->dmabuf_bo_lock);
}

void pvr_drm_winsys_bo_free_unquiesced_host(struct pvr_winsys *ws,
                                            struct pvr_winsys_bo *bo,
                                            struct pvr_winsys_vma *vma,
                                            bool cpu_mapped)
{
   bool release_map_ref = false;

   if (bo && cpu_mapped) {
      simple_mtx_lock(&bo->map_mtx);
      if (bo->map_count > 0U && --bo->map_count == 0U && bo->map) {
         pvr_dmabuf_cpu_sync(to_pvr_drm_winsys_bo(bo)->dmabuf_fd, false, true, true);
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
      vk_free(ws->alloc, to_pvr_drm_winsys_vma(vma));
      if (vma_bo)
         pvr_drm_buffer_release_unquiesced_host(to_pvr_drm_winsys_bo(vma_bo));
   }

   if (bo) {
      struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);
      if (release_map_ref)
         pvr_drm_buffer_release_unquiesced_host(drm_bo);
      pvr_drm_buffer_release_unquiesced_host(drm_bo);
   }
}

VkResult pvr_drm_winsys_buffer_get_fd(struct pvr_winsys_bo *bo,
                                      int *const fd_out)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(bo->ws);
   int ret;

   ret = drmPrimeHandleToFD(drm_ws->base.render_fd,
                            drm_bo->handle,
                            DRM_CLOEXEC | DRM_RDWR,
                            fd_out);
   if (ret)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   return VK_SUCCESS;
}

VkResult pvr_drm_winsys_buffer_cpu_sync(struct pvr_winsys_bo *bo,
                                        bool start,
                                        bool read,
                                        bool write)
{
   simple_mtx_lock(&bo->map_mtx);
   VkResult result = pvr_dmabuf_cpu_sync(to_pvr_drm_winsys_bo(bo)->dmabuf_fd,
                                         start, read, write);
   simple_mtx_unlock(&bo->map_mtx);
   return result;
}

bool pvr_drm_winsys_buffer_import_sync_file(struct pvr_winsys_bo *bo,
                                            int sync_fd,
                                            bool write)
{
   if (!bo || sync_fd < 0)
      return false;

   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);
   if (drm_bo->dmabuf_fd < 0)
      return false;

   simple_mtx_lock(&bo->map_mtx);
   const bool ok =
      pvr_dmabuf_import_sync_file(drm_bo->dmabuf_fd, sync_fd, write);
   simple_mtx_unlock(&bo->map_mtx);
   return ok;
}

VkResult pvr_drm_winsys_buffer_map(struct pvr_winsys_bo *bo, void *addr)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(bo->ws);
   int fd;
   uint64_t offset = 0;
   VkResult result = VK_SUCCESS;

   if (!bo->cpu_accessible)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   simple_mtx_lock(&bo->map_mtx);
   if (bo->map_count) {
      if ((addr && addr != bo->map) || bo->map_count == UINT32_MAX)
         result = VK_ERROR_MEMORY_MAP_FAILED;
      else
         bo->map_count++;
      goto out;
   }

   fd = drm_bo->dmabuf_fd;
   if (!bo->is_imported) {
      fd = drm_ws->base.render_fd;
      result = pvr_drm_get_bo_mmap_offset(drm_ws, drm_bo->handle, &offset);
      if (result != VK_SUCCESS)
         goto out;
   }

   result = pvr_dmabuf_cpu_sync(drm_bo->dmabuf_fd, true, true, true);
   if (result != VK_SUCCESS)
      goto out;

   result = pvr_mmap(addr,
                     bo->size,
                     PROT_READ | PROT_WRITE,
                     MAP_SHARED,
                     fd,
                     offset,
                     &bo->map);
   if (result != VK_SUCCESS) {
      pvr_dmabuf_cpu_sync(drm_bo->dmabuf_fd, false, true, true);
      goto out;
   }

   VG(VALGRIND_MALLOCLIKE_BLOCK(bo->map, bo->size, 0, true));
   pvr_drm_buffer_acquire(drm_bo);
   bo->map_count = 1;

out:
   simple_mtx_unlock(&bo->map_mtx);
   return result;
}

VkResult pvr_drm_winsys_buffer_unmap(struct pvr_winsys_bo *bo, bool reserve)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);

   if (!bo->cpu_accessible)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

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

   VkResult sync = pvr_dmabuf_cpu_sync(drm_bo->dmabuf_fd, false, true, true);
   if (reserve && sync != VK_SUCCESS) {
      bo->map_count = 1;
      simple_mtx_unlock(&bo->map_mtx);
      return sync;
   }

   VkResult result = pvr_munmap(bo->map, bo->size, reserve);
   if (reserve && result != VK_SUCCESS) {
      pvr_dmabuf_cpu_sync(drm_bo->dmabuf_fd, true, true, true);
      bo->map_count = 1;
      simple_mtx_unlock(&bo->map_mtx);
      return result;
   }
   VG(VALGRIND_FREELIKE_BLOCK(bo->map, 0));
   bo->map = NULL;
   simple_mtx_unlock(&bo->map_mtx);
   pvr_drm_buffer_release(drm_bo);
   return result == VK_SUCCESS ? sync : result;
}

/* This function must be used to allocate from a heap carveout and must only be
 * used within the winsys code. This also means whoever is using it, must know
 * what they are doing.
 */
VkResult pvr_drm_heap_alloc_carveout(struct pvr_winsys_heap *const heap,
                                     const pvr_dev_addr_t carveout_dev_addr,
                                     uint64_t size,
                                     uint64_t alignment,
                                     struct pvr_winsys_vma **const vma_out)
{
   const struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(heap->ws);
   struct pvr_drm_winsys_vma *drm_vma;
   VkResult result;

   assert(util_is_power_of_two_nonzero64(alignment));

   drm_vma = vk_zalloc(drm_ws->base.alloc,
                       sizeof(*drm_vma),
                       8,
                       VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!drm_vma) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   /* The powervr kernel mode driver returns a page aligned size when
    * allocating buffers.
    */
   alignment = MAX2(alignment, heap->page_size);
   size = ALIGN_POT(size, alignment);

   /* TODO: Should we keep track of the allocations in the carveout? */

   drm_vma->base.dev_addr = carveout_dev_addr;
   drm_vma->base.heap = heap;
   drm_vma->base.size = size;

   p_atomic_inc(&heap->ref_count);

   *vma_out = &drm_vma->base;

   return VK_SUCCESS;

err_out:
   return result;
}

VkResult pvr_drm_winsys_heap_alloc(struct pvr_winsys_heap *heap,
                                   uint64_t size,
                                   uint64_t alignment,
                                   struct pvr_winsys_vma **const vma_out)
{
   const struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(heap->ws);
   struct pvr_drm_winsys_vma *drm_vma;
   VkResult result;

   drm_vma = vk_alloc(drm_ws->base.alloc,
                      sizeof(*drm_vma),
                      8,
                      VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!drm_vma) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   result = pvr_winsys_helper_heap_alloc(heap, size, alignment, &drm_vma->base);
   if (result != VK_SUCCESS)
      goto err_free_vma;

   *vma_out = &drm_vma->base;

   return VK_SUCCESS;

err_free_vma:
   vk_free(drm_ws->base.alloc, drm_vma);

err_out:
   return result;
}

void pvr_drm_winsys_heap_free(struct pvr_winsys_vma *vma)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(vma->heap->ws);
   struct pvr_drm_winsys_vma *drm_vma = to_pvr_drm_winsys_vma(vma);
   const uint64_t carveout_addr = vma->heap->static_data_carveout_addr.addr;

   /* A vma with an existing device mapping should not be freed. */
   assert(!drm_vma->base.bo);

   /* Check if we are dealing with carveout address range. */
   if (vma->dev_addr.addr >= carveout_addr &&
       vma->dev_addr.addr <
          (carveout_addr + vma->heap->static_data_carveout_size)) {
      /* For the carveout addresses just decrement the reference count. */
      p_atomic_dec(&vma->heap->ref_count);
   } else {
      /* Free allocated virtual space. */
      pvr_winsys_helper_heap_free(vma);
   }

   vk_free(drm_ws->base.alloc, drm_vma);
}

VkResult pvr_drm_winsys_vma_map(struct pvr_winsys_vma *vma,
                                struct pvr_winsys_bo *bo,
                                uint64_t offset,
                                uint64_t size,
                                pvr_dev_addr_t *const dev_addr_out)
{
   struct pvr_drm_winsys_bo *const drm_bo = to_pvr_drm_winsys_bo(bo);
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(bo->ws);
   const uint32_t virt_offset = offset & (vma->heap->page_size - 1);
   const uint64_t aligned_virt_size =
      ALIGN_POT(virt_offset + size, vma->heap->page_size);
   const uint32_t phys_page_offset = offset - virt_offset;

   struct drm_pvr_ioctl_vm_map_args args = { .device_addr = vma->dev_addr.addr,
                                             .flags = 0U,
                                             .handle = drm_bo->handle,
                                             .offset = phys_page_offset,
                                             .size = aligned_virt_size,
                                             .vm_context_handle =
                                                drm_ws->vm_context };

   VkResult result;

   /* Address should not be mapped already. */
   assert(!vma->bo);

   /* Check if bo and vma can accommodate the given size and offset. */
   if (ALIGN_POT(offset + size, vma->heap->page_size) > bo->size ||
       aligned_virt_size > vma->size) {
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);
   }

   /* Fail closed before DRM_IOCTL_PVR_VM_MAP if the mapping would cross or
    * land on a 1 GiB PC boundary, which triggers an upstream kernel u32
    * underflow in pvr_mmu_op_context_create().
    */
   const uint64_t map_start = args.device_addr + args.offset;
   if (((map_start + args.size) >> 30) != (map_start >> 30)) {
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);
   }

   result = pvr_ioctl(drm_ws->base.render_fd,
                      DRM_IOCTL_PVR_VM_MAP,
                      &args,
                      VK_ERROR_MEMORY_MAP_FAILED);
   if (result != VK_SUCCESS)
      return result;

   pvr_drm_buffer_acquire(drm_bo);

   vma->bo = &drm_bo->base;
   vma->bo_offset = offset;
   vma->mapped_size = aligned_virt_size;

   if (dev_addr_out)
      *dev_addr_out = PVR_DEV_ADDR_OFFSET(vma->dev_addr, virt_offset);

   return VK_SUCCESS;
}

void pvr_drm_winsys_vma_unmap(struct pvr_winsys_vma *vma)
{
   struct pvr_drm_winsys_bo *const drm_bo = to_pvr_drm_winsys_bo(vma->bo);
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(vma->bo->ws);

   struct drm_pvr_ioctl_vm_unmap_args args = {
      .vm_context_handle = drm_ws->vm_context,
      .device_addr = vma->dev_addr.addr,
      .size = vma->mapped_size,
   };

   /* Address should be mapped. */
   assert(vma->bo);

   pvr_ioctlf(drm_ws->base.render_fd,
              DRM_IOCTL_PVR_VM_UNMAP,
              &args,
              VK_ERROR_UNKNOWN,
              "Unmap failed");

   pvr_drm_buffer_release(drm_bo);

   vma->bo = NULL;
}
