/* SPDX-License-Identifier: MIT */

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <stdarg.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "drm-uapi/pvr_drm.h"
#include "powervr/pvr_drm_bo.h"
#include "pvr_winsys_helper.h"

static int retained_fd = -1;
static unsigned sync_count;
static uint64_t expected_sync_flags[8];
static unsigned expected_sync_count;

int __wrap_drmPrimeFDToHandle(int render_fd, int prime_fd, uint32_t *handle);
int __wrap_ioctl(int fd, unsigned long request, ...);
int __wrap_drmIoctl(int fd, unsigned long request, void *arg);

int __wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   assert(fcntl(fd, F_GETFD) >= 0);
   if (request == DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET) {
      struct drm_pvr_ioctl_get_bo_mmap_offset_args *offset = arg;
      assert(offset->handle == 1);
      offset->offset = 0;
   } else {
      assert(request == DRM_IOCTL_GEM_CLOSE && ((struct drm_gem_close *)arg)->handle == 1);
   }
   return 0;
}

int __wrap_drmPrimeFDToHandle(int render_fd, int prime_fd, uint32_t *handle)
{
   (void)render_fd;
   assert(fcntl(prime_fd, F_GETFD) >= 0);
   *handle = 1;
   return 0;
}

int __wrap_ioctl(int fd, unsigned long request, ...)
{
   assert(request == DMA_BUF_IOCTL_SYNC);
   if (retained_fd < 0)
      retained_fd = fd;
   int flags = fcntl(fd, F_GETFD);
   assert(fd == retained_fd && flags >= 0 && (flags & FD_CLOEXEC));
   va_list args;
   va_start(args, request);
   const struct dma_buf_sync *sync = va_arg(args, struct dma_buf_sync *);
   va_end(args);
   if (expected_sync_count > 0U) {
      assert(sync_count < expected_sync_count);
      assert(sync->flags == expected_sync_flags[sync_count]);
   } else {
      assert(sync->flags == (DMA_BUF_SYNC_RW |
                             (sync_count == 0 ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END)));
   }
   sync_count++;
   return 0;
}

static void check_reimport(bool already_mapped)
{
   retained_fd = -1;
   sync_count = 0;
   struct pvr_drm_winsys ws = { 0 };
   assert(u_rwlock_init(&ws.dmabuf_bo_lock) == 0);
   util_sparse_array_init(&ws.bo_map, sizeof(struct pvr_drm_winsys_bo), 64);

   /* Stand in for a locally allocated GEM BO already in this render fd's cache. */
   struct pvr_drm_winsys_bo *cached = util_sparse_array_get(&ws.bo_map, 1);
   cached->base.ws = &ws.base;
   cached->base.size = 4096;
   cached->base.cpu_accessible = true;
   cached->handle = 1;
   cached->ref_count = 1;
   cached->dmabuf_fd = -1;
   simple_mtx_init(&cached->base.map_mtx, mtx_plain);

   FILE *file = tmpfile();
   assert(file && ftruncate(fileno(file), cached->base.size) == 0);
   ws.base.render_fd = dup(fileno(file));
   assert(ws.base.render_fd >= 0);
   if (already_mapped)
      assert(pvr_drm_winsys_buffer_map(&cached->base, NULL) == VK_SUCCESS);
   struct pvr_winsys_bo *first, *again;
   assert(pvr_drm_winsys_buffer_create_from_fd(&ws.base, fileno(file), &first) == VK_SUCCESS);
   if (already_mapped)
      assert(retained_fd == cached->dmabuf_fd && sync_count == 1);
   retained_fd = cached->dmabuf_fd;
   assert(first == &cached->base && first->is_imported && retained_fd >= 0);
   assert(retained_fd != fileno(file));
   assert(pvr_drm_winsys_buffer_create_from_fd(&ws.base, fileno(file), &again) == VK_SUCCESS);
   assert(first == again && cached->dmabuf_fd == retained_fd && cached->ref_count == 3u + already_mapped);
   fclose(file);

   if (!already_mapped)
      assert(pvr_drm_winsys_buffer_map(again, NULL) == VK_SUCCESS);

   expected_sync_flags[sync_count] = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ;
   expected_sync_flags[sync_count + 1U] = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
   expected_sync_flags[sync_count + 2U] = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
   expected_sync_count = sync_count + 3U;
   assert(pvr_drm_winsys_buffer_cpu_sync(again, true, true, false) == VK_SUCCESS);
   assert(pvr_drm_winsys_buffer_cpu_sync(again, false, true, true) == VK_SUCCESS);
   assert(pvr_drm_winsys_buffer_unmap(again, false) == VK_SUCCESS);
   assert(sync_count == expected_sync_count);
   expected_sync_count = 0U;

   assert(pvr_dmabuf_cpu_sync(-1, true, true, true) == VK_SUCCESS);

   /* Non-CPU-accessible BOs must fail closed in buffer_map without ioctl/mmap. */
   struct pvr_drm_winsys_bo non_cpu = { 0 };
   non_cpu.base.ws = &ws.base;
   non_cpu.base.size = 4096;
   non_cpu.base.cpu_accessible = false;
   assert(pvr_drm_winsys_buffer_map(&non_cpu.base, NULL) == VK_ERROR_MEMORY_MAP_FAILED);

   pvr_drm_winsys_buffer_destroy(again);
   pvr_drm_winsys_buffer_destroy(first);
   assert(cached->ref_count == 1);

   pvr_drm_winsys_buffer_destroy(&cached->base);
   assert(fcntl(retained_fd, F_GETFD) == -1 && errno == EBADF);
   close(ws.base.render_fd);
   util_sparse_array_finish(&ws.bo_map);
   u_rwlock_destroy(&ws.dmabuf_bo_lock);
}

int main(void)
{
   check_reimport(false);
   check_reimport(true);
   return 0;
}
