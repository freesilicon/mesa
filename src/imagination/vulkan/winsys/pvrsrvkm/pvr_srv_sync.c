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

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <poll.h>
#include <vulkan/vulkan.h>

#include "pvr_device.h"
#include "pvr_macros.h"
#include "pvr_srv.h"
#include "pvr_srv_job_common.h"
#include "pvr_srv_sync.h"
#include "volcanic/pvr_volcanic_diag_telemetry.h"
#include "util/libsync.h"
#include "util/macros.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/stack_array.h"
#include "util/timespec.h"
#include "vk_alloc.h"
#include "vk_device.h"
#include "vk_log.h"
#include "vk_sync.h"
#include "vk_util.h"

static VkResult pvr_srv_sync_init(struct vk_device *device,
                                  struct vk_sync *sync,
                                  uint64_t initial_value)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);

   if (mtx_init(&srv_sync->mtx, mtx_plain) != thrd_success)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (u_cnd_monotonic_init(&srv_sync->cond) != thrd_success) {
      mtx_destroy(&srv_sync->mtx);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   srv_sync->signaled = initial_value ? true : false;
   srv_sync->waiters = 0U;
   srv_sync->fd = -1;

   return VK_SUCCESS;
}

void pvr_srv_sync_finish(struct vk_device *device, struct vk_sync *sync)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);

   assert(srv_sync->waiters == 0U);
   if (srv_sync->fd != -1)
      close(srv_sync->fd);
   u_cnd_monotonic_destroy(&srv_sync->cond);
   mtx_destroy(&srv_sync->mtx);
}

/* Note: function closes the fd. */
static void pvr_set_sync_state(struct pvr_srv_sync *srv_sync, bool signaled)
{
   mtx_lock(&srv_sync->mtx);
   if (srv_sync->fd != -1) {
      close(srv_sync->fd);
      srv_sync->fd = -1;
   }

   srv_sync->signaled = signaled;
   if (signaled && srv_sync->waiters > 0U)
      u_cnd_monotonic_broadcast(&srv_sync->cond);
   mtx_unlock(&srv_sync->mtx);
}

void pvr_srv_set_sync_payload(struct pvr_srv_sync *srv_sync, int payload)
{
   mtx_lock(&srv_sync->mtx);
   if (srv_sync->fd != -1)
      close(srv_sync->fd);

   srv_sync->fd = payload;
   srv_sync->signaled = (payload == -1);
   if (srv_sync->waiters > 0U)
      u_cnd_monotonic_broadcast(&srv_sync->cond);
   mtx_unlock(&srv_sync->mtx);
}

VkResult pvr_srv_sync_dup_fd(struct pvr_srv_sync *srv_sync, int *fd_out)
{
   int dup_fd = -1;

   mtx_lock(&srv_sync->mtx);
   if (srv_sync->fd >= 0) {
      dup_fd = os_dupfd_cloexec(srv_sync->fd);
      if (dup_fd < 0) {
         mtx_unlock(&srv_sync->mtx);
         return vk_errorf(NULL,
                          VK_ERROR_OUT_OF_HOST_MEMORY,
                          "dup called on wait sync failed, Errno: %s",
                          strerror(errno));
      }
   }
   mtx_unlock(&srv_sync->mtx);

   *fd_out = dup_fd;
   return VK_SUCCESS;
}

static VkResult pvr_srv_sync_signal(struct vk_device *device,
                                    struct vk_sync *sync,
                                    UNUSED uint64_t value)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);

   pvr_set_sync_state(srv_sync, true);

   return VK_SUCCESS;
}

static VkResult pvr_srv_sync_reset(struct vk_device *device,
                                   struct vk_sync *sync)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);

   pvr_set_sync_state(srv_sync, false);

   return VK_SUCCESS;
}

static inline int pvr_get_relative_time_ms(uint64_t abs_timeout_ns)
{
   uint64_t cur_time_ms;
   uint64_t abs_timeout_ms;

   if (abs_timeout_ns == 0U)
      return 0;

   if (abs_timeout_ns >= INT64_MAX) {
      /* This is treated as an infinite wait */
      return -1;
   }

   cur_time_ms = os_time_get_nano() / 1000000;
   abs_timeout_ms = abs_timeout_ns / 1000000;

   if (abs_timeout_ms <= cur_time_ms)
      return 0;

   return MIN2(abs_timeout_ms - cur_time_ms, INT_MAX);
}

static int pvr_sync_fd_wait_until(int fd, uint64_t abs_timeout_ns)
{
   struct pollfd pfd = {
      .fd = fd,
      .events = POLLIN,
   };

   for (;;) {
      const int timeout_ms = pvr_get_relative_time_ms(abs_timeout_ns);
      const int ret = poll(&pfd, 1, timeout_ms);
      if (ret > 0) {
         return pvr_sync_fd_check_revents(fd, pfd.revents);
      }
      if (ret == 0) {
         errno = ETIME;
         return -1;
      }
      if (errno != EINTR && errno != EAGAIN)
         return -1;
      if (abs_timeout_ns < (uint64_t)INT64_MAX &&
          (uint64_t)os_time_get_nano() >= abs_timeout_ns) {
         errno = ETIME;
         return -1;
      }
   }
}

static VkResult pvr_srv_sync_wait_pending_locked(struct vk_device *device,
                                                struct pvr_srv_sync *srv_sync,
                                                uint64_t abs_timeout_ns)
{
   while (!srv_sync->signaled && srv_sync->fd < 0) {
      if (device && vk_device_is_lost_no_report(device))
         return VK_ERROR_DEVICE_LOST;

      if (abs_timeout_ns == 0)
         return VK_TIMEOUT;

      uint64_t step_deadline;
      if (abs_timeout_ns >= (uint64_t)INT64_MAX) {
         step_deadline =
            (uint64_t)os_time_get_absolute_timeout(10ULL * 1000ULL * 1000ULL);
      } else {
         if ((uint64_t)os_time_get_nano() >= abs_timeout_ns)
            return VK_TIMEOUT;
         step_deadline = abs_timeout_ns;
      }

      struct timespec ts;
      timespec_from_nsec(&ts, step_deadline);
      srv_sync->waiters++;
      int ret = u_cnd_monotonic_timedwait(&srv_sync->cond, &srv_sync->mtx, &ts);
      srv_sync->waiters--;
      if (ret == thrd_timedout) {
         if (abs_timeout_ns < (uint64_t)INT64_MAX)
            break;
         continue;
      }
      if (ret != thrd_success)
         return vk_error(device, VK_ERROR_UNKNOWN);
   }

   if (srv_sync->signaled || srv_sync->fd >= 0)
      return VK_SUCCESS;

   return VK_TIMEOUT;
}

static VkResult pvr_srv_sync_mark_lost(struct vk_device *device,
                                       const char *what,
                                       int err)
{
   if (device) {
      struct pvr_device *pvr_dev = container_of(device, struct pvr_device, vk);
      if (pvr_dev->ws->is_volcanic)
         p_atomic_set(&pvr_dev->volcanic_unquiesced_loss, 1);
      p_atomic_set(&pvr_dev->ws->device_lost, 1);
   }
   return vk_device_set_lost(device, "%s (%d)", what, err);
}

static VkResult pvr_srv_sync_get_status(struct vk_device *device,
                                        struct vk_sync *wait,
                                        uint64_t abs_timeout_ns)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(wait);

   const int timeout_ms = pvr_get_relative_time_ms(abs_timeout_ns);
   if (timeout_ms == 0) {
      /* Zero-timeout queries (including timeline drain during destruction)
       * poll the existing payload FD under srv_sync->mtx to stay allocation-
       * and FD-duplication-free.
       */
      mtx_lock(&srv_sync->mtx);
      if (srv_sync->signaled) {
         assert(srv_sync->fd == -1);
         mtx_unlock(&srv_sync->mtx);
         return VK_SUCCESS;
      }
      if (srv_sync->fd < 0) {
         mtx_unlock(&srv_sync->mtx);
         return VK_TIMEOUT;
      }
      const int poll_ret = pvr_sync_fd_poll_ready(srv_sync->fd);
      const int saved_errno = errno;
      mtx_unlock(&srv_sync->mtx);

      if (poll_ret > 0)
         return VK_SUCCESS;
      if (poll_ret == 0)
         return VK_TIMEOUT;

      return pvr_srv_sync_mark_lost(device,
                                    "PVR Services sync poll failed",
                                    saved_errno);
   }

   int fd = -1;
   mtx_lock(&srv_sync->mtx);
   VkResult pending_res =
      pvr_srv_sync_wait_pending_locked(device, srv_sync, abs_timeout_ns);
   if (pending_res != VK_SUCCESS) {
      mtx_unlock(&srv_sync->mtx);
      return pending_res;
   }
   if (srv_sync->signaled) {
      assert(srv_sync->fd == -1);
      mtx_unlock(&srv_sync->mtx);
      return VK_SUCCESS;
   }
   assert(srv_sync->fd >= 0);
   /* Fast-path already-signaled fences without dup()/close(). */
   const int fast_poll = pvr_sync_fd_poll_ready(srv_sync->fd);
   if (fast_poll > 0) {
      mtx_unlock(&srv_sync->mtx);
      return VK_SUCCESS;
   }
   if (fast_poll < 0) {
      const int saved_errno = errno;
      mtx_unlock(&srv_sync->mtx);
      return pvr_srv_sync_mark_lost(device,
                                    "PVR Services sync poll failed",
                                    saved_errno);
   }
   fd = os_dupfd_cloexec(srv_sync->fd);
   mtx_unlock(&srv_sync->mtx);

   if (fd < 0)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = VK_SUCCESS;
   if (pvr_sync_fd_wait_until(fd, abs_timeout_ns)) {
      if (errno == ETIME) {
         result = VK_TIMEOUT;
      } else if (errno == ENOMEM) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else {
         result = pvr_srv_sync_mark_lost(device,
                                         "PVR Services sync wait failed",
                                         errno);
      }
   }

   close(fd);
   return result;
}

/* Longest sleep while a sync has no payload yet. A signal operation submitted
 * by another thread does not wake poll().
 */
#define PVR_SRV_SYNC_ANY_PENDING_POLL_NS (1000ULL * 1000ULL)

/* Longest sleep otherwise, to notice a device loss flagged by another thread. */
#define PVR_SRV_SYNC_ANY_POLL_NS (100ULL * 1000ULL * 1000ULL)

/* Sleep until one of the syncs may have signaled, or abs_timeout_ns passed.
 * May return early, so the caller has to check the syncs again.
 */
static void pvr_srv_sync_poll_any(uint32_t wait_count,
                                  const struct vk_sync_wait *waits,
                                  uint64_t abs_timeout_ns)
{
   uint64_t max_sleep_ns = PVR_SRV_SYNC_ANY_POLL_NS;
   bool signaled = false;
   nfds_t count = 0U;

   STACK_ARRAY(struct pollfd, pfds, wait_count);

   for (uint32_t i = 0U; i < wait_count && !signaled; i++) {
      struct pvr_srv_sync *srv_sync = to_srv_sync(waits[i].sync);
      int fd = -1;

      /* Another thread may replace and close the payload during the poll. */
      mtx_lock(&srv_sync->mtx);
      signaled = srv_sync->signaled;
      if (srv_sync->fd >= 0)
         fd = os_dupfd_cloexec(srv_sync->fd);
      mtx_unlock(&srv_sync->mtx);

      if (fd >= 0 && pfds) {
         pfds[count++] = (struct pollfd){ .fd = fd, .events = POLLIN };
      } else {
         /* No payload yet, or out of resources: look again soon. */
         max_sleep_ns = PVR_SRV_SYNC_ANY_PENDING_POLL_NS;
         if (fd >= 0)
            close(fd);
      }
   }

   const uint64_t now_ns = os_time_get_nano();
   if (!signaled && now_ns < abs_timeout_ns) {
      struct timespec ts;

      /* poll() would round the timeout to milliseconds. */
      timespec_from_nsec(&ts, MIN2(abs_timeout_ns - now_ns, max_sleep_ns));
      if (ppoll(pfds, count, &ts, NULL) < 0 && errno != EINTR &&
          errno != EAGAIN) {
         /* E.g. more syncs than RLIMIT_NOFILE. */
         timespec_from_nsec(&ts,
                            MIN2(abs_timeout_ns - now_ns,
                                 PVR_SRV_SYNC_ANY_PENDING_POLL_NS));
         nanosleep(&ts, NULL);
      }
   }

   for (nfds_t i = 0U; i < count; i++)
      close(pfds[i].fd);

   STACK_ARRAY_FINISH(pfds);
}

/* abs_timeout_ns == 0 -> Get status without waiting.
 * abs_timeout_ns == ~0 -> Wait infinitely.
 * else wait for the given abs_timeout_ns in nanoseconds. */
static VkResult pvr_srv_sync_wait_many(struct vk_device *device,
                                       uint32_t wait_count,
                                       const struct vk_sync_wait *waits,
                                       enum vk_sync_wait_flags wait_flags,
                                       uint64_t abs_timeout_ns)
{
   bool wait_any = !!(wait_flags & VK_SYNC_WAIT_ANY);
   VkResult ret = VK_SUCCESS;
   struct pvr_diag_op_token diag_tok =
      (abs_timeout_ns != 0U)
         ? PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT)
         : (struct pvr_diag_op_token){ 0 };

   while (true) {
      bool have_unsignaled = false;

      for (uint32_t i = 0; i < wait_count; i++) {
         VkResult result =
            pvr_srv_sync_get_status(device,
                                    waits[i].sync,
                                    wait_any ? 0 : abs_timeout_ns);

         if (result != VK_TIMEOUT && (wait_any || result != VK_SUCCESS)) {
            ret = result;
            goto out;
         } else if (result == VK_TIMEOUT) {
            have_unsignaled = true;
         }
      }

      if (!have_unsignaled)
         break;

      if (abs_timeout_ns == 0U || os_time_get_nano() >= abs_timeout_ns) {
         ret = VK_TIMEOUT;
         goto out;
      }

      if (wait_any) {
         if (device && vk_device_is_lost_no_report(device)) {
            ret = VK_ERROR_DEVICE_LOST;
            goto out;
         }
         pvr_srv_sync_poll_any(wait_count, waits, abs_timeout_ns);
      } else {
         /* Each sync was already waited on until the deadline, to within the
          * millisecond granularity of poll().
          */
         sched_yield();
      }
   }

out:
   PVR_DIAG_OP_END(diag_tok);
   return ret;
}

static VkResult pvr_srv_sync_move(struct vk_device *device,
                                  struct vk_sync *dst,
                                  struct vk_sync *src)
{
   struct pvr_srv_sync *srv_dst_sync = to_srv_sync(dst);
   struct pvr_srv_sync *srv_src_sync = to_srv_sync(src);

   if (!(dst->flags & VK_SYNC_IS_SHARED) && !(src->flags & VK_SYNC_IS_SHARED)) {
      if (srv_dst_sync == srv_src_sync)
         return VK_SUCCESS;

      mtx_lock(&srv_src_sync->mtx);
      int moved_fd = srv_src_sync->fd;
      bool moved_signaled = srv_src_sync->signaled;
      srv_src_sync->fd = -1;
      srv_src_sync->signaled = false;
      mtx_unlock(&srv_src_sync->mtx);

      mtx_lock(&srv_dst_sync->mtx);
      if (srv_dst_sync->fd != -1)
         close(srv_dst_sync->fd);
      srv_dst_sync->fd = moved_fd;
      srv_dst_sync->signaled = moved_signaled;
      if ((moved_signaled || moved_fd >= 0) && srv_dst_sync->waiters > 0U)
         u_cnd_monotonic_broadcast(&srv_dst_sync->cond);
      mtx_unlock(&srv_dst_sync->mtx);
      return VK_SUCCESS;
   }

   UNREACHABLE("srv_sync doesn't support move for shared sync objects.");
   return VK_ERROR_UNKNOWN;
}

static VkResult pvr_srv_sync_import_sync_file(struct vk_device *device,
                                              struct vk_sync *sync,
                                              int sync_file)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);
   int fd = -1;

   if (sync_file >= 0) {
      fd = os_dupfd_cloexec(sync_file);
      if (fd < 0)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pvr_srv_set_sync_payload(srv_sync, fd);

   return VK_SUCCESS;
}

static VkResult pvr_srv_sync_export_sync_file(struct vk_device *device,
                                              struct vk_sync *sync,
                                              int *sync_file)
{
   struct pvr_srv_sync *srv_sync = to_srv_sync(sync);
   VkResult result;
   bool signaled;
   int fd = -1;

   mtx_lock(&srv_sync->mtx);
   signaled = srv_sync->signaled;
   if (!signaled && srv_sync->fd >= 0) {
      fd = os_dupfd_cloexec(srv_sync->fd);
      if (fd < 0) {
         mtx_unlock(&srv_sync->mtx);
         return vk_errorf(device,
                          VK_ERROR_OUT_OF_HOST_MEMORY,
                          "dup called on export sync failed, Errno: %s",
                          strerror(errno));
      }
   }
   mtx_unlock(&srv_sync->mtx);

   if (fd >= 0) {
      *sync_file = fd;
      return VK_SUCCESS;
   }

   if (signaled) {
      struct pvr_device *driver_device =
         container_of(device, struct pvr_device, vk);
      struct pvr_srv_sync *presignaled = NULL;

      result = pvr_srv_sync_get_presignaled_sync(driver_device, &presignaled);
      if (result == VK_SUCCESS) {
         result = pvr_srv_sync_dup_fd(presignaled, &fd);
         if (result != VK_SUCCESS)
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

         *sync_file = fd;
         return VK_SUCCESS;
      }

      /* Per Vulkan SYNC_FD semantics and Android native fence conventions,
       * -1 represents an already-signaled fence when SW sync timelines are
       * unavailable.
       */
      *sync_file = -1;
      return VK_SUCCESS;
   }

   return vk_errorf(device,
                    VK_ERROR_INVALID_EXTERNAL_HANDLE,
                    "Cannot export sync file from unsignaled PVR Services sync without a pending payload");
}

const struct vk_sync_type pvr_srv_sync_type = {
   .size = sizeof(struct pvr_srv_sync),
   /* clang-format off */
   .features = VK_SYNC_FEATURE_BINARY |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY,
   /* clang-format on */
   .init = pvr_srv_sync_init,
   .finish = pvr_srv_sync_finish,
   .signal = pvr_srv_sync_signal,
   .reset = pvr_srv_sync_reset,
   .wait_many = pvr_srv_sync_wait_many,
   .move = pvr_srv_sync_move,
   .import_sync_file = pvr_srv_sync_import_sync_file,
   .export_sync_file = pvr_srv_sync_export_sync_file,
};
