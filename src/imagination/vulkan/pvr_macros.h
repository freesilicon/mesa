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

#ifndef PVR_MACROS_H
#define PVR_MACROS_H

#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#include "util/log.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"

#ifdef HAVE_VALGRIND
#   include <valgrind/valgrind.h>
#   include <valgrind/memcheck.h>
#   define VG(x) x
#else
#   define VG(x) ((void)0)
#endif

/**
 * Print a FINISHME message, including its source location.
 *
 * Suppressed when PVR_IGNORE_FINISHME_WARNINGS environment variable is set.
 */
#define pvr_finishme(format, ...)              \
   do {                                        \
      static bool reported = false;            \
      if (!reported) {                         \
         if (!debug_get_bool_option("PVR_IGNORE_FINISHME_WARNINGS", false)) { \
            mesa_logw("%s:%d: FINISHME: " format, \
                      __FILE__,                \
                      __LINE__,                \
                      ##__VA_ARGS__);          \
         }                                     \
         reported = true;                      \
      }                                        \
   } while (false)

#define PVR_WRITE(_buffer, _value, _offset, _max)                \
   do {                                                          \
      __typeof__(_value) __value = _value;                       \
      uint64_t __offset = _offset;                               \
      uint32_t __nr_dwords = sizeof(__value) / sizeof(uint32_t); \
      static_assert(__same_type(*_buffer, __value),              \
                    "Buffer and value type mismatch");           \
      assert((__offset + __nr_dwords) <= (_max));                \
      assert((__offset % __nr_dwords) == 0U);                    \
      _buffer[__offset / __nr_dwords] = __value;                 \
   } while (0)

#define PVR_ARCH_NAME(name, arch) pvr_##arch##_##name

#define PVR_ARCH_DISPATCH(name, arch, ...)           \
   do {                                              \
      switch (arch) {                                \
      case PVR_DEVICE_ARCH_ROGUE:                    \
         PVR_ARCH_NAME(name, rogue)(__VA_ARGS__);    \
         break;                                      \
      case PVR_DEVICE_ARCH_VOLCANIC:                 \
         PVR_ARCH_NAME(name, volcanic)(__VA_ARGS__); \
         break;                                      \
      default:                                       \
         UNREACHABLE("Unsupported architecture");    \
      }                                              \
   } while (0)

#define PVR_ARCH_DISPATCH_RET(name, arch, ret, ...)        \
   do {                                                    \
      switch (arch) {                                      \
      case PVR_DEVICE_ARCH_ROGUE:                          \
         ret = PVR_ARCH_NAME(name, rogue)(__VA_ARGS__);    \
         break;                                            \
      case PVR_DEVICE_ARCH_VOLCANIC:                       \
         ret = PVR_ARCH_NAME(name, volcanic)(__VA_ARGS__); \
         break;                                            \
      default:                                             \
         UNREACHABLE("Unsupported architecture");          \
      }                                                    \
   } while (0)

#if defined(PVR_BUILD_ARCH_ROGUE)
#   define PVR_PER_ARCH(name) PVR_ARCH_NAME(name, rogue)
#elif defined(PVR_BUILD_ARCH_VOLCANIC)
#   define PVR_PER_ARCH(name) PVR_ARCH_NAME(name, volcanic)
#endif

static inline void pvr_cpu_to_device_barrier(void)
{
#if defined(__aarch64__)
   __asm__ volatile("dsb sy" ::: "memory");
#elif defined(__arm__) && defined(__ARM_ARCH) && (__ARM_ARCH >= 7)
   __asm__ volatile("dsb" ::: "memory");
#else
   __sync_synchronize();
#endif
}

struct pvr_sync_file_info_uapi {
   char name[32];
   int32_t status;
   uint32_t flags;
   uint32_t num_fences;
   uint32_t pad;
   uint64_t sync_fence_info;
};
#define PVR_SYNC_IOC_FILE_INFO \
   _IOWR('>', 4, struct pvr_sync_file_info_uapi)

/* Log why a sync_file is unusable. This usually means that the device is lost,
 * and tells a failed job from a descriptor which isn't a fence any more. Idle
 * checks can hit the same fence over and over, so there is a limit.
 */
static inline void
pvr_sync_fd_log_error(int fd, const char *what, int value, const char *detail)
{
   static int count;

   if (p_atomic_inc_return(&count) <= 8)
      mesa_loge("sync fd %d: %s %d (%s)", fd, what, value, detail);
}

static inline int pvr_sync_fd_check_status(int fd)
{
   struct pvr_sync_file_info_uapi info = { 0 };
   int ret;
   do {
      ret = ioctl(fd, PVR_SYNC_IOC_FILE_INFO, &info);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   if (ret < 0 || info.status < 0) {
      if (ret < 0)
         pvr_sync_fd_log_error(fd, "ioctl errno", errno, strerror(errno));
      else
         pvr_sync_fd_log_error(fd, "fence status", info.status, "job failed");
      errno = EIO;
      return -1;
   }
   return 0;
}

/* Check a sync_file which poll() reported events for. */
static inline int pvr_sync_fd_check_revents(int fd, short revents)
{
   if (revents & (POLLERR | POLLNVAL)) {
      pvr_sync_fd_log_error(fd,
                            "poll revents",
                            revents,
                            revents & POLLNVAL ? "not open" : "error");
      errno = EINVAL;
      return -1;
   }
   return pvr_sync_fd_check_status(fd);
}

struct pvr_sync_fence_info_uapi {
   char obj_name[32];
   char driver_name[32];
   int32_t status;
   uint32_t flags;
   uint64_t timestamp_ns;
};

/* Read when a signaled sync_file completed: the CLOCK_MONOTONIC time, in
 * nanoseconds, at which the kernel signaled the last of its fences.
 *
 * Returns -1 if a fence completed with an error. Returns 0 otherwise, with
 * *time_ns_out left at 0 when the kernel has no usable time to report.
 */
static inline int pvr_sync_fd_get_signal_time(int fd, uint64_t *time_ns_out)
{
   struct pvr_sync_fence_info_uapi stack_fences[8] = { 0 };
   struct pvr_sync_fence_info_uapi *fences = stack_fences;
   struct pvr_sync_file_info_uapi info = { 0 };
   uint64_t latest_ns = 0;
   int result = 0;
   int ret;

   *time_ns_out = 0;

   /* With num_fences == 0 the kernel only reports the status and count. */
   do {
      ret = ioctl(fd, PVR_SYNC_IOC_FILE_INFO, &info);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   if (ret < 0)
      return 0;
   if (info.status < 0) {
      pvr_sync_fd_log_error(fd, "fence status", info.status, "job failed");
      return -1;
   }
   if (info.num_fences == 0)
      return 0;

   if (info.num_fences > sizeof(stack_fences) / sizeof(stack_fences[0])) {
      fences = calloc(info.num_fences, sizeof(*fences));
      if (!fences)
         return 0;
   }

   info.sync_fence_info = (uint64_t)(uintptr_t)fences;
   do {
      ret = ioctl(fd, PVR_SYNC_IOC_FILE_INFO, &info);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

   for (uint32_t i = 0; ret == 0 && i < info.num_fences; i++) {
      if (fences[i].status < 0) {
         pvr_sync_fd_log_error(fd,
                               "fence status",
                               fences[i].status,
                               "job failed");
         result = -1;
         break;
      }
      if (fences[i].status == 0 || fences[i].timestamp_ns == 0) {
         latest_ns = 0;
         break;
      }
      if (fences[i].timestamp_ns > latest_ns)
         latest_ns = fences[i].timestamp_ns;
   }

   if (fences != stack_fences)
      free(fences);
   if (result == 0)
      *time_ns_out = latest_ns;
   return result;
}

static inline int pvr_sync_fd_poll_ready(int fd)
{
   struct pollfd pfd = {
      .fd = fd,
      .events = POLLIN,
   };
   int ret = poll(&pfd, 1, 0);
   if (ret > 0) {
      if (pvr_sync_fd_check_revents(fd, pfd.revents) < 0)
         return -1;
      return 1;
   }
   if (ret == 0 || errno == EINTR || errno == EAGAIN)
      return 0;
   return -1;
}

#endif /* PVR_MACROS_H */
