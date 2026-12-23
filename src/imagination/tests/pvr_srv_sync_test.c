/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include "pvr_device.h"
#include "pvr_macros.h"
#include "pvr_srv_sync.h"
#include "util/log.h"
#include "util/os_time.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_sync.h"

extern int __real_pthread_cond_broadcast(pthread_cond_t *cond);

static uint32_t g_broadcast_calls = 0U;

int __wrap_pthread_cond_broadcast(pthread_cond_t *cond);
int __wrap_pthread_cond_broadcast(pthread_cond_t *cond)
{
   __atomic_fetch_add(&g_broadcast_calls, 1U, __ATOMIC_RELAXED);
   return __real_pthread_cond_broadcast(cond);
}

static uint32_t g_yield_calls = 0U;

int __wrap_sched_yield(void);
int __wrap_sched_yield(void)
{
   __atomic_fetch_add(&g_yield_calls, 1U, __ATOMIC_RELAXED);
   return 0;
}

static uint32_t g_ppoll_calls = 0U;
static uint32_t g_ppoll_max_nfds = 0U;

/* Fail this many ppoll() calls with this errno. */
static uint32_t g_ppoll_failures = 0U;
static int g_ppoll_errno = 0;

int __real_ppoll(struct pollfd *fds,
                 nfds_t nfds,
                 const struct timespec *timeout,
                 const sigset_t *sigmask);
int __wrap_ppoll(struct pollfd *fds,
                 nfds_t nfds,
                 const struct timespec *timeout,
                 const sigset_t *sigmask);
int __wrap_ppoll(struct pollfd *fds,
                 nfds_t nfds,
                 const struct timespec *timeout,
                 const sigset_t *sigmask)
{
   g_ppoll_max_nfds = MAX2(g_ppoll_max_nfds, (uint32_t)nfds);
   __atomic_fetch_add(&g_ppoll_calls, 1U, __ATOMIC_RELEASE);
   if (g_ppoll_failures > 0U) {
      g_ppoll_failures--;
      errno = g_ppoll_errno;
      return -1;
   }
   return __real_ppoll(fds, nfds, timeout, sigmask);
}

/* Pipes stand in for sync files. This is their status once readable. */
static int32_t g_fence_status = 1;

/* Fail to get the status with this errno instead. */
static int g_fence_errno = 0;

int __wrap_ioctl(int fd, unsigned long request, ...);
int __wrap_ioctl(int fd, unsigned long request, ...)
{
   va_list ap;
   va_start(ap, request);
   struct pvr_sync_file_info_uapi *info = va_arg(ap, void *);
   va_end(ap);

   (void)fd;
   assert(request == (unsigned long)PVR_SYNC_IOC_FILE_INFO);
   if (g_fence_errno != 0) {
      errno = g_fence_errno;
      return -1;
   }
   info->status = g_fence_status;
   return 0;
}

/* Satisfy pvr_srv_sync_export_sync_file() without pulling in the full winsys. */
struct pvr_device;
VkResult pvr_srv_sync_get_presignaled_sync(struct pvr_device *device,
                                           struct pvr_srv_sync **sync_out);
VkResult pvr_srv_sync_get_presignaled_sync(struct pvr_device *device,
                                           struct pvr_srv_sync **sync_out)
{
   (void)device;
   (void)sync_out;
   return VK_ERROR_EXTENSION_NOT_PRESENT;
}

static void assert_fd_closed(int fd)
{
   errno = 0;
   assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
}

struct waiter_ctx {
   struct vk_sync *sync;
   VkResult result;
   uint32_t started;
   uint32_t done;
};

static void *waiter_thread(void *arg)
{
   struct waiter_ctx *ctx = (struct waiter_ctx *)arg;
   struct vk_sync_wait wait = {
      .sync = ctx->sync,
      .stage_mask = ~0ULL,
      .wait_value = 0ULL,
   };

   __atomic_store_n(&ctx->started, 1U, __ATOMIC_RELEASE);
   ctx->result = pvr_srv_sync_type.wait_many(NULL,
                                             1U,
                                             &wait,
                                             VK_SYNC_WAIT_COMPLETE,
                                             UINT64_MAX);
   __atomic_store_n(&ctx->done, 1U, __ATOMIC_RELEASE);
   return NULL;
}

static void wait_until_sleeping(struct pvr_srv_sync *srv_sync,
                                struct waiter_ctx *ctx)
{
   while (__atomic_load_n(&ctx->started, __ATOMIC_ACQUIRE) == 0U)
      os_time_sleep(100);

   for (int i = 0; i < 500; i++) {
      mtx_lock(&srv_sync->mtx);
      const uint32_t w = srv_sync->waiters;
      mtx_unlock(&srv_sync->mtx);
      if (w > 0U)
         return;
      os_time_sleep(200);
   }
   assert(!"waiter thread never entered cond wait");
}

static void test_zero_waiters_and_fd_lifetime(void)
{
   struct pvr_srv_sync a = { .base.type = &pvr_srv_sync_type };
   struct pvr_srv_sync b = { .base.type = &pvr_srv_sync_type };
   int p1[2], p2[2];

   assert(pvr_srv_sync_type.init(NULL, &a.base, 0U) == VK_SUCCESS);
   assert(pvr_srv_sync_type.init(NULL, &b.base, 0U) == VK_SUCCESS);
   assert(a.waiters == 0U);
   assert(b.waiters == 0U);

   assert(pipe(p1) == 0);
   assert(pipe(p2) == 0);
   close(p1[1]);
   close(p2[1]);

   __atomic_store_n(&g_broadcast_calls, 0U, __ATOMIC_RELAXED);

   /* Zero waiters: set_sync_payload, signal, move, and reset skip broadcast. */
   pvr_srv_set_sync_payload(&a, p1[0]);
   assert(a.fd == p1[0] && !a.signaled);
   assert(__atomic_load_n(&g_broadcast_calls, __ATOMIC_RELAXED) == 0U);

   /* Replacing payload closes the previous fd without an extra reset call. */
   pvr_srv_set_sync_payload(&a, p2[0]);
   assert(a.fd == p2[0] && !a.signaled);
   assert_fd_closed(p1[0]);
   assert(__atomic_load_n(&g_broadcast_calls, __ATOMIC_RELAXED) == 0U);

   assert(pvr_srv_sync_type.move(NULL, &b.base, &a.base) == VK_SUCCESS);
   assert(a.fd == -1 && !a.signaled);
   assert(b.fd == p2[0] && !b.signaled);
   assert(__atomic_load_n(&g_broadcast_calls, __ATOMIC_RELAXED) == 0U);

   /* reset closes the live fd and clears signaled with zero broadcasts. */
   assert(pvr_srv_sync_type.reset(NULL, &b.base) == VK_SUCCESS);
   assert(b.fd == -1 && !b.signaled);
   assert_fd_closed(p2[0]);
   assert(__atomic_load_n(&g_broadcast_calls, __ATOMIC_RELAXED) == 0U);

   /* signal with zero waiters skips broadcast and marks signaled. */
   assert(pvr_srv_sync_type.signal(NULL, &b.base, 0U) == VK_SUCCESS);
   assert(b.signaled && b.fd == -1);
   assert(__atomic_load_n(&g_broadcast_calls, __ATOMIC_RELAXED) == 0U);

   /* set_sync_payload(-1) marks signaled with zero broadcasts. */
   pvr_srv_set_sync_payload(&a, -1);
   assert(a.signaled && a.fd == -1);
   assert(__atomic_load_n(&g_broadcast_calls, __ATOMIC_RELAXED) == 0U);

   pvr_srv_sync_type.finish(NULL, &a.base);
   pvr_srv_sync_type.finish(NULL, &b.base);
}

static void test_active_waiter_wake_paths(void)
{
   /* 1. Wake via pvr_srv_set_sync_payload(-1). */
   {
      struct pvr_srv_sync s = { .base.type = &pvr_srv_sync_type };
      assert(pvr_srv_sync_type.init(NULL, &s.base, 0U) == VK_SUCCESS);
      __atomic_store_n(&g_broadcast_calls, 0U, __ATOMIC_RELAXED);

      struct waiter_ctx ctx = { .sync = &s.base };
      pthread_t th;
      assert(pthread_create(&th, NULL, waiter_thread, &ctx) == 0);
      wait_until_sleeping(&s, &ctx);

      pvr_srv_set_sync_payload(&s, -1);
      assert(pthread_join(th, NULL) == 0);
      assert(ctx.result == VK_SUCCESS && ctx.done == 1U);
      assert(s.waiters == 0U);
      assert(__atomic_load_n(&g_broadcast_calls, __ATOMIC_RELAXED) >= 1U);

      pvr_srv_sync_type.finish(NULL, &s.base);
   }

   /* 2. Wake via pvr_srv_sync_type.signal(). */
   {
      struct pvr_srv_sync s = { .base.type = &pvr_srv_sync_type };
      assert(pvr_srv_sync_type.init(NULL, &s.base, 0U) == VK_SUCCESS);
      __atomic_store_n(&g_broadcast_calls, 0U, __ATOMIC_RELAXED);

      struct waiter_ctx ctx = { .sync = &s.base };
      pthread_t th;
      assert(pthread_create(&th, NULL, waiter_thread, &ctx) == 0);
      wait_until_sleeping(&s, &ctx);

      assert(pvr_srv_sync_type.signal(NULL, &s.base, 0U) == VK_SUCCESS);
      assert(pthread_join(th, NULL) == 0);
      assert(ctx.result == VK_SUCCESS && ctx.done == 1U);
      assert(s.waiters == 0U);
      assert(__atomic_load_n(&g_broadcast_calls, __ATOMIC_RELAXED) >= 1U);

      pvr_srv_sync_type.finish(NULL, &s.base);
   }

   /* 3. Wake via pvr_srv_sync_type.move(). */
   {
      struct pvr_srv_sync src = { .base.type = &pvr_srv_sync_type };
      struct pvr_srv_sync dst = { .base.type = &pvr_srv_sync_type };
      assert(pvr_srv_sync_type.init(NULL, &src.base, 1U) == VK_SUCCESS);
      assert(pvr_srv_sync_type.init(NULL, &dst.base, 0U) == VK_SUCCESS);
      __atomic_store_n(&g_broadcast_calls, 0U, __ATOMIC_RELAXED);

      struct waiter_ctx ctx = { .sync = &dst.base };
      pthread_t th;
      assert(pthread_create(&th, NULL, waiter_thread, &ctx) == 0);
      wait_until_sleeping(&dst, &ctx);

      assert(pvr_srv_sync_type.move(NULL, &dst.base, &src.base) == VK_SUCCESS);
      assert(pthread_join(th, NULL) == 0);
      assert(ctx.result == VK_SUCCESS && ctx.done == 1U);
      assert(dst.waiters == 0U);
      assert(__atomic_load_n(&g_broadcast_calls, __ATOMIC_RELAXED) >= 1U);

      pvr_srv_sync_type.finish(NULL, &src.base);
      pvr_srv_sync_type.finish(NULL, &dst.base);
   }
}

#define MSEC 1000000ULL
#define ANY_MAX_SYNCS 20U

struct any_test {
   struct pvr_srv_sync syncs[ANY_MAX_SYNCS];
   struct vk_sync_wait waits[ANY_MAX_SYNCS];
   int write_fds[ANY_MAX_SYNCS];
   uint32_t count;
   int first_free_fd;
};

static int first_free_fd(void)
{
   const int fd = dup(STDOUT_FILENO);
   assert(fd >= 0);
   close(fd);
   return fd;
}

/* The first payload_count syncs get an fd, the others stay without payload. */
static void any_init(struct any_test *t, uint32_t count, uint32_t payload_count)
{
   memset(t, 0, sizeof(*t));
   t->count = count;
   t->first_free_fd = first_free_fd();
   for (uint32_t i = 0U; i < count; i++) {
      t->syncs[i].base.type = &pvr_srv_sync_type;
      assert(pvr_srv_sync_type.init(NULL, &t->syncs[i].base, 0U) == VK_SUCCESS);
      t->waits[i].sync = &t->syncs[i].base;
      t->write_fds[i] = -1;
      if (i < payload_count) {
         int p[2];
         assert(pipe(p) == 0);
         pvr_srv_set_sync_payload(&t->syncs[i], p[0]);
         t->write_fds[i] = p[1];
      }
   }
   g_yield_calls = 0U;
   g_ppoll_max_nfds = 0U;
   g_ppoll_failures = 0U;
   __atomic_store_n(&g_ppoll_calls, 0U, __ATOMIC_RELEASE);
}

static void any_finish(struct any_test *t)
{
   /* The wait must never go back to spinning. */
   assert(g_yield_calls == 0U);
   for (uint32_t i = 0U; i < t->count; i++) {
      if (t->write_fds[i] >= 0)
         close(t->write_fds[i]);
      pvr_srv_sync_type.finish(NULL, &t->syncs[i].base);
   }
   assert(first_free_fd() == t->first_free_fd);
}

static VkResult any_wait(struct any_test *t,
                         struct vk_device *device,
                         uint64_t abs_timeout_ns)
{
   return pvr_srv_sync_type.wait_many(device,
                                      t->count,
                                      t->waits,
                                      VK_SYNC_WAIT_COMPLETE | VK_SYNC_WAIT_ANY,
                                      abs_timeout_ns);
}

static uint64_t thread_cpu_ns(void)
{
   struct timespec ts;
   assert(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

struct any_signaler {
   struct any_test *t;
   uint32_t idx;
   uint64_t delay_us;
   struct vk_device *lose_device;
};

/* Acts once the waiter is asleep, or after a few seconds if it never sleeps. */
static void *any_signal_thread(void *arg)
{
   struct any_signaler *s = arg;

   for (uint32_t i = 0U; i < 20000U; i++) {
      if (__atomic_load_n(&g_ppoll_calls, __ATOMIC_ACQUIRE) > 0U)
         break;
      os_time_sleep(100);
   }
   os_time_sleep(s->delay_us);

   if (s->lose_device)
      p_atomic_set(&s->lose_device->_lost.lost, 1);
   else if (s->t->write_fds[s->idx] >= 0)
      assert(write(s->t->write_fds[s->idx], "x", 1) == 1);
   else
      assert(pvr_srv_sync_type.signal(NULL, s->t->waits[s->idx].sync, 0U) ==
             VK_SUCCESS);
   return NULL;
}

static void test_wait_any_signal(void)
{
   const struct {
      uint32_t count, payload_count, idx;
   } cases[] = {
      { 2U, 2U, 1U },
      { 3U, 3U, 0U },
      { ANY_MAX_SYNCS, ANY_MAX_SYNCS, ANY_MAX_SYNCS - 1U },
      /* Some or all syncs have no payload yet. */
      { 3U, 2U, 1U },
      { 3U, 2U, 2U },
      { 2U, 0U, 1U },
   };

   for (uint32_t i = 0U; i < ARRAY_SIZE(cases); i++) {
      struct any_test t;
      any_init(&t, cases[i].count, cases[i].payload_count);

      struct any_signaler s = { &t, cases[i].idx, 40000U, NULL };
      pthread_t th;
      const uint64_t start_ns = os_time_get_nano();
      const uint64_t start_cpu_ns = thread_cpu_ns();
      assert(pthread_create(&th, NULL, any_signal_thread, &s) == 0);
      assert(any_wait(&t, NULL, UINT64_MAX) == VK_SUCCESS);
      const uint64_t cpu_ns = thread_cpu_ns() - start_cpu_ns;
      const uint64_t elapsed_ns = (uint64_t)os_time_get_nano() - start_ns;
      assert(pthread_join(th, NULL) == 0);

      /* Sleeps are at most 100 ms, or 1 ms with a sync without payload. */
      const uint64_t sleep_ns =
         cases[i].payload_count == cases[i].count ? 100U * MSEC : MSEC;
      assert(elapsed_ns >= 40U * MSEC);
      assert(g_ppoll_calls <= elapsed_ns / sleep_ns + 1U);
      assert(g_ppoll_max_nfds == cases[i].payload_count);
      assert(cpu_ns < elapsed_ns / 2U);

      any_finish(&t);
   }
}

static void test_wait_any_timeout(void)
{
   const uint64_t timeouts_ns[] = { 300000U, 5500000U, 30U * MSEC };
   struct any_test t;

   for (uint32_t pending = 0U; pending < 2U; pending++) {
      any_init(&t, 2U, 2U - pending);

      /* Zero, and already expired: never sleeps. */
      assert(any_wait(&t, NULL, 0U) == VK_TIMEOUT);
      assert(any_wait(&t, NULL, 1U) == VK_TIMEOUT);
      assert(g_ppoll_calls == 0U);

      for (uint32_t i = 0U; i < ARRAY_SIZE(timeouts_ns); i++) {
         g_ppoll_calls = 0U;
         const uint64_t deadline_ns =
            (uint64_t)os_time_get_nano() + timeouts_ns[i];
         assert(any_wait(&t, NULL, deadline_ns) == VK_TIMEOUT);
         assert((uint64_t)os_time_get_nano() >= deadline_ns);
         assert(g_ppoll_calls <= (pending ? timeouts_ns[i] / MSEC : 0U) + 1U);
      }

      /* Ready syncs win over an expired deadline. */
      assert(write(t.write_fds[0], "x", 1) == 1);
      g_ppoll_calls = 0U;
      assert(any_wait(&t, NULL, 0U) == VK_SUCCESS);
      assert(any_wait(&t, NULL, 1U) == VK_SUCCESS);
      assert(any_wait(&t, NULL, UINT64_MAX) == VK_SUCCESS);
      assert(g_ppoll_calls == 0U);
      any_finish(&t);
   }
}

static void test_wait_any_poll_failures(void)
{
   const int errnos[] = { EINTR, EAGAIN, EINVAL, ENOMEM };

   for (uint32_t i = 0U; i < ARRAY_SIZE(errnos); i++) {
      struct any_test t;
      any_init(&t, 2U, 2U);

      /* Neither an error nor an early timeout. */
      g_ppoll_errno = errnos[i];
      g_ppoll_failures = 3U;
      const uint64_t deadline_ns = (uint64_t)os_time_get_nano() + 20U * MSEC;
      assert(any_wait(&t, NULL, deadline_ns) == VK_TIMEOUT);
      assert((uint64_t)os_time_get_nano() >= deadline_ns);

      g_ppoll_calls = 0U;
      g_ppoll_failures = 3U;
      struct any_signaler s = { &t, 0U, 0U, NULL };
      pthread_t th;
      assert(pthread_create(&th, NULL, any_signal_thread, &s) == 0);
      assert(any_wait(&t, NULL, UINT64_MAX) == VK_SUCCESS);
      assert(pthread_join(th, NULL) == 0);
      any_finish(&t);
   }

   /* Out of file descriptors: falls back to checking every millisecond. */
   struct any_test t;
   struct rlimit orig_limit;
   any_init(&t, 3U, 3U);
   assert(getrlimit(RLIMIT_NOFILE, &orig_limit) == 0);
   struct rlimit limit = orig_limit;
   limit.rlim_cur = 3U;
   assert(setrlimit(RLIMIT_NOFILE, &limit) == 0);
   struct any_signaler s = { &t, 2U, 5000U, NULL };
   pthread_t th;
   assert(pthread_create(&th, NULL, any_signal_thread, &s) == 0);
   assert(any_wait(&t, NULL, UINT64_MAX) == VK_SUCCESS);
   assert(pthread_join(th, NULL) == 0);
   assert(g_ppoll_max_nfds == 0U);
   assert(setrlimit(RLIMIT_NOFILE, &orig_limit) == 0);
   any_finish(&t);
}

/* A device without debug callbacks, as in almost every application. */
static struct pvr_device device;

static void device_init(void)
{
   static struct vk_instance instance;
   static struct vk_physical_device pdevice;
   static struct pvr_winsys ws;

   list_inithead(&instance.debug_report.callbacks);
   list_inithead(&instance.debug_utils.callbacks);
   mtx_init(&instance.debug_report.callbacks_mutex, mtx_plain);
   mtx_init(&instance.debug_utils.callbacks_mutex, mtx_plain);
   pdevice.instance = &instance;
   device.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   device.vk.base.device = &device.vk;
   device.vk.physical = &pdevice;
   list_inithead(&device.vk.queues);
   device.ws = &ws;
}

static void test_wait_any_device_loss(void)
{
   struct any_test t;

   /* Flagged by another thread while the fences stay unsignaled. */
   any_init(&t, 2U, 2U);
   struct any_signaler s = { &t, 0U, 0U, &device.vk };
   pthread_t th;
   assert(pthread_create(&th, NULL, any_signal_thread, &s) == 0);
   assert(any_wait(&t, &device.vk, UINT64_MAX) == VK_ERROR_DEVICE_LOST);
   assert(pthread_join(th, NULL) == 0);
   any_finish(&t);
   device.vk._lost.lost = 0;

   /* A fence completes with an error. */
   any_init(&t, 2U, 2U);
   g_fence_status = -EIO;
   s = (struct any_signaler){ &t, 1U, 0U, NULL };
   assert(pthread_create(&th, NULL, any_signal_thread, &s) == 0);
   assert(any_wait(&t, &device.vk, UINT64_MAX) == VK_ERROR_DEVICE_LOST);
   assert(pthread_join(th, NULL) == 0);
   assert(p_atomic_read(&device.ws->device_lost) != 0);
   assert(vk_device_is_lost_no_report(&device.vk));
   g_fence_status = 1;
   any_finish(&t);
   device.vk._lost.lost = 0;
   device.vk._lost.reported = false;
}

/* Returns how often the text was logged since the last call with NULL. */
static uint32_t log_count(const char *path, const char *text)
{
   static long start = 0;
   char line[512];
   uint32_t count = 0U;
   FILE *f = fopen(path, "r");
   assert(f);

   if (!text) {
      assert(fseek(f, 0, SEEK_END) == 0);
      start = ftell(f);
   } else {
      assert(fseek(f, start, SEEK_SET) == 0);
      /* Debug builds log some of this as a warning, too. */
      while (fgets(line, sizeof(line), f))
         count += strstr(line, "error: ") && strstr(line, text);
   }
   fclose(f);
   return count;
}

/* The reason for a device loss has to be in the log of release builds, once. */
static void test_device_loss_is_logged(const char *log_path)
{
   const struct {
      int32_t status;
      int ioctl_errno;
      bool close_fd;
      const char *detail, *reason;
   } cases[] = {
      { -EIO, 0, false, "fence status -5", "sync poll failed (5)" },
      { 1, ENOTTY, false, "ioctl errno 25", "sync poll failed (5)" },
      /* Something else closed the descriptor. */
      { 1, 0, true, "(not open)", "sync poll failed (22)" },
   };

   for (uint32_t i = 0U; i < ARRAY_SIZE(cases); i++) {
      struct any_test t;
      any_init(&t, 1U, 1U);
      struct pvr_srv_sync *srv_sync = to_srv_sync(t.waits[0].sync);

      log_count(log_path, NULL);
      assert(any_wait(&t, &device.vk, 0U) == VK_TIMEOUT);
      assert(log_count(log_path, "") == 0U);

      g_fence_status = cases[i].status;
      g_fence_errno = cases[i].ioctl_errno;
      if (cases[i].close_fd)
         assert(close(srv_sync->fd) == 0);
      else
         assert(write(t.write_fds[0], "x", 1) == 1);

      assert(any_wait(&t, &device.vk, 0U) == VK_ERROR_DEVICE_LOST);
      assert(log_count(log_path, cases[i].detail) == 1U);
      assert(log_count(log_path, cases[i].reason) == 1U);
      assert(log_count(log_path, "pvr_srv_sync.c:") == 1U);

      /* Later errors are only a consequence. */
      assert(any_wait(&t, &device.vk, 0U) == VK_ERROR_DEVICE_LOST);
      assert(log_count(log_path, "device lost: ") == 1U);

      g_fence_status = 1;
      g_fence_errno = 0;
      if (cases[i].close_fd)
         srv_sync->fd = -1;
      any_finish(&t);
      device.vk._lost.lost = 0;
      device.vk._lost.reported = false;
   }

   /* The runtime marks queues as lost, too. */
   static struct vk_queue queue;
   queue.base.type = VK_OBJECT_TYPE_QUEUE;
   queue.base.device = &device.vk;
   log_count(log_path, NULL);
   for (uint32_t i = 0U; i < 2U; i++) {
      assert(vk_queue_set_lost(&queue, "reason %d", 42) ==
             VK_ERROR_DEVICE_LOST);
   }
   assert(log_count(log_path, "queue lost: reason 42") == 1U);
   device.vk._lost.lost = 0;

   /* A fence which is checked over and over must not flood the log. */
   g_fence_status = -EIO;
   log_count(log_path, NULL);
   for (uint32_t i = 0U; i < 1000U; i++)
      assert(pvr_sync_fd_check_status(0) == -1 && errno == EIO);
   const uint32_t logged = log_count(log_path, "sync fd 0: fence status -5");
   assert(logged >= 1U && logged <= 8U);
   g_fence_status = 1;
}

int main(void)
{
   char log_path[] = "/tmp/pvr_srv_sync_test_XXXXXX";
   const int log_fd = mkstemp(log_path);
   assert(log_fd >= 0);
   close(log_fd);
   setenv("MESA_LOG_FILE", log_path, 1);
   /* Open it now, as the tests check for leaked descriptors. */
   mesa_loge("start");

   device_init();
   test_zero_waiters_and_fd_lifetime();
   test_active_waiter_wake_paths();
   test_wait_any_signal();
   test_wait_any_timeout();
   test_wait_any_poll_failures();
   test_wait_any_device_loss();
   test_device_loss_is_logged(log_path);
   unlink(log_path);
   printf("PASS: pvr_srv_sync device loss reasons in the log\n");
   printf("PASS: pvr_srv_sync wait-any sleeps, deadlines, poll failures, and device loss\n");
   printf("PASS: pvr_srv_sync waiter-count broadcast elision, wake paths, and fd lifetime\n");
   return 0;
}
