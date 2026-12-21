/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

#include "pvr_srv_sync.h"
#include "util/os_time.h"
#include "vk_sync.h"

extern int __real_pthread_cond_broadcast(pthread_cond_t *cond);

static uint32_t g_broadcast_calls = 0U;

int __wrap_pthread_cond_broadcast(pthread_cond_t *cond);
int __wrap_pthread_cond_broadcast(pthread_cond_t *cond)
{
   __atomic_fetch_add(&g_broadcast_calls, 1U, __ATOMIC_RELAXED);
   return __real_pthread_cond_broadcast(cond);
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

int main(void)
{
   test_zero_waiters_and_fd_lifetime();
   test_active_waiter_wake_paths();
   printf("PASS: pvr_srv_sync waiter-count broadcast elision, wake paths, and fd lifetime\n");
   return 0;
}
