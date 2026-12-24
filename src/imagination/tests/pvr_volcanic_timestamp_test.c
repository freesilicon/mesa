/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 */

/* Timestamp queries against a simulated GPU.
 *
 * The DRM shim accepts jobs but never runs them. This test interposes ioctl()
 * and poll() ahead of it to give every job a duration, and to model the
 * syncobjs and sync_files that report its completion. The driver runs
 * unmodified, and the exact time each job finished is known.
 */

#undef NDEBUG
#include <assert.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "drm-uapi/drm.h"
#include "drm-uapi/pvr_drm.h"
#include "drm-uapi/sync_file.h"
#include "util/macros.h"

#define USEC UINT64_C(1000)
#define MSEC UINT64_C(1000000)
#define SEC UINT64_C(1000000000)

static uint64_t now_ns(void)
{
   struct timespec ts;
   assert(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
   return (uint64_t)ts.tv_sec * SEC + (uint64_t)ts.tv_nsec;
}

static void sleep_ns(uint64_t ns)
{
   const struct timespec ts = {
      .tv_sec = (time_t)(ns / SEC),
      .tv_nsec = (long)(ns % SEC),
   };
   nanosleep(&ts, NULL);
}

/* --------------------------------------------------------------------------
 * Simulated GPU
 * -------------------------------------------------------------------------- */

struct sim_fence {
   struct sim_fence *next;

   /* Leaf fences. */
   uint64_t end_ns; /* The GPU finished the job. */
   uint64_t signal_ns; /* The host gets to signal the fence. */
   int32_t error;
   /* As for a kernel fence that nobody waits on, completion only gets signaled
    * on time if someone asked for it beforehand.
    */
   bool armed;
   bool signaled;
   uint64_t timestamp_ns;

   /* Merged fences. */
   uint32_t child_count;
   struct sim_fence **children;

   /* sync_file: a pipe that becomes readable on completion. */
   bool has_pipe;
   bool pipe_written;
   int pipe_fds[2];
   ino_t ino;
};

struct sim_job {
   uint64_t duration_ns;
   uint64_t host_lag_ns;
   int32_t error;
};

struct sim_kick {
   uint64_t kick_ns;
   uint64_t start_ns;
   uint64_t end_ns;
   uint64_t signal_ns;
};

#define SIM_MAX_SYNCOBJS 4096U
#define SIM_MAX_JOBS 64U

static struct {
   pthread_mutex_t mtx;
   pthread_cond_t cond;
   pthread_t irq_thread;
   bool stop;

   struct sim_fence *fences;
   struct sim_fence *syncobjs[SIM_MAX_SYNCOBJS];
   uint32_t syncobj_count;

   /* Behavior of upcoming compute and fragment jobs. */
   struct sim_job plan[SIM_MAX_JOBS];
   uint32_t plan_count;
   uint32_t plan_next;
   struct sim_kick kicks[SIM_MAX_JOBS];

   uint64_t ring_end_ns[DRM_PVR_JOB_TYPE_TRANSFER_FRAG + 1];
} sim = {
   .mtx = PTHREAD_MUTEX_INITIALIZER,
   .syncobj_count = 1U,
};

static bool sim_fence_is_signaled(const struct sim_fence *f)
{
   if (!f->child_count)
      return f->signaled;
   for (uint32_t i = 0U; i < f->child_count; i++) {
      if (!f->children[i]->signaled)
         return false;
   }
   return true;
}

static uint64_t sim_fence_end(const struct sim_fence *f)
{
   uint64_t end = f->end_ns;
   for (uint32_t i = 0U; i < f->child_count; i++)
      end = MAX2(end, f->children[i]->end_ns);
   return end;
}

static struct sim_fence *sim_fence_create(void)
{
   struct sim_fence *f = calloc(1, sizeof(*f));
   assert(f);
   f->next = sim.fences;
   sim.fences = f;
   return f;
}

static struct sim_fence *sim_fence_create_signaled(void)
{
   struct sim_fence *f = sim_fence_create();
   f->end_ns = f->signal_ns = f->timestamp_ns = now_ns();
   f->armed = f->signaled = true;
   return f;
}

static void sim_merge_leaf(struct sim_fence *m, struct sim_fence *leaf)
{
   /* Merging drops completed fences. */
   if (leaf->signaled)
      return;
   for (uint32_t i = 0U; i < m->child_count; i++) {
      if (m->children[i] == leaf)
         return;
   }
   m->children = realloc(m->children,
                         (m->child_count + 1U) * sizeof(*m->children));
   assert(m->children);
   m->children[m->child_count++] = leaf;
}

static struct sim_fence *sim_fence_merge(struct sim_fence *a,
                                         struct sim_fence *b)
{
   struct sim_fence *m = sim_fence_create();
   struct sim_fence *src[] = { a, b };
   for (uint32_t s = 0U; s < ARRAY_SIZE(src); s++) {
      if (!src[s]->child_count)
         sim_merge_leaf(m, src[s]);
      for (uint32_t i = 0U; i < src[s]->child_count; i++)
         sim_merge_leaf(m, src[s]->children[i]);
   }
   /* With nothing left, some kernels hand out a stub signaled at boot. */
   if (!m->child_count) {
      m->armed = m->signaled = true;
      m->timestamp_ns = 1U;
   }
   return m;
}

/* Signal due fences. Returns when the next armed one is due, or UINT64_MAX. */
static uint64_t sim_process(void)
{
   const uint64_t now = now_ns();
   uint64_t next = UINT64_MAX;
   bool progress = false;

   for (struct sim_fence *f = sim.fences; f; f = f->next) {
      if (f->child_count || f->signaled || !f->armed)
         continue;
      if (f->signal_ns <= now) {
         f->signaled = true;
         f->timestamp_ns = f->signal_ns;
         progress = true;
      } else {
         next = MIN2(next, f->signal_ns);
      }
   }
   for (struct sim_fence *f = sim.fences; f; f = f->next) {
      if (f->has_pipe && !f->pipe_written && sim_fence_is_signaled(f)) {
         const uint8_t b = 1U;
         assert(write(f->pipe_fds[1], &b, 1) == 1);
         f->pipe_written = true;
      }
   }
   if (progress)
      pthread_cond_broadcast(&sim.cond);
   return next;
}

static void sim_arm_leaf(struct sim_fence *f)
{
   if (f->armed)
      return;
   f->armed = true;
   /* Completion went unnoticed until now, which is what gets recorded. */
   f->signal_ns = MAX2(f->signal_ns, now_ns());
}

static void sim_fence_arm(struct sim_fence *f)
{
   if (!f->child_count)
      sim_arm_leaf(f);
   for (uint32_t i = 0U; i < f->child_count; i++)
      sim_arm_leaf(f->children[i]);
   sim_process();
   pthread_cond_broadcast(&sim.cond);
}

static void *sim_irq_thread(void *arg)
{
   pthread_mutex_lock(&sim.mtx);
   while (!sim.stop) {
      const uint64_t next = sim_process();
      if (next == UINT64_MAX) {
         pthread_cond_wait(&sim.cond, &sim.mtx);
      } else {
         const struct timespec ts = {
            .tv_sec = (time_t)(next / SEC),
            .tv_nsec = (long)(next % SEC),
         };
         pthread_cond_timedwait(&sim.cond, &sim.mtx, &ts);
      }
   }
   pthread_mutex_unlock(&sim.mtx);
   return NULL;
}

static struct sim_fence *sim_fence_from_fd(int fd)
{
   struct stat st;
   if (fstat(fd, &st) != 0 || !S_ISFIFO(st.st_mode))
      return NULL;
   for (struct sim_fence *f = sim.fences; f; f = f->next) {
      if (f->has_pipe && f->ino == st.st_ino)
         return f;
   }
   return NULL;
}

static int sim_fence_export(struct sim_fence *f)
{
   if (!f->has_pipe) {
      struct stat st;
      assert(pipe2(f->pipe_fds, O_CLOEXEC) == 0);
      assert(fstat(f->pipe_fds[0], &st) == 0);
      f->ino = st.st_ino;
      f->has_pipe = true;
      sim_process();
   }
   /* The shim's fcntl() would call back into ioctl(). */
   return (int)syscall(SYS_fcntl, f->pipe_fds[0], F_DUPFD_CLOEXEC, 0);
}

/* sync_file references still held by the driver. */
static uint32_t sim_driver_fd_count(void)
{
   DIR *dir = opendir("/proc/self/fd");
   uint32_t count = 0U;
   assert(dir);
   pthread_mutex_lock(&sim.mtx);
   for (struct dirent *e; (e = readdir(dir));) {
      if (e->d_name[0] == '.')
         continue;
      const int fd = atoi(e->d_name);
      const struct sim_fence *f = sim_fence_from_fd(fd);
      if (f && fd != f->pipe_fds[0] && fd != f->pipe_fds[1])
         count++;
   }
   pthread_mutex_unlock(&sim.mtx);
   closedir(dir);
   return count;
}

static void sim_submit_job(const struct drm_pvr_job *job)
{
   const struct drm_pvr_sync_op *ops =
      (const struct drm_pvr_sync_op *)(uintptr_t)job->sync_ops.array;
   const bool partial_render =
      job->type == DRM_PVR_JOB_TYPE_FRAGMENT &&
      (job->flags & DRM_PVR_SUBMIT_JOB_FRAG_CMD_PARTIAL_RENDER);
   struct sim_job desc = { .duration_ns = 10U * USEC };
   struct sim_kick *kick = NULL;

   assert(job->type < ARRAY_SIZE(sim.ring_end_ns));
   if (partial_render) {
      desc.duration_ns = 0U;
   } else if (job->type != DRM_PVR_JOB_TYPE_GEOMETRY &&
              sim.plan_next < sim.plan_count) {
      kick = &sim.kicks[sim.plan_next];
      desc = sim.plan[sim.plan_next++];
   }

   const uint64_t kick_ns = now_ns();
   uint64_t start = MAX2(kick_ns, sim.ring_end_ns[job->type]);
   for (uint32_t i = 0U; i < job->sync_ops.count; i++) {
      if (ops[i].flags & DRM_PVR_SYNC_OP_FLAG_SIGNAL)
         continue;
      struct sim_fence *dep = sim.syncobjs[ops[i].handle];
      assert(dep);
      start = MAX2(start, sim_fence_end(dep));
   }

   struct sim_fence *f = sim_fence_create();
   f->end_ns = start + desc.duration_ns;
   f->signal_ns = f->end_ns + desc.host_lag_ns;
   f->error = desc.error;
   sim.ring_end_ns[job->type] = f->end_ns;

   for (uint32_t i = 0U; i < job->sync_ops.count; i++) {
      if (ops[i].flags & DRM_PVR_SYNC_OP_FLAG_SIGNAL)
         sim.syncobjs[ops[i].handle] = f;
   }
   if (kick) {
      *kick = (struct sim_kick){
         .kick_ns = kick_ns,
         .start_ns = start,
         .end_ns = f->end_ns,
         .signal_ns = f->signal_ns,
      };
   }
   pthread_cond_broadcast(&sim.cond);
}

static int sim_syncobj_wait(const uint32_t *handles,
                            uint32_t count,
                            int64_t timeout_ns,
                            uint32_t flags,
                            uint32_t *first_signaled)
{
   for (;;) {
      uint32_t done = 0U;
      for (uint32_t i = 0U; i < count; i++) {
         struct sim_fence *f = sim.syncobjs[handles[i]];
         if (!f) {
            if (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT)
               continue;
            errno = EINVAL;
            return -1;
         }
         sim_fence_arm(f);
         if (sim_fence_is_signaled(f)) {
            *first_signaled = i;
            done++;
         }
      }
      if (done == count || (done && !(flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL)))
         return 0;
      if (timeout_ns <= 0 || now_ns() >= (uint64_t)timeout_ns) {
         errno = ETIME;
         return -1;
      }
      /* Bounded, so that the timeout above is honored. */
      const uint64_t step = MIN2((uint64_t)timeout_ns, now_ns() + 1U * MSEC);
      const struct timespec ts = {
         .tv_sec = (time_t)(step / SEC),
         .tv_nsec = (long)(step % SEC),
      };
      pthread_cond_timedwait(&sim.cond, &sim.mtx, &ts);
   }
}

static int sim_sync_file_info(struct sim_fence *f, struct sync_file_info *info)
{
   struct sim_fence **leaves = f->child_count ? f->children : &f;
   const uint32_t count = MAX2(f->child_count, 1U);
   struct sync_fence_info *out =
      (struct sync_fence_info *)(uintptr_t)info->sync_fence_info;

   if (info->num_fences && info->num_fences < count) {
      errno = EINVAL;
      return -1;
   }

   info->status = 1;
   for (uint32_t i = 0U; i < count; i++) {
      const struct sim_fence *leaf = leaves[i];
      const int32_t status =
         !leaf->signaled ? 0 : (leaf->error ? leaf->error : 1);
      info->status = MIN2(info->status, status);
      if (info->num_fences) {
         out[i] = (struct sync_fence_info){
            .status = status,
            .timestamp_ns = leaf->signaled ? leaf->timestamp_ns : 0U,
         };
      }
   }
   info->num_fences = count;
   return 0;
}

/* Identify an ioctl by type and number only, like the kernel. The size of its
 * argument is part of the request, and differs if libdrm was built with kernel
 * headers in which the struct has more fields than in Mesa's.
 */
#define IOCTL_ID(request)                                                      \
   _IOC(_IOC_NONE, _IOC_TYPE(request), _IOC_NR(request), 0U)

/* Returns false to pass the request on to the shim. */
static bool sim_ioctl(int fd, unsigned long request, void *arg, int *ret)
{
   *ret = 0;
   switch (IOCTL_ID(request)) {
   case IOCTL_ID(SYNC_IOC_FILE_INFO): {
      struct sim_fence *f = sim_fence_from_fd(fd);
      if (!f)
         return false;
      *ret = sim_sync_file_info(f, arg);
      return true;
   }
   case IOCTL_ID(SYNC_IOC_MERGE): {
      struct sync_merge_data *d = arg;
      struct sim_fence *a = sim_fence_from_fd(fd);
      struct sim_fence *b = sim_fence_from_fd(d->fd2);
      if (!a || !b)
         return false;
      d->fence = sim_fence_export(sim_fence_merge(a, b));
      return true;
   }
   case IOCTL_ID(DRM_IOCTL_SYNCOBJ_CREATE): {
      struct drm_syncobj_create *c = arg;
      assert(sim.syncobj_count < SIM_MAX_SYNCOBJS);
      c->handle = sim.syncobj_count++;
      sim.syncobjs[c->handle] = (c->flags & DRM_SYNCOBJ_CREATE_SIGNALED)
                                   ? sim_fence_create_signaled()
                                   : NULL;
      return true;
   }
   case IOCTL_ID(DRM_IOCTL_SYNCOBJ_DESTROY):
      sim.syncobjs[((struct drm_syncobj_destroy *)arg)->handle] = NULL;
      return true;
   case IOCTL_ID(DRM_IOCTL_SYNCOBJ_RESET):
   case IOCTL_ID(DRM_IOCTL_SYNCOBJ_SIGNAL): {
      const struct drm_syncobj_array *a = arg;
      const uint32_t *handles = (const uint32_t *)(uintptr_t)a->handles;
      const bool signal =
         IOCTL_ID(request) == IOCTL_ID(DRM_IOCTL_SYNCOBJ_SIGNAL);
      for (uint32_t i = 0U; i < a->count_handles; i++) {
         sim.syncobjs[handles[i]] = signal ? sim_fence_create_signaled() : NULL;
      }
      pthread_cond_broadcast(&sim.cond);
      return true;
   }
   case IOCTL_ID(DRM_IOCTL_SYNCOBJ_TRANSFER): {
      const struct drm_syncobj_transfer *t = arg;
      struct sim_fence *src = sim.syncobjs[t->src_handle];
      struct sim_fence *dst = sim.syncobjs[t->dst_handle];
      if (!src) {
         errno = EINVAL;
         *ret = -1;
         return true;
      }
      /* A timeline point also covers every point before it. */
      sim.syncobjs[t->dst_handle] =
         (t->dst_point && dst) ? sim_fence_merge(dst, src) : src;
      pthread_cond_broadcast(&sim.cond);
      return true;
   }
   case IOCTL_ID(DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD): {
      struct drm_syncobj_handle *h = arg;
      struct sim_fence *f = sim.syncobjs[h->handle];
      /* Other flags may give meaning to fields that Mesa's struct lacks. */
      assert(h->flags == DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE);
      if (!f) {
         errno = EINVAL;
         *ret = -1;
         return true;
      }
      h->fd = sim_fence_export(f);
      return true;
   }
   case IOCTL_ID(DRM_IOCTL_SYNCOBJ_WAIT): {
      struct drm_syncobj_wait *w = arg;
      *ret = sim_syncobj_wait((const uint32_t *)(uintptr_t)w->handles,
                              w->count_handles,
                              w->timeout_nsec,
                              w->flags,
                              &w->first_signaled);
      return true;
   }
   case IOCTL_ID(DRM_IOCTL_PVR_SUBMIT_JOBS): {
      const struct drm_pvr_ioctl_submit_jobs_args *s = arg;
      assert(s->jobs.stride == sizeof(struct drm_pvr_job));
      const struct drm_pvr_job *jobs =
         (const struct drm_pvr_job *)(uintptr_t)s->jobs.array;
      for (uint32_t i = 0U; i < s->jobs.count; i++)
         sim_submit_job(&jobs[i]);
      return true;
   }
   default:
      return false;
   }
}

/* Exported from the executable, these take precedence over the shim's. */
int ioctl(int fd, unsigned long request, ...)
{
   static int (*next_ioctl)(int, unsigned long, ...);
   va_list ap;
   va_start(ap, request);
   void *arg = va_arg(ap, void *);
   va_end(ap);

   int ret;
   pthread_mutex_lock(&sim.mtx);
   const bool handled = sim_ioctl(fd, request, arg, &ret);
   pthread_mutex_unlock(&sim.mtx);
   if (handled)
      return ret;

   if (!next_ioctl)
      next_ioctl = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
   return next_ioctl(fd, request, arg);
}

int poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
   static int (*next_poll)(struct pollfd *, nfds_t, int);

   pthread_mutex_lock(&sim.mtx);
   for (nfds_t i = 0; i < nfds; i++) {
      struct sim_fence *f = sim_fence_from_fd(fds[i].fd);
      if (f)
         sim_fence_arm(f);
   }
   pthread_mutex_unlock(&sim.mtx);

   if (!next_poll)
      next_poll =
         (int (*)(struct pollfd *, nfds_t, int))dlsym(RTLD_NEXT, "poll");
   return next_poll(fds, nfds, timeout);
}

static void sim_plan(const struct sim_job *jobs, uint32_t count)
{
   assert(count <= SIM_MAX_JOBS);
   pthread_mutex_lock(&sim.mtx);
   memcpy(sim.plan, jobs, count * sizeof(*jobs));
   sim.plan_count = count;
   sim.plan_next = 0U;
   pthread_mutex_unlock(&sim.mtx);
}

static struct sim_kick sim_get_kick(uint32_t idx)
{
   pthread_mutex_lock(&sim.mtx);
   assert(idx < sim.plan_next);
   const struct sim_kick kick = sim.kicks[idx];
   pthread_mutex_unlock(&sim.mtx);
   return kick;
}

/* --------------------------------------------------------------------------
 * Vulkan
 * -------------------------------------------------------------------------- */

/* Empty compute shader with a 1x1x1 local size. */
static const uint32_t empty_comp_spv[] = {
   0x07230203u, 0x00010000u, 0u, 5u, 0u,
   0x00020011u, 1u,
   0x0003000eu, 0u, 1u,
   0x0005000fu, 5u, 1u, 0x6e69616du, 0u,
   0x00060010u, 1u, 17u, 1u, 1u, 1u,
   0x00020013u, 2u,
   0x00030021u, 3u, 2u,
   0x00050036u, 2u, 1u, 0u, 3u,
   0x000200f8u, 4u,
   0x000100fdu,
   0x00010038u,
};

#define DEVICE_FUNCS(X)                                                        \
   X(DestroyDevice) X(GetDeviceQueue) X(DeviceWaitIdle)                        \
   X(CreateQueryPool) X(DestroyQueryPool) X(ResetQueryPool)                    \
   X(GetQueryPoolResults)                                                      \
   X(CreateCommandPool) X(DestroyCommandPool) X(AllocateCommandBuffers)        \
   X(BeginCommandBuffer) X(EndCommandBuffer)                                   \
   X(CreateShaderModule) X(DestroyShaderModule)                                \
   X(CreatePipelineLayout) X(DestroyPipelineLayout)                            \
   X(CreateComputePipelines) X(DestroyPipeline)                                \
   X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements)             \
   X(BindBufferMemory) X(AllocateMemory) X(FreeMemory) X(MapMemory)            \
   X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements)                \
   X(BindImageMemory) X(CreateImageView) X(DestroyImageView)                   \
   X(CreateFence) X(DestroyFence) X(ResetFences) X(WaitForFences)              \
   X(CmdBindPipeline) X(CmdDispatch) X(CmdResetQueryPool)                      \
   X(CmdWriteTimestamp) X(CmdWriteTimestamp2) X(CmdCopyQueryPoolResults)       \
   X(CmdBeginRendering) X(CmdEndRendering) X(QueueSubmit)

static struct {
#define X(fn) PFN_vk##fn fn;
   DEVICE_FUNCS(X)
#undef X
   VkPhysicalDevice pdev;
   VkPhysicalDeviceMemoryProperties mem_props;
   VkDevice dev;
   VkQueue queue;
   VkCommandPool cmd_pool;
   VkCommandBuffer cmd[2];
   VkFence fence;
   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkQueryPool qp;
   float period;
} vk;

#define QUERY_COUNT 8U
#define TOP VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
#define BOTTOM VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT

static void begin(uint32_t cb)
{
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(vk.BeginCommandBuffer(vk.cmd[cb], &bi) == VK_SUCCESS);
   vk.CmdBindPipeline(vk.cmd[cb], VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline);
}

static void submit(uint32_t cb, VkFence fence)
{
   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &vk.cmd[cb],
   };
   assert(vk.EndCommandBuffer(vk.cmd[cb]) == VK_SUCCESS);
   assert(vk.QueueSubmit(vk.queue, 1U, &si, fence) == VK_SUCCESS);
}

static void wait_fence(void)
{
   assert(vk.WaitForFences(vk.dev, 1U, &vk.fence, VK_TRUE, 10U * SEC) ==
          VK_SUCCESS);
   assert(vk.ResetFences(vk.dev, 1U, &vk.fence) == VK_SUCCESS);
}

static uint64_t get_ts(uint32_t query, VkQueryResultFlags flags)
{
   uint64_t value = 0U;
   assert(vk.GetQueryPoolResults(vk.dev, vk.qp, query, 1U, sizeof(value),
                                 &value, sizeof(value),
                                 VK_QUERY_RESULT_64_BIT | flags) == VK_SUCCESS);
   return value;
}

static void idle_and_reset(void)
{
   assert(vk.DeviceWaitIdle(vk.dev) == VK_SUCCESS);
   vk.ResetQueryPool(vk.dev, vk.qp, 0U, QUERY_COUNT);
}

/* A timestamp pair around a single dispatch on an idle queue. Submission
 * returns long before the dispatch ends, so values taken there would be close
 * together.
 */
static void test_idle_dispatch(void)
{
   const uint64_t duration = 200U * MSEC;

   idle_and_reset();
   /* The preceding work finished a while ago. That must not leak into t0. */
   sleep_ns(20U * MSEC);
   sim_plan(&(struct sim_job){ .duration_ns = duration }, 1U);

   begin(0U);
   vk.CmdWriteTimestamp(vk.cmd[0], TOP, vk.qp, 0U);
   vk.CmdDispatch(vk.cmd[0], 1U, 1U, 1U);
   vk.CmdWriteTimestamp(vk.cmd[0], BOTTOM, vk.qp, 1U);
   const uint64_t before_submit = now_ns();
   submit(0U, vk.fence);
   const uint64_t after_submit = now_ns();
   const struct sim_kick kick = sim_get_kick(0U);
   assert(after_submit < kick.end_ns);

   /* Only the first is available while the GPU is busy. */
   uint64_t r64[2][2] = { { 0U, 7U }, { 0x5a5aU, 7U } };
   assert(vk.GetQueryPoolResults(vk.dev, vk.qp, 0U, 2U, sizeof(r64), r64,
                                 sizeof(r64[0]),
                                 VK_QUERY_RESULT_64_BIT |
                                    VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ==
          VK_NOT_READY);
   assert(r64[0][1] == 1U);
   assert(r64[1][0] == 0x5a5aU && r64[1][1] == 0U);
   uint32_t r32[2] = { 0x5a5aU, 7U };
   assert(vk.GetQueryPoolResults(vk.dev, vk.qp, 1U, 1U, sizeof(r32), r32,
                                 sizeof(r32),
                                 VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ==
          VK_NOT_READY);
   assert(r32[0] == 0x5a5aU && r32[1] == 0U);
   assert(now_ns() < kick.end_ns);

   const uint64_t t1 = get_ts(1U, VK_QUERY_RESULT_WAIT_BIT);
   const uint64_t t0 = get_ts(0U, VK_QUERY_RESULT_WAIT_BIT);
   assert(t0 == r64[0][0]);

   /* t0 is when the queue reached the dispatch, t1 when the GPU finished it. */
   assert(t0 >= before_submit && t0 <= kick.kick_ns);
   assert(t1 == kick.end_ns);
   assert(t1 > after_submit);
   assert((double)(t1 - t0) * vk.period >= (double)duration);

   printf("PASS: idle queue, %.3f ms of GPU work measured as %.3f ms "
          "(vkQueueSubmit took %.3f ms)\n",
          duration / 1e6, (t1 - t0) * vk.period / 1e6,
          (after_submit - before_submit) / 1e6);
   wait_fence();
}

/* With work in flight, a pair spans exactly the dispatch between it, however
 * the results are read.
 */
static void test_busy_dispatch(bool sync2)
{
   const uint64_t duration = 2200U * USEC;
   const struct sim_job jobs[] = {
      { .duration_ns = 200U * MSEC },
      { .duration_ns = duration },
   };

   idle_and_reset();
   sim_plan(jobs, ARRAY_SIZE(jobs));

   begin(0U);
   vk.CmdDispatch(vk.cmd[0], 1U, 1U, 1U);
   submit(0U, VK_NULL_HANDLE);

   begin(1U);
   if (sync2) {
      vk.CmdWriteTimestamp2(vk.cmd[1], VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                            vk.qp, 0U);
   } else {
      vk.CmdWriteTimestamp(vk.cmd[1], TOP, vk.qp, 0U);
   }
   vk.CmdDispatch(vk.cmd[1], 1U, 1U, 1U);
   if (sync2) {
      vk.CmdWriteTimestamp2(vk.cmd[1],
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, vk.qp, 1U);
   } else {
      vk.CmdWriteTimestamp(vk.cmd[1], BOTTOM, vk.qp, 1U);
   }
   submit(1U, vk.fence);
   const uint64_t after_submit = now_ns();

   const struct sim_kick prior = sim_get_kick(0U);
   const struct sim_kick kick = sim_get_kick(1U);
   assert(after_submit < prior.end_ns);
   assert(kick.start_ns == prior.end_ns);

   /* Once the submission's fence signals, results are available immediately.
    * Reading them late does not affect their value.
    */
   wait_fence();
   sleep_ns(20U * MSEC);
   uint64_t r64[2][2] = { 0 };
   assert(vk.GetQueryPoolResults(vk.dev, vk.qp, 0U, 2U, sizeof(r64), r64,
                                 sizeof(r64[0]),
                                 VK_QUERY_RESULT_64_BIT |
                                    VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ==
          VK_SUCCESS);
   assert(r64[0][1] == 1U && r64[1][1] == 1U);
   assert(r64[0][0] == kick.start_ns);
   assert(r64[1][0] == kick.end_ns);
   const double measured = (double)(r64[1][0] - r64[0][0]) * vk.period;
   assert(measured == (double)duration);

   /* 32-bit results are the low bits, and their difference still holds. */
   uint32_t r32[2] = { 0 };
   assert(vk.GetQueryPoolResults(vk.dev, vk.qp, 0U, 2U, sizeof(r32), r32,
                                 sizeof(r32[0]),
                                 VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS);
   assert(r32[0] == (uint32_t)r64[0][0] && r32[1] == (uint32_t)r64[1][0]);
   assert(r32[1] - r32[0] == duration);
   uint32_t a32[2][2] = { 0 };
   assert(vk.GetQueryPoolResults(vk.dev, vk.qp, 0U, 2U, sizeof(a32), a32,
                                 sizeof(a32[0]),
                                 VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                                    VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS);
   assert(a32[0][0] == r32[0] && a32[0][1] == 1U);
   assert(a32[1][0] == r32[1] && a32[1][1] == 1U);

   printf("PASS: busy queue, vkCmdWriteTimestamp%s, %.3f ms of GPU work "
          "measured as %.3f ms\n",
          sync2 ? "2" : "", duration / 1e6, measured / 1e6);
}

/* Timestamps between dispatches of one command buffer, read by the GPU
 * timeline through vkCmdCopyQueryPoolResults.
 */
static void test_chain_and_copy(void)
{
   const struct sim_job jobs[] = {
      { .duration_ns = 50U * MSEC },
      { .duration_ns = 3U * MSEC },
      { .duration_ns = 700U * USEC },
      { .duration_ns = 11U * MSEC },
   };
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 256U,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   VkBuffer buf;
   VkDeviceMemory mem;
   VkMemoryRequirements mr;
   uint32_t type = 0U;
   uint64_t *map;

   assert(vk.CreateBuffer(vk.dev, &bci, NULL, &buf) == VK_SUCCESS);
   vk.GetBufferMemoryRequirements(vk.dev, buf, &mr);
   while (!(mr.memoryTypeBits & (1U << type)) ||
          (vk.mem_props.memoryTypes[type].propertyFlags & host) != host) {
      type++;
      assert(type < vk.mem_props.memoryTypeCount);
   }
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = type,
   };
   assert(vk.AllocateMemory(vk.dev, &mai, NULL, &mem) == VK_SUCCESS);
   assert(vk.BindBufferMemory(vk.dev, buf, mem, 0U) == VK_SUCCESS);
   assert(vk.MapMemory(vk.dev, mem, 0U, VK_WHOLE_SIZE, 0U, (void **)&map) ==
          VK_SUCCESS);

   idle_and_reset();
   sim_plan(jobs, ARRAY_SIZE(jobs));
   begin(0U);
   for (uint32_t i = 0U; i < ARRAY_SIZE(jobs); i++) {
      vk.CmdDispatch(vk.cmd[0], 1U, 1U, 1U);
      vk.CmdWriteTimestamp(vk.cmd[0], BOTTOM, vk.qp, i);
   }
   vk.CmdCopyQueryPoolResults(vk.cmd[0], vk.qp, 0U, ARRAY_SIZE(jobs), buf, 0U,
                              16U,
                              VK_QUERY_RESULT_64_BIT |
                                 VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                                 VK_QUERY_RESULT_WAIT_BIT);
   submit(0U, vk.fence);
   wait_fence();

   for (uint32_t i = 0U; i < ARRAY_SIZE(jobs); i++) {
      const uint64_t t = get_ts(i, 0U);
      assert(t == sim_get_kick(i).end_ns);
      assert(map[i * 2U] == t && map[i * 2U + 1U] == 1U);
      if (i > 0U)
         assert(t - get_ts(i - 1U, 0U) == jobs[i].duration_ns);
   }

   vk.DestroyBuffer(vk.dev, buf, NULL);
   vk.FreeMemory(vk.dev, mem, NULL);
   printf("PASS: per-dispatch durations and vkCmdCopyQueryPoolResults\n");
}

/* Timestamps around and inside a render pass. */
static void test_rendering(void)
{
   const struct sim_job jobs[] = {
      { .duration_ns = 60U * MSEC },
      { .duration_ns = 4U * MSEC },
   };
   const VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64U, 64U, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   VkImage img;
   VkImageView view;
   VkDeviceMemory mem;
   VkMemoryRequirements mr;

   assert(vk.CreateImage(vk.dev, &ici, NULL, &img) == VK_SUCCESS);
   vk.GetImageMemoryRequirements(vk.dev, img, &mr);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = (uint32_t)__builtin_ctz(mr.memoryTypeBits),
   };
   assert(vk.AllocateMemory(vk.dev, &mai, NULL, &mem) == VK_SUCCESS);
   assert(vk.BindImageMemory(vk.dev, img, mem, 0U) == VK_SUCCESS);
   const VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = ici.format,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
   };
   assert(vk.CreateImageView(vk.dev, &ivci, NULL, &view) == VK_SUCCESS);
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { .extent = { 64U, 64U } },
      .layerCount = 1U,
      .colorAttachmentCount = 1U,
      .pColorAttachments = &att,
   };

   idle_and_reset();
   sim_plan(jobs, ARRAY_SIZE(jobs));
   begin(0U);
   vk.CmdDispatch(vk.cmd[0], 1U, 1U, 1U);
   vk.CmdWriteTimestamp(vk.cmd[0], TOP, vk.qp, 0U);
   vk.CmdBeginRendering(vk.cmd[0], &ri);
   vk.CmdWriteTimestamp(vk.cmd[0], TOP, vk.qp, 1U);
   vk.CmdWriteTimestamp(vk.cmd[0], BOTTOM, vk.qp, 2U);
   vk.CmdEndRendering(vk.cmd[0]);
   vk.CmdWriteTimestamp(vk.cmd[0], BOTTOM, vk.qp, 3U);
   submit(0U, vk.fence);

   const struct sim_kick compute = sim_get_kick(0U);
   const struct sim_kick render = sim_get_kick(1U);
   assert(get_ts(3U, VK_QUERY_RESULT_WAIT_BIT) == render.end_ns);
   assert(get_ts(2U, VK_QUERY_RESULT_WAIT_BIT) == render.end_ns);
   assert(get_ts(1U, VK_QUERY_RESULT_WAIT_BIT) == compute.end_ns);
   assert(get_ts(0U, VK_QUERY_RESULT_WAIT_BIT) == compute.end_ns);
   assert(render.end_ns - compute.end_ns >= jobs[1].duration_ns);
   wait_fence();

   vk.DestroyImageView(vk.dev, view, NULL);
   vk.DestroyImage(vk.dev, img, NULL);
   vk.FreeMemory(vk.dev, mem, NULL);
   printf("PASS: timestamps around and inside a render pass\n");
}

/* The host can signal the fence of a short job before that of the job it
 * followed. A pair must not run backwards, whichever is read first.
 */
static void test_out_of_order_signaling(bool read_second_first)
{
   const struct sim_job jobs[] = {
      { .duration_ns = 50U * MSEC, .host_lag_ns = 3U * MSEC },
      { .duration_ns = 100U * USEC },
   };

   idle_and_reset();
   sim_plan(jobs, ARRAY_SIZE(jobs));
   begin(0U);
   vk.CmdDispatch(vk.cmd[0], 1U, 1U, 1U);
   vk.CmdWriteTimestamp(vk.cmd[0], BOTTOM, vk.qp, 0U);
   vk.CmdDispatch(vk.cmd[0], 1U, 1U, 1U);
   vk.CmdWriteTimestamp(vk.cmd[0], BOTTOM, vk.qp, 1U);
   submit(0U, vk.fence);
   assert(sim_get_kick(1U).signal_ns < sim_get_kick(0U).signal_ns);

   uint64_t t[2];
   t[read_second_first] =
      get_ts(read_second_first, VK_QUERY_RESULT_WAIT_BIT);
   t[!read_second_first] =
      get_ts(!read_second_first, VK_QUERY_RESULT_WAIT_BIT);
   assert(t[0] == sim_get_kick(0U).signal_ns);
   assert(t[1] >= t[0]);
   wait_fence();
   printf("PASS: ordered timestamps with out-of-order fences (%s first)\n",
          read_second_first ? "second" : "first");
}

/* A failed job has no completion time. */
static void test_gpu_error(void)
{
   idle_and_reset();
   sim_plan(&(struct sim_job){ .duration_ns = 50U * MSEC, .error = -EIO }, 1U);
   begin(0U);
   vk.CmdDispatch(vk.cmd[0], 1U, 1U, 1U);
   vk.CmdWriteTimestamp(vk.cmd[0], BOTTOM, vk.qp, 0U);
   submit(0U, VK_NULL_HANDLE);

   uint64_t value;
   assert(vk.GetQueryPoolResults(vk.dev, vk.qp, 0U, 1U, sizeof(value), &value,
                                 sizeof(value),
                                 VK_QUERY_RESULT_64_BIT |
                                    VK_QUERY_RESULT_WAIT_BIT) ==
          VK_ERROR_DEVICE_LOST);
   printf("PASS: failed GPU work reports VK_ERROR_DEVICE_LOST\n");
}

int main(void)
{
   pthread_condattr_t attr;
   assert(pthread_condattr_init(&attr) == 0);
   assert(pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) == 0);
   assert(pthread_cond_init(&sim.cond, &attr) == 0);
   assert(pthread_create(&sim.irq_thread, NULL, sim_irq_thread, NULL) == 0);

   void *lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(lib);
   PFN_vkGetInstanceProcAddr gipa =
      (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
   assert(gipa);

   VkInstance instance;
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   assert(((PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance"))(
             &ici, NULL, &instance) == VK_SUCCESS);
#define INST(fn) ((PFN_vk##fn)gipa(instance, "vk" #fn))
   uint32_t count = 1U;
   const VkResult enum_res =
      INST(EnumeratePhysicalDevices)(instance, &count, &vk.pdev);
   assert((enum_res == VK_SUCCESS || enum_res == VK_INCOMPLETE) && count == 1U);
   INST(GetPhysicalDeviceMemoryProperties)(vk.pdev, &vk.mem_props);

   /* Fence times are in nanoseconds. */
   VkPhysicalDeviceProperties props;
   INST(GetPhysicalDeviceProperties)(vk.pdev, &props);
   assert(props.limits.timestampComputeAndGraphics == VK_TRUE);
   assert(props.limits.timestampPeriod == 1.0f);
   vk.period = props.limits.timestampPeriod;
   VkQueueFamilyProperties qf;
   count = 1U;
   INST(GetPhysicalDeviceQueueFamilyProperties)(vk.pdev, &count, &qf);
   assert(count == 1U && qf.timestampValidBits == 64U);

   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = (void *)&f13,
      .hostQueryReset = VK_TRUE,
   };
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1U,
      .pQueuePriorities = &(float){ 1.0f },
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &qci,
   };
   assert(INST(CreateDevice)(vk.pdev, &dci, NULL, &vk.dev) == VK_SUCCESS);
   PFN_vkGetDeviceProcAddr gdpa = INST(GetDeviceProcAddr);
#define X(fn)                                                                  \
   vk.fn = (PFN_vk##fn)gdpa(vk.dev, "vk" #fn);                                 \
   assert(vk.fn);
   DEVICE_FUNCS(X)
#undef X
   vk.GetDeviceQueue(vk.dev, 0U, 0U, &vk.queue);

   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   assert(vk.CreateCommandPool(vk.dev, &cpci, NULL, &vk.cmd_pool) ==
          VK_SUCCESS);
   const VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = vk.cmd_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = ARRAY_SIZE(vk.cmd),
   };
   assert(vk.AllocateCommandBuffers(vk.dev, &cbai, vk.cmd) == VK_SUCCESS);
   const VkFenceCreateInfo fci = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   assert(vk.CreateFence(vk.dev, &fci, NULL, &vk.fence) == VK_SUCCESS);
   const VkQueryPoolCreateInfo qpci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = QUERY_COUNT,
   };
   assert(vk.CreateQueryPool(vk.dev, &qpci, NULL, &vk.qp) == VK_SUCCESS);

   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   assert(vk.CreatePipelineLayout(vk.dev, &plci, NULL, &vk.layout) ==
          VK_SUCCESS);
   const VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(empty_comp_spv),
      .pCode = empty_comp_spv,
   };
   VkShaderModule module;
   assert(vk.CreateShaderModule(vk.dev, &smci, NULL, &module) == VK_SUCCESS);
   const VkComputePipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = module,
         .pName = "main",
      },
      .layout = vk.layout,
   };
   assert(vk.CreateComputePipelines(vk.dev, VK_NULL_HANDLE, 1U, &pci, NULL,
                                    &vk.pipeline) == VK_SUCCESS);
   vk.DestroyShaderModule(vk.dev, module, NULL);

   test_idle_dispatch();
   test_busy_dispatch(false);
   test_busy_dispatch(true);
   test_chain_and_copy();
   test_rendering();
   test_out_of_order_signaling(false);
   test_out_of_order_signaling(true);
   /* Leaves the device lost. */
   test_gpu_error();

   vk.DestroyQueryPool(vk.dev, vk.qp, NULL);
   vk.DestroyFence(vk.dev, vk.fence, NULL);
   vk.DestroyPipeline(vk.dev, vk.pipeline, NULL);
   vk.DestroyPipelineLayout(vk.dev, vk.layout, NULL);
   vk.DestroyCommandPool(vk.dev, vk.cmd_pool, NULL);
   vk.DestroyDevice(vk.dev, NULL);
   assert(sim_driver_fd_count() == 0U);
   printf("PASS: no sync_file leaked\n");
   INST(DestroyInstance)(instance, NULL);

   pthread_mutex_lock(&sim.mtx);
   sim.stop = true;
   pthread_cond_broadcast(&sim.cond);
   pthread_mutex_unlock(&sim.mtx);
   pthread_join(sim.irq_thread, NULL);
   dlclose(lib);
   return 0;
}
