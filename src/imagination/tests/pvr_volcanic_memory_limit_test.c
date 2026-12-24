/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pvr_volcanic_memory_limit_test.c
 *
 * \brief Checks that running out of memory is an error.
 *
 * The driver has to return VK_ERROR_OUT_OF_DEVICE_MEMORY before the system runs
 * out, both for memory the application asks for and for the scratch space of its
 * shaders. The latter is large: a cooperative matrix shader that spills a
 * kilobyte needs over 64 MiB.
 *
 * Shared memory of jobs in flight counts, too, but is waited for.
 *
 * To save memory, all command buffers of a device share their scratch space. As
 * their shaders can run at the same time, they have to agree on how it is
 * divided.
 *
 * Sizes are measured at the winsys, not taken from the driver's accounting.
 */

#undef NDEBUG
#include <assert.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"
#include "pvr_volcanic_memory_limit_no_shmem_spv.h"
#include "pvr_volcanic_memory_limit_small_spv.h"
#include "pvr_volcanic_memory_limit_spv.h"
#include "pvr_winsys.h"
#include "util/u_atomic.h"
#include "vk_sync.h"
#include "volcanic/pvr_volcanic_private.h"

#define MiB (1024ull * 1024ull)

/* Small enough to not depend on the machine that runs the test. */
#define HEAP_SIZE (1024 * MiB)
#define SCRATCH_LIMIT (HEAP_SIZE / 4)

/* If each had its own scratch space, these would need 4.5 GiB. */
#define NUM_CMDS 64
#define NUM_THREADS 8
#define NUM_ALLOCS 64
#define NUM_JOBS 32

#define DEVICE_PROCS(X)                                                       \
   X(AllocateCommandBuffers)                                                  \
   X(AllocateDescriptorSets)                                                  \
   X(AllocateMemory)                                                          \
   X(BeginCommandBuffer)                                                      \
   X(BindBufferMemory)                                                        \
   X(CmdBindDescriptorSets)                                                   \
   X(CmdBindPipeline)                                                         \
   X(CmdDispatch)                                                             \
   X(CmdPushConstants)                                                        \
   X(CreateBuffer)                                                            \
   X(CreateCommandPool)                                                       \
   X(CreateComputePipelines)                                                  \
   X(CreateDescriptorPool)                                                    \
   X(CreateDescriptorSetLayout)                                               \
   X(CreatePipelineLayout)                                                    \
   X(CreateShaderModule)                                                      \
   X(DestroyBuffer)                                                           \
   X(DestroyCommandPool)                                                      \
   X(DestroyDescriptorPool)                                                   \
   X(DestroyDescriptorSetLayout)                                              \
   X(DestroyDevice)                                                           \
   X(DestroyPipeline)                                                         \
   X(DestroyPipelineLayout)                                                   \
   X(DestroyShaderModule)                                                     \
   X(EndCommandBuffer)                                                        \
   X(FreeCommandBuffers)                                                      \
   X(FreeMemory)                                                              \
   X(GetBufferMemoryRequirements)                                             \
   X(GetDeviceQueue)                                                          \
   X(QueueSubmit)                                                             \
   X(QueueWaitIdle)                                                           \
   X(ResetCommandBuffer)

static struct {
#define DECLARE_PROC(name) PFN_vk##name name;
   DEVICE_PROCS(DECLARE_PROC)
#undef DECLARE_PROC
} vk;

static VkDevice device;
static VkQueue queue;
static VkCommandPool cmd_pool;
static VkPipelineLayout layout;
static VkDescriptorSet set;
static VkPipeline pipeline;
/* Spills less. */
static VkPipeline small_pipeline;
/* Spills less, too, and has no shared memory. */
static VkPipeline no_shmem_pipeline;

static const struct pvr_winsys_ops *real_ops;
static uint64_t live_bytes;

static VkResult count_buffer_create(struct pvr_winsys *ws,
                                    uint64_t size,
                                    uint64_t alignment,
                                    enum pvr_winsys_bo_type type,
                                    uint32_t ws_flags,
                                    struct pvr_winsys_bo **const bo_out)
{
   const VkResult result =
      real_ops->buffer_create(ws, size, alignment, type, ws_flags, bo_out);
   if (result == VK_SUCCESS)
      p_atomic_add(&live_bytes, (*bo_out)->size);
   return result;
}

static void count_buffer_destroy(struct pvr_winsys_bo *bo)
{
   p_atomic_add(&live_bytes, -(int64_t)bo->size);
   real_ops->buffer_destroy(bo);
}

/* The shim's jobs are done right away. To have some in flight, replace their
 * sync files with pipes, which become readable once there is something in them.
 */
static struct {
   const struct vk_sync_type *real_type;
   struct vk_sync_type type;
   int write_fds[NUM_JOBS];
   unsigned count;
   /* Export function for the next unfinished job, or NULL for export_pipe. */
   VkResult (*export_fn)(struct vk_device *vk_dev,
                         struct vk_sync *sync,
                         int *sync_file);
} jobs;

/* Takes precedence over the shim's, to report that the jobs succeeded. */
int ioctl(int fd, unsigned long request, ...)
{
   static int (*next_ioctl)(int fd, unsigned long request, ...);
   struct stat st;
   va_list ap;

   va_start(ap, request);
   void *arg = va_arg(ap, void *);
   va_end(ap);

   if (request == PVR_SYNC_IOC_FILE_INFO && fstat(fd, &st) == 0 &&
       S_ISFIFO(st.st_mode)) {
      ((struct pvr_sync_file_info_uapi *)arg)->status = 1;
      return 0;
   }

   if (!next_ioctl)
      next_ioctl = dlsym(RTLD_NEXT, "ioctl");
   return next_ioctl(fd, request, arg);
}

static VkResult export_pipe(struct vk_device *vk_dev,
                            struct vk_sync *sync,
                            int *sync_file)
{
   int fds[2];
   assert(pipe(fds) == 0);
   *sync_file = fds[0];

   const unsigned job = p_atomic_read(&jobs.count);
   assert(job < NUM_JOBS);
   jobs.write_fds[job] = fds[1];
   p_atomic_set(&jobs.count, job + 1);

   sync->type = jobs.real_type;
   return VK_SUCCESS;
}

/* Like export_pipe, but leaves the sync's type in place so a second export
 * of the same sync (as the queue wait sync) also yields a pipe.
 */
static VkResult export_pipe_keep(struct vk_device *vk_dev,
                                 struct vk_sync *sync,
                                 int *sync_file)
{
   (void)vk_dev;
   (void)sync;
   int fds[2];
   assert(pipe(fds) == 0);
   *sync_file = fds[0];

   const unsigned job = p_atomic_read(&jobs.count);
   assert(job < NUM_JOBS);
   jobs.write_fds[job] = fds[1];
   p_atomic_set(&jobs.count, job + 1);

   return VK_SUCCESS;
}

static VkResult
submit_unfinished_job(const struct pvr_winsys_compute_ctx *ctx,
                      const struct pvr_winsys_compute_submit_info *submit_info,
                      const struct pvr_device_info *dev_info,
                      struct vk_sync *signal_sync)
{
   const VkResult result =
      real_ops->compute_submit(ctx, submit_info, dev_info, signal_sync);
   if (result == VK_SUCCESS) {
      jobs.real_type = signal_sync->type;
      jobs.type = *signal_sync->type;
      jobs.type.export_sync_file =
         jobs.export_fn ? jobs.export_fn : export_pipe;
      signal_sync->type = &jobs.type;
   }
   return result;
}

static void *finish_jobs(void *data)
{
   const unsigned count = (uintptr_t)data;

   /* Give the main thread time to run out of memory. */
   usleep(50000);
   for (unsigned job = 0; job < count; job++) {
      while (p_atomic_read(&jobs.count) <= job)
         usleep(100);
      assert(write(jobs.write_fds[job], "", 1) == 1);
      close(jobs.write_fds[job]);
   }
   return NULL;
}

static VkResult record_pipeline(VkCommandBuffer cmd, VkPipeline p)
{
   assert(vk.BeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
   }) == VK_SUCCESS);
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
   vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                            &set, 0, NULL);
   vk.CmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4,
                       &(uint32_t){ 1 });
   vk.CmdDispatch(cmd, 1, 1, 1);
   vk.CmdDispatch(cmd, 1, 1, 1);
   return vk.EndCommandBuffer(cmd);
}

static VkResult record(VkCommandBuffer cmd)
{
   return record_pipeline(cmd, pipeline);
}

static VkResult submit(VkCommandBuffer cmd)
{
   return vk.QueueSubmit(queue, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   }, VK_NULL_HANDLE);
}

static void alloc_cmds(VkCommandBuffer *cmds, unsigned count)
{
   assert(vk.AllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cmd_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = count,
   }, cmds) == VK_SUCCESS);
}

static uint64_t scratch_bytes(VkPipeline handle)
{
   const struct pvr_volcanic_pipeline *p =
      pvr_volcanic_pipeline_from_handle(handle);
   return (p->compute.scratch_size + (uint64_t)p->compute.spill_size) * 65536;
}

static const struct pvr_bo *spill_bo(VkCommandBuffer cmd)
{
   const struct pvr_bo *bo = pvr_volcanic_cmd_buffer_from_handle(cmd)->spill.bo;
   assert(bo);
   return bo;
}

static VkResult allocate(uint64_t size, VkDeviceMemory *memory)
{
   return vk.AllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = size,
   }, NULL, memory);
}

/* The device keeps scratch space for later command buffers, unless the
 * application needs the memory.
 */
static void drop_unused_scratch(void)
{
   VkDeviceMemory memory;
   assert(allocate(HEAP_SIZE - 16 * MiB, &memory) == VK_SUCCESS);
   vk.FreeMemory(device, memory, NULL);
}

static void set_scratch_limit(uint64_t limit)
{
   pvr_device_from_handle(device)->pdevice->memory.memoryHeaps[0].size =
      limit * 4;
}

/* Many command buffers can spill, and be in use at the same time. */
static void test_many_command_buffers(void)
{
   const uint64_t size = scratch_bytes(pipeline);
   printf("%.1f MiB of scratch space\n", (double)size / MiB);
   /* Needs a different shader if the compiler learns to not spill here. */
   assert(size >= 32 * MiB);
   assert(NUM_CMDS * size > HEAP_SIZE);

   VkCommandBuffer cmds[NUM_CMDS];
   alloc_cmds(cmds, NUM_CMDS);

   const uint64_t before = live_bytes;
   for (unsigned i = 0; i < NUM_CMDS; i++) {
      assert(record(cmds[i]) == VK_SUCCESS);
      assert(spill_bo(cmds[i]) == spill_bo(cmds[0]));
      /* Allow for the control streams and such. */
      assert(live_bytes - before <= size + 16 * MiB);
   }
   printf("%u command buffers take %.1f MiB\n", NUM_CMDS,
          (double)(live_bytes - before) / MiB);

   for (unsigned i = 0; i < NUM_CMDS; i++)
      assert(submit(cmds[i]) == VK_SUCCESS);
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);

   /* The others can still be submitted when some are gone. */
   vk.FreeCommandBuffers(device, cmd_pool, NUM_CMDS - 1, cmds);
   assert(submit(cmds[NUM_CMDS - 1]) == VK_SUCCESS);
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);
   vk.FreeCommandBuffers(device, cmd_pool, 1, &cmds[NUM_CMDS - 1]);

   /* The application gets the memory if it needs it. */
   const uint64_t unused = live_bytes;
   drop_unused_scratch();
   assert(unused - live_bytes >= size);
}

/* Scratch space is limited, and recording works again when there is enough. */
static void test_scratch_limit(void)
{
   const uint64_t size = scratch_bytes(pipeline);
   const uint64_t small_size = scratch_bytes(small_pipeline);
   assert(small_size > 0 && small_size < size);

   VkCommandBuffer cmds[2];
   alloc_cmds(cmds, 2);

   drop_unused_scratch();
   set_scratch_limit(size - 1);
   assert(record(cmds[0]) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(vk.ResetCommandBuffer(cmds[0], 0) == VK_SUCCESS);
   set_scratch_limit(size);
   assert(record(cmds[0]) == VK_SUCCESS);

   /* What is there is enough for a shader that spills less. */
   assert(record_pipeline(cmds[1], small_pipeline) == VK_SUCCESS);
   assert(spill_bo(cmds[0]) == spill_bo(cmds[1]));
   vk.FreeCommandBuffers(device, cmd_pool, 2, cmds);
   set_scratch_limit(SCRATCH_LIMIT);
   drop_unused_scratch();

   /* The other way round, a larger buffer has to be allocated. The one that is
    * too small counts while a command buffer uses it.
    */
   alloc_cmds(cmds, 2);
   set_scratch_limit(size + small_size - 1);
   assert(record_pipeline(cmds[0], small_pipeline) == VK_SUCCESS);
   assert(record(cmds[1]) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(vk.ResetCommandBuffer(cmds[1], 0) == VK_SUCCESS);
   assert(vk.ResetCommandBuffer(
             cmds[0], VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) ==
          VK_SUCCESS);
   assert(record(cmds[1]) == VK_SUCCESS);
   assert(record_pipeline(cmds[0], small_pipeline) == VK_SUCCESS);
   assert(spill_bo(cmds[0]) == spill_bo(cmds[1]));
   vk.FreeCommandBuffers(device, cmd_pool, 2, cmds);

   /* Resetting is enough to give up a buffer that nobody else will use. */
   set_scratch_limit(SCRATCH_LIMIT);
   drop_unused_scratch();
   alloc_cmds(cmds, 2);
   const uint64_t before = live_bytes;
   assert(record_pipeline(cmds[0], small_pipeline) == VK_SUCCESS);
   assert(record(cmds[1]) == VK_SUCCESS);
   assert(live_bytes - before >= size + small_size);
   assert(vk.ResetCommandBuffer(cmds[0], 0) == VK_SUCCESS);
   assert(live_bytes - before < size + small_size);
   vk.FreeCommandBuffers(device, cmd_pool, 2, cmds);
}

static pthread_barrier_t record_barrier;

static void *record_thread(void *data)
{
   VkCommandBuffer cmd = data;
   pthread_barrier_wait(&record_barrier);
   assert(record(cmd) == VK_SUCCESS);
   return NULL;
}

/* Threads that need scratch space at the same time must get the same. */
static void test_threads(void)
{
   VkCommandPool pools[NUM_THREADS];
   VkCommandBuffer cmds[NUM_THREADS];
   pthread_t threads[NUM_THREADS];

   for (unsigned i = 0; i < NUM_THREADS; i++) {
      assert(vk.CreateCommandPool(device, &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      }, NULL, &pools[i]) == VK_SUCCESS);
      assert(vk.AllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pools[i],
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      }, &cmds[i]) == VK_SUCCESS);
   }

   assert(pthread_barrier_init(&record_barrier, NULL, NUM_THREADS) == 0);
   for (unsigned round = 0; round < 32; round++) {
      drop_unused_scratch();
      /* There is only enough for one. */
      set_scratch_limit(scratch_bytes(pipeline));
      for (unsigned i = 0; i < NUM_THREADS; i++) {
         assert(pthread_create(&threads[i], NULL, record_thread, cmds[i]) ==
                0);
      }
      for (unsigned i = 0; i < NUM_THREADS; i++)
         assert(pthread_join(threads[i], NULL) == 0);
      for (unsigned i = 1; i < NUM_THREADS; i++)
         assert(spill_bo(cmds[i]) == spill_bo(cmds[0]));
      for (unsigned i = 0; i < NUM_THREADS; i++) {
         assert(vk.ResetCommandBuffer(
                   cmds[i], VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) ==
                VK_SUCCESS);
      }
      set_scratch_limit(SCRATCH_LIMIT);
   }
   pthread_barrier_destroy(&record_barrier);

   for (unsigned i = 0; i < NUM_THREADS; i++)
      vk.DestroyCommandPool(device, pools[i], NULL);
}

/* Dispatches without a barrier in between can overlap. If they spill to the same
 * memory, all have to use the same number of bytes per instance, and each needs
 * at least what it spills.
 */
static void test_shared_scratch(void)
{
   const VkPipeline order[] = { small_pipeline, pipeline, small_pipeline,
                                pipeline };
   uint32_t spill[ARRAY_SIZE(order)][3];
   VkCommandBuffer cmd;

   const uint32_t small_size =
      pvr_volcanic_pipeline_from_handle(small_pipeline)->compute.spill_size;
   assert(small_size > 0);
   assert(small_size <
          pvr_volcanic_pipeline_from_handle(pipeline)->compute.spill_size);

   /* Otherwise there is enough for all from the start. */
   drop_unused_scratch();
   const uint64_t before = live_bytes;

   alloc_cmds(&cmd, 1);
   const struct pvr_volcanic_cmd_buffer *drv =
      pvr_volcanic_cmd_buffer_from_handle(cmd);
   assert(vk.BeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                            &set, 0, NULL);
   vk.CmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4,
                       &(uint32_t){ 1 });

   for (unsigned i = 0; i < ARRAY_SIZE(order); i++) {
      const struct pvr_volcanic_pipeline *p =
         pvr_volcanic_pipeline_from_handle(order[i]);
      const struct pvr_volcanic_upload_chunk *chunk = &drv->shared_regs_upload;
      const uint32_t offset = ALIGN_POT(chunk->next_offset, 16);

      vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, order[i]);
      vk.CmdDispatch(cmd, 1, 1, 1);

      /* The initial values of the shared registers. */
      const struct pvr_suballoc_bo *bo = chunk->bo;
      assert(bo && chunk->next_offset > offset);
      const uint32_t *shared =
         (const uint32_t *)((const uint8_t *)bo->bo->bo->map + bo->offset +
                            offset);
      memcpy(spill[i], shared + p->compute.spill_info.start, sizeof(spill[i]));
      printf("dispatch %u spills %u bytes, has %u at 0x%x%08x\n", i,
             p->compute.spill_size, spill[i][2], spill[i][1], spill[i][0]);

      assert(spill[i][0] || spill[i][1]);
      assert(spill[i][2] >= p->compute.spill_size);
      for (unsigned j = 0; j < i; j++) {
         if (!memcmp(spill[i], spill[j], 2 * sizeof(uint32_t)))
            assert(spill[i][2] == spill[j][2]);
      }
   }
   /* The memory is shared once it is large enough. */
   assert(!memcmp(spill[1], spill[2], sizeof(spill[1])));
   assert(!memcmp(spill[1], spill[3], sizeof(spill[1])));

   /* The first dispatch still uses the smaller buffer. */
   assert(memcmp(spill[0], spill[1], 2 * sizeof(uint32_t)));
   const uint64_t both = scratch_bytes(pipeline) + scratch_bytes(small_pipeline);
   assert(vk.EndCommandBuffer(cmd) == VK_SUCCESS);
   assert(live_bytes - before >= both);
   assert(submit(cmd) == VK_SUCCESS);
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);
   assert(live_bytes - before >= both);
   vk.FreeCommandBuffers(device, cmd_pool, 1, &cmd);
   assert(live_bytes - before < both);
}

/* Workgroup shared memory is allocated for each job in flight. Submitting many
 * must neither fail nor exceed the limit.
 */
static void test_jobs_in_flight(struct pvr_winsys_ops *ops)
{
   const struct pvr_volcanic_pipeline *p =
      pvr_volcanic_pipeline_from_handle(pipeline);
   assert(p->compute.global_shmem);
   /* For 6 clusters with 128 workgroups each. */
   const uint64_t per_job = p->compute.global_shmem_size * 6ull * 128;
   assert(NUM_JOBS * per_job > 2 * SCRATCH_LIMIT);

   VkCommandBuffer cmd;
   alloc_cmds(&cmd, 1);
   assert(record(cmd) == VK_SUCCESS);

   ops->compute_submit = submit_unfinished_job;
   const uint64_t before = live_bytes;
   pthread_t thread;
   assert(pthread_create(&thread, NULL, finish_jobs,
                         (void *)(uintptr_t)NUM_JOBS) == 0);
   for (unsigned i = 0; i < NUM_JOBS; i++) {
      assert(submit(cmd) == VK_SUCCESS);
      assert(live_bytes - before <= SCRATCH_LIMIT + 16 * MiB);
   }
   assert(pthread_join(thread, NULL) == 0);
   ops->compute_submit = real_ops->compute_submit;
   assert(jobs.count == NUM_JOBS);
   printf("%u jobs of %.1f MiB fit in %llu MiB\n", NUM_JOBS,
          (double)per_job / MiB, SCRATCH_LIMIT / MiB);

   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);
   vk.FreeCommandBuffers(device, cmd_pool, 1, &cmd);
}

/* Scratch space can also be missing because of the shared memory of jobs. */
static void test_wait_for_jobs(struct pvr_winsys_ops *ops)
{
   const uint64_t size = scratch_bytes(pipeline);
   const uint64_t small_size = scratch_bytes(small_pipeline);
   VkCommandBuffer cmds[2];

   drop_unused_scratch();
   alloc_cmds(cmds, 2);
   assert(record_pipeline(cmds[0], small_pipeline) == VK_SUCCESS);

   ops->compute_submit = submit_unfinished_job;
   jobs.count = 0;
   const uint64_t before = live_bytes;
   assert(submit(cmds[0]) == VK_SUCCESS);
   assert(jobs.count == 1);
   const uint64_t job_size = live_bytes - before;
   assert(job_size >= 16 * MiB);

   set_scratch_limit(size + small_size + job_size / 2);
   pthread_t thread;
   assert(pthread_create(&thread, NULL, finish_jobs, (void *)1) == 0);
   assert(record(cmds[1]) == VK_SUCCESS);
   assert(pthread_join(thread, NULL) == 0);
   ops->compute_submit = real_ops->compute_submit;
   set_scratch_limit(SCRATCH_LIMIT);

   assert(submit(cmds[1]) == VK_SUCCESS);
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);
   vk.FreeCommandBuffers(device, cmd_pool, 2, cmds);
}

static const struct pvr_bo *reclaim_small_bo;
static uint32_t reclaim_refs_before;
static unsigned reclaim_num_jobs;

static void *finish_job_after_delay(void *data)
{
   (void)data;

   /* Give the recording thread time to run into the tight budget. */
   usleep(300000);
   /* The job has not finished, so its batch must still hold the buffer. */
   assert(p_atomic_read(&reclaim_small_bo->ref_count) == reclaim_refs_before);
   /* The pipes stand for the same fence, but can't be signalled at once. Do the
    * slot's, which is the first, last: recording waits for it, and expects the
    * batch to be finished, too, once it is.
    */
   for (unsigned i = reclaim_num_jobs; i-- > 0;) {
      assert(write(jobs.write_fds[i], "", 1) == 1);
      close(jobs.write_fds[i]);
   }
   return NULL;
}

/* A finished job's scratch buffer must be reclaimable when the next buffer
 * is allocated, without a submit in between. A running job's must not be
 * freed, however little memory there is.
 *
 * The shim's own syncs are signalled right away, so the job's syncs are
 * replaced with pipes: the compute kick's, for the shared-memory slot the
 * allocation path waits on, and the queue wait sync's, which the submit
 * batch polls. Both become readable when the helper above finishes.
 */
static void test_reclaim_completed_batches(struct pvr_winsys_ops *ops)
{
   const uint64_t size = scratch_bytes(pipeline);
   const uint64_t small_size = scratch_bytes(small_pipeline);
   VkCommandBuffer cmds[2];
   struct pvr_queue *queue0 = &pvr_device_from_handle(device)->queues[0];

   drop_unused_scratch();
   alloc_cmds(cmds, 2);
   assert(record_pipeline(cmds[0], small_pipeline) == VK_SUCCESS);
   reclaim_small_bo = spill_bo(cmds[0]);

   /* The kick sync is exported twice (slot, then as the queue wait sync
    * for the submit batch), so keep its pipe type for both exports. */
   jobs.export_fn = export_pipe_keep;
   ops->compute_submit = submit_unfinished_job;
   jobs.count = 0;
   assert(submit(cmds[0]) == VK_SUCCESS);
   jobs.export_fn = NULL;
   ops->compute_submit = real_ops->compute_submit;
   assert(queue0->volcanic_wait_sync);
   queue0->volcanic_wait_sync->type = jobs.real_type;
   /* The slot and batch pipes, at least. */
   assert(jobs.count >= 2);
   reclaim_num_jobs = jobs.count;

   /* Only the device and the in-flight batch still hold the small buffer. */
   assert(vk.ResetCommandBuffer(
             cmds[0], VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) ==
          VK_SUCCESS);
   assert(reclaim_small_bo->bo->size < size);
   reclaim_refs_before = p_atomic_read(&reclaim_small_bo->ref_count);
   assert(reclaim_refs_before >= 2);

   /* The large buffer fits on its own, but not next to the small one. A
    * helper finishes the job after a delay: recording must keep the small
    * buffer while it runs, and succeed once it has finished, with no
    * submit in between.
    */
   set_scratch_limit(size + small_size - 1);
   pthread_t thread;
   assert(pthread_create(&thread, NULL, finish_job_after_delay, NULL) == 0);
   assert(record(cmds[1]) == VK_SUCCESS);
   assert(pthread_join(thread, NULL) == 0);
   /* The small buffer is gone, and the new one can have the same address, so
    * compare sizes instead of pointers.
    */
   assert(spill_bo(cmds[1])->bo->size >= size);
   printf("completed batch reclaimed under a tight scratch budget\n");

   vk.FreeCommandBuffers(device, cmd_pool, 2, cmds);
   set_scratch_limit(SCRATCH_LIMIT);
}

/* Jobs without shared memory have no slot to wait for, but their batch keeps
 * the scratch space they use.
 */
static void test_wait_for_batch(struct pvr_winsys_ops *ops)
{
   const uint64_t size = scratch_bytes(pipeline);
   const uint64_t no_shmem_size = scratch_bytes(no_shmem_pipeline);
   VkCommandBuffer cmds[2];

   assert(!pvr_volcanic_pipeline_from_handle(no_shmem_pipeline)
              ->compute.global_shmem);
   assert(no_shmem_size > 0 && no_shmem_size < size);

   drop_unused_scratch();
   alloc_cmds(cmds, 2);
   assert(record_pipeline(cmds[0], no_shmem_pipeline) == VK_SUCCESS);

   ops->compute_submit = submit_unfinished_job;
   jobs.count = 0;
   assert(submit(cmds[0]) == VK_SUCCESS);
   ops->compute_submit = real_ops->compute_submit;
   assert(jobs.count == 1);

   /* Only the job still needs the smaller buffer. */
   assert(vk.ResetCommandBuffer(
             cmds[0], VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) ==
          VK_SUCCESS);
   set_scratch_limit(size + no_shmem_size - 1);
   pthread_t thread;
   assert(pthread_create(&thread, NULL, finish_jobs, (void *)1) == 0);
   assert(record(cmds[1]) == VK_SUCCESS);
   assert(pthread_join(thread, NULL) == 0);
   set_scratch_limit(SCRATCH_LIMIT);

   vk.FreeCommandBuffers(device, cmd_pool, 2, cmds);
}

/* Shared memory counts towards the same limit as scratch space. Submitting has
 * to wait for such a batch, too, if its buffer is what is in the way.
 */
static void test_submit_waits_for_batch(struct pvr_winsys_ops *ops)
{
   struct pvr_device *dev = pvr_device_from_handle(device);
   const uint64_t no_shmem_size = scratch_bytes(no_shmem_pipeline);
   VkCommandBuffer cmds[2];

   drop_unused_scratch();
   alloc_cmds(cmds, 2);
   assert(record_pipeline(cmds[0], no_shmem_pipeline) == VK_SUCCESS);

   ops->compute_submit = submit_unfinished_job;
   jobs.count = 0;
   assert(submit(cmds[0]) == VK_SUCCESS);
   ops->compute_submit = real_ops->compute_submit;
   assert(jobs.count == 1);

   /* Only the job still needs the smaller buffer. This one has its own. */
   assert(vk.ResetCommandBuffer(
             cmds[0], VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) ==
          VK_SUCCESS);
   assert(record(cmds[1]) == VK_SUCCESS);

   /* No slot is left over or in flight, so the job needs a new one, for which
    * there is only room once the smaller buffer is gone.
    */
   const uint64_t used = p_atomic_read(&dev->scratch_used);
   assert(used >= scratch_bytes(pipeline) + no_shmem_size);
   assert(list_is_empty(&dev->compute_shmem_idle_slots));
   for (unsigned q = 0; q < ARRAY_SIZE(dev->compute_shmem_inflight_slots); q++)
      assert(list_is_empty(&dev->compute_shmem_inflight_slots[q]));
   set_scratch_limit(used);

   pthread_t thread;
   assert(pthread_create(&thread, NULL, finish_jobs, (void *)1) == 0);
   assert(submit(cmds[1]) == VK_SUCCESS);
   assert(pthread_join(thread, NULL) == 0);
   assert(p_atomic_read(&dev->scratch_used) <= used);
   set_scratch_limit(SCRATCH_LIMIT);

   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);
   vk.FreeCommandBuffers(device, cmd_pool, 2, cmds);
}

static unsigned allocate_until_failure(VkDeviceMemory *memory, uint64_t size)
{
   for (unsigned i = 0; i < NUM_ALLOCS; i++) {
      const VkResult result = allocate(size, &memory[i]);
      if (result != VK_SUCCESS) {
         assert(result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return i;
      }
   }
   assert(!"the heap isn't limited");
}

static void test_heap(void)
{
   const uint64_t size = HEAP_SIZE / 16;
   VkDeviceMemory memory[NUM_ALLOCS];

   /* The test's buffer takes some of it. What the driver keeps from earlier
    * jobs must not.
    */
   const unsigned count = allocate_until_failure(memory, size);
   printf("%u allocations of %llu MiB fit in %llu MiB\n", count, size / MiB,
          HEAP_SIZE / MiB);
   assert(count == 15);

   vk.FreeMemory(device, memory[0], NULL);
   assert(allocate(size, &memory[0]) == VK_SUCCESS);

   /* There is less than one allocation left, which isn't enough to spill. */
   VkCommandBuffer cmd;
   alloc_cmds(&cmd, 1);
   assert(record(cmd) == VK_ERROR_OUT_OF_DEVICE_MEMORY);

   vk.FreeMemory(device, memory[0], NULL);
   vk.FreeMemory(device, memory[1], NULL);
   assert(vk.ResetCommandBuffer(cmd, 0) == VK_SUCCESS);
   assert(record(cmd) == VK_SUCCESS);
   vk.FreeCommandBuffers(device, cmd_pool, 1, &cmd);

   for (unsigned i = 2; i < count; i++)
      vk.FreeMemory(device, memory[i], NULL);
   assert(allocate(HEAP_SIZE + 1, &memory[0]) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

static VkPipeline create_pipeline(const uint32_t *spv, size_t size)
{
   VkShaderModule module;
   VkPipeline result;

   assert(vk.CreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = spv,
   }, NULL, &module) == VK_SUCCESS);
   assert(vk.CreateComputePipelines(device, VK_NULL_HANDLE, 1,
                                    &(VkComputePipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = module,
         .pName = "main",
      },
      .layout = layout,
   }, NULL, &result) == VK_SUCCESS);
   vk.DestroyShaderModule(device, module, NULL);
   return result;
}

int main(void)
{
   void *lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(lib);
   PFN_vkGetInstanceProcAddr get_proc =
      (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
   assert(get_proc);
#define INSTANCE_PROC(name)                                                   \
   PFN_##name name = (PFN_##name)get_proc(instance, #name);                   \
   assert(name)

   VkInstance instance = VK_NULL_HANDLE;
   INSTANCE_PROC(vkCreateInstance);
   assert(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3,
      },
   }, NULL, &instance) == VK_SUCCESS);

   INSTANCE_PROC(vkCreateDevice);
   INSTANCE_PROC(vkDestroyInstance);
   INSTANCE_PROC(vkEnumeratePhysicalDevices);
   INSTANCE_PROC(vkGetDeviceProcAddr);

   uint32_t count = 1;
   VkPhysicalDevice pdev;
   assert(vkEnumeratePhysicalDevices(instance, &count, &pdev) == VK_SUCCESS);

   VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopmat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
      .cooperativeMatrix = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &coopmat,
      .shaderFloat16 = VK_TRUE,
      .vulkanMemoryModel = VK_TRUE,
   };
   assert(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan11Features){
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
         .pNext = &vk12,
         .storageBuffer16BitAccess = VK_TRUE,
      },
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1,
         .pQueuePriorities = &(float){ 1.0f },
      },
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames =
         &(const char *){ VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME },
   }, NULL, &device) == VK_SUCCESS);

#define LOAD_PROC(name)                                                       \
   vk.name = (PFN_vk##name)vkGetDeviceProcAddr(device, "vk" #name);           \
   assert(vk.name);
   DEVICE_PROCS(LOAD_PROC)

   vk.GetDeviceQueue(device, 0, 0, &queue);

   struct pvr_device *dev = pvr_device_from_handle(device);
   dev->pdevice->memory.memoryHeaps[0].size = HEAP_SIZE;

   assert(vk.CreateCommandPool(device, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   }, NULL, &cmd_pool) == VK_SUCCESS);

   VkBuffer buffer;
   assert(vk.CreateBuffer(device, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   }, NULL, &buffer) == VK_SUCCESS);
   VkMemoryRequirements reqs;
   vk.GetBufferMemoryRequirements(device, buffer, &reqs);
   VkDeviceMemory memory;
   assert(vk.AllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = ffs(reqs.memoryTypeBits) - 1,
   }, NULL, &memory) == VK_SUCCESS);
   assert(vk.BindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS);

   VkDescriptorSetLayoutBinding bindings[3];
   for (unsigned i = 0; i < ARRAY_SIZE(bindings); i++) {
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
   }
   VkDescriptorSetLayout set_layout;
   assert(vk.CreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   }, NULL, &set_layout) == VK_SUCCESS);
   VkDescriptorPool set_pool;
   assert(vk.CreateDescriptorPool(device, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &(VkDescriptorPoolSize){
         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = ARRAY_SIZE(bindings),
      },
   }, NULL, &set_pool) == VK_SUCCESS);
   assert(vk.AllocateDescriptorSets(device, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   }, &set) == VK_SUCCESS);
   PFN_vkUpdateDescriptorSets update_sets =
      (PFN_vkUpdateDescriptorSets)vkGetDeviceProcAddr(device,
                                                      "vkUpdateDescriptorSets");
   const VkDescriptorBufferInfo buffer_info = {
      .buffer = buffer,
      .range = VK_WHOLE_SIZE,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bindings); i++) {
      update_sets(device, 1, &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &buffer_info,
      }, 0, NULL);
   }

   assert(vk.CreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .size = 4,
      },
   }, NULL, &layout) == VK_SUCCESS);
   pipeline = create_pipeline(pvr_volcanic_memory_limit_spv,
                              sizeof(pvr_volcanic_memory_limit_spv));
   small_pipeline = create_pipeline(pvr_volcanic_memory_limit_small_spv,
                                    sizeof(pvr_volcanic_memory_limit_small_spv));
   no_shmem_pipeline =
      create_pipeline(pvr_volcanic_memory_limit_no_shmem_spv,
                      sizeof(pvr_volcanic_memory_limit_no_shmem_spv));

   struct pvr_winsys_ops ops = *dev->ws->ops;
   real_ops = dev->ws->ops;
   ops.buffer_create = count_buffer_create;
   ops.buffer_destroy = count_buffer_destroy;
   dev->ws->ops = &ops;

   test_many_command_buffers();
   test_scratch_limit();
   test_threads();
   test_shared_scratch();
   test_jobs_in_flight(&ops);
   test_wait_for_jobs(&ops);
   test_reclaim_completed_batches(&ops);
   test_wait_for_batch(&ops);
   test_submit_waits_for_batch(&ops);
   test_heap();

   dev->ws->ops = real_ops;

   vk.DestroyPipeline(device, pipeline, NULL);
   vk.DestroyPipeline(device, small_pipeline, NULL);
   vk.DestroyPipeline(device, no_shmem_pipeline, NULL);
   vk.DestroyPipelineLayout(device, layout, NULL);
   vk.DestroyDescriptorPool(device, set_pool, NULL);
   vk.DestroyDescriptorSetLayout(device, set_layout, NULL);
   vk.DestroyBuffer(device, buffer, NULL);
   vk.FreeMemory(device, memory, NULL);
   vk.DestroyCommandPool(device, cmd_pool, NULL);
   vk.DestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);

   printf("PASS: pvr_volcanic_memory_limit\n");
   return 0;
}
