/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pvr_volcanic_unfenced_gfx_test.c
 *
 * \brief Checks that jobs without a fence are still tracked until they are done.
 *
 * If nothing is signaled by a submission that only draws, its last job can go
 * without a fence, provided that the winsys can make one later. Until then, only
 * the job's sequence number is known. Whoever needs to know when it is done has
 * to ask for the fence:
 *
 * - Recording, if there is only enough scratch space once the job is done.
 * - Destroying the device.
 *
 * The memory of the job must be kept for as long as it runs, or for good if that
 * can't be found out.
 *
 * Runs all tests, or those given as arguments.
 */

#undef NDEBUG
#include <assert.h>
#include <dlfcn.h>
#include <poll.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"
#include "pvr_volcanic_subgroup_scratch_spv.h"
#include "pvr_winsys.h"
#include "util/u_atomic.h"
#include "vk_sync.h"
#include "pvr_rt_dataset.h"
#include "volcanic/pvr_volcanic_private.h"

#define MiB (1024ull * 1024ull)
#define HEAP_SIZE (1024 * MiB)

/* How long recording may wait for a job that doesn't finish. */
#define WAIT_BOUND_MS 200
/* No wait of the driver for a job may be longer. */
#define MAX_WAIT_MS 10000

#define DEVICE_PROCS(X)                                                       \
   X(AllocateCommandBuffers)                                                  \
   X(AllocateMemory)                                                          \
   X(BeginCommandBuffer)                                                      \
   X(BindImageMemory)                                                         \
   X(CmdBeginRendering)                                                       \
   X(CmdBindPipeline)                                                         \
   X(CmdDispatch)                                                             \
   X(CmdDraw)                                                                 \
   X(CmdEndRendering)                                                         \
   X(CmdPipelineBarrier)                                                      \
   X(CreateCommandPool)                                                       \
   X(CreateComputePipelines)                                                  \
   X(CreateGraphicsPipelines)                                                 \
   X(CreateImage)                                                             \
   X(CreateImageView)                                                         \
   X(CreatePipelineLayout)                                                    \
   X(CreateShaderModule)                                                      \
   X(DestroyCommandPool)                                                      \
   X(DestroyDevice)                                                           \
   X(DestroyImage)                                                            \
   X(DestroyImageView)                                                        \
   X(DestroyPipeline)                                                         \
   X(DestroyPipelineLayout)                                                   \
   X(DestroyShaderModule)                                                     \
   X(DeviceWaitIdle)                                                          \
   X(EndCommandBuffer)                                                        \
   X(FreeMemory)                                                              \
   X(GetDeviceQueue)                                                          \
   X(GetImageMemoryRequirements)                                              \
   X(QueueSubmit)                                                             \
   X(QueueWaitIdle)                                                           \
   X(ResetCommandBuffer)

static struct {
#define DECLARE_PROC(name) PFN_vk##name name;
   DEVICE_PROCS(DECLARE_PROC)
#undef DECLARE_PROC
} vk;

static PFN_vkCreateDevice create_device;
static PFN_vkGetDeviceProcAddr get_device_proc;
static VkPhysicalDevice pdev;

static VkDevice device;
static struct pvr_device *dev;
static struct pvr_queue *drv_queue;
static VkQueue queue;
static VkCommandPool cmd_pool;
static VkCommandBuffer cmds[2];
static VkImage image;
static VkDeviceMemory image_memory;
static VkImageView view;
static VkPipelineLayout layout;
/* Has subgroup operations, so each command buffer needs its scratch space. */
static VkPipeline pipeline;

/* The shim's jobs are done right away. The one without a fence isn't: the sync
 * file of its fence is a pipe, which becomes readable once the job is done.
 */
static struct {
   int fds[2];
   bool finished;
   /* The driver doesn't get to see it finish in time. */
   bool hangs;
   /* Fences that were asked for, and the result of doing so. */
   unsigned fences;
   VkResult fence_result;
   /* Waits for the job that have begun. */
   unsigned waits;
   sem_t waiting;
   const struct vk_sync_type *real_type;
   struct vk_sync_type type;
} job;

static struct {
   const struct pvr_winsys_ops *real_ops;
   struct pvr_winsys_ops ops;
   int64_t live_bytes;
   bool destroying;
   bool ctx_destroyed;
   /* What was known when the context was destroyed. */
   bool ctx_unquiesced;
} ws;

static int64_t now_ns(void)
{
   struct timespec ts;
   assert(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
   return ts.tv_sec * 1000000000ll + ts.tv_nsec;
}

static bool is_pipe(int fd)
{
   struct stat st;
   return fstat(fd, &st) == 0 && S_ISFIFO(st.st_mode);
}

/* Takes precedence over the shim's, to report that the job succeeded. */
int ioctl(int fd, unsigned long request, ...)
{
   static int (*next_ioctl)(int fd, unsigned long request, ...);
   va_list ap;

   va_start(ap, request);
   void *arg = va_arg(ap, void *);
   va_end(ap);

   if (request == PVR_SYNC_IOC_FILE_INFO && is_pipe(fd)) {
      ((struct pvr_sync_file_info_uapi *)arg)->status = 1;
      return 0;
   }

   if (!next_ioctl)
      next_ioctl = dlsym(RTLD_NEXT, "ioctl");
   return next_ioctl(fd, request, arg);
}

/* Takes precedence over libc's, to know when the driver waits for the job. */
int poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
   static int (*next_poll)(struct pollfd *fds, nfds_t nfds, int timeout);

   if (!next_poll)
      next_poll = dlsym(RTLD_NEXT, "poll");
   if (nfds == 1 && timeout != 0 && is_pipe(fds[0].fd)) {
      assert(timeout > 0 && timeout <= MAX_WAIT_MS);
      p_atomic_inc(&job.waits);
      assert(sem_post(&job.waiting) == 0);
   }
   return next_poll(fds, nfds, timeout);
}

static VkResult job_export(struct vk_device *vk_dev,
                           struct vk_sync *sync,
                           int *sync_file)
{
   if (p_atomic_read(&job.finished))
      return job.real_type->export_sync_file(vk_dev, sync, sync_file);
   *sync_file = dup(job.fds[0]);
   assert(*sync_file >= 0);
   return VK_SUCCESS;
}

static VkResult job_wait(struct vk_device *vk_dev,
                         struct vk_sync *sync,
                         uint64_t value,
                         enum vk_sync_wait_flags flags,
                         uint64_t deadline)
{
   (void)vk_dev;
   (void)sync;
   (void)value;
   (void)flags;

   const int64_t left_ns = (int64_t)deadline - now_ns();
   assert(left_ns <= MAX_WAIT_MS * 1000000ll);
   if (job.hangs) {
      p_atomic_inc(&job.waits);
      return VK_TIMEOUT;
   }

   struct pollfd fd = { .fd = job.fds[0], .events = POLLIN };
   const int timeout = left_ns > 0 ? left_ns / 1000000 : 0;
   return poll(&fd, 1, timeout) > 0 ? VK_SUCCESS : VK_TIMEOUT;
}

static VkResult export_timeline_frag(const struct pvr_winsys_render_ctx *ctx,
                                     struct vk_sync *sync)
{
   p_atomic_inc(&job.fences);
   if (job.fence_result != VK_SUCCESS)
      return job.fence_result;

   const VkResult result = ctx->ws->ops->null_job_submit(
      ctx->ws, NULL, 0, &(struct vk_sync_signal){
         .sync = sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
      });
   if (result == VK_SUCCESS && !p_atomic_read(&job.finished)) {
      assert(sync->type != &job.type);
      job.real_type = sync->type;
      job.type = *sync->type;
      job.type.export_sync_file = job_export;
      job.type.wait = job_wait;
      job.type.wait_many = NULL;
      sync->type = &job.type;
   }
   return result;
}

static void finish_job(void)
{
   assert(!job.finished);
   p_atomic_set(&job.finished, true);
   assert(write(job.fds[1], "", 1) == 1);
}

static VkResult count_buffer_create(struct pvr_winsys *winsys,
                                    uint64_t size,
                                    uint64_t alignment,
                                    enum pvr_winsys_bo_type type,
                                    uint32_t flags,
                                    struct pvr_winsys_bo **const bo_out)
{
   const VkResult result = ws.real_ops->buffer_create(
      winsys, size, alignment, type, flags, bo_out);
   if (result == VK_SUCCESS)
      p_atomic_add(&ws.live_bytes, (int64_t)(*bo_out)->size);
   return result;
}

static void count_buffer_destroy(struct pvr_winsys_bo *bo)
{
   /* The job could use any of them. */
   if (ws.destroying)
      assert(p_atomic_read(&job.finished));
   p_atomic_add(&ws.live_bytes, -(int64_t)bo->size);
   ws.real_ops->buffer_destroy(bo);
}

static void check_render_ctx_destroy(struct pvr_winsys_render_ctx *ctx)
{
   assert(ws.destroying && !ws.ctx_destroyed);
   ws.ctx_destroyed = true;
   ws.ctx_unquiesced = ctx->ws->compute_teardown_unquiesced;
   ws.real_ops->render_ctx_destroy(ctx);
}

static VkShaderModule create_module(const uint32_t *spv, size_t size)
{
   VkShaderModule module;
   assert(vk.CreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = spv,
   }, NULL, &module) == VK_SUCCESS);
   return module;
}

static void create_pipeline(void)
{
   VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = create_module(subgroup_wide_vert_spv,
                                 sizeof(subgroup_wide_vert_spv)),
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = create_module(subgroup_wide_frag_spv,
                                 sizeof(subgroup_wide_frag_spv)),
         .pName = "main",
      },
   };

   assert(vk.CreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   }, NULL, &layout) == VK_SUCCESS);
   assert(vk.CreateGraphicsPipelines(device, VK_NULL_HANDLE, 1,
                                     &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
         .colorAttachmentCount = 1,
         .pColorAttachmentFormats = &(VkFormat){ VK_FORMAT_R8G8B8A8_UNORM },
      },
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      },
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      },
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1,
         .pViewports = &(VkViewport){ 0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f },
         .scissorCount = 1,
         .pScissors = &(VkRect2D){ { 0, 0 }, { 64, 64 } },
      },
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .lineWidth = 1.0f,
      },
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      },
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1,
         .pAttachments = &(VkPipelineColorBlendAttachmentState){
            .colorWriteMask = 0xf,
         },
      },
      .layout = layout,
   }, NULL, &pipeline) == VK_SUCCESS);
   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++)
      vk.DestroyShaderModule(device, stages[i].module, NULL);
}

static VkResult record(VkCommandBuffer cmd)
{
   assert(vk.BeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   vk.CmdBeginRendering(cmd, &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { 64, 64 } },
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   });
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vk.CmdDraw(cmd, 3, 1, 0, 0);
   vk.CmdEndRendering(cmd);
   return vk.EndCommandBuffer(cmd);
}

static void reset(VkCommandBuffer cmd)
{
   assert(vk.ResetCommandBuffer(
             cmd, VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS);
}

static void submit(VkCommandBuffer cmd)
{
   assert(vk.QueueSubmit(queue, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
}

static bool has_batch(void)
{
   simple_mtx_lock(&drv_queue->volcanic_inflight_mtx);
   const bool result = !list_is_empty(&drv_queue->volcanic_inflight_bo_batches);
   simple_mtx_unlock(&drv_queue->volcanic_inflight_mtx);
   return result;
}

/* Creates a device with a job in flight that has no fence. The job is the only
 * one that still uses the scratch space of its command buffer.
 */
static void begin_test(void)
{
   assert(create_device(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan12Features){
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
         .pNext = &(VkPhysicalDeviceVulkan13Features){
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .dynamicRendering = VK_TRUE,
         },
         .shaderSubgroupExtendedTypes = VK_TRUE,
      },
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1,
         .pQueuePriorities = &(float){ 1.0f },
      },
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){ .shaderInt64 = VK_TRUE },
   }, NULL, &device) == VK_SUCCESS);
#define LOAD_PROC(name)                                                       \
   vk.name = (PFN_vk##name)get_device_proc(device, "vk" #name);               \
   assert(vk.name);
   DEVICE_PROCS(LOAD_PROC)
#undef LOAD_PROC

   vk.GetDeviceQueue(device, 0, 0, &queue);
   drv_queue = pvr_queue_from_handle(queue);
   dev = pvr_device_from_handle(device);
   dev->pdevice->memory.memoryHeaps[0].size = HEAP_SIZE;

   if (job.fds[1]) {
      close(job.fds[0]);
      close(job.fds[1]);
      sem_destroy(&job.waiting);
   }
   memset(&job, 0, sizeof(job));
   assert(pipe(job.fds) == 0);
   assert(sem_init(&job.waiting, 0, 0) == 0);

   memset(&ws, 0, sizeof(ws));
   ws.real_ops = dev->ws->ops;
   ws.ops = *dev->ws->ops;
   ws.ops.buffer_create = count_buffer_create;
   ws.ops.buffer_destroy = count_buffer_destroy;
   ws.ops.render_ctx_destroy = check_render_ctx_destroy;
   dev->ws->ops = &ws.ops;

   assert(vk.CreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   }, NULL, &image) == VK_SUCCESS);
   VkMemoryRequirements reqs;
   vk.GetImageMemoryRequirements(device, image, &reqs);
   assert(vk.AllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = ffs(reqs.memoryTypeBits) - 1,
   }, NULL, &image_memory) == VK_SUCCESS);
   assert(vk.BindImageMemory(device, image, image_memory, 0) == VK_SUCCESS);
   assert(vk.CreateImageView(device, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = 1,
         .layerCount = 1,
      },
   }, NULL, &view) == VK_SUCCESS);
   create_pipeline();

   assert(vk.CreateCommandPool(device, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   }, NULL, &cmd_pool) == VK_SUCCESS);
   assert(vk.AllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cmd_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = ARRAY_SIZE(cmds),
   }, cmds) == VK_SUCCESS);

   /* Only jobs that follow others which only drew can go without a fence. */
   dev->ws->features.volcanic_direct_kmd_info = true;
   for (unsigned i = 0; i < 2; i++) {
      assert(record(cmds[0]) == VK_SUCCESS);
      submit(cmds[0]);
      assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);
      reset(cmds[0]);
   }
   assert(drv_queue->volcanic_wait_sync_is_frag_only);
   assert(drv_queue->volcanic_completed_seq == drv_queue->volcanic_submit_seq);

   struct pvr_volcanic_render_ctx *ctx =
      (struct pvr_volcanic_render_ctx *)drv_queue->gfx_ctx;
   ctx->ws_ctx->export_timeline_frag = export_timeline_frag;
   assert(record(cmds[0]) == VK_SUCCESS);
   submit(cmds[0]);
   assert(drv_queue->volcanic_wait_sync_seq < drv_queue->volcanic_submit_seq);
   assert(drv_queue->volcanic_completed_seq < drv_queue->volcanic_submit_seq);
   assert(job.fences == 0);

   const uint64_t used = p_atomic_read(&dev->scratch_used);
   assert(used > 0);
   reset(cmds[0]);
   assert(p_atomic_read(&dev->scratch_used) == used);
   assert(has_batch());
}

static void destroy_device(void)
{
   vk.DestroyPipeline(device, pipeline, NULL);
   vk.DestroyPipelineLayout(device, layout, NULL);
   vk.DestroyImageView(device, view, NULL);
   vk.DestroyImage(device, image, NULL);
   vk.FreeMemory(device, image_memory, NULL);
   vk.DestroyCommandPool(device, cmd_pool, NULL);
   ws.destroying = true;
   vk.DestroyDevice(device, NULL);
   assert(ws.ctx_destroyed);
}

/* Destroys the device when there is nothing left to wait for. */
static int64_t destroy_idle_device(void)
{
   if (!job.finished)
      finish_job();
   assert(vk.DeviceWaitIdle(device) == VK_SUCCESS);
   assert(drv_queue->volcanic_completed_seq == drv_queue->volcanic_submit_seq);
   destroy_device();
   assert(!ws.ctx_unquiesced);
   return ws.live_bytes;
}

static bool wait_over;
static uint64_t held_scratch;

static void *finish_job_when_waited_for(void *data)
{
   (void)data;

   /* No sleep: the driver either waits for the job or is done without. */
   assert(sem_wait(&job.waiting) == 0);
   if (p_atomic_read(&wait_over))
      return NULL;
   /* It is still running, so it must still have its memory. */
   if (held_scratch)
      assert(p_atomic_read(&dev->scratch_used) == held_scratch);
   finish_job();
   return NULL;
}

static pthread_t start_finish_thread(void)
{
   pthread_t thread;
   p_atomic_set(&wait_over, false);
   assert(pthread_create(&thread, NULL, finish_job_when_waited_for, NULL) == 0);
   return thread;
}

static void join_finish_thread(pthread_t thread)
{
   p_atomic_set(&wait_over, true);
   assert(sem_post(&job.waiting) == 0);
   assert(pthread_join(thread, NULL) == 0);
}

/* There is only room for a command buffer once the job is done. */
static void use_up_scratch(void)
{
   held_scratch = p_atomic_read(&dev->scratch_used);
   dev->pdevice->memory.memoryHeaps[0].size = held_scratch * 4;
}

/* Recording waits for the job, and has its memory afterwards. */
static void test_record(void)
{
   begin_test();
   use_up_scratch();
   const uint64_t wait_sync_seq = drv_queue->volcanic_wait_sync_seq;
   const struct vk_sync *wait_sync = drv_queue->volcanic_wait_sync;

   /* Another thread may be submitting, which can take longer than recording may
    * wait. Neither wait for it, nor change what it uses.
    */
   simple_mtx_lock(&drv_queue->volcanic_tess_submit_mtx);
   const pthread_t thread = start_finish_thread();
   const VkResult result = record(cmds[1]);
   join_finish_thread(thread);
   simple_mtx_unlock(&drv_queue->volcanic_tess_submit_mtx);

   assert(result == VK_SUCCESS);
   assert(job.finished && job.fences == 1 && job.waits == 1);
   assert(p_atomic_read(&dev->scratch_used) <= held_scratch);
   assert(!has_batch());
   assert(drv_queue->volcanic_completed_seq == drv_queue->volcanic_submit_seq);
   assert(drv_queue->volcanic_wait_sync_seq == wait_sync_seq);
   assert(drv_queue->volcanic_wait_sync == wait_sync);

   submit(cmds[1]);
   destroy_idle_device();
}

/* Recording gives up on a job that doesn't finish, which keeps its memory. */
static void test_record_timeout(void)
{
   begin_test();
   use_up_scratch();
   dev->volcanic.scratch_wait_ms = WAIT_BOUND_MS;

   const int64_t start = now_ns();
   assert(record(cmds[1]) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   /* Timeouts are rounded down to milliseconds. */
   assert(now_ns() - start >= (WAIT_BOUND_MS - 5) * 1000000ll);
   assert(job.fences == 1 && job.waits == 1);
   assert(p_atomic_read(&dev->scratch_used) == held_scratch);
   assert(has_batch());
   assert(drv_queue->volcanic_completed_seq < drv_queue->volcanic_submit_seq);

   /* That is no reason to lose the device. */
   finish_job();
   reset(cmds[1]);
   assert(record(cmds[1]) == VK_SUCCESS);
   assert(!has_batch());
   destroy_idle_device();
}

/* Without a fence, recording fails. The job keeps its memory. */
static void test_record_no_fence(void)
{
   begin_test();
   use_up_scratch();

   job.fence_result = VK_ERROR_OUT_OF_HOST_MEMORY;
   assert(record(cmds[1]) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(job.waits == 0);
   assert(p_atomic_read(&dev->scratch_used) == held_scratch);
   assert(has_batch());
   assert(!p_atomic_read(&dev->volcanic_unquiesced_loss));

   job.fence_result = VK_SUCCESS;
   destroy_idle_device();
}

/* Destroying the device waits for the job, and then frees everything. */
static void test_destroy(void)
{
   begin_test();
   const int64_t idle_bytes = destroy_idle_device();

   begin_test();
   held_scratch = 0;
   const pthread_t thread = start_finish_thread();
   destroy_device();
   join_finish_thread(thread);
   assert(job.finished && job.fences == 1 && job.waits == 1);
   assert(!ws.ctx_unquiesced);
   assert(ws.live_bytes == idle_bytes);
}

/* If the job doesn't finish, destroying the device ends anyway. Nothing that the
 * job could use is freed, which count_buffer_destroy() checks.
 */
static void test_destroy_timeout(void)
{
   begin_test();
   job.hangs = true;
   destroy_device();
   assert(!job.finished && job.fences == 1 && job.waits == 1);
   assert(ws.ctx_unquiesced);
}

/* The same if there is no way to know, even if no batch tells of the job. */
static void test_destroy_no_fence(bool batch)
{
   begin_test();
   job.fence_result = VK_ERROR_OUT_OF_HOST_MEMORY;
   if (!batch) {
      simple_mtx_lock(&drv_queue->volcanic_inflight_mtx);
      list_splicetail(&drv_queue->volcanic_inflight_bo_batches,
                      &dev->volcanic_deferred_bo_batches);
      list_inithead(&drv_queue->volcanic_inflight_bo_batches);
      simple_mtx_unlock(&drv_queue->volcanic_inflight_mtx);
   }
   destroy_device();
   assert(!job.finished && job.fences == 1 && job.waits == 0);
   assert(ws.ctx_unquiesced);
}

static void test_destroy_no_fence_batch(void)
{
   test_destroy_no_fence(true);
}

static void test_destroy_no_fence_no_batch(void)
{
   test_destroy_no_fence(false);
}

/* Empty compute shader with a 1x1x1 local size and no shared state. */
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

static struct {
   bool active;
   bool compute_done;
   bool hold_gfx;
   unsigned merge_calls;
   unsigned render_frag_signals;
   struct vk_sync_type comp_type;
   const struct vk_sync_type *comp_real_type;
   struct vk_sync_type gfx_type;
   const struct vk_sync_type *gfx_real_type;
   struct vk_sync_type merged_type;
   const struct vk_sync_type *merged_real_type;
   VkResult (*real_compute_submit)(const struct pvr_winsys_compute_ctx *,
                                   const struct pvr_winsys_compute_submit_info *,
                                   const struct pvr_device_info *,
                                   struct vk_sync *);
   VkResult (*real_render_submit)(const struct pvr_winsys_render_ctx *,
                                  const struct pvr_winsys_render_submit_info *,
                                  const struct pvr_device_info *,
                                  struct vk_sync *,
                                  struct vk_sync *);
   VkResult (*real_null_job_submit)(struct pvr_winsys *,
                                    struct vk_sync_wait *,
                                    uint32_t,
                                    struct vk_sync_signal *);
} reap_spy;

static VkResult reap_wait_comp(struct vk_device *d,
                               struct vk_sync *sync,
                               uint64_t wait_value,
                               enum vk_sync_wait_flags wait_flags,
                               uint64_t abs_timeout_ns)
{
   (void)d; (void)sync; (void)wait_value; (void)wait_flags; (void)abs_timeout_ns;
   return reap_spy.compute_done ? VK_SUCCESS : VK_TIMEOUT;
}

static VkResult reap_export_comp(struct vk_device *d,
                                 struct vk_sync *sync,
                                 int *sync_fd)
{
   if (reap_spy.compute_done) {
      *sync_fd = -1;
      return VK_SUCCESS;
   }
   return reap_spy.comp_real_type->export_sync_file(d, sync, sync_fd);
}

static VkResult reap_wait_gfx(struct vk_device *d,
                              struct vk_sync *sync,
                              uint64_t wait_value,
                              enum vk_sync_wait_flags wait_flags,
                              uint64_t abs_timeout_ns)
{
   (void)d; (void)sync; (void)wait_value; (void)wait_flags; (void)abs_timeout_ns;
   return reap_spy.hold_gfx ? VK_TIMEOUT : VK_SUCCESS;
}

static VkResult reap_export_gfx(struct vk_device *d,
                                struct vk_sync *sync,
                                int *sync_fd)
{
   if (!reap_spy.hold_gfx) {
      *sync_fd = -1;
      return VK_SUCCESS;
   }
   return reap_spy.gfx_real_type->export_sync_file(d, sync, sync_fd);
}

static VkResult reap_wait_merged(struct vk_device *d,
                                 struct vk_sync *sync,
                                 uint64_t wait_value,
                                 enum vk_sync_wait_flags wait_flags,
                                 uint64_t abs_timeout_ns)
{
   (void)d; (void)sync; (void)wait_value; (void)wait_flags; (void)abs_timeout_ns;
   return (reap_spy.compute_done && !reap_spy.hold_gfx) ? VK_SUCCESS : VK_TIMEOUT;
}

static VkResult reap_export_merged(struct vk_device *d,
                                   struct vk_sync *sync,
                                   int *sync_fd)
{
   if (reap_spy.compute_done && !reap_spy.hold_gfx) {
      *sync_fd = -1;
      return VK_SUCCESS;
   }
   /* noop drm-shim stubs export_sync_file as -1 (already signaled);
    * return the pipe fd while the spy models an unsignaled merged sync.
    */
   (void)d;
   (void)sync;
   *sync_fd = dup(job.fds[0]);
   assert(*sync_fd >= 0);
   return VK_SUCCESS;
}

static VkResult reap_compute_submit(const struct pvr_winsys_compute_ctx *ctx,
                                    const struct pvr_winsys_compute_submit_info *info,
                                    const struct pvr_device_info *dev_info,
                                    struct vk_sync *signal)
{
   VkResult res = reap_spy.real_compute_submit(ctx, info, dev_info, signal);
   if (res == VK_SUCCESS && signal && reap_spy.active) {
      if (!reap_spy.comp_real_type) {
         reap_spy.comp_real_type = signal->type;
         reap_spy.comp_type = *signal->type;
         reap_spy.comp_type.wait = reap_wait_comp;
         reap_spy.comp_type.wait_many = NULL;
         reap_spy.comp_type.export_sync_file = reap_export_comp;
      }
      signal->type = &reap_spy.comp_type;
   }
   return res;
}

static VkResult reap_render_submit(const struct pvr_winsys_render_ctx *ctx,
                                   const struct pvr_winsys_render_submit_info *info,
                                   const struct pvr_device_info *dev_info,
                                   struct vk_sync *signal_geom,
                                   struct vk_sync *signal_frag)
{
   if (reap_spy.active && signal_frag)
      reap_spy.render_frag_signals++;
   VkResult res = reap_spy.real_render_submit(ctx, info, dev_info,
                                              signal_geom, signal_frag);
   if (res == VK_SUCCESS && signal_frag && reap_spy.active) {
      if (!reap_spy.gfx_real_type) {
         reap_spy.gfx_real_type = signal_frag->type;
         reap_spy.gfx_type = *signal_frag->type;
         reap_spy.gfx_type.wait = reap_wait_gfx;
         reap_spy.gfx_type.wait_many = NULL;
         reap_spy.gfx_type.export_sync_file = reap_export_gfx;
      }
      signal_frag->type = &reap_spy.gfx_type;
   }
   return res;
}

static VkResult reap_null_job_submit(struct pvr_winsys *winsys,
                                     struct vk_sync_wait *waits,
                                     uint32_t wait_count,
                                     struct vk_sync_signal *signal)
{
   if (reap_spy.active && wait_count == 2U)
      reap_spy.merge_calls++;
   VkResult res = reap_spy.real_null_job_submit(winsys, waits, wait_count, signal);
   if (res == VK_SUCCESS && reap_spy.active && wait_count == 2U && signal &&
       signal->sync) {
      if (!reap_spy.merged_real_type) {
         reap_spy.merged_real_type = signal->sync->type;
         reap_spy.merged_type = *signal->sync->type;
         reap_spy.merged_type.wait = reap_wait_merged;
         reap_spy.merged_type.wait_many = NULL;
         reap_spy.merged_type.export_sync_file = reap_export_merged;
      }
      signal->sync->type = &reap_spy.merged_type;
   }
   return res;
}

static VkPipeline create_empty_compute_pipeline(VkShaderModule *mod_out)
{
   *mod_out = create_module(empty_comp_spv, sizeof(empty_comp_spv));
   VkPipeline comp_pipe = VK_NULL_HANDLE;
   assert(vk.CreateComputePipelines(device, VK_NULL_HANDLE, 1,
                                    &(VkComputePipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = *mod_out,
         .pName = "main",
      },
      .layout = layout,
   }, NULL, &comp_pipe) == VK_SUCCESS);
   return comp_pipe;
}

static void record_dispatch_only(VkCommandBuffer cmd, VkPipeline comp_pipe)
{
   reset(cmd);
   assert(vk.BeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
   vk.CmdDispatch(cmd, 1, 1, 1);
   assert(vk.EndCommandBuffer(cmd) == VK_SUCCESS);
}

static void record_gfx_only(VkCommandBuffer cmd, unsigned draws)
{
   reset(cmd);
   assert(vk.BeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   for (unsigned i = 0; i < draws; i++) {
      vk.CmdBeginRendering(cmd, &(VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = { { 0, 0 }, { 64, 64 } },
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &(VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
      });
      vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vk.CmdDraw(cmd, 3, 1, 0, 0);
      vk.CmdEndRendering(cmd);
   }
   assert(vk.EndCommandBuffer(cmd) == VK_SUCCESS);
}

static void install_reap_spy(void)
{
   memset(&reap_spy, 0, sizeof(reap_spy));
   reap_spy.real_compute_submit = ws.ops.compute_submit;
   reap_spy.real_render_submit = ws.ops.render_submit;
   reap_spy.real_null_job_submit = ws.ops.null_job_submit;
   ws.ops.compute_submit = reap_compute_submit;
   ws.ops.render_submit = reap_render_submit;
   ws.ops.null_job_submit = reap_null_job_submit;
   reap_spy.active = true;
}

static void teardown_reap_spy(void)
{
   reap_spy.compute_done = true;
   reap_spy.hold_gfx = false;
   reap_spy.active = false;
   ws.ops.compute_submit = reap_spy.real_compute_submit;
   ws.ops.render_submit = reap_spy.real_render_submit;
   ws.ops.null_job_submit = reap_spy.real_null_job_submit;
}

static void test_reap_completed_compute_sync(void)
{
   begin_test();
   finish_job();
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);

   VkShaderModule cmod = VK_NULL_HANDLE;
   VkPipeline comp_pipe = create_empty_compute_pipeline(&cmod);
   install_reap_spy();
   reap_spy.compute_done = false;
   reap_spy.hold_gfx = true;

   /* Establish a gfx wait_sync, then open an overlapped unsignaled compute lane. */
   record_gfx_only(cmds[0], 1);
   submit(cmds[0]);
   assert(drv_queue->volcanic_gfx_sync == NULL);

   record_dispatch_only(cmds[1], comp_pipe);
   submit(cmds[1]);
   assert(drv_queue->volcanic_compute_sync != NULL);
   assert(drv_queue->volcanic_gfx_sync != NULL);
   assert(reap_spy.merge_calls == 1U);

   /* While compute is unsignaled, gfx kick merges and leaves lanes open. */
   reap_spy.merge_calls = 0U;
   record_gfx_only(cmds[0], 1);
   submit(cmds[0]);
   assert(reap_spy.merge_calls == 1U);
   assert(drv_queue->volcanic_compute_sync != NULL);
   assert(drv_queue->volcanic_gfx_sync != NULL);

   /* Once compute completes, next gfx kick reaps both syncs with 0 merges. */
   reap_spy.compute_done = true;
   reap_spy.merge_calls = 0U;
   record_gfx_only(cmds[0], 1);
   submit(cmds[0]);
   assert(reap_spy.merge_calls == 0U);
   assert(drv_queue->volcanic_compute_sync == NULL);
   assert(drv_queue->volcanic_gfx_sync == NULL);
   assert(drv_queue->volcanic_wait_sync_is_frag_only);

   /* Frag-signal elision is now re-enabled on back-to-back gfx passes. */
   reap_spy.render_frag_signals = 0U;
   record_gfx_only(cmds[0], 2);
   submit(cmds[0]);
   assert(reap_spy.render_frag_signals == 1U);

   teardown_reap_spy();
   vk.DestroyPipeline(device, comp_pipe, NULL);
   vk.DestroyShaderModule(device, cmod, NULL);
   destroy_idle_device();
}

static void test_can_use_seq_mixed_submit(void)
{
   begin_test();
   finish_job();
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);

   VkShaderModule cmod = VK_NULL_HANDLE;
   VkPipeline comp_pipe = create_empty_compute_pipeline(&cmod);
   install_reap_spy();
   reap_spy.compute_done = false;
   reap_spy.hold_gfx = true;

   /* Case A: [compute -> ALL_COMMANDS barrier -> gfx] joins lanes -> seq retirement. */
   reset(cmds[0]);
   assert(vk.BeginCommandBuffer(cmds[0], &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   vk.CmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
   vk.CmdDispatch(cmds[0], 1, 1, 1);
   vk.CmdPipelineBarrier(cmds[0],
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,
                         1, &(VkMemoryBarrier){
                            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
                         },
                         0, NULL, 0, NULL);
   vk.CmdBeginRendering(cmds[0], &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { 64, 64 } },
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   });
   vk.CmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vk.CmdDraw(cmds[0], 3, 1, 0, 0);
   vk.CmdEndRendering(cmds[0]);
   assert(vk.EndCommandBuffer(cmds[0]) == VK_SUCCESS);

   submit(cmds[0]);
   assert(drv_queue->volcanic_compute_sync == NULL);
   assert(drv_queue->volcanic_gfx_sync == NULL);
   assert(has_batch());
   struct pvr_volcanic_deferred_bo_batch *tail =
      list_last_entry(&drv_queue->volcanic_inflight_bo_batches,
                      struct pvr_volcanic_deferred_bo_batch, link);
   assert(tail->sync_fd == -2);

   /* Case B: [gfx -> overlapped unsignaled compute -> gfx] keeps lane open -> sync_fd fallback. */
   reset(cmds[1]);
   assert(vk.BeginCommandBuffer(cmds[1], &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   vk.CmdBindPipeline(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
   vk.CmdDispatch(cmds[1], 1, 1, 1);
   vk.CmdBeginRendering(cmds[1], &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { 64, 64 } },
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   });
   vk.CmdBindPipeline(cmds[1], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vk.CmdDraw(cmds[1], 3, 1, 0, 0);
   vk.CmdEndRendering(cmds[1]);
   assert(vk.EndCommandBuffer(cmds[1]) == VK_SUCCESS);

   submit(cmds[1]);
   assert(drv_queue->volcanic_compute_sync != NULL);
   assert(drv_queue->volcanic_gfx_sync != NULL);
   tail = list_last_entry(&drv_queue->volcanic_inflight_bo_batches,
                          struct pvr_volcanic_deferred_bo_batch, link);
   assert(tail->sync_fd >= 0);

   teardown_reap_spy();
   vk.DestroyPipeline(device, comp_pipe, NULL);
   vk.DestroyShaderModule(device, cmod, NULL);
   destroy_idle_device();
}

static void test_submit_bo_cache(void)
{
   begin_test();
   finish_job();
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);

   /* 1. Empty command buffer caches valid=true, has_gpu_work=false, 0 BOs/RTs. */
   reset(cmds[0]);
   assert(vk.BeginCommandBuffer(cmds[0], &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   assert(vk.EndCommandBuffer(cmds[0]) == VK_SUCCESS);
   struct pvr_volcanic_cmd_buffer *cb0 =
      container_of((struct vk_command_buffer *)cmds[0],
                   struct pvr_volcanic_cmd_buffer, vk);
   assert(cb0->submit_bo_cache_valid);
   assert(!cb0->submit_bo_cache_has_gpu_work);
   assert(cb0->submit_bo_manifest == NULL);

   /* Submitting an empty cached CB produces no inflight batch. */
   submit(cmds[0]);
   assert(list_is_empty(&drv_queue->volcanic_inflight_bo_batches));

   /* 2. Graphics CB: cache populated at EndCommandBuffer, reused across submits. */
   reset(cmds[0]);
   assert(!cb0->submit_bo_cache_valid);
   assert(!cb0->submit_bo_cache_has_gpu_work);
   assert(vk.BeginCommandBuffer(cmds[0], &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   vk.CmdBeginRendering(cmds[0], &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { 64, 64 } },
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   });
   vk.CmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vk.CmdDraw(cmds[0], 3, 1, 0, 0);
   vk.CmdEndRendering(cmds[0]);
   assert(vk.EndCommandBuffer(cmds[0]) == VK_SUCCESS);

   assert(cb0->submit_bo_cache_valid);
   assert(cb0->submit_bo_cache_has_gpu_work);
   assert(cb0->submit_bo_manifest != NULL);
   const uint32_t cached_bos = cb0->submit_bo_manifest->bo_count;
   const uint32_t cached_rts = cb0->submit_bo_manifest->rt_dataset_count;
   assert(cached_bos > 0U);
   assert(cached_rts == 1U);

   /* Submit twice and confirm batch shares the cached immutable manifest. */
   for (unsigned iter = 0U; iter < 2U; iter++) {
      submit(cmds[0]);
      assert(!list_is_empty(&drv_queue->volcanic_inflight_bo_batches));
      struct pvr_volcanic_deferred_bo_batch *tail =
         list_last_entry(&drv_queue->volcanic_inflight_bo_batches,
                         struct pvr_volcanic_deferred_bo_batch, link);
      assert(tail->manifest_count == 1U);
      assert(tail->manifests[0] == cb0->submit_bo_manifest);
      assert(tail->manifests[0]->bo_count == cached_bos);
      assert(tail->manifests[0]->rt_dataset_count == cached_rts);
   }
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);

   /* 3. >256 distinct BOs (forces hash table usage & exact deduplication). */
   reset(cmds[0]);
   assert(vk.BeginCommandBuffer(cmds[0], &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   vk.CmdBeginRendering(cmds[0], &(VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { 64, 64 } },
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &(VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      },
   });
   vk.CmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vk.CmdDraw(cmds[0], 3, 1, 0, 0);
   vk.CmdEndRendering(cmds[0]);
   struct pvr_bo *extra_bos[600];
   for (unsigned i = 0U; i < ARRAY_SIZE(extra_bos); i++) {
      extra_bos[i] = calloc(1, sizeof(*extra_bos[i]));
      assert(extra_bos[i]);
      p_atomic_set(&extra_bos[i]->ref_count, 1);
      list_addtail(&extra_bos[i]->link, &cb0->bo_list);
   }
   /* Also add duplicates to verify deduplication. */
   for (unsigned i = 0U; i < 64U; i++) {
      struct pvr_bo **slot =
         util_dynarray_grow(&cb0->outgrown_scratch_bos, struct pvr_bo *, 1U);
      assert(slot);
      *slot = extra_bos[i];
   }
   assert(vk.EndCommandBuffer(cmds[0]) == VK_SUCCESS);
   assert(cb0->submit_bo_cache_valid);
   assert(cb0->submit_bo_manifest != NULL);
   const uint32_t big_cached_bos = cb0->submit_bo_manifest->bo_count;
   assert(big_cached_bos == cached_bos + ARRAY_SIZE(extra_bos));
   /* Unlink and free synthetic BOs before resetting cb0. Drop the manifest's
    * extra refs on real BOs/RTs without calling unexported driver symbols on
    * the fake extra_bos entries.
    */
   for (uint32_t i = 0U; i < cb0->submit_bo_manifest->bo_count; i++) {
      struct pvr_bo *bo = cb0->submit_bo_manifest->bos[i];
      bool is_extra = false;
      for (unsigned j = 0U; j < ARRAY_SIZE(extra_bos); j++) {
         if (bo == extra_bos[j]) {
            is_extra = true;
            break;
         }
      }
      if (!is_extra) {
         assert(p_atomic_read(&bo->ref_count) > 1);
         p_atomic_dec(&bo->ref_count);
      }
   }
   for (uint32_t i = 0U; i < cb0->submit_bo_manifest->rt_dataset_count; i++) {
      struct pvr_rt_dataset *rt = cb0->submit_bo_manifest->rt_datasets[i];
      assert(p_atomic_read(&rt->ref_count) > 1);
      p_atomic_dec(&rt->ref_count);
   }
   free(cb0->submit_bo_manifest);
   cb0->submit_bo_manifest = NULL;
   util_dynarray_clear(&cb0->outgrown_scratch_bos);
   for (unsigned i = 0U; i < ARRAY_SIZE(extra_bos); i++) {
      list_del(&extra_bos[i]->link);
      free(extra_bos[i]);
   }
   cb0->submit_bo_cache_valid = false;

   /* 4. Reset clears cache validity cleanly. */
   reset(cmds[0]);
   assert(!cb0->submit_bo_cache_valid);
   assert(!cb0->submit_bo_cache_has_gpu_work);

   destroy_idle_device();
}

static const struct {
   const char *name;
   void (*run)(void);
} tests[] = {
   { "record", test_record },
   { "record_timeout", test_record_timeout },
   { "record_no_fence", test_record_no_fence },
   { "destroy", test_destroy },
   { "destroy_timeout", test_destroy_timeout },
   { "destroy_no_fence_batch", test_destroy_no_fence_batch },
   { "destroy_no_fence_no_batch", test_destroy_no_fence_no_batch },
   { "reap_completed_compute_sync", test_reap_completed_compute_sync },
   { "can_use_seq_mixed_submit", test_can_use_seq_mixed_submit },
   { "submit_bo_cache", test_submit_bo_cache },
};

int main(int argc, char **argv)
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
   create_device = vkCreateDevice;
   get_device_proc = vkGetDeviceProcAddr;

   uint32_t count = 1;
   assert(vkEnumeratePhysicalDevices(instance, &count, &pdev) == VK_SUCCESS);

   unsigned ran = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(tests); i++) {
      bool selected = argc < 2;
      for (int arg = 1; arg < argc; arg++)
         selected |= !strcmp(argv[arg], tests[i].name);
      if (!selected)
         continue;
      tests[i].run();
      printf("%s: ok\n", tests[i].name);
      fflush(stdout);
      ran++;
   }
   assert(ran == (argc < 2 ? ARRAY_SIZE(tests) : argc - 1));

   vkDestroyInstance(instance, NULL);
   printf("PASS: pvr_volcanic_unfenced_gfx\n");
   return 0;
}
