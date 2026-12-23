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
 * kilobyte takes over 64 MiB in every command buffer.
 *
 * Shared memory of jobs in flight counts, too, but is waited for.
 *
 * To save memory, all shaders in a command buffer share their scratch space. As
 * they can run at the same time, they have to agree on how it is divided.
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

/* Unlimited, these would need 4.5 GiB. */
#define NUM_CMDS 64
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
      jobs.type.export_sync_file = export_pipe;
      signal_sync->type = &jobs.type;
   }
   return result;
}

static void *finish_jobs(void *data)
{
   /* Give the main thread time to run out of memory. */
   usleep(50000);
   for (unsigned job = 0; job < NUM_JOBS; job++) {
      while (p_atomic_read(&jobs.count) <= job)
         usleep(100);
      assert(write(jobs.write_fds[job], "", 1) == 1);
      close(jobs.write_fds[job]);
   }
   return NULL;
}

static VkResult record(VkCommandBuffer cmd)
{
   assert(vk.BeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
   }) == VK_SUCCESS);
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                            &set, 0, NULL);
   vk.CmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4,
                       &(uint32_t){ 1 });
   vk.CmdDispatch(cmd, 1, 1, 1);
   vk.CmdDispatch(cmd, 1, 1, 1);
   return vk.EndCommandBuffer(cmd);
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

/* Returns how many command buffers can be recorded. */
static unsigned record_until_failure(const VkCommandBuffer *cmds)
{
   const uint64_t before = live_bytes;

   for (unsigned i = 0; i < NUM_CMDS; i++) {
      const VkResult result = record(cmds[i]);
      /* Allow for the control streams and such. */
      assert(live_bytes - before <= SCRATCH_LIMIT + 16 * MiB);
      if (result != VK_SUCCESS) {
         assert(result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return i;
      }
   }
   assert(!"scratch space isn't limited");
}

static void test_scratch(void)
{
   const struct pvr_volcanic_pipeline *p =
      pvr_volcanic_pipeline_from_handle(pipeline);
   const uint64_t per_cmd =
      (p->compute.scratch_size + (uint64_t)p->compute.spill_size) * 65536;
   printf("scratch %u bytes, spill %u bytes: %.1f MiB per command buffer\n",
          p->compute.scratch_size, p->compute.spill_size,
          (double)per_cmd / MiB);
   /* Needs a different shader if the compiler learns to not spill here. */
   assert(per_cmd >= 32 * MiB);

   VkCommandBuffer cmds[NUM_CMDS];
   alloc_cmds(cmds, NUM_CMDS);

   const unsigned count = record_until_failure(cmds);
   printf("%u command buffers fit in %llu MiB\n", count,
          SCRATCH_LIMIT / MiB);
   assert(count >= 1 && count == SCRATCH_LIMIT / per_cmd);

   /* What was recorded has to work, */
   for (unsigned i = 0; i < count; i++)
      assert(submit(cmds[i]) == VK_SUCCESS);
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);

   /* and the rest once there is memory again. Memory for the submissions
    * doesn't get in the way.
    */
   assert(vk.ResetCommandBuffer(cmds[count], 0) == VK_SUCCESS);
   assert(record(cmds[count]) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(vk.ResetCommandBuffer(
             cmds[0], VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) ==
          VK_SUCCESS);
   assert(vk.ResetCommandBuffer(cmds[count], 0) == VK_SUCCESS);
   assert(record(cmds[count]) == VK_SUCCESS);
   assert(submit(cmds[count]) == VK_SUCCESS);
   assert(vk.QueueWaitIdle(queue) == VK_SUCCESS);

   /* Everything must be returned, also after failures. */
   vk.FreeCommandBuffers(device, cmd_pool, NUM_CMDS, cmds);
   alloc_cmds(cmds, NUM_CMDS);
   assert(record_until_failure(cmds) == count);
   vk.FreeCommandBuffers(device, cmd_pool, NUM_CMDS, cmds);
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

   assert(vk.EndCommandBuffer(cmd) == VK_SUCCESS);
   vk.FreeCommandBuffers(device, cmd_pool, 1, &cmd);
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
   assert(pthread_create(&thread, NULL, finish_jobs, NULL) == 0);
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

static VkResult allocate(uint64_t size, VkDeviceMemory *memory)
{
   return vk.AllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = size,
   }, NULL, memory);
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

   struct pvr_winsys_ops ops = *dev->ws->ops;
   real_ops = dev->ws->ops;
   ops.buffer_create = count_buffer_create;
   ops.buffer_destroy = count_buffer_destroy;
   dev->ws->ops = &ops;

   test_scratch();
   test_shared_scratch();
   test_jobs_in_flight(&ops);
   test_heap();

   dev->ws->ops = real_ops;

   vk.DestroyPipeline(device, pipeline, NULL);
   vk.DestroyPipeline(device, small_pipeline, NULL);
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
