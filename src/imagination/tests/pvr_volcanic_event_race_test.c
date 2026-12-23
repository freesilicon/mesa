/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pvr_volcanic_event_race_test.c
 *
 * \brief Checks that a submission doesn't destroy the sync of an event while
 * another thread uses it.
 *
 * vkGetEventStatus() doesn't need external synchronization, so an application
 * can poll an event while it submits a command buffer which sets it again.
 */

#undef NDEBUG
#include <assert.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_common.h"
#include "util/u_atomic.h"
#include "vk_sync.h"

#define DEVICE_PROCS(X)                                                       \
   X(AllocateCommandBuffers)                                                  \
   X(BeginCommandBuffer)                                                      \
   X(CmdResetEvent)                                                           \
   X(CmdSetEvent)                                                             \
   X(CreateCommandPool)                                                       \
   X(CreateEvent)                                                             \
   X(DestroyCommandPool)                                                      \
   X(DestroyDevice)                                                           \
   X(DestroyEvent)                                                            \
   X(DeviceWaitIdle)                                                          \
   X(EndCommandBuffer)                                                        \
   X(GetDeviceQueue)                                                          \
   X(GetEventStatus)                                                          \
   X(QueueSubmit)                                                             \
   X(ResetEvent)                                                              \
   X(SetEvent)

static struct {
#define DECLARE_PROC(name) PFN_vk##name name;
   DEVICE_PROCS(DECLARE_PROC)
#undef DECLARE_PROC
} vk;

static VkDevice device;
static VkQueue queue;
static VkEvent event;

/* Stands in for the type of the event's sync. Its functions stay busy until the
 * sync is destroyed, or for long enough that it should have been.
 */
static struct {
   const struct vk_sync_type *real_type;
   struct vk_sync_type type;
   bool in_use;
   bool destroyed;
   bool destroyed_in_use;
} spy;

static void spy_use(void)
{
   p_atomic_set(&spy.in_use, true);
   for (unsigned i = 0; i < 200 && !p_atomic_read(&spy.destroyed); i++)
      usleep(1000);
   p_atomic_set(&spy.in_use, false);
}

static VkResult spy_wait_many(struct vk_device *vk_dev,
                              uint32_t wait_count,
                              const struct vk_sync_wait *waits,
                              enum vk_sync_wait_flags wait_flags,
                              uint64_t abs_timeout_ns)
{
   spy_use();
   return VK_SUCCESS;
}

static VkResult
spy_signal(struct vk_device *vk_dev, struct vk_sync *sync, uint64_t value)
{
   spy_use();
   return VK_SUCCESS;
}

static VkResult spy_reset(struct vk_device *vk_dev, struct vk_sync *sync)
{
   spy_use();
   return VK_SUCCESS;
}

static void spy_finish(struct vk_device *vk_dev, struct vk_sync *sync)
{
   if (p_atomic_read(&spy.in_use))
      spy.destroyed_in_use = true;
   p_atomic_set(&spy.destroyed, true);
   spy.real_type->finish(vk_dev, sync);
}

static void *get_status(void *data)
{
   *(VkResult *)data = vk.GetEventStatus(device, event);
   return NULL;
}

static void *set_event(void *data)
{
   *(VkResult *)data = vk.SetEvent(device, event);
   return NULL;
}

static void *reset_event(void *data)
{
   *(VkResult *)data = vk.ResetEvent(device, event);
   return NULL;
}

static void submit(VkCommandBuffer cmd)
{
   assert(vk.QueueSubmit(queue, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
}

/* Submit cmd while another thread is inside of func. */
static void test_race(const char *name,
                      void *(*func)(void *),
                      VkResult expected,
                      VkCommandBuffer set_cmd,
                      VkCommandBuffer cmd,
                      VkResult status_after)
{
   submit(set_cmd);
   assert(vk.GetEventStatus(device, event) == VK_EVENT_SET);

   struct vk_sync *sync = pvr_event_from_handle(event)->sync;
   assert(sync);
   spy.real_type = sync->type;
   spy.type = *sync->type;
   assert(spy.type.wait_many);
   spy.type.wait_many = spy_wait_many;
   spy.type.signal = spy_signal;
   spy.type.reset = spy_reset;
   spy.type.finish = spy_finish;
   spy.in_use = spy.destroyed = spy.destroyed_in_use = false;
   sync->type = &spy.type;

   VkResult result = VK_ERROR_UNKNOWN;
   pthread_t thread;
   assert(pthread_create(&thread, NULL, func, &result) == 0);
   while (!p_atomic_read(&spy.in_use))
      usleep(100);
   submit(cmd);
   assert(pthread_join(thread, NULL) == 0);

   printf("%s: sync destroyed %s\n", name,
          spy.destroyed_in_use ? "while in use" : "after use");
   assert(spy.destroyed && !spy.destroyed_in_use);
   assert(result == expected);

   /* The submission came last. */
   assert(vk.GetEventStatus(device, event) == status_after);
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
   }, NULL, &instance) == VK_SUCCESS);

   INSTANCE_PROC(vkCreateDevice);
   INSTANCE_PROC(vkDestroyInstance);
   INSTANCE_PROC(vkEnumeratePhysicalDevices);
   INSTANCE_PROC(vkGetDeviceProcAddr);

   uint32_t count = 1;
   VkPhysicalDevice pdev;
   assert(vkEnumeratePhysicalDevices(instance, &count, &pdev) == VK_SUCCESS);
   assert(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1,
         .pQueuePriorities = &(float){ 1.0f },
      },
   }, NULL, &device) == VK_SUCCESS);

#define LOAD_PROC(name)                                                       \
   vk.name = (PFN_vk##name)vkGetDeviceProcAddr(device, "vk" #name);           \
   assert(vk.name);
   DEVICE_PROCS(LOAD_PROC)

   vk.GetDeviceQueue(device, 0, 0, &queue);
   assert(vk.CreateEvent(device, &(VkEventCreateInfo){
      .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
   }, NULL, &event) == VK_SUCCESS);
   assert(vk.GetEventStatus(device, event) == VK_EVENT_RESET);
   assert(vk.SetEvent(device, event) == VK_SUCCESS);
   assert(vk.GetEventStatus(device, event) == VK_EVENT_SET);
   assert(vk.ResetEvent(device, event) == VK_SUCCESS);
   assert(vk.GetEventStatus(device, event) == VK_EVENT_RESET);

   VkCommandPool pool;
   assert(vk.CreateCommandPool(device, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   }, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmds[2];
   assert(vk.AllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 2,
   }, cmds) == VK_SUCCESS);
   for (unsigned i = 0; i < 2; i++) {
      assert(vk.BeginCommandBuffer(cmds[i], &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
      }) == VK_SUCCESS);
      (i == 0 ? vk.CmdSetEvent : vk.CmdResetEvent)(
         cmds[i], event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
      assert(vk.EndCommandBuffer(cmds[i]) == VK_SUCCESS);
   }

   test_race("vkGetEventStatus, set", get_status, VK_EVENT_SET, cmds[0],
             cmds[0], VK_EVENT_SET);
   test_race("vkGetEventStatus, reset", get_status, VK_EVENT_SET, cmds[0],
             cmds[1], VK_EVENT_RESET);
   test_race("vkSetEvent, reset", set_event, VK_SUCCESS, cmds[0], cmds[1],
             VK_EVENT_RESET);
   test_race("vkResetEvent, set", reset_event, VK_SUCCESS, cmds[0], cmds[0],
             VK_EVENT_SET);

   assert(vk.DeviceWaitIdle(device) == VK_SUCCESS);
   vk.DestroyEvent(device, event, NULL);
   vk.DestroyCommandPool(device, pool, NULL);
   vk.DestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   dlclose(lib);
   return 0;
}
