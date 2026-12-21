/*
 * Copyright © 2026 FreeSilicon.org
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
 * following disclaimer.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "vk_sync_timeline.h"

struct test_bin_sync {
   struct vk_sync base;
   bool signaled;
};

static VkResult
test_bin_init(struct vk_device *dev, struct vk_sync *sync, uint64_t init_val)
{
   struct test_bin_sync *s = container_of(sync, struct test_bin_sync, base);
   s->signaled = init_val != 0;
   return VK_SUCCESS;
}

static void
test_bin_finish(struct vk_device *dev, struct vk_sync *sync)
{
}

static VkResult
test_bin_signal(struct vk_device *dev, struct vk_sync *sync, uint64_t val)
{
   struct test_bin_sync *s = container_of(sync, struct test_bin_sync, base);
   s->signaled = true;
   return VK_SUCCESS;
}

static VkResult
test_bin_reset(struct vk_device *dev, struct vk_sync *sync)
{
   struct test_bin_sync *s = container_of(sync, struct test_bin_sync, base);
   s->signaled = false;
   return VK_SUCCESS;
}

static VkResult
test_bin_wait(struct vk_device *dev,
              struct vk_sync *sync,
              uint64_t wait_value,
              enum vk_sync_wait_flags wait_flags,
              uint64_t abs_timeout_ns)
{
   struct test_bin_sync *s = container_of(sync, struct test_bin_sync, base);
   return s->signaled ? VK_SUCCESS : VK_TIMEOUT;
}

static const struct vk_sync_type test_bin_sync_type = {
   .size = sizeof(struct test_bin_sync),
   .features = VK_SYNC_FEATURE_BINARY |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY,
   .init = test_bin_init,
   .finish = test_bin_finish,
   .signal = test_bin_signal,
   .reset = test_bin_reset,
   .wait = test_bin_wait,
};

struct test_cmd {
   struct vk_command_buffer vk;
   uint32_t id;
};

static uint32_t g_exec_order[64];
static uint32_t g_exec_count;

static VkResult
test_driver_submit(struct vk_queue *queue, struct vk_queue_submit *submit)
{
   for (uint32_t i = 0; i < submit->wait_count; i++) {
      struct test_bin_sync *s =
         container_of(submit->waits[i].sync, struct test_bin_sync, base);
      assert(s->signaled);
   }

   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct test_cmd *cmd =
         container_of(submit->command_buffers[i], struct test_cmd, vk);
      assert(g_exec_count < ARRAY_SIZE(g_exec_order));
      g_exec_order[g_exec_count++] = cmd->id;
   }

   for (uint32_t i = 0; i < submit->signal_count; i++) {
      struct test_bin_sync *s =
         container_of(submit->signals[i].sync, struct test_bin_sync, base);
      s->signaled = true;
   }

   return VK_SUCCESS;
}

struct test_env {
   struct vk_instance instance;
   struct vk_physical_device pdevice;
   struct vk_device device;
   struct vk_queue queue;
   struct vk_command_pool pool;
   struct vk_sync_timeline_type tl_type;
   const struct vk_sync_type *sync_types[3];
};

static void
init_cmd(struct test_env *env, struct test_cmd *cmd, uint32_t id)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env->device;
   cmd->vk.pool = &env->pool;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   cmd->id = id;
}

static VkResult VKAPI_CALL
test_enum_inst_ver(uint32_t *ver)
{
   *ver = VK_API_VERSION_1_3;
   return VK_SUCCESS;
}

static void
test_env_init(struct test_env *env)
{
   memset(env, 0, sizeof(*env));
   env->tl_type = vk_sync_timeline_get_type(&test_bin_sync_type);
   env->sync_types[0] = &test_bin_sync_type;
   env->sync_types[1] = &env->tl_type.sync;
   env->sync_types[2] = NULL;

   static const struct vk_instance_dispatch_table inst_disp = {
      .EnumerateInstanceVersion = test_enum_inst_ver,
   };
   static const struct vk_physical_device_dispatch_table pdev_disp = { 0 };
   static const struct vk_device_dispatch_table dev_disp = { 0 };
   static const struct vk_instance_extension_table inst_exts = { 0 };
   static const struct vk_features feats = {
      .timelineSemaphore = true,
      .synchronization2 = true,
   };

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkResult res = vk_instance_init(&env->instance, &inst_exts, &inst_disp,
                                   &ici, vk_default_allocator());
   assert(res == VK_SUCCESS);

   res = vk_physical_device_init(&env->pdevice, &env->instance,
                                 NULL, &feats, NULL, &pdev_disp);
   assert(res == VK_SUCCESS);
   env->pdevice.supported_sync_types = env->sync_types;

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .timelineSemaphore = VK_TRUE,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   res = vk_device_init(&env->device, &env->pdevice, &dev_disp, &dci,
                        vk_default_allocator());
   assert(res == VK_SUCCESS);
   assert(env->device.timeline_mode == VK_DEVICE_TIMELINE_MODE_EMULATED);
   assert(env->device.submit_mode == VK_QUEUE_SUBMIT_MODE_DEFERRED);

   res = vk_queue_init(&env->queue, &env->device, &qci, 0);
   assert(res == VK_SUCCESS);
   env->queue.driver_submit = test_driver_submit;
   env->pool.queue_family_index = 0;
}

static void
test_env_finish(struct test_env *env)
{
   vk_queue_finish(&env->queue);
   vk_device_finish(&env->device);
   vk_physical_device_finish(&env->pdevice);
   vk_instance_finish(&env->instance);
}

static VkSemaphore
create_sem(struct test_env *env, VkSemaphoreType type, uint64_t initial)
{
   VkSemaphoreTypeCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = type,
      .initialValue = initial,
   };
   VkSemaphoreCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &tci,
   };
   VkSemaphore sem = VK_NULL_HANDLE;
   VkResult res = vk_common_CreateSemaphore(vk_device_to_handle(&env->device),
                                            &ci, NULL, &sem);
   assert(res == VK_SUCCESS);
   return sem;
}

static void
destroy_sem(struct test_env *env, VkSemaphore sem)
{
   vk_common_DestroySemaphore(vk_device_to_handle(&env->device), sem, NULL);
}

static VkResult
submit_one(struct test_env *env,
           VkSemaphore wait_sem,
           uint64_t wait_val,
           struct test_cmd *cmd,
           VkSemaphore sig_sem,
           uint64_t sig_val)
{
   VkSemaphoreSubmitInfo wi = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = wait_sem,
      .value = wait_val,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkSemaphoreSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = sig_sem,
      .value = sig_val,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkCommandBufferSubmitInfo cbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd ? vk_command_buffer_to_handle(&cmd->vk)
                           : VK_NULL_HANDLE,
   };
   VkSubmitInfo2 sub = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = wait_sem ? 1 : 0,
      .pWaitSemaphoreInfos = wait_sem ? &wi : NULL,
      .commandBufferInfoCount = cmd ? 1 : 0,
      .pCommandBufferInfos = cmd ? &cbi : NULL,
      .signalSemaphoreInfoCount = sig_sem ? 1 : 0,
      .pSignalSemaphoreInfos = sig_sem ? &si : NULL,
   };
   return vk_common_QueueSubmit2(vk_queue_to_handle(&env->queue), 1, &sub,
                                 VK_NULL_HANDLE);
}

static uint64_t
get_sem_val(struct test_env *env, VkSemaphore sem)
{
   uint64_t val = 0;
   VkResult res = vk_common_GetSemaphoreCounterValue(
      vk_device_to_handle(&env->device), sem, &val);
   assert(res == VK_SUCCESS);
   return val;
}

static void
signal_sem(struct test_env *env, VkSemaphore sem, uint64_t val)
{
   VkSemaphoreSignalInfo si = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = sem,
      .value = val,
   };
   VkResult res = vk_common_SignalSemaphore(vk_device_to_handle(&env->device),
                                            &si);
   assert(res == VK_SUCCESS);
}

static void
test_reverse_single_queue(struct test_env *env)
{
   const uint32_t steps = 32;
   struct test_cmd cmds[32];
   for (uint32_t i = 0; i < steps; i++)
      init_cmd(env, &cmds[i], i);

   VkSemaphore tl = create_sem(env, VK_SEMAPHORE_TYPE_TIMELINE, 0);
   g_exec_count = 0;

   for (int s = (int)steps - 1; s >= 0; s--) {
      VkResult res = submit_one(env, tl, (uint64_t)s, &cmds[s],
                                tl, (uint64_t)s + 1);
      assert(res == VK_SUCCESS);
   }

   assert(g_exec_count == steps);
   for (uint32_t i = 0; i < steps; i++)
      assert(g_exec_order[i] == i);
   assert(get_sem_val(env, tl) == steps);
   assert(list_is_empty(&env->queue.submit.submits));
   destroy_sem(env, tl);
}

static void
test_cross_semaphore_chain(struct test_env *env)
{
   struct test_cmd cmds[3];
   init_cmd(env, &cmds[0], 10);
   init_cmd(env, &cmds[1], 20);
   init_cmd(env, &cmds[2], 30);
   VkSemaphore tl_a = create_sem(env, VK_SEMAPHORE_TYPE_TIMELINE, 0);
   VkSemaphore tl_b = create_sem(env, VK_SEMAPHORE_TYPE_TIMELINE, 0);
   g_exec_count = 0;

   assert(submit_one(env, tl_a, 1, &cmds[2], VK_NULL_HANDLE, 0) == VK_SUCCESS);
   assert(submit_one(env, tl_b, 1, &cmds[1], tl_a, 1) == VK_SUCCESS);
   assert(g_exec_count == 0);
   assert(submit_one(env, VK_NULL_HANDLE, 0, &cmds[0], tl_b, 1) == VK_SUCCESS);

   assert(g_exec_count == 3);
   assert(g_exec_order[0] == 10);
   assert(g_exec_order[1] == 20);
   assert(g_exec_order[2] == 30);
   assert(get_sem_val(env, tl_a) == 1);
   assert(get_sem_val(env, tl_b) == 1);
   destroy_sem(env, tl_a);
   destroy_sem(env, tl_b);
}

static void
test_non_unblocking_stays_ordered(struct test_env *env)
{
   struct test_cmd cmds[2];
   init_cmd(env, &cmds[0], 100);
   init_cmd(env, &cmds[1], 101);
   VkSemaphore tl = create_sem(env, VK_SEMAPHORE_TYPE_TIMELINE, 0);
   g_exec_count = 0;

   assert(submit_one(env, tl, 1, &cmds[0], VK_NULL_HANDLE, 0) == VK_SUCCESS);
   assert(submit_one(env, VK_NULL_HANDLE, 0, &cmds[1], VK_NULL_HANDLE, 0) == VK_SUCCESS);
   assert(g_exec_count == 0);

   signal_sem(env, tl, 1);
   assert(g_exec_count == 2);
   assert(g_exec_order[0] == 100);
   assert(g_exec_order[1] == 101);
   destroy_sem(env, tl);
}

static void
test_binary_signal_guard(struct test_env *env)
{
   struct test_cmd cmds[2];
   init_cmd(env, &cmds[0], 200);
   init_cmd(env, &cmds[1], 201);
   VkSemaphore tl = create_sem(env, VK_SEMAPHORE_TYPE_TIMELINE, 0);
   VkSemaphore bin = create_sem(env, VK_SEMAPHORE_TYPE_BINARY, 0);
   g_exec_count = 0;

   /* Submit 0 blocks on tl=1 and signals bin; submit 1 waits on bin and
    * signals tl=2. Submit 1 must NOT bypass submit 0 because of bin.
    */
   assert(submit_one(env, tl, 1, &cmds[0], bin, 0) == VK_SUCCESS);
   assert(submit_one(env, bin, 0, &cmds[1], tl, 2) == VK_SUCCESS);
   assert(g_exec_count == 0);

   signal_sem(env, tl, 1);
   assert(g_exec_count == 2);
   assert(g_exec_order[0] == 200);
   assert(g_exec_order[1] == 201);
   assert(get_sem_val(env, tl) == 2);
   destroy_sem(env, tl);
   destroy_sem(env, bin);
}

static void
test_timeline_monotonicity_guard(struct test_env *env)
{
   struct test_cmd cmds[2];
   init_cmd(env, &cmds[0], 300);
   init_cmd(env, &cmds[1], 301);
   VkSemaphore tl = create_sem(env, VK_SEMAPHORE_TYPE_TIMELINE, 0);
   g_exec_count = 0;

   /* Submit 0 waits on tl=2 and signals tl=3; submit 1 signals tl=4 (>3), so
    * it must NOT bypass submit 0.
    */
   assert(submit_one(env, tl, 2, &cmds[0], tl, 3) == VK_SUCCESS);
   assert(submit_one(env, VK_NULL_HANDLE, 0, &cmds[1], tl, 4) == VK_SUCCESS);
   assert(g_exec_count == 0);

   signal_sem(env, tl, 2);
   assert(g_exec_count == 2);
   assert(g_exec_order[0] == 300);
   assert(g_exec_order[1] == 301);
   assert(get_sem_val(env, tl) == 4);
   destroy_sem(env, tl);
}

static void
test_host_signal_then_reverse_chain(struct test_env *env)
{
   struct test_cmd cmds[2];
   init_cmd(env, &cmds[0], 400);
   init_cmd(env, &cmds[1], 401);
   VkSemaphore tl = create_sem(env, VK_SEMAPHORE_TYPE_TIMELINE, 0);
   g_exec_count = 0;

   assert(submit_one(env, tl, 2, &cmds[1], tl, 3) == VK_SUCCESS);
   assert(submit_one(env, tl, 1, &cmds[0], tl, 2) == VK_SUCCESS);
   assert(g_exec_count == 0);

   signal_sem(env, tl, 1);
   assert(g_exec_count == 2);
   assert(g_exec_order[0] == 400);
   assert(g_exec_order[1] == 401);
   assert(get_sem_val(env, tl) == 3);
   destroy_sem(env, tl);
}

int
main(void)
{
   struct test_env env;
   test_env_init(&env);

   test_reverse_single_queue(&env);
   test_cross_semaphore_chain(&env);
   test_non_unblocking_stays_ordered(&env);
   test_binary_signal_guard(&env);
   test_timeline_monotonicity_guard(&env);
   test_host_signal_then_reverse_chain(&env);

   test_env_finish(&env);
   printf("pvr_volcanic_timeline_wbs_test: PASS (6/6)\n");
   return 0;
}
