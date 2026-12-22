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

#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#include "fw-api/pvr_rogue_fwif_shared.h"
#include "pvr_macros.h"
#include "pvr_srv.h"
#include "pvr_srv_bridge.h"
#include "pvr_types.h"
#include "util/log.h"
#include "util/macros.h"
#include "vk_log.h"

#define vk_bridge_err(vk_err, bridge_func, bridge_ret)        \
   ({                                                         \
      mesa_loge("%s failed, PVR_SRV_ERROR: %d, Errno: %s",    \
                bridge_func,                                  \
                (bridge_ret).error,                           \
                strerror(errno));                             \
      vk_errorf(NULL,                                         \
                vk_err,                                       \
                "%s failed, PVR_SRV_ERROR: %d, Errno: %s",    \
                bridge_func,                                  \
                (bridge_ret).error,                           \
                strerror(errno));                             \
   })

static int pvr_srv_bridge_call(int fd,
                               uint8_t bridge_id,
                               uint32_t function_id,
                               void *input,
                               uint32_t input_buffer_size,
                               void *output,
                               uint32_t output_buffer_size)
{
   struct drm_srvkm_cmd cmd = {
      .bridge_id = bridge_id,
      .bridge_func_id = function_id,
      .in_data_ptr = (uint64_t)(uintptr_t)input,
      .out_data_ptr = (uint64_t)(uintptr_t)output,
      .in_data_size = input_buffer_size,
      .out_data_size = output_buffer_size,
   };

   int ret = drmIoctl(fd, DRM_IOCTL_SRVKM_CMD, &cmd);
   if (unlikely(ret))
      return ret;

   VG(VALGRIND_MAKE_MEM_DEFINED(output, output_buffer_size));

   return 0U;
}

static int pvr_srv_bridge_call_retry(int fd,
                                     uint8_t bridge_id,
                                     uint32_t function_id,
                                     void *input,
                                     uint32_t input_buffer_size,
                                     void *output,
                                     uint32_t output_buffer_size,
                                     size_t error_offset)
{
   int result = PVR_SRV_ERROR_BRIDGE_CALL_FAILED;

   assert(error_offset + sizeof(enum pvr_srv_error) <= output_buffer_size);

   for (unsigned attempt = 0U; attempt < 64U; attempt++) {
      enum pvr_srv_error err = PVR_SRV_ERROR_BRIDGE_CALL_FAILED;

      if (attempt > 0U)
         usleep(1000);
      memcpy((uint8_t *)output + error_offset, &err, sizeof(err));
      result = pvr_srv_bridge_call(fd,
                                   bridge_id,
                                   function_id,
                                   input,
                                   input_buffer_size,
                                   output,
                                   output_buffer_size);
      memcpy(&err, (uint8_t *)output + error_offset, sizeof(err));
      if (result != PVR_SRV_ERROR_RETRY && err != PVR_SRV_ERROR_RETRY)
         break;
   }

   return result;
}

VkResult pvr_srv_init_module(int fd, enum pvr_srvkm_module_type module)
{
   struct drm_srvkm_init_data init_data = { .init_module = module };

   int ret = drmIoctl(fd, DRM_IOCTL_SRVKM_INIT, &init_data);
   if (unlikely(ret)) {
      return vk_errorf(NULL,
                       VK_ERROR_INITIALIZATION_FAILED,
                       "DRM_IOCTL_SRVKM_INIT failed, Errno: %s",
                       strerror(errno));
   }

   return VK_SUCCESS;
}

VkResult pvr_srv_rename_timeline(int timeline_fd, const char *name)
{
   struct drm_srvkm_sync_rename_data data = { 0 };
   int ret;

   assert(timeline_fd >= 0);

   strncpy(data.name, name, sizeof(data.name) - 1U);

   ret = drmIoctl(timeline_fd, DRM_IOCTL_SRVKM_SYNC_RENAME_CMD, &data);
   if (unlikely(ret < 0)) {
      return vk_errorf(NULL,
                       VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SRVKM_SYNC_RENAME_CMD failed, Errno: %s",
                       strerror(errno));
   }

   return VK_SUCCESS;
}

VkResult pvr_srv_set_timeline_sw_only(int sw_timeline_fd)
{
   int ret;

   assert(sw_timeline_fd >= 0);

   ret = drmIoctl(sw_timeline_fd, DRM_IOCTL_SRVKM_SYNC_FORCE_SW_ONLY_CMD, NULL);

   if (unlikely(ret < 0)) {
      return vk_errorf(
         NULL,
         VK_ERROR_OUT_OF_HOST_MEMORY,
         "DRM_IOCTL_SRVKM_SYNC_FORCE_SW_ONLY_CMD failed, Errno: %s",
         strerror(errno));
   }

   return VK_SUCCESS;
}

VkResult pvr_srv_create_sw_fence(int sw_timeline_fd,
                                 int *new_fence_fd,
                                 uint64_t *sync_pt_idx)
{
   struct drm_srvkm_sw_sync_create_fence_data data = { .name[0] = '\0' };
   int ret;

   assert(sw_timeline_fd >= 0);
   assert(new_fence_fd != NULL);

   ret =
      drmIoctl(sw_timeline_fd, DRM_IOCTL_SRVKM_SW_SYNC_CREATE_FENCE_CMD, &data);

   if (unlikely(ret < 0)) {
      return vk_errorf(
         NULL,
         VK_ERROR_OUT_OF_HOST_MEMORY,
         "DRM_IOCTL_SRVKM_SW_SYNC_CREATE_FENCE_CMD failed, Errno: %s",
         strerror(errno));
   }

   *new_fence_fd = data.fence;
   if (sync_pt_idx)
      *sync_pt_idx = data.sync_pt_idx;

   return VK_SUCCESS;
}

VkResult pvr_srv_sw_sync_timeline_increment(int sw_timeline_fd,
                                            uint64_t *sync_pt_idx)
{
   struct drm_srvkm_sw_timeline_advance_data data = { 0 };
   int ret;

   assert(sw_timeline_fd >= 0);

   ret = drmIoctl(sw_timeline_fd, DRM_IOCTL_SRVKM_SW_SYNC_INC_CMD, &data);

   if (unlikely(ret < 0)) {
      return vk_errorf(NULL,
                       VK_ERROR_OUT_OF_HOST_MEMORY,
                       "DRM_IOCTL_SRVKM_SW_SYNC_INC_CMD failed, Errno: %s",
                       strerror(errno));
   }

   if (sync_pt_idx)
      *sync_pt_idx = data.sync_pt_idx;

   return VK_SUCCESS;
}

VkResult pvr_srv_connection_create(int fd,
                                   const struct pvr_srv_abi *abi,
                                   uint64_t *const bvnc_out,
                                   bool *const ddk26_release_out)
{
   struct pvr_srv_bridge_connect_cmd cmd = {
      .flags = PVR_SRV_FLAGS_CLIENT_64BIT_COMPAT,
      .build_options = abi->is_ddk25_plus ? abi->build_options : RGX_BUILD_OPTIONS,
      .DDK_version = abi->is_ddk25_plus
                        ? PVR_SRV_DDK_VERSION(abi->ddk_major, abi->ddk_minor)
                        : PVR_SRV_VERSION,
      .DDK_build = abi->is_ddk25_plus ? abi->ddk_build : PVR_SRV_VERSION_BUILD,
   };

   /* Initialize ret.error to a default error */
   struct pvr_srv_bridge_connect_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   bool ddk26_release = false;
   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_SRVCORE,
                                PVR_SRV_BRIDGE_SRVCORE_CONNECT,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (!result && ret.error == PVR_SRV_ERROR_BUILD_OPTIONS_MISMATCH &&
       abi->is_ddk25_plus && abi->ddk_major >= 26U &&
       (cmd.build_options & PVR_SRV_DDK25_BUILD_OPTION_BIT3)) {
      /* Release DDK 26.1+ kernels (e.g. Android 17 6.12.81+) omit
       * build_options bit 3 while sharing the same DDK version/build. They
       * also use a different compute command layout, so don't assume anything
       * about a DDK 25.3 kernel which rejects the documented options.
       */
      cmd.build_options &= ~PVR_SRV_DDK25_BUILD_OPTION_BIT3;
      ret.error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED;
      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_SRVCORE,
                                   PVR_SRV_BRIDGE_SRVCORE_CONNECT,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
      if (!result && ret.error == PVR_SRV_OK)
         ddk26_release = true;
   }
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_SRVCORE_CONNECT",
                           ret);
   }

   *bvnc_out = ret.bvnc;
   if (ddk26_release_out)
      *ddk26_release_out = ddk26_release;

   return VK_SUCCESS;
}

void pvr_srv_connection_destroy(int fd)
{
   /* Initialize ret.error to a default error */
   struct pvr_srv_bridge_disconnect_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_SRVCORE,
                                PVR_SRV_BRIDGE_SRVCORE_DISCONNECT,
                                NULL,
                                0,
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_UNKNOWN, "PVR_SRV_BRIDGE_SRVCORE_DISCONNECT", ret);
   }
}

static void pvr_srv_release_global_event_object(int fd, void *global_event)
{
   struct pvr_srv_release_global_event_object_cmd cmd = {
      .global_event = global_event,
   };

   struct pvr_srv_error_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result =
      pvr_srv_bridge_call(fd,
                          PVR_SRV_BRIDGE_SRVCORE,
                          PVR_SRV_BRIDGE_SRVCORE_RELEASEGLOBALEVENTOBJECT_DDK25,
                          &cmd,
                          sizeof(cmd),
                          &ret,
                          sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_UNKNOWN,
                    "PVR_SRV_BRIDGE_SRVCORE_RELEASEGLOBALEVENTOBJECT",
                    ret);
   }
}

VkResult pvr_srv_event_object_open(int fd,
                                   const struct pvr_srv_abi *abi,
                                   void **const global_event_out,
                                   void **const os_event_out)
{
   struct pvr_srv_acquire_global_event_object_ret acquire_ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   struct pvr_srv_event_object_open_cmd open_cmd;
   struct pvr_srv_event_object_open_ret open_ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   if (!abi->has_event_object_bridge)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   result =
      pvr_srv_bridge_call(fd,
                          PVR_SRV_BRIDGE_SRVCORE,
                          PVR_SRV_BRIDGE_SRVCORE_ACQUIREGLOBALEVENTOBJECT_DDK25,
                          NULL,
                          0,
                          &acquire_ret,
                          sizeof(acquire_ret));
   if (result || acquire_ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_SRVCORE_ACQUIREGLOBALEVENTOBJECT",
                           acquire_ret);
   }

   open_cmd.global_event = acquire_ret.global_event;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_SRVCORE,
                                PVR_SRV_BRIDGE_SRVCORE_EVENTOBJECTOPEN_DDK25,
                                &open_cmd,
                                sizeof(open_cmd),
                                &open_ret,
                                sizeof(open_ret));
   if (result || open_ret.error != PVR_SRV_OK) {
      VkResult err = vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                                   "PVR_SRV_BRIDGE_SRVCORE_EVENTOBJECTOPEN",
                                   open_ret);

      pvr_srv_release_global_event_object(fd, acquire_ret.global_event);
      return err;
   }

   *global_event_out = acquire_ret.global_event;
   *os_event_out = open_ret.os_event;

   return VK_SUCCESS;
}

void pvr_srv_event_object_close(int fd, void *global_event, void *os_event)
{
   struct pvr_srv_event_object_close_cmd cmd = {
      .os_event = os_event,
   };

   struct pvr_srv_error_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_SRVCORE,
                                PVR_SRV_BRIDGE_SRVCORE_EVENTOBJECTCLOSE_DDK25,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_UNKNOWN,
                    "PVR_SRV_BRIDGE_SRVCORE_EVENTOBJECTCLOSE",
                    ret);
   }

   pvr_srv_release_global_event_object(fd, global_event);
}

VkResult pvr_srv_event_object_wait(int fd, void *os_event, uint64_t timeout_us)
{
   struct pvr_srv_event_object_wait_timeout_cmd cmd = {
      .timeout_us = timeout_us,
      .os_event = os_event,
   };

   struct pvr_srv_error_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result =
      pvr_srv_bridge_call(fd,
                          PVR_SRV_BRIDGE_SRVCORE,
                          PVR_SRV_BRIDGE_SRVCORE_EVENTOBJECTWAITTIMEOUT_DDK25,
                          &cmd,
                          sizeof(cmd),
                          &ret,
                          sizeof(ret));

   /* This is called from retry loops, which have their own way to make progress
    * when waiting isn't possible, so don't log failures.
    */
   if (result)
      return VK_ERROR_UNKNOWN;

   if (ret.error == PVR_SRV_ERROR_TIMEOUT)
      return VK_TIMEOUT;

   return ret.error == PVR_SRV_OK ? VK_SUCCESS : VK_ERROR_UNKNOWN;
}

VkResult pvr_srv_get_multicore_info(int fd,
                                    uint32_t caps_size,
                                    uint64_t *caps,
                                    uint32_t *num_cores)
{
   struct pvr_srv_bridge_getmulticoreinfo_cmd cmd = {
      .caps = caps,
      .caps_size = caps_size,
   };

   struct pvr_srv_bridge_getmulticoreinfo_ret ret = {
      .caps = caps,
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_SRVCORE,
                                PVR_SRV_BRIDGE_SRVCORE_GETMULTICOREINFO,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_SRVCORE_GETMULTICOREINFO",
                           ret);
   }

   if (num_cores)
      *num_cores = ret.num_cores;

   return VK_SUCCESS;
}

VkResult pvr_srv_alloc_sync_primitive_block(int fd,
                                            void **const handle_out,
                                            void **const pmr_out,
                                            uint32_t *const size_out,
                                            uint32_t *const addr_out)
{
   /* Initialize ret.error to a default error */
   struct pvr_srv_bridge_alloc_sync_primitive_block_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_SYNC,
                                PVR_SRV_BRIDGE_SYNC_ALLOCSYNCPRIMITIVEBLOCK,
                                NULL,
                                0,
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_SYNC_ALLOCSYNCPRIMITIVEBLOCK",
                           ret);
   }

   *handle_out = ret.handle;
   *pmr_out = ret.pmr;
   *size_out = ret.size;
   *addr_out = ret.addr;

   return VK_SUCCESS;
}

void pvr_srv_free_sync_primitive_block(int fd, void *handle)
{
   struct pvr_srv_bridge_free_sync_primitive_block_cmd cmd = {
      .handle = handle,
   };

   struct pvr_srv_bridge_free_sync_primitive_block_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result = pvr_srv_bridge_call_retry(
      fd,
      PVR_SRV_BRIDGE_SYNC,
      PVR_SRV_BRIDGE_SYNC_FREESYNCPRIMITIVEBLOCK,
      &cmd,
      sizeof(cmd),
      &ret,
      sizeof(ret),
      offsetof(struct pvr_srv_bridge_free_sync_primitive_block_ret, error));

   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_UNKNOWN,
                    "PVR_SRV_BRIDGE_SYNC_FREESYNCPRIMITIVEBLOCK",
                    ret);
   }
}

VkResult
pvr_srv_set_sync_primitive(int fd, void *handle, uint32_t index, uint32_t value)
{
   struct pvr_srv_bridge_sync_prim_set_cmd cmd = {
      .handle = handle,
      .index = index,
      .value = value,
   };

   struct pvr_srv_bridge_sync_prim_set_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_SYNC,
                                PVR_SRV_BRIDGE_SYNC_SYNCPRIMSET,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_UNKNOWN,
                           "PVR_SRV_BRIDGE_SYNC_SYNCPRIMSET",
                           ret);
   }

   return VK_SUCCESS;
}

VkResult pvr_srv_get_heap_count(int fd,
                                const struct pvr_srv_abi *abi,
                                uint32_t *const heap_count_out)
{
   struct pvr_srv_heap_count_cmd cmd = {
      .heap_config_index = 0,
   };

   struct pvr_srv_heap_count_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_MM,
                                abi->mm_heap_cfg_count,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_MM_HEAPCFGHEAPCOUNT",
                           ret);
   }

   *heap_count_out = ret.heap_count;

   return VK_SUCCESS;
}

VkResult pvr_srv_int_heap_create(int fd,
                                 const struct pvr_srv_abi *abi,
                                 uint32_t heap_index,
                                 pvr_dev_addr_t base_address,
                                 uint64_t size,
                                 uint32_t log2_page_size,
                                 void *server_memctx,
                                 void **const server_heap_out)
{
   struct pvr_srv_devmem_int_heap_create_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   if (abi->is_ddk25_plus) {
      struct pvr_srv_devmem_int_heap_create_ddk25_cmd cmd25 = {
         .server_memctx = server_memctx,
         .heap_config_index = 0,
         .heap_index = heap_index,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_heap_create,
                                   &cmd25,
                                   sizeof(cmd25),
                                   &ret,
                                   sizeof(ret));
   } else {
      struct pvr_srv_devmem_int_heap_create_cmd cmd = {
         .server_memctx = server_memctx,
         .base_addr = base_address,
         .size = size,
         .log2_page_size = log2_page_size,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_heap_create,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
   }

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPCREATE",
                           ret);
   }

   *server_heap_out = ret.server_heap;

   return VK_SUCCESS;
}

void pvr_srv_int_heap_destroy(int fd,
                              const struct pvr_srv_abi *abi,
                              void *server_heap)
{
   struct pvr_srv_devmem_int_heap_destroy_cmd cmd = {
      .server_heap = server_heap,
   };

   struct pvr_srv_devmem_int_heap_destroy_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_MM,
                                abi->mm_heap_destroy,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                    "PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPDESTROY",
                    ret);
   }
}

/* This bridge function allows to independently query heap name and heap
 * details, i-e buffer/base_address/size/reserved_size/log2_page_size pointers
 * are allowed to be NULL.
 */
VkResult pvr_srv_get_heap_details(int fd,
                                  const struct pvr_srv_abi *abi,
                                  uint32_t heap_index,
                                  uint32_t buffer_size,
                                  char *const buffer_out,
                                  pvr_dev_addr_t *const base_address_out,
                                  uint64_t *const size_out,
                                  uint64_t *const reserved_size_out,
                                  uint32_t *const log2_page_size_out)
{
   struct pvr_srv_heap_cfg_details_cmd cmd = {
      .heap_config_index = 0,
      .heap_index = heap_index,
      .buffer_size = buffer_size,
      .buffer = buffer_out,
   };
   pvr_dev_addr_t base_addr;
   uint64_t size;
   uint64_t reserved_size;
   uint32_t log2_page_size;

   if (abi->is_ddk25_plus && abi->ddk_major >= 26U) {
      struct pvr_srv_heap_cfg_details_ddk26_ret ret26 = {
         .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
         .buffer = buffer_out,
      };
      int result;

      STATIC_ASSERT(sizeof(ret26) == 52U);

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_heap_cfg_details,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret26,
                                   sizeof(ret26));
      if (result || ret26.error != PVR_SRV_OK) {
         return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                              "PVR_SRV_BRIDGE_MM_HEAPCFGHEAPDETAILS",
                              ret26);
      }

      base_addr = ret26.base_addr;
      size = ret26.size;
      reserved_size = ret26.reserved_size;
      log2_page_size = ret26.log2_page_size;
   } else {
      struct pvr_srv_heap_cfg_details_ret ret = {
         .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
         .buffer = buffer_out,
      };
      int result;

      STATIC_ASSERT(sizeof(ret) == 44U);

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_heap_cfg_details,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
      if (result || ret.error != PVR_SRV_OK) {
         return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                              "PVR_SRV_BRIDGE_MM_HEAPCFGHEAPDETAILS",
                              ret);
      }

      base_addr = ret.base_addr;
      size = ret.size;
      reserved_size = ret.reserved_size;
      log2_page_size = ret.log2_page_size;
   }

   VG(VALGRIND_MAKE_MEM_DEFINED(buffer_out, buffer_size));

   if (base_address_out)
      *base_address_out = base_addr;

   if (size_out)
      *size_out = size;

   if (reserved_size_out)
      *reserved_size_out = reserved_size;

   if (log2_page_size_out)
      *log2_page_size_out = log2_page_size;

   return VK_SUCCESS;
}

void pvr_srv_int_ctx_destroy(int fd,
                             const struct pvr_srv_abi *abi,
                             void *server_memctx)
{
   struct pvr_srv_devmem_int_ctx_destroy_cmd cmd = {
      .server_memctx = server_memctx,
   };

   struct pvr_srv_devmem_int_ctx_destroy_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_MM,
                                abi->mm_ctx_destroy,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                    "PVR_SRV_BRIDGE_MM_DEVMEMINTCTXDESTROY",
                    ret);
   }
}

VkResult pvr_srv_int_ctx_create(int fd,
                                const struct pvr_srv_abi *abi,
                                void **const server_memctx_out,
                                void **const server_memctx_data_out)
{
   struct pvr_srv_devmem_int_ctx_create_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   if (abi->is_ddk25_plus) {
      struct pvr_srv_devmem_int_ctx_create_ddk25_cmd cmd25 = {
         .kernel_memory_ctx = 0,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_ctx_create,
                                   &cmd25,
                                   sizeof(cmd25),
                                   &ret,
                                   sizeof(ret));
   } else {
      struct pvr_srv_devmem_int_ctx_create_cmd cmd = {
         .kernel_memory_ctx = false,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_ctx_create,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
   }

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_MM_DEVMEMINTCTXCREATE",
                           ret);
   }

   *server_memctx_out = ret.server_memctx;
   *server_memctx_data_out = ret.server_memctx_data;

   return VK_SUCCESS;
}

VkResult pvr_srv_int_reserve_addr(int fd,
                                  const struct pvr_srv_abi *abi,
                                  void *server_heap,
                                  pvr_dev_addr_t addr,
                                  uint64_t size,
                                  void **const reservation_out)
{
   struct pvr_srv_devmem_int_reserve_range_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   if (abi->is_ddk25_plus) {
      struct pvr_srv_devmemx_int_reserve_range_ddk25_cmd cmd25 = {
         .addr = addr,
         .size = size,
         .server_heap = server_heap,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_reserve_range,
                                   &cmd25,
                                   sizeof(cmd25),
                                   &ret,
                                   sizeof(ret));
   } else {
      struct pvr_srv_devmem_int_reserve_range_cmd cmd = {
         .server_heap = server_heap,
         .addr = addr,
         .size = size,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_reserve_range,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
   }

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_MM_DEVMEMINTRESERVERANGE",
                           ret);
   }

   *reservation_out = ret.reservation;

   return VK_SUCCESS;
}

void pvr_srv_int_unreserve_addr(int fd,
                                const struct pvr_srv_abi *abi,
                                void *reservation)
{
   struct pvr_srv_bridge_in_devmem_int_unreserve_range_cmd cmd = {
      .reservation = reservation,
   };

   struct pvr_srv_bridge_in_devmem_int_unreserve_range_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_MM,
                                abi->mm_unreserve_range,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                    "PVR_SRV_BRIDGE_MM_DEVMEMINTUNRESERVERANGE",
                    ret);
   }
}

VkResult pvr_srv_devmem_int_reserve_range_and_map_pmr(
   int fd,
   const struct pvr_srv_abi *abi,
   void *server_heap,
   pvr_dev_addr_t addr,
   uint64_t size,
   void *pmr,
   uint64_t flags,
   void **const reservation_out)
{
   struct pvr_srv_devmem_int_reserve_range_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   if (!abi->is_ddk25_plus || !abi->mm_devmem_reserve_range_and_map_pmr)
      return vk_error(NULL, VK_ERROR_FEATURE_NOT_PRESENT);

   if (abi->ddk_major >= 26U) {
      struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk26_cmd cmd26 = {
         .addr = addr,
         .flags = flags,
         .size = size,
         .server_heap = server_heap,
         .pmr = pmr,
      };

      STATIC_ASSERT(sizeof(cmd26) == 40U);

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_devmem_reserve_range_and_map_pmr,
                                   &cmd26,
                                   sizeof(cmd26),
                                   &ret,
                                   sizeof(ret));
   } else {
      struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk25_cmd cmd25 = {
         .addr = addr,
         .size = size,
         .server_heap = server_heap,
         .pmr = pmr,
         .flags = flags,
      };

      STATIC_ASSERT(sizeof(cmd25) == 40U);

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_devmem_reserve_range_and_map_pmr,
                                   &cmd25,
                                   sizeof(cmd25),
                                   &ret,
                                   sizeof(ret));
   }

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_MEMORY_MAP_FAILED,
                           "PVR_SRV_BRIDGE_MM_DEVMEMINTRESERVERANGEANDMAPPMR",
                           ret);
   }

   *reservation_out = ret.reservation;
   return VK_SUCCESS;
}

void pvr_srv_devmem_int_unreserve_range(int fd,
                                        const struct pvr_srv_abi *abi,
                                        void *reservation)
{
   struct pvr_srv_bridge_in_devmem_int_unreserve_range_cmd cmd = {
      .reservation = reservation,
   };

   struct pvr_srv_bridge_in_devmem_int_unreserve_range_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_MM,
                                abi->mm_devmem_unreserve_range,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_UNKNOWN,
                    "PVR_SRV_BRIDGE_MM_DEVMEMINTUNRESERVERANGE",
                    ret);
   }
}

VkResult pvr_srv_alloc_pmr(int fd,
                           const struct pvr_srv_abi *abi,
                           uint64_t size,
                           uint64_t block_size,
                           uint32_t phy_blocks,
                           uint32_t virt_blocks,
                           uint32_t log2_page_size,
                           uint64_t flags,
                           uint32_t pid,
                           void **const pmr_out)
{
   const char *annotation =
      abi->is_ddk25_plus ? "freepvr" : "VK PHYSICAL ALLOCATION";
   const uint32_t annotation_size =
      strnlen(annotation, DEVMEM_ANNOTATION_MAX_LEN - 1) + 1;
   uint32_t mapping_table = 0;

   if (abi->is_ddk25_plus && abi->ddk_major >= 26U) {
      struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_cmd cmd26 = {
         .flags = flags,
         .size = size,
         .mapping_table = &mapping_table,
         .annotation = annotation,
         .annotation_len = annotation_size,
         .log2_page_size = log2_page_size,
         .num_phys_chunks = phy_blocks,
         .num_virt_chunks = virt_blocks,
         .pdump_flags = 0x00000000U,
         .pid = pid,
      };
      struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_ret ret26 = {
         .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
      };

      STATIC_ASSERT(sizeof(cmd26) == 56U);
      STATIC_ASSERT(sizeof(ret26) == 20U);

      int result = pvr_srv_bridge_call(fd,
                                       PVR_SRV_BRIDGE_MM,
                                       abi->mm_new_ram_pmr,
                                       &cmd26,
                                       sizeof(cmd26),
                                       &ret26,
                                       sizeof(ret26));
      if (result || ret26.error != PVR_SRV_OK) {
         return vk_bridge_err(VK_ERROR_OUT_OF_DEVICE_MEMORY,
                              "PVR_SRV_BRIDGE_MM_PHYSMEMNEWRAMBACKEDPMR",
                              ret26);
      }

      *pmr_out = ret26.pmr;
      return VK_SUCCESS;
   }

   if (abi->is_ddk25_plus) {
      struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd cmd25 = {
         .size = size,
         .mapping_table = &mapping_table,
         .annotation = annotation,
         .annotation_len = annotation_size,
         .log2_page_size = log2_page_size,
         .num_phys_chunks = phy_blocks,
         .num_virt_chunks = virt_blocks,
         .pdump_flags = 0x00000000U,
         .pid = pid,
         .flags = flags,
      };
      struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_ret ret25 = {
         .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
      };

      STATIC_ASSERT(sizeof(cmd25) == 56U);
      STATIC_ASSERT(sizeof(ret25) == 20U);

      int result = pvr_srv_bridge_call(fd,
                                       PVR_SRV_BRIDGE_MM,
                                       abi->mm_new_ram_pmr,
                                       &cmd25,
                                       sizeof(cmd25),
                                       &ret25,
                                       sizeof(ret25));
      if (result || ret25.error != PVR_SRV_OK) {
         return vk_bridge_err(VK_ERROR_OUT_OF_DEVICE_MEMORY,
                              "PVR_SRV_BRIDGE_MM_PHYSMEMNEWRAMBACKEDPMR",
                              ret25);
      }

      *pmr_out = ret25.pmr;
      return VK_SUCCESS;
   }

   struct pvr_srv_physmem_new_ram_backed_locked_pmr_cmd cmd = {
      .size = size,
      .block_size = block_size,
      .phy_blocks = phy_blocks,
      .virt_blocks = virt_blocks,
      .mapping_table = &mapping_table,
      .log2_page_size = log2_page_size,
      .flags = flags,
      .annotation_size = annotation_size,
      .annotation = annotation,
      .pid = pid,
      .pdump_flags = 0x00000000U,
   };

   struct pvr_srv_physmem_new_ram_backed_locked_pmr_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_MM,
                                abi->mm_new_ram_pmr,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_OUT_OF_DEVICE_MEMORY,
                           "PVR_SRV_BRIDGE_MM_PHYSMEMNEWRAMBACKEDLOCKEDPMR",
                           ret);
   }

   *pmr_out = ret.pmr;

   return VK_SUCCESS;
}

void pvr_srv_free_pmr(int fd, const struct pvr_srv_abi *abi, void *pmr)
{
   struct pvr_srv_pmr_unref_unlock_pmr_cmd cmd = {
      .pmr = pmr,
   };

   struct pvr_srv_pmr_unref_unlock_pmr_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_MM,
                                abi->mm_pmr_unref,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_UNKNOWN,
                    "PVR_SRV_BRIDGE_MM_PMRUNREFUNLOCKPMR",
                    ret);
   }
}

VkResult pvr_srv_int_map_pages(int fd,
                               const struct pvr_srv_abi *abi,
                               void *reservation,
                               void *pmr,
                               uint32_t page_count,
                               uint32_t page_offset,
                               uint64_t flags,
                               pvr_dev_addr_t addr)
{
   struct pvr_srv_devmem_int_map_pages_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   if (abi->is_ddk25_plus && abi->ddk_major >= 26U) {
      struct pvr_srv_devmemx_int_map_pages_ddk26_cmd cmd26 = {
         .flags = flags,
         .pmr = pmr,
         .reservation = reservation,
         .page_count = page_count,
         .phys_page_offset = page_offset,
         .virt_page_offset = 0U,
      };

      STATIC_ASSERT(sizeof(cmd26) == 36U);

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_map_pages,
                                   &cmd26,
                                   sizeof(cmd26),
                                   &ret,
                                   sizeof(ret));
   } else if (abi->is_ddk25_plus) {
      struct pvr_srv_devmemx_int_map_pages_ddk25_cmd cmd25 = {
         .pmr = pmr,
         .reservation = reservation,
         .page_count = page_count,
         .phys_page_offset = page_offset,
         .virt_page_offset = 0U,
         .flags = flags,
      };

      STATIC_ASSERT(sizeof(cmd25) == 36U);

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_map_pages,
                                   &cmd25,
                                   sizeof(cmd25),
                                   &ret,
                                   sizeof(ret));
   } else {
      struct pvr_srv_devmem_int_map_pages_cmd cmd = {
         .reservation = reservation,
         .pmr = pmr,
         .page_count = page_count,
         .page_offset = page_offset,
         .flags = flags,
         .addr = addr,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_map_pages,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
   }

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_MEMORY_MAP_FAILED,
                           "PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPAGES",
                           ret);
   }

   return VK_SUCCESS;
}

void pvr_srv_int_unmap_pages(int fd,
                             const struct pvr_srv_abi *abi,
                             void *reservation,
                             pvr_dev_addr_t dev_addr,
                             uint32_t page_count)
{
   struct pvr_srv_devmem_int_unmap_pages_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   if (abi->is_ddk25_plus) {
      struct pvr_srv_devmemx_int_unmap_pages_ddk25_cmd cmd25 = {
         .reservation = reservation,
         .page_count = page_count,
         .virt_page_offset = 0U,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_unmap_pages,
                                   &cmd25,
                                   sizeof(cmd25),
                                   &ret,
                                   sizeof(ret));
   } else {
      struct pvr_srv_devmem_int_unmap_pages_cmd cmd = {
         .reservation = reservation,
         .dev_addr = dev_addr,
         .page_count = page_count,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_unmap_pages,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
   }

   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_UNKNOWN,
                    "PVR_SRV_BRIDGE_MM_DEVMEMINTUNMAPPAGES",
                    ret);
   }
}

VkResult pvr_srv_int_map_pmr(int fd,
                             const struct pvr_srv_abi *abi,
                             void *server_heap,
                             void *reservation,
                             void *pmr,
                             uint64_t flags,
                             void **const mapping_out)
{
   struct pvr_srv_devmem_int_map_pmr_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   if (abi->is_ddk25_plus) {
      struct pvr_srv_devmem_int_map_pmr_ddk25_cmd cmd25 = {
         .pmr = pmr,
         .reservation = reservation,
      };
      struct pvr_srv_error_ret ret25 = {
         .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_MM,
                                   abi->mm_map_pmr,
                                   &cmd25,
                                   sizeof(cmd25),
                                   &ret25,
                                   sizeof(ret25));
      if (result || ret25.error != PVR_SRV_OK) {
         return vk_bridge_err(VK_ERROR_MEMORY_MAP_FAILED,
                              "PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPMR",
                              ret25);
      }

      *mapping_out = reservation;
      return VK_SUCCESS;
   }

   struct pvr_srv_devmem_int_map_pmr_cmd cmd = {
      .server_heap = server_heap,
      .reservation = reservation,
      .pmr = pmr,
      .flags = flags,
   };

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_MM,
                                abi->mm_map_pmr,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_MEMORY_MAP_FAILED,
                           "PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPMR",
                           ret);
   }

   *mapping_out = ret.mapping;

   return VK_SUCCESS;
}

void pvr_srv_int_unmap_pmr(int fd,
                           const struct pvr_srv_abi *abi,
                           void *mapping)
{
   struct pvr_srv_devmem_int_unmap_pmr_cmd cmd = {
      .mapping = mapping,
   };

   struct pvr_srv_devmem_int_unmap_pmr_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_MM,
                                abi->mm_unmap_pmr,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_UNKNOWN,
                    "PVR_SRV_BRIDGE_MM_DEVMEMINTUNMAPPMR",
                    ret);
   }
}

VkResult pvr_srv_physmem_import_dmabuf(int fd,
                                       const struct pvr_srv_abi *abi,
                                       int buffer_fd,
                                       uint64_t flags,
                                       void **const pmr_out,
                                       uint64_t *const size_out,
                                       uint64_t *const align_out)
{
   struct pvr_srv_phys_mem_import_dmabuf_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   if (abi && abi->ddk_major >= 26U) {
      struct pvr_srv_phys_mem_import_dmabuf_cmd26 cmd26 = {
         .flags = flags,
         .name = NULL,
         .buffer_fd = buffer_fd,
         .name_size = 0U,
      };

      STATIC_ASSERT(
         offsetof(struct pvr_srv_phys_mem_import_dmabuf_cmd26, flags) == 0U);
      STATIC_ASSERT(
         offsetof(struct pvr_srv_phys_mem_import_dmabuf_cmd26, name) == 8U);
      STATIC_ASSERT(
         offsetof(struct pvr_srv_phys_mem_import_dmabuf_cmd26, buffer_fd) ==
         8U + sizeof(const char *));
      STATIC_ASSERT(sizeof(cmd26) == 16U + sizeof(const char *));

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_DMABUF,
                                   PVR_SRV_BRIDGE_DMABUF_PHYSMEMIMPORTDMABUF,
                                   &cmd26,
                                   sizeof(cmd26),
                                   &ret,
                                   sizeof(ret));
   } else {
      struct pvr_srv_phys_mem_import_dmabuf_cmd cmd = {
         .buffer_fd = buffer_fd,
         .flags = flags,
         .name_size = 0,
         .name = NULL,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_DMABUF,
                                   PVR_SRV_BRIDGE_DMABUF_PHYSMEMIMPORTDMABUF,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
   }

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INVALID_EXTERNAL_HANDLE,
                           "PVR_SRV_BRIDGE_DMABUF_PHYSMEMIMPORTDMABUF",
                           ret);
   }

   *pmr_out = ret.pmr;
   *size_out = ret.size;
   *align_out = ret.align;

   return VK_SUCCESS;
}

VkResult pvr_srv_physmem_export_dmabuf(int fd,
                                       const struct pvr_srv_abi *abi,
                                       void *pmr,
                                       int *const fd_out)
{
   struct pvr_srv_phys_mem_export_dmabuf_cmd cmd = {
      .pmr = pmr,
   };

   struct pvr_srv_phys_mem_export_dmabuf_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_DMABUF,
                                abi->dmabuf_export,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_OUT_OF_HOST_MEMORY,
                           "PVR_SRV_BRIDGE_DMABUF_PHYSMEMEXPORTDMABUF",
                           ret);
   }

   *fd_out = ret.fd;

   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_create_transfer_context(int fd,
                                             uint32_t priority,
                                             uint32_t reset_framework_cmd_size,
                                             uint8_t *reset_framework_cmd,
                                             void *priv_data,
                                             uint32_t packed_ccb_size_u8888,
                                             uint32_t context_flags,
                                             uint64_t robustness_address,
                                             void **const cli_pmr_out,
                                             void **const usc_pmr_out,
                                             void **const transfer_context_out)
{
   struct pvr_srv_rgx_create_transfer_context_cmd cmd = {
      .robustness_address = robustness_address,
      .priority = priority,
      .reset_framework_cmd_size = reset_framework_cmd_size,
      .reset_framework_cmd = reset_framework_cmd,
      .priv_data = priv_data,
      .packed_ccb_size_u8888 = packed_ccb_size_u8888,
      .context_flags = context_flags,
   };

   struct pvr_srv_rgx_create_transfer_context_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTQ,
                                PVR_SRV_BRIDGE_RGXTQ_RGXCREATETRANSFERCONTEXT,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_RGXTQ_RGXCREATETRANSFERCONTEXT",
                           ret);
   }

   if (cli_pmr_out)
      *cli_pmr_out = ret.cli_pmr_mem;

   if (usc_pmr_out)
      *usc_pmr_out = ret.usc_pmr_mem;

   *transfer_context_out = ret.transfer_context;

   return VK_SUCCESS;
}

void pvr_srv_rgx_destroy_transfer_context(int fd, void *transfer_context)
{
   struct pvr_srv_rgx_destroy_transfer_context_cmd cmd = {
      .transfer_context = transfer_context,
   };

   struct pvr_srv_rgx_destroy_transfer_context_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTQ,
                                PVR_SRV_BRIDGE_RGXTQ_RGXDESTROYTRANSFERCONTEXT,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_UNKNOWN,
                    "PVR_SRV_BRIDGE_RGXTQ_RGXDESTROYTRANSFERCONTEXT",
                    ret);
   }
}

VkResult pvr_srv_rgx_submit_transfer2(int fd,
                                      void *transfer_context,
                                      uint32_t prepare_count,
                                      uint32_t *client_update_count,
                                      void ***update_ufo_sync_prim_block,
                                      uint32_t **update_sync_offset,
                                      uint32_t **update_value,
                                      int32_t check_fence,
                                      int32_t update_timeline_2d,
                                      int32_t update_timeline_3d,
                                      char *update_fence_name,
                                      uint32_t *cmd_size,
                                      uint8_t **fw_command,
                                      uint32_t *tq_prepare_flags,
                                      uint32_t ext_job_ref,
                                      uint32_t sync_pmr_count,
                                      uint32_t *sync_pmr_flags,
                                      void **sync_pmrs,
                                      int32_t *const update_fence_2d_out,
                                      int32_t *const update_fence_3d_out)
{
   struct pvr_srv_rgx_submit_transfer2_cmd cmd = {
      .transfer_context = transfer_context,
      .client_update_count = client_update_count,
      .cmd_size = cmd_size,
      .sync_pmr_flags = sync_pmr_flags,
      .tq_prepare_flags = tq_prepare_flags,
      .update_sync_offset = update_sync_offset,
      .update_value = update_value,
      .fw_command = fw_command,
      .update_fence_name = update_fence_name,
      .sync_pmrs = sync_pmrs,
      .update_ufo_sync_prim_block = update_ufo_sync_prim_block,
      .update_timeline_2d = update_timeline_2d,
      .update_timeline_3d = update_timeline_3d,
      .check_fence = check_fence,
      .ext_job_ref = ext_job_ref,
      .prepare_count = prepare_count,
      .sync_pmr_count = sync_pmr_count,
   };

   struct pvr_srv_rgx_submit_transfer2_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTQ,
                                PVR_SRV_BRIDGE_RGXTQ_RGXSUBMITTRANSFER2,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      /* There is no 'retry' VkResult, so treat it as VK_NOT_READY instead. */
      if (result == PVR_SRV_ERROR_RETRY || ret.error == PVR_SRV_ERROR_RETRY)
         return VK_NOT_READY;

      return vk_bridge_err(VK_ERROR_OUT_OF_DEVICE_MEMORY,
                           "PVR_SRV_BRIDGE_RGXTQ_RGXSUBMITTRANSFER2",
                           ret);
   }

   if (update_fence_2d_out)
      *update_fence_2d_out = ret.update_fence_2d;

   if (update_fence_3d_out)
      *update_fence_3d_out = ret.update_fence_3d;

   return VK_SUCCESS;
}

VkResult
pvr_srv_rgx_create_compute_context(int fd,
                                   const struct pvr_srv_abi *abi,
                                   uint32_t priority,
                                   uint32_t reset_framework_cmd_size,
                                   uint8_t *reset_framework_cmd,
                                   void *priv_data,
                                   uint32_t static_compute_context_state_size,
                                   uint8_t *static_compute_context_state,
                                   uint32_t packed_ccb_size,
                                   uint32_t context_flags,
                                   uint64_t robustness_address,
                                   uint32_t max_deadline_ms,
                                   void **const compute_context_out)
{
   struct pvr_srv_rgx_create_compute_context_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   if (abi->is_ddk25_plus) {
      struct pvr_srv_rgx_create_compute_context_ddk25_cmd cmd25 = {
         .robustness_address = robustness_address,
         .priv_data = priv_data,
         .static_compute_context_state = static_compute_context_state,
         .reset_framework_cmd = reset_framework_cmd,
         .priority = (int32_t)priority,
         .static_compute_context_state_size = static_compute_context_state_size,
         .context_flags = context_flags,
         .reset_framework_cmd_size = reset_framework_cmd_size,
         .max_deadline_ms = max_deadline_ms,
         .packed_ccb_size = packed_ccb_size,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_RGXCMP,
                                   PVR_SRV_BRIDGE_RGXCMP_RGXCREATECOMPUTECONTEXT,
                                   &cmd25,
                                   sizeof(cmd25),
                                   &ret,
                                   sizeof(ret));
   } else {
      struct pvr_srv_rgx_create_compute_context_cmd cmd = {
         .priority = priority,
         .reset_framework_cmd_size = reset_framework_cmd_size,
         .reset_framework_cmd = reset_framework_cmd,
         .priv_data = priv_data,
         .static_compute_context_state_size = static_compute_context_state_size,
         .static_compute_context_state = static_compute_context_state,
         .packed_ccb_size = packed_ccb_size,
         .context_flags = context_flags,
         .robustness_address = robustness_address,
         .max_deadline_ms = max_deadline_ms,
      };

      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_RGXCMP,
                                   PVR_SRV_BRIDGE_RGXCMP_RGXCREATECOMPUTECONTEXT,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
   }

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_RGXCMP_RGXCREATECOMPUTECONTEXT",
                           ret);
   }

   *compute_context_out = ret.compute_context;

   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_destroy_compute_context(int fd, void *compute_context)
{
   struct pvr_srv_rgx_destroy_compute_context_cmd cmd = {
      .compute_context = compute_context,
   };

   struct pvr_srv_rgx_destroy_compute_context_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result = PVR_SRV_ERROR_BRIDGE_CALL_FAILED;

   for (unsigned attempt = 0U; attempt < 64U; attempt++) {
      if (attempt > 0U)
         usleep(1000);
      ret.error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED;
      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_RGXCMP,
                                   PVR_SRV_BRIDGE_RGXCMP_RGXDESTROYCOMPUTECONTEXT,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
      if (result != PVR_SRV_ERROR_RETRY && ret.error != PVR_SRV_ERROR_RETRY)
         break;
   }

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_UNKNOWN,
                           "PVR_SRV_BRIDGE_RGXCMP_RGXDESTROYCOMPUTECONTEXT",
                           ret);
   }

   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_kick_compute2(int fd,
                                   void *compute_context,
                                   uint32_t client_update_count,
                                   void **client_update_ufo_sync_prim_block,
                                   uint32_t *client_update_offset,
                                   uint32_t *client_update_value,
                                   int32_t check_fence,
                                   int32_t update_timeline,
                                   uint32_t cmd_size,
                                   uint8_t *cdm_cmd,
                                   uint32_t ext_job_ref,
                                   uint32_t sync_pmr_count,
                                   uint32_t *sync_pmr_flags,
                                   void **sync_pmrs,
                                   uint32_t num_work_groups,
                                   uint32_t num_work_items,
                                   uint32_t pdump_flags,
                                   uint64_t max_deadline_us,
                                   char *update_fence_name,
                                   int32_t *const update_fence_out)
{
   struct pvr_srv_rgx_kick_cdm2_cmd cmd = {
      .max_deadline_us = max_deadline_us,
      .compute_context = compute_context,
      .client_update_offset = client_update_offset,
      .client_update_value = client_update_value,
      .sync_pmr_flags = sync_pmr_flags,
      .cdm_cmd = cdm_cmd,
      .update_fence_name = update_fence_name,
      .client_update_ufo_sync_prim_block = client_update_ufo_sync_prim_block,
      .sync_pmrs = sync_pmrs,
      .check_fence = check_fence,
      .update_timeline = update_timeline,
      .client_update_count = client_update_count,
      .cmd_size = cmd_size,
      .ext_job_ref = ext_job_ref,
      .num_work_groups = num_work_groups,
      .num_work_items = num_work_items,
      .pdump_flags = pdump_flags,
      .sync_pmr_count = sync_pmr_count,
   };

   struct pvr_srv_rgx_kick_cdm2_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXCMP,
                                PVR_SRV_BRIDGE_RGXCMP_RGXKICKCDM2,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      /* There is no 'retry' VkResult, so treat it as VK_NOT_READY instead. */
      if (result == PVR_SRV_ERROR_RETRY || ret.error == PVR_SRV_ERROR_RETRY)
         return VK_NOT_READY;

      return vk_bridge_err(VK_ERROR_OUT_OF_DEVICE_MEMORY,
                           "PVR_SRV_BRIDGE_RGXCMP_RGXKICKCDM2",
                           ret);
   }

   *update_fence_out = ret.update_fence;

   return VK_SUCCESS;
}

#define PVR_SRV_SYNC_NAME_LENGTH 32U

static void pvr_srv_copy_sync_name(char dst[PVR_SRV_SYNC_NAME_LENGTH],
                                   const char *src)
{
   memset(dst, 0, PVR_SRV_SYNC_NAME_LENGTH);
   if (src) {
      size_t len = strnlen(src, PVR_SRV_SYNC_NAME_LENGTH - 1U);
      memcpy(dst, src, len);
   }
}

VkResult pvr_srv_rgx_kick_cdm(int fd,
                              const struct pvr_srv_abi *abi,
                              void *compute_context,
                              int32_t check_fence_fd,
                              int32_t update_timeline,
                              const char *update_fence_name,
                              uint32_t cmd_size,
                              const uint8_t *dm_cmd,
                              uint32_t ext_job_ref,
                              int32_t *const update_fence_out)
{
   char fence_name_buf[PVR_SRV_SYNC_NAME_LENGTH];

   if (update_timeline >= 0)
      pvr_srv_copy_sync_name(fence_name_buf, update_fence_name);
   else
      fence_name_buf[0] = '\0';

   struct pvr_srv_rgx_kick_cdm_ddk25_cmd cmd = {
      .max_deadline_us = 0,
      .compute_context = compute_context,
      .client_update_offset = NULL,
      .client_update_value = NULL,
      .sync_pmr_flags = NULL,
      .cdm_cmd = dm_cmd,
      .update_fence_name = fence_name_buf,
      .client_update_ufo_sync_prim_block = NULL,
      .sync_pmrs = NULL,
      .check_fence = check_fence_fd,
      .export_fence_to_signal = -1,
      .update_timeline = update_timeline,
      .client_update_count = 0,
      .cmd_size = cmd_size,
      .ext_job_ref = ext_job_ref,
      .num_work_groups = 0,
      .num_work_items = 0,
      .pdump_flags = 0,
      .sync_pmr_count = 0,
   };

   struct pvr_srv_rgx_kick_cdm_ddk25_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
      .update_fence = -1,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXCMP,
                                abi->rgxcmp_kick_cdm,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      if (result == PVR_SRV_ERROR_RETRY || ret.error == PVR_SRV_ERROR_RETRY)
         return VK_NOT_READY;

      return vk_bridge_err(VK_ERROR_OUT_OF_DEVICE_MEMORY,
                           "PVR_SRV_BRIDGE_RGXCMP_RGXKICKCDM",
                           ret);
   }

   *update_fence_out = ret.update_fence;

   return VK_SUCCESS;
}

VkResult
pvr_srv_rgx_create_hwrt_dataset(int fd,
                                uint64_t flipped_multi_sample_ctl,
                                uint64_t multi_sample_ctl,
                                const pvr_dev_addr_t *macrotile_array_dev_addrs,
                                const pvr_dev_addr_t *pm_mlist_dev_addrs,
                                const pvr_dev_addr_t *rtc_dev_addrs,
                                const pvr_dev_addr_t *rgn_header_dev_addrs,
                                const pvr_dev_addr_t *tail_ptrs_dev_addrs,
                                const pvr_dev_addr_t *vheap_table_dev_adds,
                                void **free_lists,
                                uint32_t isp_merge_lower_x,
                                uint32_t isp_merge_lower_y,
                                uint32_t isp_merge_scale_x,
                                uint32_t isp_merge_scale_y,
                                uint32_t isp_merge_upper_x,
                                uint32_t isp_merge_upper_y,
                                uint32_t isp_mtile_size,
                                uint32_t mtile_stride,
                                uint32_t ppp_screen,
                                uint32_t rgn_header_size,
                                uint32_t te_aa,
                                uint32_t te_mtile1,
                                uint32_t te_mtile2,
                                uint32_t te_screen,
                                uint32_t tpc_size,
                                uint32_t tpc_stride,
                                uint16_t max_rts,
                                void **hwrt_dataset_out)
{
   /* Note that hwrt_dataset_out is passed in the cmd struct which the kernel
    * writes to. There's also a hwrt_dataset in the ret struct but we're not
    * going to use it since it's the same.
    */
   struct pvr_srv_rgx_create_hwrt_dataset_cmd cmd = {
      .flipped_multi_sample_ctl = flipped_multi_sample_ctl,
      .multi_sample_ctl = multi_sample_ctl,
      .macrotile_array_dev_addrs = macrotile_array_dev_addrs,
      .pm_mlist_dev_addrs = pm_mlist_dev_addrs,
      .rtc_dev_addrs = rtc_dev_addrs,
      .rgn_header_dev_addrs = rgn_header_dev_addrs,
      .tail_ptrs_dev_addrs = tail_ptrs_dev_addrs,
      .vheap_table_dev_adds = vheap_table_dev_adds,
      .hwrt_dataset = hwrt_dataset_out,
      .free_lists = free_lists,
      .isp_merge_lower_x = isp_merge_lower_x,
      .isp_merge_lower_y = isp_merge_lower_y,
      .isp_merge_scale_x = isp_merge_scale_x,
      .isp_merge_scale_y = isp_merge_scale_y,
      .isp_merge_upper_x = isp_merge_upper_x,
      .isp_merge_upper_y = isp_merge_upper_y,
      .isp_mtile_size = isp_mtile_size,
      .mtile_stride = mtile_stride,
      .ppp_screen = ppp_screen,
      .rgn_header_size = rgn_header_size,
      .te_aa = te_aa,
      .te_mtile1 = te_mtile1,
      .te_mtile2 = te_mtile2,
      .te_screen = te_screen,
      .tpc_size = tpc_size,
      .tpc_stride = tpc_stride,
      .max_rts = max_rts,
   };

   struct pvr_srv_rgx_create_hwrt_dataset_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTA3D,
                                PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEHWRTDATASET,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEHWRTDATASET",
                           ret);
   }

   VG(VALGRIND_MAKE_MEM_DEFINED(cmd.hwrt_dataset,
                                sizeof(*cmd.hwrt_dataset) *
                                   ROGUE_FWIF_NUM_RTDATAS));

   return VK_SUCCESS;
}

void pvr_srv_rgx_destroy_hwrt_dataset(int fd, void *hwrt_dataset)
{
   struct pvr_srv_rgx_destroy_hwrt_dataset_cmd cmd = {
      .hwrt_dataset = hwrt_dataset,
   };

   struct pvr_srv_rgx_destroy_hwrt_dataset_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTA3D,
                                PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYHWRTDATASET,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                    "PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYHWRTDATASET",
                    ret);
   }
}

VkResult pvr_srv_rgx_create_free_list(int fd,
                                      void *mem_ctx_priv_data,
                                      uint32_t max_free_list_pages,
                                      uint32_t init_free_list_pages,
                                      uint32_t grow_free_list_pages,
                                      uint32_t grow_param_threshold,
                                      void *global_free_list,
                                      enum pvr_srv_bool free_list_check,
                                      pvr_dev_addr_t free_list_dev_addr,
                                      void *free_list_pmr,
                                      uint64_t pmr_offset,
                                      void **const cleanup_cookie_out)
{
   struct pvr_srv_rgx_create_free_list_cmd cmd = {
      .free_list_dev_addr = free_list_dev_addr,
      .pmr_offset = pmr_offset,
      .mem_ctx_priv_data = mem_ctx_priv_data,
      .free_list_pmr = free_list_pmr,
      .global_free_list = global_free_list,
      .free_list_check = free_list_check,
      .grow_free_list_pages = grow_free_list_pages,
      .grow_param_threshold = grow_param_threshold,
      .init_free_list_pages = init_free_list_pages,
      .max_free_list_pages = max_free_list_pages,
   };

   struct pvr_srv_rgx_create_free_list_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTA3D,
                                PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEFREELIST,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEFREELIST",
                           ret);
   }

   *cleanup_cookie_out = ret.cleanup_cookie;

   return VK_SUCCESS;
}

void pvr_srv_rgx_destroy_free_list(int fd, void *cleanup_cookie)
{
   struct pvr_srv_rgx_destroy_free_list_cmd cmd = {
      .cleanup_cookie = cleanup_cookie,
   };

   struct pvr_srv_rgx_destroy_free_list_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   /* FIXME: Do we want to propagate the retry error up the call chain so that
    * we can do something better than busy wait or is the expectation that we
    * should never get into this situation because the driver doesn't attempt
    * to free any resources while they're in use?
    */
   do {
      result = pvr_srv_bridge_call(fd,
                                   PVR_SRV_BRIDGE_RGXTA3D,
                                   PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYFREELIST,
                                   &cmd,
                                   sizeof(cmd),
                                   &ret,
                                   sizeof(ret));
   } while (result == PVR_SRV_ERROR_RETRY);

   if (result || ret.error != PVR_SRV_OK) {
      vk_bridge_err(VK_ERROR_UNKNOWN,
                    "PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYFREELIST",
                    ret);
   }
}

VkResult
pvr_srv_rgx_create_render_context(int fd,
                                  uint32_t priority,
                                  pvr_dev_addr_t vdm_callstack_addr,
                                  uint32_t call_stack_depth,
                                  uint32_t reset_framework_cmd_size,
                                  uint8_t *reset_framework_cmd,
                                  void *priv_data,
                                  uint32_t static_render_context_state_size,
                                  uint8_t *static_render_context_state,
                                  uint32_t packed_ccb_size,
                                  uint32_t context_flags,
                                  uint64_t robustness_address,
                                  uint32_t max_geom_deadline_ms,
                                  uint32_t max_frag_deadline_ms,
                                  void **const render_context_out)
{
   struct pvr_srv_rgx_create_render_context_cmd cmd = {
      .priority = priority,
      .vdm_callstack_addr = vdm_callstack_addr,
      .call_stack_depth = call_stack_depth,
      .reset_framework_cmd_size = reset_framework_cmd_size,
      .reset_framework_cmd = reset_framework_cmd,
      .priv_data = priv_data,
      .static_render_context_state_size = static_render_context_state_size,
      .static_render_context_state = static_render_context_state,
      .packed_ccb_size = packed_ccb_size,
      .context_flags = context_flags,
      .robustness_address = robustness_address,
      .max_ta_deadline_ms = max_geom_deadline_ms,
      .max_3d_deadline_ms = max_frag_deadline_ms,
   };

   struct pvr_srv_rgx_create_render_context_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTA3D,
                                PVR_SRV_BRIDGE_RGXTA3D_RGXCREATERENDERCONTEXT,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXCREATERENDERCONTEXT",
                           ret);
   }

   *render_context_out = ret.render_context;

   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_destroy_render_context(int fd, void *render_context)
{
   struct pvr_srv_rgx_destroy_render_context_cmd cmd = {
      .render_context = render_context,
   };

   struct pvr_srv_rgx_destroy_render_context_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTA3D,
                                PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYRENDERCONTEXT,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_UNKNOWN,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXDESTORYRENDERCONTEXT",
                           ret);
   }

   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_kick_render2(int fd,
                                  void *render_ctx,
                                  uint32_t client_geom_fence_count,
                                  void **client_geom_fence_sync_prim_block,
                                  uint32_t *client_geom_fence_sync_offset,
                                  uint32_t *client_geom_fence_value,
                                  uint32_t client_geom_update_count,
                                  void **client_geom_update_sync_prim_block,
                                  uint32_t *client_geom_update_sync_offset,
                                  uint32_t *client_geom_update_value,
                                  uint32_t client_frag_update_count,
                                  void **client_frag_update_sync_prim_block,
                                  uint32_t *client_frag_update_sync_offset,
                                  uint32_t *client_frag_update_value,
                                  void *pr_fence_ufo_sync_prim_block,
                                  uint32_t client_pr_fence_ufo_sync_offset,
                                  uint32_t client_pr_fence_value,
                                  int32_t check_fence,
                                  int32_t update_timeline,
                                  int32_t *const update_fence_out,
                                  char *update_fence_name,
                                  int32_t check_fence_frag,
                                  int32_t update_timeline_frag,
                                  int32_t *const update_fence_frag_out,
                                  char *update_fence_name_frag,
                                  uint32_t cmd_geom_size,
                                  uint8_t *cmd_geom,
                                  uint32_t cmd_frag_pr_size,
                                  uint8_t *cmd_frag_pr,
                                  uint32_t cmd_frag_size,
                                  uint8_t *cmd_frag,
                                  uint32_t ext_job_ref,
                                  bool kick_geom,
                                  bool kick_pr,
                                  bool kick_frag,
                                  bool abort,
                                  uint32_t pdump_flags,
                                  void *hw_rt_dataset,
                                  void *zs_buffer,
                                  void *msaa_scratch_buffer,
                                  uint32_t sync_pmr_count,
                                  uint32_t *sync_pmr_flags,
                                  void **sync_pmrs,
                                  uint32_t render_target_size,
                                  uint32_t num_draw_calls,
                                  uint32_t num_indices,
                                  uint32_t num_mrts,
                                  uint64_t deadline)
{
   struct pvr_srv_rgx_kick_ta3d2_cmd cmd = {
      .deadline = deadline,
      .hw_rt_dataset = hw_rt_dataset,
      .msaa_scratch_buffer = msaa_scratch_buffer,
      .pr_fence_ufo_sync_prim_block = pr_fence_ufo_sync_prim_block,
      .render_ctx = render_ctx,
      .zs_buffer = zs_buffer,
      .client_3d_update_sync_offset = client_frag_update_sync_offset,
      .client_3d_update_value = client_frag_update_value,
      .client_ta_fence_sync_offset = client_geom_fence_sync_offset,
      .client_ta_fence_value = client_geom_fence_value,
      .client_ta_update_sync_offset = client_geom_update_sync_offset,
      .client_ta_update_value = client_geom_update_value,
      .sync_pmr_flags = sync_pmr_flags,
      .cmd_3d = cmd_frag,
      .cmd_3d_pr = cmd_frag_pr,
      .cmd_ta = cmd_geom,
      .update_fence_name = update_fence_name,
      .update_fence_name_3d = update_fence_name_frag,
      .client_3d_update_sync_prim_block = client_frag_update_sync_prim_block,
      .client_ta_fence_sync_prim_block = client_geom_fence_sync_prim_block,
      .client_ta_update_sync_prim_block = client_geom_update_sync_prim_block,
      .sync_pmrs = sync_pmrs,
      .abort = abort,
      .kick_3d = kick_frag,
      .kick_pr = kick_pr,
      .kick_ta = kick_geom,
      .check_fence = check_fence,
      .check_fence_3d = check_fence_frag,
      .update_timeline = update_timeline,
      .update_timeline_3d = update_timeline_frag,
      .cmd_3d_size = cmd_frag_size,
      .cmd_3d_pr_size = cmd_frag_pr_size,
      .client_3d_update_count = client_frag_update_count,
      .client_ta_fence_count = client_geom_fence_count,
      .client_ta_update_count = client_geom_update_count,
      .ext_job_ref = ext_job_ref,
      .client_pr_fence_ufo_sync_offset = client_pr_fence_ufo_sync_offset,
      .client_pr_fence_value = client_pr_fence_value,
      .num_draw_calls = num_draw_calls,
      .num_indices = num_indices,
      .num_mrts = num_mrts,
      .pdump_flags = pdump_flags,
      .render_target_size = render_target_size,
      .sync_pmr_count = sync_pmr_count,
      .cmd_ta_size = cmd_geom_size,
   };

   struct pvr_srv_rgx_kick_ta3d2_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
      .update_fence = -1,
      .update_fence_3d = -1,
   };

   int result;

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTA3D,
                                PVR_SRV_BRIDGE_RGXTA3D_RGXKICKTA3D2,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      /* There is no 'retry' VkResult, so treat it as VK_NOT_READY instead. */
      if (result == PVR_SRV_ERROR_RETRY || ret.error == PVR_SRV_ERROR_RETRY)
         return VK_NOT_READY;

      return vk_bridge_err(VK_ERROR_OUT_OF_DEVICE_MEMORY,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXKICKTA3D2",
                           ret);
   }

   *update_fence_out = ret.update_fence;
   *update_fence_frag_out = ret.update_fence_3d;

   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_create_free_list_ddk25(int fd,
                                            const struct pvr_srv_abi *abi,
                                            void *mem_ctx_priv_data,
                                            uint32_t max_free_list_pages,
                                            uint32_t init_free_list_pages,
                                            uint32_t grow_free_list_pages,
                                            uint32_t grow_param_threshold,
                                            void *global_free_list,
                                            bool free_list_check,
                                            void *free_list_and_state_res,
                                            void **const cleanup_cookie_out)
{
   struct pvr_srv_rgx_create_free_list_ddk25_cmd cmd = {
      .free_list_and_state_reservation = free_list_and_state_res,
      .mem_ctx_priv_data = mem_ctx_priv_data,
      .global_free_list = global_free_list,
      .grow_free_list_pages = grow_free_list_pages,
      .grow_param_threshold = grow_param_threshold,
      .init_free_list_pages = init_free_list_pages,
      .max_free_list_pages = max_free_list_pages,
      .free_list_check = free_list_check ? 1U : 0U,
   };
   struct pvr_srv_rgx_create_free_list_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   STATIC_ASSERT(sizeof(cmd) == 41U);
   STATIC_ASSERT(sizeof(ret) == 12U);

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTA3D,
                                abi->rgxta3d_create_free_list,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEFREELIST",
                           ret);
   }

   *cleanup_cookie_out = ret.cleanup_cookie;
   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_destroy_free_list_abi(int fd,
                                           const struct pvr_srv_abi *abi,
                                           void *cleanup_cookie)
{
   struct pvr_srv_rgx_destroy_free_list_cmd cmd = {
      .cleanup_cookie = cleanup_cookie,
   };
   struct pvr_srv_rgx_destroy_free_list_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result = pvr_srv_bridge_call_retry(
      fd,
      PVR_SRV_BRIDGE_RGXTA3D,
      abi->rgxta3d_destroy_free_list,
      &cmd,
      sizeof(cmd),
      &ret,
      sizeof(ret),
      offsetof(struct pvr_srv_rgx_destroy_free_list_ret, error));

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_UNKNOWN,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYFREELIST",
                           ret);
   }

   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_create_hwrt_dataset_ddk25(
   int fd,
   const struct pvr_srv_abi *abi,
   pvr_dev_addr_t vheap_table_dev_addr,
   void *mlists_reservation,
   void *pm_states_reservation,
   const pvr_dev_addr_t *tail_ptrs_dev_addrs,
   void **free_lists,
   uint16_t max_rts,
   void **hwrt_dataset_out)
{
   struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd cmd = {
      .vheap_table_dev_addr = vheap_table_dev_addr,
      .mlists_reservation = mlists_reservation,
      .pm_states_reservation = pm_states_reservation,
      .tail_ptrs_dev_addrs = tail_ptrs_dev_addrs,
      .hwrt_dataset = hwrt_dataset_out,
      .free_lists = free_lists,
      .max_rts = max_rts,
   };
   struct pvr_srv_rgx_create_hwrt_dataset_ret ret = {
      .hwrt_dataset = hwrt_dataset_out,
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   STATIC_ASSERT(sizeof(cmd) == 50U);
   STATIC_ASSERT(sizeof(ret) == 12U);

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTA3D,
                                abi->rgxta3d_create_hwrt_dataset,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEHWRTDATASET",
                           ret);
   }

   VG(VALGRIND_MAKE_MEM_DEFINED(cmd.hwrt_dataset,
                                sizeof(*cmd.hwrt_dataset) *
                                   ROGUE_FWIF_NUM_RTDATAS));
   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_destroy_hwrt_dataset_abi(int fd,
                                              const struct pvr_srv_abi *abi,
                                              void *hwrt_dataset)
{
   struct pvr_srv_rgx_destroy_hwrt_dataset_cmd cmd = {
      .hwrt_dataset = hwrt_dataset,
   };
   struct pvr_srv_rgx_destroy_hwrt_dataset_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result = pvr_srv_bridge_call_retry(
      fd,
      PVR_SRV_BRIDGE_RGXTA3D,
      abi->rgxta3d_destroy_hwrt_dataset,
      &cmd,
      sizeof(cmd),
      &ret,
      sizeof(ret),
      offsetof(struct pvr_srv_rgx_destroy_hwrt_dataset_ret, error));

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_UNKNOWN,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYHWRTDATASET",
                           ret);
   }

   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_create_render_context_ddk25(
   int fd,
   const struct pvr_srv_abi *abi,
   int32_t priority,
   uint32_t framework_cmd_size,
   const uint8_t *framework_cmd,
   void *priv_data,
   uint32_t geom_context_data_size,
   const uint8_t *geom_context_data,
   uint32_t frag_context_data_size,
   const uint8_t *frag_context_data,
   uint32_t packed_ccb_size_u8888,
   uint32_t context_flags,
   uint64_t robustness_address,
   uint32_t max_geom_deadline_ms,
   uint32_t max_frag_deadline_ms,
   void **const render_context_out)
{
   struct pvr_srv_rgx_create_render_context_ddk25_cmd cmd = {
      .robustness_address = robustness_address,
      .priv_data = priv_data,
      .frag_context_data = frag_context_data,
      .framework_cmd = framework_cmd,
      .geom_context_data = geom_context_data,
      .priority = priority,
      .context_flags = context_flags,
      .frag_context_data_size = frag_context_data_size,
      .framework_cmd_size = framework_cmd_size,
      .geom_context_data_size = geom_context_data_size,
      .max_3d_deadline_ms = max_frag_deadline_ms,
      .max_ta_deadline_ms = max_geom_deadline_ms,
      .packed_ccb_size_u8888 = packed_ccb_size_u8888,
   };
   struct pvr_srv_rgx_create_render_context_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result;

   STATIC_ASSERT(sizeof(cmd) == 72U);
   STATIC_ASSERT(sizeof(ret) == 12U);

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTA3D,
                                abi->rgxta3d_create_render_context,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_INITIALIZATION_FAILED,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXCREATERENDERCONTEXT",
                           ret);
   }

   *render_context_out = ret.render_context;
   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_destroy_render_context_abi(int fd,
                                                const struct pvr_srv_abi *abi,
                                                void *render_context)
{
   struct pvr_srv_rgx_destroy_render_context_cmd cmd = {
      .render_context = render_context,
   };
   struct pvr_srv_rgx_destroy_render_context_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };
   int result = pvr_srv_bridge_call_retry(
      fd,
      PVR_SRV_BRIDGE_RGXTA3D,
      abi->rgxta3d_destroy_render_context,
      &cmd,
      sizeof(cmd),
      &ret,
      sizeof(ret),
      offsetof(struct pvr_srv_rgx_destroy_render_context_ret, error));

   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_UNKNOWN,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYRENDERCONTEXT",
                           ret);
   }

   return VK_SUCCESS;
}

VkResult pvr_srv_rgx_kick_render2_ddk25(
   int fd,
   const struct pvr_srv_abi *abi,
   void *render_ctx,
   uint32_t client_geom_fence_count,
   void **client_geom_fence_sync_prim_block,
   uint32_t *client_geom_fence_sync_offset,
   uint32_t *client_geom_fence_value,
   uint32_t client_geom_update_count,
   void **client_geom_update_sync_prim_block,
   uint32_t *client_geom_update_sync_offset,
   uint32_t *client_geom_update_value,
   uint32_t client_frag_update_count,
   void **client_frag_update_sync_prim_block,
   uint32_t *client_frag_update_sync_offset,
   uint32_t *client_frag_update_value,
   void *pr_fence_ufo_sync_prim_block,
   uint32_t client_pr_fence_ufo_sync_offset,
   uint32_t client_pr_fence_value,
   int32_t check_fence,
   int32_t update_timeline,
   int32_t *const update_fence_out,
   char *update_fence_name,
   int32_t check_fence_frag,
   int32_t update_timeline_frag,
   int32_t *const update_fence_frag_out,
   char *update_fence_name_frag,
   uint32_t cmd_geom_size,
   uint8_t *cmd_geom,
   uint32_t cmd_frag_pr_size,
   uint8_t *cmd_frag_pr,
   uint32_t cmd_frag_size,
   uint8_t *cmd_frag,
   uint32_t ext_job_ref,
   bool kick_geom,
   bool kick_pr,
   bool kick_frag,
   bool abort,
   uint32_t pdump_flags,
   void *hw_rt_dataset,
   void *zs_buffer,
   void *msaa_scratch_buffer,
   uint32_t sync_pmr_count,
   uint32_t *sync_pmr_flags,
   void **sync_pmrs,
   uint32_t render_target_size,
   uint32_t num_draw_calls,
   uint32_t num_indices,
   uint32_t num_mrts,
   uint64_t deadline)
{
   char geom_fence_name_buf[PVR_SRV_SYNC_NAME_LENGTH];
   char frag_fence_name_buf[PVR_SRV_SYNC_NAME_LENGTH];

   if (update_timeline >= 0)
      pvr_srv_copy_sync_name(geom_fence_name_buf, update_fence_name);
   else
      geom_fence_name_buf[0] = '\0';
   if (update_timeline_frag >= 0)
      pvr_srv_copy_sync_name(frag_fence_name_buf, update_fence_name_frag);
   else
      frag_fence_name_buf[0] = '\0';

   struct pvr_srv_rgx_kick_ta3d2_ddk25_cmd cmd = {
      .deadline = deadline,
      .hw_rt_dataset = hw_rt_dataset,
      .msaa_scratch_buffer = msaa_scratch_buffer,
      .pr_fence_ufo_sync_prim_block = pr_fence_ufo_sync_prim_block,
      .render_ctx = render_ctx,
      .zs_buffer = zs_buffer,
      .client_3d_update_sync_offset = client_frag_update_sync_offset,
      .client_3d_update_value = client_frag_update_value,
      .client_ta_fence_sync_offset = client_geom_fence_sync_offset,
      .client_ta_fence_value = client_geom_fence_value,
      .client_ta_update_sync_offset = client_geom_update_sync_offset,
      .client_ta_update_value = client_geom_update_value,
      .sync_pmr_flags = sync_pmr_flags,
      .cmd_3d = cmd_frag,
      .cmd_3d_pr = cmd_frag_pr,
      .cmd_ta = cmd_geom,
      .update_fence_name = geom_fence_name_buf,
      .update_fence_name_3d = frag_fence_name_buf,
      .client_3d_update_sync_prim_block = client_frag_update_sync_prim_block,
      .client_ta_fence_sync_prim_block = client_geom_fence_sync_prim_block,
      .client_ta_update_sync_prim_block = client_geom_update_sync_prim_block,
      .sync_pmrs = sync_pmrs,
      .check_fence = check_fence,
      .check_fence_3d = check_fence_frag,
      .update_timeline = update_timeline,
      .update_timeline_3d = update_timeline_frag,
      .cmd_3d_size = cmd_frag_size,
      .cmd_3d_pr_size = cmd_frag_pr_size,
      .client_3d_update_count = client_frag_update_count,
      .client_ta_fence_count = client_geom_fence_count,
      .client_ta_update_count = client_geom_update_count,
      .ext_job_ref = ext_job_ref,
      .num_draw_calls = num_draw_calls,
      .num_indices = num_indices,
      .num_mrts = num_mrts,
      .pdump_flags = pdump_flags,
      .client_pr_fence_ufo_sync_offset = client_pr_fence_ufo_sync_offset,
      .client_pr_fence_value = client_pr_fence_value,
      .render_target_size = render_target_size,
      .sync_pmr_count = sync_pmr_count,
      .cmd_ta_size = cmd_geom_size,
      .abort = abort ? 1U : 0U,
      .kick_3d = kick_frag ? 1U : 0U,
      .kick_pr = kick_pr ? 1U : 0U,
      .kick_ta = kick_geom ? 1U : 0U,
   };
   struct pvr_srv_rgx_kick_ta3d2_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
      .update_fence = -1,
      .update_fence_3d = -1,
   };
   int result;

   STATIC_ASSERT(sizeof(cmd) == 256U);
   STATIC_ASSERT(sizeof(ret) == 12U);

   result = pvr_srv_bridge_call(fd,
                                PVR_SRV_BRIDGE_RGXTA3D,
                                abi->rgxta3d_kick_ta3d2,
                                &cmd,
                                sizeof(cmd),
                                &ret,
                                sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      if (result == PVR_SRV_ERROR_RETRY || ret.error == PVR_SRV_ERROR_RETRY)
         return VK_NOT_READY;

      return vk_bridge_err(VK_ERROR_OUT_OF_DEVICE_MEMORY,
                           "PVR_SRV_BRIDGE_RGXTA3D_RGXKICKTA3D2",
                           ret);
   }

   *update_fence_out = ret.update_fence;
   *update_fence_frag_out = ret.update_fence_3d;

   return VK_SUCCESS;
}

VkResult pvr_srv_devmem_invalidate_fbsc_table(int fd,
                                              const struct pvr_srv_abi *abi,
                                              uint64_t entry_mask,
                                              void *server_memctx)
{
   if (!abi->mm_invalidate_fbsc_table)
      return VK_SUCCESS;

   struct pvr_srv_devmem_invalidate_fbsc_table_cmd cmd = {
      .entry_mask = entry_mask,
      .devmem_server_ctx = (uint64_t)(uintptr_t)server_memctx,
   };
   struct pvr_srv_devmem_invalidate_fbsc_table_ret ret = {
      .error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED,
   };

   STATIC_ASSERT(sizeof(cmd) == 16U);
   STATIC_ASSERT(sizeof(ret) == 4U);

   int result = pvr_srv_bridge_call(fd,
                                    PVR_SRV_BRIDGE_MM,
                                    abi->mm_invalidate_fbsc_table,
                                    &cmd,
                                    sizeof(cmd),
                                    &ret,
                                    sizeof(ret));
   if (result || ret.error != PVR_SRV_OK) {
      return vk_bridge_err(VK_ERROR_OUT_OF_DEVICE_MEMORY,
                           "PVR_SRV_BRIDGE_MM_DEVMEMINVALIDATEFBSCTABLE",
                           ret);
   }

   return VK_SUCCESS;
}
