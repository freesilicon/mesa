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

#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "pvr_srv_bridge.h"
#include "pvr_srv_job_common.h"
#include "vk_log.h"

VkResult pvr_srv_create_timeline(int render_fd, int *const fd_out)
{
   char fallback_path[64];
   const char *render_path;
   VkResult result;
   int fd;

   /* On Android pvrsrvkm (DDK 25.3+), sync timelines are opened
    * directly from /dev/pvr_sync without PVR_SRVKM_SYNC_INIT.
    */
   fd = open("/dev/pvr_sync", O_CLOEXEC | O_RDWR);
   if (fd >= 0) {
      *fd_out = fd;
      return VK_SUCCESS;
   }

   render_path = drmGetRenderDeviceNameFromFd(render_fd);
   if (render_path) {
      fd = open(render_path, O_CLOEXEC | O_RDWR);
      drmFree((void *)render_path);
   } else {
      struct stat st;

      if (fstat(render_fd, &st) != 0 || !S_ISCHR(st.st_mode)) {
         return vk_errorf(NULL,
                          VK_ERROR_UNKNOWN,
                          "Could not get render path from fd.");
      }

      snprintf(fallback_path,
               sizeof(fallback_path),
               "/dev/dri/renderD%u",
               (unsigned)minor(st.st_rdev));
      fd = open(fallback_path, O_CLOEXEC | O_RDWR);
   }

   if (fd == -1) {
      return vk_errorf(NULL,
                       VK_ERROR_UNKNOWN,
                       "Could not create timeline fd, errno: %s",
                       strerror(errno));
   }

   result = pvr_srv_init_module(fd, PVR_SRVKM_MODULE_TYPE_SYNC);
   if (result != VK_SUCCESS) {
      close(fd);
      return result;
   }

   *fd_out = fd;

   return VK_SUCCESS;
}

/* The name only shows up in kernel debug output, so failures are ignored. */
void pvr_srv_set_timeline_name(const struct pvr_srv_winsys *srv_ws,
                               int timeline_fd,
                               const char *name)
{
   if (srv_ws->abi->has_timeline_rename)
      pvr_srv_rename_timeline(timeline_fd, name);
}

/* Bounds how long a kick can be delayed by an event which was signaled before
 * the wait started, and how often callers check for device loss.
 */
#define PVR_SRV_KICK_RETRY_WAIT_US 1000U

/* A kick returns PVR_SRV_ERROR_RETRY when the client CCB is full. Wait for the
 * kernel to report GPU progress before the caller retries the kick.
 */
void pvr_srv_wait_kick_retry(const struct pvr_srv_winsys *srv_ws)
{
   if (srv_ws->os_event) {
      const VkResult result = pvr_srv_event_object_wait(srv_ws->base.render_fd,
                                                        srv_ws->os_event,
                                                        PVR_SRV_KICK_RETRY_WAIT_US);
      if (result == VK_SUCCESS || result == VK_TIMEOUT)
         return;
   }

   sched_yield();
}
