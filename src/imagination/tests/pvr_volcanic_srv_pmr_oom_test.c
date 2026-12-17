/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <xf86drm.h>

#include "pvr_srv.h"
#include "pvr_srv_bridge.h"

int __wrap_drmIoctl(int fd, unsigned long request, void *arg);

static struct {
   uint32_t abi_mode; /* 26, 25, or 24 */
   bool fail_ioctl;
   int ioctl_errno;
   enum pvr_srv_error srv_error;
   void *pmr_handle;
   unsigned calls;
} g_mock;

int
__wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   assert(fd == 42);
   assert(request == DRM_IOCTL_SRVKM_CMD);
   struct drm_srvkm_cmd *cmd = arg;
   assert(cmd->bridge_id == PVR_SRV_BRIDGE_MM);
   g_mock.calls++;

   if (g_mock.fail_ioctl) {
      errno = g_mock.ioctl_errno;
      return -1;
   }

   if (g_mock.abi_mode == 26U) {
      assert(cmd->out_data_size ==
             sizeof(struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_ret));
      struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_ret *ret26 =
         (struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_ret *)(uintptr_t)cmd->out_data_ptr;
      ret26->pmr = g_mock.pmr_handle;
      ret26->error = g_mock.srv_error;
      return 0;
   }

   if (g_mock.abi_mode == 25U) {
      assert(cmd->out_data_size ==
             sizeof(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_ret));
      struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_ret *ret25 =
         (struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_ret *)(uintptr_t)cmd->out_data_ptr;
      ret25->pmr = g_mock.pmr_handle;
      ret25->error = g_mock.srv_error;
      return 0;
   }

   assert(cmd->out_data_size ==
          sizeof(struct pvr_srv_physmem_new_ram_backed_locked_pmr_ret));
   struct pvr_srv_physmem_new_ram_backed_locked_pmr_ret *ret =
      (struct pvr_srv_physmem_new_ram_backed_locked_pmr_ret *)(uintptr_t)cmd->out_data_ptr;
   ret->pmr = g_mock.pmr_handle;
   ret->error = g_mock.srv_error;
   return 0;
}

static void
check_abi_pmr_oom(uint32_t ddk_major, bool is_ddk25_plus)
{
   const struct pvr_srv_abi abi = {
      .ddk_major = ddk_major,
      .is_ddk25_plus = is_ddk25_plus,
      .mm_new_ram_pmr = 1U,
   };
   void *pmr = (void *)0xdeadbeefULL;

   /* 1. Bridge srv error (e.g. non-zero OOM=1 or bridge failure) -> VK_ERROR_OUT_OF_DEVICE_MEMORY. */
   memset(&g_mock, 0, sizeof(g_mock));
   g_mock.abi_mode = ddk_major;
   g_mock.srv_error = (enum pvr_srv_error)1;
   VkResult res = pvr_srv_alloc_pmr(42, &abi, 4096U, 4096U, 1U, 1U, 12U, 0ULL, 1000U, &pmr);
   assert(res == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(pmr == (void *)0xdeadbeefULL);
   assert(g_mock.calls == 1U);

   memset(&g_mock, 0, sizeof(g_mock));
   g_mock.abi_mode = ddk_major;
   g_mock.srv_error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED;
   res = pvr_srv_alloc_pmr(42, &abi, 4096U, 4096U, 1U, 1U, 12U, 0ULL, 1000U, &pmr);
   assert(res == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(pmr == (void *)0xdeadbeefULL);
   assert(g_mock.calls == 1U);

   /* 2. Kernel ioctl failure (ENOMEM) -> VK_ERROR_OUT_OF_DEVICE_MEMORY. */
   memset(&g_mock, 0, sizeof(g_mock));
   g_mock.abi_mode = ddk_major;
   g_mock.fail_ioctl = true;
   g_mock.ioctl_errno = ENOMEM;
   res = pvr_srv_alloc_pmr(42, &abi, 4096U, 4096U, 1U, 1U, 12U, 0ULL, 1000U, &pmr);
   assert(res == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(g_mock.calls == 1U);

   /* 3. Success path returns VK_SUCCESS and propagates PMR handle. */
   memset(&g_mock, 0, sizeof(g_mock));
   g_mock.abi_mode = ddk_major;
   g_mock.srv_error = PVR_SRV_OK;
   g_mock.pmr_handle = (void *)0x12345678ULL;
   res = pvr_srv_alloc_pmr(42, &abi, 4096U, 4096U, 1U, 1U, 12U, 0ULL, 1000U, &pmr);
   assert(res == VK_SUCCESS);
   assert(pmr == (void *)0x12345678ULL);
   assert(g_mock.calls == 1U);
}

int
main(void)
{
   check_abi_pmr_oom(26U, true);
   check_abi_pmr_oom(25U, true);
   check_abi_pmr_oom(24U, false);
   printf("PASS: pvr_volcanic_srv_pmr_oom (DDK26/25/legacy PMR OOM -> VK_ERROR_OUT_OF_DEVICE_MEMORY)\n");
   return 0;
}
