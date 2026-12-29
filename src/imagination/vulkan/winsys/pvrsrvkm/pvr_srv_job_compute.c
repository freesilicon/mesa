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
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "fw-api/pvr_rogue_fwif.h"
#include "fw-api/pvr_rogue_fwif_rf.h"
#include "fw-api/pvr_volcanic_fwif_cdm_ddk25.h"
#include "pvr_device_info.h"
#include "pvr_macros.h"
#include "pvr_srv.h"
#include "pvr_srv_bo.h"
#include "pvr_srv_bridge.h"
#include "pvr_srv_job_common.h"
#include "pvr_srv_job_compute.h"
#include "pvr_srv_sync.h"
#include "pvr_winsys.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_file.h"
#include "vk_alloc.h"
#include "vk_log.h"
#include "vk_sync.h"

struct pvr_volcanic_fwif_cdm_regs {
   uint64_t tpu_border_colour_table;
   uint64_t tpu_tag_cdm_ctrl;
   uint64_t cdm_ctrl_stream_base;
   uint64_t cdm_cb_queue;
   uint32_t cdm_resume_pds1;
   uint32_t pad_24;
   uint64_t cdm_context_state_base_addr;
   uint32_t cdm_item;
   uint32_t pad_34;
} __attribute__((aligned(8)));

struct pvr_volcanic_fwif_cmd_cdm {
   uint32_t frame_num;
   uint32_t pad_04;
   struct pvr_volcanic_fwif_cdm_regs regs;
   uint32_t flags;
   uint32_t num_shareds;
   uint32_t max_num_temp_regions;
   uint32_t usc_tasks_stride;
   uint64_t reserved_50;
   uint32_t wgp_checksum[8];
} __attribute__((aligned(8)));

struct pvr_volcanic_csf4_fwif_cdm_regs {
   uint64_t tpu_border_colour_table;
   uint64_t tpu_yuv_csc_coeff;
   uint64_t cdm_cb_queue;
   uint64_t cdm_cb_base;
   uint32_t cdm_cb;
   uint32_t pad_2c;
   uint64_t cdm_stack_state;
   uint64_t cdm_resume_pds1;
   uint64_t cdm_context_state_base_addr;
   uint32_t cdm_item;
   uint32_t compute_cluster;
} __attribute__((aligned(8)));

struct pvr_volcanic_csf4_fwif_cmd_cdm {
   uint32_t frame_num;
   uint32_t pad_04;
   struct pvr_volcanic_csf4_fwif_cdm_regs regs;
   uint32_t flags;
   uint32_t max_num_of_tasks;
   uint32_t max_num_temp_regions;
   uint32_t usc_tasks_stride;
   uint32_t pad_60;
   uint32_t execute_count;
   uint64_t secure_csw[4];
} __attribute__((aligned(8)));

/* Release DDK 26.1+ (build_options bit 3 cleared) inserts an 8-byte register
 * slot between cdm_cb_queue (+0x18) and cdm_cb_base (+0x28), extending the
 * CSF4 CDM FWIF command from 136 B to 144 B.
 */
struct pvr_volcanic_csf4_fwif_cdm_regs_v2 {
   uint64_t tpu_border_colour_table;
   uint64_t tpu_yuv_csc_coeff;
   uint64_t cdm_cb_queue;
   uint64_t reserved_20;
   uint64_t cdm_cb_base;
   uint32_t cdm_cb;
   uint32_t pad_34;
   uint64_t cdm_stack_state;
   uint64_t cdm_resume_pds1;
   uint64_t cdm_context_state_base_addr;
   uint32_t cdm_item;
   uint32_t compute_cluster;
} __attribute__((aligned(8)));

struct pvr_volcanic_csf4_fwif_cmd_cdm_v2 {
   uint32_t frame_num;
   uint32_t pad_04;
   struct pvr_volcanic_csf4_fwif_cdm_regs_v2 regs;
   uint32_t flags;
   uint32_t max_num_of_tasks;
   uint32_t max_num_temp_regions;
   uint32_t usc_tasks_stride;
   uint32_t pad_68;
   uint32_t execute_count;
   uint64_t secure_csw[4];
} __attribute__((aligned(8)));

static bool pvr_volcanic_uses_umq(const struct pvr_device_info *dev_info)
{
   const uint32_t cdm_csf =
      PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 0U);
   return cdm_csf >= 2U && cdm_csf <= 4U;
}

enum pvr_volcanic_srv_cdm_layout
pvr_volcanic_srv_get_cdm_layout(const struct pvr_srv_abi *abi,
                                const struct pvr_device_info *dev_info,
                                bool ddk26_release_cdm_v2)
{
   const struct pvr_device_ident *ident = &dev_info->ident;
   const bool ddk25_3 = abi->ddk_major == PVR_SRV_DDK25_VERSION_MAJ &&
                        abi->ddk_minor == PVR_SRV_DDK25_VERSION_MIN &&
                        abi->ddk_build == PVR_SRV_DDK25_VERSION_BUILD;
   const bool ddk26_1 = abi->ddk_major == 26U && abi->ddk_minor == 1U;

   if (ident->arch != PVR_DEVICE_ARCH_VOLCANIC || !(ddk25_3 || ddk26_1))
      return PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED;

   if (pvr_volcanic_uses_umq(dev_info)) {
      return ddk26_release_cdm_v2 ? PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4_V2
                                  : PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4;
   }

   if (PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 0U) != 5U)
      return PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED;

   if (ddk26_1)
      return PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF5_DDK26;

   if (ident->b == 71U && ident->v == 2U && ident->n == 2448U &&
       ident->c == 1212U) {
      return PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF5_DDK25;
   }

   return PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED;
}

VkResult pvr_srv_winsys_compute_ctx_create(
   struct pvr_winsys *ws,
   const struct pvr_winsys_compute_ctx_create_info *create_info,
   const struct pvr_device_info *dev_info,
   struct pvr_winsys_compute_ctx **const ctx_out)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ws);
   struct pvr_srv_winsys_compute_ctx *srv_ctx;
   VkResult result;

   if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       pvr_volcanic_srv_get_cdm_layout(srv_ws->abi,
                                       dev_info,
                                       srv_ws->ddk26_release_cdm_v2) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED) {
      return vk_errorf(NULL,
                       VK_ERROR_INCOMPATIBLE_DRIVER,
                       "No compute command layout for BVNC %u.%u.%u.%u with "
                       "DDK %u.%u@%u",
                       dev_info->ident.b,
                       dev_info->ident.v,
                       dev_info->ident.n,
                       dev_info->ident.c,
                       srv_ws->abi->ddk_major,
                       srv_ws->abi->ddk_minor,
                       srv_ws->abi->ddk_build);
   }

   srv_ctx = vk_zalloc(ws->alloc,
                       sizeof(*srv_ctx),
                       8U,
                       VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!srv_ctx)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&srv_ctx->umq_idle_slots);
   list_inithead(&srv_ctx->umq_inflight_slots);
   list_inithead(&srv_ctx->umq_pinned_slots);
   srv_ctx->umq_idle_count = 0U;
   srv_ctx->umq_lost = false;

   result = pvr_srv_create_timeline(ws->render_fd, &srv_ctx->timeline);
   if (result != VK_SUCCESS)
      goto err_free_srv_ctx;

   if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      uint8_t volcanic_ctx_data[120] = { 0 };

      pvr_srv_set_timeline_name(srv_ws, srv_ctx->timeline, "freepvr-cdm");

      if (create_info->static_state.volcanic.cdm_ctx_terminate_pds) {
         uint64_t tp0 = create_info->static_state.volcanic.cdm_ctx_terminate_pds;
         uint64_t tp1 = create_info->static_state.volcanic.cdm_ctx_terminate_pds1;
         memcpy(volcanic_ctx_data + 0x10, &tp0, sizeof(tp0));
         memcpy(volcanic_ctx_data + 0x18, &tp1, sizeof(tp1));
      }

      if (pvr_volcanic_uses_umq(dev_info)) {
         const uint64_t umq_page_size = MAX2(ws->page_size, 4096U);
         pvr_dev_addr_t cbq_addr = PVR_DEV_ADDR_INVALID;

         srv_ctx->cb_queue_slot = vk_zalloc(ws->alloc,
                                            sizeof(*srv_ctx->cb_queue_slot),
                                            8U,
                                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
         if (!srv_ctx->cb_queue_slot) {
            result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto err_close_timeline;
         }
         srv_ctx->cb_queue_slot->sync_fd = -1;

         result = pvr_srv_winsys_buffer_create(
            ws,
            umq_page_size,
            umq_page_size,
            PVR_WINSYS_BO_TYPE_GPU,
            PVR_WINSYS_BO_FLAG_CPU_ACCESS | PVR_WINSYS_BO_FLAG_GPU_UNCACHED,
            &srv_ctx->cb_queue_bo);
         if (result != VK_SUCCESS)
            goto err_close_timeline;

         result = pvr_srv_winsys_heap_alloc(&srv_ws->general_heap.base,
                                            umq_page_size,
                                            umq_page_size,
                                            &srv_ctx->cb_queue_vma);
         if (result != VK_SUCCESS)
            goto err_destroy_cbq_bo;

         result = pvr_srv_winsys_vma_map(srv_ctx->cb_queue_vma,
                                         srv_ctx->cb_queue_bo,
                                         0U,
                                         umq_page_size,
                                         &cbq_addr);
         if (result != VK_SUCCESS)
            goto err_free_cbq_vma;

         result = pvr_srv_winsys_buffer_map(srv_ctx->cb_queue_bo, NULL);
         if (result != VK_SUCCESS)
            goto err_unmap_cbq_vma;

         memset(srv_ctx->cb_queue_bo->map, 0, umq_page_size);
         srv_ctx->cb_queue_va = cbq_addr.addr;
      }

      uint64_t reset_status_addr = create_info->reset_status_addr;
      if (reset_status_addr == 0ULL && srv_ctx->cb_queue_va)
         reset_status_addr = srv_ctx->cb_queue_va + 0x400ULL;

      result = pvr_srv_rgx_create_compute_context(
         ws->render_fd,
         srv_ws->abi,
         pvr_srv_from_winsys_priority(create_info->priority),
         0U,
         NULL,
         srv_ws->server_memctx_data,
         sizeof(volcanic_ctx_data),
         volcanic_ctx_data,
         0U,
         RGX_CONTEXT_FLAG_DISABLESLR,
         reset_status_addr,
         UINT_MAX,
         &srv_ctx->handle);
      if (result != VK_SUCCESS)
         goto err_unmap_cbq_bo;
   } else {
      assert(dev_info->ident.arch == PVR_DEVICE_ARCH_ROGUE);
      const struct pvr_rogue_winsys_compute_ctx_static_state *rogue_state =
         &create_info->static_state.rogue;
      struct rogue_fwif_static_computecontext_state static_state = {
         .ctx_switch_regs = {
            .cdm_context_pds0 = rogue_state->cdm_ctx_store_pds0,
            .cdm_context_pds0_b = rogue_state->cdm_ctx_store_pds0_b,
            .cdm_context_pds1 = rogue_state->cdm_ctx_store_pds1,
            .cdm_terminate_pds = rogue_state->cdm_ctx_terminate_pds,
            .cdm_terminate_pds1 = rogue_state->cdm_ctx_terminate_pds1,
            .cdm_resume_pds0 = rogue_state->cdm_ctx_resume_pds0,
            .cdm_resume_pds0_b = rogue_state->cdm_ctx_resume_pds0_b,
         },
      };
      struct rogue_fwif_rf_cmd reset_cmd = { 0 };

      /* TODO: Add support for reset framework. Currently we subtract
       * reset_cmd.regs size from reset_cmd size to only pass empty flags field.
       */
      result = pvr_srv_rgx_create_compute_context(
         ws->render_fd,
         srv_ws->abi,
         pvr_srv_from_winsys_priority(create_info->priority),
         sizeof(reset_cmd) - sizeof(reset_cmd.regs),
         (uint8_t *)&reset_cmd,
         srv_ws->server_memctx_data,
         sizeof(static_state),
         (uint8_t *)&static_state,
         0U,
         RGX_CONTEXT_FLAG_DISABLESLR,
         0U,
         UINT_MAX,
         &srv_ctx->handle);
   }
   if (result != VK_SUCCESS)
      goto err_close_timeline;

   srv_ctx->base.ws = ws;

   *ctx_out = &srv_ctx->base;

   return VK_SUCCESS;

err_unmap_cbq_bo:
   if (srv_ctx->cb_queue_bo && srv_ctx->cb_queue_bo->map)
      pvr_srv_winsys_buffer_unmap(srv_ctx->cb_queue_bo, false);
err_unmap_cbq_vma:
   if (srv_ctx->cb_queue_vma && srv_ctx->cb_queue_vma->bo)
      pvr_srv_winsys_vma_unmap(srv_ctx->cb_queue_vma);
err_free_cbq_vma:
   if (srv_ctx->cb_queue_vma)
      pvr_srv_winsys_heap_free(srv_ctx->cb_queue_vma);
err_destroy_cbq_bo:
   if (srv_ctx->cb_queue_bo)
      pvr_srv_winsys_buffer_destroy(srv_ctx->cb_queue_bo);
err_close_timeline:
   if (srv_ctx->cb_queue_slot)
      vk_free(ws->alloc, srv_ctx->cb_queue_slot);
   close(srv_ctx->timeline);

err_free_srv_ctx:
   vk_free(ws->alloc, srv_ctx);

   return result;
}

static void
pvr_srv_umq_slot_destroy(struct pvr_srv_umq_slot *slot,
                         const VkAllocationCallbacks *alloc)
{
   if (slot->sync_fd >= 0)
      close(slot->sync_fd);
   if (slot->bo && slot->bo->map)
      pvr_srv_winsys_buffer_unmap(slot->bo, false);
   if (slot->vma && slot->vma->bo)
      pvr_srv_winsys_vma_unmap(slot->vma);
   if (slot->vma)
      pvr_srv_winsys_heap_free(slot->vma);
   if (slot->bo)
      pvr_srv_winsys_buffer_destroy(slot->bo);
   vk_free(alloc, slot);
}

void pvr_srv_umq_slot_destroy_unquiesced(struct pvr_srv_umq_slot *slot,
                                         struct pvr_winsys *ws)
{
   if (slot->sync_fd >= 0)
      close(slot->sync_fd);
   pvr_srv_winsys_bo_free_unquiesced_host(ws,
                                          slot->bo,
                                          slot->vma,
                                          slot->bo && slot->bo->map);
   vk_free(ws->alloc, slot);
}

static void
pvr_srv_umq_slot_release_idle(struct pvr_srv_winsys *srv_ws,
                              struct pvr_srv_winsys_compute_ctx *srv_ctx,
                              struct pvr_srv_umq_slot *slot)
{
   if (slot->sync_fd >= 0) {
      close(slot->sync_fd);
      slot->sync_fd = -1;
   }

   /* Mixed render/compute submissions can retire a burst of slots at
    * the next frame boundary. Keep up to 64 KiB of idle pages per context
    * (at least the original four) instead of rebuilding their PMRs and
    * mappings on each burst. Only completed or unused slots reach here.
    */
   const uint64_t page_size = MAX2(srv_ws->base.page_size, 4096U);
   const unsigned idle_limit = MAX2(4U, (64U * 1024U) / page_size);
   if (srv_ctx->umq_idle_count < idle_limit) {
      list_addtail(&slot->link, &srv_ctx->umq_idle_slots);
      srv_ctx->umq_idle_count++;
   } else {
      pvr_srv_umq_slot_destroy(slot, srv_ws->base.alloc);
   }
}

static VkResult
pvr_srv_umq_slot_acquire(struct pvr_srv_winsys *srv_ws,
                         struct pvr_srv_winsys_compute_ctx *srv_ctx,
                         struct pvr_srv_umq_slot **slot_out)
{
   list_for_each_entry_safe (struct pvr_srv_umq_slot,
                             slot,
                             &srv_ctx->umq_inflight_slots,
                             link) {
      if (slot->sync_fd >= 0) {
         int poll_ret = pvr_sync_fd_poll_ready(slot->sync_fd);
         if (poll_ret <= 0) {
            if (poll_ret == 0)
               break;
            list_del(&slot->link);
            list_addtail(&slot->link, &srv_ctx->umq_pinned_slots);
            srv_ctx->umq_lost = true;
            mesa_loge("compute kick: fence of an earlier job failed");
            return vk_error(NULL, VK_ERROR_DEVICE_LOST);
         }
         close(slot->sync_fd);
         slot->sync_fd = -1;
      }

      list_del(&slot->link);
      pvr_srv_umq_slot_release_idle(srv_ws, srv_ctx, slot);
   }

   struct pvr_srv_umq_slot *chosen = NULL;
   if (!list_is_empty(&srv_ctx->umq_idle_slots)) {
      chosen = list_first_entry(&srv_ctx->umq_idle_slots,
                                struct pvr_srv_umq_slot,
                                link);
      list_del(&chosen->link);
      srv_ctx->umq_idle_count--;
   } else {
      chosen = vk_zalloc(srv_ws->base.alloc,
                         sizeof(*chosen),
                         8U,
                         VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (!chosen)
         return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

      chosen->sync_fd = -1;

      const uint64_t umq_page_size = MAX2(srv_ws->base.page_size, 4096U);

      VkResult result = pvr_srv_winsys_buffer_create(
         &srv_ws->base,
         umq_page_size,
         umq_page_size,
         PVR_WINSYS_BO_TYPE_GPU,
         PVR_WINSYS_BO_FLAG_CPU_ACCESS | PVR_WINSYS_BO_FLAG_GPU_UNCACHED,
         &chosen->bo);
      if (result != VK_SUCCESS) {
         pvr_srv_umq_slot_destroy(chosen, srv_ws->base.alloc);
         return result;
      }

      result = pvr_srv_winsys_heap_alloc(&srv_ws->general_heap.base,
                                         umq_page_size,
                                         umq_page_size,
                                         &chosen->vma);
      if (result != VK_SUCCESS) {
         pvr_srv_umq_slot_destroy(chosen, srv_ws->base.alloc);
         return result;
      }

      pvr_dev_addr_t slot_addr = PVR_DEV_ADDR_INVALID;
      result = pvr_srv_winsys_vma_map(chosen->vma,
                                      chosen->bo,
                                      0U,
                                      umq_page_size,
                                      &slot_addr);
      if (result != VK_SUCCESS) {
         pvr_srv_umq_slot_destroy(chosen, srv_ws->base.alloc);
         return result;
      }

      result = pvr_srv_winsys_buffer_map(chosen->bo, NULL);
      if (result != VK_SUCCESS) {
         pvr_srv_umq_slot_destroy(chosen, srv_ws->base.alloc);
         return result;
      }

      memset(chosen->bo->map, 0, umq_page_size);
      chosen->va = slot_addr.addr;
   }

   *slot_out = chosen;
   return VK_SUCCESS;
}

void pvr_srv_winsys_compute_ctx_destroy(struct pvr_winsys_compute_ctx *ctx)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ctx->ws);
   struct pvr_srv_winsys_compute_ctx *srv_ctx =
      to_pvr_srv_winsys_compute_ctx(ctx);

   VkResult destroy_res =
      pvr_srv_rgx_destroy_compute_context(srv_ws->base.render_fd, srv_ctx->handle);
   if (destroy_res != VK_SUCCESS)
      srv_ws->base.compute_teardown_unquiesced = true;

   list_for_each_entry_safe (struct pvr_srv_umq_slot,
                             slot,
                             &srv_ctx->umq_inflight_slots,
                             link) {
      const bool quiesced = !srv_ws->base.compute_teardown_unquiesced &&
                            ((destroy_res == VK_SUCCESS) ||
                             (slot->sync_fd >= 0 &&
                              pvr_sync_fd_poll_ready(slot->sync_fd) > 0));
      list_del(&slot->link);
      if (quiesced) {
         pvr_srv_umq_slot_destroy(slot, srv_ws->base.alloc);
      } else {
         if (slot->sync_fd >= 0) {
            close(slot->sync_fd);
            slot->sync_fd = -1;
         }
         srv_ws->base.compute_teardown_unquiesced = true;
         list_addtail(&slot->link, &srv_ws->retained_umq_slots);
      }
   }
   list_for_each_entry_safe (struct pvr_srv_umq_slot,
                             slot,
                             &srv_ctx->umq_pinned_slots,
                             link) {
      const bool quiesced = !srv_ws->base.compute_teardown_unquiesced &&
                            ((destroy_res == VK_SUCCESS) ||
                             (slot->sync_fd >= 0 &&
                              pvr_sync_fd_poll_ready(slot->sync_fd) > 0));
      list_del(&slot->link);
      if (quiesced) {
         pvr_srv_umq_slot_destroy(slot, srv_ws->base.alloc);
      } else {
         if (slot->sync_fd >= 0) {
            close(slot->sync_fd);
            slot->sync_fd = -1;
         }
         srv_ws->base.compute_teardown_unquiesced = true;
         list_addtail(&slot->link, &srv_ws->retained_umq_slots);
      }
   }
   list_for_each_entry_safe (struct pvr_srv_umq_slot,
                             slot,
                             &srv_ctx->umq_idle_slots,
                             link) {
      list_del(&slot->link);
      if (srv_ws->base.compute_teardown_unquiesced) {
         if (slot->sync_fd >= 0) {
            close(slot->sync_fd);
            slot->sync_fd = -1;
         }
         list_addtail(&slot->link, &srv_ws->retained_umq_slots);
      } else {
         pvr_srv_umq_slot_destroy(slot, srv_ws->base.alloc);
      }
   }
   if (!srv_ws->base.compute_teardown_unquiesced && destroy_res == VK_SUCCESS) {
      if (srv_ctx->cb_queue_bo && srv_ctx->cb_queue_bo->map)
         pvr_srv_winsys_buffer_unmap(srv_ctx->cb_queue_bo, false);
      if (srv_ctx->cb_queue_vma && srv_ctx->cb_queue_vma->bo)
         pvr_srv_winsys_vma_unmap(srv_ctx->cb_queue_vma);
      if (srv_ctx->cb_queue_vma)
         pvr_srv_winsys_heap_free(srv_ctx->cb_queue_vma);
      if (srv_ctx->cb_queue_bo)
         pvr_srv_winsys_buffer_destroy(srv_ctx->cb_queue_bo);
      if (srv_ctx->cb_queue_slot)
         vk_free(srv_ws->base.alloc, srv_ctx->cb_queue_slot);
   } else if (srv_ctx->cb_queue_slot) {
      srv_ws->base.compute_teardown_unquiesced = true;
      srv_ctx->cb_queue_slot->bo = srv_ctx->cb_queue_bo;
      srv_ctx->cb_queue_slot->vma = srv_ctx->cb_queue_vma;
      srv_ctx->cb_queue_slot->va = srv_ctx->cb_queue_va;
      list_addtail(&srv_ctx->cb_queue_slot->link, &srv_ws->retained_umq_slots);
   }
   close(srv_ctx->timeline);
   vk_free(srv_ws->base.alloc, srv_ctx);
}

VkResult pvr_volcanic_srv_winsys_compute_submit(
   const struct pvr_winsys_compute_ctx *ctx,
   const struct pvr_winsys_compute_submit_info *submit_info,
   const struct pvr_device_info *dev_info,
   struct vk_sync *signal_sync)
{
   struct pvr_srv_winsys_compute_ctx *srv_ctx =
      (struct pvr_srv_winsys_compute_ctx *)to_pvr_srv_winsys_compute_ctx(ctx);
   const struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ctx->ws);
   const uint8_t *stream = submit_info->fw_stream;
   const enum pvr_volcanic_srv_cdm_layout layout =
      pvr_volcanic_srv_get_cdm_layout(srv_ws->abi,
                                      dev_info,
                                      srv_ws->ddk26_release_cdm_v2);
   struct pvr_volcanic_fwif_cmd_cdm cmd;
   struct pvr_volcanic_fwif_cmd_cdm_ddk25 ddk25_cmd;
   struct pvr_volcanic_csf4_fwif_cmd_cdm csf4_cmd;
   struct pvr_volcanic_csf4_fwif_cmd_cdm_v2 csf4_cmd_v2;
   uint64_t border_color_table = 0;
   uint64_t cdm_ctrl_stream_base = 0;
   uint64_t cdm_context_state_base = 0;
   uint32_t cdm_resume_pds1 = 0;
   uint32_t cdm_item = 0;
   uint32_t compute_cluster = 0;
   uint32_t off = 8U; /* Skip 64-bit KMD_STREAM_HDR. */
   const uint8_t *cmd_ptr;
   uint32_t cmd_sz;
   int fence = -1;
   VkResult result;

   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cdm_regs) == 56);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cmd_cdm) == 120);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_fwif_cmd_cdm_ddk25) == 120);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_csf4_fwif_cdm_regs) == 72);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_csf4_fwif_cmd_cdm) == 136);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_csf4_fwif_cdm_regs_v2) == 80);
   STATIC_ASSERT(sizeof(struct pvr_volcanic_csf4_fwif_cmd_cdm_v2) == 144);

   if (layout == PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED)
      return vk_error(NULL, VK_ERROR_INCOMPATIBLE_DRIVER);

   assert(submit_info->fw_stream_len >= 36U);

   /* CR_TPU_BORDER_COLOUR_TABLE_CDM is already packed in dwords.
    * Unlike the raw YUV address, pass it through on every command layout.
    */
   memcpy(&border_color_table, stream + off, sizeof(uint64_t));
   off += sizeof(uint64_t);
   memcpy(&cdm_ctrl_stream_base, stream + off, sizeof(uint64_t));
   off += sizeof(uint64_t);
   memcpy(&cdm_context_state_base, stream + off, sizeof(uint64_t));
   off += sizeof(uint64_t);
   memcpy(&cdm_resume_pds1, stream + off, sizeof(uint32_t));
   off += sizeof(uint32_t);

   if (PVR_HAS_FEATURE(dev_info, compute_morton_capable) &&
       off + sizeof(uint32_t) <= submit_info->fw_stream_len) {
      memcpy(&cdm_item, stream + off, sizeof(uint32_t));
      off += sizeof(uint32_t);
   }

   if (PVR_HAS_FEATURE(dev_info, cluster_grouping) &&
       off + sizeof(uint32_t) <= submit_info->fw_stream_len) {
      memcpy(&compute_cluster, stream + off, sizeof(uint32_t));
      off += sizeof(uint32_t);
   }

   const uint64_t yuv_csc_va =
      srv_ws->general_heap.base.static_data_carveout_addr.addr +
      FWIF_GENERAL_HEAP_YUV_CSC_OFFSET_BYTES;

   struct pvr_srv_umq_slot *umq_slot = NULL;
   if (layout == PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4 ||
       layout == PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4_V2) {
      if (srv_ctx->umq_lost)
         return vk_error(NULL, VK_ERROR_DEVICE_LOST);

      /* Give each in-flight UMQ kick its own control page so queued kicks do
       * not block on prior kicks (including external pending sync-file waits).
       */
      result = pvr_srv_umq_slot_acquire((struct pvr_srv_winsys *)srv_ws,
                                        srv_ctx,
                                        &umq_slot);
      if (result != VK_SUCCESS)
         return result;

      for (unsigned slot = 0U; slot < 4U; slot++) {
         uint64_t *cbq_slot =
            (uint64_t *)((uint8_t *)umq_slot->bo->map + slot * 0x80U);
         cbq_slot[0] = UINT64_MAX;
         cbq_slot[1] = 0ULL;
      }
      uint32_t *rr_init = (uint32_t *)((uint8_t *)umq_slot->bo->map + 0x400);
      rr_init[0] = 0U;
      rr_init[1] = 0U;
      memset((uint8_t *)umq_slot->bo->map + 0x800, 0, 0x800U);

      const uint32_t csf4_flags =
         0x100U | (submit_info->flags.prevent_all_overlap ? BITFIELD_BIT(1) : 0U);
      const uint64_t ctx_state_va = cdm_context_state_base & ~UINT64_C(0x7f);

      if (layout == PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4_V2) {
         memset(&csf4_cmd_v2, 0, sizeof(csf4_cmd_v2));
         csf4_cmd_v2.frame_num = submit_info->frame_num;
         csf4_cmd_v2.regs.tpu_border_colour_table = border_color_table;
         csf4_cmd_v2.regs.tpu_yuv_csc_coeff = yuv_csc_va >> 2;
         csf4_cmd_v2.regs.cdm_cb_queue = umq_slot->va;
         csf4_cmd_v2.regs.reserved_20 = 0ULL;
         csf4_cmd_v2.regs.cdm_cb_base = cdm_ctrl_stream_base;
         csf4_cmd_v2.regs.cdm_cb = 0xffffffffU;
         csf4_cmd_v2.regs.pad_34 = 0U;
         csf4_cmd_v2.regs.cdm_stack_state = umq_slot->va + 0x800ULL;
         csf4_cmd_v2.regs.cdm_resume_pds1 = (uint64_t)cdm_resume_pds1;
         csf4_cmd_v2.regs.cdm_context_state_base_addr = ctx_state_va;
         csf4_cmd_v2.regs.cdm_item = 0U;
         csf4_cmd_v2.regs.compute_cluster = 0U;
         csf4_cmd_v2.flags = csf4_flags;

         cmd_ptr = (const uint8_t *)&csf4_cmd_v2;
         cmd_sz = sizeof(csf4_cmd_v2);
      } else {
         memset(&csf4_cmd, 0, sizeof(csf4_cmd));
         csf4_cmd.frame_num = submit_info->frame_num;
         csf4_cmd.regs.tpu_border_colour_table = border_color_table;
         csf4_cmd.regs.tpu_yuv_csc_coeff = yuv_csc_va >> 2;
         csf4_cmd.regs.cdm_cb_queue = umq_slot->va;
         csf4_cmd.regs.cdm_cb_base = cdm_ctrl_stream_base;
         csf4_cmd.regs.cdm_cb = 0xffffffffU;
         csf4_cmd.regs.pad_2c = 0U;
         csf4_cmd.regs.cdm_stack_state = umq_slot->va + 0x800ULL;
         csf4_cmd.regs.cdm_resume_pds1 = (uint64_t)cdm_resume_pds1;
         csf4_cmd.regs.cdm_context_state_base_addr = ctx_state_va;
         csf4_cmd.regs.cdm_item = 0U;
         csf4_cmd.regs.compute_cluster = 0U;
         csf4_cmd.flags = csf4_flags;

         cmd_ptr = (const uint8_t *)&csf4_cmd;
         cmd_sz = sizeof(csf4_cmd);
      }
      pvr_cpu_to_device_barrier();
   } else if (layout == PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF5_DDK25) {
      const struct pvr_volcanic_cdm_ddk25_info info = {
         .frame_num = submit_info->frame_num,
         .border_colour_table = border_color_table,
         .yuv_csc_coeff_addr = yuv_csc_va,
         .ctrl_stream_addr = cdm_ctrl_stream_base,
         .context_state_addr =
            cdm_context_state_base
               ? cdm_context_state_base +
                    PVR_WINSYS_VOLCANIC_CDM_CSWITCH_UPPER_OFFSET
               : 0ULL,
         .snapshot_buffer_addr = cdm_context_state_base,
         .shared_dwords = submit_info->volcanic_shared_dwords,
         .prevent_all_overlap = submit_info->flags.prevent_all_overlap,
      };

      if (!pvr_volcanic_cdm_ddk25_build(&info, &ddk25_cmd))
         return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);

      cmd_ptr = (const uint8_t *)&ddk25_cmd;
      cmd_sz = sizeof(ddk25_cmd);
   } else {
      assert(layout == PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF5_DDK26);

      memset(&cmd, 0, sizeof(cmd));
      cmd.frame_num = submit_info->frame_num;
      cmd.regs.tpu_border_colour_table = border_color_table;
      cmd.regs.tpu_tag_cdm_ctrl = 0x2000000020ULL;
      cmd.regs.cdm_ctrl_stream_base = cdm_ctrl_stream_base;
      cmd.regs.cdm_context_state_base_addr = cdm_context_state_base;
      cmd.regs.cdm_cb_queue =
         cdm_context_state_base
            ? (cdm_context_state_base +
               PVR_WINSYS_VOLCANIC_CDM_CSWITCH_UPPER_OFFSET)
            : 0ULL;
      cmd.regs.cdm_resume_pds1 = cdm_resume_pds1;
      cmd.regs.cdm_item = cdm_item;
      cmd.flags = BITFIELD_BIT(4) |
                  (submit_info->flags.prevent_all_overlap ? BITFIELD_BIT(1) : 0U);

      cmd_ptr = (const uint8_t *)&cmd;
      cmd_sz = sizeof(cmd);
   }

   const int in_fd = pvr_srv_borrow_queue_wait_fd(submit_info->wait);
   const uint64_t retry_deadline = pvr_srv_kick_retry_deadline_ns();
   do {
      result = pvr_srv_rgx_kick_cdm(srv_ws->base.render_fd,
                                    srv_ws->abi,
                                    srv_ctx->handle,
                                    in_fd,
                                    srv_ctx->timeline,
                                    "freepvr-cdm",
                                    cmd_sz,
                                    cmd_ptr,
                                    submit_info->job_num,
                                    &fence);
      if (result == VK_NOT_READY) {
         if (pvr_winsys_is_device_lost(&srv_ws->base) ||
             (retry_deadline != UINT64_MAX &&
              (uint64_t)os_time_get_nano() >= retry_deadline)) {
            mesa_loge("compute kick: gave up, the kernel still wants a retry");
            result = vk_error(NULL, VK_ERROR_DEVICE_LOST);
            break;
         }
         pvr_srv_wait_kick_retry(srv_ws);
      }
   } while (result == VK_NOT_READY);

   if (result != VK_SUCCESS) {
      if (umq_slot)
         pvr_srv_umq_slot_release_idle((struct pvr_srv_winsys *)srv_ws,
                                       srv_ctx,
                                       umq_slot);
      return result;
   }

   if ((umq_slot || signal_sync) && fence < 0) {
      if (umq_slot) {
         list_addtail(&umq_slot->link, &srv_ctx->umq_pinned_slots);
         srv_ctx->umq_lost = true;
      }
      mesa_loge("compute kick: accepted without a fence");
      return vk_error(NULL, VK_ERROR_DEVICE_LOST);
   }

   if (umq_slot) {
      if (!signal_sync) {
         umq_slot->sync_fd = fence;
         fence = -1;
         list_addtail(&umq_slot->link, &srv_ctx->umq_inflight_slots);
      } else {
         int tracked_fd = os_dupfd_cloexec(fence);
         if (tracked_fd >= 0) {
            umq_slot->sync_fd = tracked_fd;
            list_addtail(&umq_slot->link, &srv_ctx->umq_inflight_slots);
         } else {
            mesa_loge("compute kick: can't duplicate the fence: %s",
                      strerror(errno));
            /* Do not block the caller after kick acceptance; pin the slot and
             * retain ownership of the completion fence without returning it.
             */
            umq_slot->sync_fd = fence;
            fence = -1;
            list_addtail(&umq_slot->link, &srv_ctx->umq_pinned_slots);
            srv_ctx->umq_lost = true;
            return vk_error(NULL, VK_ERROR_DEVICE_LOST);
         }
      }
   }

   if (signal_sync) {
      pvr_srv_set_sync_payload(to_srv_sync(signal_sync), fence);
   } else if (fence >= 0) {
      close(fence);
   }

   return VK_SUCCESS;
}
