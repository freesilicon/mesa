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
#include <stdbool.h>
#include <stdint.h>
#include <unistd.h>
#include <xf86drm.h>

#include "c11/threads.h"
#include "hwdef/rogue_hw_utils.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_physical_device.h"
#include "pvr_srv.h"
#include "pvr_srv_bo.h"
#include "pvr_srv_bridge.h"
#include "pvr_srv_job_common.h"
#include "pvr_srv_job_compute.h"
#include "pvr_srv_job_render.h"
#include "pvr_srv_job_transfer.h"
#include "pvr_srv_public.h"
#include "pvr_srv_sync.h"
#include "pvr_srv_sync_prim.h"
#include "pvr_srv_job_null.h"
#include "pvr_types.h"
#include "pvr_winsys.h"
#include "pvr_winsys_helper.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "vk_log.h"
#include "vk_sync.h"
#include "vk_sync_timeline.h"

static once_flag pvr_srv_max_timeout_once = ONCE_FLAG_INIT;
static uint64_t pvr_srv_max_timeout_ns = 0;

static void pvr_srv_init_max_timeout_ms(void)
{
   int64_t val = debug_get_num_option("MESA_VK_MAX_TIMEOUT", 0);
   uint64_t ns = UINT64_MAX;
   if (val > 0 && (uint64_t)val <= UINT64_MAX / 1000000ULL)
      ns = (uint64_t)val * 1000000ULL;
   p_atomic_set(&pvr_srv_max_timeout_ns, ns);
}

uint64_t pvr_srv_kick_retry_deadline_ns(void)
{
   uint64_t timeout_ns = p_atomic_read(&pvr_srv_max_timeout_ns);
   if (unlikely(timeout_ns == 0)) {
      call_once(&pvr_srv_max_timeout_once, pvr_srv_init_max_timeout_ms);
      timeout_ns = p_atomic_read(&pvr_srv_max_timeout_ns);
   }

   if (likely(timeout_ns == UINT64_MAX))
      return UINT64_MAX;

   return (uint64_t)os_time_get_absolute_timeout(timeout_ns);
}

/* carveout_size can be 0 when no carveout is needed. carveout_address must
 * be 0 if carveout_size is 0.
 */
static VkResult pvr_winsys_heap_init(
   struct pvr_winsys *const ws,
   pvr_dev_addr_t base_address,
   uint64_t size,
   pvr_dev_addr_t carveout_address,
   uint64_t carveout_size,
   uint64_t um_carveout_size,
   uint32_t log2_page_size,
   const struct pvr_winsys_static_data_offsets *const static_data_offsets,
   struct pvr_winsys_heap *const heap)
{
   const bool carveout_area_bottom_of_heap = carveout_address.addr ==
                                             base_address.addr;
   const pvr_dev_addr_t vma_heap_begin_addr =
      carveout_area_bottom_of_heap
         ? PVR_DEV_ADDR_OFFSET(base_address, carveout_size)
         : base_address;
   const uint64_t vma_heap_size = size - carveout_size;

   assert(base_address.addr);
   assert(carveout_size <= size);
   assert(um_carveout_size <= carveout_size);

   /* As per the static_data_carveout_base powervr-km uapi documentation the
    * carveout region can only be at the beginning of the heap or at the end.
    * carveout_address is 0 if there is no carveout region.
    * pvrsrv-km doesn't explicitly provide this info and it's assumed that it's
    * always at the beginning.
    */
   assert(carveout_area_bottom_of_heap ||
          carveout_address.addr + carveout_size == base_address.addr + size ||
          (!carveout_address.addr && !carveout_size));

   heap->ws = ws;
   heap->base_addr = base_address;
   heap->static_data_carveout_addr = carveout_address;

   heap->size = size;
   heap->static_data_carveout_size = um_carveout_size;

   heap->page_size = 1 << log2_page_size;
   heap->log2_page_size = log2_page_size;

   uint64_t vma_start = vma_heap_begin_addr.addr;
   uint64_t vma_size = vma_heap_size;
   if (to_pvr_srv_winsys(ws)->abi->is_ddk25_plus && carveout_size > 0 &&
       carveout_area_bottom_of_heap) {
      /* DDK 25.3+ pvrsrvkm shares L2 page-table entry refcounts (512 max per
       * 4 KiB PT) with pre-reserved carveout entries, so starting dynamic VMA
       * allocations on the next PT boundary prevents
       * PVR_SRV_ERROR_MMU_FAILED_TO_ALLOCATE_PAGETABLES (42) when PT0 fills.
       */
      const uint64_t pt_span = 1ULL << (log2_page_size + 9U);
      const uint64_t aligned_start = ALIGN_POT(vma_start, pt_span);
      const uint64_t pad = aligned_start - vma_start;
      if (pad < vma_size) {
         vma_start = aligned_start;
         vma_size -= pad;
      }
   }

   util_vma_heap_init(&heap->vma_heap, vma_start, vma_size);

   heap->vma_heap.alloc_high = false;

   /* It's expected that the heap destroy function to be the last thing that's
    * called, so we start the ref_count at 0.
    */
   p_atomic_set(&heap->ref_count, 0);

   if (pthread_mutex_init(&heap->lock, NULL))
      return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);

   heap->static_data_offsets = *static_data_offsets;

   return VK_SUCCESS;
}

/**
 * Maximum PB free list size supported by RGX and Services.
 *
 * Maximum PB free list size must ensure that no PM address space can be fully
 * used, because if the full address space was used it would wrap and corrupt
 * itself. Since there are two freelists (local is always minimum sized) this
 * can be described as following three conditions being met:
 *
 *  Minimum PB + Maximum PB < ALIST PM address space size (16GB)
 *  Minimum PB + Maximum PB < TE PM address space size (16GB) / NUM_TE_PIPES
 *  Minimum PB + Maximum PB < VCE PM address space size (16GB) / NUM_VCE_PIPES
 *
 * Since the max of NUM_TE_PIPES and NUM_VCE_PIPES is 4, we have a hard limit
 * of 4GB minus the Minimum PB. For convenience we take the smaller power-of-2
 * value of 2GB. This is far more than any normal application would request
 * or use.
 */
#define PVR_SRV_FREE_LIST_MAX_SIZE (2ULL * 1024ULL * 1024ULL * 1024ULL)

static VkResult pvr_srv_heap_init(
   struct pvr_srv_winsys *srv_ws,
   struct pvr_srv_winsys_heap *srv_heap,
   uint32_t heap_idx,
   const struct pvr_winsys_static_data_offsets *const static_data_offsets)
{
   pvr_dev_addr_t base_address;
   uint32_t log2_page_size;
   uint64_t carveout_size;
   VkResult result;
   uint64_t size;

   result = pvr_srv_get_heap_details(srv_ws->base.render_fd,
                                     srv_ws->abi,
                                     heap_idx,
                                     0,
                                     NULL,
                                     &base_address,
                                     &size,
                                     &carveout_size,
                                     &log2_page_size);
   if (result != VK_SUCCESS)
      return result;

   /* pvrsrvkm reports the combined UM + KM reserved region length at the
    * bottom of the heap (for example General = 64 KiB UM + 64 KiB KM secure
    * queue, USC = 64 KiB UM + 2 MiB KM TQ shaders). Keep the full reserved
    * range excluded from the dynamic VMA allocator, but expose only the
    * initial UM granularity slice for static_data_carveout_size so userspace
    * never double-reserves KM-owned pages already mapped in DevmemIntHeapCreate
    * (which would inflate MMU page-table entry refcounts).
    */
   const uint64_t um_carveout_size =
      pvr_srv_heap_um_carveout_size(carveout_size);

   result = pvr_winsys_heap_init(&srv_ws->base,
                                 base_address,
                                 size,
                                 base_address,
                                 carveout_size,
                                 um_carveout_size,
                                 log2_page_size,
                                 static_data_offsets,
                                 &srv_heap->base);
   if (result != VK_SUCCESS)
      return result;

   assert(srv_heap->base.page_size > 0U &&
          srv_heap->base.page_size <= srv_ws->base.page_size);
   assert((srv_ws->base.page_size % srv_heap->base.page_size) == 0U);
   if (!srv_ws->abi->is_ddk25_plus) {
      assert(srv_heap->base.page_size == srv_ws->base.page_size);
      assert(srv_heap->base.log2_page_size == srv_ws->base.log2_page_size);
   }
   assert(carveout_size % PVR_SRV_CARVEOUT_SIZE_GRANULARITY == 0);
   assert(srv_heap->base.static_data_carveout_size %
             PVR_SRV_CARVEOUT_SIZE_GRANULARITY ==
          0);

   /* Create server-side counterpart of Device Memory heap */
   result = pvr_srv_int_heap_create(srv_ws->base.render_fd,
                                    srv_ws->abi,
                                    heap_idx,
                                    srv_heap->base.base_addr,
                                    srv_heap->base.size,
                                    srv_heap->base.log2_page_size,
                                    srv_ws->server_memctx,
                                    &srv_heap->server_heap);
   if (result != VK_SUCCESS) {
      pvr_winsys_helper_winsys_heap_finish(&srv_heap->base);
      return result;
   }

   return VK_SUCCESS;
}

static bool pvr_srv_heap_finish(struct pvr_srv_winsys *srv_ws,
                                struct pvr_srv_winsys_heap *srv_heap)
{
   if (!pvr_winsys_helper_winsys_heap_finish(&srv_heap->base))
      return false;

   pvr_srv_int_heap_destroy(srv_ws->base.render_fd,
                            srv_ws->abi,
                            srv_heap->server_heap);

   return true;
}

static VkResult pvr_srv_memctx_init(struct pvr_srv_winsys *srv_ws)
{
   const struct pvr_winsys_static_data_offsets
      general_heap_static_data_offsets = {
         .yuv_csc = FWIF_GENERAL_HEAP_YUV_CSC_OFFSET_BYTES,
      };
   const struct pvr_winsys_static_data_offsets pds_heap_static_data_offsets = {
      .eot = FWIF_PDS_HEAP_EOT_OFFSET_BYTES,
      .vdm_sync = FWIF_PDS_HEAP_VDM_SYNC_OFFSET_BYTES,
   };
   const struct pvr_winsys_static_data_offsets usc_heap_static_data_offsets = {
      .vdm_sync = FWIF_USC_HEAP_VDM_SYNC_OFFSET_BYTES,
   };
   const struct pvr_winsys_static_data_offsets no_static_data_offsets = { 0 };

   char heap_name[PVR_SRV_DEVMEM_HEAPNAME_MAXLENGTH];
   int pmmeta_protect_heap_idx = -1;
   int texture_state_heap_idx = -1;
   int pds_indirect_heap_idx = -1;
   int transfer_3d_heap_idx = -1;
   int fbcdc_large_heap_idx = -1;
   int vis_test_heap_idx = -1;
   int general_heap_idx = -1;
   int rgn_hdr_heap_idx = -1;
   int vdm_dce_heap_idx = -1;
   int pm_only_heap_idx = -1;
   int fbcdc_heap_idx = -1;
   int pds_heap_idx = -1;
   int usc_heap_idx = -1;
   uint32_t heap_count;
   VkResult result;

   result = pvr_srv_int_ctx_create(srv_ws->base.render_fd,
                                   srv_ws->abi,
                                   &srv_ws->server_memctx,
                                   &srv_ws->server_memctx_data);
   if (result != VK_SUCCESS)
      return result;

   os_get_page_size(&srv_ws->base.page_size);
   srv_ws->base.log2_page_size = util_logbase2(srv_ws->base.page_size);

   result = pvr_srv_get_heap_count(srv_ws->base.render_fd,
                                   srv_ws->abi,
                                   &heap_count);
   if (result != VK_SUCCESS)
      goto err_pvr_srv_int_ctx_destroy;

   assert(heap_count > 0);

   for (uint32_t i = 0; i < heap_count; i++) {
      result = pvr_srv_get_heap_details(srv_ws->base.render_fd,
                                        srv_ws->abi,
                                        i,
                                        sizeof(heap_name),
                                        heap_name,
                                        NULL,
                                        NULL,
                                        NULL,
                                        NULL);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_int_ctx_destroy;

#define pvr_srv_heap_needs_init(heap_index, name1, name2) \
   ((heap_index) == -1 &&                                 \
       strncmp((name1),                                   \
               (name2),                                   \
               sizeof((name2))) == 0)

      if (pvr_srv_heap_needs_init(general_heap_idx, heap_name,
                                  PVR_SRV_GENERAL_HEAP_IDENT)) {
         general_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(pds_heap_idx, heap_name,
                                         PVR_SRV_PDSCODEDATA_HEAP_IDENT)) {
         pds_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(rgn_hdr_heap_idx, heap_name,
                                         PVR_SRV_RGNHDR_BRN_63142_HEAP_IDENT)) {
         rgn_hdr_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(transfer_3d_heap_idx, heap_name,
                                         PVR_SRV_TRANSFER_3D_HEAP_IDENT)) {
         transfer_3d_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(usc_heap_idx, heap_name,
                                         PVR_SRV_USCCODE_HEAP_IDENT)) {
         usc_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(vis_test_heap_idx, heap_name,
                                         PVR_SRV_VISIBILITY_TEST_HEAP_IDENT)) {
         vis_test_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(pds_indirect_heap_idx, heap_name,
                                         PVR_SRV_PDS_INDIRECT_HEAP_IDENT)) {
         pds_indirect_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(vdm_dce_heap_idx, heap_name,
                                         PVR_SRV_VDM_DCE_HEAP_IDENT)) {
         vdm_dce_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(texture_state_heap_idx, heap_name,
                                         PVR_SRV_TEXTURE_STATE_HEAP_IDENT)) {
         texture_state_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(pmmeta_protect_heap_idx, heap_name,
                                         PVR_SRV_PMMETA_PROTECT_HEAP_IDENT)) {
         pmmeta_protect_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(pm_only_heap_idx, heap_name,
                                         PVR_SRV_PM_ONLY_HEAP_IDENT)) {
         pm_only_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(fbcdc_heap_idx, heap_name,
                                         PVR_SRV_FBCDC_HEAP_IDENT)) {
         fbcdc_heap_idx = i;

      } else if (pvr_srv_heap_needs_init(fbcdc_large_heap_idx, heap_name,
                                         PVR_SRV_FBCDC_LARGE_HEAP_IDENT)) {
         fbcdc_large_heap_idx = i;
      }
   }

#undef pvr_srv_heap_needs_init

   /* Check for and initialise required heaps.
    * Volcanic DDK 25.3+ omits the legacy TQ3DParameters heap.
    */
   if (general_heap_idx == -1 || pds_heap_idx == -1 ||
       (!srv_ws->abi->is_ddk25_plus && transfer_3d_heap_idx == -1) ||
       usc_heap_idx == -1 || vis_test_heap_idx == -1) {
      result = vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
      goto err_pvr_srv_int_ctx_destroy;
   }

   result = pvr_srv_heap_init(srv_ws,
                              &srv_ws->general_heap,
                              general_heap_idx,
                              &general_heap_static_data_offsets);
   if (result != VK_SUCCESS)
      goto err_pvr_srv_int_ctx_destroy;

   result = pvr_srv_heap_init(srv_ws,
                              &srv_ws->pds_heap,
                              pds_heap_idx,
                              &pds_heap_static_data_offsets);
   if (result != VK_SUCCESS)
      goto err_pvr_srv_heap_finish_general;

   if (transfer_3d_heap_idx != -1) {
      result = pvr_srv_heap_init(srv_ws,
                                 &srv_ws->transfer_3d_heap,
                                 transfer_3d_heap_idx,
                                 &no_static_data_offsets);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_heap_finish_pds;

      srv_ws->transfer_3d_heap_present = true;
   }

   result = pvr_srv_heap_init(srv_ws,
                              &srv_ws->usc_heap,
                              usc_heap_idx,
                              &usc_heap_static_data_offsets);
   if (result != VK_SUCCESS)
      goto err_pvr_srv_heap_finish_transfer_3d;

   result = pvr_srv_heap_init(srv_ws,
                              &srv_ws->vis_test_heap,
                              vis_test_heap_idx,
                              &no_static_data_offsets);
   if (result != VK_SUCCESS)
      goto err_pvr_srv_heap_finish_usc;

   /* Check for and set up optional heaps. */
   if (rgn_hdr_heap_idx != -1) {
      result = pvr_srv_heap_init(srv_ws,
                                 &srv_ws->rgn_hdr_heap,
                                 rgn_hdr_heap_idx,
                                 &no_static_data_offsets);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_heap_finish_vis_test;

      srv_ws->rgn_hdr_heap_present = true;
   } else {
      srv_ws->rgn_hdr_heap_present = false;
   }

   if (pds_indirect_heap_idx != -1) {
      result = pvr_srv_heap_init(srv_ws,
                                 &srv_ws->pds_indirect_heap,
                                 pds_indirect_heap_idx,
                                 &no_static_data_offsets);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_heap_finish_rgn_hdr;

      srv_ws->pds_indirect_heap_present = true;
   } else {
      srv_ws->pds_indirect_heap_present = false;
   }

   if (vdm_dce_heap_idx != -1) {
      result = pvr_srv_heap_init(srv_ws,
                                 &srv_ws->vdm_dce_heap,
                                 vdm_dce_heap_idx,
                                 &no_static_data_offsets);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_heap_finish_pds_indirect;

      srv_ws->vdm_dce_heap_present = true;
   } else {
      srv_ws->vdm_dce_heap_present = false;
   }

   if (texture_state_heap_idx != -1) {
      result = pvr_srv_heap_init(srv_ws,
                                 &srv_ws->texture_state_heap,
                                 texture_state_heap_idx,
                                 &no_static_data_offsets);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_heap_finish_vdm_dce;

      srv_ws->texture_state_heap_present = true;
   } else {
      srv_ws->texture_state_heap_present = false;
   }

   if (pmmeta_protect_heap_idx != -1) {
      result = pvr_srv_heap_init(srv_ws,
                                 &srv_ws->pmmeta_protect_heap,
                                 pmmeta_protect_heap_idx,
                                 &no_static_data_offsets);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_heap_finish_texture_state;

      srv_ws->pmmeta_protect_heap_present = true;
   } else {
      srv_ws->pmmeta_protect_heap_present = false;
   }

   if (pm_only_heap_idx != -1) {
      result = pvr_srv_heap_init(srv_ws,
                                 &srv_ws->pm_only_heap,
                                 pm_only_heap_idx,
                                 &no_static_data_offsets);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_heap_finish_pmmeta_protect;

      srv_ws->pm_only_heap_present = true;
   } else {
      srv_ws->pm_only_heap_present = false;
   }

   if (fbcdc_heap_idx != -1) {
      result = pvr_srv_heap_init(srv_ws,
                                 &srv_ws->fbcdc_heap,
                                 fbcdc_heap_idx,
                                 &no_static_data_offsets);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_heap_finish_pm_only;

      srv_ws->fbcdc_heap_present = true;
   } else {
      srv_ws->fbcdc_heap_present = false;
   }

   if (fbcdc_large_heap_idx != -1) {
      result = pvr_srv_heap_init(srv_ws,
                                 &srv_ws->fbcdc_large_heap,
                                 fbcdc_large_heap_idx,
                                 &no_static_data_offsets);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_heap_finish_fbcdc;

      srv_ws->fbcdc_large_heap_present = true;
   } else {
      srv_ws->fbcdc_large_heap_present = false;
   }

   result =
      pvr_winsys_helper_allocate_static_memory(&srv_ws->base,
                                               pvr_srv_heap_alloc_carveout,
                                               &srv_ws->general_heap.base,
                                               &srv_ws->pds_heap.base,
                                               &srv_ws->usc_heap.base,
                                               &srv_ws->general_vma,
                                               &srv_ws->pds_vma,
                                               &srv_ws->usc_vma);
   if (result != VK_SUCCESS)
      goto err_pvr_srv_heap_finish_fbcdc_large;

   result = pvr_winsys_helper_fill_static_memory(&srv_ws->base,
                                                 srv_ws->general_vma,
                                                 srv_ws->pds_vma,
                                                 srv_ws->usc_vma);
   if (result != VK_SUCCESS)
      goto err_pvr_srv_free_static_memory;

   return VK_SUCCESS;

err_pvr_srv_free_static_memory:
   pvr_winsys_helper_free_static_memory(srv_ws->general_vma,
                                        srv_ws->pds_vma,
                                        srv_ws->usc_vma);

err_pvr_srv_heap_finish_fbcdc_large:
   if (srv_ws->fbcdc_large_heap_present)
      pvr_srv_heap_finish(srv_ws, &srv_ws->fbcdc_large_heap);

err_pvr_srv_heap_finish_fbcdc:
   if (srv_ws->fbcdc_heap_present)
      pvr_srv_heap_finish(srv_ws, &srv_ws->fbcdc_heap);

err_pvr_srv_heap_finish_pm_only:
   if (srv_ws->pm_only_heap_present)
      pvr_srv_heap_finish(srv_ws, &srv_ws->pm_only_heap);

err_pvr_srv_heap_finish_pmmeta_protect:
   if (srv_ws->pmmeta_protect_heap_present)
      pvr_srv_heap_finish(srv_ws, &srv_ws->pmmeta_protect_heap);

err_pvr_srv_heap_finish_texture_state:
   if (srv_ws->texture_state_heap_present)
      pvr_srv_heap_finish(srv_ws, &srv_ws->texture_state_heap);

err_pvr_srv_heap_finish_vdm_dce:
   if (srv_ws->vdm_dce_heap_present)
      pvr_srv_heap_finish(srv_ws, &srv_ws->vdm_dce_heap);

err_pvr_srv_heap_finish_pds_indirect:
   if (srv_ws->pds_indirect_heap_present)
      pvr_srv_heap_finish(srv_ws, &srv_ws->pds_indirect_heap);

err_pvr_srv_heap_finish_rgn_hdr:
   if (srv_ws->rgn_hdr_heap_present)
      pvr_srv_heap_finish(srv_ws, &srv_ws->rgn_hdr_heap);

err_pvr_srv_heap_finish_vis_test:
   pvr_srv_heap_finish(srv_ws, &srv_ws->vis_test_heap);

err_pvr_srv_heap_finish_usc:
   pvr_srv_heap_finish(srv_ws, &srv_ws->usc_heap);

err_pvr_srv_heap_finish_transfer_3d:
   if (srv_ws->transfer_3d_heap_present)
      pvr_srv_heap_finish(srv_ws, &srv_ws->transfer_3d_heap);

err_pvr_srv_heap_finish_pds:
   pvr_srv_heap_finish(srv_ws, &srv_ws->pds_heap);

err_pvr_srv_heap_finish_general:
   pvr_srv_heap_finish(srv_ws, &srv_ws->general_heap);

err_pvr_srv_int_ctx_destroy:
   pvr_srv_int_ctx_destroy(srv_ws->base.render_fd,
                           srv_ws->abi,
                           srv_ws->server_memctx);

   return result;
}

static void pvr_srv_memctx_finish(struct pvr_srv_winsys *srv_ws)
{
   pvr_winsys_helper_free_static_memory(srv_ws->general_vma,
                                        srv_ws->pds_vma,
                                        srv_ws->usc_vma);

   if (srv_ws->fbcdc_large_heap_present) {
      if (!pvr_srv_heap_finish(srv_ws, &srv_ws->fbcdc_large_heap)) {
         vk_errorf(NULL,
                   VK_ERROR_UNKNOWN,
                   "Large FBCDC heap in use, can not deinit");
      }
   }

   if (srv_ws->fbcdc_heap_present) {
      if (!pvr_srv_heap_finish(srv_ws, &srv_ws->fbcdc_heap)) {
         vk_errorf(NULL,
                   VK_ERROR_UNKNOWN,
                   "FBCDC heap in use, can not deinit");
      }
   }

   if (srv_ws->pm_only_heap_present) {
      if (!pvr_srv_heap_finish(srv_ws, &srv_ws->pm_only_heap)) {
         vk_errorf(NULL,
                   VK_ERROR_UNKNOWN,
                   "PM Only heap in use, can not deinit");
      }
   }

   if (srv_ws->pmmeta_protect_heap_present) {
      if (!pvr_srv_heap_finish(srv_ws, &srv_ws->pmmeta_protect_heap)) {
         vk_errorf(NULL,
                   VK_ERROR_UNKNOWN,
                   "PM Meta Protected heap in use, can not deinit");
      }
   }

   if (srv_ws->texture_state_heap_present) {
      if (!pvr_srv_heap_finish(srv_ws, &srv_ws->texture_state_heap)) {
         vk_errorf(NULL,
                   VK_ERROR_UNKNOWN,
                   "Texture state heap in use, can not deinit");
      }
   }

   if (srv_ws->vdm_dce_heap_present) {
      if (!pvr_srv_heap_finish(srv_ws, &srv_ws->vdm_dce_heap)) {
         vk_errorf(NULL,
                   VK_ERROR_UNKNOWN,
                   "VDM DCE heap in use, can not deinit");
      }
   }

   if (srv_ws->pds_indirect_heap_present) {
      if (!pvr_srv_heap_finish(srv_ws, &srv_ws->pds_indirect_heap)) {
         vk_errorf(NULL,
                   VK_ERROR_UNKNOWN,
                   "PDS indirect heap in use, can not deinit");
      }
   }

   if (srv_ws->rgn_hdr_heap_present) {
      if (!pvr_srv_heap_finish(srv_ws, &srv_ws->rgn_hdr_heap)) {
         vk_errorf(NULL,
                   VK_ERROR_UNKNOWN,
                   "Region header heap in use, can not deinit");
      }
   }

   if (!pvr_srv_heap_finish(srv_ws, &srv_ws->vis_test_heap)) {
      vk_errorf(NULL,
                VK_ERROR_UNKNOWN,
                "Visibility test heap in use, can not deinit");
   }

   if (!pvr_srv_heap_finish(srv_ws, &srv_ws->usc_heap))
      vk_errorf(NULL, VK_ERROR_UNKNOWN, "USC heap in use, can not deinit");

   if (srv_ws->transfer_3d_heap_present) {
      if (!pvr_srv_heap_finish(srv_ws, &srv_ws->transfer_3d_heap)) {
         vk_errorf(NULL,
                   VK_ERROR_UNKNOWN,
                   "Transfer 3D heap in use, can not deinit");
      }
   }

   if (!pvr_srv_heap_finish(srv_ws, &srv_ws->pds_heap))
      vk_errorf(NULL, VK_ERROR_UNKNOWN, "PDS heap in use, can not deinit");

   if (!pvr_srv_heap_finish(srv_ws, &srv_ws->general_heap)) {
      vk_errorf(NULL, VK_ERROR_UNKNOWN, "General heap in use, can not deinit");
   }

   pvr_srv_int_ctx_destroy(srv_ws->base.render_fd,
                           srv_ws->abi,
                           srv_ws->server_memctx);
}

static void
pvr_srv_free_static_vma_host(const VkAllocationCallbacks *alloc,
                             struct pvr_winsys_vma *vma)
{
   if (!vma)
      return;

   if (vma->bo) {
      simple_mtx_destroy(&vma->bo->map_mtx);
      vk_free(alloc, to_pvr_srv_winsys_bo(vma->bo));
   }
   p_atomic_dec(&vma->heap->ref_count);
   vk_free(alloc, to_pvr_srv_winsys_vma(vma));
}

static void
pvr_srv_heap_finish_host(struct pvr_srv_winsys_heap *srv_heap)
{
   pthread_mutex_destroy(&srv_heap->base.lock);
   util_vma_heap_finish(&srv_heap->base.vma_heap);
}

static void
pvr_srv_memctx_finish_unquiesced_host(struct pvr_srv_winsys *srv_ws)
{
   const VkAllocationCallbacks *alloc = srv_ws->base.alloc;

   pvr_srv_free_static_vma_host(alloc, srv_ws->usc_vma);
   pvr_srv_free_static_vma_host(alloc, srv_ws->pds_vma);
   pvr_srv_free_static_vma_host(alloc, srv_ws->general_vma);

   if (srv_ws->pm_only_heap_present)
      pvr_srv_heap_finish_host(&srv_ws->pm_only_heap);
   if (srv_ws->fbcdc_heap_present)
      pvr_srv_heap_finish_host(&srv_ws->fbcdc_heap);
   if (srv_ws->fbcdc_large_heap_present)
      pvr_srv_heap_finish_host(&srv_ws->fbcdc_large_heap);
   if (srv_ws->pmmeta_protect_heap_present)
      pvr_srv_heap_finish_host(&srv_ws->pmmeta_protect_heap);
   if (srv_ws->texture_state_heap_present)
      pvr_srv_heap_finish_host(&srv_ws->texture_state_heap);
   if (srv_ws->vdm_dce_heap_present)
      pvr_srv_heap_finish_host(&srv_ws->vdm_dce_heap);
   if (srv_ws->pds_indirect_heap_present)
      pvr_srv_heap_finish_host(&srv_ws->pds_indirect_heap);
   if (srv_ws->rgn_hdr_heap_present)
      pvr_srv_heap_finish_host(&srv_ws->rgn_hdr_heap);
   pvr_srv_heap_finish_host(&srv_ws->vis_test_heap);
   pvr_srv_heap_finish_host(&srv_ws->usc_heap);
   if (srv_ws->transfer_3d_heap_present)
      pvr_srv_heap_finish_host(&srv_ws->transfer_3d_heap);
   pvr_srv_heap_finish_host(&srv_ws->pds_heap);
   pvr_srv_heap_finish_host(&srv_ws->general_heap);
}

static void pvr_srv_winsys_destroy(struct pvr_winsys *ws)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ws);
   int fd = ws->render_fd;

   if (srv_ws->presignaled_sync) {
      vk_sync_destroy(&srv_ws->presignaled_sync_device->vk,
                      &srv_ws->presignaled_sync->base);
   }
   simple_mtx_destroy(&srv_ws->presignaled_sync_mtx);

   if (ws->compute_teardown_unquiesced) {
      /* Close the kernel connection before freeing unquiesced host
       * structures so kernel tears down any firmware/MMU references first.
       */
      pvr_srv_connection_destroy(fd);
      list_for_each_entry_safe (struct pvr_srv_umq_slot,
                                slot,
                                &srv_ws->retained_umq_slots,
                                link) {
         list_del(&slot->link);
         pvr_srv_umq_slot_destroy_unquiesced(slot, ws);
      }
      if (srv_ws->abi->has_sync_prim_bridge)
         pvr_srv_sync_prim_block_finish_host(srv_ws);
      pvr_srv_memctx_finish_unquiesced_host(srv_ws);
      vk_free(ws->alloc, srv_ws);
      return;
   }

   if (srv_ws->os_event)
      pvr_srv_event_object_close(fd, srv_ws->global_event, srv_ws->os_event);

   if (srv_ws->abi->has_sync_prim_bridge)
      pvr_srv_sync_prim_block_finish(srv_ws);

   pvr_srv_memctx_finish(srv_ws);
   vk_free(ws->alloc, srv_ws);
   pvr_srv_connection_destroy(fd);
}

static uint64_t
pvr_srv_get_min_free_list_size(const struct pvr_device_info *dev_info)
{
   uint64_t min_num_pages;

   if (PVR_HAS_FEATURE(dev_info, roguexe)) {
      if (PVR_HAS_QUIRK(dev_info, 66011))
         min_num_pages = 40U;
      else
         min_num_pages = 25U;
   } else {
      min_num_pages = 50U;
   }

   return min_num_pages << ROGUE_BIF_PM_PHYSICAL_PAGE_SHIFT;
}

static inline uint64_t
pvr_srv_get_num_phantoms(const struct pvr_device_info *dev_info)
{
   return DIV_ROUND_UP(PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 1U), 4U);
}

/* Return the total reserved size of partition in dwords. */
static inline uint64_t pvr_srv_get_total_reserved_partition_size(
   const struct pvr_device_info *dev_info)
{
   uint32_t tile_size_x = PVR_GET_FEATURE_VALUE(dev_info, tile_size_x, 0);
   uint32_t tile_size_y = PVR_GET_FEATURE_VALUE(dev_info, tile_size_y, 0);
   uint32_t max_partitions = PVR_GET_FEATURE_VALUE(dev_info, max_partitions, 0);

   if (tile_size_x == 16 && tile_size_y == 16) {
      return tile_size_x * tile_size_y * max_partitions *
             PVR_GET_FEATURE_VALUE(dev_info,
                                   usc_min_output_registers_per_pix,
                                   0);
   }

   return (uint64_t)max_partitions * 1024U;
}

static inline uint64_t
pvr_srv_get_reserved_shared_size(const struct pvr_device_info *dev_info)
{
   uint32_t common_store_size_in_dwords =
      PVR_GET_FEATURE_VALUE(dev_info,
                            common_store_size_in_dwords,
                            512U * 4U * 4U);
   uint32_t reserved_shared_size =
      common_store_size_in_dwords - (256U * 4U) -
      pvr_srv_get_total_reserved_partition_size(dev_info);

   if (PVR_HAS_QUIRK(dev_info, 44079)) {
      uint32_t common_store_split_point = (768U * 4U * 4U);

      return MIN2(common_store_split_point - (256U * 4U), reserved_shared_size);
   }

   return reserved_shared_size;
}

static inline uint64_t
pvr_srv_get_max_coeffs(const struct pvr_device_info *dev_info)
{
   uint32_t max_coeff_additional_portion = ROGUE_MAX_VERTEX_SHARED_REGISTERS;
   uint32_t pending_allocation_shared_regs = 2U * 1024U;
   uint32_t pending_allocation_coeff_regs = 0U;
   uint32_t num_phantoms = pvr_srv_get_num_phantoms(dev_info);
   uint32_t tiles_in_flight =
      PVR_GET_FEATURE_VALUE(dev_info, isp_max_tiles_in_flight, 0);
   uint32_t max_coeff_pixel_portion =
      DIV_ROUND_UP(tiles_in_flight, num_phantoms);

   max_coeff_pixel_portion *= ROGUE_MAX_PIXEL_SHARED_REGISTERS;

   /* Compute tasks on cores with BRN48492 and without compute overlap may lock
    * up without two additional lines of coeffs.
    */
   if (PVR_HAS_QUIRK(dev_info, 48492) &&
       !PVR_HAS_FEATURE(dev_info, compute_overlap)) {
      pending_allocation_coeff_regs = 2U * 1024U;
   }

   if (PVR_HAS_ENHANCEMENT(dev_info, 38748))
      pending_allocation_shared_regs = 0U;

   if (PVR_HAS_ENHANCEMENT(dev_info, 38020)) {
      max_coeff_additional_portion +=
         rogue_max_compute_shared_registers(dev_info);
   }

   return pvr_srv_get_reserved_shared_size(dev_info) +
          pending_allocation_coeff_regs -
          (max_coeff_pixel_portion + max_coeff_additional_portion +
           pending_allocation_shared_regs);
}

static inline uint64_t
pvr_srv_get_cdm_max_local_mem_size_regs(const struct pvr_device_info *dev_info)
{
   uint32_t available_coeffs_in_dwords = pvr_srv_get_max_coeffs(dev_info);

   if (PVR_HAS_QUIRK(dev_info, 48492) && PVR_HAS_FEATURE(dev_info, roguexe) &&
       !PVR_HAS_FEATURE(dev_info, compute_overlap)) {
      /* Driver must not use the 2 reserved lines. */
      available_coeffs_in_dwords -= ROGUE_CSRM_LINE_SIZE_IN_DWORDS * 2;
   }

   /* The maximum amount of local memory available to a kernel is the minimum
    * of the total number of coefficient registers available and the max common
    * store allocation size which can be made by the CDM.
    *
    * If any coeff lines are reserved for tessellation or pixel then we need to
    * subtract those too.
    */
   return MIN2(available_coeffs_in_dwords,
               ROGUE_MAX_PER_KERNEL_LOCAL_MEM_SIZE_REGS);
}

static VkResult
pvr_srv_winsys_device_info_init(struct pvr_winsys *ws,
                                struct pvr_device_info *dev_info,
                                struct pvr_device_runtime_info *runtime_info)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ws);
   VkResult result;

   *dev_info = srv_ws->dev_info;

   runtime_info->min_free_list_size = pvr_srv_get_min_free_list_size(dev_info);
   runtime_info->max_free_list_size = PVR_SRV_FREE_LIST_MAX_SIZE;
   runtime_info->reserved_shared_size =
      pvr_srv_get_reserved_shared_size(dev_info);
   runtime_info->total_reserved_partition_size =
      pvr_srv_get_total_reserved_partition_size(dev_info);
   runtime_info->num_phantoms = pvr_srv_get_num_phantoms(dev_info);
   runtime_info->max_coeffs = pvr_srv_get_max_coeffs(dev_info);
   runtime_info->cdm_max_local_mem_size_regs =
      pvr_srv_get_cdm_max_local_mem_size_regs(dev_info);

   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      result = pvr_srv_get_multicore_info(ws->render_fd,
                                          0,
                                          NULL,
                                          &runtime_info->core_count);
      if (result != VK_SUCCESS)
         return result;
   } else {
      runtime_info->core_count = 1;
   }

   return 0;
}

static void pvr_srv_winsys_get_heaps_info(struct pvr_winsys *ws,
                                          struct pvr_winsys_heaps *heaps)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ws);

   heaps->general_heap = &srv_ws->general_heap.base;
   heaps->pds_heap = &srv_ws->pds_heap.base;
   if (srv_ws->transfer_3d_heap_present)
      heaps->transfer_frag_heap = &srv_ws->transfer_3d_heap.base;
   else
      heaps->transfer_frag_heap = &srv_ws->general_heap.base;
   heaps->usc_heap = &srv_ws->usc_heap.base;
   heaps->vis_test_heap = &srv_ws->vis_test_heap.base;

   if (srv_ws->rgn_hdr_heap_present)
      heaps->rgn_hdr_heap = &srv_ws->rgn_hdr_heap.base;
   else
      heaps->rgn_hdr_heap = &srv_ws->general_heap.base;

   if (srv_ws->pds_indirect_heap_present)
      heaps->pds_indirect_heap = &srv_ws->pds_indirect_heap.base;
   else
      heaps->pds_indirect_heap = NULL;

   if (srv_ws->vdm_dce_heap_present)
      heaps->vdm_dce_heap = &srv_ws->vdm_dce_heap.base;
   else
      heaps->vdm_dce_heap = NULL;

   if (srv_ws->texture_state_heap_present)
      heaps->texture_state_heap = &srv_ws->texture_state_heap.base;
   else
      heaps->texture_state_heap = NULL;

   if (srv_ws->fbcdc_heap_present && srv_ws->abi->mm_invalidate_fbsc_table)
      heaps->fbcdc_heap = &srv_ws->fbcdc_heap.base;
   else
      heaps->fbcdc_heap = NULL;

   if (srv_ws->fbcdc_large_heap_present &&
       srv_ws->abi->mm_invalidate_fbsc_table)
      heaps->fbcdc_large_heap = &srv_ws->fbcdc_large_heap.base;
   else
      heaps->fbcdc_large_heap = NULL;
}

static VkResult pvr_srv_winsys_fbsc_invalidate(struct pvr_winsys *ws,
                                               uint64_t entry_mask)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(ws);

   return pvr_srv_devmem_invalidate_fbsc_table(ws->render_fd,
                                               srv_ws->abi,
                                               entry_mask,
                                               srv_ws->server_memctx);
}

#define PER_ARCH_FUNCS(arch)                                       \
   VkResult pvr_##arch##_srv_render_target_dataset_create(         \
      struct pvr_winsys *ws,                                       \
      const struct pvr_winsys_rt_dataset_create_info *create_info, \
      const struct pvr_device_info *dev_info,                      \
      struct pvr_winsys_rt_dataset **const rt_dataset_out);        \
                                                                   \
   VkResult pvr_##arch##_srv_winsys_render_submit(                 \
      const struct pvr_winsys_render_ctx *ctx,                     \
      const struct pvr_winsys_render_submit_info *submit_info,     \
      const struct pvr_device_info *dev_info,                      \
      struct vk_sync *signal_sync_geom,                            \
      struct vk_sync *signal_sync_frag);                           \
                                                                   \
   VkResult pvr_##arch##_srv_winsys_transfer_submit(               \
      const struct pvr_winsys_transfer_ctx *ctx,                   \
      const struct pvr_winsys_transfer_submit_info *submit_info,   \
      const struct pvr_device_info *const dev_info,                \
      struct vk_sync *signal_sync);                                \
                                                                   \
   VkResult pvr_##arch##_srv_winsys_compute_submit(                \
      const struct pvr_winsys_compute_ctx *ctx,                    \
      const struct pvr_winsys_compute_submit_info *submit_info,    \
      const struct pvr_device_info *dev_info,                      \
      struct vk_sync *signal_sync)

PER_ARCH_FUNCS(rogue);
PER_ARCH_FUNCS(volcanic);

#define SRV_WINSYS(arch)                                                      \
   static const struct pvr_winsys_ops pvr_##arch##_srv_winsys_ops = {         \
      .destroy = pvr_srv_winsys_destroy,                                      \
      .device_info_init = pvr_srv_winsys_device_info_init,                    \
      .get_heaps_info = pvr_srv_winsys_get_heaps_info,                        \
      .buffer_create = pvr_srv_winsys_buffer_create,                          \
      .buffer_create_from_fd = pvr_srv_winsys_buffer_create_from_fd,          \
      .buffer_destroy = pvr_srv_winsys_buffer_destroy,                        \
      .bo_free_unquiesced_host = pvr_srv_winsys_bo_free_unquiesced_host,      \
      .buffer_get_fd = pvr_srv_winsys_buffer_get_fd,                          \
      .buffer_cpu_sync = pvr_srv_winsys_buffer_cpu_sync,                      \
      .buffer_import_sync_file = pvr_srv_winsys_buffer_import_sync_file,      \
      .buffer_map = pvr_srv_winsys_buffer_map,                                \
      .buffer_unmap = pvr_srv_winsys_buffer_unmap,                            \
      .heap_alloc = pvr_srv_winsys_heap_alloc,                                \
      .heap_free = pvr_srv_winsys_heap_free,                                  \
      .vma_map = pvr_srv_winsys_vma_map,                                      \
      .vma_unmap = pvr_srv_winsys_vma_unmap,                                  \
      .free_list_create = pvr_srv_winsys_free_list_create,                    \
      .free_list_destroy = pvr_srv_winsys_free_list_destroy,                  \
      .render_target_dataset_create =                                         \
         pvr_##arch##_srv_render_target_dataset_create,                       \
      .render_target_dataset_destroy = pvr_srv_render_target_dataset_destroy, \
      .render_ctx_create = pvr_srv_winsys_render_ctx_create,                  \
      .render_ctx_destroy = pvr_srv_winsys_render_ctx_destroy,                \
      .render_submit = pvr_##arch##_srv_winsys_render_submit,                 \
      .compute_ctx_create = pvr_srv_winsys_compute_ctx_create,                \
      .compute_ctx_destroy = pvr_srv_winsys_compute_ctx_destroy,              \
      .compute_submit = pvr_##arch##_srv_winsys_compute_submit,               \
      .transfer_ctx_create = pvr_srv_winsys_transfer_ctx_create,              \
      .transfer_ctx_destroy = pvr_srv_winsys_transfer_ctx_destroy,            \
      .transfer_submit = pvr_##arch##_srv_winsys_transfer_submit,             \
      .null_job_submit = pvr_srv_winsys_null_job_submit,                      \
      .fbsc_invalidate = pvr_srv_winsys_fbsc_invalidate,                      \
   }

SRV_WINSYS(rogue);
SRV_WINSYS(volcanic);

static const struct pvr_srv_abi *pvr_srv_select_abi(int render_fd)
{
   const struct pvr_srv_abi *selected;
   drmVersionPtr version;

   version = drmGetVersion(render_fd);
   if (!version)
      return NULL;

   assert(strcmp(version->name, PVR_SRV_DRIVER_NAME) == 0);

   selected = pvr_srv_lookup_abi((uint32_t)version->version_major,
                                 (uint32_t)version->version_minor,
                                 (uint32_t)version->version_patchlevel);

   if (!selected) {
      vk_errorf(NULL,
                VK_ERROR_INCOMPATIBLE_DRIVER,
                "Unsupported downstream driver version (%u.%u.%u)",
                version->version_major,
                version->version_minor,
                version->version_patchlevel);
   }

   drmFreeVersion(version);

   return selected;
}

VkResult pvr_srv_winsys_create(const int render_fd,
                               const int display_fd,
                               const VkAllocationCallbacks *alloc,
                               struct pvr_winsys **const ws_out)
{
   const struct pvr_srv_abi *abi;
   struct pvr_srv_winsys *srv_ws;
   VkResult result;
   uint64_t bvnc;
   bool ddk26_release_cdm_v2 = false;

   abi = pvr_srv_select_abi(render_fd);
   if (!abi)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   result = pvr_srv_init_module(render_fd, PVR_SRVKM_MODULE_TYPE_SERVICES);
   if (result != VK_SUCCESS)
      goto err_out;

   result = pvr_srv_connection_create(render_fd, abi, &bvnc,
                                      &ddk26_release_cdm_v2);
   if (result != VK_SUCCESS)
      goto err_out;

   srv_ws =
      vk_zalloc(alloc, sizeof(*srv_ws), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!srv_ws) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_pvr_srv_connection_destroy;
   }

   srv_ws->abi = abi;
   srv_ws->ddk26_release_cdm_v2 = ddk26_release_cdm_v2;
   simple_mtx_init(&srv_ws->presignaled_sync_mtx, mtx_plain);

   int ret = pvr_device_info_init(&srv_ws->dev_info, bvnc);
   if (ret) {
      result = vk_errorf(NULL,
                         VK_ERROR_INCOMPATIBLE_DRIVER,
                         "Unsupported BVNC: %u.%u.%u.%u\n",
                         PVR_BVNC_UNPACK_B(bvnc),
                         PVR_BVNC_UNPACK_V(bvnc),
                         PVR_BVNC_UNPACK_N(bvnc),
                         PVR_BVNC_UNPACK_C(bvnc));
      goto err_vk_free_srv_ws;
   }

   switch (srv_ws->dev_info.ident.arch) {
   case PVR_DEVICE_ARCH_ROGUE:
      srv_ws->base.ops = &pvr_rogue_srv_winsys_ops;
      break;
   case PVR_DEVICE_ARCH_VOLCANIC:
      srv_ws->base.is_volcanic = true;
      srv_ws->base.ops = &pvr_volcanic_srv_winsys_ops;
      break;
   default:
      result = vk_error(NULL, VK_ERROR_INCOMPATIBLE_DRIVER);
      goto err_vk_free_srv_ws;
   }

   srv_ws->base.render_fd = render_fd;
   srv_ws->base.display_fd = display_fd;
   srv_ws->base.alloc = alloc;
   list_inithead(&srv_ws->retained_umq_slots);

   srv_ws->base.syncobj_type = pvr_srv_sync_type;
   srv_ws->base.sync_types[0] = &srv_ws->base.syncobj_type;

   srv_ws->base.timeline_syncobj_type =
      vk_sync_timeline_get_type(srv_ws->base.sync_types[0]);
   srv_ws->base.sync_types[1] = &srv_ws->base.timeline_syncobj_type.sync;
   srv_ws->base.sync_types[2] = NULL;

   /* Threaded submit requires VK_SYNC_FEATURE_WAIT_PENDING which pvrsrv
    * doesn't support.
    */
   srv_ws->base.features.supports_threaded_submit = false;
   srv_ws->base.features.volcanic_direct_kmd_info = true;
   srv_ws->base.features.volcanic_cpu_coherent = srv_ws->abi->is_ddk25_plus;

   result = pvr_srv_memctx_init(srv_ws);
   if (result != VK_SUCCESS)
      goto err_vk_free_srv_ws;

   if (srv_ws->abi->has_sync_prim_bridge) {
      result = pvr_srv_sync_prim_block_init(srv_ws);
      if (result != VK_SUCCESS)
         goto err_pvr_srv_memctx_finish;
   }

   /* Only used to avoid busy waiting, so carry on without it on failure. */
   if (srv_ws->abi->has_event_object_bridge) {
      pvr_srv_event_object_open(render_fd,
                                srv_ws->abi,
                                &srv_ws->global_event,
                                &srv_ws->os_event);
   }

   *ws_out = &srv_ws->base;

   return VK_SUCCESS;

err_pvr_srv_memctx_finish:
   pvr_srv_memctx_finish(srv_ws);

err_vk_free_srv_ws:
   simple_mtx_destroy(&srv_ws->presignaled_sync_mtx);
   vk_free(alloc, srv_ws);

err_pvr_srv_connection_destroy:
   pvr_srv_connection_destroy(render_fd);

err_out:
   return result;
}

static VkResult pvr_srv_create_presignaled_sync(struct pvr_device *device,
                                                struct pvr_srv_sync **out_sync)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(device->ws);
   struct vk_sync *sync;

   int timeline_fd;
   int sync_fd;

   VkResult result;

   result = pvr_srv_create_timeline(srv_ws->base.render_fd, &timeline_fd);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_srv_set_timeline_sw_only(timeline_fd);
   if (result != VK_SUCCESS)
      goto err_close_timeline;

   result = pvr_srv_create_sw_fence(timeline_fd, &sync_fd, NULL);
   if (result != VK_SUCCESS)
      goto err_close_timeline;

   result = pvr_srv_sw_sync_timeline_increment(timeline_fd, NULL);
   if (result != VK_SUCCESS)
      goto err_close_sw_fence;

   result = vk_sync_create(&device->vk,
                           &device->pdevice->ws->syncobj_type,
                           0U,
                           0UL,
                           &sync);
   if (result != VK_SUCCESS)
      goto err_close_sw_fence;

   result = vk_sync_import_sync_file(&device->vk, sync, sync_fd);
   if (result != VK_SUCCESS)
      goto err_destroy_sync;

   close(sync_fd);

   *out_sync = to_srv_sync(sync);
   mtx_lock(&(*out_sync)->mtx);
   (*out_sync)->signaled = true;
   u_cnd_monotonic_broadcast(&(*out_sync)->cond);
   mtx_unlock(&(*out_sync)->mtx);

   close(timeline_fd);

   return VK_SUCCESS;

err_destroy_sync:
   vk_sync_destroy(&device->vk, sync);

err_close_sw_fence:
   close(sync_fd);

err_close_timeline:
   close(timeline_fd);

   return result;
}

VkResult pvr_srv_sync_get_presignaled_sync(struct pvr_device *device,
                                           struct pvr_srv_sync **out_sync)
{
   struct pvr_srv_winsys *srv_ws = to_pvr_srv_winsys(device->ws);
   VkResult result;

   simple_mtx_lock(&srv_ws->presignaled_sync_mtx);
   if (!srv_ws->presignaled_sync) {
      result =
         pvr_srv_create_presignaled_sync(device, &srv_ws->presignaled_sync);
      if (result != VK_SUCCESS) {
         simple_mtx_unlock(&srv_ws->presignaled_sync_mtx);
         return result;
      }

      srv_ws->presignaled_sync_device = device;
   }

   assert(device == srv_ws->presignaled_sync_device);

   *out_sync = srv_ws->presignaled_sync;
   simple_mtx_unlock(&srv_ws->presignaled_sync_mtx);

   return VK_SUCCESS;
}
