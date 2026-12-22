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

#ifndef PVR_SRV_H
#define PVR_SRV_H

#include <stdint.h>
#include <pthread.h>
#include <vulkan/vulkan.h>

#include "pvr_srv_sync.h"
#include "pvr_srv_sync_prim.h"
#include "pvr_winsys.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/vma.h"

/*******************************************
   Misc defines
 *******************************************/

/* 64KB is MAX anticipated OS page size */
#define PVR_SRV_CARVEOUT_SIZE_GRANULARITY 0x10000

/* pvrsrvkm reports combined UM + KM reserved carveout size at heap base;
 * userspace static-data reservations must stay within the initial UM slice so
 * KM-owned pages already mapped in DevmemIntHeapCreate are never double-booked.
 */
static inline uint64_t pvr_srv_heap_um_carveout_size(uint64_t carveout_size)
{
   return MIN2(carveout_size, (uint64_t)PVR_SRV_CARVEOUT_SIZE_GRANULARITY);
}

#define PVR_SRV_DEVMEM_HEAPNAME_MAXLENGTH 160

#define PVR_SRV_GENERAL_HEAP_IDENT "General"
#define PVR_SRV_PDSCODEDATA_HEAP_IDENT "PDS Code and Data"
#define PVR_SRV_RGNHDR_BRN_63142_HEAP_IDENT "RgnHdr BRN63142"
#define PVR_SRV_TRANSFER_3D_HEAP_IDENT "TQ3DParameters"
#define PVR_SRV_USCCODE_HEAP_IDENT "USC Code"
#define PVR_SRV_VISIBILITY_TEST_HEAP_IDENT "Visibility Test"
#define PVR_SRV_PDS_INDIRECT_HEAP_IDENT "PDS Indirect State"
#define PVR_SRV_VDM_DCE_HEAP_IDENT "Component Control"
#define PVR_SRV_TEXTURE_STATE_HEAP_IDENT "Texture State"
#define PVR_SRV_PMMETA_PROTECT_HEAP_IDENT "PM Meta Protected"
#define PVR_SRV_PM_ONLY_HEAP_IDENT "PM Only"
#define PVR_SRV_FBCDC_HEAP_IDENT "FBCDC"
#define PVR_SRV_FBCDC_LARGE_HEAP_IDENT "Large FBCDC"

#define FWIF_PDS_HEAP_TOTAL_BYTES 4096
#define FWIF_PDS_HEAP_VDM_SYNC_OFFSET_BYTES 0
#define FWIF_PDS_HEAP_EOT_OFFSET_BYTES 128
#define FWIF_GENERAL_HEAP_TOTAL_BYTES 4096
#define FWIF_USC_HEAP_TOTAL_BYTES 4096
#define FWIF_USC_HEAP_VDM_SYNC_OFFSET_BYTES 0
#define FWIF_GENERAL_HEAP_YUV_CSC_OFFSET_BYTES 128U

/*******************************************
    structure definitions
 *******************************************/
struct pvr_srv_abi {
   uint32_t ddk_major;
   uint32_t ddk_minor;
   uint32_t ddk_build;
   uint32_t build_options;
   /* Tried if the kernel rejects build_options, 0 if there is no alternative. */
   uint32_t fallback_build_options;
   bool is_ddk25_plus;
   bool has_sync_prim_bridge;
   bool has_event_object_bridge;
   bool has_timeline_rename;
   uint32_t mm_pmr_unref;
   uint32_t mm_new_ram_pmr;
   uint32_t mm_ctx_create;
   uint32_t mm_ctx_destroy;
   uint32_t mm_heap_create;
   uint32_t mm_heap_destroy;
   uint32_t mm_map_pmr;
   uint32_t mm_unmap_pmr;
   uint32_t mm_heap_cfg_count;
   uint32_t mm_heap_cfg_details;
   uint32_t mm_reserve_range;
   uint32_t mm_unreserve_range;
   uint32_t mm_map_pages;
   uint32_t mm_unmap_pages;
   uint32_t dmabuf_export;
   uint32_t rgxcmp_kick_cdm;
   uint32_t mm_devmem_reserve_range_and_map_pmr;
   uint32_t mm_devmem_unreserve_range;
   uint32_t mm_invalidate_fbsc_table;
   uint32_t rgxta3d_create_hwrt_dataset;
   uint32_t rgxta3d_destroy_hwrt_dataset;
   uint32_t rgxta3d_create_free_list;
   uint32_t rgxta3d_destroy_free_list;
   uint32_t rgxta3d_create_render_context;
   uint32_t rgxta3d_destroy_render_context;
   uint32_t rgxta3d_kick_ta3d2;
};

struct pvr_srv_winsys_heap {
   struct pvr_winsys_heap base;

   void *server_heap;
};

struct pvr_srv_winsys {
   struct pvr_winsys base;

   const struct pvr_srv_abi *abi;
   bool ddk26_release_cdm_v2;

   simple_mtx_t presignaled_sync_mtx;
   struct pvr_device *presignaled_sync_device;
   struct pvr_srv_sync *presignaled_sync;
   struct list_head retained_umq_slots;

   struct pvr_device_info dev_info;

   void *server_memctx;
   void *server_memctx_data;

   /* Required heaps */
   struct pvr_srv_winsys_heap general_heap;
   struct pvr_srv_winsys_heap pds_heap;
   struct pvr_srv_winsys_heap usc_heap;
   struct pvr_srv_winsys_heap vis_test_heap;

   /* Optional heaps */
   bool transfer_3d_heap_present;
   struct pvr_srv_winsys_heap transfer_3d_heap;
   bool rgn_hdr_heap_present;
   struct pvr_srv_winsys_heap rgn_hdr_heap;
   bool pds_indirect_heap_present;
   struct pvr_srv_winsys_heap pds_indirect_heap;
   bool vdm_dce_heap_present;
   struct pvr_srv_winsys_heap vdm_dce_heap;
   bool texture_state_heap_present;
   struct pvr_srv_winsys_heap texture_state_heap;
   bool pmmeta_protect_heap_present;
   struct pvr_srv_winsys_heap pmmeta_protect_heap;
   bool pm_only_heap_present;
   struct pvr_srv_winsys_heap pm_only_heap;
   bool fbcdc_heap_present;
   struct pvr_srv_winsys_heap fbcdc_heap;
   bool fbcdc_large_heap_present;
   struct pvr_srv_winsys_heap fbcdc_large_heap;

   /* vma's for carveout memory regions */
   struct pvr_winsys_vma *pds_vma;
   struct pvr_winsys_vma *usc_vma;
   struct pvr_winsys_vma *general_vma;

   struct pvr_srv_sync_prim_ctx sync_prim_ctx;

   /* Signaled by the kernel on GPU progress. NULL when unavailable. */
   void *global_event;
   void *os_event;
};

/*******************************************
    helper macros
 *******************************************/

#define to_pvr_srv_winsys(ws) container_of((ws), struct pvr_srv_winsys, base)
#define to_pvr_srv_winsys_heap(heap) \
   container_of((heap), struct pvr_srv_winsys_heap, base)

/*******************************************
    functions
 *******************************************/

VkResult pvr_srv_sync_get_presignaled_sync(struct pvr_device *device,
                                           struct pvr_srv_sync **out_sync);

uint64_t pvr_srv_kick_retry_deadline_ns(void);

#endif /* PVR_SRV_H */
