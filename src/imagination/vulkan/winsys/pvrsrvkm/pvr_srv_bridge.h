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

#ifndef PVR_SRV_BRIDGE_H
#define PVR_SRV_BRIDGE_H

#include <stdbool.h>
#include <stdint.h>

#include "drm-uapi/drm.h"
#include "pvr_srv.h"
#include "pvr_types.h"
#include "util/macros.h"

/******************************************************************************
   Services bridges
 ******************************************************************************/

#define PVR_SRV_BRIDGE_SRVCORE 1UL

#define PVR_SRV_BRIDGE_SRVCORE_CONNECT 0UL
#define PVR_SRV_BRIDGE_SRVCORE_DISCONNECT 1UL
#define PVR_SRV_BRIDGE_SRVCORE_GETMULTICOREINFO 12U

#define PVR_SRV_BRIDGE_SYNC 2UL

#define PVR_SRV_BRIDGE_SYNC_ALLOCSYNCPRIMITIVEBLOCK 0UL
#define PVR_SRV_BRIDGE_SYNC_FREESYNCPRIMITIVEBLOCK 1UL
#define PVR_SRV_BRIDGE_SYNC_SYNCPRIMSET 2UL

#define PVR_SRV_BRIDGE_MM 6UL

#define PVR_SRV_BRIDGE_MM_PMRUNREFUNLOCKPMR 8UL
#define PVR_SRV_BRIDGE_MM_PHYSMEMNEWRAMBACKEDLOCKEDPMR 10UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINTCTXCREATE 15UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINTCTXDESTROY 16UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPCREATE 17UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPDESTROY 18UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPMR 19UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINTUNMAPPMR 20UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINTRESERVERANGE 21UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINTUNRESERVERANGE 22UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPAGES 24UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINTUNMAPPAGES 25UL
#define PVR_SRV_BRIDGE_MM_HEAPCFGHEAPCOUNT 30UL
#define PVR_SRV_BRIDGE_MM_HEAPCFGHEAPDETAILS 32UL
#define PVR_SRV_BRIDGE_MM_DEVMEMINVALIDATEFBSCTABLE_DDK26 21UL

#define PVR_SRV_BRIDGE_DMABUF 11UL

#define PVR_SRV_BRIDGE_DMABUF_PHYSMEMIMPORTDMABUF 0UL
#define PVR_SRV_BRIDGE_DMABUF_PHYSMEMEXPORTDMABUF 2UL

#define PVR_SRV_BRIDGE_RGXTQ 128UL

#define PVR_SRV_BRIDGE_RGXTQ_RGXCREATETRANSFERCONTEXT 0UL
#define PVR_SRV_BRIDGE_RGXTQ_RGXDESTROYTRANSFERCONTEXT 1UL
#define PVR_SRV_BRIDGE_RGXTQ_RGXSUBMITTRANSFER2 3UL

#define PVR_SRV_BRIDGE_RGXCMP 129UL

#define PVR_SRV_BRIDGE_RGXCMP_RGXCREATECOMPUTECONTEXT 0UL
#define PVR_SRV_BRIDGE_RGXCMP_RGXDESTROYCOMPUTECONTEXT 1UL
#define PVR_SRV_BRIDGE_RGXCMP_RGXKICKCDM2 5UL

#define PVR_SRV_BRIDGE_RGXTA3D 130UL

#define PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEHWRTDATASET 0UL
#define PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYHWRTDATASET 1UL
#define PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEFREELIST 6UL
#define PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYFREELIST 7UL
#define PVR_SRV_BRIDGE_RGXTA3D_RGXCREATERENDERCONTEXT 8UL
#define PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYRENDERCONTEXT 9UL
#define PVR_SRV_BRIDGE_RGXTA3D_RGXKICKTA3D2 12UL

/* DDK 25.3 function IDs. Groups and IDs not listed here are either shared with
 * the definitions above or unused by the winsys. The event object calls are the
 * same on DDK 26.1.
 */
#define PVR_SRV_BRIDGE_SRVCORE_ACQUIREGLOBALEVENTOBJECT_DDK25 2U
#define PVR_SRV_BRIDGE_SRVCORE_RELEASEGLOBALEVENTOBJECT_DDK25 3U
#define PVR_SRV_BRIDGE_SRVCORE_EVENTOBJECTOPEN_DDK25 4U
#define PVR_SRV_BRIDGE_SRVCORE_EVENTOBJECTCLOSE_DDK25 6U
#define PVR_SRV_BRIDGE_SRVCORE_EVENTOBJECTWAITTIMEOUT_DDK25 13U

#define PVR_SRV_BRIDGE_MM_PMRUNREFPMR_DDK25 7U
#define PVR_SRV_BRIDGE_MM_PHYSMEMNEWRAMBACKEDPMR_DDK25 8U
#define PVR_SRV_BRIDGE_MM_DEVMEMINTCTXCREATE_DDK25 9U
#define PVR_SRV_BRIDGE_MM_DEVMEMINTCTXDESTROY_DDK25 10U
#define PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPCREATE_DDK25 11U
#define PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPDESTROY_DDK25 12U
#define PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPMR_DDK25 13U
#define PVR_SRV_BRIDGE_MM_DEVMEMINTUNMAPPMR_DDK25 14U
#define PVR_SRV_BRIDGE_MM_DEVMEMINTRESERVERANGE_DDK25 15U
#define PVR_SRV_BRIDGE_MM_DEVMEMINTRESERVERANGEANDMAPPMR_DDK25 16U
#define PVR_SRV_BRIDGE_MM_DEVMEMINTUNRESERVERANGE_DDK25 17U
#define PVR_SRV_BRIDGE_MM_HEAPCFGHEAPCOUNT_DDK25 22U
#define PVR_SRV_BRIDGE_MM_HEAPCFGHEAPDETAILS_DDK25 24U
#define PVR_SRV_BRIDGE_MM_DEVMEMXINTRESERVERANGE_DDK25 30U
#define PVR_SRV_BRIDGE_MM_DEVMEMXINTUNRESERVERANGE_DDK25 31U
#define PVR_SRV_BRIDGE_MM_DEVMEMXINTMAPPAGES_DDK25 32U
#define PVR_SRV_BRIDGE_MM_DEVMEMXINTUNMAPPAGES_DDK25 33U

#define PVR_SRV_BRIDGE_DMABUF_PHYSMEMEXPORTDMABUF_DDK25 1U
#define PVR_SRV_BRIDGE_DMABUF_PHYSMEMIMPORTSPARSEDMABUF_DDK25 3U

#define PVR_SRV_BRIDGE_SYNCTRACKING 23UL
#define PVR_SRV_BRIDGE_SYNCTRACKING_SYNCRECORDADD_DDK25 1U

#define PVR_SRV_BRIDGE_RGXCMP_RGXKICKCDM_DDK25 8U

#define PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYHWRTDATASET_DDK25 0U
#define PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYFREELIST_DDK25 5U
#define PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYRENDERCONTEXT_DDK25 6U
#define PVR_SRV_BRIDGE_RGXTA3D_RGXKICKTA3D2_DDK25 10U
#define PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEHWRTDATASET_DDK25 11U
#define PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEFREELIST_DDK25 12U
#define PVR_SRV_BRIDGE_RGXTA3D_RGXCREATERENDERCONTEXT_DDK25 13U

#define PVR_SRV_BRIDGE_RGXKICKSYNC 136UL
#define PVR_SRV_BRIDGE_RGXKICKSYNC_RGXKICKSYNC2_DDK25 2U

/******************************************************************************
   DRM Services specific defines
 ******************************************************************************/
/* DRM command numbers, relative to DRM_COMMAND_BASE.
 * These defines must be prefixed with "DRM_".
 */
#define DRM_SRVKM_CMD 0U /* PVR Services command. */

/* PVR Sync commands */
#define DRM_SRVKM_SYNC_RENAME_CMD 1U
#define DRM_SRVKM_SYNC_FORCE_SW_ONLY_CMD 2U

/* PVR Software Sync commands */
#define DRM_SRVKM_SW_SYNC_CREATE_FENCE_CMD 3U
#define DRM_SRVKM_SW_SYNC_INC_CMD 4U

/* PVR Services Render Device Init command */
#define DRM_SRVKM_INIT 5U /* PVR Services Render Device Init command. */

/* PVR Sync export fence commands (DDK 25.3+) */
#define DRM_SRVKM_SYNC_FORCE_EXP_ONLY_CMD 6U
#define DRM_SRVKM_SYNC_CREATE_EXPORT_FENCE_CMD 7U

/* These defines must be prefixed with "DRM_IOCTL_". */
#define DRM_IOCTL_SRVKM_CMD \
   DRM_IOWR(DRM_COMMAND_BASE + DRM_SRVKM_CMD, struct drm_srvkm_cmd)
#define DRM_IOCTL_SRVKM_SYNC_RENAME_CMD                  \
   DRM_IOW(DRM_COMMAND_BASE + DRM_SRVKM_SYNC_RENAME_CMD, \
           struct drm_srvkm_sync_rename_data)
#define DRM_IOCTL_SRVKM_SYNC_FORCE_SW_ONLY_CMD \
   DRM_IO(DRM_COMMAND_BASE + DRM_SRVKM_SYNC_FORCE_SW_ONLY_CMD)
#define DRM_IOCTL_SRVKM_SW_SYNC_CREATE_FENCE_CMD                   \
   DRM_IOWR(DRM_COMMAND_BASE + DRM_SRVKM_SW_SYNC_CREATE_FENCE_CMD, \
            struct drm_srvkm_sw_sync_create_fence_data)
#define DRM_IOCTL_SRVKM_SW_SYNC_INC_CMD                  \
   DRM_IOR(DRM_COMMAND_BASE + DRM_SRVKM_SW_SYNC_INC_CMD, \
           struct drm_srvkm_sw_timeline_advance_data)
#define DRM_IOCTL_SRVKM_INIT \
   DRM_IOWR(DRM_COMMAND_BASE + DRM_SRVKM_INIT, struct drm_srvkm_init_data)
#define DRM_IOCTL_SRVKM_SYNC_FORCE_EXP_ONLY_CMD                   \
   DRM_IOWR(DRM_COMMAND_BASE + DRM_SRVKM_SYNC_FORCE_EXP_ONLY_CMD, \
            struct drm_srvkm_sw_sync_create_fence_data)
#define DRM_IOCTL_SRVKM_SYNC_CREATE_EXPORT_FENCE_CMD                   \
   DRM_IOWR(DRM_COMMAND_BASE + DRM_SRVKM_SYNC_CREATE_EXPORT_FENCE_CMD, \
            struct drm_srvkm_sw_sync_create_fence_data)

/******************************************************************************
   Misc defines
 ******************************************************************************/

#define SUPPORT_RGX_SET_OFFSET BITFIELD_BIT(4U)
#define DEBUG_SET_OFFSET BITFIELD_BIT(10U)
#define SUPPORT_BUFFER_SYNC_SET_OFFSET BITFIELD_BIT(11U)
#define OPTIONS_BIT31 BITFIELD_BIT(31U)

#define RGX_BUILD_OPTIONS                       \
   (SUPPORT_RGX_SET_OFFSET | DEBUG_SET_OFFSET | \
    SUPPORT_BUFFER_SYNC_SET_OFFSET | OPTIONS_BIT31)

#define PVR_SRV_VERSION_MAJ 1U
#define PVR_SRV_VERSION_MIN 17U

#define PVR_SRV_DDK_VERSION(maj, min) \
   ((((uint32_t)(maj) & 0xFFFFU) << 16U) | ((uint32_t)(min) & 0xFFFFU))

#define PVR_SRV_VERSION \
   PVR_SRV_DDK_VERSION(PVR_SRV_VERSION_MAJ, PVR_SRV_VERSION_MIN)

#define PVR_SRV_VERSION_BUILD 6256262

#define PVR_SRV_DDK25_VERSION_MAJ 25U
#define PVR_SRV_DDK25_VERSION_MIN 3U
#define PVR_SRV_DDK25_VERSION_BUILD 6908880U
#define PVR_SRV_DDK25_BUILD_OPTIONS 0x80020018U

#define PVR_SRV_DDK26_VERSION_MAJ 26U
#define PVR_SRV_DDK26_VERSION_MIN 1U
#define PVR_SRV_DDK26_VERSION_BUILD 6967606U
/* Release builds of the DDK 26.1 kernel clear bit 3, other builds of the same
 * version set it. The kernel only accepts the options it was built with.
 */
#define PVR_SRV_DDK26_BUILD_OPTION_BIT3 BITFIELD_BIT(3U)
#define PVR_SRV_DDK26_BUILD_OPTIONS_RELEASE 0x80020010U
#define PVR_SRV_DDK26_BUILD_OPTIONS \
   (PVR_SRV_DDK26_BUILD_OPTIONS_RELEASE | PVR_SRV_DDK26_BUILD_OPTION_BIT3)

/*! This flags gets set if the client is 64 Bit compatible. */
#define PVR_SRV_FLAGS_CLIENT_64BIT_COMPAT BITFIELD_BIT(5U)

#define DEVMEM_ANNOTATION_MAX_LEN 64U

#define PVR_SRV_SYNC_MAX 12U

#define PVR_BUFFER_FLAG_READ BITFIELD_BIT(0U)
#define PVR_BUFFER_FLAG_WRITE BITFIELD_BIT(1U)

#define PVR_SRV_MEMALLOCFLAG_OS_LINUX_DENY_MOVE BITFIELD64_BIT(38U)

/* clang-format off */
#define PVR_U8888_TO_U32(v1, v2, v3, v4)                                \
   (((v1) & 0xFFU) | (((v2) & 0xFFU) << 8U) | (((v3) & 0xFFU) << 16U) | \
    (((v4) & 0xFFU) << 24U))
/* clang-format on */

/******************************************************************************
   Services Boolean
 ******************************************************************************/

enum pvr_srv_bool {
   PVR_SRV_FALSE = 0,
   PVR_SRV_TRUE = 1,
   PVR_SRV_FORCE_ALIGN = 0x7fffffff
};

/******************************************************************************
   Service Error codes
 ******************************************************************************/

enum pvr_srv_error {
   PVR_SRV_OK,
   PVR_SRV_ERROR_TIMEOUT = 9,
   PVR_SRV_ERROR_RETRY = 25,
   PVR_SRV_ERROR_DDK_VERSION_MISMATCH = 26,
   PVR_SRV_ERROR_BUILD_OPTIONS_MISMATCH = 28,
   PVR_SRV_ERROR_BRIDGE_CALL_FAILED = 37,
   PVR_SRV_ERROR_FORCE_I32 = 0x7fffffff
};

/******************************************************************************
   PVR_SRV_BRIDGE_SRVCORE_CONNECT structs
 ******************************************************************************/

struct pvr_srv_bridge_connect_cmd {
   uint32_t build_options;
   uint32_t DDK_build;
   uint32_t DDK_version;
   uint32_t flags;
} PACKED;

struct pvr_srv_bridge_connect_ret {
   uint64_t bvnc;
   enum pvr_srv_error error;
   uint32_t capability_flags;
   uint8_t kernel_arch;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_SRVCORE_DISCONNECT struct
 ******************************************************************************/

struct pvr_srv_bridge_disconnect_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_SRVCORE_GETMULTICOREINFO structs
 ******************************************************************************/

struct pvr_srv_bridge_getmulticoreinfo_cmd {
   uint64_t *caps;
   uint32_t caps_size;
} PACKED;

struct pvr_srv_bridge_getmulticoreinfo_ret {
   uint64_t *caps;
   enum pvr_srv_error error;
   uint32_t num_cores;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_SYNC_ALLOCSYNCPRIMITIVEBLOCK struct
 ******************************************************************************/

struct pvr_srv_bridge_alloc_sync_primitive_block_ret {
   void *handle;
   void *pmr;
   enum pvr_srv_error error;
   uint32_t size;
   uint32_t addr;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_SYNC_FREESYNCPRIMITIVEBLOCK structs
 ******************************************************************************/

struct pvr_srv_bridge_free_sync_primitive_block_cmd {
   void *handle;
} PACKED;

struct pvr_srv_bridge_free_sync_primitive_block_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_SYNC_SYNCPRIMSET structs
 ******************************************************************************/

struct pvr_srv_bridge_sync_prim_set_cmd {
   void *handle;
   uint32_t index;
   uint32_t value;
} PACKED;

struct pvr_srv_bridge_sync_prim_set_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINTCTXCREATE structs
 ******************************************************************************/

struct pvr_srv_devmem_int_ctx_create_cmd {
   uint32_t kernel_memory_ctx;
} PACKED;

struct pvr_srv_devmem_int_ctx_create_ret {
   void *server_memctx;
   void *server_memctx_data;
   enum pvr_srv_error error;
   uint32_t cpu_cache_line_size;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINTCTXDESTROY structs
 ******************************************************************************/

struct pvr_srv_devmem_int_ctx_destroy_cmd {
   void *server_memctx;
} PACKED;

struct pvr_srv_devmem_int_ctx_destroy_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_HEAPCFGHEAPCOUNT structs
 ******************************************************************************/

struct pvr_srv_heap_count_cmd {
   uint32_t heap_config_index;
} PACKED;

struct pvr_srv_heap_count_ret {
   enum pvr_srv_error error;
   uint32_t heap_count;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_HEAPCFGHEAPDETAILS structs
 ******************************************************************************/

struct pvr_srv_heap_cfg_details_cmd {
   char *buffer;
   uint32_t heap_config_index;
   uint32_t heap_index;
   uint32_t buffer_size;
} PACKED;

struct pvr_srv_heap_cfg_details_ret {
   pvr_dev_addr_t base_addr;
   uint64_t size;
   uint64_t reserved_size;
   char *buffer;
   enum pvr_srv_error error;
   uint32_t log2_page_size;
   uint32_t log2_alignment;
} PACKED;

struct pvr_srv_heap_cfg_details_ddk26_ret {
   pvr_dev_addr_t base_addr;
   uint64_t size;
   uint64_t reserved_size;
   char *buffer;
   enum pvr_srv_error error;
   uint32_t heap_manager_flags;
   uint32_t log2_page_size;
   uint32_t log2_alignment;
   uint32_t policy_vmra;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPCREATE structs
 ******************************************************************************/

struct pvr_srv_devmem_int_heap_create_cmd {
   pvr_dev_addr_t base_addr;
   uint64_t size;
   void *server_memctx;
   uint32_t log2_page_size;
} PACKED;

struct pvr_srv_devmem_int_heap_create_ret {
   void *server_heap;
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPDESTROY structs
 ******************************************************************************/

struct pvr_srv_devmem_int_heap_destroy_cmd {
   void *server_heap;
} PACKED;

struct pvr_srv_devmem_int_heap_destroy_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINTRESERVERANGE structs
 ******************************************************************************/

struct pvr_srv_devmem_int_reserve_range_cmd {
   pvr_dev_addr_t addr;
   uint64_t size;
   void *server_heap;
} PACKED;

struct pvr_srv_devmem_int_reserve_range_ret {
   void *reservation;
   enum pvr_srv_error error;
} PACKED;

struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk25_cmd {
   pvr_dev_addr_t addr;
   uint64_t size;
   void *server_heap;
   void *pmr;
   uint64_t flags;
} PACKED;

struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk26_cmd {
   pvr_dev_addr_t addr;
   uint64_t flags;
   uint64_t size;
   void *server_heap;
   void *pmr;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINVALIDATEFBSCTABLE structs
 ******************************************************************************/

struct pvr_srv_devmem_invalidate_fbsc_table_cmd {
   uint64_t entry_mask;
   uint64_t devmem_server_ctx;
} PACKED;

struct pvr_srv_devmem_invalidate_fbsc_table_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINTUNRESERVERANGE structs
 ******************************************************************************/

struct pvr_srv_bridge_in_devmem_int_unreserve_range_cmd {
   void *reservation;
} PACKED;

struct pvr_srv_bridge_in_devmem_int_unreserve_range_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_PHYSMEMNEWRAMBACKEDLOCKEDPMR structs
 ******************************************************************************/

struct pvr_srv_physmem_new_ram_backed_locked_pmr_cmd {
   uint64_t block_size;
   uint64_t size;
   uint32_t *mapping_table;
   const char *annotation;
   uint32_t annotation_size;
   uint32_t log2_page_size;
   uint32_t phy_blocks;
   uint32_t virt_blocks;
   uint32_t pdump_flags;
   uint32_t pid;
   uint64_t flags;
} PACKED;

struct pvr_srv_physmem_new_ram_backed_locked_pmr_ret {
   void *pmr;
   enum pvr_srv_error error;
   uint64_t out_flags;
} PACKED;

struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd {
   uint64_t size;
   uint32_t *mapping_table;
   const char *annotation;
   uint32_t annotation_len;
   uint32_t log2_page_size;
   uint32_t num_phys_chunks;
   uint32_t num_virt_chunks;
   uint32_t pdump_flags;
   uint32_t pid;
   uint64_t flags;
} PACKED;

struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_ret {
   void *pmr;
   enum pvr_srv_error error;
   uint64_t out_flags;
} PACKED;

struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_cmd {
   uint64_t flags;
   uint64_t size;
   uint32_t *mapping_table;
   const char *annotation;
   uint32_t annotation_len;
   uint32_t log2_page_size;
   uint32_t num_phys_chunks;
   uint32_t num_virt_chunks;
   uint32_t pdump_flags;
   uint32_t pid;
} PACKED;

struct pvr_srv_physmem_new_ram_backed_pmr_ddk26_ret {
   uint64_t out_flags;
   void *pmr;
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_PMRUNREFUNLOCKPMR structs
 ******************************************************************************/

struct pvr_srv_pmr_unref_unlock_pmr_cmd {
   void *pmr;
} PACKED;

struct pvr_srv_pmr_unref_unlock_pmr_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPAGES structs
 ******************************************************************************/

struct pvr_srv_devmem_int_map_pages_cmd {
   pvr_dev_addr_t addr;
   void *pmr;
   void *reservation;
   uint32_t page_count;
   uint32_t page_offset;
   uint64_t flags;
} PACKED;

struct pvr_srv_devmem_int_map_pages_ret {
   enum pvr_srv_error error;
} PACKED;

struct pvr_srv_devmemx_int_map_pages_ddk25_cmd {
   void *pmr;
   void *reservation;
   uint32_t page_count;
   uint32_t phys_page_offset;
   uint32_t virt_page_offset;
   uint64_t flags;
} PACKED;

struct pvr_srv_devmemx_int_map_pages_ddk26_cmd {
   uint64_t flags;
   void *pmr;
   void *reservation;
   uint32_t page_count;
   uint32_t phys_page_offset;
   uint32_t virt_page_offset;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINTUNMAPPAGES structs
 ******************************************************************************/

struct pvr_srv_devmem_int_unmap_pages_cmd {
   pvr_dev_addr_t dev_addr;
   void *reservation;
   uint32_t page_count;
} PACKED;

struct pvr_srv_devmem_int_unmap_pages_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPMR structs
 ******************************************************************************/

struct pvr_srv_devmem_int_map_pmr_cmd {
   void *server_heap;
   void *pmr;
   void *reservation;
   uint64_t flags;
} PACKED;

struct pvr_srv_devmem_int_map_pmr_ret {
   void *mapping;
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_MM_DEVMEMINTUNMAPPMR structs
 ******************************************************************************/

struct pvr_srv_devmem_int_unmap_pmr_cmd {
   void *mapping;
} PACKED;

struct pvr_srv_devmem_int_unmap_pmr_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_DMABUF_PHYSMEMIMPORTDMABUF structs
 ******************************************************************************/

struct pvr_srv_phys_mem_import_dmabuf_cmd {
   const char *name;
   int buffer_fd;
   uint32_t name_size;
   uint64_t flags;
} PACKED;

struct pvr_srv_phys_mem_import_dmabuf_cmd26 {
   uint64_t flags;
   const char *name;
   int buffer_fd;
   uint32_t name_size;
} PACKED;

struct pvr_srv_phys_mem_import_dmabuf_ret {
   uint64_t align;
   uint64_t size;
   void *pmr;
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_DMABUF_PHYSMEMEXPORTDMABUF structs
 ******************************************************************************/

struct pvr_srv_phys_mem_export_dmabuf_cmd {
   void *pmr;
} PACKED;

struct pvr_srv_phys_mem_export_dmabuf_ret {
   enum pvr_srv_error error;
   int fd;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXTQ_RGXCREATETRANSFERCONTEXT structs
 ******************************************************************************/

struct pvr_srv_rgx_create_transfer_context_cmd {
   uint64_t robustness_address;
   void *priv_data;
   uint8_t *reset_framework_cmd;
   uint32_t context_flags;
   uint32_t reset_framework_cmd_size;
   uint32_t packed_ccb_size_u8888;
   uint32_t priority;
} PACKED;

struct pvr_srv_rgx_create_transfer_context_ret {
   void *cli_pmr_mem;
   void *transfer_context;
   void *usc_pmr_mem;
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXTQ_RGXDESTROYTRANSFERCONTEXT structs
 ******************************************************************************/

struct pvr_srv_rgx_destroy_transfer_context_cmd {
   void *transfer_context;
} PACKED;

struct pvr_srv_rgx_destroy_transfer_context_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXTQ_RGXSUBMITTRANSFER2 structs
 ******************************************************************************/

struct pvr_srv_rgx_submit_transfer2_cmd {
   void *transfer_context;
   uint32_t *client_update_count;
   uint32_t *cmd_size;
   uint32_t *sync_pmr_flags;
   uint32_t *tq_prepare_flags;
   uint32_t **update_sync_offset;
   uint32_t **update_value;
   uint8_t **fw_command;
   char *update_fence_name;
   void **sync_pmrs;
   void ***update_ufo_sync_prim_block;
   int32_t update_timeline_2d;
   int32_t update_timeline_3d;
   int32_t check_fence;
   uint32_t ext_job_ref;
   uint32_t prepare_count;
   uint32_t sync_pmr_count;
} PACKED;

struct pvr_srv_rgx_submit_transfer2_ret {
   enum pvr_srv_error error;
   int32_t update_fence_2d;
   int32_t update_fence_3d;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXCMP_RGXCREATECOMPUTECONTEXT structs
 ******************************************************************************/

struct pvr_srv_rgx_create_compute_context_cmd {
   uint64_t robustness_address;
   void *priv_data;
   uint8_t *reset_framework_cmd;
   uint8_t *static_compute_context_state;
   uint32_t context_flags;
   uint32_t reset_framework_cmd_size;
   uint32_t max_deadline_ms;
   uint32_t packed_ccb_size;
   /* RGX_CONTEXT_PRIORITY_... flags. */
   uint32_t priority;
   uint32_t static_compute_context_state_size;
} PACKED;

struct pvr_srv_rgx_create_compute_context_ret {
   void *compute_context;
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXCMP_RGXDESTROYCOMPUTECONTEXT structs
 ******************************************************************************/

struct pvr_srv_rgx_destroy_compute_context_cmd {
   void *compute_context;
} PACKED;

struct pvr_srv_rgx_destroy_compute_context_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXCMP_RGXKICKCDM2 structs
 ******************************************************************************/

struct pvr_srv_rgx_kick_cdm2_cmd {
   uint64_t max_deadline_us;
   void *compute_context;
   uint32_t *client_update_offset;
   uint32_t *client_update_value;
   uint32_t *sync_pmr_flags;
   uint8_t *cdm_cmd;
   char *update_fence_name;
   void **client_update_ufo_sync_prim_block;
   void **sync_pmrs;
   int32_t check_fence;
   int32_t update_timeline;
   uint32_t client_update_count;
   uint32_t cmd_size;
   uint32_t ext_job_ref;
   uint32_t num_work_groups;
   uint32_t num_work_items;
   uint32_t pdump_flags;
   uint32_t sync_pmr_count;
} PACKED;

struct pvr_srv_rgx_kick_cdm2_ret {
   enum pvr_srv_error error;
   int32_t update_fence;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEHWRTDATASET structs
 ******************************************************************************/

struct pvr_srv_rgx_create_hwrt_dataset_cmd {
   uint64_t flipped_multi_sample_ctl;
   uint64_t multi_sample_ctl;
   /* ROGUE_FWIF_NUM_RTDATAS sized array. */
   const pvr_dev_addr_t *macrotile_array_dev_addrs;
   /* ROGUE_FWIF_NUM_RTDATAS sized array. */
   const pvr_dev_addr_t *pm_mlist_dev_addrs;
   /* ROGUE_FWIF_NUM_GEOMDATAS sized array. */
   const pvr_dev_addr_t *rtc_dev_addrs;
   /* ROGUE_FWIF_NUM_RTDATAS sized array. */
   const pvr_dev_addr_t *rgn_header_dev_addrs;
   /* ROGUE_FWIF_NUM_GEOMDATAS sized array. */
   const pvr_dev_addr_t *tail_ptrs_dev_addrs;
   /* ROGUE_FWIF_NUM_GEOMDATAS sized array. */
   const pvr_dev_addr_t *vheap_table_dev_adds;
   /* ROGUE_FWIF_NUM_RTDATAS sized array of handles. */
   void **hwrt_dataset;
   /* ROGUE_FW_MAX_FREELISTS size array of handles. */
   void **free_lists;
   uint32_t isp_merge_lower_x;
   uint32_t isp_merge_lower_y;
   uint32_t isp_merge_scale_x;
   uint32_t isp_merge_scale_y;
   uint32_t isp_merge_upper_x;
   uint32_t isp_merge_upper_y;
   uint32_t isp_mtile_size;
   uint32_t mtile_stride;
   uint32_t ppp_screen;
   uint32_t rgn_header_size;
   uint32_t te_aa;
   uint32_t te_mtile1;
   uint32_t te_mtile2;
   uint32_t te_screen;
   uint32_t tpc_size;
   uint32_t tpc_stride;
   uint16_t max_rts;
} PACKED;

struct pvr_srv_rgx_create_hwrt_dataset_ret {
   /* ROGUE_FWIF_NUM_RTDATAS sized array of handles. */
   void **hwrt_dataset;
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYHWRTDATASET structs
 ******************************************************************************/

struct pvr_srv_rgx_destroy_hwrt_dataset_cmd {
   void *hwrt_dataset;
} PACKED;

struct pvr_srv_rgx_destroy_hwrt_dataset_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEFREELIST structs
 ******************************************************************************/

struct pvr_srv_rgx_create_free_list_cmd {
   pvr_dev_addr_t free_list_dev_addr;
   uint64_t pmr_offset;
   void *mem_ctx_priv_data;
   void *free_list_pmr;
   void *global_free_list;
   enum pvr_srv_bool free_list_check;
   uint32_t grow_free_list_pages;
   uint32_t grow_param_threshold;
   uint32_t init_free_list_pages;
   uint32_t max_free_list_pages;
} PACKED;

struct pvr_srv_rgx_create_free_list_ret {
   void *cleanup_cookie;
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYFREELIST structs
 ******************************************************************************/

struct pvr_srv_rgx_destroy_free_list_cmd {
   void *cleanup_cookie;
} PACKED;

struct pvr_srv_rgx_destroy_free_list_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXTA3D_RGXCREATERENDERCONTEXT structs
 ******************************************************************************/

struct pvr_srv_rgx_create_render_context_cmd {
   pvr_dev_addr_t vdm_callstack_addr;
   uint64_t robustness_address;
   void *priv_data;
   uint8_t *reset_framework_cmd;
   uint8_t *static_render_context_state;
#define RGX_CONTEXT_FLAG_DISABLESLR BITFIELD_BIT(0U)
   uint32_t context_flags;
   uint32_t reset_framework_cmd_size;
   uint32_t max_3d_deadline_ms;
   uint32_t max_ta_deadline_ms;
   uint32_t packed_ccb_size;
#define RGX_CONTEXT_PRIORITY_REALTIME UINT32_MAX
#define RGX_CONTEXT_PRIORITY_HIGH 2U
#define RGX_CONTEXT_PRIORITY_MEDIUM 1U
#define RGX_CONTEXT_PRIORITY_LOW 0U
   uint32_t priority;
   uint32_t static_render_context_state_size;
   uint32_t call_stack_depth;
} PACKED;

struct pvr_srv_rgx_create_render_context_ret {
   void *render_context;
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYRENDERCONTEXT structs
 ******************************************************************************/

struct pvr_srv_rgx_destroy_render_context_cmd {
   void *render_context;
} PACKED;

struct pvr_srv_rgx_destroy_render_context_ret {
   enum pvr_srv_error error;
} PACKED;

/******************************************************************************
   PVR_SRV_BRIDGE_RGXTA3D_RGXKICKTA3D2 structs
 ******************************************************************************/

struct pvr_srv_rgx_kick_ta3d2_cmd {
   uint64_t deadline;
   void *hw_rt_dataset;
   void *msaa_scratch_buffer;
   void *pr_fence_ufo_sync_prim_block;
   void *render_ctx;
   void *zs_buffer;
   uint32_t *client_3d_update_sync_offset;
   uint32_t *client_3d_update_value;
   uint32_t *client_ta_fence_sync_offset;
   uint32_t *client_ta_fence_value;
   uint32_t *client_ta_update_sync_offset;
   uint32_t *client_ta_update_value;
   uint32_t *sync_pmr_flags;
   uint8_t *cmd_3d;
   uint8_t *cmd_3d_pr;
   uint8_t *cmd_ta;
   char *update_fence_name;
   char *update_fence_name_3d;
   void **client_3d_update_sync_prim_block;
   void **client_ta_fence_sync_prim_block;
   void **client_ta_update_sync_prim_block;
   void **sync_pmrs;
   enum pvr_srv_bool abort;
   enum pvr_srv_bool kick_3d;
   enum pvr_srv_bool kick_pr;
   enum pvr_srv_bool kick_ta;
   int32_t check_fence;
   int32_t check_fence_3d;
   int32_t update_timeline;
   int32_t update_timeline_3d;
   uint32_t cmd_3d_size;
   uint32_t cmd_3d_pr_size;
   uint32_t client_3d_update_count;
   uint32_t client_ta_fence_count;
   uint32_t client_ta_update_count;
   uint32_t ext_job_ref;
   uint32_t num_draw_calls;
   uint32_t num_indices;
   uint32_t num_mrts;
   uint32_t pdump_flags;
   uint32_t client_pr_fence_ufo_sync_offset;
   uint32_t client_pr_fence_value;
   uint32_t render_target_size;
   uint32_t sync_pmr_count;
   uint32_t cmd_ta_size;
} PACKED;

struct pvr_srv_rgx_kick_ta3d2_ret {
   enum pvr_srv_error error;
   int32_t update_fence;
   int32_t update_fence_3d;
} PACKED;

/******************************************************************************
   DDK 25.3+ bridge structs

   The kernel rejects any call whose in/out sizes don't exactly match its
   dispatch table, so these must stay packed. Fields can be unaligned.
 ******************************************************************************/

struct pvr_srv_acquire_global_event_object_ret {
   void *global_event;
   enum pvr_srv_error error;
} PACKED;

struct pvr_srv_release_global_event_object_cmd {
   void *global_event;
} PACKED;

struct pvr_srv_event_object_open_cmd {
   void *global_event;
} PACKED;

struct pvr_srv_event_object_open_ret {
   void *os_event;
   enum pvr_srv_error error;
} PACKED;

struct pvr_srv_event_object_close_cmd {
   void *os_event;
} PACKED;

struct pvr_srv_event_object_wait_timeout_cmd {
   uint64_t timeout_us;
   void *os_event;
} PACKED;

/* Return struct of every call which only reports a status. */
struct pvr_srv_error_ret {
   enum pvr_srv_error error;
} PACKED;

struct pvr_srv_devmem_int_ctx_create_ddk25_cmd {
   uint8_t kernel_memory_ctx;
} PACKED;

struct pvr_srv_devmem_int_heap_create_ddk25_cmd {
   void *server_memctx;
   uint32_t heap_config_index;
   uint32_t heap_index;
} PACKED;

struct pvr_srv_devmem_int_map_pmr_ddk25_cmd {
   void *pmr;
   void *reservation;
} PACKED;

struct pvr_srv_devmem_int_reserve_range_ddk25_cmd {
   pvr_dev_addr_t addr;
   uint64_t size;
   void *server_heap;
   uint64_t flags;
} PACKED;

struct pvr_srv_devmemx_int_reserve_range_ddk25_cmd {
   pvr_dev_addr_t addr;
   uint64_t size;
   void *server_heap;
} PACKED;

struct pvr_srv_devmemx_int_unmap_pages_ddk25_cmd {
   void *reservation;
   uint32_t page_count;
   uint32_t virt_page_offset;
} PACKED;

/* Returns struct pvr_srv_phys_mem_import_dmabuf_ret. */
struct pvr_srv_phys_mem_import_sparse_dmabuf_ddk25_cmd {
   uint64_t chunk_size;
   uint32_t *mapping_table;
   const char *name;
   int32_t buffer_fd;
   uint32_t name_size;
   uint32_t num_phys_chunks;
   uint32_t num_virt_chunks;
   uint64_t flags;
} PACKED;

struct pvr_srv_sync_record_add_ddk25_cmd {
   void *sync_prim_block;
   const char *name;
   uint32_t name_size;
   uint32_t fw_block_addr;
   uint32_t sync_offset;
   uint8_t server_sync;
} PACKED;

struct pvr_srv_sync_record_add_ddk25_ret {
   void *record;
   enum pvr_srv_error error;
} PACKED;

struct pvr_srv_rgx_create_compute_context_ddk25_cmd {
   uint64_t robustness_address;
   void *priv_data;
   const uint8_t *static_compute_context_state;
   const uint8_t *reset_framework_cmd;
   int32_t priority;
   uint32_t static_compute_context_state_size;
   uint32_t context_flags;
   uint32_t reset_framework_cmd_size;
   uint32_t max_deadline_ms;
   uint32_t packed_ccb_size;
} PACKED;

struct pvr_srv_rgx_kick_cdm_ddk25_cmd {
   uint64_t max_deadline_us;
   void *compute_context;
   uint32_t *client_update_offset;
   uint32_t *client_update_value;
   uint32_t *sync_pmr_flags;
   const uint8_t *cdm_cmd;
   const char *update_fence_name;
   void **client_update_ufo_sync_prim_block;
   void **sync_pmrs;
   int32_t check_fence;
   int32_t export_fence_to_signal;
   int32_t update_timeline;
   uint32_t client_update_count;
   uint32_t cmd_size;
   uint32_t ext_job_ref;
   uint32_t num_work_groups;
   uint32_t num_work_items;
   uint32_t pdump_flags;
   /* Buffer sync isn't supported; the kernel rejects non-zero counts. */
   uint32_t sync_pmr_count;
} PACKED;

struct pvr_srv_rgx_kick_cdm_ddk25_ret {
   enum pvr_srv_error error;
   int32_t update_fence;
   uint32_t int_job_ref;
} PACKED;

struct pvr_srv_rgx_kick_sync2_ddk25_cmd {
   void *kick_sync_context;
   uint32_t *client_update_offset;
   uint32_t *client_update_value;
   const char *update_fence_name;
   void **client_update_ufo_sync_prim_block;
   int32_t check_fence;
   int32_t update_timeline;
   uint32_t client_update_count;
   uint32_t ext_job_ref;
   uint32_t reserved_56;
} PACKED;

struct pvr_srv_rgx_kick_sync2_ddk25_ret {
   enum pvr_srv_error error;
   int32_t update_fence;
} PACKED;

/******************************************************************************
   DDK 25.3+ / 26.1 RGXTA3D bridge structs
 ******************************************************************************/

struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd {
   pvr_dev_addr_t vheap_table_dev_addr;
   void *mlists_reservation;
   void *pm_states_reservation;
   const pvr_dev_addr_t *tail_ptrs_dev_addrs;
   void **hwrt_dataset;
   void **free_lists;
   uint16_t max_rts;
} PACKED;

struct pvr_srv_rgx_create_free_list_ddk25_cmd {
   void *free_list_and_state_reservation;
   void *mem_ctx_priv_data;
   void *global_free_list;
   uint32_t grow_free_list_pages;
   uint32_t grow_param_threshold;
   uint32_t init_free_list_pages;
   uint32_t max_free_list_pages;
   uint8_t free_list_check;
} PACKED;

struct pvr_srv_rgx_create_render_context_ddk25_cmd {
   uint64_t robustness_address;
   void *priv_data;
   const uint8_t *frag_context_data;
   const uint8_t *framework_cmd;
   const uint8_t *geom_context_data;
   int32_t priority;
   uint32_t context_flags;
   uint32_t frag_context_data_size;
   uint32_t framework_cmd_size;
   uint32_t geom_context_data_size;
   uint32_t max_3d_deadline_ms;
   uint32_t max_ta_deadline_ms;
   uint32_t packed_ccb_size_u8888;
} PACKED;

struct pvr_srv_rgx_kick_ta3d2_ddk25_cmd {
   uint64_t deadline;
   void *hw_rt_dataset;
   void *msaa_scratch_buffer;
   void *pr_fence_ufo_sync_prim_block;
   void *render_ctx;
   void *zs_buffer;
   uint32_t *client_3d_update_sync_offset;
   uint32_t *client_3d_update_value;
   uint32_t *client_ta_fence_sync_offset;
   uint32_t *client_ta_fence_value;
   uint32_t *client_ta_update_sync_offset;
   uint32_t *client_ta_update_value;
   uint32_t *sync_pmr_flags;
   uint8_t *cmd_3d;
   uint8_t *cmd_3d_pr;
   uint8_t *cmd_ta;
   char *update_fence_name;
   char *update_fence_name_3d;
   void **client_3d_update_sync_prim_block;
   void **client_ta_fence_sync_prim_block;
   void **client_ta_update_sync_prim_block;
   void **sync_pmrs;
   int32_t check_fence;
   int32_t check_fence_3d;
   int32_t update_timeline;
   int32_t update_timeline_3d;
   uint32_t cmd_3d_size;
   uint32_t cmd_3d_pr_size;
   uint32_t client_3d_update_count;
   uint32_t client_ta_fence_count;
   uint32_t client_ta_update_count;
   uint32_t ext_job_ref;
   uint32_t num_draw_calls;
   uint32_t num_indices;
   uint32_t num_mrts;
   uint32_t pdump_flags;
   uint32_t client_pr_fence_ufo_sync_offset;
   uint32_t client_pr_fence_value;
   uint32_t render_target_size;
   uint32_t sync_pmr_count;
   uint32_t cmd_ta_size;
   uint8_t abort;
   uint8_t kick_3d;
   uint8_t kick_pr;
   uint8_t kick_ta;
} PACKED;

/******************************************************************************
   Ioctl structures
 ******************************************************************************/

/* Ioctl to pass cmd and ret structures. */
struct drm_srvkm_cmd {
   uint32_t bridge_id;
   uint32_t bridge_func_id;
   uint64_t in_data_ptr;
   uint64_t out_data_ptr;
   uint32_t in_data_size;
   uint32_t out_data_size;
};

/* Ioctl to initialize a module. */
struct drm_srvkm_init_data {
#define PVR_SRVKM_SERVICES_INIT 1U
#define PVR_SRVKM_SYNC_INIT 2U
   uint32_t init_module;
};

struct drm_srvkm_sync_rename_data {
   char name[32];
};

/* Also the payload of the export fence commands. */
struct drm_srvkm_sw_sync_create_fence_data {
   char name[32];
   __s32 fence;
   __u32 pad;
   __u64 sync_pt_idx;
};

struct drm_srvkm_sw_timeline_advance_data {
   __u64 sync_pt_idx;
};

/******************************************************************************
   DRM helper enum
 ******************************************************************************/

enum pvr_srvkm_module_type {
   PVR_SRVKM_MODULE_TYPE_SERVICES = PVR_SRVKM_SERVICES_INIT,
   PVR_SRVKM_MODULE_TYPE_SYNC = PVR_SRVKM_SYNC_INIT,
};

/******************************************************************************
   Ioctl function prototypes
 ******************************************************************************/

VkResult pvr_srv_init_module(int fd, enum pvr_srvkm_module_type module);

VkResult pvr_srv_rename_timeline(int timeline_fd, const char *name);

VkResult pvr_srv_set_timeline_sw_only(int sw_timeline_fd);

VkResult pvr_srv_create_sw_fence(int sw_timeline_fd,
                                 int *new_fence_fd,
                                 uint64_t *sync_pt_idx);

VkResult pvr_srv_sw_sync_timeline_increment(int sw_timeline_fd,
                                            uint64_t *sync_pt_idx);

/******************************************************************************
   Bridge function prototypes
 ******************************************************************************/

struct pvr_srv_abi;

static inline const struct pvr_srv_abi *
pvr_srv_lookup_abi(uint32_t ddk_major, uint32_t ddk_minor, uint32_t ddk_build)
{
   static const struct pvr_srv_abi pvr_srv_abi_table[] = {
      {
         .ddk_major = 1U,
         .ddk_minor = 17U,
         .ddk_build = PVR_SRV_VERSION_BUILD,
         .build_options = RGX_BUILD_OPTIONS,
         .is_ddk25_plus = false,
         .has_sync_prim_bridge = true,
         .mm_pmr_unref = PVR_SRV_BRIDGE_MM_PMRUNREFUNLOCKPMR,
         .mm_new_ram_pmr = PVR_SRV_BRIDGE_MM_PHYSMEMNEWRAMBACKEDLOCKEDPMR,
         .mm_ctx_create = PVR_SRV_BRIDGE_MM_DEVMEMINTCTXCREATE,
         .mm_ctx_destroy = PVR_SRV_BRIDGE_MM_DEVMEMINTCTXDESTROY,
         .mm_heap_create = PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPCREATE,
         .mm_heap_destroy = PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPDESTROY,
         .mm_map_pmr = PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPMR,
         .mm_unmap_pmr = PVR_SRV_BRIDGE_MM_DEVMEMINTUNMAPPMR,
         .mm_heap_cfg_count = PVR_SRV_BRIDGE_MM_HEAPCFGHEAPCOUNT,
         .mm_heap_cfg_details = PVR_SRV_BRIDGE_MM_HEAPCFGHEAPDETAILS,
         .mm_reserve_range = PVR_SRV_BRIDGE_MM_DEVMEMINTRESERVERANGE,
         .mm_unreserve_range = PVR_SRV_BRIDGE_MM_DEVMEMINTUNRESERVERANGE,
         .mm_map_pages = PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPAGES,
         .mm_unmap_pages = PVR_SRV_BRIDGE_MM_DEVMEMINTUNMAPPAGES,
         .dmabuf_export = PVR_SRV_BRIDGE_DMABUF_PHYSMEMEXPORTDMABUF,
         .rgxcmp_kick_cdm = PVR_SRV_BRIDGE_RGXCMP_RGXKICKCDM2,
         .mm_devmem_reserve_range_and_map_pmr = 0U,
         .mm_devmem_unreserve_range = PVR_SRV_BRIDGE_MM_DEVMEMINTUNRESERVERANGE,
         .rgxta3d_create_hwrt_dataset = PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEHWRTDATASET,
         .rgxta3d_destroy_hwrt_dataset = PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYHWRTDATASET,
         .rgxta3d_create_free_list = PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEFREELIST,
         .rgxta3d_destroy_free_list = PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYFREELIST,
         .rgxta3d_create_render_context = PVR_SRV_BRIDGE_RGXTA3D_RGXCREATERENDERCONTEXT,
         .rgxta3d_destroy_render_context = PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYRENDERCONTEXT,
         .rgxta3d_kick_ta3d2 = PVR_SRV_BRIDGE_RGXTA3D_RGXKICKTA3D2,
      },
      {
         .ddk_major = PVR_SRV_DDK25_VERSION_MAJ,
         .ddk_minor = PVR_SRV_DDK25_VERSION_MIN,
         .ddk_build = PVR_SRV_DDK25_VERSION_BUILD,
         .build_options = PVR_SRV_DDK25_BUILD_OPTIONS,
         .is_ddk25_plus = true,
         .has_sync_prim_bridge = true,
         .has_event_object_bridge = true,
         .has_timeline_rename = true,
         .mm_pmr_unref = PVR_SRV_BRIDGE_MM_PMRUNREFPMR_DDK25,
         .mm_new_ram_pmr = PVR_SRV_BRIDGE_MM_PHYSMEMNEWRAMBACKEDPMR_DDK25,
         .mm_ctx_create = PVR_SRV_BRIDGE_MM_DEVMEMINTCTXCREATE_DDK25,
         .mm_ctx_destroy = PVR_SRV_BRIDGE_MM_DEVMEMINTCTXDESTROY_DDK25,
         .mm_heap_create = PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPCREATE_DDK25,
         .mm_heap_destroy = PVR_SRV_BRIDGE_MM_DEVMEMINTHEAPDESTROY_DDK25,
         .mm_map_pmr = PVR_SRV_BRIDGE_MM_DEVMEMINTMAPPMR_DDK25,
         .mm_unmap_pmr = PVR_SRV_BRIDGE_MM_DEVMEMINTUNMAPPMR_DDK25,
         .mm_heap_cfg_count = PVR_SRV_BRIDGE_MM_HEAPCFGHEAPCOUNT_DDK25,
         .mm_heap_cfg_details = PVR_SRV_BRIDGE_MM_HEAPCFGHEAPDETAILS_DDK25,
         .mm_reserve_range = PVR_SRV_BRIDGE_MM_DEVMEMXINTRESERVERANGE_DDK25,
         .mm_unreserve_range = PVR_SRV_BRIDGE_MM_DEVMEMXINTUNRESERVERANGE_DDK25,
         .mm_map_pages = PVR_SRV_BRIDGE_MM_DEVMEMXINTMAPPAGES_DDK25,
         .mm_unmap_pages = PVR_SRV_BRIDGE_MM_DEVMEMXINTUNMAPPAGES_DDK25,
         .dmabuf_export = PVR_SRV_BRIDGE_DMABUF_PHYSMEMEXPORTDMABUF_DDK25,
         .rgxcmp_kick_cdm = PVR_SRV_BRIDGE_RGXCMP_RGXKICKCDM_DDK25,
         .mm_devmem_reserve_range_and_map_pmr =
            PVR_SRV_BRIDGE_MM_DEVMEMINTRESERVERANGEANDMAPPMR_DDK25,
         .mm_devmem_unreserve_range =
            PVR_SRV_BRIDGE_MM_DEVMEMINTUNRESERVERANGE_DDK25,
         .rgxta3d_create_hwrt_dataset =
            PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEHWRTDATASET_DDK25,
         .rgxta3d_destroy_hwrt_dataset =
            PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYHWRTDATASET_DDK25,
         .rgxta3d_create_free_list =
            PVR_SRV_BRIDGE_RGXTA3D_RGXCREATEFREELIST_DDK25,
         .rgxta3d_destroy_free_list =
            PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYFREELIST_DDK25,
         .rgxta3d_create_render_context =
            PVR_SRV_BRIDGE_RGXTA3D_RGXCREATERENDERCONTEXT_DDK25,
         .rgxta3d_destroy_render_context =
            PVR_SRV_BRIDGE_RGXTA3D_RGXDESTROYRENDERCONTEXT_DDK25,
         .rgxta3d_kick_ta3d2 = PVR_SRV_BRIDGE_RGXTA3D_RGXKICKTA3D2_DDK25,
      },
      {
         .ddk_major = PVR_SRV_DDK26_VERSION_MAJ,
         .ddk_minor = PVR_SRV_DDK26_VERSION_MIN,
         .ddk_build = PVR_SRV_DDK26_VERSION_BUILD,
         .build_options = PVR_SRV_DDK26_BUILD_OPTIONS_RELEASE,
         .fallback_build_options = PVR_SRV_DDK26_BUILD_OPTIONS,
         .is_ddk25_plus = true,
         .has_sync_prim_bridge = true,
         .has_event_object_bridge = true,
         .has_timeline_rename = true,
         .mm_pmr_unref = 7U,
         .mm_new_ram_pmr = 8U,
         .mm_ctx_create = 9U,
         .mm_ctx_destroy = 10U,
         .mm_heap_create = 11U,
         .mm_heap_destroy = 12U,
         .mm_map_pmr = 13U,
         .mm_unmap_pmr = 14U,
         .mm_heap_cfg_count = 23U,
         .mm_heap_cfg_details = 25U,
         .mm_reserve_range = 31U,
         .mm_unreserve_range = 32U,
         .mm_map_pages = 33U,
         .mm_unmap_pages = 34U,
         .dmabuf_export = 1U,
         .rgxcmp_kick_cdm = 8U,
         .mm_devmem_reserve_range_and_map_pmr = 16U,
         .mm_devmem_unreserve_range = 17U,
         .mm_invalidate_fbsc_table =
            PVR_SRV_BRIDGE_MM_DEVMEMINVALIDATEFBSCTABLE_DDK26,
         .rgxta3d_create_hwrt_dataset = 11U,
         .rgxta3d_destroy_hwrt_dataset = 0U,
         .rgxta3d_create_free_list = 12U,
         .rgxta3d_destroy_free_list = 5U,
         .rgxta3d_create_render_context = 13U,
         .rgxta3d_destroy_render_context = 6U,
         .rgxta3d_kick_ta3d2 = 10U,
      },
   };

   for (unsigned i = 0U; i < ARRAY_SIZE(pvr_srv_abi_table); i++) {
      const struct pvr_srv_abi *entry = &pvr_srv_abi_table[i];

      if (ddk_major != entry->ddk_major || ddk_minor != entry->ddk_minor)
         continue;

      if (entry->is_ddk25_plus && ddk_build != entry->ddk_build)
         continue;

      return entry;
   }

   return NULL;
}

VkResult pvr_srv_connection_create(int fd,
                                   const struct pvr_srv_abi *abi,
                                   uint64_t *const bvnc_out,
                                   bool *const ddk26_release_out);
void pvr_srv_connection_destroy(int fd);

VkResult pvr_srv_event_object_open(int fd,
                                   const struct pvr_srv_abi *abi,
                                   void **const global_event_out,
                                   void **const os_event_out);
void pvr_srv_event_object_close(int fd, void *global_event, void *os_event);
/* Returns VK_TIMEOUT if nothing was signaled within timeout_us. */
VkResult
pvr_srv_event_object_wait(int fd, void *os_event, uint64_t timeout_us);

VkResult pvr_srv_get_multicore_info(int fd,
                                    uint32_t caps_size,
                                    uint64_t *caps,
                                    uint32_t *num_cores);

VkResult pvr_srv_alloc_sync_primitive_block(int fd,
                                            void **const handle_out,
                                            void **const pmr_out,
                                            uint32_t *const size_out,
                                            uint32_t *const addr_out);
void pvr_srv_free_sync_primitive_block(int fd, void *handle);
VkResult pvr_srv_set_sync_primitive(int fd,
                                    void *handle,
                                    uint32_t index,
                                    uint32_t value);

VkResult pvr_srv_get_heap_count(int fd,
                                const struct pvr_srv_abi *abi,
                                uint32_t *const heap_count_out);
VkResult pvr_srv_get_heap_details(int fd,
                                  const struct pvr_srv_abi *abi,
                                  uint32_t heap_index,
                                  uint32_t buffer_size,
                                  char *const buffer_out,
                                  pvr_dev_addr_t *const base_address_out,
                                  uint64_t *const size_out,
                                  uint64_t *const reserved_size_out,
                                  uint32_t *const log2_page_size_out);

VkResult pvr_srv_int_heap_create(int fd,
                                 const struct pvr_srv_abi *abi,
                                 uint32_t heap_index,
                                 pvr_dev_addr_t base_address,
                                 uint64_t size,
                                 uint32_t log2_page_size,
                                 void *server_memctx,
                                 void **const server_heap_out);
void pvr_srv_int_heap_destroy(int fd,
                              const struct pvr_srv_abi *abi,
                              void *server_heap);

VkResult pvr_srv_int_ctx_create(int fd,
                                const struct pvr_srv_abi *abi,
                                void **const server_memctx_out,
                                void **const server_memctx_data_out);
void pvr_srv_int_ctx_destroy(int fd,
                             const struct pvr_srv_abi *abi,
                             void *server_memctx);

VkResult pvr_srv_int_reserve_addr(int fd,
                                  const struct pvr_srv_abi *abi,
                                  void *server_heap,
                                  pvr_dev_addr_t addr,
                                  uint64_t size,
                                  void **const reservation_out);
void pvr_srv_int_unreserve_addr(int fd,
                                const struct pvr_srv_abi *abi,
                                void *reservation);

VkResult pvr_srv_devmem_int_reserve_range_and_map_pmr(
   int fd,
   const struct pvr_srv_abi *abi,
   void *server_heap,
   pvr_dev_addr_t addr,
   uint64_t size,
   void *pmr,
   uint64_t flags,
   void **const reservation_out);
void pvr_srv_devmem_int_unreserve_range(int fd,
                                        const struct pvr_srv_abi *abi,
                                        void *reservation);

VkResult pvr_srv_alloc_pmr(int fd,
                           const struct pvr_srv_abi *abi,
                           uint64_t size,
                           uint64_t block_size,
                           uint32_t phy_blocks,
                           uint32_t virt_blocks,
                           uint32_t log2_page_size,
                           uint64_t flags,
                           uint32_t pid,
                           void **const pmr_out);
void pvr_srv_free_pmr(int fd, const struct pvr_srv_abi *abi, void *pmr);

VkResult pvr_srv_int_map_pages(int fd,
                               const struct pvr_srv_abi *abi,
                               void *reservation,
                               void *pmr,
                               uint32_t page_count,
                               uint32_t page_offset,
                               uint64_t flags,
                               pvr_dev_addr_t addr);
void pvr_srv_int_unmap_pages(int fd,
                             const struct pvr_srv_abi *abi,
                             void *reservation,
                             pvr_dev_addr_t dev_addr,
                             uint32_t page_count);

VkResult pvr_srv_int_map_pmr(int fd,
                             const struct pvr_srv_abi *abi,
                             void *server_heap,
                             void *reservation,
                             void *pmr,
                             uint64_t flags,
                             void **const mapping_out);
void pvr_srv_int_unmap_pmr(int fd,
                           const struct pvr_srv_abi *abi,
                           void *mapping);

VkResult pvr_srv_physmem_import_dmabuf(int fd,
                                       const struct pvr_srv_abi *abi,
                                       int buffer_fd,
                                       uint64_t flags,
                                       void **const pmr_out,
                                       uint64_t *const size_out,
                                       uint64_t *const align_out);
VkResult pvr_srv_physmem_export_dmabuf(int fd,
                                       const struct pvr_srv_abi *abi,
                                       void *pmr,
                                       int *const fd_out);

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
                                   void **const compute_context_out);
VkResult pvr_srv_rgx_destroy_compute_context(int fd, void *compute_context);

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
                                   int32_t *const update_fence_out);

VkResult pvr_srv_rgx_kick_cdm(int fd,
                              const struct pvr_srv_abi *abi,
                              void *compute_context,
                              int32_t check_fence_fd,
                              int32_t update_timeline,
                              const char *update_fence_name,
                              uint32_t cmd_size,
                              const uint8_t *dm_cmd,
                              uint32_t ext_job_ref,
                              int32_t *const update_fence_out);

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
                                             void **const transfer_context_out);
void pvr_srv_rgx_destroy_transfer_context(int fd, void *transfer_context);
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
                                      int32_t *update_fence_2d_out,
                                      int32_t *update_fence_3d_out);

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
                                void **hwrt_dataset_out);

void pvr_srv_rgx_destroy_hwrt_dataset(int fd, void *hwrt_dataset);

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
                                      void **const cleanup_cookie_out);

void pvr_srv_rgx_destroy_free_list(int fd, void *cleanup_cookie);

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
                                  void **const render_context_out);

VkResult pvr_srv_rgx_destroy_render_context(int fd, void *render_context);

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
                                  void *client_pr_fence_ufo_sync_prim_block,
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
                                  uint64_t deadline);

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
                                            void **const cleanup_cookie_out);
VkResult pvr_srv_rgx_destroy_free_list_abi(int fd,
                                           const struct pvr_srv_abi *abi,
                                           void *cleanup_cookie);

VkResult pvr_srv_rgx_create_hwrt_dataset_ddk25(
   int fd,
   const struct pvr_srv_abi *abi,
   pvr_dev_addr_t vheap_table_dev_addr,
   void *mlists_reservation,
   void *pm_states_reservation,
   const pvr_dev_addr_t *tail_ptrs_dev_addrs,
   void **free_lists,
   uint16_t max_rts,
   void **hwrt_dataset_out);
VkResult pvr_srv_rgx_destroy_hwrt_dataset_abi(int fd,
                                              const struct pvr_srv_abi *abi,
                                              void *hwrt_dataset);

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
   void **const render_context_out);
VkResult pvr_srv_rgx_destroy_render_context_abi(int fd,
                                                const struct pvr_srv_abi *abi,
                                                void *render_context);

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
   uint64_t deadline);

VkResult pvr_srv_devmem_invalidate_fbsc_table(int fd,
                                              const struct pvr_srv_abi *abi,
                                              uint64_t entry_mask,
                                              void *server_memctx);

#endif /* PVR_SRV_BRIDGE_H */
