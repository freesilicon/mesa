/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 */

/* Checks the DDK 25.3 pvrsrvkm bridge ABI: struct sizes and field offsets, the
 * bytes which reach the kernel, and the Volcanic compute kick built on top. Also
 * covers the parts of it which are shared with DDK 26.1, and how that connects.
 */

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "fw-api/pvr_volcanic_fwif_cdm_ddk25.h"
#include "pvr_device_info.h"
#include "pvr_srv.h"
#include "pvr_srv_bo.h"
#include "pvr_srv_bridge.h"
#include "pvr_srv_job_common.h"
#include "pvr_srv_job_compute.h"
#include "pvr_srv_job_render.h"
#include "pvr_srv_sync.h"
#include "util/macros.h"

/* =========================================================================
 * Bridge struct layout
 * ========================================================================= */

#define CHECK_SIZE(type, size)            \
   static_assert(sizeof(type) == (size), \
                 #type " doesn't match the bridge table")
#define CHECK_FIELD(type, field, offset, size)                      \
   static_assert(offsetof(type, field) == (offset) &&               \
                    sizeof(((type *)NULL)->field) == (size),        \
                 #type "." #field " doesn't match the bridge table")

/* Transport */
CHECK_SIZE(struct drm_srvkm_cmd, 32);
CHECK_FIELD(struct drm_srvkm_cmd, bridge_id, 0, 4);
CHECK_FIELD(struct drm_srvkm_cmd, bridge_func_id, 4, 4);
CHECK_FIELD(struct drm_srvkm_cmd, in_data_ptr, 8, 8);
CHECK_FIELD(struct drm_srvkm_cmd, out_data_ptr, 16, 8);
CHECK_FIELD(struct drm_srvkm_cmd, in_data_size, 24, 4);
CHECK_FIELD(struct drm_srvkm_cmd, out_data_size, 28, 4);

/* SRVCORE */
CHECK_SIZE(struct pvr_srv_bridge_connect_cmd, 16);
CHECK_FIELD(struct pvr_srv_bridge_connect_cmd, build_options, 0, 4);
CHECK_FIELD(struct pvr_srv_bridge_connect_cmd, DDK_build, 4, 4);
CHECK_FIELD(struct pvr_srv_bridge_connect_cmd, DDK_version, 8, 4);
CHECK_FIELD(struct pvr_srv_bridge_connect_cmd, flags, 12, 4);
CHECK_SIZE(struct pvr_srv_bridge_connect_ret, 17);
CHECK_FIELD(struct pvr_srv_bridge_connect_ret, bvnc, 0, 8);
CHECK_FIELD(struct pvr_srv_bridge_connect_ret, error, 8, 4);
CHECK_FIELD(struct pvr_srv_bridge_connect_ret, capability_flags, 12, 4);
CHECK_FIELD(struct pvr_srv_bridge_connect_ret, kernel_arch, 16, 1);
CHECK_SIZE(struct pvr_srv_bridge_disconnect_ret, 4);
CHECK_SIZE(struct pvr_srv_acquire_global_event_object_ret, 12);
CHECK_FIELD(struct pvr_srv_acquire_global_event_object_ret, global_event, 0, 8);
CHECK_FIELD(struct pvr_srv_acquire_global_event_object_ret, error, 8, 4);
CHECK_SIZE(struct pvr_srv_release_global_event_object_cmd, 8);
CHECK_SIZE(struct pvr_srv_event_object_open_cmd, 8);
CHECK_SIZE(struct pvr_srv_event_object_open_ret, 12);
CHECK_FIELD(struct pvr_srv_event_object_open_ret, os_event, 0, 8);
CHECK_FIELD(struct pvr_srv_event_object_open_ret, error, 8, 4);
CHECK_SIZE(struct pvr_srv_event_object_close_cmd, 8);
CHECK_SIZE(struct pvr_srv_event_object_wait_timeout_cmd, 16);
CHECK_FIELD(struct pvr_srv_event_object_wait_timeout_cmd, timeout_us, 0, 8);
CHECK_FIELD(struct pvr_srv_event_object_wait_timeout_cmd, os_event, 8, 8);
CHECK_SIZE(struct pvr_srv_error_ret, 4);

/* SYNC and SYNCTRACKING */
CHECK_SIZE(struct pvr_srv_bridge_alloc_sync_primitive_block_ret, 28);
CHECK_FIELD(struct pvr_srv_bridge_alloc_sync_primitive_block_ret, handle, 0, 8);
CHECK_FIELD(struct pvr_srv_bridge_alloc_sync_primitive_block_ret, pmr, 8, 8);
CHECK_FIELD(struct pvr_srv_bridge_alloc_sync_primitive_block_ret, error, 16, 4);
CHECK_FIELD(struct pvr_srv_bridge_alloc_sync_primitive_block_ret, size, 20, 4);
CHECK_FIELD(struct pvr_srv_bridge_alloc_sync_primitive_block_ret, addr, 24, 4);
CHECK_SIZE(struct pvr_srv_bridge_free_sync_primitive_block_cmd, 8);
CHECK_SIZE(struct pvr_srv_bridge_free_sync_primitive_block_ret, 4);
CHECK_SIZE(struct pvr_srv_bridge_sync_prim_set_cmd, 16);
CHECK_FIELD(struct pvr_srv_bridge_sync_prim_set_cmd, handle, 0, 8);
CHECK_FIELD(struct pvr_srv_bridge_sync_prim_set_cmd, index, 8, 4);
CHECK_FIELD(struct pvr_srv_bridge_sync_prim_set_cmd, value, 12, 4);
CHECK_SIZE(struct pvr_srv_bridge_sync_prim_set_ret, 4);
CHECK_SIZE(struct pvr_srv_sync_record_add_ddk25_cmd, 29);
CHECK_FIELD(struct pvr_srv_sync_record_add_ddk25_cmd, sync_prim_block, 0, 8);
CHECK_FIELD(struct pvr_srv_sync_record_add_ddk25_cmd, name, 8, 8);
CHECK_FIELD(struct pvr_srv_sync_record_add_ddk25_cmd, name_size, 16, 4);
CHECK_FIELD(struct pvr_srv_sync_record_add_ddk25_cmd, fw_block_addr, 20, 4);
CHECK_FIELD(struct pvr_srv_sync_record_add_ddk25_cmd, sync_offset, 24, 4);
CHECK_FIELD(struct pvr_srv_sync_record_add_ddk25_cmd, server_sync, 28, 1);
CHECK_SIZE(struct pvr_srv_sync_record_add_ddk25_ret, 12);

/* MM */
CHECK_SIZE(struct pvr_srv_pmr_unref_unlock_pmr_cmd, 8);
CHECK_SIZE(struct pvr_srv_pmr_unref_unlock_pmr_ret, 4);
CHECK_SIZE(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd, 56);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd, size, 0, 8);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd,
            mapping_table, 8, 8);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd,
            annotation, 16, 8);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd,
            annotation_len, 24, 4);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd,
            log2_page_size, 28, 4);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd,
            num_phys_chunks, 32, 4);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd,
            num_virt_chunks, 36, 4);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd,
            pdump_flags, 40, 4);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd, pid, 44, 4);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_cmd, flags, 48, 8);
CHECK_SIZE(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_ret, 20);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_ret, pmr, 0, 8);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_ret, error, 8, 4);
CHECK_FIELD(struct pvr_srv_physmem_new_ram_backed_pmr_ddk25_ret,
            out_flags, 12, 8);
CHECK_SIZE(struct pvr_srv_devmem_int_ctx_create_ddk25_cmd, 1);
CHECK_SIZE(struct pvr_srv_devmem_int_ctx_create_ret, 24);
CHECK_FIELD(struct pvr_srv_devmem_int_ctx_create_ret, server_memctx, 0, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_ctx_create_ret,
            server_memctx_data, 8, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_ctx_create_ret, error, 16, 4);
CHECK_FIELD(struct pvr_srv_devmem_int_ctx_create_ret,
            cpu_cache_line_size, 20, 4);
CHECK_SIZE(struct pvr_srv_devmem_int_ctx_destroy_cmd, 8);
CHECK_SIZE(struct pvr_srv_devmem_int_heap_create_ddk25_cmd, 16);
CHECK_FIELD(struct pvr_srv_devmem_int_heap_create_ddk25_cmd,
            server_memctx, 0, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_heap_create_ddk25_cmd,
            heap_config_index, 8, 4);
CHECK_FIELD(struct pvr_srv_devmem_int_heap_create_ddk25_cmd, heap_index, 12, 4);
CHECK_SIZE(struct pvr_srv_devmem_int_heap_create_ret, 12);
CHECK_SIZE(struct pvr_srv_devmem_int_heap_destroy_cmd, 8);
CHECK_SIZE(struct pvr_srv_devmem_int_map_pmr_ddk25_cmd, 16);
CHECK_FIELD(struct pvr_srv_devmem_int_map_pmr_ddk25_cmd, pmr, 0, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_map_pmr_ddk25_cmd, reservation, 8, 8);
CHECK_SIZE(struct pvr_srv_devmem_int_unmap_pmr_cmd, 8);
CHECK_SIZE(struct pvr_srv_devmem_int_reserve_range_ddk25_cmd, 32);
CHECK_FIELD(struct pvr_srv_devmem_int_reserve_range_ddk25_cmd, addr, 0, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_reserve_range_ddk25_cmd, size, 8, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_reserve_range_ddk25_cmd,
            server_heap, 16, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_reserve_range_ddk25_cmd, flags, 24, 8);
CHECK_SIZE(struct pvr_srv_devmem_int_reserve_range_ret, 12);
CHECK_SIZE(struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk25_cmd, 40);
CHECK_FIELD(struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk25_cmd,
            addr, 0, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk25_cmd,
            size, 8, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk25_cmd,
            server_heap, 16, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk25_cmd,
            pmr, 24, 8);
CHECK_FIELD(struct pvr_srv_devmem_int_reserve_range_and_map_pmr_ddk25_cmd,
            flags, 32, 8);
CHECK_SIZE(struct pvr_srv_bridge_in_devmem_int_unreserve_range_cmd, 8);
CHECK_SIZE(struct pvr_srv_bridge_in_devmem_int_unreserve_range_ret, 4);
CHECK_SIZE(struct pvr_srv_heap_count_cmd, 4);
CHECK_SIZE(struct pvr_srv_heap_count_ret, 8);
CHECK_SIZE(struct pvr_srv_heap_cfg_details_cmd, 20);
CHECK_SIZE(struct pvr_srv_heap_cfg_details_ret, 44);
CHECK_SIZE(struct pvr_srv_devmemx_int_reserve_range_ddk25_cmd, 24);
CHECK_SIZE(struct pvr_srv_devmemx_int_map_pages_ddk25_cmd, 36);
CHECK_FIELD(struct pvr_srv_devmemx_int_map_pages_ddk25_cmd, flags, 28, 8);
CHECK_SIZE(struct pvr_srv_devmemx_int_unmap_pages_ddk25_cmd, 16);

/* DMABUF */
CHECK_SIZE(struct pvr_srv_phys_mem_import_dmabuf_cmd, 24);
CHECK_FIELD(struct pvr_srv_phys_mem_import_dmabuf_cmd, name, 0, 8);
CHECK_FIELD(struct pvr_srv_phys_mem_import_dmabuf_cmd, buffer_fd, 8, 4);
CHECK_FIELD(struct pvr_srv_phys_mem_import_dmabuf_cmd, name_size, 12, 4);
CHECK_FIELD(struct pvr_srv_phys_mem_import_dmabuf_cmd, flags, 16, 8);
CHECK_SIZE(struct pvr_srv_phys_mem_import_dmabuf_ret, 28);
CHECK_FIELD(struct pvr_srv_phys_mem_import_dmabuf_ret, align, 0, 8);
CHECK_FIELD(struct pvr_srv_phys_mem_import_dmabuf_ret, size, 8, 8);
CHECK_FIELD(struct pvr_srv_phys_mem_import_dmabuf_ret, pmr, 16, 8);
CHECK_FIELD(struct pvr_srv_phys_mem_import_dmabuf_ret, error, 24, 4);
CHECK_SIZE(struct pvr_srv_phys_mem_export_dmabuf_cmd, 8);
CHECK_SIZE(struct pvr_srv_phys_mem_export_dmabuf_ret, 8);
CHECK_FIELD(struct pvr_srv_phys_mem_export_dmabuf_ret, error, 0, 4);
CHECK_FIELD(struct pvr_srv_phys_mem_export_dmabuf_ret, fd, 4, 4);
CHECK_SIZE(struct pvr_srv_phys_mem_import_sparse_dmabuf_ddk25_cmd, 48);
CHECK_FIELD(struct pvr_srv_phys_mem_import_sparse_dmabuf_ddk25_cmd,
            chunk_size, 0, 8);
CHECK_FIELD(struct pvr_srv_phys_mem_import_sparse_dmabuf_ddk25_cmd,
            mapping_table, 8, 8);
CHECK_FIELD(struct pvr_srv_phys_mem_import_sparse_dmabuf_ddk25_cmd,
            name, 16, 8);
CHECK_FIELD(struct pvr_srv_phys_mem_import_sparse_dmabuf_ddk25_cmd,
            buffer_fd, 24, 4);
CHECK_FIELD(struct pvr_srv_phys_mem_import_sparse_dmabuf_ddk25_cmd,
            name_size, 28, 4);
CHECK_FIELD(struct pvr_srv_phys_mem_import_sparse_dmabuf_ddk25_cmd,
            num_phys_chunks, 32, 4);
CHECK_FIELD(struct pvr_srv_phys_mem_import_sparse_dmabuf_ddk25_cmd,
            num_virt_chunks, 36, 4);
CHECK_FIELD(struct pvr_srv_phys_mem_import_sparse_dmabuf_ddk25_cmd,
            flags, 40, 8);

/* RGXCMP */
CHECK_SIZE(struct pvr_srv_rgx_create_compute_context_ddk25_cmd, 56);
CHECK_FIELD(struct pvr_srv_rgx_create_compute_context_ddk25_cmd,
            robustness_address, 0, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_compute_context_ddk25_cmd,
            priv_data, 8, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_compute_context_ddk25_cmd,
            static_compute_context_state, 16, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_compute_context_ddk25_cmd,
            reset_framework_cmd, 24, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_compute_context_ddk25_cmd,
            priority, 32, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_compute_context_ddk25_cmd,
            static_compute_context_state_size, 36, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_compute_context_ddk25_cmd,
            context_flags, 40, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_compute_context_ddk25_cmd,
            reset_framework_cmd_size, 44, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_compute_context_ddk25_cmd,
            max_deadline_ms, 48, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_compute_context_ddk25_cmd,
            packed_ccb_size, 52, 4);
CHECK_SIZE(struct pvr_srv_rgx_create_compute_context_ret, 12);
CHECK_SIZE(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, 112);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, max_deadline_us, 0, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, compute_context, 8, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, client_update_offset, 16, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, client_update_value, 24, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, sync_pmr_flags, 32, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, cdm_cmd, 40, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, update_fence_name, 48, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd,
            client_update_ufo_sync_prim_block, 56, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, sync_pmrs, 64, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, check_fence, 72, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd,
            export_fence_to_signal, 76, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, update_timeline, 80, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, client_update_count, 84, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, cmd_size, 88, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, ext_job_ref, 92, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, num_work_groups, 96, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, num_work_items, 100, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, pdump_flags, 104, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_cmd, sync_pmr_count, 108, 4);
CHECK_SIZE(struct pvr_srv_rgx_kick_cdm_ddk25_ret, 12);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_ret, error, 0, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_ret, update_fence, 4, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_cdm_ddk25_ret, int_job_ref, 8, 4);

/* RGXTA3D */
CHECK_SIZE(struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd, 50);
CHECK_FIELD(struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd,
            vheap_table_dev_addr, 0, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd,
            mlists_reservation, 8, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd,
            pm_states_reservation, 16, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd,
            tail_ptrs_dev_addrs, 24, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd,
            hwrt_dataset, 32, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd,
            free_lists, 40, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_hwrt_dataset_ddk25_cmd, max_rts, 48, 2);
CHECK_SIZE(struct pvr_srv_rgx_create_hwrt_dataset_ret, 12);
CHECK_SIZE(struct pvr_srv_rgx_create_free_list_ddk25_cmd, 41);
CHECK_FIELD(struct pvr_srv_rgx_create_free_list_ddk25_cmd,
            free_list_and_state_reservation, 0, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_free_list_ddk25_cmd,
            mem_ctx_priv_data, 8, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_free_list_ddk25_cmd,
            global_free_list, 16, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_free_list_ddk25_cmd,
            grow_free_list_pages, 24, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_free_list_ddk25_cmd,
            grow_param_threshold, 28, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_free_list_ddk25_cmd,
            init_free_list_pages, 32, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_free_list_ddk25_cmd,
            max_free_list_pages, 36, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_free_list_ddk25_cmd,
            free_list_check, 40, 1);
CHECK_SIZE(struct pvr_srv_rgx_create_free_list_ret, 12);
CHECK_SIZE(struct pvr_srv_rgx_create_render_context_ddk25_cmd, 72);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            robustness_address, 0, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            priv_data, 8, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            frag_context_data, 16, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            framework_cmd, 24, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            geom_context_data, 32, 8);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            priority, 40, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            context_flags, 44, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            frag_context_data_size, 48, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            framework_cmd_size, 52, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            geom_context_data_size, 56, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            max_3d_deadline_ms, 60, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            max_ta_deadline_ms, 64, 4);
CHECK_FIELD(struct pvr_srv_rgx_create_render_context_ddk25_cmd,
            packed_ccb_size_u8888, 68, 4);
CHECK_SIZE(struct pvr_srv_rgx_create_render_context_ret, 12);
CHECK_SIZE(struct pvr_srv_rgx_kick_ta3d2_ddk25_cmd, 256);
#define CHECK_TA3D2(field, offset, size) \
   CHECK_FIELD(struct pvr_srv_rgx_kick_ta3d2_ddk25_cmd, field, offset, size)
CHECK_TA3D2(deadline, 0, 8);
CHECK_TA3D2(hw_rt_dataset, 8, 8);
CHECK_TA3D2(msaa_scratch_buffer, 16, 8);
CHECK_TA3D2(pr_fence_ufo_sync_prim_block, 24, 8);
CHECK_TA3D2(render_ctx, 32, 8);
CHECK_TA3D2(zs_buffer, 40, 8);
CHECK_TA3D2(client_3d_update_sync_offset, 48, 8);
CHECK_TA3D2(client_3d_update_value, 56, 8);
CHECK_TA3D2(client_ta_fence_sync_offset, 64, 8);
CHECK_TA3D2(client_ta_fence_value, 72, 8);
CHECK_TA3D2(client_ta_update_sync_offset, 80, 8);
CHECK_TA3D2(client_ta_update_value, 88, 8);
CHECK_TA3D2(sync_pmr_flags, 96, 8);
CHECK_TA3D2(cmd_3d, 104, 8);
CHECK_TA3D2(cmd_3d_pr, 112, 8);
CHECK_TA3D2(cmd_ta, 120, 8);
CHECK_TA3D2(update_fence_name, 128, 8);
CHECK_TA3D2(update_fence_name_3d, 136, 8);
CHECK_TA3D2(client_3d_update_sync_prim_block, 144, 8);
CHECK_TA3D2(client_ta_fence_sync_prim_block, 152, 8);
CHECK_TA3D2(client_ta_update_sync_prim_block, 160, 8);
CHECK_TA3D2(sync_pmrs, 168, 8);
CHECK_TA3D2(check_fence, 176, 4);
CHECK_TA3D2(check_fence_3d, 180, 4);
CHECK_TA3D2(update_timeline, 184, 4);
CHECK_TA3D2(update_timeline_3d, 188, 4);
CHECK_TA3D2(cmd_3d_size, 192, 4);
CHECK_TA3D2(cmd_3d_pr_size, 196, 4);
CHECK_TA3D2(client_3d_update_count, 200, 4);
CHECK_TA3D2(client_ta_fence_count, 204, 4);
CHECK_TA3D2(client_ta_update_count, 208, 4);
CHECK_TA3D2(ext_job_ref, 212, 4);
CHECK_TA3D2(num_draw_calls, 216, 4);
CHECK_TA3D2(num_indices, 220, 4);
CHECK_TA3D2(num_mrts, 224, 4);
CHECK_TA3D2(pdump_flags, 228, 4);
CHECK_TA3D2(client_pr_fence_ufo_sync_offset, 232, 4);
CHECK_TA3D2(client_pr_fence_value, 236, 4);
CHECK_TA3D2(render_target_size, 240, 4);
CHECK_TA3D2(sync_pmr_count, 244, 4);
CHECK_TA3D2(cmd_ta_size, 248, 4);
CHECK_TA3D2(abort, 252, 1);
CHECK_TA3D2(kick_3d, 253, 1);
CHECK_TA3D2(kick_pr, 254, 1);
CHECK_TA3D2(kick_ta, 255, 1);
CHECK_SIZE(struct pvr_srv_rgx_kick_ta3d2_ret, 12);
CHECK_FIELD(struct pvr_srv_rgx_kick_ta3d2_ret, error, 0, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_ta3d2_ret, update_fence, 4, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_ta3d2_ret, update_fence_3d, 8, 4);
CHECK_SIZE(struct pvr_volcanic_fwif_cmd_ta, 0xb0);
CHECK_SIZE(struct pvr_volcanic_fwif_cmd_3d_71, 0x248);

/* RGXKICKSYNC */
CHECK_SIZE(struct pvr_srv_rgx_kick_sync2_ddk25_cmd, 60);
CHECK_FIELD(struct pvr_srv_rgx_kick_sync2_ddk25_cmd, kick_sync_context, 0, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_sync2_ddk25_cmd,
            client_update_offset, 8, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_sync2_ddk25_cmd,
            client_update_value, 16, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_sync2_ddk25_cmd, update_fence_name, 24, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_sync2_ddk25_cmd,
            client_update_ufo_sync_prim_block, 32, 8);
CHECK_FIELD(struct pvr_srv_rgx_kick_sync2_ddk25_cmd, check_fence, 40, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_sync2_ddk25_cmd, update_timeline, 44, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_sync2_ddk25_cmd,
            client_update_count, 48, 4);
CHECK_FIELD(struct pvr_srv_rgx_kick_sync2_ddk25_cmd, ext_job_ref, 52, 4);
CHECK_SIZE(struct pvr_srv_rgx_kick_sync2_ddk25_ret, 8);

/* Timeline and fence ioctl payloads */
CHECK_SIZE(struct drm_srvkm_sync_rename_data, 32);
CHECK_SIZE(struct drm_srvkm_sw_sync_create_fence_data, 48);
CHECK_FIELD(struct drm_srvkm_sw_sync_create_fence_data, name, 0, 32);
CHECK_FIELD(struct drm_srvkm_sw_sync_create_fence_data, fence, 0x20, 4);
CHECK_FIELD(struct drm_srvkm_sw_sync_create_fence_data, sync_pt_idx, 0x28, 8);
CHECK_SIZE(struct drm_srvkm_sw_timeline_advance_data, 8);

static_assert(DRM_IOCTL_SRVKM_CMD == 0xC0206440U, "bridge ioctl");
static_assert(DRM_IOCTL_SRVKM_INIT == 0xC0046445U, "init ioctl");
static_assert(DRM_IOCTL_SRVKM_SYNC_RENAME_CMD == 0x40206441U, "rename");
static_assert(DRM_IOCTL_SRVKM_SYNC_FORCE_SW_ONLY_CMD == 0x6442U, "sw only");
static_assert(DRM_IOCTL_SRVKM_SW_SYNC_CREATE_FENCE_CMD == 0xC0306443U,
              "create sw fence");
static_assert(DRM_IOCTL_SRVKM_SW_SYNC_INC_CMD == 0x80086444U, "advance");
static_assert(DRM_IOCTL_SRVKM_SYNC_FORCE_EXP_ONLY_CMD == 0xC0306446U,
              "export only");
static_assert(DRM_IOCTL_SRVKM_SYNC_CREATE_EXPORT_FENCE_CMD == 0xC0306447U,
              "create export fence");

/* Compute command */
#define CHECK_CDM(field, offset, size) \
   CHECK_FIELD(struct pvr_volcanic_fwif_cmd_cdm_ddk25, field, offset, size)
CHECK_SIZE(struct pvr_volcanic_fwif_cmd_cdm_ddk25, 0x78);
CHECK_CDM(frame_num, 0x00, 4);
CHECK_CDM(tpu_border_colour_table, 0x08, 8);
CHECK_CDM(tpu_yuv_csc_coeff, 0x10, 8);
CHECK_CDM(cdm_ctrl_stream_base, 0x18, 8);
CHECK_CDM(cdm_context_state_base, 0x20, 8);
CHECK_CDM(usc_shared_alloc, 0x28, 8);
CHECK_CDM(cdm_snapshot_buffer, 0x30, 8);
CHECK_CDM(cdm_item, 0x38, 4);
CHECK_CDM(flags, 0x40, 4);
CHECK_CDM(task_override, 0x44, 4);
CHECK_CDM(usc_task_range_limit, 0x48, 4);
CHECK_CDM(usc_task_stride, 0x4c, 4);
CHECK_CDM(secure_csw, 0x58, 32);

/* =========================================================================
 * Fake kernel
 * ========================================================================= */

#define RENDER_FD 42
#define TIMELINE_FD 43

#define GLOBAL_EVENT ((void *)(uintptr_t)0x1100U)
#define OS_EVENT ((void *)(uintptr_t)0x2200U)
#define COMPUTE_CTX ((void *)(uintptr_t)0x3300U)

#define MAX_CALLS 32U

struct bridge_call {
   uint32_t group;
   uint32_t func;
   uint32_t in_size;
   uint32_t out_size;
   uint8_t in[256];
};

static struct {
   struct bridge_call calls[MAX_CALLS];
   uint32_t call_count;

   uint64_t bvnc;
   /* Consecutive connect errors, terminated by PVR_SRV_OK. */
   enum pvr_srv_error connect_errors[3];
   uint32_t connect_count;

   enum pvr_srv_error open_error;
   enum pvr_srv_error wait_error;
   uint32_t kick_retries;
   int32_t kick_fence;

   /* What the kick's pointers referred to. */
   uint8_t kick_cmd[256];
   uint32_t kick_cmd_size;
   char kick_fence_name[32];

   unsigned long last_timeline_ioctl;
   char timeline_name[32];

   int signaled_fd;
   uint64_t retry_deadline;
} g;

static void reset(void)
{
   memset(&g, 0, sizeof(g));
   g.kick_fence = -1;
   g.signaled_fd = -2;
   g.retry_deadline = UINT64_MAX;
}

static uint32_t rd32(const uint8_t *data, uint32_t offset)
{
   uint32_t v;
   memcpy(&v, data + offset, sizeof(v));
   return v;
}

static uint64_t rd64(const uint8_t *data, uint32_t offset)
{
   uint64_t v;
   memcpy(&v, data + offset, sizeof(v));
   return v;
}

static void wr32(uint8_t *data, uint32_t offset, uint32_t v)
{
   memcpy(data + offset, &v, sizeof(v));
}

static void wr64(uint8_t *data, uint32_t offset, uint64_t v)
{
   memcpy(data + offset, &v, sizeof(v));
}

/* Sizes the kernel requires, written as raw numbers on purpose. */
static const struct {
   uint32_t group, func, in_size, out_size;
} bridge_table[] = {
   { 1, 0, 16, 17 },    { 1, 1, 0, 4 },     { 1, 2, 0, 12 },
   { 1, 3, 8, 4 },      { 1, 4, 8, 12 },    { 1, 6, 8, 4 },
   { 1, 13, 16, 4 },    { 2, 0, 0, 28 },    { 2, 2, 16, 4 },
   { 6, 7, 8, 4 },      { 6, 8, 56, 20 },   { 6, 9, 1, 24 },
   { 6, 10, 8, 4 },     { 6, 11, 16, 12 },  { 6, 12, 8, 4 },
   { 6, 13, 16, 4 },    { 6, 14, 8, 4 },    { 6, 16, 40, 12 },
   { 6, 17, 8, 4 },     { 6, 22, 4, 8 },    { 6, 24, 20, 44 },
   { 6, 30, 24, 12 },   { 6, 31, 8, 4 },    { 6, 32, 36, 4 },
   { 6, 33, 16, 4 },    { 11, 0, 24, 28 },  { 11, 1, 8, 8 },
   { 129, 0, 56, 12 },  { 129, 1, 8, 4 },   { 129, 8, 112, 12 },
   { 130, 0, 8, 4 },    { 130, 5, 8, 4 },   { 130, 6, 8, 4 },
   { 130, 10, 256, 12 }, { 130, 11, 50, 12 }, { 130, 12, 41, 12 },
   { 130, 13, 72, 12 },
};

static void bridge(const struct drm_srvkm_cmd *cmd)
{
   const uint8_t *in = (const uint8_t *)(uintptr_t)cmd->in_data_ptr;
   uint8_t *out = (uint8_t *)(uintptr_t)cmd->out_data_ptr;
   struct bridge_call *call;
   bool found = false;

   for (unsigned i = 0U; i < ARRAY_SIZE(bridge_table); i++) {
      if (bridge_table[i].group == cmd->bridge_id &&
          bridge_table[i].func == cmd->bridge_func_id) {
         assert(bridge_table[i].in_size == cmd->in_data_size);
         assert(bridge_table[i].out_size == cmd->out_data_size);
         found = true;
      }
   }
   assert(found);

   assert(g.call_count < MAX_CALLS);
   call = &g.calls[g.call_count++];
   call->group = cmd->bridge_id;
   call->func = cmd->bridge_func_id;
   call->in_size = cmd->in_data_size;
   call->out_size = cmd->out_data_size;
   if (cmd->in_data_size)
      memcpy(call->in, in, cmd->in_data_size);

   memset(out, 0, cmd->out_data_size);

   switch ((cmd->bridge_id << 8) | cmd->bridge_func_id) {
   case (1 << 8) | 0:
      wr64(out, 0, g.bvnc);
      wr32(out, 8, g.connect_errors[g.connect_count++]);
      out[16] = 64U;
      break;
   case (1 << 8) | 2:
      wr64(out, 0, (uintptr_t)GLOBAL_EVENT);
      break;
   case (1 << 8) | 4:
      assert(rd64(in, 0) == (uintptr_t)GLOBAL_EVENT);
      wr64(out, 0, (uintptr_t)OS_EVENT);
      wr32(out, 8, g.open_error);
      break;
   case (1 << 8) | 13:
      wr32(out, 0, g.wait_error);
      break;
   case (6 << 8) | 8:
      wr64(out, 0, 0xabc0U);
      wr64(out, 12, 0x123456789abcdef0ULL);
      break;
   case (6 << 8) | 9:
      wr64(out, 0, 0x5000U);
      wr64(out, 8, 0x6000U);
      wr32(out, 20, 64U);
      break;
   case (11 << 8) | 0:
      wr64(out, 0, 0x1000U);
      wr64(out, 8, 0x20000U);
      wr64(out, 16, 0xdef0U);
      break;
   case (11 << 8) | 1:
      wr32(out, 4, 77U);
      break;
   case (129 << 8) | 8:
      if (g.kick_retries) {
         g.kick_retries--;
         wr32(out, 0, 25U);
         wr32(out, 4, UINT32_MAX);
         break;
      }
      g.kick_cmd_size = rd32(in, 88);
      assert(g.kick_cmd_size <= sizeof(g.kick_cmd));
      memcpy(g.kick_cmd,
             (const void *)(uintptr_t)rd64(in, 40),
             g.kick_cmd_size);
      memcpy(g.kick_fence_name,
             (const void *)(uintptr_t)rd64(in, 48),
             sizeof(g.kick_fence_name));
      wr32(out, 4, (uint32_t)g.kick_fence);
      break;
   case (129 << 8) | 0:
      wr64(out, 0, (uintptr_t)COMPUTE_CTX);
      break;
   default:
      break;
   }
}

int __wrap_drmIoctl(int fd, unsigned long request, void *arg);
int __wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   if (fd == RENDER_FD) {
      assert(request == DRM_IOCTL_SRVKM_CMD);
      bridge(arg);
      return 0;
   }

   assert(fd == TIMELINE_FD);
   g.last_timeline_ioctl = request;
   if (request == 0x40206441U) {
      memcpy(g.timeline_name, arg, sizeof(g.timeline_name));
   } else if (request == 0xC0306443U) {
      wr32(arg, 0x20, 91U);
      wr64(arg, 0x28, 5U);
   } else if (request == 0x80086444U) {
      wr64(arg, 0, 6U);
   } else {
      assert(request == 0x6442U);
      assert(!arg);
   }

   return 0;
}

/* =========================================================================
 * Parts of the winsys which aren't under test
 * ========================================================================= */

uint64_t pvr_srv_kick_retry_deadline_ns(void)
{
   return g.retry_deadline;
}

void pvr_srv_sync_finish(struct vk_device *device UNUSED,
                         struct vk_sync *sync UNUSED)
{
   UNREACHABLE("Not used by the test");
}

void pvr_srv_set_sync_payload(struct pvr_srv_sync *srv_sync UNUSED, int payload)
{
   g.signaled_fd = payload;
}

VkResult pvr_srv_winsys_buffer_create(struct pvr_winsys *ws UNUSED,
                                      uint64_t size UNUSED,
                                      uint64_t alignment UNUSED,
                                      enum pvr_winsys_bo_type type UNUSED,
                                      uint32_t ws_flags UNUSED,
                                      struct pvr_winsys_bo **const bo_out UNUSED)
{
   UNREACHABLE("Only used by CSF4");
}

void pvr_srv_winsys_buffer_destroy(struct pvr_winsys_bo *bo UNUSED)
{
   UNREACHABLE("Only used by CSF4");
}

VkResult pvr_srv_winsys_buffer_map(struct pvr_winsys_bo *bo UNUSED,
                                   void *base_addr UNUSED)
{
   UNREACHABLE("Only used by CSF4");
}

VkResult pvr_srv_winsys_buffer_unmap(struct pvr_winsys_bo *bo UNUSED,
                                     bool reserve UNUSED)
{
   UNREACHABLE("Only used by CSF4");
}

VkResult pvr_srv_winsys_heap_alloc(struct pvr_winsys_heap *heap UNUSED,
                                   uint64_t size UNUSED,
                                   uint64_t alignment UNUSED,
                                   struct pvr_winsys_vma **const vma_out UNUSED)
{
   UNREACHABLE("Only used by CSF4");
}

void pvr_srv_winsys_heap_free(struct pvr_winsys_vma *vma UNUSED)
{
   UNREACHABLE("Only used by CSF4");
}

VkResult pvr_srv_winsys_vma_map(struct pvr_winsys_vma *vma UNUSED,
                                struct pvr_winsys_bo *bo UNUSED,
                                uint64_t offset UNUSED,
                                uint64_t size UNUSED,
                                pvr_dev_addr_t *dev_addr_out UNUSED)
{
   UNREACHABLE("Only used by CSF4");
}

void pvr_srv_winsys_vma_unmap(struct pvr_winsys_vma *vma UNUSED)
{
   UNREACHABLE("Only used by CSF4");
}

void pvr_srv_winsys_bo_free_unquiesced_host(struct pvr_winsys *ws UNUSED,
                                            struct pvr_winsys_bo *bo UNUSED,
                                            struct pvr_winsys_vma *vma UNUSED,
                                            bool bo_mapped UNUSED)
{
   UNREACHABLE("Only used by CSF4");
}

/* =========================================================================
 * Tests
 * ========================================================================= */

static const struct pvr_srv_abi *abi25(void)
{
   const struct pvr_srv_abi *abi = pvr_srv_lookup_abi(25U, 3U, 6908880U);

   assert(abi);
   return abi;
}

static const struct pvr_srv_abi *abi26(void)
{
   const struct pvr_srv_abi *abi = pvr_srv_lookup_abi(26U, 1U, 6967606U);

   assert(abi);
   return abi;
}

static struct pvr_device_info dev_info(uint32_t b, uint32_t v, uint32_t n, uint32_t c)
{
   struct pvr_device_info info;

   assert(!pvr_device_info_init(&info, PVR_BVNC_PACK(b, v, n, c)));
   return info;
}

static void test_connect(void)
{
   const uint64_t bvnc_dxt = PVR_BVNC_PACK(71, 2, 2448, 1212);
   bool ddk26_release = true;
   uint64_t bvnc = 0U;

   static_assert(PVR_SRV_DDK_VERSION(25, 3) == 0x00190003U, "version");
   static_assert(PVR_SRV_DDK25_VERSION_BUILD == 6908880U, "build");
   static_assert(PVR_SRV_DDK25_BUILD_OPTIONS == 0x80020018U, "options");
   /* The part of the options which the kernel compares. */
   static_assert((PVR_SRV_DDK25_BUILD_OPTIONS & 0x0083BFFBU) == 0x00020018U,
                 "options");

   reset();
   g.bvnc = bvnc_dxt;
   assert(pvr_srv_connection_create(RENDER_FD, abi25(), &bvnc, &ddk26_release) ==
          VK_SUCCESS);
   assert(bvnc == bvnc_dxt);
   assert(!ddk26_release);
   assert(g.call_count == 1U);
   assert(rd32(g.calls[0].in, 0) == 0x80020018U);
   assert(rd32(g.calls[0].in, 4) == 6908880U);
   assert(rd32(g.calls[0].in, 8) == 0x00190003U);
   assert(rd32(g.calls[0].in, 12) == PVR_SRV_FLAGS_CLIENT_64BIT_COMPAT);

   /* A 25.3 kernel with other build options isn't known to be compatible. */
   reset();
   g.connect_errors[0] = PVR_SRV_ERROR_BUILD_OPTIONS_MISMATCH;
   assert(pvr_srv_connection_create(RENDER_FD, abi25(), &bvnc, &ddk26_release) !=
          VK_SUCCESS);
   assert(g.call_count == 1U);

   reset();
   g.connect_errors[0] = PVR_SRV_ERROR_DDK_VERSION_MISMATCH;
   assert(pvr_srv_connection_create(RENDER_FD, abi25(), &bvnc, &ddk26_release) !=
          VK_SUCCESS);
   assert(g.call_count == 1U);

   reset();
   pvr_srv_connection_destroy(RENDER_FD);
   assert(g.call_count == 1U);
   assert(g.calls[0].group == 1U && g.calls[0].func == 1U);
}

static void test_connect_ddk26(void)
{
   const uint64_t bvnc_cxtp = PVR_BVNC_PACK(70, 3, 2448, 1042);
   const struct pvr_device_info cxtp = dev_info(70, 3, 2448, 1042);
   bool ddk26_release = false;
   uint64_t bvnc = 0U;

   static_assert(PVR_SRV_DDK_VERSION(26, 1) == 0x001A0001U, "version");
   static_assert(PVR_SRV_DDK26_VERSION_BUILD == 6967606U, "build");
   static_assert(PVR_SRV_DDK26_BUILD_OPTIONS_RELEASE == 0x80020010U, "options");
   static_assert(PVR_SRV_DDK26_BUILD_OPTIONS == 0x80020018U, "options");

   assert(abi26()->build_options == 0x80020010U);
   assert(abi26()->fallback_build_options == 0x80020018U);
   assert(abi26()->has_event_object_bridge);
   assert(abi26()->has_timeline_rename);
   assert(abi25()->fallback_build_options == 0U);

   /* Release builds are tried first, and use the 144 byte compute command. */
   reset();
   g.bvnc = bvnc_cxtp;
   assert(pvr_srv_connection_create(RENDER_FD, abi26(), &bvnc, &ddk26_release) ==
          VK_SUCCESS);
   assert(bvnc == bvnc_cxtp);
   assert(ddk26_release);
   assert(g.call_count == 1U);
   assert(rd32(g.calls[0].in, 0) == 0x80020010U);
   assert(rd32(g.calls[0].in, 4) == 6967606U);
   assert(rd32(g.calls[0].in, 8) == 0x001A0001U);
   assert(rd32(g.calls[0].in, 12) == PVR_SRV_FLAGS_CLIENT_64BIT_COMPAT);
   assert(pvr_volcanic_srv_get_cdm_layout(abi26(), &cxtp, ddk26_release) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4_V2);

   /* Other builds are the fallback. Only the options change. */
   reset();
   g.bvnc = bvnc_cxtp;
   g.connect_errors[0] = PVR_SRV_ERROR_BUILD_OPTIONS_MISMATCH;
   bvnc = 0U;
   assert(pvr_srv_connection_create(RENDER_FD, abi26(), &bvnc, &ddk26_release) ==
          VK_SUCCESS);
   assert(bvnc == bvnc_cxtp);
   assert(!ddk26_release);
   assert(g.call_count == 2U);
   assert(rd32(g.calls[0].in, 0) == 0x80020010U);
   assert(rd32(g.calls[1].in, 0) == 0x80020018U);
   assert(!memcmp(g.calls[0].in + 4, g.calls[1].in + 4, 12U));
   assert(pvr_volcanic_srv_get_cdm_layout(abi26(), &cxtp, ddk26_release) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4);

   /* There is no third attempt. */
   reset();
   g.connect_errors[0] = PVR_SRV_ERROR_BUILD_OPTIONS_MISMATCH;
   g.connect_errors[1] = PVR_SRV_ERROR_BUILD_OPTIONS_MISMATCH;
   assert(pvr_srv_connection_create(RENDER_FD, abi26(), &bvnc, &ddk26_release) !=
          VK_SUCCESS);
   assert(g.call_count == 2U);

   /* Other options don't help with other errors. */
   reset();
   g.connect_errors[0] = PVR_SRV_ERROR_DDK_VERSION_MISMATCH;
   assert(pvr_srv_connection_create(RENDER_FD, abi26(), &bvnc, &ddk26_release) !=
          VK_SUCCESS);
   assert(g.call_count == 1U);
}

static void test_memory(void)
{
   const struct pvr_srv_abi *abi = abi25();
   const pvr_dev_addr_t addr = PVR_DEV_ADDR(0x8000010000ULL);
   void *memctx, *memctx_data, *handle;
   uint64_t size, align;
   int fd;

   /* The second handle is the one contexts and free lists are created with. */
   reset();
   assert(pvr_srv_int_ctx_create(RENDER_FD, abi, &memctx, &memctx_data) ==
          VK_SUCCESS);
   assert(memctx == (void *)(uintptr_t)0x5000U);
   assert(memctx_data == (void *)(uintptr_t)0x6000U);

   reset();
   assert(pvr_srv_alloc_pmr(RENDER_FD, abi, 0x4000U, 0x4000U, 1U, 1U, 14U,
                            0x1122334455667788ULL, 1234U, &handle) ==
          VK_SUCCESS);
   assert(handle == (void *)(uintptr_t)0xabc0U);
   assert(rd64(g.calls[0].in, 0) == 0x4000U);
   assert(rd32(g.calls[0].in, 28) == 14U);
   assert(rd32(g.calls[0].in, 32) == 1U);
   assert(rd32(g.calls[0].in, 36) == 1U);
   assert(rd32(g.calls[0].in, 44) == 1234U);
   assert(rd64(g.calls[0].in, 48) == 0x1122334455667788ULL);

   reset();
   assert(pvr_srv_devmem_int_reserve_range_and_map_pmr(RENDER_FD,
                                                       abi,
                                                       (void *)0x10,
                                                       addr,
                                                       0x4000U,
                                                       (void *)0x20,
                                                       0x33U,
                                                       &handle) == VK_SUCCESS);
   assert(rd64(g.calls[0].in, 0) == addr.addr);
   assert(rd64(g.calls[0].in, 8) == 0x4000U);
   assert(rd64(g.calls[0].in, 16) == 0x10U);
   assert(rd64(g.calls[0].in, 24) == 0x20U);
   assert(rd64(g.calls[0].in, 32) == 0x33U);

   /* These only need the size and ID checks of the fake kernel. */
   reset();
   assert(pvr_srv_int_heap_create(RENDER_FD, abi, 3U, addr, 0x1000U, 12U,
                                  memctx, &handle) == VK_SUCCESS);
   assert(rd32(g.calls[0].in, 12) == 3U);
   assert(pvr_srv_int_reserve_addr(RENDER_FD, abi, handle, addr, 0x1000U,
                                   &handle) == VK_SUCCESS);
   assert(pvr_srv_int_map_pages(RENDER_FD, abi, handle, handle, 1U, 0U, 0U,
                                addr) == VK_SUCCESS);
   pvr_srv_int_unmap_pages(RENDER_FD, abi, handle, addr, 1U);
   assert(pvr_srv_int_map_pmr(RENDER_FD, abi, handle, handle, handle, 0U,
                              &handle) == VK_SUCCESS);
   pvr_srv_int_unmap_pmr(RENDER_FD, abi, handle);
   pvr_srv_int_unreserve_addr(RENDER_FD, abi, handle);
   pvr_srv_devmem_int_unreserve_range(RENDER_FD, abi, handle);
   pvr_srv_free_pmr(RENDER_FD, abi, handle);
   pvr_srv_int_heap_destroy(RENDER_FD, abi, handle);
   pvr_srv_int_ctx_destroy(RENDER_FD, abi, memctx);
   assert(g.call_count == 11U);

   reset();
   assert(pvr_srv_physmem_import_dmabuf(RENDER_FD, abi, 55, 0x99U, &handle,
                                        &size, &align) == VK_SUCCESS);
   assert(rd32(g.calls[0].in, 8) == 55U);
   assert(rd64(g.calls[0].in, 16) == 0x99U);
   assert(handle == (void *)(uintptr_t)0xdef0U);
   assert(size == 0x20000U && align == 0x1000U);
   assert(pvr_srv_physmem_export_dmabuf(RENDER_FD, abi, handle, &fd) ==
          VK_SUCCESS);
   assert(fd == 77);
}

static void test_event_object(const struct pvr_srv_abi *abi)
{
   void *global_event = NULL, *os_event = NULL;
   struct pvr_srv_winsys srv_ws = { .abi = abi, .base.render_fd = RENDER_FD };

   reset();
   assert(pvr_srv_event_object_open(RENDER_FD, abi, &global_event,
                                    &os_event) == VK_SUCCESS);
   assert(global_event == GLOBAL_EVENT && os_event == OS_EVENT);
   assert(g.call_count == 2U);
   assert(g.calls[0].group == 1U && g.calls[0].func == 2U);
   assert(g.calls[1].group == 1U && g.calls[1].func == 4U);

   reset();
   assert(pvr_srv_event_object_wait(RENDER_FD, os_event, 1234U) == VK_SUCCESS);
   assert(g.calls[0].group == 1U && g.calls[0].func == 13U);
   assert(rd64(g.calls[0].in, 0) == 1234U);
   assert(rd64(g.calls[0].in, 8) == (uintptr_t)OS_EVENT);
   g.wait_error = PVR_SRV_ERROR_TIMEOUT;
   assert(pvr_srv_event_object_wait(RENDER_FD, os_event, 0U) == VK_TIMEOUT);
   g.wait_error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED;
   assert(pvr_srv_event_object_wait(RENDER_FD, os_event, 0U) ==
          VK_ERROR_UNKNOWN);

   /* A full client CCB waits on the event object. */
   reset();
   srv_ws.os_event = os_event;
   pvr_srv_wait_kick_retry(&srv_ws);
   assert(g.call_count == 1U);
   assert(g.calls[0].group == 1U && g.calls[0].func == 13U);
   assert(rd64(g.calls[0].in, 8) == (uintptr_t)OS_EVENT);

   reset();
   pvr_srv_event_object_close(RENDER_FD, global_event, os_event);
   assert(g.call_count == 2U);
   assert(g.calls[0].func == 6U);
   assert(rd64(g.calls[0].in, 0) == (uintptr_t)OS_EVENT);
   assert(g.calls[1].func == 3U);
   assert(rd64(g.calls[1].in, 0) == (uintptr_t)GLOBAL_EVENT);

   /* The global event object isn't leaked if opening it fails. */
   reset();
   global_event = os_event = NULL;
   g.open_error = PVR_SRV_ERROR_BRIDGE_CALL_FAILED;
   assert(pvr_srv_event_object_open(RENDER_FD, abi, &global_event,
                                    &os_event) != VK_SUCCESS);
   assert(!global_event && !os_event);
   assert(g.call_count == 3U && g.calls[2].func == 3U);

   /* The function IDs aren't known for DDK 1.17. */
   reset();
   assert(pvr_srv_event_object_open(RENDER_FD,
                                    pvr_srv_lookup_abi(1U, 17U, 0U),
                                    &global_event,
                                    &os_event) == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(g.call_count == 0U);

   /* Without an event object there is nothing to wait for. */
   srv_ws.os_event = NULL;
   pvr_srv_wait_kick_retry(&srv_ws);
   assert(g.call_count == 0U);
}

static void test_timeline(const struct pvr_srv_abi *abi)
{
   struct pvr_srv_winsys srv_ws = { .abi = abi };
   uint64_t sync_pt = 0U;
   int fd = -1;

   reset();
   pvr_srv_set_timeline_name(&srv_ws, TIMELINE_FD, "freepvr-cdm");
   assert(g.last_timeline_ioctl == 0x40206441U);
   assert(!strcmp(g.timeline_name, "freepvr-cdm"));

   /* Always terminated. */
   assert(pvr_srv_rename_timeline(TIMELINE_FD,
                                  "0123456789012345678901234567890123456789") ==
          VK_SUCCESS);
   assert(strlen(g.timeline_name) == 31U);

   reset();
   srv_ws.abi = pvr_srv_lookup_abi(1U, 17U, 0U);
   pvr_srv_set_timeline_name(&srv_ws, TIMELINE_FD, "freepvr-cdm");
   assert(g.last_timeline_ioctl == 0U);

   assert(pvr_srv_set_timeline_sw_only(TIMELINE_FD) == VK_SUCCESS);
   assert(pvr_srv_create_sw_fence(TIMELINE_FD, &fd, &sync_pt) == VK_SUCCESS);
   assert(fd == 91 && sync_pt == 5U);
   assert(pvr_srv_sw_sync_timeline_increment(TIMELINE_FD, &sync_pt) ==
          VK_SUCCESS);
   assert(sync_pt == 6U);
}

static void test_shared_alloc(void)
{
   /* Written as raw numbers on purpose, the unit is 64 dwords and not bytes. */
   static const struct {
      uint32_t dwords, field;
   } cases[] = {
      { 0U, 0U },
      { 1U, 1U << 13 },
      { 64U, 1U << 13 },
      { 65U, 2U << 13 },
      { 128U, 2U << 13 },
      { 129U, 3U << 13 },
      /* The most the driver allocates. */
      { 512U, 8U << 13 },
      { 2048U, 32U << 13 },
   };

   static_assert(PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_MAX_DWORDS == 2048U,
                 "limit");

   for (unsigned i = 0U; i < ARRAY_SIZE(cases); i++) {
      assert(pvr_volcanic_cdm_ddk25_shared_alloc(cases[i].dwords) ==
             cases[i].field);
   }

   /* Always enough, and never a whole unit too much. */
   for (uint32_t dwords = 0U;
        dwords <= PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_MAX_DWORDS;
        dwords++) {
      const uint32_t field = pvr_volcanic_cdm_ddk25_shared_alloc(dwords);
      const uint32_t allocated = (field >> 13) * 64U;

      assert(!(field & ~0x3fe000U));
      assert(allocated >= dwords && allocated < dwords + 64U);
   }
}

static void test_cdm_build(void)
{
   const struct pvr_volcanic_cdm_ddk25_info base = {
      .frame_num = 7U,
      .border_colour_table = 0x2000040000ULL,
      .yuv_csc_coeff_addr = 0x8000000080ULL,
      .ctrl_stream_addr = 0x8001234500ULL,
      .context_state_addr = 0x8002000800ULL,
      .snapshot_buffer_addr = 0x8002000000ULL,
      .shared_dwords = 200U,
      .prevent_all_overlap = true,
   };
   struct pvr_volcanic_fwif_cmd_cdm_ddk25 cmd;
   struct pvr_volcanic_cdm_ddk25_info info;
   const uint8_t *raw = (const uint8_t *)&cmd;
   static const struct {
      uint32_t stride, limit;
   } strides[] = {
      { 0U, 0U },       { 1U, 61U },     { 0x100U, 61U },   { 0x10cU, 61U },
      { 0x10dU, 60U },  { 0x200U, 32U }, { 0x4000U, 1U },
   };

   /* Padding and unused fields must be cleared. */
   memset(&cmd, 0xff, sizeof(cmd));
   assert(pvr_volcanic_cdm_ddk25_build(&base, &cmd));
   assert(rd32(raw, 0x00) == 7U);
   assert(rd32(raw, 0x04) == 0U);
   assert(rd64(raw, 0x08) == 0x2000040000ULL);
   assert(rd64(raw, 0x10) == 0x2000000020ULL);
   assert(rd64(raw, 0x18) == 0x8001234500ULL);
   assert(rd64(raw, 0x20) == 0x8002000800ULL);
   assert(rd64(raw, 0x28) == 4U << 13);
   assert(rd64(raw, 0x30) == 0x8002000000ULL);
   assert(rd64(raw, 0x38) == 0U);
   assert(rd32(raw, 0x40) == 0x12U);
   assert(rd32(raw, 0x44) == 0U);
   assert(rd32(raw, 0x48) == 0U);
   assert(rd32(raw, 0x4c) == 0U);
   for (unsigned off = 0x50U; off < 0x78U; off += 4U)
      assert(rd32(raw, off) == 0U);

   info = base;
   info.prevent_all_overlap = false;
   assert(pvr_volcanic_cdm_ddk25_build(&info, &cmd));
   assert(cmd.flags == 0x10U);

   for (unsigned i = 0U; i < ARRAY_SIZE(strides); i++) {
      info = base;
      info.task_stride = strides[i].stride;
      assert(pvr_volcanic_cdm_ddk25_build(&info, &cmd));
      assert(rd32(raw, 0x48) == strides[i].limit);
      assert(rd32(raw, 0x4c) == strides[i].stride);
   }

   info = base;
   info.task_stride = 0x4001U;
   assert(!pvr_volcanic_cdm_ddk25_build(&info, &cmd));

   info = base;
   info.shared_dwords = PVR_VOLCANIC_CDM_DDK25_SHARED_ALLOC_MAX_DWORDS;
   assert(pvr_volcanic_cdm_ddk25_build(&info, &cmd));
   info.shared_dwords++;
   assert(!pvr_volcanic_cdm_ddk25_build(&info, &cmd));
   info.shared_dwords = UINT32_MAX;
   assert(!pvr_volcanic_cdm_ddk25_build(&info, &cmd));

   info = base;
   info.snapshot_buffer_addr += 64U;
   assert(!pvr_volcanic_cdm_ddk25_build(&info, &cmd));
   info.snapshot_buffer_addr = 0U;
   assert(!pvr_volcanic_cdm_ddk25_build(&info, &cmd));
   info = base;
   info.context_state_addr = 0U;
   assert(!pvr_volcanic_cdm_ddk25_build(&info, &cmd));
   info = base;
   info.ctrl_stream_addr = 0U;
   assert(!pvr_volcanic_cdm_ddk25_build(&info, &cmd));
}

static void test_layout_gate(void)
{
   const struct pvr_device_info dxt = dev_info(71, 2, 2448, 1212);
   const struct pvr_device_info cxtp = dev_info(70, 3, 2448, 1042);
   struct pvr_device_info other = dxt;
   struct pvr_srv_abi future = *abi25();

   assert(pvr_volcanic_srv_get_cdm_layout(abi25(), &dxt, false) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF5_DDK25);

   /* Unchanged. */
   assert(pvr_volcanic_srv_get_cdm_layout(abi26(), &dxt, false) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF5_DDK26);
   assert(pvr_volcanic_srv_get_cdm_layout(abi25(), &cxtp, false) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4);
   assert(pvr_volcanic_srv_get_cdm_layout(abi26(), &cxtp, false) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4);
   assert(pvr_volcanic_srv_get_cdm_layout(abi26(), &cxtp, true) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_CSF4_V2);

   /* Other cores with the same control stream format. */
   other.ident.v = 3U;
   other.ident.n = 3672U;
   other.ident.c = 2084U;
   assert(pvr_volcanic_srv_get_cdm_layout(abi25(), &other, false) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED);
   other = dxt;
   other.features.cdm_control_stream_format = 6U;
   assert(pvr_volcanic_srv_get_cdm_layout(abi25(), &other, false) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED);
   assert(pvr_volcanic_srv_get_cdm_layout(abi26(), &other, false) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED);

   /* Other DDKs, which the lookup table doesn't return in the first place. */
   assert(!pvr_srv_lookup_abi(25U, 3U, 6908881U));
   assert(!pvr_srv_lookup_abi(25U, 4U, 6908880U));
   future.ddk_build++;
   assert(pvr_volcanic_srv_get_cdm_layout(&future, &dxt, false) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED);
   future.ddk_major = 27U;
   assert(pvr_volcanic_srv_get_cdm_layout(&future, &dxt, false) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED);
   assert(pvr_volcanic_srv_get_cdm_layout(&future, &cxtp, true) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED);
   assert(pvr_volcanic_srv_get_cdm_layout(pvr_srv_lookup_abi(1U, 17U, 0U),
                                          &dxt,
                                          false) ==
          PVR_VOLCANIC_SRV_CDM_LAYOUT_UNSUPPORTED);
}

static void test_compute_context(void)
{
   uint8_t state[120] = { 0 };
   void *ctx = NULL;

   reset();
   assert(pvr_srv_rgx_create_compute_context(RENDER_FD, abi25(), 1U, 0U, NULL,
                                             (void *)0x6000, sizeof(state),
                                             state, 0x77U, 0x5U, 0x9000U,
                                             100U, &ctx) == VK_SUCCESS);
   assert(ctx == COMPUTE_CTX);
   assert(rd64(g.calls[0].in, 0) == 0x9000U);
   assert(rd64(g.calls[0].in, 8) == 0x6000U);
   assert(rd64(g.calls[0].in, 16) == (uintptr_t)state);
   assert(rd64(g.calls[0].in, 24) == 0U);
   assert(rd32(g.calls[0].in, 32) == 1U);
   assert(rd32(g.calls[0].in, 36) == 0x78U);
   assert(rd32(g.calls[0].in, 40) == 0x5U);
   assert(rd32(g.calls[0].in, 44) == 0U);
   assert(rd32(g.calls[0].in, 48) == 100U);
   assert(rd32(g.calls[0].in, 52) == 0x77U);
}

static void init_submit(struct pvr_winsys_compute_submit_info *submit_info)
{
   memset(submit_info, 0, sizeof(*submit_info));
   submit_info->frame_num = 21U;
   submit_info->job_num = 22U;
   submit_info->fw_stream_len = 36U;
   wr64(submit_info->fw_stream, 8, 0x2000040000ULL);
   wr64(submit_info->fw_stream, 16, 0x8001234500ULL);
   wr64(submit_info->fw_stream, 24, 0x8002000000ULL);
   /* Deliberately doesn't match the size below, to tell which one is used. */
   wr32(submit_info->fw_stream, 32, 1U << 13);
   submit_info->volcanic_shared_dwords = 200U;
}

static void test_submit(void)
{
   const struct pvr_device_info dxt = dev_info(71, 2, 2448, 1212);
   struct pvr_device_info other = dxt;
   struct pvr_winsys_compute_submit_info submit_info;
   struct vk_sync_type sync_type = { .finish = pvr_srv_sync_finish };
   struct pvr_srv_sync signal = { .base.type = &sync_type, .fd = -1 };
   struct pvr_srv_sync wait = { .base.type = &sync_type, .fd = 66 };
   struct pvr_srv_winsys srv_ws = {
      .base.render_fd = RENDER_FD,
      .abi = abi25(),
      .global_event = GLOBAL_EVENT,
      .os_event = OS_EVENT,
   };
   struct pvr_srv_winsys_compute_ctx ctx = {
      .base.ws = &srv_ws.base,
      .handle = COMPUTE_CTX,
      .timeline = TIMELINE_FD,
   };
   const struct bridge_call *kick;

   srv_ws.general_heap.base.static_data_carveout_addr =
      PVR_DEV_ADDR(0x8000000000ULL);
   init_submit(&submit_info);
   submit_info.wait = &wait.base;

   /* The kick is retried after waiting for GPU progress. A timeout isn't an
    * error, progress may have been made before the wait started.
    */
   reset();
   g.kick_retries = 2U;
   g.kick_fence = 88;
   g.wait_error = PVR_SRV_ERROR_TIMEOUT;
   assert(pvr_volcanic_srv_winsys_compute_submit(&ctx.base, &submit_info, &dxt,
                                                 &signal.base) == VK_SUCCESS);
   assert(g.call_count == 5U);
   for (unsigned i = 0U; i < 5U; i++) {
      assert(g.calls[i].group == ((i & 1U) ? 1U : 129U));
      assert(g.calls[i].func == ((i & 1U) ? 13U : 8U));
   }
   assert(rd64(g.calls[1].in, 0) > 0U);
   assert(rd64(g.calls[1].in, 8) == (uintptr_t)OS_EVENT);

   /* sync_file fds go in and out as they are. */
   assert(g.signaled_fd == 88);

   kick = &g.calls[4];
   assert(rd64(kick->in, 0) == 0U);
   assert(rd64(kick->in, 8) == (uintptr_t)COMPUTE_CTX);
   assert(rd64(kick->in, 16) == 0U);
   assert(rd64(kick->in, 24) == 0U);
   assert(rd64(kick->in, 32) == 0U);
   assert(rd64(kick->in, 56) == 0U);
   assert(rd64(kick->in, 64) == 0U);
   assert(rd32(kick->in, 72) == 66U);
   assert(rd32(kick->in, 76) == UINT32_MAX);
   assert(rd32(kick->in, 80) == TIMELINE_FD);
   assert(rd32(kick->in, 84) == 0U);
   assert(rd32(kick->in, 88) == 0x78U);
   /* The firmware reports this number if it resets the job. */
   assert(rd32(kick->in, 92) == 22U);
   assert(rd32(kick->in, 108) == 0U);
   assert(!strcmp(g.kick_fence_name, "freepvr-cdm"));

   assert(g.kick_cmd_size == 0x78U);
   assert(rd32(g.kick_cmd, 0x00) == 21U);
   assert(rd64(g.kick_cmd, 0x08) == 0x2000040000ULL);
   assert(rd64(g.kick_cmd, 0x10) == 0x2000000020ULL);
   assert(rd64(g.kick_cmd, 0x18) == 0x8001234500ULL);
   assert(rd64(g.kick_cmd, 0x20) == 0x8002000800ULL);
   assert(rd64(g.kick_cmd, 0x28) == 4U << 13);
   assert(rd64(g.kick_cmd, 0x30) == 0x8002000000ULL);
   assert(rd32(g.kick_cmd, 0x40) == 0x10U);

   /* The deadline still applies while waiting. */
   reset();
   g.kick_retries = UINT32_MAX;
   g.retry_deadline = 1U;
   assert(pvr_volcanic_srv_winsys_compute_submit(&ctx.base, &submit_info, &dxt,
                                                 &signal.base) ==
          VK_ERROR_DEVICE_LOST);
   assert(g.call_count == 1U);

   /* Nothing reaches the kernel if the command can't be trusted. */
   reset();
   submit_info.volcanic_shared_dwords = UINT32_MAX;
   assert(pvr_volcanic_srv_winsys_compute_submit(&ctx.base, &submit_info, &dxt,
                                                 &signal.base) != VK_SUCCESS);
   assert(g.call_count == 0U);

   init_submit(&submit_info);
   other.ident.v = 3U;
   assert(pvr_volcanic_srv_winsys_compute_submit(&ctx.base,
                                                 &submit_info,
                                                 &other,
                                                 &signal.base) ==
          VK_ERROR_INCOMPATIBLE_DRIVER);
   assert(g.call_count == 0U);

   /* DDK 26.1 keeps the payload it was brought up with. */
   reset();
   g.kick_fence = 89;
   srv_ws.abi = abi26();
   srv_ws.os_event = NULL;
   assert(pvr_volcanic_srv_winsys_compute_submit(&ctx.base, &submit_info, &dxt,
                                                 &signal.base) == VK_SUCCESS);
   assert(g.kick_cmd_size == 0x78U);
   assert(rd64(g.kick_cmd, 0x10) == 0x2000000020ULL);
   assert(rd64(g.kick_cmd, 0x20) == 0x8002000800ULL);
   assert(rd64(g.kick_cmd, 0x28) == 1U << 13);
   assert(rd64(g.kick_cmd, 0x30) == 0x8002000000ULL);
}

int main(void)
{
   test_connect();
   test_connect_ddk26();
   test_memory();
   test_event_object(abi25());
   test_event_object(abi26());
   test_timeline(abi25());
   test_timeline(abi26());
   test_shared_alloc();
   test_cdm_build();
   test_layout_gate();
   test_compute_context();
   test_submit();

   printf("PASS: pvr_volcanic_srv_ddk25_abi\n");
   return 0;
}
