/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_DEVICE_H
#define PVR_DEVICE_H

#include <string.h>
#include <xf86drm.h>

#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_physical_device.h"

#include "wsi_common.h"

#include "util/mesa-blake3.h"

#include "ds/pvr_driver_ds.h"
#include "pdsc/pdsc.h"
#include "pvr_bo.h"
#include "pvr_common.h"
#include "pvr_macros.h"
#include "pvr_pds.h"
#include "pvr_spm.h"
#include "pvr_usc.h"
#include "pvr_winsys.h"
#include "volcanic/pvr_volcanic_fbcdc.h"

typedef struct _pco_ctx pco_ctx;
typedef struct _pdsc_program pdsc_program;

struct pvr_border_color_table;
struct pvr_volcanic_border_color_table;
struct pvr_volcanic_draw_attr;
struct pvr_volcanic_fbcdc_table;
struct pvr_device_static_clear_state;
struct pvr_instance;
struct pvr_queue;
struct pvr_render_target;

enum pvr_volcanic_cdm_fence_mode {
   PVR_VOLCANIC_CDM_FENCE_LEGACY,
   PVR_VOLCANIC_CDM_FENCE_TIER1,
   PVR_VOLCANIC_CDM_FENCE_TIER2A,
   PVR_VOLCANIC_CDM_FENCE_TIER2B,
   PVR_VOLCANIC_CDM_FENCE_TIER2B_PDS,
   PVR_VOLCANIC_CDM_FENCE_TIER2B_SEQ,
   PVR_VOLCANIC_CDM_FENCE_TIER3,
   PVR_VOLCANIC_CDM_FENCE_TIER3_PDS,
};

enum pvr_volcanic_gpu_3d_b2i {
   PVR_VOLCANIC_GPU_3D_B2I_OFF,
   PVR_VOLCANIC_GPU_3D_B2I_ON,
   PVR_VOLCANIC_GPU_3D_B2I_PACE,
   PVR_VOLCANIC_GPU_3D_B2I_SYNC,
};

struct pvr_compute_query_shader {
   struct pvr_suballoc_bo *usc_bo;

   struct pvr_pds_upload pds_prim_code;
   uint32_t primary_data_size_dw;
   uint32_t primary_num_temps;

   struct pvr_pds_info info;
   struct pvr_pds_upload pds_sec_code;
};

struct pvr_volcanic_xfer_pipeline {
   VkResolveModeFlagBits mode;
   VkFormat fmt;
   VkImageAspectFlags aspect;
   VkSampleCountFlagBits samples;
   VkPipeline pipe;
};

enum pvr_volcanic_transfer_prog_kind {
   PVR_VOLCANIC_XFER_PROG_COPY_1D_1B = 0,
   PVR_VOLCANIC_XFER_PROG_COPY_1D_4B,
   PVR_VOLCANIC_XFER_PROG_COPY_1D_16B,
   PVR_VOLCANIC_XFER_PROG_COPY_1D_128B,
   PVR_VOLCANIC_XFER_PROG_COPY_3D_1B,
   PVR_VOLCANIC_XFER_PROG_COPY_3D_4B,
   PVR_VOLCANIC_XFER_PROG_COPY_3D_16B,
   PVR_VOLCANIC_XFER_PROG_COPY_3D_128B,
   PVR_VOLCANIC_XFER_PROG_FILL_1D_4B,
   PVR_VOLCANIC_XFER_PROG_FILL_1D_128B,
   PVR_VOLCANIC_XFER_PROG_COPY_OCC_32,
   PVR_VOLCANIC_XFER_PROG_COPY_OCC_64,
   PVR_VOLCANIC_XFER_PROG_COPY_OCC_32_AVAIL,
   PVR_VOLCANIC_XFER_PROG_COPY_OCC_64_AVAIL,
   PVR_VOLCANIC_XFER_PROG_PACK_IDX_IND,
   PVR_VOLCANIC_XFER_PROG_FBCDC_RAW,
   PVR_VOLCANIC_XFER_PROG_COUNT,
};

struct pvr_volcanic_transfer_prog {
   struct pvr_suballoc_bo *usc_bo;
   struct pvr_pds_upload pds_primary;
   uint32_t pds_data_size_dw;
   uint32_t pds_temps;
   uint32_t usc_temps;
};

struct pvr_volcanic_deferred_mem_bo {
   struct list_head link;
   struct pvr_winsys_bo *bo;
   bool host_mapped;
};

struct pvr_volcanic_shared_scratch {
   struct pvr_bo *bo;
   uint32_t stride; /* Bytes per hardware instance. */
};

struct pvr_device {
   struct vk_device vk;
   struct pvr_instance *instance;
   struct pvr_physical_device *pdevice;

   struct pvr_winsys *ws;
   struct pvr_winsys_heaps heaps;

   struct pvr_free_list *global_free_list;

   /* Bytes charged by pvr_device_charge_memory(). heap_used includes
    * scratch_used.
    */
   uint64_t heap_used;
   uint64_t scratch_used;

   struct pvr_queue *queues;
   uint32_t queue_count;

   /* Running count of the number of job submissions across all queue. */
   uint32_t global_cmd_buffer_submit_count;

   /* Running count of the number of presentations across all queues. */
   uint32_t global_queue_present_count;

   uint32_t pixel_event_data_size_in_dwords;

   uint64_t input_attachment_sampler;

   struct pvr_pds_upload pds_compute_fence_program;
   struct pvr_pds_upload pds_compute_empty_program;
   struct pvr_pds_upload pds_volcanic_doutu_code;
   struct pvr_suballoc_bo *usc_volcanic_nop_bo;
   struct pvr_suballoc_bo *usc_compute_wgid_coeff_bo;
   struct pvr_suballoc_bo *usc_compute_wgid_x_coeff_bo;
   struct pvr_bo *compute_local_mem_spill_bo;
   simple_mtx_t compute_shmem_pool_mtx;
   struct list_head compute_shmem_idle_slots;
   struct list_head compute_shmem_inflight_slots[PVR_MAX_QUEUES];
   struct list_head compute_shmem_pinned_slots;
   unsigned compute_shmem_idle_count;
   uint32_t compute_shmem_inflight_count;
   bool compute_spill_debug_pending;
   struct {
      /* Backs spilled registers and private memory of all command buffers, see
       * pvr_volcanic_shared_scratch_get(). Protected by shared_scratch_mtx.
       */
      simple_mtx_t shared_scratch_mtx;
      struct pvr_volcanic_shared_scratch shared_spill;
      struct pvr_volcanic_shared_scratch shared_private;
      /* How long recording waits for jobs in flight to free scratch memory. */
      uint32_t scratch_wait_ms;

      struct vk_device_dispatch_table command_dispatch;
      unsigned cdm_bisect;
      enum pvr_volcanic_cdm_fence_mode cdm_fence_mode;
      uint32_t min_vtxins;
      uint32_t wgid_spill_stride;
      uint32_t wgid_spill_slots;
      bool split_barrier_subcmd;
      bool split_compute_barrier_subcmd;
      bool keep_pds_fence;
      bool single_doutd;
      bool force_linear_morton;
      bool cpu_transfer;
      enum pvr_volcanic_gpu_3d_b2i gpu_3d_b2i;
      bool cache_env_opts;
      bool recycle_csb_bos;
      bool elide_unused_geom_sync;
      bool debug_3d;
      bool opaque_blend_hsr;
      bool dump_rgn;
      bool load_tile_clip;
      bool region_clip;
      bool robust_gfx_ssbos;
      const char *g4a2_bisect;
      bool elide_noop_zls;
      bool fbcdc_enable;
      /* The implicit cache holds weak references. Keep recent binaries alive
       * within both a payload budget and a bound on keys and metadata.
       */
#define PVR_VOLCANIC_PIPELINE_CACHE_BYTES (8U * 1024U * 1024U)
      struct pvr_volcanic_pipeline_cache {
         struct vk_pipeline_cache *cache;
         simple_mtx_t mtx;
         struct vk_raw_data_cache_object *entries[2048];
         uint32_t first;
         uint32_t count;
         size_t bytes;
      } mem_cache;
      struct pvr_volcanic_fbcdc_table *fbcdc_table;
      struct list_head bptc_aliases; /* Protected by rs_mtx. */
      struct pvr_pds_upload sh_dma_pds_code;
      simple_mtx_t cs_sh_load_pds_mtx;
      uint32_t cs_sh_load_pds_ready;
      struct pvr_pds_upload cs_sh_load_pds[32];
      uint32_t cs_sh_load_preamble_pds_ready;
      struct pvr_pds_upload cs_sh_load_preamble_pds[32];
      struct pvr_pds_upload fs_nop_pds;
      uint32_t fs_nop_pds_blob[9];
      struct pvr_bo *dce_arg_desc_bo;
      struct pvr_volcanic_transfer_prog
         xfer_progs[PVR_VOLCANIC_XFER_PROG_COUNT];
      simple_mtx_t gpu_xfer_mtx;
      bool gpu_xfer_blit_ready;
      bool gpu_xfer_comp_ready;
      VkDescriptorSetLayout blit_dsl;
      VkPipelineLayout blit_pl;
      VkSampler blit_samplers[2];
      VkShaderModule blit_vs;
      VkShaderModule blit_fs;
      struct pvr_volcanic_xfer_pipeline blit_pipes[64];
      uint32_t blit_pipe_count;
      struct pvr_volcanic_xfer_pipeline blit_layered_pipes[64];
      uint32_t blit_layered_pipe_count;
      VkPipelineLayout fbcdc_b2i_pl;
      struct pvr_volcanic_xfer_pipeline fbcdc_b2i_pipes[16];
      uint32_t fbcdc_b2i_pipe_count;
      struct pvr_volcanic_xfer_pipeline fbcdc_b2i_layered_pipes[16];
      uint32_t fbcdc_b2i_layered_pipe_count;
      struct pvr_volcanic_xfer_pipeline fbcdc_extra_b2i_pipes[16];
      uint32_t fbcdc_extra_b2i_pipe_count;
      struct pvr_volcanic_xfer_pipeline fbcdc_extra_b2i_layered_pipes[16];
      uint32_t fbcdc_extra_b2i_layered_pipe_count;
      struct pvr_volcanic_xfer_pipeline
         fbcdc_int_b2i_pipes[PVR_VOLCANIC_FBCDC_INT_VIEW_COUNT];
      uint32_t fbcdc_int_b2i_pipe_count;
      struct pvr_volcanic_xfer_pipeline
         fbcdc_int_b2i_layered_pipes[PVR_VOLCANIC_FBCDC_INT_VIEW_COUNT];
      uint32_t fbcdc_int_b2i_layered_pipe_count;
      VkPipelineLayout fbcdc_i2i_pl;
      VkShaderModule fbcdc_i2i_fs;
      struct pvr_volcanic_xfer_pipeline
         fbcdc_i2i_pipes[PVR_VOLCANIC_FBCDC_I2I_PIPE_CAP];
      uint32_t fbcdc_i2i_pipe_count;
      struct pvr_volcanic_xfer_pipeline
         fbcdc_i2i_layered_pipes[PVR_VOLCANIC_FBCDC_I2I_PIPE_CAP];
      uint32_t fbcdc_i2i_layered_pipe_count;
      VkPipelineLayout twiddle_copy_pl;
      VkShaderModule twiddle_copy_cs;
      VkPipeline twiddle_copy_pipe;
      VkPipeline twiddle_fast_pipes[5][3];
      VkPipelineLayout twiddle3d_b2i_pl;
      VkShaderModule twiddle3d_b2i_cs;
      VkPipeline twiddle3d_b2i_pipe;
      VkPipelineLayout twiddle_subdword_pl;
      VkPipeline twiddle_subdword_pipe;
      VkPipelineLayout bptc_decode_pl;
      VkShaderModule bptc_bc7_cs;
      VkPipeline bptc_bc7_pipe;
      VkShaderModule bptc_bc6h_cs;
      VkPipeline bptc_bc6h_pipe;
      VkPipelineLayout d32s8_copy_pl;
      VkPipeline d32s8_copy_pipe;
      VkPipelineLayout packed_ds_i2i_pl;
      VkPipeline packed_ds_i2i_pipe;
      VkPipeline packed_ds_i2i_lin_pipe;
      VkDescriptorSetLayout fbcdc_i2b_dsl;
      VkPipelineLayout fbcdc_i2b_pl;
      VkSampler fbcdc_i2b_sampler;
      VkShaderModule fbcdc_i2b_cs;
      VkPipeline fbcdc_i2b_pipe;
      VkPipeline fbcdc_i2b_array_pipe;
      VkPipeline fbcdc_rgba8_i2b_pipe;
      VkPipeline fbcdc_rgba8_i2b_array_pipe;
      VkPipeline fbcdc_extra_i2b_pipe;
      VkPipeline fbcdc_extra_i2b_array_pipe;
      VkPipeline fbcdc_bgra8_i2b_pipe;
      VkPipeline fbcdc_bgra8_i2b_array_pipe;
      VkPipeline fbcdc_stencil_i2b_pipe;
      VkPipeline fbcdc_stencil_i2b_array_pipe;
      VkPipeline fbcdc_int_i2b_pipes[PVR_VOLCANIC_FBCDC_INT_MODE_COUNT];
      VkPipeline fbcdc_int_i2b_array_pipes[PVR_VOLCANIC_FBCDC_INT_MODE_COUNT];
      simple_mtx_t internal_compute_mtx;
      struct pvr_volcanic_compute_ctx *internal_compute_ctx;
      /* Device-shared fixed-function tessellator generator compute pipelines
       * indexed by tess_domain (0 = tri, 1 = quad, 2 = iso), plus the
       * submission-order prefix-sum pass between Pass 1 and Pass 2.
       */
      simple_mtx_t tess_gen_mtx;
      struct pvr_volcanic_pipeline *tess_gen_pipeline[3];
      struct pvr_volcanic_pipeline *tess_prefix_pipeline;
      struct pvr_volcanic_pipeline *tess_prefix_block_pipeline;
      struct pvr_volcanic_pipeline *tess_prefix_scan_blocks_pipeline;
      struct pvr_volcanic_pipeline *tess_prefix_add_pipeline;
      struct pvr_volcanic_pipeline *tess_pass_abort_pipeline;
      /* Device-shared direct-GS GPU compaction pipelines guarded by
       * tess_gen_mtx: 2-level parallel exclusive prefix sum (block scan,
       * block-total scan, block-offset add) + dense 32-bit index buffer fill,
       * plus a single-dispatch fused variant for slot_count <= 64.
       */
      struct pvr_volcanic_pipeline *gs_prefix_block_pipeline;
      struct pvr_volcanic_pipeline *gs_prefix_scan_blocks_pipeline;
      struct pvr_volcanic_pipeline *gs_prefix_add_pipeline;
      struct pvr_volcanic_pipeline *gs_idx_fill_pipeline;
      struct pvr_volcanic_pipeline *gs_compact_fused_pipeline;
#define PVR_VOLCANIC_USC_PROG_CACHE_WAYS 4U
#define PVR_VOLCANIC_USC_PROG_CACHE_SIZE 512U
#define PVR_VOLCANIC_USC_PROG_CACHE_BUCKETS \
   (PVR_VOLCANIC_USC_PROG_CACHE_SIZE / PVR_VOLCANIC_USC_PROG_CACHE_WAYS)
#define PVR_VOLCANIC_USC_PROG_CACHE_MAX_DW 160U
      simple_mtx_t usc_prog_cache_mtx;
      struct pvr_volcanic_usc_prog_cache_entry {
         bool valid;
         uint64_t hash;
         uint32_t dwords;
         uint32_t words[PVR_VOLCANIC_USC_PROG_CACHE_MAX_DW];
         struct pvr_suballoc_bo *bo;
         pvr_dev_addr_t dev_addr;
      } usc_prog_cache[PVR_VOLCANIC_USC_PROG_CACHE_SIZE];
      uint32_t usc_prog_cache_next;
#define PVR_VOLCANIC_BGND_LOAD_CACHE_SIZE 32U
      simple_mtx_t bgnd_load_cache_mtx;
      struct pvr_volcanic_bgnd_load_cache_entry {
         bool valid;
         uint32_t bytes;
         uint32_t accum_fmt;
         uint32_t accum_bytes;
         bool raw;
         uint32_t samples;
         struct pvr_suballoc_bo *bo;
         pvr_dev_addr_t dev_addr;
         uint32_t usc_dwords;
         uint32_t usc_words[32];
         uint32_t pds_blob[9];
      } bgnd_load_cache[PVR_VOLCANIC_BGND_LOAD_CACHE_SIZE];
      /* Append-only until device destroy; acquire/release published count. */
      uint32_t bgnd_load_cache_count;
#define PVR_VOLCANIC_BGND_MRT_CACHE_SIZE 32U
#define PVR_VOLCANIC_BGND_MRT_KEY_WORDS (4U + 3U * 8U)
      simple_mtx_t bgnd_mrt_cache_mtx;
      struct pvr_volcanic_bgnd_mrt_cache_entry {
         bool valid;
         uint64_t hash;
         uint32_t key_len;
         uint32_t key_words[PVR_VOLCANIC_BGND_MRT_KEY_WORDS];
         struct pvr_suballoc_bo *bo;
         pvr_dev_addr_t dev_addr;
         uint32_t usc_dwords;
         uint32_t *usc_words;
         uint32_t pds_blob[9];
      } bgnd_mrt_cache[PVR_VOLCANIC_BGND_MRT_CACHE_SIZE];
      /* Append-only until device destroy; acquire/release published count. */
      uint32_t bgnd_mrt_cache_count;

      /* Device-shared immutable programs/buffers for CmdClearAttachments. */
      simple_mtx_t clear_cache_mtx;
      struct {
         bool ds_fs_ready;
         struct pvr_suballoc_bo *ds_fs_usc_bo;
         struct pvr_suballoc_bo *ds_fs_pds_bo;
         struct pvr_suballoc_bo *ds_fs_ps_entry_bo;
         uint32_t ds_fs_data_offset;
         pvr_dev_addr_t ds_fs_ps_entry_va;

         bool vs_usc_ready[2];
         struct pvr_suballoc_bo *vs_usc_bo[2];
         pvr_dev_addr_t vs_usc_exec_off[2];

         bool fs_vs_ready[2];
         struct pvr_suballoc_bo *fs_vbo_bo[2];
         struct pvr_suballoc_bo *fs_vs_pds_bo[2];
         uint32_t fs_vs_data_offset[2];
         uint32_t fs_vs_code_offset[2];

         bool arg_desc_ready;
         struct pvr_suballoc_bo *arg_desc_bo;
         pvr_dev_addr_t arg_desc_addr;
      } clear_cache;

      /* The kick profiler times the shaders of renders which start with this
       * fragment shader separately, in every second one. 0 is off.
       */
      uint32_t prof_split_hash;
      uint32_t prof_split_count;

      /* Opt-in host-side draw/dispatch/barrier attribution (NULL when off). */
      struct pvr_volcanic_draw_attr *draw_attr;

      /* Atomic dirty flag for coalescing non-UAB descriptor write barriers
       * on CPU-coherent Volcanic mappings until the next queue submit.
       * Use explicit padding instead of _Alignas(64) so alignof(struct
       * pvr_device) stays 8 for vk_zalloc2(..., 8, ...).
       */
      uint8_t desc_write_pending_pad0[64];
      uint32_t desc_write_pending;
      uint8_t desc_write_pending_pad1[60];
   } volcanic;

   /* Compute shaders for queries. */
   struct pvr_compute_query_shader availability_shader;
   struct pvr_compute_query_shader reset_queries_shader;
   struct pvr_compute_query_shader copy_results_shader;

   struct pvr_suballocator suballoc_general;
   struct pvr_suballocator suballoc_general_uncached;
   struct pvr_suballocator suballoc_tess_gpu;
   struct pvr_suballocator suballoc_gs_scratch;
   struct pvr_suballocator suballoc_pds;
   struct pvr_suballocator suballoc_pds_indirect;
   struct pvr_suballocator suballoc_texture_state;
   struct pvr_suballocator suballoc_vdm_dce;
   struct pvr_suballocator suballoc_transfer;
   struct pvr_suballocator suballoc_usc;
   struct pvr_suballocator suballoc_vis_test;
   struct pvr_suballocator suballoc_csb;

   /* Deferred cleanup lists for submitted indirect-draw scratch allocations
    * whose fence wait failed; released on device teardown once GPU work stops.
    */
   struct list_head volcanic_deferred_bos;
   struct list_head volcanic_deferred_bo_batches;
   struct list_head volcanic_deferred_suballoc_bos;
   struct list_head volcanic_deferred_rt_datasets;
   struct list_head volcanic_deferred_vmas;
   struct list_head volcanic_deferred_mem_bos;
   int volcanic_unquiesced_loss;

   /* When a zero-timeout fence poll last ran a full device status scan. */
   uint64_t volcanic_poll_scan_ns;

   struct {
      struct pvr_pds_upload pds;
      struct pvr_suballoc_bo *usc;
      struct pvr_suballoc_bo *consts;
   } nop_program;

   /* Issue Data Fence, Wait for Data Fence state. */
   struct {
      uint32_t usc_shareds;
      struct pvr_suballoc_bo *usc;

      /* Buffer in which the IDF/WDF program performs store ops. */
      struct pvr_bo *store_bo;
      /* Contains the initialization values for the shared registers. */
      struct pvr_bo *shareds_bo;

      struct pvr_pds_upload pds;
      struct pvr_pds_upload sw_compute_barrier_pds;
   } idfwdf_state;

   struct pvr_device_static_clear_state *static_clear_state;

   struct {
      struct pvr_suballoc_bo *usc_programs;
      struct pvr_suballoc_bo *pds_programs;

      struct pvr_spm_per_load_program_state {
         pvr_dev_addr_t pds_pixel_program_offset;
         pvr_dev_addr_t pds_uniform_program_offset;

         uint32_t pds_texture_program_data_size;
         uint32_t pds_texture_program_temps_count;
      } load_program[PVR_NUM_SPM_LOAD_SHADERS];
   } spm_load_state;

   struct pvr_device_tile_buffer_state {
      simple_mtx_t mtx;

#define PVR_MAX_TILE_BUFFER_COUNT 7U
      struct pvr_bo *buffers[PVR_MAX_TILE_BUFFER_COUNT];
      uint32_t buffer_count;
   } tile_buffer_state;

   struct pvr_spm_scratch_buffer_store spm_scratch_buffer_store;

   struct pvr_bo_store *bo_store;

   struct pvr_bo *robustness_buffer;

   struct vk_sync *presignaled_sync;

#define PVR_VOLCANIC_RT_CACHE_REUSE_LIMIT 32U
#define PVR_VOLCANIC_RT_CACHE_MAX 128U
#define PVR_VOLCANIC_RT_HINT_IDX_NONE UINT8_MAX

   struct {
      simple_mtx_t mtx;
      struct pvr_volcanic_rt_cache_entry {
         struct pvr_rt_dataset *rt_dataset;
         uint32_t width;
         uint32_t height;
         uint32_t samples;
         uint32_t layers;
         uint8_t hint_idx;
      } entries[PVR_VOLCANIC_RT_CACHE_MAX];
      struct pvr_rt_dataset *last_dump;
      uint32_t count;
      /* Contiguous relaxed-atomic hint array indexed by rt->volcanic_hint_idx
       * so overflow scanning avoids chasing heap struct pvr_rt_dataset
       * pointers. Packed format matches PVR_RT_NEXT_HINT_* in pvr_rt_dataset.h.
       * Authoritative claims, fd polls, and errors stay under volcanic_slot_mtx.
       */
      uint64_t hints[PVR_VOLCANIC_RT_CACHE_MAX];
      /* Owner pointer per hint slot to validate entry hint indices across
       * cache insertions and evictions without dereferencing rt_dataset.
       */
      struct pvr_rt_dataset *hint_owners[PVR_VOLCANIC_RT_CACHE_MAX];
      /* Atomic bitmask of allocated hint slots (1 = in use). */
      uint64_t hint_used_mask[PVR_VOLCANIC_RT_CACHE_MAX / 64U];
      /* Relaxed advisory MRU/last-free hint index for overflow scan start. */
      uint32_t hint_mru_cursor;
   } volcanic_rt_cache;

   struct {
      struct pvr_bo *zero_bo;
      struct pvr_bo *null_bo;
      struct pvr_image_descriptor null_image;
   } null_state;

   struct pvr_border_color_table *border_color_table;
   struct pvr_volcanic_border_color_table *volcanic_border_table;
   pvr_dev_addr_t volcanic_border_table_addr;

   /* Render target state for geometry-only kicks outside a render pass. */
   struct {
      struct pvr_rt_dataset *rt_dataset;
      struct pvr_suballoc_bo *ppp_state_bo;
      size_t ppp_state_size;
   } dummy_rt;

   struct {
      pdsc_program *set_view_index;
      struct pvr_pds_upload set_view_index_code;
      struct pvr_pds_upload set_view_index_data[PVR_MAX_MULTIVIEW];

      pdsc_program *compute_shader;
      struct pvr_pds_upload compute_shader_code;

      pdsc_program *xfb_init;
      pdsc_program *xfb_main;
      pdsc_program *xfb_end;
      pdsc_program *xfb_vertex_count;
      pdsc_program *xfb_query_begin;
      pdsc_program *xfb_query_end;
   } pdsc_precomp_programs;

   simple_mtx_t rs_mtx;
   struct list_head render_states;

   /* Data Source for GPU tracing */
   struct pvr_ds_device ds;
};

struct pvr_device_memory {
   struct vk_device_memory vk;
   bool host_mapped;
   struct pvr_winsys_bo *bo;
   uint64_t heap_charge; /* Zero for imported memory. */
   struct pvr_volcanic_deferred_mem_bo *deferred_node;
#ifdef VK_USE_PLATFORM_ANDROID_KHR
   bool has_ahb_layout;
   uint8_t ahb_plane_count;
   uint64_t ahb_drm_modifier;
   VkSubresourceLayout ahb_plane_layouts[PVR_MAX_PLANE_COUNT];
#endif
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_device_memory,
                               vk.base,
                               VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

VK_DEFINE_HANDLE_CASTS(pvr_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static_assert(PVR_VOLCANIC_USC_PROG_CACHE_WAYS > 0U,
              "usc_prog_cache ways must be non-zero");
static_assert(PVR_VOLCANIC_USC_PROG_CACHE_SIZE %
                 PVR_VOLCANIC_USC_PROG_CACHE_WAYS == 0U,
              "usc_prog_cache size must be a multiple of ways");
static_assert(PVR_VOLCANIC_USC_PROG_CACHE_BUCKETS > 0U &&
                 (PVR_VOLCANIC_USC_PROG_CACHE_BUCKETS &
                  (PVR_VOLCANIC_USC_PROG_CACHE_BUCKETS - 1U)) == 0U,
              "usc_prog_cache buckets must be a power of two");

static inline uint64_t
pvr_volcanic_usc_prog_cache_hash(const uint32_t *words, uint32_t dwords)
{
   uint64_t h = (uint64_t)dwords * UINT64_C(0x9e3779b97f4a7c15);
   for (uint32_t i = 0U; i < dwords; i++)
      h = (h ^ (uint64_t)words[i]) * UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 31;
   return h;
}

static inline struct pvr_volcanic_usc_prog_cache_entry *
pvr_volcanic_usc_prog_cache_probe(
   struct pvr_volcanic_usc_prog_cache_entry *cache,
   uint64_t hash,
   const uint32_t *words,
   uint32_t dwords,
   bool *hit_out)
{
   const uint32_t bucket =
      (uint32_t)hash & (PVR_VOLCANIC_USC_PROG_CACHE_BUCKETS - 1U);
   const uint32_t base = bucket * PVR_VOLCANIC_USC_PROG_CACHE_WAYS;
   struct pvr_volcanic_usc_prog_cache_entry *empty_slot = NULL;
   for (uint32_t w = 0U; w < PVR_VOLCANIC_USC_PROG_CACHE_WAYS; w++) {
      struct pvr_volcanic_usc_prog_cache_entry *e = &cache[base + w];
      if (e->valid && e->dwords == dwords && e->hash == hash &&
          memcmp(e->words, words, (size_t)dwords * sizeof(uint32_t)) == 0) {
         *hit_out = true;
         return e;
      }
      if (!empty_slot && !e->valid)
         empty_slot = e;
   }
   *hit_out = false;
   return empty_slot;
}

bool pvr_device_charge_memory(struct pvr_device *device,
                              uint64_t size,
                              bool scratch);
void pvr_device_release_memory(struct pvr_device *device,
                               uint64_t size,
                               bool scratch);

void pvr_event_set_sync(struct pvr_device *device,
                        struct pvr_event *event,
                        struct vk_sync *sync,
                        enum pvr_event_state state);

bool pvr_volcanic_scratch_trim(struct pvr_device *device);

static inline struct pvr_device *vk_to_pvr_device(struct vk_device *device)
{
   return container_of(device, struct pvr_device, vk);
}

VkResult pvr_device_tile_buffer_ensure_cap(struct pvr_device *device,
                                           uint32_t capacity);

static inline void pvr_device_free_tile_buffer_state(struct pvr_device *device)
{
   for (uint32_t i = 0; i < device->tile_buffer_state.buffer_count; i++)
      pvr_bo_free(device, device->tile_buffer_state.buffers[i]);
}

VkResult pvr_device_memory_import_fd(struct pvr_device *device,
                                     struct pvr_device_memory *mem,
                                     int fd,
                                     VkDeviceSize aligned_alloc_size);

VkResult pvr_bind_memory(struct pvr_device *device,
                         struct pvr_device_memory *mem,
                         VkDeviceSize offset,
                         VkDeviceSize size,
                         VkDeviceSize alignment,
                         struct pvr_winsys_vma **const vma_out,
                         pvr_dev_addr_t *const dev_addr_out);
void pvr_unbind_memory(struct pvr_device *device, struct pvr_winsys_vma *vma);

VkResult pvr_gpu_upload(struct pvr_device *device,
                        struct pvr_winsys_heap *heap,
                        const void *data,
                        size_t size,
                        uint64_t alignment,
                        struct pvr_suballoc_bo **const pvr_bo_out);
VkResult pvr_gpu_upload_pds(struct pvr_device *device,
                            const uint32_t *data,
                            uint32_t data_size_dwords,
                            uint32_t data_alignment,
                            const uint32_t *code,
                            uint32_t code_size_dwords,
                            uint32_t code_alignment,
                            uint64_t min_alignment,
                            struct pvr_pds_upload *const pds_upload_out);
VkResult pvr_gpu_upload_usc(struct pvr_device *device,
                            const void *code,
                            size_t code_size,
                            uint64_t code_alignment,
                            struct pvr_suballoc_bo **const pvr_bo_out);

void pvr_rstate_entry_add(struct pvr_device *device,
                          struct pvr_render_state *rstate);

void pvr_rstate_entry_remove(struct pvr_device *device,
                             const struct pvr_render_state *rstate);

void pvr_render_targets_fini(struct pvr_render_target *render_targets,
                             uint32_t render_targets_count);

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(create_device)(struct pvr_physical_device *pdevice,
                                     const VkDeviceCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkDevice *pDevice);

void PVR_PER_ARCH(destroy_device)(struct pvr_device *device,
                                  const VkAllocationCallbacks *pAllocator);

uint32_t PVR_PER_ARCH(calc_fscommon_size_and_tiles_in_flight)(
   const struct pvr_device_info *dev_info,
   const struct pvr_device_runtime_info *dev_runtime_info,
   uint32_t fs_common_size,
   uint32_t min_tiles_in_flight);

#   define pvr_arch_calc_fscommon_size_and_tiles_in_flight \
      PVR_PER_ARCH(calc_fscommon_size_and_tiles_in_flight)

VkResult PVR_PER_ARCH(pds_compute_shader_create_and_upload)(
   struct pvr_device *device,
   struct pvr_pds_compute_shader_program *program,
   struct pvr_pds_upload *const pds_upload_out);

#   define pvr_arch_pds_compute_shader_create_and_upload \
      PVR_PER_ARCH(pds_compute_shader_create_and_upload)

#endif /* PVR_PER_ARCH */

#endif /* PVR_DEVICE_H */
