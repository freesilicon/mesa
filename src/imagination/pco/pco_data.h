/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_DATA_H
#define PCO_DATA_H

/**
 * \file pco_data.h
 *
 * \brief PCO shader-specific data/compiler-driver interface.
 */

#include "common/pvr_limits.h"
#include "compiler/shader_enums.h"
#include "nir/nir_intrinsics.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_xfb_info.h"
#include "util/format/u_format.h"
#include "util/u_debug.h"
#include "util/u_math.h"

#include <stdbool.h>

#define PCO_POINT_SAMPLER 0xffff
#define PCO_IA_SAMPLER 0xfffe

static inline bool pco_volcanic_address_ivs_enabled(void)
{
   return debug_get_bool_option("PVR_VOLCANIC_ADDRESS_IVS", false);
}

static inline bool pco_volcanic_paired_mma_enabled(void)
{
   return debug_get_bool_option("PVR_VOLCANIC_F16X2_PAIRED", true);
}

static inline bool pco_volcanic_dual_batch_enabled(void)
{
   return debug_get_bool_option("PVR_VOLCANIC_MATVEC_DUAL_BATCH", false);
}

static inline unsigned pco_volcanic_dot_tree_width(void)
{
   if (!debug_get_bool_option("PVR_VOLCANIC_DOT_TREE", true))
      return 0;
   return debug_get_num_option("PVR_VOLCANIC_DOT_TREE", 2) == 4 ? 4 : 2;
}

/* Compiler-specific forward-declarations. */
typedef struct _pco_shader pco_shader;

/** Generic range struct. */
typedef struct _pco_range {
   unsigned start;
   unsigned count;
   union {
      unsigned stride;
      unsigned offset;
   };
} pco_range;

#define PCO_MAX_VERTEX_ATTRIBS 32U
#define PCO_VS_ATTRIB_SLOTS (VERT_ATTRIB_GENERIC0 + PCO_MAX_VERTEX_ATTRIBS)

/** PCO vertex shader-specific data. */
typedef struct _pco_vs_data {
   /** Attributes/input mappings. */
   pco_range attribs[PCO_VS_ATTRIB_SLOTS];

   enum pipe_format attrib_formats[PCO_VS_ATTRIB_SLOTS];

   /** Varyings/output mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   unsigned clip_count;
   unsigned cull_count;

   nir_xfb_info *xfb_info;

   unsigned f32_smooth; /** Number of F32 linear varyings. */
   unsigned f32_flat; /** Number of F32 flat varyings. */
   unsigned f32_npc; /** Number of F32 NPC varyings. */

   unsigned f16_smooth; /** Number of F16 linear varyings. */
   unsigned f16_flat; /** Number of F16 flat varyings. */
   unsigned f16_npc; /** Number of F16 NPC varyings. */

   unsigned vtxouts; /** How many vertex outputs are written to. */

   bool gpl_prolog; /** Emit stores to VTXIN registers instead of UVSW. */

   /* Per-slot global subgroup scratch BO (only when VS uses cross-lane ops). */
   pco_range shmem;
   bool global_shmem;
   uint32_t global_shmem_size;
} pco_vs_data;

enum pco_front_face_op {
   PCO_FRONT_FACE_OP_NOP,
   PCO_FRONT_FACE_OP_SWAP,
   PCO_FRONT_FACE_OP_TRUE,
};

/** PCO fragment shader-specific data. */
typedef struct _pco_fs_data {
   /** Varyings/input mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   /** Results/output mappings. */
   pco_range outputs[FRAG_RESULT_MAX];

   /** If outputs are to be placed in tile buffers. */
   uint8_t output_tile_buffers;

   /** Fragment output formats. */
   enum pipe_format output_formats[FRAG_RESULT_MAX];

   /** On-chip input attachment mappings. */
   pco_range ias_onchip[8];

   /** On-chip input attachment formats. */
   enum pipe_format ia_formats[8];

   uint8_t ia_tile_buffers;
   uint8_t ia_has_stencil;

   unsigned num_tile_buffers;

   pco_range meta;
   pco_range depth_clamp; /* Ordered viewport depth bounds, if needed. */

   gl_frag_result z_replicate;

   /* Blend options. */
   nir_lower_blend_options blend_opts;
   pco_range blend_consts;
   uint8_t blend_consts_needed;

   uint16_t rasterization_samples;

   pco_range tile_buffers;

   pco_range sample_locations;

   gl_varying_slot view_index_slot;

   struct {
      bool w; /** Whether the shader uses pos.w. */
      bool z; /** Whether the shader uses pos.z */
      bool pntc; /** Whether the shader uses point coord. */
      bool generated_prim_id; /** PrimitiveId from DOUTI, not a flat export. */
      bool phase_change; /** Whether the shader does a phase change. */
      bool fbfetch; /** Whether the shader fetches from the framebuffer. */
      bool depth_feedback;
      bool discard;
      bool sample_shading;
      bool sample_locations;
      bool alpha_to_coverage;
      bool alpha_to_one;
      bool olchk_skip;
      bool no_isp_feedback;
      bool color_only_discard;
   } uses;

   struct {
      bool color_write_enable;
   } meta_present;

   bool gpl_defer_epilogue; /** Write raw color outputs to reserved TEMP ABI regs. */
   bool gpl_epilogue; /** Read raw color inputs from reserved TEMP ABI regs. */
   pco_range gpl_dual_src_output; /** Reserved TEMP range for dual-source RT0 index=1. */

   /* Per-slot global subgroup scratch BO (only when FS uses cross-lane ops). */
   pco_range shmem;
   bool global_shmem;
   uint32_t global_shmem_size;

   /** Read gl_FragCoord.xy from the sample position, not the pixel position. */
   bool fragcoord_from_sample;
} pco_fs_data;

#define PCO_VOLCANIC_MAX_UBO_SH_SPANS 24U

/** Preloaded UBO span promoted directly into SH registers via DOUTD. */
typedef struct _pco_ubo_sh_span {
   uint16_t set;
   uint16_t binding;
   uint16_t ubo_dword_offset;
   uint16_t dword_count;
   uint16_t sh_start;
   uint16_t desc_sh; /** Graphics descriptor in the patched stage SH image. */
} pco_ubo_sh_span;

#define PCO_VOLCANIC_MAX_DESC_SH 64U

/** Shared registers of a descriptor binding that a draw uses. */
typedef struct _pco_desc_sh {
   uint16_t set;
   uint16_t binding;
   uint16_t sh_start;
   uint16_t dwords; /** Size of each descriptor, without what no shader reads. */
} pco_desc_sh;

typedef struct _pco_gfx_ubo_sh {
   unsigned count;
   /* Pixel PDS has room for 31 bursts: two per span and one tail. */
   pco_ubo_sh_span spans[15];

   /** Where the descriptors are, apart from dynamic buffers. */
   unsigned desc_count;
   pco_desc_sh descs[PCO_VOLCANIC_MAX_DESC_SH];
} pco_gfx_ubo_sh;

/** PCO compute shader-specific data. */
typedef struct _pco_cs_data {
   unsigned workgroup_size[3]; /** Workgroup size. */

   pco_range shmem;
   bool zero_shmem;
   bool global_shmem;
   bool local_shmem;
   bool local_ap_atomics;
   bool multislot_slot_cs;
   bool guarded_tickets;
   uint32_t global_shmem_size;

   unsigned usc_base_shareds;
   unsigned ubo_sh_span_count;
   pco_ubo_sh_span ubo_sh_spans[PCO_VOLCANIC_MAX_UBO_SH_SPANS];
} pco_cs_data;

/** PCO image descriptor metadata. */
enum pco_image_meta {
   PCO_IMAGE_META_LAYER_SIZE,
   PCO_IMAGE_META_BUFFER_ELEMS,
   PCO_IMAGE_META_Z_SLICE,
   PCO_IMAGE_META_PCK_INFO,

   PCO_IMAGE_META_COUNT,

   /* Volcanic storage images use the high dword of IMAGE_WORD2 in the
    * shader-visible copy. Texel buffers use that slot for their size.
    */
   PCO_VOLCANIC_IMAGE_META_LAYER_SIZE = PCO_IMAGE_META_BUFFER_ELEMS,

   /* Separate sampled image: WORD3.lo in memory, after the heap index
    * and WORD0..2 in shared registers.
    */
   PCO_VOLCANIC_IMAGE_META_BORDER_BANK = PCO_IMAGE_META_Z_SLICE,
};

/* Separate Volcanic samplers have normal and gather runs of heap slots. */
#define PCO_VOLCANIC_SAMPLER_BANK_COUNT 4U

/** PCO sampler descriptor metadata. */
enum pco_sampler_meta {
   PCO_SAMPLER_META_COMPARE_OP,
   PCO_SAMPLER_META_RSVD0,
   PCO_SAMPLER_META_RSVD1,
   PCO_SAMPLER_META_RSVD2,

   PCO_SAMPLER_META_COUNT,
};

/* Volcanic draw shared registers carry only metadata read by shaders
 * (COMPARE_OP). RSVD0..2 stay in the CPU/backing descriptor only.
 */
#define PCO_VOLCANIC_SAMPLER_SH_META_COUNT 1U

#define PCO_SMP_STATE_FLAG_GATHER       (1U << 0)
#define PCO_SMP_STATE_FLAG_BARE_SAMPLER (1U << 1)
#define PCO_SMP_STATE_FLAG_COMBINED     (1U << 2)

#define PCO_TEX_BACKEND_FLAG_BARE_SAMPLER (1U << 30)
#define PCO_TEX_BACKEND_FLAG_COMBINED     (1U << 31)
#define PCO_TEX_BACKEND_FLAG_MASK \
   (PCO_TEX_BACKEND_FLAG_BARE_SAMPLER | PCO_TEX_BACKEND_FLAG_COMBINED)

/** PCO descriptor binding data. */
typedef struct _pco_binding_data {
   pco_range range; /** Descriptor location range. */
   bool used; /** Whether the descriptor binding is used by the shader. */

   /** Whether the descriptor binding is a combined image sampler. */
   bool is_img_smp;
   bool is_separate_sampler;
   bool is_mutable;

   /** Whether the descriptor binding is an inline uniform block. */
   bool is_inline_ubo;

   /** Whether the descriptor binding can only be read as a uniform buffer. */
   bool is_ubo;

   /** The uploaded buffer base already includes the binding offset. */
   bool buffer_offset_is_zero;

   /** A single UBO, whose loads are bounds checked without branches so that
    * they can be replaced by a DOUTD preload. The driver selects which are.
    */
   bool ubo_sh_eligible;

   /** Volcanic inline block size in bytes, before SH allocation. */
   uint32_t inline_ubo_size;

   /** Volcanic in-memory descriptor byte/slot offsets (~0U if none/dynamic). */
   uint32_t offset;
   uint32_t stride;
   uint32_t tex_slot_offset;
   uint32_t tex_slot_stride;
} pco_binding_data;

/** PCO descriptor set data. */
typedef struct _pco_descriptor_set_data {
   pco_range range; /** Descriptor location range. */
   pco_range dynamic_range; /** Dynamic descriptor location range. */

   unsigned binding_count; /** Number of bindings. */
   pco_binding_data *bindings; /** Descriptor set bindings. */

   bool used; /** Whether the descriptor set is used by the shader. */
   bool in_memory; /** True when descriptors live in GPU memory + tex_state_bo. */
   bool dynamic_access; /** True when any binding in the set is dynamically indexed. */
} pco_descriptor_set_data;

/** PCO push constant data. */
typedef struct _pco_push_const_data {
   pco_range range; /** Push constant range. */

   unsigned used;
} pco_push_const_data;

/** PCO common data. */
typedef struct _pco_common_data {
   /** System value mappings. */
   pco_range sys_vals[SYSTEM_VALUE_MAX];

   /** Descriptor set data. */
   pco_descriptor_set_data desc_sets[PVR_MAX_DESCRIPTOR_SETS];

   /** Push constant data. */
   pco_push_const_data push_consts;

   pco_range point_sampler;
   pco_range ia_sampler;

   unsigned temps; /** Number of allocated temp registers. */
   unsigned vtxins; /** Number of allocated vertex input registers. */
   unsigned interns; /** Number of allocated internal registers. */
   unsigned preamble_temps; /** Number of allocated temps for preamble func. */

   unsigned spilled_temps;
   pco_range spill_info; /* addr_lo, addr_hi, block_size */

   unsigned scratch;
   pco_range scratch_info; /* addr_lo, addr_hi, block_size */

   unsigned coeffs; /** Number of allocated coefficient registers. */
   unsigned shareds; /** Number of allocated shared registers. */

   /** Volcanic inline 32-bit constant pool allocated in SH shared registers. */
#define PCO_VOLCANIC_MAX_CONST_POOL 256U
#define PCO_VOLCANIC_CONST_POOL_HEADROOM 32U
   uint32_t const_pool[PCO_VOLCANIC_MAX_CONST_POOL];
   unsigned const_pool_count;
   unsigned const_pool_sh_start;

   unsigned entry_offset; /** Offset of the shader entrypoint. */
   unsigned preamble_offset; /** Offset of the shader preamble. */

   pco_range preamble; /** Preamble shared register info. */

   struct {
      bool atomics; /** Whether the shader uses atomics. */
      bool barriers; /** Whether the shader uses barriers. */
      bool indexed_inline_ubo; /** Uses lane-selected inline SH loads. */
      bool side_effects; /** Whether the shader has side effects. */
      bool empty; /** Whether the shader is empty. */
      bool point_sampler; /** Whether the shader uses a point sampler. */
      bool ia_sampler; /** Does the shader use an input attachment sampler? */
      bool usclib; /** Does the shader use usclib functions? */
      bool preamble; /** Does the shader have a preamble shader? */
   } uses;

   bool robust_buffer_access;
   bool robust_ssbo_access; /** Check SSBOs even without robust_buffer_access. */
   bool robust_image_access2;
   bool null_descriptor;
   bool image_2d_view_of_3d;
   bool image_sliced_view_of_3d;
   bool multiview;
} pco_common_data;

/* The bounded PCO buffer op uses the same descriptor ABI for UBOs and
 * SSBOs. Only a static UBO binding can own a span. Never match an ordinary
 * robust load_ubo: it may be a widened subword read in a partial dword.
 */
static inline bool pco_is_ubo_sh_load(const pco_common_data *common, nir_intrinsic_op op)
{
   return common->robust_buffer_access ? op == nir_intrinsic_load_ssbo_bounded_pco ||
                                         op == nir_intrinsic_load_ssbo_block_pco
                                       : op == nir_intrinsic_load_ubo;
}

/** PCO shader data. */
typedef struct _pco_data {
   union {
      pco_vs_data vs;
      pco_fs_data fs;
      pco_cs_data cs;
   };

   pco_common_data common;
   struct {
      const pco_gfx_ubo_sh *gfx_ubo_sh;
      unsigned dma_batch_width; /**< Zero selects the default width. */
      unsigned shared_load_pairs; /**< Maximum lookahead for widening shared reads. */
      unsigned shared_load_words; /**< Maximum widened shared read size in dwords. */
      bool stream_shared_loads;
      bool stream_row_pairs;
      bool stream_legacy_schedule;
      bool stream_packed_mma;
      bool compact_packed_mma;
      unsigned dot_tree; /**< Number of partial sums in a Q8 dot. */
      bool matvec_dual_batch;
      bool batch_short_reads;
      bool batch_staging_loads;
      unsigned temp_limit; /**< Preferred TEMP allocation before the full register file. */
      unsigned wgid_comps; /**< One for WorkGroupID.x, three if Y or Z is used. */
      unsigned dma_loads;
      unsigned dma_load_waits;
      unsigned ctrl_nops;
      unsigned fop_waits;
      unsigned tile_fmad_waits;
      bool uses_s8888_unpck;
      bool remat_pooled_constants;
      bool loop_pressure;
      unsigned batched_xyz_loads;
      bool shared_loads_coalesced;
      unsigned hoist_imad_products; /**< Mask of repeated products to hoist per loop. */
      bool keep_lane_inputs;
      bool reduce_address_ivs;
      bool uses_packed_mma;
      bool schedule_for_pressure;
      bool high_reg_pressure;
      bool uses_wait_scoreboard;
      bool quiet;
      unsigned reserved_temps; /**< Reserved TEMP[0..N-1] ABI handoff registers. */
      bool omit_ctrl_end; /**< Drain fences and fall through instead of CTRL.END. */
      bool olchk_pre_emitted; /**< Predecessor phase already emitted CTRL.OLCHK. */
      bool olchk_was_emitted; /**< Output: whether CTRL.OLCHK was emitted. */
      bool merge_cross_block_loads; /**< Allow cross-block load merges on compute. */
      bool has_cross_block_loads; /**< Output: local_only skipped a cross-block merge. */
      bool split_cross_block_loads; /**< Split local-only channels out of cross-block groups. */
      bool has_mixed_cross_block_loads; /**< Output: a cross-block group mixes local and cross-block uses. */
      bool disable_sample_schedule; /**< Skip Volcanic sample batching on VS/FS/CS. */
      bool disable_sample_vreg_alias; /**< Keep Volcanic sample batching SSA-only. */
      bool sample_schedule_applied; /**< Output: sample batching reordered IR. */
      bool disable_smp_war_pin; /**< Skip SMP source WAR avoidance in RA. */
      bool smp_war_pin_applied; /**< Output: RA avoided an SMP source WAR. */
      bool occ_retry_hard_limit; /**< Abort RA early when temp_limit cannot be met. */
   } volcanic;
} pco_data;

static inline unsigned pco_volcanic_compute_occ_bucket(unsigned temps)
{
   /* Volcanic cluster temp pool behaves like two halves of 480 registers
    * with 8-register allocation granularity (see
    * pvr_volcanic_compute_barrier_common_size). Higher values mean more
    * resident tasks per half.
    */
   return 480U / ALIGN_POT(MAX2(temps, 1U), 8U);
}

static inline unsigned pco_volcanic_next_occ_cliff_limit(unsigned temps)
{
   const unsigned aligned = ALIGN_POT(MAX2(temps, 1U), 8U);
   if (aligned <= 40U || aligned > 128U)
      return 0U;
   const unsigned prev = aligned - 8U;
   if (pco_volcanic_compute_occ_bucket(prev) >
       pco_volcanic_compute_occ_bucket(aligned))
      return prev;
   return 0U;
}

static inline bool
pco_volcanic_accept_cross_block_load_merge(const pco_data *baseline,
                                           const pco_data *merged)
{
   if (!baseline || !merged)
      return false;
   if (merged->common.spilled_temps > baseline->common.spilled_temps)
      return false;
   if (merged->common.scratch > baseline->common.scratch)
      return false;
   if (pco_volcanic_compute_occ_bucket(merged->common.temps) <
       pco_volcanic_compute_occ_bucket(baseline->common.temps))
      return false;
   const unsigned base_total = baseline->common.temps + baseline->common.vtxins;
   const unsigned merged_total = merged->common.temps + merged->common.vtxins;
   if (pco_volcanic_compute_occ_bucket(merged_total) <
       pco_volcanic_compute_occ_bucket(base_total))
      return false;
   return true;
}

static inline bool
pco_volcanic_accept_vs_sample_schedule(const pco_data *unbatched,
                                       const pco_data *batched)
{
   if (!unbatched || !batched)
      return false;
   if (batched->common.spilled_temps != 0U)
      return false;
   return pco_volcanic_accept_cross_block_load_merge(unbatched, batched);
}

static inline bool pco_volcanic_address_ivs_preserve_schedule(const pco_data *candidate,
                                                              unsigned waves,
                                                              const pco_data *prior,
                                                              unsigned prior_waves)
{
   return waves >= prior_waves &&
          candidate->common.spilled_temps <= prior->common.spilled_temps &&
          candidate->volcanic.dma_load_waits <= prior->volcanic.dma_load_waits;
}

/** PCO precompiled shader data. */
typedef struct PACKED _pco_precomp_data {
   uint8_t temps;
   uint8_t vtxins;

   uint16_t coeffs : 12;
   uint16_t shareds : 12;

   uint16_t size_dwords;

   uint8_t pad[1];

   uint32_t binary[];
} pco_precomp_data;
static_assert(sizeof(pco_precomp_data) == 8, "sizeof(pco_precomp_data) != 8");

pco_precomp_data pco_get_precomp_data(pco_shader *shader);

struct pvr_stats pco_get_pvr_stats(pco_shader *shader);
#endif /* PCO_DATA_H */
