/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 *
 * Opt-in, compile-time-gated diagnostic telemetry emitter for the PowerVR
 * Volcanic Vulkan ICD. When PVR_VOLCANIC_DIAG_TELEMETRY is not defined, all
 * macros compile to zero-cost no-ops with no symbols, strings, or threads.
 */

#ifndef PVR_VOLCANIC_DIAG_TELEMETRY_H
#define PVR_VOLCANIC_DIAG_TELEMETRY_H

#include <stdbool.h>
#include <stdint.h>

enum pvr_diag_op_type {
   PVR_DIAG_OP_NONE = 0,
   PVR_DIAG_OP_COMPILE = 1,
   PVR_DIAG_OP_FENCE_WAIT = 2,
   PVR_DIAG_OP_SUBMIT = 3,
   PVR_DIAG_OP_BPTC_TRANSCODE = 4,
};

enum pvr_diag_wait_reason {
   PVR_DIAG_WAIT_APP = 0,
   PVR_DIAG_WAIT_TRANSFER = 1,
   PVR_DIAG_WAIT_QUERY = 2,
   PVR_DIAG_WAIT_INDIRECT = 3,
   PVR_DIAG_WAIT_TESS = 4,
   PVR_DIAG_WAIT_EXT = 5,
   PVR_DIAG_WAIT_INTERNAL = 6,
   PVR_DIAG_WAIT_REASON_COUNT = 7,
};

enum pvr_diag_sub_cmd_type {
   PVR_DIAG_SUB_GFX = 0,
   PVR_DIAG_SUB_COMP = 1,
   PVR_DIAG_SUB_XFER = 2,
   PVR_DIAG_SUB_QUERY = 3,
   PVR_DIAG_SUB_INDIRECT = 4,
   PVR_DIAG_SUB_COUNT = 5,
};

enum pvr_diag_ind_reason {
   PVR_DIAG_IND_TESS_OVF = 0,
   PVR_DIAG_IND_TESS_OTHER = 1,
   PVR_DIAG_IND_GS = 2,
   PVR_DIAG_IND_XFB = 3,
   PVR_DIAG_IND_BASE = 4,
   PVR_DIAG_IND_BARRIER = 5,
   PVR_DIAG_IND_ORDER = 6,
   PVR_DIAG_IND_OTHER = 7,
   PVR_DIAG_IND_W_ARGS = 8,
   PVR_DIAG_IND_W_COMP_GS = 9,
   PVR_DIAG_IND_W_COMP_TESS = 10,
   PVR_DIAG_IND_W_TAIL = 11,
   PVR_DIAG_IND_W_ERR = 12,
   PVR_DIAG_IND_REASON_COUNT = 13,
};

enum pvr_diag_xfer_reason {
   PVR_DIAG_XFER_CB = 0,
   PVR_DIAG_XFER_CI = 1,
   PVR_DIAG_XFER_B2I = 2,
   PVR_DIAG_XFER_I2B = 3,
   PVR_DIAG_XFER_CC = 4,
   PVR_DIAG_XFER_CDS = 5,
   PVR_DIAG_XFER_FB = 6,
   PVR_DIAG_XFER_UB = 7,
   PVR_DIAG_XFER_BLT = 8,
   PVR_DIAG_XFER_FBCDC_SRC = 9,
   PVR_DIAG_XFER_FBCDC_DST = 10,
   PVR_DIAG_XFER_REASON_COUNT = 11,
};

/* Bitmask values for ind_rsn.spec_rej_mask (bitwise OR since epoch) and
 * ind_rsn.spec_rej_last (last rejected sub_cmd). Only recorded when a sub_cmd
 * containing PVR_VOLCANIC_DRAW_TESS takes the indirect fallback branch in
 * pvr_volcanic_queue.c instead of pvr_volcanic_submit_speculative_tess().
 */
enum pvr_diag_spec_rej_bit {
   /* Sub-command metadata gates (pvr_volcanic_sub_cmd_spec_meta_ok). */
   PVR_DIAG_SPEC_REJ_SIMULTANEOUS_USE  = 1U << 0,
   PVR_DIAG_SPEC_REJ_HAS_XFB_WRITES    = 1U << 1,
   PVR_DIAG_SPEC_REJ_HAS_MEM_WRITE     = 1U << 2,
   PVR_DIAG_SPEC_REJ_HAS_STORAGE_WRITE = 1U << 3,
   PVR_DIAG_SPEC_REJ_HAS_MID_RP_BARR   = 1U << 4,
   PVR_DIAG_SPEC_REJ_WRITES_EXT_IMP_BO = 1U << 5,
   PVR_DIAG_SPEC_REJ_QUERY_OPS         = 1U << 6,
   PVR_DIAG_SPEC_REJ_TIMESTAMP_OPS     = 1U << 7,
   PVR_DIAG_SPEC_REJ_VIS_TEST          = 1U << 8,

   /* Submit-time sub-command and pre-compute GS/tess gates. */
   PVR_DIAG_SPEC_REJ_NO_SPEC_FLAG      = 1U << 9,
   PVR_DIAG_SPEC_REJ_NO_RT_OR_DCE_MAPS = 1U << 10,
   PVR_DIAG_SPEC_REJ_GS_SUB_MISSING    = 1U << 11,
   PVR_DIAG_SPEC_REJ_GS_SUB_SIDE_FX    = 1U << 12,

   /* Loaded-attachment replay idempotency gates. */
   PVR_DIAG_SPEC_REJ_STENCIL_WRITE     = 1U << 13,
   PVR_DIAG_SPEC_REJ_COLOR_LOAD        = 1U << 14,
   PVR_DIAG_SPEC_REJ_DEPTH_LOAD_WRITE  = 1U << 15,
   PVR_DIAG_SPEC_REJ_LOAD_BLOCKED      = 1U << 16,
   PVR_DIAG_SPEC_REJ_LOAD_MODE_UNSAFE  = 1U << 17,

   /* Per-draw indirect_draws[] checks. */
   PVR_DIAG_SPEC_REJ_DRAW_NON_TESS     = 1U << 18,
   PVR_DIAG_SPEC_REJ_DRAW_XFB_ACTIVE   = 1U << 19,
   PVR_DIAG_SPEC_REJ_DRAW_NOT_SPEC     = 1U << 20,
   PVR_DIAG_SPEC_REJ_DRAW_NO_CMD_MAP   = 1U << 21,
   PVR_DIAG_SPEC_REJ_DRAW_BAD_OFFSET   = 1U << 22,

   /* Recording-time rejections (propagated via sub_cmd->spec_rej_rec_mask). */
   PVR_DIAG_SPEC_REJ_REC_COUNT_ONLY    = 1U << 23,
   PVR_DIAG_SPEC_REJ_REC_TESS_HAS_GS   = 1U << 24,
   PVR_DIAG_SPEC_REJ_REC_XFB_ACTIVE    = 1U << 25,
   PVR_DIAG_SPEC_REJ_REC_NO_MAPS       = 1U << 26,
   PVR_DIAG_SPEC_REJ_REC_MULTI_SLICE   = 1U << 27,

   /* Sub-reasons for PVR_DIAG_SPEC_REJ_LOAD_BLOCKED (recording time). */
   PVR_DIAG_SPEC_REJ_LOAD_BLK_BLEND    = 1U << 28,
   PVR_DIAG_SPEC_REJ_LOAD_BLK_MASK     = 1U << 29,
   PVR_DIAG_SPEC_REJ_LOAD_BLK_DEPTH_OP = 1U << 30,
   PVR_DIAG_SPEC_REJ_LOAD_BLK_MIX_CLR  = 1U << 31,
};

#define PVR_DIAG_SPEC_REJ_LOAD_BLK_MASK_ALL \
   (PVR_DIAG_SPEC_REJ_LOAD_BLK_BLEND | \
    PVR_DIAG_SPEC_REJ_LOAD_BLK_MASK | \
    PVR_DIAG_SPEC_REJ_LOAD_BLK_DEPTH_OP | \
    PVR_DIAG_SPEC_REJ_LOAD_BLK_MIX_CLR)

/* Bitmask values for xfer_rsn.b2i_rej_mask (bitwise OR since epoch) and
 * xfer_rsn.b2i_rej_last (last rejected vkCmdCopyBufferToImage region).
 * Recorded only when to_image == true falls back to the CPU transfer path in
 * pvr_volcanic_cmd_copy_buffer_image().
 */
enum pvr_diag_b2i_rej_bit {
   /* Top-level gates in pvr_volcanic_cmd_copy_buffer_image(). */
   PVR_DIAG_B2I_REJ_GPU_DISABLED     = 1U << 0,
   PVR_DIAG_B2I_REJ_NO_BO_OR_MSAA    = 1U << 1,
   PVR_DIAG_B2I_REJ_PATH_FBCDC       = 1U << 2,

   /* BPTC shadow path (pvr_volcanic_try_gpu_bptc_b2i). */
   PVR_DIAG_B2I_REJ_BPTC_META        = 1U << 3,
   PVR_DIAG_B2I_REJ_BPTC_UNALIGNED   = 1U << 4,
   PVR_DIAG_B2I_REJ_BPTC_SMALL_BLK   = 1U << 5,
   PVR_DIAG_B2I_REJ_BPTC_BOUNDS      = 1U << 6,
   PVR_DIAG_B2I_REJ_BPTC_ALIGN16_OVLP = 1U << 7,
   PVR_DIAG_B2I_REJ_BPTC_PIPE_OR_GRID = 1U << 8,

   /* D32_SFLOAT_S8_UINT path (pvr_volcanic_try_gpu_d32s8_b2i). */
   PVR_DIAG_B2I_REJ_D32S8_META       = 1U << 9,
   PVR_DIAG_B2I_REJ_D32S8_BOUNDS     = 1U << 10,
   PVR_DIAG_B2I_REJ_D32S8_ALIGN_OVLP = 1U << 11,
   PVR_DIAG_B2I_REJ_D32S8_PIPE_OR_GRID = 1U << 12,

   /* 2D twiddled path (pvr_volcanic_try_gpu_twiddle_b2i). BPTC uploads to
    * TRANSFER_SRC images also use it for the compressed blocks.
    */
   PVR_DIAG_B2I_REJ_TW_DEPTH_3D      = 1U << 13,
   PVR_DIAG_B2I_REJ_TW_IMG_TYPE      = 1U << 14,
   PVR_DIAG_B2I_REJ_TW_FMT_BYTES     = 1U << 15,
   PVR_DIAG_B2I_REJ_TW_OFFSET_ALIGN  = 1U << 16,
   PVR_DIAG_B2I_REJ_TW_BOUNDS        = 1U << 17,
   PVR_DIAG_B2I_REJ_TW_OVERLAP       = 1U << 18,
   PVR_DIAG_B2I_REJ_TW_SUBDWORD      = 1U << 19,
   PVR_DIAG_B2I_REJ_TW_PIPE          = 1U << 20,

   /* 3D twiddled (no GPU b2i path). */
   PVR_DIAG_B2I_REJ_3DTWIDDLED       = 1U << 21,

   /* Linear path in pvr_volcanic_cmd_copy_buffer_image(). */
   PVR_DIAG_B2I_REJ_LIN_SURFACE      = 1U << 22,
   PVR_DIAG_B2I_REJ_LIN_DIMS         = 1U << 23,
   PVR_DIAG_B2I_REJ_LIN_BUF_FITS     = 1U << 24,
   PVR_DIAG_B2I_REJ_LIN_OVERLAP      = 1U << 25,

   /* Catch-all unexpected fallback. */
   PVR_DIAG_B2I_REJ_OTHER            = 1U << 26,
};

/* Bitmask values for fsload_rej_mask (bitwise OR since epoch). */
enum pvr_diag_fsload_rej_bit {
   PVR_DIAG_FSLOAD_REJ_SUB_CMD        = 1U << 0,
   PVR_DIAG_FSLOAD_REJ_DS_CMP         = 1U << 1,
   PVR_DIAG_FSLOAD_REJ_NO_PIPE_STAGE  = 1U << 2,
   PVR_DIAG_FSLOAD_REJ_VS_NO_COVER    = 1U << 3,
   PVR_DIAG_FSLOAD_REJ_VS_STATE       = 1U << 4,
   PVR_DIAG_FSLOAD_REJ_FS_DISCARD     = 1U << 5,
   PVR_DIAG_FSLOAD_REJ_FS_CB_DYN      = 1U << 6,
   PVR_DIAG_FSLOAD_REJ_FS_UNCOND_MASK = 1U << 7,
   PVR_DIAG_FSLOAD_REJ_DRAW_STATE     = 1U << 8,
   PVR_DIAG_FSLOAD_REJ_DRAW_INST_FIRST = 1U << 9,
   PVR_DIAG_FSLOAD_REJ_TOPO_VCNT      = 1U << 10,
   PVR_DIAG_FSLOAD_REJ_VP_BOUNDS      = 1U << 11,
   PVR_DIAG_FSLOAD_REJ_CULL_FACING    = 1U << 12,
   PVR_DIAG_FSLOAD_REJ_AREA_EXTENT    = 1U << 13,
   PVR_DIAG_FSLOAD_REJ_SCISSOR        = 1U << 14,
   PVR_DIAG_FSLOAD_REJ_DESC_ALIAS     = 1U << 15,
   PVR_DIAG_FSLOAD_REJ_CLEAR_INTERACT = 1U << 16,
};

enum pvr_diag_tess_guard_rsn {
   PVR_DIAG_TG_SAME_CB = 0,
   PVR_DIAG_TG_ORDERED,
   PVR_DIAG_TG_MEM_WRITE,
   PVR_DIAG_TG_NON_GFX,
   PVR_DIAG_TG_WAIT_IDLE,
   PVR_DIAG_TG_CPU_ARG,
   PVR_DIAG_TG_VIS_TEST,
   PVR_DIAG_TG_NO_FRAG_WR,
   PVR_DIAG_TG_GFX_RD_UNK,
   PVR_DIAG_TG_SRC_WR_UNK,
   PVR_DIAG_TG_OVL_WW,
   PVR_DIAG_TG_OVL_RW,
   PVR_DIAG_TG_POLL_ERR,
   PVR_DIAG_TG_EVICT_CAP,
   PVR_DIAG_TG_RSN_COUNT,
};

enum pvr_diag_compile_stage {
   PVR_DIAG_STAGE_NONE = 0,
   PVR_DIAG_STAGE_VERT = 1,
   PVR_DIAG_STAGE_TESC = 2,
   PVR_DIAG_STAGE_TESE = 3,
   PVR_DIAG_STAGE_GEOM = 4,
   PVR_DIAG_STAGE_FRAG = 5,
   PVR_DIAG_STAGE_COMP = 6,
};

/* Opt-in per-kick GPU profiler, see pvr_kick_prof_create(). */
enum pvr_kick_engine {
   PVR_KICK_ENGINE_GEOM = 0,
   PVR_KICK_ENGINE_FRAG = 1,
   PVR_KICK_ENGINE_COMP = 2,
   PVR_KICK_ENGINE_COUNT = 3,
};

#define PVR_KICK_DEP(_engine) (1U << PVR_KICK_ENGINE_##_engine)
#define PVR_KICK_DEP_ALL      ((1U << PVR_KICK_ENGINE_COUNT) - 1U)

/* Engine dependency mask for a compute kick. Firmware prevent_all_overlap
 * serializes the kick against every engine even when the explicit syncobj wait
 * excludes fragments.
 */
static inline uint32_t
pvr_kick_compute_deps(bool waited_all,
                      bool prevent_all_overlap,
                      bool can_overlap_gfx,
                      bool has_wait_sync)
{
   if (waited_all || prevent_all_overlap)
      return PVR_KICK_DEP_ALL;
   if (can_overlap_gfx)
      return has_wait_sync ? PVR_KICK_DEP(COMP) : 0U;
   return PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(COMP);
}

/* Engine dependency mask for a geometry kick.
 *
 * When wait_frag_in_geom is true, geometry waits on volcanic_gfx_sync while
 * lanes are open (excluding the concurrent compute lane) or on
 * volcanic_wait_sync when joined (all engines). When wait_frag_in_geom is
 * false, geometry waits on volcanic_geom_wait_sync (prior GEOM or COMP_PRE)
 * plus same-context GEOM FIFO; it does not wait on FRAG via syncobj, and it
 * still waits on COMP when volcanic_geom_wait_sync holds a compute pre-pass
 * even while lanes are open.
 */
static inline uint32_t
pvr_kick_geom_deps(bool wait_frag_in_geom,
                   bool gfx_sync_open,
                   bool has_geom_wait_sync,
                   bool geom_wait_is_comp)
{
   if (wait_frag_in_geom) {
      if (!gfx_sync_open)
         return PVR_KICK_DEP_ALL;
      return PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(FRAG);
   }
   if (has_geom_wait_sync && geom_wait_is_comp)
      return PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(COMP);
   return PVR_KICK_DEP(GEOM);
}

enum pvr_kick_kind {
   PVR_KICK_GEOM = 0,
   PVR_KICK_FRAG_DRAW = 1,
   PVR_KICK_FRAG_CLEAR = 2,
   PVR_KICK_COMP_MAIN = 3,
   PVR_KICK_COMP_PRE = 4, /* Tessellation/geometry shader pre-pass. */
   PVR_KICK_WAIT = 5, /* Not a kick: external waits that later kicks follow. */
   PVR_KICK_KIND_COUNT = 6,
};

enum pvr_kick_flag {
   PVR_KICK_FLAG_GEOM_WAIT_FRAG = 1U << 0, /* w */
   PVR_KICK_FLAG_BARRIER = 1U << 1, /* b */
   PVR_KICK_FLAG_LOAD = 1U << 2, /* l */
   PVR_KICK_FLAG_MEM_WRITE = 1U << 3, /* m */
   PVR_KICK_FLAG_EXTERNAL = 1U << 4, /* x */
   PVR_KICK_FLAG_TESS = 1U << 5, /* t */
   PVR_KICK_FLAG_RESET = 1U << 6, /* r: set by the profiler */
};

/* What the dispatches of a compute kick are for. */
enum pvr_kick_origin {
   PVR_KICK_ORIGIN_APP = 1U << 0, /* vkCmdDispatch*() */
   PVR_KICK_ORIGIN_GS_PRE = 1U << 1, /* Lowered tessellation/geometry shaders. */
   PVR_KICK_ORIGIN_B2I = 1U << 2, /* Buffer to image copy. */
   PVR_KICK_ORIGIN_CI = 1U << 3, /* Image to image copy. */
   PVR_KICK_ORIGIN_I2B = 1U << 4, /* Image to buffer copy. */
   PVR_KICK_ORIGIN_BUF = 1U << 5, /* Buffer copy, fill, update, query results. */
   PVR_KICK_ORIGIN_OTHER = 1U << 6, /* Anything else, e.g. indirect draw packing. */
};
#define PVR_KICK_ORIGIN_COUNT 7U

/* Internal compute/transfer tags logged by FreePVRKickProf (first=/last=). */
#define PVR_KICK_HASH_COPY_1D_1B        0xc0910101U
#define PVR_KICK_HASH_COPY_1D_4B        0xc0910104U
#define PVR_KICK_HASH_COPY_1D_16B       0xc0910110U
#define PVR_KICK_HASH_COPY_1D_128B      0xc0910180U
#define PVR_KICK_HASH_COPY_3D_1B        0xc0910301U
#define PVR_KICK_HASH_COPY_3D_4B        0xc0910304U
#define PVR_KICK_HASH_COPY_3D_16B       0xc0910310U
#define PVR_KICK_HASH_COPY_3D_128B      0xc0910380U
#define PVR_KICK_HASH_FILL_1D_4B        0xc0910f04U
#define PVR_KICK_HASH_COPY_OCC_32       0xc0910c32U
#define PVR_KICK_HASH_COPY_OCC_64       0xc0910c64U
#define PVR_KICK_HASH_COPY_OCC_32_AVAIL 0xc091ca32U
#define PVR_KICK_HASH_COPY_OCC_64_AVAIL 0xc091ca64U
#define PVR_KICK_HASH_PACK_IDX_IND      0xc091d1d0U
#define PVR_KICK_HASH_TWIDDLE_COPY      0xc0917201U
#define PVR_KICK_HASH_SUBDWORD_TWIDDLE  0xc0917202U
#define PVR_KICK_HASH_PACKED_DS_I2I     0xc0917203U
#define PVR_KICK_HASH_TWIDDLE_COPY_FAST 0xc0917204U
#define PVR_KICK_HASH_FBCDC_RAW_I2I       0xc091fb01U
#define PVR_KICK_HASH_FBCDC_RAW_I2I_NIR   0xc091fb02U
#define PVR_KICK_HASH_FBCDC_RAW_I2I_NIR16 0xc091fb03U

/* Attachments, after one bit for each color attachment. */
#define PVR_KICK_ATT_COLORS  0xffU
#define PVR_KICK_ATT_DEPTH   (1U << 8)
#define PVR_KICK_ATT_STENCIL (1U << 9)
#define PVR_KICK_ATT_DS      (PVR_KICK_ATT_DEPTH | PVR_KICK_ATT_STENCIL)

struct pvr_kick_info {
   uint64_t submit_ns; /* CLOCK_MONOTONIC, taken just before the kick. */
   uint32_t job_num; /* Shared by the geometry and fragment kicks of a pass. */
   uint32_t draws;
   uint32_t dispatches;
   uint32_t width;
   uint32_t height;
   uint32_t samples;
   uint32_t part; /* Of a render split for pvr_kick_prof_split_hash(), or 0. */
   enum pvr_kick_kind kind;
   uint32_t deps; /* PVR_KICK_DEP() mask of engines this kick waited on. */
   uint32_t flags; /* enum pvr_kick_flag */
   uint32_t origins; /* enum pvr_kick_origin mask, compute only. */
   bool comp_pao; /* firmware prevent_all_overlap, compute only. */
   bool comp_ovl; /* overlapped with graphics, compute only. */
   /* Attachments copied from memory to the tiles at the start of a render, and
    * back at the end, with their uncompressed sizes. Fragment kicks only.
    */
   uint32_t load_mask;
   uint32_t store_mask;
   uint64_t load_bytes;
   uint64_t store_bytes;
   uint32_t tile_buffers; /* Color that did not fit on-chip, and is in memory. */
   /* SPIR-V hashes, as in FreePVRStats, for the first and last draw: the last
    * pre-rasterization stage and the fragment shader. 0 is none or unknown.
    * For compute, geom_hash is for the first and last dispatch with a hash: the
    * compute shader, or the last pre-rasterization stage for a pre-pass.
    */
   uint32_t geom_hash[2];
   uint32_t frag_hash[2];
};

/* Firmware layout: struct rogue_context_reset_reason_data. */
#define PVR_KICK_RESET_STATUS_DWORDS 2U

/* The contexts of a queue which report their resets. Pre-passes are compute. */
enum pvr_kick_ctx {
   PVR_KICK_CTX_RENDER,
   PVR_KICK_CTX_COMPUTE,
   PVR_KICK_CTX_COUNT,
};

struct pvr_kick_prof;

struct pvr_diag_op_token {
#ifdef PVR_VOLCANIC_DIAG_TELEMETRY
   uint64_t start_ns;
   int32_t slot;
   uint8_t type;
   uint8_t wait_reason;
   uint8_t active;
#else
   uint8_t unused;
#endif
};

#ifdef PVR_VOLCANIC_DIAG_TELEMETRY

#include <stdatomic.h>
#include <stdbool.h>

void pvr_volcanic_diag_telemetry_acquire(void);
void pvr_volcanic_diag_telemetry_release(void);
bool pvr_volcanic_diag_telemetry_is_enabled(void);

struct pvr_diag_op_token
pvr_volcanic_diag_telemetry_op_begin(enum pvr_diag_op_type type);
void
pvr_volcanic_diag_telemetry_op_end(struct pvr_diag_op_token token);

uint8_t
pvr_volcanic_diag_telemetry_wait_push(enum pvr_diag_wait_reason reason);
void
pvr_volcanic_diag_telemetry_wait_pop(uint8_t prev_reason);
void
pvr_volcanic_diag_telemetry_fence_wait_suppress_push(void);
void
pvr_volcanic_diag_telemetry_fence_wait_suppress_pop(void);
void
pvr_volcanic_diag_telemetry_sub_cmd(enum pvr_diag_sub_cmd_type type);
void
pvr_volcanic_diag_telemetry_ind_reason(enum pvr_diag_ind_reason reason);
void
pvr_volcanic_diag_telemetry_xfer_reason(enum pvr_diag_xfer_reason reason);
void
pvr_volcanic_diag_telemetry_spec_rej(uint64_t mask);
void
pvr_volcanic_diag_telemetry_b2i_rej(uint64_t mask);
void
pvr_volcanic_diag_telemetry_fsload_hit(void);
void
pvr_volcanic_diag_telemetry_fsload_rej(uint64_t mask);
void
pvr_volcanic_diag_telemetry_tess_ovf(uint64_t patches, uint64_t max_level);
void
pvr_volcanic_diag_telemetry_tess_ovf_expand(uint64_t tot_v,
                                            uint64_t tot_i,
                                            uint64_t reg_draws);
void
pvr_volcanic_diag_telemetry_tess_cdm_ready(void);
void
pvr_volcanic_diag_telemetry_tess_cdm_blocked(uint64_t wait_ns);
void
pvr_volcanic_diag_telemetry_tess_ovf_true(void);
void
pvr_volcanic_diag_telemetry_tess_replay(void);
void
pvr_volcanic_diag_telemetry_tess_cdm_fallback(void);
void
pvr_volcanic_diag_telemetry_tess_guard_blk(enum pvr_diag_tess_guard_rsn reason);

void pvr_volcanic_diag_telemetry_present(void);
void pvr_volcanic_diag_telemetry_compile_begin(enum pvr_diag_compile_stage stage,
                                               uint32_t spv_hash,
                                               uint32_t spv_words);
void pvr_volcanic_diag_telemetry_compile_phase(uint32_t phase);
void pvr_volcanic_diag_telemetry_compile_substep(uint32_t substep);
void pvr_volcanic_diag_telemetry_compile_stage(enum pvr_diag_compile_stage stage,
                                               uint32_t spv_hash,
                                               uint32_t spv_words);
void pvr_volcanic_diag_telemetry_compile_aux(uint32_t aux_hash,
                                             uint32_t aux_words);
void pvr_volcanic_diag_telemetry_compile_end(void);
void pvr_volcanic_diag_telemetry_compile_diag_ptrs(_Atomic uint32_t **phase_out,
                                                   _Atomic uint32_t **iter_out);
void pvr_volcanic_diag_telemetry_compile_substep_ptr(_Atomic uint32_t **substep_out);
uint64_t pvr_volcanic_diag_telemetry_alloc_add(uint64_t bytes,
                                               uint64_t *epoch_out);
void pvr_volcanic_diag_telemetry_alloc_sub(uint64_t bytes, uint64_t epoch);

/* Returns NULL unless FREEPVR_KICK_PROFILE or debug.freepvr.kick_profile is 1, or
 * the 8 hex digits of pvr_kick_prof_split_hash().
 */
struct pvr_kick_prof *pvr_kick_prof_create(void);
/* The fragment shader which starts the renders to split, or 0. */
uint32_t pvr_kick_prof_split_hash(void);
/* Logs what is left and closes every tracked fd. */
void pvr_kick_prof_destroy(struct pvr_kick_prof *prof);
/* status is PVR_KICK_RESET_STATUS_DWORDS zeroed dwords that the firmware
 * writes when it resets ctx. Must outlive prof.
 */
void pvr_kick_prof_set_reset_status(struct pvr_kick_prof *prof,
                                    enum pvr_kick_ctx ctx,
                                    void *status);
void pvr_kick_prof_set_geom_wait_comp(struct pvr_kick_prof *prof, bool is_comp);
bool pvr_kick_prof_geom_wait_is_comp(const struct pvr_kick_prof *prof);
void pvr_kick_prof_begin_submit(struct pvr_kick_prof *prof);
/* Takes ownership of sync_fd. Pass -1 if the kick has no fence to time. */
void pvr_kick_prof_track(struct pvr_kick_prof *prof,
                         const struct pvr_kick_info *info,
                         int sync_fd);

struct pvr_diag_wait_guard {
   uint8_t prev_reason;
   uint8_t active;
};

static inline void
pvr_diag_wait_guard_cleanup(struct pvr_diag_wait_guard *guard)
{
   if (guard->active)
      pvr_volcanic_diag_telemetry_wait_pop(guard->prev_reason);
}

struct pvr_diag_fence_wait_suppress_guard {
   uint8_t active;
};

static inline void
pvr_diag_fence_wait_suppress_guard_cleanup(
   struct pvr_diag_fence_wait_suppress_guard *guard)
{
   if (guard->active)
      pvr_volcanic_diag_telemetry_fence_wait_suppress_pop();
}

#define PVR_DIAG_CONCAT_INNER(_a, _b) _a##_b
#define PVR_DIAG_CONCAT(_a, _b) PVR_DIAG_CONCAT_INNER(_a, _b)

/* Suppress nested PVR_DIAG_OP_FENCE_WAIT samples within a polling loop so one
 * logical wait emits one telemetry sample with the full elapsed duration. */
#define PVR_DIAG_SUPPRESS_FENCE_WAIT_SCOPE() \
   struct pvr_diag_fence_wait_suppress_guard \
      PVR_DIAG_CONCAT(_pvr_diag_fw_suppress_guard_, __COUNTER__) \
         __attribute__((cleanup(pvr_diag_fence_wait_suppress_guard_cleanup), unused)) = \
            pvr_volcanic_diag_telemetry_is_enabled() \
               ? (pvr_volcanic_diag_telemetry_fence_wait_suppress_push(), \
                  (struct pvr_diag_fence_wait_suppress_guard){ .active = 1U }) \
               : (struct pvr_diag_fence_wait_suppress_guard){ 0 }

/* Scoped wait-reason guard; must be placed inside a block scope. */
#define PVR_DIAG_WAIT_SCOPE(_reason) \
   struct pvr_diag_wait_guard \
      PVR_DIAG_CONCAT(_pvr_diag_wait_guard_, __COUNTER__) \
         __attribute__((cleanup(pvr_diag_wait_guard_cleanup), unused)) = \
            pvr_volcanic_diag_telemetry_is_enabled() \
               ? (struct pvr_diag_wait_guard){ \
                    .prev_reason = \
                       pvr_volcanic_diag_telemetry_wait_push(_reason), \
                    .active = 1U, \
                 } \
               : (struct pvr_diag_wait_guard){ 0 }

#define PVR_DIAG_ENABLED() pvr_volcanic_diag_telemetry_is_enabled()

#define PVR_DIAG_SUB_ADD(_type) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_sub_cmd(_type); \
   } while (0)

#define PVR_DIAG_IND_RSN_ADD(_reason) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_ind_reason(_reason); \
   } while (0)

#define PVR_DIAG_XFER_RSN_ADD(_reason) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_xfer_reason(_reason); \
   } while (0)

#define PVR_DIAG_SPEC_REJ_ADD(_mask) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_spec_rej((_mask)); \
   } while (0)

#define PVR_DIAG_SPEC_REJ_REC_OR(_sub, _bits) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         (_sub)->spec_rej_rec_mask |= (_bits); \
   } while (0)

#define PVR_DIAG_B2I_REJ_ADD(_mask) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_b2i_rej((_mask)); \
   } while (0)

#define PVR_DIAG_FSLOAD_HIT_ADD() \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_fsload_hit(); \
   } while (0)

#define PVR_DIAG_FSLOAD_REJ_ADD(_mask) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_fsload_rej((_mask)); \
   } while (0)

#define PVR_DIAG_IND_TESS_OVF_ADD(_patches, _lvl) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_tess_ovf((_patches), (_lvl)); \
   } while (0)

#define PVR_DIAG_IND_TESS_OVF_EXPAND_ADD(_tot_v, _tot_i, _reg_draws) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_tess_ovf_expand((_tot_v), (_tot_i), \
                                                     (_reg_draws)); \
   } while (0)

#define PVR_DIAG_TESS_CDM_READY_ADD() \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_tess_cdm_ready(); \
   } while (0)

#define PVR_DIAG_TESS_CDM_BLOCKED_ADD(_wait_ns) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_tess_cdm_blocked((_wait_ns)); \
   } while (0)

#define PVR_DIAG_TESS_OVF_TRUE_ADD() \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_tess_ovf_true(); \
   } while (0)

#define PVR_DIAG_TESS_REPLAY_ADD() \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_tess_replay(); \
   } while (0)

#define PVR_DIAG_TESS_CDM_FALLBACK_ADD() \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_tess_cdm_fallback(); \
   } while (0)

#define PVR_DIAG_TESS_GUARD_BLK_ADD(_rsn) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_tess_guard_blk((_rsn)); \
   } while (0)

#define PVR_DIAG_ACQUIRE() pvr_volcanic_diag_telemetry_acquire()
#define PVR_DIAG_RELEASE() pvr_volcanic_diag_telemetry_release()

#define PVR_DIAG_OP_BEGIN(_type) \
   (pvr_volcanic_diag_telemetry_is_enabled() \
       ? pvr_volcanic_diag_telemetry_op_begin(_type) \
       : (struct pvr_diag_op_token){ 0 })

#define PVR_DIAG_OP_END(_tok) \
   do { \
      if ((_tok).active) \
         pvr_volcanic_diag_telemetry_op_end(_tok); \
   } while (0)

#define PVR_DIAG_PRESENT() \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_present(); \
   } while (0)

#define PVR_DIAG_COMPILE_BEGIN(_stage, _hash, _words) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_compile_begin((_stage), (_hash), (_words)); \
   } while (0)

#define PVR_DIAG_COMPILE_PHASE(_phase) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_compile_phase(_phase); \
   } while (0)

#define PVR_DIAG_COMPILE_SUBSTEP(_sub) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_compile_substep(_sub); \
   } while (0)

#define PVR_DIAG_COMPILE_STAGE(_stage, _hash, _words) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_compile_stage((_stage), (_hash), (_words)); \
   } while (0)

#define PVR_DIAG_COMPILE_AUX(_hash, _words) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_compile_aux((_hash), (_words)); \
   } while (0)

#define PVR_DIAG_COMPILE_END() \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_compile_end(); \
   } while (0)

#define PVR_DIAG_COMPILE_DIAG_PTRS(_phase_out, _iter_out) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_compile_diag_ptrs((_phase_out), (_iter_out)); \
      else { \
         *(_phase_out) = NULL; \
         *(_iter_out) = NULL; \
      } \
   } while (0)

#define PVR_DIAG_COMPILE_SUBSTEP_PTR(_substep_out) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) \
         pvr_volcanic_diag_telemetry_compile_substep_ptr(_substep_out); \
      else \
         *(_substep_out) = NULL; \
   } while (0)

#define PVR_DIAG_ALLOC_ADD(_bo, _bytes) \
   do { \
      if (pvr_volcanic_diag_telemetry_is_enabled()) { \
         (_bo)->diag_requested_size = \
            pvr_volcanic_diag_telemetry_alloc_add((_bytes), \
                                                  &(_bo)->diag_epoch); \
      } else { \
         (_bo)->diag_requested_size = 0U; \
         (_bo)->diag_epoch = 0U; \
      } \
   } while (0)

#define PVR_DIAG_ALLOC_SUB(_bo) \
   do { \
      if ((_bo)->diag_requested_size != 0U && \
          pvr_volcanic_diag_telemetry_is_enabled()) { \
         pvr_volcanic_diag_telemetry_alloc_sub((_bo)->diag_requested_size, \
                                               (_bo)->diag_epoch); \
      } \
   } while (0)

#else /* !PVR_VOLCANIC_DIAG_TELEMETRY */

#define PVR_DIAG_ACQUIRE() ((void)0)
#define PVR_DIAG_RELEASE() ((void)0)
#define PVR_DIAG_OP_BEGIN(_type) ((struct pvr_diag_op_token){ 0 })
#define PVR_DIAG_OP_END(_tok) ((void)(_tok))
#define PVR_DIAG_PRESENT() ((void)0)
#define PVR_DIAG_COMPILE_BEGIN(_stage, _hash, _words) \
   ((void)(_stage), (void)(_hash), (void)(_words))
#define PVR_DIAG_COMPILE_PHASE(_phase) ((void)(_phase))
#define PVR_DIAG_COMPILE_SUBSTEP(_sub) ((void)(_sub))
#define PVR_DIAG_COMPILE_STAGE(_stage, _hash, _words) \
   ((void)(_stage), (void)(_hash), (void)(_words))
#define PVR_DIAG_COMPILE_AUX(_hash, _words) \
   ((void)(_hash), (void)(_words))
#define PVR_DIAG_COMPILE_END() ((void)0)
#define PVR_DIAG_COMPILE_DIAG_PTRS(_phase_out, _iter_out) \
   do { \
      *(_phase_out) = NULL; \
      *(_iter_out) = NULL; \
   } while (0)
#define PVR_DIAG_COMPILE_SUBSTEP_PTR(_substep_out) \
   do { \
      *(_substep_out) = NULL; \
   } while (0)
#define PVR_DIAG_ALLOC_ADD(_bo, _bytes) ((void)(_bo), (void)(_bytes))
#define PVR_DIAG_ALLOC_SUB(_bo) ((void)(_bo))
#define PVR_DIAG_WAIT_SCOPE(_reason) ((void)(_reason))
#define PVR_DIAG_SUPPRESS_FENCE_WAIT_SCOPE() ((void)0)
#define PVR_DIAG_ENABLED() (false)
#define PVR_DIAG_SUB_ADD(_type) ((void)(_type))
#define PVR_DIAG_IND_RSN_ADD(_reason) ((void)(_reason))
#define PVR_DIAG_XFER_RSN_ADD(_reason) ((void)(_reason))
#define PVR_DIAG_SPEC_REJ_ADD(_mask) ((void)(_mask))
#define PVR_DIAG_SPEC_REJ_REC_OR(_sub, _bits) ((void)(_sub), (void)(_bits))
#define PVR_DIAG_B2I_REJ_ADD(_mask) ((void)(_mask))
#define PVR_DIAG_FSLOAD_HIT_ADD() ((void)0)
#define PVR_DIAG_FSLOAD_REJ_ADD(_mask) ((void)(_mask))
#define PVR_DIAG_IND_TESS_OVF_ADD(_patches, _lvl) \
   ((void)(_patches), (void)(_lvl))
#define PVR_DIAG_IND_TESS_OVF_EXPAND_ADD(_tot_v, _tot_i, _reg_draws) \
   ((void)(_tot_v), (void)(_tot_i), (void)(_reg_draws))
#define PVR_DIAG_TESS_CDM_READY_ADD() ((void)0)
#define PVR_DIAG_TESS_CDM_BLOCKED_ADD(_wait_ns) ((void)(_wait_ns))
#define PVR_DIAG_TESS_OVF_TRUE_ADD() ((void)0)
#define PVR_DIAG_TESS_REPLAY_ADD() ((void)0)
#define PVR_DIAG_TESS_CDM_FALLBACK_ADD() ((void)0)
#define PVR_DIAG_TESS_GUARD_BLK_ADD(_rsn) ((void)(_rsn))

static inline struct pvr_kick_prof *pvr_kick_prof_create(void)
{
   return (struct pvr_kick_prof *)0;
}

static inline uint32_t pvr_kick_prof_split_hash(void)
{
   return 0U;
}

static inline void pvr_kick_prof_destroy(struct pvr_kick_prof *prof)
{
   (void)prof;
}

static inline void pvr_kick_prof_set_reset_status(struct pvr_kick_prof *prof,
                                                  enum pvr_kick_ctx ctx,
                                                  void *status)
{
   (void)prof;
   (void)ctx;
   (void)status;
}

static inline void pvr_kick_prof_set_geom_wait_comp(struct pvr_kick_prof *prof,
                                                    bool is_comp)
{
   (void)prof;
   (void)is_comp;
}

static inline bool
pvr_kick_prof_geom_wait_is_comp(const struct pvr_kick_prof *prof)
{
   (void)prof;
   return false;
}

static inline void pvr_kick_prof_begin_submit(struct pvr_kick_prof *prof)
{
   (void)prof;
}

static inline void pvr_kick_prof_track(struct pvr_kick_prof *prof,
                                       const struct pvr_kick_info *info,
                                       int sync_fd)
{
   (void)prof;
   (void)info;
   (void)sync_fd;
}

#endif /* PVR_VOLCANIC_DIAG_TELEMETRY */

#endif /* PVR_VOLCANIC_DIAG_TELEMETRY_H */
