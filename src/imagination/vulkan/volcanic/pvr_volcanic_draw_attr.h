/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 *
 * Opt-in, bounded, thread-safe host-side draw, dispatch, and barrier
 * attribution for the PowerVR Volcanic Vulkan ICD.
 *
 * Disabled by default (zero overhead, bit-identical control streams and kicks).
 * Opt-in:
 *   1. Android system property "debug.freepvr.draw_attr" (primary)
 *   2. Environment variable "PVR_VOLCANIC_DRAW_ATTR" (fallback)
 *
 * Modes:
 *   - unset / "0": disabled (NULL handle, zero allocation)
 *   - "2": standby/armed (shader hashes populated; logging skipped until the
 *          mode token changes mid-game, e.g. to "3", "4", ...)
 *   - any other non-empty token (including "1"): log a bounded burst of up to
 *     PVR_DRAW_ATTR_LOG_CAP lines, auto-emit summary once at cap, then return
 *     to standby until the token changes again.
 */

#ifndef PVR_VOLCANIC_DRAW_ATTR_H
#define PVR_VOLCANIC_DRAW_ATTR_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#include <vulkan/vulkan_core.h>

#define PVR_DRAW_ATTR_MAX_COLORS   8U
#define PVR_DRAW_ATTR_DRAW_RING    4096U
#define PVR_DRAW_ATTR_DISP_RING    512U
#define PVR_DRAW_ATTR_KICK_RING    512U
#define PVR_DRAW_ATTR_LOG_CAP      4096U
#define PVR_DRAW_ATTR_PER_KICK_CAP 256U

enum pvr_draw_attr_draw_flag {
   PVR_DA_DRAW_DEPTH_TEST     = 1U << 0,
   PVR_DA_DRAW_DEPTH_WRITE    = 1U << 1,
   PVR_DA_DRAW_BLEND          = 1U << 2,
   PVR_DA_DRAW_DISCARD        = 1U << 3,
   PVR_DA_DRAW_INDEXED        = 1U << 4,
   PVR_DA_DRAW_INDIRECT       = 1U << 5,
   PVR_DA_DRAW_INDIRECT_COUNT = 1U << 6,
   PVR_DA_DRAW_TESS           = 1U << 7,
   PVR_DA_DRAW_GS             = 1U << 8,
};

enum pvr_draw_attr_kick_reason {
   PVR_DA_KR_NONE = 0,
   PVR_DA_KR_RP_END,
   PVR_DA_KR_SUBPASS,
   PVR_DA_KR_DYN_BARRIER_SPLIT,
   PVR_DA_KR_BARRIER_SPLIT,
   PVR_DA_KR_COMPUTE_EDGE,
   PVR_DA_KR_TRANSFER_EDGE,
   PVR_DA_KR_EVENT_EDGE,
   PVR_DA_KR_QUERY_EDGE,
   PVR_DA_KR_END_SUB_CMD,
   PVR_DA_KR_COUNT,
};

/* Exact reasons why #368 prevented app-compute/graphics overlap or set
 * firmware prevent_all_overlap on a compute kick.
 */
enum pvr_draw_attr_block_reason {
   PVR_DA_BLK_NONE           = 0U,
   PVR_DA_BLK_SHADER_BARRIER = 1U << 0,
   PVR_DA_BLK_API_BARR_MID   = 1U << 1,
   PVR_DA_BLK_API_BARR_TAIL  = 1U << 2,
   PVR_DA_BLK_PIPE_BARRIER   = 1U << 3,
   PVR_DA_BLK_RP_EXT_BEFORE  = 1U << 4,
   PVR_DA_BLK_RP_EXT_AFTER   = 1U << 5,
   PVR_DA_BLK_EVENT          = 1U << 6,
   PVR_DA_BLK_TRANSFER       = 1U << 7,
   PVR_DA_BLK_QUERY          = 1U << 8,
   PVR_DA_BLK_TIMESTAMP      = 1U << 9,
   PVR_DA_BLK_QUEUE_WAIT     = 1U << 10,
   PVR_DA_BLK_INTERNAL_CB    = 1U << 11,
   PVR_DA_BLK_NON_APP_COMP   = 1U << 12,
   PVR_DA_BLK_GLOBAL_SHMEM   = 1U << 13,
   PVR_DA_BLK_EXT_BO_WRITE   = 1U << 14,
   PVR_DA_BLK_WAIT_IDLE      = 1U << 15,
   PVR_DA_BLK_GFX_EXT_WRITE  = 1U << 16,
   PVR_DA_BLK_FIRST_SUBMIT   = 1U << 17,
   PVR_DA_BLK_NO_MERGE       = 1U << 18,
   PVR_DA_BLK_MERGE_FAIL     = 1U << 19,
   PVR_DA_BLK_OTHER_SUB_CMD  = 1U << 20,
   PVR_DA_BLK_UNKNOWN        = 1U << 21,
};

#define PVR_DA_BLK_BIT_COUNT 22U

enum pvr_draw_attr_fbcdc_rej {
   PVR_DA_FBCDC_ACC = 0,
   PVR_DA_FBCDC_REJ_MUTABLE,
   PVR_DA_FBCDC_REJ_STORAGE,
   PVR_DA_FBCDC_REJ_MIP,
   PVR_DA_FBCDC_REJ_ARRAY,
   PVR_DA_FBCDC_REJ_DS32S8,
   PVR_DA_FBCDC_REJ_ALIGN,
   PVR_DA_FBCDC_REJ_FMT,
   PVR_DA_FBCDC_REJ_USAGE,
   PVR_DA_FBCDC_REJ_OTHER,
   PVR_DA_FBCDC_REJ_COUNT,
};

/* Uncompressed shadows of FBCDC images with STORAGE usage. */
enum pvr_draw_attr_fbcdc_shadow {
   PVR_DA_FBCDC_SHADOW_ALLOC = 0,
   PVR_DA_FBCDC_SHADOW_DECOMPRESS,
   PVR_DA_FBCDC_SHADOW_RECOMPRESS,
   PVR_DA_FBCDC_SHADOW_COUNT,
};

#define PVR_DRAW_ATTR_FBCDC_FMT_SLOTS 16U

struct pvr_draw_attr_fbcdc_fmt_stat {
   uint32_t vk_format;
   uint32_t reason;
   uint32_t width;
   uint32_t height;
   uint64_t count;
};

struct pvr_draw_attr_draw_rec {
   uint32_t sub_id;
   uint32_t draw_idx;
   uint32_t pipe_hash;
   uint32_t geom_hash;
   uint32_t frag_hash;
   uint32_t count;          /* vertex or index count (0 if indirect) */
   uint32_t instance_count; /* 0 if indirect */
   uint32_t indirect_count; /* draw_count from hw_indirect, else 0 */
   uint32_t vp_w;
   uint32_t vp_h;
   uint32_t vp_area;
   uint32_t sc_w;
   uint32_t sc_h;
   uint32_t sc_area;
   uint32_t fb_w;
   uint32_t fb_h;
   uint32_t samples;
   uint32_t att_count;
   uint32_t color_formats[PVR_DRAW_ATTR_MAX_COLORS];
   uint32_t ds_format;
   uint32_t flags; /* enum pvr_draw_attr_draw_flag */
};

struct pvr_draw_attr_disp_rec {
   uint32_t job_num;
   uint32_t sub_id;
   uint32_t dispatches;
   uint32_t cs_hash[2];
   uint32_t block_reasons;
   uint64_t src_stage_mask;
   uint64_t dst_stage_mask;
   uint64_t src_access_mask;
   uint64_t dst_access_mask;
   bool is_app_compute;
   bool overlap_allowed;
   bool waited_all;
   bool prevent_all_overlap;
};

struct pvr_draw_attr_kick_rec {
   uint32_t job_num;
   uint32_t sub_id;
   uint32_t draws;
   uint32_t dispatches;
   uint32_t fb_w;
   uint32_t fb_h;
   uint32_t samples;
   uint32_t att_count;
   uint32_t block_reasons;
   uint8_t kick_reason; /* enum pvr_draw_attr_kick_reason */
   bool is_compute;
   bool overlap_allowed;
};

struct pvr_draw_attr_summary {
   uint64_t total_draws;
   uint64_t total_gfx_kicks;
   uint64_t total_comp_kicks;
   uint64_t total_app_comp_kicks;
   uint64_t total_app_comp_overlap;
   uint64_t total_app_comp_blocked;
   uint64_t total_app_comp_pav;
   uint64_t total_dispatches;
   uint64_t total_dropped_draw_logs;
   uint64_t block_reason_counts[PVR_DA_BLK_BIT_COUNT];
   uint64_t fbcdc_counts[PVR_DA_FBCDC_REJ_COUNT];
   uint64_t fbcdc_shadow_counts[PVR_DA_FBCDC_SHADOW_COUNT];
   uint32_t fbcdc_top_fmt_count;
   struct pvr_draw_attr_fbcdc_fmt_stat fbcdc_top_fmts[PVR_DRAW_ATTR_FBCDC_FMT_SLOTS];
   uint32_t draw_ring_count;
   uint32_t disp_ring_count;
   uint32_t kick_ring_count;
   uint32_t logged_lines;
};

struct pvr_volcanic_draw_attr;

struct pvr_volcanic_draw_attr *pvr_volcanic_draw_attr_create(void);
struct pvr_volcanic_draw_attr *pvr_volcanic_draw_attr_create_forced(bool emit_logs);
void pvr_volcanic_draw_attr_destroy(struct pvr_volcanic_draw_attr *da);

uint32_t pvr_volcanic_draw_attr_next_sub_id(struct pvr_volcanic_draw_attr *da);

void pvr_volcanic_draw_attr_record_draw(struct pvr_volcanic_draw_attr *da,
                                        const struct pvr_draw_attr_draw_rec *rec);

void pvr_volcanic_draw_attr_record_gfx_kick(struct pvr_volcanic_draw_attr *da,
                                            const struct pvr_draw_attr_kick_rec *kick);

void pvr_volcanic_draw_attr_record_disp_kick(struct pvr_volcanic_draw_attr *da,
                                             const struct pvr_draw_attr_disp_rec *rec,
                                             enum pvr_draw_attr_kick_reason kr);

void pvr_volcanic_draw_attr_record_fbcdc(struct pvr_volcanic_draw_attr *da,
                                         enum pvr_draw_attr_fbcdc_rej reason,
                                         VkFormat format,
                                         uint32_t width,
                                         uint32_t height);

void pvr_volcanic_draw_attr_record_fbcdc_shadow(
   struct pvr_volcanic_draw_attr *da,
   enum pvr_draw_attr_fbcdc_shadow op);

const char *pvr_draw_attr_fbcdc_reason_name(enum pvr_draw_attr_fbcdc_rej reason);

void pvr_volcanic_draw_attr_get_summary(struct pvr_volcanic_draw_attr *da,
                                        struct pvr_draw_attr_summary *out);

uint32_t pvr_volcanic_draw_attr_copy_draws(struct pvr_volcanic_draw_attr *da,
                                           struct pvr_draw_attr_draw_rec *out,
                                           uint32_t max_out);

uint32_t pvr_volcanic_draw_attr_copy_disps(struct pvr_volcanic_draw_attr *da,
                                           struct pvr_draw_attr_disp_rec *out,
                                           uint32_t max_out);

uint32_t pvr_volcanic_draw_attr_copy_kicks(struct pvr_volcanic_draw_attr *da,
                                           struct pvr_draw_attr_kick_rec *out,
                                           uint32_t max_out);

void pvr_volcanic_draw_attr_emit_summary(struct pvr_volcanic_draw_attr *da);
void pvr_volcanic_draw_attr_trigger_burst(struct pvr_volcanic_draw_attr *da,
                                          const char *token);

const char *pvr_draw_attr_kick_reason_name(enum pvr_draw_attr_kick_reason kr);
char *pvr_draw_attr_format_reasons(uint32_t mask, char *buf, size_t size);
char *pvr_draw_attr_format_draw_flags(uint32_t flags, char *buf, size_t size);

static inline uint32_t
pvr_draw_attr_pipe_hash(uint32_t geom_hash, uint32_t frag_hash, uint32_t flags)
{
   uint32_t h = 2166136261U;
   h = (h ^ geom_hash) * 16777619U;
   h = (h ^ frag_hash) * 16777619U;
   h = (h ^ flags) * 16777619U;
   return h;
}

#endif /* PVR_VOLCANIC_DRAW_ATTR_H */
