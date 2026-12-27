/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 */

#include "pvr_volcanic_draw_attr.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"
#include "util/macros.h"

#ifdef __ANDROID__
#include <android/log.h>
#include <sys/system_properties.h>
#endif

#define PVR_DRAW_ATTR_LOG_TAG "FreePVRDrawAttr"

struct pvr_volcanic_draw_attr {
   mtx_t mtx;
   bool emit_logs;
   _Atomic bool standby;
   bool armed_poll;
   bool summary_emitted_for_cap;
   uint32_t poll_ticks;
   char last_token[32];
   _Atomic uint32_t next_sub_id;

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
   struct pvr_draw_attr_fbcdc_fmt_stat fbcdc_fmts[PVR_DRAW_ATTR_FBCDC_FMT_SLOTS];
   uint32_t fbcdc_fmt_count;

   struct pvr_draw_attr_draw_rec draws[PVR_DRAW_ATTR_DRAW_RING];
   uint32_t draw_head;
   uint32_t draw_count;

   struct pvr_draw_attr_disp_rec disps[PVR_DRAW_ATTR_DISP_RING];
   uint32_t disp_head;
   uint32_t disp_count;

   struct pvr_draw_attr_kick_rec kicks[PVR_DRAW_ATTR_KICK_RING];
   uint32_t kick_head;
   uint32_t kick_count;

   uint32_t logged_lines;
};

static void
pvr_draw_attr_read_mode(char *buf, size_t size)
{
   if (!buf || size == 0U)
      return;
   buf[0] = '\0';
#ifdef __ANDROID__
   char prop[PROP_VALUE_MAX] = { 0 };
   if (__system_property_get("debug.freepvr.draw_attr", prop) > 0) {
      snprintf(buf, size, "%s", prop);
      return;
   }
#endif
   const char *env = getenv("PVR_VOLCANIC_DRAW_ATTR");
   if (env && env[0] != '\0')
      snprintf(buf, size, "%s", env);
}

static void
pvr_volcanic_draw_attr_emit_summary_locked(struct pvr_volcanic_draw_attr *da);

static void
pvr_volcanic_draw_attr_reset_window_locked(struct pvr_volcanic_draw_attr *da)
{
   da->total_draws = 0U;
   da->total_gfx_kicks = 0U;
   da->total_comp_kicks = 0U;
   da->total_app_comp_kicks = 0U;
   da->total_app_comp_overlap = 0U;
   da->total_app_comp_blocked = 0U;
   da->total_app_comp_pav = 0U;
   da->total_dispatches = 0U;
   da->total_dropped_draw_logs = 0U;
   memset(da->block_reason_counts, 0, sizeof(da->block_reason_counts));
   da->draw_head = 0U;
   da->draw_count = 0U;
   da->disp_head = 0U;
   da->disp_count = 0U;
   da->kick_head = 0U;
   da->kick_count = 0U;
   da->logged_lines = 0U;
   da->summary_emitted_for_cap = false;
}

static void PRINTFLIKE(2, 3)
pvr_draw_attr_log(struct pvr_volcanic_draw_attr *da, const char *fmt, ...)
{
   if (!da->emit_logs || da->logged_lines >= PVR_DRAW_ATTR_LOG_CAP)
      return;

   char line[512];
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(line, sizeof(line), fmt, ap);
   va_end(ap);

   da->logged_lines++;
#ifdef __ANDROID__
   __android_log_write(ANDROID_LOG_INFO, PVR_DRAW_ATTR_LOG_TAG, line);
#else
   fprintf(stderr, "%s: %s\n", PVR_DRAW_ATTR_LOG_TAG, line);
#endif
}

static void
pvr_draw_attr_apply_token_locked(struct pvr_volcanic_draw_attr *da,
                                 const char *token)
{
   if (!token)
      token = "";
   if (strcmp(token, da->last_token) == 0)
      return;
   snprintf(da->last_token, sizeof(da->last_token), "%s", token);
   if (token[0] == '\0' || strcmp(token, "0") == 0 || strcmp(token, "2") == 0) {
      da->emit_logs = false;
      atomic_store_explicit(&da->standby, true, memory_order_relaxed);
      return;
   }
   pvr_volcanic_draw_attr_reset_window_locked(da);
   da->emit_logs = true;
   atomic_store_explicit(&da->standby, false, memory_order_relaxed);
   pvr_draw_attr_log(da, "burst token=%s", da->last_token);
}

static void
pvr_volcanic_draw_attr_poll_trigger_locked(struct pvr_volcanic_draw_attr *da)
{
   if (!da->armed_poll)
      return;
   if ((da->poll_ticks++ & 63U) != 0U)
      return;
   char mode[32];
   pvr_draw_attr_read_mode(mode, sizeof(mode));
   pvr_draw_attr_apply_token_locked(da, mode);
}

static void
pvr_draw_attr_finish_cap_locked(struct pvr_volcanic_draw_attr *da)
{
   if (!da->emit_logs || da->logged_lines < PVR_DRAW_ATTR_LOG_CAP ||
       da->summary_emitted_for_cap)
      return;
   da->summary_emitted_for_cap = true;
   pvr_volcanic_draw_attr_emit_summary_locked(da);
   if (da->armed_poll)
      atomic_store_explicit(&da->standby, true, memory_order_relaxed);
}

const char *
pvr_draw_attr_kick_reason_name(enum pvr_draw_attr_kick_reason kr)
{
   static const char *const names[PVR_DA_KR_COUNT] = {
      [PVR_DA_KR_NONE] = "none",
      [PVR_DA_KR_RP_END] = "rp_end",
      [PVR_DA_KR_SUBPASS] = "subpass",
      [PVR_DA_KR_DYN_BARRIER_SPLIT] = "dyn_bar_split",
      [PVR_DA_KR_BARRIER_SPLIT] = "bar_split",
      [PVR_DA_KR_COMPUTE_EDGE] = "comp_edge",
      [PVR_DA_KR_TRANSFER_EDGE] = "xfer_edge",
      [PVR_DA_KR_EVENT_EDGE] = "event_edge",
      [PVR_DA_KR_QUERY_EDGE] = "query_edge",
      [PVR_DA_KR_END_SUB_CMD] = "end_sub",
   };
   if ((uint32_t)kr < PVR_DA_KR_COUNT && names[kr])
      return names[kr];
   return "unknown";
}

static const char *const g_block_reason_names[PVR_DA_BLK_BIT_COUNT] = {
   "shader_bar",
   "api_bar_mid",
   "api_bar_tail",
   "pipe_bar",
   "rp_ext_bef",
   "rp_ext_aft",
   "event",
   "xfer",
   "query",
   "timestamp",
   "queue_wait",
   "internal_cb",
   "non_app_comp",
   "global_shmem",
   "ext_bo_wr",
   "wait_idle",
   "gfx_ext_wr",
   "first_submit",
   "no_merge",
   "merge_fail",
   "other_sub",
   "unknown",
};

const char *
pvr_draw_attr_fbcdc_reason_name(enum pvr_draw_attr_fbcdc_rej reason)
{
   static const char *const names[PVR_DA_FBCDC_REJ_COUNT] = {
      [PVR_DA_FBCDC_ACC] = "acc",
      [PVR_DA_FBCDC_REJ_MUTABLE] = "mutable",
      [PVR_DA_FBCDC_REJ_STORAGE] = "storage",
      [PVR_DA_FBCDC_REJ_MIP] = "mip",
      [PVR_DA_FBCDC_REJ_ARRAY] = "array",
      [PVR_DA_FBCDC_REJ_DS32S8] = "ds32s8",
      [PVR_DA_FBCDC_REJ_ALIGN] = "align",
      [PVR_DA_FBCDC_REJ_FMT] = "fmt",
      [PVR_DA_FBCDC_REJ_USAGE] = "usage",
      [PVR_DA_FBCDC_REJ_OTHER] = "other",
   };
   if ((uint32_t)reason < PVR_DA_FBCDC_REJ_COUNT && names[reason])
      return names[reason];
   return "other";
}

static uint32_t
pvr_draw_attr_sort_fbcdc_fmts_locked(
   const struct pvr_volcanic_draw_attr *da,
   struct pvr_draw_attr_fbcdc_fmt_stat out[PVR_DRAW_ATTR_FBCDC_FMT_SLOTS])
{
   const uint32_t n = MIN2(da->fbcdc_fmt_count, PVR_DRAW_ATTR_FBCDC_FMT_SLOTS);
   if (n == 0U)
      return 0U;
   memcpy(out, da->fbcdc_fmts, n * sizeof(out[0]));
   for (uint32_t i = 0U; i < n; i++) {
      for (uint32_t j = i + 1U; j < n; j++) {
         if (out[j].count > out[i].count) {
            const struct pvr_draw_attr_fbcdc_fmt_stat tmp = out[i];
            out[i] = out[j];
            out[j] = tmp;
         }
      }
   }
   return n;
}

char *
pvr_draw_attr_format_reasons(uint32_t mask, char *buf, size_t size)
{
   if (!buf || size == 0U)
      return buf;
   if (mask == 0U) {
      snprintf(buf, size, "none");
      return buf;
   }

   size_t off = 0U;
   for (uint32_t i = 0U; i < PVR_DA_BLK_BIT_COUNT; i++) {
      if (!(mask & (1U << i)))
         continue;
      const int n = snprintf(buf + off, size - off, "%s%s",
                             off ? "|" : "", g_block_reason_names[i]);
      if (n < 0 || (size_t)n >= size - off) {
         buf[size - 1U] = '\0';
         return buf;
      }
      off += (size_t)n;
   }
   if (off == 0U)
      snprintf(buf, size, "0x%x", mask);
   return buf;
}

char *
pvr_draw_attr_format_draw_flags(uint32_t flags, char *buf, size_t size)
{
   static const struct {
      uint32_t bit;
      const char *name;
   } table[] = {
      { PVR_DA_DRAW_DEPTH_TEST, "dt" },
      { PVR_DA_DRAW_DEPTH_WRITE, "dw" },
      { PVR_DA_DRAW_BLEND, "bl" },
      { PVR_DA_DRAW_DISCARD, "dc" },
      { PVR_DA_DRAW_INDEXED, "ix" },
      { PVR_DA_DRAW_INDIRECT, "in" },
      { PVR_DA_DRAW_INDIRECT_COUNT, "ic" },
      { PVR_DA_DRAW_TESS, "ts" },
      { PVR_DA_DRAW_GS, "gs" },
   };

   if (!buf || size == 0U)
      return buf;
   if (flags == 0U) {
      snprintf(buf, size, "-");
      return buf;
   }

   size_t off = 0U;
   for (uint32_t i = 0U; i < ARRAY_SIZE(table); i++) {
      if (!(flags & table[i].bit))
         continue;
      const int n = snprintf(buf + off, size - off, "%s%s",
                             off ? "," : "", table[i].name);
      if (n < 0 || (size_t)n >= size - off) {
         buf[size - 1U] = '\0';
         return buf;
      }
      off += (size_t)n;
   }
   return buf;
}

static char *
pvr_draw_attr_format_fmts(const uint32_t *fmts, char *buf, size_t size)
{
   if (!buf || size == 0U)
      return buf;
   size_t off = 0U;
   for (uint32_t i = 0U; i < PVR_DRAW_ATTR_MAX_COLORS; i++) {
      if (fmts[i] == VK_FORMAT_UNDEFINED)
         continue;
      const int n = snprintf(buf + off, size - off, "%s%u:%u",
                             off ? "," : "", i, fmts[i]);
      if (n < 0 || (size_t)n >= size - off) {
         buf[size - 1U] = '\0';
         return buf;
      }
      off += (size_t)n;
   }
   if (off == 0U)
      snprintf(buf, size, "-");
   return buf;
}

struct pvr_volcanic_draw_attr *
pvr_volcanic_draw_attr_create_forced(bool emit_logs)
{
   struct pvr_volcanic_draw_attr *da = calloc(1, sizeof(*da));
   if (!da)
      return NULL;
   mtx_init(&da->mtx, mtx_plain);
   da->emit_logs = emit_logs;
   atomic_init(&da->standby, false);
   da->armed_poll = false;
   da->summary_emitted_for_cap = false;
   atomic_init(&da->next_sub_id, 1U);
   return da;
}

struct pvr_volcanic_draw_attr *
pvr_volcanic_draw_attr_create(void)
{
   char mode[32];
   pvr_draw_attr_read_mode(mode, sizeof(mode));
   if (mode[0] == '\0' || strcmp(mode, "0") == 0)
      return NULL;

   const bool start_standby = strcmp(mode, "2") == 0;
   struct pvr_volcanic_draw_attr *da =
      pvr_volcanic_draw_attr_create_forced(!start_standby);
   if (!da)
      return NULL;
   atomic_store_explicit(&da->standby, start_standby, memory_order_relaxed);
   da->armed_poll = true;
   snprintf(da->last_token, sizeof(da->last_token), "%s", mode);
   return da;
}

void
pvr_volcanic_draw_attr_destroy(struct pvr_volcanic_draw_attr *da)
{
   if (!da)
      return;
   if (da->emit_logs)
      pvr_volcanic_draw_attr_emit_summary(da);
   mtx_destroy(&da->mtx);
   free(da);
}

uint32_t
pvr_volcanic_draw_attr_next_sub_id(struct pvr_volcanic_draw_attr *da)
{
   if (!da)
      return 0U;
   uint32_t id = atomic_fetch_add_explicit(&da->next_sub_id, 1U, memory_order_relaxed);
   return id ? id : atomic_fetch_add_explicit(&da->next_sub_id, 1U, memory_order_relaxed);
}

void
pvr_volcanic_draw_attr_record_draw(struct pvr_volcanic_draw_attr *da,
                                   const struct pvr_draw_attr_draw_rec *rec)
{
   if (!da || !rec)
      return;
   if (atomic_load_explicit(&da->standby, memory_order_relaxed))
      return;

   mtx_lock(&da->mtx);
   da->total_draws++;
   if (da->draw_count < PVR_DRAW_ATTR_DRAW_RING) {
      const uint32_t idx = (da->draw_head + da->draw_count) % PVR_DRAW_ATTR_DRAW_RING;
      da->draws[idx] = *rec;
      da->draw_count++;
   } else {
      da->draws[da->draw_head] = *rec;
      da->draw_head = (da->draw_head + 1U) % PVR_DRAW_ATTR_DRAW_RING;
      da->total_dropped_draw_logs++;
   }
   mtx_unlock(&da->mtx);
}

void
pvr_volcanic_draw_attr_record_gfx_kick(struct pvr_volcanic_draw_attr *da,
                                       const struct pvr_draw_attr_kick_rec *kick)
{
   if (!da || !kick)
      return;

   mtx_lock(&da->mtx);
   pvr_volcanic_draw_attr_poll_trigger_locked(da);
   if (atomic_load_explicit(&da->standby, memory_order_relaxed)) {
      mtx_unlock(&da->mtx);
      return;
   }
   da->total_gfx_kicks++;
   if (da->kick_count < PVR_DRAW_ATTR_KICK_RING) {
      const uint32_t idx = (da->kick_head + da->kick_count) % PVR_DRAW_ATTR_KICK_RING;
      da->kicks[idx] = *kick;
      da->kick_count++;
   } else {
      da->kicks[da->kick_head] = *kick;
      da->kick_head = (da->kick_head + 1U) % PVR_DRAW_ATTR_KICK_RING;
   }

   if (da->emit_logs && da->logged_lines < PVR_DRAW_ATTR_LOG_CAP) {
      char reasons[192];
      pvr_draw_attr_format_reasons(kick->block_reasons, reasons, sizeof(reasons));
      pvr_draw_attr_log(da,
                        "kick job=%u sub=%u kind=gfx kr=%s draws=%u fb=%ux%ux%u "
                        "att=%u ovl=%u blk=0x%x(%s)",
                        kick->job_num, kick->sub_id,
                        pvr_draw_attr_kick_reason_name(
                           (enum pvr_draw_attr_kick_reason)kick->kick_reason),
                        kick->draws, kick->fb_w, kick->fb_h, kick->samples,
                        kick->att_count, kick->overlap_allowed ? 1U : 0U,
                        kick->block_reasons, reasons);

      uint32_t emitted = 0U;
      for (uint32_t i = 0U; i < da->draw_count && emitted < PVR_DRAW_ATTR_PER_KICK_CAP; i++) {
         const struct pvr_draw_attr_draw_rec *d =
            &da->draws[(da->draw_head + i) % PVR_DRAW_ATTR_DRAW_RING];
         if (d->sub_id != kick->sub_id)
            continue;
         char fl[64];
         char fmts[96];
         pvr_draw_attr_format_draw_flags(d->flags, fl, sizeof(fl));
         pvr_draw_attr_format_fmts(d->color_formats, fmts, sizeof(fmts));
         pvr_draw_attr_log(da,
                           "draw job=%u sub=%u idx=%u pipe=%08x geom=%08x frag=%08x "
                           "cnt=%u inst=%u ind=%u vp=%ux%u(%u) sc=%ux%u(%u) "
                           "fb=%ux%ux%u att=%u fmt=%s ds=%u fl=%s",
                           kick->job_num, d->sub_id, d->draw_idx,
                           d->pipe_hash, d->geom_hash, d->frag_hash,
                           d->count, d->instance_count, d->indirect_count,
                           d->vp_w, d->vp_h, d->vp_area,
                           d->sc_w, d->sc_h, d->sc_area,
                           d->fb_w, d->fb_h, d->samples,
                           d->att_count, fmts, d->ds_format, fl);
         emitted++;
      }
      pvr_draw_attr_finish_cap_locked(da);
   }
   mtx_unlock(&da->mtx);
}

void
pvr_volcanic_draw_attr_record_disp_kick(struct pvr_volcanic_draw_attr *da,
                                        const struct pvr_draw_attr_disp_rec *rec,
                                        enum pvr_draw_attr_kick_reason kr)
{
   if (!da || !rec)
      return;

   mtx_lock(&da->mtx);
   pvr_volcanic_draw_attr_poll_trigger_locked(da);
   if (atomic_load_explicit(&da->standby, memory_order_relaxed)) {
      mtx_unlock(&da->mtx);
      return;
   }
   da->total_comp_kicks++;
   da->total_dispatches += rec->dispatches;
   if (rec->is_app_compute) {
      da->total_app_comp_kicks++;
      if (rec->overlap_allowed)
         da->total_app_comp_overlap++;
      else
         da->total_app_comp_blocked++;
      if (rec->prevent_all_overlap)
         da->total_app_comp_pav++;
      for (uint32_t i = 0U; i < PVR_DA_BLK_BIT_COUNT; i++) {
         if (rec->block_reasons & (1U << i))
            da->block_reason_counts[i]++;
      }
   }

   if (da->disp_count < PVR_DRAW_ATTR_DISP_RING) {
      const uint32_t idx = (da->disp_head + da->disp_count) % PVR_DRAW_ATTR_DISP_RING;
      da->disps[idx] = *rec;
      da->disp_count++;
   } else {
      da->disps[da->disp_head] = *rec;
      da->disp_head = (da->disp_head + 1U) % PVR_DRAW_ATTR_DISP_RING;
   }

   struct pvr_draw_attr_kick_rec kick = {
      .job_num = rec->job_num,
      .sub_id = rec->sub_id,
      .dispatches = rec->dispatches,
      .block_reasons = rec->block_reasons,
      .kick_reason = (uint8_t)kr,
      .is_compute = true,
      .overlap_allowed = rec->overlap_allowed,
   };
   if (da->kick_count < PVR_DRAW_ATTR_KICK_RING) {
      const uint32_t idx = (da->kick_head + da->kick_count) % PVR_DRAW_ATTR_KICK_RING;
      da->kicks[idx] = kick;
      da->kick_count++;
   } else {
      da->kicks[da->kick_head] = kick;
      da->kick_head = (da->kick_head + 1U) % PVR_DRAW_ATTR_KICK_RING;
   }

   if (da->emit_logs && da->logged_lines < PVR_DRAW_ATTR_LOG_CAP) {
      char reasons[192];
      pvr_draw_attr_format_reasons(rec->block_reasons, reasons, sizeof(reasons));
      pvr_draw_attr_log(da,
                        "disp job=%u sub=%u nd=%u cs=%08x/%08x app=%u ovl=%u all=%u "
                        "pav=%u kr=%s blk=0x%x(%s) src_st=0x%" PRIx64
                        " dst_st=0x%" PRIx64 " src_ac=0x%" PRIx64
                        " dst_ac=0x%" PRIx64,
                        rec->job_num, rec->sub_id, rec->dispatches,
                        rec->cs_hash[0], rec->cs_hash[1],
                        rec->is_app_compute ? 1U : 0U,
                        rec->overlap_allowed ? 1U : 0U,
                        rec->waited_all ? 1U : 0U,
                        rec->prevent_all_overlap ? 1U : 0U,
                        pvr_draw_attr_kick_reason_name(kr),
                        rec->block_reasons, reasons,
                        rec->src_stage_mask, rec->dst_stage_mask,
                        rec->src_access_mask, rec->dst_access_mask);
      pvr_draw_attr_finish_cap_locked(da);
   }
   mtx_unlock(&da->mtx);
}

void
pvr_volcanic_draw_attr_record_fbcdc(struct pvr_volcanic_draw_attr *da,
                                    enum pvr_draw_attr_fbcdc_rej reason,
                                    VkFormat format,
                                    uint32_t width,
                                    uint32_t height)
{
   if (!da)
      return;
   if ((uint32_t)reason >= PVR_DA_FBCDC_REJ_COUNT)
      reason = PVR_DA_FBCDC_REJ_OTHER;

   mtx_lock(&da->mtx);
   da->fbcdc_counts[reason]++;
   if (reason != PVR_DA_FBCDC_ACC) {
      bool matched = false;
      uint32_t min_idx = 0U;
      for (uint32_t i = 0U; i < da->fbcdc_fmt_count; i++) {
         struct pvr_draw_attr_fbcdc_fmt_stat *s = &da->fbcdc_fmts[i];
         if (s->vk_format == (uint32_t)format &&
             s->reason == (uint32_t)reason &&
             s->width == width && s->height == height) {
            s->count++;
            matched = true;
            break;
         }
         if (s->count < da->fbcdc_fmts[min_idx].count)
            min_idx = i;
      }
      if (!matched) {
         const uint32_t slot =
            da->fbcdc_fmt_count < PVR_DRAW_ATTR_FBCDC_FMT_SLOTS
               ? da->fbcdc_fmt_count++
               : min_idx;
         da->fbcdc_fmts[slot] = (struct pvr_draw_attr_fbcdc_fmt_stat){
            .vk_format = (uint32_t)format,
            .reason = (uint32_t)reason,
            .width = width,
            .height = height,
            .count = 1U,
         };
      }
   }
   mtx_unlock(&da->mtx);
}

void
pvr_volcanic_draw_attr_record_fbcdc_shadow(struct pvr_volcanic_draw_attr *da,
                                           enum pvr_draw_attr_fbcdc_shadow op)
{
   if (!da || (uint32_t)op >= PVR_DA_FBCDC_SHADOW_COUNT)
      return;

   mtx_lock(&da->mtx);
   da->fbcdc_shadow_counts[op]++;
   mtx_unlock(&da->mtx);
}

void
pvr_volcanic_draw_attr_get_summary(struct pvr_volcanic_draw_attr *da,
                                   struct pvr_draw_attr_summary *out)
{
   if (!da || !out)
      return;
   memset(out, 0, sizeof(*out));
   mtx_lock(&da->mtx);
   out->total_draws = da->total_draws;
   out->total_gfx_kicks = da->total_gfx_kicks;
   out->total_comp_kicks = da->total_comp_kicks;
   out->total_app_comp_kicks = da->total_app_comp_kicks;
   out->total_app_comp_overlap = da->total_app_comp_overlap;
   out->total_app_comp_blocked = da->total_app_comp_blocked;
   out->total_app_comp_pav = da->total_app_comp_pav;
   out->total_dispatches = da->total_dispatches;
   out->total_dropped_draw_logs = da->total_dropped_draw_logs;
   memcpy(out->block_reason_counts, da->block_reason_counts,
          sizeof(out->block_reason_counts));
   memcpy(out->fbcdc_counts, da->fbcdc_counts, sizeof(out->fbcdc_counts));
   memcpy(out->fbcdc_shadow_counts, da->fbcdc_shadow_counts,
          sizeof(out->fbcdc_shadow_counts));
   out->fbcdc_top_fmt_count =
      pvr_draw_attr_sort_fbcdc_fmts_locked(da, out->fbcdc_top_fmts);
   out->draw_ring_count = da->draw_count;
   out->disp_ring_count = da->disp_count;
   out->kick_ring_count = da->kick_count;
   out->logged_lines = da->logged_lines;
   mtx_unlock(&da->mtx);
}

uint32_t
pvr_volcanic_draw_attr_copy_draws(struct pvr_volcanic_draw_attr *da,
                                  struct pvr_draw_attr_draw_rec *out,
                                  uint32_t max_out)
{
   if (!da || !out || max_out == 0U)
      return 0U;
   mtx_lock(&da->mtx);
   const uint32_t n = MIN2(da->draw_count, max_out);
   for (uint32_t i = 0U; i < n; i++)
      out[i] = da->draws[(da->draw_head + i) % PVR_DRAW_ATTR_DRAW_RING];
   mtx_unlock(&da->mtx);
   return n;
}

uint32_t
pvr_volcanic_draw_attr_copy_disps(struct pvr_volcanic_draw_attr *da,
                                  struct pvr_draw_attr_disp_rec *out,
                                  uint32_t max_out)
{
   if (!da || !out || max_out == 0U)
      return 0U;
   mtx_lock(&da->mtx);
   const uint32_t n = MIN2(da->disp_count, max_out);
   for (uint32_t i = 0U; i < n; i++)
      out[i] = da->disps[(da->disp_head + i) % PVR_DRAW_ATTR_DISP_RING];
   mtx_unlock(&da->mtx);
   return n;
}

uint32_t
pvr_volcanic_draw_attr_copy_kicks(struct pvr_volcanic_draw_attr *da,
                                  struct pvr_draw_attr_kick_rec *out,
                                  uint32_t max_out)
{
   if (!da || !out || max_out == 0U)
      return 0U;
   mtx_lock(&da->mtx);
   const uint32_t n = MIN2(da->kick_count, max_out);
   for (uint32_t i = 0U; i < n; i++)
      out[i] = da->kicks[(da->kick_head + i) % PVR_DRAW_ATTR_KICK_RING];
   mtx_unlock(&da->mtx);
   return n;
}

static void
pvr_volcanic_draw_attr_emit_summary_locked(struct pvr_volcanic_draw_attr *da)
{
   char counts[320];
   size_t off = 0U;
   counts[0] = '\0';
   for (uint32_t i = 0U; i < PVR_DA_BLK_BIT_COUNT; i++) {
      if (!da->block_reason_counts[i])
         continue;
      const int n = snprintf(counts + off, sizeof(counts) - off, "%s%s=%" PRIu64,
                             off ? "," : "", g_block_reason_names[i],
                             da->block_reason_counts[i]);
      if (n < 0 || (size_t)n >= sizeof(counts) - off) {
         counts[sizeof(counts) - 1U] = '\0';
         break;
      }
      off += (size_t)n;
   }
   /* Always allow the final summary line even if per-draw log cap filled. */
   if (da->emit_logs) {
      char line[512];
      snprintf(line, sizeof(line),
               "sum draws=%" PRIu64 " gfx_kicks=%" PRIu64
               " comp_kicks=%" PRIu64 " disps=%" PRIu64
               " app_kicks=%" PRIu64 " app_ovl=%" PRIu64
               " app_blk=%" PRIu64 " app_pav=%" PRIu64
               " drop=%" PRIu64 " blk=%s",
               da->total_draws, da->total_gfx_kicks,
               da->total_comp_kicks, da->total_dispatches,
               da->total_app_comp_kicks, da->total_app_comp_overlap,
               da->total_app_comp_blocked, da->total_app_comp_pav,
               da->total_dropped_draw_logs, off ? counts : "none");
#ifdef __ANDROID__
      __android_log_write(ANDROID_LOG_INFO, PVR_DRAW_ATTR_LOG_TAG, line);
#else
      fprintf(stderr, "%s: %s\n", PVR_DRAW_ATTR_LOG_TAG, line);
#endif
   }

   uint64_t fbcdc_rej_total = 0U;
   for (uint32_t i = 1U; i < PVR_DA_FBCDC_REJ_COUNT; i++)
      fbcdc_rej_total += da->fbcdc_counts[i];
   const uint64_t fbcdc_acc = da->fbcdc_counts[PVR_DA_FBCDC_ACC];
   if (da->emit_logs && (fbcdc_acc || fbcdc_rej_total)) {
      char rej_buf[224];
      size_t roff = 0U;
      rej_buf[0] = '\0';
      for (uint32_t i = 1U; i < PVR_DA_FBCDC_REJ_COUNT; i++) {
         if (!da->fbcdc_counts[i])
            continue;
         const int n = snprintf(
            rej_buf + roff, sizeof(rej_buf) - roff, "%s%s=%" PRIu64,
            roff ? "," : "",
            pvr_draw_attr_fbcdc_reason_name((enum pvr_draw_attr_fbcdc_rej)i),
            da->fbcdc_counts[i]);
         if (n < 0 || (size_t)n >= sizeof(rej_buf) - roff) {
            rej_buf[sizeof(rej_buf) - 1U] = '\0';
            break;
         }
         roff += (size_t)n;
      }

      struct pvr_draw_attr_fbcdc_fmt_stat top[PVR_DRAW_ATTR_FBCDC_FMT_SLOTS];
      const uint32_t top_n = pvr_draw_attr_sort_fbcdc_fmts_locked(da, top);
      char top_buf[256];
      size_t toff = 0U;
      top_buf[0] = '\0';
      for (uint32_t i = 0U; i < top_n && i < 8U; i++) {
         const int n = snprintf(
            top_buf + toff, sizeof(top_buf) - toff, "%s%u:%ux%u/%s=%" PRIu64,
            toff ? "," : "", top[i].vk_format, top[i].width, top[i].height,
            pvr_draw_attr_fbcdc_reason_name(
               (enum pvr_draw_attr_fbcdc_rej)top[i].reason),
            top[i].count);
         if (n < 0 || (size_t)n >= sizeof(top_buf) - toff) {
            top_buf[sizeof(top_buf) - 1U] = '\0';
            break;
         }
         toff += (size_t)n;
      }

      char line[704];
      snprintf(line, sizeof(line),
               "fbcdc_rej acc=%" PRIu64 " rej=%" PRIu64 "(%s) top=%s"
               " shadow_alloc=%" PRIu64 " decompress=%" PRIu64
               " recompress=%" PRIu64,
               fbcdc_acc, fbcdc_rej_total, roff ? rej_buf : "none",
               toff ? top_buf : "none",
               da->fbcdc_shadow_counts[PVR_DA_FBCDC_SHADOW_ALLOC],
               da->fbcdc_shadow_counts[PVR_DA_FBCDC_SHADOW_DECOMPRESS],
               da->fbcdc_shadow_counts[PVR_DA_FBCDC_SHADOW_RECOMPRESS]);
#ifdef __ANDROID__
      __android_log_write(ANDROID_LOG_INFO, PVR_DRAW_ATTR_LOG_TAG, line);
#else
      fprintf(stderr, "%s: %s\n", PVR_DRAW_ATTR_LOG_TAG, line);
#endif
   }
}

void
pvr_volcanic_draw_attr_emit_summary(struct pvr_volcanic_draw_attr *da)
{
   if (!da)
      return;
   mtx_lock(&da->mtx);
   pvr_volcanic_draw_attr_emit_summary_locked(da);
   mtx_unlock(&da->mtx);
}

void
pvr_volcanic_draw_attr_trigger_burst(struct pvr_volcanic_draw_attr *da,
                                     const char *token)
{
   if (!da)
      return;
   mtx_lock(&da->mtx);
   pvr_draw_attr_apply_token_locked(da, token);
   mtx_unlock(&da->mtx);
}
