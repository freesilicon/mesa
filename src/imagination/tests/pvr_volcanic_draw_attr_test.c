/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"
#include "pvr_volcanic_draw_attr.h"

static void
test_disabled_mode(void)
{
   unsetenv("PVR_VOLCANIC_DRAW_ATTR");
   assert(pvr_volcanic_draw_attr_create() == NULL);

   setenv("PVR_VOLCANIC_DRAW_ATTR", "0", 1);
   assert(pvr_volcanic_draw_attr_create() == NULL);

   /* NULL handle must be a safe no-op everywhere. */
   struct pvr_draw_attr_summary sum = { .total_draws = 99U };
   struct pvr_draw_attr_draw_rec draw = { 0 };
   struct pvr_draw_attr_disp_rec disp = { 0 };
   struct pvr_draw_attr_kick_rec kick = { 0 };
   assert(pvr_volcanic_draw_attr_next_sub_id(NULL) == 0U);
   pvr_volcanic_draw_attr_record_draw(NULL, &draw);
   pvr_volcanic_draw_attr_record_gfx_kick(NULL, &kick);
   pvr_volcanic_draw_attr_record_disp_kick(NULL, &disp, PVR_DA_KR_NONE);
   pvr_volcanic_draw_attr_record_fbcdc(NULL, PVR_DA_FBCDC_REJ_MUTABLE,
                                       VK_FORMAT_R8G8B8A8_UNORM, 1280U, 720U);
   pvr_volcanic_draw_attr_get_summary(NULL, &sum);
   assert(sum.total_draws == 99U);
   assert(pvr_volcanic_draw_attr_copy_draws(NULL, &draw, 1U) == 0U);
   assert(pvr_volcanic_draw_attr_copy_disps(NULL, &disp, 1U) == 0U);
   assert(pvr_volcanic_draw_attr_copy_kicks(NULL, &kick, 1U) == 0U);
   pvr_volcanic_draw_attr_emit_summary(NULL);
   pvr_volcanic_draw_attr_destroy(NULL);
   unsetenv("PVR_VOLCANIC_DRAW_ATTR");
}

static void
test_ordered_draws_and_indirect(void)
{
   struct pvr_volcanic_draw_attr *da =
      pvr_volcanic_draw_attr_create_forced(false);
   assert(da != NULL);

   const uint32_t sub_id = pvr_volcanic_draw_attr_next_sub_id(da);
   assert(sub_id == 1U);

   const struct pvr_draw_attr_draw_rec d0 = {
      .sub_id = sub_id,
      .draw_idx = 0U,
      .pipe_hash = pvr_draw_attr_pipe_hash(0x11111111U, 0x36fb854dU,
                                           PVR_DA_DRAW_DEPTH_TEST |
                                           PVR_DA_DRAW_DEPTH_WRITE),
      .geom_hash = 0x11111111U,
      .frag_hash = 0x36fb854dU,
      .count = 36U,
      .instance_count = 4U,
      .vp_w = 1280U,
      .vp_h = 720U,
      .vp_area = 1280U * 720U,
      .sc_w = 640U,
      .sc_h = 360U,
      .sc_area = 640U * 360U,
      .fb_w = 1280U,
      .fb_h = 720U,
      .samples = 1U,
      .att_count = 3U,
      .color_formats = { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT },
      .ds_format = VK_FORMAT_D32_SFLOAT,
      .flags = PVR_DA_DRAW_DEPTH_TEST | PVR_DA_DRAW_DEPTH_WRITE,
   };
   const struct pvr_draw_attr_draw_rec d1 = {
      .sub_id = sub_id,
      .draw_idx = 1U,
      .pipe_hash = pvr_draw_attr_pipe_hash(0x22222222U, 0x36fb854dU,
                                           PVR_DA_DRAW_INDEXED |
                                           PVR_DA_DRAW_INDIRECT |
                                           PVR_DA_DRAW_INDIRECT_COUNT |
                                           PVR_DA_DRAW_BLEND |
                                           PVR_DA_DRAW_DISCARD),
      .geom_hash = 0x22222222U,
      .frag_hash = 0x36fb854dU,
      .indirect_count = 88U,
      .vp_w = 1280U,
      .vp_h = 720U,
      .vp_area = 1280U * 720U,
      .sc_w = 1280U,
      .sc_h = 720U,
      .sc_area = 1280U * 720U,
      .fb_w = 1280U,
      .fb_h = 720U,
      .samples = 4U,
      .att_count = 2U,
      .color_formats = { VK_FORMAT_R8G8B8A8_SRGB },
      .ds_format = VK_FORMAT_D24_UNORM_S8_UINT,
      .flags = PVR_DA_DRAW_INDEXED | PVR_DA_DRAW_INDIRECT |
               PVR_DA_DRAW_INDIRECT_COUNT | PVR_DA_DRAW_BLEND |
               PVR_DA_DRAW_DISCARD,
   };

   pvr_volcanic_draw_attr_record_draw(da, &d0);
   pvr_volcanic_draw_attr_record_draw(da, &d1);

   const struct pvr_draw_attr_kick_rec kick = {
      .job_num = 7U,
      .sub_id = sub_id,
      .draws = 2U,
      .fb_w = 1280U,
      .fb_h = 720U,
      .samples = 1U,
      .att_count = 3U,
      .kick_reason = PVR_DA_KR_RP_END,
      .is_compute = false,
      .overlap_allowed = true,
   };
   pvr_volcanic_draw_attr_record_gfx_kick(da, &kick);

   struct pvr_draw_attr_draw_rec got[4];
   assert(pvr_volcanic_draw_attr_copy_draws(da, got, 4U) == 2U);
   assert(got[0].draw_idx == 0U && got[0].count == 36U &&
          got[0].instance_count == 4U && got[0].indirect_count == 0U);
   assert(got[0].vp_area == 1280U * 720U && got[0].sc_area == 640U * 360U);
   assert(got[0].att_count == 3U &&
          got[0].color_formats[0] == VK_FORMAT_R8G8B8A8_UNORM &&
          got[0].color_formats[1] == VK_FORMAT_R16G16B16A16_SFLOAT &&
          got[0].ds_format == VK_FORMAT_D32_SFLOAT);
   assert(got[1].draw_idx == 1U && got[1].indirect_count == 88U);
   assert((got[1].flags & (PVR_DA_DRAW_INDIRECT | PVR_DA_DRAW_INDIRECT_COUNT |
                           PVR_DA_DRAW_INDEXED | PVR_DA_DRAW_BLEND |
                           PVR_DA_DRAW_DISCARD)) ==
          (PVR_DA_DRAW_INDIRECT | PVR_DA_DRAW_INDIRECT_COUNT |
           PVR_DA_DRAW_INDEXED | PVR_DA_DRAW_BLEND | PVR_DA_DRAW_DISCARD));

   char fl[64];
   pvr_draw_attr_format_draw_flags(got[1].flags, fl, sizeof(fl));
   assert(strstr(fl, "bl") && strstr(fl, "dc") && strstr(fl, "ix") &&
          strstr(fl, "in") && strstr(fl, "ic"));

   struct pvr_draw_attr_kick_rec gk[2];
   assert(pvr_volcanic_draw_attr_copy_kicks(da, gk, 2U) == 1U);
   assert(gk[0].job_num == 7U && gk[0].draws == 2U &&
          gk[0].kick_reason == PVR_DA_KR_RP_END && gk[0].overlap_allowed);
   assert(strcmp(pvr_draw_attr_kick_reason_name(PVR_DA_KR_RP_END), "rp_end") == 0);

   pvr_volcanic_draw_attr_destroy(da);
}

static void
test_overlap_block_reasons(void)
{
   struct pvr_volcanic_draw_attr *da =
      pvr_volcanic_draw_attr_create_forced(false);
   assert(da != NULL);

   const struct pvr_draw_attr_disp_rec r_ovl = {
      .job_num = 10U,
      .sub_id = 1U,
      .dispatches = 2U,
      .cs_hash = { 0x29cd42edU, 0x29cd42edU },
      .block_reasons = PVR_DA_BLK_API_BARR_TAIL,
      .is_app_compute = true,
      .overlap_allowed = true,
      .waited_all = false,
      .prevent_all_overlap = false,
   };
   const struct pvr_draw_attr_disp_rec r_blk = {
      .job_num = 11U,
      .sub_id = 2U,
      .dispatches = 1U,
      .cs_hash = { 0x7f7a8bbaU, 0x7f7a8bbaU },
      .block_reasons = PVR_DA_BLK_PIPE_BARRIER | PVR_DA_BLK_SHADER_BARRIER,
      .src_stage_mask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dst_stage_mask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .src_access_mask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dst_access_mask = VK_ACCESS_2_SHADER_READ_BIT,
      .is_app_compute = true,
      .overlap_allowed = false,
      .waited_all = true,
      .prevent_all_overlap = true,
   };
   const struct pvr_draw_attr_disp_rec r_non_app = {
      .job_num = 12U,
      .sub_id = 3U,
      .dispatches = 1U,
      .block_reasons = PVR_DA_BLK_NON_APP_COMP | PVR_DA_BLK_GLOBAL_SHMEM,
      .is_app_compute = false,
      .overlap_allowed = false,
      .waited_all = true,
      .prevent_all_overlap = false,
   };

   /* A pre-pass which overlaps the fragments before it. */
   const struct pvr_draw_attr_disp_rec r_pre = {
      .job_num = 13U,
      .sub_id = 4U,
      .dispatches = 1U,
      .cs_hash = { 0xd9bc0a91U, 0xd9bc0a91U },
      .block_reasons = PVR_DA_BLK_SHADER_BARRIER,
      .is_app_compute = false,
      .overlap_allowed = true,
      .waited_all = false,
      .prevent_all_overlap = false,
   };

   pvr_volcanic_draw_attr_record_disp_kick(da, &r_ovl, PVR_DA_KR_NONE);
   pvr_volcanic_draw_attr_record_disp_kick(da, &r_blk, PVR_DA_KR_BARRIER_SPLIT);
   pvr_volcanic_draw_attr_record_disp_kick(da, &r_non_app, PVR_DA_KR_NONE);
   pvr_volcanic_draw_attr_record_disp_kick(da, &r_pre, PVR_DA_KR_NONE);

   struct pvr_draw_attr_summary sum;
   pvr_volcanic_draw_attr_get_summary(da, &sum);
   assert(sum.total_comp_kicks == 4U);
   assert(sum.total_dispatches == 5U);
   /* The counters of application dispatches exclude the others. */
   assert(sum.total_app_comp_kicks == 2U);
   assert(sum.total_app_comp_overlap == 1U);
   assert(sum.total_app_comp_blocked == 1U);
   assert(sum.total_app_comp_pav == 1U);
   assert(sum.block_reason_counts[0] == 1U); /* shader_bar */
   assert(sum.block_reason_counts[2] == 1U); /* api_bar_tail */
   assert(sum.block_reason_counts[3] == 1U); /* pipe_bar */
   /* non-app compute kicks must not skew app_comp block counters. */
   assert(sum.block_reason_counts[12] == 0U);
   assert(sum.block_reason_counts[13] == 0U);

   struct pvr_draw_attr_disp_rec got[4];
   assert(pvr_volcanic_draw_attr_copy_disps(da, got, 4U) == 4U);
   assert(!got[2].overlap_allowed && got[2].waited_all);
   assert(!got[3].is_app_compute && got[3].overlap_allowed &&
          !got[3].waited_all && !got[3].prevent_all_overlap);
   struct pvr_draw_attr_kick_rec kicks[4];
   assert(pvr_volcanic_draw_attr_copy_kicks(da, kicks, 4U) == 4U);
   assert(kicks[3].is_compute && kicks[3].overlap_allowed);
   assert(got[1].src_stage_mask == VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
   assert(got[1].dst_stage_mask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   assert(got[1].src_access_mask == VK_ACCESS_2_SHADER_WRITE_BIT);
   assert(got[1].dst_access_mask == VK_ACCESS_2_SHADER_READ_BIT);

   char buf[256];
   pvr_draw_attr_format_reasons(got[1].block_reasons, buf, sizeof(buf));
   assert(strstr(buf, "shader_bar") && strstr(buf, "pipe_bar"));
   pvr_draw_attr_format_reasons(0U, buf, sizeof(buf));
   assert(strcmp(buf, "none") == 0);

   /* Every defined reason bit must format to a non-empty name. */
   for (uint32_t i = 0U; i < PVR_DA_BLK_BIT_COUNT; i++) {
      pvr_draw_attr_format_reasons(1U << i, buf, sizeof(buf));
      assert(buf[0] != '\0' && strcmp(buf, "none") != 0);
   }

   pvr_volcanic_draw_attr_destroy(da);
}

static void
test_bounded_ring_wrap(void)
{
   struct pvr_volcanic_draw_attr *da =
      pvr_volcanic_draw_attr_create_forced(false);
   assert(da != NULL);

   const uint32_t total = PVR_DRAW_ATTR_DRAW_RING + 250U;
   for (uint32_t i = 0U; i < total; i++) {
      struct pvr_draw_attr_draw_rec rec = {
         .sub_id = 1U,
         .draw_idx = i,
         .count = i + 3U,
      };
      pvr_volcanic_draw_attr_record_draw(da, &rec);
   }

   struct pvr_draw_attr_summary sum;
   pvr_volcanic_draw_attr_get_summary(da, &sum);
   assert(sum.total_draws == total);
   assert(sum.draw_ring_count == PVR_DRAW_ATTR_DRAW_RING);
   assert(sum.total_dropped_draw_logs == 250U);

   struct pvr_draw_attr_draw_rec *got =
      calloc(PVR_DRAW_ATTR_DRAW_RING, sizeof(*got));
   assert(got != NULL);
   assert(pvr_volcanic_draw_attr_copy_draws(da, got, PVR_DRAW_ATTR_DRAW_RING) ==
          PVR_DRAW_ATTR_DRAW_RING);
   assert(got[0].draw_idx == 250U);
   assert(got[PVR_DRAW_ATTR_DRAW_RING - 1U].draw_idx == total - 1U);
   free(got);

   pvr_volcanic_draw_attr_destroy(da);
}

struct mt_args {
   struct pvr_volcanic_draw_attr *da;
   uint32_t tid;
   uint32_t iters;
};

static int
mt_worker(void *arg)
{
   struct mt_args *a = arg;
   for (uint32_t i = 0U; i < a->iters; i++) {
      const uint32_t sub_id = pvr_volcanic_draw_attr_next_sub_id(a->da);
      assert(sub_id != 0U);
      const struct pvr_draw_attr_draw_rec d = {
         .sub_id = sub_id,
         .draw_idx = i,
         .geom_hash = a->tid,
      };
      pvr_volcanic_draw_attr_record_draw(a->da, &d);
      const struct pvr_draw_attr_disp_rec disp = {
         .job_num = i,
         .sub_id = sub_id,
         .dispatches = 1U,
         .block_reasons = PVR_DA_BLK_EVENT,
         .is_app_compute = true,
         .overlap_allowed = false,
         .waited_all = true,
      };
      pvr_volcanic_draw_attr_record_disp_kick(a->da, &disp, PVR_DA_KR_NONE);
   }
   return 0;
}

static void
test_multithreaded(void)
{
   struct pvr_volcanic_draw_attr *da =
      pvr_volcanic_draw_attr_create_forced(false);
   assert(da != NULL);

   enum { THREADS = 4, ITERS = 300 };
   thrd_t threads[THREADS];
   struct mt_args args[THREADS];
   for (uint32_t t = 0U; t < THREADS; t++) {
      args[t] = (struct mt_args){ .da = da, .tid = t, .iters = ITERS };
      assert(thrd_create(&threads[t], mt_worker, &args[t]) == thrd_success);
   }
   for (uint32_t t = 0U; t < THREADS; t++)
      assert(thrd_join(threads[t], NULL) == thrd_success);

   struct pvr_draw_attr_summary sum;
   pvr_volcanic_draw_attr_get_summary(da, &sum);
   assert(sum.total_draws == THREADS * ITERS);
   assert(sum.total_comp_kicks == THREADS * ITERS);
   assert(sum.total_app_comp_blocked == THREADS * ITERS);
   assert(sum.block_reason_counts[6] == THREADS * ITERS); /* event */
   assert(sum.draw_ring_count ==
          (THREADS * ITERS < PVR_DRAW_ATTR_DRAW_RING ? THREADS * ITERS
                                                     : PVR_DRAW_ATTR_DRAW_RING));
   assert(sum.disp_ring_count == PVR_DRAW_ATTR_DISP_RING);

   pvr_volcanic_draw_attr_destroy(da);
}

static void
test_standby_and_burst_arming(void)
{
   setenv("PVR_VOLCANIC_DRAW_ATTR", "2", 1);
   struct pvr_volcanic_draw_attr *da = pvr_volcanic_draw_attr_create();
   assert(da != NULL);

   /* Standby ("2") must skip record_draw/kick logging cleanly. */
   const struct pvr_draw_attr_draw_rec d = {
      .sub_id = pvr_volcanic_draw_attr_next_sub_id(da),
      .draw_idx = 0U,
      .geom_hash = 0x1234U,
      .frag_hash = 0x5678U,
      .count = 3U,
      .instance_count = 1U,
   };
   const struct pvr_draw_attr_disp_rec disp = {
      .job_num = 1U,
      .sub_id = 1U,
      .dispatches = 1U,
      .cs_hash = { 0x29cd42edU, 0x29cd42edU },
      .block_reasons = PVR_DA_BLK_SHADER_BARRIER,
      .is_app_compute = true,
      .overlap_allowed = false,
      .waited_all = true,
      .prevent_all_overlap = true,
   };
   pvr_volcanic_draw_attr_record_draw(da, &d);
   pvr_volcanic_draw_attr_record_disp_kick(da, &disp, PVR_DA_KR_NONE);

   struct pvr_draw_attr_summary sum;
   pvr_volcanic_draw_attr_get_summary(da, &sum);
   assert(sum.total_draws == 0U && sum.total_comp_kicks == 0U &&
          sum.logged_lines == 0U);

   /* Token change to "3" resets counters and logs a fresh bounded burst. */
   setenv("PVR_VOLCANIC_DRAW_ATTR", "3", 1);
   pvr_volcanic_draw_attr_trigger_burst(da, "3");
   pvr_volcanic_draw_attr_record_draw(da, &d);
   for (uint32_t i = 0U; i < PVR_DRAW_ATTR_LOG_CAP + 8U; i++)
      pvr_volcanic_draw_attr_record_disp_kick(da, &disp, PVR_DA_KR_NONE);

   pvr_volcanic_draw_attr_get_summary(da, &sum);
   assert(sum.total_draws == 1U);
   assert(sum.logged_lines == PVR_DRAW_ATTR_LOG_CAP);
   /* Once cap hit with armed_poll, subsequent disps skip recording in standby. */
   assert(sum.total_comp_kicks == PVR_DRAW_ATTR_LOG_CAP - 1U);

   /* Token change to "4" opens a second clean burst window. */
   setenv("PVR_VOLCANIC_DRAW_ATTR", "4", 1);
   pvr_volcanic_draw_attr_trigger_burst(da, "4");
   pvr_volcanic_draw_attr_record_draw(da, &d);
   pvr_volcanic_draw_attr_record_disp_kick(da, &disp, PVR_DA_KR_NONE);
   pvr_volcanic_draw_attr_get_summary(da, &sum);
   assert(sum.total_draws == 1U && sum.total_comp_kicks == 1U);
   assert(sum.logged_lines == 2U); /* burst line + disp line */

   pvr_volcanic_draw_attr_destroy(da);
   unsetenv("PVR_VOLCANIC_DRAW_ATTR");
}

static void
test_fbcdc_rej_counters(void)
{
   struct pvr_volcanic_draw_attr *da =
      pvr_volcanic_draw_attr_create_forced(false);
   assert(da != NULL);

   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_ACC,
                                       VK_FORMAT_R8G8B8A8_UNORM, 1280U, 720U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_ACC,
                                       VK_FORMAT_D32_SFLOAT_S8_UINT, 1280U, 720U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_REJ_MUTABLE,
                                       VK_FORMAT_D16_UNORM, 2048U, 2048U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_REJ_MUTABLE,
                                       VK_FORMAT_D16_UNORM, 2048U, 2048U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_REJ_STORAGE,
                                       VK_FORMAT_R16G16B16A16_SFLOAT, 1280U, 720U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_REJ_MIP,
                                       VK_FORMAT_R8G8B8A8_UNORM, 1024U, 1024U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_REJ_ARRAY,
                                       VK_FORMAT_D16_UNORM, 1024U, 1024U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_REJ_DS32S8,
                                       VK_FORMAT_D32_SFLOAT_S8_UINT, 1280U, 720U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_REJ_ALIGN,
                                       VK_FORMAT_B10G11R11_UFLOAT_PACK32, 276U, 966U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_REJ_FMT,
                                       VK_FORMAT_R8G8B8_UNORM, 64U, 64U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_REJ_USAGE,
                                       VK_FORMAT_R8G8B8A8_UNORM, 256U, 256U);
   pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_REJ_OTHER,
                                       VK_FORMAT_R8G8B8A8_UNORM, 64U, 64U);

   pvr_volcanic_draw_attr_record_fbcdc_shadow(da, PVR_DA_FBCDC_SHADOW_ALLOC);
   for (uint32_t i = 0U; i < 3U; i++)
      pvr_volcanic_draw_attr_record_fbcdc_shadow(da, PVR_DA_FBCDC_SHADOW_RECOMPRESS);

   struct pvr_draw_attr_summary sum;
   pvr_volcanic_draw_attr_get_summary(da, &sum);
   assert(sum.fbcdc_counts[PVR_DA_FBCDC_ACC] == 2U);
   assert(sum.fbcdc_shadow_counts[PVR_DA_FBCDC_SHADOW_ALLOC] == 1U);
   assert(sum.fbcdc_shadow_counts[PVR_DA_FBCDC_SHADOW_DECOMPRESS] == 0U);
   assert(sum.fbcdc_shadow_counts[PVR_DA_FBCDC_SHADOW_RECOMPRESS] == 3U);
   assert(sum.fbcdc_counts[PVR_DA_FBCDC_REJ_MUTABLE] == 2U);
   assert(sum.fbcdc_counts[PVR_DA_FBCDC_REJ_STORAGE] == 1U);
   assert(sum.fbcdc_counts[PVR_DA_FBCDC_REJ_MIP] == 1U);
   assert(sum.fbcdc_counts[PVR_DA_FBCDC_REJ_ARRAY] == 1U);
   assert(sum.fbcdc_counts[PVR_DA_FBCDC_REJ_DS32S8] == 1U);
   assert(sum.fbcdc_counts[PVR_DA_FBCDC_REJ_ALIGN] == 1U);
   assert(sum.fbcdc_counts[PVR_DA_FBCDC_REJ_FMT] == 1U);
   assert(sum.fbcdc_counts[PVR_DA_FBCDC_REJ_USAGE] == 1U);
   assert(sum.fbcdc_counts[PVR_DA_FBCDC_REJ_OTHER] == 1U);
   assert(sum.fbcdc_top_fmt_count == 9U);
   assert(sum.fbcdc_top_fmts[0].vk_format == (uint32_t)VK_FORMAT_D16_UNORM &&
          sum.fbcdc_top_fmts[0].reason == PVR_DA_FBCDC_REJ_MUTABLE &&
          sum.fbcdc_top_fmts[0].count == 2U);
   assert(strcmp(pvr_draw_attr_fbcdc_reason_name(PVR_DA_FBCDC_REJ_DS32S8),
                 "ds32s8") == 0);
   assert(strcmp(pvr_draw_attr_fbcdc_reason_name(PVR_DA_FBCDC_REJ_ALIGN),
                 "align") == 0);

   pvr_volcanic_draw_attr_destroy(da);
}

int
main(void)
{
   test_disabled_mode();
   test_ordered_draws_and_indirect();
   test_overlap_block_reasons();
   test_bounded_ring_wrap();
   test_multithreaded();
   test_standby_and_burst_arming();
   test_fbcdc_rej_counters();
   printf("pvr_volcanic_draw_attr_test: PASS\n");
   return 0;
}
