/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for FreePVRStats diagnostic telemetry wait-reason
 * attribution, nested scope restoration, sub-cmd counters, counter reset,
 * and backward-compatible schema v1 JSON formatting.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../vulkan/volcanic/pvr_volcanic_diag_telemetry.c"

#define CHECK(cond) \
   do { \
      if (!(cond)) { \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
         abort(); \
      } \
   } while (0)

static void
record_wait_with_ms(uint64_t ms)
{
   struct pvr_diag_op_token tok = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
   CHECK(tok.active == 1U);
   tok.start_ns -= ms * 1000000ULL;
   PVR_DIAG_OP_END(tok);
}

static void
helper_early_return_tess(void)
{
   PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_TESS);
   record_wait_with_ms(4ULL);
   return;
}

static int
worker_tls_isolation(void *arg)
{
   (void)arg;
   CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);
   {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INTERNAL);
      CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_INTERNAL);
      record_wait_with_ms(7ULL);
   }
   CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);
   return 0;
}

int
main(void)
{
   call_once(&g_diag_once, pvr_diag_init_once);

   /* Disabled path: macros must be no-ops and leave TLS/counters untouched. */
   atomic_store_explicit(&g_diag.enabled, false, memory_order_release);
   atomic_store_explicit(&g_diag.epoch, 0U, memory_order_release);
   pvr_diag_reset_counters();
   {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_TRANSFER);
      PVR_DIAG_SUPPRESS_FENCE_WAIT_SCOPE();
      CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);
      CHECK(g_diag_suppress_fence_wait_depth == 0U);
      struct pvr_diag_op_token tok = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
      CHECK(tok.active == 0U);
      PVR_DIAG_OP_END(tok);
      PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_GFX);
      PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_GS);
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_B2I);
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_FBCDC_DST);
      PVR_DIAG_IND_TESS_OVF_ADD(128ULL, 64ULL);
      PVR_DIAG_IND_TESS_OVF_EXPAND_ADD(4096ULL, 24576ULL, 2ULL);
      PVR_DIAG_SPEC_REJ_ADD(PVR_DIAG_SPEC_REJ_SIMULTANEOUS_USE |
                            PVR_DIAG_SPEC_REJ_COLOR_LOAD);
      PVR_DIAG_B2I_REJ_ADD(PVR_DIAG_B2I_REJ_BPTC_SMALL_BLK |
                           PVR_DIAG_B2I_REJ_TW_DEPTH_3D);
   }
   CHECK(atomic_load_explicit(&g_diag.fence_wait_count, memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.sub_cmd_count[PVR_DIAG_SUB_GFX],
                              memory_order_relaxed) == 0U);
   for (int i = 0; i < PVR_DIAG_IND_REASON_COUNT; i++) {
      CHECK(atomic_load_explicit(&g_diag.ind_rsn_count[i],
                                 memory_order_relaxed) == 0U);
   }
   for (int i = 0; i < PVR_DIAG_XFER_REASON_COUNT; i++) {
      CHECK(atomic_load_explicit(&g_diag.xfer_rsn_count[i],
                                 memory_order_relaxed) == 0U);
   }
   CHECK(atomic_load_explicit(&g_diag.max_tess_ovf_patches,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.max_tess_ovf_lvl,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.max_tess_ovf_tot_v,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.max_tess_ovf_tot_i,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_ovf_reg_draws,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_mask,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_last,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_mask,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_last,
                              memory_order_relaxed) == 0U);

   /* Enabled path: attribution, nesting, early return, and TLS isolation. */
   const uint64_t epoch = 0x123456789abcdef0ULL;
   pvr_diag_reset_counters();
   atomic_store_explicit(&g_diag.epoch, epoch, memory_order_release);
   atomic_store_explicit(&g_diag.enabled, true, memory_order_release);

   /* Default TLS reason is APP. */
   record_wait_with_ms(1ULL);

   {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_TRANSFER);
      record_wait_with_ms(2ULL);
   }
   CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);

   /* Nested scope + early return inside inner scope. */
   {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_QUERY);
      helper_early_return_tess();
      CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_QUERY);
      record_wait_with_ms(3ULL);
   }
   CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);

   /* Nested INDIRECT -> EXT -> restored INDIRECT -> restored APP. */
   {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INDIRECT);
      record_wait_with_ms(5ULL);
      {
         PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_EXT);
         record_wait_with_ms(6ULL);
      }
      CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_INDIRECT);
      record_wait_with_ms(8ULL);
   }
   CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);

   /* Out-of-bounds reason clamps to APP and restores cleanly. */
   {
      PVR_DIAG_WAIT_SCOPE((enum pvr_diag_wait_reason)99);
      CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);
      record_wait_with_ms(0ULL);
   }
   CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);

   /* Snapshot reason at op_begin survives scope exit before op_end. */
   struct pvr_diag_op_token escaping_tok = { 0 };
   {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_TRANSFER);
      escaping_tok = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
      escaping_tok.start_ns -= 9ULL * 1000000ULL;
   }
   CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);
   PVR_DIAG_OP_END(escaping_tok);

   /* Worker thread TLS isolation check. */
   {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_QUERY);
      thrd_t thr;
      CHECK(thrd_create(&thr, worker_tls_isolation, NULL) == thrd_success);
      int thr_rc = -1;
      CHECK(thrd_join(thr, &thr_rc) == thrd_success);
      CHECK(thr_rc == 0);
      CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_QUERY);
   }
   CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);

   /* Sub-cmd counters. */
   for (int i = 0; i < 1; i++)
      PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_GFX);
   for (int i = 0; i < 2; i++)
      PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_COMP);
   for (int i = 0; i < 3; i++)
      PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_XFER);
   for (int i = 0; i < 4; i++)
      PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_QUERY);
   for (int i = 0; i < 5; i++)
      PVR_DIAG_SUB_ADD(PVR_DIAG_SUB_INDIRECT);

   /* Indirect fallback reason counters + tess overflow high-water marks. */
   PVR_DIAG_IND_TESS_OVF_ADD(80ULL, 12ULL);
   PVR_DIAG_IND_TESS_OVF_ADD(32ULL, 64ULL);
   PVR_DIAG_IND_TESS_OVF_EXPAND_ADD(1024ULL, 3072ULL, 1ULL);
   PVR_DIAG_IND_TESS_OVF_EXPAND_ADD(512ULL, 6144ULL, 0ULL);
   PVR_DIAG_IND_TESS_OVF_EXPAND_ADD(2048ULL, 1536ULL, 2ULL);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_TESS_OTHER);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_GS);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_GS);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_XFB);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_BASE);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_BARRIER);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_ORDER);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_OTHER);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_ARGS);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_COMP_GS);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_COMP_GS);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_COMP_TESS);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_COMP_TESS);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_COMP_TESS);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_TAIL);
   PVR_DIAG_IND_RSN_ADD(PVR_DIAG_IND_W_ERR);
   PVR_DIAG_IND_RSN_ADD((enum pvr_diag_ind_reason)99);

   /* Speculative tess rejection bitmask: OR accumulation, last overwrite, zero ignored. */
   const uint32_t rej_a =
      PVR_DIAG_SPEC_REJ_SIMULTANEOUS_USE | PVR_DIAG_SPEC_REJ_COLOR_LOAD;
   const uint32_t rej_b =
      PVR_DIAG_SPEC_REJ_STENCIL_WRITE | PVR_DIAG_SPEC_REJ_LOAD_BLK_MIX_CLR;
   PVR_DIAG_SPEC_REJ_ADD(rej_a);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_mask,
                              memory_order_relaxed) == rej_a);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_last,
                              memory_order_relaxed) == rej_a);
   PVR_DIAG_SPEC_REJ_ADD(rej_b);
   PVR_DIAG_SPEC_REJ_ADD(0U);
   const uint32_t rej_or = rej_a | rej_b;
   CHECK(atomic_load_explicit(&g_diag.spec_rej_mask,
                              memory_order_relaxed) == rej_or);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_last,
                              memory_order_relaxed) == rej_b);

   /* b2i CPU-fallback rejection bitmask: OR accumulation, last overwrite, zero ignored. */
   const uint32_t b2i_a =
      PVR_DIAG_B2I_REJ_BPTC_SMALL_BLK | PVR_DIAG_B2I_REJ_TW_DEPTH_3D;
   const uint32_t b2i_b =
      PVR_DIAG_B2I_REJ_LIN_DIMS | PVR_DIAG_B2I_REJ_3DTWIDDLED;
   PVR_DIAG_B2I_REJ_ADD(b2i_a);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_mask,
                              memory_order_relaxed) == b2i_a);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_last,
                              memory_order_relaxed) == b2i_a);
   PVR_DIAG_B2I_REJ_ADD(b2i_b);
   PVR_DIAG_B2I_REJ_ADD(0U);
   const uint32_t b2i_or = b2i_a | b2i_b;
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_mask,
                              memory_order_relaxed) == b2i_or);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_last,
                              memory_order_relaxed) == b2i_b);

   /* Transfer CPU-fallback reason counters + out-of-bounds clamp. */
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_CB);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_CI);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_CI);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_B2I);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_B2I);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_B2I);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_I2B);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_CC);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_CDS);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_FB);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_UB);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_BLT);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_FBCDC_SRC);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_FBCDC_DST);
   PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_FBCDC_DST);
   PVR_DIAG_XFER_RSN_ADD((enum pvr_diag_xfer_reason)99);

   /* Verify fence_wait_count == sum(wait_reason_count). */
   uint64_t wait_sum = 0U;
   for (int i = 0; i < PVR_DIAG_WAIT_REASON_COUNT; i++) {
      wait_sum += atomic_load_explicit(&g_diag.wait_reason_count[i],
                                       memory_order_relaxed);
   }
   CHECK(wait_sum == 10U);
   CHECK(atomic_load_explicit(&g_diag.fence_wait_count,
                              memory_order_relaxed) == wait_sum);

   /* Verify formatted JSON includes all v1 fields + additive wait/sub fields. */
   char line[PVR_DIAG_LINE_MAX];
   int n = pvr_diag_format_sample(line, sizeof(line), 123456789ULL);
   CHECK(n > 0 && n < (int)sizeof(line));

   char expected_prefix[256];
   snprintf(expected_prefix, sizeof(expected_prefix),
            "{\"v\":1,\"seq\":1,\"pid\":%d,"
            "\"counter_epoch\":\"123456789abcdef0\","
            "\"reporter_scope\":\"process\",\"device_id\":null,"
            "\"mono_ns\":123456789,"
            "\"compile_count\":0,\"compile_ns\":0,"
            "\"fence_wait_count\":10,\"fence_wait_ns\":",
            (int)getpid());
   CHECK(strncmp(line, expected_prefix, strlen(expected_prefix)) == 0);

   CHECK(strstr(line, "\"submit_count\":0,\"present_count\":0,"
                      "\"alloc_requested_bytes\":0,"
                      "\"bptc_transcode_count\":0,\"bptc_transcode_ns\":0,"
                      "\"inflight_count\":0,\"oldest_op_type\":null,"
                      "\"oldest_op_age_ms\":0,"
                      "\"slow_op_count\":0,\"max_op_ms\":") != NULL);
   CHECK(strstr(line, "\"wait_cnt\":{\"app\":2,\"xfer\":2,\"qry\":1,"
                      "\"ind\":2,\"tess\":1,\"ext\":1,\"int\":1}") != NULL);
   CHECK(strstr(line, "\"sub_cnt\":{\"gfx\":1,\"comp\":2,\"xfer\":3,"
                      "\"qry\":4,\"ind\":5},") != NULL);
   char expected_ind_rsn[384];
   snprintf(expected_ind_rsn, sizeof(expected_ind_rsn),
            "\"ind_rsn\":{\"tess_ovf\":2,\"tess_other\":1,"
            "\"gs\":2,\"xfb\":1,\"base\":1,\"barrier\":1,"
            "\"order\":1,\"other\":1,"
            "\"max_tess_ovf_patches\":80,\"max_tess_ovf_lvl\":64,"
            "\"max_tess_ovf_tot_v\":2048,\"max_tess_ovf_tot_i\":6144,"
            "\"tess_ovf_reg_draws\":3,"
            "\"w_args\":1,\"w_comp_gs\":2,\"w_comp_tess\":3,"
            "\"w_tail\":1,\"w_err\":1,"
            "\"spec_rej_mask\":%" PRIu32 ",\"spec_rej_last\":%" PRIu32 "},",
            rej_or, rej_b);
   CHECK(strstr(line, expected_ind_rsn) != NULL);
   char expected_xfer_rsn[256];
   snprintf(expected_xfer_rsn, sizeof(expected_xfer_rsn),
            "\"xfer_rsn\":{\"cb\":1,\"ci\":2,\"b2i\":3,"
            "\"i2b\":1,\"cc\":1,\"cds\":1,\"fb\":1,\"ub\":1,"
            "\"blt\":1,\"fbcdc_src\":1,\"fbcdc_dst\":2,"
            "\"b2i_rej_mask\":%" PRIu32 ",\"b2i_rej_last\":%" PRIu32 "}}",
            b2i_or, b2i_b);
   CHECK(strstr(line, expected_xfer_rsn) != NULL);
   CHECK(strstr(line, "\"wait_ms\":{\"app\":1,\"xfer\":11,\"qry\":3,"
                      "\"ind\":13,\"tess\":4,\"ext\":6,\"int\":7}") != NULL);

   /* Worst-case UINT64_MAX formatting must fit comfortably in PVR_DIAG_LINE_MAX. */
   atomic_store_explicit(&g_diag.compile_count, UINT64_MAX, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_ns, UINT64_MAX, memory_order_relaxed);
   atomic_store_explicit(&g_diag.fence_wait_count, UINT64_MAX, memory_order_relaxed);
   atomic_store_explicit(&g_diag.fence_wait_ns, UINT64_MAX, memory_order_relaxed);
   atomic_store_explicit(&g_diag.submit_count, UINT64_MAX, memory_order_relaxed);
   atomic_store_explicit(&g_diag.present_count, UINT64_MAX, memory_order_relaxed);
   atomic_store_explicit(&g_diag.alloc_requested_bytes, UINT64_MAX, memory_order_relaxed);
   atomic_store_explicit(&g_diag.bptc_transcode_count, UINT64_MAX, memory_order_relaxed);
   atomic_store_explicit(&g_diag.bptc_transcode_ns, UINT64_MAX, memory_order_relaxed);
   atomic_store_explicit(&g_diag.slow_op_count, UINT64_MAX, memory_order_relaxed);
   atomic_store_explicit(&g_diag.max_op_ms, UINT64_MAX, memory_order_relaxed);
   for (int i = 0; i < PVR_DIAG_WAIT_REASON_COUNT; i++) {
      atomic_store_explicit(&g_diag.wait_reason_count[i], UINT64_MAX,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.wait_reason_ns[i], UINT64_MAX,
                            memory_order_relaxed);
   }
   for (int i = 0; i < PVR_DIAG_SUB_COUNT; i++) {
      atomic_store_explicit(&g_diag.sub_cmd_count[i], UINT64_MAX,
                            memory_order_relaxed);
   }
   for (int i = 0; i < PVR_DIAG_IND_REASON_COUNT; i++) {
      atomic_store_explicit(&g_diag.ind_rsn_count[i], UINT64_MAX,
                            memory_order_relaxed);
   }
   for (int i = 0; i < PVR_DIAG_XFER_REASON_COUNT; i++) {
      atomic_store_explicit(&g_diag.xfer_rsn_count[i], UINT64_MAX,
                            memory_order_relaxed);
   }
   atomic_store_explicit(&g_diag.max_tess_ovf_patches, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.max_tess_ovf_lvl, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.max_tess_ovf_tot_v, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.max_tess_ovf_tot_i, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_ovf_reg_draws, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.spec_rej_mask, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.spec_rej_last, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.b2i_rej_mask, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.b2i_rej_last, UINT64_MAX,
                         memory_order_relaxed);
   g_diag.seq = UINT64_MAX - 1U;
   n = pvr_diag_format_sample(line, sizeof(line), UINT64_MAX);
   CHECK(n > 0 && n < PVR_DIAG_LINE_MAX);
   printf("worst_case_json_len=%d max=%d\n", n, PVR_DIAG_LINE_MAX);

   /* Reset clears wait-reason and sub-cmd counters too. */
   pvr_diag_reset_counters();
   for (int i = 0; i < PVR_DIAG_WAIT_REASON_COUNT; i++) {
      CHECK(atomic_load_explicit(&g_diag.wait_reason_count[i],
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.wait_reason_ns[i],
                                 memory_order_relaxed) == 0U);
   }
   for (int i = 0; i < PVR_DIAG_SUB_COUNT; i++) {
      CHECK(atomic_load_explicit(&g_diag.sub_cmd_count[i],
                                 memory_order_relaxed) == 0U);
   }
   for (int i = 0; i < PVR_DIAG_IND_REASON_COUNT; i++) {
      CHECK(atomic_load_explicit(&g_diag.ind_rsn_count[i],
                                 memory_order_relaxed) == 0U);
   }
   for (int i = 0; i < PVR_DIAG_XFER_REASON_COUNT; i++) {
      CHECK(atomic_load_explicit(&g_diag.xfer_rsn_count[i],
                                 memory_order_relaxed) == 0U);
   }
   CHECK(atomic_load_explicit(&g_diag.max_tess_ovf_patches,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.max_tess_ovf_lvl,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.max_tess_ovf_tot_v,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.max_tess_ovf_tot_i,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_ovf_reg_draws,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_mask,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_last,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_mask,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_last,
                              memory_order_relaxed) == 0U);

   /* Multi-slice polling wait emits one logical sample with full elapsed ms,
    * max_op_ms, and slow_op_count, while direct waits outside stay metered. */
   {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INDIRECT);
      struct pvr_diag_op_token outer = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
      CHECK(outer.active == 1U);
      for (int s = 0; s < 3; s++) {
         PVR_DIAG_SUPPRESS_FENCE_WAIT_SCOPE();
         CHECK(g_diag_suppress_fence_wait_depth == 1U);
         struct pvr_diag_op_token inner = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
         CHECK(inner.active == 0U);
         {
            PVR_DIAG_SUPPRESS_FENCE_WAIT_SCOPE();
            CHECK(g_diag_suppress_fence_wait_depth == 2U);
            struct pvr_diag_op_token nested = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
            CHECK(nested.active == 0U);
         }
         CHECK(g_diag_suppress_fence_wait_depth == 1U);
         PVR_DIAG_OP_END(inner);
      }
      CHECK(g_diag_suppress_fence_wait_depth == 0U);
      outer.start_ns -= 110ULL * 1000000ULL;
      PVR_DIAG_OP_END(outer);
   }
   CHECK(atomic_load_explicit(&g_diag.fence_wait_count,
                              memory_order_relaxed) == 1U);
   CHECK(atomic_load_explicit(&g_diag.wait_reason_count[PVR_DIAG_WAIT_INDIRECT],
                              memory_order_relaxed) == 1U);
   CHECK(atomic_load_explicit(&g_diag.max_op_ms,
                              memory_order_relaxed) >= 110U);
   CHECK(atomic_load_explicit(&g_diag.slow_op_count,
                              memory_order_relaxed) == 1U);
   /* Direct wait after scope exit is metered normally. */
   record_wait_with_ms(2ULL);
   CHECK(atomic_load_explicit(&g_diag.fence_wait_count,
                              memory_order_relaxed) == 2U);
   CHECK(atomic_load_explicit(&g_diag.wait_reason_count[PVR_DIAG_WAIT_APP],
                              memory_order_relaxed) == 1U);

   /* Mid-submit internal RT slot stall pattern: WAIT_INTERNAL with suppressed
    * inner vk_sync_wait bills wait.int, never wait.app, and restores APP. */
   {
      PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INTERNAL);
      struct pvr_diag_op_token outer = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
      CHECK(outer.active == 1U);
      {
         PVR_DIAG_SUPPRESS_FENCE_WAIT_SCOPE();
         struct pvr_diag_op_token inner = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
         CHECK(inner.active == 0U);
         PVR_DIAG_OP_END(inner);
      }
      outer.start_ns -= 5ULL * 1000000ULL;
      PVR_DIAG_OP_END(outer);
   }
   CHECK(g_diag_wait_reason == PVR_DIAG_WAIT_APP);
   CHECK(atomic_load_explicit(&g_diag.wait_reason_count[PVR_DIAG_WAIT_INTERNAL],
                              memory_order_relaxed) == 1U);
   CHECK(atomic_load_explicit(&g_diag.wait_reason_ns[PVR_DIAG_WAIT_INTERNAL],
                              memory_order_relaxed) >= 5ULL * 1000000ULL);
   CHECK(atomic_load_explicit(&g_diag.wait_reason_count[PVR_DIAG_WAIT_APP],
                              memory_order_relaxed) == 1U);

   /* compile_stall: omitted when oldest op is not compile or age < 2000 ms,
    * emitted with exact fields when oldest op is compile and age >= 2000 ms,
    * emits sub and optional vs_hash/vs_words when paired, resets sub on phase
    * transitions while preserving aux across phase transitions, and clears
    * cleanly on compile_end / reset.
    */
   pvr_diag_reset_counters();
   {
      _Atomic uint32_t *phase_ptr = NULL;
      _Atomic uint32_t *iter_ptr = NULL;
      _Atomic uint32_t *substep_ptr = NULL;
      PVR_DIAG_COMPILE_DIAG_PTRS(&phase_ptr, &iter_ptr);
      PVR_DIAG_COMPILE_SUBSTEP_PTR(&substep_ptr);
      CHECK(phase_ptr == &g_diag.compile_phase);
      CHECK(iter_ptr == &g_diag.compile_iter);
      CHECK(substep_ptr == &g_diag.compile_substep);

      struct pvr_diag_op_token ctok = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_COMPILE);
      CHECK(ctok.active == 1U && ctok.slot >= 0);
      PVR_DIAG_COMPILE_BEGIN(PVR_DIAG_STAGE_COMP, 0xdeadbeefU, 1234U);
      CHECK(atomic_load_explicit(&g_diag.compile_substep,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_aux_hash,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_aux_words,
                                 memory_order_relaxed) == 0U);
      atomic_store_explicit(phase_ptr, 13U /* pco_ra */, memory_order_relaxed);
      atomic_store_explicit(iter_ptr, 42U, memory_order_relaxed);
      atomic_store_explicit(substep_ptr, 7U, memory_order_relaxed);

      const uint64_t start_ns =
         atomic_load_explicit(&g_diag.inflight[ctok.slot].start_ns,
                              memory_order_relaxed);

      /* Age 1999 ms (< 2000 ms): compile_stall MUST be omitted. */
      n = pvr_diag_format_sample(line, sizeof(line),
                                 start_ns + 1999ULL * 1000000ULL);
      CHECK(n > 0 && n < PVR_DIAG_LINE_MAX);
      CHECK(strstr(line, "\"oldest_op_type\":\"compile\"") != NULL);
      CHECK(strstr(line, "\"oldest_op_age_ms\":1999") != NULL);
      CHECK(strstr(line, "compile_stall") == NULL);

      /* Age 2000 ms (>= 2000 ms): emits sub, omits vs_hash/vs_words when zero. */
      n = pvr_diag_format_sample(line, sizeof(line),
                                 start_ns + 2000ULL * 1000000ULL);
      CHECK(n > 0 && n < PVR_DIAG_LINE_MAX);
      CHECK(strstr(line,
                   "\"compile_stall\":{\"stage\":\"comp\","
                   "\"phase\":\"pco_ra\",\"hash\":\"deadbeef\","
                   "\"spv_words\":1234,\"iter\":42,\"sub\":7}}") != NULL);
      CHECK(strstr(line, "vs_hash") == NULL);
      CHECK(strstr(line, "vs_words") == NULL);

      /* Link pair: set FS primary + VS aux; phase change resets sub but keeps aux. */
      PVR_DIAG_COMPILE_STAGE(PVR_DIAG_STAGE_FRAG, 0xd8fd084dU, 3320U);
      PVR_DIAG_COMPILE_AUX(0x1122aabbU, 987U);
      PVR_DIAG_COMPILE_PHASE(5U /* nir_link */);
      CHECK(atomic_load_explicit(&g_diag.compile_substep,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_iter,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_aux_hash,
                                 memory_order_relaxed) == 0x1122aabbU);
      CHECK(atomic_load_explicit(&g_diag.compile_aux_words,
                                 memory_order_relaxed) == 987U);
      PVR_DIAG_COMPILE_SUBSTEP(12U);
      n = pvr_diag_format_sample(line, sizeof(line),
                                 start_ns + 2500ULL * 1000000ULL);
      CHECK(n > 0 && n < PVR_DIAG_LINE_MAX);
      CHECK(strstr(line,
                   "\"compile_stall\":{\"stage\":\"frag\","
                   "\"phase\":\"nir_link\",\"hash\":\"d8fd084d\","
                   "\"spv_words\":3320,\"iter\":0,\"sub\":12,"
                   "\"vs_hash\":\"1122aabb\",\"vs_words\":987}}") != NULL);

      /* Only aux_words non-zero (hash==0) still emits pair. */
      PVR_DIAG_COMPILE_AUX(0U, 456U);
      n = pvr_diag_format_sample(line, sizeof(line),
                                 start_ns + 2600ULL * 1000000ULL);
      CHECK(n > 0 && n < PVR_DIAG_LINE_MAX);
      CHECK(strstr(line, "\"vs_hash\":\"00000000\",\"vs_words\":456}}") != NULL);

      /* Clearing aux omits vs_hash/vs_words again. */
      PVR_DIAG_COMPILE_AUX(0U, 0U);
      n = pvr_diag_format_sample(line, sizeof(line),
                                 start_ns + 2700ULL * 1000000ULL);
      CHECK(n > 0 && n < PVR_DIAG_LINE_MAX);
      CHECK(strstr(line, "vs_hash") == NULL);

      /* compile_begin resets sub and aux to zero. */
      PVR_DIAG_COMPILE_AUX(0xaabbccddU, 123U);
      PVR_DIAG_COMPILE_SUBSTEP(19U);
      /* Overlapping second compile end must NOT clear first active compile. */
      PVR_DIAG_COMPILE_BEGIN(PVR_DIAG_STAGE_FRAG, 0x11223344U, 55U);
      CHECK(atomic_load_explicit(&g_diag.compile_substep,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_aux_hash,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_aux_words,
                                 memory_order_relaxed) == 0U);
      PVR_DIAG_COMPILE_AUX(0x55667788U, 321U);
      PVR_DIAG_COMPILE_SUBSTEP(23U);
      PVR_DIAG_COMPILE_END();
      CHECK(atomic_load_explicit(&g_diag.compile_depth,
                                 memory_order_relaxed) == 1U);

      /* Final compile_end clears all compile_stall atomics. */
      PVR_DIAG_COMPILE_END();
      PVR_DIAG_OP_END(ctok);
      CHECK(atomic_load_explicit(&g_diag.compile_depth,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_stage,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_phase,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_hash,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_spv_words,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_iter,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_substep,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_aux_hash,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_aux_words,
                                 memory_order_relaxed) == 0U);

      /* Non-compile op with age >= 2000 ms MUST NOT emit compile_stall. */
      struct pvr_diag_op_token ftok = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_FENCE_WAIT);
      const uint64_t fstart_ns =
         atomic_load_explicit(&g_diag.inflight[ftok.slot].start_ns,
                              memory_order_relaxed);
      n = pvr_diag_format_sample(line, sizeof(line),
                                 fstart_ns + 5000ULL * 1000000ULL);
      CHECK(n > 0 && n < PVR_DIAG_LINE_MAX);
      CHECK(strstr(line, "compile_stall") == NULL);
      PVR_DIAG_OP_END(ftok);
   }

   /* Regression: realistic large 64-bit counters + compile_stall link pair
    * exceed Android liblog's 1023-byte __android_log_print truncation limit
    * and must stay intact inside PVR_DIAG_LINE_MAX (emitted via
    * __android_log_write on Android). */
   pvr_diag_reset_counters();
   {
      atomic_store_explicit(&g_diag.compile_count, 123456789ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.compile_ns, 987654321012ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.fence_wait_count, 234567890ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.fence_wait_ns, 876543210987ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.submit_count, 345678901ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.present_count, 456789012ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.alloc_requested_bytes, 123456789012ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.bptc_transcode_count, 567890123ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.bptc_transcode_ns, 765432109876ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.slow_op_count, 678901234ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.max_op_ms, 789012345ULL,
                            memory_order_relaxed);
      for (int i = 0; i < PVR_DIAG_WAIT_REASON_COUNT; i++) {
         atomic_store_explicit(&g_diag.wait_reason_count[i],
                               1000000000ULL + (uint64_t)i,
                               memory_order_relaxed);
         atomic_store_explicit(&g_diag.wait_reason_ns[i],
                               123456789012345ULL + (uint64_t)i,
                               memory_order_relaxed);
      }
      for (int i = 0; i < PVR_DIAG_SUB_COUNT; i++) {
         atomic_store_explicit(&g_diag.sub_cmd_count[i],
                               2000000000ULL + (uint64_t)i,
                               memory_order_relaxed);
      }
      for (int i = 0; i < PVR_DIAG_IND_REASON_COUNT; i++) {
         atomic_store_explicit(&g_diag.ind_rsn_count[i],
                               3000000000ULL + (uint64_t)i,
                               memory_order_relaxed);
      }
      for (int i = 0; i < PVR_DIAG_XFER_REASON_COUNT; i++) {
         atomic_store_explicit(&g_diag.xfer_rsn_count[i],
                               9000000000ULL + (uint64_t)i,
                               memory_order_relaxed);
      }
      atomic_store_explicit(&g_diag.max_tess_ovf_patches, 4000000000ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.max_tess_ovf_lvl, 5000000000ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.max_tess_ovf_tot_v, 6000000000ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.max_tess_ovf_tot_i, 7000000000ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.tess_ovf_reg_draws, 8000000000ULL,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.spec_rej_mask, 0xffffffffU,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.spec_rej_last, 0x80002001U,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.b2i_rej_mask, 0x07ffffffU,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.b2i_rej_last, 0x00002020U,
                            memory_order_relaxed);
      g_diag.seq = 123456789ULL;

      _Atomic uint32_t *phase_ptr = NULL;
      _Atomic uint32_t *iter_ptr = NULL;
      PVR_DIAG_COMPILE_DIAG_PTRS(&phase_ptr, &iter_ptr);
      CHECK(phase_ptr != NULL && iter_ptr != NULL);

      struct pvr_diag_op_token ctok = PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_COMPILE);
      CHECK(ctok.active == 1U && ctok.slot >= 0);
      PVR_DIAG_COMPILE_BEGIN(PVR_DIAG_STAGE_FRAG, 0x00db9af7U, 3320U);
      PVR_DIAG_COMPILE_AUX(0x1122aabbU, 987U);
      PVR_DIAG_COMPILE_PHASE(5U /* nir_link */);
      atomic_store_explicit(iter_ptr, 42U, memory_order_relaxed);
      PVR_DIAG_COMPILE_SUBSTEP(12U);

      const uint64_t start_ns =
         atomic_load_explicit(&g_diag.inflight[ctok.slot].start_ns,
                              memory_order_relaxed);
      n = pvr_diag_format_sample(line, sizeof(line),
                                 start_ns + 2500ULL * 1000000ULL);
      CHECK(n > 1024 && n < PVR_DIAG_LINE_MAX);
      CHECK(strcmp(line + n - 2, "}}") == 0);
      CHECK(strstr(line, "\"stage\":\"frag\"") != NULL);
      CHECK(strstr(line, "\"phase\":\"nir_link\"") != NULL);
      CHECK(strstr(line, "\"sub\":") != NULL);
      CHECK(strstr(line, "\"iter\":") != NULL);
      CHECK(strstr(line, "\"vs_hash\":") != NULL);
      CHECK(strstr(line, "\"vs_words\":") != NULL);
      CHECK(strstr(line,
                   "\"compile_stall\":{\"stage\":\"frag\","
                   "\"phase\":\"nir_link\",\"hash\":\"00db9af7\","
                   "\"spv_words\":3320,\"iter\":42,\"sub\":12,"
                   "\"vs_hash\":\"1122aabb\",\"vs_words\":987}}") != NULL);
      printf("over_1024_compile_stall_len=%d\n", n);

      PVR_DIAG_COMPILE_END();
      PVR_DIAG_OP_END(ctok);
   }

   /* Disabled path leaves compile_stall untouched and returns NULL ptrs. */
   atomic_store_explicit(&g_diag.enabled, false, memory_order_release);
   atomic_store_explicit(&g_diag.epoch, 0U, memory_order_release);
   {
      _Atomic uint32_t *phase_ptr = (void *)1;
      _Atomic uint32_t *iter_ptr = (void *)1;
      _Atomic uint32_t *substep_ptr = (void *)1;
      PVR_DIAG_COMPILE_DIAG_PTRS(&phase_ptr, &iter_ptr);
      PVR_DIAG_COMPILE_SUBSTEP_PTR(&substep_ptr);
      CHECK(phase_ptr == NULL && iter_ptr == NULL && substep_ptr == NULL);
      PVR_DIAG_COMPILE_BEGIN(PVR_DIAG_STAGE_VERT, 0xabcdef01U, 77U);
      PVR_DIAG_COMPILE_STAGE(PVR_DIAG_STAGE_FRAG, 0x22334455U, 88U);
      PVR_DIAG_COMPILE_AUX(0x99887766U, 99U);
      PVR_DIAG_COMPILE_PHASE(3U);
      PVR_DIAG_COMPILE_SUBSTEP(14U);
      PVR_DIAG_COMPILE_END();
      CHECK(atomic_load_explicit(&g_diag.compile_stage,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_hash,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_substep,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_aux_hash,
                                 memory_order_relaxed) == 0U);
      CHECK(atomic_load_explicit(&g_diag.compile_aux_words,
                                 memory_order_relaxed) == 0U);
   }

   printf("pvr_volcanic_diag_telemetry_test: PASS\n");
   return 0;
}
