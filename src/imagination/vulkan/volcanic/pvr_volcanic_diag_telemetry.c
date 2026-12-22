/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 *
 * Independent, process-wide, reference-counted diagnostic telemetry reporter
 * for the PowerVR Volcanic Vulkan ICD.
 *
 * Opt-in (off by default even when compiled in):
 *   1. Android system property "debug.freepvr.telemetry" == "1" (primary)
 *   2. Environment variable "FREEPVR_DIAG_TELEMETRY" == "1" (fallback)
 *
 * Emits compact (<= 3 KB) schema v1 single-line JSON at ~1 Hz over Android
 * liblog under the "FreePVRStats" tag. Holds no driver locks and makes no
 * Vulkan calls from the reporter thread.
 */

#include "pvr_volcanic_diag_telemetry.h"

#include <inttypes.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "c11/threads.h"
#include "util/cnd_monotonic.h"
#include "util/macros.h"
#include "util/timespec.h"
#include "util/u_thread.h"

#ifdef __ANDROID__
#include <android/log.h>
#include <sys/system_properties.h>
#endif

#define PVR_DIAG_LOG_TAG        "FreePVRStats"
#define PVR_DIAG_SCHEMA_VERSION 1
#define PVR_DIAG_MAX_INFLIGHT   64
#define PVR_DIAG_SLOT_RESERVED  0xffU
#define PVR_DIAG_INTERVAL_NS    1000000000ULL
#define PVR_DIAG_SLOW_OP_MS       100ULL
#define PVR_DIAG_COMPILE_STALL_MS 2000ULL
#define PVR_DIAG_LINE_MAX         3072

struct pvr_diag_inflight_slot {
   _Atomic uint8_t state;
   _Atomic uint64_t start_ns;
};

struct pvr_diag_state {
   mtx_t lifecycle_mtx;
   uint32_t ref_count;

   mtx_t sleep_mtx;
   struct u_cnd_monotonic sleep_cnd;
   bool stop;
   bool thread_running;
   thrd_t thread;

   _Atomic bool enabled;
   _Atomic uint64_t epoch;
   uint64_t epoch_salt;
   uint64_t seq;

   _Atomic uint64_t compile_count;
   _Atomic uint64_t compile_ns;
   _Atomic uint64_t fence_wait_count;
   _Atomic uint64_t fence_wait_ns;
   _Atomic uint64_t submit_count;
   _Atomic uint64_t present_count;
   _Atomic uint64_t alloc_requested_bytes;
   _Atomic uint64_t bptc_transcode_count;
   _Atomic uint64_t bptc_transcode_ns;

   _Atomic uint64_t slow_op_count;
   _Atomic uint64_t max_op_ms;

   _Atomic uint64_t wait_reason_count[PVR_DIAG_WAIT_REASON_COUNT];
   _Atomic uint64_t wait_reason_ns[PVR_DIAG_WAIT_REASON_COUNT];
   _Atomic uint64_t sub_cmd_count[PVR_DIAG_SUB_COUNT];
   _Atomic uint64_t ind_rsn_count[PVR_DIAG_IND_REASON_COUNT];
   _Atomic uint64_t xfer_rsn_count[PVR_DIAG_XFER_REASON_COUNT];
   _Atomic uint64_t max_tess_ovf_patches;
   _Atomic uint64_t max_tess_ovf_lvl;
   _Atomic uint64_t max_tess_ovf_tot_v;
   _Atomic uint64_t max_tess_ovf_tot_i;
   _Atomic uint64_t tess_ovf_reg_draws;
   _Atomic uint64_t spec_rej_mask;
   _Atomic uint64_t spec_rej_last;
   _Atomic uint64_t b2i_rej_mask;
   _Atomic uint64_t b2i_rej_last;

   _Atomic uint32_t compile_depth;
   _Atomic uint32_t compile_stage;
   _Atomic uint32_t compile_phase;
   _Atomic uint32_t compile_hash;
   _Atomic uint32_t compile_spv_words;
   _Atomic uint32_t compile_iter;
   _Atomic uint32_t compile_substep;
   _Atomic uint32_t compile_aux_hash;
   _Atomic uint32_t compile_aux_words;

   struct pvr_diag_inflight_slot inflight[PVR_DIAG_MAX_INFLIGHT];
};

static once_flag g_diag_once = ONCE_FLAG_INIT;
static struct pvr_diag_state g_diag;
static _Thread_local uint8_t g_diag_wait_reason = PVR_DIAG_WAIT_APP;
static _Thread_local uint32_t g_diag_suppress_fence_wait_depth = 0U;

static void pvr_diag_init_once(void)
{
   mtx_init(&g_diag.lifecycle_mtx, mtx_plain);
   mtx_init(&g_diag.sleep_mtx, mtx_plain);
   u_cnd_monotonic_init(&g_diag.sleep_cnd);
}

static inline uint64_t pvr_diag_mono_ns(void)
{
   struct timespec ts = { 0 };
   if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
      return 0U;
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t pvr_diag_splitmix64(uint64_t x)
{
   x += 0x9e3779b97f4a7c15ULL;
   x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
   x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
   return x ^ (x >> 31);
}

static uint64_t pvr_diag_generate_epoch(uint64_t salt)
{
   struct timespec rt = { 0 };
   clock_gettime(CLOCK_REALTIME, &rt);
   uint64_t rt_ns = (uint64_t)rt.tv_sec * 1000000000ULL + (uint64_t)rt.tv_nsec;
   uint64_t mono_ns = pvr_diag_mono_ns();
   uint64_t pid = (uint64_t)(uint32_t)getpid();
   uint64_t mixed = pvr_diag_splitmix64(mono_ns ^ (pid << 32));
   mixed = pvr_diag_splitmix64(mixed ^ rt_ns);
   mixed = pvr_diag_splitmix64(mixed ^ salt);
   return mixed != 0U ? mixed : 1U;
}

static bool pvr_diag_read_opt_in(void)
{
#ifdef __ANDROID__
   char prop[PROP_VALUE_MAX] = { 0 };
   if (__system_property_get("debug.freepvr.telemetry", prop) > 0 &&
       strcmp(prop, "1") == 0) {
      return true;
   }
#endif
   const char *env = getenv("FREEPVR_DIAG_TELEMETRY");
   if (env && strcmp(env, "1") == 0)
      return true;
   return false;
}

static void pvr_diag_atomic_max_u64(_Atomic uint64_t *dst, uint64_t val)
{
   uint64_t cur = atomic_load_explicit(dst, memory_order_relaxed);
   while (val > cur) {
      if (atomic_compare_exchange_weak_explicit(dst, &cur, val,
                                                memory_order_relaxed,
                                                memory_order_relaxed)) {
         break;
      }
   }
}

static const char *pvr_diag_compile_stage_name(uint32_t stage)
{
   switch (stage) {
   case PVR_DIAG_STAGE_VERT:
      return "vert";
   case PVR_DIAG_STAGE_TESC:
      return "tesc";
   case PVR_DIAG_STAGE_TESE:
      return "tese";
   case PVR_DIAG_STAGE_GEOM:
      return "geom";
   case PVR_DIAG_STAGE_FRAG:
      return "frag";
   case PVR_DIAG_STAGE_COMP:
      return "comp";
   default:
      return "none";
   }
}

static const char *pvr_diag_compile_phase_name(uint32_t phase)
{
   static const char *const names[] = {
      "none",
      "spirv_to_nir",
      "nir_preprocess",
      "nir_opt",
      "nir_lower",
      "nir_link",
      "nir_postprocess",
      "pco_trans_nir",
      "pco_opt",
      "pco_dce",
      "pco_bool",
      "pco_cf",
      "pco_sched",
      "pco_ra",
      "pco_legalize",
      "pco_encode",
   };
   if (phase < ARRAY_SIZE(names))
      return names[phase];
   return "unknown";
}

static const char *pvr_diag_op_name(uint8_t type)
{
   switch (type) {
   case PVR_DIAG_OP_COMPILE:
      return "compile";
   case PVR_DIAG_OP_FENCE_WAIT:
      return "fence_wait";
   case PVR_DIAG_OP_SUBMIT:
      return "submit";
   case PVR_DIAG_OP_BPTC_TRANSCODE:
      return "bptc_transcode";
   default:
      return NULL;
   }
}

static void pvr_diag_reset_counters(void)
{
   atomic_store_explicit(&g_diag.compile_count, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_ns, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.fence_wait_count, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.fence_wait_ns, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.submit_count, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.present_count, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.alloc_requested_bytes, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.bptc_transcode_count, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.bptc_transcode_ns, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.slow_op_count, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.max_op_ms, 0U, memory_order_relaxed);

   for (int i = 0; i < PVR_DIAG_WAIT_REASON_COUNT; i++) {
      atomic_store_explicit(&g_diag.wait_reason_count[i], 0U,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.wait_reason_ns[i], 0U,
                            memory_order_relaxed);
   }
   for (int i = 0; i < PVR_DIAG_SUB_COUNT; i++) {
      atomic_store_explicit(&g_diag.sub_cmd_count[i], 0U,
                            memory_order_relaxed);
   }
   for (int i = 0; i < PVR_DIAG_IND_REASON_COUNT; i++) {
      atomic_store_explicit(&g_diag.ind_rsn_count[i], 0U,
                            memory_order_relaxed);
   }
   for (int i = 0; i < PVR_DIAG_XFER_REASON_COUNT; i++) {
      atomic_store_explicit(&g_diag.xfer_rsn_count[i], 0U,
                            memory_order_relaxed);
   }
   atomic_store_explicit(&g_diag.max_tess_ovf_patches, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.max_tess_ovf_lvl, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.max_tess_ovf_tot_v, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.max_tess_ovf_tot_i, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_ovf_reg_draws, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.spec_rej_mask, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.spec_rej_last, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.b2i_rej_mask, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.b2i_rej_last, 0U,
                         memory_order_relaxed);

   atomic_store_explicit(&g_diag.compile_depth, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_stage, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_phase, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_hash, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_spv_words, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_iter, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_substep, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_aux_hash, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_aux_words, 0U, memory_order_relaxed);

   for (int i = 0; i < PVR_DIAG_MAX_INFLIGHT; i++) {
      atomic_store_explicit(&g_diag.inflight[i].start_ns, 0U,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.inflight[i].state, PVR_DIAG_OP_NONE,
                            memory_order_release);
   }
   g_diag.seq = 0U;
}

static int pvr_diag_format_sample(char *line, size_t line_size, uint64_t now_ns)
{
   const uint64_t epoch = atomic_load_explicit(&g_diag.epoch,
                                               memory_order_acquire);
   if (epoch == 0U || line_size == 0U)
      return 0;

   const uint64_t seq = ++g_diag.seq;
   const uint64_t compile_count =
      atomic_load_explicit(&g_diag.compile_count, memory_order_relaxed);
   const uint64_t compile_ns =
      atomic_load_explicit(&g_diag.compile_ns, memory_order_relaxed);
   const uint64_t fence_wait_count =
      atomic_load_explicit(&g_diag.fence_wait_count, memory_order_relaxed);
   const uint64_t fence_wait_ns =
      atomic_load_explicit(&g_diag.fence_wait_ns, memory_order_relaxed);
   const uint64_t submit_count =
      atomic_load_explicit(&g_diag.submit_count, memory_order_relaxed);
   const uint64_t present_count =
      atomic_load_explicit(&g_diag.present_count, memory_order_relaxed);
   const uint64_t alloc_requested_bytes =
      atomic_load_explicit(&g_diag.alloc_requested_bytes, memory_order_relaxed);
   const uint64_t bptc_transcode_count =
      atomic_load_explicit(&g_diag.bptc_transcode_count, memory_order_relaxed);
   const uint64_t bptc_transcode_ns =
      atomic_load_explicit(&g_diag.bptc_transcode_ns, memory_order_relaxed);
   const uint64_t slow_op_count =
      atomic_load_explicit(&g_diag.slow_op_count, memory_order_relaxed);
   const uint64_t max_op_ms =
      atomic_load_explicit(&g_diag.max_op_ms, memory_order_relaxed);

   uint64_t wait_cnt[PVR_DIAG_WAIT_REASON_COUNT];
   uint64_t wait_ms[PVR_DIAG_WAIT_REASON_COUNT];
   for (int i = 0; i < PVR_DIAG_WAIT_REASON_COUNT; i++) {
      wait_cnt[i] = atomic_load_explicit(&g_diag.wait_reason_count[i],
                                         memory_order_relaxed);
      wait_ms[i] = atomic_load_explicit(&g_diag.wait_reason_ns[i],
                                        memory_order_relaxed) / 1000000ULL;
   }

   uint64_t sub_cnt[PVR_DIAG_SUB_COUNT];
   for (int i = 0; i < PVR_DIAG_SUB_COUNT; i++) {
      sub_cnt[i] = atomic_load_explicit(&g_diag.sub_cmd_count[i],
                                        memory_order_relaxed);
   }

   uint64_t ind_rsn[PVR_DIAG_IND_REASON_COUNT];
   for (int i = 0; i < PVR_DIAG_IND_REASON_COUNT; i++) {
      ind_rsn[i] = atomic_load_explicit(&g_diag.ind_rsn_count[i],
                                        memory_order_relaxed);
   }
   uint64_t xfer_rsn[PVR_DIAG_XFER_REASON_COUNT];
   for (int i = 0; i < PVR_DIAG_XFER_REASON_COUNT; i++) {
      xfer_rsn[i] = atomic_load_explicit(&g_diag.xfer_rsn_count[i],
                                         memory_order_relaxed);
   }
   const uint64_t max_tess_ovf_patches =
      atomic_load_explicit(&g_diag.max_tess_ovf_patches, memory_order_relaxed);
   const uint64_t max_tess_ovf_lvl =
      atomic_load_explicit(&g_diag.max_tess_ovf_lvl, memory_order_relaxed);
   const uint64_t max_tess_ovf_tot_v =
      atomic_load_explicit(&g_diag.max_tess_ovf_tot_v, memory_order_relaxed);
   const uint64_t max_tess_ovf_tot_i =
      atomic_load_explicit(&g_diag.max_tess_ovf_tot_i, memory_order_relaxed);
   const uint64_t tess_ovf_reg_draws =
      atomic_load_explicit(&g_diag.tess_ovf_reg_draws, memory_order_relaxed);
   const uint64_t spec_rej_mask =
      atomic_load_explicit(&g_diag.spec_rej_mask, memory_order_relaxed);
   const uint64_t spec_rej_last =
      atomic_load_explicit(&g_diag.spec_rej_last, memory_order_relaxed);
   const uint64_t b2i_rej_mask =
      atomic_load_explicit(&g_diag.b2i_rej_mask, memory_order_relaxed);
   const uint64_t b2i_rej_last =
      atomic_load_explicit(&g_diag.b2i_rej_last, memory_order_relaxed);

   uint32_t inflight_count = 0U;
   uint8_t oldest_type = PVR_DIAG_OP_NONE;
   uint64_t oldest_start_ns = UINT64_MAX;

   for (int i = 0; i < PVR_DIAG_MAX_INFLIGHT; i++) {
      const uint8_t st =
         atomic_load_explicit(&g_diag.inflight[i].state, memory_order_acquire);
      if (st == PVR_DIAG_OP_NONE || st == PVR_DIAG_SLOT_RESERVED)
         continue;
      const uint64_t start_ns =
         atomic_load_explicit(&g_diag.inflight[i].start_ns,
                              memory_order_relaxed);
      inflight_count++;
      if (start_ns != 0U && start_ns < oldest_start_ns) {
         oldest_start_ns = start_ns;
         oldest_type = st;
      }
   }

   uint64_t oldest_op_age_ms = 0U;
   if (inflight_count > 0U && oldest_start_ns != UINT64_MAX &&
       now_ns > oldest_start_ns) {
      oldest_op_age_ms = (now_ns - oldest_start_ns) / 1000000ULL;
   }

   const char *oldest_name =
      inflight_count > 0U ? pvr_diag_op_name(oldest_type) : NULL;
   char oldest_json[32];
   if (oldest_name) {
      snprintf(oldest_json, sizeof(oldest_json), "\"%s\"", oldest_name);
   } else {
      strcpy(oldest_json, "null");
   }

   const bool emit_compile_stall =
      inflight_count > 0U && oldest_type == PVR_DIAG_OP_COMPILE &&
      oldest_op_age_ms >= PVR_DIAG_COMPILE_STALL_MS;
   char compile_stall_json[256];
   if (emit_compile_stall) {
      const uint32_t c_stage =
         atomic_load_explicit(&g_diag.compile_stage, memory_order_relaxed);
      const uint32_t c_phase =
         atomic_load_explicit(&g_diag.compile_phase, memory_order_relaxed);
      const uint32_t c_hash =
         atomic_load_explicit(&g_diag.compile_hash, memory_order_relaxed);
      const uint32_t c_words =
         atomic_load_explicit(&g_diag.compile_spv_words, memory_order_relaxed);
      const uint32_t c_iter =
         atomic_load_explicit(&g_diag.compile_iter, memory_order_relaxed);
      const uint32_t c_sub =
         atomic_load_explicit(&g_diag.compile_substep, memory_order_relaxed);
      const uint32_t c_aux_hash =
         atomic_load_explicit(&g_diag.compile_aux_hash, memory_order_relaxed);
      const uint32_t c_aux_words =
         atomic_load_explicit(&g_diag.compile_aux_words, memory_order_relaxed);
      char aux_json[64];
      if (c_aux_hash != 0U || c_aux_words != 0U) {
         snprintf(aux_json, sizeof(aux_json),
                  ",\"vs_hash\":\"%08x\",\"vs_words\":%u",
                  c_aux_hash, c_aux_words);
      } else {
         aux_json[0] = '\0';
      }
      snprintf(compile_stall_json, sizeof(compile_stall_json),
               ",\"compile_stall\":{\"stage\":\"%s\",\"phase\":\"%s\","
               "\"hash\":\"%08x\",\"spv_words\":%u,\"iter\":%u,\"sub\":%u%s}",
               pvr_diag_compile_stage_name(c_stage),
               pvr_diag_compile_phase_name(c_phase),
               c_hash, c_words, c_iter, c_sub, aux_json);
   } else {
      compile_stall_json[0] = '\0';
   }

   int n = snprintf(
      line, line_size,
      "{\"v\":%d,\"seq\":%" PRIu64 ",\"pid\":%d,"
      "\"counter_epoch\":\"%016" PRIx64 "\","
      "\"reporter_scope\":\"process\",\"device_id\":null,"
      "\"mono_ns\":%" PRIu64 ","
      "\"compile_count\":%" PRIu64 ",\"compile_ns\":%" PRIu64 ","
      "\"fence_wait_count\":%" PRIu64 ",\"fence_wait_ns\":%" PRIu64 ","
      "\"submit_count\":%" PRIu64 ",\"present_count\":%" PRIu64 ","
      "\"alloc_requested_bytes\":%" PRIu64 ","
      "\"bptc_transcode_count\":%" PRIu64 ",\"bptc_transcode_ns\":%" PRIu64 ","
      "\"inflight_count\":%" PRIu32 ",\"oldest_op_type\":%s,"
      "\"oldest_op_age_ms\":%" PRIu64 ","
      "\"slow_op_count\":%" PRIu64 ",\"max_op_ms\":%" PRIu64 ","
      "\"wait_cnt\":{\"app\":%" PRIu64 ",\"xfer\":%" PRIu64 ",\"qry\":%" PRIu64
      ",\"ind\":%" PRIu64 ",\"tess\":%" PRIu64 ",\"ext\":%" PRIu64
      ",\"int\":%" PRIu64 "},"
      "\"wait_ms\":{\"app\":%" PRIu64 ",\"xfer\":%" PRIu64 ",\"qry\":%" PRIu64
      ",\"ind\":%" PRIu64 ",\"tess\":%" PRIu64 ",\"ext\":%" PRIu64
      ",\"int\":%" PRIu64 "},"
      "\"sub_cnt\":{\"gfx\":%" PRIu64 ",\"comp\":%" PRIu64 ",\"xfer\":%" PRIu64
      ",\"qry\":%" PRIu64 ",\"ind\":%" PRIu64 "},"
      "\"ind_rsn\":{\"tess_ovf\":%" PRIu64 ",\"tess_other\":%" PRIu64
      ",\"gs\":%" PRIu64 ",\"xfb\":%" PRIu64 ",\"base\":%" PRIu64
      ",\"barrier\":%" PRIu64 ",\"order\":%" PRIu64 ",\"other\":%" PRIu64
      ",\"max_tess_ovf_patches\":%" PRIu64 ",\"max_tess_ovf_lvl\":%" PRIu64
      ",\"max_tess_ovf_tot_v\":%" PRIu64 ",\"max_tess_ovf_tot_i\":%" PRIu64
      ",\"tess_ovf_reg_draws\":%" PRIu64
      ",\"w_args\":%" PRIu64 ",\"w_comp_gs\":%" PRIu64
      ",\"w_comp_tess\":%" PRIu64 ",\"w_tail\":%" PRIu64
      ",\"w_err\":%" PRIu64
      ",\"spec_rej_mask\":%" PRIu64 ",\"spec_rej_last\":%" PRIu64 "},"
      "\"xfer_rsn\":{\"cb\":%" PRIu64 ",\"ci\":%" PRIu64
      ",\"b2i\":%" PRIu64 ",\"i2b\":%" PRIu64 ",\"cc\":%" PRIu64
      ",\"cds\":%" PRIu64 ",\"fb\":%" PRIu64 ",\"ub\":%" PRIu64
      ",\"blt\":%" PRIu64 ",\"fbcdc_src\":%" PRIu64
      ",\"fbcdc_dst\":%" PRIu64
      ",\"b2i_rej_mask\":%" PRIu64 ",\"b2i_rej_last\":%" PRIu64 "}%s}",
      PVR_DIAG_SCHEMA_VERSION, seq, (int)getpid(), epoch, now_ns,
      compile_count, compile_ns,
      fence_wait_count, fence_wait_ns,
      submit_count, present_count,
      alloc_requested_bytes,
      bptc_transcode_count, bptc_transcode_ns,
      inflight_count, oldest_json,
      oldest_op_age_ms,
      slow_op_count, max_op_ms,
      wait_cnt[PVR_DIAG_WAIT_APP], wait_cnt[PVR_DIAG_WAIT_TRANSFER],
      wait_cnt[PVR_DIAG_WAIT_QUERY], wait_cnt[PVR_DIAG_WAIT_INDIRECT],
      wait_cnt[PVR_DIAG_WAIT_TESS], wait_cnt[PVR_DIAG_WAIT_EXT],
      wait_cnt[PVR_DIAG_WAIT_INTERNAL],
      wait_ms[PVR_DIAG_WAIT_APP], wait_ms[PVR_DIAG_WAIT_TRANSFER],
      wait_ms[PVR_DIAG_WAIT_QUERY], wait_ms[PVR_DIAG_WAIT_INDIRECT],
      wait_ms[PVR_DIAG_WAIT_TESS], wait_ms[PVR_DIAG_WAIT_EXT],
      wait_ms[PVR_DIAG_WAIT_INTERNAL],
      sub_cnt[PVR_DIAG_SUB_GFX], sub_cnt[PVR_DIAG_SUB_COMP],
      sub_cnt[PVR_DIAG_SUB_XFER], sub_cnt[PVR_DIAG_SUB_QUERY],
      sub_cnt[PVR_DIAG_SUB_INDIRECT],
      ind_rsn[PVR_DIAG_IND_TESS_OVF], ind_rsn[PVR_DIAG_IND_TESS_OTHER],
      ind_rsn[PVR_DIAG_IND_GS], ind_rsn[PVR_DIAG_IND_XFB],
      ind_rsn[PVR_DIAG_IND_BASE], ind_rsn[PVR_DIAG_IND_BARRIER],
      ind_rsn[PVR_DIAG_IND_ORDER], ind_rsn[PVR_DIAG_IND_OTHER],
      max_tess_ovf_patches, max_tess_ovf_lvl,
      max_tess_ovf_tot_v, max_tess_ovf_tot_i, tess_ovf_reg_draws,
      ind_rsn[PVR_DIAG_IND_W_ARGS], ind_rsn[PVR_DIAG_IND_W_COMP_GS],
      ind_rsn[PVR_DIAG_IND_W_COMP_TESS], ind_rsn[PVR_DIAG_IND_W_TAIL],
      ind_rsn[PVR_DIAG_IND_W_ERR],
      spec_rej_mask, spec_rej_last,
      xfer_rsn[PVR_DIAG_XFER_CB], xfer_rsn[PVR_DIAG_XFER_CI],
      xfer_rsn[PVR_DIAG_XFER_B2I], xfer_rsn[PVR_DIAG_XFER_I2B],
      xfer_rsn[PVR_DIAG_XFER_CC], xfer_rsn[PVR_DIAG_XFER_CDS],
      xfer_rsn[PVR_DIAG_XFER_FB], xfer_rsn[PVR_DIAG_XFER_UB],
      xfer_rsn[PVR_DIAG_XFER_BLT], xfer_rsn[PVR_DIAG_XFER_FBCDC_SRC],
      xfer_rsn[PVR_DIAG_XFER_FBCDC_DST],
      b2i_rej_mask, b2i_rej_last,
      compile_stall_json);

   if (n <= 0 || n >= (int)line_size)
      return 0;
   return n;
}

static void pvr_diag_emit_sample(void)
{
   char line[PVR_DIAG_LINE_MAX];
   int n = pvr_diag_format_sample(line, sizeof(line), pvr_diag_mono_ns());
   if (n <= 0)
      return;

#ifdef __ANDROID__
   __android_log_write(ANDROID_LOG_INFO, PVR_DIAG_LOG_TAG, line);
#endif
}

static int pvr_diag_reporter_main(void *arg)
{
   (void)arg;
   u_thread_setname("freepvr-stats");

   uint64_t next_ns = pvr_diag_mono_ns() + PVR_DIAG_INTERVAL_NS;

   for (;;) {
      struct timespec deadline;
      timespec_from_nsec(&deadline, next_ns);

      mtx_lock(&g_diag.sleep_mtx);
      while (!g_diag.stop) {
         int ret = u_cnd_monotonic_timedwait(&g_diag.sleep_cnd,
                                             &g_diag.sleep_mtx,
                                             &deadline);
         if (ret == thrd_timedout)
            break;
      }
      const bool should_stop = g_diag.stop;
      mtx_unlock(&g_diag.sleep_mtx);

      if (should_stop)
         break;

      pvr_diag_emit_sample();

      const uint64_t now_ns = pvr_diag_mono_ns();
      next_ns += PVR_DIAG_INTERVAL_NS;
      if (next_ns <= now_ns)
         next_ns = now_ns + PVR_DIAG_INTERVAL_NS;
   }

   return 0;
}

void pvr_volcanic_diag_telemetry_acquire(void)
{
   call_once(&g_diag_once, pvr_diag_init_once);

   mtx_lock(&g_diag.lifecycle_mtx);
   const uint32_t prev = g_diag.ref_count++;
   if (prev == 0U) {
      if (pvr_diag_read_opt_in()) {
         pvr_diag_reset_counters();
         g_diag.epoch_salt++;
         const uint64_t epoch = pvr_diag_generate_epoch(g_diag.epoch_salt);
         atomic_store_explicit(&g_diag.epoch, epoch, memory_order_release);

         mtx_lock(&g_diag.sleep_mtx);
         g_diag.stop = false;
         mtx_unlock(&g_diag.sleep_mtx);

         if (thrd_create(&g_diag.thread, pvr_diag_reporter_main, NULL) ==
             thrd_success) {
            g_diag.thread_running = true;
            atomic_store_explicit(&g_diag.enabled, true, memory_order_release);
         } else {
            g_diag.thread_running = false;
            atomic_store_explicit(&g_diag.epoch, 0U, memory_order_release);
            atomic_store_explicit(&g_diag.enabled, false, memory_order_release);
         }
      } else {
         atomic_store_explicit(&g_diag.epoch, 0U, memory_order_release);
         atomic_store_explicit(&g_diag.enabled, false, memory_order_release);
      }
   }
   mtx_unlock(&g_diag.lifecycle_mtx);
}

void pvr_volcanic_diag_telemetry_release(void)
{
   call_once(&g_diag_once, pvr_diag_init_once);

   mtx_lock(&g_diag.lifecycle_mtx);
   if (g_diag.ref_count == 0U) {
      mtx_unlock(&g_diag.lifecycle_mtx);
      return;
   }
   g_diag.ref_count--;
   if (g_diag.ref_count == 0U) {
      atomic_store_explicit(&g_diag.enabled, false, memory_order_release);
      if (g_diag.thread_running) {
         mtx_lock(&g_diag.sleep_mtx);
         g_diag.stop = true;
         u_cnd_monotonic_signal(&g_diag.sleep_cnd);
         mtx_unlock(&g_diag.sleep_mtx);

         thrd_join(g_diag.thread, NULL);
         g_diag.thread_running = false;
      }
      atomic_store_explicit(&g_diag.epoch, 0U, memory_order_release);
   }
   mtx_unlock(&g_diag.lifecycle_mtx);
}

bool pvr_volcanic_diag_telemetry_is_enabled(void)
{
   return atomic_load_explicit(&g_diag.enabled, memory_order_relaxed);
}

struct pvr_diag_op_token
pvr_volcanic_diag_telemetry_op_begin(enum pvr_diag_op_type type)
{
   if (type == PVR_DIAG_OP_FENCE_WAIT && g_diag_suppress_fence_wait_depth > 0U)
      return (struct pvr_diag_op_token){ 0 };

   const uint64_t now_ns = pvr_diag_mono_ns();
   uint8_t wait_reason = PVR_DIAG_WAIT_APP;
   if (type == PVR_DIAG_OP_FENCE_WAIT &&
       g_diag_wait_reason < PVR_DIAG_WAIT_REASON_COUNT) {
      wait_reason = g_diag_wait_reason;
   }
   struct pvr_diag_op_token tok = {
      .start_ns = now_ns,
      .slot = -1,
      .type = (uint8_t)type,
      .wait_reason = wait_reason,
      .active = 1U,
   };

   for (int i = 0; i < PVR_DIAG_MAX_INFLIGHT; i++) {
      uint8_t expected = PVR_DIAG_OP_NONE;
      if (atomic_compare_exchange_weak_explicit(&g_diag.inflight[i].state,
                                                &expected,
                                                PVR_DIAG_SLOT_RESERVED,
                                                memory_order_acquire,
                                                memory_order_relaxed)) {
         atomic_store_explicit(&g_diag.inflight[i].start_ns, now_ns,
                               memory_order_relaxed);
         atomic_store_explicit(&g_diag.inflight[i].state, (uint8_t)type,
                               memory_order_release);
         tok.slot = i;
         break;
      }
   }

   return tok;
}

void
pvr_volcanic_diag_telemetry_op_end(struct pvr_diag_op_token token)
{
   if (!token.active)
      return;

   if (token.slot >= 0 && token.slot < PVR_DIAG_MAX_INFLIGHT) {
      atomic_store_explicit(&g_diag.inflight[token.slot].start_ns, 0U,
                            memory_order_relaxed);
      atomic_store_explicit(&g_diag.inflight[token.slot].state,
                            PVR_DIAG_OP_NONE, memory_order_release);
   }

   const uint64_t now_ns = pvr_diag_mono_ns();
   const uint64_t dur_ns =
      (now_ns > token.start_ns) ? (now_ns - token.start_ns) : 0U;
   const uint64_t dur_ms = dur_ns / 1000000ULL;

   switch (token.type) {
   case PVR_DIAG_OP_COMPILE:
      atomic_fetch_add_explicit(&g_diag.compile_count, 1U,
                                memory_order_relaxed);
      atomic_fetch_add_explicit(&g_diag.compile_ns, dur_ns,
                                memory_order_relaxed);
      break;
   case PVR_DIAG_OP_FENCE_WAIT:
      atomic_fetch_add_explicit(&g_diag.fence_wait_count, 1U,
                                memory_order_relaxed);
      atomic_fetch_add_explicit(&g_diag.fence_wait_ns, dur_ns,
                                memory_order_relaxed);
      if (token.wait_reason < PVR_DIAG_WAIT_REASON_COUNT) {
         atomic_fetch_add_explicit(&g_diag.wait_reason_count[token.wait_reason],
                                   1U, memory_order_relaxed);
         atomic_fetch_add_explicit(&g_diag.wait_reason_ns[token.wait_reason],
                                   dur_ns, memory_order_relaxed);
      }
      break;
   case PVR_DIAG_OP_SUBMIT:
      atomic_fetch_add_explicit(&g_diag.submit_count, 1U,
                                memory_order_relaxed);
      break;
   case PVR_DIAG_OP_BPTC_TRANSCODE:
      atomic_fetch_add_explicit(&g_diag.bptc_transcode_count, 1U,
                                memory_order_relaxed);
      atomic_fetch_add_explicit(&g_diag.bptc_transcode_ns, dur_ns,
                                memory_order_relaxed);
      break;
   default:
      break;
   }

   pvr_diag_atomic_max_u64(&g_diag.max_op_ms, dur_ms);
   if (dur_ms >= PVR_DIAG_SLOW_OP_MS) {
      atomic_fetch_add_explicit(&g_diag.slow_op_count, 1U,
                                memory_order_relaxed);
   }
}

uint8_t
pvr_volcanic_diag_telemetry_wait_push(enum pvr_diag_wait_reason reason)
{
   const uint8_t prev = g_diag_wait_reason;
   g_diag_wait_reason =
      ((uint32_t)reason < PVR_DIAG_WAIT_REASON_COUNT)
         ? (uint8_t)reason
         : (uint8_t)PVR_DIAG_WAIT_APP;
   return prev;
}

void
pvr_volcanic_diag_telemetry_wait_pop(uint8_t prev_reason)
{
   g_diag_wait_reason =
      (prev_reason < PVR_DIAG_WAIT_REASON_COUNT)
         ? prev_reason
         : (uint8_t)PVR_DIAG_WAIT_APP;
}

void
pvr_volcanic_diag_telemetry_fence_wait_suppress_push(void)
{
   g_diag_suppress_fence_wait_depth++;
}

void
pvr_volcanic_diag_telemetry_fence_wait_suppress_pop(void)
{
   if (g_diag_suppress_fence_wait_depth > 0U)
      g_diag_suppress_fence_wait_depth--;
}

void
pvr_volcanic_diag_telemetry_sub_cmd(enum pvr_diag_sub_cmd_type type)
{
   if ((uint32_t)type < PVR_DIAG_SUB_COUNT) {
      atomic_fetch_add_explicit(&g_diag.sub_cmd_count[type], 1U,
                                memory_order_relaxed);
   }
}

void
pvr_volcanic_diag_telemetry_ind_reason(enum pvr_diag_ind_reason reason)
{
   if ((uint32_t)reason < PVR_DIAG_IND_REASON_COUNT) {
      atomic_fetch_add_explicit(&g_diag.ind_rsn_count[reason], 1U,
                                memory_order_relaxed);
   }
}

void
pvr_volcanic_diag_telemetry_xfer_reason(enum pvr_diag_xfer_reason reason)
{
   if ((uint32_t)reason < PVR_DIAG_XFER_REASON_COUNT) {
      atomic_fetch_add_explicit(&g_diag.xfer_rsn_count[reason], 1U,
                                memory_order_relaxed);
   }
}

void
pvr_volcanic_diag_telemetry_spec_rej(uint64_t mask)
{
   if (mask == 0U)
      return;
   atomic_fetch_or_explicit(&g_diag.spec_rej_mask, mask, memory_order_relaxed);
   atomic_store_explicit(&g_diag.spec_rej_last, mask, memory_order_relaxed);
}

void
pvr_volcanic_diag_telemetry_b2i_rej(uint64_t mask)
{
   if (mask == 0U)
      return;
   atomic_fetch_or_explicit(&g_diag.b2i_rej_mask, mask, memory_order_relaxed);
   atomic_store_explicit(&g_diag.b2i_rej_last, mask, memory_order_relaxed);
}

void
pvr_volcanic_diag_telemetry_tess_ovf(uint64_t patches, uint64_t max_level)
{
   atomic_fetch_add_explicit(&g_diag.ind_rsn_count[PVR_DIAG_IND_TESS_OVF], 1U,
                             memory_order_relaxed);
   pvr_diag_atomic_max_u64(&g_diag.max_tess_ovf_patches, patches);
   pvr_diag_atomic_max_u64(&g_diag.max_tess_ovf_lvl, max_level);
}

void
pvr_volcanic_diag_telemetry_tess_ovf_expand(uint64_t tot_v,
                                            uint64_t tot_i,
                                            uint64_t reg_draws)
{
   pvr_diag_atomic_max_u64(&g_diag.max_tess_ovf_tot_v, tot_v);
   pvr_diag_atomic_max_u64(&g_diag.max_tess_ovf_tot_i, tot_i);
   if (reg_draws != 0U) {
      atomic_fetch_add_explicit(&g_diag.tess_ovf_reg_draws, reg_draws,
                                memory_order_relaxed);
   }
}

void pvr_volcanic_diag_telemetry_present(void)
{
   atomic_fetch_add_explicit(&g_diag.present_count, 1U, memory_order_relaxed);
}

void pvr_volcanic_diag_telemetry_compile_begin(enum pvr_diag_compile_stage stage,
                                               uint32_t spv_hash,
                                               uint32_t spv_words)
{
   atomic_fetch_add_explicit(&g_diag.compile_depth, 1U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_stage, (uint32_t)stage,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_phase, 1U /* spirv_to_nir */,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_hash, spv_hash, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_spv_words, spv_words,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_iter, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_substep, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_aux_hash, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_aux_words, 0U, memory_order_relaxed);
}

void pvr_volcanic_diag_telemetry_compile_phase(uint32_t phase)
{
   atomic_store_explicit(&g_diag.compile_phase, phase, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_iter, 0U, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_substep, 0U, memory_order_relaxed);
}

void pvr_volcanic_diag_telemetry_compile_substep(uint32_t substep)
{
   atomic_store_explicit(&g_diag.compile_substep, substep, memory_order_relaxed);
}

void pvr_volcanic_diag_telemetry_compile_stage(enum pvr_diag_compile_stage stage,
                                               uint32_t spv_hash,
                                               uint32_t spv_words)
{
   atomic_store_explicit(&g_diag.compile_stage, (uint32_t)stage,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_hash, spv_hash, memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_spv_words, spv_words,
                         memory_order_relaxed);
}

void pvr_volcanic_diag_telemetry_compile_aux(uint32_t aux_hash,
                                             uint32_t aux_words)
{
   atomic_store_explicit(&g_diag.compile_aux_hash, aux_hash,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.compile_aux_words, aux_words,
                         memory_order_relaxed);
}

void pvr_volcanic_diag_telemetry_compile_end(void)
{
   uint32_t prev =
      atomic_fetch_sub_explicit(&g_diag.compile_depth, 1U, memory_order_relaxed);
   if (prev <= 1U) {
      if (prev == 0U)
         atomic_store_explicit(&g_diag.compile_depth, 0U, memory_order_relaxed);
      atomic_store_explicit(&g_diag.compile_stage, 0U, memory_order_relaxed);
      atomic_store_explicit(&g_diag.compile_phase, 0U, memory_order_relaxed);
      atomic_store_explicit(&g_diag.compile_hash, 0U, memory_order_relaxed);
      atomic_store_explicit(&g_diag.compile_spv_words, 0U, memory_order_relaxed);
      atomic_store_explicit(&g_diag.compile_iter, 0U, memory_order_relaxed);
      atomic_store_explicit(&g_diag.compile_substep, 0U, memory_order_relaxed);
      atomic_store_explicit(&g_diag.compile_aux_hash, 0U, memory_order_relaxed);
      atomic_store_explicit(&g_diag.compile_aux_words, 0U, memory_order_relaxed);
   }
}

void pvr_volcanic_diag_telemetry_compile_diag_ptrs(_Atomic uint32_t **phase_out,
                                                   _Atomic uint32_t **iter_out)
{
   if (phase_out)
      *phase_out = &g_diag.compile_phase;
   if (iter_out)
      *iter_out = &g_diag.compile_iter;
}

void pvr_volcanic_diag_telemetry_compile_substep_ptr(_Atomic uint32_t **substep_out)
{
   if (substep_out)
      *substep_out = &g_diag.compile_substep;
}

uint64_t pvr_volcanic_diag_telemetry_alloc_add(uint64_t bytes,
                                               uint64_t *epoch_out)
{
   const uint64_t epoch = atomic_load_explicit(&g_diag.epoch,
                                               memory_order_acquire);
   if (bytes == 0U || epoch == 0U) {
      *epoch_out = 0U;
      return 0U;
   }
   atomic_fetch_add_explicit(&g_diag.alloc_requested_bytes, bytes,
                             memory_order_relaxed);
   *epoch_out = epoch;
   return bytes;
}

void pvr_volcanic_diag_telemetry_alloc_sub(uint64_t bytes, uint64_t epoch)
{
   if (bytes == 0U || epoch == 0U)
      return;
   if (atomic_load_explicit(&g_diag.epoch, memory_order_acquire) != epoch)
      return;

   uint64_t cur =
      atomic_load_explicit(&g_diag.alloc_requested_bytes, memory_order_relaxed);
   for (;;) {
      uint64_t next = (cur > bytes) ? (cur - bytes) : 0U;
      if (atomic_compare_exchange_weak_explicit(&g_diag.alloc_requested_bytes,
                                                &cur, next,
                                                memory_order_relaxed,
                                                memory_order_relaxed)) {
         break;
      }
   }
}
