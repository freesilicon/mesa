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
 *
 * The per-kick GPU profiler ("FreePVRKickProf") at the end of this file has
 * its own opt-in and is independent of the reporter.
 */

#include "pvr_volcanic_diag_telemetry.h"

#include <errno.h>
#include <inttypes.h>
#include <poll.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#include "c11/threads.h"
#include "pvr_macros.h"
#include "util/bitscan.h"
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
   _Atomic uint64_t tess_cdm_ready;
   _Atomic uint64_t tess_cdm_blocked;
   _Atomic uint64_t tess_cdm_wait_ns;
   _Atomic uint64_t tess_ovf_true;
   _Atomic uint64_t tess_replay_cnt;
   _Atomic uint64_t tess_cdm_fallback;
   _Atomic uint64_t tess_guard_blk[PVR_DIAG_TG_RSN_COUNT];
   _Atomic uint64_t spec_rej_mask;
   _Atomic uint64_t spec_rej_last;
   _Atomic uint64_t b2i_rej_mask;
   _Atomic uint64_t b2i_rej_last;
   _Atomic uint64_t fsload_hit;
   _Atomic uint64_t fsload_rej_mask;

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

static bool pvr_diag_opt_in(const char *prop_name, const char *env_name)
{
#ifdef __ANDROID__
   char prop[PROP_VALUE_MAX] = { 0 };
   if (__system_property_get(prop_name, prop) > 0 && strcmp(prop, "1") == 0)
      return true;
#else
   (void)prop_name;
#endif
   const char *env = getenv(env_name);
   return env && strcmp(env, "1") == 0;
}

static bool pvr_diag_read_opt_in(void)
{
   return pvr_diag_opt_in("debug.freepvr.telemetry", "FREEPVR_DIAG_TELEMETRY");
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
   atomic_store_explicit(&g_diag.tess_cdm_ready, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_cdm_blocked, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_cdm_wait_ns, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_ovf_true, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_replay_cnt, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_cdm_fallback, 0U,
                         memory_order_relaxed);
   for (int i = 0; i < PVR_DIAG_TG_RSN_COUNT; i++)
      atomic_store_explicit(&g_diag.tess_guard_blk[i], 0U,
                            memory_order_relaxed);
   atomic_store_explicit(&g_diag.spec_rej_mask, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.spec_rej_last, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.b2i_rej_mask, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.b2i_rej_last, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.fsload_hit, 0U,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.fsload_rej_mask, 0U,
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
   const uint64_t tess_cdm_ready =
      atomic_load_explicit(&g_diag.tess_cdm_ready, memory_order_relaxed);
   const uint64_t tess_cdm_blocked =
      atomic_load_explicit(&g_diag.tess_cdm_blocked, memory_order_relaxed);
   const uint64_t cdm_wait_ms =
      atomic_load_explicit(&g_diag.tess_cdm_wait_ns, memory_order_relaxed) /
      1000000ULL;
   const uint64_t tess_ovf_true =
      atomic_load_explicit(&g_diag.tess_ovf_true, memory_order_relaxed);
   const uint64_t tess_replay_cnt =
      atomic_load_explicit(&g_diag.tess_replay_cnt, memory_order_relaxed);
   const uint64_t tess_cdm_fallback =
      atomic_load_explicit(&g_diag.tess_cdm_fallback, memory_order_relaxed);
   uint64_t tg_blk[PVR_DIAG_TG_RSN_COUNT];
   for (int i = 0; i < PVR_DIAG_TG_RSN_COUNT; i++)
      tg_blk[i] =
         atomic_load_explicit(&g_diag.tess_guard_blk[i], memory_order_relaxed);
   const uint64_t spec_rej_mask =
      atomic_load_explicit(&g_diag.spec_rej_mask, memory_order_relaxed);
   const uint64_t spec_rej_last =
      atomic_load_explicit(&g_diag.spec_rej_last, memory_order_relaxed);
   const uint64_t b2i_rej_mask =
      atomic_load_explicit(&g_diag.b2i_rej_mask, memory_order_relaxed);
   const uint64_t b2i_rej_last =
      atomic_load_explicit(&g_diag.b2i_rej_last, memory_order_relaxed);
   const uint64_t fsload_hit =
      atomic_load_explicit(&g_diag.fsload_hit, memory_order_relaxed);
   const uint64_t fsload_rej_mask =
      atomic_load_explicit(&g_diag.fsload_rej_mask, memory_order_relaxed);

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
      ",\"spec_rej_mask\":%" PRIu64 ",\"spec_rej_last\":%" PRIu64
      ",\"tess_cdm_ready\":%" PRIu64 ",\"tess_cdm_blocked\":%" PRIu64
      ",\"cdm_wait_ms\":%" PRIu64 ",\"tess_ovf_true\":%" PRIu64
      ",\"tess_replay_cnt\":%" PRIu64 ",\"tess_cdm_fallback\":%" PRIu64
      ",\"tess_blk\":{\"cb\":%" PRIu64 ",\"ord\":%" PRIu64
      ",\"mw\":%" PRIu64 ",\"ngfx\":%" PRIu64 ",\"wi\":%" PRIu64
      ",\"carg\":%" PRIu64 ",\"vis\":%" PRIu64 ",\"nfwr\":%" PRIu64
      ",\"grunk\":%" PRIu64 ",\"swunk\":%" PRIu64 ",\"ww\":%" PRIu64
      ",\"rw\":%" PRIu64 ",\"perr\":%" PRIu64 ",\"evict\":%" PRIu64 "}},"
      "\"xfer_rsn\":{\"cb\":%" PRIu64 ",\"ci\":%" PRIu64
      ",\"b2i\":%" PRIu64 ",\"i2b\":%" PRIu64 ",\"cc\":%" PRIu64
      ",\"cds\":%" PRIu64 ",\"fb\":%" PRIu64 ",\"ub\":%" PRIu64
      ",\"blt\":%" PRIu64 ",\"fbcdc_src\":%" PRIu64
      ",\"fbcdc_dst\":%" PRIu64
      ",\"b2i_rej_mask\":%" PRIu64 ",\"b2i_rej_last\":%" PRIu64 "}"
      ",\"fsload_hit\":%" PRIu64 ",\"fsload_rej_mask\":%" PRIu64 "%s}",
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
      tess_cdm_ready, tess_cdm_blocked, cdm_wait_ms,
      tess_ovf_true, tess_replay_cnt, tess_cdm_fallback,
      tg_blk[PVR_DIAG_TG_SAME_CB], tg_blk[PVR_DIAG_TG_ORDERED],
      tg_blk[PVR_DIAG_TG_MEM_WRITE], tg_blk[PVR_DIAG_TG_NON_GFX],
      tg_blk[PVR_DIAG_TG_WAIT_IDLE], tg_blk[PVR_DIAG_TG_CPU_ARG],
      tg_blk[PVR_DIAG_TG_VIS_TEST], tg_blk[PVR_DIAG_TG_NO_FRAG_WR],
      tg_blk[PVR_DIAG_TG_GFX_RD_UNK], tg_blk[PVR_DIAG_TG_SRC_WR_UNK],
      tg_blk[PVR_DIAG_TG_OVL_WW], tg_blk[PVR_DIAG_TG_OVL_RW],
      tg_blk[PVR_DIAG_TG_POLL_ERR], tg_blk[PVR_DIAG_TG_EVICT_CAP],
      xfer_rsn[PVR_DIAG_XFER_CB], xfer_rsn[PVR_DIAG_XFER_CI],
      xfer_rsn[PVR_DIAG_XFER_B2I], xfer_rsn[PVR_DIAG_XFER_I2B],
      xfer_rsn[PVR_DIAG_XFER_CC], xfer_rsn[PVR_DIAG_XFER_CDS],
      xfer_rsn[PVR_DIAG_XFER_FB], xfer_rsn[PVR_DIAG_XFER_UB],
      xfer_rsn[PVR_DIAG_XFER_BLT], xfer_rsn[PVR_DIAG_XFER_FBCDC_SRC],
      xfer_rsn[PVR_DIAG_XFER_FBCDC_DST],
      b2i_rej_mask, b2i_rej_last,
      fsload_hit, fsload_rej_mask,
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
pvr_volcanic_diag_telemetry_fsload_hit(void)
{
   atomic_fetch_add_explicit(&g_diag.fsload_hit, 1U, memory_order_relaxed);
}

void
pvr_volcanic_diag_telemetry_fsload_rej(uint64_t mask)
{
   if (mask == 0U)
      return;
   atomic_fetch_or_explicit(&g_diag.fsload_rej_mask, mask,
                            memory_order_relaxed);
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

void
pvr_volcanic_diag_telemetry_tess_cdm_ready(void)
{
   atomic_fetch_add_explicit(&g_diag.tess_cdm_ready, 1U, memory_order_relaxed);
}

void
pvr_volcanic_diag_telemetry_tess_cdm_blocked(uint64_t wait_ns)
{
   atomic_fetch_add_explicit(&g_diag.tess_cdm_blocked, 1U,
                             memory_order_relaxed);
   atomic_fetch_add_explicit(&g_diag.tess_cdm_wait_ns, wait_ns,
                             memory_order_relaxed);
}

void
pvr_volcanic_diag_telemetry_tess_ovf_true(void)
{
   atomic_fetch_add_explicit(&g_diag.tess_ovf_true, 1U, memory_order_relaxed);
}

void
pvr_volcanic_diag_telemetry_tess_replay(void)
{
   atomic_fetch_add_explicit(&g_diag.tess_replay_cnt, 1U, memory_order_relaxed);
}

void
pvr_volcanic_diag_telemetry_tess_cdm_fallback(void)
{
   atomic_fetch_add_explicit(&g_diag.tess_cdm_fallback, 1U,
                             memory_order_relaxed);
}

void
pvr_volcanic_diag_telemetry_tess_guard_blk(enum pvr_diag_tess_guard_rsn reason)
{
   if ((unsigned)reason >= PVR_DIAG_TG_RSN_COUNT)
      return;
   atomic_fetch_add_explicit(&g_diag.tess_guard_blk[reason], 1U,
                             memory_order_relaxed);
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

/* Per-kick GPU profiler.
 *
 * Each kick's completion time is the time the kernel signaled its fence, read
 * from the sync_file. There is no start time to read, so the kick is taken to
 * start once it was submitted and everything it waits for had completed:
 *
 *    duration = end - max(submit, end of prior kicks on the engines in deps)
 *
 * That includes fence-signaling latency, GPU wake-up when idle, and contention
 * with other engines and processes. Engines run in parallel, so the totals may
 * add up to more than the window. busy_ms counts overlapping time once, so the
 * totals minus busy_ms is the overlap and the window minus busy_ms is idle time.
 *
 * A kick that the firmware resets still signals its fence without an error, and
 * its duration is then mostly the time taken to detect the hang. The firmware
 * reports the reason and the job of the latest reset only, so resets that
 * follow each other between two submissions are counted once.
 *
 * Compute time is also broken down by what the dispatches were for ("src"), and
 * by shader ("cs"). A kick cannot be split, so one with several origins is
 * charged once, to that combination: the src totals add up to the comp.* totals.
 * The cs table is bounded, and kicks that do not fit are only missing there.
 *
 * The time of fragment kicks with draws is broken down by whether they load and
 * store color ("c") and depth/stencil ("ds") ("fls"), and by the shaders of
 * their first and last draw, size and attachments ("fs"). The fls lines add up
 * to the frag.draw total. So do the fs frag.draw lines, as those not among the
 * slowest are summed up in a "rest" line.
 *
 * ld_mb and st_mb are how much the loads and stores move, in 10^6 bytes, so
 * dividing them by ms gives GB/s. If that is far below what the memory can do,
 * the time went to shading or texturing instead. They are estimates: compression
 * makes them smaller, while partial renders and color attachments that are in
 * tile buffers ("tb") add traffic that is not included.
 *
 * A render with many draws is still one kick. To see which shader its time goes
 * to, set the opt-in to the 8 hex digits of the fragment shader of its first draw
 * instead of 1. Every second such render is then split into a job for each run of
 * draws with the same fragment shader, and the fs lines of these end in the
 * number of the part. Parts also get fs lines for their geometry. The renders in
 * between stay whole, to check against: the parts take longer in total, as each
 * of them loads and stores all attachments, and as hidden surface removal does
 * not work across them.
 *
 * All memory is allocated with the queue. The ring bounds the number of fds
 * held; a kick that does not fit is counted as untimed, and so is the first
 * later kick that depends on it, since its start is then unknown.
 */
#define PVR_KICK_PROF_LOG_TAG   "FreePVRKickProf"
#define PVR_KICK_PROF_WINDOW_NS 5000000000ULL
#define PVR_KICK_PROF_RING      512U
#define PVR_KICK_PROF_TOP       5U
#define PVR_KICK_PROF_FENCES    8U
#define PVR_KICK_PROF_RESETS    8U
#define PVR_KICK_PROF_SHADERS   64U
#define PVR_KICK_PROF_PASSES    256U /* Tracked, of which the slowest are logged. */
#define PVR_KICK_PROF_PASS_LOG  64U

/* Histogram of microseconds: 16 linear buckets, then 16 per power of two, so a
 * percentile is within about 3%.
 */
#define PVR_KICK_HIST_SUB_LOG2 4U
#define PVR_KICK_HIST_SUB      (1U << PVR_KICK_HIST_SUB_LOG2)
#define PVR_KICK_HIST_BUCKETS \
   (PVR_KICK_HIST_SUB * (33U - PVR_KICK_HIST_SUB_LOG2))

/* Layout of struct sync_fence_info from linux/sync_file.h. */
struct pvr_kick_fence_info_uapi {
   char obj_name[32];
   char driver_name[32];
   int32_t status;
   uint32_t flags;
   uint64_t timestamp_ns;
};

struct pvr_kick_record {
   struct pvr_kick_info info;
   uint64_t submit_id;
   uint32_t pass;
   int fd;
   bool unknown_start;
};

struct pvr_kick_top {
   struct pvr_kick_record rec;
   uint64_t dur_ns;
   uint64_t wait_ns; /* From submission until it could start. */
};

struct pvr_kick_stats {
   uint64_t count;
   uint64_t total_ns;
   uint64_t max_ns;
   uint32_t hist[PVR_KICK_HIST_BUCKETS];
};

/* Compute kicks with the same kind, origins, and first and last shader. */
struct pvr_kick_shader {
   uint64_t count;
   uint64_t total_ns;
   uint64_t bytes;
   uint32_t width;
   uint32_t height;
   enum pvr_kick_kind kind;
   uint32_t origins;
   uint32_t hash[2];
};

struct pvr_kick_traffic {
   uint64_t count;
   uint64_t total_ns;
   uint64_t load_bytes;
   uint64_t store_bytes;
};

/* Fragment kicks with the same shaders, size and attachments. For the parts of a
 * split render also geometry kicks.
 */
struct pvr_kick_pass {
   struct pvr_kick_info info; /* Of the first one. */
   struct pvr_kick_traffic sum;
   uint64_t draws;
};

struct pvr_kick_prof {
   mtx_t mtx;
   uint32_t id;

   struct pvr_kick_record ring[PVR_KICK_PROF_RING];
   uint32_t head;
   uint32_t count;

   uint64_t submit_id;
   uint32_t pass;
   uint32_t last_job_num;

   uint64_t engine_end_ns[PVR_KICK_ENGINE_COUNT];
   uint32_t untimed_engines;
   _Atomic bool geom_wait_is_comp;

   volatile uint32_t *reset_status[PVR_KICK_CTX_COUNT];
   uint32_t reset_jobs[PVR_KICK_PROF_RESETS];
   uint32_t reset_total;

   uint64_t busy_end_ns;
   uint64_t busy_ns;

   uint64_t window_start_ns;
   uint64_t untimed;
   uint32_t resets;
   struct pvr_kick_stats stats[PVR_KICK_KIND_COUNT];
   struct pvr_kick_top top[PVR_KICK_PROF_TOP];
   uint32_t top_count;
   struct {
      uint64_t count;
      uint64_t total_ns;
   } origins[PVR_KICK_KIND_COUNT][1U << PVR_KICK_ORIGIN_COUNT];
   struct pvr_kick_shader shaders[PVR_KICK_PROF_SHADERS];
   uint32_t shader_count;
   struct pvr_kick_traffic frag[16]; /* By pvr_kick_traffic_class(). */
   struct pvr_kick_pass passes[PVR_KICK_PROF_PASSES];
   uint32_t pass_count;
   struct pvr_kick_traffic untracked_passes;
};

static const struct {
   const char *name;
   uint32_t engines;
} pvr_kick_kinds[PVR_KICK_KIND_COUNT] = {
   [PVR_KICK_GEOM] = { "geom", PVR_KICK_DEP(GEOM) },
   [PVR_KICK_FRAG_DRAW] = { "frag.draw", PVR_KICK_DEP(FRAG) },
   [PVR_KICK_FRAG_CLEAR] = { "frag.clear", PVR_KICK_DEP(FRAG) },
   [PVR_KICK_COMP_MAIN] = { "comp.main", PVR_KICK_DEP(COMP) },
   [PVR_KICK_COMP_PRE] = { "comp.pre", PVR_KICK_DEP(COMP) },
   [PVR_KICK_WAIT] = { "wait", PVR_KICK_DEP_ALL },
};

static uint32_t pvr_kick_hist_bucket(uint64_t ns)
{
   const uint32_t us = (uint32_t)MIN2(ns / 1000ULL, (uint64_t)UINT32_MAX);
   if (us < PVR_KICK_HIST_SUB)
      return us;
   const uint32_t shift = util_logbase2(us) - PVR_KICK_HIST_SUB_LOG2;
   return PVR_KICK_HIST_SUB * (shift + 1U) +
          ((us >> shift) & (PVR_KICK_HIST_SUB - 1U));
}

/* Midpoint of a bucket. */
static uint64_t pvr_kick_hist_value_ns(uint32_t bucket)
{
   if (bucket < PVR_KICK_HIST_SUB)
      return bucket * 1000ULL + 500ULL;
   const uint32_t shift = bucket / PVR_KICK_HIST_SUB - 1U;
   const uint64_t base = PVR_KICK_HIST_SUB + bucket % PVR_KICK_HIST_SUB;
   return ((base << shift) * 1000ULL) + (1000ULL << shift) / 2ULL;
}

static uint64_t pvr_kick_percentile_ns(const struct pvr_kick_stats *stats,
                                       uint32_t percent)
{
   const uint64_t rank = DIV_ROUND_UP(stats->count * percent, 100ULL);
   uint64_t seen = 0U;
   for (uint32_t i = 0U; i < PVR_KICK_HIST_BUCKETS; i++) {
      seen += stats->hist[i];
      if (seen >= rank)
         return MIN2(pvr_kick_hist_value_ns(i), stats->max_ns);
   }
   return stats->max_ns;
}

/* Returns 0 while the kick is running, otherwise 1. *end_ns_out is then the
 * time it completed, or 0 if it failed or the kernel reports no time.
 */
static int pvr_kick_fence_poll(int fd, uint64_t *end_ns_out)
{
   struct pvr_kick_fence_info_uapi fences[PVR_KICK_PROF_FENCES] = { 0 };
   struct pvr_sync_file_info_uapi info = {
      .num_fences = PVR_KICK_PROF_FENCES,
      .sync_fence_info = (uint64_t)(uintptr_t)fences,
   };
   int ret;

   *end_ns_out = 0U;
   do {
      ret = ioctl(fd, PVR_SYNC_IOC_FILE_INFO, &info);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   if (ret < 0 || info.status < 0)
      return 1;
   if (info.status == 0)
      return 0;

   uint64_t end_ns = 0U;
   for (uint32_t i = 0U; i < MIN2(info.num_fences, PVR_KICK_PROF_FENCES); i++)
      end_ns = MAX2(end_ns, fences[i].timestamp_ns);
   *end_ns_out = end_ns;
   return 1;
}

static void PRINTFLIKE(1, 2) pvr_kick_prof_log(const char *fmt, ...)
{
   char line[384];
   va_list args;
   va_start(args, fmt);
   vsnprintf(line, sizeof(line), fmt, args);
   va_end(args);
#ifdef __ANDROID__
   __android_log_write(ANDROID_LOG_INFO, PVR_KICK_PROF_LOG_TAG, line);
#else
   fprintf(stderr, PVR_KICK_PROF_LOG_TAG ": %s\n", line);
#endif
}

/* enum rogue_context_reset_reason. Do not rely on the reason alone: on DDK 25.3
 * a kick that ran past the deadline by itself was reported as innocent_lockup
 * more often than as guilty_overrun. Its duration, about 2.5 s against about
 * 55 ms for a lockup, tells them apart.
 */
static const char *pvr_kick_reset_name(uint32_t reason)
{
   switch (reason) {
   case 1U: return "guilty_lockup";
   case 2U: return "innocent_lockup";
   case 3U: return "guilty_overrun";
   case 4U: return "innocent_overrun";
   case 5U: return "hard_context_switch";
   default: return "other";
   }
}

static void pvr_kick_prof_check_reset(struct pvr_kick_prof *prof)
{
   static const char *const ctx_names[PVR_KICK_CTX_COUNT] = {
      [PVR_KICK_CTX_RENDER] = "render",
      [PVR_KICK_CTX_COMPUTE] = "compute",
   };

   for (uint32_t i = 0U; i < PVR_KICK_CTX_COUNT; i++) {
      volatile uint32_t *status = prof->reset_status[i];
      if (!status || likely(status[0] == 0U))
         continue;

      const uint32_t reason = status[0];
      const uint32_t job = status[1];
      status[0] = 0U;
      prof->reset_jobs[prof->reset_total++ % PVR_KICK_PROF_RESETS] = job;
      prof->resets++;
      pvr_kick_prof_log("q=%u reset reason=%s(%u) job=%u ctx=%s", prof->id,
                        pvr_kick_reset_name(reason), reason, job, ctx_names[i]);
   }
}

static bool pvr_kick_prof_was_reset(const struct pvr_kick_prof *prof,
                                    uint32_t job_num)
{
   for (uint32_t i = 0U; i < MIN2(prof->reset_total, PVR_KICK_PROF_RESETS); i++) {
      if (prof->reset_jobs[i] == job_num)
         return true;
   }
   return false;
}

/* E.g. "app+b2i", or "-" for none. */
static const char *pvr_kick_origin_str(uint32_t origins, char buf[static 40])
{
   static const char *const names[PVR_KICK_ORIGIN_COUNT] = {
      "app", "gs_pre", "b2i", "ci", "i2b", "buf", "other",
   };
   uint32_t n = 0U;
   u_foreach_bit (b, origins)
      n += snprintf(&buf[n], 40U - n, "%s%s", n != 0U ? "+" : "", names[b]);
   return n != 0U ? buf : "-";
}

static void pvr_kick_prof_record_compute(struct pvr_kick_prof *prof,
                                         const struct pvr_kick_info *info,
                                         uint64_t dur_ns)
{
   prof->origins[info->kind][info->origins].count++;
   prof->origins[info->kind][info->origins].total_ns += dur_ns;

   uint32_t i = 0U;
   while (i < prof->shader_count &&
          (prof->shaders[i].kind != info->kind ||
           prof->shaders[i].origins != info->origins ||
           prof->shaders[i].hash[0] != info->geom_hash[0] ||
           prof->shaders[i].hash[1] != info->geom_hash[1]))
      i++;
   if (i == PVR_KICK_PROF_SHADERS)
      return;
   if (i == prof->shader_count) {
      prof->shaders[prof->shader_count++] = (struct pvr_kick_shader){
         .kind = info->kind,
         .origins = info->origins,
         .hash = { info->geom_hash[0], info->geom_hash[1] },
      };
   }
   prof->shaders[i].count++;
   prof->shaders[i].total_ns += dur_ns;
   prof->shaders[i].bytes += info->store_bytes;
   if ((uint64_t)info->width * info->height >
       (uint64_t)prof->shaders[i].width * prof->shaders[i].height) {
      prof->shaders[i].width = info->width;
      prof->shaders[i].height = info->height;
   }
}

/* Loads in bits 0 and 1, stores in bits 2 and 3: color, then depth/stencil. */
static uint32_t pvr_kick_traffic_class(const struct pvr_kick_info *info)
{
   return ((info->load_mask & PVR_KICK_ATT_COLORS) != 0U ? 1U : 0U) |
          ((info->load_mask & PVR_KICK_ATT_DS) != 0U ? 2U : 0U) |
          ((info->store_mask & PVR_KICK_ATT_COLORS) != 0U ? 4U : 0U) |
          ((info->store_mask & PVR_KICK_ATT_DS) != 0U ? 8U : 0U);
}

/* E.g. "c03zs" for color attachments 0 and 1, depth and stencil. */
static const char *pvr_kick_attachments_str(uint32_t mask, char buf[static 8])
{
   uint32_t n = 0U;
   if (mask & PVR_KICK_ATT_COLORS)
      n = snprintf(buf, 8U, "c%02x", mask & PVR_KICK_ATT_COLORS);
   if (mask & PVR_KICK_ATT_DEPTH)
      buf[n++] = 'z';
   if (mask & PVR_KICK_ATT_STENCIL)
      buf[n++] = 's';
   buf[n] = '\0';
   return n != 0U ? buf : "-";
}

static void pvr_kick_traffic_add(struct pvr_kick_traffic *sum,
                                 const struct pvr_kick_traffic *add)
{
   sum->count += add->count;
   sum->total_ns += add->total_ns;
   sum->load_bytes += add->load_bytes;
   sum->store_bytes += add->store_bytes;
}

static void pvr_kick_prof_record_frag(struct pvr_kick_prof *prof,
                                      const struct pvr_kick_info *info,
                                      uint64_t dur_ns)
{
   const struct pvr_kick_traffic kick = {
      .count = 1U,
      .total_ns = dur_ns,
      .load_bytes = info->load_bytes,
      .store_bytes = info->store_bytes,
   };
   if (info->kind == PVR_KICK_FRAG_DRAW)
      pvr_kick_traffic_add(&prof->frag[pvr_kick_traffic_class(info)], &kick);

   uint32_t i = 0U;
   for (; i < prof->pass_count; i++) {
      const struct pvr_kick_info *other = &prof->passes[i].info;
      if (!memcmp(other->geom_hash, info->geom_hash, sizeof(info->geom_hash)) &&
          !memcmp(other->frag_hash, info->frag_hash, sizeof(info->frag_hash)) &&
          other->width == info->width && other->height == info->height &&
          other->samples == info->samples &&
          other->load_mask == info->load_mask &&
          other->store_mask == info->store_mask &&
          other->tile_buffers == info->tile_buffers &&
          other->kind == info->kind && other->part == info->part)
         break;
   }
   if (i == PVR_KICK_PROF_PASSES) {
      if (info->kind == PVR_KICK_FRAG_DRAW)
         pvr_kick_traffic_add(&prof->untracked_passes, &kick);
      return;
   }
   if (i == prof->pass_count)
      prof->passes[prof->pass_count++] = (struct pvr_kick_pass){ .info = *info };
   pvr_kick_traffic_add(&prof->passes[i].sum, &kick);
   prof->passes[i].draws += info->draws;
}

static void pvr_kick_prof_record(struct pvr_kick_prof *prof,
                                 const struct pvr_kick_record *rec,
                                 uint64_t start_ns,
                                 uint64_t end_ns)
{
   const uint64_t dur_ns = end_ns > start_ns ? end_ns - start_ns : 0U;
   if (end_ns > prof->busy_end_ns) {
      prof->busy_ns += MIN2(dur_ns, end_ns - prof->busy_end_ns);
      prof->busy_end_ns = end_ns;
   }

   struct pvr_kick_stats *stats = &prof->stats[rec->info.kind];
   stats->count++;
   stats->total_ns += dur_ns;
   stats->max_ns = MAX2(stats->max_ns, dur_ns);
   stats->hist[pvr_kick_hist_bucket(dur_ns)]++;
   if (rec->info.kind == PVR_KICK_COMP_MAIN || rec->info.kind == PVR_KICK_COMP_PRE)
      pvr_kick_prof_record_compute(prof, &rec->info, dur_ns);
   if (rec->info.kind == PVR_KICK_FRAG_DRAW ||
       (rec->info.kind == PVR_KICK_GEOM && rec->info.part != 0U))
      pvr_kick_prof_record_frag(prof, &rec->info, dur_ns);

   uint32_t pos = prof->top_count;
   while (pos > 0U && prof->top[pos - 1U].dur_ns < dur_ns)
      pos--;
   if (pos == PVR_KICK_PROF_TOP)
      return;
   if (prof->top_count < PVR_KICK_PROF_TOP)
      prof->top_count++;
   memmove(&prof->top[pos + 1U], &prof->top[pos],
           (prof->top_count - pos - 1U) * sizeof(prof->top[0]));
   prof->top[pos] = (struct pvr_kick_top){
      .rec = *rec,
      .dur_ns = dur_ns,
      .wait_ns = start_ns - rec->info.submit_ns,
   };
   /* Job numbers are unique on the device, but both kicks of a pass match. */
   if (pvr_kick_prof_was_reset(prof, rec->info.job_num))
      prof->top[pos].rec.info.flags |= PVR_KICK_FLAG_RESET;
}

/* Consume completed kicks in submission order, so that everything a kick
 * depends on has already updated engine_end_ns.
 */
static void pvr_kick_prof_drain(struct pvr_kick_prof *prof)
{
   while (prof->count > 0U) {
      const struct pvr_kick_record *rec = &prof->ring[prof->head];
      const uint32_t engines = pvr_kick_kinds[rec->info.kind].engines;
      uint64_t end_ns;

      if (!pvr_kick_fence_poll(rec->fd, &end_ns))
         break;
      close(rec->fd);
      /* The firmware reports a reset before it signals the fence. */
      pvr_kick_prof_check_reset(prof);

      uint64_t start_ns = rec->info.submit_ns;
      u_foreach_bit (e, rec->info.deps | engines)
         start_ns = MAX2(start_ns, prof->engine_end_ns[e]);

      if (rec->info.kind != PVR_KICK_WAIT) {
         if (end_ns != 0U && !rec->unknown_start) {
            pvr_kick_prof_record(prof, rec, start_ns, end_ns);
         } else {
            prof->untimed++;
         }
      }
      u_foreach_bit (e, engines)
         prof->engine_end_ns[e] = MAX2(prof->engine_end_ns[e], end_ns);

      prof->head = (prof->head + 1U) % PVR_KICK_PROF_RING;
      prof->count--;
   }
}

/* Slowest first. */
static int pvr_kick_pass_cmp(const void *a, const void *b)
{
   const uint64_t a_ns = ((const struct pvr_kick_pass *)a)->sum.total_ns;
   const uint64_t b_ns = ((const struct pvr_kick_pass *)b)->sum.total_ns;
   return (a_ns < b_ns) - (a_ns > b_ns);
}

static void pvr_kick_prof_emit_frag(struct pvr_kick_prof *prof)
{
   static const char *const class_names[] = { "-", "c", "ds", "c+ds" };
   const char *const kind = pvr_kick_kinds[PVR_KICK_FRAG_DRAW].name;

   for (uint32_t i = 0U; i < ARRAY_SIZE(prof->frag); i++) {
      const struct pvr_kick_traffic *sum = &prof->frag[i];
      if (sum->count == 0U)
         continue;
      pvr_kick_prof_log("q=%u fls %s ld=%s st=%s ms=%.3f n=%" PRIu64
                        " ld_mb=%.3f st_mb=%.3f",
                        prof->id, kind, class_names[i & 3U], class_names[i >> 2],
                        sum->total_ns / 1e6, sum->count, sum->load_bytes / 1e6,
                        sum->store_bytes / 1e6);
   }

   qsort(prof->passes, prof->pass_count, sizeof(prof->passes[0]),
         pvr_kick_pass_cmp);
   struct pvr_kick_traffic rest = prof->untracked_passes;
   for (uint32_t i = 0U; i < prof->pass_count; i++) {
      const struct pvr_kick_pass *pass = &prof->passes[i];
      const struct pvr_kick_info *info = &pass->info;
      if (i >= PVR_KICK_PROF_PASS_LOG && info->part == 0U) {
         pvr_kick_traffic_add(&rest, &pass->sum);
         continue;
      }
      char load[8], store[8], part[16] = "";
      if (info->part != 0U)
         snprintf(part, sizeof(part), " part=%u", info->part);
      pvr_kick_prof_log("q=%u fs %s ms=%.3f n=%" PRIu64
                        " first=%08x/%08x last=%08x/%08x rt=%ux%ux%u"
                        " draws=%" PRIu64 " ld=%s st=%s tb=%u"
                        " ld_mb=%.3f st_mb=%.3f%s",
                        prof->id, pvr_kick_kinds[info->kind].name,
                        pass->sum.total_ns / 1e6,
                        pass->sum.count, info->geom_hash[0], info->frag_hash[0],
                        info->geom_hash[1], info->frag_hash[1], info->width,
                        info->height, info->samples, pass->draws,
                        pvr_kick_attachments_str(info->load_mask, load),
                        pvr_kick_attachments_str(info->store_mask, store),
                        info->tile_buffers, pass->sum.load_bytes / 1e6,
                        pass->sum.store_bytes / 1e6, part);
   }
   if (rest.count != 0U) {
      pvr_kick_prof_log("q=%u fs %s rest ms=%.3f n=%" PRIu64
                        " ld_mb=%.3f st_mb=%.3f",
                        prof->id, kind, rest.total_ns / 1e6, rest.count,
                        rest.load_bytes / 1e6, rest.store_bytes / 1e6);
   }
}

static void pvr_kick_prof_emit(struct pvr_kick_prof *prof, uint64_t now_ns)
{
   uint64_t kicks = 0U;
   for (uint32_t i = 0U; i < PVR_KICK_KIND_COUNT; i++)
      kicks += prof->stats[i].count;

   if (kicks != 0U || prof->untimed != 0U) {
      pvr_kick_prof_log("q=%u win_ms=%" PRIu64 " kicks=%" PRIu64
                        " untimed=%" PRIu64 " pending=%u busy_ms=%.3f"
                        " resets=%u%s",
                        prof->id, (now_ns - prof->window_start_ns) / 1000000U,
                        kicks, prof->untimed, prof->count, prof->busy_ns / 1e6,
                        prof->resets,
                        prof->reset_status[PVR_KICK_CTX_RENDER] &&
                              prof->reset_status[PVR_KICK_CTX_COMPUTE]
                           ? ""
                           : "(untracked)");
   }
   for (uint32_t i = 0U; i < PVR_KICK_KIND_COUNT; i++) {
      const struct pvr_kick_stats *stats = &prof->stats[i];
      if (stats->count == 0U)
         continue;
      pvr_kick_prof_log("q=%u %s n=%" PRIu64
                        " total_ms=%.3f p50_ms=%.3f p95_ms=%.3f max_ms=%.3f",
                        prof->id, pvr_kick_kinds[i].name, stats->count,
                        stats->total_ns / 1e6,
                        pvr_kick_percentile_ns(stats, 50U) / 1e6,
                        pvr_kick_percentile_ns(stats, 95U) / 1e6,
                        stats->max_ns / 1e6);
   }
   char origins[40];
   for (uint32_t kind = 0U; kind < PVR_KICK_KIND_COUNT; kind++) {
      for (uint32_t i = 0U; i < ARRAY_SIZE(prof->origins[kind]); i++) {
         if (prof->origins[kind][i].count == 0U)
            continue;
         pvr_kick_prof_log("q=%u src %s %s ms=%.3f n=%" PRIu64, prof->id,
                           pvr_kick_kinds[kind].name,
                           pvr_kick_origin_str(i, origins),
                           prof->origins[kind][i].total_ns / 1e6,
                           prof->origins[kind][i].count);
      }
   }
   for (uint32_t i = 0U; i < prof->shader_count; i++) {
      const struct pvr_kick_shader *cs = &prof->shaders[i];
      char xfer[64] = "";
      if (cs->bytes != 0U) {
         if (cs->width || cs->height) {
            snprintf(xfer, sizeof(xfer), " bytes=%" PRIu64 " xfer=%ux%u",
                     cs->bytes, cs->width, cs->height);
         } else {
            snprintf(xfer, sizeof(xfer), " bytes=%" PRIu64, cs->bytes);
         }
      }
      pvr_kick_prof_log("q=%u cs %s %s ms=%.3f n=%" PRIu64
                        " first=%08x last=%08x%s",
                        prof->id, pvr_kick_kinds[cs->kind].name,
                        pvr_kick_origin_str(cs->origins, origins),
                        cs->total_ns / 1e6, cs->count, cs->hash[0],
                        cs->hash[1], xfer);
   }
   pvr_kick_prof_emit_frag(prof);
   for (uint32_t i = 0U; i < prof->top_count; i++) {
      const struct pvr_kick_record *rec = &prof->top[i].rec;
      const struct pvr_kick_info *info = &rec->info;
      const bool is_comp_xfer =
         (info->kind == PVR_KICK_COMP_MAIN ||
          info->kind == PVR_KICK_COMP_PRE) &&
         info->store_bytes != 0U;
      char xfer[88] = "";
      if (is_comp_xfer) {
         if (info->width || info->height) {
            snprintf(xfer, sizeof(xfer),
                     " bytes=%" PRIu64 " xfer=%ux%u pao=%u ovl=%u",
                     info->store_bytes, info->width, info->height,
                     info->comp_pao ? 1U : 0U, info->comp_ovl ? 1U : 0U);
         } else {
            snprintf(xfer, sizeof(xfer),
                     " bytes=%" PRIu64 " pao=%u ovl=%u",
                     info->store_bytes,
                     info->comp_pao ? 1U : 0U, info->comp_ovl ? 1U : 0U);
         }
      }
      static const char flag_names[] = "wblmxtr";
      char flags[sizeof(flag_names)];
      uint32_t n = 0U;
      for (uint32_t b = 0U; b < sizeof(flag_names) - 1U; b++) {
         if (info->flags & BITFIELD_BIT(b))
            flags[n++] = flag_names[b];
      }
      flags[n] = '\0';
      pvr_kick_prof_log("q=%u top%u %s ms=%.3f submit=%" PRIu64
                        " pass=%u job=%u rt=%ux%ux%u draws=%u disp=%u flags=%s"
                        " wait_ms=%.3f first=%08x/%08x last=%08x/%08x%s%s%s",
                        prof->id, i + 1U, pvr_kick_kinds[info->kind].name,
                        prof->top[i].dur_ns / 1e6, rec->submit_id, rec->pass,
                        info->job_num, is_comp_xfer ? 0U : info->width,
                        is_comp_xfer ? 0U : info->height, info->samples,
                        info->draws, info->dispatches, n != 0U ? flags : "-",
                        prof->top[i].wait_ns / 1e6, info->geom_hash[0],
                        info->frag_hash[0], info->geom_hash[1],
                        info->frag_hash[1], info->origins != 0U ? " src=" : "",
                        info->origins != 0U
                           ? pvr_kick_origin_str(info->origins, origins)
                           : "",
                        xfer);
   }

   memset(prof->stats, 0, sizeof(prof->stats));
   memset(prof->origins, 0, sizeof(prof->origins));
   prof->shader_count = 0U;
   memset(prof->frag, 0, sizeof(prof->frag));
   memset(&prof->untracked_passes, 0, sizeof(prof->untracked_passes));
   prof->pass_count = 0U;
   prof->top_count = 0U;
   prof->untimed = 0U;
   prof->resets = 0U;
   prof->busy_ns = 0U;
   prof->window_start_ns = now_ns;
}

static uint32_t pvr_kick_prof_parse_hash(const char *str)
{
   if (!str || strlen(str) != 8U || strspn(str, "0123456789abcdefABCDEF") != 8U)
      return 0U;
   return (uint32_t)strtoul(str, NULL, 16);
}

uint32_t pvr_kick_prof_split_hash(void)
{
#ifdef __ANDROID__
   char prop[PROP_VALUE_MAX] = { 0 };
   if (__system_property_get("debug.freepvr.kick_profile", prop) > 0) {
      const uint32_t hash = pvr_kick_prof_parse_hash(prop);
      if (hash != 0U)
         return hash;
   }
#endif
   return pvr_kick_prof_parse_hash(getenv("FREEPVR_KICK_PROFILE"));
}

struct pvr_kick_prof *pvr_kick_prof_create(void)
{
   static _Atomic uint32_t next_id;

   if (!pvr_diag_opt_in("debug.freepvr.kick_profile", "FREEPVR_KICK_PROFILE") &&
       pvr_kick_prof_split_hash() == 0U)
      return NULL;

   struct pvr_kick_prof *prof = calloc(1, sizeof(*prof));
   if (!prof)
      return NULL;
   mtx_init(&prof->mtx, mtx_plain);
   prof->id = atomic_fetch_add_explicit(&next_id, 1U, memory_order_relaxed);
   prof->window_start_ns = pvr_diag_mono_ns();
   return prof;
}

void pvr_kick_prof_destroy(struct pvr_kick_prof *prof)
{
   if (!prof)
      return;
   pvr_kick_prof_drain(prof);
   pvr_kick_prof_emit(prof, pvr_diag_mono_ns());
   for (uint32_t i = 0U; i < prof->count; i++)
      close(prof->ring[(prof->head + i) % PVR_KICK_PROF_RING].fd);
   mtx_destroy(&prof->mtx);
   free(prof);
}

void pvr_kick_prof_set_reset_status(struct pvr_kick_prof *prof,
                                    enum pvr_kick_ctx ctx,
                                    void *status)
{
   prof->reset_status[ctx] = status;
}

void pvr_kick_prof_set_geom_wait_comp(struct pvr_kick_prof *prof, bool is_comp)
{
   if (prof)
      atomic_store_explicit(&prof->geom_wait_is_comp, is_comp,
                            memory_order_relaxed);
}

bool pvr_kick_prof_geom_wait_is_comp(const struct pvr_kick_prof *prof)
{
   return prof ? atomic_load_explicit(&prof->geom_wait_is_comp,
                                      memory_order_relaxed)
               : false;
}

void pvr_kick_prof_begin_submit(struct pvr_kick_prof *prof)
{
   mtx_lock(&prof->mtx);
   pvr_kick_prof_check_reset(prof);
   pvr_kick_prof_drain(prof);
   const uint64_t now_ns = pvr_diag_mono_ns();
   if (now_ns - prof->window_start_ns >= PVR_KICK_PROF_WINDOW_NS)
      pvr_kick_prof_emit(prof, now_ns);
   prof->submit_id++;
   prof->pass = 0U;
   mtx_unlock(&prof->mtx);
}

void pvr_kick_prof_track(struct pvr_kick_prof *prof,
                         const struct pvr_kick_info *info,
                         int sync_fd)
{
   const uint32_t engines = pvr_kick_kinds[info->kind].engines;
   const bool is_kick = info->kind != PVR_KICK_WAIT;

   mtx_lock(&prof->mtx);
   pvr_kick_prof_check_reset(prof);
   if (is_kick) {
      if (prof->pass == 0U || info->job_num != prof->last_job_num)
         prof->pass++;
      prof->last_job_num = info->job_num;
   }

   if (prof->count == PVR_KICK_PROF_RING)
      pvr_kick_prof_drain(prof);
   if (sync_fd < 0 || prof->count == PVR_KICK_PROF_RING) {
      if (sync_fd >= 0)
         close(sync_fd);
      prof->untimed += is_kick;
      prof->untimed_engines |= engines;
      mtx_unlock(&prof->mtx);
      return;
   }

   /* Polling makes the kernel signal the fence from its completion interrupt,
    * rather than when something next looks at it.
    */
   struct pollfd pfd = { .fd = sync_fd, .events = POLLIN };
   (void)poll(&pfd, 1, 0);

   prof->ring[(prof->head + prof->count) % PVR_KICK_PROF_RING] =
      (struct pvr_kick_record){
         .info = *info,
         .submit_id = prof->submit_id,
         .pass = prof->pass,
         .fd = sync_fd,
         .unknown_start =
            (prof->untimed_engines & (info->deps | engines)) != 0U,
      };
   prof->count++;
   prof->untimed_engines &= ~engines;
   mtx_unlock(&prof->mtx);
}
