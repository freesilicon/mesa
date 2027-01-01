/*
 * Copyright © 2026 FreeSilicon.org
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for FreePVRStats diagnostic telemetry wait-reason
 * attribution, nested scope restoration, sub-cmd counters, counter reset,
 * and backward-compatible schema v1 JSON formatting, and for the per-kick GPU
 * profiler (interval math, bounds and fd ownership).
 */

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

/* Answer SYNC_IOC_FILE_INFO for ordinary fds standing in for sync_files. */
static int fake_sync_file_info(int fd, unsigned long request, void *arg);
#define ioctl(_fd, _request, _arg) fake_sync_file_info(_fd, _request, _arg)

#include "../vulkan/volcanic/pvr_volcanic_diag_telemetry.c"

#define CHECK(cond) \
   do { \
      if (!(cond)) { \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
         abort(); \
      } \
   } while (0)

#define MS 1000000ULL

struct fake_fence {
   int status; /* 1 signaled, 0 pending, negative error */
   uint64_t time_ns;
};

static struct fake_fence g_fences[2048];
static int g_null_fd = -1;

static int
fake_sync_file_info(int fd, unsigned long request, void *arg)
{
   struct pvr_sync_file_info_uapi *info = arg;
   CHECK(request == PVR_SYNC_IOC_FILE_INFO);
   CHECK(fd >= 0 && fd < (int)ARRAY_SIZE(g_fences));
   CHECK(info->num_fences >= 1U);
   struct pvr_kick_fence_info_uapi *out = (void *)(uintptr_t)info->sync_fence_info;
   out[0].status = g_fences[fd].status;
   out[0].timestamp_ns = g_fences[fd].time_ns;
   info->num_fences = 1U;
   info->status = g_fences[fd].status;
   return 0;
}

static int
fake_fence_fd(int status, uint64_t time_ns)
{
   const int fd = dup(g_null_fd);
   CHECK(fd >= 0 && fd < (int)ARRAY_SIZE(g_fences));
   g_fences[fd] = (struct fake_fence){ .status = status, .time_ns = time_ns };
   return fd;
}

static int
count_open_fds(void)
{
   int n = 0;
   DIR *dir = opendir("/proc/self/fd");
   CHECK(dir != NULL);
   while (readdir(dir))
      n++;
   closedir(dir);
   return n;
}

static int
track(struct pvr_kick_prof *prof, enum pvr_kick_kind kind, uint32_t deps,
      uint32_t job, uint64_t submit_ns, int status, uint64_t end_ns)
{
   const struct pvr_kick_info info = {
      .submit_ns = submit_ns, .job_num = job, .draws = 7U, .dispatches = 3U,
      .width = 1920U, .height = 1080U, .samples = 1U, .kind = kind,
      .deps = deps, .flags = PVR_KICK_FLAG_BARRIER | PVR_KICK_FLAG_EXTERNAL,
      .geom_hash = { 0xa1U, 0xa2U }, .frag_hash = { 0xf1U, 0xf2U },
   };
   const int fd = fake_fence_fd(status, end_ns);
   pvr_kick_prof_track(prof, &info, fd);
   return fd;
}

static void
track_compute(struct pvr_kick_prof *prof, enum pvr_kick_kind kind,
              uint32_t origins, uint32_t first, uint32_t last,
              uint64_t submit_ns, uint64_t end_ns)
{
   const struct pvr_kick_info info = {
      .submit_ns = submit_ns, .dispatches = 2U, .kind = kind,
      .deps = PVR_KICK_DEP(COMP), .origins = origins,
      .geom_hash = { first, last },
   };
   pvr_kick_prof_track(prof, &info, fake_fence_fd(1, end_ns));
}

/* Ends the window and returns what it logs. */
static void
read_log(struct pvr_kick_prof *prof, char *text, size_t size)
{
   FILE *log = tmpfile();
   CHECK(log != NULL);
   const int saved_stderr = dup(STDERR_FILENO);
   fflush(stderr);
   CHECK(dup2(fileno(log), STDERR_FILENO) >= 0);
   prof->window_start_ns = 0U;
   pvr_kick_prof_begin_submit(prof);
   fflush(stderr);
   CHECK(dup2(saved_stderr, STDERR_FILENO) >= 0);
   close(saved_stderr);
   memset(text, 0, size);
   rewind(log);
   CHECK(fread(text, 1, size - 1U, log) > 0U);
   fclose(log);
   fputs(text, stdout);
}

static void
test_kick_prof_disabled(void)
{
   unsetenv("FREEPVR_KICK_PROFILE");
   CHECK(pvr_kick_prof_create() == NULL);
   setenv("FREEPVR_KICK_PROFILE", "0", 1);
   CHECK(pvr_kick_prof_create() == NULL);
   pvr_kick_prof_destroy(NULL);
}

static void
test_kick_prof_split(void)
{
   static const char *const no_hash[] = { "1", "0", "00000000", "36fb854", "36fb854dd", "0x36fb85" };
   for (uint32_t i = 0U; i < ARRAY_SIZE(no_hash); i++) {
      setenv("FREEPVR_KICK_PROFILE", no_hash[i], 1);
      CHECK(pvr_kick_prof_split_hash() == 0U);
   }
   setenv("FREEPVR_KICK_PROFILE", "36Fb854d", 1);
   CHECK(pvr_kick_prof_split_hash() == 0x36fb854dU);

   struct pvr_kick_prof *prof = pvr_kick_prof_create();
   CHECK(prof != NULL);
   pvr_kick_prof_begin_submit(prof);
   struct pvr_kick_info info = {
      .submit_ns = 100U * MS, .draws = 5U, .width = 1280U, .height = 720U,
      .samples = 1U, .geom_hash = { 1U, 1U }, .frag_hash = { 0xaU, 0xcU },
   };
   uint64_t end_ns = 100U * MS;
   /* The whole render, then two parts with the same shader. */
   for (uint32_t part = 0U; part < 3U; part++) {
      info.part = part;
      if (part != 0U)
         info.frag_hash[1] = 0xaU;
      info.kind = PVR_KICK_GEOM;
      info.deps = PVR_KICK_DEP_ALL;
      pvr_kick_prof_track(prof, &info, fake_fence_fd(1, end_ns += 2U * MS));
      info.kind = PVR_KICK_FRAG_DRAW;
      pvr_kick_prof_track(prof, &info, fake_fence_fd(1, end_ns += (3U + part) * MS));
   }
   static char text[16384];
   read_log(prof, text, sizeof(text));
   CHECK(strstr(text, " fls frag.draw ld=- st=- ms=12.000 n=3 "));
   CHECK(strstr(text, " fs frag.draw ms=3.000 n=1 first=00000001/0000000a"
                      " last=00000001/0000000c rt=1280x720x1 draws=5 ld=- st=-"
                      " tb=0 ld_mb=0.000 st_mb=0.000\n"));
   CHECK(strstr(text, " fs frag.draw ms=4.000 n=1 ") && strstr(text, " part=1\n"));
   CHECK(strstr(text, " fs frag.draw ms=5.000 n=1 ") && strstr(text, " part=2\n"));
   uint32_t geom_lines = 0U;
   for (const char *at = text; (at = strstr(at, " fs geom ms=2.000 n=1 ")); at++)
      geom_lines++;
   CHECK(geom_lines == 2U);
   pvr_kick_prof_destroy(prof);
   unsetenv("FREEPVR_KICK_PROFILE");
}

static void
test_kick_prof_deps(void)
{
   /* Explicit wait_all or firmware prevent_all_overlap waits on all engines. */
   CHECK(pvr_kick_compute_deps(true, false, true, true) == PVR_KICK_DEP_ALL);
   CHECK(pvr_kick_compute_deps(false, true, true, false) == PVR_KICK_DEP_ALL);
   CHECK(pvr_kick_compute_deps(false, true, true, true) == PVR_KICK_DEP_ALL);
   CHECK(pvr_kick_compute_deps(false, true, false, true) == PVR_KICK_DEP_ALL);

   /* Without prevent_all_overlap, overlapping compute/transfer omits FRAG. */
   CHECK(pvr_kick_compute_deps(false, false, true, true) == PVR_KICK_DEP(COMP));
   CHECK(pvr_kick_compute_deps(false, false, true, false) == 0U);
   CHECK(pvr_kick_compute_deps(false, false, false, true) ==
         (PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(COMP)));

   /* Verify FW-wait attribution: a compute kick following a fragment kick with
    * prevent_all_overlap=true charges the fragment wait to wait_ns, not dur_ns.
    */
   setenv("FREEPVR_KICK_PROFILE", "1", 1);
   struct pvr_kick_prof *prof = pvr_kick_prof_create();
   CHECK(prof != NULL);
   pvr_kick_prof_begin_submit(prof);

   track(prof, PVR_KICK_FRAG_DRAW, PVR_KICK_DEP(FRAG), 1U, 100U * MS, 1, 120U * MS);
   track(prof, PVR_KICK_COMP_MAIN,
         pvr_kick_compute_deps(false, false, true, true), 2U, 101U * MS, 1, 104U * MS);
   track(prof, PVR_KICK_COMP_MAIN,
         pvr_kick_compute_deps(false, true, true, true), 3U, 102U * MS, 1, 124U * MS);
   pvr_kick_prof_drain(prof);

   CHECK(prof->stats[PVR_KICK_COMP_MAIN].count == 2U);
   CHECK(prof->stats[PVR_KICK_COMP_MAIN].total_ns == 7U * MS);
   CHECK(prof->top_count == 3U);
   CHECK(prof->top[0].rec.pass == 1U && prof->top[0].dur_ns == 20U * MS &&
         prof->top[0].wait_ns == 0U);
   CHECK(prof->top[1].rec.pass == 3U && prof->top[1].dur_ns == 4U * MS &&
         prof->top[1].wait_ns == 18U * MS);
   CHECK(prof->top[2].rec.pass == 2U && prof->top[2].dur_ns == 3U * MS &&
         prof->top[2].wait_ns == 0U);
   pvr_kick_prof_destroy(prof);
}

static void
test_kick_prof_geom_deps(void)
{
   /* wait_frag_in_geom=true: waits on volcanic_wait_sync (all engines) when
    * lanes are joined, or volcanic_gfx_sync (no concurrent COMP) when open.
    */
   CHECK(pvr_kick_geom_deps(true, false, false, false) == PVR_KICK_DEP_ALL);
   CHECK(pvr_kick_geom_deps(true, false, true, false) == PVR_KICK_DEP_ALL);
   CHECK(pvr_kick_geom_deps(true, false, true, true) == PVR_KICK_DEP_ALL);
   CHECK(pvr_kick_geom_deps(true, true, false, false) ==
         (PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(FRAG)));
   CHECK(pvr_kick_geom_deps(true, true, true, true) ==
         (PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(FRAG)));

   /* wait_frag_in_geom=false: waits on volcanic_geom_wait_sync only when
    * non-NULL; still tracks COMP when volcanic_geom_wait_sync holds a compute
    * pre-pass even while lanes are open.
    */
   CHECK(pvr_kick_geom_deps(false, false, false, false) == PVR_KICK_DEP(GEOM));
   CHECK(pvr_kick_geom_deps(false, true, false, false) == PVR_KICK_DEP(GEOM));
   CHECK(pvr_kick_geom_deps(false, true, true, false) == PVR_KICK_DEP(GEOM));
   CHECK(pvr_kick_geom_deps(false, true, true, true) ==
         (PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(COMP)));
   CHECK(pvr_kick_geom_deps(false, false, true, true) ==
         (PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(COMP)));
   CHECK(pvr_kick_geom_deps(false, false, true, false) == PVR_KICK_DEP(GEOM));

   /* Verify COMP_PRE wait attribution while lanes are open: the wait behind
    * COMP_PRE must be charged to wait_ns, not folded into geom dur_ns.
    */
   setenv("FREEPVR_KICK_PROFILE", "1", 1);
   struct pvr_kick_prof *prof = pvr_kick_prof_create();
   CHECK(prof != NULL);
   CHECK(!pvr_kick_prof_geom_wait_is_comp(prof));
   pvr_kick_prof_set_geom_wait_comp(prof, true);
   CHECK(pvr_kick_prof_geom_wait_is_comp(prof));
   pvr_kick_prof_begin_submit(prof);

   track(prof, PVR_KICK_COMP_PRE, PVR_KICK_DEP(COMP), 1U, 100U * MS, 1,
         120U * MS);
   track(prof, PVR_KICK_GEOM,
         pvr_kick_geom_deps(false, true, true,
                            pvr_kick_prof_geom_wait_is_comp(prof)),
         2U, 101U * MS, 1, 125U * MS);
   pvr_kick_prof_set_geom_wait_comp(prof, false);
   CHECK(!pvr_kick_prof_geom_wait_is_comp(prof));
   pvr_kick_prof_drain(prof);

   CHECK(prof->stats[PVR_KICK_GEOM].count == 1U);
   CHECK(prof->stats[PVR_KICK_GEOM].total_ns == 5U * MS);
   CHECK(prof->top[0].rec.pass == 1U && prof->top[0].dur_ns == 20U * MS &&
         prof->top[0].wait_ns == 0U);
   CHECK(prof->top[1].rec.pass == 2U && prof->top[1].dur_ns == 5U * MS &&
         prof->top[1].wait_ns == 19U * MS);
   pvr_kick_prof_destroy(prof);
   pvr_kick_prof_set_geom_wait_comp(NULL, true);
   CHECK(!pvr_kick_prof_geom_wait_is_comp(NULL));
}

static void
test_kick_prof_histogram(void)
{
   uint32_t prev = 0U;
   for (uint64_t us = 1U; us <= UINT32_MAX; us += us / 37U + 1U) {
      const uint32_t bucket = pvr_kick_hist_bucket(us * 1000U);
      CHECK(bucket >= prev && bucket < PVR_KICK_HIST_BUCKETS);
      prev = bucket;
      const double err =
         (double)pvr_kick_hist_value_ns(bucket) / (us * 1000.0) - 1.0;
      CHECK(us < PVR_KICK_HIST_SUB || (err > -0.035 && err < 0.035));
   }
   CHECK(pvr_kick_hist_bucket(UINT64_MAX) == PVR_KICK_HIST_BUCKETS - 1U);
}

static void
test_kick_prof_intervals(void)
{
   const uint32_t gfx = PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(FRAG);
   const int fds_before = count_open_fds();
   setenv("FREEPVR_KICK_PROFILE", "1", 1);
   struct pvr_kick_prof *prof = pvr_kick_prof_create();
   CHECK(prof != NULL);
   pvr_kick_prof_begin_submit(prof);

   /* All submitted together: each kick is charged from the end of what it
    * waited for, not from submission.
    */
   track(prof, PVR_KICK_GEOM, PVR_KICK_DEP(GEOM), 1U, 100U * MS, 1, 102U * MS);
   track(prof, PVR_KICK_FRAG_DRAW, gfx, 1U, 100U * MS, 1, 112U * MS);
   track(prof, PVR_KICK_GEOM, PVR_KICK_DEP(GEOM), 2U, 100U * MS, 1, 103U * MS);
   track(prof, PVR_KICK_FRAG_CLEAR, gfx, 2U, 100U * MS, 1, 113U * MS);
   /* Compute ordered after everything, then a pre-pass overlapping fragments. */
   track(prof, PVR_KICK_COMP_MAIN, PVR_KICK_DEP_ALL, 3U, 101U * MS, 1, 153U * MS);
   const int pending = track(prof, PVR_KICK_FRAG_DRAW, PVR_KICK_DEP_ALL, 4U,
                             101U * MS, 0, 0U);
   track(prof, PVR_KICK_COMP_PRE, PVR_KICK_DEP(GEOM) | PVR_KICK_DEP(COMP), 5U,
         101U * MS, 1, 154U * MS);
   /* An external wait is not a kick, but delays the start of the next one. */
   track(prof, PVR_KICK_WAIT, 0U, 0U, 0U, 1, 200U * MS);
   track(prof, PVR_KICK_COMP_MAIN, PVR_KICK_DEP_ALL, 6U, 160U * MS, 1, 203U * MS);
   /* Submitted while idle: charged from submission. */
   track(prof, PVR_KICK_COMP_MAIN, PVR_KICK_DEP_ALL, 7U, 300U * MS, 1, 301U * MS);

   pvr_kick_prof_drain(prof);
   CHECK(prof->count == 5U); /* Stops at the pending kick. */
   CHECK(prof->stats[PVR_KICK_GEOM].count == 2U);
   CHECK(prof->stats[PVR_KICK_GEOM].total_ns == 3U * MS);
   CHECK(prof->stats[PVR_KICK_GEOM].max_ns == 2U * MS);
   CHECK(prof->stats[PVR_KICK_FRAG_DRAW].total_ns == 10U * MS);
   CHECK(prof->stats[PVR_KICK_FRAG_CLEAR].total_ns == 1U * MS);
   CHECK(prof->stats[PVR_KICK_COMP_MAIN].total_ns == 40U * MS);

   g_fences[pending] = (struct fake_fence){ .status = 1, .time_ns = 158U * MS };
   pvr_kick_prof_drain(prof);
   CHECK(prof->count == 0U && prof->untimed == 0U);
   CHECK(count_open_fds() == fds_before);
   CHECK(prof->stats[PVR_KICK_FRAG_DRAW].count == 2U);
   CHECK(prof->stats[PVR_KICK_FRAG_DRAW].total_ns == 15U * MS);
   CHECK(prof->stats[PVR_KICK_COMP_PRE].total_ns == 1U * MS);
   CHECK(prof->stats[PVR_KICK_COMP_MAIN].count == 3U);
   CHECK(prof->stats[PVR_KICK_COMP_MAIN].total_ns == 44U * MS);
   CHECK(prof->stats[PVR_KICK_WAIT].count == 0U);

   /* Slowest first, and a pass shares one number between its two kicks. */
   CHECK(prof->top_count == PVR_KICK_PROF_TOP);
   for (uint32_t i = 1U; i < prof->top_count; i++)
      CHECK(prof->top[i - 1U].dur_ns >= prof->top[i].dur_ns);
   CHECK(prof->top[0].dur_ns == 40U * MS);
   CHECK(prof->top[0].rec.pass == 3U && prof->top[0].rec.submit_id == 1U);
   CHECK(prof->top[1].dur_ns == 10U * MS && prof->top[1].rec.pass == 1U);
   CHECK(prof->top[0].wait_ns == 12U * MS && prof->top[1].wait_ns == 2U * MS);

   /* 100..113 and 113..158, then 200..203 and 300..301. The 1 ms geometry kick
    * and the 1 ms pre-pass overlap a fragment kick.
    */
   CHECK(prof->busy_ns == 62U * MS);
   uint64_t total_ns = 0U;
   for (uint32_t i = 0U; i < PVR_KICK_KIND_COUNT; i++)
      total_ns += prof->stats[i].total_ns;
   CHECK(total_ns - prof->busy_ns == 2U * MS);

   /* A failed kick and one without a usable time are never given a duration. */
   track(prof, PVR_KICK_COMP_MAIN, PVR_KICK_DEP_ALL, 8U, 400U * MS, -5, 401U * MS);
   track(prof, PVR_KICK_COMP_MAIN, PVR_KICK_DEP_ALL, 9U, 400U * MS, 1, 0U);
   pvr_kick_prof_drain(prof);
   CHECK(prof->untimed == 2U);
   CHECK(prof->stats[PVR_KICK_COMP_MAIN].count == 3U);

   /* The log is complete, and starts a new window. */
   char text[4096];
   read_log(prof, text, sizeof(text));
   CHECK(strstr(text, " kicks=9 untimed=2 pending=0"
                      " busy_ms=62.000 resets=0(untracked)\n"));
   CHECK(strstr(text, " comp.main n=3 total_ms=44.000 "));
   CHECK(strstr(text, " max_ms=40.000\n"));
   CHECK(strstr(text, " top1 comp.main ms=40.000 submit=1 pass=3 job=3"
                      " rt=1920x1080x1 draws=7 disp=3 flags=bx"
                      " wait_ms=12.000 first=000000a1/000000f1"
                      " last=000000a2/000000f2\n"));
   CHECK(strstr(text, " top5 ") && !strstr(text, " top6 "));
   CHECK(!strstr(text, " wait n=") && !strstr(text, " wait ms="));
   CHECK(prof->top_count == 0U && prof->untimed == 0U);
   CHECK(prof->stats[PVR_KICK_COMP_MAIN].count == 0U);
   CHECK(prof->submit_id == 2U && prof->busy_ns == 0U);

   pvr_kick_prof_destroy(prof);
   CHECK(count_open_fds() == fds_before);
}

/* Compute time is broken down by what it was for, and by shader. */
static void
test_kick_prof_origins(void)
{
   const uint32_t app = PVR_KICK_ORIGIN_APP;
   const uint32_t b2i = PVR_KICK_ORIGIN_B2I;
   const enum pvr_kick_kind comp_main = PVR_KICK_COMP_MAIN;
   struct pvr_kick_prof *prof = pvr_kick_prof_create();
   CHECK(prof != NULL);
   pvr_kick_prof_begin_submit(prof);

   track_compute(prof, comp_main, app, 0xc1U, 0xc2U, 100U * MS, 110U * MS);
   track_compute(prof, comp_main, app, 0xc1U, 0xc2U, 110U * MS, 122U * MS);
   track_compute(prof, comp_main, app, 0xc3U, 0xc3U, 122U * MS, 123U * MS);
   track_compute(prof, comp_main, b2i, 0xd1U, 0xd1U, 123U * MS, 126U * MS);
   track_compute(prof, comp_main, PVR_KICK_ORIGIN_CI, 0xd2U, 0xd2U,
                 126U * MS, 130U * MS);
   track_compute(prof, comp_main, PVR_KICK_ORIGIN_BUF, 0U, 0U,
                 130U * MS, 132U * MS);
   /* Charged once, to the combination. */
   track_compute(prof, comp_main, app | b2i, 0xd1U, 0xc1U, 132U * MS, 139U * MS);
   track_compute(prof, PVR_KICK_COMP_PRE, PVR_KICK_ORIGIN_GS_PRE, 0xe1U, 0xe2U,
                 139U * MS, 144U * MS);
   track(prof, PVR_KICK_GEOM, PVR_KICK_DEP(GEOM), 1U, 144U * MS, 1, 146U * MS);

   char text[8192];
   read_log(prof, text, sizeof(text));
   CHECK(strstr(text, " comp.main n=7 total_ms=39.000 "));
   CHECK(strstr(text, " comp.pre n=1 total_ms=5.000 "));
   CHECK(strstr(text, " src comp.main app ms=23.000 n=3\n"));
   CHECK(strstr(text, " src comp.main b2i ms=3.000 n=1\n"));
   CHECK(strstr(text, " src comp.main ci ms=4.000 n=1\n"));
   CHECK(strstr(text, " src comp.main buf ms=2.000 n=1\n"));
   CHECK(strstr(text, " src comp.main app+b2i ms=7.000 n=1\n"));
   CHECK(strstr(text, " src comp.pre gs_pre ms=5.000 n=1\n"));
   CHECK(!strstr(text, " src geom ") && !strstr(text, " cs geom "));
   CHECK(strstr(text, " cs comp.main app ms=22.000 n=2"
                      " first=000000c1 last=000000c2\n"));
   CHECK(strstr(text, " cs comp.main app ms=1.000 n=1"
                      " first=000000c3 last=000000c3\n"));
   CHECK(strstr(text, " cs comp.main app+b2i ms=7.000 n=1"
                      " first=000000d1 last=000000c1\n"));
   CHECK(strstr(text, " cs comp.pre gs_pre ms=5.000 n=1"
                      " first=000000e1 last=000000e2\n"));
   CHECK(strstr(text, " top1 comp.main ms=12.000 "));
   CHECK(strstr(text, " first=000000c1/00000000 last=000000c2/00000000"
                      " src=app\n"));
   CHECK(strstr(text, " first=000000d1/00000000 last=000000c1/00000000"
                      " src=app+b2i\n"));

   /* The next window starts empty. Its shader table overflows, which must not
    * lose any time from the totals by origin.
    */
   CHECK(prof->shader_count == 0U);
   for (uint32_t i = 0U; i < PVR_KICK_PROF_SHADERS + 10U; i++) {
      track_compute(prof, comp_main, app, 1U + i, 1U + i, (200U + i) * MS,
                    (201U + i) * MS);
   }
   pvr_kick_prof_drain(prof);
   CHECK(prof->shader_count == PVR_KICK_PROF_SHADERS);
   CHECK(prof->origins[comp_main][app].count == PVR_KICK_PROF_SHADERS + 10U);
   CHECK(prof->origins[comp_main][app].total_ns ==
         prof->stats[comp_main].total_ns);

   /* All names fit. */
   char buf[40];
   CHECK(!strcmp(pvr_kick_origin_str((1U << PVR_KICK_ORIGIN_COUNT) - 1U, buf),
                 "app+gs_pre+b2i+ci+i2b+buf+other"));
   CHECK(!strcmp(pvr_kick_origin_str(0U, buf), "-"));
   pvr_kick_prof_destroy(prof);
}

static void
track_pass(struct pvr_kick_prof *prof, uint32_t first, uint32_t last,
           uint32_t size, uint32_t load_mask, uint32_t store_mask,
           uint64_t submit_ns, uint64_t end_ns)
{
   const uint64_t bytes = 4ULL * size * size;
   const struct pvr_kick_info info = {
      .submit_ns = submit_ns, .draws = 3U, .width = size, .height = size,
      .samples = 1U, .kind = PVR_KICK_FRAG_DRAW, .deps = PVR_KICK_DEP(FRAG),
      .geom_hash = { 0xa0U, 0xa0U }, .frag_hash = { first, last },
      .load_mask = load_mask, .store_mask = store_mask,
      .load_bytes = bytes * util_bitcount(load_mask),
      .store_bytes = bytes * util_bitcount(store_mask),
   };
   pvr_kick_prof_track(prof, &info, fake_fence_fd(1, end_ns));
}

/* Fragment time is broken down by tile traffic, and by pass. */
static void
test_kick_prof_frag(void)
{
   const uint32_t z = PVR_KICK_ATT_DEPTH;
   struct pvr_kick_prof *prof = pvr_kick_prof_create();
   CHECK(prof != NULL);
   pvr_kick_prof_begin_submit(prof);

   track_pass(prof, 0xf1U, 0xf2U, 1000U, 0U, 0x3U | z, 100U * MS, 101U * MS);
   track_pass(prof, 0xf3U, 0xf3U, 1000U, 0x1U | z, 0x1U, 101U * MS, 111U * MS);
   track_pass(prof, 0xf3U, 0xf3U, 1000U, 0x1U | z, 0x1U, 111U * MS, 123U * MS);
   /* The same shader with other attachments, or another size, is another pass. */
   track_pass(prof, 0xf3U, 0xf3U, 1000U, 0U, 0x1U, 123U * MS, 126U * MS);
   track_pass(prof, 0xf3U, 0xf3U, 500U, 0U, 0x1U, 126U * MS, 128U * MS);
   track_pass(prof, 0U, 0U, 1000U, PVR_KICK_ATT_DS, PVR_KICK_ATT_DS,
              128U * MS, 132U * MS);
   track_pass(prof, 0xf4U, 0xf4U, 1000U, 0U, 0U, 132U * MS, 137U * MS);
   /* Clears and geometry are only in the totals. */
   track(prof, PVR_KICK_FRAG_CLEAR, PVR_KICK_DEP(FRAG), 1U, 137U * MS, 1, 138U * MS);
   track(prof, PVR_KICK_GEOM, PVR_KICK_DEP(GEOM), 2U, 138U * MS, 1, 139U * MS);

   char text[32768];
   read_log(prof, text, sizeof(text));
   CHECK(strstr(text, " frag.draw n=7 total_ms=37.000 "));
   CHECK(strstr(text, " fls frag.draw ld=- st=- ms=5.000 n=1"
                      " ld_mb=0.000 st_mb=0.000\n"));
   CHECK(strstr(text, " fls frag.draw ld=- st=c ms=5.000 n=2"
                      " ld_mb=0.000 st_mb=5.000\n"));
   CHECK(strstr(text, " fls frag.draw ld=- st=c+ds ms=1.000 n=1"
                      " ld_mb=0.000 st_mb=12.000\n"));
   CHECK(strstr(text, " fls frag.draw ld=c+ds st=c ms=22.000 n=2"
                      " ld_mb=16.000 st_mb=8.000\n"));
   CHECK(strstr(text, " fls frag.draw ld=ds st=ds ms=4.000 n=1"
                      " ld_mb=8.000 st_mb=8.000\n"));
   /* Slowest first. */
   const char *slowest = strstr(text, " fs frag.draw ");
   const char *line = strstr(text, " fs frag.draw ms=22.000 n=2"
                                   " first=000000a0/000000f3"
                                   " last=000000a0/000000f3 rt=1000x1000x1"
                                   " draws=6 ld=c01z st=c01 tb=0"
                                   " ld_mb=16.000 st_mb=8.000\n");
   CHECK(line != NULL && line == slowest);
   CHECK(strstr(text, " fs frag.draw ms=1.000 n=1 first=000000a0/000000f1"
                      " last=000000a0/000000f2 rt=1000x1000x1 draws=3 ld=-"
                      " st=c03z tb=0 ld_mb=0.000 st_mb=12.000\n"));
   CHECK(strstr(text, " rt=500x500x1 draws=3 ld=- st=c01 tb=0"
                      " ld_mb=0.000 st_mb=1.000\n"));
   CHECK(strstr(text, " first=000000a0/00000000 last=000000a0/00000000"
                      " rt=1000x1000x1 draws=3 ld=zs st=zs "));
   CHECK(!strstr(text, " fs frag.draw rest ") && !strstr(text, "frag.clear ld="));
   CHECK(!strstr(text, " fs geom ") && !strstr(text, " fls geom "));

   /* The next window starts empty. More passes than are logged, and then more
    * than are tracked: the rest is summed up, so that no time is lost.
    */
   CHECK(prof->pass_count == 0U);
   const uint32_t count = PVR_KICK_PROF_PASSES + 10U;
   for (uint32_t i = 0U; i < count; i++) {
      track_pass(prof, 1U + i, 1U + i, 1000U, 0U, 0x1U, (200U + 2U * i) * MS,
                 (200U + 2U * i + (i < PVR_KICK_PROF_PASS_LOG ? 2U : 1U)) * MS);
   }
   read_log(prof, text, sizeof(text));
   uint32_t lines = 0U;
   for (const char *at = text; (at = strstr(at, " fs frag.draw ms=")); at++) {
      CHECK(!strncmp(at, " fs frag.draw ms=2.000 n=1 ", 27U));
      lines++;
   }
   CHECK(lines == PVR_KICK_PROF_PASS_LOG);
   char rest[96];
   snprintf(rest, sizeof(rest),
            " fs frag.draw rest ms=%u.000 n=%u ld_mb=0.000 st_mb=%u.000\n",
            count - lines, count - lines, 4U * (count - lines));
   CHECK(strstr(text, rest));
   CHECK(prof->untracked_passes.count == 0U);

   /* All names fit. */
   char buf[8];
   CHECK(!strcmp(pvr_kick_attachments_str(PVR_KICK_ATT_COLORS | PVR_KICK_ATT_DS,
                                          buf), "cffzs"));
   CHECK(!strcmp(pvr_kick_attachments_str(PVR_KICK_ATT_STENCIL, buf), "s"));
   CHECK(!strcmp(pvr_kick_attachments_str(0U, buf), "-"));
   pvr_kick_prof_destroy(prof);
}

/* The firmware reports resets through memory, not through the fence. */
static void
test_kick_prof_resets(void)
{
   uint32_t status[PVR_KICK_RESET_STATUS_DWORDS] = { 0U };
   uint32_t compute_status[PVR_KICK_RESET_STATUS_DWORDS] = { 0U };
   struct pvr_kick_prof *prof = pvr_kick_prof_create();
   CHECK(prof != NULL);
   pvr_kick_prof_set_reset_status(prof, PVR_KICK_CTX_RENDER, status);
   pvr_kick_prof_set_reset_status(prof, PVR_KICK_CTX_COMPUTE, compute_status);
   pvr_kick_prof_begin_submit(prof);

   track(prof, PVR_KICK_GEOM, PVR_KICK_DEP(GEOM), 0U, 100U * MS, 1, 101U * MS);
   pvr_kick_prof_drain(prof);
   CHECK(prof->resets == 0U && !pvr_kick_prof_was_reset(prof, 0U));

   track(prof, PVR_KICK_GEOM, PVR_KICK_DEP(GEOM), 21U, 101U * MS, 1, 155U * MS);
   status[1] = 21U;
   status[0] = 1U;
   pvr_kick_prof_drain(prof);
   CHECK(status[0] == 0U);
   CHECK(prof->resets == 1U && pvr_kick_prof_was_reset(prof, 21U));
   CHECK(!pvr_kick_prof_was_reset(prof, 0U));
   CHECK(prof->top[0].rec.info.job_num == 21U);
   CHECK(prof->top[0].rec.info.flags & PVR_KICK_FLAG_RESET);
   CHECK(!(prof->top[1].rec.info.flags & PVR_KICK_FLAG_RESET));

   /* The compute context has its own status, also for pre-passes. */
   static const enum pvr_kick_kind compute_kinds[] = { PVR_KICK_COMP_MAIN,
                                                       PVR_KICK_COMP_PRE };
   for (uint32_t i = 0U; i < ARRAY_SIZE(compute_kinds); i++) {
      track(prof, compute_kinds[i], PVR_KICK_DEP(COMP), 22U + i,
            (200U + 100U * i) * MS, 1, (260U + 101U * i) * MS);
      compute_status[1] = 22U + i;
      compute_status[0] = 1U;
      pvr_kick_prof_drain(prof);
      CHECK(compute_status[0] == 0U && prof->resets == 2U + i);
      CHECK(prof->top[0].rec.info.job_num == 22U + i);
      CHECK(prof->top[0].rec.info.flags & PVR_KICK_FLAG_RESET);
   }

   /* Only the latest jobs are remembered, and the count is per window. */
   for (uint32_t i = 0U; i < PVR_KICK_PROF_RESETS; i++) {
      status[1] = 30U + i;
      status[0] = 3U;
      pvr_kick_prof_begin_submit(prof);
   }
   CHECK(prof->resets == 3U + PVR_KICK_PROF_RESETS);
   CHECK(!pvr_kick_prof_was_reset(prof, 21U));
   CHECK(pvr_kick_prof_was_reset(prof, 30U));
   pvr_kick_prof_emit(prof, prof->window_start_ns + MS);
   CHECK(prof->resets == 0U && pvr_kick_prof_was_reset(prof, 30U));
   pvr_kick_prof_destroy(prof);
}

static void
test_kick_prof_bounds(void)
{
   const int fds_before = count_open_fds();
   struct pvr_kick_prof *prof = pvr_kick_prof_create();
   CHECK(prof != NULL);

   /* Nothing completes: the ring holds a fixed number of fds, and the rest are
    * closed and counted.
    */
   int first = -1;
   for (uint32_t i = 0U; i < PVR_KICK_PROF_RING + 40U; i++) {
      const int fd = track(prof, PVR_KICK_FRAG_DRAW, PVR_KICK_DEP(FRAG), i,
                           MS, 0, 0U);
      if (i == 0U)
         first = fd;
   }
   CHECK(prof->count == PVR_KICK_PROF_RING && prof->untimed == 40U);
   CHECK(count_open_fds() == fds_before + (int)PVR_KICK_PROF_RING);

   /* The next kick that fits follows an untimed one, so its start is unknown.
    * An independent engine is unaffected, and so is the kick after it.
    */
   for (uint32_t i = 0U; i < ARRAY_SIZE(g_fences); i++)
      g_fences[i] = (struct fake_fence){ .status = 1, .time_ns = 2U * MS };
   CHECK(first >= 0);
   pvr_kick_prof_drain(prof);
   CHECK(prof->count == 0U && count_open_fds() == fds_before);
   track(prof, PVR_KICK_COMP_PRE, PVR_KICK_DEP(COMP), 900U, 2U * MS, 1, 5U * MS);
   track(prof, PVR_KICK_FRAG_DRAW, PVR_KICK_DEP(FRAG), 901U, 2U * MS, 1, 9U * MS);
   track(prof, PVR_KICK_FRAG_DRAW, PVR_KICK_DEP(FRAG), 902U, 2U * MS, 1, 10U * MS);
   pvr_kick_prof_drain(prof);
   CHECK(prof->untimed == 41U);
   CHECK(prof->stats[PVR_KICK_COMP_PRE].total_ns == 3U * MS);
   CHECK(prof->stats[PVR_KICK_FRAG_DRAW].count == PVR_KICK_PROF_RING + 1U);
   CHECK(prof->stats[PVR_KICK_FRAG_DRAW].total_ns == 2U * MS);

   /* A kick without a fence is counted, and destroy closes unsignaled fds. */
   pvr_kick_prof_track(prof, &(struct pvr_kick_info){ .kind = PVR_KICK_GEOM }, -1);
   CHECK(prof->untimed == 42U);
   for (uint32_t i = 0U; i < 3U; i++)
      track(prof, PVR_KICK_GEOM, PVR_KICK_DEP(GEOM), 910U + i, MS, 0, 0U);
   CHECK(count_open_fds() == fds_before + 3);
   pvr_kick_prof_destroy(prof);
   CHECK(count_open_fds() == fds_before);
}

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
      PVR_DIAG_TESS_CDM_READY_ADD();
      PVR_DIAG_TESS_CDM_BLOCKED_ADD(5ULL * 1000000ULL);
      PVR_DIAG_TESS_OVF_TRUE_ADD();
      PVR_DIAG_TESS_REPLAY_ADD();
      PVR_DIAG_TESS_CDM_FALLBACK_ADD();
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
   CHECK(atomic_load_explicit(&g_diag.tess_cdm_ready,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_cdm_blocked,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_cdm_wait_ns,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_ovf_true,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_replay_cnt,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_cdm_fallback,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_mask,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_last,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_mask,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_last,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.fsload_hit,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.fsload_rej_mask,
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
   PVR_DIAG_TESS_CDM_READY_ADD();
   PVR_DIAG_TESS_CDM_READY_ADD();
   PVR_DIAG_TESS_CDM_BLOCKED_ADD(12ULL * 1000000ULL);
   PVR_DIAG_TESS_CDM_BLOCKED_ADD(3ULL * 1000000ULL);
   PVR_DIAG_TESS_OVF_TRUE_ADD();
   PVR_DIAG_TESS_REPLAY_ADD();
   PVR_DIAG_TESS_CDM_FALLBACK_ADD();
   PVR_DIAG_TESS_CDM_FALLBACK_ADD();
   PVR_DIAG_TESS_CDM_FALLBACK_ADD();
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

   const uint32_t fsload_a =
      PVR_DIAG_FSLOAD_REJ_DS_CMP | PVR_DIAG_FSLOAD_REJ_SCISSOR;
   const uint32_t fsload_b = PVR_DIAG_FSLOAD_REJ_DESC_ALIAS;
   PVR_DIAG_FSLOAD_HIT_ADD();
   PVR_DIAG_FSLOAD_HIT_ADD();
   PVR_DIAG_FSLOAD_REJ_ADD(fsload_a);
   PVR_DIAG_FSLOAD_REJ_ADD(fsload_b);
   PVR_DIAG_FSLOAD_REJ_ADD(0U);
   const uint32_t fsload_or = fsload_a | fsload_b;
   CHECK(atomic_load_explicit(&g_diag.fsload_hit,
                              memory_order_relaxed) == 2U);
   CHECK(atomic_load_explicit(&g_diag.fsload_rej_mask,
                              memory_order_relaxed) == fsload_or);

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
   pvr_volcanic_diag_telemetry_tess_guard_blk(PVR_DIAG_TG_OVL_WW);
   pvr_volcanic_diag_telemetry_tess_guard_blk(PVR_DIAG_TG_OVL_RW);
   pvr_volcanic_diag_telemetry_tess_guard_blk(PVR_DIAG_TG_OVL_RW);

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
   char expected_ind_rsn[768];
   snprintf(expected_ind_rsn, sizeof(expected_ind_rsn),
            "\"ind_rsn\":{\"tess_ovf\":2,\"tess_other\":1,"
            "\"gs\":2,\"xfb\":1,\"base\":1,\"barrier\":1,"
            "\"order\":1,\"other\":1,"
            "\"max_tess_ovf_patches\":80,\"max_tess_ovf_lvl\":64,"
            "\"max_tess_ovf_tot_v\":2048,\"max_tess_ovf_tot_i\":6144,"
            "\"tess_ovf_reg_draws\":3,"
            "\"w_args\":1,\"w_comp_gs\":2,\"w_comp_tess\":3,"
            "\"w_tail\":1,\"w_err\":1,"
            "\"spec_rej_mask\":%" PRIu32 ",\"spec_rej_last\":%" PRIu32
            ",\"tess_cdm_ready\":2,\"tess_cdm_blocked\":2"
            ",\"cdm_wait_ms\":15,\"tess_ovf_true\":1"
            ",\"tess_replay_cnt\":1,\"tess_cdm_fallback\":3"
            ",\"tess_blk\":{\"cb\":0,\"ord\":0,\"mw\":0,\"ngfx\":0,"
            "\"wi\":0,\"carg\":0,\"vis\":0,\"nfwr\":0,\"grunk\":0,"
            "\"swunk\":0,\"ww\":1,\"rw\":2,\"perr\":0,\"evict\":0}},",
            rej_or, rej_b);
   CHECK(strstr(line, expected_ind_rsn) != NULL);
   char expected_xfer_rsn[256];
   snprintf(expected_xfer_rsn, sizeof(expected_xfer_rsn),
            "\"xfer_rsn\":{\"cb\":1,\"ci\":2,\"b2i\":3,"
            "\"i2b\":1,\"cc\":1,\"cds\":1,\"fb\":1,\"ub\":1,"
            "\"blt\":1,\"fbcdc_src\":1,\"fbcdc_dst\":2,"
            "\"b2i_rej_mask\":%" PRIu32 ",\"b2i_rej_last\":%" PRIu32 "}"
            ",\"fsload_hit\":2,\"fsload_rej_mask\":%" PRIu32 "}",
            b2i_or, b2i_b, fsload_or);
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
   atomic_store_explicit(&g_diag.tess_cdm_ready, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_cdm_blocked, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_cdm_wait_ns, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_ovf_true, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_replay_cnt, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.tess_cdm_fallback, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.spec_rej_mask, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.spec_rej_last, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.b2i_rej_mask, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.b2i_rej_last, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.fsload_hit, UINT64_MAX,
                         memory_order_relaxed);
   atomic_store_explicit(&g_diag.fsload_rej_mask, UINT64_MAX,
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
   CHECK(atomic_load_explicit(&g_diag.tess_cdm_ready,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_cdm_blocked,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_cdm_wait_ns,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_ovf_true,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_replay_cnt,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.tess_cdm_fallback,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_mask,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.spec_rej_last,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_mask,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.b2i_rej_last,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.fsload_hit,
                              memory_order_relaxed) == 0U);
   CHECK(atomic_load_explicit(&g_diag.fsload_rej_mask,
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

   g_null_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(g_null_fd >= 0);
   test_kick_prof_disabled();
   test_kick_prof_split();
   test_kick_prof_deps();
   test_kick_prof_geom_deps();
   test_kick_prof_histogram();
   test_kick_prof_intervals();
   test_kick_prof_origins();
   test_kick_prof_frag();
   test_kick_prof_resets();
   test_kick_prof_bounds();
   close(g_null_fd);

   printf("pvr_volcanic_diag_telemetry_test: PASS\n");
   return 0;
}
