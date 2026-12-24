/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hwdef/volcanic_hw_defs.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pvr_csb.h"
#include "util/u_math.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "volcanic/pvr_volcanic_csb.h"

#undef NDEBUG
#include <assert.h>

static void test_check(bool cond, const char *expr)
{
   if (!cond) {
      fprintf(stderr, "FAIL: %s\n", expr);
      abort();
   }
}

static void test_provoking_vertex(struct pvr_volcanic_dce_shader_info vs,
                                  struct pvr_volcanic_ppp_single_vp_info ppp)
{
   const VkPrimitiveTopology topologies[] = {
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
      VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
      VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(topologies); i++) {
      const bool fan = topologies[i] == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
      for (unsigned last = 0; last < 2; last++) {
         const uint32_t vertex = pvr_volcanic_flat_vertex(topologies[i], last);
         const uint32_t expected = last ? VOLCANIC_DCE_FLATSHADE_CTRL_LAST :
                                   fan ? VOLCANIC_DCE_FLATSHADE_CTRL_FIRST :
                                         VOLCANIC_DCE_FLATSHADE_CTRL_DEFAULT;
         uint64_t shader[3];
         vs.flatshade_ctrl = vertex;
         pvr_volcanic_pack_dce_shader_state(&vs, shader);
         assert(((shader[0] >> 37) & 3) == expected);

         uint32_t words[23];
         ppp.flatshade_vtx = VOLCANIC_TA_FLATSHADE_VTX_VERTEX_0 + vertex;
         assert(pvr_volcanic_pack_ppp_single_viewport_state(
                   &ppp, words, ARRAY_SIZE(words)) > 18);
         assert(((words[18] >> 7) & 3) == (last ? 3 : fan ? 2 : 1));

         const struct pvr_volcanic_coeff_pds_info info = {
            .smooth = 1, .flat = 1, .flat_vertex = vertex,
         };
         const struct pvr_volcanic_coeff_pds_mapped_info mapped = {
            .flat_vertex = vertex,
            .entry_count = 2,
            .entries = {
               { .src_slot = 1, .count = 1, .persp = true },
               { .src_slot = 2, .dest_cf_set = 1, .count = 1, .flat = true },
            },
         };
         struct pvr_volcanic_compute_pds_prog a, b;
         pvr_volcanic_emit_coeff_pds(&info, &a);
         pvr_volcanic_emit_coeff_pds_mapped(&mapped, &b);
         assert(a.data_size_dw == 4 && b.data_size_dw == 4);
         assert(memcmp(a.data, b.data, 4 * sizeof(uint32_t)) == 0);
         assert(((a.data[0] >> 24) & 3) == VOLCANIC_PDSINST_DOUTI_SHADEMODEL_GOURUAD);
         assert(((a.data[2] >> 24) & 3) == expected);
      }
   }
}

static void test_generated_primitive_id(void)
{
   struct pvr_volcanic_dce_draw_info draw = { .generate_prim_id = true };
   uint64_t words[5];
   pvr_volcanic_pack_dce_draw(&draw, words);
   assert(words[0] & BITFIELD64_BIT(8));

   /* Z, W, generated ID, flat. ID consumes a coefficient set but no
    * vertex slot, so the first export is still at source slot 2.
    */
   const struct pvr_volcanic_coeff_pds_info info = {
      .emit_z = true, .emit_w = true, .emit_prim_id = true, .flat = 1,
   };
   const struct pvr_volcanic_coeff_pds_mapped_info mapped = {
      .emit_z = true, .emit_w = true, .emit_prim_id = true,
      .entry_count = 1,
      .entries = {
         { .src_slot = 2, .dest_cf_set = 3, .count = 1, .flat = true },
      },
   };
   struct pvr_volcanic_compute_pds_prog a, b;
   pvr_volcanic_emit_coeff_pds(&info, &a);
   pvr_volcanic_emit_coeff_pds_mapped(&mapped, &b);
   assert(a.data_size_dw == 8 && b.data_size_dw == 8);
   assert(memcmp(a.data, b.data, 8 * sizeof(uint32_t)) == 0);
   assert(a.data[4] == BITFIELD_BIT(26) && a.data[5] == (2U << 22));
   assert(a.data[6] == 0x0404 && a.data[7] == (BITFIELD_BIT(31) | (3U << 22)));
}

/* A handle entry has a 16-bit QWORD count, so longer streams must be cut into
 * several component streams, each ending with a complete draw.
 */
static void check_dce_stream_split(void)
{
   const uint32_t max = PVR_VOLCANIC_DCE_STREAM_MAX_QWORDS;
   assert(max == 65535U);
   const uint32_t cap = 3U * max;
   uint64_t *qw = calloc(cap, sizeof(*qw));
   uint8_t *draw_end = calloc(cap + 1U, 1U);
   assert(qw && draw_end);

   const uint64_t handle =
      pvr_volcanic_pack_dce_handle_entry(PVR_DEV_ADDR(0x1000), max);
   assert(pvr_csb_unpack(&handle, DCE_HANDLE_ENTRY).qword_count == max);

   /* Three-QWORD draws only, with the cut on either side of the limit. */
   const struct pvr_volcanic_dce_draw_info plain = {
      .arg_desc_count = 1U,
   };
   for (uint32_t pos = 0U; pos < cap; pos += 3U)
      pvr_volcanic_pack_dce_draw(&plain, &qw[pos]);
   assert(pvr_volcanic_dce_stream_split(qw, 1U) == 1U);
   assert(pvr_volcanic_dce_stream_split(qw, max) == max);
   assert(pvr_volcanic_dce_stream_split(qw, max + 1U) == max);
   memmove(&qw[1], qw, (cap - 1U) * sizeof(*qw));
   qw[0] = pvr_volcanic_pack_dce_barrier();
   assert(pvr_volcanic_dce_stream_split(qw, max) == max);
   assert(pvr_volcanic_dce_stream_split(qw, max + 1U) == max - 2U);

   /* Every packet type, at every alignment to the limit. Rectangle and
    * depth-bias payloads carry the draw opcode in their top byte.
    */
   const uint32_t draw_op = VOLCANIC_DCE_OPCODE_DRAW_COMMAND;
   const float draw_like_slope = uif(draw_op << 24);
   for (uint32_t lead = 0U; lead < 64U; lead++) {
      uint32_t total = 0U;
      memset(draw_end, 0, cap + 1U);
      for (uint32_t i = 0U; i < lead; i++)
         qw[total++] = pvr_volcanic_pack_dce_barrier();
      for (uint32_t n = 0U; total + 64U < cap; n++) {
         const uint32_t vps = 1U + n % PVR_VOLCANIC_MAX_VIEWPORTS;
         for (uint32_t t = 0U; t < 2U; t++) {
            qw[total++] = pvr_volcanic_pack_dce_scissor_hdr(vps, t);
            for (uint32_t v = 0U; v < vps; v++)
               qw[total++] = pvr_volcanic_pack_dce_scissor_rect(
                  0U, 64U, 0U, draw_op << 8);
         }
         qw[total++] = pvr_volcanic_pack_dce_sample_mask(0xffffU);
         pvr_volcanic_pack_dce_depth_bias(1.0f, draw_like_slope, 0.0f,
                                          &qw[total]);
         assert(qw[total + 1U] >> 56 == draw_op);
         total += 2U;
         qw[total++] = pvr_volcanic_pack_dce_scissor_dbias_emit(vps, true, true);
         qw[total++] =
            pvr_volcanic_pack_dce_ppp_state_update(PVR_DEV_ADDR(0x1000), 22U);
         const struct pvr_volcanic_dce_shader_info shader = {
            .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
            .present = true,
         };
         pvr_volcanic_pack_dce_shader_state(&shader, &qw[total]);
         total += 3U;
         const struct pvr_volcanic_dce_draw_info draw = {
            .arg_desc_count = 1U,
            .indirect_count_present = n & 1U,
            .multi_draw_present = n & 2U,
         };
         total += pvr_volcanic_pack_dce_draw(&draw, &qw[total]);
         draw_end[total] = 1U;
      }
      /* The terminating PPP update may stand alone after the last cut. */
      qw[total++] =
         pvr_volcanic_pack_dce_ppp_state_update(PVR_DEV_ADDR(0x1000), 3U);

      uint32_t pos = 0U, streams = 0U;
      while (pos < total) {
         const uint32_t len =
            pvr_volcanic_dce_stream_split(&qw[pos], total - pos);
         assert(len > 0U && len <= max);
         pos += len;
         streams++;
         assert(pos == total || draw_end[pos]);
         /* No later draw could have fitted. */
         for (uint32_t q = pos + 1U; pos != total && q <= pos - len + max; q++)
            assert(!draw_end[q]);
      }
      assert(pos == total && streams >= 3U);
   }

   free(draw_end);
   free(qw);
}

int main(void)
{
   check_dce_stream_split();

   test_generated_primitive_id();
   assert(pvr_volcanic_instance_attribute_index(5, 7, 0) == 5);
   assert(pvr_volcanic_instance_attribute_index(5, 7, 1) == 12);
   assert(pvr_volcanic_instance_attribute_index(5, 7, 3) == 7);

   /* Four instance attributes, then the same address rebound with a
    * larger range. Adjacent attributes can straddle the binding end.
    */
   assert(!pvr_volcanic_vertex_base_oob(16, 0, 3, 4));
   assert(pvr_volcanic_vertex_base_oob(16, 0, 4, 4));
   assert(!pvr_volcanic_vertex_base_oob(32, 0, 4, 4));
   assert(pvr_volcanic_vertex_base_oob(16, 4, 3, 4));
   assert(!pvr_volcanic_vertex_base_oob(16, 0, -1, 4));
   assert(!pvr_volcanic_vertex_base_oob(16, 0, UINT32_MAX, 0));
   assert(pvr_volcanic_vertex_base_oob(16, 0, 1u << 30, 4));
   assert(pvr_volcanic_vertex_base_oob(0, 0, 0, 4));
   assert(pvr_volcanic_vertex_base_oob(0, 0, -1, 4));
   assert(pvr_volcanic_vertex_base_oob(16, 16, -1, 0));
   assert(!pvr_volcanic_vertex_base_oob(16, 3, 3, 4));
   assert(pvr_volcanic_vertex_base_oob(16, 0, INT64_C(1) << 62, 4));
   assert(pvr_volcanic_vertex_base_oob(16, 4, INT64_MAX, 4));

   const struct pvr_format_table formats = pvr_arch_get_format_table();
   assert(formats.formats[PIPE_FORMAT_R8_UNORM].pbe_packmode == VOLCANIC_PBESTATE_PACKMODE_U8);
   assert(formats.formats[PIPE_FORMAT_R8_SINT].pbe_packmode == VOLCANIC_PBESTATE_PACKMODE_S8);
   assert(formats.formats[PIPE_FORMAT_R8G8_UINT].pbe_packmode == VOLCANIC_PBESTATE_PACKMODE_U8U8);
   assert(formats.formats[PIPE_FORMAT_R16_FLOAT].pbe_packmode == VOLCANIC_PBESTATE_PACKMODE_F16);
   assert(formats.formats[PIPE_FORMAT_R10G10B10A2_UINT].pbe_packmode == VOLCANIC_PBESTATE_PACKMODE_U32);
   assert(formats.formats[PIPE_FORMAT_R16G16B16A16_FLOAT].pbe_packmode == VOLCANIC_PBESTATE_PACKMODE_F16F16F16F16);
   assert(formats.formats[PIPE_FORMAT_R32G32B32A32_FLOAT].pbe_packmode == VOLCANIC_PBESTATE_PACKMODE_F32F32F32F32);

   /* 1. Volcanic CDM compute kernel packing (ext block type, 8b unified, common size). */
   const struct pvr_volcanic_cdm_kernel_info kinfo = {
      .use_ext_block_type = true,
      .event_object_present = true,
      .pds_seq_dep = true,
      .wg_mode = 2U,
      .usc_unified_size = 160U, /* > 127: proves 8-bit [19:12] widening */
      .pds_temp_size = 4U,
      .pds_data_size = 8U,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY,
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_PDS,
      .usc_common_shared = true,
      .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x1000)),
      .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x2000)),
      .workgroup_x = 16U,
      .workgroup_y = 8U,
      .workgroup_z = 2U,
      .max_instances = 128U,
      .event_type = 1U,
      .usc_common_size = 64U,
      .workgroup_size_x = 128U,
      .workgroup_size_y = 4U,
      .workgroup_size_z = 1U,
   };
   uint32_t cdm_dwords[8] = { 0 };
   pvr_volcanic_pack_cdm_kernel(&kinfo, cdm_dwords);

   struct VOLCANIC_CDMCTRL_KERNEL0 k0 =
      pvr_csb_unpack(&cdm_dwords[0], CDMCTRL_KERNEL0);
   struct VOLCANIC_CDMCTRL_KERNEL1 k1 =
      pvr_csb_unpack(&cdm_dwords[1], CDMCTRL_KERNEL1);
   struct VOLCANIC_CDMCTRL_KERNEL2 k2 =
      pvr_csb_unpack(&cdm_dwords[2], CDMCTRL_KERNEL2);
   struct VOLCANIC_CDMCTRL_KERNEL8 k8 =
      pvr_csb_unpack(&cdm_dwords[6], CDMCTRL_KERNEL8);
   struct VOLCANIC_CDMCTRL_KERNEL9 k9 =
      pvr_csb_unpack(&cdm_dwords[7], CDMCTRL_KERNEL9);

   assert(k0.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL_EXT);
   assert(k0.event_object_present && k0.pds_seq_dep && k0.wg_mode == 2U);
   assert(k0.usc_unified_size == 160U);
   assert(k0.pds_temp_size == 4U);
   assert(k0.pds_data_size == 8U);
   assert(k0.usc_target == VOLCANIC_CDMCTRL_USC_TARGET_ANY);
   assert(k1.data_addr.addr == UINT64_C(0x1000));
   assert(k1.sd_type == VOLCANIC_CDMCTRL_SD_TYPE_PDS);
   assert(k1.usc_common_shared);
   assert(k2.code_addr.addr == UINT64_C(0x2000));
   assert(k8.max_instances == 0U); /* 128 instances encoded as 0 */
   assert(k8.event_type == 1U);
   assert(k8.usc_common_size == 64U);
   assert(k9.workgroup_size_x == 127U);
   assert(k9.workgroup_size_y == 3U);
   assert(k9.workgroup_size_z == 0U);
   assert(!k0.indirect_present && pvr_volcanic_cdm_kernel_dwords(&kinfo) == 8);

   /* An indirect grid replaces three counts with a split 48-bit address.
    * KERNEL8/9 must move with it without touching the following packet.
    */
   struct pvr_volcanic_cdm_kernel_info indirect = kinfo;
   indirect.indirect_addr = PVR_DEV_ADDR(UINT64_C(0x1234abcdef04));
   uint32_t grid[8] = { [7] = 0xdeadbeef };
   assert(pvr_volcanic_cdm_kernel_dwords(&indirect) == 7);
   pvr_volcanic_pack_cdm_kernel(&indirect, grid);
   assert(grid[0] == (cdm_dwords[0] | BITFIELD_BIT(29)));
   assert(grid[3] == 0x1234 && grid[4] == 0xabcdef04);
   assert(grid[5] == cdm_dwords[6] && grid[6] == cdm_dwords[7]);
   assert(grid[7] == 0xdeadbeef);

   /* 1b. Shared-load kernel uses USC_TARGET_ALL and max_instances=1 encoded as 1. */
   struct pvr_volcanic_cdm_kernel_info sh_info = kinfo;
   sh_info.use_ext_block_type = false;
   sh_info.usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL;
   sh_info.sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE;
   sh_info.max_instances = 1U;
   sh_info.event_type = 0U;
   for (unsigned dep = 0; dep <= 1; dep++) {
      sh_info.pds_seq_dep = dep;
      uint32_t sh_dwords[8] = { 0 };
      pvr_volcanic_pack_cdm_kernel(&sh_info, sh_dwords);
      struct VOLCANIC_CDMCTRL_KERNEL0 sh_k0 =
         pvr_csb_unpack(&sh_dwords[0], CDMCTRL_KERNEL0);
      struct VOLCANIC_CDMCTRL_KERNEL1 sh_k1 =
         pvr_csb_unpack(&sh_dwords[1], CDMCTRL_KERNEL1);
      struct VOLCANIC_CDMCTRL_KERNEL8 sh_k8 =
         pvr_csb_unpack(&sh_dwords[6], CDMCTRL_KERNEL8);
      assert(sh_k0.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL);
      assert(sh_k0.usc_target == VOLCANIC_CDMCTRL_USC_TARGET_ALL);
      assert(sh_k0.pds_seq_dep == dep);
      assert(sh_k1.sd_type == VOLCANIC_CDMCTRL_SD_TYPE_NONE);
      assert(sh_k1.usc_common_shared);
      assert(sh_k8.max_instances == 1U);
   }

   /* 1c. 128-invocation WG compute dispatch sets KERNEL0.wg_mode=1 (BIT(20)). */
   const struct pvr_volcanic_cdm_kernel_info wg128_info = {
      .use_ext_block_type = false,
      .event_object_present = false,
      .pds_seq_dep = false,
      .wg_mode = 1U,
      .usc_unified_size = 1U,
      .pds_temp_size = 1U,
      .pds_data_size = 2U,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY,
      .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x1080)),
      .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x10a0)),
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE,
      .usc_common_shared = false,
      .workgroup_x = 0U,
      .workgroup_y = 0U,
      .workgroup_z = 0U,
      .max_instances = 128U,
      .event_type = 2U,
      .usc_common_size = 0U,
      .workgroup_size_x = 128U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };
   uint32_t wg128_dwords[8] = { 0 };
   pvr_volcanic_pack_cdm_kernel(&wg128_info, wg128_dwords);
   assert(wg128_dwords[0] == 0x00101085U);
   assert(wg128_dwords[6] == 0x00001000U);
   assert(wg128_dwords[7] == 0x07f00000U);

   /* 1d. 128-invocation WG with WorkGroupID (usc_unified_size=2, usc_common_size=1
    *     to trigger CDM IF1 == 1 Coeff-Update pass): KERNEL0=0x00102085, KERNEL8=0x00001001.
    */
   struct pvr_volcanic_cdm_kernel_info wg128_coeff_info = wg128_info;
   wg128_coeff_info.usc_unified_size = 2U;
   wg128_coeff_info.usc_common_size = 1U;
   pvr_volcanic_pack_cdm_kernel(&wg128_coeff_info, wg128_dwords);
   assert(wg128_dwords[0] == 0x00102085U);
   assert(wg128_dwords[6] == 0x00001001U);
   assert(wg128_dwords[7] == 0x07f00000U);

   /* 2. Volcanic CDM stream link & terminate round-trip (40-bit VA). */
   const pvr_dev_addr_t link_addr = PVR_DEV_ADDR(UINT64_C(0x8000012340));
   uint32_t link_dwords[2] = { 0 };
   pvr_volcanic_pack_cdm_stream_link(link_addr, link_dwords);

   struct VOLCANIC_CDMCTRL_STREAM_LINK0 l0 =
      pvr_csb_unpack(&link_dwords[0], CDMCTRL_STREAM_LINK0);
   struct VOLCANIC_CDMCTRL_STREAM_LINK1 l1 =
      pvr_csb_unpack(&link_dwords[1], CDMCTRL_STREAM_LINK1);
   assert(l0.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_LINK);
   assert((l0.link_addrmsb.addr | l1.link_addrlsb.addr) == link_addr.addr);

   uint32_t term_word = pvr_volcanic_pack_cdm_terminate();
   struct VOLCANIC_CDMCTRL_STREAM_TERMINATE term =
      pvr_csb_unpack(&term_word, CDMCTRL_STREAM_TERMINATE);
   assert(term.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_TERMINATE);

   /* 2a. Volcanic primary CDM dealloc-fence-and-terminate block (block_type=3
    * + BIT(28)) and DOUTC fence PDS program (BRA !IF1 +2, HALT, DOUTC, HALT).
    */
   uint32_t fence_code[4] = { 0 };
   uint32_t fence_data[4] = { 0 };
   pvr_volcanic_emit_compute_fence_pds(fence_code, fence_data);
   assert(fence_code[0] == 0xdcb40002U);
   assert(fence_code[1] == 0xd2800000U);
   assert(fence_code[2] == 0xf4001003U);
   assert(fence_code[3] == 0xd2800000U);
   assert(fence_data[0] == 1U && fence_data[1] == 0U &&
          fence_data[2] == 0U && fence_data[3] == 0U);

   uint32_t usc_drain_k[8] = { 0 };
   pvr_volcanic_pack_cdm_usc_drain_kernel(
      PVR_DEV_ADDR(UINT64_C(0x1000)),
      PVR_DEV_ADDR(UINT64_C(0x1010)),
      1U,
      usc_drain_k);
   assert(usc_drain_k[0] == 0x00000002U);
   assert(usc_drain_k[1] == 0x0000100aU);
   assert(usc_drain_k[2] == 0x00001010U);
   assert(usc_drain_k[3] == 0U && usc_drain_k[4] == 0U && usc_drain_k[5] == 0U);
   assert(usc_drain_k[6] == 0x02000000U);
   assert(usc_drain_k[7] == 0U);

   uint32_t fence_k[8] = { 0 };
   pvr_volcanic_pack_cdm_fence_kernel(
      PVR_DEV_ADDR(UINT64_C(0x1000)),
      PVR_DEV_ADDR(UINT64_C(0x1010)),
      1U,
      fence_k);
   assert(fence_k[0] == 0xc8000002U);
   assert(fence_k[1] == 0x00001004U);
   assert(fence_k[2] == 0x00001010U);
   assert(fence_k[3] == 0U && fence_k[4] == 0U && fence_k[5] == 0U);
   assert(fence_k[6] == 0x02000000U);
   assert(fence_k[7] == 0U);

   uint32_t term_k[8] = { 0 };
   pvr_volcanic_pack_cdm_terminate_kernel(
      PVR_DEV_ADDR(UINT64_C(0x1000)),
      PVR_DEV_ADDR(UINT64_C(0x1010)),
      1U,
      term_k);
   assert(term_k[0] == 0xd8000002U);
   assert(term_k[1] == 0x00001006U);
   assert(term_k[2] == 0x00001010U);
   assert(term_k[3] == 0U && term_k[4] == 0U && term_k[5] == 0U);
   assert(term_k[6] == 0x02000000U);
   assert(term_k[7] == 0U);

   /* 2b. Volcanic PDS DOUTU & DOUTD exact bit-layout round-trip (volcanic/pds.xml). */
   uint64_t doutu = pvr_volcanic_pack_pds_doutu_src0(
      PVR_DEV_ADDR(UINT64_C(0x12340)), 7U, true, true);
   /* exe_addr >> 2 at [29:0] (NOT Rogue [31:2]!), mode[30]=1,
    * sample_rate[32:31]=FULL, temps = DIV_ROUND_UP(7, 2) = 4 at [39:33].
    */
   assert((doutu & 0x3fffffffULL) == (UINT64_C(0x12340) >> 2));
   assert(((doutu >> 30) & 1ULL) == 1ULL);
   assert(((doutu >> 31) & 1ULL) == 0ULL);
   assert(((doutu >> 32) & 1ULL) == 1ULL);
   assert(((doutu >> 33) & 0x7fULL) == 4ULL);
   struct VOLCANIC_PDSINST_DOUT_FIELDS_DOUTU_SRC0 doutu_u =
      pvr_csb_unpack(&doutu, PDSINST_DOUT_FIELDS_DOUTU_SRC0);
   assert(doutu_u.exe_addr.addr == UINT64_C(0x12340));
   assert(doutu_u.mode && doutu_u.sample_rate == VOLCANIC_PDSINST_DOUTU_SAMPLE_RATE_FULL);
   assert(doutu_u.temps == 4U);

   uint64_t doutd_src0 = 0U;
   uint32_t doutd_src1 = 0U;
   pvr_volcanic_pack_pds_doutd_dma(
      12U,
      4U,
      PVR_DEV_ADDR(UINT64_C(0x8000123456)),
      VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
      true,
      &doutd_src0,
      &doutd_src1);
   /* SRC0: raw 48-bit sbase[47:0] only, upper 16 bits = 0. */
   assert(doutd_src0 == UINT64_C(0x8000123456));
   /* SRC1: last[31]=1, dest[30:28]=1 (COMMON_STORE), doffset[25:13]=12, bsize[11:0]=4. */
   assert(doutd_src1 == (0x80000000U | (1U << 28) | (12U << 13) | 4U));
   /* Compact 8-SH compute shared-load DOUTD (sh0..sh3 SSBO + sh4..sh7 spill BO): 0x90000008. */
   pvr_volcanic_pack_pds_doutd_dma(
      0U,
      8U,
      PVR_DEV_ADDR(UINT64_C(0x8000048000)),
      VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
      true,
      &doutd_src0,
      &doutd_src1);
   assert(doutd_src0 == UINT64_C(0x8000048000) && doutd_src1 == 0x90000008U);
   /* Volcanic DOUT: src1 (9b 32-bit idx) at [19:11], src0 (8b 64-bit idx) at [10:3]. */
   uint32_t doutd_inst = pvr_volcanic_pack_pds_inst_doutd(false, true, 0U, 2U);
   assert(doutd_inst == (0xf0000000U | (1U << 26) | (2U << 11) | (0U << 3)));

   /* 2c. Pure Volcanic compute primary PDS emitter:
    *   - 5-dw shipping IF1 PDS (has_coeff_update=false):
    *     BRA !IF1 +2, DOUTW end=1 wg->data[3]=0x80000347, DOUTW end=0 local->data[4]=0x80000001,
    *     DOUTU cc=1 end=0 (0xf8001002) main_usc, HALT.
    *   - 6-dw 2-stage IF1 PDS (has_coeff_update=true):
    *     BRA !IF1 +3, DOUTW end=0 wg->data[3]=0x80000347, DOUTU end=1 coeff_usc (temps=2, mode=0),
    *     DOUTW end=0 local->data[6]=0x80000001, DOUTU cc=1 end=0 (0xf8001002) main_usc, HALT.
    */
   const uint64_t doutu_nobarrier = pvr_volcanic_pack_pds_doutu_src0(
      PVR_DEV_ADDR(UINT64_C(0x1080)), 6U, false, false);
   assert((doutu_nobarrier & 0x3fffffffULL) == (UINT64_C(0x1080) >> 2));
   assert(((doutu_nobarrier >> 30) & 1ULL) == 0ULL); /* mode=false for non-barrier compute */
   assert(((doutu_nobarrier >> 33) & 0x7fULL) == 3ULL); /* temps=6 -> temps_2reg=3 */
   assert((uint32_t)(doutu_nobarrier & 0xffffffffU) == 0x00000420U);
   assert((uint32_t)(doutu_nobarrier >> 32) == 0x00000006U);

   const struct pvr_volcanic_compute_pds_info cpds_ship_info = {
      .doutu_src0 = doutu_nobarrier,
      .has_coeff_update = false,
      .has_local_id = true,
      .local_id_reg = 0U,
      .has_workgroup_id = true,
      .workgroup_id_reg = 0U,
   };
   struct pvr_volcanic_compute_pds_prog cpds_ship = { 0 };
   pvr_volcanic_emit_compute_pds(&cpds_ship_info, &cpds_ship);
   assert(cpds_ship.code_size_dw == 5U);
   assert(cpds_ship.data_size_dw == 8U);
   assert(cpds_ship.temps_used == 4U);
   assert(DIV_ROUND_UP(cpds_ship.temps_used, 4U) == 1U);
   assert(cpds_ship.data[0] == (uint32_t)(doutu_nobarrier & 0xffffffffU));
   assert(cpds_ship.data[1] == (uint32_t)(doutu_nobarrier >> 32));
   assert(cpds_ship.data[2] == 0U);
   assert(cpds_ship.data[3] == 0x80000347U);
   assert(cpds_ship.data[4] == 0x80000001U);
   assert(cpds_ship.code[0] == 0xdcb40002U); /* BRA !IF1, +2 */
   assert(cpds_ship.code[1] == 0xf4001b01U); /* DOUTW cc=0 end=1 wg */
   assert(cpds_ship.code[2] == 0xf0002301U); /* DOUTW cc=0 end=0 local */
   assert(cpds_ship.code[3] == 0xf8001002U); /* DOUTU cc=1 end=0 main USC (shipping) */
   assert(cpds_ship.code[4] == 0xd2800000U); /* HALT */

   const uint64_t coeff_doutu = pvr_volcanic_pack_pds_doutu_src0(
      PVR_DEV_ADDR(UINT64_C(0x40)), 2U, false, false);
   assert((coeff_doutu & 0x3fffffffULL) == (UINT64_C(0x40) >> 2));
   assert(((coeff_doutu >> 30) & 1ULL) == 0ULL); /* mode=false */
   assert(((coeff_doutu >> 33) & 0x7fULL) == 1ULL); /* temps=2 -> temps_2reg=1 */

   const struct pvr_volcanic_compute_pds_info cpds_info = {
      .doutu_src0 = doutu_nobarrier,
      .coeff_doutu_src0 = coeff_doutu,
      .has_coeff_update = true,
      .has_local_id = true,
      .local_id_reg = 0U,
      .has_workgroup_id = true,
      .workgroup_id_reg = 0U,
   };
   struct pvr_volcanic_compute_pds_prog cpds_prog = { 0 };
   pvr_volcanic_emit_compute_pds(&cpds_info, &cpds_prog);
   assert(cpds_prog.code_size_dw == 6U);
   assert(cpds_prog.data_size_dw == 8U);
   assert(cpds_prog.temps_used == 4U);
   assert(DIV_ROUND_UP(cpds_prog.temps_used, 4U) == 1U);
   assert(cpds_prog.data[0] == (uint32_t)(doutu_nobarrier & 0xffffffffU));
   assert(cpds_prog.data[1] == (uint32_t)(doutu_nobarrier >> 32));
   assert(cpds_prog.data[2] == 0U);
   assert(cpds_prog.data[3] == 0x80000347U); /* wg.xyz -> Coeff task vi0..2 (dest=0 UNIFIED, last=1) */
   assert(cpds_prog.data[4] == (uint32_t)(coeff_doutu & 0xffffffffU));
   assert(cpds_prog.data[5] == (uint32_t)(coeff_doutu >> 32));
   assert(cpds_prog.data[6] == 0x80000001U); /* local_id -> Main task vi0 (UNIFIED, last=1) */
   assert(cpds_prog.data[7] == 0U);
   assert(cpds_prog.code[0] == 0xdcb40003U); /* BRA !IF1, +3 */
   assert(cpds_prog.code[1] == 0xf0001b01U); /* DOUTW cc=0 end=0 wg -> vi0..2 */
   assert(cpds_prog.code[2] == 0xf4001012U); /* DOUTU cc=0 end=1 c64[2] coeff USC */
   assert(cpds_prog.code[3] == 0xf0003301U); /* DOUTW cc=0 end=0 local -> vi0 */
   assert(cpds_prog.code[4] == 0xf8001002U); /* DOUTU cc=1 end=0 c64[0] main USC (shipping) */
   assert(cpds_prog.code[5] == 0xd2800000U); /* HALT */

   /* Coeff-Update USC at exec_offset=0 (coeff_doutu_src0 == 0ULL) must also emit 6-dw PDS. */
   {
      struct pvr_volcanic_compute_pds_info cpds_zero = cpds_info;
      cpds_zero.coeff_doutu_src0 = pvr_volcanic_pack_pds_doutu_src0(
         PVR_DEV_ADDR(UINT64_C(0)), 0U, false, false);
      assert(cpds_zero.coeff_doutu_src0 == 0ULL);
      struct pvr_volcanic_compute_pds_prog zprog = { 0 };
      pvr_volcanic_emit_compute_pds(&cpds_zero, &zprog);
      assert(zprog.code_size_dw == 6U && zprog.data_size_dw == 8U);
      assert(zprog.code[0] == 0xdcb40003U && zprog.code[1] == 0xf0001b01U &&
             zprog.code[2] == 0xf4001012U && zprog.code[3] == 0xf0003301U &&
             zprog.code[4] == 0xf8001002U && zprog.code[5] == 0xd2800000U);
      assert(zprog.data[3] == 0x80000347U && zprog.data[4] == 0U &&
             zprog.data[5] == 0U && zprog.data[6] == 0x80000001U);
   }

   /* CSF4 IF1 compute primary PDS barrier counter zero-init (cs[3]). */
   {
      const uint32_t expect_bar_src1 = pvr_volcanic_pack_pds_doutw_src1(
         0U, 1U << 3U, 2U << (3U * 2U), 3U, true);
      const uint32_t expect_wg_cont = pvr_volcanic_pack_pds_doutw_src1(
         0U, 0x7U, (3U << 4U) | (1U << 2U) | 0U, 3U, false);

      struct pvr_volcanic_compute_pds_info bar_wg = {
         .doutu_src0 = doutu_nobarrier,
         .has_local_id = true,
         .local_id_reg = 0U,
         .has_workgroup_id = true,
         .workgroup_id_reg = 0U,
         .wgid_comps = 3U,
         .wgid_dest = 3U,
         .has_barrier_counter = true,
         .barrier_counter_reg = 3U,
      };
      struct pvr_volcanic_compute_pds_prog bp_wg = { 0 };
      pvr_volcanic_emit_compute_pds(&bar_wg, &bp_wg);
      assert(bp_wg.code_size_dw == 6U && bp_wg.data_size_dw == 8U);
      assert(bp_wg.temps_used == 4U);
      assert(bp_wg.data[2] == 0U);
      assert(bp_wg.data[3] == expect_wg_cont);
      assert(bp_wg.data[4] == expect_bar_src1);
      assert(bp_wg.data[5] == 0x80000001U);
      assert(bp_wg.code[0] == 0xdcb40003U); /* BRA !IF1, +3 */
      assert(bp_wg.code[1] == pvr_volcanic_pack_pds_inst_doutw(
                                 false, false, PVR_VOLCANIC_PDS_REG64_TEMP_BASE, 3U));
      assert(bp_wg.code[2] == pvr_volcanic_pack_pds_inst_doutw(false, true, 0U, 4U));
      assert(bp_wg.code[3] == pvr_volcanic_pack_pds_inst_doutw(
                                 false, false, PVR_VOLCANIC_PDS_REG64_TEMP_BASE, 5U));
      assert(bp_wg.code[4] == 0xf8001002U);
      assert(bp_wg.code[5] == 0xd2800000U);

      struct pvr_volcanic_compute_pds_info bar_only = {
         .doutu_src0 = doutu_nobarrier,
         .has_local_id = true,
         .local_id_reg = 0U,
         .has_workgroup_id = false,
         .has_barrier_counter = true,
         .barrier_counter_reg = 3U,
      };
      struct pvr_volcanic_compute_pds_prog bp_only = { 0 };
      pvr_volcanic_emit_compute_pds(&bar_only, &bp_only);
      assert(bp_only.code_size_dw == 5U && bp_only.data_size_dw == 8U);
      assert(bp_only.temps_used == 2U);
      assert(bp_only.data[2] == 0U);
      assert(bp_only.data[3] == expect_bar_src1);
      assert(bp_only.data[4] == 0x80000001U);
      assert(bp_only.code[0] == 0xdcb40002U); /* BRA !IF1, +2 */
      assert(bp_only.code[1] == pvr_volcanic_pack_pds_inst_doutw(false, true, 0U, 3U));
      assert(bp_only.code[2] == pvr_volcanic_pack_pds_inst_doutw(
                                 false, false, PVR_VOLCANIC_PDS_REG64_TEMP_BASE, 4U));
      assert(bp_only.code[3] == 0xf8001002U);
      assert(bp_only.code[4] == 0xd2800000U);
   }

   /* Stage G4-A 3D PDS emitters (Fragment, EOT, Vertex): mode=0 ALWAYS, 0xF4001002. */
   {
      struct pvr_volcanic_compute_pds_prog fpds = { 0 };
      pvr_volcanic_emit_fragment_pds(
         NULL, PVR_DEV_ADDR(UINT64_C(0x1080)), 6U, false, &fpds);
      assert(fpds.code_size_dw == 1U);
      assert(fpds.code[0] == 0xf4001002U);
      assert(fpds.data_size_dw == 3U);
      assert(fpds.data[0] == ((0x1080U >> 2) & 0x3fffffffU));
      assert((fpds.data[0] & (1U << 30)) == 0U); /* mode=0 (NEVER compute mode=1) */
      assert(fpds.data[1] == ((6U + 1U) & 0xfeU));
      assert(fpds.data[2] == 0U);
      assert(fpds.temps_used == 0U);

      struct pvr_volcanic_compute_pds_prog epds = { 0 };
      pvr_volcanic_emit_eot_pds(NULL, PVR_DEV_ADDR(UINT64_C(0x2000)), 4U, &epds);
      assert(epds.code_size_dw == 1U && epds.code[0] == 0xf4001002U);
      assert(epds.data_size_dw == 3U);
      assert(epds.data[0] == (0x2000U >> 2));
      assert(epds.data[1] == ((4U + 1U) & 0xfeU));
      assert(epds.data[2] == 0U);

      struct pvr_volcanic_compute_pds_prog vpds0 = { 0 };
      const struct pvr_volcanic_vertex_pds_info vinfo0 = {
         .usc_exec_offset = PVR_DEV_ADDR(UINT64_C(0x400)),
         .usc_temps = 3U,
      };
      pvr_volcanic_emit_vertex_pds(NULL, &vinfo0, &vpds0);
      assert(vpds0.code_size_dw == 1U && vpds0.code[0] == 0xfc003012U);
      assert(vpds0.data_size_dw == 3U && vpds0.data[0] == (0x400U >> 2));
      assert(vpds0.data[1] == 4U && vpds0.data[2] == 0U);
      assert(vpds0.temps_used == 0U);

      struct pvr_volcanic_compute_pds_prog vpds1 = { 0 };
      const struct pvr_volcanic_vertex_pds_info vinfo1 = {
         .usc_exec_offset = PVR_DEV_ADDR(UINT64_C(0x400)),
         .usc_temps = 3U,
         .has_vertex_id = true,
         .vertex_id_reg = 0U,
      };
      pvr_volcanic_emit_vertex_pds(NULL, &vinfo1, &vpds1);
      /* Silicon-proven shipping 2-dw VS-PDS (Stage G4-A victory lock). */
      assert(vpds1.code_size_dw == 2U);
      assert(vpds1.code[0] == 0xf0002301U); /* DOUTW temp64[0] -> c32[4] (vi0) */
      assert(vpds1.code[1] == 0xfc00281aU); /* DOUTU cc=1 end=1 c64[3] -> c32[5] */
      assert(vpds1.data_size_dw == 4U);
      assert(vpds1.data[0] == 0x80000001U); /* DOUTW SRC1 (vi0, UNIFIED, last=1) */
      assert(vpds1.data[1] == 0U); /* DOUTU_SRC1 */
      assert(vpds1.data[2] == (0x400U >> 2)); /* DOUTU_SRC0 task_lo */
      assert(vpds1.data[3] == 4U); /* DOUTU_SRC0 task_hi (temps=3 -> 2) */
      assert(vpds1.temps_used == 2U);

      /* Volcanic C-series (BVNC 70.3.2448.1042, cdm_control_stream_format == 4):
       * all 5 3D PDS emitters use unshifted USC byte offsets + temps_2reg << 35.
       */
      struct pvr_device_info dev70;
      assert(pvr_device_info_init(&dev70, PVR_BVNC_PACK(70, 3, 2448, 1042)) == 0);

      struct pvr_volcanic_compute_pds_prog fpds70 = { 0 };
      pvr_volcanic_emit_fragment_pds(
         &dev70, PVR_DEV_ADDR(UINT64_C(0x210180)), 6U, true, &fpds70);
      assert(fpds70.code_size_dw == 1U && fpds70.code[0] == 0xf4001002U);
      assert(fpds70.data[0] == 0x210180U);
      assert(fpds70.data[1] == ((2U << 1) | (3U << 3))); /* DOUTU_SAMPLE_RATE_FULL<<33 | temps_2reg<<35 */
      assert(fpds70.data[2] == 0U);

      struct pvr_volcanic_compute_pds_prog epds70 = { 0 };
      pvr_volcanic_emit_eot_pds(&dev70, PVR_DEV_ADDR(UINT64_C(0x210100)), 4U, &epds70);
      assert(epds70.data[0] == 0x210100U);
      assert(epds70.data[1] == (2U << 3));

      struct pvr_volcanic_compute_pds_prog vpds70 = { 0 };
      const struct pvr_volcanic_vertex_pds_info vinfo70 = {
         .usc_exec_offset = PVR_DEV_ADDR(UINT64_C(0x210200)),
         .usc_temps = 3U,
         .has_vertex_id = true,
         .vertex_id_reg = 0U,
      };
      pvr_volcanic_emit_vertex_pds(&dev70, &vinfo70, &vpds70);
      assert(vpds70.data[2] == 0x210200U);
      assert(vpds70.data[3] == (2U << 3));

      struct pvr_volcanic_compute_pds_prog vbo70_1 = { 0 };
      const struct pvr_volcanic_vertex_vbo_info vi70_1 = {
         .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x123456780)),
         .stride = 32U,
         .usc_exec_offset = PVR_DEV_ADDR(UINT64_C(0x210200)),
         .usc_temps = 3U,
      };
      pvr_volcanic_emit_vertex_pds_vbo(&dev70, &vi70_1, &vbo70_1);
      assert(vbo70_1.data[6] == 0x210200U && vbo70_1.data[7] == (2U << 3));

      struct pvr_volcanic_compute_pds_prog vbo70_2 = { 0 };
      struct pvr_volcanic_vertex_vbo_info vi70_2 = vi70_1;
      vi70_2.stride = 40U;
      pvr_volcanic_emit_vertex_pds_vbo(&dev70, &vi70_2, &vbo70_2);
      assert(vbo70_2.data[10] == 0x210200U && vbo70_2.data[11] == (2U << 3));

      struct pvr_volcanic_compute_pds_prog vm70 = { 0 };
      const struct pvr_volcanic_vertex_vbo_dma dma70 = {
         .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x8000)),
         .stride = 16U,
         .copy_dwords = 4U,
         .dst_vi_offset = 0U,
      };
      pvr_volcanic_emit_vertex_pds_vbo_multi(&dev70, &dma70, 1U, &vinfo70, 0U, 0U, &vm70);
      assert(vm70.data[2U * 3U + 0U] == 0x210200U &&
             vm70.data[2U * 3U + 1U] == (2U << 3));
   }

   /* Verify opt-in PVR_VOLCANIC_WGID_DEST=1|2|3 override on BOTH 5-dw shipping and 6-dw IF1 PDS. */
   const struct {
      const char *val;
      uint32_t expected_data3;
   } wgid_dest_cases[] = {
      { "1", 0x90000347U },
      { "2", 0xa0000347U },
      { "3", 0xb0000347U },
   };
   for (unsigned di = 0; di < ARRAY_SIZE(wgid_dest_cases); ++di) {
      struct pvr_volcanic_compute_pds_prog dprog = { 0 };
      struct pvr_volcanic_compute_pds_prog dship = { 0 };
      assert(setenv("PVR_VOLCANIC_WGID_DEST", wgid_dest_cases[di].val, 1) == 0);
      pvr_volcanic_emit_compute_pds(&cpds_ship_info, &dship);
      assert(dship.code_size_dw == 5U);
      assert(dship.code[0] == 0xdcb40002U && dship.code[1] == 0xf4001b01U &&
             dship.code[2] == 0xf0002301U && dship.code[3] == 0xf8001002U &&
             dship.code[4] == 0xd2800000U);
      assert(dship.data[3] == wgid_dest_cases[di].expected_data3);
      assert(dship.data[4] == 0x80000001U);

      pvr_volcanic_emit_compute_pds(&cpds_info, &dprog);
      assert(dprog.code_size_dw == 6U);
      assert(dprog.code[0] == 0xdcb40003U && dprog.code[1] == 0xf0001b01U &&
             dprog.code[2] == 0xf4001012U && dprog.code[3] == 0xf0003301U &&
             dprog.code[4] == 0xf8001002U && dprog.code[5] == 0xd2800000U);
      assert(dprog.data[3] == wgid_dest_cases[di].expected_data3);
      assert(dprog.data[6] == 0x80000001U);
   }
   assert(unsetenv("PVR_VOLCANIC_WGID_DEST") == 0);

   /* Verify opt-in PVR_VOLCANIC_WGID_VI_DIRECT=1 (5-dw PDS data[3]=0x80000d0e). */
   {
      struct pvr_volcanic_compute_pds_prog vprog = { 0 };
      assert(setenv("PVR_VOLCANIC_WGID_VI_DIRECT", "1", 1) == 0);
      pvr_volcanic_emit_compute_pds(&cpds_ship_info, &vprog);
      assert(vprog.code_size_dw == 5U && vprog.data_size_dw == 8U);
      assert(vprog.code[0] == 0xdcb40002U && vprog.code[1] == 0xf4001b01U &&
             vprog.code[2] == 0xf0002301U && vprog.code[3] == 0xf8001002U &&
             vprog.code[4] == 0xd2800000U);
      assert(vprog.data[3] == 0x80000d0eU && vprog.data[4] == 0x80000001U);
      assert(unsetenv("PVR_VOLCANIC_WGID_VI_DIRECT") == 0);
   }

   /* Verify opt-in PVR_VOLCANIC_PDS_IF1_BRA=<hex> branch word override. */
   {
      struct pvr_volcanic_compute_pds_prog bprog = { 0 };
      assert(setenv("PVR_VOLCANIC_PDS_IF1_BRA", "d4b40003", 1) == 0);
      pvr_volcanic_emit_compute_pds(&cpds_info, &bprog);
      assert(bprog.code_size_dw == 6U);
      assert(bprog.code[0] == 0xd4b40003U && bprog.code[1] == 0xf0001b01U &&
             bprog.code[2] == 0xf4001012U && bprog.code[3] == 0xf0003301U &&
             bprog.code[4] == 0xf8001002U && bprog.code[5] == 0xd2800000U);
      assert(bprog.data[3] == 0x80000347U && bprog.data[6] == 0x80000001U);
      assert(unsetenv("PVR_VOLCANIC_PDS_IF1_BRA") == 0);
   }

   /* Verify opt-in Retest #47 toggles: PVR_VOLCANIC_WGID_1COMP=1 (0x80000001)
    * and PVR_VOLCANIC_WGID_SRC0_TEMP1=1 (temp64[1] -> 0xf0001b09).
    */
   {
      struct pvr_volcanic_compute_pds_prog p1 = { 0 };
      assert(setenv("PVR_VOLCANIC_WGID_1COMP", "1", 1) == 0);
      pvr_volcanic_emit_compute_pds(&cpds_info, &p1);
      assert(p1.code_size_dw == 6U && p1.data_size_dw == 8U);
      assert(p1.code[0] == 0xdcb40003U && p1.code[1] == 0xf0001b01U &&
             p1.code[2] == 0xf4001012U && p1.code[3] == 0xf0003301U &&
             p1.code[4] == 0xf8001002U && p1.code[5] == 0xd2800000U);
      assert(p1.data[3] == 0x80000001U && p1.data[6] == 0x80000001U);

      assert(setenv("PVR_VOLCANIC_WGID_SRC0_TEMP1", "1", 1) == 0);
      struct pvr_volcanic_compute_pds_prog p2 = { 0 };
      pvr_volcanic_emit_compute_pds(&cpds_info, &p2);
      assert(p2.code_size_dw == 6U && p2.data_size_dw == 8U);
      assert(p2.code[1] == 0xf0001b09U && p2.code[4] == 0xf8001002U);
      assert(p2.data[3] == 0x80000001U && p2.data[6] == 0x80000001U);
      assert(unsetenv("PVR_VOLCANIC_WGID_1COMP") == 0);

      struct pvr_volcanic_compute_pds_prog p3 = { 0 };
      pvr_volcanic_emit_compute_pds(&cpds_info, &p3);
      assert(p3.code_size_dw == 6U && p3.code[1] == 0xf0001b09U);
      assert(p3.data[3] == 0x80000347U && p3.data[6] == 0x80000001U);
      assert(unsetenv("PVR_VOLCANIC_WGID_SRC0_TEMP1") == 0);

   }

   /* 3. Volcanic TEXSTATE 32K (15b w/h), raw byte VA, smpcnt[7:6], WORD3, SAMPLER_WORD1. */
   const struct pvr_volcanic_tex_image_info tinfo = {
      .width = 32768U, /* proves 15-bit width [41:27] */
      .height = 2424U,
      .depth = 1U,
      .stride = 1088U,
      .texformat = VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8,
      .textype = VOLCANIC_TEXSTATE_TEXTYPE_2D,
      .num_mip_levels = 1U,
      .baselevel = 0U,
      .smpcnt = VOLCANIC_TEXSTATE_SMPCNT_4X,
      .fmt_flags = 2U,
      .mipmaps_present = false,
      .srgb = true,
      .texaddr = PVR_DEV_ADDR(UINT64_C(0x8000040003)), /* raw byte VA (unaligned!) */
   };
   uint64_t tex_words[4] = { 0 };
   pvr_volcanic_pack_tex_image_words(&tinfo, tex_words);

   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 w0 =
      pvr_csb_unpack(&tex_words[0], TEXSTATE_IMAGE_WORD0);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD1 w1 =
      pvr_csb_unpack(&tex_words[1], TEXSTATE_IMAGE_WORD1);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD2 w2 =
      pvr_csb_unpack(&tex_words[2], TEXSTATE_IMAGE_WORD2);

   assert(w0.width == 32767U && w0.height == 2423U);
   assert(((tex_words[0] >> 27) & 0x7fffU) == 32767U);
   assert(((tex_words[0] >> 42) & 0x7fffU) == 2423U);
   /* Packet 51: RGBA8 TAG format is 0x0c (VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8). */
   assert(((tex_words[0] >> 15) & 0xffU) == 0x0cU);
   assert(w0.textype == VOLCANIC_TEXSTATE_TEXTYPE_2D);
   assert(w1.alpha_msb);
   assert(w1.texaddr.addr == UINT64_C(0x8000040003));
   assert(!w1.srgb_or_aux_flag);
   assert(w2.twocomp_gamma == VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_R);
   assert(w2.num_mip_levels == 0U); /* levels - 1 (Packet 47 §5) */
   assert(w2.smpcnt == VOLCANIC_TEXSTATE_SMPCNT_4X);
   assert(((tex_words[2] >> 6) & 3U) == 2U); /* 4x MSAA */
   assert(w2.fmt_flags == 2U);
   assert(tex_words[3] == 0ULL); /* uncompressed single-plane WORD3 */

   uint64_t stride_words[4] = { 0 };
   pvr_volcanic_pack_tex_stride_image_words(&tinfo, stride_words);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 sw0 =
      pvr_csb_unpack(&stride_words[0], TEXSTATE_IMAGE_WORD0);
   struct VOLCANIC_TEXSTATE_STRIDE_IMAGE_WORD1 sw1 =
      pvr_csb_unpack(&stride_words[1], TEXSTATE_STRIDE_IMAGE_WORD1);
   assert(sw0.textype == VOLCANIC_TEXSTATE_TEXTYPE_STRIDE);
   assert(((stride_words[0] >> 15) & 0xffU) == 0x0cU);
   assert(sw1.alpha_msb);
   assert(sw1.stride == 1087U);
   assert(sw1.texaddr.addr == UINT64_C(0x8000040003));
   assert(stride_words[3] == 0ULL);

   uint64_t tex_w3 = pvr_volcanic_pack_tex_image_word3(
      VOLCANIC_TEXSTATE_FBC_MODE_DIRECT_8X8,
      true,
      3U,
      PVR_DEV_ADDR(UINT64_C(0x8000080001)));
   struct VOLCANIC_TEXSTATE_IMAGE_WORD3 w3 =
      pvr_csb_unpack(&tex_w3, TEXSTATE_IMAGE_WORD3);
   assert(w3.fbc_mode == VOLCANIC_TEXSTATE_FBC_MODE_DIRECT_8X8);
   assert(w3.astc_flag);
   assert(w3.yuv_chroma_flags == 3U);
   assert(w3.plane3_addr_low.addr == UINT64_C(0x8000080001));

   /* Multi-planar YCbCr packing: CSC index + plane2 in WORD2, plane3 + flags in WORD3. */
   const struct pvr_volcanic_tex_image_info yinfo = {
      .width = 16U,
      .height = 16U,
      .depth = 1U,
      .stride = 16U,
      .texformat = VOLCANIC_TEXSTATE_FORMAT_YUV420_3PLANE,
      .textype = VOLCANIC_TEXSTATE_TEXTYPE_STRIDE,
      .num_mip_levels = 1U,
      .texaddr = PVR_DEV_ADDR(UINT64_C(0x100000)),
      .csc_coeff_index = 4U,
      .yuv_chroma_flags = 1U,
      .plane2_addr = PVR_DEV_ADDR(UINT64_C(0x100100)),
      .plane3_addr = PVR_DEV_ADDR(UINT64_C(0x100140)),
   };
   uint64_t ywords[4] = { 0 };
   pvr_volcanic_pack_tex_stride_image_words(&yinfo, ywords);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD2 yw2 =
      pvr_csb_unpack(&ywords[2], TEXSTATE_IMAGE_WORD2);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD3 yw3 =
      pvr_csb_unpack(&ywords[3], TEXSTATE_IMAGE_WORD3);
   assert(yw2.csc_coeff_index == 4U);
   assert(yw2.plane2_addr_low.addr == UINT64_C(0x100100));
   assert(yw2.plane2_addr_top == 0U);
   assert(yw3.yuv_chroma_flags == 1U);
   assert(yw3.plane3_addr_low.addr == UINT64_C(0x100140));
   assert(yw3.plane3_addr_top == 0U);

   uint64_t smp_word0 = pvr_volcanic_pack_tex_sampler_point_clamp(true);
   struct VOLCANIC_TEXSTATE_SAMPLER_WORD0 smp0 =
      pvr_csb_unpack(&smp_word0, TEXSTATE_SAMPLER_WORD0);
   assert(smp0.addrmode_u == VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE);
   assert(smp0.non_normalized_coords);

   uint64_t smp_word1 = pvr_volcanic_pack_tex_sampler_word1(0x3a5U);
   struct VOLCANIC_TEXSTATE_SAMPLER_WORD1 smp1 =
      pvr_csb_unpack(&smp_word1, TEXSTATE_SAMPLER_WORD1);
   assert(smp1.bordercolor_index == 0x3a5U);

   /* 3b. G4-B.2 stride fixture (Packet 47 §5): 64x64 RGBA8, VA 0x123456780. */
   const struct pvr_volcanic_tex_image_info g4b2_info = {
      .width = 64U,
      .height = 64U,
      .depth = 1U,
      .stride = 64U,
      .texformat = VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8,
      .textype = VOLCANIC_TEXSTATE_TEXTYPE_STRIDE,
      .num_mip_levels = 1U,
      .baselevel = 0U,
      .smpcnt = VOLCANIC_TEXSTATE_SMPCNT_1X,
      .texaddr = PVR_DEV_ADDR(UINT64_C(0x123456780)),
   };
   uint64_t g4b2_words[4] = { 0 };
   pvr_volcanic_pack_tex_stride_image_words(&g4b2_info, g4b2_words);
   assert(g4b2_words[0] == UINT64_C(0x0000fc01f806029c));
   assert(g4b2_words[1] == UINT64_C(0x400fc00123456780));
   assert(g4b2_words[2] == UINT64_C(0x0000000000000000));
   assert(g4b2_words[3] == UINT64_C(0x0000000000000000));
   assert(pvr_volcanic_pack_tex_sampler_point_clamp(false) ==
          UINT64_C(0x0012400000000fff));
   assert(pvr_volcanic_pack_tex_sampler_word1(0U) == 0ULL);

   /* 3c. BC1-BC7/BC6H multi-mip TEXSTATE packing (mipLevels >= 2, POT & NPOT). */
   {
      static const struct {
         VkFormat vk_fmt;
         uint32_t hw_fmt;
         bool srgb;
      } bcn_cases[] = {
         { VK_FORMAT_BC1_RGB_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC1, false },
         { VK_FORMAT_BC1_RGB_SRGB_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC1, true },
         { VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC1, false },
         { VK_FORMAT_BC1_RGBA_SRGB_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC1, true },
         { VK_FORMAT_BC2_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC2, false },
         { VK_FORMAT_BC2_SRGB_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC2, true },
         { VK_FORMAT_BC3_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC3, false },
         { VK_FORMAT_BC3_SRGB_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC3, true },
         { VK_FORMAT_BC4_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC4, false },
         { VK_FORMAT_BC5_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC5, false },
         { VK_FORMAT_BC6H_UFLOAT_BLOCK, VOLCANIC_TEXSTATE_FORMAT_F16F16F16F16, false },
         { VK_FORMAT_BC6H_SFLOAT_BLOCK, VOLCANIC_TEXSTATE_FORMAT_F16F16F16F16, false },
         { VK_FORMAT_BC7_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8, false },
         { VK_FORMAT_BC7_SRGB_BLOCK, VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8, true },
      };
      static const struct {
         uint32_t width, height, mips, base_mip, view_mips, layers;
      } mip_shapes[] = {
         { 64U, 64U, 2U, 0U, 2U, 1U },
         { 64U, 64U, 4U, 1U, 3U, 1U },
         { 24U, 12U, 4U, 0U, 4U, 1U },
         { 10U,  6U, 3U, 1U, 2U, 1U },
         { 13U,  9U, 4U, 0U, 4U, 3U },
      };
      for (uint32_t fi = 0U; fi < ARRAY_SIZE(bcn_cases); fi++) {
         for (uint32_t si = 0U; si < ARRAY_SIZE(mip_shapes); si++) {
            const struct pvr_volcanic_tex_image_info binfo = {
               .width = mip_shapes[si].width,
               .height = mip_shapes[si].height,
               .depth = mip_shapes[si].layers,
               .stride = util_next_power_of_two(mip_shapes[si].width),
               .texformat = bcn_cases[fi].hw_fmt,
               .textype = VOLCANIC_TEXSTATE_TEXTYPE_2D,
               .num_mip_levels = mip_shapes[si].view_mips,
               .baselevel = mip_shapes[si].base_mip,
               .smpcnt = VOLCANIC_TEXSTATE_SMPCNT_1X,
               .mipmaps_present = mip_shapes[si].mips > 1U,
               .srgb = bcn_cases[fi].srgb,
               .texaddr = PVR_DEV_ADDR(UINT64_C(0x123456000)),
            };
            uint64_t bw[4] = { 0 };
            pvr_volcanic_pack_tex_image_words(&binfo, bw);
            struct VOLCANIC_TEXSTATE_IMAGE_WORD0 bw0 =
               pvr_csb_unpack(&bw[0], TEXSTATE_IMAGE_WORD0);
            struct VOLCANIC_TEXSTATE_IMAGE_WORD1 bw1 =
               pvr_csb_unpack(&bw[1], TEXSTATE_IMAGE_WORD1);
            struct VOLCANIC_TEXSTATE_IMAGE_WORD2 bw2 =
               pvr_csb_unpack(&bw[2], TEXSTATE_IMAGE_WORD2);
            assert(bw0.width == mip_shapes[si].width - 1U);
            assert(bw0.height == mip_shapes[si].height - 1U);
            assert(bw0.texformat == bcn_cases[fi].hw_fmt);
            assert(bw1.mipmaps_present);
            assert(bw1.depth == binfo.depth - 1U);
            assert(!bw1.srgb_or_aux_flag);
            assert(bw2.twocomp_gamma == (bcn_cases[fi].srgb
                                            ? VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_R
                                            : VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_OFF));
            assert(bw2.num_mip_levels == mip_shapes[si].view_mips - 1U);
            assert(bw2.baselevel == mip_shapes[si].base_mip);
         }
      }
   }

   /* G4-B.2 texture descriptor PDS (Packet 47 §4). */
   struct pvr_volcanic_compute_pds_prog tex_pds = { 0 };
   pvr_volcanic_emit_texture_pds(PVR_DEV_ADDR(UINT64_C(0x123456780)),
                                  &tex_pds);
   assert(tex_pds.code_size_dw == 1U && tex_pds.code[0] == 0xf4001000U);
   assert(tex_pds.data_size_dw == 4U);
   assert(tex_pds.data[0] == 0x23456780U && tex_pds.data[1] == 0x00000001U);
   assert(tex_pds.data[2] == 0x9000000cU && tex_pds.data[3] == 0U);
   assert(tex_pds.temps_used == 1U);

   /* G4-B.2 PSTBL entry1: 18 CF dw + 4 tex data dw + 4 coeff data dw + 48 unified B. */
   uint64_t g4b2_ps_entry[2] = { 0 };
   pvr_volcanic_pack_pixel_shader_table_entry(PVR_DEV_ADDR(0x1230U),
                                              PVR_DEV_ADDR(0x2400U),
                                              PVR_DEV_ADDR(0x0000U),
                                              4U,
                                              4U,
                                              48U,
                                              18U,
                                              g4b2_ps_entry);
   assert((g4b2_ps_entry[0] >> 28 & 0xfffffffU) == (0x2400U >> 4));
   assert((g4b2_ps_entry[1] & 0xffffffffU) == 0x08400901U);

   /* 4. Volcanic PBESTATE (STATE_WORD0..2 raw byte VA + emptytile + REG_WORD0..2). */
   uint32_t pbe_word0 =
      pvr_volcanic_pack_pbe_state_word0(PVR_DEV_ADDR(UINT64_C(0x100003)));
   assert(pbe_word0 == 0x100003U); /* raw byte VA, shift=0 */

   const struct pvr_volcanic_pbe_info empty_pbe = { .emptytile = true };
   uint32_t empty_sw[3] = { 0 };
   pvr_volcanic_pack_pbe_state_words(&empty_pbe, empty_sw);
   assert(empty_sw[0] == 0U && empty_sw[1] == 0x4000U && empty_sw[2] == 0U);

   const struct pvr_volcanic_pbe_info pbe_info = {
      .surface_addr = PVR_DEV_ADDR(UINT64_C(0x8000100005)),
      .packmode = VOLCANIC_PBESTATE_PACKMODE_U8U8U8U8,
      .mrt_index = 2U,
      .source_pos = VOLCANIC_PBESTATE_SOURCE_POS_START_BIT32,
      .source_format = VOLCANIC_PBESTATE_SOURCE_FORMAT_8_OR_RAW_PER_CHANNEL,
      .norm = true,
      .gamma = true,
      .linestride = 2048U,
      .size_x_log2 = 11U,
      .size_y_log2 = 12U,
      .memlayout = VOLCANIC_PBESTATE_MEMLAYOUT_TWIDDLED_2D,
      .fbc_mode = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
      .minclip_x = 0U,
      .maxclip_x = 1079U,
      .minclip_y = 0U,
      .maxclip_y = 2423U,
      .zslice = 3U,
   };
   uint32_t pbe_sw[3] = { 0 };
   uint64_t pbe_rw[3] = { 0 };
   pvr_volcanic_pack_pbe_state_words(&pbe_info, pbe_sw);
   pvr_volcanic_pack_pbe_reg_words(&pbe_info, pbe_rw);

   struct VOLCANIC_PBESTATE_STATE_WORD0 psw0 =
      pvr_csb_unpack(&pbe_sw[0], PBESTATE_STATE_WORD0);
   struct VOLCANIC_PBESTATE_STATE_WORD1 psw1 =
      pvr_csb_unpack(&pbe_sw[1], PBESTATE_STATE_WORD1);
   struct VOLCANIC_PBESTATE_STATE_WORD2 psw2 =
      pvr_csb_unpack(&pbe_sw[2], PBESTATE_STATE_WORD2);
   struct VOLCANIC_PBESTATE_REG_WORD0 prw0 =
      pvr_csb_unpack(&pbe_rw[0], PBESTATE_REG_WORD0);
   struct VOLCANIC_PBESTATE_REG_WORD1 prw1 =
      pvr_csb_unpack(&pbe_rw[1], PBESTATE_REG_WORD1);
   struct VOLCANIC_PBESTATE_REG_WORD2 prw2 =
      pvr_csb_unpack(&pbe_rw[2], PBESTATE_REG_WORD2);

   assert((psw0.address_low.addr | psw1.address_high.addr) ==
          UINT64_C(0x8000100005));
   assert(psw1.gamma && psw1.norm &&
          psw1.source_pos == VOLCANIC_PBESTATE_SOURCE_POS_START_BIT32);
   assert(psw2.mrt_index == 2U);
   assert(prw0.zslice == 3U && prw0.size_x == 11U && prw0.size_y == 12U);
   assert(prw0.memlayout_en &&
          prw0.fbc_mode == VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8);
   assert(prw1.maxclip_x == 1079U && prw1.maxclip_y == 2423U);
   assert(prw2.linestride == 2047U);

   /* 32x16x8 volume, slice 6. Check the layout encoding independently of
    * the generated unpacker, including the adjacent size and slice fields.
    */
   const struct pvr_volcanic_pbe_info volume = {
      .memlayout = VOLCANIC_PBESTATE_MEMLAYOUT_TWIDDLED_3D,
      .size_x_log2 = 5,
      .size_y_log2 = 4,
      .size_z_log2 = 3,
      .zslice = 6,
   };
   pvr_volcanic_pack_pbe_reg_words(&volume, pbe_rw);
   assert(pbe_rw[0] == (UINT64_C(6) << 39 | UINT64_C(3) << 34 |
                        UINT64_C(4) << 29 | UINT64_C(5) << 24 |
                        UINT64_C(2) << 22 | UINT64_C(0x1a2100)));

   /* 4b. Golden 64x64 linear R8G8B8A8_UNORM PBE REG_WORD0..2 check:
    *     RW0 = bit8(memlayout_en=1) | swiz(0,1,2,3) = 0x00000000001A2100
    *     RW1 = (0<<48)|(63<<32)|(0<<16)|63          = 0x0000003F0000003F
    *     RW2 = (64-1)<<32                           = 0x0000003F00000000
    */
   const struct pvr_volcanic_pbe_info pbe_lin64 = {
      .surface_addr = PVR_DEV_ADDR(UINT64_C(0x8000200000)),
      .packmode = VOLCANIC_PBESTATE_PACKMODE_U8U8U8U8,
      .source_format = VOLCANIC_PBESTATE_SOURCE_FORMAT_8_OR_RAW_PER_CHANNEL,
      .norm = true,
      .linestride = 64U,
      .size_x_log2 = 6U,
      .size_y_log2 = 6U,
      .memlayout = VOLCANIC_PBESTATE_MEMLAYOUT_STRIDE,
      .minclip_x = 0U,
      .maxclip_x = 63U,
      .minclip_y = 0U,
      .maxclip_y = 63U,
   };
   uint32_t pbe_lin_sw[3] = { 0 };
   uint64_t pbe_lin_rw[3] = { 0 };
   pvr_volcanic_pack_pbe_state_words(&pbe_lin64, pbe_lin_sw);
   pvr_volcanic_pack_pbe_reg_words(&pbe_lin64, pbe_lin_rw);
   assert(VOLCANIC_PBESTATE_SOURCE_FORMAT_8_OR_RAW_PER_CHANNEL == 2U);
   assert(pbe_lin_sw[2] == 0x00000002U);
   assert(pbe_lin_rw[0] == UINT64_C(0x00000000001A2100));
   assert(pbe_lin_rw[1] == UINT64_C(0x0000003F0000003F));
   assert(pbe_lin_rw[2] == UINT64_C(0x0000003F00000000));

   /* 5. IPF (32x32 tile define) and format table. */
   assert(VOLCANIC_IPF_TILE_SIZE_PIXELS == 32U);
   uint32_t ipf_word =
      pvr_volcanic_pack_ipf_stream_link(PVR_DEV_ADDR(UINT64_C(0x8000)));
   struct VOLCANIC_IPF_CONTROL_STREAM ipf =
      pvr_csb_unpack(&ipf_word, IPF_CONTROL_STREAM);
   assert(ipf.cs_type == VOLCANIC_IPF_CS_TYPE_LINK);
   assert(ipf.cs_link.addr == UINT64_C(0x8000));

   struct pvr_format_table table = pvr_volcanic_get_format_table();
   assert(table.count > PIPE_FORMAT_R8G8B8A8_UNORM);
   assert(table.formats[PIPE_FORMAT_R8G8B8A8_UNORM].tex_format ==
          VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8);
   assert(table.formats[PIPE_FORMAT_ETC2_RGB8].tex_format ==
          VOLCANIC_TEXSTATE_FORMAT_ETC2_RGB);

   /* 6. Volcanic 64-bit QWORD DCE (vdm.xml) round-trip. */
   uint64_t handle = pvr_volcanic_pack_dce_handle_entry(
      PVR_DEV_ADDR(UINT64_C(0x100000)), 12U);
   struct VOLCANIC_DCE_HANDLE_ENTRY h_u =
      pvr_csb_unpack(&handle, DCE_HANDLE_ENTRY);
   assert(h_u.qword_count == 12U && h_u.stream_addr.addr == UINT64_C(0x100000));

   uint64_t rdesc[2] = { 0 };
   pvr_volcanic_pack_dce_resident_desc(PVR_DEV_ADDR(UINT64_C(0x8000200000)),
                                       PVR_DEV_ADDR(UINT64_C(0x8000201000)),
                                       rdesc);
   struct VOLCANIC_DCE_RESIDENT_DESC0 rd0 =
      pvr_csb_unpack(&rdesc[0], DCE_RESIDENT_DESC0);
   struct VOLCANIC_DCE_RESIDENT_DESC1 rd1 =
      pvr_csb_unpack(&rdesc[1], DCE_RESIDENT_DESC1);
   assert(rd0.resident_enable &&
          rd0.handle_buf_addr.addr == UINT64_C(0x8000200000));
   assert(rd1.desc_valid && rd1.desc_addr.addr == UINT64_C(0x8000201000));

   uint64_t dce_ppp = pvr_volcanic_pack_dce_ppp_state_update(
      PVR_DEV_ADDR(UINT64_C(0x8000300004)), 23U);
   struct VOLCANIC_DCE_PPP_STATE_UPDATE dce_ppp_u =
      pvr_csb_unpack(&dce_ppp, DCE_PPP_STATE_UPDATE);
   assert(dce_ppp_u.opcode == VOLCANIC_DCE_OPCODE_PPP_STATE_UPDATE);
   assert(dce_ppp_u.word_count == 23U);
   assert(dce_ppp_u.addr.addr == UINT64_C(0x8000300004));

   const struct pvr_volcanic_dce_shader_info dsh = {
      .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
      .present = true,
      .max_instances = 128U,
      .vertex_output_stride = 4U,
      .output_size = 4U,
      .input_size = 2U,
      .cam_vertex_count = 32U,
      .cam_size = 0U,
      .usc_unified_size = 8U,
      .pds_data_size = 2U,
      .pds_temp_size = 1U,
      .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x4000)),
      .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x5000)),
   };
   uint64_t dsh_qws[3] = { 0 };
   pvr_volcanic_pack_dce_shader_state(&dsh, dsh_qws);
   struct VOLCANIC_DCE_SHADER_STATE0 dsh0 =
      pvr_csb_unpack(&dsh_qws[0], DCE_SHADER_STATE0);
   struct VOLCANIC_DCE_SHADER_STATE1 dsh1 =
      pvr_csb_unpack(&dsh_qws[1], DCE_SHADER_STATE1);
   struct VOLCANIC_DCE_SHADER_STATE2 dsh2 =
      pvr_csb_unpack(&dsh_qws[2], DCE_SHADER_STATE2);
   assert(dsh0.opcode == VOLCANIC_DCE_OPCODE_SHADER_STATE_UPDATE);
   assert(dsh0.stage == VOLCANIC_DCE_SHADER_STAGE_VERTEX && dsh0.present);
   assert(dsh0.max_instances_m1 == 63U);
   assert(dsh1.usc_unified_size == 8U &&
          dsh1.pds_code_addr.addr == UINT64_C(0x4000));
   assert(dsh2.pds_data_addr.addr == UINT64_C(0x5000));

   /* Verify exact primary VS SHADER_STATE0 golden QWORD for vtxins=1, vtxouts=5. */
   const struct pvr_volcanic_dce_shader_info dsh_vs = {
      .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
      .present = true,
      .max_instances = 64U,
      .flatshade_ctrl = VOLCANIC_DCE_FLATSHADE_CTRL_FIRST,
      .vertex_output_stride = 1U,
      .output_size = 5U,
      .input_size = 1U,
      .cam_vertex_count = 0U,
      .cam_size = 0U,
   };
   uint64_t dsh_vs_qws[3] = { 0 };
   pvr_volcanic_pack_dce_shader_state(&dsh_vs, dsh_vs_qws);
   assert(dsh_vs_qws[0] == UINT64_C(0x04027e2008280000));

   /* The largest power of two whose vertices fit in 2048 dwords, up to 128. */
   for (uint32_t size = 1U; size <= UINT8_MAX; size++) {
      const uint32_t n = pvr_volcanic_vs_max_vertices_in_flight(size);
      assert(util_is_power_of_two_nonzero(n) && n >= 8U && n <= 128U);
      assert(n * size <= 2048U && (n == 128U || n * 2U * size > 2048U));
   }

   const struct pvr_volcanic_dce_draw_info ddraw = {
      .cut_index = 0xffffffffU,
      .cut_index_enable = true,
      .primitive_topology = VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_LIST,
      .degen_cull_enable = true,
      .indirect_count_present = true,
      .multi_draw_present = true,
      .arg_desc_count = 2U,
      .arg_desc_addr = PVR_DEV_ADDR(UINT64_C(0x8000400000)),
      .split_count = 0xfcU,
      .draw_data_addr = PVR_DEV_ADDR(UINT64_C(0x8000400100)),
      .indirect_count_addr = PVR_DEV_ADDR(UINT64_C(0x8000400200)),
      .draw_stride_bytes = 36U,
      .max_draw_count = 4U,
   };
   uint64_t draw_qws[5] = { 0 };
   assert(pvr_volcanic_pack_dce_draw(&ddraw, draw_qws) == 5U);
   struct VOLCANIC_DCE_DRAW0 dd0 = pvr_csb_unpack(&draw_qws[0], DCE_DRAW0);
   struct VOLCANIC_DCE_DRAW1 dd1 = pvr_csb_unpack(&draw_qws[1], DCE_DRAW1);
   struct VOLCANIC_DCE_DRAW2 dd2 = pvr_csb_unpack(&draw_qws[2], DCE_DRAW2);
   struct VOLCANIC_DCE_DRAW3 dd3 = pvr_csb_unpack(&draw_qws[3], DCE_DRAW3);
   struct VOLCANIC_DCE_DRAW4 dd4 = pvr_csb_unpack(&draw_qws[4], DCE_DRAW4);
   assert(dd0.opcode == VOLCANIC_DCE_OPCODE_DRAW_COMMAND);
   assert(dd0.primitive_topology == VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_LIST);
   assert(dd1.arg_desc_count == 2U &&
          dd1.arg_desc_addr.addr == UINT64_C(0x8000400000));
   assert(dd2.split_count == 0xfcU &&
          dd2.draw_data_addr.addr == UINT64_C(0x8000400100));
   assert(dd3.indirect_count_addr.addr == UINT64_C(0x8000400200));
   assert(dd4.draw_stride_dwords == 9U && dd4.max_draw_count == 4U);

   assert(pvr_volcanic_dce_non_indexed_arg_desc() == UINT64_C(0x1000000000000000));
   uint64_t idx_desc[2] = { 0 };
   pvr_volcanic_dce_indexed_arg_desc(idx_desc);
   assert(idx_desc[0] == 0U && idx_desc[1] == UINT64_C(0x2000000000000004));

   assert((uint32_t)VOLCANIC_DCE_INDEX_TYPE_UINT8 == VK_INDEX_TYPE_UINT8);
   assert((uint32_t)VOLCANIC_DCE_INDEX_TYPE_UINT16 == VK_INDEX_TYPE_UINT16);
   assert((uint32_t)VOLCANIC_DCE_INDEX_TYPE_UINT32 == VK_INDEX_TYPE_UINT32);
   assert(pvr_volcanic_restart_index(VOLCANIC_DCE_INDEX_TYPE_UINT8) == UINT8_MAX);
   assert(pvr_volcanic_restart_index(VOLCANIC_DCE_INDEX_TYPE_UINT16) == UINT16_MAX);
   assert(pvr_volcanic_restart_index(VOLCANIC_DCE_INDEX_TYPE_UINT32) == UINT32_MAX);
   uint64_t db_qws[2] = { 0 };
   pvr_volcanic_pack_dce_depth_bias(0, -2.0f, 0, db_qws);
   test_check(db_qws[1] == UINT64_C(0xc000000000000000), "negative slope in high word");
   pvr_volcanic_pack_dce_depth_bias(1.5f, 2.25f, 0.5f, db_qws);
   test_check(db_qws[1] == UINT64_C(0x401000003f000000), "slope above clamp");
   struct VOLCANIC_DCE_DEPTH_BIAS0 db0 =
      pvr_csb_unpack(&db_qws[0], DCE_DEPTH_BIAS0);
   struct VOLCANIC_DCE_DEPTH_BIAS1 db1 =
      pvr_csb_unpack(&db_qws[1], DCE_DEPTH_BIAS1);
   assert(db0.opcode == VOLCANIC_DCE_OPCODE_DEPTH_BIAS_UPDATE);
   assert(fabsf(db0.constant_factor - 1.5f) < 1e-6f);
   assert(fabsf(db1.slope_factor - 2.25f) < 1e-6f);
   assert(fabsf(db1.clamp - 0.5f) < 1e-6f);

   uint64_t sm = pvr_volcanic_pack_dce_sample_mask(0x0fU);
   uint64_t sm_1x = pvr_volcanic_pack_dce_sample_mask(0x1U);
   struct VOLCANIC_DCE_SAMPLE_MASK sm_u = pvr_csb_unpack(&sm, DCE_SAMPLE_MASK);
   assert(sm_u.opcode == VOLCANIC_DCE_OPCODE_SAMPLE_MASK_UPDATE &&
          sm_u.sample_mask == 0x0fU);
   assert(sm_1x == UINT64_C(0x0800000000000001));

   uint64_t shdr = pvr_volcanic_pack_dce_scissor_hdr(
      2U, VOLCANIC_DCE_SCISSOR_TABLE_USER);
   uint64_t shdr_vp = pvr_volcanic_pack_dce_scissor_hdr(
      1U, VOLCANIC_DCE_SCISSOR_TABLE_VIEWPORT_CLIP);
   assert(shdr_vp == UINT64_C(0x0900000000000001));
   uint64_t srect = pvr_volcanic_pack_dce_scissor_rect(0U, 1079U, 0U, 2423U);
   /* Exclusive upper bounds: 256x256 -> 0x0100000001000000 (not inclusive 0xff). */
   uint64_t srect_inc = pvr_volcanic_pack_dce_scissor_rect(0U, 256U, 0U, 256U);
   assert(srect_inc == UINT64_C(0x0100000001000000));
   uint64_t semit = pvr_volcanic_pack_dce_scissor_dbias_emit(1U, true, true);
   uint64_t semit_sc = pvr_volcanic_pack_dce_scissor_dbias_emit(1U, false, true);
   uint64_t bar = pvr_volcanic_pack_dce_barrier();
   struct VOLCANIC_DCE_SCISSOR_HDR shdr_u =
      pvr_csb_unpack(&shdr, DCE_SCISSOR_HDR);
   struct VOLCANIC_DCE_SCISSOR_RECT srect_u =
      pvr_csb_unpack(&srect, DCE_SCISSOR_RECT);
   struct VOLCANIC_DCE_SCISSOR_DBIAS_EMIT semit_u =
      pvr_csb_unpack(&semit, DCE_SCISSOR_DBIAS_EMIT);
   struct VOLCANIC_DCE_SCISSOR_DBIAS_EMIT semit_sc_u =
      pvr_csb_unpack(&semit_sc, DCE_SCISSOR_DBIAS_EMIT);
   struct VOLCANIC_DCE_BARRIER bar_u = pvr_csb_unpack(&bar, DCE_BARRIER);
   assert(shdr_u.opcode == VOLCANIC_DCE_OPCODE_SCISSOR_ARRAY &&
          shdr_u.count_m1 == 1U);
   assert(srect_u.max_x == 1079U && srect_u.max_y == 2423U);
   assert(semit_u.opcode == VOLCANIC_DCE_OPCODE_SCISSOR_DBIAS_EMIT &&
          semit_u.dbias_mask_emit && semit_u.scissor_emit &&
          semit == UINT64_C(0x0a00000000000003));
   assert(semit_sc_u.opcode == VOLCANIC_DCE_OPCODE_SCISSOR_DBIAS_EMIT &&
          !semit_sc_u.dbias_mask_emit && semit_sc_u.scissor_emit &&
          semit_sc == UINT64_C(0x0a00000000000002));
   assert(bar_u.opcode == VOLCANIC_DCE_OPCODE_BARRIER &&
          bar == UINT64_C(0x0c00000000000000));

   /* 7. Volcanic PPP_STATE (ppp.xml) — exact 0x00ff0d87 23-dword proof vector! */
   const struct pvr_volcanic_ppp_single_vp_info ppp_info = {
      .dce_scissor_active = true,
      .upass = 0U,
      .sc_enable = true,
      .stencil_test_enable = true,
      .objtype = VOLCANIC_TA_OBJTYPE_TRIANGLE,
      .passtype = VOLCANIC_TA_PASSTYPE_OPAQUE,
      .depth_write_disable = true,
      .depth_cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
      .point_line_width = 16U,
      .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x3000)),
      .shader_table_index = 42U,
      .fsr_width_log2 = VOLCANIC_TA_FSR_SIZE_2PX,
      .fsr_height_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
      .region_clip_left = 0U,
      .region_clip_right = 1023U, /* 10-bit 32K tile max! */
      .region_clip_top = 0U,
      .region_clip_bottom = 1023U,
      .viewport_a = { 540.0f, 540.0f, 1212.0f, 1212.0f, 0.0f, 1.0f },
      .wclamp = 0x29e12e13U,
      .vtxsize = 4U,
      .rhw_pres = true,
      .winding_ccw = true,
      .pres_prim_id_mode = true,
      .clip_mode = true,
      .cullmode = VOLCANIC_TA_CULLMODE_NO_CULLING,
   };
   uint32_t ppp_words[23] = { 0 };
   uint32_t ppp_len = pvr_volcanic_pack_ppp_single_viewport_state(
      &ppp_info, ppp_words, ARRAY_SIZE(ppp_words));
   assert(ppp_len == 23U);
   assert(ppp_words[0] == 0x00ff0d87U); /* Exact FreeCS single-VP header! */

   struct VOLCANIC_TA_STATE_ISPCTL ispctl_u =
      pvr_csb_unpack(&ppp_words[1], TA_STATE_ISPCTL);
   struct VOLCANIC_TA_STATE_ISPA ispa_u =
      pvr_csb_unpack(&ppp_words[2], TA_STATE_ISPA);
   struct VOLCANIC_TA_STATE_PDS_DATA_ADDR pds_u =
      pvr_csb_unpack(&ppp_words[4], TA_STATE_PDS_DATA_ADDR);
   struct VOLCANIC_TA_STATE_PDS_SHADER_TABLE_FSR fsr_u =
      pvr_csb_unpack(&ppp_words[5], TA_STATE_PDS_SHADER_TABLE_FSR);
   struct VOLCANIC_TA_REGION_CLIP0 rc0_u =
      pvr_csb_unpack(&ppp_words[6], TA_REGION_CLIP0);
   assert(ispctl_u.dce_scissor_active && ispctl_u.bpres && ispctl_u.upass == 0U);
   assert(ppp_words[1] == 0x20050000U);
   assert(ispa_u.objtype == VOLCANIC_TA_OBJTYPE_TRIANGLE &&
          ispa_u.dwritedisable);
   assert(pds_u.pds_data_addr.addr == UINT64_C(0x3000));
   assert(fsr_u.shader_table_index == 42U &&
          fsr_u.fsr_width_log2 == VOLCANIC_TA_FSR_SIZE_2PX);
   /* G4-A triangle (coeffs=0): FSR bit 31 must be 0. */
   assert(!fsr_u.coeff_prog_present);
   assert((ppp_words[5] & 0x80000000U) == 0U);
   assert(ppp_words[5] == 0x2000002AU);
   /* G4-B vbo-color & quad (coeffs>0): FSR bit 31 must be 0x80000000. */
   struct pvr_volcanic_ppp_single_vp_info ppp_coeff_info = ppp_info;
   ppp_coeff_info.coeff_prog_present = true;
   uint32_t ppp_coeff_words[23] = { 0 };
   uint32_t ppp_coeff_len = pvr_volcanic_pack_ppp_single_viewport_state(
      &ppp_coeff_info, ppp_coeff_words, ARRAY_SIZE(ppp_coeff_words));
   assert(ppp_coeff_len == 23U);
   assert((ppp_coeff_words[5] & 0x80000000U) == 0x80000000U);
   assert(ppp_coeff_words[5] == 0xA000002AU);
   struct VOLCANIC_TA_STATE_PDS_SHADER_TABLE_FSR fsr_coeff_u =
      pvr_csb_unpack(&ppp_coeff_words[5], TA_STATE_PDS_SHADER_TABLE_FSR);
   assert(fsr_coeff_u.coeff_prog_present);
   assert(rc0_u.right == 1023U);

   uint32_t ppp_term[3] = { 0 };
   pvr_volcanic_pack_ppp_terminate(32768U, 32768U, ppp_term);
   assert(ppp_term[0] == 0x02000000U); /* pres_terminate */
   struct VOLCANIC_TA_STATE_TERMINATE0 pt0 =
      pvr_csb_unpack(&ppp_term[1], TA_STATE_TERMINATE0);
   assert(pt0.clip_right == 1023U && pt0.clip_bottom == 1023U);

   uint32_t ppp_term_clipped[3] = { 0 };
   pvr_volcanic_pack_ppp_terminate_tiles(2U, 5U, 7U, ppp_term_clipped);
   assert(ppp_term_clipped[0] == 0x02000000U);
   struct VOLCANIC_TA_STATE_TERMINATE0 ptc0 =
      pvr_csb_unpack(&ppp_term_clipped[1], TA_STATE_TERMINATE0);
   struct VOLCANIC_TA_STATE_TERMINATE1 ptc1 =
      pvr_csb_unpack(&ppp_term_clipped[2], TA_STATE_TERMINATE1);
   assert(ptc0.clip_right == 5U && ptc0.clip_bottom == 7U);
   assert(ptc1.clip_left == 2U && ptc1.render_target == 0U);

   uint64_t ps_entry[2] = { 0 };
   pvr_volcanic_pack_pixel_shader_table_entry(PVR_DEV_ADDR(UINT64_C(0x1000)),
                                              PVR_DEV_ADDR(UINT64_C(0x2000)),
                                              PVR_DEV_ADDR(0U),
                                              8U,
                                              4U,
                                              128U,
                                              6U,
                                              ps_entry);
   struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY0 pse0 =
      pvr_csb_unpack(&ps_entry[0], TA_PIXEL_SHADER_TABLE_ENTRY0);
   struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY1 pse1 =
      pvr_csb_unpack(&ps_entry[1], TA_PIXEL_SHADER_TABLE_ENTRY1);
   assert(pse0.pds_shader_base.addr == UINT64_C(0x1000));
   assert(pse0.pds_tex_unicode_base.addr == UINT64_C(0x2000));
   assert((ps_entry[0] & UINT64_C(0xffffffff)) == (UINT64_C(0x1000) >> 4));
   assert(((ps_entry[0] >> 28) & UINT64_C(0xfffffff)) == (UINT64_C(0x2000) >> 4));
   assert((ps_entry[0] >> 56) == 0ULL);
   assert(pse1.prim_pack_en && !pse1.disable_tri_merge);
   assert(pse1.usc_unified_size == 2U && pse1.usc_common_size == 1U);
   assert(pse1.pds_coeff_data_size == 1U && pse1.pds_data_size == 2U);
   assert(pse1.pds_coeff_code_base.addr == 0ULL);

   struct pvr_volcanic_ppp_single_vp_info ppp_notex_info = ppp_info;
   ppp_notex_info.pds_data_addr = PVR_DEV_ADDR(0U);
   ppp_notex_info.point_line_width = 15U;
   ppp_notex_info.vtxsize = 4U;
   ppp_notex_info.psprite_size_pres = false;
   ppp_notex_info.pres_prim_id_mode = false;
   ppp_notex_info.flatshade_vtx = VOLCANIC_TA_FLATSHADE_VTX_VERTEX_0;
   uint32_t ppp_notex_words[23] = { 0 };
   uint32_t ppp_notex_len = pvr_volcanic_pack_ppp_single_viewport_state(
      &ppp_notex_info, ppp_notex_words, ARRAY_SIZE(ppp_notex_words));
   assert(ppp_notex_len == 22U);
   assert(ppp_notex_words[0] == 0x00ff0d07U); /* pres_pds_data_addr == 0 */
   assert(ppp_notex_words[2] == 0x002e0f00U); /* pointlinewidth = 15 (1.0*16-1) */
   assert(ppp_notex_words[14] == 0x04010000U); /* vtxsize=4, rhw=1, psprite=0 */
   assert(ppp_notex_words[18] == 0x000106a0U); /* pres_prim_id=0, flatshade_vtx=VTX0 */
   test_provoking_vertex(dsh_vs, ppp_notex_info);

   /* Stencil disabled: pres_ispctl_fb=0, ISPB omitted -> 21 dw, 0x00ff0d03. */
   struct pvr_volcanic_ppp_single_vp_info ppp_nostencil_info = ppp_notex_info;
   ppp_nostencil_info.stencil_test_enable = false;
   uint32_t ppp_nostencil_words[23] = { 0 };
   uint32_t ppp_nostencil_len = pvr_volcanic_pack_ppp_single_viewport_state(
      &ppp_nostencil_info, ppp_nostencil_words, ARRAY_SIZE(ppp_nostencil_words));
   assert(ppp_nostencil_len == 21U);
   assert(ppp_nostencil_words[0] == 0x00ff0d03U);
   assert(ppp_nostencil_words[1] == 0x20010000U);
   assert(ppp_nostencil_words[2] == 0x002e0f00U);
   /* PPP[3] is now FSR (shader_table_index=42, 2PX/1PX), not ISPB 0x0e00ffff. */
   assert(ppp_nostencil_words[3] != 0x0e00ffffU);
   assert(ppp_nostencil_words[13] == 0x04010000U);
   assert(ppp_nostencil_words[17] == 0x000106a0U);

   /* omit_stream_out_program drops STREAM_OUT1/2: 19 dw, hdr 0x007f0d03. */
   struct pvr_volcanic_ppp_single_vp_info ppp_noso_info = ppp_nostencil_info;
   ppp_noso_info.omit_stream_out_program = true;
   uint32_t ppp_noso_words[23] = { 0 };
   uint32_t ppp_noso_len = pvr_volcanic_pack_ppp_single_viewport_state(
      &ppp_noso_info, ppp_noso_words, ARRAY_SIZE(ppp_noso_words));
   assert(ppp_noso_len == 19U);
   assert(ppp_noso_words[0] == 0x007f0d03U);

   const struct pvr_volcanic_dce_shader_info dce_tri4 = {
      .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
      .present = true,
      .max_instances = 64U,
      .flatshade_ctrl = VOLCANIC_DCE_FLATSHADE_CTRL_DEFAULT,
      .vertex_output_stride = 1U,
      .output_size = 4U,
      .input_size = 1U,
      .cam_vertex_count = 0U,
      .cam_size = 0U,
   };
   uint64_t dce_tri4_qws[3] = { 0 };
   pvr_volcanic_pack_dce_shader_state(&dce_tri4, dce_tri4_qws);
   assert(dce_tri4_qws[0] == UINT64_C(0x04027e0008200000));

   uint64_t ps_entry_notex[2] = { 0 };
   pvr_volcanic_pack_pixel_shader_table_entry(PVR_DEV_ADDR(UINT64_C(0x1280)),
                                              PVR_DEV_ADDR(0U),
                                              PVR_DEV_ADDR(0U),
                                              0U,
                                              0U,
                                              0U,
                                              0U,
                                              ps_entry_notex);
   assert(ps_entry_notex[0] == UINT64_C(0x128));
   assert(ps_entry_notex[1] == UINT64_C(0x100));

   uint64_t pds_bgnd[3] = { 0 };
   pvr_volcanic_pack_pds_bgnd(0x200ULL, 0x400ULL, 0x300ULL, 64U, 0U, 3U, pds_bgnd);
   assert(pds_bgnd[0] == (UINT64_C(0x200) | (UINT64_C(0x400) << 32)));
   assert(pds_bgnd[1] == UINT64_C(0x300));
   assert((pds_bgnd[2] & 0x7fULL) == 1ULL);
   assert(((pds_bgnd[2] >> 17) & 0x3ffULL) == 0ULL);
   assert(((pds_bgnd[2] >> 27) & 0x1fULL) == 1ULL);

   /* Inline-LIMM BGND clear: 9-dw combined shader blob in [31:0], zero tex/uniform PDS. */
   uint64_t pds_bgnd_inline[3] = { 0 };
   pvr_volcanic_pack_pds_bgnd(0x1180ULL, 0ULL, 0ULL, 0U, 0U, 0U, pds_bgnd_inline);
   assert(pds_bgnd_inline[0] == UINT64_C(0x1180));
   assert(pds_bgnd_inline[1] == 0ULL);
   assert(pds_bgnd_inline[2] == 0ULL);

   struct pvr_volcanic_compute_pds_prog bgnd_pds = { 0 };
   pvr_volcanic_emit_fragment_pds(NULL, PVR_DEV_ADDR(0x1080ULL), 2U, false, &bgnd_pds);
   assert(bgnd_pds.data_size_dw == 3U && bgnd_pds.code_size_dw == 1U);
   uint32_t bgnd_blob[9] = { 0 };
   bgnd_blob[0] = bgnd_pds.data[0];
   bgnd_blob[1] = bgnd_pds.data[1];
   bgnd_blob[2] = bgnd_pds.data[2];
   bgnd_blob[8] = bgnd_pds.code[0];
   assert(bgnd_blob[0] == (0x1080U >> 2) && bgnd_blob[1] == 2U &&
          bgnd_blob[2] == 0U && bgnd_blob[8] == 0xf4001002U);

   /* Draw-call fragment-primary blob uses DOUTU_SRC1=0 (bgnd keeps 0). */
   {
      struct pvr_volcanic_compute_pds_prog fs_pds = { 0 };
      pvr_volcanic_emit_fragment_pds(
         NULL, PVR_DEV_ADDR(0x1080ULL), 5U, false, &fs_pds);
      uint32_t fs_blob[9] = { 0 };
      fs_blob[0] = fs_pds.data[0];
      fs_blob[1] = fs_pds.data[1];
      fs_blob[2] = 0U;
      fs_blob[8] = fs_pds.code[0];
      assert(fs_blob[2] == 0U);
      assert(fs_blob[0] == (0x1080U >> 2) && fs_blob[1] == 6U &&
             fs_blob[8] == 0xf4001002U);
   }

   /* 8. Verified Volcanic CR offsets & bitfields (Stage G2 kernel 92f54631e + FreeCS). */
   assert(VOLCANIC_CR_CORE_ID_OFFSET == 0x0020U);
   assert(VOLCANIC_CR_SPU_ENABLE_OFFSET == 0x0050U);
   assert(VOLCANIC_CR_SOFT_RESET_OFFSET == 0x0100U);
   assert(VOLCANIC_CR_SOFT_RESET2_OFFSET == 0x0108U);
   assert(VOLCANIC_CR_SOFT_RESET_SPU_BANK0_OFFSET == 0x0630U);
   assert(VOLCANIC_CR_SOFT_RESET_SPU_BANK1_OFFSET == 0x0640U);
   assert(VOLCANIC_CR_SOFT_RESET_SPU_BANK2_OFFSET == 0x0650U);
   assert(VOLCANIC_CR_IRQ_OS0_EVENT_STATUS_OFFSET == 0x0BD0U);
   assert(VOLCANIC_CR_IRQ_OS0_EVENT_CLEAR_OFFSET == 0x0BE0U); /* Stage G2 sync! */
   assert(VOLCANIC_CR_FWCORE_ADDR_REMAP_CONFIG0_OFFSET == 0x7020U);
   assert(VOLCANIC_CR_FWCORE_BOOT_OFFSET == 0x70C0U);
   assert(VOLCANIC_CR_JONES_IDLE_OFFSET == 0x8328U);
   assert(VOLCANIC_CR_MMU_CBASE_MAPPING_OFFSET == 0xE148U);
   assert(VOLCANIC_CR_SOFT_RESET_MASKFULL_LO == 0x007bdeffU);
   assert(VOLCANIC_CR_SOFT_RESET_MASKFULL_HI == 0x7fffffe0U);

   uint64_t soft_reset = pvr_volcanic_pack_cr_soft_reset(true);
   assert(soft_reset == UINT64_C(0x0000002000000000)); /* bit 37 = GARTEN_EN */

   uint64_t core_id = pvr_volcanic_pack_cr_core_id(71U, 2U, 2448U, 1212U);
   assert(core_id == UINT64_C(0x00470002099004bc));

   uint32_t cbase =
      pvr_volcanic_pack_cr_mmu_cbase_mapping(PVR_DEV_ADDR(UINT64_C(0xbc000000)));
   struct VOLCANIC_CR_MMU_CBASE_MAPPING cbase_u =
      pvr_csb_unpack(&cbase, CR_MMU_CBASE_MAPPING);
   assert(cbase_u.addr.addr == UINT64_C(0xbc000000));

   uint32_t te_screen = pvr_volcanic_pack_cr_te_screen(34U, 76U);
   struct VOLCANIC_CR_TE_SCREEN te_u = pvr_csb_unpack(&te_screen, CR_TE_SCREEN);
   assert(te_u.xmax == 34U && te_u.ymax == 76U);

   uint32_t ppp_screen = pvr_volcanic_pack_cr_ppp_screen(1080U, 2424U);
   struct VOLCANIC_CR_PPP_SCREEN ppp_u =
      pvr_csb_unpack(&ppp_screen, CR_PPP_SCREEN);
   assert(ppp_u.pixxmax == 1080U && ppp_u.pixymax == 2424U);

   uint32_t mtile = pvr_volcanic_pack_cr_isp_mtile_size(16U, 24U);
   struct VOLCANIC_CR_ISP_MTILE_SIZE mtile_u =
      pvr_csb_unpack(&mtile, CR_ISP_MTILE_SIZE);
   assert(mtile_u.x == 16U && mtile_u.y == 24U);

   uint32_t isp_ctl = pvr_volcanic_pack_cr_isp_ctl(0x0010U, 0x7540U);
   struct VOLCANIC_CR_ISP_CTL isp_ctl_u = pvr_csb_unpack(&isp_ctl, CR_ISP_CTL);
   assert(isp_ctl_u.tiles_in_flight_pipe_ctl == 0x0010U &&
          isp_ctl_u.upass_and_mode_ctl == 0x7540U);

   uint32_t xtp = pvr_volcanic_pack_cr_isp_xtp_pipe_enable(
      VOLCANIC_CR_ISP_XTP_PIPE_WIDTH_8DW, false);
   test_check(pvr_volcanic_pack_cr_isp_xtp_pipe_enable(
                 VOLCANIC_CR_ISP_XTP_PIPE_WIDTH_8DW, true) == (xtp | BITFIELD_BIT(11)),
              "integer depth bias preserves pipe width");
   struct VOLCANIC_CR_ISP_XTP_PIPE_ENABLE xtp_u =
      pvr_csb_unpack(&xtp, CR_ISP_XTP_PIPE_ENABLE);
   assert(xtp_u.pipe_width_mode == VOLCANIC_CR_ISP_XTP_PIPE_WIDTH_8DW);

   uint32_t ispaa = pvr_volcanic_pack_cr_isp_aa(VOLCANIC_CR_ISP_AA_MODE_4X);
   struct VOLCANIC_CR_ISP_AA ispaa_u = pvr_csb_unpack(&ispaa, CR_ISP_AA);
   assert(ispaa_u.mode == VOLCANIC_CR_ISP_AA_MODE_4X);

   const struct pvr_volcanic_zls_v2_info zinfo = {
      .zformat = VOLCANIC_CR_ZLS_FORMAT_D24S8,
      .z_resolve_mode = VOLCANIC_CR_ZLS_RESOLVE_MODE_MIN_SAMPLE0,
      .s_resolve_mode = VOLCANIC_CR_ZLS_RESOLVE_MODE_NONE,
      .zloaden = true,
      .zstoreen = true,
      .size_x_log2 = 11U,
      .size_y_log2 = 12U,
      .twiddled = true,
      .fbcdc_enable = true,
      .min_x = 0U,
      .max_x = 1080U,
      .min_y = 0U,
      .max_y = 2424U,
      .stride_pixels = 1088U,
   };
   uint32_t zlsctl = 0U;
   uint64_t zwords[3] = { 0 };
   pvr_volcanic_pack_cr_zls_v2(&zinfo, &zlsctl, zwords);
   struct VOLCANIC_CR_ISP_ZLSCTL zc_u = pvr_csb_unpack(&zlsctl, CR_ISP_ZLSCTL);
   struct VOLCANIC_CR_ZLS_WORD0 zw0_u = pvr_csb_unpack(&zwords[0], CR_ZLS_WORD0);
   struct VOLCANIC_CR_ZLS_WORD1 zw1_u = pvr_csb_unpack(&zwords[1], CR_ZLS_WORD1);
   struct VOLCANIC_CR_ZLS_WORD2 zw2_u = pvr_csb_unpack(&zwords[2], CR_ZLS_WORD2);
   assert(zc_u.zformat == VOLCANIC_CR_ZLS_FORMAT_D24S8 &&
          zc_u.zloaden && zc_u.zstoreen &&
          !zc_u.sloaden && !zc_u.sstoreen);
   assert((zlsctl & (1U << 8)) == 0U &&
          (zlsctl & (1U << 9)) != 0U &&
          (zlsctl & (1U << 12)) == 0U &&
          (zlsctl & (1U << 13)) != 0U);
   assert(zw0_u.size_x_log2 == 11U && zw0_u.size_y_log2 == 12U &&
          zw0_u.twiddled && zw0_u.fbcdc_enable);
   assert(zw1_u.max_x_m1 == 1079U && zw1_u.max_y_m1 == 2423U);
   assert(zw2_u.stride_m1 == 1087U);

   const struct pvr_volcanic_zls_v2_info sz_info = {
      .zformat = VOLCANIC_CR_ZLS_FORMAT_F32Z,
      .sloaden = true,
      .sstoreen = true,
      .size_x_log2 = 6U,
      .size_y_log2 = 6U,
      .min_x = 0U,
      .max_x = 64U,
      .min_y = 0U,
      .max_y = 64U,
      .stride_pixels = 64U,
   };
   uint32_t sz_ctl = 0U;
   uint64_t sz_words[3] = { 0 };
   pvr_volcanic_pack_cr_zls_v2(&sz_info, &sz_ctl, sz_words);
   assert((sz_ctl & (1U << 8)) != 0U &&
          (sz_ctl & (1U << 12)) != 0U &&
          (sz_ctl & ((1U << 9) | (1U << 13))) == 0U);

   /* 9. Verified Volcanic KMD_STREAM compute submit stream round-trip. */
   struct pvr_device_info dev_info = { 0 };
   assert(pvr_device_info_init(&dev_info, PVR_BVNC_PACK(71, 2, 2448, 1212)) == 0);

   const struct pvr_volcanic_kmd_compute_stream_info kmd_info = {
      .border_color_table_addr = PVR_DEV_ADDR(UINT64_C(0x8000001000)),
      .cdm_ctrl_stream_base = PVR_DEV_ADDR(UINT64_C(0x8000020000)),
      .cdm_context_state_base = PVR_DEV_ADDR(UINT64_C(0x8000030000)),
      .cdm_resume_pds1 = 0x1234U,
      .compute_cluster_mask = 0x3FU,
      .force_linear_morton = true,
   };
   uint8_t kmd_buf[128] = { 0 };
   uint32_t kmd_len = pvr_volcanic_pack_kmd_compute_stream(&dev_info,
                                                           &kmd_info,
                                                           kmd_buf,
                                                           sizeof(kmd_buf));
   assert(kmd_len >= 36U && kmd_len <= sizeof(kmd_buf));

   struct VOLCANIC_KMD_STREAM_HDR hdr =
      pvr_csb_unpack((uint64_t *)&kmd_buf[0], KMD_STREAM_HDR);
   struct VOLCANIC_CR_TPU_BORDER_COLOUR_TABLE_CDM bct =
      pvr_csb_unpack((uint64_t *)&kmd_buf[8], CR_TPU_BORDER_COLOUR_TABLE_CDM);
   struct VOLCANIC_CR_CDM_CTRL_STREAM_BASE cs_base =
      pvr_csb_unpack((uint64_t *)&kmd_buf[16], CR_CDM_CTRL_STREAM_BASE);
   struct VOLCANIC_CR_CDM_CONTEXT_STATE_BASE ctx_base =
      pvr_csb_unpack((uint64_t *)&kmd_buf[24], CR_CDM_CONTEXT_STATE_BASE);

   /* Verify force_linear_morton=false (PVR_VOLCANIC_CDM_ITEM=0 -> 2D_MORTON)
    * encodes VOLCANIC_CR_CDM_ITEM_MODE_2D_MORTON when compute_morton_capable.
    */
   struct pvr_device_info dev_morton = dev_info;
   dev_morton.features.has_compute_morton_capable = true;
   struct pvr_volcanic_kmd_compute_stream_info kmd_morton0 = kmd_info;
   kmd_morton0.force_linear_morton = false;
   uint8_t kmd_buf_lin[128] = { 0 };
   uint8_t kmd_buf0[128] = { 0 };
   uint32_t kmd_len_lin = pvr_volcanic_pack_kmd_compute_stream(&dev_morton,
                                                               &kmd_info,
                                                               kmd_buf_lin,
                                                               sizeof(kmd_buf_lin));
   uint32_t kmd_len0 = pvr_volcanic_pack_kmd_compute_stream(&dev_morton,
                                                            &kmd_morton0,
                                                            kmd_buf0,
                                                            sizeof(kmd_buf0));
   assert(kmd_len_lin == kmd_len0 && kmd_len0 >= 40U);
   struct VOLCANIC_CR_CDM_ITEM item_lin =
      pvr_csb_unpack((uint32_t *)&kmd_buf_lin[36], CR_CDM_ITEM);
   struct VOLCANIC_CR_CDM_ITEM item_2d =
      pvr_csb_unpack((uint32_t *)&kmd_buf0[36], CR_CDM_ITEM);
   assert(item_lin.mode == VOLCANIC_CR_CDM_ITEM_MODE_FORCE_LINEAR);
   assert(item_2d.mode == VOLCANIC_CR_CDM_ITEM_MODE_2D_MORTON);

   assert(hdr.length == kmd_len);
   assert(bct.border_colour_table_address.addr == UINT64_C(0x8000001000));
   assert(cs_base.addr.addr == UINT64_C(0x8000020000));
   assert(ctx_base.addr.addr == UINT64_C(0x8000030000));

   /* 10. Verified Volcanic KMD_STREAM GEOM (44B) & FRAG (380B) packers on 71.2.2448.1212. */
   const struct pvr_volcanic_kmd_geom_stream_info ginfo = {
      .vdm_ctrl_stream_base =
         UINT64_C(0x0001000000000000) | UINT64_C(0x8000050000),
      .border_color_table_addr = PVR_DEV_ADDR(UINT64_C(0x8000001000)),
      .ppp_ctrl = 0x202U,
      .te_psg = 0x20001U,
   };
   uint8_t geom_buf[128] = { 0 };
   uint32_t geom_len = pvr_volcanic_pack_kmd_geom_stream(
      &dev_info, &ginfo, geom_buf, sizeof(geom_buf));
   assert(geom_len == 44U);
   assert(pvr_csb_unpack((uint64_t *)&geom_buf[0], KMD_STREAM_HDR).length ==
          44U);
   uint64_t packed_vdm_base = 0ULL;
   memcpy(&packed_vdm_base, &geom_buf[8], sizeof(packed_vdm_base));
   assert(packed_vdm_base == ginfo.vdm_ctrl_stream_base);

   struct pvr_volcanic_kmd_frag_stream_info finfo = {
      .isp_scissor_base = PVR_DEV_ADDR(UINT64_C(0x8000060000)),
      .isp_dbias_base = PVR_DEV_ADDR(UINT64_C(0x8000070000)),
      .border_color_table_addr = PVR_DEV_ADDR(UINT64_C(0x8000001000)),
      .usc_pixel_output_ctrl = 0x1U,
      .isp_bgobjdepth = 0x3f800000U,
      .isp_bgobjvals = 0x300U,
      .isp_aa = 0U,
      .isp_xtp_pipe_enable = 0x1U,
      .isp_ctl = 0x00107500U,
      .event_pixel_pds_info = 0x201U,
      .event_pixel_pds_data = 0x400U,
   };
   memcpy(finfo.pbe_word[0], pbe_lin_rw, sizeof(pbe_lin_rw));
   memcpy(finfo.pds_bgnd, pds_bgnd, sizeof(pds_bgnd));
   uint8_t frag_buf[416] = { 0 };
   uint32_t frag_len = pvr_volcanic_pack_kmd_frag_stream(
      &dev_info, &finfo, frag_buf, sizeof(frag_buf));
   assert(frag_len == 380U);
   assert(pvr_csb_unpack((uint64_t *)&frag_buf[0], KMD_STREAM_HDR).length ==
          380U);
   uint64_t packed_scissor_base = 0ULL, packed_dbias_base = 0ULL;
   memcpy(&packed_scissor_base, &frag_buf[8], sizeof(packed_scissor_base));
   memcpy(&packed_dbias_base, &frag_buf[16], sizeof(packed_dbias_base));
   assert(packed_scissor_base == UINT64_C(0x8000060000));
   assert(packed_dbias_base == UINT64_C(0x8000070000));

   /* Optional 24 B ZLS_WORD0..2 trailer preserves KMD_STREAM_HDR.length=380. */
   finfo.zls_words[0] = zwords[0];
   finfo.zls_words[1] = zwords[1];
   finfo.zls_words[2] = zwords[2];
   uint32_t zls_frag_len = pvr_volcanic_pack_kmd_frag_stream(
      &dev_info, &finfo, frag_buf, sizeof(frag_buf));
   assert(zls_frag_len == 380U + 24U);
   assert(pvr_csb_unpack((uint64_t *)&frag_buf[0], KMD_STREAM_HDR).length ==
          380U);
   uint64_t unpacked_words[3] = { 0 };
   memcpy(unpacked_words, &frag_buf[380], sizeof(unpacked_words));
   assert(memcmp(unpacked_words, zwords, sizeof(zwords)) == 0);

   /* 11. Volcanic HWRT dataset sizing: 16 B/entry TPC + aligned rgn headers
    * (mirrors pvr_volcanic_pass.c: aligned_tiles = ALIGN_POT(num_tiles, 4),
    * max_tiles_pow2 = next_pow2(max(aligned)), tpc = pow2^2 * 16,
    * rgn = ALIGN(aligned^2 * 4, 64)).
    * 256x256 (8x8 tiles) -> TPC 1024 B, rgn 256 B, rgn_header_size 4 dw.
    * 512x512 (16x16 tiles) -> TPC 4096 B, rgn 1024 B.
    */
   assert(ALIGN_POT(8U, 4U) == 8U && ALIGN_POT(16U, 4U) == 16U);
   assert(util_next_power_of_two64(8U) == 8U);
   assert(util_next_power_of_two64(16U) == 16U);
   {
      const uint64_t tpc_256 = util_next_power_of_two64(8U) *
                               util_next_power_of_two64(8U) * 16U;
      const uint64_t tpc_512 = util_next_power_of_two64(16U) *
                               util_next_power_of_two64(16U) * 16U;
      assert(tpc_256 == 1024U && tpc_512 == 4096U);
      const uint64_t rgn_256 =
         ALIGN_POT((uint64_t)8U * 8U * 4U, 64U);
      const uint64_t rgn_512 =
         ALIGN_POT((uint64_t)16U * 16U * 4U, 64U);
      assert(rgn_256 == 256U && rgn_512 == 1024U);
      assert((8U / 4U) * (8U / 4U) == 4U);
   }

   /* ISP pixel-merge coefficients for 256x256: lower/upper/scale bit-patterns
    * (scale = (16 * 256) / uif(0x3fbb67b2) = 0x452ed9e8). */
   uint32_t merge[6];
   volcanic_isp_merge_fill(256U, 256U, merge);
   assert(merge[0] == 0x3a89309cU && merge[1] == 0x3a89309cU);
   assert(merge[2] == 0x3bddb3d9U && merge[3] == 0x3bddb3d9U);
   assert(merge[4] == 0x452ed9e8U && merge[5] == 0x452ed9e8U);

   /* G4-B Packet 47 goldens: VBO DDMAD, DOUTI coeff, PSTBL, PPP VARYING0. */
   {
      struct pvr_volcanic_compute_pds_prog vbo32 = { 0 };
      const struct pvr_volcanic_vertex_vbo_info v32 = {
         .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x123456780)),
         .stride = 32U,
         .usc_exec_offset = PVR_DEV_ADDR(UINT64_C(0x400)),
         .usc_temps = 3U,
      };
      pvr_volcanic_emit_vertex_pds_vbo(NULL, &v32, &vbo32);
      assert(vbo32.code_size_dw == 2U);
      assert(vbo32.code[0] == 0x00400194U && vbo32.code[1] == 0xfc00282aU);
      assert(vbo32.data_size_dw == 8U && vbo32.temps_used == 2U);
      assert(vbo32.data[0] == 0x20U && vbo32.data[1] == 0U);
      assert(vbo32.data[2] == 0x23456780U && vbo32.data[3] == 0x1U);
      assert(vbo32.data[4] == 0x80000008U && vbo32.data[5] == 0U);
      assert(vbo32.data[6] == (0x400U >> 2) && vbo32.data[7] == 4U);

      const struct pvr_volcanic_dce_shader_info ss32 = {
         .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
         .present = true,
         .max_instances = 64U,
         .flatshade_ctrl = VOLCANIC_DCE_FLATSHADE_CTRL_DEFAULT,
         .vertex_output_stride = 1U,
         .output_size = 8U,
         .input_size = 8U,
         .usc_unified_size = 4U,
         .pds_data_size = 3U,
         .pds_temp_size = 1U,
         .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x510)),
      };
      uint64_t ss32_qws[3] = { 0 };
      pvr_volcanic_pack_dce_shader_state(&ss32, ss32_qws);
      assert(ss32_qws[1] == (UINT64_C(0x0100000610000000) |
                             (UINT64_C(0x510) >> 4)));
   }
   {
      struct pvr_volcanic_compute_pds_prog vbo40 = { 0 };
      const struct pvr_volcanic_vertex_vbo_info v40 = {
         .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x123456780)),
         .stride = 40U,
         .usc_exec_offset = PVR_DEV_ADDR(UINT64_C(0x400)),
         .usc_temps = 3U,
      };
      pvr_volcanic_emit_vertex_pds_vbo(NULL, &v40, &vbo40);
      assert(vbo40.code_size_dw == 3U);
      assert(vbo40.code[0] == 0x00400194U && vbo40.code[1] == 0x00400296U &&
             vbo40.code[2] == 0xfc00283aU);
      assert(vbo40.data_size_dw == 14U && vbo40.temps_used == 2U);
      assert(vbo40.data[0] == 0x28U && vbo40.data[1] == 0U);
      assert(vbo40.data[2] == 0x23456780U && vbo40.data[3] == 0x1U);
      assert(vbo40.data[4] == 0x00000008U && vbo40.data[5] == 0U);
      assert(vbo40.data[6] == 0x234567a0U && vbo40.data[7] == 0x1U);
      assert(vbo40.data[8] == 0x80010002U && vbo40.data[9] == 0U);
      assert(vbo40.data[10] == (0x400U >> 2) && vbo40.data[11] == 4U);
      assert(vbo40.data[12] == 0U && vbo40.data[13] == 0U);

      const struct pvr_volcanic_dce_shader_info ss40 = {
         .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
         .present = true,
         .max_instances = 64U,
         .flatshade_ctrl = VOLCANIC_DCE_FLATSHADE_CTRL_DEFAULT,
         .vertex_output_stride = 1U,
         .output_size = 10U,
         .input_size = 10U,
         .usc_unified_size = 5U,
         .pds_data_size = 4U,
         .pds_temp_size = 1U,
         .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x520)),
      };
      uint64_t ss40_qws[3] = { 0 };
      pvr_volcanic_pack_dce_shader_state(&ss40, ss40_qws);
      assert(ss40_qws[1] == (UINT64_C(0x0140000810000000) |
                             (UINT64_C(0x520) >> 4)));
   }
   {
      struct pvr_volcanic_compute_pds_prog c4np = { 0 };
      for (unsigned n = 1; n <= 64; n++) {
         struct pvr_volcanic_coeff_pds_info info = { .npc = n };
         pvr_volcanic_emit_coeff_pds(&info, &c4np);
         unsigned last = c4np.code_size_dw - 1;
         assert(last == (n - 1) / 4);
         assert(((c4np.data[2 * last] >> 18) & 3) == (n - 1) % 4);
         assert(c4np.data[2 * last + 1] >> 31);
      }
      const struct pvr_volcanic_coeff_pds_info mixed = {
         .emit_z = true, .emit_w = true, .smooth = 2, .flat = 1, .npc = 2, .flat_vertex = 1,
      };
      pvr_volcanic_emit_coeff_pds(&mixed, &c4np);
      assert(c4np.code_size_dw == 5);
      assert(c4np.data[0] == 0x03000202 && c4np.data[2] == 0x03000000);
      assert(c4np.data[4] == 0x03050404 && c4np.data[6] == 0x01000808);
      assert(c4np.data[8] == 0x03040a0a && c4np.data[9] == 0x81400000);
      const struct pvr_volcanic_coeff_pds_info c4n = { .npc = 4U };
      pvr_volcanic_emit_coeff_pds(&c4n, &c4np);
      assert(c4np.code_size_dw == 1U && c4np.code[0] == 0xf4000004U);
      assert(c4np.data_size_dw == 4U && c4np.temps_used == 0U);
      assert(c4np.data[0] == 0x030c0202U && c4np.data[1] == 0x80000000U);
      assert(c4np.data[2] == 0U && c4np.data[3] == 0U);

      struct pvr_volcanic_compute_pds_prog c4p = { 0 };
      const struct pvr_volcanic_coeff_pds_info c4 = { .smooth = 4U };
      pvr_volcanic_emit_coeff_pds(&c4, &c4p);
      assert(c4p.code[0] == 0xf4000004U);
      assert(c4p.data[0] == 0x030d0202U && c4p.data[1] == 0x80000000U);

      struct pvr_volcanic_compute_pds_prog c6np = { 0 };
      const struct pvr_volcanic_coeff_pds_info c6n = { .npc = 6U };
      pvr_volcanic_emit_coeff_pds(&c6n, &c6np);
      assert(c6np.code_size_dw == 2U);
      assert(c6np.code[0] == 0xf0000004U && c6np.code[1] == 0xf400080cU);
      assert(c6np.data_size_dw == 4U && c6np.temps_used == 0U);
      assert(c6np.data[0] == 0x030c0202U && c6np.data[1] == 0U);
      assert(c6np.data[2] == 0x03040a0aU && c6np.data[3] == 0x81000000U);

      struct pvr_volcanic_compute_pds_prog c6p = { 0 };
      const struct pvr_volcanic_coeff_pds_info c6 = { .smooth = 6U };
      pvr_volcanic_emit_coeff_pds(&c6, &c6p);
      assert(c6p.code[0] == 0xf0000004U && c6p.code[1] == 0xf400080cU);
      assert(c6p.data[0] == 0x030d0202U && c6p.data[1] == 0U);
      assert(c6p.data[2] == 0x03050a0aU && c6p.data[3] == 0x81000000U);

      /* Perspective FITRP with W emitted at cf0..2 (Zink C2_QUAD: 5 varyings). */
      struct pvr_volcanic_compute_pds_prog c5w = { 0 };
      const struct pvr_volcanic_coeff_pds_info c5wi = {
         .smooth = 5U,
         .emit_w = true,
      };
      pvr_volcanic_emit_coeff_pds(&c5wi, &c5w);
      assert(c5w.code_size_dw == 3U);
      assert(c5w.code[0] == 0xf0000004U &&
             c5w.code[1] == 0xf000080cU &&
             c5w.code[2] == 0xf4001014U);
      assert(c5w.data_size_dw == 8U && c5w.temps_used == 0U);
      assert(c5w.data[0] == 0x03000000U && c5w.data[1] == 0x00000000U);
      assert(c5w.data[2] == 0x030d0202U && c5w.data[3] == 0x00400000U);
      assert(c5w.data[4] == 0x03010a0aU && c5w.data[5] == 0x81400000U);
   }
   {
      uint64_t e_b1[2] = { 0 };
      pvr_volcanic_pack_pixel_shader_table_entry(
         PVR_DEV_ADDR(UINT64_C(0x1000)),
         PVR_DEV_ADDR(0U),
         PVR_DEV_ADDR(UINT64_C(0x3400)),
         0U, 4U, 0U, 12U, e_b1);
      assert((uint32_t)e_b1[1] == 0x00400500U);
      assert(((e_b1[1] >> 36) & UINT64_C(0xfffffff)) == (UINT64_C(0x3400) >> 4));
      struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY1 u_b1 =
         pvr_csb_unpack(&e_b1[1], TA_PIXEL_SHADER_TABLE_ENTRY1);
      assert(u_b1.pds_coeff_data_size == 1U && u_b1.usc_common_size == 1U &&
             u_b1.prim_pack_en && !u_b1.disable_tri_merge);

      uint64_t e_b2[2] = { 0 };
      pvr_volcanic_pack_pixel_shader_table_entry(
         PVR_DEV_ADDR(UINT64_C(0x1000)),
         PVR_DEV_ADDR(UINT64_C(0x2080)),
         PVR_DEV_ADDR(UINT64_C(0x3400)),
         4U, 4U, 48U, 18U, e_b2);
      assert((uint32_t)e_b2[1] == 0x08400901U);
      assert(((e_b2[0] >> 28) & UINT64_C(0xfffffff)) == (UINT64_C(0x2080) >> 4));
      struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY1 u_b2 =
         pvr_csb_unpack(&e_b2[1], TA_PIXEL_SHADER_TABLE_ENTRY1);
      assert(u_b2.usc_common_size == 2U && u_b2.usc_unified_size == 1U);
      assert(u_b2.pds_data_size == 1U && u_b2.pds_coeff_data_size == 1U);
      assert(u_b2.pds_coeff_code_base.addr == UINT64_C(0x3400));
   }
   {
      assert(pvr_volcanic_pack_pds_inst_douti(false, true, 0U, 0U) == 0xf4000004U);
      assert(pvr_volcanic_pack_pds_inst_douti(false, false, 0U, 0U) == 0xf0000004U);
      assert(pvr_volcanic_pack_pds_inst_douti(false, true, 1U, 1U) == 0xf400080cU);
   }
   {
      struct pvr_volcanic_ppp_single_vp_info p_smooth = ppp_info;
      p_smooth.vtxsize = 8U;
      p_smooth.f32_linear = 4U;
      p_smooth.f32_npc = 0U;
      p_smooth.f32_flat = 0U;
      uint32_t w_smooth[23] = { 0 };
      assert(pvr_volcanic_pack_ppp_single_viewport_state(
                &p_smooth, w_smooth, ARRAY_SIZE(w_smooth)) == 23U);
      assert(w_smooth[15] == 0x08010000U);
      assert(w_smooth[16] == 0x00000004U);

      struct pvr_volcanic_ppp_single_vp_info p_npc = ppp_info;
      p_npc.vtxsize = 8U;
      p_npc.f32_linear = 0U;
      p_npc.f32_npc = 4U;
      p_npc.f32_flat = 0U;
      uint32_t w_npc[23] = { 0 };
      assert(pvr_volcanic_pack_ppp_single_viewport_state(
                &p_npc, w_npc, ARRAY_SIZE(w_npc)) == 23U);
      assert(w_npc[15] == 0x08010000U);
      assert(w_npc[16] == 0x00040000U);
   }

   /* DCE stage=4 secondary SH upload: BIT(50) (stage_aux_flag) selects
    * VS secondary (0 -> 0x0480_0000_0800_0000) vs DDM/TES/GS secondary
    * (1 -> 0x0484_0000_0800_0000). */
   {
      uint64_t qws[3] = { 0 };
      const struct pvr_volcanic_dce_shader_info vs_sec = {
         .stage = VOLCANIC_DCE_SHADER_STAGE_DDM_SECONDARY,
         .stage_aux_flag = false,
         .present = false,
         .vertex_output_stride = 1U,
         .usc_common_size = 1U, /* DIV_ROUND_UP(16, 64) */
         .pds_data_size = 1U,   /* DIV_ROUND_UP(4, 4) */
         .pds_temp_size = 0U,
         .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x1000)),
         .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x2000)),
      };
      pvr_volcanic_pack_dce_shader_state(&vs_sec, qws);
      assert(qws[0] == 0x0480000008000000ULL);
      assert((qws[0] & (UINT64_C(1) << 50)) == 0ULL);
      assert(qws[1] == 0x0001000200000100ULL);
      assert(qws[2] == 0x0000000000002000ULL);

      struct pvr_volcanic_dce_shader_info ddm_sec = vs_sec;
      ddm_sec.stage_aux_flag = true;
      pvr_volcanic_pack_dce_shader_state(&ddm_sec, qws);
      assert(qws[0] == 0x0484000008000000ULL);
      assert(qws[1] == 0x0001000200000100ULL);
      assert(qws[2] == 0x0000000000002000ULL);
   }

   /* Packet 55 §2.5-§2.6: multi-VBO DDMAD (N=1, N=2, N=3). */
   {
      struct pvr_volcanic_vertex_pds_info vs = { .usc_temps = 2 };
      const struct pvr_volcanic_vertex_vbo_dma one = {
         .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x8000)),
         .stride = 32U,
         .copy_dwords = 8U,
         .dst_vi_offset = 0U,
         .instanced = false,
      };
      struct pvr_volcanic_compute_pds_prog p1 = { 0 };
      pvr_volcanic_emit_vertex_pds_vbo_multi(
         NULL, &one, 1U, &vs, 0, 0, &p1);
      assert(p1.code_size_dw == 2U && p1.temps_used == 2U);
      /* §2.6: q_base=1, d_stride=1: DDMAD(1,0,1,2), DOUTU(0,3). */
      assert(p1.code[0] == 0x00500194U);
      assert(p1.code[1] == 0xfc00202aU);
      assert(p1.data[0] == 0U && p1.data[1] == 32U);
      assert(p1.data[2 * 1 + 0] == 0x8000U && p1.data[2 * 1 + 1] == 0U);
      assert(p1.data[2 * 2 + 0] == (0x80000000U | 8U));
      assert(p1.data_size_dw == 8U);

      const struct pvr_volcanic_vertex_vbo_dma two[2] = {
         { .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x8000)),
           .stride = 32U, .copy_dwords = 8U, .dst_vi_offset = 0U,
           .instanced = false },
         { .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x9000)),
           .stride = 16U, .copy_dwords = 4U, .dst_vi_offset = 8U,
           .instanced = true },
      };
      struct pvr_volcanic_compute_pds_prog p2 = { 0 };
      pvr_volcanic_emit_vertex_pds_vbo_multi(
         NULL, two, 2U, &vs, 0, 0, &p2);
      assert(p2.code_size_dw == 3U && p2.temps_used == 2U);
      /* §2.6: q_base=2: DDMAD(1,0,2,3), DDMAD(2,1,4,5), DOUTU(0,6). */
      assert(p2.code[0] == 0x00500215U);
      assert(p2.code[1] == 0x00608317U);
      assert(p2.code[2] == 0xfc002042U);
      assert(p2.data[2 * 5 + 0] == (0x80000000U | (8U << 13) | 4U));
      assert(p1.data[2 * 2 + 0] == (0x80000000U | 8U)); /* N=1 last bit */
      assert(p2.data[2 * 3 + 0] == (0U | 8U));          /* N=2 first: last=0 */

      const struct pvr_volcanic_vertex_vbo_dma three[3] = {
         { .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x8000)),
           .stride = 32U, .copy_dwords = 4U, .dst_vi_offset = 0U,
           .instanced = false },
         { .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x9000)),
           .stride = 16U, .copy_dwords = 4U, .dst_vi_offset = 4U,
           .instanced = false },
         { .buffer_addr = PVR_DEV_ADDR(UINT64_C(0xa000)),
           .stride = 8U, .copy_dwords = 2U, .dst_vi_offset = 8U,
           .instanced = true },
      };
      struct pvr_volcanic_compute_pds_prog p3 = { 0 };
      pvr_volcanic_emit_vertex_pds_vbo_multi(
         NULL, three, 3U, &vs, 0, 0, &p3);
      assert(p3.code_size_dw == 4U && p3.temps_used == 2U);
      assert(p3.data[2 * 7 + 0] ==
             (0x80000000U | (8U << 13) | 2U)); /* final last=1 */
      struct pvr_volcanic_vertex_vbo_dma sixteen[16];
      for (unsigned i = 0; i < 16; i++) {
         sixteen[i] = one;
         sixteen[i].copy_dwords = 1;
         sixteen[i].dst_vi_offset = 2 + i;
         sixteen[i].buffer_addr.addr += 4 * i;
      }
      vs.has_base_vertex = true;
      vs.base_vertex_reg = 1;
      vs.has_vertex_id = true;
      pvr_volcanic_emit_vertex_pds_vbo_multi(NULL, sixteen, 16, &vs, (uint32_t)-5, 9, &p3);
      assert(p3.code_size_dw == 19 && p3.data_size_dw == 88);
      assert(p3.data[76] == ((16U << 13) | 1)); /* penultimate DDMAD last=0 */
      assert(p3.data[78] == sixteen[15].buffer_addr.addr);
      assert(p3.data[80] == (0x80000000U | (17U << 13) | 1)); /* final DDMAD last=1 */
      assert(p3.data[84] == (uint32_t)-5 && p3.data[85] == 9);
      assert(p3.data[86] == 1 && p3.data[87] == (0x80000000U | 2)); /* final DOUTW last=1 */

      /* Boundary coverage: n == 0 and n == 1 with sysvals enabled. */
      struct pvr_volcanic_compute_pds_prog p0_sv = { 0 };
      pvr_volcanic_emit_vertex_pds_vbo_multi(NULL, NULL, 0U, &vs, 3U, 4U, &p0_sv);
      assert(p0_sv.code_size_dw == 3U && p0_sv.data_size_dw == 8U);
      assert(p0_sv.data[6] == 1U && p0_sv.data[7] == (0x80000000U | 2U));

      struct pvr_volcanic_compute_pds_prog p1_sv = { 0 };
      pvr_volcanic_emit_vertex_pds_vbo_multi(NULL, &one, 1U, &vs, 3U, 4U, &p1_sv);
      assert(p1_sv.code_size_dw == 4U && p1_sv.data_size_dw == 12U);
      assert(p1_sv.data[4] ==
             (0x80000000U | (one.dst_vi_offset << 13) | one.copy_dwords)); /* sole DDMAD last=1 */
      assert(p1_sv.data[10] == 1U && p1_sv.data[11] == (0x80000000U | 2U)); /* final DOUTW last=1 */

      vs.has_instance_id = true;
      vs.instance_id_reg = 2;
      vs.instance_id = 7;
      vs.has_draw_id = true;
      vs.draw_id_reg = 3;
      vs.draw_id = 11;
      pvr_volcanic_emit_vertex_pds_vbo_multi(NULL, sixteen, 16, &vs, 0, 5, &p3);
      assert(p3.data[0] == 0 && p3.data[85] == 5);
      assert(p3.data[87] == 7 && p3.data[88] == 11);
   }

   /* Ordinary depth testing does not require shader feedback. Depth-only
    * draws bypass all FS flags; depth export takes priority over discard.
    */
   assert(pvr_volcanic_passtype(true, false, false, false) == VOLCANIC_TA_PASSTYPE_OPAQUE);
   assert(pvr_volcanic_passtype(false, true, true, true) == VOLCANIC_TA_PASSTYPE_OPAQUE);
   assert(pvr_volcanic_passtype(true, false, false, true) == VOLCANIC_TA_PASSTYPE_TRANSLUCENT);
   assert(pvr_volcanic_passtype(true, false, true, true) == VOLCANIC_TA_PASSTYPE_PUNCH_THROUGH);
   assert(pvr_volcanic_passtype(true, true, true, true) == VOLCANIC_TA_PASSTYPE_DEPTH_FEEDBACK);

   /* Clamp after interpolation: send unclamped Z to the shader and use
    * its depth for the ISP test. Don't clip away the outside portions.
    */
   {
      struct pvr_volcanic_ppp_single_vp_info clamp = ppp_info;
      clamp.clip_mode = VOLCANIC_TA_CLIP_MODE_NO_FRONT_OR_REAR;
      clamp.unclamped_z_pres = true;
      clamp.passtype = pvr_volcanic_passtype(true, true, false, false);
      uint32_t words[23];
      test_check(pvr_volcanic_pack_ppp_single_viewport_state(
                    &clamp, words, ARRAY_SIZE(words)) == ARRAY_SIZE(words) &&
                    ((words[2] >> 25) & 7) == VOLCANIC_TA_PASSTYPE_DEPTH_FEEDBACK &&
                    (words[15] & BITFIELD_BIT(21)) && !(words[19] & (3U << 10)),
                 "depth clamp uses unclipped Z and ISP depth feedback");
      clamp.clip_mode = VOLCANIC_TA_CLIP_MODE_FRONT_REAR_DEPTH;
      clamp.unclamped_z_pres = false;
      clamp.passtype = pvr_volcanic_passtype(false, false, false, false);
      pvr_volcanic_pack_ppp_single_viewport_state(&clamp, words, ARRAY_SIZE(words));
      test_check(((words[19] >> 10) & 3) == 2 && !(words[15] & BITFIELD_BIT(21)),
                 "clamp without a fragment shader generates clamped primitives");
      struct pvr_volcanic_compute_pds_prog prog;
      const struct pvr_volcanic_coeff_pds_info coeff = { .emit_z = true, .bias_z = true };
      pvr_volcanic_emit_coeff_pds(&coeff, &prog);
      test_check(prog.data[0] == 0x0b000202, "depth bias applied to feedback Z");
   }

   /* Packet 54 §2.3: PASSTYPE_TRANSLUCENT + disable_tri_merge via _ex. */
   {
      uint64_t e_tr[2] = { 0 };
      pvr_volcanic_pack_pixel_shader_table_entry_ex(
         PVR_DEV_ADDR(UINT64_C(0x1000)),
         PVR_DEV_ADDR(0U),
         PVR_DEV_ADDR(0U),
         0U, 0U, 0U, 0U, true, e_tr);
      struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY1 u_tr =
         pvr_csb_unpack(&e_tr[1], TA_PIXEL_SHADER_TABLE_ENTRY1);
      assert(u_tr.disable_tri_merge && u_tr.prim_pack_en);
      struct pvr_volcanic_ppp_single_vp_info p_tr = ppp_info;
      p_tr.passtype = VOLCANIC_TA_PASSTYPE_TRANSLUCENT;
      uint32_t w_tr[23] = { 0 };
      assert(pvr_volcanic_pack_ppp_single_viewport_state(
                &p_tr, w_tr, ARRAY_SIZE(w_tr)) == 23U);
      assert((w_tr[2] >> 25 & 7U) == VOLCANIC_TA_PASSTYPE_TRANSLUCENT);
   }

   /* Sample-rate coefficient pool: units * samples must fit in 63. The
    * hardware thresholds are at 15 vec4 inputs with 4x sample shading and
    * at 31 vec4 with 2x (each plus the generated Z/W coefficients).
    */
   {
      const uint32_t zw_dwords = 3U * 2U; /* generated Z, W */
      assert(pvr_volcanic_fs_coeff_common_units(0U) == 0U);
      assert(pvr_volcanic_fs_coeff_common_units(3U * 58U) == 15U);
      assert(pvr_volcanic_fs_coeff_common_fits(
         zw_dwords + 3U * 4U * 14U, true, 4U));
      assert(!pvr_volcanic_fs_coeff_common_fits(
         zw_dwords + 3U * 4U * 15U, true, 4U));
      assert(pvr_volcanic_fs_coeff_common_fits(
         zw_dwords + 3U * 4U * 30U, true, 2U));
      assert(!pvr_volcanic_fs_coeff_common_fits(
         zw_dwords + 3U * 4U * 31U, true, 2U));
      /* Per-pixel shading and single-sample execution allocate once. */
      assert(pvr_volcanic_fs_coeff_common_fits(
         zw_dwords + 3U * 4U * 31U, false, 4U));
      assert(pvr_volcanic_fs_coeff_common_fits(
         zw_dwords + 3U * 4U * 31U, true, 1U));
      assert(pvr_volcanic_fs_coeff_common_fits(0U, true, 8U));

      uint64_t e_sc[2] = { 0 };
      const uint32_t dwords15 = zw_dwords + 3U * 4U * 15U;
      pvr_volcanic_pack_pixel_shader_table_entry_ex(PVR_DEV_ADDR(0U),
                                                    PVR_DEV_ADDR(0U),
                                                    PVR_DEV_ADDR(0U), 0U, 0U, 0U,
                                                    dwords15, false, e_sc);
      struct VOLCANIC_TA_PIXEL_SHADER_TABLE_ENTRY1 u_sc =
         pvr_csb_unpack(&e_sc[1], TA_PIXEL_SHADER_TABLE_ENTRY1);
      assert(u_sc.usc_common_size == 16U);
   }

   /* Packet 54 §3.2: pvr_volcanic_pack_pds_bgnd with texunicode/texturedatas. */
   {
      uint64_t bgnd[3] = { 0 };
      pvr_volcanic_pack_pds_bgnd(
         0x1000ULL, 0x2000ULL, 0x3000ULL, 32U, 0U, 4U, bgnd);
      assert((bgnd[0] & 0xffffffffULL) == 0x1000ULL);
      assert(((bgnd[0] >> 32) & 0xffffffffULL) == 0x2000ULL);
      assert((bgnd[1] & 0xffffffffULL) == 0x3000ULL);
      assert((bgnd[2] & 0x3fULL) == 1ULL); /* unified = (32+63)>>6 */
      assert(bgnd[2] != 0ULL);
   }

   /* CSF4 production CDM helper & packet checks (evaluated even under NDEBUG). */
   {
      const struct {
         uint32_t wg_x;
         bool uses_barriers;
         bool global_shmem;
         uint32_t shared_size;
         bool has_wgid;
         uint32_t expect_wg_mode;
         uint32_t expect_common_size;
      } csf4_cases[] = {
         { 16U, false, true, 64U, false, 1U, 0U },
         { 16U, true, true, 64U, false, 1U, 0U },
         { 16U, false, false, 0U, false, 0U, 0U },
         { 256U, true, true, 1024U, true, 1U, 1U },
         { 256U, true, true, 64U, true, 1U, 1U },
         /* Multi-slot CSF4 shader using cs[3] slot broadcast without WorkGroupID:
          * usc_coeffs == 4U must still request 1 Common Store unit.
          */
         { 256U, true, true, 64U, false, 1U, 1U },
      };
      test_check(pvr_volcanic_compute_usc_common_size(0U, false) == 0U,
                 "zero local mem and zero coeffs gives usc_common_size=0");
      test_check(pvr_volcanic_compute_usc_common_size(0U, true) == 1U,
                 "zero local mem with active coeffs gives usc_common_size=1");
      test_check(pvr_volcanic_compute_usc_common_size(16 + 2048, true) == 33 &&
                 pvr_volcanic_compute_usc_common_size(16 + 4080, true) == 64 &&
                 pvr_volcanic_compute_usc_common_size(16 + 4084, true) == 65 &&
                 pvr_volcanic_compute_usc_common_size(16 + 4096, true) == 65,
                 "round WorkGroupID prefix and tile together in 64-byte units");

      /* Workgroups with several tasks: 128 units per cluster, and two halves
       * of 480 registers for the temps.
       */
      test_check(pvr_volcanic_compute_barrier_common_size(128U, 128U, 91U, 4U) == 0U &&
                 pvr_volcanic_compute_barrier_common_size(1U, 128U, 240U, 4U) == 0U,
                 "a single task can't wait for another one");
      test_check(pvr_volcanic_compute_barrier_common_size(256U, 128U, 91U, 4U) == 26U,
                 "5 tasks of 96 registers per half allow 4 workgroups");
      test_check(pvr_volcanic_compute_barrier_common_size(256U, 128U, 110U, 4U) == 33U,
                 "4 tasks of 120 registers per half allow 3 workgroups");
      test_check(pvr_volcanic_compute_barrier_common_size(256U, 128U, 240U, 4U) == 65U,
                 "one workgroup is always possible");
      for (uint32_t tasks = 2U; tasks <= 8U; tasks++) {
         for (uint32_t temps = 0U; temps <= 248U; temps++) {
            const uint32_t units = pvr_volcanic_compute_barrier_common_size(
               tasks * 128U - 1U, 128U, temps, 4U);
            const uint32_t half_tasks = 480U / ALIGN_POT(temps + 4U, 8U);
            const uint32_t workgroups = 128U / units;
            /* Waiting tasks leave space for one more, or there are none of
             * other workgroups.
             */
            if (workgroups < 1U ||
                (workgroups > 1U && workgroups * (tasks - 1U) >= half_tasks)) {
               test_check(false, "workgroups with barriers make progress");
            }
         }
      }

      for (unsigned i = 0; i < ARRAY_SIZE(csf4_cases); ++i) {
         const uint32_t usc_coeffs = csf4_cases[i].global_shmem && csf4_cases[i].wg_x > 128U ? 4U : 0U;
         struct pvr_volcanic_cdm_kernel_info cinfo = {
            .wg_mode = pvr_volcanic_compute_wg_mode(4U,
                                                    csf4_cases[i].wg_x,
                                                    csf4_cases[i].uses_barriers,
                                                    csf4_cases[i].global_shmem,
                                                    csf4_cases[i].shared_size),
            .usc_unified_size = 16U,
            .pds_temp_size = 1U,
            .pds_data_size = 2U,
            .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY,
            .pds_data_addr = PVR_DEV_ADDR(UINT64_C(0x1000)),
            .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x2000)),
            .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE,
            .max_instances = 128U,
            .event_type = 2U,
            .usc_common_size = pvr_volcanic_compute_usc_common_size(
               0U, csf4_cases[i].has_wgid || usc_coeffs > 0U),
            .workgroup_size_x = csf4_cases[i].wg_x,
            .workgroup_size_y = 1U,
            .workgroup_size_z = 1U,
         };
         uint32_t pkt[8] = { 0 };
         pvr_volcanic_pack_cdm_kernel(&cinfo, pkt);
         struct VOLCANIC_CDMCTRL_KERNEL0 uk0 =
            pvr_csb_unpack(&pkt[0], CDMCTRL_KERNEL0);
         struct VOLCANIC_CDMCTRL_KERNEL8 uk8 =
            pvr_csb_unpack(&pkt[6], CDMCTRL_KERNEL8);
         test_check(uk0.wg_mode == csf4_cases[i].expect_wg_mode,
                    "CSF4 packed CDM wg_mode matches production helper");
         test_check(uk8.usc_common_size == csf4_cases[i].expect_common_size,
                    "CSF4 packed CDM usc_common_size matches production helper");
      }
   }

   /* Multi-viewport PPP packing, non-solid OBJTYPE, clip_mode=0, stencil ops,
    * viewport_index/layer OUTPUT_SEL, and clip/cull planes.
    */
   {
      float viewports[4][6];
      struct pvr_volcanic_ppp_state_info mv = {
         .viewports = viewports,
         .dce_scissor_active = true,
         .sc_enable = true,
         .db_enable = true,
         .stencil_test_enable = true,
         .objtype = VOLCANIC_TA_OBJTYPE_LINE_FILLED_TRIANGLE,
         .passtype = VOLCANIC_TA_PASSTYPE_OPAQUE,
         .depth_write_disable = false,
         .depth_cmp_mode = VOLCANIC_TA_CMPMODE_LESS,
         .point_line_width = 47U,
         .stencil_ref = 0x5aU,
         .stencil_front = {
            .cmp_mode = VOLCANIC_TA_CMPMODE_EQUAL,
            .sfail_op = VOLCANIC_TA_ISPB_STENCILOP_KEEP,
            .dpfail_op = VOLCANIC_TA_ISPB_STENCILOP_REPLACE,
            .dppass_op = VOLCANIC_TA_ISPB_STENCILOP_INVERT,
            .compare_mask = 0x0fU,
            .write_mask = 0xf0U,
         },
         .shader_table_index = 7U,
         .viewport_count = 4U,
         .vtxsize = 10U,
         .vpt_tgt_pres = true,
         .render_tgt_pres = true,
         .rhw_pres = true,
         .clip_cull_planes = 0x030fU,
         .output_clip_planes = 2U,
         .f32_linear = 2U,
         .winding_ccw = true,
         .clip_mode = false,
         .flatshade_vtx = VOLCANIC_TA_FLATSHADE_VTX_VERTEX_0,
         .cullmode = VOLCANIC_TA_CULLMODE_CULL_CW,
      };
      for (uint32_t v = 0U; v < 4U; v++) {
         viewports[v][0] = 64.0f + (float)v * 32.0f;
         viewports[v][1] = 64.0f;
         viewports[v][2] = 64.0f;
         viewports[v][3] = 64.0f;
         viewports[v][4] = 0.0f;
         viewports[v][5] = 1.0f;
      }
      uint32_t mv_words[PVR_VOLCANIC_MAX_PPP_DWORDS] = { 0 };
      const uint32_t mv_len =
         pvr_volcanic_pack_ppp_state(&mv, mv_words, ARRAY_SIZE(mv_words));
      test_check(mv_len == 40U, "4-viewport stencil PPP state length is 40 dwords");

      struct VOLCANIC_TA_STATE_HEADER hdr = pvr_csb_unpack(&mv_words[0], TA_STATE_HEADER);
      test_check(hdr.view_port_count == 3U && hdr.pres_ispctl_fb && hdr.pres_ppp_ctrl,
                 "multi-viewport PPP header sets view_port_count=3");
      struct VOLCANIC_TA_STATE_ISPA ispa = pvr_csb_unpack(&mv_words[2], TA_STATE_ISPA);
      test_check(ispa.objtype == VOLCANIC_TA_OBJTYPE_LINE_FILLED_TRIANGLE &&
                 ispa.pointlinewidth == 47U && ispa.sref == 0x5aU,
                 "ISPA encodes LINE_FILLED_TRIANGLE, line width, and stencil ref");
      struct VOLCANIC_TA_STATE_ISPB ispb = pvr_csb_unpack(&mv_words[3], TA_STATE_ISPB);
      test_check(ispb.scmpmode == VOLCANIC_TA_CMPMODE_EQUAL &&
                 ispb.sop2 == VOLCANIC_TA_ISPB_STENCILOP_REPLACE &&
                 ispb.sop3 == VOLCANIC_TA_ISPB_STENCILOP_INVERT &&
                 ispb.scmpmask == 0x0fU && ispb.swmask == 0xf0U,
                 "ISPB encodes stencil ops and compare/write masks");
      /* Offsets after ISPB (idx 4): FSR(1) + RCLIP(2) + 4*VP(24) + WCLAMP(1) = +28 -> 32 */
      struct VOLCANIC_TA_OUTPUT_SEL osel = pvr_csb_unpack(&mv_words[32], TA_OUTPUT_SEL);
      test_check(osel.vpt_tgt_pres && osel.render_tgt_pres &&
                 osel.clip_cull_planes == 0x030fU && osel.vtxsize == 10U,
                 "OUTPUT_SEL sets vpt_tgt_pres, render_tgt_pres, and clip_cull_planes");
      struct VOLCANIC_TA_STATE_VARYING2 v2 = pvr_csb_unpack(&mv_words[35], TA_STATE_VARYING2);
      test_check(v2.output_clip_planes == 2U, "VARYING2 sets output_clip_planes");
      struct VOLCANIC_TA_STATE_PPP_CTRL ctrl = pvr_csb_unpack(&mv_words[36], TA_STATE_PPP_CTRL);
      test_check(!ctrl.clip_mode && ctrl.cullmode == VOLCANIC_TA_CULLMODE_CULL_CW,
                 "PPP_CTRL disables clip_mode for depthClamp");

      /* Don't rely on an XML pack/unpack round trip for the export ABI. */
      for (unsigned bit = 18; bit <= 20; bit++) {
         mv.psprite_size_pres = bit == 18;
         mv.vpt_tgt_pres = bit == 19;
         mv.render_tgt_pres = bit == 20;
         test_check(pvr_volcanic_pack_ppp_state(&mv, mv_words, ARRAY_SIZE(mv_words)) == mv_len &&
                    (mv_words[32] & (7U << 18)) == (1U << bit),
                    "TA_OUTPUT_SEL point size, viewport and layer bits are independent");
      }
   }

   /* Volcanic format table checks for BC1..BC7, 4444, 10_10_10_2, R11G11B10_FLOAT. */
   {
      test_check(pvr_volcanic_get_tex_format(VK_FORMAT_BC1_RGB_UNORM_BLOCK) ==
                 VOLCANIC_TEXSTATE_FORMAT_UBC1, "BC1_RGB -> UBC1");
      test_check(pvr_volcanic_get_tex_format(VK_FORMAT_BC3_SRGB_BLOCK) ==
                 VOLCANIC_TEXSTATE_FORMAT_UBC3, "BC3_SRGB -> UBC3");
      test_check(pvr_volcanic_get_tex_format(VK_FORMAT_BC4_SNORM_BLOCK) ==
                 VOLCANIC_TEXSTATE_FORMAT_SBC4, "BC4_SNORM -> SBC4");
      test_check(pvr_volcanic_get_tex_format(VK_FORMAT_BC6H_SFLOAT_BLOCK) ==
                 VOLCANIC_TEXSTATE_FORMAT_SBC6, "BC6H_SFLOAT -> SBC6");
      test_check(pvr_volcanic_get_tex_format(VK_FORMAT_BC7_SRGB_BLOCK) ==
                 VOLCANIC_TEXSTATE_FORMAT_UBC7, "BC7_SRGB -> UBC7");
      test_check(pvr_volcanic_get_tex_format(VK_FORMAT_A4R4G4B4_UNORM_PACK16) ==
                 VOLCANIC_TEXSTATE_FORMAT_A4R4G4B4, "A4R4G4B4 -> A4R4G4B4");
      test_check(pvr_volcanic_get_tex_format(VK_FORMAT_A4B4G4R4_UNORM_PACK16) ==
                 VOLCANIC_TEXSTATE_FORMAT_A4R4G4B4, "A4B4G4R4 -> A4R4G4B4");
      const struct pvr_format_table ft = pvr_volcanic_get_format_table();
      test_check((ft.formats[PIPE_FORMAT_R11G11B10_FLOAT].bind & PVR_BIND_VERTEX_BUFFER) != 0,
                 "R11G11B10_FLOAT supports vertex buffer bind");
      test_check((ft.formats[PIPE_FORMAT_B10G10R10A2_USCALED].bind & PVR_BIND_VERTEX_BUFFER) != 0,
                 "B10G10R10A2_USCALED supports vertex buffer bind");
   }

   /* CSF4 intra-stream USC MCU flush kernel packing. */
   {
      uint32_t flush_dw[8] = { 0 };
      pvr_volcanic_pack_cdm_usc_flush_kernel(PVR_DEV_ADDR(UINT64_C(0x3000)),
                                             PVR_DEV_ADDR(UINT64_C(0x4000)),
                                             2U,
                                             1U,
                                             128U,
                                             flush_dw);
      struct VOLCANIC_CDMCTRL_KERNEL0 fk0 =
         pvr_csb_unpack(&flush_dw[0], CDMCTRL_KERNEL0);
      struct VOLCANIC_CDMCTRL_KERNEL1 fk1 =
         pvr_csb_unpack(&flush_dw[1], CDMCTRL_KERNEL1);
      struct VOLCANIC_CDMCTRL_KERNEL2 fk2 =
         pvr_csb_unpack(&flush_dw[2], CDMCTRL_KERNEL2);
      struct VOLCANIC_CDMCTRL_KERNEL8 fk8 =
         pvr_csb_unpack(&flush_dw[6], CDMCTRL_KERNEL8);
      struct VOLCANIC_CDMCTRL_KERNEL9 fk9 =
         pvr_csb_unpack(&flush_dw[7], CDMCTRL_KERNEL9);
      test_check(fk0.block_type == VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL &&
                 fk0.usc_target == VOLCANIC_CDMCTRL_USC_TARGET_ALL &&
                 fk0.pds_data_size == 2U,
                 "CSF4 USC flush kernel0 packs ALL target and PDS data chunks");
      test_check(fk1.data_addr.addr == UINT64_C(0x3000) &&
                 fk1.sd_type == VOLCANIC_CDMCTRL_SD_TYPE_USC &&
                 fk1.usc_common_shared,
                 "CSF4 USC flush kernel1 packs SD_TYPE_USC and shared flag");
      test_check(fk2.code_addr.addr == UINT64_C(0x4000),
                 "CSF4 USC flush kernel2 packs PDS code offset");
      test_check(fk8.max_instances == 0U && fk8.usc_common_size == 1U,
                 "CSF4 USC flush kernel8 packs 128 max_instances and 1 common chunk");
      test_check(fk9.workgroup_size_x == 0U && fk9.workgroup_size_y == 0U &&
                 fk9.workgroup_size_z == 0U,
                 "CSF4 USC flush kernel9 packs 1x1x1 workgroup");
   }

   /* GPL Fast-Link mapped PDS DOUTI varying linker. */
   {
      struct pvr_volcanic_coeff_pds_mapped_info map = {
         .emit_z = true,
         .emit_w = true,
         .flat_vertex = 0U,
         .entry_count = 3U,
         .entries = {
            /* location=2 vec4 smooth mapped from VS slot 7 -> FS cf_set 2 */
            { .dest_cf_set = 2U, .src_slot = 7U, .count = 4U, .persp = true, .flat = false },
            /* location=1 scalar flat mapped from VS slot 6 -> FS cf_set 6 */
            { .dest_cf_set = 6U, .src_slot = 6U, .count = 1U, .persp = false, .flat = true },
            /* 6-component span splits cleanly into 4 + 2 DOUTI instructions */
            { .dest_cf_set = 7U, .src_slot = 12U, .count = 6U, .persp = true, .flat = false },
         },
      };
      struct pvr_volcanic_compute_pds_prog prog = { 0 };
      pvr_volcanic_emit_coeff_pds_mapped(&map, &prog);
      /* 1(Z) + 1(W) + 1(4-comp) + 1(1-comp) + 2(4+2 split) = 6 DOUTI insts */
      test_check(prog.code_size_dw == 6U,
                 "mapped DOUTI emits expected instruction count");
      test_check(prog.data_size_dw == 12U,
                 "mapped DOUTI pads data size to 4-dword chunk");
      const uint64_t last_qw =
         (uint64_t)prog.data[10] | ((uint64_t)prog.data[11] << 32);
      const uint64_t prev_qw =
         (uint64_t)prog.data[8] | ((uint64_t)prog.data[9] << 32);
      test_check((last_qw & (UINT64_C(1) << 63)) != 0ULL &&
                 (prev_qw & (UINT64_C(1) << 63)) == 0ULL,
                 "mapped DOUTI sets end bit only on final quadword");
      test_check((prog.code[5] & (1U << 26)) != 0U &&
                 (prog.code[4] & (1U << 26)) == 0U,
                 "mapped DOUTI sets PDS end flag only on final instruction");

      struct pvr_volcanic_coeff_pds_mapped_info empty_map = { 0 };
      pvr_volcanic_emit_coeff_pds_mapped(&empty_map, &prog);
      test_check(prog.code_size_dw == 0U && prog.data_size_dw == 0U,
                 "empty mapped DOUTI emits zero instructions");
   }

   /* > 16 VBO DMAs and > 32 input dwords clamp cleanly without overflow. */
   {
      struct pvr_volcanic_vertex_vbo_dma dmas[18];
      for (uint32_t i = 0U; i < ARRAY_SIZE(dmas); i++) {
         dmas[i] = (struct pvr_volcanic_vertex_vbo_dma){
            .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x100000) + i * 16U),
            .stride = 144U,
            .copy_dwords = 4U,
            .dst_vi_offset = i * 4U,
            .instanced = (i >= 6U),
         };
      }
      struct pvr_volcanic_vertex_pds_info vinfo = {
         .usc_exec_offset = PVR_DEV_ADDR(UINT64_C(0x400)),
         .usc_temps = 4U,
         .has_instance_id = true,
         .instance_id_reg = 72U,
      };
      struct pvr_volcanic_compute_pds_prog vbo_multi = { 0 };
      pvr_volcanic_emit_vertex_pds_vbo_multi(NULL, dmas, ARRAY_SIZE(dmas),
                                             &vinfo, 0U, 0U, &vbo_multi);
      test_check(vbo_multi.code_size_dw == ARRAY_SIZE(dmas) + 2U &&
                 vbo_multi.code_size_dw <= ARRAY_SIZE(vbo_multi.code) &&
                 vbo_multi.data_size_dw <= ARRAY_SIZE(vbo_multi.data),
                 "18-DMA multi-VBO PDS fits inside prog_out arrays");

      const struct pvr_volcanic_dce_shader_info ss46 = {
         .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
         .present = true,
         .max_instances = 64U,
         .flatshade_ctrl = VOLCANIC_DCE_FLATSHADE_CTRL_DEFAULT,
         .vertex_output_stride = 1U,
         .output_size = 8U,
         .input_size = 46U,
         .usc_unified_size = 23U,
         .pds_data_size = DIV_ROUND_UP(4U + vbo_multi.data_size_dw, 4U),
         .pds_temp_size = 1U,
         .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x600)),
      };
      uint64_t ss46_qws[3] = { 0 };
      pvr_volcanic_pack_dce_shader_state(&ss46, ss46_qws);
      struct VOLCANIC_DCE_SHADER_STATE0 s0 =
         pvr_csb_unpack(&ss46_qws[0], DCE_SHADER_STATE0);
      struct VOLCANIC_DCE_SHADER_STATE1 s1 =
         pvr_csb_unpack(&ss46_qws[1], DCE_SHADER_STATE1);
      test_check(s0.input_size_m1 == 31U && s1.usc_unified_size == 23U,
                 "DCE_SHADER_STATE clamps 5-bit input_size_m1 while keeping full usc_unified_size");
   }

   /* Aspect-specific depth/stencil TEXSTATE formats. */
   test_check(pvr_volcanic_get_tex_format_aspect(
                 VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT) ==
                 VOLCANIC_TEXSTATE_FORMAT_X8U24,
              "D24_UNORM_S8_UINT depth aspect selects X8U24");
   test_check(pvr_volcanic_get_tex_format_aspect(
                 VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT) ==
                 VOLCANIC_TEXSTATE_FORMAT_U8X24,
              "D24_UNORM_S8_UINT stencil aspect selects U8X24");
   test_check(pvr_volcanic_get_tex_format_aspect(
                 VK_FORMAT_D24_UNORM_S8_UINT,
                 VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) ==
                 VOLCANIC_TEXSTATE_FORMAT_ST8U24,
              "D24_UNORM_S8_UINT combined aspect selects ST8U24");
   test_check(pvr_volcanic_get_tex_format_aspect(
                 VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT) ==
                 VOLCANIC_TEXSTATE_FORMAT_X24X8F32,
              "D32_SFLOAT_S8_UINT depth aspect selects X24X8F32");
   test_check(pvr_volcanic_get_tex_format_aspect(
                 VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT) ==
                 VOLCANIC_TEXSTATE_FORMAT_X24G8X32,
              "D32_SFLOAT_S8_UINT stencil aspect selects X24G8X32");

   printf("PASS: pvr_volcanic_csbgen (CDM/DCE/PPP/CR/SOFT_RESET/ZLSv2/KMD_STREAM/TEXSTATE/PBESTATE/IPF)\n");
   return 0;
}
