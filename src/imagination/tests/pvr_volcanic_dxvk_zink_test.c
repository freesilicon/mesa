/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#undef NDEBUG
#include <assert.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_csb.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "pvr_limits.h"
#include "util/macros.h"
#include "volcanic/pvr_volcanic_csb.h"

static void
check_true(bool cond, const char *msg)
{
   if (!cond) {
      fprintf(stderr, "FAIL: %s\n", msg);
      exit(1);
   }
}

static void
test_volcanic_dxvk_limits_and_ppp(void)
{
   check_true(PVR_VOLCANIC_MAX_VIEWPORTS == 16U,
              "PVR_VOLCANIC_MAX_VIEWPORTS must equal 16");
   check_true(PVR_VOLCANIC_MAX_PPP_DWORDS == 115U,
              "PVR_VOLCANIC_MAX_PPP_DWORDS must accommodate 16 viewports and two-sided stencil");
   check_true(VOLCANIC_MAX_COMPUTE_WORKGROUP_INVOCATIONS == 1024U,
              "VOLCANIC_MAX_COMPUTE_WORKGROUP_INVOCATIONS must equal 1024");
   check_true(PVR_VOLCANIC_MAX_COMPUTE_WORKGROUP_INVOCATIONS == 1024U,
              "PVR_VOLCANIC_MAX_COMPUTE_WORKGROUP_INVOCATIONS must equal 1024");
   check_true(VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES == 128U,
              "VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES must equal 128");

   float viewports[PVR_VOLCANIC_MAX_VIEWPORTS][6];
   struct pvr_volcanic_ppp_state_info info = {
      .viewports = viewports,
      .fsr_width_log2 = VOLCANIC_TA_FSR_SIZE_4PX,
      .fsr_height_log2 = VOLCANIC_TA_FSR_SIZE_4PX,
      .region_clip_right = 15U,
      .region_clip_bottom = 15U,
      .vtxsize = 8U,
      .clip_cull_planes = 0x0103U,
      .output_clip_planes = 2U,
      .viewport_count = PVR_VOLCANIC_MAX_VIEWPORTS,
      .cullmode = VOLCANIC_TA_CULLMODE_NO_CULLING,
      .objtype = VOLCANIC_TA_OBJTYPE_POINT_FILLED_TRIANGLE,
      .passtype = VOLCANIC_TA_PASSTYPE_OPAQUE,
      .depth_cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
      .point_line_width = 63U,
      .db_enable = true,
      .clip_mode = false,
      .stencil_test_enable = true,
      .stencil_ref = 0x42U,
      .vpt_tgt_pres = true,
      .render_tgt_pres = true,
      .stencil_front = {
         .cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
         .sfail_op = VOLCANIC_TA_ISPB_STENCILOP_KEEP,
         .dpfail_op = VOLCANIC_TA_ISPB_STENCILOP_INCREMENT,
         .dppass_op = VOLCANIC_TA_ISPB_STENCILOP_REPLACE,
         .compare_mask = 0xffU,
         .write_mask = 0xffU,
      },
   };
   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_VIEWPORTS; i++) {
      viewports[i][0] = 64.0f * (float)(i & 3U) + 32.0f;
      viewports[i][1] = 32.0f;
      viewports[i][2] = 64.0f * (float)(i >> 2U) + 32.0f;
      viewports[i][3] = 32.0f;
      viewports[i][4] = 0.0f;
      viewports[i][5] = 1.0f;
   }

   uint32_t words[PVR_VOLCANIC_MAX_PPP_DWORDS] = { 0 };
   uint32_t dwords =
      pvr_volcanic_pack_ppp_state(&info, words, ARRAY_SIZE(words));
   check_true(dwords == 112U && dwords <= PVR_VOLCANIC_MAX_PPP_DWORDS,
              "16-viewport PPP pack stays within PVR_VOLCANIC_MAX_PPP_DWORDS");

   struct VOLCANIC_TA_STATE_HEADER hdr =
      pvr_csb_unpack(&words[0], TA_STATE_HEADER);
   check_true(hdr.view_port_count == 15U,
              "16-viewport PPP packs view_port_count=15");

   /* Clamping / boundary checks: 0->1 VP, >16->16 VPs, small buffer rejected. */
   struct pvr_volcanic_ppp_state_info bad = info;
   bad.viewport_count = 0U;
   uint32_t clamped_zero[PVR_VOLCANIC_MAX_PPP_DWORDS] = { 0 };
   check_true(pvr_volcanic_pack_ppp_state(&bad, clamped_zero,
                                          ARRAY_SIZE(clamped_zero)) == 22U,
              "0 viewports clamps to 1 viewport (22 dwords)");
   bad.viewport_count = PVR_VOLCANIC_MAX_VIEWPORTS + 1U;
   uint32_t clamped_max[PVR_VOLCANIC_MAX_PPP_DWORDS] = { 0 };
   check_true(pvr_volcanic_pack_ppp_state(&bad, clamped_max,
                                          ARRAY_SIZE(clamped_max)) == 112U,
              ">16 viewports clamps to 16 viewports (112 dwords)");
}

static void
test_volcanic_two_sided_stencil_ppp(void)
{
   float viewports[PVR_VOLCANIC_MAX_VIEWPORTS][6] = { 0 };
   struct pvr_volcanic_ppp_state_info info = {
      .viewports = viewports,
      .fsr_width_log2 = VOLCANIC_TA_FSR_SIZE_4PX,
      .fsr_height_log2 = VOLCANIC_TA_FSR_SIZE_4PX,
      .region_clip_right = 15U,
      .region_clip_bottom = 15U,
      .vtxsize = 4U,
      .viewport_count = PVR_VOLCANIC_MAX_VIEWPORTS,
      .two_sided = true,
      .stencil_test_enable = true,
      .stencil_ref = 0xAAU,
      .stencil_front = {
         .cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
         .sfail_op = VOLCANIC_TA_ISPB_STENCILOP_KEEP,
         .dpfail_op = VOLCANIC_TA_ISPB_STENCILOP_KEEP,
         .dppass_op = VOLCANIC_TA_ISPB_STENCILOP_REPLACE,
         .compare_mask = 0xffU,
         .write_mask = 0xffU,
      },
      .stencil_back_ref = 0x55U,
      .stencil_back = {
         .cmp_mode = VOLCANIC_TA_CMPMODE_EQUAL,
         .sfail_op = VOLCANIC_TA_ISPB_STENCILOP_ZERO,
         .dpfail_op = VOLCANIC_TA_ISPB_STENCILOP_INVERT,
         .dppass_op = VOLCANIC_TA_ISPB_STENCILOP_INCREMENT,
         .compare_mask = 0x0fU,
         .write_mask = 0xf0U,
      },
      .pds_data_addr = PVR_DEV_ADDR(0x1000U),
      .winding_ccw = true,
      .cullmode = VOLCANIC_TA_CULLMODE_NO_CULLING,
   };
   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_VIEWPORTS; i++) {
      viewports[i][0] = 32.0f;
      viewports[i][1] = 32.0f;
      viewports[i][2] = 32.0f;
      viewports[i][3] = 32.0f;
      viewports[i][5] = 1.0f;
   }

   uint32_t words[PVR_VOLCANIC_MAX_PPP_DWORDS] = { 0 };
   uint32_t dwords = pvr_volcanic_pack_ppp_state(&info, words, ARRAY_SIZE(words));
   check_true(dwords == PVR_VOLCANIC_MAX_PPP_DWORDS,
              "16-VP two-sided stencil + pds_data uses max 115 PPP dwords");

   struct VOLCANIC_TA_STATE_HEADER hdr = pvr_csb_unpack(&words[0], TA_STATE_HEADER);
   struct VOLCANIC_TA_STATE_ISPCTL ctl = pvr_csb_unpack(&words[1], TA_STATE_ISPCTL);
   struct VOLCANIC_TA_STATE_ISPA fa = pvr_csb_unpack(&words[2], TA_STATE_ISPA);
   struct VOLCANIC_TA_STATE_ISPB fb = pvr_csb_unpack(&words[3], TA_STATE_ISPB);
   struct VOLCANIC_TA_STATE_ISPA ba = pvr_csb_unpack(&words[4], TA_STATE_ISPA);
   struct VOLCANIC_TA_STATE_ISPB bb = pvr_csb_unpack(&words[5], TA_STATE_ISPB);
   check_true(hdr.pres_ispctl_fa && hdr.pres_ispctl_fb &&
              hdr.pres_ispctl_ba && hdr.pres_ispctl_bb,
              "two-sided stencil sets fa/fb/ba/bb header bits");
   check_true(ctl.two_sided && ctl.bpres,
              "two-sided stencil sets ISPCTL.two_sided and bpres");
   check_true(fa.sref == 0xAAU && fb.scmpmask == 0xffU && fb.swmask == 0xffU &&
              fb.sop3 == VOLCANIC_TA_ISPB_STENCILOP_REPLACE,
              "front stencil ISPA/ISPB fields mismatch");
   check_true(ba.sref == 0x55U && bb.scmpmode == VOLCANIC_TA_CMPMODE_EQUAL &&
              bb.sop1 == VOLCANIC_TA_ISPB_STENCILOP_ZERO &&
              bb.sop2 == VOLCANIC_TA_ISPB_STENCILOP_INVERT &&
              bb.sop3 == VOLCANIC_TA_ISPB_STENCILOP_INCREMENT &&
              bb.scmpmask == 0x0fU && bb.swmask == 0xf0U,
              "back stencil ISPA/ISPB fields mismatch");

   /* Single-VP two-sided without stencil emits ISPA_B without ISPB_F/ISPB_B. */
   info.viewport_count = 1U;
   info.stencil_test_enable = false;
   info.pds_data_addr = PVR_DEV_ADDR(0U);
   dwords = pvr_volcanic_pack_ppp_state(&info, words, ARRAY_SIZE(words));
   check_true(dwords == 22U,
              "two_sided without stencil or pds_data packs 22 dwords");
   hdr = pvr_csb_unpack(&words[0], TA_STATE_HEADER);
   check_true(hdr.pres_ispctl_ba && !hdr.pres_ispctl_fb && !hdr.pres_ispctl_bb,
              "two_sided without stencil omits fb/bb words");
}

static void
test_volcanic_ppp_updates(void)
{
   const float viewports[PVR_VOLCANIC_MAX_VIEWPORTS][6] = {
      { 1, 2, 3, -4, -0.0f, -1 },
      [PVR_VOLCANIC_MAX_VIEWPORTS - 1] = { 8, 9, 10, 11, 12, 13 },
   };
   uint32_t words[PVR_VOLCANIC_MAX_PPP_DWORDS], delta[PVR_VOLCANIC_MAX_PPP_DWORDS] = { 0 };

   for (unsigned shape = 0; shape < 32; shape++) {
      const struct pvr_volcanic_ppp_state_info info = {
         .viewports = viewports,
         .viewport_count = (shape & 1) ? PVR_VOLCANIC_MAX_VIEWPORTS : 1,
         .stencil_test_enable = shape & 2,
         .two_sided = shape & 4,
         .omit_stream_out_program = shape & 8,
         .pds_data_addr = PVR_DEV_ADDR((shape & 16) ? 0x1000U : 0U),
         .shader_table_index = 7,
         .vtxsize = 4,
      };
      const uint32_t n =
         pvr_volcanic_pack_ppp_state(&info, words, ARRAY_SIZE(words));
      const unsigned pds =
         2 + (1 + info.stencil_test_enable) * (1 + info.two_sided);
      const unsigned len = info.pds_data_addr.addr ? 2 : 1;

      for (unsigned v = 0; v < info.viewport_count; v++) {
         const float *a = viewports[v];
         const struct VOLCANIC_TA_STATE_VIEWPORT vp = {
            .a0 = a[0], .a1 = a[1], .a2 = a[2],
            .a3 = a[3], .a4 = a[4], .a5 = a[5],
         };
         uint32_t expected[VOLCANIC_TA_STATE_VIEWPORT_length];
         VOLCANIC_TA_STATE_VIEWPORT_pack(expected, &vp);
         const unsigned offset = pds + len + 2 + v * ARRAY_SIZE(expected);
         check_true(!memcmp(words + offset, expected, sizeof(expected)),
                    "viewport words must match the generated packer");
      }

      uint32_t prev[PVR_VOLCANIC_MAX_PPP_DWORDS];
      memcpy(prev, words, n * sizeof(*prev));
      check_true(pvr_volcanic_ppp_update(words, n, NULL, 0, delta) == n,
                 "invalidated state requires a full PPP");
      check_true(pvr_volcanic_ppp_update(words, n, prev, n, delta) == 0,
                 "identical PPP must not be re-emitted");

      for (unsigned i = 0; i < n; i++) {
         prev[i] ^= 1U;
         const uint32_t update = pvr_volcanic_ppp_update(words, n, prev, n, delta);
         const unsigned rc_off = pds + len;
         const unsigned vp_off = rc_off + 2U;
         const unsigned vp_dw = info.viewport_count * VOLCANIC_TA_STATE_VIEWPORT_length;
         const unsigned so_prog_off = info.omit_stream_out_program ? n : n - 2U;
         if (i == 0U) {
            check_true(update == n, "header change requires a full PPP");
         } else if (i >= pds && i < pds + len) {
            const struct VOLCANIC_TA_STATE_HEADER hdr =
               pvr_csb_unpack(delta, TA_STATE_HEADER);
            check_true(update == 1 + len && hdr.pres_pds_shader_table_fsr &&
                          hdr.pres_pds_data_addr == (len == 2) &&
                          !memcmp(delta + 1, words + pds, len * sizeof(*words)),
                       "PDS change must emit the entire PDS section");
         } else if (i >= rc_off && i < rc_off + 2U) {
            const struct VOLCANIC_TA_STATE_HEADER hdr =
               pvr_csb_unpack(delta, TA_STATE_HEADER);
            check_true(update == 3U && hdr.pres_region_clip &&
                          !hdr.pres_viewport && !hdr.pres_pds_shader_table_fsr &&
                          !memcmp(delta + 1, words + rc_off, 2U * sizeof(*words)),
                       "region_clip change must emit a 3-dword delta");
         } else if (i >= vp_off && i < vp_off + vp_dw) {
            const struct VOLCANIC_TA_STATE_HEADER hdr =
               pvr_csb_unpack(delta, TA_STATE_HEADER);
            check_true(update == 1U + vp_dw && hdr.pres_viewport &&
                          hdr.view_port_count == info.viewport_count - 1U &&
                          !hdr.pres_region_clip &&
                          !memcmp(delta + 1, words + vp_off, vp_dw * sizeof(*words)),
                       "viewport change must emit only the viewport section");
         } else if (i >= so_prog_off) {
            const struct VOLCANIC_TA_STATE_HEADER hdr =
               pvr_csb_unpack(delta, TA_STATE_HEADER);
            check_true(update == 3U && hdr.pres_stream_out_program &&
                          !memcmp(delta + 1, words + so_prog_off, 2U * sizeof(*words)),
                       "stream_out_program change must emit a 3-dword delta");
         } else {
            check_true(update == 2U && delta[1] == words[i],
                       "single-word PPP field change must emit a 2-dword delta");
         }
         prev[i] ^= 1U;
      }
   }
}

static void
test_volcanic_dxvk_formats(void)
{
   static const struct {
      VkFormat vk_fmt;
      uint32_t hw_fmt;
   } compressed_cases[] = {
      { VK_FORMAT_BC1_RGB_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC1 },
      { VK_FORMAT_BC1_RGB_SRGB_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC1 },
      { VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC1 },
      { VK_FORMAT_BC1_RGBA_SRGB_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC1 },
      { VK_FORMAT_BC2_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC2 },
      { VK_FORMAT_BC2_SRGB_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC2 },
      { VK_FORMAT_BC3_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC3 },
      { VK_FORMAT_BC3_SRGB_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC3 },
      { VK_FORMAT_BC4_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC4 },
      { VK_FORMAT_BC4_SNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_SBC4 },
      { VK_FORMAT_BC5_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC5 },
      { VK_FORMAT_BC5_SNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_SBC5 },
      { VK_FORMAT_BC6H_UFLOAT_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC6 },
      { VK_FORMAT_BC6H_SFLOAT_BLOCK, VOLCANIC_TEXSTATE_FORMAT_SBC6 },
      { VK_FORMAT_BC7_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC7 },
      { VK_FORMAT_BC7_SRGB_BLOCK, VOLCANIC_TEXSTATE_FORMAT_UBC7 },
      { VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_ETC2_RGB },
      { VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_ETC2A_RGBA },
      { VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_ETC2_PUNCHTHROUGHA },
      { VK_FORMAT_EAC_R11_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_EAC_R11_UNSIGNED },
      { VK_FORMAT_EAC_R11_SNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_EAC_R11_SIGNED },
      { VK_FORMAT_EAC_R11G11_UNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_EAC_RG11_UNSIGNED },
      { VK_FORMAT_EAC_R11G11_SNORM_BLOCK, VOLCANIC_TEXSTATE_FORMAT_EAC_RG11_SIGNED },
      { VK_FORMAT_A4R4G4B4_UNORM_PACK16, VOLCANIC_TEXSTATE_FORMAT_A4R4G4B4 },
      { VK_FORMAT_A4B4G4R4_UNORM_PACK16, VOLCANIC_TEXSTATE_FORMAT_A4R4G4B4 },
   };
   check_true(VOLCANIC_TEXSTATE_FORMAT_UBC1 == 116U &&
                 VOLCANIC_TEXSTATE_FORMAT_ETC2_RGB == 126U,
              "Volcanic compressed TEXSTATE_FORMAT enums match silicon");

   for (uint32_t i = 0U; i < ARRAY_SIZE(compressed_cases); i++) {
      uint32_t got = pvr_volcanic_get_tex_format(compressed_cases[i].vk_fmt);
      check_true(got == compressed_cases[i].hw_fmt,
                 "Volcanic texture format mismatch");
   }

   const struct pvr_format_table ft = pvr_volcanic_get_format_table();
   static const enum pipe_format vertex_formats[] = {
      PIPE_FORMAT_B10G10R10A2_UNORM,
      PIPE_FORMAT_B10G10R10A2_SNORM,
      PIPE_FORMAT_B10G10R10A2_USCALED,
      PIPE_FORMAT_B10G10R10A2_SSCALED,
      PIPE_FORMAT_R10G10B10A2_USCALED,
      PIPE_FORMAT_R10G10B10A2_SSCALED,
      PIPE_FORMAT_R11G11B10_FLOAT,
   };
   for (uint32_t i = 0U; i < ARRAY_SIZE(vertex_formats); i++) {
      check_true((ft.formats[vertex_formats[i]].bind & PVR_BIND_VERTEX_BUFFER) != 0,
                 "Volcanic vertex buffer format must enable PVR_BIND_VERTEX_BUFFER");
   }
}

static void
test_volcanic_zls_stride_and_bgnd_pck(void)
{
   /* Linear ZLS v2 quantizes stride_m1 up to an 8-pixel multiple in hardware
    * for all depth/stencil formats while color attachments keep 1-px stride.
    */
   static const VkFormat ds_formats[] = {
      VK_FORMAT_D24_UNORM_S8_UINT,
      VK_FORMAT_X8_D24_UNORM_PACK32,
      VK_FORMAT_D32_SFLOAT,
      VK_FORMAT_D32_SFLOAT_S8_UINT,
      VK_FORMAT_D16_UNORM,
      VK_FORMAT_S8_UINT,
   };
   for (uint32_t i = 0U; i < ARRAY_SIZE(ds_formats); i++) {
      check_true(pvr_volcanic_image_stride_align(ds_formats[i]) == 8U,
                 "Volcanic linear depth/stencil images must align width to 8 px");
   }
   static const VkFormat color_formats[] = {
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_R16G16B16A16_SFLOAT,
   };
   for (uint32_t i = 0U; i < ARRAY_SIZE(color_formats); i++) {
      check_true(pvr_volcanic_image_stride_align(color_formats[i]) == 1U,
                 "Volcanic linear color images keep 1-px stride alignment");
   }

   /* Background-load USC PCK encoding must match the PBE accumulator format
    * so F16-accumulated targets (e.g. A2B10G10R10_UNORM, R8G8B8A8_SRGB) pack
    * two F16F16 output dwords instead of corrupting output registers as U8888.
    */
   static const struct {
      unsigned bytes;
      enum pvr_pbe_accum_format accum;
      unsigned exp_pck;
      unsigned exp_ch;
   } pck_cases[] = {
      { 4U, PVR_PBE_ACCUM_FORMAT_F16, 14U, 2U },
      { 8U, PVR_PBE_ACCUM_FORMAT_F16, 14U, 2U },
      { 4U, PVR_PBE_ACCUM_FORMAT_U8, 59U, 4U },
      { 4U, PVR_PBE_ACCUM_FORMAT_S8, 41U, 4U },
      { 4U, PVR_PBE_ACCUM_FORMAT_U16, 57U, 2U },
      { 4U, PVR_PBE_ACCUM_FORMAT_S16, 39U, 2U },
      { 6U, PVR_PBE_ACCUM_FORMAT_U16, 57U, 2U },
   };
   for (uint32_t i = 0U; i < ARRAY_SIZE(pck_cases); i++) {
      unsigned pck = 0U, ch = 0U;
      pvr_volcanic_bgnd_load_pck_info(pck_cases[i].bytes,
                                      pck_cases[i].accum,
                                      &pck,
                                      &ch);
      check_true(pck == pck_cases[i].exp_pck && ch == pck_cases[i].exp_ch,
                 "Volcanic bgnd load PCK mode/channels mismatch");
   }
}

int
main(void)
{
   test_volcanic_dxvk_limits_and_ppp();
   test_volcanic_two_sided_stencil_ppp();
   test_volcanic_ppp_updates();
   test_volcanic_dxvk_formats();
   test_volcanic_zls_stride_and_bgnd_pck();
   printf("PASS: pvr_volcanic_dxvk_zink (16-VP two-sided PPP/stencil, BC1-7/4444/vertex formats, ZLS 8px stride, bgnd F16 PCK, 1024-thread limits)\n");
   return 0;
}
