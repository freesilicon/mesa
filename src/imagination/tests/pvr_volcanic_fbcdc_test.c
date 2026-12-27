/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#undef NDEBUG
#include <assert.h>

#include "compiler/spirv/spirv.h"
#include "hwdef/volcanic_hw_defs.h"
#include "pvr_csb.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#ifdef HAVE_PVR_VK_BLIT_SPV
#include "pvr_volcanic_blit_spv.h"
#endif
#include "vk_format.h"
#include "volcanic/pvr_volcanic_csb.h"
#include "volcanic/pvr_volcanic_fbcdc.h"

#ifdef HAVE_PVR_VK_BLIT_SPV
/* Check the actual readback shader, not just the transfer mode. Each
 * unsigned float packer branches on isnan and feeds a constant to a phi
 * from the true block. Follow those edges without assuming specific IDs.
 */
static void check_ufloat_readback_nan(void)
{
   const uint32_t *code = pvr_volcanic_fbcdc_i2b_cs_spv;
   const uint32_t count = ARRAY_SIZE(pvr_volcanic_fbcdc_i2b_cs_spv);
   const uint32_t expected[] = { 0x7e0, 0x7e0, 0x3f0 };
   uint32_t nan_condition = 0, nan_block = 0, channel = 0;

   for (uint32_t i = 5; i < count; i += code[i] >> SpvWordCountShift) {
      const uint32_t *op = &code[i];
      const uint32_t words = op[0] >> SpvWordCountShift;
      assert(words && words <= count - i);
      switch (op[0] & SpvOpCodeMask) {
      case SpvOpIsNan:
         nan_condition = op[2];
         break;
      case SpvOpBranchConditional:
         if (op[1] == nan_condition)
            nan_block = op[2];
         break;
      case SpvOpPhi:
         for (uint32_t j = 3; j + 1 < words; j += 2) {
            if (op[j + 1] != nan_block)
               continue;

            assert(channel < ARRAY_SIZE(expected));
            uint32_t k = 5;
            while (k < i && !((code[k] & SpvOpCodeMask) == SpvOpConstant &&
                              code[k + 2] == op[j]))
               k += code[k] >> SpvWordCountShift;
            assert(k < i && code[k + 3] == expected[channel]);
            channel++;
         }
         break;
      }
   }
   assert(channel == ARRAY_SIZE(expected));
}
#endif

static void check_packed_load_clip(void)
{
   const VkExtent3D extent = { 32, 16, 1 };
   struct pvr_volcanic_fbcdc_image fbcdc = {
      .bound = true,
      .packed_8x8 = true,
      .store_w = 16,
      .store_h = 16,
   };
   struct pvr_volcanic_pbe_info pbe = {
      .minclip_x = 2,
      .maxclip_x = 29,
      .minclip_y = 1,
      .maxclip_y = 14,
   };

   /* CLEAR/DONT_CARE have no saved pixels outside the render area. */
   pvr_volcanic_fbcdc_adjust_pbe_clip(&fbcdc, extent, false, &pbe);
   assert(pbe.minclip_x == 2 && pbe.maxclip_x == 29);
   assert(pbe.minclip_y == 1 && pbe.maxclip_y == 14);

   pvr_volcanic_fbcdc_adjust_pbe_clip(&fbcdc, extent, true, &pbe);
   assert(pbe.minclip_x == 0 && pbe.maxclip_x == 31);
   assert(pbe.minclip_y == 0 && pbe.maxclip_y == 15);

   /* Keep aligned edges and clamp the last group to the logical view. */
   pbe.minclip_x = 19;
   pbe.maxclip_x = 20;
   const VkExtent3D npot = { 24, 32, 1 };
   pvr_volcanic_fbcdc_adjust_pbe_clip(&fbcdc, npot, true, &pbe);
   assert(pbe.minclip_x == 16 && pbe.maxclip_x == 23);
   assert(pbe.minclip_y == 0 && pbe.maxclip_y == 15);

   pbe.minclip_y = 8;
   pbe.emptytile = true;
   pvr_volcanic_fbcdc_adjust_pbe_clip(&fbcdc, extent, true, &pbe);
   assert(pbe.emptytile && pbe.minclip_y == 8 && pbe.maxclip_x == 23);

   pbe.emptytile = false;
   fbcdc.bound = false;
   pvr_volcanic_fbcdc_adjust_pbe_clip(&fbcdc, extent, true, &pbe);
   assert(pbe.minclip_y == 8 && pbe.maxclip_x == 23);

   fbcdc.bound = true;
   fbcdc.packed_8x8 = false;
   fbcdc.store_w = fbcdc.store_h = 0;
   pvr_volcanic_fbcdc_adjust_pbe_clip(&fbcdc, extent, true, &pbe);
   assert(pbe.minclip_y == 8 && pbe.maxclip_x == 23);

   /* Unaligned padded surface (80x45 -> 80x48): !load widens only the edge
    * reaching extent; load widens interior edges to pad_w/pad_h.
    */
   const VkExtent3D u_ext = { 80, 45, 1 };
   const struct pvr_volcanic_fbcdc_image u_fbcdc = {
      .bound = true,
      .store_w = 16,
      .store_h = 8,
      .pad_w = 80,
      .pad_h = 48,
   };
   struct pvr_volcanic_pbe_info up = {
      .minclip_x = 0, .maxclip_x = 79, .minclip_y = 0, .maxclip_y = 44,
   };
   pvr_volcanic_fbcdc_adjust_pbe_clip(&u_fbcdc, u_ext, false, &up);
   assert(up.minclip_x == 0 && up.maxclip_x == 79 &&
          up.minclip_y == 0 && up.maxclip_y == 47);

   up = (struct pvr_volcanic_pbe_info){
      .minclip_x = 0, .maxclip_x = 79, .minclip_y = 0, .maxclip_y = 39,
   };
   pvr_volcanic_fbcdc_adjust_pbe_clip(&u_fbcdc, u_ext, false, &up);
   assert(up.minclip_x == 0 && up.maxclip_x == 79 &&
          up.minclip_y == 0 && up.maxclip_y == 39);

   up = (struct pvr_volcanic_pbe_info){
      .minclip_x = 0, .maxclip_x = 79, .minclip_y = 0, .maxclip_y = 41,
   };
   pvr_volcanic_fbcdc_adjust_pbe_clip(&u_fbcdc, u_ext, true, &up);
   assert(up.minclip_x == 0 && up.maxclip_x == 79 &&
          up.minclip_y == 0 && up.maxclip_y == 47);
}

static void check_packed_clear_clip(void)
{
   const VkExtent3D extent = { 32, 16, 1 };
   struct pvr_volcanic_fbcdc_image fbcdc = {
      .bound = true,
      .packed_8x8 = true,
      .store_w = 16,
      .store_h = 16,
   };
   const VkRect2D odd = { { 2, 1 }, { 28, 14 } };
   const VkRect2D block = { { 8, 0 }, { 16, 16 } };
   const VkRect2D group = { { 16, 0 }, { 16, 16 } };
   const VkRect2D full = { { 0, 0 }, { 32, 16 } };
   const VkRect2D empty = { { 1, 1 }, { 0, 4 } };

   assert(pvr_volcanic_fbcdc_needs_clear_draw(&fbcdc, extent, odd));
   assert(pvr_volcanic_fbcdc_needs_clear_draw(&fbcdc, extent, block));
   assert(!pvr_volcanic_fbcdc_needs_clear_draw(&fbcdc, extent, group));
   assert(!pvr_volcanic_fbcdc_needs_clear_draw(&fbcdc, extent, full));
   assert(!pvr_volcanic_fbcdc_needs_clear_draw(&fbcdc, extent, empty));

   /* A trailing partial group ends at the view, not its padded size. */
   const VkExtent3D npot = { 24, 32, 1 };
   const VkRect2D edge = { { 16, 0 }, { 8, 16 } };
   assert(!pvr_volcanic_fbcdc_needs_clear_draw(&fbcdc, npot, edge));

   fbcdc.bound = false;
   assert(!pvr_volcanic_fbcdc_needs_clear_draw(&fbcdc, extent, odd));
   fbcdc.bound = true;
   fbcdc.packed_8x8 = false;
   fbcdc.store_w = fbcdc.store_h = 0;
   assert(!pvr_volcanic_fbcdc_needs_clear_draw(&fbcdc, extent, odd));

   /* Unaligned 80x45 (store=16x8, pad=80x48): full clear needs no load draw. */
   const VkExtent3D u_ext = { 80, 45, 1 };
   const struct pvr_volcanic_fbcdc_image u_fbcdc = {
      .bound = true,
      .store_w = 16,
      .store_h = 8,
      .pad_w = 80,
      .pad_h = 48,
   };
   const VkRect2D u_full = { { 0, 0 }, { 80, 45 } };
   const VkRect2D u_part = { { 0, 0 }, { 80, 42 } };
   const VkRect2D u_align = { { 0, 0 }, { 80, 40 } };
   assert(!pvr_volcanic_fbcdc_needs_clear_draw(&u_fbcdc, u_ext, u_full));
   assert(pvr_volcanic_fbcdc_needs_clear_draw(&u_fbcdc, u_ext, u_part));
   assert(!pvr_volcanic_fbcdc_needs_clear_draw(&u_fbcdc, u_ext, u_align));
}

/* A packed block is 1 KiB, so its size in pixels depends on the format. */
static void check_packed_block_dims(void)
{
   static const struct {
      uint32_t bpp, w, h;
   } blocks[] = {
      { 8, 32, 32 }, { 16, 32, 16 }, { 32, 16, 16 }, { 64, 16, 8 }, { 128, 8, 8 },
   };
   const VkExtent3D extent = { 128, 128, 1 };

   for (unsigned i = 0; i < ARRAY_SIZE(blocks); i++) {
      const uint32_t w = blocks[i].w, h = blocks[i].h;
      uint32_t got_w = 0, got_h = 0;
      pvr_volcanic_fbcdc_packed_block_dims(blocks[i].bpp, &got_w, &got_h);
      assert(got_w == w && got_h == h);
      assert(w * h * blocks[i].bpp / 8U == 4U * VOLCANIC_FBCDC_TILE_BYTES);

      const struct pvr_volcanic_fbcdc_image fbcdc = {
         .bound = true,
         .packed_8x8 = true,
         .store_w = w,
         .store_h = h,
      };
      const VkRect2D whole = { { w, h }, { 2 * w, h } };
      assert(!pvr_volcanic_fbcdc_needs_clear_draw(&fbcdc, extent, whole));

      /* Move each of the edges by half a block. */
      const VkRect2D split[] = {
         { { w / 2, h }, { w / 2, h } },
         { { w, h / 2 }, { w, h / 2 } },
         { { w, h }, { w / 2, h } },
         { { w, h }, { w, h / 2 } },
      };
      const uint32_t clip[][4] = {
         { 0, w - 1, h, 2 * h - 1 },
         { w, 2 * w - 1, 0, h - 1 },
         { w, 2 * w - 1, h, 2 * h - 1 },
         { w, 2 * w - 1, h, 2 * h - 1 },
      };
      for (unsigned j = 0; j < ARRAY_SIZE(split); j++) {
         const VkRect2D area = split[j];
         assert(pvr_volcanic_fbcdc_needs_clear_draw(&fbcdc, extent, area));
         struct pvr_volcanic_pbe_info pbe = {
            .minclip_x = area.offset.x,
            .maxclip_x = area.offset.x + area.extent.width - 1,
            .minclip_y = area.offset.y,
            .maxclip_y = area.offset.y + area.extent.height - 1,
         };
         pvr_volcanic_fbcdc_adjust_pbe_clip(&fbcdc, extent, true, &pbe);
         assert(pbe.minclip_x == clip[j][0] && pbe.maxclip_x == clip[j][1]);
         assert(pbe.minclip_y == clip[j][2] && pbe.maxclip_y == clip[j][3]);
      }
   }
}

int main(void)
{
#ifdef HAVE_PVR_VK_BLIT_SPV
   check_ufloat_readback_nan();
#endif
   check_packed_load_clip();
   check_packed_clear_clip();
   check_packed_block_dims();

   /* 1. encoded_vaddr construction (default 2048 slots & large 32 slots). */
   assert(pvr_volcanic_fbcdc_encode_vaddr(0U, false) ==
          UINT64_C(0x800000000000));
   assert(pvr_volcanic_fbcdc_encode_vaddr(1U, false) ==
          UINT64_C(0x800010000000));
   assert(pvr_volcanic_fbcdc_encode_vaddr(8U, false) ==
          UINT64_C(0x800080000000));
   assert(pvr_volcanic_fbcdc_encode_vaddr(25U, false) ==
          UINT64_C(0x800190000000));
   assert(pvr_volcanic_fbcdc_encode_vaddr(2047U, false) ==
          UINT64_C(0x807ff0000000));

   assert(pvr_volcanic_fbcdc_encode_vaddr(0U, true) ==
          UINT64_C(0x808000000000));
   assert(pvr_volcanic_fbcdc_encode_vaddr(3U, true) ==
          UINT64_C(0x808c00000000));
   assert(pvr_volcanic_fbcdc_encode_vaddr(31U, true) ==
          UINT64_C(0x80fc00000000));

   /* 2. MM fid=21 invalidation mask calculation. */
   assert(pvr_volcanic_fbcdc_inval_mask(0U, false) == UINT64_C(0x1));
   assert(pvr_volcanic_fbcdc_inval_mask(7U, false) == UINT64_C(0x1));
   assert(pvr_volcanic_fbcdc_inval_mask(8U, false) == UINT64_C(0x3));
   assert(pvr_volcanic_fbcdc_inval_mask(16U, false) == UINT64_C(0x5));
   assert(pvr_volcanic_fbcdc_inval_mask(32U, false) == UINT64_C(0x12));
   assert(pvr_volcanic_fbcdc_inval_mask(2047U, false) ==
          ((UINT64_C(1) << 63) | (UINT64_C(1) << 63)));

   assert(pvr_volcanic_fbcdc_inval_mask(0U, true) == UINT64_C(0x1));
   assert(pvr_volcanic_fbcdc_inval_mask(3U, true) == UINT64_C(0x8));
   assert(pvr_volcanic_fbcdc_inval_mask(31U, true) == (UINT64_C(1) << 31));

   /* 3. Tile dimensions and right-aligned header size calculation. */
   uint32_t tw = 0U, th = 0U, tslices = 0U;
   assert(pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
                                        true, 32U, &tw, &th, &tslices) &&
          tw == 8U && th == 8U && tslices == 1U);
   assert(pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
                                        true, 8U, &tw, &th, &tslices) &&
          tw == 16U && th == 16U && tslices == 1U);
   assert(pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
                                        false, 8U, &tw, &th, &tslices) &&
          tw == 32U && th == 8U && tslices == 1U);
   assert(pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
                                        true, 64U, &tw, &th, &tslices) &&
          tw == 8U && th == 4U && tslices == 2U);
   assert(pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
                                        true, 128U, &tw, &th, &tslices) &&
          tw == 8U && th == 2U && tslices == 2U);
   assert(pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_DIRECT_16X4,
                                        false, 32U, &tw, &th, &tslices) &&
          tw == 16U && th == 4U && tslices == 1U);
   assert(pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_DIRECT_32X2,
                                        false, 32U, &tw, &th, &tslices) &&
          tw == 32U && th == 2U && tslices == 1U);
   assert(!pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_NONE,
                                         false, 32U, &tw, &th, &tslices));

   /* 64x64 RGBA8 = 16384B (64 tiles -> 64B -> 256B aligned). */
   assert(pvr_volcanic_fbcdc_calc_header_size(UINT64_C(0x4000)) == 0x100U);
   /* 256 tiles (0x10000B) -> 0x100B; 257 tiles (0x10100B) -> 0x200B. */
   assert(pvr_volcanic_fbcdc_calc_header_size(UINT64_C(0x10000)) == 0x100U);
   assert(pvr_volcanic_fbcdc_calc_header_size(UINT64_C(0x10100)) == 0x200U);
   /* 1024x1024 RGBA8 = 0x400000B (16384 tiles) -> 0x4000B header. */
   assert(pvr_volcanic_fbcdc_calc_header_size(UINT64_C(0x400000)) == 0x4000U);

   /* 4. FBC_PIXFMT & SWIZ format mapping. */
   uint8_t pixfmt = 0U, swiz = 0U;
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R8G8B8A8_UNORM, &pixfmt, &swiz) &&
          pixfmt == 0x0cU && swiz == 0x4U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R8G8B8A8_SRGB, &pixfmt, &swiz) &&
          pixfmt == 0x0cU && swiz == 0x4U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_B8G8R8A8_UNORM, &pixfmt, &swiz) &&
          pixfmt == 0x0cU && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_B8G8R8A8_SRGB, &pixfmt, &swiz) &&
          pixfmt == 0x0cU && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_B10G11R11_UFLOAT_PACK32, &pixfmt, &swiz) &&
          pixfmt == 0x58U && swiz == 0x4U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R8G8B8A8_UINT, &pixfmt, &swiz) &&
          pixfmt == 0x0cU && swiz == 0x4U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R16G16B16A16_SFLOAT, &pixfmt, &swiz) &&
          pixfmt == 0x1cU && swiz == 0x4U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_D32_SFLOAT, &pixfmt, &swiz) &&
          pixfmt == 0x12U && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_X8_D24_UNORM_PACK32, &pixfmt, &swiz) &&
          pixfmt == 0x15U && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_D24_UNORM_S8_UINT, &pixfmt, &swiz) &&
          pixfmt == 0x16U && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_D16_UNORM, &pixfmt, &swiz) &&
          pixfmt == 0x09U && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_S8_UINT, &pixfmt, &swiz) &&
          pixfmt == 0x00U && swiz == 0x0U);
   assert(!pvr_volcanic_fbcdc_format_info(VK_FORMAT_D32_SFLOAT_S8_UINT, &pixfmt, &swiz));
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R8G8_UNORM, &pixfmt, &swiz) &&
          pixfmt == 0x07U && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R8G8_SNORM, &pixfmt, &swiz) &&
          pixfmt == 0x08U && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R8G8_UINT, &pixfmt, &swiz) &&
          pixfmt == 0x07U && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R8G8_SINT, &pixfmt, &swiz) &&
          pixfmt == 0x08U && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R16G16_UNORM, &pixfmt, &swiz) &&
          pixfmt == 0x0fU && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R16G16_SFLOAT, &pixfmt, &swiz) &&
          pixfmt == 0x11U && swiz == 0x0U);
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_R32G32_SFLOAT, &pixfmt, &swiz) &&
          pixfmt == 0x22U && swiz == 0x0U);

   /* 5. Exact 16-byte FBSC descriptor word packing against hardware spec. */
   uint32_t desc[4] = { 0 };

   const struct pvr_volcanic_fbcdc_desc_info r8g8b8a8_twid = {
      .data_addr = UINT64_C(0x920080001100),
      .pixfmt = 0x0cU,
      .swizzle = 0x4U,
      .twiddled = true,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
      .packed_8x8 = true,
      .clear_color = UINT64_C(0x1122334455667788),
   };
   pvr_volcanic_fbcdc_build_desc(&r8g8b8a8_twid, desc);
   assert(desc[0] == 0x00800011U);
   assert(desc[1] == 0x8a040c92U);
   assert(desc[2] == 0x55667788U);
   assert(desc[3] == 0x11223344U);

   /* AHB strided 8x8 (packed=0, twiddled=0) & 16x4. */
   const struct pvr_volcanic_fbcdc_desc_info ahb_8x8 = {
      .data_addr = UINT64_C(0x800000010000),
      .pixfmt = 0x0cU,
      .swizzle = 0x4U,
      .twiddled = false,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
      .packed_8x8 = false,
   };
   pvr_volcanic_fbcdc_build_desc(&ahb_8x8, desc);
   assert(desc[0] == 0x000100U);
   assert(desc[1] == 0x08040c80U);

   const struct pvr_volcanic_fbcdc_desc_info ahb_16x4 = {
      .data_addr = UINT64_C(0x0000010000),
      .pixfmt = 0x0cU,
      .swizzle = 0x4U,
      .twiddled = false,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_16X4,
      .packed_8x8 = false,
   };
   pvr_volcanic_fbcdc_build_desc(&ahb_16x4, desc);
   assert(desc[1] == 0x10040c00U);

   /* B8G8R8A8 twiddled, D32F twiddled, D24S8 strided/twiddled, D16, S8. */
   const struct pvr_volcanic_fbcdc_desc_info bgra_twid = {
      .pixfmt = 0x0cU, .swizzle = 0x0U, .twiddled = true,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8, .packed_8x8 = true,
   };
   pvr_volcanic_fbcdc_build_desc(&bgra_twid, desc);
   assert(desc[1] == 0x8a000c00U);

   const struct pvr_volcanic_fbcdc_desc_info d32f_twid = {
      .pixfmt = 0x12U, .swizzle = 0x0U, .twiddled = true,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8, .packed_8x8 = true,
   };
   pvr_volcanic_fbcdc_build_desc(&d32f_twid, desc);
   assert(desc[1] == 0x8a001200U);

   const struct pvr_volcanic_fbcdc_desc_info d24s8_strided = {
      .pixfmt = 0x16U, .swizzle = 0x0U, .twiddled = false,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8, .packed_8x8 = false,
   };
   pvr_volcanic_fbcdc_build_desc(&d24s8_strided, desc);
   assert(desc[1] == 0x08001600U);

   const struct pvr_volcanic_fbcdc_desc_info d24s8_twid = {
      .pixfmt = 0x16U, .swizzle = 0x0U, .twiddled = true,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8, .packed_8x8 = true,
   };
   pvr_volcanic_fbcdc_build_desc(&d24s8_twid, desc);
   assert(desc[1] == 0x8a001600U);

   const struct pvr_volcanic_fbcdc_desc_info d16_twid = {
      .pixfmt = 0x09U, .swizzle = 0x0U, .twiddled = true,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8, .packed_8x8 = true,
   };
   pvr_volcanic_fbcdc_build_desc(&d16_twid, desc);
   assert(desc[1] == 0x8a000900U);

   const struct pvr_volcanic_fbcdc_desc_info s8_twid = {
      .pixfmt = 0x00U, .swizzle = 0x0U, .twiddled = true,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8, .packed_8x8 = false,
   };
   pvr_volcanic_fbcdc_build_desc(&s8_twid, desc);
   assert(desc[1] == 0x0a000000U);

   /* 6. AHB DRM format modifier mapping. */
   uint32_t tile_shape = 0U;
   bool lossy = false;
   assert(pvr_volcanic_fbcdc_modifier_info(UINT64_C(0x9200000000000022),
                                           &tile_shape, &lossy) &&
          tile_shape == VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8 && !lossy);
   assert(pvr_volcanic_fbcdc_modifier_info(UINT64_C(0x9200000000000027),
                                           &tile_shape, &lossy) &&
          tile_shape == VOLCANIC_PBESTATE_FBC_MODE_DIRECT_16X4 && !lossy);
   assert(pvr_volcanic_fbcdc_modifier_info(UINT64_C(0x920000000000002c),
                                           &tile_shape, &lossy) &&
          tile_shape == VOLCANIC_PBESTATE_FBC_MODE_DIRECT_32X2 && !lossy);
   assert(pvr_volcanic_fbcdc_modifier_info(UINT64_C(0x9200000000000025),
                                           &tile_shape, &lossy) &&
          tile_shape == VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8 && lossy);
   assert(pvr_volcanic_fbcdc_modifier_info(UINT64_C(0x920000000000002a),
                                           &tile_shape, &lossy) &&
          tile_shape == VOLCANIC_PBESTATE_FBC_MODE_DIRECT_16X4 && lossy);
   assert(!pvr_volcanic_fbcdc_modifier_info(0ULL, &tile_shape, &lossy));

   /* 7. CSB indirect VA bit 47 + PBE/ZLS/TPU fbc_mode wiring. */
   const uint64_t enc_va = pvr_volcanic_fbcdc_encode_vaddr(1U, false);
   assert(enc_va == UINT64_C(0x800010000000));

   const struct pvr_volcanic_pbe_info pbe_info = {
      .surface_addr = PVR_DEV_ADDR(enc_va),
      .packmode = VOLCANIC_PBESTATE_PACKMODE_U8U8U8U8,
      .memlayout = VOLCANIC_PBESTATE_MEMLAYOUT_TWIDDLED_2D,
      .fbc_mode = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
      .size_x_log2 = 6U,
      .size_y_log2 = 6U,
      .maxclip_x = 63U,
      .maxclip_y = 63U,
      .linestride = 64U,
   };
   uint32_t pbe_sw[3] = { 0 };
   uint64_t pbe_rw[3] = { 0 };
   pvr_volcanic_pack_pbe_state_words(&pbe_info, pbe_sw);
   pvr_volcanic_pack_pbe_reg_words(&pbe_info, pbe_rw);
   assert((pbe_sw[1] & (1U << 13)) != 0U);
   struct VOLCANIC_PBESTATE_STATE_WORD0 psw0 =
      pvr_csb_unpack(&pbe_sw[0], PBESTATE_STATE_WORD0);
   struct VOLCANIC_PBESTATE_STATE_WORD1 psw1 =
      pvr_csb_unpack(&pbe_sw[1], PBESTATE_STATE_WORD1);
   assert(psw1.address_top);
   assert((psw0.address_low.addr | psw1.address_high.addr |
           ((uint64_t)psw1.address_top << 47)) == enc_va);
   struct VOLCANIC_PBESTATE_REG_WORD0 prw0 =
      pvr_csb_unpack(&pbe_rw[0], PBESTATE_REG_WORD0);
   assert(prw0.fbc_mode == VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8);

   const struct pvr_volcanic_tex_image_info tex_info = {
      .width = 64U,
      .height = 64U,
      .depth = 1U,
      .stride = 64U,
      .texformat = VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8,
      .textype = VOLCANIC_TEXSTATE_TEXTYPE_STRIDE,
      .num_mip_levels = 1U,
      .smpcnt = VOLCANIC_TEXSTATE_SMPCNT_1X,
      .fbc_mode = VOLCANIC_TEXSTATE_FBC_MODE_DIRECT_16X4,
      .texaddr = PVR_DEV_ADDR(enc_va),
   };
   uint64_t tex_words[4] = { 0 };
   pvr_volcanic_pack_tex_stride_image_words(&tex_info, tex_words);
   assert((tex_words[1] & BITFIELD64_BIT(45)) != 0ULL);
   struct VOLCANIC_TEXSTATE_STRIDE_IMAGE_WORD1 sw1 =
      pvr_csb_unpack(&tex_words[1], TEXSTATE_STRIDE_IMAGE_WORD1);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD3 tw3 =
      pvr_csb_unpack(&tex_words[3], TEXSTATE_IMAGE_WORD3);
   assert(sw1.texaddr_top);
   assert((sw1.texaddr.addr | ((uint64_t)sw1.texaddr_top << 47)) == enc_va);
   assert(tw3.fbc_mode == VOLCANIC_TEXSTATE_FBC_MODE_DIRECT_16X4);

   const struct pvr_volcanic_tex_image_info tex2d_info = {
      .width = 64U,
      .height = 64U,
      .depth = 1U,
      .texformat = VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8,
      .textype = VOLCANIC_TEXSTATE_TEXTYPE_2D,
      .num_mip_levels = 1U,
      .smpcnt = VOLCANIC_TEXSTATE_SMPCNT_1X,
      .fbc_mode = VOLCANIC_TEXSTATE_FBC_MODE_DIRECT_8X8,
      .texaddr = PVR_DEV_ADDR(enc_va),
   };
   uint64_t tex2d_words[4] = { 0 };
   pvr_volcanic_pack_tex_image_words(&tex2d_info, tex2d_words);
   assert((tex2d_words[1] & BITFIELD64_BIT(45)) != 0ULL);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD1 iw1 =
      pvr_csb_unpack(&tex2d_words[1], TEXSTATE_IMAGE_WORD1);
   struct VOLCANIC_TEXSTATE_IMAGE_WORD3 iw3 =
      pvr_csb_unpack(&tex2d_words[3], TEXSTATE_IMAGE_WORD3);
   assert(iw1.texaddr_top);
   assert((iw1.texaddr.addr | ((uint64_t)iw1.texaddr_top << 47)) == enc_va);
   assert(iw3.fbc_mode == VOLCANIC_TEXSTATE_FBC_MODE_DIRECT_8X8);

   const struct pvr_volcanic_zls_v2_info zinfo = {
      .zformat = VOLCANIC_CR_ZLS_FORMAT_D24S8,
      .zloaden = true,
      .zstoreen = true,
      .size_x_log2 = 6U,
      .size_y_log2 = 6U,
      .twiddled = true,
      .fbcdc_enable = true,
      .max_x = 64U,
      .max_y = 64U,
      .stride_pixels = 64U,
   };
   uint32_t zlsctl = 0U;
   uint64_t zwords[3] = { 0 };
   pvr_volcanic_pack_cr_zls_v2(&zinfo, &zlsctl, zwords);
   assert((zwords[0] & BITFIELD64_BIT(3)) != 0ULL);
   assert((zwords[0] & BITFIELD64_BIT(22)) != 0ULL);

   uint64_t zload_base = 0ULL;
   pvr_csb_pack(&zload_base, CR_ISP_ZLOAD_BASE, v) {
      v.addr = PVR_DEV_ADDR(enc_va);
   }
   assert(zload_base == enc_va);

   uint64_t sload_base = 0ULL;
   pvr_csb_pack(&sload_base, CR_ISP_STENCIL_LOAD_BASE, v) {
      v.addr = PVR_DEV_ADDR(enc_va);
   }
   assert(sload_base == enc_va);

   /* 8. GPU-transferable FBCDC format whitelist & mode/bpp mapping. */
   uint32_t xfer_mode = 0U, xfer_bpp = 0U;
   assert(pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_R8G8B8A8_UNORM));
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_R8G8B8A8_UNORM, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 0U && xfer_bpp == 4U);
   assert(pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_R16G16B16A16_SFLOAT));
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_R16G16B16A16_SFLOAT, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 2U && xfer_bpp == 8U);
   assert(pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_B10G11R11_UFLOAT_PACK32));
   assert(pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_B8G8R8A8_SRGB));
   assert(pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_D32_SFLOAT));
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_D32_SFLOAT, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 5U && xfer_bpp == 4U);
   assert(pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_D16_UNORM));
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_D16_UNORM, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 9U && xfer_bpp == 2U);
   assert(pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_X8_D24_UNORM_PACK32));
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_X8_D24_UNORM_PACK32, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 14U && xfer_bpp == 4U);
   assert(pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_D24_UNORM_S8_UINT));
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_D24_UNORM_S8_UINT, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 14U && xfer_bpp == 4U);
   assert(pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_S8_UINT));
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_S8_UINT, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 15U && xfer_bpp == 1U);
   assert(!pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_D32_SFLOAT_S8_UINT));
   uint8_t ds_pixfmt = 0U, ds_swiz = 0U;
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_D24_UNORM_S8_UINT, &ds_pixfmt, &ds_swiz));
   assert(pvr_volcanic_fbcdc_format_info(VK_FORMAT_S8_UINT, &ds_pixfmt, &ds_swiz));
   assert(!pvr_volcanic_fbcdc_format_info(VK_FORMAT_D32_SFLOAT_S8_UINT, &ds_pixfmt, &ds_swiz));

   /* Verify fbcdc_i2i_pipes capacity covers every distinct (view_fmt, aspect). */
   static const struct {
      VkFormat fmt;
      VkImageAspectFlags aspect;
   } i2i_pipe_keys[] = {
      { VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_R8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_R8G8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_R16_UNORM, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_R16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_R32G32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_R16G16_UNORM, VK_IMAGE_ASPECT_COLOR_BIT },
      { VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT },
      { VK_FORMAT_D16_UNORM, VK_IMAGE_ASPECT_DEPTH_BIT },
      { VK_FORMAT_X8_D24_UNORM_PACK32, VK_IMAGE_ASPECT_DEPTH_BIT },
      { VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT },
      { VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT },
      { VK_FORMAT_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT },
   };
   for (unsigned i = 0U; i < ARRAY_SIZE(i2i_pipe_keys); i++)
      assert(pvr_volcanic_fbcdc_supports_gpu_transfer(i2i_pipe_keys[i].fmt));
   assert(ARRAY_SIZE(i2i_pipe_keys) <= PVR_VOLCANIC_FBCDC_I2I_PIPE_CAP);
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_R8_UNORM, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 7U && xfer_bpp == 1U);
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_R8G8_UNORM, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 8U && xfer_bpp == 2U);
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_R16_UNORM, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 9U && xfer_bpp == 2U);
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_R16_SFLOAT, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 10U && xfer_bpp == 2U);
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_R16G16_SFLOAT, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 11U && xfer_bpp == 4U);
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_R32G32_SFLOAT, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 12U && xfer_bpp == 8U);
   assert(pvr_volcanic_fbcdc_gpu_transfer_info(VK_FORMAT_R16G16_UNORM, &xfer_mode, &xfer_bpp) &&
          xfer_mode == 13U && xfer_bpp == 4U);
   assert(pvr_volcanic_fbcdc_calc_header_size(UINT64_C(2048) * 1024U * 4U) == 0x8000U);

   /* Views for integer copies must not change how FBCDC interprets the image, and
    * must not convert SNORM, which would merge the two encodings of -1.0.
    */
   uint32_t int_views = 0U;
   for (VkFormat fmt = VK_FORMAT_UNDEFINED; fmt <= VK_FORMAT_BC1_RGB_UNORM_BLOCK; fmt++) {
      VkFormat view = VK_FORMAT_UNDEFINED;
      uint32_t int_mode = 0U;
      const bool has_view = pvr_volcanic_fbcdc_int_view(fmt, &view, &int_mode);
      if (pvr_volcanic_fbcdc_gpu_transfer_info(fmt, &xfer_mode, &xfer_bpp) &&
          xfer_mode >= PVR_VOLCANIC_FBCDC_INT_MODE_BASE) {
         assert(has_view && int_mode == xfer_mode && vk_format_is_int(view));
         assert(xfer_bpp == vk_format_get_blocksize(fmt));
         int_views += view == fmt;
      }
      if (!has_view)
         continue;
      uint8_t view_pixfmt = 0U, view_swiz = 0U;
      uint32_t view_mode = 0U;
      assert(pvr_volcanic_fbcdc_supports_gpu_transfer(fmt));
      assert(int_mode - PVR_VOLCANIC_FBCDC_INT_MODE_BASE <
             PVR_VOLCANIC_FBCDC_INT_MODE_COUNT);
      assert(pvr_volcanic_fbcdc_format_info(fmt, &pixfmt, &swiz));
      assert(pvr_volcanic_fbcdc_format_info(view, &view_pixfmt, &view_swiz));
      assert(view_pixfmt == pixfmt && view_swiz == swiz);
      assert(pvr_volcanic_fbcdc_int_view(view, &view, &view_mode) &&
             view_mode == int_mode);
      assert(vk_format_get_blocksize(view) == vk_format_get_blocksize(fmt));
      assert(vk_format_is_snorm(fmt) ? vk_format_is_sint(view)
                                     : vk_format_is_int(view) || view == fmt);
   }
   assert(int_views == PVR_VOLCANIC_FBCDC_INT_VIEW_COUNT);
   assert(ARRAY_SIZE(i2i_pipe_keys) + int_views <= PVR_VOLCANIC_FBCDC_I2I_PIPE_CAP);

   /* 9. Twiddled 64bpp DIRECT_8X8 tile block alignment (8x8 pixels = 8x4 x 2). */
   uint32_t b64_tw = 0U, b64_th = 0U, b64_ts = 0U;
   assert(pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
                                       true, 64U, &b64_tw, &b64_th, &b64_ts));
   assert(b64_tw == 8U && b64_th * b64_ts == 8U);

   /* 10. Raw FBCDC full-cover copy compatibility invariants. */
   const struct pvr_volcanic_fbcdc_image raw_base = {
      .bound = true,
      .is_external = false,
      .twiddled = true,
      .packed_8x8 = false,
      .lossy = false,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
      .pixfmt = 0x16U,
      .swizzle = 0x0U,
      .msaa = 0U,
      .header_size = 0x10000U,
      .data_bytes = UINT64_C(0x1000000),
   };
   struct pvr_volcanic_fbcdc_image raw_other = raw_base;
   uint64_t raw_bytes = 0U;
   assert(pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes) &&
          raw_bytes == UINT64_C(0x1010000));
   raw_other.bound = false;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   raw_other = raw_base; raw_other.is_external = true;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   raw_other = raw_base; raw_other.twiddled = false;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   raw_other = raw_base; raw_other.packed_8x8 = true;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   raw_other = raw_base; raw_other.lossy = true;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   raw_other = raw_base; raw_other.tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_16X4;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   raw_other = raw_base; raw_other.pixfmt = 0x00U;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   raw_other = raw_base; raw_other.swizzle = 0x4U;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   raw_other = raw_base; raw_other.msaa = 1U;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   raw_other = raw_base; raw_other.header_size = 0x100U;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   raw_other = raw_base; raw_other.data_bytes = 0x10000U;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_base, &raw_other, &raw_bytes));
   struct pvr_volcanic_fbcdc_image raw_unaligned = raw_base;
   raw_unaligned.data_bytes += 4U;
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(&raw_unaligned, &raw_unaligned, &raw_bytes));
   assert(!pvr_volcanic_fbcdc_raw_copy_bytes(NULL, &raw_base, &raw_bytes));

   /* 11. Split-plane D32S8 stencil raw-copy compatibility invariants. */
   const struct pvr_volcanic_fbcdc_image st_base = {
      .bound = true,
      .is_external = false,
      .twiddled = true,
      .packed_8x8 = true,
      .lossy = false,
      .split_ds = true,
      .tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
      .pixfmt = 0x12U,
      .swizzle = 0x0U,
      .msaa = 0U,
      .header_size = 0x8000U,
      .data_bytes = UINT64_C(0x800000),
      .stencil = {
         .packed_8x8 = false,
         .pixfmt = 0x00U,
         .swizzle = 0x0U,
         .header_size = 0x2000U,
         .data_bytes = UINT64_C(0x200000),
      },
   };
   struct pvr_volcanic_fbcdc_image st_other = st_base;
   uint64_t st_bytes = 0U;
   assert(pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes) &&
          st_bytes == UINT64_C(0x202000));
   st_other = st_base; st_other.split_ds = false;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.bound = false;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.is_external = true;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.twiddled = false;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.stencil.packed_8x8 = true;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.lossy = true;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_16X4;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.stencil.pixfmt = 0x12U;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.stencil.swizzle = 0x4U;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.msaa = 1U;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.stencil.header_size = 0x100U;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   st_other = st_base; st_other.stencil.data_bytes = 0x10000U;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_base, &st_other, &st_bytes));
   struct pvr_volcanic_fbcdc_image st_unaligned = st_base;
   st_unaligned.stencil.data_bytes += 4U;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_unaligned, &st_unaligned, &st_bytes));
   struct pvr_volcanic_fbcdc_image st_overflow = st_base;
   st_overflow.stencil.header_size = 16U;
   st_overflow.stencil.data_bytes = UINT64_MAX - 8U;
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&st_overflow, &st_overflow, &st_bytes));
   assert(!pvr_volcanic_fbcdc_stencil_raw_copy_bytes(NULL, &st_base, &st_bytes));

   /* 12. Raw FBCDC SWAR 8-bit Morton low-bit interleaving and hoisted constants. */
   for (uint32_t y = 0U; y < 256U; y++) {
      for (uint32_t x = 0U; x < 256U; x++) {
         uint32_t rx = x & 0xffU, ry = y & 0xffU;
         rx = (rx | (rx << 4)) & 0x0f0fU;
         rx = (rx | (rx << 2)) & 0x3333U;
         rx = (rx | (rx << 1)) & 0x5555U;
         ry = (ry | (ry << 4)) & 0x0f0fU;
         ry = (ry | (ry << 2)) & 0x3333U;
         ry = (ry | (ry << 1)) & 0x5555U;
         const uint32_t ref = rx | (ry << 1);

         uint32_t xy = x | (y << 16);
         xy = (xy | (xy << 4)) & 0x0f0f0f0fU;
         xy = (xy | (xy << 2)) & 0x33333333U;
         xy = (xy | (xy << 1)) & 0x55555555U;
         const uint32_t swar = (xy & 0xffffU) | (xy >> 15);
         assert(swar == ref);
      }
   }
   static const struct { uint32_t tw_x, tw_y; } morton_dims[] = {
      { 1U, 1U }, { 128U, 128U }, { 256U, 128U }, { 128U, 256U },
      { 256U, 256U }, { 512U, 256U }, { 256U, 512U },
   };
   for (unsigned i = 0U; i < ARRAY_SIZE(morton_dims); i++) {
      const uint32_t tw_x = morton_dims[i].tw_x;
      const uint32_t tw_y = morton_dims[i].tw_y;
      const uint32_t min_dim = MIN2(tw_x, tw_y);
      const uint32_t sq_mask = min_dim - 1U;
      const uint32_t min_bits = util_logbase2(min_dim);
      const uint32_t hi_shift = min_bits << 1;
      assert((1U << min_bits) == min_dim);
      assert(min_bits == (uint32_t)(ffs((int)min_dim) - 1));
      /* Verify SWAR 8-bit fast-path selection boundary (min_dim <= 256). */
      assert((sq_mask <= 0xffU) == (min_dim <= 256U));
      const uint32_t sample_pts[][2] = {
         { 0U, 0U }, { tw_x - 1U, 0U }, { 0U, tw_y - 1U }, { tw_x - 1U, tw_y - 1U },
      };
      for (unsigned p = 0U; p < ARRAY_SIZE(sample_pts); p++) {
         const uint32_t tx = sample_pts[p][0], ty = sample_pts[p][1];
         const uint32_t xm = tx & sq_mask, ym = ty & sq_mask;
         uint32_t rx = xm, ry = ym;
         rx = (rx | (rx << 8)) & 0x00ff00ffU;
         rx = (rx | (rx << 4)) & 0x0f0f0f0fU;
         rx = (rx | (rx << 2)) & 0x33333333U;
         rx = (rx | (rx << 1)) & 0x55555555U;
         ry = (ry | (ry << 8)) & 0x00ff00ffU;
         ry = (ry | (ry << 4)) & 0x0f0f0f0fU;
         ry = (ry | (ry << 2)) & 0x33333333U;
         ry = (ry | (ry << 1)) & 0x55555555U;
         const uint32_t hi = (tx >> min_bits) | (ty >> min_bits);
         const uint32_t idx = (rx | (ry << 1)) | (hi << hi_shift);
         assert(idx < tw_x * tw_y);
      }
   }

   return 0;
}
