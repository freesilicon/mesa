/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_volcanic_fbcdc.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_csb.h"
#include "pvr_formats.h"
#include "pvr_volcanic_csb.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "vk_format.h"

uint64_t pvr_volcanic_fbcdc_encode_vaddr(uint32_t slot_index, bool is_large)
{
   if (is_large) {
      return VOLCANIC_FBCDC_INDIRECT_BIT | VOLCANIC_FBCDC_LARGE_BIT |
             ((uint64_t)(slot_index & (VOLCANIC_FBCDC_LARGE_MAX_SLOTS - 1U))
              << VOLCANIC_FBCDC_LARGE_SLOT_SHIFT);
   }

   return VOLCANIC_FBCDC_INDIRECT_BIT |
          ((uint64_t)(slot_index & (VOLCANIC_FBCDC_DEFAULT_MAX_SLOTS - 1U))
           << VOLCANIC_FBCDC_DEFAULT_SLOT_SHIFT);
}

uint64_t pvr_volcanic_fbcdc_inval_mask(uint32_t slot_index, bool is_large)
{
   if (is_large)
      return UINT64_C(1) << (slot_index & 63U);

   return (UINT64_C(1) << ((slot_index >> 3) & 63U)) |
          (UINT64_C(1) << ((slot_index >> 5) & 63U));
}

int pvr_volcanic_fbcdc_pixfmt_from_tag(uint32_t tag_fmt)
{
   if (tag_fmt <= 0x12U || (tag_fmt >= 0x14U && tag_fmt <= 0x27U))
      return (int)tag_fmt;
   if (tag_fmt >= 0x28U && tag_fmt <= 0x34U)
      return (int)(tag_fmt + 0x0eU);
   if ((tag_fmt >= 0x38U && tag_fmt <= 0x44U) ||
       (tag_fmt >= 0x46U && tag_fmt <= 0x57U))
      return (int)(tag_fmt + 0x1bU);
   if (tag_fmt >= 0x87U && tag_fmt <= 0x8aU)
      return 0x80;
   if (tag_fmt >= 0x8bU && tag_fmt <= 0x8eU)
      return 0x81;

   return -1;
}

int pvr_volcanic_fbcdc_swizzle_from_vk(VkFormat vk_format)
{
   if (vk_format_is_depth_or_stencil(vk_format))
      return 0;

   const struct util_format_description *desc = vk_format_description(vk_format);
   if (!desc || desc->nr_channels == 0 || desc->nr_channels > 4)
      return -1;

   if (desc->nr_channels == 1)
      return desc->swizzle[0] == PIPE_SWIZZLE_X ? 0 : -1;

   if (desc->nr_channels == 2)
      return (desc->swizzle[0] == PIPE_SWIZZLE_X &&
              desc->swizzle[1] == PIPE_SWIZZLE_Y) ? 0 : -1;

   uint8_t lane[4] = { 0xffU, 0xffU, 0xffU, 0xffU };
   for (unsigned c = 0; c < 4U; c++) {
      const unsigned s = desc->swizzle[c];
      if (s < 4U) {
         if (lane[s] != 0xffU)
            return -1;
         lane[s] = (uint8_t)c;
      }
   }

   if (lane[0] > 3U || lane[1] > 3U || lane[2] > 3U)
      return -1;

   struct swiz_entry {
      uint8_t l0, l1, l2, l3;
      uint8_t code;
   };
   static const struct swiz_entry table[] = {
      { 2, 1, 0, 3, 0x0 }, /* BGRA */
      { 1, 2, 0, 3, 0x1 }, /* GBRA */
      { 2, 0, 1, 3, 0x2 }, /* BRGA */
      { 0, 2, 1, 3, 0x3 }, /* RBGA */
      { 0, 1, 2, 3, 0x4 }, /* RGBA */
      { 1, 0, 2, 3, 0x5 }, /* GRBA */
      { 3, 2, 1, 0, 0x8 }, /* ABGR */
      { 3, 1, 2, 0, 0x9 }, /* AGBR */
      { 2, 3, 1, 0, 0xa }, /* BAGR */
      { 2, 1, 3, 0, 0xb }, /* BGAR */
      { 1, 2, 3, 0, 0xc }, /* GBAR */
      { 1, 3, 2, 0, 0xd }, /* GABR */
   };

   for (unsigned i = 0; i < ARRAY_SIZE(table); i++) {
      if (lane[0] == table[i].l0 && lane[1] == table[i].l1 &&
          lane[2] == table[i].l2 &&
          (lane[3] == table[i].l3 ||
           (desc->nr_channels == 3 && lane[3] == 0xffU))) {
         return table[i].code;
      }
   }

   return -1;
}

bool pvr_volcanic_fbcdc_tile_dims(uint32_t tile_shape,
                                  bool twiddled,
                                  uint32_t bpp_bits,
                                  uint32_t *tw_out,
                                  uint32_t *th_out,
                                  uint32_t *tslices_out)
{
   uint32_t tw = 0U, th = 0U, tslices = 1U;

   switch (tile_shape) {
   case VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8:
      if (bpp_bits <= 8U) {
         tw = twiddled ? 16U : 32U;
         th = twiddled ? 16U : 8U;
      } else if (bpp_bits <= 16U) {
         tw = 16U;
         th = 8U;
      } else if (bpp_bits <= 32U) {
         tw = 8U;
         th = 8U;
      } else if (bpp_bits <= 64U) {
         tw = 8U;
         th = 4U;
         tslices = 2U;
      } else {
         tw = 8U;
         th = 2U;
         tslices = 2U;
      }
      break;
   case VOLCANIC_PBESTATE_FBC_MODE_DIRECT_16X4:
      if (bpp_bits <= 8U) {
         tw = 64U;
         th = 4U;
      } else if (bpp_bits <= 16U) {
         tw = 32U;
         th = 4U;
      } else if (bpp_bits <= 32U) {
         tw = 16U;
         th = 4U;
      } else {
         tw = 16U;
         th = 4U;
         tslices = 2U;
      }
      break;
   case VOLCANIC_PBESTATE_FBC_MODE_DIRECT_32X2:
      if (bpp_bits <= 8U) {
         tw = 128U;
         th = 2U;
      } else if (bpp_bits <= 16U) {
         tw = 64U;
         th = 2U;
      } else if (bpp_bits <= 32U) {
         tw = 32U;
         th = 2U;
      } else {
         tw = 32U;
         th = 2U;
         tslices = 2U;
      }
      break;
   default:
      return false;
   }

   if (tw_out)
      *tw_out = tw;
   if (th_out)
      *th_out = th;
   if (tslices_out)
      *tslices_out = tslices;
   return true;
}

/* packed_8x8 compresses four tiles that are consecutive in Morton order
 * together. That is 1 KiB of pixels, and the block is square or twice as wide
 * as high: 32x32 at 8bpp, 32x16 at 16bpp, 16x16 at 32bpp, 16x8 at 64bpp and
 * 8x8 at 128bpp.
 */
void pvr_volcanic_fbcdc_packed_block_dims(uint32_t bpp_bits,
                                          uint32_t *w_out,
                                          uint32_t *h_out)
{
   assert(bpp_bits >= 8U && bpp_bits <= 128U);
   const uint32_t pixels_log2 =
      util_logbase2(4U * VOLCANIC_FBCDC_TILE_BYTES * 8U / bpp_bits);

   *w_out = 1U << DIV_ROUND_UP(pixels_log2, 2U);
   *h_out = 1U << (pixels_log2 / 2U);
}

/* Whether a render area splits blocks that can only be stored as a whole. A
 * clear then has to be a draw on top of the loaded image.
 */
bool pvr_volcanic_fbcdc_needs_clear_draw(
   const struct pvr_volcanic_fbcdc_image *fbcdc,
   VkExtent3D extent,
   VkRect2D area)
{
   if (!fbcdc->bound || !area.extent.width || !area.extent.height)
      return false;

   const uint32_t mask_x = MAX2(fbcdc->store_w, 1U) - 1U;
   const uint32_t mask_y = MAX2(fbcdc->store_h, 1U) - 1U;

   /* A clear at the view edge has no border to preserve on that side. */
   const uint32_t x1 = area.offset.x + area.extent.width;
   const uint32_t y1 = area.offset.y + area.extent.height;
   return (area.offset.x & mask_x) || (area.offset.y & mask_y) ||
          (x1 < extent.width && (x1 & mask_x)) ||
          (y1 < extent.height && (y1 & mask_y));
}

void pvr_volcanic_fbcdc_adjust_pbe_clip(
   const struct pvr_volcanic_fbcdc_image *fbcdc,
   VkExtent3D extent,
   bool load,
   struct pvr_volcanic_pbe_info *pbe)
{
   if (!fbcdc->bound || pbe->emptytile)
      return;

   if (!load) {
      if (fbcdc->pad_w && pbe->maxclip_x + 1U == extent.width)
         pbe->maxclip_x = (uint32_t)fbcdc->pad_w - 1U;
      if (fbcdc->pad_h && pbe->maxclip_y + 1U == extent.height)
         pbe->maxclip_y = (uint32_t)fbcdc->pad_h - 1U;
      return;
   }

   /* Clipping a packed block can corrupt the rest of the block. LOAD has
    * populated the border from the image and draws are scissored to
    * renderArea, so widen only the PBE store. The upper clip coordinates
    * are inclusive.
    */
   const uint32_t mask_x = MAX2(fbcdc->store_w, 1U) - 1U;
   const uint32_t mask_y = MAX2(fbcdc->store_h, 1U) - 1U;
   const uint32_t clip_w = fbcdc->pad_w ? fbcdc->pad_w : extent.width;
   const uint32_t clip_h = fbcdc->pad_h ? fbcdc->pad_h : extent.height;
   pbe->minclip_x &= ~mask_x;
   pbe->minclip_y &= ~mask_y;
   pbe->maxclip_x = MIN2(pbe->maxclip_x | mask_x, clip_w - 1U);
   pbe->maxclip_y = MIN2(pbe->maxclip_y | mask_y, clip_h - 1U);
}

uint32_t pvr_volcanic_fbcdc_calc_header_size(uint64_t data_bytes)
{
   const uint64_t num_tiles =
      (data_bytes + (VOLCANIC_FBCDC_TILE_BYTES - 1U)) >> 8;
   return (uint32_t)((num_tiles + (VOLCANIC_FBCDC_HEADER_ALIGN_BYTES - 1U)) &
                     UINT64_C(0x3fffff00));
}

void pvr_volcanic_fbcdc_build_desc(
   const struct pvr_volcanic_fbcdc_desc_info *info,
   uint32_t desc_out[static 4])
{
   const uint64_t daddr = info->data_addr;

   assert((daddr & (VOLCANIC_FBCDC_HEADER_ALIGN_BYTES - 1U)) == 0ULL);

   desc_out[0] = (uint32_t)(daddr >> 8);
   desc_out[1] =
      ((uint32_t)((daddr >> 40) & 0xffULL)) |
      ((uint32_t)info->pixfmt << 8) |
      (((uint32_t)info->swizzle & 0xfU) << 16) |
      ((info->lossy ? 1U : 0U) << 20) |
      (((uint32_t)info->decorr_mode & 0x3U) << 22) |
      ((info->twiddled ? 1U : 0U) << 25) |
      (((uint32_t)info->tile_shape & 0x3U) << 27) |
      (((uint32_t)info->msaa & 0x3U) << 29) |
      ((info->packed_8x8 ? 1U : 0U) << 31);
   desc_out[2] = (uint32_t)(info->clear_color & 0xffffffffULL);
   desc_out[3] = (uint32_t)(info->clear_color >> 32);
}

bool pvr_volcanic_fbcdc_modifier_info(uint64_t modifier,
                                      uint32_t *tile_shape_out,
                                      bool *lossy_out)
{
   uint32_t tile_shape = 0U;
   bool lossy = false;

   switch (modifier) {
   case UINT64_C(0x9200000000000022):
      tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8;
      lossy = false;
      break;
   case UINT64_C(0x9200000000000023):
   case UINT64_C(0x9200000000000024):
   case UINT64_C(0x9200000000000025):
   case UINT64_C(0x9200000000000026):
      tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8;
      lossy = true;
      break;
   case UINT64_C(0x9200000000000027):
      tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_16X4;
      lossy = false;
      break;
   case UINT64_C(0x9200000000000028):
   case UINT64_C(0x9200000000000029):
   case UINT64_C(0x920000000000002a):
   case UINT64_C(0x920000000000002b):
      tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_16X4;
      lossy = true;
      break;
   case UINT64_C(0x920000000000002c):
      tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_32X2;
      lossy = false;
      break;
   case UINT64_C(0x920000000000002d):
   case UINT64_C(0x920000000000002e):
   case UINT64_C(0x920000000000002f):
   case UINT64_C(0x9200000000000030):
      tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_32X2;
      lossy = true;
      break;
   default:
      return false;
   }

   if (tile_shape_out)
      *tile_shape_out = tile_shape;
   if (lossy_out)
      *lossy_out = lossy;
   return true;
}

bool pvr_volcanic_fbcdc_format_info(VkFormat vk_format,
                                    uint8_t *pixfmt_out,
                                    uint8_t *swizzle_out)
{
   /* Packed D32S8 FBCDC corrupts both aspects. Such images are split into
    * two separate FBCDC planes instead, see pvr_volcanic_fbcdc_image::split_ds.
    */
   if (vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT)
      return false;

   const uint32_t tag_fmt = pvr_volcanic_get_tex_format(vk_format);
   if (tag_fmt == VOLCANIC_TEXSTATE_FORMAT_INVALID)
      return false;

   const int pixfmt = pvr_volcanic_fbcdc_pixfmt_from_tag(tag_fmt);
   if (pixfmt < 0)
      return false;

   const int swizzle = pvr_volcanic_fbcdc_swizzle_from_vk(vk_format);
   if (swizzle < 0)
      return false;

   if (pixfmt_out)
      *pixfmt_out = (uint8_t)pixfmt;
   if (swizzle_out)
      *swizzle_out = (uint8_t)swizzle;
   return true;
}

/* The view that copies the texels of a color format without converting them, and
 * the integer transfer mode for its channel layout.
 *
 * SNORM has two encodings of -1.0, which can't be told apart once the texture
 * unit has converted them to float, so these formats are viewed as SINT. The view
 * has to have the same FBCDC pixel format and swizzle as the image, which holds
 * for SNORM and SINT, and for UNORM and UINT. 32-bit floats are never converted,
 * and have a pixel format of their own.
 */
bool pvr_volcanic_fbcdc_int_view(VkFormat vk_format,
                                 VkFormat *view_format_out,
                                 uint32_t *mode_out)
{
   enum {
      INT_R8 = PVR_VOLCANIC_FBCDC_INT_MODE_BASE,
      INT_R8G8,
      INT_R8G8B8A8,
      INT_R16,
      INT_R16G16,
      INT_R16G16B16A16,
      INT_R32,
      INT_R32G32,
      INT_R32G32B32A32,
      INT_R10G10B10A2,
      INT_END,
   };
   STATIC_ASSERT(INT_END - INT_R8 == PVR_VOLCANIC_FBCDC_INT_MODE_COUNT);

   VkFormat view_format = vk_format;
   uint32_t mode;
   switch (vk_format) {
#define UNSIGNED_AND_SIGNED(channels)                                          \
   case VK_FORMAT_##channels##_UNORM:                                          \
   case VK_FORMAT_##channels##_UINT:                                           \
      view_format = VK_FORMAT_##channels##_UINT;                               \
      mode = INT_##channels;                                                   \
      break;                                                                   \
   case VK_FORMAT_##channels##_SNORM:                                          \
   case VK_FORMAT_##channels##_SINT:                                           \
      view_format = VK_FORMAT_##channels##_SINT;                               \
      mode = INT_##channels;                                                   \
      break
   UNSIGNED_AND_SIGNED(R8);
   UNSIGNED_AND_SIGNED(R8G8);
   UNSIGNED_AND_SIGNED(R8G8B8A8);
   UNSIGNED_AND_SIGNED(R16);
   UNSIGNED_AND_SIGNED(R16G16);
   UNSIGNED_AND_SIGNED(R16G16B16A16);
#undef UNSIGNED_AND_SIGNED
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
   case VK_FORMAT_A8B8G8R8_UINT_PACK32:
      view_format = VK_FORMAT_R8G8B8A8_UINT;
      mode = INT_R8G8B8A8;
      break;
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SINT_PACK32:
      view_format = VK_FORMAT_R8G8B8A8_SINT;
      mode = INT_R8G8B8A8;
      break;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
      view_format = VK_FORMAT_A2B10G10R10_UINT_PACK32;
      mode = INT_R10G10B10A2;
      break;
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
   case VK_FORMAT_R32_SFLOAT:
      mode = INT_R32;
      break;
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
   case VK_FORMAT_R32G32_SFLOAT:
      mode = INT_R32G32;
      break;
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      mode = INT_R32G32B32A32;
      break;
   default:
      return false;
   }
   if (view_format_out)
      *view_format_out = view_format;
   if (mode_out)
      *mode_out = mode;
   return true;
}

bool pvr_volcanic_fbcdc_gpu_transfer_info(VkFormat vk_format,
                                          uint32_t *mode_out,
                                          uint32_t *bpp_out)
{
   uint32_t mode = 0U, bpp = 0U;
   switch (vk_format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      mode = 0U;
      bpp = 4U;
      break;
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
      mode = 1U;
      bpp = 4U;
      break;
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      mode = 2U;
      bpp = 8U;
      break;
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
      mode = 3U;
      bpp = 4U;
      break;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      mode = 4U;
      bpp = 4U;
      break;
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_D32_SFLOAT:
      mode = 5U;
      bpp = 4U;
      break;
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      mode = 6U;
      bpp = 16U;
      break;
   case VK_FORMAT_R8_UNORM:
      mode = 7U;
      bpp = 1U;
      break;
   case VK_FORMAT_R8G8_UNORM:
      mode = 8U;
      bpp = 2U;
      break;
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_D16_UNORM:
      mode = 9U;
      bpp = 2U;
      break;
   case VK_FORMAT_R16_SFLOAT:
      mode = 10U;
      bpp = 2U;
      break;
   case VK_FORMAT_R16G16_SFLOAT:
      mode = 11U;
      bpp = 4U;
      break;
   case VK_FORMAT_R32G32_SFLOAT:
      mode = 12U;
      bpp = 8U;
      break;
   case VK_FORMAT_R16G16_UNORM:
      mode = 13U;
      bpp = 4U;
      break;
   case VK_FORMAT_X8_D24_UNORM_PACK32:
   case VK_FORMAT_D24_UNORM_S8_UINT:
      mode = 14U;
      bpp = 4U;
      break;
   case VK_FORMAT_S8_UINT:
      mode = 15U;
      bpp = 1U;
      break;
   default:
      if (!pvr_volcanic_fbcdc_int_view(vk_format, NULL, &mode))
         return false;
      bpp = vk_format_get_blocksize(vk_format);
      break;
   }
   if (mode_out)
      *mode_out = mode;
   if (bpp_out)
      *bpp_out = bpp;
   return true;
}

bool pvr_volcanic_fbcdc_supports_gpu_transfer(VkFormat vk_format)
{
   return pvr_volcanic_fbcdc_gpu_transfer_info(vk_format, NULL, NULL);
}

bool pvr_volcanic_fbcdc_raw_copy_bytes(
   const struct pvr_volcanic_fbcdc_image *src,
   const struct pvr_volcanic_fbcdc_image *dst,
   uint64_t *copy_bytes_out)
{
   if (!src || !dst || !src->bound || !dst->bound ||
       src->is_external || dst->is_external ||
       src->twiddled != dst->twiddled ||
       src->packed_8x8 != dst->packed_8x8 ||
       src->lossy != dst->lossy ||
       src->tile_shape != dst->tile_shape ||
       src->pixfmt != dst->pixfmt ||
       src->swizzle != dst->swizzle ||
       src->msaa != dst->msaa ||
       src->header_size != dst->header_size ||
       src->data_bytes != dst->data_bytes ||
       src->header_size > UINT64_MAX - src->data_bytes)
      return false;

   const uint64_t copy_bytes = (uint64_t)src->header_size + src->data_bytes;
   if (copy_bytes == 0U || (copy_bytes & 15ULL) != 0ULL)
      return false;

   if (copy_bytes_out)
      *copy_bytes_out = copy_bytes;
   return true;
}

bool pvr_volcanic_fbcdc_stencil_raw_copy_bytes(
   const struct pvr_volcanic_fbcdc_image *src,
   const struct pvr_volcanic_fbcdc_image *dst,
   uint64_t *copy_bytes_out)
{
   if (!src || !dst || !src->bound || !dst->bound ||
       !src->split_ds || !dst->split_ds ||
       src->is_external || dst->is_external ||
       !src->twiddled || !dst->twiddled ||
       src->stencil.packed_8x8 || dst->stencil.packed_8x8 ||
       src->lossy != dst->lossy ||
       src->tile_shape != dst->tile_shape ||
       src->stencil.pixfmt != dst->stencil.pixfmt ||
       src->stencil.swizzle != dst->stencil.swizzle ||
       src->msaa != dst->msaa ||
       src->stencil.header_size != dst->stencil.header_size ||
       src->stencil.data_bytes != dst->stencil.data_bytes ||
       src->stencil.header_size > UINT64_MAX - src->stencil.data_bytes)
      return false;

   const uint64_t copy_bytes =
      (uint64_t)src->stencil.header_size + src->stencil.data_bytes;
   if (copy_bytes == 0U || (copy_bytes & 15ULL) != 0ULL)
      return false;

   if (copy_bytes_out)
      *copy_bytes_out = copy_bytes;
   return true;
}
