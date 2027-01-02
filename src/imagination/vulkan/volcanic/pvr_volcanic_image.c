/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_buffer.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_sampler.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_private.h"
#include "pvr_ycbcr.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_ycbcr_conversion.h"

static unsigned int
pvr_volcanic_ycbcr_csc_index(const struct vk_ycbcr_conversion *conversion)
{
#define MAPPING(vk, slot_full, slot_narrow)     \
   [VK_SAMPLER_YCBCR_MODEL_CONVERSION_##vk] = { \
      PVR_YCBCR_SLOT_##slot_full,               \
      PVR_YCBCR_SLOT_##slot_narrow              \
   }

   static const unsigned int mapping[][2] = {
      MAPPING(RGB_IDENTITY, RGB_IDENTITY, RGB_IDENTITY),
      MAPPING(YCBCR_IDENTITY, YCBCR_IDENTITY_FULL, YCBCR_IDENTITY),
      MAPPING(YCBCR_709, YCBCR_709_FULL, YCBCR_709),
      MAPPING(YCBCR_601, YCBCR_601_FULL, YCBCR_601),
      MAPPING(YCBCR_2020, YCBCR_2020_FULL, YCBCR_2020),
   };
   return mapping[conversion->state.ycbcr_model][conversion->state.ycbcr_range];

#undef MAPPING
}

static uint32_t pvr_volcanic_chroma_swap_format(uint32_t format)
{
   switch (format) {
   case VOLCANIC_TEXSTATE_FORMAT_YUV420_2PLANE:
      return VOLCANIC_TEXSTATE_FORMAT_YVU420_2PLANE;
   case VOLCANIC_TEXSTATE_FORMAT_YUV420_3PLANE:
      return VOLCANIC_TEXSTATE_FORMAT_YVU420_3PLANE;
   case VOLCANIC_TEXSTATE_FORMAT_YVU420_2PLANE:
      return VOLCANIC_TEXSTATE_FORMAT_YUV420_2PLANE;
   case VOLCANIC_TEXSTATE_FORMAT_YVU420_3PLANE:
      return VOLCANIC_TEXSTATE_FORMAT_YUV420_3PLANE;
   default:
      UNREACHABLE("Unsupported YCbCr format");
      return VOLCANIC_TEXSTATE_FORMAT_INVALID;
   }
}

static uint32_t pvr_volcanic_sampler_filter(VkFilter filter)
{
   switch (filter) {
   case VK_FILTER_NEAREST:
      return VOLCANIC_TEXSTATE_FILTER_POINT;
   case VK_FILTER_LINEAR:
      return VOLCANIC_TEXSTATE_FILTER_LINEAR;
   default:
      return VOLCANIC_TEXSTATE_FILTER_POINT;
   }
}

static uint32_t pvr_volcanic_sampler_addr_mode(VkSamplerAddressMode mode)
{
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return VOLCANIC_TEXSTATE_ADDRMODE_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return VOLCANIC_TEXSTATE_ADDRMODE_FLIP;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      return VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      return VOLCANIC_TEXSTATE_ADDRMODE_FLIP_ONCE_THEN_CLAMP;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER;
   default:
      return VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   }
}

static uint32_t pvr_volcanic_smpcnt_from_samples(VkSampleCountFlagBits samples)
{
   switch (samples) {
   case VK_SAMPLE_COUNT_2_BIT:
      return VOLCANIC_TEXSTATE_SMPCNT_2X;
   case VK_SAMPLE_COUNT_4_BIT:
      return VOLCANIC_TEXSTATE_SMPCNT_4X;
   case VK_SAMPLE_COUNT_8_BIT:
      return VOLCANIC_TEXSTATE_SMPCNT_8X;
   case VK_SAMPLE_COUNT_1_BIT:
   default:
      return VOLCANIC_TEXSTATE_SMPCNT_1X;
   }
}

static uint32_t pvr_volcanic_textype_from_view(VkImageViewType view_type,
                                               enum pvr_memlayout memlayout)
{
   if (memlayout == PVR_MEMLAYOUT_LINEAR)
      return VOLCANIC_TEXSTATE_TEXTYPE_STRIDE;

   switch (view_type) {
   case VK_IMAGE_VIEW_TYPE_1D:
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
      return VOLCANIC_TEXSTATE_TEXTYPE_1D;
   case VK_IMAGE_VIEW_TYPE_3D:
      return VOLCANIC_TEXSTATE_TEXTYPE_3D;
   case VK_IMAGE_VIEW_TYPE_CUBE:
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return VOLCANIC_TEXSTATE_TEXTYPE_CUBE;
   case VK_IMAGE_VIEW_TYPE_2D:
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
   default:
      return VOLCANIC_TEXSTATE_TEXTYPE_2D;
   }
}

static uint8_t pvr_volcanic_pipe_swizzle_to_tex(unsigned comp,
                                                uint8_t pipe_swiz)
{
   switch (pipe_swiz) {
   case PIPE_SWIZZLE_X:
      return VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0;
   case PIPE_SWIZZLE_Y:
      return VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_1;
   case PIPE_SWIZZLE_Z:
      return VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_2;
   case PIPE_SWIZZLE_W:
      return VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_3;
   case PIPE_SWIZZLE_1:
      return VOLCANIC_TEXSTATE_SWIZ_SRC_ONE;
   case PIPE_SWIZZLE_NONE:
      return (comp == 3U) ? VOLCANIC_TEXSTATE_SWIZ_SRC_ONE
                          : VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO;
   case PIPE_SWIZZLE_0:
   default:
      return VOLCANIC_TEXSTATE_SWIZ_SRC_ZERO;
   }
}

static void pvr_volcanic_compose_tex_swizzle(VkFormat vk_format,
                                             const VkComponentMapping *mapping,
                                             uint8_t swiz_out[static 4])
{
   uint8_t input_swizzle[4] = {
      PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W,
   };
   if (mapping)
      vk_component_mapping_to_pipe_swizzle(*mapping, input_swizzle);

   enum pipe_format pipe_format = vk_format_to_pipe_format(vk_format);
   if (util_format_is_depth_or_stencil(pipe_format)) {
      switch (pipe_format) {
      case PIPE_FORMAT_S8_UINT:
         pipe_format = PIPE_FORMAT_R8_UINT;
         break;
      case PIPE_FORMAT_Z16_UNORM:
         pipe_format = PIPE_FORMAT_R16_UINT;
         break;
      case PIPE_FORMAT_Z24X8_UNORM:
      case PIPE_FORMAT_Z24_UNORM_S8_UINT:
      case PIPE_FORMAT_Z32_FLOAT:
      case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
         pipe_format = PIPE_FORMAT_R32_FLOAT;
         break;
      default:
         break;
      }
   }

   const unsigned char *fmt_swizzle =
      util_format_description(pipe_format)->swizzle;
   unsigned char composed[4];
   util_format_compose_swizzles(fmt_swizzle, input_swizzle, composed);

   for (unsigned i = 0; i < 4U; i++)
      swiz_out[i] = pvr_volcanic_pipe_swizzle_to_tex(i, composed[i]);
}

static void pvr_volcanic_pack_tex_words(
   enum pvr_memlayout memlayout,
   const struct pvr_volcanic_tex_image_info *info,
   uint64_t words[4])
{
   memset(words, 0, sizeof(uint64_t) * 4U);
   if (memlayout == PVR_MEMLAYOUT_LINEAR)
      pvr_volcanic_pack_tex_stride_image_words(info, words);
   else
      pvr_volcanic_pack_tex_image_words(info, words);
}

VkResult PVR_PER_ARCH(CreateImageView)(VkDevice _device,
                                       const VkImageViewCreateInfo *pCreateInfo,
                                       const VkAllocationCallbacks *pAllocator,
                                       VkImageView *pView)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const struct pvr_image *image;
   struct pvr_image_view *iview;
   uint64_t words[4] = { 0 };

   iview = vk_image_view_create(&device->vk,
                                pCreateInfo,
                                pAllocator,
                                sizeof(*iview));
   if (!iview)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   image = pvr_image_view_get_image(iview);

   const bool use_bptc_shadow =
      image->has_bptc_shadow && pvr_vk_format_is_bptc(iview->vk.format);
   const bool split_ds = image->fbcdc.split_ds;
   const bool split_stencil =
      split_ds && iview->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT;
   const VkFormat tex_vk_format =
      use_bptc_shadow ? pvr_volcanic_bptc_shadow_format(iview->vk.format)
      : split_ds      ? pvr_image_get_plane_format(image, split_stencil)
                      : iview->vk.format;
   const uint32_t texformat =
      use_bptc_shadow
         ? pvr_arch_get_tex_format(tex_vk_format)
         : pvr_arch_get_tex_format_aspect(tex_vk_format, iview->vk.aspects);
   const struct vk_format_ycbcr_info *ycbcr_image =
      vk_format_get_ycbcr_info(image->vk.format);
   const struct vk_format_ycbcr_info *ycbcr_iview =
      vk_format_get_ycbcr_info(iview->vk.format);
   const struct pvr_image_plane *plane;
   if (use_bptc_shadow)
      plane = &image->bptc_shadow_plane;
   else if (ycbcr_image && !ycbcr_iview)
      plane = pvr_plane_from_aspect_const(image, iview->vk.aspects);
   else
      plane = &image->planes[split_stencil ? 1 : 0];
   const enum pvr_memlayout plane_memlayout =
      use_bptc_shadow ? image->bptc_shadow_memlayout : image->memlayout;
   /* Attachment views of a volume address slices with a Z coordinate, not
    * an array pitch. Keep the full volume descriptor for background loads.
    */
   const VkImageViewType type = plane_memlayout == PVR_MEMLAYOUT_3DTWIDDLED
                                   ? VK_IMAGE_VIEW_TYPE_3D : iview->vk.view_type;
   const uint32_t textype = pvr_volcanic_textype_from_view(type, plane_memlayout);
   const uint32_t layer = type == VK_IMAGE_VIEW_TYPE_3D ? 0U : iview->vk.base_array_layer;

   uint32_t tex_depth = MAX2(image->vk.extent.depth, 1U);
   if (type == VK_IMAGE_VIEW_TYPE_1D_ARRAY || type == VK_IMAGE_VIEW_TYPE_2D_ARRAY)
      tex_depth = MAX2(iview->vk.layer_count, 1U);
   else if (type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
      tex_depth = MAX2(iview->vk.layer_count / 6U, 1U);

   const bool use_fbcdc = !use_bptc_shadow && image->fbcdc.bound;
   pvr_dev_addr_t base_addr;
   if (use_bptc_shadow)
      base_addr = image->bptc_shadow_bo->vma->dev_addr;
   else if (use_fbcdc)
      base_addr = split_stencil ? image->fbcdc.stencil.encoded_addr
                                : image->fbcdc.encoded_addr;
   else
      base_addr = PVR_DEV_ADDR_OFFSET(image->dev_addr, plane->offset);

   struct pvr_volcanic_tex_image_info tex_info = {
      .width = MAX2(image->vk.extent.width, 1U),
      .height = MAX2(image->vk.extent.height, 1U),
      .depth = tex_depth,
      .stride = MAX2(plane->physical_extent.width, 1U),
      .texformat = texformat == VOLCANIC_TEXSTATE_FORMAT_INVALID
                      ? VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8
                      : texformat,
      .textype = textype,
      .num_mip_levels = MIN2(iview->vk.level_count, 15U),
      .baselevel = MIN2(iview->vk.base_mip_level, 15U),
      .smpcnt = pvr_volcanic_smpcnt_from_samples(image->vk.samples),
      .fbc_mode = use_fbcdc ? image->fbcdc.tile_shape
                            : VOLCANIC_TEXSTATE_FBC_MODE_NONE,
      .mipmaps_present = image->vk.mip_levels > 1U,
      .srgb = vk_format_is_srgb(tex_vk_format),
      .has_swizzle = true,
      .texaddr = PVR_DEV_ADDR_OFFSET(base_addr, layer * plane->layer_size),
   };
   const VkComponentMapping *swizzle_mapping = &iview->vk.swizzle;
   VkComponentMapping ycbcr_mapping;
   if (ycbcr_iview) {
      const VkSamplerYcbcrConversionInfo *pConversion =
         vk_find_struct_const(pCreateInfo->pNext,
                              SAMPLER_YCBCR_CONVERSION_INFO);
      VK_FROM_HANDLE(vk_ycbcr_conversion, conversion,
                     pConversion ? pConversion->conversion : VK_NULL_HANDLE);
      assert(conversion);

      /* UV swizzle is handled by chroma swap instead. */
      ycbcr_mapping = (VkComponentMapping){
         .r = VK_COMPONENT_SWIZZLE_R,
         .g = VK_COMPONENT_SWIZZLE_G,
         .b = VK_COMPONENT_SWIZZLE_B,
         .a = (conversion->state.mapping[3] == VK_COMPONENT_SWIZZLE_ZERO)
                 ? VK_COMPONENT_SWIZZLE_ZERO
                 : VK_COMPONENT_SWIZZLE_ONE,
      };
      swizzle_mapping = &ycbcr_mapping;

      if (conversion->state.mapping[0] == VK_COMPONENT_SWIZZLE_B)
         tex_info.texformat = pvr_volcanic_chroma_swap_format(tex_info.texformat);

      tex_info.csc_coeff_index = pvr_volcanic_ycbcr_csc_index(conversion);
      if (image->plane_count >= 2U) {
         tex_info.plane2_addr = PVR_DEV_ADDR_OFFSET(
            image->dev_addr,
            image->planes[1].offset + layer * image->planes[1].layer_size);
      }
      if (image->plane_count >= 3U) {
         tex_info.plane3_addr = PVR_DEV_ADDR_OFFSET(
            image->dev_addr,
            image->planes[2].offset + layer * image->planes[2].layer_size);
      }
   }

   pvr_volcanic_compose_tex_swizzle(iview->vk.view_format,
                                    swizzle_mapping,
                                    tex_info.swiz);

   pvr_volcanic_pack_tex_words(plane_memlayout, &tex_info, words);

   uint64_t storage_words[4];
   const uint64_t *storage_src = words;
   if (iview->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
       iview->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
      struct pvr_volcanic_tex_image_info storage_info = tex_info;
      storage_info.textype =
         pvr_volcanic_textype_from_view(VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                        plane_memlayout);
      storage_info.depth = MAX2(iview->vk.layer_count, 1U);
      pvr_volcanic_pack_tex_words(plane_memlayout, &storage_info, storage_words);
      storage_src = storage_words;
   } else if (use_fbcdc && image->fbcdc.storage) {
      /* Shaders use the uncompressed shadow. It may not exist yet, so writing
       * the descriptor adds the address.
       */
      struct pvr_volcanic_tex_image_info storage_info = tex_info;
      storage_info.fbc_mode = VOLCANIC_TEXSTATE_FBC_MODE_NONE;
      storage_info.texaddr = PVR_DEV_ADDR(0U);
      pvr_volcanic_pack_tex_words(PVR_MEMLAYOUT_TWIDDLED,
                                  &storage_info,
                                  storage_words);
      storage_src = storage_words;
   }

   /* Volcanic TEXSTATE is 4x64b: WORD0..1 in words[], WORD2..3 in meta[] so
    * the 32-byte descriptor at offset 0 of the mapping is contiguous
    * (image at 0..31 B, sampler at 32..47 B for the FS DOUTD 12-dw copy).
    */
   for (unsigned i = 0; i < PVR_TEXTURE_STATE_MAX_ENUM; i++) {
      const uint64_t *src_w =
         (i == PVR_TEXTURE_STATE_STORAGE) ? storage_src : words;
      iview->image_state[i].words[0] = src_w[0];
      iview->image_state[i].words[1] = src_w[1];
      memcpy(iview->image_state[i].meta, &src_w[2], 16U);
   }

   /* Precompute non-shadow sampled byte range so vkUpdateDescriptorSets can
    * avoid recomputing view subresource bounds on every descriptor churn.
    */
   iview->sampled_border_bank =
      (uint8_t)pvr_volcanic_border_bank(iview->vk.format);
   iview->sampled_range_valid = false;
   if (!image->has_bptc_shadow && !image->fbcdc.storage) {
      uint64_t r_addr = 0U;
      uint64_t r_size = 0U;
      if (pvr_volcanic_image_view_byte_range(image, iview, false,
                                             &r_addr, &r_size)) {
         iview->sampled_range_addr = r_addr;
         iview->sampled_range_size = r_size;
         iview->sampled_range_valid = true;
      } else if (image->fbcdc.bound) {
         if (image->fbcdc.split_ds &&
             (iview->vk.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) &&
             !(iview->vk.aspects & VK_IMAGE_ASPECT_DEPTH_BIT)) {
            const uint64_t st_size =
               (uint64_t)image->fbcdc.stencil.header_size +
               image->fbcdc.stencil.data_bytes;
            if (image->fbcdc.stencil.encoded_addr.addr && st_size) {
               iview->sampled_range_addr = image->fbcdc.stencil.encoded_addr.addr;
               iview->sampled_range_size = st_size;
            } else {
               iview->sampled_range_addr = 1U;
               iview->sampled_range_size = 0U;
            }
         } else {
            const uint64_t enc_size =
               (uint64_t)image->fbcdc.header_size + image->fbcdc.data_bytes;
            if (image->fbcdc.encoded_addr.addr && enc_size) {
               iview->sampled_range_addr = image->fbcdc.encoded_addr.addr;
               iview->sampled_range_size = enc_size;
            } else {
               iview->sampled_range_addr = 1U;
               iview->sampled_range_size = 0U;
            }
         }
         iview->sampled_range_valid = true;
      } else if (image->dev_addr.addr && image->total_size) {
         iview->sampled_range_addr = image->dev_addr.addr;
         iview->sampled_range_size = image->total_size;
         iview->sampled_range_valid = true;
      }
   }

   *pView = pvr_image_view_to_handle(iview);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(DestroyImageView)(VkDevice _device,
                                    VkImageView _iview,
                                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image_view, iview, _iview);

   if (!iview)
      return;

   vk_image_view_destroy(&device->vk, pAllocator, &iview->vk);
}

VkResult PVR_PER_ARCH(CreateBufferView)(
   VkDevice _device,
   const VkBufferViewCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkBufferView *pView)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_buffer, buffer, pCreateInfo->buffer);
   struct pvr_buffer_view *bview;

   bview = vk_buffer_view_create(&device->vk,
                                 pCreateInfo,
                                 pAllocator,
                                 sizeof(*bview));
   if (!bview)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const uint32_t texformat = pvr_arch_get_tex_format(bview->vk.format);
   const uint32_t elements = MAX2(bview->vk.elements, 1U);
   uint64_t words[4] = { 0 };
   struct pvr_volcanic_tex_image_info tex_info = {
      .width = MIN2(elements, PVR_BUFFER_VIEW_WIDTH),
      .height = DIV_ROUND_UP(elements, PVR_BUFFER_VIEW_WIDTH),
      /* PCO uses 8192 elements per row. This pitch is aligned for every
       * texel size and is unused when all elements fit in a single row.
       */
      .stride = PVR_BUFFER_VIEW_WIDTH,
      .depth = 1U,
      .texformat = texformat == VOLCANIC_TEXSTATE_FORMAT_INVALID
                      ? VOLCANIC_TEXSTATE_FORMAT_U8U8U8U8
                      : texformat,
      .num_mip_levels = 1U,
      .baselevel = 0U,
      .mipmaps_present = false,
      .has_swizzle = true,
      .texaddr = PVR_DEV_ADDR_OFFSET(buffer->dev_addr, pCreateInfo->offset),
   };
   pvr_volcanic_compose_tex_swizzle(pCreateInfo->format, NULL, tex_info.swiz);

   pvr_volcanic_pack_tex_stride_image_words(&tex_info, words);
   bview->image_state.words[0] = words[0];
   bview->image_state.words[1] = words[1];
   memset(bview->image_state.meta, 0, sizeof(bview->image_state.meta));
   bview->image_state.meta[PCO_IMAGE_META_BUFFER_ELEMS] = bview->vk.elements;
   bview->image_state.meta[PCO_IMAGE_META_PCK_INFO] =
      pco_setup_pck_info(vk_format_to_pipe_format(bview->vk.format));

   *pView = pvr_buffer_view_to_handle(bview);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(DestroyBufferView)(VkDevice _device,
                                     VkBufferView _bview,
                                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_buffer_view, bview, _bview);

   if (!bview)
      return;

   vk_buffer_view_destroy(&device->vk, pAllocator, &bview->vk);
}

VkResult PVR_PER_ARCH(CreateSampler)(VkDevice _device,
                                     const VkSamplerCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkSampler *pSampler)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_sampler *sampler;

   sampler =
      vk_sampler_create(&device->vk, pCreateInfo, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (pCreateInfo->compareEnable)
      sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] =
         pCreateInfo->compareOp;
   else
      sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] =
         VK_COMPARE_OP_NEVER;

   pvr_csb_pack (&sampler->descriptor.words[0], TEXSTATE_SAMPLER_WORD0, word) {
      word.cmp_mode = sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP];
      word.magfilter = pvr_volcanic_sampler_filter(pCreateInfo->magFilter);
      word.minfilter = pvr_volcanic_sampler_filter(pCreateInfo->minFilter);
      word.mipfilter =
         (pCreateInfo->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR);
      word.addrmode_u =
         pvr_volcanic_sampler_addr_mode(pCreateInfo->addressModeU);
      word.addrmode_v =
         pvr_volcanic_sampler_addr_mode(pCreateInfo->addressModeV);
      word.addrmode_w =
         pvr_volcanic_sampler_addr_mode(pCreateInfo->addressModeW);
      /* The advertised -16 bias is one fixed-point step below the
       * representable range. Saturate before packing the unsigned field.
       */
      const int32_t bias = util_signed_fixed(
         pCreateInfo->mipLodBias, VOLCANIC_TEXSTATE_DADJUST_FRACTIONAL_BITS);
      word.dadjust = CLAMP((int32_t)VOLCANIC_TEXSTATE_DADJUST_ZERO_UINT + bias,
                           (int32_t)VOLCANIC_TEXSTATE_DADJUST_MIN_UINT,
                           (int32_t)VOLCANIC_TEXSTATE_DADJUST_MAX_UINT);
      const float lod_clamp_max =
         (float)((1U << (VOLCANIC_TEXSTATE_CLAMP_INTEGER_BITS +
                         VOLCANIC_TEXSTATE_CLAMP_FRACTIONAL_BITS)) - 1U) /
         (1U << VOLCANIC_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      word.minlod = util_unsigned_fixed(
         CLAMP(pCreateInfo->minLod, 0.0f, lod_clamp_max),
         VOLCANIC_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      word.maxlod = util_unsigned_fixed(
         CLAMP(pCreateInfo->maxLod, 0.0f, lod_clamp_max),
         VOLCANIC_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      word.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_DISABLED;
      if (pCreateInfo->anisotropyEnable) {
         if (pCreateInfo->maxAnisotropy >= 16.0f)
            word.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_X16;
         else if (pCreateInfo->maxAnisotropy >= 8.0f)
            word.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_X8;
         else if (pCreateInfo->maxAnisotropy >= 4.0f)
            word.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_X4;
         else if (pCreateInfo->maxAnisotropy >= 2.0f)
            word.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_X2;
      }
      word.non_normalized_coords = pCreateInfo->unnormalizedCoordinates;
      word.cemedge_dontfilter =
         (pCreateInfo->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT);
   }

   sampler->descriptor.words[1] = pvr_volcanic_pack_tex_sampler_word1(0U);
   if (pCreateInfo->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
       pCreateInfo->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
       pCreateInfo->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) {
      VkResult border_res = pvr_volcanic_border_color_table_get_or_create_entry(
         device, sampler, &sampler->border_color_table_index);
      if (border_res != VK_SUCCESS) {
         vk_sampler_destroy(&device->vk, pAllocator, &sampler->vk);
         return border_res;
      }
      sampler->descriptor.words[1] =
         pvr_volcanic_pack_tex_sampler_word1(sampler->border_color_table_index);
   } else {
      sampler->border_color_table_index = 0U;
   }
   pvr_csb_pack (&sampler->descriptor.gather_words[0], TEXSTATE_SAMPLER_WORD0, word) {
      word = pvr_csb_unpack(&sampler->descriptor.words[0], TEXSTATE_SAMPLER_WORD0);
      word.magfilter = VOLCANIC_TEXSTATE_FILTER_LINEAR;
      word.minfilter = VOLCANIC_TEXSTATE_FILTER_LINEAR;
      word.mipfilter = false;
   }
   sampler->descriptor.gather_words[1] = sampler->descriptor.words[1];

   *pSampler = pvr_sampler_to_handle(sampler);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(DestroySampler)(VkDevice _device,
                                  VkSampler _sampler,
                                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_sampler, sampler, _sampler);

   if (!sampler)
      return;

   if (sampler->vk.address_mode_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
       sampler->vk.address_mode_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
       sampler->vk.address_mode_w == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) {
      pvr_volcanic_border_color_table_release_entry(
         device, sampler->border_color_table_index);
   }

   vk_sampler_destroy(&device->vk, pAllocator, &sampler->vk);
}

bool
pvr_volcanic_image_view_byte_range(const struct pvr_image *image,
                                   const struct pvr_image_view *iview,
                                   bool single_subresource,
                                   uint64_t *addr_out,
                                   uint64_t *size_out)
{
   if (!image || !iview || image->has_bptc_shadow)
      return false;

   /* Single-plane internal FBCDC images (non-storage color arrays/cubes,
    * non-storage 2D color mip chains with every mip >= 1 tile, and D16/D32
    * depth arrays) share one indirect slot whose payload addresses match
    * plane 0 offsets. External, storage-shadowed, and split D32S8 images
    * stay fail-closed on full image ranges.
    */
   const bool use_fbcdc = image->fbcdc.bound;
   if (use_fbcdc) {
      if (image->fbcdc.is_external || image->fbcdc.split_ds ||
          image->fbcdc.storage || !image->fbcdc.encoded_addr.addr ||
          !image->fbcdc.data_bytes)
         return false;
   } else if (!image->dev_addr.addr || !image->total_size) {
      return false;
   }

   if (image->plane_count != 1U ||
       vk_format_get_plane_count(image->vk.format) != 1U ||
       image->vk.image_type == VK_IMAGE_TYPE_3D ||
       iview->vk.view_type == VK_IMAGE_VIEW_TYPE_3D ||
       image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED)
      return false;

   const struct pvr_image_plane *plane = &image->planes[0];
   if (!plane->layer_size ||
       image->vk.mip_levels == 0U ||
       image->vk.mip_levels > ARRAY_SIZE(plane->mip_levels) ||
       image->vk.mip_levels > 15U)
      return false;

   if (use_fbcdc &&
       (plane->offset != 0U || plane->size > image->fbcdc.data_bytes))
      return false;

   const uint64_t base_addr =
      use_fbcdc ? image->fbcdc.encoded_addr.addr : image->dev_addr.addr;
   const uint64_t base_off = use_fbcdc ? 0U : plane->offset;
   const uint64_t total_size =
      use_fbcdc ? image->fbcdc.data_bytes : image->total_size;

   const uint32_t base_mip = iview->vk.base_mip_level;
   const uint32_t level_count =
      single_subresource ? 1U : iview->vk.level_count;
   const uint32_t base_layer = iview->vk.base_array_layer;
   const uint32_t layer_count =
      single_subresource ? 1U : iview->vk.layer_count;

   if (level_count == 0U || base_mip >= image->vk.mip_levels ||
       level_count > image->vk.mip_levels - base_mip ||
       base_mip + level_count > 15U ||
       layer_count == 0U || base_layer >= image->vk.array_layers ||
       layer_count > image->vk.array_layers - base_layer)
      return false;

   uint64_t sub_off = 0U;
   uint64_t sub_sz = 0U;
   if (layer_count == 1U) {
      uint64_t min_off = UINT64_MAX;
      uint64_t max_end = 0U;
      for (uint32_t m = base_mip; m < base_mip + level_count; m++) {
         const struct pvr_mip_level *mip = &plane->mip_levels[m];
         if (mip->size == 0U || mip->offset > UINT64_MAX - mip->size)
            return false;
         const uint64_t end = mip->offset + mip->size;
         if (end > plane->layer_size)
            return false;
         min_off = MIN2(min_off, mip->offset);
         max_end = MAX2(max_end, end);
      }
      if (max_end <= min_off)
         return false;
      const uint64_t layer_off = (uint64_t)base_layer * plane->layer_size;
      if (base_off > UINT64_MAX - layer_off ||
          base_off + layer_off > UINT64_MAX - min_off)
         return false;
      sub_off = base_off + layer_off + min_off;
      sub_sz = max_end - min_off;
   } else if (level_count == image->vk.mip_levels) {
      if ((uint64_t)layer_count > UINT64_MAX / plane->layer_size)
         return false;
      const uint64_t layer_off = (uint64_t)base_layer * plane->layer_size;
      if (base_off > UINT64_MAX - layer_off)
         return false;
      sub_off = base_off + layer_off;
      sub_sz = (uint64_t)layer_count * plane->layer_size;
   } else {
      return false;
   }

   if (use_fbcdc) {
      /* Each 256B tile (or 1 KiB 4-tile packed_8x8 block) owns independent
       * header bytes and compressed payload inside the single indirect slot.
       */
      const uint64_t align_unit =
         image->fbcdc.packed_8x8 ? (4ULL * VOLCANIC_FBCDC_TILE_BYTES)
                                 : (uint64_t)VOLCANIC_FBCDC_TILE_BYTES;
      if ((sub_off & (align_unit - 1U)) != 0U ||
          (sub_sz & (align_unit - 1U)) != 0U)
         return false;
   }

   if (sub_sz == 0U || sub_off > total_size ||
       sub_sz > total_size - sub_off ||
       base_addr > UINT64_MAX - sub_off)
      return false;

   *addr_out = base_addr + sub_off;
   *size_out = sub_sz;
   return true;
}
