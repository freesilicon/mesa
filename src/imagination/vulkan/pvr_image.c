/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "pvr_image.h"

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "drm-uapi/drm_fourcc.h"
#include "hwdef/volcanic_hw_defs.h"
#include "pvr_buffer.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_tex_state.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"
#include "wsi_common.h"

#ifdef VK_USE_PLATFORM_ANDROID_KHR
#include "pvr_android.h"
#endif

static bool pvr_volcanic_needs_twiddled_depth(const struct pvr_image *image)
{
   if (image->vk.mip_levels == 1 ||
       !(image->vk.usage & (VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) ||
       !vk_format_is_depth_or_stencil(image->vk.format))
      return false;

   /* Linear ZLS requires an eight-pixel pitch at every level. The TPU
    * instead halves the base pitch down to one pixel, so the two disagree
    * on both row starts and subsequent mip offsets in a narrow tail.
    */
   const uint32_t width = util_next_power_of_two(image->vk.extent.width);
   return u_minify(width, image->vk.mip_levels - 1) < 8U;
}

static void pvr_image_init_memlayout(struct pvr_device *device,
                                     const VkImageCreateInfo *pCreateInfo,
                                     struct pvr_image *image)
{
   switch (image->vk.tiling) {
   default:
      UNREACHABLE("bad VkImageTiling");
   case VK_IMAGE_TILING_OPTIMAL:
      if (image->vk.wsi_legacy_scanout ||
          vk_format_get_ycbcr_info(image->vk.format))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      else if (pvr_volcanic_fbcdc_setup_internal_image(device, image, pCreateInfo))
         image->memlayout = PVR_MEMLAYOUT_TWIDDLED;
      else if (device->pdevice->dev_info.ident.arch ==
               PVR_DEVICE_ARCH_VOLCANIC &&
               !vk_format_is_block_compressed(image->vk.format) &&
               !pvr_volcanic_needs_twiddled_depth(image) &&
               !(image->vk.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
               !(image->vk.array_layers > 1U &&
                 (image->vk.usage & (VK_IMAGE_USAGE_SAMPLED_BIT |
                                     VK_IMAGE_USAGE_STORAGE_BIT))) &&
               (image->vk.image_type == VK_IMAGE_TYPE_1D ||
                image->vk.image_type == VK_IMAGE_TYPE_2D))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      else if (image->vk.image_type == VK_IMAGE_TYPE_3D)
         image->memlayout = PVR_MEMLAYOUT_3DTWIDDLED;
      else
         image->memlayout = PVR_MEMLAYOUT_TWIDDLED;
      break;
   case VK_IMAGE_TILING_LINEAR:
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR ||
             pvr_volcanic_fbcdc_modifier_info(image->vk.drm_format_mod, NULL, NULL));
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   }
}

static void pvr_image_plane_init_physical_extent_for(
   struct pvr_image *image,
   struct pvr_image_plane *plane,
   enum pvr_memlayout memlayout,
   VkFormat plane_format,
   const VkImageCreateInfo *pCreateInfo,
   unsigned stride_align,
   const struct vk_format_ycbcr_info *ycbcr_info,
   uint8_t plane_idx)
{
   bool used_explicit_layout = false;

   plane->has_explicit_layout = false;
   plane->explicit_offset = 0;
   plane->explicit_array_pitch = 0;

   /* clang-format off */
   if (image->vk.mip_levels > 1 ||
      memlayout == PVR_MEMLAYOUT_TWIDDLED ||
      memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      /* clang-format on */
      plane->physical_extent.width =
         util_next_power_of_two(image->vk.extent.width);
      plane->physical_extent.height =
         util_next_power_of_two(image->vk.extent.height);
      plane->physical_extent.depth =
         util_next_power_of_two(image->vk.extent.depth);

      if (image->fbcdc.requested &&
          (plane_idx == 0U || image->fbcdc.split_ds) &&
          memlayout == PVR_MEMLAYOUT_TWIDDLED) {
         const uint32_t cpp = vk_format_get_blocksize(plane_format);
         uint32_t tw = 0U, th = 0U;
         if (cpp &&
             pvr_volcanic_fbcdc_tile_dims(image->fbcdc.tile_shape,
                                          true,
                                          cpp * 8U,
                                          &tw,
                                          &th,
                                          NULL)) {
            plane->physical_extent.width =
               MAX2(plane->physical_extent.width, tw);
            plane->physical_extent.height =
               MAX2(plane->physical_extent.height, th);
         }
      }

      if (memlayout == PVR_MEMLAYOUT_LINEAR) {
         plane->physical_extent.width =
            align(plane->physical_extent.width, stride_align);
      }
   } else {
      assert(memlayout == PVR_MEMLAYOUT_LINEAR);
      plane->physical_extent = image->vk.extent;

      /* Align the image for being rendered to (written by the PBE or ZLS). */
      plane->physical_extent.width =
         align(plane->physical_extent.width, stride_align);

      if (pCreateInfo &&
          image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
         const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
            vk_find_struct_const(
               pCreateInfo->pNext,
               IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
         if (explicit_mod &&
             plane_idx < explicit_mod->drmFormatModifierPlaneCount) {
            const uint32_t bpp = vk_format_get_blocksize(plane_format);
            plane->physical_extent.width =
               explicit_mod->pPlaneLayouts[plane_idx].rowPitch / bpp;
            plane->explicit_offset =
               explicit_mod->pPlaneLayouts[plane_idx].offset;
            plane->explicit_array_pitch =
               explicit_mod->pPlaneLayouts[plane_idx].arrayPitch;
            plane->has_explicit_layout = true;
            used_explicit_layout = true;
         }
      }
   }

   if (ycbcr_info) {
      if (!used_explicit_layout) {
         plane->physical_extent.width /=
            ycbcr_info->planes[plane_idx].denominator_scales[0];
      }
      plane->physical_extent.height /=
         ycbcr_info->planes[plane_idx].denominator_scales[1];
   }
}

static void pvr_image_init_physical_extent(struct pvr_image *image,
                                           const VkImageCreateInfo *pCreateInfo,
                                           unsigned stride_align)
{
   assert(image->memlayout != PVR_MEMLAYOUT_UNDEFINED);

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(image->vk.format);

   for (uint8_t plane = 0; plane < pvr_image_storage_plane_count(image);
        plane++) {
      const VkFormat plane_format = pvr_image_get_plane_format(image, plane);
      pvr_image_plane_init_physical_extent_for(image,
                                               &image->planes[plane],
                                               image->memlayout,
                                               plane_format,
                                               pCreateInfo,
                                               stride_align,
                                               ycbcr_info,
                                               plane);
   }

   if (image->has_bptc_shadow) {
      const struct pvr_device *device =
         container_of(image->vk.base.device, struct pvr_device, vk);
      const VkFormat shadow_format =
         pvr_volcanic_bptc_shadow_format(image->vk.format);
      const unsigned shadow_align =
         pvr_get_image_stride_align(&device->pdevice->dev_info, shadow_format);
      pvr_image_plane_init_physical_extent_for(image,
                                               &image->bptc_shadow_plane,
                                               image->bptc_shadow_memlayout,
                                               shadow_format,
                                               NULL,
                                               shadow_align,
                                               NULL,
                                               0);
   }
}

static void pvr_image_setup_plane_layout(struct pvr_image *image,
                                         struct pvr_image_plane *plane,
                                         VkFormat plane_format,
                                         VkExtent3D extent,
                                         bool check_volcanic_linear_ds)
{
   const struct pvr_device *device =
      container_of(image->vk.base.device, struct pvr_device, vk);
   const bool volcanic_linear_ds =
      check_volcanic_linear_ds &&
      device->pdevice->dev_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
      image->memlayout == PVR_MEMLAYOUT_LINEAR &&
      vk_format_is_depth_or_stencil(image->vk.format);

   const uint32_t extent_alignment =
      image->vk.image_type == VK_IMAGE_TYPE_3D ? 4U : 1U;
   const uint32_t width_alignment =
      volcanic_linear_ds ? 8U : extent_alignment;
   const unsigned int cpp = vk_format_get_blocksize(plane_format);

   assert(image->vk.mip_levels <= ARRAY_SIZE(plane->mip_levels));

   plane->layer_size = 0;

   for (uint32_t i = 0; i < image->vk.mip_levels; i++) {
      struct pvr_mip_level *mip_level = &plane->mip_levels[i];

      mip_level->pitch = cpp * align(extent.width, width_alignment);
      mip_level->height_pitch = align(extent.height, extent_alignment);
      mip_level->size = image->vk.samples * mip_level->pitch *
                        mip_level->height_pitch *
                        align(extent.depth, extent_alignment);
      mip_level->offset = plane->layer_size;

      plane->layer_size += mip_level->size;

      extent.height = u_minify(extent.height, 1);
      extent.width = u_minify(extent.width, 1);
      extent.depth = u_minify(extent.depth, 1);
   }

   if (image->vk.mip_levels > 1) {
      /* The hw calculates layer strides as if a full mip chain up until 1x1x1
       * were present so we need to account for that in the `layer_size`.
       */
      while (extent.height != 1 || extent.width != 1 || extent.depth != 1) {
         const uint32_t height_pitch = align(extent.height, extent_alignment);
         const uint32_t pitch = cpp * align(extent.width, width_alignment);

         plane->layer_size += image->vk.samples * pitch * height_pitch *
                              align(extent.depth, extent_alignment);

         extent.height = u_minify(extent.height, 1);
         extent.width = u_minify(extent.width, 1);
         extent.depth = u_minify(extent.depth, 1);
      }
   }

   /* TODO: It might be useful to store the alignment in the image so it can be
    * checked (via an assert?) when setting
    * RGX_CR_TPU_TAG_CEM_4K_FACE_PACKING_EN, assuming this is where the
    * requirement comes from.
    */
   if (image->vk.array_layers > 1) {
      if (plane->has_explicit_layout && plane->explicit_array_pitch > 0) {
         plane->layer_size = plane->explicit_array_pitch;
      } else if (device->pdevice->dev_info.ident.arch ==
                 PVR_DEVICE_ARCH_VOLCANIC) {
         /* Volcanic TPU aligns cube faces and array layers to 256 bytes. */
         plane->layer_size = align64(plane->layer_size, 256U);
      } else {
         plane->layer_size = align64(plane->layer_size, image->alignment);
      }
   }

   plane->size = plane->layer_size * image->vk.array_layers;
}

void pvr_image_setup_mip_levels(struct pvr_image *image)
{
   VkDeviceSize offset = 0;
   VkDeviceSize total_size = 0;
   for (uint8_t plane = 0; plane < pvr_image_storage_plane_count(image);
        plane++) {
      const VkFormat plane_format = pvr_image_get_plane_format(image, plane);
      const VkExtent3D extent =
         vk_image_extent_to_elements(&image->vk,
                                     image->planes[plane].physical_extent);
      pvr_image_setup_plane_layout(image,
                                   &image->planes[plane],
                                   plane_format,
                                   extent,
                                   true);

      if (image->planes[plane].has_explicit_layout) {
         image->planes[plane].offset = image->planes[plane].explicit_offset;
         total_size = MAX2(total_size,
                           image->planes[plane].offset +
                              image->planes[plane].size);
      } else {
         offset = align64(offset, image->alignment);
         image->planes[plane].offset = offset;
         offset += image->planes[plane].size;
         total_size = MAX2(total_size, offset);
      }
   }

   if (image->has_bptc_shadow) {
      const VkFormat shadow_format =
         pvr_volcanic_bptc_shadow_format(image->vk.format);
      pvr_image_setup_plane_layout(image,
                                   &image->bptc_shadow_plane,
                                   shadow_format,
                                   image->bptc_shadow_plane.physical_extent,
                                   false);
      /* The decoded plane starts at the base of its own allocation. */
      image->bptc_shadow_plane.offset = 0;
   }

   image->total_size = total_size;
   pvr_volcanic_fbcdc_update_image_geometry(image);
}

unsigned pvr_get_pbe_stride_align(const struct pvr_device_info *dev_info)
{
   if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ||
       PVR_HAS_FEATURE(dev_info, pbe_stride_align_1pixel)) {
      return 1U;
   }

   /* Rogue PBE linestride unit is 2 pixels without pbe_stride_align_1pixel. */
   return 2U;
}

unsigned pvr_get_image_stride_align(const struct pvr_device_info *dev_info,
                                    VkFormat format)
{
   if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      return pvr_volcanic_image_stride_align(format);

   return pvr_get_pbe_stride_align(dev_info);
}

VkResult pvr_validate_explicit_linear_layout(
   const struct pvr_device *device,
   VkFormat format,
   VkExtent3D extent,
   uint32_t layers,
   int64_t fd_size,
   bool is_external,
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *mod)
{
   const VkResult handle_err =
      is_external ? VK_ERROR_INVALID_EXTERNAL_HANDLE
                  : VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

   uint32_t fbcdc_tile_shape = 0U;
   const bool is_fbcdc_mod =
      pvr_volcanic_fbcdc_modifier_info(mod->drmFormatModifier,
                                       &fbcdc_tile_shape,
                                       NULL);

   if (mod->drmFormatModifier != DRM_FORMAT_MOD_LINEAR &&
       !(is_fbcdc_mod && pvr_volcanic_fbcdc_is_enabled(device))) {
      if (is_external) {
         return vk_errorf(device,
                          VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "Unsupported external modifier 0x%" PRIx64
                          " (only DRM_FORMAT_MOD_LINEAR is supported)",
                          mod->drmFormatModifier);
      }
      return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
   }

   if (format == VK_FORMAT_UNDEFINED || vk_format_is_compressed(format))
      return vk_error(device, handle_err);

   const uint32_t plane_count = vk_format_get_plane_count(format);
   if (plane_count == 0 || plane_count > PVR_MAX_PLANE_COUNT ||
       mod->drmFormatModifierPlaneCount != plane_count ||
       (is_fbcdc_mod && plane_count != 1U)) {
      return vk_error(device, handle_err);
   }

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(format);
   const unsigned align_px =
      pvr_get_image_stride_align(&device->pdevice->dev_info, format);

   for (uint32_t p = 0; p < plane_count; p++) {
      const VkSubresourceLayout *layout = &mod->pPlaneLayouts[p];
      const VkFormat plane_format = vk_format_get_plane_format(format, p);
      const uint32_t cpp = vk_format_get_blocksize(plane_format);
      uint32_t plane_w = extent.width;
      uint32_t plane_h = extent.height;

      if (ycbcr_info) {
         plane_w /= ycbcr_info->planes[p].denominator_scales[0];
         plane_h /= ycbcr_info->planes[p].denominator_scales[1];
      }
      plane_w = MAX2(plane_w, 1U);
      plane_h = MAX2(plane_h, 1U);

      if (cpp == 0 || layout->rowPitch > UINT32_MAX / plane_h ||
          layout->rowPitch < (uint64_t)plane_w * cpp ||
          (layout->rowPitch % ((uint64_t)cpp * align_px)) != 0 ||
          (layout->offset % cpp) != 0) {
         return vk_error(device,
                         VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
      }

      const uint64_t min_layer_size = layout->rowPitch * plane_h;
      uint64_t total_plane_bytes = min_layer_size;

      if (is_fbcdc_mod) {
         uint32_t tw = 0U, th = 0U, tslices = 1U;
         if (!pvr_volcanic_fbcdc_tile_dims(fbcdc_tile_shape,
                                           false,
                                           cpp * 8U,
                                           &tw,
                                           &th,
                                           &tslices) ||
             (layout->offset & (VOLCANIC_FBCDC_HEADER_ALIGN_BYTES - 1U)) !=
                0ULL) {
            return vk_error(device, handle_err);
         }

         const uint32_t stride_px = (uint32_t)(layout->rowPitch / cpp);
         const uint32_t padded_w = align(MAX2(stride_px, plane_w), tw);
         const uint32_t padded_h = align(MAX2(plane_h, 1U), th);
         const uint64_t data_bytes =
            (uint64_t)padded_w * padded_h * cpp * tslices;
         const uint32_t header_size =
            pvr_volcanic_fbcdc_calc_header_size(data_bytes);
         total_plane_bytes = MAX2(total_plane_bytes,
                                  (uint64_t)header_size + data_bytes);
      }

      if (layers > 1) {
         if (layout->arrayPitch != 0) {
            if (layout->arrayPitch < min_layer_size ||
                (layout->arrayPitch % cpp) != 0 ||
                layout->arrayPitch > UINT64_MAX / layers) {
               return vk_error(device, handle_err);
            }
            total_plane_bytes = layout->arrayPitch * layers;
         } else {
            const uint64_t aligned_layer =
               align64(min_layer_size, device->ws->page_size);
            if (aligned_layer < min_layer_size ||
                aligned_layer > UINT64_MAX / layers) {
               return vk_error(device, handle_err);
            }
            total_plane_bytes = aligned_layer * layers;
         }
      }

      if (layout->offset > UINT64_MAX - total_plane_bytes ||
          (fd_size > 0 &&
           layout->offset + total_plane_bytes > (uint64_t)fd_size)) {
         return vk_error(device, handle_err);
      }
   }

   return VK_SUCCESS;
}

static VkResult pvr_pick_modifier(const struct pvr_device *device,
                                  const VkImageCreateInfo *pCreateInfo,
                                  VkFormat format,
                                  uint64_t *modifier)
{
   const VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
      vk_find_struct_const(pCreateInfo->pNext,
                           IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);

   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
      vk_find_struct_const(
         pCreateInfo->pNext,
         IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);

   /* Only support LINEAR now */
   *modifier = DRM_FORMAT_MOD_INVALID;

   if (mod_list) {
      for (unsigned i = 0; i < mod_list->drmFormatModifierCount; i++) {
         const uint64_t cand = mod_list->pDrmFormatModifiers[i];
         if (cand == DRM_FORMAT_MOD_LINEAR) {
            *modifier = DRM_FORMAT_MOD_LINEAR;
            break;
         }
         if (*modifier == DRM_FORMAT_MOD_INVALID &&
             pvr_volcanic_fbcdc_is_enabled(device) &&
             pvr_volcanic_fbcdc_modifier_info(cand, NULL, NULL)) {
            *modifier = cand;
         }
      }

      if (*modifier == DRM_FORMAT_MOD_INVALID)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   if (explicit_mod) {
      VkResult res = pvr_validate_explicit_linear_layout(device,
                                                         format,
                                                         pCreateInfo->extent,
                                                         pCreateInfo->arrayLayers,
                                                         -1,
                                                         false,
                                                         explicit_mod);
      if (res != VK_SUCCESS)
         return res;

      *modifier = explicit_mod->drmFormatModifier;
   }

   if (*modifier != DRM_FORMAT_MOD_LINEAR &&
       !(pvr_volcanic_fbcdc_is_enabled(device) &&
         pvr_volcanic_fbcdc_modifier_info(*modifier, NULL, NULL)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   return VK_SUCCESS;
}

VkResult pvr_CreateImage(VkDevice _device,
                         const VkImageCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkImage *pImage)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image *image;
   VkResult result;

   if (wsi_common_is_swapchain_image(pCreateInfo)) {
      return wsi_common_create_swapchain_image(&device->pdevice->wsi_device,
                                               pCreateInfo,
                                               pImage);
   }

   image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

#ifdef VK_USE_PLATFORM_ANDROID_KHR
   if (image->vk.android_buffer_type != ANDROID_BUFFER_NONE) {
      result = pvr_android_image_init(device, image, pCreateInfo, pAllocator);
   } else
#endif
   {
      result = pvr_image_init(device, pCreateInfo, image);
   }

   if (result != VK_SUCCESS) {
      pvr_image_fini(device, image);
      vk_image_destroy(&device->vk, pAllocator, &image->vk);
      return result;
   }

   *pImage = pvr_image_to_handle(image);

   return VK_SUCCESS;
}

void pvr_DestroyImage(VkDevice _device,
                      VkImage _image,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, _image);

   if (!image)
      return;

   pvr_image_fini(device, image);
   vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

VkResult pvr_image_init(struct pvr_device *device,
                        const VkImageCreateInfo *pCreateInfo,
                        struct pvr_image *image)
{
   unsigned stride_align =
      pvr_get_image_stride_align(&device->pdevice->dev_info, image->vk.format);

   image->plane_count = vk_format_get_plane_count(image->vk.format);
   image->alignment = device->pdevice->ws->page_size;
   image->has_bptc_shadow =
      device->pdevice->dev_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
      pvr_vk_format_is_bptc(image->vk.format);
   if (image->has_bptc_shadow && image->vk.external_handle_types)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   image->bptc_shadow_memlayout =
      image->vk.image_type == VK_IMAGE_TYPE_3D ? PVR_MEMLAYOUT_3DTWIDDLED
                                               : PVR_MEMLAYOUT_TWIDDLED;

   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      VkResult res = pvr_pick_modifier(device,
                                       pCreateInfo,
                                       image->vk.format,
                                       &image->vk.drm_format_mod);
      if (res != VK_SUCCESS)
         return res;
   }

   pvr_image_init_memlayout(device, pCreateInfo, image);
   pvr_image_init_physical_extent(image, pCreateInfo, stride_align);
   if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
       image->vk.drm_format_mod != DRM_FORMAT_MOD_LINEAR &&
       pvr_volcanic_fbcdc_modifier_info(image->vk.drm_format_mod, NULL, NULL) &&
       image->plane_count > 0U) {
      if (!pvr_volcanic_fbcdc_setup_external_image(
             device,
             image,
             image->vk.drm_format_mod,
             image->planes[0].physical_extent.width)) {
         return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
      }
   }
   pvr_image_setup_mip_levels(image);

   return VK_SUCCESS;
}

static VkResult pvr_alloc_bptc_shadow(struct pvr_device *device,
                                      struct pvr_image *image)
{
   /* CPU writes the decoded texels, so bypass the non-coherent GPU cache. */
   VkResult result = pvr_bo_alloc(device,
                                  device->heaps.general_heap,
                                  image->bptc_shadow_plane.size,
                                  image->alignment,
                                  PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                                     PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                                  &image->bptc_shadow_bo);
   if (result == VK_SUCCESS)
      list_inithead(&image->bptc_shadow_bo->link);
   return result;
}

/* Matching aliases must see each other's uploads. Compare the blocks' backing
 * store, not the per-image virtual address. The caller holds rs_mtx.
 */
static struct pvr_bo *pvr_find_bptc_alias(struct pvr_device *device,
                                          const struct pvr_image *image)
{
   list_for_each_entry (struct pvr_image, other,
                        &device->volcanic.bptc_aliases, bptc_alias_link) {
      if (other->vma->bo == image->vma->bo &&
          other->vma->bo_offset == image->vma->bo_offset &&
          other->memlayout == image->memlayout &&
          other->vk.image_type == image->vk.image_type &&
          vk_format_srgb_to_linear(other->vk.format) ==
             vk_format_srgb_to_linear(image->vk.format) &&
          other->vk.extent.width == image->vk.extent.width &&
          other->vk.extent.height == image->vk.extent.height &&
          other->vk.extent.depth == image->vk.extent.depth &&
          other->vk.mip_levels == image->vk.mip_levels &&
          other->vk.array_layers == image->vk.array_layers)
         return other->bptc_shadow_bo;
   }
   return NULL;
}

static VkResult pvr_bind_bptc_shadow(struct pvr_device *device,
                                     struct pvr_image *image)
{
   if (!(image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT))
      return pvr_alloc_bptc_shadow(device, image);

   struct pvr_bo *unused = NULL;
   simple_mtx_lock(&device->rs_mtx);
   struct pvr_bo *alias = pvr_find_bptc_alias(device, image);
   if (!alias) {
      /* Allocate outside the lock, then recheck for a concurrent bind. */
      simple_mtx_unlock(&device->rs_mtx);
      VkResult result = pvr_alloc_bptc_shadow(device, image);
      if (result != VK_SUCCESS)
         return result;
      simple_mtx_lock(&device->rs_mtx);
      alias = pvr_find_bptc_alias(device, image);
   }
   if (alias) {
      unused = image->bptc_shadow_bo;
      p_atomic_inc(&alias->ref_count);
      image->bptc_shadow_bo = alias;
   }
   list_add(&image->bptc_alias_link, &device->volcanic.bptc_aliases);
   simple_mtx_unlock(&device->rs_mtx);
   pvr_bo_free(device, unused);
   return VK_SUCCESS;
}

void pvr_image_fini(struct pvr_device *device, struct pvr_image *image)
{
   pvr_volcanic_fbcdc_unbind_image(device, image);

   struct pvr_bo *shadow = image->bptc_shadow_bo;
   if (shadow) {
      const bool defer = p_atomic_read(&device->volcanic_unquiesced_loss) ||
                         vk_device_is_lost_no_report(&device->vk);
      if (defer || (image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT)) {
         simple_mtx_lock(&device->rs_mtx);
         if (image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT)
            list_del(&image->bptc_alias_link);
         /* Like the app VMA, keep a possibly in-flight BO until teardown. */
         if (defer && list_is_empty(&shadow->link)) {
            p_atomic_inc(&shadow->ref_count);
            list_addtail(&shadow->link, &device->volcanic_deferred_bos);
         }
         simple_mtx_unlock(&device->rs_mtx);
      }
      pvr_bo_free(device, shadow);
   }

   if (image->vma)
      pvr_unbind_memory(device, image->vma);
}

/* clang-format off */
/* Consider a 4 page buffer object.
 *   _________________________________________
 *  |         |          |         |          |
 *  |_________|__________|_________|__________|
 *                  |
 *                  \__ offset (0.5 page size)
 *
 *                  |___size(2 pages)____|
 *
 *            |__VMA size required (3 pages)__|
 *
 *                  |
 *                  \__ returned dev_addr = vma + offset % page_size
 *
 *   VMA size = align(size + offset % page_size, page_size);
 *
 *   Note: the above handling is currently divided between generic
 *   driver code and winsys layer. Given are the details of how this is
 *   being handled.
 *   * As winsys vma allocation interface does not have offset information,
 *     it can not calculate the extra size needed to adjust for the unaligned
 *     offset. So generic code is responsible for allocating a VMA that has
 *     extra space to deal with the above scenario.
 *   * Remaining work of mapping the vma to bo is done by vma_map interface,
 *     as it contains offset information, we don't need to do any adjustments
 *     in the generic code for this part.
 *
 *  TODO: Look into merging heap_alloc and vma_map into single interface.
 */
/* clang-format on */

VkResult pvr_BindImageMemory2(VkDevice _device,
                              uint32_t bindInfoCount,
                              const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult first_error = VK_SUCCESS;

   /* VK_KHR_maintenance6: attempt every bind without rolling back earlier
    * successful binds, report per-entry VkBindMemoryStatus when chained, and
    * return the first error if any bind failed. */
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);
      const VkBindMemoryStatus *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS);
      VkDeviceSize offset = pBindInfos[i].memoryOffset;
      VkResult result = VK_SUCCESS;

#ifdef VK_USE_PLATFORM_ANDROID_KHR
      result = pvr_android_bind_image_memory(device,
                                             image,
                                             &pBindInfos[i],
                                             &mem,
                                             &offset);
#endif
#if PVR_USE_WSI_PLATFORM
      if (result == VK_SUCCESS && !mem) {
         const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
            vk_find_struct_const(pBindInfos[i].pNext,
                                 BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

         if (swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE) {
            VkDeviceMemory _swapchain_memory =
               wsi_common_get_memory(swapchain_info->swapchain,
                                     swapchain_info->imageIndex);
            VK_FROM_HANDLE(pvr_device_memory, swapchain_memory, _swapchain_memory);

            mem = swapchain_memory;
            offset = 0;
         }
      }
#endif

      if (result == VK_SUCCESS) {
         result = pvr_bind_memory(device,
                                  mem,
                                  offset,
                                  image->total_size,
                                  image->alignment,
                                  &image->vma,
                                  &image->dev_addr);
         if (result == VK_SUCCESS) {
            if (image->has_bptc_shadow)
               result = pvr_bind_bptc_shadow(device, image);
            else if (image->fbcdc.requested)
               result = pvr_volcanic_fbcdc_bind_image(device, image, mem, offset);

            if (result != VK_SUCCESS) {
               pvr_unbind_memory(device, image->vma);
               image->vma = NULL;
               image->dev_addr = PVR_DEV_ADDR_INVALID;
            }
         }
      }
      if (status && status->pResult)
         *status->pResult = result;
      if (result != VK_SUCCESS && first_error == VK_SUCCESS)
         first_error = result;
   }

   return first_error;
}

void pvr_get_plane_subresource_layout(const struct pvr_image_plane *plane,
                                      uint32_t mip_level_idx,
                                      uint32_t array_layer,
                                      VkSubresourceLayout *layout)
{
   const struct pvr_mip_level *mip_level = &plane->mip_levels[mip_level_idx];

   layout->offset =
      plane->offset + array_layer * plane->layer_size + mip_level->offset;
   layout->rowPitch = mip_level->pitch;
   layout->depthPitch = mip_level->pitch * mip_level->height_pitch;
   layout->arrayPitch = plane->layer_size;
   layout->size = mip_level->size;
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout)
{
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, subresource->aspectMask);

   pvr_get_plane_subresource_layout(plane,
                                    subresource->mipLevel,
                                    subresource->arrayLayer,
                                    layout);
}

void pvr_GetImageSubresourceLayout2(VkDevice device,
                                    VkImage _image,
                                    const VkImageSubresource2 *pSubresource,
                                    VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_image, image, _image);

   pvr_get_image_subresource_layout(image,
                                    &pSubresource->imageSubresource,
                                    &pLayout->subresourceLayout);
}

void pvr_GetDeviceImageSubresourceLayout(
   VkDevice _device,
   const VkDeviceImageSubresourceInfo *pInfo,
   VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image image = { 0 };

   vk_image_init(&device->vk, &image.vk, pInfo->pCreateInfo);
   if (pvr_image_init(device, pInfo->pCreateInfo, &image) == VK_SUCCESS) {
      pvr_GetImageSubresourceLayout2(_device,
                                     pvr_image_to_handle(&image),
                                     pInfo->pSubresource,
                                     pLayout);
   } else {
      pLayout->subresourceLayout = (VkSubresourceLayout){ 0 };
   }

   pvr_image_fini(device, &image);
   vk_image_finish(&image.vk);
}
