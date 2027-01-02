/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_IMAGE_H
#define PVR_IMAGE_H

#include <stdint.h>

#include "util/list.h"
#include "vk_format.h"
#include "vk_image.h"

#include "pvr_common.h"
#include "pvr_types.h"
#include "volcanic/pvr_volcanic_fbcdc.h"

struct pvr_device;
struct pvr_device_info;

struct pvr_mip_level {
   /* Offset of the mip level in bytes */
   uint32_t offset;

   /* Aligned mip level size in bytes */
   uint32_t size;

   /* Aligned row length in bytes */
   uint32_t pitch;

   /* Aligned height in bytes */
   uint32_t height_pitch;
};

struct pvr_image_plane {
   /* Derived and other state */
   VkExtent3D physical_extent;

   VkDeviceSize layer_size;
   VkDeviceSize size;
   VkDeviceSize offset;

   VkDeviceSize explicit_offset;
   VkDeviceSize explicit_array_pitch;
   bool has_explicit_layout;

   struct pvr_mip_level mip_levels[14];
};

struct pvr_image {
   struct vk_image vk;

   /* vma this image is bound to */
   struct pvr_winsys_vma *vma;

   /* Device address the image is mapped to in device virtual address space */
   pvr_dev_addr_t dev_addr;

   enum pvr_memlayout memlayout;

   VkDeviceSize alignment;
   VkDeviceSize total_size;

   uint8_t plane_count;
   struct pvr_image_plane planes[PVR_MAX_PLANE_COUNT];

   /* Volcanic decodes BPTC (BC6H/BC7) blocks into a twiddled shadow plane so
    * hardware without TPU BPTC (and linear/edge-case blocks) samples exact
    * uncompressed texels (and preserves sRGB via IMAGE_WORD1) while planes[0]
    * keeps raw blocks for buffer/image copies. Only the blocks are part of
    * total_size. The shadow BO is acquired at bind, shared by matching aliases.
    */
   bool has_bptc_shadow;
   enum pvr_memlayout bptc_shadow_memlayout;
   struct pvr_image_plane bptc_shadow_plane;
   struct pvr_bo *bptc_shadow_bo;
   struct list_head bptc_alias_link;

   struct pvr_volcanic_fbcdc_image fbcdc;
};

/* Gets the first plane and asserts we only have one plane. For use in areas
 * where we never want to deal with multiplanar images.
 */
static inline struct pvr_image_plane *pvr_single_plane(struct pvr_image *image)
{
   assert(image->plane_count == 1);
   return &image->planes[0];
}

static inline const struct pvr_image_plane *
pvr_single_plane_const(const struct pvr_image *image)
{
   assert(image->plane_count == 1);
   return &image->planes[0];
}

/* The format of a plane's texels, which only differs from the format's own
 * planes for depth/stencil images stored as separate planes.
 */
static inline VkFormat pvr_image_get_plane_format(const struct pvr_image *image,
                                                  uint8_t plane)
{
   if (image->fbcdc.split_ds)
      return plane ? VK_FORMAT_S8_UINT : VK_FORMAT_D32_SFLOAT;

   return vk_format_get_plane_format(image->vk.format, plane);
}

/* Split depth/stencil images still count as a single plane for the API. */
static inline uint8_t pvr_image_storage_plane_count(const struct pvr_image *image)
{
   return image->plane_count + (image->fbcdc.split_ds ? 1U : 0U);
}

static inline struct pvr_image_plane *
pvr_plane_from_aspect(struct pvr_image *image, VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_COLOR_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT:
   case VK_IMAGE_ASPECT_STENCIL_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return pvr_single_plane(image);
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT:
      return &image->planes[0];
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return &image->planes[1];
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return &image->planes[2];
   default:
      UNREACHABLE("invalid image aspect");
   }
}

static inline const struct pvr_image_plane *
pvr_plane_from_aspect_const(const struct pvr_image *image,
                            VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_COLOR_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT:
   case VK_IMAGE_ASPECT_STENCIL_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return pvr_single_plane_const(image);
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT:
      return &image->planes[0];
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return &image->planes[1];
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return &image->planes[2];
   default:
      UNREACHABLE("invalid image aspect");
   }
}

struct pvr_image_view {
   struct vk_image_view vk;

   /* Prepacked Texture Image dword 0 and 1. It will be copied to the
    * descriptor info during pvr_UpdateDescriptorSets().
    *
    * We create separate texture states for sampling, storage and input
    * attachment cases.
    */
   struct pvr_image_descriptor image_state[PVR_TEXTURE_STATE_MAX_ENUM];

   /* Prepacked Sampler Words with YCbCr plane addresses */
   uint64_t sampler_words[ROGUE_NUM_TEXSTATE_SAMPLER_WORDS];

   /* Cached non-shadow sampled byte range and border bank for fast descriptor updates. */
   uint64_t sampled_range_addr;
   uint64_t sampled_range_size;
   bool sampled_range_valid;
   uint8_t sampled_border_bank;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_image_view,
                               vk.base,
                               VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)

static inline const struct pvr_image *
vk_to_pvr_image(const struct vk_image *image)
{
   return container_of(image, const struct pvr_image, vk);
}

static inline const struct pvr_image *
pvr_image_view_get_image(const struct pvr_image_view *const iview)
{
   return vk_to_pvr_image(iview->vk.image);
}

void pvr_get_plane_subresource_layout(const struct pvr_image_plane *plane,
                                      uint32_t mip_level,
                                      uint32_t array_layer,
                                      VkSubresourceLayout *layout);
void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout);

VkResult pvr_image_init(struct pvr_device *device,
                        const VkImageCreateInfo *pCreateInfo,
                        struct pvr_image *image);
void pvr_image_fini(struct pvr_device *device, struct pvr_image *image);

unsigned pvr_get_pbe_stride_align(const struct pvr_device_info *dev_info);
unsigned pvr_get_image_stride_align(const struct pvr_device_info *dev_info,
                                    VkFormat format);
void pvr_image_setup_mip_levels(struct pvr_image *image);
VkResult pvr_validate_explicit_linear_layout(
   const struct pvr_device *device,
   VkFormat format,
   VkExtent3D extent,
   uint32_t layers,
   int64_t fd_size,
   bool is_external,
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *mod);

#endif /* PVR_IMAGE_H */
