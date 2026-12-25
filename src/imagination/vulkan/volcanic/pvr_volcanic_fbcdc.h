/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_VOLCANIC_FBCDC_H
#define PVR_VOLCANIC_FBCDC_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_types.h"
#include "util/bitset.h"
#include "util/simple_mtx.h"

#define PVR_VOLCANIC_FBCDC_I2I_PIPE_CAP 22U
#define PVR_VOLCANIC_FBCDC_MAX_PAGES 8U

struct pvr_bo;
struct pvr_device;
struct pvr_device_memory;
struct pvr_image;
struct pvr_winsys_heap;
struct pvr_volcanic_pbe_info;

struct pvr_volcanic_fbcdc_pool {
   struct pvr_winsys_heap *heap;
   uint32_t max_slots;
   uint32_t slots_per_page;
   uint32_t page_size;
   uint32_t next_hint;
   struct pvr_bo *pages[PVR_VOLCANIC_FBCDC_MAX_PAGES];
   BITSET_DECLARE(used, VOLCANIC_FBCDC_DEFAULT_MAX_SLOTS);
};

struct pvr_volcanic_fbcdc_table {
   simple_mtx_t mtx;
   struct pvr_volcanic_fbcdc_pool default_pool;
   struct pvr_volcanic_fbcdc_pool large_pool;
   VkPipelineLayout raw_copy_pl;
   VkPipeline raw_copy_pipe;
};

struct pvr_volcanic_fbcdc_image {
   bool requested;
   bool bound;
   bool is_external;
   bool is_large;
   bool twiddled;
   bool packed_8x8;
   bool lossy;
   /* D32_SFLOAT_S8_UINT stored as two independent FBCDC planes inside the
    * single backing allocation: D32_SFLOAT (F32, 8x8) in planes[0] and
    * S8_UINT (U8, 16x16) in planes[1].
    */
   bool split_ds;
   uint8_t tile_shape; /* VOLCANIC_FBCDC_TILE_SHAPE_*: 1=8x8, 2=16x4, 3=32x2 */
   uint8_t pixfmt;
   uint8_t swizzle;
   uint8_t msaa;
   uint32_t slot_index;
   uint32_t header_size;
   uint64_t data_bytes;
   pvr_dev_addr_t encoded_addr;
   struct {
      bool is_large;
      bool packed_8x8;
      uint8_t pixfmt;
      uint8_t swizzle;
      uint32_t slot_index;
      uint32_t header_size;
      uint64_t data_bytes;
      pvr_dev_addr_t encoded_addr;
   } stencil;
};

struct pvr_volcanic_fbcdc_desc_info {
   uint64_t data_addr;
   uint8_t pixfmt;
   uint8_t swizzle;
   bool lossy;
   uint8_t decorr_mode;
   bool twiddled;
   uint8_t tile_shape;
   uint8_t msaa;
   bool packed_8x8;
   uint64_t clear_color;
};

uint64_t pvr_volcanic_fbcdc_encode_vaddr(uint32_t slot_index, bool is_large);
uint64_t pvr_volcanic_fbcdc_inval_mask(uint32_t slot_index, bool is_large);
int pvr_volcanic_fbcdc_pixfmt_from_tag(uint32_t tag_fmt);
int pvr_volcanic_fbcdc_swizzle_from_vk(VkFormat vk_format);
bool pvr_volcanic_fbcdc_tile_dims(uint32_t tile_shape,
                                  bool twiddled,
                                  uint32_t bpp_bits,
                                  uint32_t *tw_out,
                                  uint32_t *th_out,
                                  uint32_t *tslices_out);
bool pvr_volcanic_fbcdc_needs_clear_draw(
   const struct pvr_volcanic_fbcdc_image *fbcdc,
   VkExtent3D extent,
   VkRect2D area);
void pvr_volcanic_fbcdc_adjust_pbe_clip(
   const struct pvr_volcanic_fbcdc_image *fbcdc,
   VkExtent3D extent,
   bool load,
   struct pvr_volcanic_pbe_info *pbe);
uint32_t pvr_volcanic_fbcdc_calc_header_size(uint64_t data_bytes);
void pvr_volcanic_fbcdc_build_desc(
   const struct pvr_volcanic_fbcdc_desc_info *info,
   uint32_t desc_out[static 4]);
bool pvr_volcanic_fbcdc_modifier_info(uint64_t modifier,
                                      uint32_t *tile_shape_out,
                                      bool *lossy_out);
bool pvr_volcanic_fbcdc_format_info(VkFormat vk_format,
                                    uint8_t *pixfmt_out,
                                    uint8_t *swizzle_out);
bool pvr_volcanic_fbcdc_gpu_transfer_info(VkFormat vk_format,
                                          uint32_t *mode_out,
                                          uint32_t *bpp_out);
bool pvr_volcanic_fbcdc_supports_gpu_transfer(VkFormat vk_format);
bool pvr_volcanic_fbcdc_raw_copy_bytes(
   const struct pvr_volcanic_fbcdc_image *src,
   const struct pvr_volcanic_fbcdc_image *dst,
   uint64_t *copy_bytes_out);
bool pvr_volcanic_fbcdc_stencil_raw_copy_bytes(
   const struct pvr_volcanic_fbcdc_image *src,
   const struct pvr_volcanic_fbcdc_image *dst,
   uint64_t *copy_bytes_out);
bool pvr_volcanic_fbcdc_raw_copy_cache_get(struct pvr_device *device,
                                           VkPipelineLayout **pl_out,
                                           VkPipeline **pipe_out);
bool pvr_volcanic_fbcdc_is_enabled(const struct pvr_device *device);

VkResult pvr_volcanic_fbcdc_table_init(struct pvr_device *device);
void pvr_volcanic_fbcdc_table_finish(struct pvr_device *device,
                                     bool unquiesced);

bool pvr_volcanic_fbcdc_setup_internal_image(const struct pvr_device *device,
                                             struct pvr_image *image,
                                             const VkImageCreateInfo *pCreateInfo);
bool pvr_volcanic_fbcdc_setup_external_image(const struct pvr_device *device,
                                             struct pvr_image *image,
                                             uint64_t drm_modifier,
                                             uint32_t stride_pixels);
void pvr_volcanic_fbcdc_update_image_geometry(struct pvr_image *image);

VkResult pvr_volcanic_fbcdc_bind_image(struct pvr_device *device,
                                       struct pvr_image *image,
                                       struct pvr_device_memory *mem,
                                       VkDeviceSize offset);
void pvr_volcanic_fbcdc_unbind_image(struct pvr_device *device,
                                     struct pvr_image *image);

#endif /* PVR_VOLCANIC_FBCDC_H */
