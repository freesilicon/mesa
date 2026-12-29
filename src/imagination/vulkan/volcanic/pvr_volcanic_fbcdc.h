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
#include "util/list.h"
#include "util/simple_mtx.h"

#define PVR_VOLCANIC_FBCDC_I2I_PIPE_CAP 40U
/* Transfer modes from here on copy integers, one mode for each layout of the
 * channels. See pvr_volcanic_fbcdc_int_view().
 */
#define PVR_VOLCANIC_FBCDC_INT_MODE_BASE 16U
#define PVR_VOLCANIC_FBCDC_INT_MODE_COUNT 10U
/* Signed and unsigned views of each layout, but there is no signed RGB10A2. */
#define PVR_VOLCANIC_FBCDC_INT_VIEW_COUNT \
   (2U * PVR_VOLCANIC_FBCDC_INT_MODE_COUNT - 1U)
#define PVR_VOLCANIC_FBCDC_MAX_PAGES 8U

struct hash_table_u64;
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
   VkPipeline raw_copy_pipe16;

   /* Bound images that may get a storage shadow, by storage_id. Descriptor sets
    * and command buffers refer to them by ID, because a set may still contain
    * the descriptor of an image that is gone. The lock also protects the shadows
    * and is held while copies between an image and its shadow are recorded.
    */
   simple_mtx_t storage_mtx;
   struct hash_table_u64 *storage_images;
   struct list_head storage_image_list;
   uint32_t storage_next_id;
   /* Set for good once there is a descriptor set layout whose storage images can
    * be updated after bind. Command buffers then have to assume that such a set
    * refers to any of the images above, and no more images are added.
    */
   bool has_storage_uab_layout;
   /* Incremented whenever an image moves, see home_since below. */
   uint32_t storage_home_gen;
   /* A bit for storage_id % 64 of each image that has ever moved. */
   uint64_t storage_moved_ids;
   /* The fbcdc_home_gen of the last command buffer that was submitted, which
    * tells where the contents of all images are. Written with storage_submit_mtx
    * held.
    */
   uint32_t storage_submitted_gen;
   /* Whether shaders may have used images that aren't tracked, and whether such
    * descriptors may refer to a shadow.
    */
   bool storage_unknown_images;
   bool storage_unknown_shadows;

   /* Only one queue at a time can use the images while copies to or from shadows
    * are in flight, since the application doesn't know about them. Submissions
    * that have copies, or that find another queue in the mask, hold the lock. It
    * is taken before any queue's volcanic_tess_submit_mtx.
    */
   simple_mtx_t storage_submit_mtx;
   uint32_t storage_active_queues; /* Written with the lock held. */
};

struct pvr_volcanic_fbcdc_image {
   bool requested;
   bool bound;
   bool is_external;
   bool is_large;
   bool twiddled;
   bool packed_8x8;
   bool lossy;
   /* Pixels in the smallest area that a render target store can write without
    * damaging its neighbors, 0 if there is no such limit.
    */
   uint8_t store_w;
   uint8_t store_h;
   /* Tile-aligned surface size used by FBCDC stores. Equal to 0 when the
    * image extent is already aligned. PBE clip, ISP and TPU keep the exact
    * image extent; only the compressed backing and store rectangle grow to
    * cover a trailing partial tile.
    */
   uint16_t pad_w;
   uint16_t pad_h;
   /* D32_SFLOAT_S8_UINT stored as two independent FBCDC planes inside the
    * single backing allocation: D32_SFLOAT (F32, 8x8) in planes[0] and
    * S8_UINT (U8, 16x16) in planes[1].
    */
   bool split_ds;
   /* Color image with STORAGE usage. The hardware can't write compressed tiles
    * from shaders, so storage descriptors point to an uncompressed twiddled
    * shadow, which is allocated when the first one is written. See
    * pvr_volcanic_fbcdc_storage.c for how the two are kept coherent.
    */
   bool storage;
   uint32_t storage_id; /* 0 unless bound */
   struct list_head storage_link;
   /* There has been a storage descriptor. Until then, copies that were recorded
    * just in case are skipped. Protected by storage_mtx.
    */
   bool storage_used;
   struct pvr_image *storage_shadow;
   struct pvr_bo *storage_shadow_bo;
   /* Views of the shadow, to render to it. Protected by storage_mtx. */
   struct list_head storage_views;
   /* In a shadow, the image that it belongs to. */
   struct pvr_image *shadow_of;
   /* Recorded copies, and renders to the compressed image. Protected by
    * storage_mtx.
    */
   uint32_t storage_copies;
   uint32_t storage_renders;
   uint32_t storage_exports;
   /* Command buffers with home_since <= fbcdc_home_gen < home_until keep the
    * contents in the shadow, and others in the compressed image. home_since is 0
    * until the image moves. Each is only set once, to a generation that no
    * command buffer has yet.
    */
   uint32_t home_since;
   uint32_t home_until;
   /* Other resources have used the same memory. */
   bool storage_aliased;
   /* While moved, whether the compressed backing matches the shadow at the end
    * of the last submitted command buffer touching this image. Protected by
    * storage_mtx.
    */
   bool moved_compressed_valid;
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
void pvr_volcanic_fbcdc_packed_block_dims(uint32_t bpp_bits,
                                          uint32_t *w_out,
                                          uint32_t *h_out);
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
bool pvr_volcanic_fbcdc_int_view(VkFormat vk_format,
                                 VkFormat *view_format_out,
                                 uint32_t *mode_out);
bool pvr_volcanic_fbcdc_raw_copy_bytes(
   const struct pvr_volcanic_fbcdc_image *src,
   const struct pvr_volcanic_fbcdc_image *dst,
   uint64_t *copy_bytes_out);
bool pvr_volcanic_fbcdc_stencil_raw_copy_bytes(
   const struct pvr_volcanic_fbcdc_image *src,
   const struct pvr_volcanic_fbcdc_image *dst,
   uint64_t *copy_bytes_out);
bool pvr_volcanic_fbcdc_raw_copy_cache_get(struct pvr_device *device,
                                           bool wide_morton,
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

void pvr_volcanic_fbcdc_note_storage_uab_layout(struct pvr_device *device);
VkResult
pvr_volcanic_fbcdc_ensure_storage_shadow_locked(struct pvr_device *device,
                                                struct pvr_image *image);
VkResult pvr_volcanic_fbcdc_ensure_storage_shadow(struct pvr_device *device,
                                                  struct pvr_image *image);
struct pvr_image *
pvr_volcanic_fbcdc_storage_image_locked(const struct pvr_device *device,
                                        uint32_t id);

#endif /* PVR_VOLCANIC_FBCDC_H */
