/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * Volcanic queue-ordered UMA coherent transfers: copies, clears, fills and
 * blits are recorded on a PVR_SUB_CMD_TYPE_TRANSFER sub-command and executed
 * on the CPU at queue-submit time (see pvr_volcanic_queue.c), after waiting
 * for prior GPU work. All Volcanic 1D/2D optimal images are linear, so every
 * image transfer reduces to exact linear row copies via the image plane
 * layouts. Optimal 3D images use twiddled block addresses.
 */

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "pvr_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_private.h"
#include "util/format/u_format_bptc.h"
#include "util/half_float.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/texcompress_etc.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_format.h"
#include "vk_log.h"

/* ------------------------------------------------------------------ */
/* Record helpers                                                      */
/* ------------------------------------------------------------------ */

static struct pvr_volcanic_transfer_op *
pvr_volcanic_transfer_op_begin(struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                            PVR_SUB_CMD_TYPE_TRANSFER);
   if (!sub_cmd)
      return NULL;
   struct pvr_volcanic_transfer_op *op =
      util_dynarray_grow_zero(&sub_cmd->transfer_ops,
                              struct pvr_volcanic_transfer_op,
                              1);
   if (!op) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }
   return op;
}

/* ------------------------------------------------------------------ */
/* Command entrypoints                                                 */
/* ------------------------------------------------------------------ */

void pvr_volcanic_record_copy_buffer_region(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkBuffer srcBuffer,
   VkBuffer dstBuffer,
   const VkBufferCopy2 *region)
{
   if (!region)
      return;
   struct pvr_volcanic_transfer_op *op =
      pvr_volcanic_transfer_op_begin(cmd_buffer);
   if (!op)
      return;
   op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER;
   op->src_buffer = srcBuffer;
   op->dst_buffer = dstBuffer;
   op->buffer_region = *region;
}

void pvr_volcanic_record_copy_buffer(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                     const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   if (!pCopyBufferInfo || pCopyBufferInfo->regionCount == 0U)
      return;
   for (uint32_t i = 0U; i < pCopyBufferInfo->regionCount; i++) {
      pvr_volcanic_record_copy_buffer_region(cmd_buffer,
                                             pCopyBufferInfo->srcBuffer,
                                             pCopyBufferInfo->dstBuffer,
                                             &pCopyBufferInfo->pRegions[i]);
   }
}

void pvr_volcanic_record_copy_image_region(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkImage srcImage,
   VkImage dstImage,
   const VkImageCopy2 *region)
{
   if (!region)
      return;
   struct pvr_volcanic_transfer_op *op =
      pvr_volcanic_transfer_op_begin(cmd_buffer);
   if (!op)
      return;
   op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE;
   op->src_image = srcImage;
   op->dst_image = dstImage;
   op->image_region = *region;
}

void pvr_volcanic_record_copy_buffer_to_image_region(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkBuffer srcBuffer,
   VkImage dstImage,
   const VkBufferImageCopy2 *region)
{
   if (!region)
      return;
   struct pvr_volcanic_transfer_op *op =
      pvr_volcanic_transfer_op_begin(cmd_buffer);
   if (!op)
      return;
   op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE;
   op->src_buffer = srcBuffer;
   op->dst_image = dstImage;
   op->buffer_image_region = *region;
}

void pvr_volcanic_record_copy_image_to_buffer_region(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkImage srcImage,
   VkBuffer dstBuffer,
   const VkBufferImageCopy2 *region)
{
   if (!region)
      return;
   struct pvr_volcanic_transfer_op *op =
      pvr_volcanic_transfer_op_begin(cmd_buffer);
   if (!op)
      return;
   op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER;
   op->src_image = srcImage;
   op->dst_buffer = dstBuffer;
   op->buffer_image_region = *region;
}

void PVR_PER_ARCH(CmdClearColorImage)(VkCommandBuffer commandBuffer,
                                       VkImage image,
                                       VkImageLayout imageLayout,
                                       const VkClearColorValue *pClearColor,
                                       uint32_t rangeCount,
                                       const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   (void)imageLayout;
   if (!image || !pClearColor || rangeCount == 0U)
      return;
   for (uint32_t i = 0U; i < rangeCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE;
      op->dst_image = image;
      op->clear_color = *pClearColor;
      op->clear_range = pRanges[i];
   }
}

void PVR_PER_ARCH(CmdClearDepthStencilImage)(
   VkCommandBuffer commandBuffer,
   VkImage image,
   VkImageLayout imageLayout,
   const VkClearDepthStencilValue *pDepthStencil,
   uint32_t rangeCount,
   const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   (void)imageLayout;
   if (!image || !pDepthStencil || rangeCount == 0U)
      return;
   for (uint32_t i = 0U; i < rangeCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_CLEAR_DEPTH_STENCIL_IMAGE;
      op->dst_image = image;
      op->clear_ds = *pDepthStencil;
      op->clear_range = pRanges[i];
   }
}

void pvr_volcanic_record_fill_buffer(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                     VkBuffer dstBuffer,
                                     VkDeviceSize dstOffset,
                                     VkDeviceSize fillSize,
                                     uint32_t data)
{
   VK_FROM_HANDLE(pvr_buffer, dst, dstBuffer);
   if (!dst)
      return;
   VkDeviceSize size = vk_buffer_range(&dst->vk, dstOffset, fillSize);
   size &= ~3ULL;
   if (size == 0U)
      return;
   struct pvr_volcanic_transfer_op *op = pvr_volcanic_transfer_op_begin(cmd_buffer);
   if (!op)
      return;
   op->kind = PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER;
   op->dst_buffer = dstBuffer;
   op->fill_offset = dstOffset;
   op->fill_size = size;
   op->fill_data = data;
}

void pvr_volcanic_record_update_buffer(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkBuffer dstBuffer,
   VkDeviceSize dstOffset,
   VkDeviceSize dataSize,
   const void *pData)
{
   if (!pData || dataSize == 0U)
      return;
   struct pvr_volcanic_transfer_op *op = pvr_volcanic_transfer_op_begin(cmd_buffer);
   if (!op)
      return;
   op->kind = PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER;
   op->dst_buffer = dstBuffer;
   op->update_offset = dstOffset;
   op->update_size = (uint32_t)dataSize;
   op->update_data = vk_alloc(&cmd_buffer->vk.pool->alloc, dataSize, 4,
                              VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!op->update_data) {
      cmd_buffer->status = VK_ERROR_OUT_OF_HOST_MEMORY;
      return;
   }
   memcpy(op->update_data, pData, dataSize);
}

void PVR_PER_ARCH(CmdBlitImage2)(VkCommandBuffer commandBuffer,
                                 const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pBlitImageInfo || pBlitImageInfo->regionCount == 0U)
      return;
   for (uint32_t i = 0U; i < pBlitImageInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE;
      op->src_image = pBlitImageInfo->srcImage;
      op->dst_image = pBlitImageInfo->dstImage;
      op->blit_region = pBlitImageInfo->pRegions[i];
      op->blit_filter = pBlitImageInfo->filter;
   }
}

/* ------------------------------------------------------------------ */
/* Execution                                                           */
/* ------------------------------------------------------------------ */

struct transfer_map {
   struct pvr_winsys_bo *bo;
   struct pvr_image *image;
   uint8_t *data;
   VkDeviceSize size;
};

static VkResult transfer_map(const struct pvr_winsys_ops *ops,
                             VkBuffer buffer_handle,
                             VkImage image_handle,
                             bool write,
                             struct transfer_map *map)
{
   VK_FROM_HANDLE(pvr_buffer, buffer, buffer_handle);
   VK_FROM_HANDLE(pvr_image, image, image_handle);
   if (!image && !buffer)
      return VK_SUCCESS;

   struct pvr_winsys_vma *vma = image ? image->vma : buffer->vma;
   if (!vma || !vma->bo || vma->bo->size > SIZE_MAX ||
       vma->bo_offset > vma->bo->size)
      return VK_ERROR_MEMORY_MAP_FAILED;

   struct pvr_winsys_bo *bo = vma->bo;
   VkResult result = ops->buffer_map(bo, NULL);
   if (result != VK_SUCCESS)
      return result;

   if (ops->buffer_cpu_sync) {
      result = ops->buffer_cpu_sync(bo, true, !write, write);
      if (result != VK_SUCCESS) {
         ops->buffer_unmap(bo, false);
         return result;
      }
   }

   map->bo = bo;
   map->image = image;
   map->data = (uint8_t *)bo->map + vma->bo_offset;
   map->size = MIN2(bo->size - vma->bo_offset,
                    image ? image->total_size : buffer->vk.size);
   return VK_SUCCESS;
}

static VkResult transfer_unmap(const struct transfer_map *map, bool write)
{
   if (!map->bo)
      return VK_SUCCESS;

   const struct pvr_winsys_ops *ops = map->bo->ws->ops;
   VkResult sync = VK_SUCCESS;
   if (ops->buffer_cpu_sync)
      sync = ops->buffer_cpu_sync(map->bo, false, !write, write);

   VkResult result = ops->buffer_unmap(map->bo, false);
#if defined(__aarch64__)
   if (write)
      __asm__ volatile("dsb ish" ::: "memory");
#endif
   return sync != VK_SUCCESS ? sync : result;
}

static bool range_fits(uint64_t offset, uint64_t length, uint64_t size)
{
   return offset <= size && length <= size - offset;
}

/* Both VK_REMAINING_* sentinels are UINT32_MAX. */
static uint32_t bounded_count(uint32_t base, uint32_t count, uint32_t total)
{
   return base < total ? MIN2(count, total - base) : 0;
}

static uint32_t block_count(uint32_t texels, uint32_t block)
{
   return DIV_ROUND_UP((uint64_t)texels, block);
}

/* Coordinates and extents are in format blocks. The whole addressed mip,
 * including the last selected layer, is checked before forming pointers.
 */
struct transfer_surface {
   uint8_t *base;
   VkExtent3D extent;
   VkExtent3D twiddled_extent;
   uint32_t layers;
   unsigned bw, bh, bytes, copy_bytes, component_offset;
   uint64_t row_pitch, depth_pitch, layer_pitch, sample_pitch;
   bool twiddled;
   bool twiddled_3d;
};

static bool image_surface_plane(const struct transfer_map *map,
                                const VkImageSubresourceLayers *sub,
                                const struct pvr_image_plane *plane,
                                enum pvr_memlayout memlayout,
                                uint32_t plane_idx,
                                VkFormat fmt,
                                struct transfer_surface *s)
{
   const struct pvr_image *image = map->image;
   bool packed_ds = image->vk.aspects ==
                    (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
   bool whole_ds = packed_ds && sub->aspectMask == image->vk.aspects;
   if (sub->mipLevel >= image->vk.mip_levels ||
       sub->mipLevel >= ARRAY_SIZE(plane->mip_levels) ||
       !(sub->aspectMask & image->vk.aspects) ||
       (!whole_ds && !util_is_power_of_two_nonzero(sub->aspectMask)))
      return false;

   s->layers = bounded_count(sub->baseArrayLayer,
                             sub->layerCount,
                             image->vk.array_layers);
   if (!s->layers)
      return false;

   if (vk_format_to_pipe_format(fmt) == PIPE_FORMAT_NONE)
      return false;

   s->bw = vk_format_get_blockwidth(fmt);
   s->bh = vk_format_get_blockheight(fmt);
   s->bytes = vk_format_get_blocksize(fmt);
   if (!s->bw || !s->bh || !s->bytes)
      return false;

   s->copy_bytes = s->bytes;
   s->component_offset = 0;
   if (packed_ds && !whole_ds) {
      unsigned depth_bytes =
         util_format_description(vk_format_to_pipe_format(fmt))->channel[0].size /
         8;
      s->component_offset =
         sub->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT ? depth_bytes : 0;
      s->copy_bytes =
         sub->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT ? 1 : depth_bytes;
   }

   s->extent = vk_image_mip_level_extent(&image->vk, sub->mipLevel);
   s->extent.width =
      vk_format_get_plane_width(image->vk.format, plane_idx, s->extent.width);
   s->extent.height =
      vk_format_get_plane_height(image->vk.format, plane_idx, s->extent.height);
   s->extent.width = block_count(s->extent.width, s->bw);
   s->extent.height = block_count(s->extent.height, s->bh);

   VkSubresourceLayout layout;
   pvr_get_plane_subresource_layout(plane,
                                    sub->mipLevel,
                                    sub->baseArrayLayer,
                                    &layout);
   s->row_pitch = layout.rowPitch;
   s->depth_pitch = layout.depthPitch;
   s->layer_pitch = layout.arrayPitch;
   s->sample_pitch = layout.size / image->vk.samples;
   s->twiddled = memlayout == PVR_MEMLAYOUT_TWIDDLED ||
                 memlayout == PVR_MEMLAYOUT_3DTWIDDLED;

   if (!range_fits(layout.offset, layout.size, map->size) ||
       !layout.arrayPitch || layout.size > layout.arrayPitch ||
       s->layers - 1 >
          (map->size - layout.offset - layout.size) / layout.arrayPitch ||
       (uint64_t)s->extent.width * s->bytes > s->row_pitch || !s->row_pitch ||
       s->extent.height > s->depth_pitch / s->row_pitch || !s->depth_pitch ||
       s->extent.depth > s->sample_pitch / s->depth_pitch)
      return false;

   if (s->twiddled) {
      if (memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
         /* 3D twiddling rounds each block dimension up to a power of two and
          * allocates a minimum 4x4x4 cube, including for small mips.
          */
         uint64_t width = MAX2(util_next_power_of_two(s->extent.width), 4);
         uint64_t height = MAX2(util_next_power_of_two(s->extent.height), 4);
         uint64_t depth = MAX2(util_next_power_of_two(s->extent.depth), 4);
         s->twiddled_3d = true;
         s->twiddled_extent = (VkExtent3D){ width, height, depth };
      } else {
         uint64_t width = MAX2(util_next_power_of_two(s->extent.width), 1U);
         uint64_t height = MAX2(util_next_power_of_two(s->extent.height), 1U);
         s->twiddled_3d = false;
         s->twiddled_extent = (VkExtent3D){ width, height, 1U };
      }
      if (s->extent.width > UINT32_MAX / s->bytes ||
          (uint64_t)s->twiddled_extent.width * s->twiddled_extent.height >
             SIZE_MAX / s->bytes ||
          s->twiddled_extent.depth >
             SIZE_MAX / ((uint64_t)s->twiddled_extent.width *
                         s->twiddled_extent.height * s->bytes) ||
          !range_fits(layout.offset,
                      (uint64_t)s->twiddled_extent.width *
                         s->twiddled_extent.height *
                         s->twiddled_extent.depth * s->bytes,
                      map->size) ||
          (uint64_t)s->twiddled_extent.width * s->twiddled_extent.height >
             s->sample_pitch / s->bytes / s->twiddled_extent.depth)
         return false;
   }

   s->base = map->data + layout.offset;
   return true;
}

static bool image_surface(const struct transfer_map *map,
                          const VkImageSubresourceLayers *sub,
                          struct transfer_surface *s)
{
   const struct pvr_image *image = map->image;
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, sub->aspectMask);
   unsigned plane_idx = plane - image->planes;
   VkFormat fmt = vk_format_get_plane_format(image->vk.format, plane_idx);
   return image_surface_plane(map, sub, plane, image->memlayout, plane_idx, fmt, s);
}

/* Same ordering as usclib_twiddle3d when 3D (4x4 slices inside a 4x4x4 cube),
 * or standard PowerVR 2D Morton interleaving (y0, x0, y1, x1, ...) for 2D.
 */
static uint64_t twiddled_block(const struct transfer_surface *s,
                               uint32_t x,
                               uint32_t y,
                               uint32_t z)
{
   if (!s->twiddled_3d) {
      uint64_t index = 0;
      unsigned shift = 0;
      const uint32_t max_dim =
         MAX2(s->twiddled_extent.width, s->twiddled_extent.height);
      for (uint64_t bit = 1; bit < max_dim; bit <<= 1) {
         if (bit < s->twiddled_extent.height)
            index |= (uint64_t)!!(y & bit) << shift++;
         if (bit < s->twiddled_extent.width)
            index |= (uint64_t)!!(x & bit) << shift++;
      }
      return index;
   }

   uint64_t index = (y & 1) | ((x & 1) << 1) | ((y & 2) << 1) | ((x & 2) << 2) |
                    ((z & 3) << 4);
   unsigned shift = 6;
   for (uint64_t bit = 4;
        bit < MAX3(s->twiddled_extent.width,
                   s->twiddled_extent.height,
                   s->twiddled_extent.depth);
        bit <<= 1) {
      if (bit < s->twiddled_extent.height)
         index |= (uint64_t)!!(y & bit) << shift++;
      if (bit < s->twiddled_extent.width)
         index |= (uint64_t)!!(x & bit) << shift++;
      if (bit < s->twiddled_extent.depth)
         index |= (uint64_t)!!(z & bit) << shift++;
   }
   return index;
}

static uint8_t *surface_ptr(const struct transfer_surface *s,
                            uint32_t layer,
                            uint32_t z,
                            uint32_t y,
                            uint32_t x)
{
   uint64_t offset = s->twiddled ? twiddled_block(s, x, y, z) * s->bytes
                                 : z * s->depth_pitch + y * s->row_pitch +
                                      (uint64_t)x * s->bytes;
   return s->base + layer * s->layer_pitch + offset + s->component_offset;
}

static bool copy_origin(const struct transfer_surface *s,
                        VkOffset3D offset,
                        VkExtent3D extent,
                        VkOffset3D *origin)
{
   if (offset.x < 0 || offset.y < 0 || offset.z < 0 || offset.x % s->bw ||
       offset.y % s->bh)
      return false;
   *origin = (VkOffset3D){ offset.x / s->bw, offset.y / s->bh, offset.z };
   return range_fits(origin->x, extent.width, s->extent.width) &&
          range_fits(origin->y, extent.height, s->extent.height) &&
          range_fits(origin->z, extent.depth, s->extent.depth);
}

static void copy_slice(const struct transfer_surface *src,
                       const struct transfer_surface *dst,
                       VkOffset3D so,
                       VkOffset3D doff,
                       uint32_t sl,
                       uint32_t dl,
                       VkExtent3D extent)
{
   const uint32_t step = src->twiddled || dst->twiddled ||
                               src->copy_bytes != src->bytes ||
                               dst->copy_bytes != dst->bytes
                            ? 1
                            : extent.width;
   for (uint32_t y = 0; y < extent.height; y++) {
      for (uint32_t x = 0; x < extent.width; x += step) {
         memcpy(surface_ptr(dst, dl, doff.z, doff.y + y, doff.x + x),
                surface_ptr(src, sl, so.z, so.y + y, so.x + x),
                (size_t)step * src->copy_bytes);
      }
   }
}

static void bptc_decode_block(VkFormat fmt,
                              const uint8_t *blk,
                              uint32_t bw,
                              uint32_t bh,
                              const struct transfer_surface *dst,
                              uint32_t layer,
                              uint32_t z,
                              uint32_t tx,
                              uint32_t ty)
{
   if (fmt == VK_FORMAT_BC7_UNORM_BLOCK || fmt == VK_FORMAT_BC7_SRGB_BLOCK) {
      uint8_t rgba8[4U * 4U * 4U];
      if (fmt == VK_FORMAT_BC7_SRGB_BLOCK)
         util_format_bptc_srgba_unpack_rgba_8unorm(rgba8, 16U, blk, 16U, bw, bh);
      else
         util_format_bptc_rgba_unorm_unpack_rgba_8unorm(rgba8, 16U, blk, 16U, bw, bh);

      for (uint32_t dy = 0; dy < bh; dy++) {
         const uint8_t *row = &rgba8[dy * 16U];
         if (!dst->twiddled) {
            memcpy(surface_ptr(dst, layer, z, ty + dy, tx), row, bw * 4U);
         } else {
            for (uint32_t dx = 0; dx < bw; dx++) {
               memcpy(surface_ptr(dst, layer, z, ty + dy, tx + dx),
                      &row[dx * 4U],
                      4U);
            }
         }
      }
      return;
   }

   float rgbaf[4U * 4U * 4U];
   if (fmt == VK_FORMAT_BC6H_UFLOAT_BLOCK)
      util_format_bptc_rgb_ufloat_unpack_rgba_float(rgbaf, 64U, blk, 16U, bw, bh);
   else
      util_format_bptc_rgb_float_unpack_rgba_float(rgbaf, 64U, blk, 16U, bw, bh);

   uint16_t rgba16[4U * 4U * 4U];
   for (uint32_t dy = 0; dy < bh; dy++) {
      for (uint32_t dx = 0; dx < bw; dx++) {
         const uint32_t px = dy * 4U + dx;
         for (uint32_t c = 0; c < 4U; c++)
            rgba16[px * 4U + c] = _mesa_float_to_half(rgbaf[px * 4U + c]);
      }
      const uint16_t *row = &rgba16[dy * 16U];
      if (!dst->twiddled) {
         memcpy(surface_ptr(dst, layer, z, ty + dy, tx), row, bw * 8U);
      } else {
         for (uint32_t dx = 0; dx < bw; dx++) {
            memcpy(surface_ptr(dst, layer, z, ty + dy, tx + dx),
                   &row[dx * 4U],
                   8U);
         }
      }
   }
}

static bool bptc_decode_shadow_region(const struct transfer_map *map,
                                      const VkImageSubresourceLayers *sub,
                                      uint32_t layer_count,
                                      VkOffset3D block_origin,
                                      VkExtent3D block_extent)
{
   const struct pvr_image *image = map->image;
   if (!image || !image->has_bptc_shadow || !layer_count ||
       !block_extent.width || !block_extent.height || !block_extent.depth)
      return true;

   const VkFormat src_fmt = image->vk.format;
   const VkFormat shadow_fmt = pvr_volcanic_bptc_shadow_format(src_fmt);
   struct transfer_surface src, dst;
   if (!image_surface_plane(map, sub, &image->planes[0], image->memlayout, 0, src_fmt, &src) ||
       !image_surface_plane(map,
                            sub,
                            &image->bptc_shadow_plane,
                            image->bptc_shadow_memlayout,
                            0,
                            shadow_fmt,
                            &dst))
      return false;

   const uint32_t layers = MIN2(layer_count, src.layers);
   const VkExtent3D mip_extent =
      vk_image_mip_level_extent(&image->vk, sub->mipLevel);

   for (uint32_t layer = 0; layer < layers; layer++) {
      for (uint32_t bz = 0; bz < block_extent.depth; bz++) {
         const uint32_t z = block_origin.z + bz;
         for (uint32_t by = 0; by < block_extent.height; by++) {
            const uint32_t ty = (block_origin.y + by) * 4U;
            if (ty >= mip_extent.height)
               break;
            const uint32_t bh = MIN2(4U, mip_extent.height - ty);
            for (uint32_t bx = 0; bx < block_extent.width; bx++) {
               const uint32_t tx = (block_origin.x + bx) * 4U;
               if (tx >= mip_extent.width)
                  break;
               const uint32_t bw = MIN2(4U, mip_extent.width - tx);
               const uint8_t *blk = surface_ptr(&src,
                                                layer,
                                                z,
                                                block_origin.y + by,
                                                block_origin.x + bx);
               bptc_decode_block(src_fmt, blk, bw, bh, &dst, layer, z, tx, ty);
            }
         }
      }
   }

   return true;
}

static VkResult exec_image_copy(const VkImageCopy2 *r,
                                const struct transfer_map *src,
                                const struct transfer_map *dst,
                                bool *modified_out)
{
   struct transfer_surface s, d;
   if (!image_surface(src, &r->srcSubresource, &s) ||
       !image_surface(dst, &r->dstSubresource, &d) ||
       s.copy_bytes != d.copy_bytes || src->image->vk.samples != dst->image->vk.samples)
      return VK_ERROR_UNKNOWN;

   /* The extent is expressed in source texels for size-compatible formats
    * with different block dimensions. A 2D array layer can be a 3D slice.
    */
   VkExtent3D extent = { block_count(r->extent.width, s.bw),
                         block_count(r->extent.height, s.bh),
                         1 };
   bool src_3d = src->image->vk.image_type == VK_IMAGE_TYPE_3D;
   bool dst_3d = dst->image->vk.image_type == VK_IMAGE_TYPE_3D;
   uint32_t slices = src_3d || dst_3d ? r->extent.depth
                                      : MIN2(s.layers, d.layers);
   VkOffset3D so, doff;
   if (!copy_origin(&s, r->srcOffset, extent, &so) ||
       !copy_origin(&d, r->dstOffset, extent, &doff) ||
       slices > (src_3d ? s.extent.depth - so.z : s.layers) ||
       slices > (dst_3d ? d.extent.depth - doff.z : d.layers))
      return VK_ERROR_UNKNOWN;

   uint8_t *src_base = s.base, *dst_base = d.base;
   for (unsigned sample = 0; sample < src->image->vk.samples; ++sample) {
      s.base = src_base + sample * s.sample_pitch;
      d.base = dst_base + sample * d.sample_pitch;
      for (uint32_t i = 0; i < slices; i++) {
         VkOffset3D src_pos = { so.x, so.y, so.z + (src_3d ? i : 0) };
         VkOffset3D dst_pos = { doff.x, doff.y, doff.z + (dst_3d ? i : 0) };
         if (modified_out && extent.width > 0 && extent.height > 0)
            *modified_out = true;
         copy_slice(&s,
                    &d,
                    src_pos,
                    dst_pos,
                    src_3d ? 0 : i,
                    dst_3d ? 0 : i,
                    extent);
      }
   }
   if (dst->image->has_bptc_shadow &&
       !bptc_decode_shadow_region(dst,
                                  &r->dstSubresource,
                                  dst_3d ? 1U : slices,
                                  doff,
                                  (VkExtent3D){ extent.width,
                                                extent.height,
                                                dst_3d ? slices : 1U }))
      return VK_ERROR_UNKNOWN;
   return VK_SUCCESS;
}

static VkResult exec_buffer_image_copy(const VkBufferImageCopy2 *r,
                                       const struct transfer_map *buffer,
                                       const struct transfer_map *image,
                                       bool to_image,
                                       bool *modified_out)
{
   struct transfer_surface img;
   if (!image_surface(image, &r->imageSubresource, &img))
      return VK_ERROR_UNKNOWN;

   VkExtent3D extent = { block_count(r->imageExtent.width, img.bw),
                         block_count(r->imageExtent.height, img.bh),
                         r->imageExtent.depth };
   VkOffset3D origin;
   if (!extent.width || !extent.height || !extent.depth ||
       !copy_origin(&img, r->imageOffset, extent, &origin))
      return VK_ERROR_UNKNOWN;

   uint32_t width = r->bufferRowLength ? block_count(r->bufferRowLength, img.bw)
                                       : extent.width;
   uint32_t height = r->bufferImageHeight
                        ? block_count(r->bufferImageHeight, img.bh)
                        : extent.height;
   if (!util_is_power_of_two_nonzero(r->imageSubresource.aspectMask))
      return VK_ERROR_UNKNOWN;
   VkFormat buffer_format =
      vk_format_get_aspect_format(image->image->vk.format,
                                  r->imageSubresource.aspectMask);
   unsigned bytes = vk_format_get_blocksize(buffer_format);
   struct transfer_surface buf = {
      .bytes = bytes,
      .copy_bytes = img.copy_bytes,
      .row_pitch = (uint64_t)width * bytes,
   };
   if (!bytes || img.copy_bytes > bytes || width < extent.width ||
       height < extent.height ||
       __builtin_mul_overflow(buf.row_pitch, height, &buf.depth_pitch) ||
       __builtin_mul_overflow(buf.depth_pitch, extent.depth, &buf.layer_pitch))
      return VK_ERROR_UNKNOWN;

   /* The final slice need only contain the copied portion of its last row. */
   uint64_t last_row_end =
      (extent.height - 1) * buf.row_pitch + (uint64_t)extent.width * bytes;
   uint64_t last_layer_end =
      (extent.depth - 1) * buf.depth_pitch + last_row_end;
   if (!range_fits(r->bufferOffset, last_layer_end, buffer->size) ||
       img.layers - 1 >
          (buffer->size - r->bufferOffset - last_layer_end) / buf.layer_pitch)
      return VK_ERROR_UNKNOWN;

   buf.base = buffer->data + r->bufferOffset;
   for (uint32_t layer = 0; layer < img.layers; layer++) {
      for (uint32_t z = 0; z < extent.depth; z++) {
         VkOffset3D io = { origin.x, origin.y, origin.z + z };
         VkOffset3D bo = { 0, 0, z };
         if (modified_out)
            *modified_out = true;
         if (to_image)
            copy_slice(&buf, &img, bo, io, layer, layer, extent);
         else
            copy_slice(&img, &buf, io, bo, layer, layer, extent);
      }
   }
   if (to_image && image->image->has_bptc_shadow &&
       !bptc_decode_shadow_region(image,
                                  &r->imageSubresource,
                                  img.layers,
                                  origin,
                                  extent))
      return VK_ERROR_UNKNOWN;
   return VK_SUCCESS;
}

static VkResult fill_image_range(const struct transfer_map *dst,
                               const VkImageSubresourceRange *range,
                               VkImageAspectFlags aspect_mask,
                               const uint8_t *pixel_bytes,
                               bool *modified_out)
{
   const struct vk_image *image = &dst->image->vk;
   uint32_t levels =
      bounded_count(range->baseMipLevel, range->levelCount, image->mip_levels);
   uint32_t layers = bounded_count(range->baseArrayLayer,
                                   range->layerCount,
                                   image->array_layers);
   for (uint32_t m = 0; layers && m < levels; m++) {
      VkImageSubresourceLayers sub = { aspect_mask,
                                       range->baseMipLevel + m,
                                       range->baseArrayLayer,
                                       layers };
      struct transfer_surface s;
      if (!image_surface(dst, &sub, &s))
         return VK_ERROR_UNKNOWN;
      uint8_t *base = s.base;
      for (unsigned sample = 0; sample < image->samples; ++sample) {
         s.base = base + sample * s.sample_pitch;
         for (uint32_t l = 0; l < layers; l++)
            for (uint32_t z = 0; z < s.extent.depth; z++)
               for (uint32_t y = 0; y < s.extent.height; y++)
                  for (uint32_t x = 0; x < s.extent.width; x++) {
                     if (modified_out)
                        *modified_out = true;
                     memcpy(surface_ptr(&s, l, z, y, x),
                            pixel_bytes + s.component_offset,
                            s.copy_bytes);
                  }
      }
   }
   return VK_SUCCESS;
}

static VkResult exec_clear(const struct pvr_volcanic_transfer_op *op,
                           const struct transfer_map *dst,
                           bool *modified_out)
{
   const struct vk_image *image = &dst->image->vk;
   enum pipe_format fmt = vk_format_to_pipe_format(image->format);
   const VkImageSubresourceRange *range = &op->clear_range;
   alignas(16) uint8_t pixel_bytes[16] = { 0 };
   if (fmt == PIPE_FORMAT_NONE ||
       range->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       image->aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
       util_format_is_compressed(fmt) ||
       vk_format_get_blockwidth(image->format) != 1 ||
       vk_format_get_blockheight(image->format) != 1 ||
       !vk_format_get_blocksize(image->format) ||
       vk_format_get_blocksize(image->format) > sizeof(pixel_bytes))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   const struct util_format_pack_description *pack =
      util_format_pack_description(fmt);
   if (util_format_is_pure_uint(fmt)   ? !pack->pack_rgba_uint
       : util_format_is_pure_sint(fmt) ? !pack->pack_rgba_sint
                                       : !pack->pack_rgba_float)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   util_format_pack_rgba(fmt, pixel_bytes, &op->clear_color, 1);

   return fill_image_range(dst, range, range->aspectMask, pixel_bytes, modified_out);
}

static VkResult exec_clear_ds(const struct pvr_volcanic_transfer_op *op,
                              const struct transfer_map *dst,
                              bool *modified_out)
{
   const struct vk_image *image = &dst->image->vk;
   enum pipe_format fmt = vk_format_to_pipe_format(image->format);
   const VkImageSubresourceRange *range = &op->clear_range;
   const VkImageAspectFlags ds_aspects =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   VkImageAspectFlags clear_aspects = range->aspectMask & image->aspects;
   alignas(16) uint8_t pixel_bytes[16] = { 0 };

   if (!clear_aspects)
      return VK_SUCCESS;

   if (fmt == PIPE_FORMAT_NONE || (image->aspects & ~ds_aspects) != 0 ||
       (range->aspectMask & ~ds_aspects) != 0 ||
       util_format_is_compressed(fmt) ||
       vk_format_get_blockwidth(image->format) != 1 ||
       vk_format_get_blockheight(image->format) != 1 ||
       !vk_format_get_blocksize(image->format) ||
       vk_format_get_blocksize(image->format) > sizeof(pixel_bytes))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const struct util_format_pack_description *pack =
      util_format_pack_description(fmt);
   if ((clear_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) && !pack->pack_z_float)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((clear_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) && !pack->pack_s_8uint)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (clear_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
      float z = op->clear_ds.depth;
      util_format_pack_z_float(fmt, pixel_bytes, &z, 1);
   }
   if (clear_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
      uint8_t s = (uint8_t)op->clear_ds.stencil;
      util_format_pack_s_8uint(fmt, pixel_bytes, &s, 1);
   }

   return fill_image_range(dst, range, clear_aspects, pixel_bytes, modified_out);
}

struct blit_axis {
   int32_t first, end, src_min;
   int64_t src_length, dst_length;
   bool reverse;
};

static bool blit_axis_init(struct blit_axis *axis,
                           int32_t s0,
                           int32_t s1,
                           uint32_t src_size,
                           int32_t d0,
                           int32_t d1,
                           uint32_t dst_size)
{
   int64_t sd = (int64_t)s1 - s0, dd = (int64_t)d1 - d0;
   axis->first = MIN2(d0, d1);
   axis->end = MAX2(d0, d1);
   axis->src_min = MIN2(s0, s1);
   axis->src_length = llabs(sd);
   axis->dst_length = llabs(dd);
   axis->reverse = (sd < 0) != (dd < 0);
   return sd && dd && axis->src_min >= 0 && axis->first >= 0 &&
          (uint32_t)MAX2(s0, s1) <= src_size && (uint32_t)axis->end <= dst_size;
}

static uint32_t blit_sample(const struct blit_axis *axis, int32_t dst)
{
   /* Sample at destination texel centers. Valid endpoints are in [0,
    * INT32_MAX]. */
   int64_t i = axis->reverse ? axis->end - 1 - dst : dst - axis->first;
   return axis->src_min +
          (2 * i + 1) * axis->src_length / (2 * axis->dst_length);
}

struct linear_taps {
   uint32_t texel[2];
   float weight[2];
};

static struct linear_taps blit_linear_taps(const struct blit_axis *axis, int32_t dst)
{
   int32_t i = axis->reverse ? axis->end - 1 - dst : dst - axis->first;
   double center = ((double)i + 0.5) * axis->src_length / axis->dst_length - 0.5;
   center = CLAMP(center, 0.0, (double)(axis->src_length - 1));
   uint32_t low = (uint32_t)center;
   float fraction = center - low;
   return (struct linear_taps){
      .texel = { axis->src_min + low, axis->src_min + MIN2(low + 1, axis->src_length - 1) },
      .weight = { 1.0f - fraction, fraction },
   };
}

struct blit_source {
   const struct transfer_surface *surface;
   enum pipe_format stored, decoded;
   const uint8_t *last_block;
   alignas(16) uint8_t block[4 * 4 * 4];
};

static void blit_unpack_pixel(struct blit_source *src, uint32_t layer,
                              uint32_t x, uint32_t y, uint32_t z, void *rgba)
{
   const struct transfer_surface *s = src->surface;
   const uint8_t *p = surface_ptr(s, layer, z, y / s->bh, x / s->bw);
   if (src->stored != src->decoded) {
      unsigned cpp = util_format_get_blocksize(src->decoded);
      if (src->last_block != p) {
         _mesa_unpack_etc2_format(src->block, 4 * cpp, p, s->bytes,
                                  4, 4, src->stored, false);
         src->last_block = p;
      }
      p = src->block + ((y % 4) * 4 + (x % 4)) * cpp;
   }
   util_format_unpack_rgba(src->decoded, rgba, p, 1);
}

static void blit_linear_pixel(struct blit_source *src, uint32_t layer,
                              enum pipe_format dst_format,
                              struct linear_taps x, struct linear_taps y,
                              struct linear_taps z, uint8_t *dst)
{
   float rgba[4] = { 0 };
   for (unsigned k = 0; k < 2; ++k) {
      for (unsigned j = 0; j < 2; ++j) {
         for (unsigned i = 0; i < 2; ++i) {
            float weight = x.weight[i] * y.weight[j] * z.weight[k];
            if (!weight)
               continue;
            float tap[4];
            blit_unpack_pixel(src, layer, x.texel[i], y.texel[j], z.texel[k], tap);
            for (unsigned c = 0; c < 4; ++c)
               rgba[c] += weight * tap[c];
         }
      }
   }
   util_format_pack_rgba(dst_format, dst, rgba, 1);
}

static VkResult exec_blit(const VkImageBlit2 *r, VkFilter filter,
                          const struct transfer_map *src,
                          const struct transfer_map *dst,
                          bool *modified_out)
{
   struct transfer_surface s, d;
   if (!image_surface(src, &r->srcSubresource, &s) ||
       !image_surface(dst, &r->dstSubresource, &d))
      return VK_ERROR_UNKNOWN;

   enum pipe_format sf = vk_format_to_pipe_format(src->image->vk.format);
   enum pipe_format df = vk_format_to_pipe_format(dst->image->vk.format);
   struct blit_source source = { .surface = &s, .stored = sf, .decoded = sf };
   VkExtent3D src_extent = s.extent;
   if (util_format_is_compressed(sf)) {
      source.decoded = pvr_volcanic_decoded_blit_format(sf);
      if (source.decoded == PIPE_FORMAT_NONE)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      src_extent = vk_image_mip_level_extent(&src->image->vk, r->srcSubresource.mipLevel);
   }

   bool linear = filter == VK_FILTER_LINEAR;
   bool convert = sf != df || linear;
   if ((!linear && filter != VK_FILTER_NEAREST) ||
       (source.decoded == sf && (s.bw != 1 || s.bh != 1)) || d.bw != 1 || d.bh != 1)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if (convert) {
      const struct util_format_pack_description *pack = util_format_pack_description(df);
      if (r->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          util_format_is_pure_uint(sf) != util_format_is_pure_uint(df) ||
          util_format_is_pure_sint(sf) != util_format_is_pure_sint(df) ||
          (linear && util_format_is_pure_integer(sf)) ||
          !util_format_unpack_description(source.decoded)->unpack_rgba ||
          (util_format_is_pure_uint(df) ? !pack->pack_rgba_uint :
           util_format_is_pure_sint(df) ? !pack->pack_rgba_sint : !pack->pack_rgba_float))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   struct blit_axis ax, ay, az;
   const VkOffset3D *so = r->srcOffsets, *doff = r->dstOffsets;
   if (!blit_axis_init(&ax,
                       so[0].x,
                       so[1].x,
                       src_extent.width,
                       doff[0].x,
                       doff[1].x,
                       d.extent.width) ||
       !blit_axis_init(&ay,
                       so[0].y,
                       so[1].y,
                       src_extent.height,
                       doff[0].y,
                       doff[1].y,
                       d.extent.height) ||
       !blit_axis_init(&az,
                       so[0].z,
                       so[1].z,
                       s.extent.depth,
                       doff[0].z,
                       doff[1].z,
                       d.extent.depth))
      return VK_ERROR_UNKNOWN;

   for (uint32_t l = 0; l < MIN2(s.layers, d.layers); l++) {
      for (int32_t z = az.first; z < az.end; z++) {
         struct linear_taps zt;
         if (linear)
            zt = blit_linear_taps(&az, z);
         else
            zt.texel[0] = blit_sample(&az, z);
         for (int32_t y = ay.first; y < ay.end; y++) {
            struct linear_taps yt;
            if (linear)
               yt = blit_linear_taps(&ay, y);
            else
               yt.texel[0] = blit_sample(&ay, y);
            for (int32_t x = ax.first; x < ax.end; x++) {
               uint8_t *dp = surface_ptr(&d, l, z, y, x);
               if (modified_out)
                  *modified_out = true;
               if (linear) {
                  blit_linear_pixel(&source, l, df, blit_linear_taps(&ax, x),
                                    yt, zt, dp);
               } else {
                  uint32_t sx = blit_sample(&ax, x);
                  if (convert) {
                     VkClearColorValue rgba;
                     blit_unpack_pixel(&source, l, sx, yt.texel[0], zt.texel[0], &rgba);
                     util_format_pack_rgba(df, dp, &rgba, 1);
                  } else {
                     memcpy(dp, surface_ptr(&s, l, zt.texel[0], yt.texel[0], sx), s.copy_bytes);
                  }
               }
            }
         }
      }
   }
   return VK_SUCCESS;
}

static VkResult execute_op(const struct pvr_volcanic_transfer_op *op,
                           const struct transfer_map *src,
                           const struct transfer_map *dst,
                           bool *modified_out)
{
   switch (op->kind) {
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER: {
      const VkBufferCopy2 *r = &op->buffer_region;
      if (!range_fits(r->srcOffset, r->size, src->size) ||
          !range_fits(r->dstOffset, r->size, dst->size))
         return VK_ERROR_UNKNOWN;
      if (modified_out && r->size > 0)
         *modified_out = true;
      memcpy(dst->data + r->dstOffset, src->data + r->srcOffset, r->size);
      break;
   }
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE:
      return exec_image_copy(&op->image_region, src, dst, modified_out);
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE:
      return exec_buffer_image_copy(&op->buffer_image_region, src, dst, true, modified_out);
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER:
      return exec_buffer_image_copy(&op->buffer_image_region, dst, src, false, modified_out);
   case PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE:
      return exec_clear(op, dst, modified_out);
   case PVR_VOLCANIC_TRANSFER_OP_CLEAR_DEPTH_STENCIL_IMAGE:
      return exec_clear_ds(op, dst, modified_out);
   case PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER:
      if (!range_fits(op->fill_offset, op->fill_size, dst->size) ||
          op->fill_size % 4)
         return VK_ERROR_UNKNOWN;
      if (modified_out && op->fill_size > 0)
         *modified_out = true;
      for (uint64_t i = 0; i < op->fill_size; i += 4)
         memcpy(dst->data + op->fill_offset + i, &op->fill_data, 4);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER:
      if (!range_fits(op->update_offset, op->update_size, dst->size))
         return VK_ERROR_UNKNOWN;
      if (modified_out && op->update_size > 0)
         *modified_out = true;
      memcpy(dst->data + op->update_offset, op->update_data, op->update_size);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE:
      return exec_blit(&op->blit_region, op->blit_filter, src, dst, modified_out);
   }
   return VK_SUCCESS;
}

VkResult
pvr_volcanic_execute_transfer_sub_cmd(struct pvr_device *device,
                                      struct pvr_volcanic_sub_cmd *sub_cmd,
                                      bool *modified_out)
{
   util_dynarray_foreach (&sub_cmd->transfer_ops,
                          struct pvr_volcanic_transfer_op,
                          op) {
      struct transfer_map src = { 0 }, dst = { 0 };
      VkResult result = transfer_map(device->ws->ops,
                                     op->src_buffer,
                                     op->src_image,
                                     false,
                                     &src);
      if (result != VK_SUCCESS)
         return result;
      result = transfer_map(device->ws->ops,
                            op->dst_buffer,
                            op->dst_image,
                            true,
                            &dst);
      if (result == VK_SUCCESS)
         result = execute_op(op, &src, &dst, modified_out);

      VkResult dst_result = transfer_unmap(&dst, true);
      VkResult src_result = transfer_unmap(&src, false);
      if (result != VK_SUCCESS)
         return result;
      if (dst_result != VK_SUCCESS)
         return dst_result;
      if (src_result != VK_SUCCESS)
         return src_result;
   }
   return VK_SUCCESS;
}
