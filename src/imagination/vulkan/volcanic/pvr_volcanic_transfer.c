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
 * layouts.
 */

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "pvr_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_private.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_format.h"
#include "vk_log.h"

/* ------------------------------------------------------------------ */
/* CPU mapping helpers                                                 */
/* ------------------------------------------------------------------ */

static uint8_t *
pvr_volcanic_buffer_cpu_ptr(struct pvr_device *device,
                            struct pvr_buffer *buffer,
                            VkDeviceSize offset,
                            bool *mapped_now_out)
{
   if (mapped_now_out)
      *mapped_now_out = false;
   if (!buffer || !buffer->vma || !buffer->vma->bo)
      return NULL;
   if (!buffer->vma->bo->map) {
      VkResult res = device->ws->ops->buffer_map(buffer->vma->bo, NULL);
      if (res != VK_SUCCESS || !buffer->vma->bo->map)
         return NULL;
      if (mapped_now_out)
         *mapped_now_out = true;
   }
   return (uint8_t *)buffer->vma->bo->map + buffer->vma->bo_offset + offset;
}

static uint8_t *
pvr_volcanic_image_cpu_base(struct pvr_device *device,
                            struct pvr_image *image,
                            bool *mapped_now_out)
{
   if (mapped_now_out)
      *mapped_now_out = false;
   if (!image || !image->vma || !image->vma->bo)
      return NULL;
   if (!image->vma->bo->map) {
      VkResult res = device->ws->ops->buffer_map(image->vma->bo, NULL);
      if (res != VK_SUCCESS || !image->vma->bo->map)
         return NULL;
      if (mapped_now_out)
         *mapped_now_out = true;
   }
   return (uint8_t *)image->vma->bo->map + image->vma->bo_offset;
}

static void
pvr_volcanic_cpu_ptr_unmap(struct pvr_device *device,
                           struct pvr_winsys_bo *bo,
                           bool mapped_now)
{
   if (bo && mapped_now)
      device->ws->ops->buffer_unmap(bo, false);
}

static VkResult
pvr_volcanic_image_layout(const struct pvr_image *image,
                          VkImageAspectFlags aspect,
                          uint32_t mip,
                          uint32_t layer,
                          VkDeviceSize *offset_out,
                          uint32_t *row_pitch_out,
                          uint32_t *depth_pitch_out,
                          uint32_t *array_pitch_out)
{
   VkSubresourceLayout layout;
   VkImageSubresource subresource = {
      .aspectMask = aspect,
      .mipLevel = mip,
      .arrayLayer = layer,
   };
   pvr_get_image_subresource_layout(image, &subresource, &layout);
   *offset_out = layout.offset;
   *row_pitch_out = layout.rowPitch;
   *depth_pitch_out = layout.depthPitch;
   *array_pitch_out = layout.arrayPitch;
   return VK_SUCCESS;
}

/* Convert a texel extent/offset into block units for byte math. For the
 * common uncompressed case this is identity and bytes = texels * bpp. */
static uint32_t
pvr_volcanic_row_bytes(const struct pvr_image *image,
                       uint32_t texels,
                       uint32_t bpp)
{
   (void)image;
   return texels * bpp;
}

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

void pvr_volcanic_record_copy_buffer(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                     const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   if (!pCopyBufferInfo || pCopyBufferInfo->regionCount == 0U)
      return;
   for (uint32_t i = 0U; i < pCopyBufferInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER;
      op->src_buffer = pCopyBufferInfo->srcBuffer;
      op->dst_buffer = pCopyBufferInfo->dstBuffer;
      op->buffer_region = pCopyBufferInfo->pRegions[i];
   }
}

void PVR_PER_ARCH(CmdCopyImage2)(VkCommandBuffer commandBuffer,
                                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pCopyImageInfo || pCopyImageInfo->regionCount == 0U)
      return;
   for (uint32_t i = 0U; i < pCopyImageInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE;
      op->src_image = pCopyImageInfo->srcImage;
      op->dst_image = pCopyImageInfo->dstImage;
      op->image_region = pCopyImageInfo->pRegions[i];
   }
}

void PVR_PER_ARCH(CmdCopyBufferToImage2)(
   VkCommandBuffer commandBuffer,
   const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pCopyBufferToImageInfo || pCopyBufferToImageInfo->regionCount == 0U)
      return;
   for (uint32_t i = 0U; i < pCopyBufferToImageInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE;
      op->src_buffer = pCopyBufferToImageInfo->srcBuffer;
      op->dst_image = pCopyBufferToImageInfo->dstImage;
      op->buffer_image_region = pCopyBufferToImageInfo->pRegions[i];
   }
}

void PVR_PER_ARCH(CmdCopyImageToBuffer2)(
   VkCommandBuffer commandBuffer,
   const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   if (!pCopyImageToBufferInfo || pCopyImageToBufferInfo->regionCount == 0U)
      return;
   for (uint32_t i = 0U; i < pCopyImageToBufferInfo->regionCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER;
      op->src_image = pCopyImageToBufferInfo->srcImage;
      op->dst_buffer = pCopyImageToBufferInfo->dstBuffer;
      op->buffer_image_region = pCopyImageToBufferInfo->pRegions[i];
   }
}

void PVR_PER_ARCH(CmdClearColorImage)(VkCommandBuffer commandBuffer,
                                       VkImage srcImage,
                                       VkImageLayout imageLayout,
                                       const VkClearColorValue *pClearColor,
                                       uint32_t rangeCount,
                                       const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   (void)imageLayout;
   if (!srcImage || !pClearColor || rangeCount == 0U)
      return;
   for (uint32_t i = 0U; i < rangeCount; i++) {
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE;
      op->src_image = srcImage;
      op->clear_color = *pClearColor;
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

void PVR_PER_ARCH(CmdUpdateBuffer)(VkCommandBuffer commandBuffer,
                                   VkBuffer dstBuffer,
                                   VkDeviceSize dstOffset,
                                   VkDeviceSize dataSize,
                                   const void *pData)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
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
      (void)op->blit_filter;
   }
}

/* ------------------------------------------------------------------ */
/* Execution                                                           */
/* ------------------------------------------------------------------ */

static uint8_t
pvr_volcanic_clear_byte(float v)
{
   float c = MAX2(MIN2(v, 1.0f), 0.0f);
   return (uint8_t)lroundf(c * 255.0f);
}

static uint8_t
pvr_volcanic_clear_srgb_byte(float c)
{
   float v = MAX2(MIN2(c, 1.0f), 0.0f);
   float s = (v <= 0.0031308f) ? (12.92f * v) : (1.055f * powf(v, 1.0f / 2.4f) - 0.055f);
   return (uint8_t)lroundf(MAX2(MIN2(s, 1.0f), 0.0f) * 255.0f);
}

static uint32_t
pvr_volcanic_pack_clear_pixel(VkFormat format, const VkClearColorValue *clear)
{
   const float *f = clear->float32;
   uint32_t pixel;
   switch (format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
      pixel = ((uint32_t)pvr_volcanic_clear_byte(f[0]) << 0) |
              ((uint32_t)pvr_volcanic_clear_byte(f[1]) << 8) |
              ((uint32_t)pvr_volcanic_clear_byte(f[2]) << 16) |
              ((uint32_t)pvr_volcanic_clear_byte(f[3]) << 24);
      return pixel;
   case VK_FORMAT_B8G8R8A8_UNORM:
      pixel = ((uint32_t)pvr_volcanic_clear_byte(f[2]) << 0) |
              ((uint32_t)pvr_volcanic_clear_byte(f[1]) << 8) |
              ((uint32_t)pvr_volcanic_clear_byte(f[0]) << 16) |
              ((uint32_t)pvr_volcanic_clear_byte(f[3]) << 24);
      return pixel;
   case VK_FORMAT_R8G8B8A8_SRGB:
      pixel = ((uint32_t)pvr_volcanic_clear_srgb_byte(f[0]) << 0) |
              ((uint32_t)pvr_volcanic_clear_srgb_byte(f[1]) << 8) |
              ((uint32_t)pvr_volcanic_clear_srgb_byte(f[2]) << 16) |
              ((uint32_t)pvr_volcanic_clear_srgb_byte(f[3]) << 24);
      return pixel;
   case VK_FORMAT_B8G8R8A8_SRGB:
      pixel = ((uint32_t)pvr_volcanic_clear_srgb_byte(f[2]) << 0) |
              ((uint32_t)pvr_volcanic_clear_srgb_byte(f[1]) << 8) |
              ((uint32_t)pvr_volcanic_clear_srgb_byte(f[0]) << 16) |
              ((uint32_t)pvr_volcanic_clear_srgb_byte(f[3]) << 24);
      return pixel;
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_B8G8R8A8_SINT:
   case VK_FORMAT_B8G8R8A8_UINT:
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_B8G8R8A8_SNORM:
      /* Integer renders: reuse the raw uint view. */
      return clear->uint32[0];
   default:
      if (vk_format_get_blocksize(format) == 4U) {
         pixel = ((uint32_t)pvr_volcanic_clear_byte(f[0]) << 0) |
                 ((uint32_t)pvr_volcanic_clear_byte(f[1]) << 8) |
                 ((uint32_t)pvr_volcanic_clear_byte(f[2]) << 16) |
                 ((uint32_t)pvr_volcanic_clear_byte(f[3]) << 24);
         return pixel;
      }
      return clear->uint32[0];
   }
}

static VkResult pvr_volcanic_exec_copy_buffer(struct pvr_device *device,
                                              const struct pvr_volcanic_transfer_op *op)
{
   VK_FROM_HANDLE(pvr_buffer, src, op->src_buffer);
   VK_FROM_HANDLE(pvr_buffer, dst, op->dst_buffer);
   if (!src || !dst)
      return VK_SUCCESS;
   bool sm = false, dm = false;
   uint8_t *s = pvr_volcanic_buffer_cpu_ptr(device, src, op->buffer_region.srcOffset, &sm);
   uint8_t *d = pvr_volcanic_buffer_cpu_ptr(device, dst, op->buffer_region.dstOffset, &dm);
   if (!s || !d) {
      if (s)
         pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm);
      if (d)
         pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   memcpy(d, s, (size_t)op->buffer_region.size);
   if (src->vma->bo == dst->vma->bo)
      pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm || dm);
   else {
      pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm);
      pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
   }
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_exec_copy_image(struct pvr_device *device,
                                             const struct pvr_volcanic_transfer_op *op)
{
   VK_FROM_HANDLE(pvr_image, src, op->src_image);
   VK_FROM_HANDLE(pvr_image, dst, op->dst_image);
   if (!src || !dst)
      return VK_SUCCESS;
   const VkImageCopy2 *r = &op->image_region;
   bool sm = false, dm = false;
   uint8_t *sbase = pvr_volcanic_image_cpu_base(device, src, &sm);
   uint8_t *dbase = pvr_volcanic_image_cpu_base(device, dst, &dm);
   if (!sbase || !dbase) {
      if (sbase)
         pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm);
      if (dbase)
         pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   const uint32_t bpp = vk_format_get_blocksize(src->vk.format);
   if (bpp == 0U) {
      if (src->vma->bo == dst->vma->bo)
         pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm || dm);
      else {
         pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm);
         pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
      }
      return VK_SUCCESS;
   }
   for (uint32_t layer = 0U; layer < r->srcSubresource.layerCount; layer++) {
      VkDeviceSize soff, doff;
      uint32_t spitch, dpitch, sdepth, ddepth, sarray, darray;
      pvr_volcanic_image_layout(src,
                                r->srcSubresource.aspectMask,
                                r->srcSubresource.mipLevel,
                                r->srcSubresource.baseArrayLayer + layer,
                                &soff,
                                &spitch,
                                &sdepth,
                                &sarray);
      pvr_volcanic_image_layout(dst,
                                r->dstSubresource.aspectMask,
                                r->dstSubresource.mipLevel,
                                r->dstSubresource.baseArrayLayer + layer,
                                &doff,
                                &dpitch,
                                &ddepth,
                                &darray);
      const uint32_t row_bytes =
         pvr_volcanic_row_bytes(src, r->extent.width, bpp);
      const uint32_t xb = (uint32_t)r->srcOffset.x * bpp;
      const uint32_t dbx = (uint32_t)r->dstOffset.x * bpp;
      for (uint32_t z = 0U; z < r->extent.depth; z++) {
         for (uint32_t y = 0U; y < r->extent.height; y++) {
            const uint8_t *srow =
               sbase + soff + (uint64_t)((uint32_t)r->srcOffset.z + z) * sdepth +
               (uint64_t)((uint32_t)r->srcOffset.y + y) * spitch + xb;
            uint8_t *drow =
               dbase + doff + (uint64_t)((uint32_t)r->dstOffset.z + z) * ddepth +
               (uint64_t)((uint32_t)r->dstOffset.y + y) * dpitch + dbx;
            memcpy(drow, srow, row_bytes);
         }
      }
   }
   if (src->vma->bo == dst->vma->bo)
      pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm || dm);
   else {
      pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm);
      pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
   }
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_exec_buffer_to_image(struct pvr_device *device,
                                                  const struct pvr_volcanic_transfer_op *op)
{
   VK_FROM_HANDLE(pvr_buffer, buf, op->src_buffer);
   VK_FROM_HANDLE(pvr_image, dst, op->dst_image);
   if (!buf || !dst)
      return VK_SUCCESS;
   const VkBufferImageCopy2 *r = &op->buffer_image_region;
   bool bm = false, im = false;
   uint8_t *bptr = pvr_volcanic_buffer_cpu_ptr(device, buf, r->bufferOffset, &bm);
   uint8_t *ibase = pvr_volcanic_image_cpu_base(device, dst, &im);
   if (!bptr || !ibase) {
      if (bptr)
         pvr_volcanic_cpu_ptr_unmap(device, buf->vma->bo, bm);
      if (ibase)
         pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, im);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   const uint32_t bpp = vk_format_get_blocksize(dst->vk.format);
   if (bpp == 0U) {
      pvr_volcanic_cpu_ptr_unmap(device, buf->vma->bo, bm);
      pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, im);
      return VK_SUCCESS;
   }
   const uint32_t buf_row = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
   const uint32_t buf_img = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
   const uint32_t row_bytes = pvr_volcanic_row_bytes(dst, r->imageExtent.width, bpp);
   for (uint32_t layer = 0U; layer < r->imageSubresource.layerCount; layer++) {
      VkDeviceSize ioff;
      uint32_t ipitch, idepth, iarray;
      pvr_volcanic_image_layout(dst,
                                r->imageSubresource.aspectMask,
                                r->imageSubresource.mipLevel,
                                r->imageSubresource.baseArrayLayer + layer,
                                &ioff,
                                &ipitch,
                                &idepth,
                                &iarray);
      for (uint32_t z = 0U; z < r->imageExtent.depth; z++) {
         for (uint32_t y = 0U; y < r->imageExtent.height; y++) {
            const uint8_t *brow =
               bptr + (((uint64_t)layer * r->imageExtent.depth + z) * buf_img + y) * buf_row * bpp;
            uint8_t *irow =
               ibase + ioff +
               (uint64_t)((uint32_t)r->imageOffset.z + z) * idepth +
               (uint64_t)((uint32_t)r->imageOffset.y + y) * ipitch +
               (uint64_t)r->imageOffset.x * bpp;
            memcpy(irow, brow, row_bytes);
         }
      }
   }
   pvr_volcanic_cpu_ptr_unmap(device, buf->vma->bo, bm);
   pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, im);
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_exec_image_to_buffer(struct pvr_device *device,
                                                  const struct pvr_volcanic_transfer_op *op)
{
   VK_FROM_HANDLE(pvr_image, src, op->src_image);
   VK_FROM_HANDLE(pvr_buffer, buf, op->dst_buffer);
   if (!src || !buf)
      return VK_SUCCESS;
   const VkBufferImageCopy2 *r = &op->buffer_image_region;
   bool im = false, bm = false;
   uint8_t *ibase = pvr_volcanic_image_cpu_base(device, src, &im);
   uint8_t *bptr = pvr_volcanic_buffer_cpu_ptr(device, buf, r->bufferOffset, &bm);
   if (!ibase || !bptr) {
      if (ibase)
         pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, im);
      if (bptr)
         pvr_volcanic_cpu_ptr_unmap(device, buf->vma->bo, bm);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   const uint32_t bpp = vk_format_get_blocksize(src->vk.format);
   if (bpp == 0U) {
      pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, im);
      pvr_volcanic_cpu_ptr_unmap(device, buf->vma->bo, bm);
      return VK_SUCCESS;
   }
   const uint32_t buf_row = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
   const uint32_t buf_img = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
   const uint32_t row_bytes = pvr_volcanic_row_bytes(src, r->imageExtent.width, bpp);
   for (uint32_t layer = 0U; layer < r->imageSubresource.layerCount; layer++) {
      VkDeviceSize ioff;
      uint32_t ipitch, idepth, iarray;
      pvr_volcanic_image_layout(src,
                                r->imageSubresource.aspectMask,
                                r->imageSubresource.mipLevel,
                                r->imageSubresource.baseArrayLayer + layer,
                                &ioff,
                                &ipitch,
                                &idepth,
                                &iarray);
      for (uint32_t z = 0U; z < r->imageExtent.depth; z++) {
         for (uint32_t y = 0U; y < r->imageExtent.height; y++) {
            const uint8_t *irow =
               ibase + ioff +
               (uint64_t)((uint32_t)r->imageOffset.z + z) * idepth +
               (uint64_t)((uint32_t)r->imageOffset.y + y) * ipitch +
               (uint64_t)r->imageOffset.x * bpp;
            uint8_t *brow =
               bptr + (((uint64_t)layer * r->imageExtent.depth + z) * buf_img + y) * buf_row * bpp;
            memcpy(brow, irow, row_bytes);
         }
      }
   }
   pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, im);
   pvr_volcanic_cpu_ptr_unmap(device, buf->vma->bo, bm);
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_exec_clear(struct pvr_device *device,
                                        const struct pvr_volcanic_transfer_op *op)
{
   VK_FROM_HANDLE(pvr_image, img, op->src_image);
   if (!img)
      return VK_SUCCESS;
   bool im = false;
   uint8_t *ibase = pvr_volcanic_image_cpu_base(device, img, &im);
   if (!ibase)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   const uint32_t bpp = vk_format_get_blocksize(img->vk.format);
   if (bpp == 0U) {
      pvr_volcanic_cpu_ptr_unmap(device, img->vma->bo, im);
      return VK_SUCCESS;
   }
   const uint32_t pixel = pvr_volcanic_pack_clear_pixel(img->vk.format, &op->clear_color);
   uint8_t pixel_bytes[16] = { 0 };
   memcpy(pixel_bytes, &pixel, MIN2(bpp, sizeof(pixel_bytes)));
   for (uint32_t layer = 0U; layer < op->clear_range.layerCount; layer++) {
      for (uint32_t mip = 0U; mip < op->clear_range.levelCount; mip++) {
         VkDeviceSize ioff;
         uint32_t ipitch, idepth, iarray;
         pvr_volcanic_image_layout(img,
                                   op->clear_range.aspectMask,
                                   op->clear_range.baseMipLevel + mip,
                                   op->clear_range.baseArrayLayer + layer,
                                   &ioff,
                                   &ipitch,
                                   &idepth,
                                   &iarray);
         const uint32_t mip_w = MAX2(u_minify(img->vk.extent.width, mip), 1U);
         const uint32_t mip_h = MAX2(u_minify(img->vk.extent.height, mip), 1U);
         const uint32_t row_bytes = mip_w * bpp;
         for (uint32_t y = 0U; y < mip_h; y++) {
            uint8_t *row = ibase + ioff + (uint64_t)y * ipitch;
            for (uint32_t x = 0U; x < mip_w; x++)
               memcpy(row + x * bpp, pixel_bytes, bpp);
            (void)row_bytes;
         }
      }
   }
   pvr_volcanic_cpu_ptr_unmap(device, img->vma->bo, im);
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_exec_fill(struct pvr_device *device,
                                       const struct pvr_volcanic_transfer_op *op)
{
   VK_FROM_HANDLE(pvr_buffer, dst, op->dst_buffer);
   if (!dst)
      return VK_SUCCESS;
   bool dm = false;
   uint8_t *d = pvr_volcanic_buffer_cpu_ptr(device, dst, op->fill_offset, &dm);
   if (!d)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   for (VkDeviceSize i = 0; i < op->fill_size; i += 4)
      memcpy(d + i, &op->fill_data, MIN2(4U, (uint32_t)(op->fill_size - i)));
   pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
   return VK_SUCCESS;
}

static VkResult pvr_volcanic_exec_update(struct pvr_device *device,
                                         const struct pvr_volcanic_transfer_op *op)
{
   VK_FROM_HANDLE(pvr_buffer, dst, op->dst_buffer);
   if (!dst)
      return VK_SUCCESS;
   bool dm = false;
   uint8_t *d = pvr_volcanic_buffer_cpu_ptr(device, dst, op->update_offset, &dm);
   if (!d)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   memcpy(d, op->update_data, op->update_size);
   pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
   return VK_SUCCESS;
}

static bool pvr_volcanic_is_bgra(VkFormat fmt)
{
   return fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB ||
          fmt == VK_FORMAT_B8G8R8A8_UINT || fmt == VK_FORMAT_B8G8R8A8_SNORM ||
          fmt == VK_FORMAT_B8G8R8A8_SINT;
}

static bool pvr_volcanic_is_rgba(VkFormat fmt)
{
   return fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_R8G8B8A8_SRGB ||
          fmt == VK_FORMAT_R8G8B8A8_UINT || fmt == VK_FORMAT_R8G8B8A8_SNORM ||
          fmt == VK_FORMAT_R8G8B8A8_SINT;
}

static VkResult pvr_volcanic_exec_blit(struct pvr_device *device,
                                       const struct pvr_volcanic_transfer_op *op)
{
   VK_FROM_HANDLE(pvr_image, src, op->src_image);
   VK_FROM_HANDLE(pvr_image, dst, op->dst_image);
   if (!src || !dst)
      return VK_SUCCESS;
   const VkImageBlit2 *r = &op->blit_region;
   bool sm = false, dm = false;
   uint8_t *sbase = pvr_volcanic_image_cpu_base(device, src, &sm);
   uint8_t *dbase = pvr_volcanic_image_cpu_base(device, dst, &dm);
   if (!sbase || !dbase) {
      if (sbase)
         pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm);
      if (dbase)
         pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   const uint32_t sbpp = vk_format_get_blocksize(src->vk.format);
   const uint32_t dbpp = vk_format_get_blocksize(dst->vk.format);
   if (sbpp == 0U || dbpp == 0U) {
      pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm);
      pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
      return VK_SUCCESS;
   }
   const bool swap_rb = (pvr_volcanic_is_bgra(src->vk.format) && pvr_volcanic_is_rgba(dst->vk.format)) ||
                        (pvr_volcanic_is_rgba(src->vk.format) && pvr_volcanic_is_bgra(dst->vk.format));
   if (sbpp != 4U || dbpp != 4U) {
      pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm);
      pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
      return VK_SUCCESS;
   }
   const VkExtent3D extent = {
      .width = (uint32_t)(r->srcOffsets[1].x - r->srcOffsets[0].x),
      .height = (uint32_t)(r->srcOffsets[1].y - r->srcOffsets[0].y),
      .depth = (uint32_t)(r->srcOffsets[1].z - r->srcOffsets[0].z),
   };
   const VkExtent3D dst_extent = {
      .width = (uint32_t)(r->dstOffsets[1].x - r->dstOffsets[0].x),
      .height = (uint32_t)(r->dstOffsets[1].y - r->dstOffsets[0].y),
      .depth = (uint32_t)(r->dstOffsets[1].z - r->dstOffsets[0].z),
   };
   const uint32_t layers = MIN2(r->srcSubresource.layerCount, r->dstSubresource.layerCount);
   for (uint32_t layer = 0U; layer < layers; layer++) {
      VkDeviceSize soff, doff;
      uint32_t spitch, dpitch, sdepth, ddepth, sarray, darray;
      pvr_volcanic_image_layout(src,
                                r->srcSubresource.aspectMask,
                                r->srcSubresource.mipLevel,
                                r->srcSubresource.baseArrayLayer + layer,
                                &soff,
                                &spitch,
                                &sdepth,
                                &sarray);
      pvr_volcanic_image_layout(dst,
                                r->dstSubresource.aspectMask,
                                r->dstSubresource.mipLevel,
                                r->dstSubresource.baseArrayLayer + layer,
                                &doff,
                                &dpitch,
                                &ddepth,
                                &darray);
      for (uint32_t y = 0U; y < dst_extent.height; y++) {
         const uint32_t src_y = (uint32_t)r->srcOffsets[0].y +
            (uint32_t)((uint64_t)y * extent.height / MAX2(dst_extent.height, 1U));
         const uint32_t dst_y = (uint32_t)r->dstOffsets[0].y + y;
         for (uint32_t x = 0U; x < dst_extent.width; x++) {
            const uint32_t sx = (uint32_t)r->srcOffsets[0].x +
               (uint32_t)((uint64_t)x * extent.width / MAX2(dst_extent.width, 1U));
            const uint32_t dx = (uint32_t)r->dstOffsets[0].x + x;
            const uint8_t *sp = sbase + soff + (uint64_t)src_y * spitch + sx * sbpp;
            uint8_t *dp = dbase + doff + (uint64_t)dst_y * dpitch + dx * dbpp;
            if (swap_rb) {
               dp[0] = sp[2];
               dp[1] = sp[1];
               dp[2] = sp[0];
               dp[3] = sp[3];
            } else {
               memcpy(dp, sp, 4U);
            }
         }
      }
   }
   if (src->vma->bo == dst->vma->bo)
      pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm || dm);
   else {
      pvr_volcanic_cpu_ptr_unmap(device, src->vma->bo, sm);
      pvr_volcanic_cpu_ptr_unmap(device, dst->vma->bo, dm);
   }
   return VK_SUCCESS;
}

VkResult pvr_volcanic_execute_transfer_sub_cmd(struct pvr_device *device,
                                               struct pvr_volcanic_sub_cmd *sub_cmd)
{
   for (uint32_t i = 0U; i < sub_cmd->transfer_ops.size / sizeof(struct pvr_volcanic_transfer_op); i++) {
      const struct pvr_volcanic_transfer_op *ops =
         (const struct pvr_volcanic_transfer_op *)sub_cmd->transfer_ops.data;
      const struct pvr_volcanic_transfer_op *op = &ops[i];
      VkResult res = VK_SUCCESS;
      switch (op->kind) {
      case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER:
         res = pvr_volcanic_exec_copy_buffer(device, op);
         break;
      case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE:
         res = pvr_volcanic_exec_copy_image(device, op);
         break;
      case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE:
         res = pvr_volcanic_exec_buffer_to_image(device, op);
         break;
      case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER:
         res = pvr_volcanic_exec_image_to_buffer(device, op);
         break;
      case PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE:
         res = pvr_volcanic_exec_clear(device, op);
         break;
      case PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER:
         res = pvr_volcanic_exec_fill(device, op);
         break;
      case PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER:
         res = pvr_volcanic_exec_update(device, op);
         break;
      case PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE:
         res = pvr_volcanic_exec_blit(device, op);
         break;
      }
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}
