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

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "c11/threads.h"
#include "compiler/nir/nir_builder.h"
#include "hwdef/volcanic_hw_defs.h"
#include "pvr_buffer.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_query.h"
#include "pvr_queue.h"
#include "pvr_volcanic_blit_spv.h"
#include "pvr_volcanic_bptc_spv.h"
#include "pvr_volcanic_diag_telemetry.h"
#include "pvr_volcanic_fbcdc_storage.h"
#include "pvr_volcanic_private.h"
#include "util/bitset.h"
#include "util/format/u_format_bptc.h"
#include "util/half_float.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/texcompress_etc.h"
#include "util/u_atomic.h"
#include "util/u_cpu_detect.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_internal_exts.h"
#include "vk_log.h"
#include "vk_shader_module.h"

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

static void transfer_mark_dst_image_external(struct pvr_volcanic_sub_cmd *sub,
                                             VkImage image_handle)
{
   VK_FROM_HANDLE(pvr_image, dst, image_handle);
   if (dst)
      pvr_volcanic_mark_bo_write(sub, dst->vma);
}

static void transfer_mark_dst_buffer_external(struct pvr_volcanic_sub_cmd *sub,
                                              VkBuffer buffer_handle)
{
   VK_FROM_HANDLE(pvr_buffer, dst, buffer_handle);
   if (dst)
      pvr_volcanic_mark_bo_write(sub, dst->vma);
}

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
   transfer_mark_dst_buffer_external(cmd_buffer->current_sub_cmd, dstBuffer);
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
   transfer_mark_dst_image_external(cmd_buffer->current_sub_cmd, dstImage);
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
   transfer_mark_dst_image_external(cmd_buffer->current_sub_cmd, dstImage);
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
   transfer_mark_dst_buffer_external(cmd_buffer->current_sub_cmd, dstBuffer);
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
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!image || !pClearColor || rangeCount == 0U)
      return;
   image = pvr_image_to_handle(pvr_volcanic_fbcdc_storage_access(
      cmd_buffer, pvr_image_from_handle(image), true));
   const bool try_gpu =
      !cmd_buffer->in_render_pass &&
      pvr_volcanic_gpu_transfer_enabled(cmd_buffer->device);
   for (uint32_t i = 0U; i < rangeCount; i++) {
      if (try_gpu &&
          pvr_volcanic_try_gpu_clear_color(cmd_buffer, image, pClearColor,
                                           &pRanges[i]))
         continue;
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE;
      op->dst_image = image;
      op->clear_color = *pClearColor;
      op->clear_range = pRanges[i];
      transfer_mark_dst_image_external(cmd_buffer->current_sub_cmd, image);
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
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!image || !pDepthStencil || rangeCount == 0U)
      return;
   const bool try_gpu =
      !cmd_buffer->in_render_pass &&
      pvr_volcanic_gpu_transfer_enabled(cmd_buffer->device);
   for (uint32_t i = 0U; i < rangeCount; i++) {
      if (try_gpu &&
          pvr_volcanic_try_gpu_clear_ds(cmd_buffer, image, pDepthStencil,
                                        &pRanges[i]))
         continue;
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_CLEAR_DEPTH_STENCIL_IMAGE;
      op->dst_image = image;
      op->clear_ds = *pDepthStencil;
      op->clear_range = pRanges[i];
      transfer_mark_dst_image_external(cmd_buffer->current_sub_cmd, image);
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
   pvr_volcanic_mark_bo_write(cmd_buffer->current_sub_cmd, dst->vma);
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
   transfer_mark_dst_buffer_external(cmd_buffer->current_sub_cmd, dstBuffer);
}

void PVR_PER_ARCH(CmdBlitImage2)(VkCommandBuffer commandBuffer,
                                 const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!pBlitImageInfo || pBlitImageInfo->regionCount == 0U)
      return;
   const VkImage src = pvr_image_to_handle(pvr_volcanic_fbcdc_storage_access(
      cmd_buffer, pvr_image_from_handle(pBlitImageInfo->srcImage), false));
   const VkImage dst = pvr_image_to_handle(pvr_volcanic_fbcdc_storage_access(
      cmd_buffer, pvr_image_from_handle(pBlitImageInfo->dstImage), true));
   const bool try_gpu =
      !cmd_buffer->in_render_pass &&
      pvr_volcanic_gpu_transfer_enabled(cmd_buffer->device);
   for (uint32_t i = 0U; i < pBlitImageInfo->regionCount; i++) {
      if (try_gpu &&
          pvr_volcanic_try_gpu_blit_2d(cmd_buffer,
                                       src,
                                       dst,
                                       &pBlitImageInfo->pRegions[i],
                                       pBlitImageInfo->filter,
                                       VK_FORMAT_UNDEFINED, VK_RESOLVE_MODE_NONE))
         continue;
      struct pvr_volcanic_transfer_op *op =
         pvr_volcanic_transfer_op_begin(cmd_buffer);
      if (!op)
         return;
      op->kind = PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE;
      op->src_image = src;
      op->dst_image = dst;
      op->blit_region = pBlitImageInfo->pRegions[i];
      op->blit_filter = pBlitImageInfo->filter;
      transfer_mark_dst_image_external(cmd_buffer->current_sub_cmd, dst);
   }
}

void pvr_volcanic_resolve_image(struct pvr_volcanic_cmd_buffer *cmd,
                                 VkImage src, VkImage dst, VkFormat format,
                                 const VkImageResolve2 *r,
                                 VkResolveModeFlagBits mode)
{
   src = pvr_image_to_handle(
      pvr_volcanic_fbcdc_storage_access(cmd, pvr_image_from_handle(src), false));
   dst = pvr_image_to_handle(
      pvr_volcanic_fbcdc_storage_access(cmd, pvr_image_from_handle(dst), true));

   const VkImageBlit2 blit = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
      .srcSubresource = r->srcSubresource,
      .dstSubresource = r->dstSubresource,
      .srcOffsets = { r->srcOffset, { r->srcOffset.x + r->extent.width,
                                     r->srcOffset.y + r->extent.height, 1 } },
      .dstOffsets = { r->dstOffset, { r->dstOffset.x + r->extent.width,
                                     r->dstOffset.y + r->extent.height, 1 } },
   };
   if (!pvr_volcanic_try_gpu_blit_2d(cmd, src, dst, &blit, VK_FILTER_NEAREST, format, mode) &&
       cmd->status == VK_SUCCESS)
      cmd->status = vk_error(cmd->device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

void PVR_PER_ARCH(CmdResolveImage2)(VkCommandBuffer commandBuffer,
                                    const VkResolveImageInfo2 *info)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(pvr_image, src, info->srcImage);

   pvr_volcanic_flush_deferred_render(cmd);
   for (unsigned i = 0; i < info->regionCount && cmd->status == VK_SUCCESS; i++)
      pvr_volcanic_resolve_image(cmd, info->srcImage, info->dstImage,
                                 src->vk.format, &info->pRegions[i], VK_RESOLVE_MODE_NONE);
}

/* ------------------------------------------------------------------ */
/* Execution                                                           */
/* ------------------------------------------------------------------ */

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

struct transfer_map {
   struct pvr_volcanic_bo_cpu_view view;
   struct pvr_image *image;
   uint8_t *data;
   VkDeviceSize base_offset;
   VkDeviceSize size;
   struct pvr_bo *fbcdc_staging_bo;
   struct pvr_bo *fbcdc_stencil_bo;
   uint64_t fbcdc_row_pitch;
   uint64_t fbcdc_stencil_pitch;
   uint32_t fbcdc_bpp; /* CPU texels */
   uint32_t fbcdc_xfer_bpp; /* color or depth GPU copies */
   bool fbcdc_staged;
   bool fbcdc_write;
   bool bptc_shadow_only;
};

static bool
buffer_image_copy_span(const VkBufferImageCopy2 *r,
                       const struct pvr_image *image,
                       uint64_t *span_out)
{
   if (!image || !util_is_power_of_two_nonzero(r->imageSubresource.aspectMask))
      return false;

   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, r->imageSubresource.aspectMask);
   const unsigned plane_idx = (unsigned)(plane - image->planes);
   const VkFormat fmt = vk_format_get_plane_format(image->vk.format, plane_idx);
   const unsigned bw = vk_format_get_blockwidth(fmt);
   const unsigned bh = vk_format_get_blockheight(fmt);
   const uint32_t layers = bounded_count(r->imageSubresource.baseArrayLayer,
                                         r->imageSubresource.layerCount,
                                         image->vk.array_layers);
   if (!bw || !bh || !layers || !r->imageExtent.width ||
       !r->imageExtent.height || !r->imageExtent.depth)
      return false;

   const uint32_t ew = block_count(r->imageExtent.width, bw);
   const uint32_t eh = block_count(r->imageExtent.height, bh);
   const uint32_t width = r->bufferRowLength ? block_count(r->bufferRowLength, bw) : ew;
   const uint32_t height = r->bufferImageHeight ? block_count(r->bufferImageHeight, bh) : eh;
   const VkFormat buf_fmt =
      vk_format_get_aspect_format(image->vk.format, r->imageSubresource.aspectMask);
   const unsigned bytes = vk_format_get_blocksize(buf_fmt);
   if (!bytes || width < ew || height < eh)
      return false;

   const uint64_t row_pitch = (uint64_t)width * bytes;
   uint64_t depth_pitch = 0U, layer_pitch = 0U;
   if (__builtin_mul_overflow(row_pitch, height, &depth_pitch) ||
       __builtin_mul_overflow(depth_pitch, r->imageExtent.depth, &layer_pitch))
      return false;

   const uint64_t last_row_end = (uint64_t)(eh - 1U) * row_pitch + (uint64_t)ew * bytes;
   const uint64_t last_layer_end = (uint64_t)(r->imageExtent.depth - 1U) * depth_pitch + last_row_end;
   if ((uint64_t)(layers - 1U) > (UINT64_MAX - last_layer_end) / (layer_pitch ? layer_pitch : 1U))
      return false;

   *span_out = (uint64_t)(layers - 1U) * layer_pitch + last_layer_end;
   return true;
}

static void transfer_op_buffer_range(const struct pvr_volcanic_transfer_op *op,
                                     bool is_src,
                                     VkDeviceSize *offset_out,
                                     VkDeviceSize *size_out,
                                     bool *preserve_out)
{
   *offset_out = 0U;
   *size_out = 0U;
   *preserve_out = true;

   switch (op->kind) {
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER:
      *offset_out = is_src ? op->buffer_region.srcOffset : op->buffer_region.dstOffset;
      *size_out = op->buffer_region.size;
      *preserve_out = is_src;
      break;
   case PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER:
      *offset_out = op->fill_offset;
      *size_out = op->fill_size;
      *preserve_out = false;
      break;
   case PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER:
      *offset_out = op->update_offset;
      *size_out = op->update_size;
      *preserve_out = false;
      break;
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE:
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER: {
      const bool to_image =
         op->kind == PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE;
      if (is_src == to_image) {
         VK_FROM_HANDLE(pvr_image, image,
                        to_image ? op->dst_image : op->src_image);
         uint64_t span = 0U;
         *offset_out = op->buffer_image_region.bufferOffset;
         *size_out =
            buffer_image_copy_span(&op->buffer_image_region, image, &span) ? span : 0U;
      }
      /* Image maps span all mip levels and layers, so destination images
       * must preserve existing bytes outside the copy.
       */
      *preserve_out =
         is_src || to_image ||
         op->buffer_image_region.bufferRowLength != 0U ||
         op->buffer_image_region.bufferImageHeight != 0U;
      break;
   }
   default:
      break;
   }
}

/* A staged buffer view needs the entire union, including gaps and padding.
 * Don't widen an invalid range into a valid view or stage an aliased source
 * across writes. In either case leave the original per-op checks in charge.
 */
static bool upload_run_range(const struct pvr_volcanic_transfer_op *ops,
                             unsigned count,
                             VkDeviceSize *offset,
                             VkDeviceSize *size)
{
   VK_FROM_HANDLE(pvr_buffer, src, ops->src_buffer);
   VK_FROM_HANDLE(pvr_image, dst, ops->dst_image);
   if (!src || !dst || !src->vma || !dst->vma || !src->vma->bo ||
       !dst->vma->bo || src->vma->bo == dst->vma->bo ||
       src->vma->bo_offset > src->vma->bo->size)
      return false;

   const uint64_t avail =
      MIN2(src->vk.size, src->vma->bo->size - src->vma->bo_offset);
   uint64_t first = UINT64_MAX, end = 0;
   for (unsigned i = 0; i < count; i++) {
      const VkBufferImageCopy2 *r = &ops[i].buffer_image_region;
      uint64_t span;
      if (!buffer_image_copy_span(r, dst, &span) ||
          !range_fits(r->bufferOffset, span, avail))
         return false;
      first = MIN2(first, r->bufferOffset);
      end = MAX2(end, r->bufferOffset + span);
   }
   *offset = first;
   *size = end - first;
   return true;
}

static VkResult fbcdc_sync_bo(struct pvr_bo *bo,
                              bool start,
                              bool read,
                              bool write)
{
   if (!bo || !bo->bo)
      return VK_SUCCESS;

#if defined(__aarch64__)
   if (!start && write)
      __asm__ volatile("dsb ish" ::: "memory");
#endif
   const struct pvr_winsys_ops *ops = bo->bo->ws ? bo->bo->ws->ops : NULL;
   if (ops && ops->buffer_cpu_sync)
      return ops->buffer_cpu_sync(bo->bo, start, read, write);
   return VK_SUCCESS;
}

static VkResult fbcdc_run_staging_xfer(struct pvr_device *device,
                                       struct pvr_queue *queue,
                                       struct pvr_image *image,
                                       struct pvr_bo *staging_bo,
                                       struct pvr_bo *stencil_bo,
                                       uint64_t row_pitch,
                                       uint64_t stencil_pitch,
                                       uint32_t bpp,
                                       bool to_image)
{
   if (!queue || (to_image && !queue->gfx_ctx))
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);

   const uint32_t w = image->vk.extent.width;
   const uint32_t h = image->vk.extent.height;
   if (w == 0U || h == 0U || bpp == 0U || (row_pitch % bpp) != 0U)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   VkDevice dev_h = pvr_device_to_handle(device);
   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = queue->vk.queue_family_index,
   };
   VkCommandPool pool = VK_NULL_HANDLE;
   VkResult res = vk_common_CreateCommandPool(dev_h, &cpci, NULL, &pool);
   if (res != VK_SUCCESS)
      return res;

   const VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   };
   VkCommandBuffer cb_h = VK_NULL_HANDLE;
   res = PVR_PER_ARCH(AllocateCommandBuffers)(dev_h, &cbai, &cb_h);
   if (res != VK_SUCCESS) {
      vk_common_DestroyCommandPool(dev_h, pool, NULL);
      return res;
   }

   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   res = PVR_PER_ARCH(BeginCommandBuffer)(cb_h, &bi);
   if (res != VK_SUCCESS) {
      vk_common_DestroyCommandPool(dev_h, pool, NULL);
      return res;
   }

   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, cb_h);
   cmd_buffer->prof_origin = to_image ? PVR_KICK_ORIGIN_B2I : PVR_KICK_ORIGIN_I2B;
   struct pvr_buffer staging_buf = {
      .vk = { .size = staging_bo->bo->size - staging_bo->vma->bo_offset },
      .vma = staging_bo->vma,
      .dev_addr = staging_bo->vma->dev_addr,
   };
   const VkImageAspectFlags primary_aspect =
      stencil_bo ? VK_IMAGE_ASPECT_DEPTH_BIT : image->vk.aspects;
   const VkBufferImageCopy2 primary_region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .bufferOffset = 0U,
      .bufferRowLength = (uint32_t)(row_pitch / bpp),
      .bufferImageHeight = h,
      .imageSubresource = {
         .aspectMask = primary_aspect,
         .mipLevel = 0U,
         .baseArrayLayer = 0U,
         .layerCount = image->vk.array_layers,
      },
      .imageOffset = { 0, 0, 0 },
      .imageExtent = { w, h, 1U },
   };

   bool ok = to_image
      ? pvr_volcanic_try_gpu_fbcdc_b2i(cmd_buffer, &staging_buf, image, &primary_region)
      : pvr_volcanic_try_gpu_fbcdc_i2b(cmd_buffer, &staging_buf, image, &primary_region);

   if (ok && stencil_bo) {
      struct pvr_buffer stencil_buf = {
         .vk = { .size = stencil_bo->bo->size - stencil_bo->vma->bo_offset },
         .vma = stencil_bo->vma,
         .dev_addr = stencil_bo->vma->dev_addr,
      };
      const VkBufferImageCopy2 stencil_region = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .bufferOffset = 0U,
         .bufferRowLength = (uint32_t)stencil_pitch,
         .bufferImageHeight = h,
         .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT,
            .mipLevel = 0U,
            .baseArrayLayer = 0U,
            .layerCount = 1U,
         },
         .imageOffset = { 0, 0, 0 },
         .imageExtent = { w, h, 1U },
      };
      ok = to_image
         ? pvr_volcanic_try_gpu_fbcdc_b2i(cmd_buffer, &stencil_buf, image, &stencil_region)
         : pvr_volcanic_try_gpu_fbcdc_i2b(cmd_buffer, &stencil_buf, image, &stencil_region);
   }

   if (!ok) {
      PVR_PER_ARCH(EndCommandBuffer)(cb_h);
      vk_common_DestroyCommandPool(dev_h, pool, NULL);
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   }

   res = PVR_PER_ARCH(EndCommandBuffer)(cb_h);
   if (res == VK_SUCCESS)
      res = pvr_volcanic_run_internal_cmd_buffer(device, queue, cmd_buffer);
   if (res == VK_SUCCESS && to_image && device->ws->ops->fbsc_invalidate) {
      const uint64_t mask = pvr_volcanic_fbcdc_inval_mask(
         image->fbcdc.slot_index, image->fbcdc.is_large);
      res = device->ws->ops->fbsc_invalidate(device->ws, mask);
      if (res == VK_SUCCESS && stencil_bo && image->fbcdc.split_ds) {
         const uint64_t s_mask = pvr_volcanic_fbcdc_inval_mask(
            image->fbcdc.stencil.slot_index, image->fbcdc.stencil.is_large);
         res = device->ws->ops->fbsc_invalidate(device->ws, s_mask);
      }
   }

   vk_common_DestroyCommandPool(dev_h, pool, NULL);
   return res;
}

/* Convert between the staged aspects and the CPU's packed texels: D24S8, or
 * Z32_FLOAT_S8X24 for D32S8. The depth copies use the row pitch of the packed
 * texels, so D32S8 rows can be expanded and compacted in place.
 */
static void fbcdc_pack_staged_stencil(struct transfer_map *map)
{
   const uint32_t w = map->image->vk.extent.width;
   for (uint32_t y = 0U; y < map->image->vk.extent.height; y++) {
      uint32_t *d = (uint32_t *)((uint8_t *)map->fbcdc_staging_bo->bo->map +
                                 y * map->fbcdc_row_pitch);
      const uint8_t *s = (const uint8_t *)map->fbcdc_stencil_bo->bo->map +
                         y * map->fbcdc_stencil_pitch;
      if (map->fbcdc_bpp == 8U) {
         for (uint32_t x = w; x-- > 0U;) {
            const uint32_t depth = d[x];
            d[2U * x + 1U] = s[x];
            d[2U * x] = depth;
         }
      } else {
         for (uint32_t x = 0U; x < w; x++)
            d[x] = (d[x] & 0x00ffffffU) | ((uint32_t)s[x] << 24);
      }
   }
}

static void fbcdc_unpack_staged_stencil(struct transfer_map *map)
{
   const uint32_t w = map->image->vk.extent.width;
   for (uint32_t y = 0U; y < map->image->vk.extent.height; y++) {
      uint32_t *d = (uint32_t *)((uint8_t *)map->fbcdc_staging_bo->bo->map +
                                 y * map->fbcdc_row_pitch);
      uint8_t *s = (uint8_t *)map->fbcdc_stencil_bo->bo->map +
                   y * map->fbcdc_stencil_pitch;
      if (map->fbcdc_bpp == 8U) {
         for (uint32_t x = 0U; x < w; x++) {
            s[x] = (uint8_t)d[2U * x + 1U];
            d[x] = d[2U * x];
         }
      } else {
         for (uint32_t x = 0U; x < w; x++)
            s[x] = (uint8_t)(d[x] >> 24);
      }
   }
}

static VkResult transfer_map_fbcdc(struct pvr_device *device,
                                   struct pvr_queue *queue,
                                   struct pvr_image *image,
                                   bool write,
                                   bool preserve_existing,
                                   struct transfer_map *map)
{
   /* Never map raw FBCDC headers + compressed payload directly as texels.
    * Stage through a clean uncompressed linear BO using GPU FBCDC i2b/b2i.
    */
   const bool has_stencil = image->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ||
                            image->fbcdc.split_ds;
   if (!pvr_volcanic_gpu_transfer_enabled(device) || !queue ||
       (write && !queue->gfx_ctx) ||
       image->vk.image_type != VK_IMAGE_TYPE_2D ||
       image->vk.mip_levels != 1U ||
       image->vk.array_layers == 0U ||
       (image->vk.array_layers != 1U && has_stencil) ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->plane_count != 1U)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   uint32_t mode = 0U, bpp = 0U;
   if (!pvr_volcanic_fbcdc_gpu_transfer_info(pvr_image_get_plane_format(image, 0),
                                             &mode, &bpp))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   (void)mode;
   const uint32_t xfer_bpp = bpp;
   if (image->fbcdc.split_ds)
      bpp = vk_format_get_blocksize(image->vk.format);

   const uint32_t w = image->vk.extent.width;
   const uint32_t h = image->vk.extent.height;
   if (w == 0U || h == 0U || bpp == 0U || w > (UINT32_MAX - 15U) / bpp)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   const uint64_t row_pitch = align64((uint64_t)w * bpp, 16U);
   uint64_t layer_size = 0U;
   uint64_t staging_size = 0U;
   if (row_pitch > UINT32_MAX ||
       __builtin_mul_overflow(row_pitch, (uint64_t)h, &layer_size) ||
       __builtin_mul_overflow(layer_size, (uint64_t)image->vk.array_layers,
                              &staging_size) ||
       staging_size == 0U || staging_size > SIZE_MAX)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   uint64_t stencil_pitch = 0U;
   uint64_t stencil_size = 0U;
   if (has_stencil) {
      if (w > UINT32_MAX - 15U)
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      stencil_pitch = align64((uint64_t)w, 16U);
      if (__builtin_mul_overflow(stencil_pitch, (uint64_t)h, &stencil_size) ||
          stencil_size == 0U || stencil_size > SIZE_MAX)
         return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   struct pvr_bo *staging_bo = NULL;
   VkResult res = pvr_bo_alloc(device,
                               device->heaps.general_heap,
                               staging_size,
                               16U,
                               PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                                  PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                               &staging_bo);
   if (res != VK_SUCCESS)
      return res;

   struct pvr_bo *stencil_bo = NULL;
   if (has_stencil) {
      res = pvr_bo_alloc(device,
                         device->heaps.general_heap,
                         stencil_size,
                         16U,
                         PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                            PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                         &stencil_bo);
      if (res != VK_SUCCESS) {
         pvr_bo_free(device, staging_bo);
         return res;
      }
   }

   map->image = image;
   map->fbcdc_staging_bo = staging_bo;
   map->fbcdc_stencil_bo = stencil_bo;
   map->fbcdc_row_pitch = row_pitch;
   map->fbcdc_stencil_pitch = stencil_pitch;
   map->fbcdc_bpp = bpp;
   map->fbcdc_xfer_bpp = xfer_bpp;

   const bool load_existing = !write || preserve_existing;
   if (load_existing) {
      res = fbcdc_run_staging_xfer(device,
                                   queue,
                                   image,
                                   staging_bo,
                                   stencil_bo,
                                   row_pitch,
                                   stencil_pitch,
                                   xfer_bpp,
                                   false);
      if (res == VK_SUCCESS)
         res = fbcdc_sync_bo(staging_bo, true, true, write);
      if (res == VK_SUCCESS && stencil_bo) {
         res = fbcdc_sync_bo(stencil_bo, true, true, write);
         if (res == VK_SUCCESS)
            fbcdc_pack_staged_stencil(map);
      }
   } else {
      res = fbcdc_sync_bo(staging_bo, true, false, true);
      if (res == VK_SUCCESS && stencil_bo)
         res = fbcdc_sync_bo(stencil_bo, true, false, true);
   }

   if (res != VK_SUCCESS) {
      if (stencil_bo)
         pvr_bo_free(device, stencil_bo);
      pvr_bo_free(device, staging_bo);
      memset(map, 0, sizeof(*map));
      return res;
   }

   map->data = (uint8_t *)staging_bo->bo->map;
   map->base_offset = 0U;
   map->size = staging_size;
   map->fbcdc_staged = true;
   map->fbcdc_write = write;
   return VK_SUCCESS;
}

static VkResult transfer_map(struct pvr_device *device,
                             struct pvr_queue *queue,
                             VkBuffer buffer_handle,
                             VkImage image_handle,
                             VkDeviceSize req_offset,
                             VkDeviceSize req_size,
                             bool write,
                             bool preserve_existing,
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

   if (image && image->fbcdc.bound) {
      PVR_DIAG_XFER_RSN_ADD(write ? PVR_DIAG_XFER_FBCDC_DST
                                  : PVR_DIAG_XFER_FBCDC_SRC);
      return transfer_map_fbcdc(device, queue, image, write, preserve_existing, map);
   }

   struct pvr_winsys_bo *bo = vma->bo;
   const VkDeviceSize avail_size = MIN2(bo->size - vma->bo_offset,
                                        image ? image->total_size : buffer->vk.size);
   VkDeviceSize map_offset = 0U;
   VkDeviceSize map_size = avail_size;
   uint64_t dev_addr = image ? image->dev_addr.addr : buffer->dev_addr.addr;

   if (!bo->cpu_accessible) {
      if (image) {
         map_offset = 0U;
         map_size = avail_size;
      } else if (req_size == 0U || req_offset > avail_size ||
                 req_size > avail_size - req_offset) {
         /* Out-of-bounds or zero-length range: execute_op validates and fails cleanly. */
         map->image = NULL;
         map->data = NULL;
         map->base_offset = 0U;
         map->size = 0U;
         return VK_SUCCESS;
      } else {
         map_offset = req_offset;
         map_size = req_size;
      }
   }

   VkResult result = pvr_volcanic_bo_cpu_view_map(device,
                                                  queue,
                                                  bo,
                                                  dev_addr + map_offset,
                                                  vma->bo_offset + map_offset,
                                                  map_size,
                                                  write,
                                                  preserve_existing,
                                                  &map->view);
   if (result != VK_SUCCESS)
      return result;

   map->image = image;
   map->data = (uint8_t *)map->view.data;
   map->base_offset = map_offset;
   map->size = map_size;
   return VK_SUCCESS;
}

static VkResult transfer_unmap(struct pvr_device *device,
                               struct pvr_queue *queue,
                               struct transfer_map *map,
                               bool modified,
                               bool *accepted_out)
{
   if (map->fbcdc_staged) {
      VkResult res = VK_SUCCESS;
      const bool do_writeback = map->fbcdc_write && modified;
      if (do_writeback) {
         if (map->fbcdc_stencil_bo) {
            fbcdc_unpack_staged_stencil(map);
            res = fbcdc_sync_bo(map->fbcdc_stencil_bo, false, false, true);
         }
         if (res == VK_SUCCESS)
            res = fbcdc_sync_bo(map->fbcdc_staging_bo, false, false, true);
         if (res == VK_SUCCESS) {
            res = fbcdc_run_staging_xfer(device,
                                         queue,
                                         map->image,
                                         map->fbcdc_staging_bo,
                                         map->fbcdc_stencil_bo,
                                         map->fbcdc_row_pitch,
                                         map->fbcdc_stencil_pitch,
                                         map->fbcdc_xfer_bpp,
                                         true);
         }
         if (res == VK_SUCCESS && accepted_out)
            *accepted_out = true;
      } else {
         res = fbcdc_sync_bo(map->fbcdc_staging_bo, false, true, map->fbcdc_write);
         if (map->fbcdc_stencil_bo) {
            VkResult sres =
               fbcdc_sync_bo(map->fbcdc_stencil_bo, false, true, map->fbcdc_write);
            if (res == VK_SUCCESS)
               res = sres;
         }
      }
      if (map->fbcdc_stencil_bo) {
         pvr_bo_free(device, map->fbcdc_stencil_bo);
         map->fbcdc_stencil_bo = NULL;
      }
      pvr_bo_free(device, map->fbcdc_staging_bo);
      map->fbcdc_staging_bo = NULL;
      map->data = NULL;
      map->fbcdc_staged = false;
      return res;
   }
   if (map->bptc_shadow_only) {
      if (modified) {
#if defined(__aarch64__)
         __asm__ volatile("dsb ish" ::: "memory");
#endif
         if (accepted_out)
            *accepted_out = true;
      }
      map->image = NULL;
      map->data = NULL;
      map->bptc_shadow_only = false;
      return VK_SUCCESS;
   }
   return pvr_volcanic_bo_cpu_view_unmap(device, queue, &map->view, accepted_out);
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

   if (map->fbcdc_staged) {
      if (sub->mipLevel != 0U ||
          sub->baseArrayLayer >= image->vk.array_layers ||
          s->layers == 0U ||
          s->layers > image->vk.array_layers - sub->baseArrayLayer ||
          s->extent.depth != 1U || s->bw != 1U || s->bh != 1U ||
          s->bytes != map->fbcdc_bpp)
         return false;
      s->row_pitch = map->fbcdc_row_pitch;
      s->depth_pitch = map->fbcdc_row_pitch * s->extent.height;
      s->layer_pitch = s->depth_pitch;
      s->sample_pitch = s->depth_pitch;
      s->twiddled = false;
      s->twiddled_3d = false;
      const uint64_t base_off = (uint64_t)sub->baseArrayLayer * s->layer_pitch;
      const uint64_t span = (uint64_t)s->layers * s->layer_pitch;
      if (!range_fits(base_off, span, map->size))
         return false;
      s->base = map->data + base_off;
      return true;
   }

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

   s->base = map->bptc_shadow_only ? NULL : map->data + layout.offset;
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

/* Volcanic interleaves X before Y both inside each 4x4 slice of a
 * 4x4x4 cube and between cubes, as it does for 2D Morton addresses.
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
         if (bit < s->twiddled_extent.width)
            index |= (uint64_t)!!(x & bit) << shift++;
         if (bit < s->twiddled_extent.height)
            index |= (uint64_t)!!(y & bit) << shift++;
      }
      return index;
   }

   uint64_t index = (x & 1) | ((y & 1) << 1) | ((x & 2) << 1) | ((y & 2) << 2) |
                    ((z & 3) << 4);
   unsigned shift = 6;
   for (uint64_t bit = 4;
        bit < MAX3(s->twiddled_extent.width,
                   s->twiddled_extent.height,
                   s->twiddled_extent.depth);
        bit <<= 1) {
      if (bit < s->twiddled_extent.width)
         index |= (uint64_t)!!(x & bit) << shift++;
      if (bit < s->twiddled_extent.height)
         index |= (uint64_t)!!(y & bit) << shift++;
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
   if (!extent.width || !extent.height)
      return;

   /* Reading a single aspect (e.g. D32_SFLOAT_S8_UINT depth or stencil) out of
    * a linear packed surface via CPU_UNCACHED_WC staging memory is drastically
    * slower per pixel than one sequential row memcpy() into cached memory.
    */
   if (!src->twiddled && !dst->twiddled && src->copy_bytes != src->bytes) {
      size_t row_bytes = 0;
      uint8_t stack_buf[4096];
      uint8_t *row_buf = NULL;
      uint8_t *heap_buf = NULL;

      if (!__builtin_mul_overflow((size_t)extent.width,
                                  (size_t)src->bytes,
                                  &row_bytes)) {
         if (row_bytes <= sizeof(stack_buf))
            row_buf = stack_buf;
         else
            heap_buf = row_buf = malloc(row_bytes);
      }

      if (row_buf) {
         const unsigned sbytes = src->bytes;
         const unsigned dbytes = dst->bytes;
         const unsigned copy_bytes = src->copy_bytes;
         const unsigned comp_off = src->component_offset;

         for (uint32_t y = 0; y < extent.height; y++) {
            const uint8_t *srow =
               surface_ptr(src, sl, so.z, so.y + y, so.x) - comp_off;
            uint8_t *drow = surface_ptr(dst, dl, doff.z, doff.y + y, doff.x);
            memcpy(row_buf, srow, row_bytes);

            if (copy_bytes == 4 && dbytes == 4) {
               for (uint32_t x = 0; x < extent.width; x++) {
                  memcpy(drow + (size_t)x * 4,
                         row_buf + (size_t)x * sbytes + comp_off,
                         4);
               }
            } else if (copy_bytes == 1 && dbytes == 1) {
               for (uint32_t x = 0; x < extent.width; x++)
                  drow[x] = row_buf[(size_t)x * sbytes + comp_off];
            } else {
               for (uint32_t x = 0; x < extent.width; x++) {
                  memcpy(drow + (size_t)x * dbytes,
                         row_buf + (size_t)x * sbytes + comp_off,
                         copy_bytes);
               }
            }
         }
         free(heap_buf);
         return;
      }
   }

   const uint32_t step = src->twiddled || dst->twiddled ||
                               src->copy_bytes != src->bytes ||
                               dst->copy_bytes != dst->bytes
                            ? 1
                            : extent.width;
   for (uint32_t y = 0; y < extent.height; y++) {
      for (uint32_t x = 0; x < extent.width; x += step) {
         memmove(surface_ptr(dst, dl, doff.z, doff.y + y, doff.x + x),
                 surface_ptr(src, sl, so.z, so.y + y, so.x + x),
                 (size_t)step * src->copy_bytes);
      }
   }
}

static inline void bptc_store_block(const struct transfer_surface *dst,
                                    uint32_t layer, uint32_t z,
                                    uint32_t tx, uint32_t ty,
                                    uint32_t bw, uint32_t bh,
                                    const uint8_t *rgba, unsigned cpp,
                                    uint8_t *tile)
{
   /* In both twiddled layouts a complete, block-aligned 4x4 slice is
    * contiguous. Its four 2x2 quads are in X-first Morton order.
    */
   if (dst->twiddled && bw == 4 && bh == 4) {
      uint8_t *out = tile ? tile : surface_ptr(dst, layer, z, ty, tx);
      for (unsigned y = 0; y < 4; y += 2) {
         for (unsigned x = 0; x < 4; x += 2) {
            memcpy(out, rgba + (y * 4 + x) * cpp, 2 * cpp);
            memcpy(out + 2 * cpp, rgba + ((y + 1) * 4 + x) * cpp, 2 * cpp);
            out += 4 * cpp;
         }
      }
      return;
   }

   for (unsigned y = 0; y < bh; y++) {
      for (unsigned x = 0; x < bw; x++) {
         memcpy(surface_ptr(dst, layer, z, ty + y, tx + x),
                rgba + (y * 4 + x) * cpp, cpp);
      }
   }
}

static inline void bptc_pack_half(uint16_t *dst, const float *src)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
   /* BC6H expands half values to float. Only use the hardware conversion
    * when it round-trips every bit, including signed zeros and NaN payloads.
    */
   const float32x4_t rgba = vld1q_f32(src);
   const float16x4_t half = vcvt_f16_f32(rgba);
   const float32x4_t check = vcvt_f32_f16(half);
   if (vminvq_u32(vceqq_u32(vreinterpretq_u32_f32(check),
                            vreinterpretq_u32_f32(rgba)))) {
      vst1_u16(dst, vreinterpret_u16_f16(half));
      return;
   }
#endif
   for (unsigned c = 0; c < 4; c++)
      dst[c] = _mesa_float_to_half(src[c]);
}

static void bptc_decode_block(VkFormat fmt,
                              const uint8_t *blk,
                              uint32_t bw,
                              uint32_t bh,
                              const struct transfer_surface *dst,
                              uint32_t layer,
                              uint32_t z,
                              uint32_t tx,
                              uint32_t ty,
                              uint8_t *tile)
{
   if (fmt == VK_FORMAT_BC7_UNORM_BLOCK || fmt == VK_FORMAT_BC7_SRGB_BLOCK) {
      uint8_t rgba8[4U * 4U * 4U];
      if (fmt == VK_FORMAT_BC7_SRGB_BLOCK)
         util_format_bptc_srgba_unpack_rgba_8unorm(rgba8, 16U, blk, 16U, bw, bh);
      else
         util_format_bptc_rgba_unorm_unpack_rgba_8unorm(rgba8, 16U, blk, 16U, bw, bh);

      bptc_store_block(dst, layer, z, tx, ty, bw, bh, rgba8, 4, tile);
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
         bptc_pack_half(&rgba16[px * 4U], &rgbaf[px * 4U]);
      }
   }
   bptc_store_block(dst, layer, z, tx, ty, bw, bh,
                    (const uint8_t *)rgba16, 8, tile);
}

struct bptc_region {
   struct transfer_surface compressed, shadow, upload;
   VkFormat format;
   VkOffset3D origin;
   VkExtent3D extent;
   uint64_t rows;
};

struct bptc_decode {
   const struct bptc_region *regions;
   uint64_t rows, next_row;
};

static int bptc_decode_rows(void *data)
{
   struct bptc_decode *batch = data;
   const struct bptc_region *job = batch->regions;
   uint64_t first = 0;

   for (;;) {
      const uint64_t index = p_atomic_fetch_add(&batch->next_row, 1);
      if (index >= batch->rows)
         return 0;

      /* Each worker claims increasing indices, so its cursor only advances. */
      while (index - first >= job->rows) {
         first += job->rows;
         job++;
      }
      const uint64_t row = index - first;
      const VkExtent3D extent = job->extent;
      const VkOffset3D origin = job->origin;
      const uint64_t slice = row / extent.height;
      const uint32_t layer = slice / extent.depth;
      const uint32_t bz = slice % extent.depth;
      const uint32_t by = row % extent.height;
      const uint32_t z = origin.z + bz;
      const uint32_t ty = (origin.y + by) * 4;
      const uint32_t bh = MIN2(4U, job->shadow.extent.height - ty);

      /* In matching 2D layouts each compressed block and its 4x4 shadow
       * tile have the same Morton index. Compute the row once and increment
       * just the interleaved X bits, even for rectangular mips.
       */
      const struct transfer_surface *s = &job->compressed;
      const struct transfer_surface *d = &job->shadow;
      const bool paired =
         s->twiddled && !s->twiddled_3d && d->twiddled && !d->twiddled_3d &&
         d->twiddled_extent.width == 4 * s->twiddled_extent.width &&
         d->twiddled_extent.height == 4 * s->twiddled_extent.height;
      uint64_t xmask = 0, xbits = 0, ybits = 0;
      if (paired) {
         xmask = twiddled_block(s, s->twiddled_extent.width - 1, 0, 0);
         xbits = twiddled_block(s, origin.x, 0, 0);
         ybits = twiddled_block(s, 0, origin.y + by, 0);
      }

      /* Stage adjacent upload blocks together. Use the same bytes for the
       * compressed plane and the unpacker, without reading back the stores.
       * Image copies have already populated the compressed plane.
       */
      uint8_t blocks[32][16];
      for (uint32_t x = 0; x < extent.width; x += ARRAY_SIZE(blocks)) {
         const uint32_t count = MIN2(ARRAY_SIZE(blocks), extent.width - x);
         if (job->upload.base) {
            memcpy(blocks, surface_ptr(&job->upload, layer, bz, by, x),
                   count * sizeof(blocks[0]));
         }
         for (uint32_t i = 0; i < count; i++) {
            const uint32_t bx = origin.x + x + i;
            const uint32_t tx = bx * 4;
            const uint32_t bw = MIN2(4U, job->shadow.extent.width - tx);
            uint8_t *block = NULL, *tile = NULL;
            if (paired) {
               const uint64_t offset = (xbits | ybits) * 16;
               if (s->base)
                  block = s->base + layer * s->layer_pitch + offset;
               tile = d->base + layer * d->layer_pitch + offset * d->bytes;
               /* Subtracting the mask carries across the missing Y bits. */
               xbits = (xbits - xmask) & xmask;
            } else if (s->base) {
               block = surface_ptr(s, layer, z, origin.y + by, bx);
            }
            if (job->upload.base) {
               if (block)
                  memcpy(block, blocks[i], sizeof(blocks[i]));
            } else {
               memcpy(blocks[i], block, sizeof(blocks[i]));
            }
            bptc_decode_block(job->format, blocks[i], bw, bh, &job->shadow,
                              layer, z, tx, ty, tile);
         }
      }
   }
}

static void bptc_decode_regions(const struct bptc_region *regions, unsigned count)
{
   struct pvr_diag_op_token diag_tok =
      PVR_DIAG_OP_BEGIN(PVR_DIAG_OP_BPTC_TRANSCODE);
   struct bptc_decode job = { .regions = regions };
   uint64_t blocks = 0;
   for (unsigned i = 0; i < count; i++) {
      job.rows += regions[i].rows;
      blocks += regions[i].rows * regions[i].extent.width;
   }

   /* Each block row owns disjoint bytes in both planes. Keep small copies
    * serial, and let the caller drain the same work even if creation fails.
    * All workers must finish before the transfer mappings can be released.
    */
   thrd_t threads[5];
   unsigned started = 0;
   if (blocks >= 512 * 1024) {
      const unsigned cpus = util_get_cpu_caps()->nr_cpus;
      while (started < ARRAY_SIZE(threads) && started + 1 < cpus &&
             started + 1 < job.rows) {
         if (thrd_create(&threads[started], bptc_decode_rows, &job) != thrd_success)
            break;
         started++;
      }
   }
   bptc_decode_rows(&job);
   for (unsigned i = 0; i < started; i++)
      thrd_join(threads[i], NULL);
   PVR_DIAG_OP_END(diag_tok);
}

static bool
bptc_b2i_shadow_only(const struct pvr_image *img)
{
   return img && img->has_bptc_shadow &&
          img->bptc_shadow_bo && img->bptc_shadow_bo->bo &&
          img->bptc_shadow_bo->bo->map &&
          (img->vk.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0U &&
          (img->vk.create_flags &
           (VK_IMAGE_CREATE_ALIAS_BIT |
            VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT)) == 0U;
}

static bool bptc_decode_shadow_region(const struct transfer_map *map,
                                      const struct transfer_surface *upload,
                                      const VkImageSubresourceLayers *sub,
                                      uint32_t layer_count,
                                      VkOffset3D block_origin,
                                      VkExtent3D block_extent,
                                      struct bptc_region *deferred)
{
   const struct pvr_image *image = map->image;
   if (!image || !image->has_bptc_shadow || !layer_count ||
       !block_extent.width || !block_extent.height || !block_extent.depth)
      return true;

   const VkFormat src_fmt = image->vk.format;
   const VkFormat shadow_fmt = pvr_volcanic_bptc_shadow_format(src_fmt);
   /* Only the blocks may be staged. The private BO stays CPU mapped;
    * transfer_unmap orders these stores before subsequent GPU work on both
    * the direct and staging paths.
    */
   const struct transfer_map shadow = {
      .image = map->image,
      .data = image->bptc_shadow_bo->bo->map,
      .size = image->bptc_shadow_plane.size,
   };
   struct bptc_region job = {
      .format = src_fmt,
      .origin = block_origin,
      .extent = block_extent,
   };
   if (!image_surface(map, sub, &job.compressed) ||
       !image_surface_plane(&shadow,
                            sub,
                            &image->bptc_shadow_plane,
                            image->bptc_shadow_memlayout,
                            0,
                            shadow_fmt,
                            &job.shadow))
      return false;

   job.rows = (uint64_t)MIN2(layer_count, job.compressed.layers) *
              block_extent.depth * block_extent.height;

   if (upload)
      job.upload = *upload;
   if (deferred)
      *deferred = job;
   else
      bptc_decode_regions(&job, 1);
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
                                  NULL,
                                  &r->dstSubresource,
                                  dst_3d ? 1U : slices,
                                  doff,
                                  (VkExtent3D){ extent.width,
                                                extent.height,
                                                dst_3d ? slices : 1U },
                                  NULL))
      return VK_ERROR_UNKNOWN;
   return VK_SUCCESS;
}

static VkResult exec_buffer_image_copy(const VkBufferImageCopy2 *r,
                                       const struct transfer_map *buffer,
                                       const struct transfer_map *image,
                                       bool to_image,
                                       bool *modified_out,
                                       struct bptc_region *deferred)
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
   if (r->bufferOffset < buffer->base_offset)
      return VK_ERROR_UNKNOWN;
   uint64_t buf_rel_offset = r->bufferOffset - buffer->base_offset;
   if (!range_fits(buf_rel_offset, last_layer_end, buffer->size) ||
       img.layers - 1 >
          (buffer->size - buf_rel_offset - last_layer_end) / buf.layer_pitch)
      return VK_ERROR_UNKNOWN;

   buf.base = buffer->data + buf_rel_offset;
   if (to_image && image->image->has_bptc_shadow) {
      if (modified_out)
         *modified_out = true;
      return bptc_decode_shadow_region(image, &buf, &r->imageSubresource,
                                       img.layers, origin, extent, deferred)
                ? VK_SUCCESS
                : VK_ERROR_UNKNOWN;
   }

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
   return VK_SUCCESS;
}

/* Prepare without writing either plane. On overlap, allocation failure or
 * invalid geometry, replay in order to retain the first error and all writes
 * preceding it. In particular, different rectangles may share a subresource.
 */
static bool try_bptc_upload_run(struct pvr_device *device,
                                const struct pvr_volcanic_transfer_op *ops,
                                unsigned count,
                                const struct transfer_map *src,
                                const struct transfer_map *dst)
{
   const struct vk_image *image = &dst->image->vk;
   const unsigned subresources = image->mip_levels * image->array_layers;
   if (count > subresources)
      return false;

   VK_MULTIALLOC(ma);
   struct bptc_region *regions;
   BITSET_WORD *seen;
   vk_multialloc_add(&ma, &regions, struct bptc_region, count);
   vk_multialloc_add(&ma, &seen, BITSET_WORD, BITSET_WORDS(subresources));
   if (!vk_multialloc_zalloc(&ma, &device->vk.alloc,
                             VK_SYSTEM_ALLOCATION_SCOPE_COMMAND))
      return false;

   bool ready = true;
   for (unsigned i = 0; i < count; i++) {
      const VkBufferImageCopy2 *r = &ops[i].buffer_image_region;
      if (exec_buffer_image_copy(r, src, dst, true, NULL, &regions[i]) !=
          VK_SUCCESS) {
         ready = false;
         break;
      }
      const VkImageSubresourceLayers *sub = &r->imageSubresource;
      const unsigned first =
         sub->mipLevel * image->array_layers + sub->baseArrayLayer;
      const unsigned layers = regions[i].compressed.layers;
      if (BITSET_TEST_COUNT(seen, first, layers)) {
         ready = false;
         break;
      }
      BITSET_SET_COUNT(seen, first, layers);
   }
   if (ready)
      bptc_decode_regions(regions, count);
   vk_free(&device->vk.alloc, regions);
   return ready;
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
         /* Parse the bit fields from local memory, not the image mapping. */
         uint8_t block[16];
         assert(s->bytes == 8 || s->bytes == 16);
         memcpy(block, p, s->bytes);
         _mesa_unpack_etc2_format(src->block, 4 * cpp, block, s->bytes,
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

static void
diag_record_xfer_op(enum pvr_volcanic_transfer_op_kind kind)
{
   switch (kind) {
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER:
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_CB);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE:
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_CI);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE:
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_B2I);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER:
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_I2B);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE:
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_CC);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_CLEAR_DEPTH_STENCIL_IMAGE:
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_CDS);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER:
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_FB);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER:
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_UB);
      break;
   case PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE:
      PVR_DIAG_XFER_RSN_ADD(PVR_DIAG_XFER_BLT);
      break;
   }
}

static VkResult execute_op(const struct pvr_volcanic_transfer_op *op,
                           const struct transfer_map *src,
                           const struct transfer_map *dst,
                           bool *modified_out)
{
   diag_record_xfer_op(op->kind);
   switch (op->kind) {
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER: {
      const VkBufferCopy2 *r = &op->buffer_region;
      if (r->srcOffset < src->base_offset || r->dstOffset < dst->base_offset)
         return VK_ERROR_UNKNOWN;
      const uint64_t src_off = r->srcOffset - src->base_offset;
      const uint64_t dst_off = r->dstOffset - dst->base_offset;
      if (!range_fits(src_off, r->size, src->size) ||
          !range_fits(dst_off, r->size, dst->size))
         return VK_ERROR_UNKNOWN;
      if (modified_out && r->size > 0)
         *modified_out = true;
      if (r->size > 0)
         memmove(dst->data + dst_off, src->data + src_off, r->size);
      break;
   }
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE:
      return exec_image_copy(&op->image_region, src, dst, modified_out);
   case PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE:
      return exec_buffer_image_copy(&op->buffer_image_region, src, dst, true,
                                    modified_out, NULL);
   case PVR_VOLCANIC_TRANSFER_OP_COPY_IMAGE_TO_BUFFER:
      return exec_buffer_image_copy(&op->buffer_image_region, dst, src, false,
                                    modified_out, NULL);
   case PVR_VOLCANIC_TRANSFER_OP_CLEAR_COLOR_IMAGE:
      return exec_clear(op, dst, modified_out);
   case PVR_VOLCANIC_TRANSFER_OP_CLEAR_DEPTH_STENCIL_IMAGE:
      return exec_clear_ds(op, dst, modified_out);
   case PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER: {
      if (op->fill_offset < dst->base_offset)
         return VK_ERROR_UNKNOWN;
      const uint64_t dst_off = op->fill_offset - dst->base_offset;
      if (!range_fits(dst_off, op->fill_size, dst->size) ||
          op->fill_size % 4)
         return VK_ERROR_UNKNOWN;
      if (modified_out && op->fill_size > 0)
         *modified_out = true;
      if (op->fill_size > 0) {
         uint8_t *p = dst->data + dst_off;
         if (op->fill_data == 0U) {
            memset(p, 0, op->fill_size);
         } else {
            const uint64_t fill64 =
               (uint64_t)op->fill_data | ((uint64_t)op->fill_data << 32);
            uint64_t rem = op->fill_size;
            while (rem >= 8U) {
               memcpy(p, &fill64, 8U);
               p += 8U;
               rem -= 8U;
            }
            if (rem >= 4U)
               memcpy(p, &op->fill_data, 4U);
         }
      }
      break;
   }
   case PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER: {
      if (op->update_offset < dst->base_offset)
         return VK_ERROR_UNKNOWN;
      const uint64_t dst_off = op->update_offset - dst->base_offset;
      if (!range_fits(dst_off, op->update_size, dst->size))
         return VK_ERROR_UNKNOWN;
      if (modified_out && op->update_size > 0)
         *modified_out = true;
      memcpy(dst->data + dst_off, op->update_data, op->update_size);
      break;
   }
   case PVR_VOLCANIC_TRANSFER_OP_BLIT_IMAGE:
      return exec_blit(&op->blit_region, op->blit_filter, src, dst, modified_out);
   }
   return VK_SUCCESS;
}

VkResult
pvr_volcanic_execute_transfer_sub_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_volcanic_sub_cmd *sub_cmd,
                                      bool *modified_out)
{
   const struct pvr_volcanic_transfer_op *ops = sub_cmd->transfer_ops.data;
   const unsigned total =
      util_dynarray_num_elements(&sub_cmd->transfer_ops,
                                 struct pvr_volcanic_transfer_op);
   unsigned run_end = 0;
   for (unsigned i = 0; i < total;) {
      const struct pvr_volcanic_transfer_op *op = &ops[i];
      unsigned count = 1;
      struct transfer_map src = { 0 }, dst = { 0 };
      VkDeviceSize src_off = 0U, src_size = 0U, dst_off = 0U, dst_size = 0U;
      bool src_preserve = true, dst_preserve = true;
      /* Don't rescan suffixes of a run rejected by upload_run_range(). */
      if (i >= run_end &&
          op->kind == PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE) {
         run_end = i + 1;
         while (run_end < total && ops[run_end].kind == op->kind &&
                ops[run_end].src_buffer == op->src_buffer &&
                ops[run_end].dst_image == op->dst_image)
            run_end++;
         if (run_end - i > 1 &&
             upload_run_range(op, run_end - i, &src_off, &src_size))
            count = run_end - i;
      } else if (op->kind == PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER) {
         VK_FROM_HANDLE(pvr_buffer, sb, op->src_buffer);
         VK_FROM_HANDLE(pvr_buffer, db, op->dst_buffer);
         if (sb && db && sb->vma && db->vma && sb->vma->bo && db->vma->bo &&
             sb->vma->bo->cpu_accessible && db->vma->bo->cpu_accessible) {
            unsigned end = i + 1;
            while (end < total && ops[end].kind == op->kind &&
                   ops[end].src_buffer == op->src_buffer &&
                   ops[end].dst_buffer == op->dst_buffer)
               end++;
            count = end - i;
         }
      } else if (op->kind == PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER ||
                 op->kind == PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER) {
         VK_FROM_HANDLE(pvr_buffer, db, op->dst_buffer);
         if (db && db->vma && db->vma->bo && db->vma->bo->cpu_accessible) {
            unsigned end = i + 1;
            while (end < total &&
                   (ops[end].kind == PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER ||
                    ops[end].kind == PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER) &&
                   ops[end].dst_buffer == op->dst_buffer)
               end++;
            count = end - i;
         }
      }
      const bool coalesced_cpu_buf =
         count > 1 &&
         (op->kind == PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER ||
          op->kind == PVR_VOLCANIC_TRANSFER_OP_FILL_BUFFER ||
          op->kind == PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER);
      if (coalesced_cpu_buf) {
         VK_FROM_HANDLE(pvr_buffer, sb, op->src_buffer);
         VK_FROM_HANDLE(pvr_buffer, db, op->dst_buffer);
         src_off = 0U;
         src_size = sb ? sb->vk.size : 0U;
         dst_off = 0U;
         dst_size = db ? db->vk.size : 0U;
         src_preserve = true;
         dst_preserve = true;
      } else {
         if (count == 1)
            transfer_op_buffer_range(op, true, &src_off, &src_size, &src_preserve);
         transfer_op_buffer_range(op, false, &dst_off, &dst_size, &dst_preserve);
      }

      VkResult result = transfer_map(device,
                                     queue,
                                     op->src_buffer,
                                     op->src_image,
                                     src_off,
                                     src_size,
                                     false,
                                     src_preserve,
                                     &src);
      if (result != VK_SUCCESS)
         return result;
      const bool dst_bptc_shadow_only =
         op->kind == PVR_VOLCANIC_TRANSFER_OP_COPY_BUFFER_TO_IMAGE &&
         bptc_b2i_shadow_only(pvr_image_from_handle(op->dst_image));
      if (dst_bptc_shadow_only) {
         struct pvr_image *dst_img = pvr_image_from_handle(op->dst_image);
         const struct pvr_winsys_vma *dst_vma = dst_img->vma;
         if (!dst_vma || !dst_vma->bo || dst_vma->bo->size > SIZE_MAX ||
             dst_vma->bo_offset > dst_vma->bo->size) {
            transfer_unmap(device, queue, &src, false, NULL);
            return VK_ERROR_MEMORY_MAP_FAILED;
         }
         dst = (struct transfer_map){
            .image = dst_img,
            .size = MIN2(dst_vma->bo->size - dst_vma->bo_offset,
                         dst_img->total_size),
            .bptc_shadow_only = true,
         };
      } else {
         result = transfer_map(device,
                               queue,
                               op->dst_buffer,
                               op->dst_image,
                               dst_off,
                               dst_size,
                               true,
                               dst_preserve,
                               &dst);
         if (result != VK_SUCCESS) {
            transfer_unmap(device, queue, &src, false, NULL);
            return result;
         }
      }
      bool op_modified = false;
      if (count > 1 && dst.image && dst.image->has_bptc_shadow &&
          try_bptc_upload_run(device, op, count, &src, &dst)) {
         for (unsigned j = 0; j < count; j++)
            diag_record_xfer_op(op[j].kind);
         op_modified = true;
      } else {
         for (unsigned j = 0; j < count && result == VK_SUCCESS; j++)
            result = execute_op(&op[j], &src, &dst, &op_modified);
      }
      i += count;

      VkResult dst_result =
         transfer_unmap(device, queue, &dst, op_modified,
                        op_modified ? modified_out : NULL);
      VkResult src_result = transfer_unmap(device, queue, &src, false, NULL);
      if (op_modified && modified_out)
         *modified_out = true;
      if (result != VK_SUCCESS)
         return result;
      if (dst_result != VK_SUCCESS)
         return dst_result;
      if (src_result != VK_SUCCESS)
         return src_result;
   }
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* GPU Blit, Clear, 2D Twiddled Image Copy, and Query Acceleration     */
/* ------------------------------------------------------------------ */

static void pvr_volcanic_destroy_internal_pipeline(struct pvr_device *device,
                                                   VkPipeline pipe,
                                                   bool unquiesced)
{
   if (pipe == VK_NULL_HANDLE)
      return;
   if (!unquiesced)
      PVR_PER_ARCH(DestroyPipeline)(pvr_device_to_handle(device), pipe, NULL);
}

void pvr_volcanic_finish_gpu_xfer(struct pvr_device *device, bool unquiesced)
{
   VkDevice dev_h = pvr_device_to_handle(device);
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);

   for (uint32_t i = 0U; i < device->volcanic.blit_pipe_count; i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.blit_pipes[i].pipe, unquiesced);
      device->volcanic.blit_pipes[i].pipe = VK_NULL_HANDLE;
   }
   device->volcanic.blit_pipe_count = 0U;

   for (uint32_t i = 0U; i < device->volcanic.blit_layered_pipe_count; i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.blit_layered_pipes[i].pipe, unquiesced);
      device->volcanic.blit_layered_pipes[i].pipe = VK_NULL_HANDLE;
   }
   device->volcanic.blit_layered_pipe_count = 0U;

   for (uint32_t i = 0U; i < device->volcanic.fbcdc_b2i_pipe_count; i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.fbcdc_b2i_pipes[i].pipe, unquiesced);
      device->volcanic.fbcdc_b2i_pipes[i].pipe = VK_NULL_HANDLE;
   }
   device->volcanic.fbcdc_b2i_pipe_count = 0U;

   for (uint32_t i = 0U; i < device->volcanic.fbcdc_b2i_layered_pipe_count; i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.fbcdc_b2i_layered_pipes[i].pipe, unquiesced);
      device->volcanic.fbcdc_b2i_layered_pipes[i].pipe = VK_NULL_HANDLE;
   }
   device->volcanic.fbcdc_b2i_layered_pipe_count = 0U;

   for (uint32_t i = 0U; i < device->volcanic.fbcdc_extra_b2i_pipe_count; i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.fbcdc_extra_b2i_pipes[i].pipe, unquiesced);
      device->volcanic.fbcdc_extra_b2i_pipes[i].pipe = VK_NULL_HANDLE;
   }
   device->volcanic.fbcdc_extra_b2i_pipe_count = 0U;

   for (uint32_t i = 0U; i < device->volcanic.fbcdc_extra_b2i_layered_pipe_count; i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.fbcdc_extra_b2i_layered_pipes[i].pipe, unquiesced);
      device->volcanic.fbcdc_extra_b2i_layered_pipes[i].pipe = VK_NULL_HANDLE;
   }
   device->volcanic.fbcdc_extra_b2i_layered_pipe_count = 0U;

   for (uint32_t i = 0U; i < device->volcanic.fbcdc_int_b2i_pipe_count; i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.fbcdc_int_b2i_pipes[i].pipe, unquiesced);
      device->volcanic.fbcdc_int_b2i_pipes[i].pipe = VK_NULL_HANDLE;
   }
   device->volcanic.fbcdc_int_b2i_pipe_count = 0U;

   for (uint32_t i = 0U; i < device->volcanic.fbcdc_int_b2i_layered_pipe_count; i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.fbcdc_int_b2i_layered_pipes[i].pipe, unquiesced);
      device->volcanic.fbcdc_int_b2i_layered_pipes[i].pipe = VK_NULL_HANDLE;
   }
   device->volcanic.fbcdc_int_b2i_layered_pipe_count = 0U;

   for (uint32_t i = 0U; i < device->volcanic.fbcdc_i2i_pipe_count; i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.fbcdc_i2i_pipes[i].pipe, unquiesced);
      device->volcanic.fbcdc_i2i_pipes[i].pipe = VK_NULL_HANDLE;
   }
   device->volcanic.fbcdc_i2i_pipe_count = 0U;

   for (uint32_t i = 0U; i < device->volcanic.fbcdc_i2i_layered_pipe_count; i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.fbcdc_i2i_layered_pipes[i].pipe, unquiesced);
      device->volcanic.fbcdc_i2i_layered_pipes[i].pipe = VK_NULL_HANDLE;
   }
   device->volcanic.fbcdc_i2i_layered_pipe_count = 0U;

   for (uint32_t i = 0U; i < 2U; i++) {
      if (device->volcanic.blit_samplers[i] != VK_NULL_HANDLE) {
         PVR_PER_ARCH(DestroySampler)(dev_h, device->volcanic.blit_samplers[i], NULL);
         device->volcanic.blit_samplers[i] = VK_NULL_HANDLE;
      }
   }
   if (device->volcanic.blit_vs != VK_NULL_HANDLE) {
      vk_common_DestroyShaderModule(dev_h, device->volcanic.blit_vs, NULL);
      device->volcanic.blit_vs = VK_NULL_HANDLE;
   }
   if (device->volcanic.blit_fs != VK_NULL_HANDLE) {
      vk_common_DestroyShaderModule(dev_h, device->volcanic.blit_fs, NULL);
      device->volcanic.blit_fs = VK_NULL_HANDLE;
   }
   if (device->volcanic.fbcdc_i2i_fs != VK_NULL_HANDLE) {
      vk_common_DestroyShaderModule(dev_h, device->volcanic.fbcdc_i2i_fs, NULL);
      device->volcanic.fbcdc_i2i_fs = VK_NULL_HANDLE;
   }
   if (device->volcanic.blit_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(dev_h, device->volcanic.blit_pl, NULL);
      device->volcanic.blit_pl = VK_NULL_HANDLE;
   }
   if (device->volcanic.fbcdc_b2i_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(dev_h, device->volcanic.fbcdc_b2i_pl, NULL);
      device->volcanic.fbcdc_b2i_pl = VK_NULL_HANDLE;
   }
   if (device->volcanic.fbcdc_i2i_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(dev_h, device->volcanic.fbcdc_i2i_pl, NULL);
      device->volcanic.fbcdc_i2i_pl = VK_NULL_HANDLE;
   }
   if (device->volcanic.blit_dsl != VK_NULL_HANDLE) {
      vk_common_DestroyDescriptorSetLayout(dev_h, device->volcanic.blit_dsl, NULL);
      device->volcanic.blit_dsl = VK_NULL_HANDLE;
   }
   device->volcanic.gpu_xfer_blit_ready = false;

   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.fbcdc_i2b_pipe, unquiesced);
   device->volcanic.fbcdc_i2b_pipe = VK_NULL_HANDLE;
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.fbcdc_i2b_array_pipe, unquiesced);
   device->volcanic.fbcdc_i2b_array_pipe = VK_NULL_HANDLE;
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.fbcdc_rgba8_i2b_pipe, unquiesced);
   device->volcanic.fbcdc_rgba8_i2b_pipe = VK_NULL_HANDLE;
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.fbcdc_rgba8_i2b_array_pipe, unquiesced);
   device->volcanic.fbcdc_rgba8_i2b_array_pipe = VK_NULL_HANDLE;
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.fbcdc_extra_i2b_pipe, unquiesced);
   device->volcanic.fbcdc_extra_i2b_pipe = VK_NULL_HANDLE;
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.fbcdc_extra_i2b_array_pipe, unquiesced);
   device->volcanic.fbcdc_extra_i2b_array_pipe = VK_NULL_HANDLE;
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.fbcdc_bgra8_i2b_pipe, unquiesced);
   device->volcanic.fbcdc_bgra8_i2b_pipe = VK_NULL_HANDLE;
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.fbcdc_bgra8_i2b_array_pipe, unquiesced);
   device->volcanic.fbcdc_bgra8_i2b_array_pipe = VK_NULL_HANDLE;
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.fbcdc_stencil_i2b_pipe, unquiesced);
   device->volcanic.fbcdc_stencil_i2b_pipe = VK_NULL_HANDLE;
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.fbcdc_stencil_i2b_array_pipe, unquiesced);
   device->volcanic.fbcdc_stencil_i2b_array_pipe = VK_NULL_HANDLE;
   for (uint32_t i = 0U; i < ARRAY_SIZE(device->volcanic.fbcdc_int_i2b_pipes); i++) {
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.fbcdc_int_i2b_pipes[i], unquiesced);
      device->volcanic.fbcdc_int_i2b_pipes[i] = VK_NULL_HANDLE;
      pvr_volcanic_destroy_internal_pipeline(
         device, device->volcanic.fbcdc_int_i2b_array_pipes[i], unquiesced);
      device->volcanic.fbcdc_int_i2b_array_pipes[i] = VK_NULL_HANDLE;
   }
   if (device->volcanic.fbcdc_i2b_cs != VK_NULL_HANDLE) {
      vk_common_DestroyShaderModule(dev_h, device->volcanic.fbcdc_i2b_cs, NULL);
      device->volcanic.fbcdc_i2b_cs = VK_NULL_HANDLE;
   }
   if (device->volcanic.fbcdc_i2b_sampler != VK_NULL_HANDLE) {
      PVR_PER_ARCH(DestroySampler)(dev_h, device->volcanic.fbcdc_i2b_sampler, NULL);
      device->volcanic.fbcdc_i2b_sampler = VK_NULL_HANDLE;
   }
   if (device->volcanic.fbcdc_i2b_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(dev_h, device->volcanic.fbcdc_i2b_pl, NULL);
      device->volcanic.fbcdc_i2b_pl = VK_NULL_HANDLE;
   }
   if (device->volcanic.fbcdc_i2b_dsl != VK_NULL_HANDLE) {
      vk_common_DestroyDescriptorSetLayout(dev_h, device->volcanic.fbcdc_i2b_dsl, NULL);
      device->volcanic.fbcdc_i2b_dsl = VK_NULL_HANDLE;
   }

   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.twiddle_copy_pipe, unquiesced);
   device->volcanic.twiddle_copy_pipe = VK_NULL_HANDLE;
   for (unsigned e = 0U; e < ARRAY_SIZE(device->volcanic.twiddle_fast_pipes); e++) {
      for (unsigned d = 0U; d < ARRAY_SIZE(device->volcanic.twiddle_fast_pipes[0]); d++) {
         pvr_volcanic_destroy_internal_pipeline(
            device, device->volcanic.twiddle_fast_pipes[e][d], unquiesced);
         device->volcanic.twiddle_fast_pipes[e][d] = VK_NULL_HANDLE;
      }
   }
   if (device->volcanic.twiddle_copy_cs != VK_NULL_HANDLE) {
      vk_common_DestroyShaderModule(dev_h, device->volcanic.twiddle_copy_cs, NULL);
      device->volcanic.twiddle_copy_cs = VK_NULL_HANDLE;
   }
   if (device->volcanic.twiddle_copy_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(dev_h, device->volcanic.twiddle_copy_pl, NULL);
      device->volcanic.twiddle_copy_pl = VK_NULL_HANDLE;
   }
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.twiddle3d_b2i_pipe, unquiesced);
   device->volcanic.twiddle3d_b2i_pipe = VK_NULL_HANDLE;
   if (device->volcanic.twiddle3d_b2i_cs != VK_NULL_HANDLE) {
      vk_common_DestroyShaderModule(dev_h, device->volcanic.twiddle3d_b2i_cs, NULL);
      device->volcanic.twiddle3d_b2i_cs = VK_NULL_HANDLE;
   }
   if (device->volcanic.twiddle3d_b2i_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(dev_h, device->volcanic.twiddle3d_b2i_pl, NULL);
      device->volcanic.twiddle3d_b2i_pl = VK_NULL_HANDLE;
   }
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.twiddle_subdword_pipe, unquiesced);
   device->volcanic.twiddle_subdword_pipe = VK_NULL_HANDLE;
   if (device->volcanic.twiddle_subdword_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(dev_h, device->volcanic.twiddle_subdword_pl, NULL);
      device->volcanic.twiddle_subdword_pl = VK_NULL_HANDLE;
   }
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.bptc_bc7_pipe, unquiesced);
   device->volcanic.bptc_bc7_pipe = VK_NULL_HANDLE;
   if (device->volcanic.bptc_bc7_cs != VK_NULL_HANDLE) {
      vk_common_DestroyShaderModule(dev_h, device->volcanic.bptc_bc7_cs, NULL);
      device->volcanic.bptc_bc7_cs = VK_NULL_HANDLE;
   }
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.bptc_bc6h_pipe, unquiesced);
   device->volcanic.bptc_bc6h_pipe = VK_NULL_HANDLE;
   if (device->volcanic.bptc_bc6h_cs != VK_NULL_HANDLE) {
      vk_common_DestroyShaderModule(dev_h, device->volcanic.bptc_bc6h_cs, NULL);
      device->volcanic.bptc_bc6h_cs = VK_NULL_HANDLE;
   }
   if (device->volcanic.bptc_decode_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(dev_h, device->volcanic.bptc_decode_pl, NULL);
      device->volcanic.bptc_decode_pl = VK_NULL_HANDLE;
   }

   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.d32s8_copy_pipe, unquiesced);
   device->volcanic.d32s8_copy_pipe = VK_NULL_HANDLE;
   if (device->volcanic.d32s8_copy_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(dev_h, device->volcanic.d32s8_copy_pl, NULL);
      device->volcanic.d32s8_copy_pl = VK_NULL_HANDLE;
   }
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.packed_ds_i2i_pipe, unquiesced);
   device->volcanic.packed_ds_i2i_pipe = VK_NULL_HANDLE;
   pvr_volcanic_destroy_internal_pipeline(
      device, device->volcanic.packed_ds_i2i_lin_pipe, unquiesced);
   device->volcanic.packed_ds_i2i_lin_pipe = VK_NULL_HANDLE;
   if (device->volcanic.packed_ds_i2i_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(dev_h, device->volcanic.packed_ds_i2i_pl, NULL);
      device->volcanic.packed_ds_i2i_pl = VK_NULL_HANDLE;
   }

   device->volcanic.gpu_xfer_comp_ready = false;

   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
}

static VkResult pvr_volcanic_create_compute_xfer_pipe(
   struct pvr_device *device,
   const uint32_t *spv_words,
   size_t spv_bytes,
   uint32_t pc_bytes,
   VkPipelineLayout *pl_out,
   VkShaderModule *sm_out,
   VkPipeline *pipe_out)
{
   VkDevice dev_h = pvr_device_to_handle(device);
   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0U,
      .size = pc_bytes,
   };
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1U,
      .pPushConstantRanges = &pc_range,
   };
   VkResult res = vk_common_CreatePipelineLayout(dev_h, &plci, NULL, pl_out);
   if (res != VK_SUCCESS)
      return res;

   const VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_bytes,
      .pCode = spv_words,
   };
   res = vk_common_CreateShaderModule(dev_h, &smci, NULL, sm_out);
   if (res != VK_SUCCESS)
      return res;

   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = *sm_out,
         .pName = "main",
      },
      .layout = *pl_out,
   };
   return PVR_PER_ARCH(CreateComputePipelines)(
      dev_h, VK_NULL_HANDLE, 1U, &cpci, NULL, pipe_out);
}

static bool pvr_volcanic_ensure_gpu_comp_xfer(struct pvr_device *device)
{
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (device->volcanic.gpu_xfer_comp_ready) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return true;
   }

   VkResult res = pvr_volcanic_create_compute_xfer_pipe(
      device,
      pvr_volcanic_twiddle_copy_cs_spv,
      sizeof(pvr_volcanic_twiddle_copy_cs_spv),
      84U,
      &device->volcanic.twiddle_copy_pl,
      &device->volcanic.twiddle_copy_cs,
      &device->volcanic.twiddle_copy_pipe);

   if (res == VK_SUCCESS) {
      struct pvr_volcanic_pipeline *pipe =
         pvr_volcanic_pipeline_from_handle(device->volcanic.twiddle_copy_pipe);
      if (pipe)
         pipe->compute.prof_hash = PVR_KICK_HASH_TWIDDLE_COPY;
      device->volcanic.gpu_xfer_comp_ready = true;
   }
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return res == VK_SUCCESS;
}

static bool pvr_volcanic_ensure_gpu_blit_locked(struct pvr_device *device)
{
   if (device->volcanic.gpu_xfer_blit_ready)
      return true;

   VkDevice dev_h = pvr_device_to_handle(device);
   const VkDescriptorSetLayoutBinding bind = {
      .binding = 0U,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1U,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1U,
      .pBindings = &bind,
   };
   if (pvr_CreateDescriptorSetLayout(
          dev_h, &dsl_ci, NULL, &device->volcanic.blit_dsl) != VK_SUCCESS)
      return false;

   const VkPushConstantRange pc_ranges[] = {
      { VK_SHADER_STAGE_VERTEX_BIT, 0, 32 },
      { VK_SHADER_STAGE_FRAGMENT_BIT, 32, 4 }, /* Stencil bit to resolve. */
   };
   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1U,
      .pSetLayouts = &device->volcanic.blit_dsl,
      .pushConstantRangeCount = ARRAY_SIZE(pc_ranges),
      .pPushConstantRanges = pc_ranges,
   };
   if (vk_common_CreatePipelineLayout(
          dev_h, &pl_ci, NULL, &device->volcanic.blit_pl) != VK_SUCCESS)
      return false;

   for (uint32_t i = 0U; i < 2U; i++) {
      const VkFilter f = i == 0U ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
      const VkSamplerCreateInfo sci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = f,
         .minFilter = f,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .maxLod = 0.0f,
      };
      if (PVR_PER_ARCH(CreateSampler)(
             dev_h, &sci, NULL, &device->volcanic.blit_samplers[i]) !=
          VK_SUCCESS)
         return false;
   }

   const VkShaderModuleCreateInfo vs_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(pvr_volcanic_blit_vs_spv),
      .pCode = pvr_volcanic_blit_vs_spv,
   };
   const VkShaderModuleCreateInfo fs_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(pvr_volcanic_blit_fs_spv),
      .pCode = pvr_volcanic_blit_fs_spv,
   };
   if (vk_common_CreateShaderModule(
          dev_h, &vs_ci, NULL, &device->volcanic.blit_vs) != VK_SUCCESS ||
       vk_common_CreateShaderModule(
          dev_h, &fs_ci, NULL, &device->volcanic.blit_fs) != VK_SUCCESS)
      return false;

   device->volcanic.gpu_xfer_blit_ready = true;
   return true;
}

/* The blit VS interpolates source texel coordinates for resolves. Depth and
 * stencil independently select sample zero or reduce all samples. Integer
 * color selects sample zero; other colors average in linear space.
 */
static nir_shader *build_resolve_fs(VkFormat format, unsigned samples,
                                    VkImageAspectFlags aspect,
                                    VkResolveModeFlagBits mode)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  "pvr_resolve");
   /* Depth and discard need the normal fragment ISP feedback lowering. */
   if (aspect != VK_IMAGE_ASPECT_COLOR_BIT)
      b.shader->info.internal = false;
   const enum glsl_base_type base =
      aspect == VK_IMAGE_ASPECT_STENCIL_BIT ? GLSL_TYPE_UINT :
      aspect == VK_IMAGE_ASPECT_DEPTH_BIT ? GLSL_TYPE_FLOAT :
      vk_format_is_uint(format) ? GLSL_TYPE_UINT :
      vk_format_is_sint(format) ? GLSL_TYPE_INT : GLSL_TYPE_FLOAT;
   nir_variable *uv = nir_variable_create(b.shader, nir_var_shader_in,
                                          glsl_vec2_type(), "src");
   uv->data.location = VARYING_SLOT_VAR0;
   uv->data.interpolation = INTERP_MODE_SMOOTH;
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_MS, false, false, base), "image");
   tex->data.binding = 0;
   tex->data.descriptor_set = 0;
   nir_deref_instr *t = nir_build_deref_var(&b, tex);
   nir_def *coord = nir_f2i32(&b, nir_load_var(&b, uv));
   nir_def *color = nir_txf_ms(&b, coord, nir_imm_int(&b, 0), .texture_deref = t);
   if (mode == VK_RESOLVE_MODE_MIN_BIT || mode == VK_RESOLVE_MODE_MAX_BIT) {
      const bool minimum = mode == VK_RESOLVE_MODE_MIN_BIT;
      for (unsigned i = 1; i < samples; i++) {
         nir_def *v = nir_txf_ms(&b, coord, nir_imm_int(&b, i), .texture_deref = t);
         if (base == GLSL_TYPE_FLOAT)
            color = minimum ? nir_fmin(&b, color, v) : nir_fmax(&b, color, v);
         else
            color = minimum ? nir_umin(&b, color, v) : nir_umax(&b, color, v);
      }
   } else if (aspect == VK_IMAGE_ASPECT_COLOR_BIT && base == GLSL_TYPE_FLOAT) {
      for (unsigned i = 1; i < samples; i++) {
         nir_def *v = nir_txf_ms(&b, coord, nir_imm_int(&b, i), .texture_deref = t);
         color = nir_fadd(&b, color, v);
      }
      color = nir_fmul_imm(&b, color, 1.0f / samples);
   }
   if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      /* No shader stencil export: replace one bit on surviving fragments. */
      nir_def *bit = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 32),
                                            .range = 36);
      nir_def *value = nir_iand(&b, nir_channel(&b, color, 0), bit);
      nir_demote_if(&b, nir_ieq_imm(&b, value, 0));
   } else if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_float_type(), "depth");
      out->data.location = FRAG_RESULT_DEPTH;
      nir_store_var(&b, out, nir_channel(&b, color, 0), 1);
   } else {
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vector_type(base, 4), "color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, color, 0xf);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static VkPipeline pvr_volcanic_find_cached_gfx_xfer_pipeline_locked(
   const struct pvr_volcanic_xfer_pipeline *cache,
   uint32_t cache_count,
   VkFormat dst_fmt,
   VkSampleCountFlagBits samples,
   VkImageAspectFlags aspect,
   VkResolveModeFlagBits mode)
{
   for (uint32_t i = 0U; i < cache_count; i++) {
      if (cache[i].fmt == dst_fmt && cache[i].samples == samples &&
          cache[i].aspect == aspect && cache[i].mode == mode)
         return cache[i].pipe;
   }
   return VK_NULL_HANDLE;
}

static VkPipeline pvr_volcanic_get_cached_gfx_xfer_pipeline_locked(
   struct pvr_device *device,
   VkFormat dst_fmt,
   VkShaderModule vs_module,
   VkShaderModule fs_module,
   VkPipelineLayout layout,
   struct pvr_volcanic_xfer_pipeline *cache,
   uint32_t *cache_count,
   uint32_t cache_cap,
   VkSampleCountFlagBits samples,
   VkImageAspectFlags aspect,
   VkResolveModeFlagBits mode)
{
   VkPipeline cached = pvr_volcanic_find_cached_gfx_xfer_pipeline_locked(
      cache, *cache_count, dst_fmt, samples, aspect, mode);
   if (cached != VK_NULL_HANDLE)
      return cached;
   if (*cache_count >= cache_cap)
      return VK_NULL_HANDLE;

   const bool depth = aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   const bool stencil = aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   const bool color = aspect == VK_IMAGE_ASPECT_COLOR_BIT;
   nir_shader *resolve = samples > 1 ? build_resolve_fs(dst_fmt, samples, aspect, mode) : NULL;
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs_module != VK_NULL_HANDLE ? vs_module : device->volcanic.blit_vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = resolve ? vk_shader_module_handle_from_nir(resolve) : fs_module,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1U,
      .scissorCount = 1U,
   };
   const VkDynamicState dyn_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
      VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
      VK_DYNAMIC_STATE_STENCIL_REFERENCE,
   };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = stencil ? 4U : 2U,
      .pDynamicStates = dyn_states,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkStencilOpState face = {
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .passOp = VK_STENCIL_OP_REPLACE,
      .reference = 0xff,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = depth,
      .depthWriteEnable = depth,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      .stencilTestEnable = stencil,
      .front = face,
      .back = face,
   };
   const VkPipelineColorBlendAttachmentState cba = {
      .colorWriteMask = 0xfU,
   };
   const VkPipelineColorBlendStateCreateInfo cbs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = color,
      .pAttachments = &cba,
   };
   const VkPipelineRenderingCreateInfo rend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = color,
      .pColorAttachmentFormats = &dst_fmt,
      .depthAttachmentFormat = depth ? dst_fmt : VK_FORMAT_UNDEFINED,
      .stencilAttachmentFormat = stencil ? dst_fmt : VK_FORMAT_UNDEFINED,
   };
   const VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rend,
      .stageCount = 2U,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cbs,
      .pDynamicState = &dyn,
      .layout = layout,
   };

   VkPipeline pipe = VK_NULL_HANDLE;
   VkResult res = PVR_PER_ARCH(CreateGraphicsPipelines)(
      pvr_device_to_handle(device), VK_NULL_HANDLE, 1U, &pci, NULL, &pipe);
   ralloc_free(resolve);
   if (res == VK_SUCCESS && pipe != VK_NULL_HANDLE) {
      uint32_t idx = (*cache_count)++;
      cache[idx].fmt = dst_fmt;
      cache[idx].samples = samples;
      cache[idx].aspect = aspect;
      cache[idx].mode = mode;
      cache[idx].pipe = pipe;
      return pipe;
   }
   return VK_NULL_HANDLE;
}

/* maxFramebufferLayers */
#define PVR_VOLCANIC_XFER_MAX_PASS_LAYERS 256U
/* Largest layers, in pixels, worth clearing or blitting in a layered pass. */
#define PVR_VOLCANIC_XFER_LAYERED_MAX_PIXELS (512U * 512U)

/* pvr_volcanic_blit.vert, drawing instance N to layer N. */
static nir_shader *build_layered_blit_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, NULL,
                                                  "pvr_layered_blit_vs");
   nir_def *dst_ndc = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                             .range = 32);
   nir_def *src_uv = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 16),
                                            .range = 32);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *corner =
      nir_vec2(&b, nir_u2f32(&b, nir_iand_imm(&b, vid, 1U)),
               nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, vid, 1U), 1U)));
   nir_def *xy = nir_fadd(&b, nir_channels(&b, dst_ndc, 0x3),
                          nir_fmul(&b, corner, nir_channels(&b, dst_ndc, 0xc)));
   nir_def *uv = nir_fadd(&b, nir_channels(&b, src_uv, 0x3),
                          nir_fmul(&b, corner, nir_channels(&b, src_uv, 0xc)));

   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos,
                 nir_vec4(&b, nir_channel(&b, xy, 0), nir_channel(&b, xy, 1),
                          nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_variable *uv_out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec2_type(), "vUv");
   uv_out->data.location = VARYING_SLOT_VAR0;
   uv_out->data.interpolation = INTERP_MODE_SMOOTH;
   nir_store_var(&b, uv_out, uv, 0x3);
   nir_variable *layer = nir_variable_create(b.shader, nir_var_shader_out,
                                             glsl_int_type(), "gl_Layer");
   layer->data.location = VARYING_SLOT_LAYER;
   nir_store_var(&b, layer, nir_load_instance_id(&b), 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* Sample the source view, at the layer being rendered if it is an array. */
static nir_shader *build_blit_fs(bool depth, bool layered)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL,
      depth ? (layered ? "pvr_d32_layered_blit" : "pvr_d32_blit")
            : "pvr_layered_blit");
   /* Depth needs the normal fragment ISP feedback lowering. */
   if (depth)
      b.shader->info.internal = false;
   nir_variable *uv = nir_variable_create(b.shader, nir_var_shader_in,
                                          glsl_vec2_type(), "vUv");
   uv->data.location = VARYING_SLOT_VAR0;
   uv->data.interpolation = INTERP_MODE_SMOOTH;
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, layered, GLSL_TYPE_FLOAT),
      "texSrc");
   tex->data.binding = 0;
   tex->data.descriptor_set = 0;
   nir_def *coord = nir_load_var(&b, uv);
   if (layered) {
      coord = nir_vec3(&b, nir_channel(&b, coord, 0), nir_channel(&b, coord, 1),
                       nir_u2f32(&b, nir_load_layer_id(&b)));
   }
   nir_def *c = nir_tex(&b, coord, .texture_deref = nir_build_deref_var(&b, tex));
   nir_variable *out = nir_variable_create(
      b.shader, nir_var_shader_out,
      depth ? glsl_float_type() : glsl_vec4_type(), depth ? "depth" : "outColor");
   out->data.location = depth ? FRAG_RESULT_DEPTH : FRAG_RESULT_DATA0;
   nir_store_var(&b, out, depth ? nir_channel(&b, c, 0) : c, depth ? 0x1 : 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static VkPipeline pvr_volcanic_get_gpu_blit_pipeline(struct pvr_device *device,
                                                     VkFormat dst_fmt,
                                                     VkSampleCountFlagBits samples,
                                                     VkImageAspectFlags aspect,
                                                     VkResolveModeFlagBits mode,
                                                     bool layered)
{
   assert(!layered || samples == VK_SAMPLE_COUNT_1_BIT);
   struct pvr_volcanic_xfer_pipeline *cache =
      layered ? device->volcanic.blit_layered_pipes : device->volcanic.blit_pipes;
   uint32_t *cache_count = layered ? &device->volcanic.blit_layered_pipe_count
                                   : &device->volcanic.blit_pipe_count;
   const uint32_t cache_cap =
      layered ? ARRAY_SIZE(device->volcanic.blit_layered_pipes)
              : ARRAY_SIZE(device->volcanic.blit_pipes);

   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   VkPipeline pipe = pvr_volcanic_find_cached_gfx_xfer_pipeline_locked(
      cache, *cache_count, dst_fmt, samples, aspect, mode);
   if (pipe == VK_NULL_HANDLE && pvr_volcanic_ensure_gpu_blit_locked(device)) {
      const bool depth = samples == VK_SAMPLE_COUNT_1_BIT &&
                         aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
      nir_shader *vs_nir = NULL, *fs_nir = NULL;
      struct vk_shader_module vs_mod, fs_mod;
      VkShaderModule vs = VK_NULL_HANDLE, fs = device->volcanic.blit_fs;
      if (layered) {
         vs_nir = build_layered_blit_vs();
         vs_mod = vk_shader_module_from_nir(vs_nir);
         vs = vk_shader_module_to_handle(&vs_mod);
      }
      if (layered || depth) {
         fs_nir = build_blit_fs(depth, layered);
         fs_mod = vk_shader_module_from_nir(fs_nir);
         fs = vk_shader_module_to_handle(&fs_mod);
      }
      pipe = pvr_volcanic_get_cached_gfx_xfer_pipeline_locked(
         device, dst_fmt, vs, fs, device->volcanic.blit_pl, cache, cache_count,
         cache_cap, samples, aspect, mode);
      ralloc_free(vs_nir);
      ralloc_free(fs_nir);
   }
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return pipe;
}

/* How many layers each internal render pass covers. A layered pass saves the
 * fixed cost of a render per layer. With few or large layers that is less than
 * what separate renders gain by binning one layer while shading another, and
 * from the clear color registers that layered passes can't use.
 */
static uint32_t
pvr_volcanic_xfer_pass_layers(const struct pvr_image *dst, VkExtent3D extent,
                              uint32_t layers)
{
   if (layers < 3U || dst->memlayout == PVR_MEMLAYOUT_LINEAR ||
       (uint64_t)extent.width * extent.height >
          PVR_VOLCANIC_XFER_LAYERED_MAX_PIXELS)
      return 1U;
   return MIN2(layers, PVR_VOLCANIC_XFER_MAX_PASS_LAYERS);
}

bool pvr_volcanic_try_gpu_clear_color(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                      VkImage imageHandle,
                                      const VkClearColorValue *pClearColor,
                                      const VkImageSubresourceRange *range)
{
   VK_FROM_HANDLE(pvr_image, img, imageHandle);
   struct pvr_device *device = cmd_buffer->device;
   if (!img || !img->vma || !img->vma->bo ||
       img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       img->vk.image_type != VK_IMAGE_TYPE_2D ||
       img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       !(range->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) ||
       vk_format_is_block_compressed(img->vk.format) ||
       vk_format_is_depth_or_stencil(img->vk.format) ||
       img->has_bptc_shadow ||
       pvr_rogue_get_pbe_accum_format(img->vk.format) ==
          PVR_PBE_ACCUM_FORMAT_INVALID)
      return false;

   const uint32_t mips =
      bounded_count(range->baseMipLevel, range->levelCount, img->vk.mip_levels);
   const uint32_t layers =
      bounded_count(range->baseArrayLayer, range->layerCount, img->vk.array_layers);
   if (mips == 0U || layers == 0U)
      return true;

   VkDevice dev_h = pvr_device_to_handle(device);
   VkCommandBuffer cb_h = pvr_volcanic_cmd_buffer_to_handle(cmd_buffer);
   for (uint32_t m = 0U; m < mips; m++) {
      const uint32_t mip = range->baseMipLevel + m;
      const VkExtent3D ext = vk_image_mip_level_extent(&img->vk, mip);
      const uint32_t pass_layers =
         pvr_volcanic_xfer_pass_layers(img, ext, layers);
      for (uint32_t l = 0U; l < layers; l += pass_layers) {
         const uint32_t count = MIN2(pass_layers, layers - l);
         const uint32_t layer = range->baseArrayLayer + l;
         const VkImageViewCreateInfo ivci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = imageHandle,
            .viewType = count > 1U ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                  : VK_IMAGE_VIEW_TYPE_2D,
            .format = img->vk.format,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = mip,
               .levelCount = 1U,
               .baseArrayLayer = layer,
               .layerCount = count,
            },
         };
         VkImageView iv = VK_NULL_HANDLE;
         if (PVR_PER_ARCH(CreateImageView)(dev_h, &ivci, NULL, &iv) != VK_SUCCESS)
            return false;

         const VkRenderingAttachmentInfo att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = iv,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = { .color = *pClearColor },
         };
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { { 0, 0 }, { ext.width, ext.height } },
            .layerCount = count,
            .colorAttachmentCount = 1U,
            .pColorAttachments = &att,
         };
         PVR_PER_ARCH(CmdBeginRendering)(cb_h, &ri);
         pvr_volcanic_cmd_end_rendering_now(cmd_buffer);
         PVR_PER_ARCH(DestroyImageView)(dev_h, iv, NULL);
      }
   }
   return true;
}

static bool
pvr_volcanic_zls_mip_aligned(const struct pvr_image *img,
                             uint32_t mip,
                             uint32_t layer,
                             uint32_t count)
{
   const VkImageSubresource res = {
      .aspectMask = img->vk.aspects,
      .mipLevel = mip,
      .arrayLayer = layer,
   };
   VkSubresourceLayout layout = { 0 };
   pvr_get_image_subresource_layout(img, &res, &layout);
   const pvr_dev_addr_t ds_addr =
      img->fbcdc.bound
         ? PVR_DEV_ADDR_OFFSET(img->fbcdc.encoded_addr, layout.offset)
         : PVR_DEV_ADDR_OFFSET(img->dev_addr, layout.offset);
   if ((ds_addr.addr & 0xfU) != 0U)
      return false;
   if (count > 1U && (layout.arrayPitch & 0xfU) != 0U)
      return false;
   if (img->fbcdc.split_ds) {
      const struct pvr_image_plane *stencil = &img->planes[1];
      const uint64_t sls_off =
         stencil->mip_levels[mip].offset + (uint64_t)layer * stencil->layer_size;
      const pvr_dev_addr_t sls_addr =
         img->fbcdc.bound
            ? PVR_DEV_ADDR_OFFSET(img->fbcdc.stencil.encoded_addr, sls_off)
            : PVR_DEV_ADDR_OFFSET(img->dev_addr, stencil->offset + sls_off);
      if ((sls_addr.addr & 0xfU) != 0U)
         return false;
      if (count > 1U && (stencil->layer_size & 0xfU) != 0U)
         return false;
   }
   return true;
}

bool pvr_volcanic_try_gpu_clear_ds(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                   VkImage imageHandle,
                                   const VkClearDepthStencilValue *pDepthStencil,
                                   const VkImageSubresourceRange *range)
{
   VK_FROM_HANDLE(pvr_image, img, imageHandle);
   struct pvr_device *device = cmd_buffer->device;
   if (!img || !img->vma || !img->vma->bo ||
       img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       img->vk.image_type != VK_IMAGE_TYPE_2D ||
       img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       !vk_format_is_depth_or_stencil(img->vk.format) ||
       (range->aspectMask & img->vk.aspects) == 0U ||
       !pvr_volcanic_ds_zls_format(img->vk.format, &(uint32_t){ 0 }))
      return false;

   const uint32_t mips =
      bounded_count(range->baseMipLevel, range->levelCount, img->vk.mip_levels);
   const uint32_t layers =
      bounded_count(range->baseArrayLayer, range->layerCount, img->vk.array_layers);
   if (mips == 0U || layers == 0U)
      return true;

   const bool has_d = vk_format_has_depth(img->vk.format);
   const bool has_s = vk_format_has_stencil(img->vk.format);
   const bool clear_d = has_d && (range->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0U;
   const bool clear_s = has_s && (range->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0U;
   VkDevice dev_h = pvr_device_to_handle(device);
   VkCommandBuffer cb_h = pvr_volcanic_cmd_buffer_to_handle(cmd_buffer);

   /* ISP_ZLOAD_BASE / ISP_STENCIL_LOAD_BASE shift out bits [3:0]. Run aligned
    * mips on GPU first, then emit CPU clear ops for any unaligned mips (such
    * as 1x1 D16/S8 tails) afterward so a coarser mip's ZLS store cannot
    * clobber them.
    */
   uint32_t unaligned_mip_mask = 0U;
   bool any_gpu = false;
   bool any_unaligned = false;
   for (uint32_t m = 0U; m < mips; m++) {
      const uint32_t mip = range->baseMipLevel + m;
      const VkExtent3D ext = vk_image_mip_level_extent(&img->vk, mip);
      const uint32_t pass_layers =
         pvr_volcanic_xfer_pass_layers(img, ext, layers);
      bool mip_aligned = true;
      for (uint32_t l = 0U; l < layers; l += pass_layers) {
         const uint32_t count = MIN2(pass_layers, layers - l);
         const uint32_t layer = range->baseArrayLayer + l;
         if (!pvr_volcanic_zls_mip_aligned(img, mip, layer, count)) {
            mip_aligned = false;
            break;
         }
      }
      if (!mip_aligned) {
         if (m < 32U)
            unaligned_mip_mask |= BITFIELD_BIT(m);
         any_unaligned = true;
         continue;
      }
      any_gpu = true;
      for (uint32_t l = 0U; l < layers; l += pass_layers) {
         const uint32_t count = MIN2(pass_layers, layers - l);
         const uint32_t layer = range->baseArrayLayer + l;
         const VkImageViewCreateInfo ivci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = imageHandle,
            .viewType = count > 1U ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                  : VK_IMAGE_VIEW_TYPE_2D,
            .format = img->vk.format,
            .subresourceRange = {
               .aspectMask = img->vk.aspects,
               .baseMipLevel = mip,
               .levelCount = 1U,
               .baseArrayLayer = layer,
               .layerCount = count,
            },
         };
         VkImageView iv = VK_NULL_HANDLE;
         if (PVR_PER_ARCH(CreateImageView)(dev_h, &ivci, NULL, &iv) != VK_SUCCESS)
            return false;

         const VkRenderingAttachmentInfo depth_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = iv,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = clear_d ? VK_ATTACHMENT_LOAD_OP_CLEAR
                              : VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = { .depthStencil = *pDepthStencil },
         };
         const VkRenderingAttachmentInfo stencil_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = iv,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = clear_s ? VK_ATTACHMENT_LOAD_OP_CLEAR
                              : VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = { .depthStencil = *pDepthStencil },
         };
         const VkRenderingInfo ri = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { { 0, 0 }, { ext.width, ext.height } },
            .layerCount = count,
            .pDepthAttachment = has_d ? &depth_att : NULL,
            .pStencilAttachment = has_s ? &stencil_att : NULL,
         };
         PVR_PER_ARCH(CmdBeginRendering)(cb_h, &ri);
         pvr_volcanic_cmd_end_rendering_now(cmd_buffer);
         PVR_PER_ARCH(DestroyImageView)(dev_h, iv, NULL);
      }
   }
   if (any_unaligned) {
      if (!any_gpu)
         return false;
      for (uint32_t m = 0U; m < mips; m++) {
         const uint32_t mip = range->baseMipLevel + m;
         const bool skip = m < 32U ? !(unaligned_mip_mask & BITFIELD_BIT(m))
                                   : pvr_volcanic_zls_mip_aligned(img, mip,
                                                                  range->baseArrayLayer,
                                                                  1U);
         if (skip)
            continue;
         struct pvr_volcanic_transfer_op *op =
            pvr_volcanic_transfer_op_begin(cmd_buffer);
         if (!op)
            return true;
         op->kind = PVR_VOLCANIC_TRANSFER_OP_CLEAR_DEPTH_STENCIL_IMAGE;
         op->dst_image = imageHandle;
         op->clear_ds = *pDepthStencil;
         op->clear_range = *range;
         op->clear_range.baseMipLevel = mip;
         op->clear_range.levelCount = 1U;
         transfer_mark_dst_image_external(cmd_buffer->current_sub_cmd, imageHandle);
      }
   }
   return true;
}

bool pvr_volcanic_try_gpu_blit_2d(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                  VkImage srcImage,
                                  VkImage dstImage,
                                  const VkImageBlit2 *r,
                                  VkFilter filter,
                                  VkFormat resolve_format,
                                  VkResolveModeFlagBits mode)
{
   VK_FROM_HANDLE(pvr_image, src, srcImage);
   VK_FROM_HANDLE(pvr_image, dst, dstImage);
   struct pvr_device *device = cmd_buffer->device;
   const bool resolve = resolve_format != VK_FORMAT_UNDEFINED;
   const VkImageAspectFlags aspect = r->srcSubresource.aspectMask;
   const bool depth = aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   const bool stencil = aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   const bool ds = depth || stencil;

   const bool depth_blit = !resolve && depth &&
                           (src->vk.format == VK_FORMAT_D32_SFLOAT ||
                            src->vk.format == VK_FORMAT_D16_UNORM ||
                            src->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32) &&
                           src->vk.format == dst->vk.format;
   if (!src || !dst || !src->vma || !src->vma->bo || !dst->vma || !dst->vma->bo ||
       src->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       dst->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       src->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       (src->vk.samples > VK_SAMPLE_COUNT_1_BIT) != resolve ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       r->dstSubresource.aspectMask != aspect ||
       (ds ? (!resolve && !depth_blit) : aspect != VK_IMAGE_ASPECT_COLOR_BIT) ||
       !(src->vk.aspects & dst->vk.aspects & aspect) ||
       (!resolve && (vk_format_is_int(src->vk.format) || vk_format_is_int(dst->vk.format))) ||
       vk_format_is_block_compressed(dst->vk.format) ||
       dst->has_bptc_shadow ||
       (filter != VK_FILTER_NEAREST && filter != VK_FILTER_LINEAR) ||
       pvr_arch_get_tex_format_aspect(src->vk.format, aspect) ==
          VOLCANIC_TEXSTATE_FORMAT_INVALID ||
       (!ds && pvr_rogue_get_pbe_accum_format(dst->vk.format) ==
                  PVR_PBE_ACCUM_FORMAT_INVALID))
      return false;

   if (r->srcOffsets[0].z != 0 || r->srcOffsets[1].z != 1 ||
       r->dstOffsets[0].z != 0 || r->dstOffsets[1].z != 1)
      return false;

   const uint32_t src_layers = bounded_count(
      r->srcSubresource.baseArrayLayer, r->srcSubresource.layerCount,
      src->vk.array_layers);
   const uint32_t dst_layers = bounded_count(
      r->dstSubresource.baseArrayLayer, r->dstSubresource.layerCount,
      dst->vk.array_layers);
   const uint32_t layers = MIN2(src_layers, dst_layers);
   if (layers == 0U || r->srcSubresource.mipLevel >= src->vk.mip_levels ||
       r->dstSubresource.mipLevel >= dst->vk.mip_levels)
      return true;

   const VkExtent3D src_ext =
      vk_image_mip_level_extent(&src->vk, r->srcSubresource.mipLevel);
   const VkExtent3D dst_ext =
      vk_image_mip_level_extent(&dst->vk, r->dstSubresource.mipLevel);
   if (src_ext.width == 0U || src_ext.height == 0U ||
       dst_ext.width == 0U || dst_ext.height == 0U)
      return true;

   int32_t sx0 = r->srcOffsets[0].x, sx1 = r->srcOffsets[1].x;
   int32_t sy0 = r->srcOffsets[0].y, sy1 = r->srcOffsets[1].y;
   int32_t dx0 = r->dstOffsets[0].x, dx1 = r->dstOffsets[1].x;
   int32_t dy0 = r->dstOffsets[0].y, dy1 = r->dstOffsets[1].y;
   if (dx0 > dx1) {
      int32_t t = dx0; dx0 = dx1; dx1 = t;
      t = sx0; sx0 = sx1; sx1 = t;
   }
   if (dy0 > dy1) {
      int32_t t = dy0; dy0 = dy1; dy1 = t;
      t = sy0; sy0 = sy1; sy1 = t;
   }
   if (dx0 == dx1 || dy0 == dy1)
      return true;

   const int32_t sc_x0 = MAX2(dx0, 0);
   const int32_t sc_y0 = MAX2(dy0, 0);
   const int32_t sc_x1 = MIN2(dx1, (int32_t)dst_ext.width);
   const int32_t sc_y1 = MIN2(dy1, (int32_t)dst_ext.height);
   if (sc_x1 <= sc_x0 || sc_y1 <= sc_y0)
      return true;

   const VkFormat src_fmt = resolve ? resolve_format : src->vk.format;
   const VkFormat dst_fmt = resolve ? resolve_format : dst->vk.format;
   const bool full_cover =
      sc_x0 == 0 && sc_y0 == 0 &&
      sc_x1 == (int32_t)dst_ext.width && sc_y1 == (int32_t)dst_ext.height;

   /* Blit all layers in one pass. Array sampling needs a twiddled source, and
    * the background program only loads the first layer of a color target. A
    * mip that is both read and written must not overlap across layers.
    */
   const bool same_mip = src == dst &&
      r->srcSubresource.mipLevel == r->dstSubresource.mipLevel;
   const uint32_t src_base = r->srcSubresource.baseArrayLayer;
   const uint32_t dst_base = r->dstSubresource.baseArrayLayer;
   uint32_t pass_layers = 1U;
   if (!resolve && (full_cover || depth) &&
       src->memlayout != PVR_MEMLAYOUT_LINEAR &&
       (!same_mip || src_base + layers <= dst_base ||
        dst_base + layers <= src_base))
      pass_layers = pvr_volcanic_xfer_pass_layers(dst, dst_ext, layers);

   VkPipeline pipe = VK_NULL_HANDLE;
   if (pass_layers > 1U) {
      pipe = pvr_volcanic_get_gpu_blit_pipeline(device, dst_fmt, src->vk.samples,
                                                aspect, mode, true);
      if (pipe == VK_NULL_HANDLE)
         pass_layers = 1U;
   }
   const bool layered = pass_layers > 1U;
   if (!layered) {
      pipe = pvr_volcanic_get_gpu_blit_pipeline(device, dst_fmt, src->vk.samples,
                                                aspect, mode, false);
   }
   if (pipe == VK_NULL_HANDLE)
      return false;
   const VkImageViewType view_type =
      layered ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;

   /* The two halves of a strip can round the same interpolated coordinate
    * to opposite sides of a texel boundary. For scaled blits, cover the
    * scissor with one triangle. Double the viewport (not the clip-space
    * positions, which could cause clipping and retriangulation) and UV spans.
    */
   const uint32_t width = dx1 - dx0, height = dy1 - dy0;
   const uint32_t *limit = device->pdevice->vk.properties.maxViewportDimensions;
   const bool scaled = width != (uint32_t)abs(sx1 - sx0) ||
                       height != (uint32_t)abs(sy1 - sy0);
   const bool triangle = !resolve && scaled &&
                         width <= limit[0] / 2 && height <= limit[1] / 2;
   const float span = triangle ? 2.0f : 1.0f;
   const struct {
      float dst_ndc[4];
      float src_uv[4];
   } pc = {
      .dst_ndc = {
         triangle ? -1.0f : 2.0f * dx0 / dst_ext.width - 1.0f,
         triangle ? -1.0f : 2.0f * dy0 / dst_ext.height - 1.0f,
         triangle ? 2.0f : 2.0f * width / dst_ext.width,
         triangle ? 2.0f : 2.0f * height / dst_ext.height,
      },
      .src_uv = {
         resolve ? sx0 : (float)sx0 / src_ext.width,
         resolve ? sy0 : (float)sy0 / src_ext.height,
         resolve ? sx1 - sx0 : span * (sx1 - sx0) / src_ext.width,
         resolve ? sy1 - sy0 : span * (sy1 - sy0) / src_ext.height,
      },
   };

   const struct pvr_volcanic_draw_state saved_draw = cmd_buffer->draw;
   const struct vk_dynamic_graphics_state saved_dyn =
      cmd_buffer->vk.dynamic_graphics_state;

   VkDevice dev_h = pvr_device_to_handle(device);
   VkCommandBuffer cb_h = pvr_volcanic_cmd_buffer_to_handle(cmd_buffer);
   VK_FROM_HANDLE(pvr_descriptor_set_layout, dsl, device->volcanic.blit_dsl);

   const VkViewport vp = {
      .x = triangle ? dx0 : 0,
      .y = triangle ? dy0 : 0,
      .width = triangle ? 2 * width : dst_ext.width,
      .height = triangle ? 2 * height : dst_ext.height,
      .minDepth = 0.0f,
      .maxDepth = 1.0f,
   };
   const VkRect2D scissor = {
      .offset = { sc_x0, sc_y0 },
      .extent = { (uint32_t)(sc_x1 - sc_x0), (uint32_t)(sc_y1 - sc_y0) },
   };
   VkSampler smp =
      device->volcanic.blit_samplers[filter == VK_FILTER_LINEAR ? 1U : 0U];
   cmd_buffer->draw.framebuffer = NULL;

   for (uint32_t l = 0U; l < layers; l += pass_layers) {
      const uint32_t count = MIN2(pass_layers, layers - l);
      const VkImageViewCreateInfo src_ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = srcImage,
         .viewType = view_type,
         .format = src_fmt,
         .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = r->srcSubresource.mipLevel,
            .levelCount = 1U,
            .baseArrayLayer = src_base + l,
            .layerCount = count,
         },
      };
      const VkImageViewCreateInfo dst_ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = dstImage,
         .viewType = view_type,
         .format = dst_fmt,
         .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = r->dstSubresource.mipLevel,
            .levelCount = 1U,
            .baseArrayLayer = dst_base + l,
            .layerCount = count,
         },
      };
      VkImageView src_iv = VK_NULL_HANDLE, dst_iv = VK_NULL_HANDLE;
      if (PVR_PER_ARCH(CreateImageView)(dev_h, &src_ivci, NULL, &src_iv) !=
             VK_SUCCESS ||
          PVR_PER_ARCH(CreateImageView)(dev_h, &dst_ivci, NULL, &dst_iv) !=
             VK_SUCCESS) {
         if (src_iv != VK_NULL_HANDLE)
            PVR_PER_ARCH(DestroyImageView)(dev_h, src_iv, NULL);
         if (dst_iv != VK_NULL_HANDLE)
            PVR_PER_ARCH(DestroyImageView)(dev_h, dst_iv, NULL);
         cmd_buffer->draw = saved_draw;
         cmd_buffer->vk.dynamic_graphics_state = saved_dyn;
         return false;
      }

      uint8_t tmp_storage[256] = { 0 };
      struct pvr_descriptor_set tmp_set = {
         .layout = dsl,
         .mapping = tmp_storage,
         .update_gen = ++cmd_buffer->desc_tmpl_gen_next,
      };
      const VkDescriptorImageInfo img_info = {
         .sampler = smp,
         .imageView = src_iv,
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      const VkWriteDescriptorSet wds = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0U,
         .descriptorCount = 1U,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &img_info,
      };
      pvr_volcanic_write_descriptor_set(device, &tmp_set, &wds);

      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = dst_iv,
         .imageLayout = ds ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                           : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         /* Seed stencil with zero inside the resolve rect. Packed ZLS
          * preserves the other aspect while we replace the set bits.
          */
         .loadOp = stencil ? VK_ATTACHMENT_LOAD_OP_CLEAR :
                   full_cover ? VK_ATTACHMENT_LOAD_OP_DONT_CARE :
                                VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = (ds && !depth_blit) ? scissor :
            (VkRect2D){ { 0, 0 }, { dst_ext.width, dst_ext.height } },
         .layerCount = count,
         .colorAttachmentCount = !ds,
         .pColorAttachments = ds ? NULL : &att,
         .pDepthAttachment = depth ? &att : NULL,
         .pStencilAttachment = stencil ? &att : NULL,
      };

      PVR_PER_ARCH(CmdBeginRendering)(cb_h, &ri);
      PVR_PER_ARCH(CmdBindPipeline)(cb_h, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vk_common_CmdSetViewport(cb_h, 0U, 1U, &vp);
      vk_common_CmdSetScissor(cb_h, 0U, 1U, &scissor);
      const VkPushConstantsInfoKHR pci = {
         .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
         .layout = device->volcanic.blit_pl,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
         .offset = 0U,
         .size = sizeof(pc),
         .pValues = &pc,
      };
      PVR_PER_ARCH(CmdPushConstants2KHR)(cb_h, &pci);
      if (stencil) {
         cmd_buffer->draw.gfx_desc_sets[0] = &tmp_set;
         vk_common_CmdSetStencilReference(cb_h, VK_STENCIL_FACE_FRONT_AND_BACK, 0xffU);
         for (uint32_t bit = 1; bit <= 0x80; bit <<= 1) {
            vk_common_CmdSetStencilWriteMask(cb_h, VK_STENCIL_FACE_FRONT_AND_BACK, bit);
            const VkPushConstantsInfoKHR bit_pc = {
               .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
               .layout = device->volcanic.blit_pl,
               .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
               .offset = sizeof(pc),
               .size = sizeof(bit),
               .pValues = &bit,
            };
            PVR_PER_ARCH(CmdPushConstants2KHR)(cb_h, &bit_pc);
            PVR_PER_ARCH(CmdDraw)(cb_h, 4U, 1U, 0U, 0U);
         }
         pvr_volcanic_cmd_end_rendering_now(cmd_buffer);
         goto destroy_views;
      }

      cmd_buffer->draw.gfx_desc_sets[0] = &tmp_set;
      PVR_PER_ARCH(CmdDraw)(cb_h, triangle ? 3U : 4U, count, 0U, 0U);
      pvr_volcanic_cmd_end_rendering_now(cmd_buffer);

destroy_views:
      PVR_PER_ARCH(DestroyImageView)(dev_h, src_iv, NULL);
      PVR_PER_ARCH(DestroyImageView)(dev_h, dst_iv, NULL);
   }

   cmd_buffer->draw = saved_draw;
   cmd_buffer->vk.dynamic_graphics_state = saved_dyn;
   return true;
}

static void pvr_volcanic_dispatch_internal_compute(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkPipeline pipe_h,
   VkPipelineLayout pl_h,
   const void *pc_data,
   uint32_t pc_size,
   uint32_t gx,
   uint32_t gy,
   uint32_t gz)
{
   const struct pvr_volcanic_pipeline *saved_comp = cmd_buffer->compute_pipeline;
   uint8_t saved_pc[256];
   const uint32_t saved_pc_size = cmd_buffer->draw.push_constants_size;
   const uint32_t saved_vs_pc_gen = cmd_buffer->draw.vs_push_const_gen;
   const uint32_t saved_fs_pc_gen = cmd_buffer->draw.fs_push_const_gen;
   const uint64_t saved_vs_pc_stale = cmd_buffer->draw.vs_pc_stale_mask;
   const uint64_t saved_fs_pc_stale = cmd_buffer->draw.fs_pc_stale_mask;
   if (saved_pc_size > 0U)
      memcpy(saved_pc, cmd_buffer->draw.push_constants, saved_pc_size);

   VkCommandBuffer cb_h = pvr_volcanic_cmd_buffer_to_handle(cmd_buffer);
   struct pvr_volcanic_sub_cmd *sub =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_COMPUTE);
   if (sub) {
      /* By default CmdDispatchBase waits for earlier dispatches, and fences them
       * if there was a barrier. The debug modes don't.
       */
      if (sub->dispatch_count > 0U &&
          cmd_buffer->device->volcanic.cdm_fence_mode !=
             PVR_VOLCANIC_CDM_FENCE_LEGACY)
         pvr_volcanic_emit_cdm_fence(cmd_buffer, sub);
      sub->has_transfer_dispatch = true;
      if (cmd_buffer->syncing_fbcdc_shadows)
         sub->has_internal_transfer_dispatch = true;
   }

   PVR_PER_ARCH(CmdBindPipeline)(cb_h, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_h);
   const VkPushConstantsInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
      .layout = pl_h,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0U,
      .size = pc_size,
      .pValues = pc_data,
   };
   PVR_PER_ARCH(CmdPushConstants2KHR)(cb_h, &pci);
   /* Never take an internal dispatch for one of the application's. */
   const uint32_t saved_origin = cmd_buffer->prof_origin;
   if (saved_origin == 0U)
      cmd_buffer->prof_origin = PVR_KICK_ORIGIN_OTHER;
   const bool saved_internal_xfer = cmd_buffer->in_internal_xfer;
   cmd_buffer->in_internal_xfer = true;
   PVR_PER_ARCH(CmdDispatchBase)(cb_h, 0U, 0U, 0U, gx, gy, gz);
   cmd_buffer->in_internal_xfer = saved_internal_xfer;
   cmd_buffer->prof_origin = saved_origin;

   cmd_buffer->compute_pipeline = saved_comp;
   if (saved_pc_size > 0U)
      memcpy(cmd_buffer->draw.push_constants, saved_pc, saved_pc_size);
   cmd_buffer->draw.push_constants_size = saved_pc_size;
   cmd_buffer->draw.vs_push_const_gen = saved_vs_pc_gen;
   cmd_buffer->draw.fs_push_const_gen = saved_fs_pc_gen;
   cmd_buffer->draw.vs_pc_stale_mask = saved_vs_pc_stale;
   cmd_buffer->draw.fs_pc_stale_mask = saved_fs_pc_stale;
}

struct pvr_volcanic_twiddle_surface_info {
   uint64_t base_va;
   uint64_t base_bo_offset;
   uint32_t mip_blk_w;
   uint32_t mip_blk_h;
   uint32_t tw_w;
   uint32_t tw_h;
   uint32_t layers;
   uint32_t bw;
   uint32_t bh;
   uint32_t bytes;
   uint64_t row_pitch;
   uint64_t layer_pitch;
   uint64_t sub_offset;
   uint64_t span_bytes;
   bool twiddled;
};

static inline void b2i_rej_set(uint64_t *rej_mask_out, uint64_t bits)
{
   if (rej_mask_out)
      *rej_mask_out |= bits;
}

static bool pvr_volcanic_twiddle_surface_info_init(
   const struct pvr_image *img,
   const VkImageSubresourceLayers *sub,
   bool allow_subdword,
   struct pvr_volcanic_twiddle_surface_info *out,
   uint64_t *rej_mask_out)
{
   if (!img || !sub || !img->vma || !img->vma->bo ||
       img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       img->vma->bo_offset > img->vma->bo->size ||
       img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       img->fbcdc.bound ||
       (img->memlayout != PVR_MEMLAYOUT_LINEAR &&
        img->memlayout != PVR_MEMLAYOUT_TWIDDLED)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_OTHER);
      return false;
   }
   if (img->vk.image_type != VK_IMAGE_TYPE_2D) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_IMG_TYPE);
      return false;
   }

   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(img, sub->aspectMask);
   const unsigned plane_idx = plane - img->planes;
   const VkFormat fmt = vk_format_get_plane_format(img->vk.format, plane_idx);
   if (sub->mipLevel >= img->vk.mip_levels ||
       sub->mipLevel >= ARRAY_SIZE(plane->mip_levels) ||
       !(sub->aspectMask & img->vk.aspects) ||
       !util_is_power_of_two_nonzero(sub->aspectMask) ||
       (vk_format_has_depth(img->vk.format) &&
        vk_format_has_stencil(img->vk.format))) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_FMT_BYTES);
      return false;
   }

   const uint32_t layers =
      bounded_count(sub->baseArrayLayer, sub->layerCount, img->vk.array_layers);
   const uint32_t bw = vk_format_get_blockwidth(fmt);
   const uint32_t bh = vk_format_get_blockheight(fmt);
   const uint32_t bytes = vk_format_get_blocksize(fmt);
   const bool subdword = allow_subdword && (bytes == 1U || bytes == 2U) &&
                         bw == 1U && bh == 1U;
   if (!layers || !bw || !bh ||
       (!subdword && bytes != 4U && bytes != 8U && bytes != 16U)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_FMT_BYTES);
      return false;
   }

   VkExtent3D mip_ext = vk_image_mip_level_extent(&img->vk, sub->mipLevel);
   mip_ext.width = block_count(
      vk_format_get_plane_width(img->vk.format, plane_idx, mip_ext.width), bw);
   mip_ext.height = block_count(
      vk_format_get_plane_height(img->vk.format, plane_idx, mip_ext.height), bh);

   VkSubresourceLayout layout = { 0 };
   pvr_get_plane_subresource_layout(plane, sub->mipLevel, sub->baseArrayLayer, &layout);
   const uint64_t img_size =
      MIN2(img->vma->bo->size - img->vma->bo_offset, img->total_size);
   if (layout.offset > img_size || layout.size > img_size - layout.offset ||
       !layout.arrayPitch || layout.size > layout.arrayPitch ||
       layers - 1U > (img_size - layout.offset - layout.size) / layout.arrayPitch) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }

   const bool tw = img->memlayout == PVR_MEMLAYOUT_TWIDDLED;
   uint32_t tw_w = 1U;
   uint32_t tw_h = 1U;
   if (tw) {
      if (subdword && (mip_ext.width > 32768U || mip_ext.height > 32768U)) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_SUBDWORD);
         return false;
      }
      tw_w = MAX2(util_next_power_of_two(mip_ext.width), 1U);
      tw_h = MAX2(util_next_power_of_two(mip_ext.height), 1U);
      if (subdword &&
          (tw_w > 32768U || tw_h > 32768U ||
           (uint64_t)tw_w * tw_h > layout.size / bytes ||
           (uint64_t)tw_w * tw_h > UINT32_MAX / bytes)) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_SUBDWORD);
         return false;
      }
   } else if (subdword) {
      if (!layout.rowPitch || (uint64_t)mip_ext.width * bytes > layout.rowPitch ||
          (uint64_t)mip_ext.height > layout.size / layout.rowPitch) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_SUBDWORD);
         return false;
      }
   }
   const uint64_t span_bytes =
      (uint64_t)(layers - 1U) * layout.arrayPitch + layout.size;

   out->base_va = img->dev_addr.addr + layout.offset;
   out->base_bo_offset = img->vma->bo_offset + layout.offset;
   out->mip_blk_w = mip_ext.width;
   out->mip_blk_h = mip_ext.height;
   out->tw_w = tw_w;
   out->tw_h = tw_h;
   out->layers = layers;
   out->bw = bw;
   out->bh = bh;
   out->bytes = bytes;
   out->row_pitch = layout.rowPitch;
   out->layer_pitch = layout.arrayPitch;
   out->sub_offset = layout.offset;
   out->span_bytes = span_bytes;
   out->twiddled = tw;
   return true;
}

static bool pvr_volcanic_xfer_ranges_overlap(uint64_t a_start,
                                             uint64_t a_len,
                                             uint64_t b_start,
                                             uint64_t b_len)
{
   if (a_len == 0U || b_len == 0U)
      return false;
   const uint64_t a_end = a_start + a_len;
   const uint64_t b_end = b_start + b_len;
   if (a_end < a_start || b_end < b_start)
      return true;
   return a_start < b_end && b_start < a_end;
}

#define PVR_SUBDWORD_COPY_FLAG_SRC_TWIDDLED  (1U << 0)
#define PVR_SUBDWORD_COPY_FLAG_DST_TWIDDLED  (1U << 1)
#define PVR_SUBDWORD_COPY_FLAG_DST_ALIGN4    (1U << 2)
#define PVR_SUBDWORD_COPY_FLAG_ELEM_2B       (1U << 3)
#define PVR_SUBDWORD_COPY_FLAG_DST_TW_VEC    (1U << 4)
#define PVR_SUBDWORD_COPY_FLAG_SRC_TW_VEC    (1U << 5)

struct subdword_copy_constants {
   uint32_t src_va[2];
   uint32_t dst_va[2];
   uint32_t src_row_pitch;
   uint32_t dst_row_pitch;
   uint32_t src_layer_pitch;
   uint32_t dst_layer_pitch;
   uint32_t width;
   uint32_t height;
   uint32_t layers;
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t src_tw_w;
   uint32_t src_tw_h;
   uint32_t dst_tw_w;
   uint32_t dst_tw_h;
   uint32_t flags;
};

static nir_def *subdword_pc(nir_builder *b, unsigned offset, unsigned components)
{
   return nir_load_push_constant(b, components, 32, nir_imm_int(b, offset),
                                 .range = sizeof(struct subdword_copy_constants));
}

static nir_def *twiddle_morton_spread_16(nir_builder *b, nir_def *v)
{
   v = nir_iand_imm(b, v, 0xffffU);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 8)), 0x00ff00ffU);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 4)), 0x0f0f0f0fU);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 2)), 0x33333333U);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 1)), 0x55555555U);
   return v;
}

static nir_def *subdword_pixel_addr(nir_builder *b,
                                    nir_def *layer_va,
                                    nir_def *row_pitch,
                                    nir_def *tw_w,
                                    nir_def *tw_h,
                                    nir_def *twiddled,
                                    nir_def *elem_2b,
                                    nir_def *x,
                                    nir_def *y)
{
   nir_def *x_bytes = nir_bcsel(b, elem_2b, nir_ishl_imm(b, x, 1), x);
   nir_def *lin_off = nir_iadd(b, nir_imul(b, y, row_pitch), x_bytes);
   nir_def *min_dim = nir_umin(b, tw_w, tw_h);
   nir_def *min_bits = nir_find_lsb(b, min_dim);
   nir_def *sq_mask = nir_iadd_imm(b, min_dim, -1);
   nir_def *low = nir_ior(b,
                          twiddle_morton_spread_16(b, nir_iand(b, x, sq_mask)),
                          nir_ishl_imm(b, twiddle_morton_spread_16(b, nir_iand(b, y, sq_mask)), 1));
   nir_def *hi = nir_ior(b, nir_ushr(b, x, min_bits), nir_ushr(b, y, min_bits));
   nir_def *tw_idx = nir_ior(b, low, nir_ishl(b, hi, nir_ishl_imm(b, min_bits, 1)));
   nir_def *tw_off = nir_bcsel(b, elem_2b, nir_ishl_imm(b, tw_idx, 1), tw_idx);
   nir_def *off = nir_bcsel(b, twiddled, tw_off, lin_off);
   return nir_build_addr_iadd(b, layer_va, nir_address_format_2x32bit_global,
                              nir_var_mem_global, off);
}

static nir_shader *build_twiddle_subdword_copy_cs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "pvr_twiddle_subdword_copy");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *src_va = subdword_pc(&b, offsetof(struct subdword_copy_constants, src_va), 2);
   nir_def *dst_va = subdword_pc(&b, offsetof(struct subdword_copy_constants, dst_va), 2);
   nir_def *src_row_pitch = subdword_pc(&b, offsetof(struct subdword_copy_constants, src_row_pitch), 1);
   nir_def *dst_row_pitch = subdword_pc(&b, offsetof(struct subdword_copy_constants, dst_row_pitch), 1);
   nir_def *src_layer_pitch = subdword_pc(&b, offsetof(struct subdword_copy_constants, src_layer_pitch), 1);
   nir_def *dst_layer_pitch = subdword_pc(&b, offsetof(struct subdword_copy_constants, dst_layer_pitch), 1);
   nir_def *width = subdword_pc(&b, offsetof(struct subdword_copy_constants, width), 1);
   nir_def *height = subdword_pc(&b, offsetof(struct subdword_copy_constants, height), 1);
   nir_def *layers = subdword_pc(&b, offsetof(struct subdword_copy_constants, layers), 1);
   nir_def *src_x0 = subdword_pc(&b, offsetof(struct subdword_copy_constants, src_x0), 1);
   nir_def *src_y0 = subdword_pc(&b, offsetof(struct subdword_copy_constants, src_y0), 1);
   nir_def *dst_x0 = subdword_pc(&b, offsetof(struct subdword_copy_constants, dst_x0), 1);
   nir_def *dst_y0 = subdword_pc(&b, offsetof(struct subdword_copy_constants, dst_y0), 1);
   nir_def *src_tw_w = subdword_pc(&b, offsetof(struct subdword_copy_constants, src_tw_w), 1);
   nir_def *src_tw_h = subdword_pc(&b, offsetof(struct subdword_copy_constants, src_tw_h), 1);
   nir_def *dst_tw_w = subdword_pc(&b, offsetof(struct subdword_copy_constants, dst_tw_w), 1);
   nir_def *dst_tw_h = subdword_pc(&b, offsetof(struct subdword_copy_constants, dst_tw_h), 1);
   nir_def *flags = subdword_pc(&b, offsetof(struct subdword_copy_constants, flags), 1);

   nir_def *src_tw = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_SUBDWORD_COPY_FLAG_SRC_TWIDDLED));
   nir_def *dst_tw = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_SUBDWORD_COPY_FLAG_DST_TWIDDLED));
   nir_def *dst_align4 = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_SUBDWORD_COPY_FLAG_DST_ALIGN4));
   nir_def *elem_2b = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_SUBDWORD_COPY_FLAG_ELEM_2B));
   nir_def *dst_tw_vec = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_SUBDWORD_COPY_FLAG_DST_TW_VEC));
   nir_def *src_tw_vec = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_SUBDWORD_COPY_FLAG_SRC_TW_VEC));

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lx = nir_channel(&b, gid, 0);
   nir_def *ly = nir_channel(&b, gid, 1);
   nir_def *lz = nir_channel(&b, gid, 2);

   nir_push_if(&b, dst_tw_vec);
   {
      nir_def *tile_h = nir_bcsel(&b, elem_2b, nir_imm_int(&b, 2), nir_imm_int(&b, 4));
      nir_def *tx_rel = nir_ishl_imm(&b, lx, 2);
      nir_def *ty_rel = nir_imul(&b, ly, tile_h);
      nir_push_if(&b, nir_iand(&b,
                               nir_iand(&b, nir_ult(&b, tx_rel, width),
                                        nir_ult(&b, ty_rel, height)),
                               nir_ult(&b, lz, layers)));
      {
         nir_def *src_layer_va = nir_build_addr_iadd(&b, src_va,
                                                     nir_address_format_2x32bit_global,
                                                     nir_var_mem_global,
                                                     nir_imul(&b, lz, src_layer_pitch));
         nir_def *dst_layer_va = nir_build_addr_iadd(&b, dst_va,
                                                     nir_address_format_2x32bit_global,
                                                     nir_var_mem_global,
                                                     nir_imul(&b, lz, dst_layer_pitch));
         nir_def *daddr = subdword_pixel_addr(&b, dst_layer_va, dst_row_pitch,
                                              dst_tw_w, dst_tw_h,
                                              nir_imm_true(&b), elem_2b,
                                              nir_iadd(&b, dst_x0, tx_rel),
                                              nir_iadd(&b, dst_y0, ty_rel));
         nir_def *sx_bytes = nir_bcsel(&b, elem_2b, nir_ishl_imm(&b, nir_iadd(&b, src_x0, tx_rel), 1),
                                       nir_iadd(&b, src_x0, tx_rel));
         nir_def *sa0 = nir_build_addr_iadd(&b, src_layer_va,
                                            nir_address_format_2x32bit_global,
                                            nir_var_mem_global,
                                            nir_iadd(&b,
                                                     nir_imul(&b, nir_iadd(&b, src_y0, ty_rel),
                                                              src_row_pitch),
                                                     sx_bytes));
         nir_push_if(&b, elem_2b);
         {
            nir_def *sa1 = nir_build_addr_iadd(&b, sa0,
                                               nir_address_format_2x32bit_global,
                                               nir_var_mem_global, src_row_pitch);
            nir_def *r0 = nir_load_global_2x32(&b, 2, 32, sa0, .align_mul = 8);
            nir_def *r1 = nir_load_global_2x32(&b, 2, 32, sa1, .align_mul = 8);
            nir_def *packed = nir_vec4(&b,
                                       nir_channel(&b, r0, 0),
                                       nir_channel(&b, r1, 0),
                                       nir_channel(&b, r0, 1),
                                       nir_channel(&b, r1, 1));
            nir_store_global_2x32(&b, packed, daddr, .write_mask = 0xf, .align_mul = 16);
         }
         nir_push_else(&b, NULL);
         {
            nir_def *sa1 = nir_build_addr_iadd(&b, sa0,
                                               nir_address_format_2x32bit_global,
                                               nir_var_mem_global, src_row_pitch);
            nir_def *sa2 = nir_build_addr_iadd(&b, sa1,
                                               nir_address_format_2x32bit_global,
                                               nir_var_mem_global, src_row_pitch);
            nir_def *sa3 = nir_build_addr_iadd(&b, sa2,
                                               nir_address_format_2x32bit_global,
                                               nir_var_mem_global, src_row_pitch);
            nir_def *r0 = nir_load_global_2x32(&b, 1, 32, sa0, .align_mul = 4);
            nir_def *r1 = nir_load_global_2x32(&b, 1, 32, sa1, .align_mul = 4);
            nir_def *r2 = nir_load_global_2x32(&b, 1, 32, sa2, .align_mul = 4);
            nir_def *r3 = nir_load_global_2x32(&b, 1, 32, sa3, .align_mul = 4);
            nir_def *w0 = nir_ior(&b, nir_iand_imm(&b, r0, 0xffffU),
                                  nir_ishl_imm(&b, r1, 16));
            nir_def *w1 = nir_ior(&b, nir_ushr_imm(&b, r0, 16),
                                  nir_iand_imm(&b, r1, 0xffff0000U));
            nir_def *w2 = nir_ior(&b, nir_iand_imm(&b, r2, 0xffffU),
                                  nir_ishl_imm(&b, r3, 16));
            nir_def *w3 = nir_ior(&b, nir_ushr_imm(&b, r2, 16),
                                  nir_iand_imm(&b, r3, 0xffff0000U));
            nir_store_global_2x32(&b, nir_vec4(&b, w0, w1, w2, w3), daddr,
                                  .write_mask = 0xf, .align_mul = 16);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_push_else(&b, NULL);
   nir_push_if(&b, src_tw_vec);
   {
      nir_def *tile_h = nir_bcsel(&b, elem_2b, nir_imm_int(&b, 2), nir_imm_int(&b, 4));
      nir_def *tx_rel = nir_ishl_imm(&b, lx, 2);
      nir_def *ty_rel = nir_imul(&b, ly, tile_h);
      nir_push_if(&b, nir_iand(&b,
                               nir_iand(&b, nir_ult(&b, tx_rel, width),
                                        nir_ult(&b, ty_rel, height)),
                               nir_ult(&b, lz, layers)));
      {
         nir_def *src_layer_va = nir_build_addr_iadd(&b, src_va,
                                                     nir_address_format_2x32bit_global,
                                                     nir_var_mem_global,
                                                     nir_imul(&b, lz, src_layer_pitch));
         nir_def *dst_layer_va = nir_build_addr_iadd(&b, dst_va,
                                                     nir_address_format_2x32bit_global,
                                                     nir_var_mem_global,
                                                     nir_imul(&b, lz, dst_layer_pitch));
         nir_def *saddr = subdword_pixel_addr(&b, src_layer_va, src_row_pitch,
                                              src_tw_w, src_tw_h,
                                              nir_imm_true(&b), elem_2b,
                                              nir_iadd(&b, src_x0, tx_rel),
                                              nir_iadd(&b, src_y0, ty_rel));
         nir_def *dx_bytes = nir_bcsel(&b, elem_2b, nir_ishl_imm(&b, nir_iadd(&b, dst_x0, tx_rel), 1),
                                       nir_iadd(&b, dst_x0, tx_rel));
         nir_def *da0 = nir_build_addr_iadd(&b, dst_layer_va,
                                            nir_address_format_2x32bit_global,
                                            nir_var_mem_global,
                                            nir_iadd(&b,
                                                     nir_imul(&b, nir_iadd(&b, dst_y0, ty_rel),
                                                              dst_row_pitch),
                                                     dx_bytes));
         nir_def *v = nir_load_global_2x32(&b, 4, 32, saddr, .align_mul = 16);
         nir_def *w0 = nir_channel(&b, v, 0);
         nir_def *w1 = nir_channel(&b, v, 1);
         nir_def *w2 = nir_channel(&b, v, 2);
         nir_def *w3 = nir_channel(&b, v, 3);
         nir_push_if(&b, elem_2b);
         {
            nir_def *da1 = nir_build_addr_iadd(&b, da0,
                                               nir_address_format_2x32bit_global,
                                               nir_var_mem_global, dst_row_pitch);
            nir_store_global_2x32(&b, nir_vec2(&b, w0, w2), da0,
                                  .write_mask = 0x3, .align_mul = 8);
            nir_store_global_2x32(&b, nir_vec2(&b, w1, w3), da1,
                                  .write_mask = 0x3, .align_mul = 8);
         }
         nir_push_else(&b, NULL);
         {
            nir_def *da1 = nir_build_addr_iadd(&b, da0,
                                               nir_address_format_2x32bit_global,
                                               nir_var_mem_global, dst_row_pitch);
            nir_def *da2 = nir_build_addr_iadd(&b, da1,
                                               nir_address_format_2x32bit_global,
                                               nir_var_mem_global, dst_row_pitch);
            nir_def *da3 = nir_build_addr_iadd(&b, da2,
                                               nir_address_format_2x32bit_global,
                                               nir_var_mem_global, dst_row_pitch);
            nir_def *r0 = nir_ior(&b, nir_iand_imm(&b, w0, 0xffffU),
                                  nir_ishl_imm(&b, w1, 16));
            nir_def *r1 = nir_ior(&b, nir_ushr_imm(&b, w0, 16),
                                  nir_iand_imm(&b, w1, 0xffff0000U));
            nir_def *r2 = nir_ior(&b, nir_iand_imm(&b, w2, 0xffffU),
                                  nir_ishl_imm(&b, w3, 16));
            nir_def *r3 = nir_ior(&b, nir_ushr_imm(&b, w2, 16),
                                  nir_iand_imm(&b, w3, 0xffff0000U));
            nir_store_global_2x32(&b, r0, da0, .write_mask = 0x1, .align_mul = 4);
            nir_store_global_2x32(&b, r1, da1, .write_mask = 0x1, .align_mul = 4);
            nir_store_global_2x32(&b, r2, da2, .write_mask = 0x1, .align_mul = 4);
            nir_store_global_2x32(&b, r3, da3, .write_mask = 0x1, .align_mul = 4);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_push_else(&b, NULL);
   nir_push_if(&b, nir_iand(&b, nir_ult(&b, ly, height), nir_ult(&b, lz, layers)));
   {
      nir_def *src_layer_va = nir_build_addr_iadd(&b, src_va,
                                                  nir_address_format_2x32bit_global,
                                                  nir_var_mem_global,
                                                  nir_imul(&b, lz, src_layer_pitch));
      nir_def *dst_layer_va = nir_build_addr_iadd(&b, dst_va,
                                                  nir_address_format_2x32bit_global,
                                                  nir_var_mem_global,
                                                  nir_imul(&b, lz, dst_layer_pitch));
      nir_def *sy = nir_iadd(&b, src_y0, ly);
      nir_def *dy = nir_iadd(&b, dst_y0, ly);

      nir_push_if(&b, dst_align4);
      {
         nir_def *dst_row_va = nir_build_addr_iadd(&b, dst_layer_va,
                                                   nir_address_format_2x32bit_global,
                                                   nir_var_mem_global,
                                                   nir_imul(&b, dy, dst_row_pitch));
         nir_push_if(&b, elem_2b);
         {
            nir_def *x0 = nir_ishl_imm(&b, lx, 1);
            nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, x0, 1), width));
            {
               nir_def *s0 = subdword_pixel_addr(&b, src_layer_va, src_row_pitch,
                                                 src_tw_w, src_tw_h, src_tw, elem_2b,
                                                 nir_iadd(&b, src_x0, x0), sy);
               nir_def *s1 = subdword_pixel_addr(&b, src_layer_va, src_row_pitch,
                                                 src_tw_w, src_tw_h, src_tw, elem_2b,
                                                 nir_iadd(&b, src_x0, nir_iadd_imm(&b, x0, 1)), sy);
               nir_def *v0 = nir_u2u32(&b, nir_load_global_2x32(&b, 1, 16, s0, .align_mul = 2));
               nir_def *v1 = nir_u2u32(&b, nir_load_global_2x32(&b, 1, 16, s1, .align_mul = 2));
               nir_def *packed = nir_ior(&b, v0, nir_ishl_imm(&b, v1, 16));
               nir_def *daddr = nir_build_addr_iadd(&b, dst_row_va,
                                                    nir_address_format_2x32bit_global,
                                                    nir_var_mem_global,
                                                    nir_ishl_imm(&b, nir_iadd(&b, dst_x0, x0), 1));
               nir_store_global_2x32(&b, packed, daddr, .write_mask = 1, .align_mul = 4);
            }
            nir_push_else(&b, NULL);
            {
               nir_push_if(&b, nir_ult(&b, x0, width));
               {
                  nir_def *s0 = subdword_pixel_addr(&b, src_layer_va, src_row_pitch,
                                                    src_tw_w, src_tw_h, src_tw, elem_2b,
                                                    nir_iadd(&b, src_x0, x0), sy);
                  nir_def *v0 = nir_load_global_2x32(&b, 1, 16, s0, .align_mul = 2);
                  nir_def *daddr = nir_build_addr_iadd(&b, dst_row_va,
                                                       nir_address_format_2x32bit_global,
                                                       nir_var_mem_global,
                                                       nir_ishl_imm(&b, nir_iadd(&b, dst_x0, x0), 1));
                  nir_store_global_2x32(&b, v0, daddr, .write_mask = 1, .align_mul = 2);
               }
               nir_pop_if(&b, NULL);
            }
            nir_pop_if(&b, NULL);
         }
         nir_push_else(&b, NULL);
         {
            nir_def *x0 = nir_ishl_imm(&b, lx, 2);
            nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, x0, 3), width));
            {
               nir_def *packed = nir_imm_int(&b, 0);
               for (unsigned k = 0U; k < 4U; k++) {
                  nir_def *saddr = subdword_pixel_addr(&b, src_layer_va, src_row_pitch,
                                                       src_tw_w, src_tw_h, src_tw, elem_2b,
                                                       nir_iadd(&b, src_x0, nir_iadd_imm(&b, x0, k)), sy);
                  nir_def *v = nir_u2u32(&b, nir_load_global_2x32(&b, 1, 8, saddr, .align_mul = 1));
                  if (k > 0U)
                     v = nir_ishl_imm(&b, v, k * 8U);
                  packed = nir_ior(&b, packed, v);
               }
               nir_def *daddr = nir_build_addr_iadd(&b, dst_row_va,
                                                    nir_address_format_2x32bit_global,
                                                    nir_var_mem_global,
                                                    nir_iadd(&b, dst_x0, x0));
               nir_store_global_2x32(&b, packed, daddr, .write_mask = 1, .align_mul = 4);
            }
            nir_push_else(&b, NULL);
            {
               for (unsigned k = 0U; k < 3U; k++) {
                  nir_def *xk = nir_iadd_imm(&b, x0, k);
                  nir_push_if(&b, nir_ult(&b, xk, width));
                  {
                     nir_def *saddr = subdword_pixel_addr(&b, src_layer_va, src_row_pitch,
                                                          src_tw_w, src_tw_h, src_tw, elem_2b,
                                                          nir_iadd(&b, src_x0, xk), sy);
                     nir_def *v = nir_load_global_2x32(&b, 1, 8, saddr, .align_mul = 1);
                     nir_def *daddr = nir_build_addr_iadd(&b, dst_row_va,
                                                          nir_address_format_2x32bit_global,
                                                          nir_var_mem_global,
                                                          nir_iadd(&b, dst_x0, xk));
                     nir_store_global_2x32(&b, v, daddr, .write_mask = 1, .align_mul = 1);
                  }
                  nir_pop_if(&b, NULL);
               }
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_push_else(&b, NULL);
      {
         nir_push_if(&b, nir_ult(&b, lx, width));
         {
            nir_def *saddr = subdword_pixel_addr(&b, src_layer_va, src_row_pitch,
                                                 src_tw_w, src_tw_h, src_tw, elem_2b,
                                                 nir_iadd(&b, src_x0, lx), sy);
            nir_def *daddr = subdword_pixel_addr(&b, dst_layer_va, dst_row_pitch,
                                                 dst_tw_w, dst_tw_h, dst_tw, elem_2b,
                                                 nir_iadd(&b, dst_x0, lx), dy);
            nir_push_if(&b, elem_2b);
            {
               nir_def *v = nir_load_global_2x32(&b, 1, 16, saddr, .align_mul = 2);
               nir_store_global_2x32(&b, v, daddr, .write_mask = 1, .align_mul = 2);
            }
            nir_push_else(&b, NULL);
            {
               nir_def *v = nir_load_global_2x32(&b, 1, 8, saddr, .align_mul = 1);
               nir_store_global_2x32(&b, v, daddr, .write_mask = 1, .align_mul = 1);
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static bool pvr_volcanic_ensure_twiddle_subdword_copy(struct pvr_device *device)
{
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (device->volcanic.twiddle_subdword_pipe != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return true;
   }

   VkDevice dev_h = pvr_device_to_handle(device);
   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0U,
      .size = sizeof(struct subdword_copy_constants),
   };
   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1U,
      .pPushConstantRanges = &pc_range,
   };
   if (device->volcanic.twiddle_subdword_pl == VK_NULL_HANDLE &&
       vk_common_CreatePipelineLayout(
          dev_h, &pl_ci, NULL, &device->volcanic.twiddle_subdword_pl) != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   const VkPipelineShaderStageNirCreateInfoMESA stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_twiddle_subdword_copy_cs(),
   };
   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &stage,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = device->volcanic.twiddle_subdword_pl,
   };
   VkResult res = PVR_PER_ARCH(CreateComputePipelines)(
      dev_h, VK_NULL_HANDLE, 1U, &cpci, NULL, &device->volcanic.twiddle_subdword_pipe);
   ralloc_free(stage.nir);
   if (res == VK_SUCCESS) {
      struct pvr_volcanic_pipeline *pipe =
         pvr_volcanic_pipeline_from_handle(device->volcanic.twiddle_subdword_pipe);
      if (pipe)
         pipe->compute.prof_hash = PVR_KICK_HASH_SUBDWORD_TWIDDLE;
   }
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return res == VK_SUCCESS;
}

static bool pvr_volcanic_subdword_aligned_span(uint64_t start,
                                               uint64_t span,
                                               uint64_t bo_size,
                                               uint64_t *out_start,
                                               uint64_t *out_span)
{
   if (span > UINT64_MAX - start)
      return false;
   const uint64_t end = start + span;
   if (end > UINT64_MAX - 3ULL)
      return false;
   const uint64_t aligned_start = start & ~3ULL;
   const uint64_t aligned_end = (end + 3ULL) & ~3ULL;
   if (aligned_end > bo_size)
      return false;
   *out_start = aligned_start;
   *out_span = aligned_end - aligned_start;
   return true;
}

static bool pvr_volcanic_dispatch_subdword_twiddle_copy(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_winsys_bo *src_bo, uint64_t src_bo_off, uint64_t src_span,
   struct pvr_winsys_bo *dst_bo, uint64_t dst_bo_off, uint64_t dst_span,
   uint64_t src_va, uint64_t dst_va,
   uint32_t src_row_pitch, uint32_t dst_row_pitch,
   uint32_t src_layer_pitch, uint32_t dst_layer_pitch,
   uint32_t width, uint32_t height, uint32_t layers,
   uint32_t src_x0, uint32_t src_y0,
   uint32_t dst_x0, uint32_t dst_y0,
   uint32_t src_tw_w, uint32_t src_tw_h,
   uint32_t dst_tw_w, uint32_t dst_tw_h,
   bool src_tw, bool dst_tw, uint32_t elem_bytes)
{
   struct pvr_device *device = cmd_buffer->device;
   if (layers == 0U || layers > 65535U ||
       (elem_bytes == 2U && (((src_va | dst_va | src_row_pitch | dst_row_pitch |
                               src_layer_pitch | dst_layer_pitch) & 1ULL) != 0ULL)) ||
       (uint64_t)(layers - 1U) * src_layer_pitch > UINT32_MAX ||
       (uint64_t)(layers - 1U) * dst_layer_pitch > UINT32_MAX)
      return false;

   uint64_t chk_dst_start = 0U, chk_dst_span = 0U;
   if (!pvr_volcanic_subdword_aligned_span(dst_bo_off, dst_span, dst_bo->size,
                                           &chk_dst_start, &chk_dst_span))
      return false;
   if (src_bo == dst_bo &&
       pvr_volcanic_xfer_ranges_overlap(src_bo_off, src_span,
                                        chk_dst_start, chk_dst_span))
      return false;

   const uint32_t tile_h_tw = elem_bytes == 2U ? 2U : 4U;
   const uint64_t src_align_mask = elem_bytes == 2U ? 7ULL : 3ULL;
   const bool dst_tw_vec =
      dst_tw && !src_tw &&
      dst_tw_w >= 4U && dst_tw_w < 65536U &&
      dst_tw_h >= tile_h_tw && dst_tw_h < 65536U &&
      ((dst_va | dst_layer_pitch) & 15ULL) == 0ULL &&
      (dst_x0 & 3U) == 0U && (dst_y0 & (tile_h_tw - 1U)) == 0U &&
      (((src_va + (uint64_t)src_x0 * elem_bytes) | src_row_pitch |
        src_layer_pitch) & src_align_mask) == 0ULL &&
      width >= 4U && height >= tile_h_tw &&
      (width & 3U) == 0U && (height & (tile_h_tw - 1U)) == 0U;
   const bool src_tw_vec =
      src_tw && !dst_tw &&
      src_tw_w >= 4U && src_tw_w < 65536U &&
      src_tw_h >= tile_h_tw && src_tw_h < 65536U &&
      ((src_va | src_layer_pitch) & 15ULL) == 0ULL &&
      (src_x0 & 3U) == 0U && (src_y0 & (tile_h_tw - 1U)) == 0U &&
      (((dst_va + (uint64_t)dst_x0 * elem_bytes) | dst_row_pitch |
        dst_layer_pitch) & src_align_mask) == 0ULL &&
      width >= 4U && height >= tile_h_tw &&
      (width & 3U) == 0U && (height & (tile_h_tw - 1U)) == 0U;
   const bool dst_align4 =
      !dst_tw_vec && !src_tw_vec && !dst_tw &&
      ((dst_va | dst_row_pitch | dst_layer_pitch |
        ((uint64_t)dst_x0 * elem_bytes)) & 3ULL) == 0ULL;
   const uint32_t elems_per_dw = elem_bytes == 2U ? 2U : 4U;
   const uint32_t lanes_x =
      (dst_tw_vec || src_tw_vec) ? (width / 4U)
                 : (dst_align4 ? DIV_ROUND_UP(width, elems_per_dw) : width);
   const uint32_t lanes_y =
      (dst_tw_vec || src_tw_vec) ? (height / tile_h_tw) : height;
   const uint32_t gx = DIV_ROUND_UP(lanes_x, 8U);
   const uint32_t gy = DIV_ROUND_UP(lanes_y, 8U);
   if (gx == 0U || gy == 0U || gx > 65535U || gy > 65535U)
      return false;

   if (!pvr_volcanic_ensure_twiddle_subdword_copy(device))
      return false;

   const struct subdword_copy_constants pc = {
      .src_va = { (uint32_t)src_va, (uint32_t)(src_va >> 32) },
      .dst_va = { (uint32_t)dst_va, (uint32_t)(dst_va >> 32) },
      .src_row_pitch = src_row_pitch,
      .dst_row_pitch = dst_row_pitch,
      .src_layer_pitch = src_layer_pitch,
      .dst_layer_pitch = dst_layer_pitch,
      .width = width,
      .height = height,
      .layers = layers,
      .src_x0 = src_x0,
      .src_y0 = src_y0,
      .dst_x0 = dst_x0,
      .dst_y0 = dst_y0,
      .src_tw_w = src_tw_w,
      .src_tw_h = src_tw_h,
      .dst_tw_w = dst_tw_w,
      .dst_tw_h = dst_tw_h,
      .flags = (src_tw ? PVR_SUBDWORD_COPY_FLAG_SRC_TWIDDLED : 0U) |
               (dst_tw ? PVR_SUBDWORD_COPY_FLAG_DST_TWIDDLED : 0U) |
               (dst_align4 ? PVR_SUBDWORD_COPY_FLAG_DST_ALIGN4 : 0U) |
               (elem_bytes == 2U ? PVR_SUBDWORD_COPY_FLAG_ELEM_2B : 0U) |
               (dst_tw_vec ? PVR_SUBDWORD_COPY_FLAG_DST_TW_VEC : 0U) |
               (src_tw_vec ? PVR_SUBDWORD_COPY_FLAG_SRC_TW_VEC : 0U),
   };

   pvr_volcanic_dispatch_internal_compute(
      cmd_buffer,
      device->volcanic.twiddle_subdword_pipe,
      device->volcanic.twiddle_subdword_pl,
      &pc,
      sizeof(pc),
      gx,
      gy,
      layers);
   pvr_volcanic_prof_xfer(cmd_buffer,
                          width,
                          height,
                          (uint64_t)width * height * layers * elem_bytes);
   return true;
}

#define PVR_BPTC_DECODE_FLAG_SIGNED       (1U << 0)
#define PVR_BPTC_DECODE_FLAG_SUBBLOCK     (1U << 1)
#define PVR_BPTC_DECODE_FLAG_SRC_TWIDDLED (1U << 2)

struct pvr_volcanic_bptc_decode_constants {
   uint32_t src_va[2];
   uint32_t dst_va[2];
   uint32_t src_row_pitch;
   uint32_t src_layer_pitch;
   uint32_t dst_layer_pitch;
   uint32_t blocks_w;
   uint32_t blocks_h;
   uint32_t dst_bx0;
   uint32_t dst_by0;
   uint32_t tw_bw;
   uint32_t tw_bh;
   uint32_t flags;
   uint32_t src_bx0;
   uint32_t src_by0;
   uint32_t src_tw_bw;
   uint32_t src_tw_bh;
};

static bool pvr_volcanic_bptc_is_bc6h(const struct pvr_image *img)
{
   return img->vk.format == VK_FORMAT_BC6H_UFLOAT_BLOCK ||
          img->vk.format == VK_FORMAT_BC6H_SFLOAT_BLOCK;
}

static bool pvr_volcanic_ensure_bptc_decode(struct pvr_device *device,
                                            bool is_bc6h)
{
   VkPipeline *pipe = is_bc6h ? &device->volcanic.bptc_bc6h_pipe
                              : &device->volcanic.bptc_bc7_pipe;
   VkShaderModule *sm = is_bc6h ? &device->volcanic.bptc_bc6h_cs
                                : &device->volcanic.bptc_bc7_cs;
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (*pipe != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return true;
   }

   VkDevice dev_h = pvr_device_to_handle(device);
   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0U,
      .size = sizeof(struct pvr_volcanic_bptc_decode_constants),
   };
   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1U,
      .pPushConstantRanges = &pc_range,
   };
   if (device->volcanic.bptc_decode_pl == VK_NULL_HANDLE &&
       vk_common_CreatePipelineLayout(
          dev_h, &pl_ci, NULL, &device->volcanic.bptc_decode_pl) != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   const uint32_t *spv = is_bc6h ? pvr_volcanic_bptc_bc6h_cs_spv
                                 : pvr_volcanic_bptc_bc7_cs_spv;
   const size_t spv_bytes = is_bc6h ? sizeof(pvr_volcanic_bptc_bc6h_cs_spv)
                                    : sizeof(pvr_volcanic_bptc_bc7_cs_spv);
   const VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_bytes,
      .pCode = spv,
   };
   if (*sm == VK_NULL_HANDLE &&
       vk_common_CreateShaderModule(dev_h, &smci, NULL, sm) != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = *sm,
         .pName = "main",
      },
      .layout = device->volcanic.bptc_decode_pl,
   };
   VkResult res = PVR_PER_ARCH(CreateComputePipelines)(
      dev_h, VK_NULL_HANDLE, 1U, &cpci, NULL, pipe);
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return res == VK_SUCCESS;
}

/* Check that the decoder can write a region of a BPTC image's sampled shadow,
 * and fill in everything in pc that does not depend on the source.
 */
static bool pvr_volcanic_bptc_decode_dst_init(
   struct pvr_device *device,
   const struct pvr_image *img,
   const VkImageSubresourceLayers *sub,
   VkOffset3D offset,
   VkExtent3D extent,
   struct pvr_volcanic_bptc_decode_constants *pc,
   uint32_t *layers_out,
   uint64_t *rej_mask_out)
{
   if (device->volcanic.cpu_transfer ||
       device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_VOLCANIC ||
       !img || !img->has_bptc_shadow || !img->bptc_shadow_bo ||
       !img->bptc_shadow_bo->vma || !img->bptc_shadow_bo->vma->bo ||
       img->bptc_shadow_bo->vma->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       img->bptc_shadow_memlayout != PVR_MEMLAYOUT_TWIDDLED ||
       img->vk.image_type != VK_IMAGE_TYPE_2D ||
       img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       (img->vk.create_flags &
        (VK_IMAGE_CREATE_ALIAS_BIT |
         VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT)) != 0U ||
       sub->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       offset.z != 0 || extent.depth != 1U) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_META);
      return false;
   }

   const VkFormat fmt = img->vk.format;
   bool is_bc6h = false;
   bool is_signed = false;
   if (fmt == VK_FORMAT_BC7_UNORM_BLOCK || fmt == VK_FORMAT_BC7_SRGB_BLOCK) {
      is_bc6h = false;
   } else if (fmt == VK_FORMAT_BC6H_UFLOAT_BLOCK) {
      is_bc6h = true;
      is_signed = false;
   } else if (fmt == VK_FORMAT_BC6H_SFLOAT_BLOCK) {
      is_bc6h = true;
      is_signed = true;
   } else {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_META);
      return false;
   }

   if (sub->mipLevel >= img->vk.mip_levels ||
       sub->mipLevel >= ARRAY_SIZE(img->bptc_shadow_plane.mip_levels)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_META);
      return false;
   }

   const uint32_t layers =
      bounded_count(sub->baseArrayLayer, sub->layerCount, img->vk.array_layers);
   if (layers == 0U || layers > 65535U) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_META);
      return false;
   }

   const VkExtent3D mip_ext = vk_image_mip_level_extent(&img->vk, sub->mipLevel);
   /* Require block-aligned offsets; allow partial edge extents that reach the
    * end of a non-multiple-of-4 mip level.
    */
   if (offset.x < 0 || offset.y < 0 ||
       (offset.x & 3) != 0 || (offset.y & 3) != 0 ||
       extent.width == 0U || extent.height == 0U ||
       ((extent.width & 3U) != 0U &&
        (uint64_t)offset.x + extent.width != mip_ext.width) ||
       ((extent.height & 3U) != 0U &&
        (uint64_t)offset.y + extent.height != mip_ext.height)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_UNALIGNED);
      return false;
   }

   const uint32_t mip_bw = DIV_ROUND_UP(mip_ext.width, 4U);
   const uint32_t mip_bh = DIV_ROUND_UP(mip_ext.height, 4U);
   const uint32_t ox = (uint32_t)offset.x / 4U;
   const uint32_t oy = (uint32_t)offset.y / 4U;
   const uint32_t bw = DIV_ROUND_UP(extent.width, 4U);
   const uint32_t bh = DIV_ROUND_UP(extent.height, 4U);
   if (bw == 0U || bh == 0U ||
       (uint64_t)ox + bw > mip_bw ||
       (uint64_t)oy + bh > mip_bh) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_BOUNDS);
      return false;
   }

   VkSubresourceLayout layout = { 0 };
   pvr_get_plane_subresource_layout(&img->bptc_shadow_plane,
                                    sub->mipLevel,
                                    sub->baseArrayLayer,
                                    &layout);
   const uint64_t shadow_size = img->bptc_shadow_plane.size;
   const uint32_t tw_w = MAX2(util_next_power_of_two(mip_ext.width), 1U);
   const uint32_t tw_h = MAX2(util_next_power_of_two(mip_ext.height), 1U);
   const bool subblock = tw_w < 4U || tw_h < 4U;
   const uint64_t dst_va = img->bptc_shadow_bo->vma->dev_addr.addr + layout.offset;
   if (layout.offset > shadow_size ||
       layout.size > shadow_size - layout.offset) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_BOUNDS);
      return false;
   }

   uint32_t pc_tw_bw = 0U;
   uint32_t pc_tw_bh = 0U;
   if (subblock) {
      const uint64_t cpp = is_bc6h ? 8ULL : 4ULL;
      if (tw_w > 65536U || tw_h > 65536U ||
          (uint64_t)tw_w * tw_h > layout.size / cpp ||
          (uint64_t)tw_w * tw_h > UINT32_MAX / cpp ||
          (layers > 1U &&
           (!layout.arrayPitch || layout.size > layout.arrayPitch ||
            (layout.arrayPitch & (cpp - 1ULL)) != 0ULL ||
            layers - 1U > (shadow_size - layout.offset - layout.size) / layout.arrayPitch ||
            (uint64_t)(layers - 1U) * layout.arrayPitch +
               (uint64_t)tw_w * tw_h * cpp > UINT32_MAX))) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_BOUNDS);
         return false;
      }
      if ((dst_va & (cpp - 1ULL)) != 0ULL) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_ALIGN16_OVLP);
         return false;
      }
      pc_tw_bw = tw_w;
      pc_tw_bh = tw_h;
   } else {
      const uint32_t tw_bw = tw_w / 4U;
      const uint32_t tw_bh = tw_h / 4U;
      const uint64_t tile_bytes = is_bc6h ? 128ULL : 64ULL;
      if ((tw_w & 3U) != 0U || (tw_h & 3U) != 0U ||
          tw_bw > 32768U || tw_bh > 32768U ||
          (uint64_t)tw_bw * tw_bh > layout.size / tile_bytes ||
          (uint64_t)tw_bw * tw_bh > UINT32_MAX / tile_bytes ||
          (layers > 1U &&
           (!layout.arrayPitch || layout.size > layout.arrayPitch ||
            (layout.arrayPitch & 15ULL) != 0ULL ||
            layers - 1U > (shadow_size - layout.offset - layout.size) / layout.arrayPitch ||
            (uint64_t)(layers - 1U) * layout.arrayPitch +
               (uint64_t)tw_bw * tw_bh * tile_bytes > UINT32_MAX))) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_BOUNDS);
         return false;
      }
      if ((dst_va & 15ULL) != 0ULL) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_ALIGN16_OVLP);
         return false;
      }
      pc_tw_bw = tw_bw;
      pc_tw_bh = tw_bh;
   }

   if (DIV_ROUND_UP(bw, 8U) > 65535U || DIV_ROUND_UP(bh, 8U) > 65535U) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_PIPE_OR_GRID);
      return false;
   }

   *pc = (struct pvr_volcanic_bptc_decode_constants){
      .dst_va = { (uint32_t)dst_va, (uint32_t)(dst_va >> 32) },
      .dst_layer_pitch = layers > 1U ? (uint32_t)layout.arrayPitch : 0U,
      .blocks_w = bw,
      .blocks_h = bh,
      .dst_bx0 = ox,
      .dst_by0 = oy,
      .tw_bw = pc_tw_bw,
      .tw_bh = pc_tw_bh,
      .flags = (is_signed ? PVR_BPTC_DECODE_FLAG_SIGNED : 0U) |
               (subblock ? PVR_BPTC_DECODE_FLAG_SUBBLOCK : 0U),
   };
   *layers_out = layers;
   return true;
}

static void pvr_volcanic_dispatch_bptc_decode(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_image *img,
   const struct pvr_volcanic_bptc_decode_constants *pc,
   uint32_t layers)
{
   struct pvr_device *device = cmd_buffer->device;

   pvr_volcanic_dispatch_internal_compute(
      cmd_buffer,
      pvr_volcanic_bptc_is_bc6h(img) ? device->volcanic.bptc_bc6h_pipe
                                     : device->volcanic.bptc_bc7_pipe,
      device->volcanic.bptc_decode_pl,
      pc,
      sizeof(*pc),
      DIV_ROUND_UP(pc->blocks_w, 8U),
      DIV_ROUND_UP(pc->blocks_h, 8U),
      layers);
}

bool pvr_volcanic_try_gpu_bptc_b2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *r,
   uint64_t *rej_mask_out)
{
   struct pvr_device *device = cmd_buffer->device;
   if (!buf || !buf->vma || !buf->vma->bo ||
       buf->vma->bo_offset > buf->vma->bo->size ||
       buf->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_META);
      return false;
   }

   struct pvr_volcanic_bptc_decode_constants pc;
   uint32_t layers;
   if (!pvr_volcanic_bptc_decode_dst_init(device, img, &r->imageSubresource,
                                          r->imageOffset, r->imageExtent,
                                          &pc, &layers, rej_mask_out))
      return false;

   if ((r->bufferRowLength & 3U) != 0U || (r->bufferImageHeight & 3U) != 0U) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_UNALIGNED);
      return false;
   }

   const uint32_t row_blks =
      r->bufferRowLength ? (r->bufferRowLength / 4U) : pc.blocks_w;
   const uint32_t img_h_blks =
      r->bufferImageHeight ? (r->bufferImageHeight / 4U) : pc.blocks_h;
   if (row_blks < pc.blocks_w || img_h_blks < pc.blocks_h) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_BOUNDS);
      return false;
   }

   const uint64_t src_row_pitch = (uint64_t)row_blks * 16ULL;
   const uint64_t src_layer_pitch = src_row_pitch * img_h_blks;
   const uint64_t last_layer =
      (uint64_t)(pc.blocks_h - 1U) * src_row_pitch + (uint64_t)pc.blocks_w * 16ULL;
   const uint64_t buf_size =
      MIN2(buf->vma->bo->size - buf->vma->bo_offset, buf->vk.size);
   if (src_row_pitch > UINT32_MAX || src_layer_pitch > UINT32_MAX ||
       r->bufferOffset > buf_size || last_layer > buf_size - r->bufferOffset ||
       (layers > 1U &&
        (!src_layer_pitch ||
         layers - 1U > (buf_size - r->bufferOffset - last_layer) / src_layer_pitch ||
         (uint64_t)(layers - 1U) * src_layer_pitch + last_layer > UINT32_MAX)) ||
       (layers == 1U && last_layer > UINT32_MAX)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_BOUNDS);
      return false;
   }

   const uint64_t src_va = buf->dev_addr.addr + r->bufferOffset;
   if (buf->vma->bo == img->bptc_shadow_bo->bo ||
       (src_va & 15ULL) != 0ULL) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_ALIGN16_OVLP);
      return false;
   }

   if (!pvr_volcanic_ensure_bptc_decode(device, pvr_volcanic_bptc_is_bc6h(img))) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_BPTC_PIPE_OR_GRID);
      return false;
   }

   /* Copies out of the image read the blocks, not the shadow. Keep both in
    * step. Nothing below can fail, so a rejected raw copy leaves neither plane
    * written by the GPU and the CPU path replays the whole region.
    */
   if ((img->vk.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0U &&
       !pvr_volcanic_try_gpu_twiddle_b2i(cmd_buffer, buf, img, r, true,
                                         rej_mask_out))
      return false;

   pc.src_va[0] = (uint32_t)src_va;
   pc.src_va[1] = (uint32_t)(src_va >> 32);
   pc.src_row_pitch = (uint32_t)src_row_pitch;
   pc.src_layer_pitch = layers > 1U ? (uint32_t)src_layer_pitch : 0U;

   pvr_volcanic_dispatch_bptc_decode(cmd_buffer, img, &pc, layers);
   return true;
}

/* Copy to a BPTC image. Both dispatches read only the source's blocks: one
 * copies them, the other decodes them into the shadow.
 */
bool pvr_volcanic_try_gpu_bptc_i2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img,
   const VkImageCopy2 *r)
{
   struct pvr_device *device = cmd_buffer->device;
   if (!src_img || !dst_img || r->srcOffset.z != 0)
      return false;

   struct pvr_volcanic_bptc_decode_constants pc;
   uint32_t layers;
   if (!pvr_volcanic_bptc_decode_dst_init(device, dst_img, &r->dstSubresource,
                                          r->dstOffset, r->extent,
                                          &pc, &layers, NULL))
      return false;

   /* The extent is in source texels, so only take sources with 4x4 blocks. */
   struct pvr_volcanic_twiddle_surface_info s;
   if (!pvr_volcanic_twiddle_surface_info_init(src_img, &r->srcSubresource,
                                               false, &s, NULL) ||
       s.bytes != 16U || s.bw != 4U || s.bh != 4U ||
       r->srcOffset.x < 0 || r->srcOffset.y < 0 ||
       (r->srcOffset.x & 3) != 0 || (r->srcOffset.y & 3) != 0)
      return false;

   const uint32_t sx = (uint32_t)r->srcOffset.x / 4U;
   const uint32_t sy = (uint32_t)r->srcOffset.y / 4U;
   layers = MIN2(layers, s.layers);
   if (sx > s.mip_blk_w || pc.blocks_w > s.mip_blk_w - sx ||
       sy > s.mip_blk_h || pc.blocks_h > s.mip_blk_h - sy)
      return false;

   /* The shader computes 32-bit offsets from src_va. */
   const uint64_t src_size =
      s.twiddled ? (uint64_t)s.tw_w * s.tw_h * 16ULL
                 : (uint64_t)s.mip_blk_h * s.row_pitch;
   if ((s.base_va & 15ULL) != 0ULL ||
       ((s.row_pitch | s.layer_pitch) & 15ULL) != 0ULL ||
       (uint64_t)(layers - 1U) * s.layer_pitch + src_size > UINT32_MAX ||
       src_size > s.span_bytes - (uint64_t)(s.layers - 1U) * s.layer_pitch ||
       src_img->vma->bo == dst_img->bptc_shadow_bo->bo)
      return false;

   if (!pvr_volcanic_ensure_bptc_decode(device,
                                        pvr_volcanic_bptc_is_bc6h(dst_img)))
      return false;

   /* As for uploads, nothing below can fail and a rejected copy of the blocks
    * records nothing.
    */
   if ((dst_img->vk.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0U &&
       !pvr_volcanic_try_gpu_twiddle_i2i(cmd_buffer, src_img, dst_img, r))
      return false;

   uint64_t src_va = s.base_va;
   if (s.twiddled) {
      pc.src_bx0 = sx;
      pc.src_by0 = sy;
      pc.src_tw_bw = s.tw_w;
      pc.src_tw_bh = s.tw_h;
      pc.flags |= PVR_BPTC_DECODE_FLAG_SRC_TWIDDLED;
   } else {
      src_va += (uint64_t)sy * s.row_pitch + (uint64_t)sx * 16ULL;
      pc.src_row_pitch = (uint32_t)s.row_pitch;
   }
   pc.src_va[0] = (uint32_t)src_va;
   pc.src_va[1] = (uint32_t)(src_va >> 32);
   pc.src_layer_pitch = layers > 1U ? (uint32_t)s.layer_pitch : 0U;

   pvr_volcanic_dispatch_bptc_decode(cmd_buffer, dst_img, &pc, layers);
   return true;
}

struct pvr_volcanic_twiddle3d_b2i_constants {
   uint32_t src_va[2];
   uint32_t dst_va[2];
   uint32_t src_row_pitch;
   uint32_t src_depth_pitch;
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t dst_z0;
   uint32_t tw_w;
   uint32_t tw_h;
   uint32_t tw_d;
   uint32_t elem_bytes;
   uint32_t flags;
};

static bool pvr_volcanic_ensure_twiddle3d_b2i(struct pvr_device *device)
{
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (device->volcanic.twiddle3d_b2i_pipe != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return true;
   }

   VkResult res = pvr_volcanic_create_compute_xfer_pipe(
      device,
      pvr_volcanic_twiddle3d_b2i_cs_spv,
      sizeof(pvr_volcanic_twiddle3d_b2i_cs_spv),
      sizeof(struct pvr_volcanic_twiddle3d_b2i_constants),
      &device->volcanic.twiddle3d_b2i_pl,
      &device->volcanic.twiddle3d_b2i_cs,
      &device->volcanic.twiddle3d_b2i_pipe);

   if (res != VK_SUCCESS) {
      VkDevice dev_h = pvr_device_to_handle(device);
      if (device->volcanic.twiddle3d_b2i_pipe != VK_NULL_HANDLE) {
         pvr_volcanic_destroy_internal_pipeline(
            device, device->volcanic.twiddle3d_b2i_pipe, false);
         device->volcanic.twiddle3d_b2i_pipe = VK_NULL_HANDLE;
      }
      if (device->volcanic.twiddle3d_b2i_cs != VK_NULL_HANDLE) {
         vk_common_DestroyShaderModule(dev_h, device->volcanic.twiddle3d_b2i_cs, NULL);
         device->volcanic.twiddle3d_b2i_cs = VK_NULL_HANDLE;
      }
      if (device->volcanic.twiddle3d_b2i_pl != VK_NULL_HANDLE) {
         vk_common_DestroyPipelineLayout(dev_h, device->volcanic.twiddle3d_b2i_pl, NULL);
         device->volcanic.twiddle3d_b2i_pl = VK_NULL_HANDLE;
      }
   }

   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return res == VK_SUCCESS;
}

bool pvr_volcanic_try_gpu_twiddle3d_b2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *r,
   uint64_t *rej_mask_out)
{
   struct pvr_device *device = cmd_buffer->device;
   if (device->volcanic.cpu_transfer ||
       device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_VOLCANIC ||
       !buf || !img || !buf->vma || !buf->vma->bo ||
       !img->vma || !img->vma->bo ||
       buf->vma->bo_offset > buf->vma->bo->size ||
       img->vma->bo_offset > img->vma->bo->size ||
       buf->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       img->has_bptc_shadow ||
       img->fbcdc.bound ||
       img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       img->memlayout != PVR_MEMLAYOUT_3DTWIDDLED) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_OTHER);
      return false;
   }

   if (img->vk.image_type != VK_IMAGE_TYPE_3D) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_IMG_TYPE);
      return false;
   }

   const VkImageSubresourceLayers *sub = &r->imageSubresource;
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(img, sub->aspectMask);
   const unsigned plane_idx = plane - img->planes;
   const VkFormat fmt = vk_format_get_plane_format(img->vk.format, plane_idx);
   const enum pipe_format pfmt = vk_format_to_pipe_format(fmt);
   if (sub->mipLevel >= img->vk.mip_levels ||
       sub->mipLevel >= ARRAY_SIZE(plane->mip_levels) ||
       !(sub->aspectMask & img->vk.aspects) ||
       !util_is_power_of_two_nonzero(sub->aspectMask) ||
       (vk_format_has_depth(img->vk.format) &&
        vk_format_has_stencil(img->vk.format)) ||
       pfmt == PIPE_FORMAT_NONE ||
       util_format_get_blockdepth(pfmt) != 1U) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_FMT_BYTES);
      return false;
   }

   const uint32_t layers =
      bounded_count(sub->baseArrayLayer, sub->layerCount, img->vk.array_layers);
   const uint32_t bw = vk_format_get_blockwidth(fmt);
   const uint32_t bh = vk_format_get_blockheight(fmt);
   const uint32_t bytes = vk_format_get_blocksize(fmt);
   if (layers != 1U || sub->baseArrayLayer != 0U || !bw || !bh ||
       (bytes != 1U && bytes != 2U && bytes != 4U && bytes != 8U && bytes != 16U)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_FMT_BYTES);
      return false;
   }

   if (r->imageOffset.x < 0 || r->imageOffset.y < 0 || r->imageOffset.z < 0 ||
       (r->imageOffset.x % (int32_t)bw) != 0 ||
       (r->imageOffset.y % (int32_t)bh) != 0) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_OFFSET_ALIGN);
      return false;
   }

   VkExtent3D mip_ext = vk_image_mip_level_extent(&img->vk, sub->mipLevel);
   const uint32_t mip_blk_w = block_count(
      vk_format_get_plane_width(img->vk.format, plane_idx, mip_ext.width), bw);
   const uint32_t mip_blk_h = block_count(
      vk_format_get_plane_height(img->vk.format, plane_idx, mip_ext.height), bh);
   const uint32_t mip_blk_d = mip_ext.depth;

   const uint32_t ox = (uint32_t)r->imageOffset.x / bw;
   const uint32_t oy = (uint32_t)r->imageOffset.y / bh;
   const uint32_t oz = (uint32_t)r->imageOffset.z;
   const uint32_t w = block_count(r->imageExtent.width, bw);
   const uint32_t h = block_count(r->imageExtent.height, bh);
   const uint32_t d = r->imageExtent.depth;
   if (w == 0U || h == 0U || d == 0U ||
       ox > mip_blk_w || w > mip_blk_w - ox ||
       oy > mip_blk_h || h > mip_blk_h - oy ||
       oz > mip_blk_d || d > mip_blk_d - oz) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }

   const uint32_t bw_len =
      r->bufferRowLength ? block_count(r->bufferRowLength, bw) : w;
   const uint32_t bh_len =
      r->bufferImageHeight ? block_count(r->bufferImageHeight, bh) : h;
   if (bw_len < w || bh_len < h) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }

   const uint64_t buf_row_pitch = (uint64_t)bw_len * bytes;
   uint64_t buf_depth_pitch = 0U;
   if (buf_row_pitch > UINT32_MAX ||
       __builtin_mul_overflow(buf_row_pitch, bh_len, &buf_depth_pitch) ||
       buf_depth_pitch > UINT32_MAX) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }

   const uint64_t buf_size =
      MIN2(buf->vma->bo->size - buf->vma->bo_offset, buf->vk.size);
   const uint64_t last_slice =
      (uint64_t)(h - 1U) * buf_row_pitch + (uint64_t)w * bytes;
   if (r->bufferOffset > buf_size || last_slice > buf_size - r->bufferOffset ||
       (d > 1U &&
        (!buf_depth_pitch ||
         d - 1U > (buf_size - r->bufferOffset - last_slice) / buf_depth_pitch))) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }
   const uint64_t buf_span = (uint64_t)(d - 1U) * buf_depth_pitch + last_slice;

   VkSubresourceLayout layout = { 0 };
   pvr_get_plane_subresource_layout(plane, sub->mipLevel, 0U, &layout);
   const uint64_t img_size =
      MIN2(img->vma->bo->size - img->vma->bo_offset, img->total_size);
   if (layout.offset > img_size || layout.size > img_size - layout.offset) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }

   const uint64_t tw_w64 = MAX2(util_next_power_of_two(mip_blk_w), 4U);
   const uint64_t tw_h64 = MAX2(util_next_power_of_two(mip_blk_h), 4U);
   const uint64_t tw_d64 = MAX2(util_next_power_of_two(mip_blk_d), 4U);
   if (tw_w64 > 65536U || tw_h64 > 65536U || tw_d64 > 65536U ||
       tw_w64 * tw_h64 > layout.size / bytes / tw_d64 ||
       tw_w64 * tw_h64 > UINT32_MAX / bytes / tw_d64) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }
   const uint32_t tw_w = (uint32_t)tw_w64;
   const uint32_t tw_h = (uint32_t)tw_h64;
   const uint32_t tw_d = (uint32_t)tw_d64;
   const uint64_t img_span = tw_w64 * tw_h64 * tw_d64 * bytes;

   if (buf->dev_addr.addr > UINT64_MAX - r->bufferOffset ||
       img->dev_addr.addr > UINT64_MAX - layout.offset) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }
   const uint64_t src_va = buf->dev_addr.addr + r->bufferOffset;
   const uint64_t dst_va = img->dev_addr.addr + layout.offset;
   if (((src_va | dst_va | buf_row_pitch | buf_depth_pitch) &
        (uint64_t)(bytes - 1U)) != 0ULL ||
       (bytes < 4U && (dst_va & 3ULL) != 0ULL)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_OFFSET_ALIGN);
      return false;
   }

   uint64_t chk_src_start = buf->vma->bo_offset + r->bufferOffset;
   uint64_t chk_src_span = buf_span;
   uint64_t chk_dst_start = img->vma->bo_offset + layout.offset;
   uint64_t chk_dst_span = img_span;
   if (bytes < 4U) {
      if (!pvr_volcanic_subdword_aligned_span(chk_src_start, chk_src_span,
                                              buf->vma->bo->size,
                                              &chk_src_start, &chk_src_span) ||
          !pvr_volcanic_subdword_aligned_span(chk_dst_start, chk_dst_span,
                                              img->vma->bo->size,
                                              &chk_dst_start, &chk_dst_span)) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_SUBDWORD);
         return false;
      }
   }

   if (buf->vma->bo == img->vma->bo &&
       pvr_volcanic_xfer_ranges_overlap(chk_src_start, chk_src_span,
                                        chk_dst_start, chk_dst_span)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_OVERLAP);
      return false;
   }

   /* Vectorized tile fast path for aligned 3D uploads:
    *   1B: 4x4 (16B), 2B: 4x2 (16B), 4B: 4x4 interleaved (64B), 8B: 2x1 (16B).
    * Larger 16B elements keep the 1x1 4-register path to preserve occupancy.
    */
   bool vec_fast = false;
   uint32_t tile_w = 1U;
   uint32_t tile_h = 1U;
   if ((dst_va & 15ULL) == 0ULL) {
      const uint64_t src_align = src_va | buf_row_pitch | buf_depth_pitch;
      if (bytes == 1U && ((ox | oy) & 3U) == 0U &&
          (src_align & 3ULL) == 0ULL && w >= 4U && h >= 4U) {
         vec_fast = true;
         tile_w = 4U;
         tile_h = 4U;
      } else if (bytes == 2U && (ox & 3U) == 0U && (oy & 1U) == 0U &&
                 (src_align & 7ULL) == 0ULL && w >= 4U && h >= 2U) {
         vec_fast = true;
         tile_w = 4U;
         tile_h = 2U;
      } else if (bytes == 4U && ((ox | oy) & 3U) == 0U &&
                 (src_align & 15ULL) == 0ULL && w >= 4U && h >= 4U) {
         vec_fast = true;
         tile_w = 4U;
         tile_h = 4U;
      } else if (bytes == 8U && (ox & 1U) == 0U &&
                 (src_align & 15ULL) == 0ULL && w >= 2U) {
         vec_fast = true;
         tile_w = 2U;
         tile_h = 1U;
      }
   }

   /* Fallback: 1B texels pack aligned 2x2 quads and 2B texels pack aligned 2x1
    * pairs per invocation so full Dst32 words avoid serialized global atomics.
    */
   const uint32_t lanes_x =
      vec_fast ? DIV_ROUND_UP(w, tile_w)
               : (bytes < 4U ? (((ox + w - 1U) >> 1U) - (ox >> 1U) + 1U) : w);
   const uint32_t lanes_y =
      vec_fast ? DIV_ROUND_UP(h, tile_h)
               : (bytes == 1U ? (((oy + h - 1U) >> 1U) - (oy >> 1U) + 1U) : h);
   const uint32_t gx = DIV_ROUND_UP(lanes_x, 8U);
   const uint32_t gy = DIV_ROUND_UP(lanes_y, 8U);
   if (gx == 0U || gy == 0U || gx > 65535U || gy > 65535U || d > 65535U) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_PIPE);
      return false;
   }

   if (!pvr_volcanic_ensure_twiddle3d_b2i(device)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_3DTWIDDLED | PVR_DIAG_B2I_REJ_TW_PIPE);
      return false;
   }

   const struct pvr_volcanic_twiddle3d_b2i_constants pc = {
      .src_va = { (uint32_t)src_va, (uint32_t)(src_va >> 32) },
      .dst_va = { (uint32_t)dst_va, (uint32_t)(dst_va >> 32) },
      .src_row_pitch = (uint32_t)buf_row_pitch,
      .src_depth_pitch = (uint32_t)buf_depth_pitch,
      .width = w,
      .height = h,
      .depth = d,
      .dst_x0 = ox,
      .dst_y0 = oy,
      .dst_z0 = oz,
      .tw_w = tw_w,
      .tw_h = tw_h,
      .tw_d = tw_d,
      .elem_bytes = bytes,
      .flags = vec_fast ? 1U : 0U,
   };

   pvr_volcanic_dispatch_internal_compute(
      cmd_buffer,
      device->volcanic.twiddle3d_b2i_pipe,
      device->volcanic.twiddle3d_b2i_pl,
      &pc,
      sizeof(pc),
      gx,
      gy,
      d);
   return true;
}

/* For a BPTC upload this writes only the compressed blocks. The caller,
 * pvr_volcanic_try_gpu_bptc_b2i(), also decodes the sampled shadow.
 */
#define PVR_TWIDDLE_COPY_FLAG_VEC2X2 (1U << 2)

struct twiddle_copy_constants {
   uint32_t src_va[2];
   uint32_t dst_va[2];
   uint32_t src_row_pitch;
   uint32_t dst_row_pitch;
   uint32_t src_layer_pitch;
   uint32_t dst_layer_pitch;
   uint32_t width;
   uint32_t height;
   uint32_t layers;
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t src_tw_w;
   uint32_t src_tw_h;
   uint32_t dst_tw_w;
   uint32_t dst_tw_h;
   uint32_t elem_bytes;
   uint32_t flags;
};

static nir_def *twiddle_fast_pc(nir_builder *b, unsigned offset,
                                unsigned components)
{
   return nir_load_push_constant(b, components, 32, nir_imm_int(b, offset),
                                 .range = sizeof(struct twiddle_copy_constants));
}

static nir_def *twiddle_fast_addr(nir_builder *b,
                                  nir_def *layer_va,
                                  nir_def *row_pitch,
                                  nir_def *tw_w,
                                  nir_def *tw_h,
                                  nir_def *x,
                                  nir_def *y,
                                  unsigned elem_shift,
                                  bool twiddled)
{
   nir_def *off;
   if (twiddled) {
      nir_def *min_dim = nir_umin(b, tw_w, tw_h);
      nir_def *min_bits = nir_find_lsb(b, min_dim);
      nir_def *sq_mask = nir_iadd_imm(b, min_dim, -1);
      nir_def *lo = nir_ior(
         b,
         twiddle_morton_spread_16(b, nir_iand(b, x, sq_mask)),
         nir_ishl_imm(b, twiddle_morton_spread_16(b, nir_iand(b, y, sq_mask)), 1));
      nir_def *hi_raw = nir_ishl(
         b, nir_ior(b, nir_ushr(b, x, min_bits), nir_ushr(b, y, min_bits)),
         nir_ishl_imm(b, min_bits, 1));
      nir_def *hi = nir_bcsel(b, nir_ult_imm(b, min_bits, 16), hi_raw,
                              nir_imm_int(b, 0));
      off = nir_ishl_imm(b, nir_ior(b, lo, hi), elem_shift);
   } else {
      off = nir_iadd(b, nir_imul(b, y, row_pitch),
                     nir_ishl_imm(b, x, elem_shift));
   }
   return nir_build_addr_iadd(b, layer_va, nir_address_format_2x32bit_global,
                              nir_var_mem_global, off);
}

static nir_def *twiddle_fast_ld128(nir_builder *b, nir_def *base, unsigned off)
{
   nir_def *addr = off ? nir_build_addr_iadd(b, base,
                                             nir_address_format_2x32bit_global,
                                             nir_var_mem_global,
                                             nir_imm_int(b, off))
                       : base;
   return nir_load_global_2x32(b, 4, 32, addr, .align_mul = 16);
}

static void twiddle_fast_st128(nir_builder *b, nir_def *val,
                               nir_def *base, unsigned off)
{
   nir_def *addr = off ? nir_build_addr_iadd(b, base,
                                             nir_address_format_2x32bit_global,
                                             nir_var_mem_global,
                                             nir_imm_int(b, off))
                       : base;
   nir_store_global_2x32(b, val, addr, .write_mask = 0xf, .align_mul = 16);
}

/* Specialized branchless 2D twiddle fast paths (non-coherent 128-bit bursts):
 *   TWIDDLE_FAST_4B:  4x4 tile (4x ld128 <-> 4x st128, row-pair streaming)
 *   TWIDDLE_FAST_8B:  4x2 tile (4x ld128 <-> 4x st128, shuffle-free 64B block)
 *   TWIDDLE_FAST_16B: 2x1 tile (2x ld128 <-> 2x st128, contiguous 32B pair)
 *   TWIDDLE_FAST_1B and _2B: 8x8 and 8x4 tiles, only for dir 2. In Morton
 *   order these are 64 contiguous bytes on both sides, so they are copied like
 *   4x4 tiles of 4B elements.
 *   dir: 0 = linear->twiddled, 1 = twiddled->linear, 2 = twiddled->twiddled
 */
enum twiddle_fast_elem {
   TWIDDLE_FAST_4B,
   TWIDDLE_FAST_8B,
   TWIDDLE_FAST_16B,
   TWIDDLE_FAST_1B,
   TWIDDLE_FAST_2B,
   TWIDDLE_FAST_COUNT,
};

static const struct {
   uint8_t elem_shift;
   uint8_t tile_w_shift;
   uint8_t tile_h_shift;
} twiddle_fast_elems[] = {
   [TWIDDLE_FAST_4B] = { 2U, 2U, 2U },
   [TWIDDLE_FAST_8B] = { 3U, 2U, 1U },
   [TWIDDLE_FAST_16B] = { 4U, 1U, 0U },
   [TWIDDLE_FAST_1B] = { 0U, 3U, 3U },
   [TWIDDLE_FAST_2B] = { 1U, 3U, 2U },
};

static nir_shader *build_twiddle_fast_copy_cs(unsigned elem_idx, unsigned dir)
{
   static const char *const dirs[] = { "l2t", "t2l", "t2t" };
   const unsigned elem_shift = twiddle_fast_elems[elem_idx].elem_shift;
   const unsigned tile_w_sh = twiddle_fast_elems[elem_idx].tile_w_shift;
   const unsigned tile_h_sh = twiddle_fast_elems[elem_idx].tile_h_shift;
   const bool src_tw = (dir == 1U || dir == 2U);
   const bool dst_tw = (dir == 0U || dir == 2U);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "pvr_tw%ub_%s",
                                                  1U << elem_shift, dirs[dir]);
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_ishl_imm(&b, nir_channel(&b, gid, 0), tile_w_sh);
   nir_def *y = nir_ishl_imm(&b, nir_channel(&b, gid, 1), tile_h_sh);
   nir_def *l = nir_channel(&b, gid, 2);

   nir_def *width = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, width), 1);
   nir_def *height = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, height), 1);
   nir_def *layers = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, layers), 1);
   nir_def *in_bounds = nir_iand(&b, nir_iand(&b, nir_ult(&b, x, width),
                                                  nir_ult(&b, y, height)),
                                     nir_ult(&b, l, layers));
   nir_push_if(&b, in_bounds);
   {
      nir_def *src_va = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, src_va), 2);
      nir_def *dst_va = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, dst_va), 2);
      nir_def *src_rp = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, src_row_pitch), 1);
      nir_def *dst_rp = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, dst_row_pitch), 1);
      nir_def *src_lp = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, src_layer_pitch), 1);
      nir_def *dst_lp = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, dst_layer_pitch), 1);
      nir_def *sx0 = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, src_x0), 1);
      nir_def *sy0 = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, src_y0), 1);
      nir_def *dx0 = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, dst_x0), 1);
      nir_def *dy0 = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, dst_y0), 1);
      nir_def *src_tw_w = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, src_tw_w), 1);
      nir_def *src_tw_h = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, src_tw_h), 1);
      nir_def *dst_tw_w = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, dst_tw_w), 1);
      nir_def *dst_tw_h = twiddle_fast_pc(&b, offsetof(struct twiddle_copy_constants, dst_tw_h), 1);

      nir_def *src_layer = nir_build_addr_iadd(&b, src_va,
                                               nir_address_format_2x32bit_global,
                                               nir_var_mem_global,
                                               nir_imul(&b, l, src_lp));
      nir_def *dst_layer = nir_build_addr_iadd(&b, dst_va,
                                               nir_address_format_2x32bit_global,
                                               nir_var_mem_global,
                                               nir_imul(&b, l, dst_lp));
      nir_def *sa = twiddle_fast_addr(&b, src_layer, src_rp, src_tw_w, src_tw_h,
                                      nir_iadd(&b, sx0, x), nir_iadd(&b, sy0, y),
                                      elem_shift, src_tw);
      nir_def *da = twiddle_fast_addr(&b, dst_layer, dst_rp, dst_tw_w, dst_tw_h,
                                      nir_iadd(&b, dx0, x), nir_iadd(&b, dy0, y),
                                      elem_shift, dst_tw);

      if (elem_idx == TWIDDLE_FAST_8B) {
         /* 4x2 tile of 8B elements: each 16B chunk is already contiguous in
          * both linear and Morton layouts (0,1,4,5 on row 0; 2,3,6,7 on row 1).
          */
         if (dir == 0U) {
            nir_def *s1 = nir_build_addr_iadd(&b, sa, nir_address_format_2x32bit_global, nir_var_mem_global, src_rp);
            nir_def *r0 = twiddle_fast_ld128(&b, sa, 0U);
            nir_def *r2 = twiddle_fast_ld128(&b, s1, 0U);
            twiddle_fast_st128(&b, r0, da, 0U);
            twiddle_fast_st128(&b, r2, da, 16U);
            nir_def *r1 = twiddle_fast_ld128(&b, sa, 16U);
            nir_def *r3 = twiddle_fast_ld128(&b, s1, 16U);
            twiddle_fast_st128(&b, r1, da, 32U);
            twiddle_fast_st128(&b, r3, da, 48U);
         } else if (dir == 1U) {
            nir_def *d1 = nir_build_addr_iadd(&b, da, nir_address_format_2x32bit_global, nir_var_mem_global, dst_rp);
            nir_def *t0 = twiddle_fast_ld128(&b, sa, 0U);
            nir_def *t1 = twiddle_fast_ld128(&b, sa, 16U);
            twiddle_fast_st128(&b, t0, da, 0U);
            twiddle_fast_st128(&b, t1, d1, 0U);
            nir_def *t2 = twiddle_fast_ld128(&b, sa, 32U);
            nir_def *t3 = twiddle_fast_ld128(&b, sa, 48U);
            twiddle_fast_st128(&b, t2, da, 16U);
            twiddle_fast_st128(&b, t3, d1, 16U);
         } else {
            nir_def *t0 = twiddle_fast_ld128(&b, sa, 0U);
            nir_def *t1 = twiddle_fast_ld128(&b, sa, 16U);
            twiddle_fast_st128(&b, t0, da, 0U);
            twiddle_fast_st128(&b, t1, da, 16U);
            nir_def *t2 = twiddle_fast_ld128(&b, sa, 32U);
            nir_def *t3 = twiddle_fast_ld128(&b, sa, 48U);
            twiddle_fast_st128(&b, t2, da, 32U);
            twiddle_fast_st128(&b, t3, da, 48U);
         }
      } else if (elem_idx != TWIDDLE_FAST_16B) {
         if (dir == 0U) {
            nir_def *s1 = nir_build_addr_iadd(&b, sa, nir_address_format_2x32bit_global, nir_var_mem_global, src_rp);
            nir_def *s2 = nir_build_addr_iadd(&b, s1, nir_address_format_2x32bit_global, nir_var_mem_global, src_rp);
            nir_def *s3 = nir_build_addr_iadd(&b, s2, nir_address_format_2x32bit_global, nir_var_mem_global, src_rp);
            nir_def *r0 = twiddle_fast_ld128(&b, sa, 0U);
            nir_def *r1 = twiddle_fast_ld128(&b, s1, 0U);
            nir_def *q0 = nir_vec4(&b, nir_channel(&b, r0, 0), nir_channel(&b, r0, 1),
                                       nir_channel(&b, r1, 0), nir_channel(&b, r1, 1));
            nir_def *q1 = nir_vec4(&b, nir_channel(&b, r0, 2), nir_channel(&b, r0, 3),
                                       nir_channel(&b, r1, 2), nir_channel(&b, r1, 3));
            twiddle_fast_st128(&b, q0, da, 0U);
            twiddle_fast_st128(&b, q1, da, 16U);
            nir_def *r2 = twiddle_fast_ld128(&b, s2, 0U);
            nir_def *r3 = twiddle_fast_ld128(&b, s3, 0U);
            nir_def *q2 = nir_vec4(&b, nir_channel(&b, r2, 0), nir_channel(&b, r2, 1),
                                       nir_channel(&b, r3, 0), nir_channel(&b, r3, 1));
            nir_def *q3 = nir_vec4(&b, nir_channel(&b, r2, 2), nir_channel(&b, r2, 3),
                                       nir_channel(&b, r3, 2), nir_channel(&b, r3, 3));
            twiddle_fast_st128(&b, q2, da, 32U);
            twiddle_fast_st128(&b, q3, da, 48U);
         } else if (dir == 1U) {
            nir_def *d1 = nir_build_addr_iadd(&b, da, nir_address_format_2x32bit_global, nir_var_mem_global, dst_rp);
            nir_def *d2 = nir_build_addr_iadd(&b, d1, nir_address_format_2x32bit_global, nir_var_mem_global, dst_rp);
            nir_def *d3 = nir_build_addr_iadd(&b, d2, nir_address_format_2x32bit_global, nir_var_mem_global, dst_rp);
            nir_def *t0 = twiddle_fast_ld128(&b, sa, 0U);
            nir_def *t1 = twiddle_fast_ld128(&b, sa, 16U);
            nir_def *r0 = nir_vec4(&b, nir_channel(&b, t0, 0), nir_channel(&b, t0, 1),
                                       nir_channel(&b, t1, 0), nir_channel(&b, t1, 1));
            nir_def *r1 = nir_vec4(&b, nir_channel(&b, t0, 2), nir_channel(&b, t0, 3),
                                       nir_channel(&b, t1, 2), nir_channel(&b, t1, 3));
            twiddle_fast_st128(&b, r0, da, 0U);
            twiddle_fast_st128(&b, r1, d1, 0U);
            nir_def *t2 = twiddle_fast_ld128(&b, sa, 32U);
            nir_def *t3 = twiddle_fast_ld128(&b, sa, 48U);
            nir_def *r2 = nir_vec4(&b, nir_channel(&b, t2, 0), nir_channel(&b, t2, 1),
                                       nir_channel(&b, t3, 0), nir_channel(&b, t3, 1));
            nir_def *r3 = nir_vec4(&b, nir_channel(&b, t2, 2), nir_channel(&b, t2, 3),
                                       nir_channel(&b, t3, 2), nir_channel(&b, t3, 3));
            twiddle_fast_st128(&b, r2, d2, 0U);
            twiddle_fast_st128(&b, r3, d3, 0U);
         } else {
            nir_def *t0 = twiddle_fast_ld128(&b, sa, 0U);
            nir_def *t1 = twiddle_fast_ld128(&b, sa, 16U);
            twiddle_fast_st128(&b, t0, da, 0U);
            twiddle_fast_st128(&b, t1, da, 16U);
            nir_def *t2 = twiddle_fast_ld128(&b, sa, 32U);
            nir_def *t3 = twiddle_fast_ld128(&b, sa, 48U);
            twiddle_fast_st128(&b, t2, da, 32U);
            twiddle_fast_st128(&b, t3, da, 48U);
         }
      } else {
         nir_def *v0 = twiddle_fast_ld128(&b, sa, 0U);
         nir_def *v1 = twiddle_fast_ld128(&b, sa, 16U);
         twiddle_fast_st128(&b, v0, da, 0U);
         twiddle_fast_st128(&b, v1, da, 16U);
      }
   }
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static bool pvr_volcanic_twiddle_side_fast_ok(uint64_t va,
                                              uint32_t row_pitch,
                                              uint32_t layer_pitch,
                                              uint32_t x0,
                                              uint32_t y0,
                                              uint32_t tw_w,
                                              uint32_t tw_h,
                                              uint32_t tile_w,
                                              uint32_t tile_h,
                                              uint32_t elem_bytes,
                                              bool twiddled)
{
   if (twiddled) {
      return tw_w >= tile_w && tw_h >= tile_h &&
             (x0 & (tile_w - 1U)) == 0U && (y0 & (tile_h - 1U)) == 0U &&
             ((va | layer_pitch) & 15ULL) == 0ULL;
   }
   return (((va + (uint64_t)x0 * elem_bytes) | row_pitch | layer_pitch) &
           15ULL) == 0ULL;
}

/* Copy a strip that has no whole tiles, one element at a time. */
static void
pvr_volcanic_dispatch_twiddle_tail(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                   const struct twiddle_copy_constants *pc)
{
   struct pvr_device *device = cmd_buffer->device;
   VkPipeline pipe = device->volcanic.twiddle_copy_pipe;
   VkPipelineLayout layout = device->volcanic.twiddle_copy_pl;
   const void *constants = pc;
   uint32_t size = sizeof(*pc);

   struct subdword_copy_constants subdword;
   if (pc->elem_bytes < 4U) {
      STATIC_ASSERT(offsetof(struct subdword_copy_constants, flags) ==
                    offsetof(struct twiddle_copy_constants, elem_bytes));
      memcpy(&subdword, pc, offsetof(struct subdword_copy_constants, flags));
      subdword.flags = PVR_SUBDWORD_COPY_FLAG_SRC_TWIDDLED |
                       PVR_SUBDWORD_COPY_FLAG_DST_TWIDDLED |
                       (pc->elem_bytes == 2U ? PVR_SUBDWORD_COPY_FLAG_ELEM_2B : 0U);
      pipe = device->volcanic.twiddle_subdword_pipe;
      layout = device->volcanic.twiddle_subdword_pl;
      constants = &subdword;
      size = sizeof(subdword);
   }

   pvr_volcanic_dispatch_internal_compute(cmd_buffer, pipe, layout,
                                          constants, size,
                                          DIV_ROUND_UP(pc->width, 8U),
                                          DIV_ROUND_UP(pc->height, 8U),
                                          pc->layers);
}

static bool pvr_volcanic_ensure_twiddle_fast_copy(struct pvr_device *device,
                                                  unsigned elem_idx,
                                                  unsigned dir)
{
   STATIC_ASSERT(ARRAY_SIZE(device->volcanic.twiddle_fast_pipes) ==
                 TWIDDLE_FAST_COUNT);
   if (!pvr_volcanic_ensure_gpu_comp_xfer(device))
      return false;

   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   VkPipeline *slot = &device->volcanic.twiddle_fast_pipes[elem_idx][dir];
   if (*slot != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return true;
   }

   VkDevice dev_h = pvr_device_to_handle(device);
   const VkPipelineShaderStageNirCreateInfoMESA stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_twiddle_fast_copy_cs(elem_idx, dir),
   };
   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &stage,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = device->volcanic.twiddle_copy_pl,
   };
   VkResult res = PVR_PER_ARCH(CreateComputePipelines)(
      dev_h, VK_NULL_HANDLE, 1U, &cpci, NULL, slot);
   ralloc_free(stage.nir);
   if (res == VK_SUCCESS) {
      struct pvr_volcanic_pipeline *pipe =
         pvr_volcanic_pipeline_from_handle(*slot);
      if (pipe)
         pipe->compute.prof_hash = PVR_KICK_HASH_TWIDDLE_COPY_FAST;
   }
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return res == VK_SUCCESS;
}

static bool pvr_volcanic_try_dispatch_twiddle_fast(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   uint64_t src_va, uint64_t dst_va,
   uint32_t src_row_pitch, uint32_t dst_row_pitch,
   uint32_t src_layer_pitch, uint32_t dst_layer_pitch,
   uint32_t w, uint32_t h, uint32_t layers,
   uint32_t src_x0, uint32_t src_y0,
   uint32_t dst_x0, uint32_t dst_y0,
   uint32_t src_tw_w, uint32_t src_tw_h,
   uint32_t dst_tw_w, uint32_t dst_tw_h,
   uint32_t elem_bytes, bool src_tw, bool dst_tw)
{
   if (!src_tw && !dst_tw)
      return false;

   unsigned elem_idx;
   if (elem_bytes == 4U)
      elem_idx = TWIDDLE_FAST_4B;
   else if (elem_bytes == 8U)
      elem_idx = TWIDDLE_FAST_8B;
   else if (elem_bytes == 16U)
      elem_idx = TWIDDLE_FAST_16B;
   else if (!src_tw || !dst_tw)
      return false;
   else if (elem_bytes == 1U)
      elem_idx = TWIDDLE_FAST_1B;
   else if (elem_bytes == 2U)
      elem_idx = TWIDDLE_FAST_2B;
   else
      return false;
   const uint32_t tile_w = 1U << twiddle_fast_elems[elem_idx].tile_w_shift;
   const uint32_t tile_h = 1U << twiddle_fast_elems[elem_idx].tile_h_shift;

   const uint32_t w_aligned = w & ~(tile_w - 1U);
   const uint32_t h_aligned = h & ~(tile_h - 1U);
   const bool split_tail = w_aligned != w || h_aligned != h;
   if (split_tail && (w_aligned < 64U || h_aligned < 64U))
      return false;
   if (!pvr_volcanic_twiddle_side_fast_ok(src_va, src_row_pitch, src_layer_pitch,
                                          src_x0, src_y0, src_tw_w, src_tw_h,
                                          tile_w, tile_h, elem_bytes, src_tw) ||
       !pvr_volcanic_twiddle_side_fast_ok(dst_va, dst_row_pitch, dst_layer_pitch,
                                          dst_x0, dst_y0, dst_tw_w, dst_tw_h,
                                          tile_w, tile_h, elem_bytes, dst_tw))
      return false;

   const unsigned dir = (src_tw && dst_tw) ? 2U : (src_tw ? 1U : 0U);
   struct pvr_device *device = cmd_buffer->device;
   if (!pvr_volcanic_ensure_twiddle_fast_copy(device, elem_idx, dir) ||
       (split_tail && elem_bytes < 4U &&
        !pvr_volcanic_ensure_twiddle_subdword_copy(device)))
      return false;

   const uint32_t base_flags = (src_tw ? 1U : 0U) | (dst_tw ? 2U : 0U);
   struct twiddle_copy_constants pc = {
      .src_va = { (uint32_t)src_va, (uint32_t)(src_va >> 32) },
      .dst_va = { (uint32_t)dst_va, (uint32_t)(dst_va >> 32) },
      .src_row_pitch = src_row_pitch,
      .dst_row_pitch = dst_row_pitch,
      .src_layer_pitch = src_layer_pitch,
      .dst_layer_pitch = dst_layer_pitch,
      .width = w_aligned,
      .height = h_aligned,
      .layers = layers,
      .src_x0 = src_x0,
      .src_y0 = src_y0,
      .dst_x0 = dst_x0,
      .dst_y0 = dst_y0,
      .src_tw_w = src_tw_w,
      .src_tw_h = src_tw_h,
      .dst_tw_w = dst_tw_w,
      .dst_tw_h = dst_tw_h,
      .elem_bytes = elem_bytes,
      .flags = base_flags,
   };
   pvr_volcanic_dispatch_internal_compute(
      cmd_buffer,
      device->volcanic.twiddle_fast_pipes[elem_idx][dir],
      device->volcanic.twiddle_copy_pl,
      &pc, sizeof(pc),
      DIV_ROUND_UP(w_aligned / tile_w, 8U),
      DIV_ROUND_UP(h_aligned / tile_h, 8U),
      layers);

   /* Disjoint remainder strips for non-tile-aligned dimensions. */
   if (w > w_aligned) {
      struct twiddle_copy_constants tail_pc = pc;
      tail_pc.width = w - w_aligned;
      tail_pc.height = h_aligned;
      tail_pc.src_x0 = src_x0 + w_aligned;
      tail_pc.dst_x0 = dst_x0 + w_aligned;
      pvr_volcanic_dispatch_twiddle_tail(cmd_buffer, &tail_pc);
   }
   if (h > h_aligned) {
      struct twiddle_copy_constants tail_pc = pc;
      tail_pc.width = w;
      tail_pc.height = h - h_aligned;
      tail_pc.src_y0 = src_y0 + h_aligned;
      tail_pc.dst_y0 = dst_y0 + h_aligned;
      pvr_volcanic_dispatch_twiddle_tail(cmd_buffer, &tail_pc);
   }
   return true;
}

static bool pvr_volcanic_twiddle_side_vec2x2_ok(uint64_t va,
                                                uint32_t row_pitch,
                                                uint32_t layer_pitch,
                                                uint32_t x0,
                                                uint32_t y0,
                                                uint32_t tw_w,
                                                uint32_t tw_h,
                                                uint32_t elem_bytes,
                                                bool twiddled)
{
   if (twiddled) {
      return tw_w >= 2U && tw_h >= 2U &&
             ((x0 | y0) & 1U) == 0U &&
             ((va | layer_pitch) & 15ULL) == 0ULL;
   }

   const uint64_t align_mask = (elem_bytes == 4U) ? 7ULL : 15ULL;
   return (((va + (uint64_t)x0 * elem_bytes) | row_pitch | layer_pitch) &
           align_mask) == 0ULL;
}

static bool pvr_volcanic_twiddle_can_vec2x2(uint64_t src_va,
                                            uint64_t dst_va,
                                            uint32_t src_row_pitch,
                                            uint32_t dst_row_pitch,
                                            uint32_t src_layer_pitch,
                                            uint32_t dst_layer_pitch,
                                            uint32_t width,
                                            uint32_t height,
                                            uint32_t src_x0,
                                            uint32_t src_y0,
                                            uint32_t dst_x0,
                                            uint32_t dst_y0,
                                            uint32_t src_tw_w,
                                            uint32_t src_tw_h,
                                            uint32_t dst_tw_w,
                                            uint32_t dst_tw_h,
                                            uint32_t elem_bytes,
                                            bool src_tw,
                                            bool dst_tw)
{
   return width >= 2U && height >= 2U &&
          (elem_bytes == 4U || elem_bytes == 8U || elem_bytes == 16U) &&
          pvr_volcanic_twiddle_side_vec2x2_ok(src_va, src_row_pitch,
                                              src_layer_pitch, src_x0, src_y0,
                                              src_tw_w, src_tw_h, elem_bytes,
                                              src_tw) &&
          pvr_volcanic_twiddle_side_vec2x2_ok(dst_va, dst_row_pitch,
                                              dst_layer_pitch, dst_x0, dst_y0,
                                              dst_tw_w, dst_tw_h, elem_bytes,
                                              dst_tw);
}

bool pvr_volcanic_try_gpu_twiddle_b2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *r,
   bool to_image,
   uint64_t *rej_mask_out)
{
   struct pvr_device *device = cmd_buffer->device;
   if (!buf || !buf->vma || !buf->vma->bo ||
       buf->vma->bo_offset > buf->vma->bo->size) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_OTHER);
      return false;
   }
   if (r->imageExtent.depth != 1U || r->imageOffset.z != 0) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_DEPTH_3D);
      return false;
   }

   struct pvr_volcanic_twiddle_surface_info isurf;
   if (!pvr_volcanic_twiddle_surface_info_init(img, &r->imageSubresource, true,
                                               &isurf, rej_mask_out))
      return false;

   if (r->imageOffset.x < 0 || r->imageOffset.y < 0 ||
       (r->imageOffset.x % (int32_t)isurf.bw) != 0 ||
       (r->imageOffset.y % (int32_t)isurf.bh) != 0) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_OFFSET_ALIGN);
      return false;
   }

   const uint32_t ox = (uint32_t)r->imageOffset.x / isurf.bw;
   const uint32_t oy = (uint32_t)r->imageOffset.y / isurf.bh;
   const uint32_t w = block_count(r->imageExtent.width, isurf.bw);
   const uint32_t h = block_count(r->imageExtent.height, isurf.bh);
   if (w == 0U || h == 0U || ox > isurf.mip_blk_w || w > isurf.mip_blk_w - ox ||
       oy > isurf.mip_blk_h || h > isurf.mip_blk_h - oy) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }

   const uint32_t bw_len =
      r->bufferRowLength ? block_count(r->bufferRowLength, isurf.bw) : w;
   const uint32_t bh_len =
      r->bufferImageHeight ? block_count(r->bufferImageHeight, isurf.bh) : h;
   if (bw_len < w || bh_len < h) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }

   const uint64_t buf_row_pitch = (uint64_t)bw_len * isurf.bytes;
   const uint64_t buf_layer_pitch = buf_row_pitch * bh_len;
   if (buf_row_pitch > UINT32_MAX || buf_layer_pitch > UINT32_MAX ||
       isurf.row_pitch > UINT32_MAX || isurf.layer_pitch > UINT32_MAX) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }

   const uint64_t buf_size =
      MIN2(buf->vma->bo->size - buf->vma->bo_offset, buf->vk.size);
   const uint64_t last_layer =
      (uint64_t)(h - 1U) * buf_row_pitch + (uint64_t)w * isurf.bytes;
   if (r->bufferOffset > buf_size || last_layer > buf_size - r->bufferOffset ||
       (isurf.layers > 1U &&
        isurf.layers - 1U >
           (buf_size - r->bufferOffset - last_layer) / buf_layer_pitch)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_BOUNDS);
      return false;
   }

   const uint64_t buf_span =
      (uint64_t)(isurf.layers - 1U) * buf_layer_pitch + last_layer;
   if (isurf.bytes < 4U) {
      const uint64_t buf_bo_off = buf->vma->bo_offset + r->bufferOffset;
      const uint64_t buf_va = buf->dev_addr.addr + r->bufferOffset;
      bool ok = pvr_volcanic_dispatch_subdword_twiddle_copy(
         cmd_buffer,
         to_image ? buf->vma->bo : img->vma->bo,
         to_image ? buf_bo_off : isurf.base_bo_offset,
         to_image ? buf_span : isurf.span_bytes,
         to_image ? img->vma->bo : buf->vma->bo,
         to_image ? isurf.base_bo_offset : buf_bo_off,
         to_image ? isurf.span_bytes : buf_span,
         to_image ? buf_va : isurf.base_va,
         to_image ? isurf.base_va : buf_va,
         (uint32_t)(to_image ? buf_row_pitch : isurf.row_pitch),
         (uint32_t)(to_image ? isurf.row_pitch : buf_row_pitch),
         (uint32_t)(to_image ? buf_layer_pitch : isurf.layer_pitch),
         (uint32_t)(to_image ? isurf.layer_pitch : buf_layer_pitch),
         w, h, isurf.layers,
         to_image ? 0U : ox, to_image ? 0U : oy,
         to_image ? ox : 0U, to_image ? oy : 0U,
         to_image ? 1U : isurf.tw_w, to_image ? 1U : isurf.tw_h,
         to_image ? isurf.tw_w : 1U, to_image ? isurf.tw_h : 1U,
         !to_image && isurf.twiddled, to_image && isurf.twiddled,
         isurf.bytes);
      if (!ok)
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_SUBDWORD);
      return ok;
   }

   if (buf->vma->bo == img->vma->bo &&
       pvr_volcanic_xfer_ranges_overlap(buf->vma->bo_offset + r->bufferOffset,
                                   buf_span,
                                   isurf.base_bo_offset,
                                   isurf.span_bytes)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_OVERLAP);
      return false;
   }

   if (!pvr_volcanic_ensure_gpu_comp_xfer(device)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_TW_PIPE);
      return false;
   }

   const bool src_tw = !to_image && isurf.twiddled;
   const bool dst_tw = to_image && isurf.twiddled;
   const uint64_t src_va =
      to_image ? (buf->dev_addr.addr + r->bufferOffset) : isurf.base_va;
   const uint64_t dst_va =
      to_image ? isurf.base_va : (buf->dev_addr.addr + r->bufferOffset);
   const uint32_t src_row_pitch =
      (uint32_t)(to_image ? buf_row_pitch : isurf.row_pitch);
   const uint32_t dst_row_pitch =
      (uint32_t)(to_image ? isurf.row_pitch : buf_row_pitch);
   const uint32_t src_layer_pitch =
      (uint32_t)(to_image ? buf_layer_pitch : isurf.layer_pitch);
   const uint32_t dst_layer_pitch =
      (uint32_t)(to_image ? isurf.layer_pitch : buf_layer_pitch);
   const uint32_t src_x0 = to_image ? 0U : ox;
   const uint32_t src_y0 = to_image ? 0U : oy;
   const uint32_t dst_x0 = to_image ? ox : 0U;
   const uint32_t dst_y0 = to_image ? oy : 0U;
   const uint32_t src_tw_w = to_image ? 1U : isurf.tw_w;
   const uint32_t src_tw_h = to_image ? 1U : isurf.tw_h;
   const uint32_t dst_tw_w = to_image ? isurf.tw_w : 1U;
   const uint32_t dst_tw_h = to_image ? isurf.tw_h : 1U;
   if (pvr_volcanic_try_dispatch_twiddle_fast(
          cmd_buffer, src_va, dst_va,
          src_row_pitch, dst_row_pitch, src_layer_pitch, dst_layer_pitch,
          w, h, isurf.layers, src_x0, src_y0, dst_x0, dst_y0,
          src_tw_w, src_tw_h, dst_tw_w, dst_tw_h,
          isurf.bytes, src_tw, dst_tw)) {
      pvr_volcanic_prof_xfer(cmd_buffer,
                             r->imageExtent.width,
                             r->imageExtent.height,
                             (uint64_t)w * h * isurf.layers * isurf.bytes);
      return true;
   }

   const bool vec2x2 = pvr_volcanic_twiddle_can_vec2x2(
      src_va, dst_va, src_row_pitch, dst_row_pitch,
      src_layer_pitch, dst_layer_pitch, w, h,
      src_x0, src_y0, dst_x0, dst_y0,
      src_tw_w, src_tw_h, dst_tw_w, dst_tw_h,
      isurf.bytes, src_tw, dst_tw);

   const struct {
      uint64_t src_va;
      uint64_t dst_va;
      uint32_t src_row_pitch;
      uint32_t dst_row_pitch;
      uint32_t src_layer_pitch;
      uint32_t dst_layer_pitch;
      uint32_t width;
      uint32_t height;
      uint32_t layers;
      uint32_t src_x0;
      uint32_t src_y0;
      uint32_t dst_x0;
      uint32_t dst_y0;
      uint32_t src_tw_w;
      uint32_t src_tw_h;
      uint32_t dst_tw_w;
      uint32_t dst_tw_h;
      uint32_t elem_bytes;
      uint32_t flags;
   } pc = {
      .src_va = src_va,
      .dst_va = dst_va,
      .src_row_pitch = src_row_pitch,
      .dst_row_pitch = dst_row_pitch,
      .src_layer_pitch = src_layer_pitch,
      .dst_layer_pitch = dst_layer_pitch,
      .width = w,
      .height = h,
      .layers = isurf.layers,
      .src_x0 = src_x0,
      .src_y0 = src_y0,
      .dst_x0 = dst_x0,
      .dst_y0 = dst_y0,
      .src_tw_w = src_tw_w,
      .src_tw_h = src_tw_h,
      .dst_tw_w = dst_tw_w,
      .dst_tw_h = dst_tw_h,
      .elem_bytes = isurf.bytes,
      .flags = (src_tw ? 1U : 0U) | (dst_tw ? 2U : 0U) |
               (vec2x2 ? PVR_TWIDDLE_COPY_FLAG_VEC2X2 : 0U),
   };

   pvr_volcanic_dispatch_internal_compute(
      cmd_buffer,
      device->volcanic.twiddle_copy_pipe,
      device->volcanic.twiddle_copy_pl,
      &pc,
      sizeof(pc),
      DIV_ROUND_UP(vec2x2 ? DIV_ROUND_UP(w, 2U) : w, 8U),
      DIV_ROUND_UP(vec2x2 ? DIV_ROUND_UP(h, 2U) : h, 8U),
      isurf.layers);
   pvr_volcanic_prof_xfer(cmd_buffer,
                          r->imageExtent.width,
                          r->imageExtent.height,
                          (uint64_t)w * h * isurf.layers * isurf.bytes);
   return true;
}

/* Whole mip levels with the same twiddled size have the same layout, so they can
 * be copied without looking at texels. This includes the padding up to a power
 * of two, which must not be so large that skipping it would be faster.
 */
static bool pvr_volcanic_try_copy_whole_twiddled(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_twiddle_surface_info *s,
   const struct pvr_volcanic_twiddle_surface_info *d,
   uint32_t w, uint32_t h, uint32_t layers)
{
   const uint64_t size = (uint64_t)s->tw_w * s->tw_h * s->bytes;

   if (!pvr_volcanic_gpu_transfer_enabled(cmd_buffer->device) ||
       !s->twiddled || !d->twiddled ||
       s->tw_w != d->tw_w || s->tw_h != d->tw_h ||
       w != s->mip_blk_w || h != s->mip_blk_h ||
       w != d->mip_blk_w || h != d->mip_blk_h ||
       ((s->base_va | d->base_va | s->layer_pitch | d->layer_pitch) & 15U) ||
       (layers - 1U) * s->layer_pitch + size > s->span_bytes ||
       (layers - 1U) * d->layer_pitch + size > d->span_bytes ||
       size * 2U > (uint64_t)w * h * s->bytes * 3U)
      return false;

   const bool contiguous =
      layers == 1U || (s->layer_pitch == size && d->layer_pitch == size);
   const uint32_t copies = contiguous ? 1U : layers;
   const uint64_t copy_size = contiguous ? size * layers : size;
   /* Small copies are not worth a dispatch each. */
   if (copy_size < 16384U)
      return false;

   for (uint32_t i = 0U; i < copies; i++) {
      if (pvr_volcanic_emit_gpu_linear_copy(cmd_buffer,
                                            s->base_va + i * s->layer_pitch,
                                            d->base_va + i * d->layer_pitch,
                                            copy_size) != VK_SUCCESS)
         return false;
   }
   return true;
}

/* For a BPTC destination this writes only the compressed blocks. The caller,
 * pvr_volcanic_try_gpu_bptc_i2i(), also decodes the sampled shadow.
 */
bool pvr_volcanic_try_gpu_twiddle_i2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img,
   const VkImageCopy2 *r)
{
   struct pvr_device *device = cmd_buffer->device;
   if (!src_img || !dst_img || r->extent.depth != 1U ||
       r->srcOffset.z != 0 || r->dstOffset.z != 0)
      return false;

   struct pvr_volcanic_twiddle_surface_info s, d;
   if (!pvr_volcanic_twiddle_surface_info_init(src_img, &r->srcSubresource, true, &s, NULL) ||
       !pvr_volcanic_twiddle_surface_info_init(dst_img, &r->dstSubresource, true, &d, NULL) ||
       s.bytes != d.bytes || s.bw != d.bw || s.bh != d.bh)
      return false;

   if (r->srcOffset.x < 0 || r->srcOffset.y < 0 ||
       r->dstOffset.x < 0 || r->dstOffset.y < 0 ||
       (r->srcOffset.x % (int32_t)s.bw) != 0 ||
       (r->srcOffset.y % (int32_t)s.bh) != 0 ||
       (r->dstOffset.x % (int32_t)d.bw) != 0 ||
       (r->dstOffset.y % (int32_t)d.bh) != 0)
      return false;

   const uint32_t sx = (uint32_t)r->srcOffset.x / s.bw;
   const uint32_t sy = (uint32_t)r->srcOffset.y / s.bh;
   const uint32_t dx = (uint32_t)r->dstOffset.x / d.bw;
   const uint32_t dy = (uint32_t)r->dstOffset.y / d.bh;
   const uint32_t w = block_count(r->extent.width, s.bw);
   const uint32_t h = block_count(r->extent.height, s.bh);
   const uint32_t layers = MIN2(s.layers, d.layers);
   if (w == 0U || h == 0U || layers == 0U ||
       sx > s.mip_blk_w || w > s.mip_blk_w - sx ||
       sy > s.mip_blk_h || h > s.mip_blk_h - sy ||
       dx > d.mip_blk_w || w > d.mip_blk_w - dx ||
       dy > d.mip_blk_h || h > d.mip_blk_h - dy ||
       s.row_pitch > UINT32_MAX || d.row_pitch > UINT32_MAX ||
       s.layer_pitch > UINT32_MAX || d.layer_pitch > UINT32_MAX)
      return false;

   const bool overlap =
      src_img->vma->bo == dst_img->vma->bo &&
      pvr_volcanic_xfer_ranges_overlap(s.base_bo_offset, s.span_bytes,
                                  d.base_bo_offset, d.span_bytes);

   /* The shaders compute layer offsets with 32 bits. */
   const bool offsets_fit =
      (layers - 1U) * s.layer_pitch <= UINT32_MAX &&
      (layers - 1U) * d.layer_pitch <= UINT32_MAX;

   if (!overlap && sx == 0U && sy == 0U && dx == 0U && dy == 0U &&
       pvr_volcanic_try_copy_whole_twiddled(cmd_buffer, &s, &d, w, h, layers)) {
      /* The bytes are already accounted by emit_gpu_linear_copy(). */
      pvr_volcanic_prof_xfer(cmd_buffer, r->extent.width, r->extent.height, 0U);
      return true;
   }

   if (!overlap && offsets_fit &&
       pvr_volcanic_try_dispatch_twiddle_fast(
          cmd_buffer, s.base_va, d.base_va,
          (uint32_t)s.row_pitch, (uint32_t)d.row_pitch,
          (uint32_t)s.layer_pitch, (uint32_t)d.layer_pitch,
          w, h, layers, sx, sy, dx, dy,
          s.tw_w, s.tw_h, d.tw_w, d.tw_h,
          s.bytes, s.twiddled, d.twiddled)) {
      pvr_volcanic_prof_xfer(cmd_buffer,
                             r->extent.width,
                             r->extent.height,
                             (uint64_t)w * h * layers * s.bytes);
      return true;
   }

   if (s.bytes < 4U) {
      return pvr_volcanic_dispatch_subdword_twiddle_copy(
         cmd_buffer,
         src_img->vma->bo, s.base_bo_offset, s.span_bytes,
         dst_img->vma->bo, d.base_bo_offset, d.span_bytes,
         s.base_va, d.base_va,
         (uint32_t)s.row_pitch, (uint32_t)d.row_pitch,
         (uint32_t)s.layer_pitch, (uint32_t)d.layer_pitch,
         w, h, layers,
         sx, sy, dx, dy,
         s.tw_w, s.tw_h, d.tw_w, d.tw_h,
         s.twiddled, d.twiddled, s.bytes);
   }

   if (overlap || !pvr_volcanic_ensure_gpu_comp_xfer(device))
      return false;

   const bool vec2x2 = pvr_volcanic_twiddle_can_vec2x2(
      s.base_va, d.base_va,
      (uint32_t)s.row_pitch, (uint32_t)d.row_pitch,
      (uint32_t)s.layer_pitch, (uint32_t)d.layer_pitch,
      w, h, sx, sy, dx, dy,
      s.tw_w, s.tw_h, d.tw_w, d.tw_h,
      s.bytes, s.twiddled, d.twiddled);

   const struct {
      uint64_t src_va;
      uint64_t dst_va;
      uint32_t src_row_pitch;
      uint32_t dst_row_pitch;
      uint32_t src_layer_pitch;
      uint32_t dst_layer_pitch;
      uint32_t width;
      uint32_t height;
      uint32_t layers;
      uint32_t src_x0;
      uint32_t src_y0;
      uint32_t dst_x0;
      uint32_t dst_y0;
      uint32_t src_tw_w;
      uint32_t src_tw_h;
      uint32_t dst_tw_w;
      uint32_t dst_tw_h;
      uint32_t elem_bytes;
      uint32_t flags;
   } pc = {
      .src_va = s.base_va,
      .dst_va = d.base_va,
      .src_row_pitch = (uint32_t)s.row_pitch,
      .dst_row_pitch = (uint32_t)d.row_pitch,
      .src_layer_pitch = (uint32_t)s.layer_pitch,
      .dst_layer_pitch = (uint32_t)d.layer_pitch,
      .width = w,
      .height = h,
      .layers = layers,
      .src_x0 = sx,
      .src_y0 = sy,
      .dst_x0 = dx,
      .dst_y0 = dy,
      .src_tw_w = s.tw_w,
      .src_tw_h = s.tw_h,
      .dst_tw_w = d.tw_w,
      .dst_tw_h = d.tw_h,
      .elem_bytes = s.bytes,
      .flags = (s.twiddled ? 1U : 0U) | (d.twiddled ? 2U : 0U) |
               (vec2x2 ? PVR_TWIDDLE_COPY_FLAG_VEC2X2 : 0U),
   };

   pvr_volcanic_dispatch_internal_compute(
      cmd_buffer,
      device->volcanic.twiddle_copy_pipe,
      device->volcanic.twiddle_copy_pl,
      &pc,
      sizeof(pc),
      DIV_ROUND_UP(vec2x2 ? DIV_ROUND_UP(w, 2U) : w, 8U),
      DIV_ROUND_UP(vec2x2 ? DIV_ROUND_UP(h, 2U) : h, 8U),
      layers);
   pvr_volcanic_prof_xfer(cmd_buffer,
                          r->extent.width,
                          r->extent.height,
                          (uint64_t)w * h * layers * s.bytes);
   return true;
}

#define PVR_D32S8_COPY_FLAG_TO_IMAGE   (1U << 0)
#define PVR_D32S8_COPY_FLAG_STENCIL    (1U << 1)
#define PVR_D32S8_COPY_FLAG_TWIDDLED   (1U << 2)
#define PVR_D32S8_COPY_FLAG_BUF_ALIGN4 (1U << 3)

struct d32s8_copy_constants {
   uint32_t buf_va[2];
   uint32_t img_va[2];
   uint32_t buf_row_pitch;
   uint32_t buf_layer_pitch;
   uint32_t img_row_pitch;
   uint32_t img_layer_pitch;
   uint32_t width;
   uint32_t height;
   uint32_t layers;
   uint32_t img_x0;
   uint32_t img_y0;
   uint32_t img_tw_w;
   uint32_t img_tw_h;
   uint32_t flags;
};

static nir_def *d32s8_pc(nir_builder *b, unsigned offset, unsigned components)
{
   return nir_load_push_constant(b, components, 32, nir_imm_int(b, offset),
                                 .range = sizeof(struct d32s8_copy_constants));
}

static nir_def *d32s8_morton_spread_16(nir_builder *b, nir_def *v)
{
   v = nir_iand_imm(b, v, 0xffffU);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 8)), 0x00ff00ffU);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 4)), 0x0f0f0f0fU);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 2)), 0x33333333U);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 1)), 0x55555555U);
   return v;
}

static nir_def *d32s8_img_pixel_addr(nir_builder *b,
                                     nir_def *img_layer_va,
                                     nir_def *img_row_pitch,
                                     nir_def *tw_w,
                                     nir_def *tw_h,
                                     nir_def *twiddled,
                                     nir_def *x,
                                     nir_def *y)
{
   nir_def *lin_off = nir_iadd(b, nir_imul(b, y, img_row_pitch),
                               nir_ishl_imm(b, x, 3));
   nir_def *min_dim = nir_umin(b, tw_w, tw_h);
   nir_def *min_bits = nir_find_lsb(b, min_dim);
   nir_def *sq_mask = nir_iadd_imm(b, min_dim, -1);
   nir_def *low = nir_ior(b,
                          d32s8_morton_spread_16(b, nir_iand(b, x, sq_mask)),
                          nir_ishl_imm(b, d32s8_morton_spread_16(b, nir_iand(b, y, sq_mask)), 1));
   nir_def *hi = nir_ior(b, nir_ushr(b, x, min_bits), nir_ushr(b, y, min_bits));
   nir_def *tw_idx = nir_ior(b, low, nir_ishl(b, hi, nir_ishl_imm(b, min_bits, 1)));
   nir_def *tw_off = nir_ishl_imm(b, tw_idx, 3);
   nir_def *off = nir_bcsel(b, twiddled, tw_off, lin_off);
   return nir_build_addr_iadd(b, img_layer_va, nir_address_format_2x32bit_global,
                              nir_var_mem_global, off);
}

static nir_shader *build_d32s8_copy_cs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "pvr_d32s8_copy");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *buf_va = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, buf_va), 2);
   nir_def *img_va = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, img_va), 2);
   nir_def *buf_row_pitch = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, buf_row_pitch), 1);
   nir_def *buf_layer_pitch = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, buf_layer_pitch), 1);
   nir_def *img_row_pitch = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, img_row_pitch), 1);
   nir_def *img_layer_pitch = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, img_layer_pitch), 1);
   nir_def *width = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, width), 1);
   nir_def *height = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, height), 1);
   nir_def *layers = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, layers), 1);
   nir_def *img_x0 = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, img_x0), 1);
   nir_def *img_y0 = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, img_y0), 1);
   nir_def *tw_w = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, img_tw_w), 1);
   nir_def *tw_h = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, img_tw_h), 1);
   nir_def *flags = d32s8_pc(&b, offsetof(struct d32s8_copy_constants, flags), 1);

   nir_def *to_image = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_D32S8_COPY_FLAG_TO_IMAGE));
   nir_def *stencil = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_D32S8_COPY_FLAG_STENCIL));
   nir_def *twiddled = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_D32S8_COPY_FLAG_TWIDDLED));
   nir_def *buf_align4 = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_D32S8_COPY_FLAG_BUF_ALIGN4));

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lx = nir_channel(&b, gid, 0);
   nir_def *ly = nir_channel(&b, gid, 1);
   nir_def *lz = nir_channel(&b, gid, 2);

   nir_push_if(&b, nir_iand(&b, nir_ult(&b, ly, height), nir_ult(&b, lz, layers)));
   {
      nir_def *buf_layer_va = nir_build_addr_iadd(&b, buf_va,
                                                  nir_address_format_2x32bit_global,
                                                  nir_var_mem_global,
                                                  nir_imul(&b, lz, buf_layer_pitch));
      nir_def *img_layer_va = nir_build_addr_iadd(&b, img_va,
                                                  nir_address_format_2x32bit_global,
                                                  nir_var_mem_global,
                                                  nir_imul(&b, lz, img_layer_pitch));
      nir_def *buf_row_va = nir_build_addr_iadd(&b, buf_layer_va,
                                                nir_address_format_2x32bit_global,
                                                nir_var_mem_global,
                                                nir_imul(&b, ly, buf_row_pitch));
      nir_def *iy = nir_iadd(&b, img_y0, ly);

      nir_push_if(&b, to_image);
      {
         nir_push_if(&b, nir_ult(&b, lx, width));
         {
            nir_def *iaddr = d32s8_img_pixel_addr(&b, img_layer_va, img_row_pitch,
                                                  tw_w, tw_h, twiddled,
                                                  nir_iadd(&b, img_x0, lx), iy);
            nir_push_if(&b, stencil);
            {
               nir_def *baddr = nir_build_addr_iadd(&b, buf_row_va,
                                                    nir_address_format_2x32bit_global,
                                                    nir_var_mem_global, lx);
               nir_def *s = nir_u2u32(&b, nir_load_global_2x32(&b, 1, 8, baddr,
                                                               .align_mul = 1));
               nir_def *iaddr4 = nir_build_addr_iadd(&b, iaddr,
                                                     nir_address_format_2x32bit_global,
                                                     nir_var_mem_global,
                                                     nir_imm_int(&b, 4));
               nir_def *old = nir_load_global_2x32(&b, 1, 32, iaddr4, .align_mul = 4);
               nir_def *merged = nir_ior(&b, nir_iand_imm(&b, old, 0xffffff00U), s);
               nir_store_global_2x32(&b, merged, iaddr4,
                                     .write_mask = 1, .align_mul = 4);
            }
            nir_push_else(&b, NULL);
            {
               nir_def *baddr = nir_build_addr_iadd(&b, buf_row_va,
                                                    nir_address_format_2x32bit_global,
                                                    nir_var_mem_global,
                                                    nir_ishl_imm(&b, lx, 2));
               nir_def *d = nir_load_global_2x32(&b, 1, 32, baddr, .align_mul = 4);
               nir_store_global_2x32(&b, d, iaddr,
                                     .write_mask = 1, .align_mul = 4);
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_push_else(&b, NULL);
      {
         nir_push_if(&b, stencil);
         {
            nir_push_if(&b, buf_align4);
            {
               nir_def *x0 = nir_ishl_imm(&b, lx, 2);
               nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, x0, 3), width));
               {
                  nir_def *packed = nir_imm_int(&b, 0);
                  for (unsigned k = 0U; k < 4U; k++) {
                     nir_def *ix = nir_iadd(&b, img_x0, nir_iadd_imm(&b, x0, k));
                     nir_def *iaddr = d32s8_img_pixel_addr(&b, img_layer_va, img_row_pitch,
                                                           tw_w, tw_h, twiddled, ix, iy);
                     nir_def *iaddr4 = nir_build_addr_iadd(&b, iaddr,
                                                           nir_address_format_2x32bit_global,
                                                           nir_var_mem_global,
                                                           nir_imm_int(&b, 4));
                     nir_def *s = nir_iand_imm(&b,
                                               nir_load_global_2x32(&b, 1, 32, iaddr4,
                                                                    .align_mul = 4),
                                               0xffU);
                     if (k > 0U)
                        s = nir_ishl_imm(&b, s, k * 8U);
                     packed = nir_ior(&b, packed, s);
                  }
                  nir_def *baddr = nir_build_addr_iadd(&b, buf_row_va,
                                                       nir_address_format_2x32bit_global,
                                                       nir_var_mem_global, x0);
                  nir_store_global_2x32(&b, packed, baddr,
                                        .write_mask = 1, .align_mul = 4);
               }
               nir_push_else(&b, NULL);
               {
                  for (unsigned k = 0U; k < 3U; k++) {
                     nir_def *xk = nir_iadd_imm(&b, x0, k);
                     nir_push_if(&b, nir_ult(&b, xk, width));
                     {
                        nir_def *ix = nir_iadd(&b, img_x0, xk);
                        nir_def *iaddr = d32s8_img_pixel_addr(&b, img_layer_va, img_row_pitch,
                                                              tw_w, tw_h, twiddled, ix, iy);
                        nir_def *iaddr4 = nir_build_addr_iadd(&b, iaddr,
                                                              nir_address_format_2x32bit_global,
                                                              nir_var_mem_global,
                                                              nir_imm_int(&b, 4));
                        nir_def *s = nir_u2u8(&b, nir_load_global_2x32(&b, 1, 32, iaddr4,
                                                                       .align_mul = 4));
                        nir_def *baddr = nir_build_addr_iadd(&b, buf_row_va,
                                                             nir_address_format_2x32bit_global,
                                                             nir_var_mem_global, xk);
                        nir_store_global_2x32(&b, s, baddr,
                                              .write_mask = 1, .align_mul = 1);
                     }
                     nir_pop_if(&b, NULL);
                  }
               }
               nir_pop_if(&b, NULL);
            }
            nir_push_else(&b, NULL);
            {
               nir_push_if(&b, nir_ult(&b, lx, width));
               {
                  nir_def *iaddr = d32s8_img_pixel_addr(&b, img_layer_va, img_row_pitch,
                                                        tw_w, tw_h, twiddled,
                                                        nir_iadd(&b, img_x0, lx), iy);
                  nir_def *iaddr4 = nir_build_addr_iadd(&b, iaddr,
                                                        nir_address_format_2x32bit_global,
                                                        nir_var_mem_global,
                                                        nir_imm_int(&b, 4));
                  nir_def *s = nir_u2u8(&b, nir_load_global_2x32(&b, 1, 32, iaddr4,
                                                                 .align_mul = 4));
                  nir_def *baddr = nir_build_addr_iadd(&b, buf_row_va,
                                                       nir_address_format_2x32bit_global,
                                                       nir_var_mem_global, lx);
                  nir_store_global_2x32(&b, s, baddr,
                                        .write_mask = 1, .align_mul = 1);
               }
               nir_pop_if(&b, NULL);
            }
            nir_pop_if(&b, NULL);
         }
         nir_push_else(&b, NULL);
         {
            nir_push_if(&b, nir_ult(&b, lx, width));
            {
               nir_def *iaddr = d32s8_img_pixel_addr(&b, img_layer_va, img_row_pitch,
                                                     tw_w, tw_h, twiddled,
                                                     nir_iadd(&b, img_x0, lx), iy);
               nir_def *d = nir_load_global_2x32(&b, 1, 32, iaddr, .align_mul = 4);
               nir_def *baddr = nir_build_addr_iadd(&b, buf_row_va,
                                                    nir_address_format_2x32bit_global,
                                                    nir_var_mem_global,
                                                    nir_ishl_imm(&b, lx, 2));
               nir_store_global_2x32(&b, d, baddr,
                                     .write_mask = 1, .align_mul = 4);
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static bool pvr_volcanic_ensure_d32s8_copy(struct pvr_device *device)
{
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (device->volcanic.d32s8_copy_pipe != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return true;
   }

   VkDevice dev_h = pvr_device_to_handle(device);
   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0U,
      .size = sizeof(struct d32s8_copy_constants),
   };
   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1U,
      .pPushConstantRanges = &pc_range,
   };
   if (device->volcanic.d32s8_copy_pl == VK_NULL_HANDLE &&
       vk_common_CreatePipelineLayout(
          dev_h, &pl_ci, NULL, &device->volcanic.d32s8_copy_pl) != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   const VkPipelineShaderStageNirCreateInfoMESA stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_d32s8_copy_cs(),
   };
   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &stage,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = device->volcanic.d32s8_copy_pl,
   };
   VkResult res = PVR_PER_ARCH(CreateComputePipelines)(
      dev_h, VK_NULL_HANDLE, 1U, &cpci, NULL, &device->volcanic.d32s8_copy_pipe);
   ralloc_free(stage.nir);
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return res == VK_SUCCESS;
}

bool pvr_volcanic_try_gpu_d32s8_b2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *r,
   bool to_image,
   uint64_t *rej_mask_out)
{
   struct pvr_device *device = cmd_buffer->device;
   if (!buf || !img || !r || !buf->vma || !buf->vma->bo ||
       !img->vma || !img->vma->bo ||
       buf->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       buf->vma->bo_offset > buf->vma->bo->size ||
       img->vma->bo_offset > img->vma->bo->size ||
       img->vk.format != VK_FORMAT_D32_SFLOAT_S8_UINT ||
       img->vk.image_type != VK_IMAGE_TYPE_2D ||
       img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       img->fbcdc.bound || (to_image && img->has_bptc_shadow) ||
       (img->memlayout != PVR_MEMLAYOUT_LINEAR &&
        img->memlayout != PVR_MEMLAYOUT_TWIDDLED) ||
       r->imageExtent.depth != 1U || r->imageOffset.z != 0 ||
       r->imageOffset.x < 0 || r->imageOffset.y < 0) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_META);
      return false;
   }

   const VkImageAspectFlags aspect = r->imageSubresource.aspectMask;
   if (aspect != VK_IMAGE_ASPECT_DEPTH_BIT &&
       aspect != VK_IMAGE_ASPECT_STENCIL_BIT) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_META);
      return false;
   }
   const bool is_stencil = aspect == VK_IMAGE_ASPECT_STENCIL_BIT;

   const struct pvr_image_plane *plane = pvr_plane_from_aspect_const(img, aspect);
   const unsigned plane_idx = (unsigned)(plane - img->planes);
   const VkFormat fmt = vk_format_get_plane_format(img->vk.format, plane_idx);
   if (fmt != VK_FORMAT_D32_SFLOAT_S8_UINT ||
       vk_format_get_blockwidth(fmt) != 1U ||
       vk_format_get_blockheight(fmt) != 1U ||
       vk_format_get_blocksize(fmt) != 8U ||
       r->imageSubresource.mipLevel >= img->vk.mip_levels ||
       r->imageSubresource.mipLevel >= ARRAY_SIZE(plane->mip_levels)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_META);
      return false;
   }

   const uint32_t layers =
      bounded_count(r->imageSubresource.baseArrayLayer,
                    r->imageSubresource.layerCount,
                    img->vk.array_layers);
   if (layers == 0U || layers > 65535U) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_META);
      return false;
   }

   const VkExtent3D mip_ext =
      vk_image_mip_level_extent(&img->vk, r->imageSubresource.mipLevel);
   const uint32_t ox = (uint32_t)r->imageOffset.x;
   const uint32_t oy = (uint32_t)r->imageOffset.y;
   const uint32_t w = r->imageExtent.width;
   const uint32_t h = r->imageExtent.height;
   if (w == 0U || h == 0U ||
       ox > mip_ext.width || w > mip_ext.width - ox ||
       oy > mip_ext.height || h > mip_ext.height - oy) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_BOUNDS);
      return false;
   }

   VkSubresourceLayout layout = { 0 };
   pvr_get_plane_subresource_layout(plane, r->imageSubresource.mipLevel,
                                    r->imageSubresource.baseArrayLayer, &layout);
   const uint64_t img_size =
      MIN2(img->vma->bo->size - img->vma->bo_offset, img->total_size);
   if (layout.offset > img_size || layout.size > img_size - layout.offset ||
       !layout.arrayPitch || layout.size > layout.arrayPitch ||
       layers - 1U > (img_size - layout.offset - layout.size) / layout.arrayPitch ||
       layout.rowPitch > UINT32_MAX || layout.arrayPitch > UINT32_MAX) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_BOUNDS);
      return false;
   }

   const bool tw = img->memlayout == PVR_MEMLAYOUT_TWIDDLED;
   uint32_t tw_w = 1U;
   uint32_t tw_h = 1U;
   if (tw) {
      if (mip_ext.width > 32768U || mip_ext.height > 32768U) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_BOUNDS);
         return false;
      }
      tw_w = MAX2(util_next_power_of_two(mip_ext.width), 1U);
      tw_h = MAX2(util_next_power_of_two(mip_ext.height), 1U);
      if (tw_w > 32768U || tw_h > 32768U ||
          (uint64_t)tw_w * tw_h > layout.size / 8ULL ||
          (uint64_t)tw_w * tw_h > UINT32_MAX / 8ULL) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_BOUNDS);
         return false;
      }
   } else {
      if (!layout.rowPitch || (uint64_t)mip_ext.width * 8ULL > layout.rowPitch ||
          (uint64_t)mip_ext.height > layout.size / layout.rowPitch) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_BOUNDS);
         return false;
      }
   }

   const uint64_t img_va = img->dev_addr.addr + layout.offset;
   if ((img_va & 3ULL) != 0ULL || (layout.arrayPitch & 3ULL) != 0ULL ||
       (!tw && (layout.rowPitch & 3ULL) != 0ULL) ||
       (uint64_t)(layers - 1U) * layout.arrayPitch > UINT32_MAX) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_ALIGN_OVLP);
      return false;
   }

   const uint32_t aspect_bytes = is_stencil ? 1U : 4U;
   const uint32_t bw_len = r->bufferRowLength ? r->bufferRowLength : w;
   const uint32_t bh_len = r->bufferImageHeight ? r->bufferImageHeight : h;
   if (bw_len < w || bh_len < h) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_BOUNDS);
      return false;
   }

   uint64_t buf_row_pitch = 0U;
   uint64_t buf_layer_pitch = 0U;
   if (__builtin_mul_overflow((uint64_t)bw_len, (uint64_t)aspect_bytes,
                              &buf_row_pitch) ||
       __builtin_mul_overflow(buf_row_pitch, (uint64_t)bh_len,
                              &buf_layer_pitch) ||
       buf_row_pitch > UINT32_MAX || buf_layer_pitch > UINT32_MAX ||
       (uint64_t)(layers - 1U) * buf_layer_pitch > UINT32_MAX) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_BOUNDS);
      return false;
   }

   const uint64_t buf_size =
      MIN2(buf->vma->bo->size - buf->vma->bo_offset, buf->vk.size);
   const uint64_t last_layer =
      (uint64_t)(h - 1U) * buf_row_pitch + (uint64_t)w * aspect_bytes;
   if (r->bufferOffset > buf_size || last_layer > buf_size - r->bufferOffset ||
       (layers > 1U &&
        layers - 1U >
           (buf_size - r->bufferOffset - last_layer) / buf_layer_pitch)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_BOUNDS);
      return false;
   }

   const uint64_t buf_va = buf->dev_addr.addr + r->bufferOffset;
   if (!is_stencil && ((buf_va | buf_row_pitch | buf_layer_pitch) & 3ULL) != 0ULL) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_ALIGN_OVLP);
      return false;
   }

   const uint64_t buf_bo_start = buf->vma->bo_offset + r->bufferOffset;
   const uint64_t buf_span =
      (uint64_t)(layers - 1U) * buf_layer_pitch + last_layer;
   const uint64_t img_span =
      (uint64_t)(layers - 1U) * layout.arrayPitch + layout.size;

   uint64_t chk_buf_start = buf_bo_start;
   uint64_t chk_buf_span = buf_span;
   if (is_stencil) {
      if (buf_span > UINT64_MAX - buf_bo_start) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_ALIGN_OVLP);
         return false;
      }
      const uint64_t buf_bo_end = buf_bo_start + buf_span;
      if (buf_bo_end > UINT64_MAX - 3ULL) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_ALIGN_OVLP);
         return false;
      }
      const uint64_t aligned_start = buf_bo_start & ~3ULL;
      const uint64_t aligned_end = (buf_bo_end + 3ULL) & ~3ULL;
      if (aligned_end > buf->vma->bo->size) {
         b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_ALIGN_OVLP);
         return false;
      }
      chk_buf_start = aligned_start;
      chk_buf_span = aligned_end - aligned_start;
   }

   if (buf->vma->bo == img->vma->bo &&
       pvr_volcanic_xfer_ranges_overlap(chk_buf_start, chk_buf_span,
                                        img->vma->bo_offset + layout.offset,
                                        img_span)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_ALIGN_OVLP);
      return false;
   }

   const bool buf_align4 =
      is_stencil && !to_image &&
      ((buf_va | buf_row_pitch | buf_layer_pitch) & 3ULL) == 0ULL;
   const uint32_t lanes_x = buf_align4 ? DIV_ROUND_UP(w, 4U) : w;
   const uint32_t gx = DIV_ROUND_UP(lanes_x, 8U);
   const uint32_t gy = DIV_ROUND_UP(h, 8U);
   if (gx == 0U || gy == 0U || gx > 65535U || gy > 65535U) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_PIPE_OR_GRID);
      return false;
   }

   if (!pvr_volcanic_ensure_d32s8_copy(device)) {
      b2i_rej_set(rej_mask_out, PVR_DIAG_B2I_REJ_D32S8_PIPE_OR_GRID);
      return false;
   }

   const struct d32s8_copy_constants pc = {
      .buf_va = { (uint32_t)buf_va, (uint32_t)(buf_va >> 32) },
      .img_va = { (uint32_t)img_va, (uint32_t)(img_va >> 32) },
      .buf_row_pitch = (uint32_t)buf_row_pitch,
      .buf_layer_pitch = (uint32_t)buf_layer_pitch,
      .img_row_pitch = (uint32_t)layout.rowPitch,
      .img_layer_pitch = (uint32_t)layout.arrayPitch,
      .width = w,
      .height = h,
      .layers = layers,
      .img_x0 = ox,
      .img_y0 = oy,
      .img_tw_w = tw_w,
      .img_tw_h = tw_h,
      .flags = (to_image ? PVR_D32S8_COPY_FLAG_TO_IMAGE : 0U) |
               (is_stencil ? PVR_D32S8_COPY_FLAG_STENCIL : 0U) |
               (tw ? PVR_D32S8_COPY_FLAG_TWIDDLED : 0U) |
               (buf_align4 ? PVR_D32S8_COPY_FLAG_BUF_ALIGN4 : 0U),
   };

   pvr_volcanic_dispatch_internal_compute(
      cmd_buffer,
      device->volcanic.d32s8_copy_pipe,
      device->volcanic.d32s8_copy_pl,
      &pc,
      sizeof(pc),
      gx,
      gy,
      layers);
   return true;
}

#define PVR_PACKED_DS_I2I_FLAG_SRC_TWIDDLED (1U << 0)
#define PVR_PACKED_DS_I2I_FLAG_DST_TWIDDLED (1U << 1)
#define PVR_PACKED_DS_I2I_FLAG_ELEM_8B      (1U << 2)

#define PVR_PACKED_DS_I2I_MODE_D32S8_D  0U
#define PVR_PACKED_DS_I2I_MODE_D32S8_S  1U
#define PVR_PACKED_DS_I2I_MODE_D32S8_DS 2U
#define PVR_PACKED_DS_I2I_MODE_D24S8_D  3U
#define PVR_PACKED_DS_I2I_MODE_D24S8_S  4U
#define PVR_PACKED_DS_I2I_MODE_D24S8_DS 5U

struct packed_ds_i2i_constants {
   uint32_t src_va[2];
   uint32_t dst_va[2];
   uint32_t src_row_pitch;
   uint32_t dst_row_pitch;
   uint32_t src_layer_pitch;
   uint32_t dst_layer_pitch;
   uint32_t width;
   uint32_t height;
   uint32_t layers;
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t dst_x0;
   uint32_t dst_y0;
   uint32_t src_tw_w;
   uint32_t src_tw_h;
   uint32_t dst_tw_w;
   uint32_t dst_tw_h;
   uint32_t mode;
   uint32_t flags;
};

static nir_def *packed_ds_pc(nir_builder *b, unsigned offset, unsigned components)
{
   return nir_load_push_constant(b, components, 32, nir_imm_int(b, offset),
                                 .range = sizeof(struct packed_ds_i2i_constants));
}

static nir_def *packed_ds_pixel_addr(nir_builder *b,
                                     nir_def *layer_va,
                                     nir_def *row_pitch,
                                     nir_def *tw_w,
                                     nir_def *tw_h,
                                     nir_def *twiddled,
                                     nir_def *elem_8b,
                                     nir_def *x,
                                     nir_def *y)
{
   nir_def *elem_shift = nir_bcsel(b, elem_8b, nir_imm_int(b, 3), nir_imm_int(b, 2));
   nir_def *lin_off = nir_iadd(b, nir_imul(b, y, row_pitch), nir_ishl(b, x, elem_shift));
   nir_def *min_dim = nir_umin(b, tw_w, tw_h);
   nir_def *min_bits = nir_find_lsb(b, min_dim);
   nir_def *sq_mask = nir_iadd_imm(b, min_dim, -1);
   nir_def *low = nir_ior(b,
                          twiddle_morton_spread_16(b, nir_iand(b, x, sq_mask)),
                          nir_ishl_imm(b, twiddle_morton_spread_16(b, nir_iand(b, y, sq_mask)), 1));
   nir_def *hi = nir_ior(b, nir_ushr(b, x, min_bits), nir_ushr(b, y, min_bits));
   nir_def *tw_idx = nir_ior(b, low, nir_ishl(b, hi, nir_ishl_imm(b, min_bits, 1)));
   nir_def *tw_off = nir_ishl(b, tw_idx, elem_shift);
   nir_def *off = nir_bcsel(b, twiddled, tw_off, lin_off);
   return nir_build_addr_iadd(b, layer_va, nir_address_format_2x32bit_global,
                              nir_var_mem_global, off);
}

static nir_shader *build_packed_ds_i2i_copy_cs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "pvr_packed_ds_i2i_copy");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *src_va = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_va), 2);
   nir_def *dst_va = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, dst_va), 2);
   nir_def *src_row_pitch = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_row_pitch), 1);
   nir_def *dst_row_pitch = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, dst_row_pitch), 1);
   nir_def *src_layer_pitch = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_layer_pitch), 1);
   nir_def *dst_layer_pitch = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, dst_layer_pitch), 1);
   nir_def *width = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, width), 1);
   nir_def *height = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, height), 1);
   nir_def *layers = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, layers), 1);
   nir_def *src_x0 = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_x0), 1);
   nir_def *src_y0 = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_y0), 1);
   nir_def *dst_x0 = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, dst_x0), 1);
   nir_def *dst_y0 = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, dst_y0), 1);
   nir_def *src_tw_w = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_tw_w), 1);
   nir_def *src_tw_h = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_tw_h), 1);
   nir_def *dst_tw_w = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, dst_tw_w), 1);
   nir_def *dst_tw_h = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, dst_tw_h), 1);
   nir_def *mode = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, mode), 1);
   nir_def *flags = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, flags), 1);

   nir_def *src_tw = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_PACKED_DS_I2I_FLAG_SRC_TWIDDLED));
   nir_def *dst_tw = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_PACKED_DS_I2I_FLAG_DST_TWIDDLED));
   nir_def *elem_8b = nir_i2b(&b, nir_iand_imm(&b, flags, PVR_PACKED_DS_I2I_FLAG_ELEM_8B));

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lx = nir_channel(&b, gid, 0);
   nir_def *ly = nir_channel(&b, gid, 1);
   nir_def *lz = nir_channel(&b, gid, 2);

   nir_def *in_bounds = nir_iand(&b,
                                 nir_iand(&b, nir_ult(&b, lx, width), nir_ult(&b, ly, height)),
                                 nir_ult(&b, lz, layers));
   nir_push_if(&b, in_bounds);
   {
      nir_def *src_layer_va = nir_build_addr_iadd(&b, src_va,
                                                  nir_address_format_2x32bit_global,
                                                  nir_var_mem_global,
                                                  nir_imul(&b, lz, src_layer_pitch));
      nir_def *dst_layer_va = nir_build_addr_iadd(&b, dst_va,
                                                  nir_address_format_2x32bit_global,
                                                  nir_var_mem_global,
                                                  nir_imul(&b, lz, dst_layer_pitch));
      nir_def *sa = packed_ds_pixel_addr(&b, src_layer_va, src_row_pitch,
                                         src_tw_w, src_tw_h, src_tw, elem_8b,
                                         nir_iadd(&b, src_x0, lx),
                                         nir_iadd(&b, src_y0, ly));
      nir_def *da = packed_ds_pixel_addr(&b, dst_layer_va, dst_row_pitch,
                                         dst_tw_w, dst_tw_h, dst_tw, elem_8b,
                                         nir_iadd(&b, dst_x0, lx),
                                         nir_iadd(&b, dst_y0, ly));

      nir_def *is_stencil = nir_ior(&b,
                                    nir_ieq_imm(&b, mode, PVR_PACKED_DS_I2I_MODE_D32S8_S),
                                    nir_ieq_imm(&b, mode, PVR_PACKED_DS_I2I_MODE_D24S8_S));
      nir_push_if(&b, is_stencil);
      {
         nir_def *byte_off = nir_bcsel(&b, elem_8b, nir_imm_int(&b, 4), nir_imm_int(&b, 3));
         nir_def *sa_s = nir_build_addr_iadd(&b, sa, nir_address_format_2x32bit_global,
                                             nir_var_mem_global, byte_off);
         nir_def *da_s = nir_build_addr_iadd(&b, da, nir_address_format_2x32bit_global,
                                             nir_var_mem_global, byte_off);
         nir_def *s = nir_load_global_2x32(&b, 1, 8, sa_s, .align_mul = 1);
         nir_store_global_2x32(&b, s, da_s, .write_mask = 1, .align_mul = 1);
      }
      nir_push_else(&b, NULL);
      {
         nir_push_if(&b, nir_ieq_imm(&b, mode, PVR_PACKED_DS_I2I_MODE_D32S8_DS));
         {
            nir_def *v = nir_load_global_2x32(&b, 2, 32, sa, .align_mul = 8);
            nir_store_global_2x32(&b, v, da, .write_mask = 3, .align_mul = 8);
         }
         nir_push_else(&b, NULL);
         {
            nir_push_if(&b, nir_ieq_imm(&b, mode, PVR_PACKED_DS_I2I_MODE_D24S8_D));
            {
               nir_def *s = nir_load_global_2x32(&b, 1, 32, sa, .align_mul = 4);
               nir_def *d = nir_load_global_2x32(&b, 1, 32, da, .align_mul = 4);
               nir_def *m = nir_ior(&b,
                                    nir_iand_imm(&b, d, 0xff000000U),
                                    nir_iand_imm(&b, s, 0x00ffffffU));
               nir_store_global_2x32(&b, m, da, .write_mask = 1, .align_mul = 4);
            }
            nir_push_else(&b, NULL);
            {
               /* D32S8_D (bytes [0..3] of 8B pixel) and D24S8_DS (full 4B pixel). */
               nir_def *v = nir_load_global_2x32(&b, 1, 32, sa, .align_mul = 4);
               nir_store_global_2x32(&b, v, da, .write_mask = 1, .align_mul = 4);
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static bool pvr_volcanic_ensure_packed_ds_i2i_copy(struct pvr_device *device)
{
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (device->volcanic.packed_ds_i2i_pipe != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return true;
   }

   VkDevice dev_h = pvr_device_to_handle(device);
   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0U,
      .size = sizeof(struct packed_ds_i2i_constants),
   };
   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1U,
      .pPushConstantRanges = &pc_range,
   };
   if (device->volcanic.packed_ds_i2i_pl == VK_NULL_HANDLE &&
       vk_common_CreatePipelineLayout(
          dev_h, &pl_ci, NULL, &device->volcanic.packed_ds_i2i_pl) != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   const VkPipelineShaderStageNirCreateInfoMESA stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_packed_ds_i2i_copy_cs(),
   };
   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &stage,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = device->volcanic.packed_ds_i2i_pl,
   };
   VkResult res = PVR_PER_ARCH(CreateComputePipelines)(
      dev_h, VK_NULL_HANDLE, 1U, &cpci, NULL, &device->volcanic.packed_ds_i2i_pipe);
   ralloc_free(stage.nir);
   if (res == VK_SUCCESS) {
      struct pvr_volcanic_pipeline *pipe =
         pvr_volcanic_pipeline_from_handle(device->volcanic.packed_ds_i2i_pipe);
      if (pipe)
         pipe->compute.prof_hash = PVR_KICK_HASH_PACKED_DS_I2I;
   }
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return res == VK_SUCCESS;
}

static nir_shader *build_packed_ds_i2i_lin_copy_cs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "pvr_packed_ds_i2i_lin_copy");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   /* Reuses packed_ds_i2i_constants:
    *   width  = row width in 16B chunks
    *   src_x0 = even dword write mask
    *   src_y0 = odd dword write mask
    */
   nir_def *src_va = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_va), 2);
   nir_def *dst_va = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, dst_va), 2);
   nir_def *src_row_pitch = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_row_pitch), 1);
   nir_def *dst_row_pitch = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, dst_row_pitch), 1);
   nir_def *src_layer_pitch = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_layer_pitch), 1);
   nir_def *dst_layer_pitch = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, dst_layer_pitch), 1);
   nir_def *width_q = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, width), 1);
   nir_def *height = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, height), 1);
   nir_def *layers = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, layers), 1);
   nir_def *mask_even = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_x0), 1);
   nir_def *mask_odd = packed_ds_pc(&b, offsetof(struct packed_ds_i2i_constants, src_y0), 1);

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lx = nir_channel(&b, gid, 0);
   nir_def *ly = nir_channel(&b, gid, 1);
   nir_def *lz = nir_channel(&b, gid, 2);

   nir_def *in_bounds = nir_iand(&b,
                                 nir_iand(&b, nir_ult(&b, lx, width_q), nir_ult(&b, ly, height)),
                                 nir_ult(&b, lz, layers));
   nir_push_if(&b, in_bounds);
   {
      nir_def *x_off = nir_ishl_imm(&b, lx, 4);
      nir_def *s_off = nir_iadd(&b, nir_iadd(&b, nir_imul(&b, lz, src_layer_pitch),
                                             nir_imul(&b, ly, src_row_pitch)), x_off);
      nir_def *d_off = nir_iadd(&b, nir_iadd(&b, nir_imul(&b, lz, dst_layer_pitch),
                                             nir_imul(&b, ly, dst_row_pitch)), x_off);
      nir_def *sa = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                        nir_var_mem_global, s_off);
      nir_def *da = nir_build_addr_iadd(&b, dst_va, nir_address_format_2x32bit_global,
                                        nir_var_mem_global, d_off);
      nir_def *s = nir_load_global_2x32(&b, 4, 32, sa, .align_mul = 16);
      nir_def *d = nir_load_global_2x32(&b, 4, 32, da, .align_mul = 16);
      nir_def *mask = nir_vec4(&b, mask_even, mask_odd, mask_even, mask_odd);
      nir_def *m = nir_ior(&b, nir_iand(&b, d, nir_inot(&b, mask)),
                           nir_iand(&b, s, mask));
      nir_store_global_2x32(&b, m, da, .write_mask = 0xf, .align_mul = 16);
   }
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static bool pvr_volcanic_ensure_packed_ds_i2i_lin_copy(struct pvr_device *device)
{
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (device->volcanic.packed_ds_i2i_lin_pipe != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return true;
   }

   VkDevice dev_h = pvr_device_to_handle(device);
   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0U,
      .size = sizeof(struct packed_ds_i2i_constants),
   };
   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1U,
      .pPushConstantRanges = &pc_range,
   };
   if (device->volcanic.packed_ds_i2i_pl == VK_NULL_HANDLE &&
       vk_common_CreatePipelineLayout(
          dev_h, &pl_ci, NULL, &device->volcanic.packed_ds_i2i_pl) != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   const VkPipelineShaderStageNirCreateInfoMESA stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_packed_ds_i2i_lin_copy_cs(),
   };
   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &stage,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = device->volcanic.packed_ds_i2i_pl,
   };
   VkResult res = PVR_PER_ARCH(CreateComputePipelines)(
      dev_h, VK_NULL_HANDLE, 1U, &cpci, NULL,
      &device->volcanic.packed_ds_i2i_lin_pipe);
   ralloc_free(stage.nir);
   if (res == VK_SUCCESS) {
      struct pvr_volcanic_pipeline *pipe =
         pvr_volcanic_pipeline_from_handle(device->volcanic.packed_ds_i2i_lin_pipe);
      if (pipe)
         pipe->compute.prof_hash = PVR_KICK_HASH_PACKED_DS_I2I;
   }
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return res == VK_SUCCESS;
}

static bool pvr_volcanic_packed_ds_surface_info_init(
   const struct pvr_image *img,
   const VkImageSubresourceLayers *sub,
   uint32_t elem_bytes,
   struct pvr_volcanic_twiddle_surface_info *out)
{
   if (!img || !sub || !img->vma || !img->vma->bo ||
       img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       img->vma->bo_offset > img->vma->bo->size ||
       img->vk.image_type != VK_IMAGE_TYPE_2D ||
       img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       img->plane_count != 1U ||
       img->fbcdc.bound ||
       (img->memlayout != PVR_MEMLAYOUT_LINEAR &&
        img->memlayout != PVR_MEMLAYOUT_TWIDDLED))
      return false;

   const struct pvr_image_plane *plane = &img->planes[0];
   if (sub->mipLevel >= img->vk.mip_levels ||
       sub->mipLevel >= ARRAY_SIZE(plane->mip_levels))
      return false;

   const uint32_t layers =
      bounded_count(sub->baseArrayLayer, sub->layerCount, img->vk.array_layers);
   if (!layers || layers > 65535U)
      return false;

   const VkExtent3D mip_ext = vk_image_mip_level_extent(&img->vk, sub->mipLevel);
   VkSubresourceLayout layout = { 0 };
   pvr_get_plane_subresource_layout(plane, sub->mipLevel, sub->baseArrayLayer, &layout);
   const uint64_t img_size =
      MIN2(img->vma->bo->size - img->vma->bo_offset, img->total_size);
   if (layout.offset > img_size || layout.size > img_size - layout.offset ||
       !layout.arrayPitch || layout.size > layout.arrayPitch ||
       layers - 1U > (img_size - layout.offset - layout.size) / layout.arrayPitch ||
       layout.rowPitch > UINT32_MAX || layout.arrayPitch > UINT32_MAX ||
       (uint64_t)(layers - 1U) * layout.arrayPitch > UINT32_MAX)
      return false;

   const bool tw = img->memlayout == PVR_MEMLAYOUT_TWIDDLED;
   uint32_t tw_w = 1U;
   uint32_t tw_h = 1U;
   if (tw) {
      if (mip_ext.width > 32768U || mip_ext.height > 32768U)
         return false;
      tw_w = MAX2(util_next_power_of_two(mip_ext.width), 1U);
      tw_h = MAX2(util_next_power_of_two(mip_ext.height), 1U);
      if (tw_w > 32768U || tw_h > 32768U ||
          (uint64_t)tw_w * tw_h > layout.size / elem_bytes ||
          (uint64_t)tw_w * tw_h > UINT32_MAX / elem_bytes)
         return false;
   } else {
      if (!layout.rowPitch || (uint64_t)mip_ext.width * elem_bytes > layout.rowPitch ||
          (uint64_t)mip_ext.height > layout.size / layout.rowPitch)
         return false;
   }

   const uint64_t base_va = img->dev_addr.addr + layout.offset;
   const uint64_t align_mask = elem_bytes - 1ULL;
   if (((base_va | layout.rowPitch | layout.arrayPitch) & align_mask) != 0ULL)
      return false;

   out->base_va = base_va;
   out->base_bo_offset = img->vma->bo_offset + layout.offset;
   out->mip_blk_w = mip_ext.width;
   out->mip_blk_h = mip_ext.height;
   out->tw_w = tw_w;
   out->tw_h = tw_h;
   out->layers = layers;
   out->bw = 1U;
   out->bh = 1U;
   out->bytes = elem_bytes;
   out->row_pitch = layout.rowPitch;
   out->layer_pitch = layout.arrayPitch;
   out->sub_offset = layout.offset;
   out->span_bytes = (uint64_t)(layers - 1U) * layout.arrayPitch + layout.size;
   out->twiddled = tw;
   return true;
}

static void pvr_volcanic_packed_ds_chk_range(
   const struct pvr_volcanic_twiddle_surface_info *s,
   uint32_t x0,
   uint32_t y0,
   uint32_t w,
   uint32_t h,
   uint32_t layers,
   uint64_t *start_out,
   uint64_t *len_out)
{
   if (!s->twiddled && layers == 1U) {
      const uint64_t raw_start =
         s->base_bo_offset + (uint64_t)y0 * s->row_pitch;
      const uint64_t raw_end =
         s->base_bo_offset + (uint64_t)(y0 + h - 1U) * s->row_pitch +
         (uint64_t)(x0 + w) * s->bytes;
      /* Align to 64B cachelines so distinct rects sharing a cacheline fall back. */
      const uint64_t start = raw_start & ~63ULL;
      const uint64_t end =
         raw_end > UINT64_MAX - 63ULL ? UINT64_MAX : align64(raw_end, 64ULL);
      *start_out = start;
      *len_out = end - start;
      return;
   }
   *start_out = s->base_bo_offset;
   *len_out = s->span_bytes;
}

bool pvr_volcanic_try_gpu_packed_ds_i2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img,
   const VkImageCopy2 *r)
{
   if (!src_img || !dst_img || !r ||
       src_img->vk.format != dst_img->vk.format ||
       r->extent.depth != 1U ||
       r->srcOffset.z != 0 || r->dstOffset.z != 0 ||
       r->srcOffset.x < 0 || r->srcOffset.y < 0 ||
       r->dstOffset.x < 0 || r->dstOffset.y < 0)
      return false;

   const VkFormat fmt = src_img->vk.format;
   if (fmt != VK_FORMAT_D32_SFLOAT_S8_UINT &&
       fmt != VK_FORMAT_D24_UNORM_S8_UINT)
      return false;

   const VkImageAspectFlags aspect = r->srcSubresource.aspectMask;
   if (aspect != r->dstSubresource.aspectMask)
      return false;

   const bool is_d32s8 = fmt == VK_FORMAT_D32_SFLOAT_S8_UINT;
   const uint32_t elem_bytes = is_d32s8 ? 8U : 4U;
   uint32_t mode = 0U;
   uint32_t copy_bytes = 0U;
   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      mode = is_d32s8 ? PVR_PACKED_DS_I2I_MODE_D32S8_D
                      : PVR_PACKED_DS_I2I_MODE_D24S8_D;
      copy_bytes = is_d32s8 ? 4U : 3U;
   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      mode = is_d32s8 ? PVR_PACKED_DS_I2I_MODE_D32S8_S
                      : PVR_PACKED_DS_I2I_MODE_D24S8_S;
      copy_bytes = 1U;
   } else if (aspect == (VK_IMAGE_ASPECT_DEPTH_BIT |
                         VK_IMAGE_ASPECT_STENCIL_BIT)) {
      mode = is_d32s8 ? PVR_PACKED_DS_I2I_MODE_D32S8_DS
                      : PVR_PACKED_DS_I2I_MODE_D24S8_DS;
      copy_bytes = elem_bytes;
   } else {
      return false;
   }

   struct pvr_volcanic_twiddle_surface_info s, d;
   if (!pvr_volcanic_packed_ds_surface_info_init(
          src_img, &r->srcSubresource, elem_bytes, &s) ||
       !pvr_volcanic_packed_ds_surface_info_init(
          dst_img, &r->dstSubresource, elem_bytes, &d))
      return false;

   const uint32_t sx = (uint32_t)r->srcOffset.x;
   const uint32_t sy = (uint32_t)r->srcOffset.y;
   const uint32_t dx = (uint32_t)r->dstOffset.x;
   const uint32_t dy = (uint32_t)r->dstOffset.y;
   const uint32_t w = r->extent.width;
   const uint32_t h = r->extent.height;
   const uint32_t layers = MIN2(s.layers, d.layers);
   if (w == 0U || h == 0U || layers == 0U ||
       sx > s.mip_blk_w || w > s.mip_blk_w - sx ||
       sy > s.mip_blk_h || h > s.mip_blk_h - sy ||
       dx > d.mip_blk_w || w > d.mip_blk_w - dx ||
       dy > d.mip_blk_h || h > d.mip_blk_h - dy)
      return false;

   if (src_img->vma->bo == dst_img->vma->bo) {
      uint64_t s_start = 0U, s_len = 0U, d_start = 0U, d_len = 0U;
      pvr_volcanic_packed_ds_chk_range(&s, sx, sy, w, h, layers, &s_start, &s_len);
      pvr_volcanic_packed_ds_chk_range(&d, dx, dy, w, h, layers, &d_start, &d_len);
      if (pvr_volcanic_xfer_ranges_overlap(s_start, s_len, d_start, d_len))
         return false;
   }

   struct pvr_device *device = cmd_buffer->device;
   const uint64_t row_bytes = (uint64_t)w * elem_bytes;
   const uint64_t lin_src_va =
      s.base_va + (uint64_t)sy * s.row_pitch + (uint64_t)sx * elem_bytes;
   const uint64_t lin_dst_va =
      d.base_va + (uint64_t)dy * d.row_pitch + (uint64_t)dx * elem_bytes;
   const bool use_lin_vec =
      !s.twiddled && !d.twiddled &&
      mode != PVR_PACKED_DS_I2I_MODE_D32S8_DS &&
      mode != PVR_PACKED_DS_I2I_MODE_D24S8_DS &&
      (row_bytes & 15ULL) == 0ULL &&
      ((lin_src_va | lin_dst_va | s.row_pitch | d.row_pitch |
        s.layer_pitch | d.layer_pitch) & 15ULL) == 0ULL;

   if (use_lin_vec) {
      const uint32_t width_q = (uint32_t)(row_bytes >> 4);
      const uint32_t lgx = DIV_ROUND_UP(width_q, 8U);
      const uint32_t lgy = DIV_ROUND_UP(h, 8U);
      if (lgx > 0U && lgy > 0U && lgx <= 65535U && lgy <= 65535U &&
          pvr_volcanic_ensure_packed_ds_i2i_lin_copy(device)) {
         uint32_t mask_even = 0U, mask_odd = 0U;
         switch (mode) {
         case PVR_PACKED_DS_I2I_MODE_D32S8_D:
            mask_even = 0xffffffffU;
            mask_odd = 0U;
            break;
         case PVR_PACKED_DS_I2I_MODE_D32S8_S:
            mask_even = 0U;
            mask_odd = 0x000000ffU;
            break;
         case PVR_PACKED_DS_I2I_MODE_D24S8_D:
            mask_even = mask_odd = 0x00ffffffU;
            break;
         case PVR_PACKED_DS_I2I_MODE_D24S8_S:
         default:
            mask_even = mask_odd = 0xff000000U;
            break;
         }
         const struct packed_ds_i2i_constants lpc = {
            .src_va = { (uint32_t)lin_src_va, (uint32_t)(lin_src_va >> 32) },
            .dst_va = { (uint32_t)lin_dst_va, (uint32_t)(lin_dst_va >> 32) },
            .src_row_pitch = (uint32_t)s.row_pitch,
            .dst_row_pitch = (uint32_t)d.row_pitch,
            .src_layer_pitch = (uint32_t)s.layer_pitch,
            .dst_layer_pitch = (uint32_t)d.layer_pitch,
            .width = width_q,
            .height = h,
            .layers = layers,
            .src_x0 = mask_even,
            .src_y0 = mask_odd,
         };
         pvr_volcanic_dispatch_internal_compute(
            cmd_buffer,
            device->volcanic.packed_ds_i2i_lin_pipe,
            device->volcanic.packed_ds_i2i_pl,
            &lpc,
            sizeof(lpc),
            lgx,
            lgy,
            layers);
         pvr_volcanic_prof_xfer(cmd_buffer,
                                w,
                                h,
                                (uint64_t)w * h * layers * copy_bytes);
         return true;
      }
   }

   const uint32_t gx = DIV_ROUND_UP(w, 8U);
   const uint32_t gy = DIV_ROUND_UP(h, 8U);
   if (gx == 0U || gy == 0U || gx > 65535U || gy > 65535U)
      return false;

   if (!pvr_volcanic_ensure_packed_ds_i2i_copy(device))
      return false;

   const struct packed_ds_i2i_constants pc = {
      .src_va = { (uint32_t)s.base_va, (uint32_t)(s.base_va >> 32) },
      .dst_va = { (uint32_t)d.base_va, (uint32_t)(d.base_va >> 32) },
      .src_row_pitch = (uint32_t)s.row_pitch,
      .dst_row_pitch = (uint32_t)d.row_pitch,
      .src_layer_pitch = (uint32_t)s.layer_pitch,
      .dst_layer_pitch = (uint32_t)d.layer_pitch,
      .width = w,
      .height = h,
      .layers = layers,
      .src_x0 = sx,
      .src_y0 = sy,
      .dst_x0 = dx,
      .dst_y0 = dy,
      .src_tw_w = s.tw_w,
      .src_tw_h = s.tw_h,
      .dst_tw_w = d.tw_w,
      .dst_tw_h = d.tw_h,
      .mode = mode,
      .flags = (s.twiddled ? PVR_PACKED_DS_I2I_FLAG_SRC_TWIDDLED : 0U) |
               (d.twiddled ? PVR_PACKED_DS_I2I_FLAG_DST_TWIDDLED : 0U) |
               (is_d32s8 ? PVR_PACKED_DS_I2I_FLAG_ELEM_8B : 0U),
   };

   pvr_volcanic_dispatch_internal_compute(
      cmd_buffer,
      device->volcanic.packed_ds_i2i_pipe,
      device->volcanic.packed_ds_i2i_pl,
      &pc,
      sizeof(pc),
      gx,
      gy,
      layers);
   pvr_volcanic_prof_xfer(cmd_buffer,
                          w,
                          h,
                          (uint64_t)w * h * layers * copy_bytes);
   return true;
}

/* The format to view an image in for its transfer mode. */
static inline VkFormat pvr_volcanic_fbcdc_linear_view_format(VkFormat fmt)
{
   switch (fmt) {
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      return VK_FORMAT_R8G8B8A8_UNORM;
   case VK_FORMAT_B8G8R8A8_SRGB:
      return VK_FORMAT_B8G8R8A8_UNORM;
   default: {
      uint32_t mode = 0U;
      if (pvr_volcanic_fbcdc_gpu_transfer_info(fmt, &mode, NULL) &&
          mode >= PVR_VOLCANIC_FBCDC_INT_MODE_BASE)
         pvr_volcanic_fbcdc_int_view(fmt, &fmt, NULL);
      return fmt;
   }
   }
}

static inline bool pvr_volcanic_fbcdc_is_depth_fmt(VkFormat fmt)
{
   return fmt == VK_FORMAT_D32_SFLOAT ||
          fmt == VK_FORMAT_D16_UNORM ||
          fmt == VK_FORMAT_X8_D24_UNORM_PACK32 ||
          fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
          fmt == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

static inline bool pvr_volcanic_fbcdc_is_stencil_fmt(VkFormat fmt)
{
   return fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
          fmt == VK_FORMAT_D32_SFLOAT_S8_UINT ||
          fmt == VK_FORMAT_S8_UINT;
}

static inline VkImageAspectFlags
pvr_volcanic_fbcdc_valid_aspects(VkFormat fmt)
{
   if (fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT)
      return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   if (fmt == VK_FORMAT_S8_UINT)
      return VK_IMAGE_ASPECT_STENCIL_BIT;
   if (pvr_volcanic_fbcdc_is_depth_fmt(fmt))
      return VK_IMAGE_ASPECT_DEPTH_BIT;
   return VK_IMAGE_ASPECT_COLOR_BIT;
}

/* D32S8 can only be compressed with its aspects in separate planes. */
static inline bool pvr_volcanic_fbcdc_layout_ok(const struct pvr_image *img)
{
   return !img->fbcdc.bound || img->fbcdc.split_ds ||
          img->vk.format != VK_FORMAT_D32_SFLOAT_S8_UINT;
}

static inline bool pvr_volcanic_fbcdc_copy_mode_for_aspect(VkFormat fmt,
                                                           VkImageAspectFlags aspect,
                                                           uint32_t *mode_out,
                                                           uint32_t *bpp_out)
{
   if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      if (!pvr_volcanic_fbcdc_is_stencil_fmt(fmt))
         return false;
      if (mode_out)
         *mode_out = 15U;
      if (bpp_out)
         *bpp_out = 1U;
      return true;
   }
   if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT)
      fmt = VK_FORMAT_D32_SFLOAT;
   return pvr_volcanic_fbcdc_gpu_transfer_info(fmt, mode_out, bpp_out);
}

/* Shared with the generic FBCDC readback shader (dst_layer_pitch is appended
 * at offset 36 so the SPIR-V shader's offsets 0..35 remain unchanged). */
struct fbcdc_i2b_constants {
   uint32_t dst_va[2];
   uint32_t dst_row_pitch;
   uint32_t width;
   uint32_t height;
   uint32_t src_x0;
   uint32_t src_y0;
   uint32_t mode;
   uint32_t flags;
   uint32_t dst_layer_pitch;
};

static nir_def *i2b_load(nir_builder *b, unsigned offset, unsigned components)
{
   return nir_load_push_constant(b, components, 32, nir_imm_int(b, offset),
                                 .range = sizeof(struct fbcdc_i2b_constants));
}

static nir_def *i2b_apply_layer_offset(nir_builder *b, nir_def *dst,
                                       nir_def *layer, bool is_array)
{
   if (!is_array)
      return dst;
   nir_def *layer_pitch =
      i2b_load(b, offsetof(struct fbcdc_i2b_constants, dst_layer_pitch), 1);
   return nir_build_addr_iadd(b, dst, nir_address_format_2x32bit_global,
                              nir_var_mem_global,
                              nir_imul(b, layer, layer_pitch));
}

static nir_def *i2b_txf(nir_builder *b, nir_deref_instr *src,
                        nir_def *coord2d, nir_def *layer, bool is_array)
{
   nir_def *coord = is_array
      ? nir_vec3(b, nir_channel(b, coord2d, 0), nir_channel(b, coord2d, 1), layer)
      : coord2d;
   return nir_txf(b, coord, .texture_deref = src, .lod = nir_imm_int(b, 0));
}

/* An 8x8 group copies a 32x8 rectangle. The source view is always linear
 * UNORM (also for sRGB), so packing recovers the original four bytes.
 * Keep the existing descriptor, address carry and CDM ordering, but replace
 * per-pixel format selection and the variable store loop with one vec4 store.
 */
static nir_shader *build_rgba8_i2b_cs(bool bgra, bool is_array)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  is_array
                                                     ? (bgra ? "pvr_bgra8_i2b_arr"
                                                             : "pvr_rgba8_i2b_arr")
                                                     : (bgra ? "pvr_bgra8_i2b"
                                                             : "pvr_rgba8_i2b"));
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, is_array, GLSL_TYPE_FLOAT),
      "image");
   nir_deref_instr *src = nir_build_deref_var(&b, tex);
   nir_def *dst = i2b_load(&b, offsetof(struct fbcdc_i2b_constants, dst_va), 2);
   nir_def *pitch =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, dst_row_pitch), 1);
   nir_def *origin = i2b_load(&b, offsetof(struct fbcdc_i2b_constants, src_x0), 2);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *xy = nir_trim_vector(&b, gid, 2);
   nir_def *layer = nir_channel(&b, gid, 2);
   dst = i2b_apply_layer_offset(&b, dst, layer, is_array);
   nir_def *x = nir_imul_imm(&b, nir_channel(&b, xy, 0), 4);
   nir_def *y = nir_channel(&b, xy, 1);
   nir_def *start = nir_iadd(&b, origin, nir_vec2(&b, x, y));
   const unsigned bgra_swiz[4] = { 2, 1, 0, 3 };
   nir_def *pixels[4];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *coord = nir_iadd(&b, start, nir_imm_ivec2(&b, i, 0));
      nir_def *color = i2b_txf(&b, src, coord, layer, is_array);
      if (bgra)
         color = nir_swizzle(&b, color, bgra_swiz, 4);
      pixels[i] = nir_pack_unorm_4x8(&b, color);
   }
   nir_def *off = nir_iadd(&b, nir_imul(&b, y, pitch), nir_imul_imm(&b, x, 4));
   nir_def *addr = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                       nir_var_mem_global, off);
   nir_store_global_2x32(&b, nir_vec(&b, pixels, 4), addr,
                         .write_mask = 0xf, .align_mul = 16);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void store_u16_le(nir_builder *b, nir_def *addr, nir_def *val)
{
   nir_store_global_2x32(b, nir_u2u8(b, val), addr,
                         .write_mask = 0x1, .align_mul = 1);
   nir_def *addr1 = nir_build_addr_iadd(b, addr, nir_address_format_2x32bit_global,
                                        nir_var_mem_global, nir_imm_int(b, 1));
   nir_store_global_2x32(b, nir_u2u8(b, nir_ushr_imm(b, val, 8)), addr1,
                         .write_mask = 0x1, .align_mul = 1);
}

static void store_u32_le(nir_builder *b, nir_def *addr, nir_def *val,
                         nir_def *aligned4)
{
   nir_push_if(b, aligned4);
   nir_store_global_2x32(b, val, addr, .write_mask = 0x1, .align_mul = 4);
   nir_push_else(b, NULL);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *ai = i ? nir_build_addr_iadd(b, addr, nir_address_format_2x32bit_global,
                                            nir_var_mem_global, nir_imm_int(b, i))
                      : addr;
      nir_store_global_2x32(b, nir_u2u8(b, nir_ushr_imm(b, val, i * 8)), ai,
                            .write_mask = 0x1, .align_mul = 1);
   }
   nir_pop_if(b, NULL);
}

static nir_def *load_u16_le(nir_builder *b, nir_def *addr)
{
   nir_def *b0 = nir_u2u32(b, nir_load_global_2x32(b, 1, 8, addr, .align_mul = 1));
   nir_def *addr1 = nir_build_addr_iadd(b, addr, nir_address_format_2x32bit_global,
                                        nir_var_mem_global, nir_imm_int(b, 1));
   nir_def *b1 = nir_u2u32(b, nir_load_global_2x32(b, 1, 8, addr1, .align_mul = 1));
   return nir_ior(b, b0, nir_ishl_imm(b, b1, 8));
}

static nir_def *load_u32_le(nir_builder *b, nir_def *addr, nir_def *aligned4)
{
   nir_variable *res = nir_local_variable_create(b->impl, glsl_uint_type(), "u32");
   nir_push_if(b, aligned4);
   nir_store_var(b, res, nir_load_global_2x32(b, 1, 32, addr, .align_mul = 4), 1);
   nir_push_else(b, NULL);
   nir_def *val = nir_imm_int(b, 0);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *ai = i ? nir_build_addr_iadd(b, addr, nir_address_format_2x32bit_global,
                                            nir_var_mem_global, nir_imm_int(b, i))
                      : addr;
      nir_def *bi = nir_u2u32(b, nir_load_global_2x32(b, 1, 8, ai, .align_mul = 1));
      val = nir_ior(b, val, nir_ishl_imm(b, bi, i * 8));
   }
   nir_store_var(b, res, val, 1);
   nir_pop_if(b, NULL);
   return nir_load_var(b, res);
}

static uint32_t fbcdc_buf_align_flags(uint64_t va, uint64_t row_pitch)
{
   const uint64_t m = va | row_pitch;
   uint32_t flags = 0U;
   if ((m & 3ULL) == 0ULL)
      flags |= 1U;
   if ((m & 7ULL) == 0ULL)
      flags |= 2U;
   if ((m & 15ULL) == 0ULL)
      flags |= 4U;
   return flags;
}

static void store_uvec2_le(nir_builder *b, nir_def *addr, nir_def *val,
                           nir_def *flags)
{
   nir_def *aligned8 = nir_ine_imm(b, nir_iand_imm(b, flags, 2U), 0U);
   nir_def *aligned4 = nir_ine_imm(b, nir_iand_imm(b, flags, 1U), 0U);
   nir_push_if(b, aligned8);
   nir_store_global_2x32(b, val, addr, .write_mask = 0x3, .align_mul = 8);
   nir_push_else(b, NULL);
   nir_def *addr1 = nir_build_addr_iadd(b, addr, nir_address_format_2x32bit_global,
                                        nir_var_mem_global, nir_imm_int(b, 4));
   store_u32_le(b, addr, nir_channel(b, val, 0), aligned4);
   store_u32_le(b, addr1, nir_channel(b, val, 1), aligned4);
   nir_pop_if(b, NULL);
}

static void store_uvec4_le(nir_builder *b, nir_def *addr, nir_def *val,
                           nir_def *flags)
{
   nir_def *aligned16 = nir_ine_imm(b, nir_iand_imm(b, flags, 4U), 0U);
   nir_def *aligned4 = nir_ine_imm(b, nir_iand_imm(b, flags, 1U), 0U);
   nir_push_if(b, aligned16);
   nir_store_global_2x32(b, val, addr, .write_mask = 0xf, .align_mul = 16);
   nir_push_else(b, NULL);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *ai = i ? nir_build_addr_iadd(b, addr, nir_address_format_2x32bit_global,
                                            nir_var_mem_global, nir_imm_int(b, i * 4))
                      : addr;
      store_u32_le(b, ai, nir_channel(b, val, i), aligned4);
   }
   nir_pop_if(b, NULL);
}

static nir_def *load_uvec2_le(nir_builder *b, nir_def *addr, nir_def *flags)
{
   nir_variable *res = nir_local_variable_create(b->impl, glsl_uvec2_type(), "u64");
   nir_def *aligned8 = nir_ine_imm(b, nir_iand_imm(b, flags, 2U), 0U);
   nir_def *aligned4 = nir_ine_imm(b, nir_iand_imm(b, flags, 1U), 0U);
   nir_push_if(b, aligned8);
   nir_store_var(b, res, nir_load_global_2x32(b, 2, 32, addr, .align_mul = 8), 0x3);
   nir_push_else(b, NULL);
   nir_def *addr1 = nir_build_addr_iadd(b, addr, nir_address_format_2x32bit_global,
                                        nir_var_mem_global, nir_imm_int(b, 4));
   nir_def *lo = load_u32_le(b, addr, aligned4);
   nir_def *hi = load_u32_le(b, addr1, aligned4);
   nir_store_var(b, res, nir_vec2(b, lo, hi), 0x3);
   nir_pop_if(b, NULL);
   return nir_load_var(b, res);
}

static nir_def *load_uvec4_le(nir_builder *b, nir_def *addr, nir_def *flags)
{
   nir_variable *res = nir_local_variable_create(b->impl, glsl_uvec4_type(), "u128");
   nir_def *aligned16 = nir_ine_imm(b, nir_iand_imm(b, flags, 4U), 0U);
   nir_def *aligned4 = nir_ine_imm(b, nir_iand_imm(b, flags, 1U), 0U);
   nir_push_if(b, aligned16);
   nir_store_var(b, res, nir_load_global_2x32(b, 4, 32, addr, .align_mul = 16), 0xf);
   nir_push_else(b, NULL);
   nir_def *w[4];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *ai = i ? nir_build_addr_iadd(b, addr, nir_address_format_2x32bit_global,
                                            nir_var_mem_global, nir_imm_int(b, i * 4))
                      : addr;
      w[i] = load_u32_le(b, ai, aligned4);
   }
   nir_store_var(b, res, nir_vec(b, w, 4), 0xf);
   nir_pop_if(b, NULL);
   return nir_load_var(b, res);
}

static nir_def *pack_ufloat_bits(nir_builder *b, nir_def *v,
                                 unsigned shift, unsigned mask, unsigned qnan)
{
   nir_def *is_nan = nir_fneu(b, v, v);
   nir_def *is_le0 = nir_fge(b, nir_imm_float(b, 0.0f), v);
   nir_def *h = nir_iand_imm(b, nir_pack_half_2x16(b, nir_vec2(b, v, nir_imm_float(b, 0.0f))), 0xffffU);
   nir_def *enc = nir_umin(b, nir_ushr_imm(b, h, shift), nir_imm_int(b, mask));
   return nir_bcsel(b, is_nan, nir_imm_int(b, qnan),
                    nir_bcsel(b, is_le0, nir_imm_int(b, 0), enc));
}

/* Array-batched generic FBCDC i2b readback for modes 0..6 via Z dispatch. */
static nir_shader *build_fbcdc_generic_i2b_array_cs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "pvr_fbcdc_i2b_arr");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, true, GLSL_TYPE_FLOAT),
      "image");
   nir_deref_instr *src = nir_build_deref_var(&b, tex);
   nir_def *dst = i2b_load(&b, offsetof(struct fbcdc_i2b_constants, dst_va), 2);
   nir_def *pitch =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, dst_row_pitch), 1);
   nir_def *width =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, width), 1);
   nir_def *height =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, height), 1);
   nir_def *origin =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, src_x0), 2);
   nir_def *mode =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, mode), 1);
   nir_def *flags =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, flags), 1);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *xy = nir_trim_vector(&b, gid, 2);
   nir_def *x = nir_channel(&b, xy, 0);
   nir_def *y = nir_channel(&b, xy, 1);
   nir_def *layer = nir_channel(&b, gid, 2);
   dst = i2b_apply_layer_offset(&b, dst, layer, true);

   nir_def *aligned4 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1U), 0U);
   nir_def *wide16 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 8U), 0U);
   nir_def *row_off = nir_imul(&b, y, pitch);
   const unsigned bgra_swiz[4] = { 2, 1, 0, 3 };

   nir_push_if(&b, nir_ult(&b, y, height));
   nir_push_if(&b, wide16);
   {
      nir_push_if(&b, nir_ule_imm(&b, mode, 1U));
      {
         nir_def *x0 = nir_ishl_imm(&b, x, 2);
         nir_push_if(&b, nir_ult(&b, x0, width));
         {
            nir_def *bgra = nir_ieq_imm(&b, mode, 1U);
            nir_def *words[4];
            for (unsigned k = 0U; k < 4U; k++) {
               nir_def *ck = i2b_txf(
                  &b, src,
                  nir_iadd(&b, origin, nir_vec2(&b, nir_iadd_imm(&b, x0, k), y)),
                  layer, true);
               nir_def *col = nir_bcsel(&b, bgra,
                                        nir_swizzle(&b, ck, bgra_swiz, 4), ck);
               words[k] = nir_pack_unorm_4x8(&b, col);
            }
            nir_def *a16 = nir_build_addr_iadd(
               &b, dst, nir_address_format_2x32bit_global, nir_var_mem_global,
               nir_iadd(&b, row_off, nir_ishl_imm(&b, x0, 2)));
            nir_store_global_2x32(&b, nir_vec(&b, words, 4), a16,
                                  .write_mask = 0xf, .align_mul = 16);
         }
         nir_pop_if(&b, NULL);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *x0 = nir_ishl_imm(&b, x, 1);
         nir_push_if(&b, nir_ult(&b, x0, width));
         {
            nir_def *c0 = i2b_txf(
               &b, src, nir_iadd(&b, origin, nir_vec2(&b, x0, y)), layer, true);
            nir_def *c1 = i2b_txf(
               &b, src,
               nir_iadd(&b, origin, nir_vec2(&b, nir_iadd_imm(&b, x0, 1), y)),
               layer, true);
            nir_def *out_w = nir_vec4(
               &b,
               nir_pack_half_2x16(&b, nir_channels(&b, c0, 0x3)),
               nir_pack_half_2x16(&b, nir_channels(&b, c0, 0xc)),
               nir_pack_half_2x16(&b, nir_channels(&b, c1, 0x3)),
               nir_pack_half_2x16(&b, nir_channels(&b, c1, 0xc)));
            nir_def *a16 = nir_build_addr_iadd(
               &b, dst, nir_address_format_2x32bit_global, nir_var_mem_global,
               nir_iadd(&b, row_off, nir_ishl_imm(&b, x0, 3)));
            nir_store_global_2x32(&b, out_w, a16,
                                  .write_mask = 0xf, .align_mul = 16);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_push_else(&b, NULL);
   nir_push_if(&b, nir_ult(&b, x, width));
   nir_def *c = i2b_txf(&b, src, nir_iadd(&b, origin, xy), layer, true);

   nir_push_if(&b, nir_ule_imm(&b, mode, 1U));
   {
      nir_def *col = nir_bcsel(&b, nir_ieq_imm(&b, mode, 1U),
                               nir_swizzle(&b, c, bgra_swiz, 4), c);
      nir_def *a4 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                        nir_var_mem_global,
                                        nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 2)));
      store_u32_le(&b, a4, nir_pack_unorm_4x8(&b, col), aligned4);
   }
   nir_push_else(&b, NULL);
   nir_push_if(&b, nir_ieq_imm(&b, mode, 2U));
   {
      nir_def *w = nir_vec2(&b,
                            nir_pack_half_2x16(&b, nir_channels(&b, c, 0x3)),
                            nir_pack_half_2x16(&b, nir_channels(&b, c, 0xc)));
      nir_def *a8 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                        nir_var_mem_global,
                                        nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 3)));
      store_uvec2_le(&b, a8, w, flags);
   }
   nir_push_else(&b, NULL);
   nir_push_if(&b, nir_ieq_imm(&b, mode, 3U));
   {
      nir_def *r11 = pack_ufloat_bits(&b, nir_channel(&b, c, 0), 4U, 0x7ffU, 0x7e0U);
      nir_def *g11 = pack_ufloat_bits(&b, nir_channel(&b, c, 1), 4U, 0x7ffU, 0x7e0U);
      nir_def *b10 = pack_ufloat_bits(&b, nir_channel(&b, c, 2), 5U, 0x3ffU, 0x3f0U);
      nir_def *w = nir_ior(&b, r11,
                           nir_ior(&b, nir_ishl_imm(&b, g11, 11),
                                   nir_ishl_imm(&b, b10, 22)));
      nir_def *a4 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                        nir_var_mem_global,
                                        nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 2)));
      store_u32_le(&b, a4, w, aligned4);
   }
   nir_push_else(&b, NULL);
   nir_push_if(&b, nir_ieq_imm(&b, mode, 4U));
   {
      nir_def *scale = nir_imm_vec4(&b, 1023.0f, 1023.0f, 1023.0f, 3.0f);
      nir_def *q = nir_f2u32(&b, nir_ffloor(&b, nir_fadd_imm(&b, nir_fmul(&b, nir_fsat(&b, c), scale), 0.5f)));
      nir_def *w = nir_ior(&b,
                           nir_ior(&b, nir_channel(&b, q, 0),
                                   nir_ishl_imm(&b, nir_channel(&b, q, 1), 10)),
                           nir_ior(&b, nir_ishl_imm(&b, nir_channel(&b, q, 2), 20),
                                   nir_ishl_imm(&b, nir_channel(&b, q, 3), 30)));
      nir_def *a4 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                        nir_var_mem_global,
                                        nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 2)));
      store_u32_le(&b, a4, w, aligned4);
   }
   nir_push_else(&b, NULL);
   nir_push_if(&b, nir_ieq_imm(&b, mode, 5U));
   {
      nir_def *a4 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                        nir_var_mem_global,
                                        nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 2)));
      store_u32_le(&b, a4, nir_channel(&b, c, 0), aligned4);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *a16 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                         nir_var_mem_global,
                                         nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 4)));
      store_uvec4_le(&b, a16, c, flags);
   }
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *build_fbcdc_extra_i2b_cs(bool is_array)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  is_array ? "pvr_fbcdc_extra_i2b_arr"
                                                           : "pvr_fbcdc_extra_i2b");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, is_array, GLSL_TYPE_FLOAT),
      "image");
   nir_deref_instr *src = nir_build_deref_var(&b, tex);
   nir_def *dst = i2b_load(&b, offsetof(struct fbcdc_i2b_constants, dst_va), 2);
   nir_def *pitch =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, dst_row_pitch), 1);
   nir_def *width =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, width), 1);
   nir_def *height =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, height), 1);
   nir_def *origin =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, src_x0), 2);
   nir_def *mode =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, mode), 1);
   nir_def *flags =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, flags), 1);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *xy = nir_trim_vector(&b, gid, 2);
   nir_def *x = nir_channel(&b, xy, 0);
   nir_def *y = nir_channel(&b, xy, 1);
   nir_def *layer = nir_channel(&b, gid, 2);
   dst = i2b_apply_layer_offset(&b, dst, layer, is_array);

   nir_def *aligned4 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1U), 0U);
   nir_def *row_off = nir_imul(&b, y, pitch);
   nir_push_if(&b, nir_ult(&b, y, height));

   /* 7: R8_UNORM (1B) */
   nir_push_if(&b, nir_ieq_imm(&b, mode, 7U));
   nir_push_if(&b, aligned4);
   {
      nir_def *x0 = nir_ishl_imm(&b, x, 2);
      nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, x0, 3), width));
      {
         nir_def *packed = nir_imm_int(&b, 0);
         for (unsigned k = 0U; k < 4U; k++) {
            nir_def *ck = i2b_txf(&b, src, nir_iadd(&b, origin, nir_vec2(&b, nir_iadd_imm(&b, x0, k), y)),
                                  layer, is_array);
            nir_def *bk = nir_iand_imm(&b, nir_pack_unorm_4x8(&b, ck), 0xffU);
            if (k > 0U)
               bk = nir_ishl_imm(&b, bk, k * 8U);
            packed = nir_ior(&b, packed, bk);
         }
         nir_def *a7 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                           nir_var_mem_global, nir_iadd(&b, row_off, x0));
         nir_store_global_2x32(&b, packed, a7, .write_mask = 0x1, .align_mul = 4);
      }
      nir_push_else(&b, NULL);
      {
         for (unsigned k = 0U; k < 3U; k++) {
            nir_def *xk = nir_iadd_imm(&b, x0, k);
            nir_push_if(&b, nir_ult(&b, xk, width));
            {
               nir_def *ck = i2b_txf(&b, src, nir_iadd(&b, origin, nir_vec2(&b, xk, y)),
                                     layer, is_array);
               nir_def *a7 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                                 nir_var_mem_global, nir_iadd(&b, row_off, xk));
               nir_store_global_2x32(&b, nir_u2u8(&b, nir_pack_unorm_4x8(&b, ck)), a7,
                                     .write_mask = 0x1, .align_mul = 1);
            }
            nir_pop_if(&b, NULL);
         }
      }
      nir_pop_if(&b, NULL);
   }
   nir_push_else(&b, NULL);
   {
      nir_push_if(&b, nir_ult(&b, x, width));
      nir_def *ck = i2b_txf(&b, src, nir_iadd(&b, origin, xy), layer, is_array);
      nir_def *a7 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                        nir_var_mem_global, nir_iadd(&b, row_off, x));
      nir_store_global_2x32(&b, nir_u2u8(&b, nir_pack_unorm_4x8(&b, ck)), a7,
                            .write_mask = 0x1, .align_mul = 1);
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   nir_push_else(&b, NULL);
   /* 8: R8G8_UNORM (2B), 9: R16_UNORM (2B), 10: R16_SFLOAT (2B) */
   nir_push_if(&b, nir_ule_imm(&b, mode, 10U));
   nir_push_if(&b, aligned4);
   {
      nir_def *x0 = nir_ishl_imm(&b, x, 1);
      nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, x0, 1), width));
      {
         nir_def *c0 = i2b_txf(&b, src, nir_iadd(&b, origin, nir_vec2(&b, x0, y)),
                               layer, is_array);
         nir_def *c1 = i2b_txf(&b, src, nir_iadd(&b, origin, nir_vec2(&b, nir_iadd_imm(&b, x0, 1), y)),
                               layer, is_array);
         nir_def *rg0 = nir_trim_vector(&b, c0, 2);
         nir_def *rg1 = nir_trim_vector(&b, c1, 2);
         nir_def *p0 = nir_bcsel(&b, nir_ieq_imm(&b, mode, 8U),
                                 nir_pack_unorm_4x8(&b, c0),
                                 nir_bcsel(&b, nir_ieq_imm(&b, mode, 9U),
                                           nir_pack_unorm_2x16(&b, rg0),
                                           nir_pack_half_2x16(&b, rg0)));
         nir_def *p1 = nir_bcsel(&b, nir_ieq_imm(&b, mode, 8U),
                                 nir_pack_unorm_4x8(&b, c1),
                                 nir_bcsel(&b, nir_ieq_imm(&b, mode, 9U),
                                           nir_pack_unorm_2x16(&b, rg1),
                                           nir_pack_half_2x16(&b, rg1)));
         nir_def *packed = nir_ior(&b, nir_iand_imm(&b, p0, 0xffffU),
                                   nir_ishl_imm(&b, p1, 16));
         nir_def *a2 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                           nir_var_mem_global,
                                           nir_iadd(&b, row_off, nir_ishl_imm(&b, x0, 1)));
         nir_store_global_2x32(&b, packed, a2, .write_mask = 0x1, .align_mul = 4);
      }
      nir_push_else(&b, NULL);
      {
         nir_push_if(&b, nir_ult(&b, x0, width));
         nir_def *c0 = i2b_txf(&b, src, nir_iadd(&b, origin, nir_vec2(&b, x0, y)),
                               layer, is_array);
         nir_def *rg0 = nir_trim_vector(&b, c0, 2);
         nir_def *p0 = nir_bcsel(&b, nir_ieq_imm(&b, mode, 8U),
                                 nir_pack_unorm_4x8(&b, c0),
                                 nir_bcsel(&b, nir_ieq_imm(&b, mode, 9U),
                                           nir_pack_unorm_2x16(&b, rg0),
                                           nir_pack_half_2x16(&b, rg0)));
         nir_def *a2 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                           nir_var_mem_global,
                                           nir_iadd(&b, row_off, nir_ishl_imm(&b, x0, 1)));
         store_u16_le(&b, a2, p0);
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_push_else(&b, NULL);
   {
      nir_push_if(&b, nir_ult(&b, x, width));
      nir_def *c0 = i2b_txf(&b, src, nir_iadd(&b, origin, xy), layer, is_array);
      nir_def *rg0 = nir_trim_vector(&b, c0, 2);
      nir_def *p0 = nir_bcsel(&b, nir_ieq_imm(&b, mode, 8U),
                              nir_pack_unorm_4x8(&b, c0),
                              nir_bcsel(&b, nir_ieq_imm(&b, mode, 9U),
                                        nir_pack_unorm_2x16(&b, rg0),
                                        nir_pack_half_2x16(&b, rg0)));
      nir_def *a2 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                        nir_var_mem_global,
                                        nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 1)));
      store_u16_le(&b, a2, p0);
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   nir_push_else(&b, NULL);
   nir_push_if(&b, nir_ult(&b, x, width));
   nir_def *color = i2b_txf(&b, src, nir_iadd(&b, origin, xy), layer, is_array);
   nir_def *rg_xy = nir_trim_vector(&b, color, 2);
   /* 11: R16G16_SFLOAT (4B), 13: R16G16_UNORM (4B), 14: X8_D24_UNORM_PACK32 (4B) */
   nir_push_if(&b, nir_ior(&b, nir_ior(&b, nir_ieq_imm(&b, mode, 11U),
                                           nir_ieq_imm(&b, mode, 13U)),
                           nir_ieq_imm(&b, mode, 14U)));
   nir_def *a4 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                     nir_var_mem_global,
                                     nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 2)));
   nir_def *d24_u = nir_f2i32_rtne(
      &b, nir_fmul_imm(&b, nir_fsat(&b, nir_channel(&b, color, 0)), 16777215.0f));
   nir_def *p4 = nir_bcsel(&b, nir_ieq_imm(&b, mode, 11U),
                           nir_pack_half_2x16(&b, rg_xy),
                           nir_bcsel(&b, nir_ieq_imm(&b, mode, 13U),
                                     nir_pack_unorm_2x16(&b, rg_xy),
                                     d24_u));
   store_u32_le(&b, a4, p4, aligned4);
   nir_push_else(&b, NULL);
   /* 12: R32G32_SFLOAT (8B) */
   nir_def *a8 = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                     nir_var_mem_global,
                                     nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 3)));
   store_uvec2_le(&b, a8, rg_xy, flags);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* Fullscreen/sub-rect VS for layered FBCDC transfers and stencil bit-plane
 * draws driven via firstInstance/gl_InstanceIndex (no per-bit push constants).
 */
static nir_shader *build_fbcdc_xfer_vs(bool layered, bool pass_stencil_bit)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, NULL,
      layered ? (pass_stencil_bit ? "pvr_fbcdc_layered_stencil_vs"
                                  : "pvr_fbcdc_layered_vs")
              : "pvr_fbcdc_stencil_vs");
   nir_def *dst_ndc = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0), .range = 16);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *cx = nir_u2f32(&b, nir_iand_imm(&b, vid, 1U));
   nir_def *cy = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, vid, 1U), 1U));
   nir_def *px = nir_ffma(&b, cx, nir_channel(&b, dst_ndc, 2),
                          nir_channel(&b, dst_ndc, 0));
   nir_def *py = nir_ffma(&b, cy, nir_channel(&b, dst_ndc, 3),
                          nir_channel(&b, dst_ndc, 1));
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos,
                 nir_vec4(&b, px, py, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);

   nir_def *iid = nir_load_instance_id(&b);
   if (layered) {
      nir_variable *layer_out = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_int_type(), "gl_Layer");
      layer_out->data.location = VARYING_SLOT_LAYER;
      nir_store_var(&b, layer_out,
                    pass_stencil_bit ? nir_iand_imm(&b, iid, 0xffU) : iid, 1);
   }
   if (pass_stencil_bit) {
      nir_variable *bit_out = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_uint_type(), "vStencilBit");
      bit_out->data.location = VARYING_SLOT_VAR0;
      bit_out->data.interpolation = INTERP_MODE_FLAT;
      nir_store_var(&b, bit_out,
                    layered ? nir_ushr_imm(&b, iid, 8U) : iid, 1);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_def *b2i_apply_layer_offset(nir_builder *b, nir_def *src_va, bool layered)
{
   if (!layered)
      return src_va;
   nir_def *layer_pitch =
      nir_load_push_constant(b, 1, 32, nir_imm_int(b, 68), .range = 72);
   nir_def *layer = nir_load_layer_id(b);
   return nir_build_addr_iadd(b, src_va, nir_address_format_2x32bit_global,
                              nir_var_mem_global, nir_imul(b, layer, layer_pitch));
}

static nir_shader *build_fbcdc_b2i_fs(bool layered)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  layered ? "pvr_fbcdc_b2i_arr"
                                                          : "pvr_fbcdc_b2i");
   nir_def *src_va = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 32), .range = 72);
   nir_def *pitch = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 40), .range = 72);
   nir_def *dst_x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 44), .range = 72);
   nir_def *dst_y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 48), .range = 72);
   nir_def *mode = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 52), .range = 72);
   nir_def *flags = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 56), .range = 72);
   nir_def *width = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 60), .range = 72);
   nir_def *height = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 64), .range = 72);
   src_va = b2i_apply_layer_offset(&b, src_va, layered);

   nir_def *frag = nir_f2u32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *fx = nir_channel(&b, frag, 0);
   nir_def *fy = nir_channel(&b, frag, 1);
   nir_def *x = nir_isub(&b, fx, dst_x0);
   nir_def *y = nir_isub(&b, fy, dst_y0);

   nir_variable *out_var = nir_local_variable_create(b.impl, glsl_vec4_type(), "rgba");
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *one = nir_imm_float(&b, 1.0f);
   nir_store_var(&b, out_var, nir_vec4(&b, zero, zero, zero, one), 0xf);

   /* Guard 2x2 helper invocations outside the scissored sub-rect so odd
    * dst_x0/dst_y0 or right/bottom edges cannot underflow/overflow src_va.
    */
   nir_def *in_x = nir_iand(&b, nir_uge(&b, fx, dst_x0), nir_ult(&b, x, width));
   nir_def *in_y = nir_iand(&b, nir_uge(&b, fy, dst_y0), nir_ult(&b, y, height));
   nir_push_if(&b, nir_iand(&b, in_x, in_y));

   nir_def *row_off = nir_imul(&b, y, pitch);
   nir_def *aligned4 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1U), 0U);

   /* 2: RGBA16_SFLOAT (8B) */
   nir_push_if(&b, nir_ieq_imm(&b, mode, 2U));
   nir_def *a8 = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                     nir_var_mem_global,
                                     nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 3)));
   nir_def *v8 = load_uvec2_le(&b, a8, flags);
   nir_def *h0 = nir_unpack_half_2x16(&b, nir_channel(&b, v8, 0));
   nir_def *h1 = nir_unpack_half_2x16(&b, nir_channel(&b, v8, 1));
   nir_store_var(&b, out_var,
                 nir_vec4(&b, nir_channel(&b, h0, 0), nir_channel(&b, h0, 1),
                          nir_channel(&b, h1, 0), nir_channel(&b, h1, 1)),
                 0xf);
   nir_push_else(&b, NULL);
   /* 6: RGBA32_SFLOAT (16B) */
   nir_push_if(&b, nir_ieq_imm(&b, mode, 6U));
   nir_def *a16 = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                      nir_var_mem_global,
                                      nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 4)));
   nir_store_var(&b, out_var, load_uvec4_le(&b, a16, flags), 0xf);
   nir_push_else(&b, NULL);
   /* 0: RGBA8, 1: BGRA8, 3: B10G11R11, 4: A2B10G10R10, 5: R32_SFLOAT (4B) */
   nir_def *a4 = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                     nir_var_mem_global,
                                     nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 2)));
   nir_def *u0 = load_u32_le(&b, a4, aligned4);
   nir_push_if(&b, nir_ule_imm(&b, mode, 1U));
   nir_def *rgba = nir_unpack_unorm_4x8(&b, u0);
   unsigned bgra_swiz[4] = { 2, 1, 0, 3 };
   nir_store_var(&b, out_var,
                 nir_bcsel(&b, nir_ieq_imm(&b, mode, 1U),
                           nir_swizzle(&b, rgba, bgra_swiz, 4), rgba),
                 0xf);
   nir_push_else(&b, NULL);
   nir_push_if(&b, nir_ieq_imm(&b, mode, 3U));
   nir_def *r11 = nir_channel(&b, nir_unpack_half_2x16(&b, nir_ishl_imm(&b, nir_iand_imm(&b, u0, 0x7ffU), 4)), 0);
   nir_def *g11 = nir_channel(&b, nir_unpack_half_2x16(&b, nir_ishl_imm(&b, nir_iand_imm(&b, nir_ushr_imm(&b, u0, 11), 0x7ffU), 4)), 0);
   nir_def *b10 = nir_channel(&b, nir_unpack_half_2x16(&b, nir_ishl_imm(&b, nir_iand_imm(&b, nir_ushr_imm(&b, u0, 22), 0x3ffU), 5)), 0);
   nir_store_var(&b, out_var, nir_vec4(&b, r11, g11, b10, one), 0xf);
   nir_push_else(&b, NULL);
   nir_push_if(&b, nir_ieq_imm(&b, mode, 4U));
   nir_def *inv1023 = nir_imm_float(&b, 1.0f / 1023.0f);
   nir_def *inv3 = nir_imm_float(&b, 1.0f / 3.0f);
   nir_def *r10 = nir_fmul(&b, nir_u2f32(&b, nir_iand_imm(&b, u0, 0x3ffU)), inv1023);
   nir_def *g10 = nir_fmul(&b, nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, u0, 10), 0x3ffU)), inv1023);
   nir_def *b10n = nir_fmul(&b, nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, u0, 20), 0x3ffU)), inv1023);
   nir_def *a2 = nir_fmul(&b, nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, u0, 30), 0x3U)), inv3);
   nir_store_var(&b, out_var, nir_vec4(&b, r10, g10, b10n, a2), 0xf);
   nir_push_else(&b, NULL);
   nir_store_var(&b, out_var, nir_vec4(&b, u0, zero, zero, one), 0xf);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "outColor");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_load_var(&b, out_var), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *build_fbcdc_extra_b2i_fs(bool layered)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  layered ? "pvr_fbcdc_extra_b2i_arr"
                                                          : "pvr_fbcdc_extra_b2i");
   nir_def *src_va = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 32), .range = 72);
   nir_def *pitch = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 40), .range = 72);
   nir_def *dst_x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 44), .range = 72);
   nir_def *dst_y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 48), .range = 72);
   nir_def *mode = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 52), .range = 72);
   nir_def *flags = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 56), .range = 72);
   nir_def *width = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 60), .range = 72);
   nir_def *height = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 64), .range = 72);
   src_va = b2i_apply_layer_offset(&b, src_va, layered);

   nir_def *frag = nir_f2u32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *fx = nir_channel(&b, frag, 0);
   nir_def *fy = nir_channel(&b, frag, 1);
   nir_def *x = nir_isub(&b, fx, dst_x0);
   nir_def *y = nir_isub(&b, fy, dst_y0);

   nir_variable *out_var = nir_local_variable_create(b.impl, glsl_vec4_type(), "rgba");
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *one = nir_imm_float(&b, 1.0f);
   nir_store_var(&b, out_var, nir_vec4(&b, zero, zero, zero, one), 0xf);

   /* Guard 2x2 helper invocations outside the scissored sub-rect so odd
    * dst_x0/dst_y0 or right/bottom edges cannot underflow/overflow src_va.
    */
   nir_def *in_x = nir_iand(&b, nir_uge(&b, fx, dst_x0), nir_ult(&b, x, width));
   nir_def *in_y = nir_iand(&b, nir_uge(&b, fy, dst_y0), nir_ult(&b, y, height));
   nir_push_if(&b, nir_iand(&b, in_x, in_y));

   nir_def *row_off = nir_imul(&b, y, pitch);
   nir_def *aligned4 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1U), 0U);

   /* 7: R8_UNORM (1B) */
   nir_push_if(&b, nir_ieq_imm(&b, mode, 7U));
   nir_variable *b0_var = nir_local_variable_create(b.impl, glsl_uint_type(), "b0");
   nir_def *x4 = nir_iand_imm(&b, x, ~3U);
   nir_push_if(&b, nir_iand(&b, aligned4, nir_ult(&b, nir_iadd_imm(&b, x4, 3), width)));
   nir_def *a7w = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                      nir_var_mem_global, nir_iadd(&b, row_off, x4));
   nir_def *w7 = nir_load_global_2x32(&b, 1, 32, a7w, .align_mul = 4);
   nir_store_var(&b, b0_var, nir_ushr(&b, w7, nir_ishl_imm(&b, nir_iand_imm(&b, x, 3U), 3)), 1);
   nir_push_else(&b, NULL);
   nir_def *a7 = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                     nir_var_mem_global, nir_iadd(&b, row_off, x));
   nir_store_var(&b, b0_var, nir_u2u32(&b, nir_load_global_2x32(&b, 1, 8, a7, .align_mul = 1)), 1);
   nir_pop_if(&b, NULL);
   nir_store_var(&b, out_var, nir_unpack_unorm_4x8(&b, nir_load_var(&b, b0_var)), 0xf);
   nir_push_else(&b, NULL);
   /* 8: R8G8_UNORM (2B), 9: R16_UNORM (2B), 10: R16_SFLOAT (2B) */
   nir_push_if(&b, nir_ule_imm(&b, mode, 10U));
   nir_variable *u2_var = nir_local_variable_create(b.impl, glsl_uint_type(), "u2");
   nir_def *pair_ok = nir_ior(&b, nir_ult(&b, nir_iadd_imm(&b, x, 1), width),
                              nir_ine_imm(&b, nir_iand_imm(&b, x, 1U), 0U));
   nir_push_if(&b, nir_iand(&b, aligned4, pair_ok));
   nir_def *x2 = nir_iand_imm(&b, x, ~1U);
   nir_def *a2w = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                      nir_var_mem_global,
                                      nir_iadd(&b, row_off, nir_ishl_imm(&b, x2, 1)));
   nir_def *w2 = nir_load_global_2x32(&b, 1, 32, a2w, .align_mul = 4);
   nir_store_var(&b, u2_var, nir_ushr(&b, w2, nir_ishl_imm(&b, nir_iand_imm(&b, x, 1U), 4)), 1);
   nir_push_else(&b, NULL);
   nir_def *a2 = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                     nir_var_mem_global,
                                     nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 1)));
   nir_store_var(&b, u2_var, load_u16_le(&b, a2), 1);
   nir_pop_if(&b, NULL);
   nir_def *u2 = nir_load_var(&b, u2_var);
   nir_def *c8 = nir_unpack_unorm_4x8(&b, u2);
   nir_def *u9 = nir_unpack_unorm_2x16(&b, u2);
   nir_def *u10 = nir_unpack_half_2x16(&b, u2);
   nir_def *c9 = nir_vec4(&b, nir_channel(&b, u9, 0), zero, zero, one);
   nir_def *c10 = nir_vec4(&b, nir_channel(&b, u10, 0), zero, zero, one);
   nir_store_var(&b, out_var,
                 nir_bcsel(&b, nir_ieq_imm(&b, mode, 8U), c8,
                           nir_bcsel(&b, nir_ieq_imm(&b, mode, 9U), c9, c10)),
                 0xf);
   nir_push_else(&b, NULL);
   /* 11: R16G16_SFLOAT (4B), 13: R16G16_UNORM (4B) */
   nir_push_if(&b, nir_ior(&b, nir_ieq_imm(&b, mode, 11U),
                           nir_ieq_imm(&b, mode, 13U)));
   nir_def *a4 = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                     nir_var_mem_global,
                                     nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 2)));
   nir_def *u4 = load_u32_le(&b, a4, aligned4);
   nir_def *rg = nir_bcsel(&b, nir_ieq_imm(&b, mode, 11U),
                           nir_unpack_half_2x16(&b, u4),
                           nir_unpack_unorm_2x16(&b, u4));
   nir_store_var(&b, out_var,
                 nir_vec4(&b, nir_channel(&b, rg, 0), nir_channel(&b, rg, 1),
                          zero, one),
                 0xf);
   nir_push_else(&b, NULL);
   /* 12: R32G32_SFLOAT (8B) */
   nir_def *a8 = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                     nir_var_mem_global,
                                     nir_iadd(&b, row_off, nir_ishl_imm(&b, x, 3)));
   nir_def *v8 = load_uvec2_le(&b, a8, flags);
   nir_def *lo = nir_channel(&b, v8, 0);
   nir_def *hi = nir_channel(&b, v8, 1);
   nir_store_var(&b, out_var, nir_vec4(&b, lo, hi, zero, one), 0xf);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "outColor");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_load_var(&b, out_var), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* Reduce a 32-bit value to the bits that a channel has. PBE stores expect
 * integers in the range of the format, extended by its sign.
 */
static nir_def *fbcdc_int_channel(nir_builder *b,
                                  const struct util_format_description *desc,
                                  unsigned channel,
                                  nir_def *val)
{
   const unsigned bits = desc->channel[channel].size;
   if (bits == 32U)
      return val;
   if (desc->channel[channel].type == UTIL_FORMAT_TYPE_SIGNED)
      return nir_ishr_imm(b, nir_ishl_imm(b, val, 32U - bits), 32U - bits);
   return nir_iand_imm(b, val, BITFIELD_MASK(bits));
}

static const struct glsl_type *fbcdc_int_vec4_type(VkFormat fmt)
{
   return glsl_vector_type(vk_format_is_sint(fmt) ? GLSL_TYPE_INT : GLSL_TYPE_UINT,
                           4U);
}

static nir_def *fbcdc_int_txf_arr(nir_builder *b, VkFormat fmt,
                                  nir_def *coord, bool is_array)
{
   nir_variable *tex = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, is_array,
                        vk_format_is_sint(fmt) ? GLSL_TYPE_INT : GLSL_TYPE_UINT),
      "image");
   tex->data.binding = 0;
   tex->data.descriptor_set = 0;
   return nir_txf(b, coord, .texture_deref = nir_build_deref_var(b, tex),
                  .lod = nir_imm_int(b, 0));
}

static nir_def *fbcdc_texel_addr(nir_builder *b, nir_def *base, nir_def *pitch,
                                 nir_def *x, nir_def *y, unsigned bytes)
{
   nir_def *off = nir_iadd(b, nir_imul(b, y, pitch), nir_imul_imm(b, x, bytes));
   return nir_build_addr_iadd(b, base, nir_address_format_2x32bit_global,
                              nir_var_mem_global, off);
}

/* The sign of the view makes no difference here. */
static nir_shader *build_fbcdc_int_i2b_cs(VkFormat view_fmt, bool is_array)
{
   const struct util_format_description *desc = vk_format_description(view_fmt);
   const unsigned bytes = desc->block.bits / 8U;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  is_array ? "pvr_fbcdc_int_i2b_arr"
                                                           : "pvr_fbcdc_int_i2b");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *dst = i2b_load(&b, offsetof(struct fbcdc_i2b_constants, dst_va), 2);
   nir_def *pitch =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, dst_row_pitch), 1);
   nir_def *width =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, width), 1);
   nir_def *height =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, height), 1);
   nir_def *origin =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, src_x0), 2);
   nir_def *flags =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, flags), 1);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *xy = nir_trim_vector(&b, gid, 2);
   nir_def *x = nir_channel(&b, xy, 0);
   nir_def *y = nir_channel(&b, xy, 1);
   nir_def *layer = nir_channel(&b, gid, 2);
   dst = i2b_apply_layer_offset(&b, dst, layer, is_array);

   nir_push_if(&b, nir_iand(&b, nir_ult(&b, x, width), nir_ult(&b, y, height)));
   nir_def *coord2d = nir_iadd(&b, origin, xy);
   nir_def *coord = is_array
      ? nir_vec3(&b, nir_channel(&b, coord2d, 0), nir_channel(&b, coord2d, 1), layer)
      : coord2d;
   nir_def *color = fbcdc_int_txf_arr(&b, view_fmt, coord, is_array);
   nir_def *words[4] = { NULL };
   for (unsigned c = 0U; c < desc->nr_channels; c++) {
      const unsigned bits = desc->channel[c].size;
      const unsigned shift = desc->channel[c].shift;
      nir_def *val = nir_channel(&b, color, c);
      if (bits < 32U)
         val = nir_ishl_imm(&b, nir_iand_imm(&b, val, BITFIELD_MASK(bits)),
                            shift % 32U);
      nir_def **word = &words[shift / 32U];
      *word = *word ? nir_ior(&b, *word, val) : val;
   }

   nir_def *addr = fbcdc_texel_addr(&b, dst, pitch, x, y, bytes);
   if (bytes == 1U) {
      nir_store_global_2x32(&b, nir_u2u8(&b, words[0]), addr,
                            .write_mask = 0x1, .align_mul = 1);
   } else if (bytes == 2U) {
      store_u16_le(&b, addr, words[0]);
   } else if (bytes == 8U) {
      store_uvec2_le(&b, addr, nir_vec2(&b, words[0], words[1]), flags);
   } else if (bytes == 16U) {
      store_uvec4_le(&b, addr, nir_vec(&b, words, 4), flags);
   } else {
      nir_def *aligned4 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1U), 0U);
      for (unsigned i = 0U; i < bytes / 4U; i++) {
         store_u32_le(&b,
                      nir_build_addr_iadd(&b, addr, nir_address_format_2x32bit_global,
                                          nir_var_mem_global, nir_imm_int(&b, i * 4U)),
                      words[i], aligned4);
      }
   }
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *build_fbcdc_int_b2i_fs(VkFormat view_fmt, bool layered)
{
   const struct util_format_description *desc = vk_format_description(view_fmt);
   const unsigned bytes = desc->block.bits / 8U;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  layered ? "pvr_fbcdc_int_b2i_arr"
                                                          : "pvr_fbcdc_int_b2i");
   nir_def *src_va = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 32), .range = 72);
   nir_def *pitch = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 40), .range = 72);
   nir_def *dst_x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 44), .range = 72);
   nir_def *dst_y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 48), .range = 72);
   nir_def *flags = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 56), .range = 72);
   nir_def *width = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 60), .range = 72);
   nir_def *height = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 64), .range = 72);
   src_va = b2i_apply_layer_offset(&b, src_va, layered);

   nir_def *frag = nir_f2u32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *fx = nir_channel(&b, frag, 0);
   nir_def *fy = nir_channel(&b, frag, 1);
   nir_def *x = nir_isub(&b, fx, dst_x0);
   nir_def *y = nir_isub(&b, fy, dst_y0);

   const struct glsl_type *type = fbcdc_int_vec4_type(view_fmt);
   nir_variable *color = nir_local_variable_create(b.impl, type, "color");
   nir_store_var(&b, color, nir_imm_ivec4(&b, 0, 0, 0, 0), 0xf);

   /* Helper invocations can be outside of the buffer, see build_fbcdc_b2i_fs(). */
   nir_def *in_x = nir_iand(&b, nir_uge(&b, fx, dst_x0), nir_ult(&b, x, width));
   nir_def *in_y = nir_iand(&b, nir_uge(&b, fy, dst_y0), nir_ult(&b, y, height));
   nir_push_if(&b, nir_iand(&b, in_x, in_y));
   nir_def *addr = fbcdc_texel_addr(&b, src_va, pitch, x, y, bytes);
   nir_def *words[4] = { NULL };
   if (bytes == 1U) {
      words[0] = nir_u2u32(&b, nir_load_global_2x32(&b, 1, 8, addr, .align_mul = 1));
   } else if (bytes == 2U) {
      words[0] = load_u16_le(&b, addr);
   } else if (bytes == 8U) {
      nir_def *v = load_uvec2_le(&b, addr, flags);
      words[0] = nir_channel(&b, v, 0);
      words[1] = nir_channel(&b, v, 1);
   } else if (bytes == 16U) {
      nir_def *v = load_uvec4_le(&b, addr, flags);
      for (unsigned i = 0U; i < 4U; i++)
         words[i] = nir_channel(&b, v, i);
   } else {
      nir_def *aligned4 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1U), 0U);
      for (unsigned i = 0U; i < bytes / 4U; i++) {
         words[i] = load_u32_le(
            &b,
            nir_build_addr_iadd(&b, addr, nir_address_format_2x32bit_global,
                                nir_var_mem_global, nir_imm_int(&b, i * 4U)),
            aligned4);
      }
   }
   nir_def *chans[4];
   for (unsigned c = 0U; c < 4U; c++) {
      if (c >= desc->nr_channels) {
         chans[c] = nir_imm_int(&b, 0);
         continue;
      }
      const unsigned shift = desc->channel[c].shift;
      chans[c] = fbcdc_int_channel(
         &b, desc, c, nir_ushr_imm(&b, words[shift / 32U], shift % 32U));
   }
   nir_store_var(&b, color, nir_vec(&b, chans, 4), 0xf);
   nir_pop_if(&b, NULL);

   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, type, "outColor");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_load_var(&b, color), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* The source has the same channel layout, but possibly not the same sign. */
static nir_shader *build_fbcdc_int_i2i_fs(VkFormat dst_fmt, bool layered)
{
   const struct util_format_description *desc = vk_format_description(dst_fmt);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  layered ? "pvr_fbcdc_int_i2i_arr"
                                                          : "pvr_fbcdc_int_i2i");
   nir_def *off = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 32), .range = 44);
   nir_def *frag = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *coord2d = nir_iadd(&b, frag, off);
   nir_def *coord = layered
      ? nir_vec3(&b, nir_channel(&b, coord2d, 0), nir_channel(&b, coord2d, 1),
                 nir_load_layer_id(&b))
      : coord2d;
   nir_def *color = fbcdc_int_txf_arr(&b, dst_fmt, coord, layered);
   nir_def *chans[4];
   for (unsigned c = 0U; c < 4U; c++) {
      chans[c] = c < desc->nr_channels
                    ? fbcdc_int_channel(&b, desc, c, nir_channel(&b, color, c))
                    : nir_imm_int(&b, 0);
   }
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           fbcdc_int_vec4_type(dst_fmt), "outColor");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_vec(&b, chans, 4), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *build_fbcdc_color_i2i_array_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  "pvr_fbcdc_i2i_arr");
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, true, GLSL_TYPE_FLOAT),
      "srcTex");
   tex->data.binding = 0;
   tex->data.descriptor_set = 0;
   nir_def *off = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 32), .range = 44);
   nir_def *swiz_mode =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 40), .range = 44);
   nir_def *frag = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *coord2d = nir_iadd(&b, frag, off);
   nir_def *coord = nir_vec3(&b, nir_channel(&b, coord2d, 0),
                             nir_channel(&b, coord2d, 1), nir_load_layer_id(&b));
   nir_def *c = nir_txf(&b, coord, .texture_deref = nir_build_deref_var(&b, tex),
                        .lod = nir_imm_int(&b, 0));
   const unsigned bgra_swiz[4] = { 2, 1, 0, 3 };
   nir_def *res = nir_bcsel(&b, nir_ieq_imm(&b, swiz_mode, 1U),
                            nir_swizzle(&b, c, bgra_swiz, 4), c);
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "outColor");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, res, 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *build_fbcdc_stencil_i2b_cs(bool is_array)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  is_array ? "pvr_fbcdc_stencil_i2b_arr"
                                                           : "pvr_fbcdc_stencil_i2b");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, is_array, GLSL_TYPE_UINT),
      "image");
   tex->data.binding = 0;
   tex->data.descriptor_set = 0;
   nir_deref_instr *src = nir_build_deref_var(&b, tex);
   nir_def *dst = i2b_load(&b, offsetof(struct fbcdc_i2b_constants, dst_va), 2);
   nir_def *pitch =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, dst_row_pitch), 1);
   nir_def *width =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, width), 1);
   nir_def *height =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, height), 1);
   nir_def *origin =
      i2b_load(&b, offsetof(struct fbcdc_i2b_constants, src_x0), 2);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *xy = nir_trim_vector(&b, gid, 2);
   nir_def *x = nir_channel(&b, xy, 0);
   nir_def *y = nir_channel(&b, xy, 1);
   nir_def *layer = nir_channel(&b, gid, 2);
   dst = i2b_apply_layer_offset(&b, dst, layer, is_array);

   nir_push_if(&b, nir_iand(&b, nir_ult(&b, x, width), nir_ult(&b, y, height)));
   nir_def *coord = nir_iadd(&b, origin, xy);
   nir_def *val = nir_channel(&b, i2b_txf(&b, src, coord, layer, is_array), 0);
   nir_def *off = nir_iadd(&b, nir_imul(&b, y, pitch), x);
   nir_def *addr = nir_build_addr_iadd(&b, dst, nir_address_format_2x32bit_global,
                                       nir_var_mem_global, off);
   nir_store_global_2x32(&b, nir_u2u8(&b, val), addr,
                         .write_mask = 0x1, .align_mul = 1);
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static bool pvr_volcanic_ensure_fbcdc_i2b(struct pvr_device *device,
                                          bool wide,
                                          bool extra,
                                          bool bgra,
                                          bool stencil,
                                          VkFormat int_view_fmt,
                                          bool is_array)
{
   const bool is_int = int_view_fmt != VK_FORMAT_UNDEFINED;
   uint32_t int_mode = PVR_VOLCANIC_FBCDC_INT_MODE_BASE;
   if (is_int)
      pvr_volcanic_fbcdc_int_view(int_view_fmt, NULL, &int_mode);
   const bool nir = wide || extra || stencil || is_int || is_array;
   VkPipeline *pipe = is_array
      ? (is_int ? &device->volcanic.fbcdc_int_i2b_array_pipes
                     [int_mode - PVR_VOLCANIC_FBCDC_INT_MODE_BASE]
         : stencil ? &device->volcanic.fbcdc_stencil_i2b_array_pipe
         : (extra ? &device->volcanic.fbcdc_extra_i2b_array_pipe
                  : (wide ? (bgra ? &device->volcanic.fbcdc_bgra8_i2b_array_pipe
                                  : &device->volcanic.fbcdc_rgba8_i2b_array_pipe)
                          : &device->volcanic.fbcdc_i2b_array_pipe)))
      : (is_int ? &device->volcanic.fbcdc_int_i2b_pipes
                     [int_mode - PVR_VOLCANIC_FBCDC_INT_MODE_BASE]
         : stencil ? &device->volcanic.fbcdc_stencil_i2b_pipe
         : (extra ? &device->volcanic.fbcdc_extra_i2b_pipe
                  : (wide ? (bgra ? &device->volcanic.fbcdc_bgra8_i2b_pipe
                                  : &device->volcanic.fbcdc_rgba8_i2b_pipe)
                          : &device->volcanic.fbcdc_i2b_pipe)));
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (*pipe != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return true;
   }

   VkDevice dev_h = pvr_device_to_handle(device);
   const VkDescriptorSetLayoutBinding bind = {
      .binding = 0U,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1U,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1U,
      .pBindings = &bind,
   };
   if (!device->volcanic.fbcdc_i2b_dsl &&
       pvr_CreateDescriptorSetLayout(
          dev_h, &dsl_ci, NULL, &device->volcanic.fbcdc_i2b_dsl) != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0U,
      .size = sizeof(struct fbcdc_i2b_constants),
   };
   const VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1U,
      .pSetLayouts = &device->volcanic.fbcdc_i2b_dsl,
      .pushConstantRangeCount = 1U,
      .pPushConstantRanges = &pc_range,
   };
   if (!device->volcanic.fbcdc_i2b_pl &&
       vk_common_CreatePipelineLayout(
          dev_h, &pl_ci, NULL, &device->volcanic.fbcdc_i2b_pl) != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   const VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod = 0.0f,
   };
   if (!device->volcanic.fbcdc_i2b_sampler &&
       PVR_PER_ARCH(CreateSampler)(
          dev_h, &sci, NULL, &device->volcanic.fbcdc_i2b_sampler) != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   const VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(pvr_volcanic_fbcdc_i2b_cs_spv),
      .pCode = pvr_volcanic_fbcdc_i2b_cs_spv,
   };
   if (!nir && !device->volcanic.fbcdc_i2b_cs &&
       vk_common_CreateShaderModule(
          dev_h, &smci, NULL, &device->volcanic.fbcdc_i2b_cs) != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   const VkPipelineShaderStageNirCreateInfoMESA stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = is_int    ? build_fbcdc_int_i2b_cs(int_view_fmt, is_array)
             : stencil ? build_fbcdc_stencil_i2b_cs(is_array)
             : (extra ? build_fbcdc_extra_i2b_cs(is_array)
                      : (wide ? build_rgba8_i2b_cs(bgra, is_array)
                              : (is_array ? build_fbcdc_generic_i2b_array_cs()
                                          : NULL))),
   };
   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = nir ? &stage : NULL,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = nir ? VK_NULL_HANDLE : device->volcanic.fbcdc_i2b_cs,
         .pName = "main",
      },
      .layout = device->volcanic.fbcdc_i2b_pl,
   };
   VkResult res = PVR_PER_ARCH(CreateComputePipelines)(
      dev_h, VK_NULL_HANDLE, 1U, &cpci, NULL, pipe);
   ralloc_free(stage.nir);
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return res == VK_SUCCESS;
}

static nir_shader *build_fbcdc_depth_b2i_fs(VkFormat fmt, bool layered)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  layered ? "pvr_fbcdc_depth_b2i_arr"
                                                          : "pvr_fbcdc_depth_b2i");
   b.shader->info.internal = false;
   nir_def *src_va = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 32), .range = 72);
   nir_def *pitch = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 40), .range = 72);
   nir_def *dst_x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 44), .range = 72);
   nir_def *dst_y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 48), .range = 72);
   nir_def *flags = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 56), .range = 72);
   nir_def *width = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 60), .range = 72);
   nir_def *height = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 64), .range = 72);
   src_va = b2i_apply_layer_offset(&b, src_va, layered);

   nir_def *frag = nir_f2u32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *fx = nir_channel(&b, frag, 0);
   nir_def *fy = nir_channel(&b, frag, 1);
   nir_def *x = nir_isub(&b, fx, dst_x0);
   nir_def *y = nir_isub(&b, fy, dst_y0);

   nir_variable *out_var = nir_local_variable_create(b.impl, glsl_float_type(), "d");
   nir_store_var(&b, out_var, nir_imm_float(&b, 0.0f), 1);

   nir_def *in_x = nir_iand(&b, nir_uge(&b, fx, dst_x0), nir_ult(&b, x, width));
   nir_def *in_y = nir_iand(&b, nir_uge(&b, fy, dst_y0), nir_ult(&b, y, height));
   nir_push_if(&b, nir_iand(&b, in_x, in_y));
   nir_def *d_val;
   if (fmt == VK_FORMAT_D16_UNORM) {
      nir_def *off = nir_iadd(&b, nir_imul(&b, y, pitch), nir_ishl_imm(&b, x, 1));
      nir_def *addr = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                          nir_var_mem_global, off);
      nir_def *u2 = load_u16_le(&b, addr);
      d_val = nir_channel(&b, nir_unpack_unorm_2x16(&b, u2), 0);
   } else if (fmt == VK_FORMAT_X8_D24_UNORM_PACK32 ||
              fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
      nir_def *aligned4 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1U), 0U);
      nir_def *off = nir_iadd(&b, nir_imul(&b, y, pitch), nir_ishl_imm(&b, x, 2));
      nir_def *addr = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                          nir_var_mem_global, off);
      nir_def *u24 = nir_iand_imm(&b, load_u32_le(&b, addr, aligned4), 0x00ffffffU);
      nir_def *uf = nir_u2f32(&b, u24);
      /* Exact division-free u24/(2^24-1) roundtrip (pco sets lower_fdiv). */
      d_val = nir_ffma(&b, uf, nir_imm_float(&b, 0x1p-48f),
                       nir_fmul_imm(&b, uf, 0x1p-24f));
   } else {
      nir_def *aligned4 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1U), 0U);
      nir_def *off = nir_iadd(&b, nir_imul(&b, y, pitch), nir_ishl_imm(&b, x, 2));
      nir_def *addr = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                          nir_var_mem_global, off);
      d_val = load_u32_le(&b, addr, aligned4);
   }
   nir_store_var(&b, out_var, d_val, 1);
   nir_pop_if(&b, NULL);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_float_type(), "depth");
   out->data.location = FRAG_RESULT_DEPTH;
   nir_store_var(&b, out, nir_load_var(&b, out_var), 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *build_fbcdc_stencil_b2i_fs(bool layered)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  layered ? "pvr_fbcdc_stencil_b2i_arr"
                                                          : "pvr_fbcdc_stencil_b2i");
   /* Discard/demote needs the normal fragment ISP feedback lowering. */
   b.shader->info.internal = false;
   nir_def *src_va = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 32), .range = 72);
   nir_def *pitch = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 40), .range = 72);
   nir_def *dst_x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 44), .range = 72);
   nir_def *dst_y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 48), .range = 72);
   nir_def *width = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 60), .range = 72);
   nir_def *height = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 64), .range = 72);
   src_va = b2i_apply_layer_offset(&b, src_va, layered);

   nir_variable *bit_in = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_uint_type(), "vStencilBit");
   bit_in->data.location = VARYING_SLOT_VAR0;
   bit_in->data.interpolation = INTERP_MODE_FLAT;
   nir_def *bit = nir_load_var(&b, bit_in);

   nir_def *frag = nir_f2u32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *fx = nir_channel(&b, frag, 0);
   nir_def *fy = nir_channel(&b, frag, 1);
   nir_def *x = nir_isub(&b, fx, dst_x0);
   nir_def *y = nir_isub(&b, fy, dst_y0);

   nir_def *in_x = nir_iand(&b, nir_uge(&b, fx, dst_x0), nir_ult(&b, x, width));
   nir_def *in_y = nir_iand(&b, nir_uge(&b, fy, dst_y0), nir_ult(&b, y, height));
   nir_variable *keep = nir_local_variable_create(b.impl, glsl_bool_type(), "keep");
   nir_store_var(&b, keep, nir_imm_false(&b), 1);

   nir_push_if(&b, nir_iand(&b, in_x, in_y));
   nir_push_if(&b, nir_ieq_imm(&b, bit, 0U));
   nir_store_var(&b, keep, nir_imm_true(&b), 1);
   nir_push_else(&b, NULL);
   nir_def *off = nir_iadd(&b, nir_imul(&b, y, pitch), x);
   nir_def *addr = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                       nir_var_mem_global, off);
   nir_def *s = nir_u2u32(&b, nir_load_global_2x32(&b, 1, 8, addr, .align_mul = 1));
   nir_store_var(&b, keep, nir_ine_imm(&b, nir_iand(&b, s, bit), 0U), 1);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   nir_demote_if(&b, nir_inot(&b, nir_load_var(&b, keep)));
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *build_fbcdc_d32_i2i_fs(bool layered)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  layered ? "pvr_fbcdc_d32_i2i_arr"
                                                          : "pvr_fbcdc_d32_i2i");
   b.shader->info.internal = false;
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, layered, GLSL_TYPE_FLOAT),
      "srcTex");
   tex->data.binding = 0;
   tex->data.descriptor_set = 0;
   nir_def *off = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 32), .range = 44);
   nir_def *frag = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *coord2d = nir_iadd(&b, frag, off);
   nir_def *coord = layered
      ? nir_vec3(&b, nir_channel(&b, coord2d, 0), nir_channel(&b, coord2d, 1),
                 nir_load_layer_id(&b))
      : coord2d;
   nir_def *c = nir_txf(&b, coord, .texture_deref = nir_build_deref_var(&b, tex),
                        .lod = nir_imm_int(&b, 0));
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_float_type(), "depth");
   out->data.location = FRAG_RESULT_DEPTH;
   nir_store_var(&b, out, nir_channel(&b, c, 0), 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *build_fbcdc_stencil_i2i_fs(bool layered)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL,
                                                  layered ? "pvr_fbcdc_stencil_i2i_arr"
                                                          : "pvr_fbcdc_stencil_i2i");
   /* Discard/demote needs the normal fragment ISP feedback lowering. */
   b.shader->info.internal = false;
   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, layered, GLSL_TYPE_UINT),
      "srcTex");
   tex->data.binding = 0;
   tex->data.descriptor_set = 0;
   nir_def *off = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 32), .range = 44);
   nir_variable *bit_in = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_uint_type(), "vStencilBit");
   bit_in->data.location = VARYING_SLOT_VAR0;
   bit_in->data.interpolation = INTERP_MODE_FLAT;
   nir_def *bit = nir_load_var(&b, bit_in);
   nir_def *frag = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *coord2d = nir_iadd(&b, frag, off);
   nir_def *coord = layered
      ? nir_vec3(&b, nir_channel(&b, coord2d, 0), nir_channel(&b, coord2d, 1),
                 nir_load_layer_id(&b))
      : coord2d;

   nir_variable *keep = nir_local_variable_create(b.impl, glsl_bool_type(), "keep");
   nir_push_if(&b, nir_ieq_imm(&b, bit, 0U));
   nir_store_var(&b, keep, nir_imm_true(&b), 1);
   nir_push_else(&b, NULL);
   nir_def *c = nir_txf(&b, coord, .texture_deref = nir_build_deref_var(&b, tex),
                        .lod = nir_imm_int(&b, 0));
   nir_store_var(&b, keep,
                 nir_ine_imm(&b, nir_iand(&b, nir_channel(&b, c, 0), bit), 0U), 1);
   nir_pop_if(&b, NULL);

   nir_demote_if(&b, nir_inot(&b, nir_load_var(&b, keep)));
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static VkPipeline pvr_volcanic_get_fbcdc_b2i_pipeline(struct pvr_device *device,
                                                      VkFormat dst_fmt,
                                                      uint32_t mode,
                                                      VkImageAspectFlags aspect,
                                                      bool layered)
{
   VkDevice dev_h = pvr_device_to_handle(device);
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (!pvr_volcanic_ensure_gpu_blit_locked(device)) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return VK_NULL_HANDLE;
   }

   if (device->volcanic.fbcdc_b2i_pl == VK_NULL_HANDLE) {
      const VkPushConstantRange pc_range = {
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
         .offset = 0U,
         .size = 72U,
      };
      const VkPipelineLayoutCreateInfo pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .pushConstantRangeCount = 1U,
         .pPushConstantRanges = &pc_range,
      };
      if (vk_common_CreatePipelineLayout(
             dev_h, &pl_ci, NULL, &device->volcanic.fbcdc_b2i_pl) != VK_SUCCESS) {
         simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
         return VK_NULL_HANDLE;
      }
   }

   const bool depth = aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   const bool stencil = aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   const bool is_int = mode >= PVR_VOLCANIC_FBCDC_INT_MODE_BASE;
   const bool extra = mode >= 7U && !is_int;
   struct pvr_volcanic_xfer_pipeline *cache = layered
      ? (is_int  ? device->volcanic.fbcdc_int_b2i_layered_pipes
         : extra ? device->volcanic.fbcdc_extra_b2i_layered_pipes
                 : device->volcanic.fbcdc_b2i_layered_pipes)
      : (is_int  ? device->volcanic.fbcdc_int_b2i_pipes
         : extra ? device->volcanic.fbcdc_extra_b2i_pipes
                 : device->volcanic.fbcdc_b2i_pipes);
   uint32_t *cache_count = layered
      ? (is_int  ? &device->volcanic.fbcdc_int_b2i_layered_pipe_count
         : extra ? &device->volcanic.fbcdc_extra_b2i_layered_pipe_count
                 : &device->volcanic.fbcdc_b2i_layered_pipe_count)
      : (is_int  ? &device->volcanic.fbcdc_int_b2i_pipe_count
         : extra ? &device->volcanic.fbcdc_extra_b2i_pipe_count
                 : &device->volcanic.fbcdc_b2i_pipe_count);
   const uint32_t cache_cap = layered
      ? (is_int  ? ARRAY_SIZE(device->volcanic.fbcdc_int_b2i_layered_pipes)
         : extra ? ARRAY_SIZE(device->volcanic.fbcdc_extra_b2i_layered_pipes)
                 : ARRAY_SIZE(device->volcanic.fbcdc_b2i_layered_pipes))
      : (is_int  ? ARRAY_SIZE(device->volcanic.fbcdc_int_b2i_pipes)
         : extra ? ARRAY_SIZE(device->volcanic.fbcdc_extra_b2i_pipes)
                 : ARRAY_SIZE(device->volcanic.fbcdc_b2i_pipes));

   VkPipeline pipe = pvr_volcanic_find_cached_gfx_xfer_pipeline_locked(
      cache, *cache_count, dst_fmt, VK_SAMPLE_COUNT_1_BIT, aspect,
      VK_RESOLVE_MODE_NONE);
   if (pipe != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return pipe;
   }

   nir_shader *vs_nir =
      (layered || stencil) ? build_fbcdc_xfer_vs(layered, stencil) : NULL;
   struct vk_shader_module vs_mod;
   VkShaderModule vs_h = VK_NULL_HANDLE;
   if (vs_nir) {
      vs_mod = vk_shader_module_from_nir(vs_nir);
      vs_h = vk_shader_module_to_handle(&vs_mod);
   }
   nir_shader *fs_nir = is_int    ? build_fbcdc_int_b2i_fs(dst_fmt, layered)
                        : stencil ? build_fbcdc_stencil_b2i_fs(layered)
                        : (depth ? build_fbcdc_depth_b2i_fs(dst_fmt, layered)
                                 : (extra ? build_fbcdc_extra_b2i_fs(layered)
                                          : build_fbcdc_b2i_fs(layered)));
   struct vk_shader_module mod = vk_shader_module_from_nir(fs_nir);
   pipe = pvr_volcanic_get_cached_gfx_xfer_pipeline_locked(
      device, dst_fmt, vs_h, vk_shader_module_to_handle(&mod),
      device->volcanic.fbcdc_b2i_pl, cache, cache_count, cache_cap,
      VK_SAMPLE_COUNT_1_BIT, aspect, VK_RESOLVE_MODE_NONE);
   ralloc_free(vs_nir);
   ralloc_free(fs_nir);
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return pipe;
}

static VkPipeline pvr_volcanic_get_fbcdc_i2i_pipeline(struct pvr_device *device,
                                                      VkFormat dst_fmt,
                                                      VkImageAspectFlags aspect,
                                                      bool layered)
{
   VkDevice dev_h = pvr_device_to_handle(device);
   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (!pvr_volcanic_ensure_gpu_blit_locked(device)) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return VK_NULL_HANDLE;
   }

   if (device->volcanic.fbcdc_i2i_pl == VK_NULL_HANDLE) {
      const VkPushConstantRange pc_range = {
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
         .offset = 0U,
         .size = 44U,
      };
      const VkPipelineLayoutCreateInfo pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1U,
         .pSetLayouts = &device->volcanic.blit_dsl,
         .pushConstantRangeCount = 1U,
         .pPushConstantRanges = &pc_range,
      };
      if (vk_common_CreatePipelineLayout(
             dev_h, &pl_ci, NULL, &device->volcanic.fbcdc_i2i_pl) != VK_SUCCESS) {
         simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
         return VK_NULL_HANDLE;
      }
   }

   struct pvr_volcanic_xfer_pipeline *cache = layered
      ? device->volcanic.fbcdc_i2i_layered_pipes
      : device->volcanic.fbcdc_i2i_pipes;
   uint32_t *cache_count = layered
      ? &device->volcanic.fbcdc_i2i_layered_pipe_count
      : &device->volcanic.fbcdc_i2i_pipe_count;
   const uint32_t cache_cap = layered
      ? ARRAY_SIZE(device->volcanic.fbcdc_i2i_layered_pipes)
      : ARRAY_SIZE(device->volcanic.fbcdc_i2i_pipes);

   VkPipeline pipe = pvr_volcanic_find_cached_gfx_xfer_pipeline_locked(
      cache, *cache_count, dst_fmt, VK_SAMPLE_COUNT_1_BIT, aspect,
      VK_RESOLVE_MODE_NONE);
   if (pipe != VK_NULL_HANDLE) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return pipe;
   }

   const bool depth = aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   const bool stencil = aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   const bool is_int = !depth && !stencil && vk_format_is_int(dst_fmt);
   nir_shader *vs_nir =
      (layered || stencil) ? build_fbcdc_xfer_vs(layered, stencil) : NULL;
   struct vk_shader_module vs_mod;
   VkShaderModule vs_h = VK_NULL_HANDLE;
   if (vs_nir) {
      vs_mod = vk_shader_module_from_nir(vs_nir);
      vs_h = vk_shader_module_to_handle(&vs_mod);
   }
   nir_shader *fs_nir = NULL;
   struct vk_shader_module nir_mod;
   VkShaderModule fs_mod = VK_NULL_HANDLE;
   if (stencil || depth || is_int || layered) {
      fs_nir = is_int    ? build_fbcdc_int_i2i_fs(dst_fmt, layered)
               : stencil ? build_fbcdc_stencil_i2i_fs(layered)
               : depth   ? build_fbcdc_d32_i2i_fs(layered)
                         : build_fbcdc_color_i2i_array_fs();
      nir_mod = vk_shader_module_from_nir(fs_nir);
      fs_mod = vk_shader_module_to_handle(&nir_mod);
   } else {
      if (device->volcanic.fbcdc_i2i_fs == VK_NULL_HANDLE) {
         const VkShaderModuleCreateInfo fs_ci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(pvr_volcanic_fbcdc_i2i_fs_spv),
            .pCode = pvr_volcanic_fbcdc_i2i_fs_spv,
         };
         if (vk_common_CreateShaderModule(
                dev_h, &fs_ci, NULL, &device->volcanic.fbcdc_i2i_fs) != VK_SUCCESS) {
            ralloc_free(vs_nir);
            simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
            return VK_NULL_HANDLE;
         }
      }
      fs_mod = device->volcanic.fbcdc_i2i_fs;
   }

   pipe = pvr_volcanic_get_cached_gfx_xfer_pipeline_locked(
      device, dst_fmt, vs_h, fs_mod,
      device->volcanic.fbcdc_i2i_pl, cache, cache_count, cache_cap,
      VK_SAMPLE_COUNT_1_BIT, aspect, VK_RESOLVE_MODE_NONE);
   ralloc_free(vs_nir);
   ralloc_free(fs_nir);
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return pipe;
}

static bool pvr_volcanic_fbcdc_validate_buf_copy(
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *r,
   uint32_t *mode_out,
   uint32_t *bpp_out,
   uint64_t *buf_row_pitch_out,
   uint32_t *layers_out,
   uint64_t *buf_layer_pitch_out)
{
   if (!buf || !img || !buf->vma || !buf->vma->bo || !img->vma || !img->vma->bo ||
       buf->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       buf->vma->bo_offset > buf->vma->bo->size ||
       !pvr_volcanic_fbcdc_layout_ok(img) ||
       img->vk.image_type != VK_IMAGE_TYPE_2D ||
       img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       r->imageSubresource.mipLevel >= img->vk.mip_levels ||
       r->imageExtent.depth != 1U || r->imageOffset.z != 0 ||
       r->imageOffset.x < 0 || r->imageOffset.y < 0)
      return false;

   const VkImageAspectFlags aspect = r->imageSubresource.aspectMask;
   const VkImageAspectFlags valid_aspects = pvr_volcanic_fbcdc_valid_aspects(img->vk.format);
   if (!util_is_power_of_two_nonzero(aspect) || (aspect & ~valid_aspects) != 0U)
      return false;

   uint32_t mode = 0U, bpp = 0U;
   if (!pvr_volcanic_fbcdc_copy_mode_for_aspect(img->vk.format, aspect, &mode, &bpp))
      return false;

   const uint32_t layers = bounded_count(
      r->imageSubresource.baseArrayLayer, r->imageSubresource.layerCount,
      img->vk.array_layers);
   const VkExtent3D mip_ext =
      vk_image_mip_level_extent(&img->vk, r->imageSubresource.mipLevel);
   const uint32_t ox = (uint32_t)r->imageOffset.x;
   const uint32_t oy = (uint32_t)r->imageOffset.y;
   const uint32_t w = r->imageExtent.width;
   const uint32_t h = r->imageExtent.height;
   if (layers == 0U || w == 0U || h == 0U ||
       ox > mip_ext.width || w > mip_ext.width - ox ||
       oy > mip_ext.height || h > mip_ext.height - oy)
      return false;

   const uint32_t bw_len = r->bufferRowLength ? r->bufferRowLength : w;
   const uint32_t bh_len = r->bufferImageHeight ? r->bufferImageHeight : h;
   if (bw_len < w || bh_len < h)
      return false;

   const uint64_t row_pitch = (uint64_t)bw_len * bpp;
   if (row_pitch > UINT32_MAX)
      return false;

   uint64_t layer_pitch = 0U;
   uint64_t prev_layers_span = 0U;
   uint64_t span = 0U;
   if (__builtin_mul_overflow(row_pitch, (uint64_t)bh_len, &layer_pitch) ||
       __builtin_mul_overflow((uint64_t)(layers - 1U), layer_pitch,
                              &prev_layers_span) ||
       __builtin_add_overflow(prev_layers_span,
                              (uint64_t)(h - 1U) * row_pitch + (uint64_t)w * bpp,
                              &span))
      return false;

   const uint64_t buf_size =
      MIN2(buf->vma->bo->size - buf->vma->bo_offset, buf->vk.size);
   if (r->bufferOffset > buf_size || span > buf_size - r->bufferOffset)
      return false;

   if (buf->vma->bo == img->vma->bo &&
       pvr_volcanic_xfer_ranges_overlap(buf->vma->bo_offset + r->bufferOffset,
                                        span,
                                        img->vma->bo_offset,
                                        img->total_size))
      return false;

   *mode_out = mode;
   *bpp_out = bpp;
   *buf_row_pitch_out = row_pitch;
   *layers_out = layers;
   *buf_layer_pitch_out = layer_pitch;
   return true;
}

bool pvr_volcanic_try_gpu_fbcdc_i2b(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *r)
{
   struct pvr_device *device = cmd_buffer->device;
   uint32_t mode = 0U, bpp = 0U, layers = 0U;
   uint64_t buf_row_pitch = 0U, buf_layer_pitch = 0U;
   if (!pvr_volcanic_fbcdc_validate_buf_copy(buf, img, r, &mode, &bpp,
                                             &buf_row_pitch, &layers,
                                             &buf_layer_pitch))
      return false;

   const uint64_t base_dst_va = buf->dev_addr.addr + r->bufferOffset;
   const bool stencil = mode == 15U;
   const bool is_int = mode >= PVR_VOLCANIC_FBCDC_INT_MODE_BASE;
   const bool extra = mode >= 7U && !stencil && !is_int;
   const VkFormat view_fmt = pvr_volcanic_fbcdc_linear_view_format(img->vk.format);
   /* Only full groups: no bounds checks in the wide shader. All four
    * texels must fit a single aligned store, with a 32-bit byte offset.
    */
   const bool bgra = mode == 1U;
   const bool batch_layers =
      layers > 1U && layers <= 65535U && buf_layer_pitch <= UINT32_MAX &&
      (uint64_t)(layers - 1U) * buf_layer_pitch <= UINT32_MAX;
   const bool wide =
      (mode == 0U || mode == 1U) &&
      ((base_dst_va | buf_row_pitch |
        (layers > 1U ? buf_layer_pitch : 0ULL)) & 15U) == 0U &&
      r->imageExtent.width % 32U == 0U && r->imageExtent.height % 8U == 0U &&
      buf_row_pitch * r->imageExtent.height <= UINT32_MAX &&
      pvr_volcanic_ensure_fbcdc_i2b(device, true, false, bgra, false,
                                    VK_FORMAT_UNDEFINED, batch_layers);
   if (!wide &&
       !pvr_volcanic_ensure_fbcdc_i2b(device, false, extra, false, stencil,
                                      is_int ? view_fmt : VK_FORMAT_UNDEFINED,
                                      batch_layers))
      return false;

   VkDevice dev_h = pvr_device_to_handle(device);
   VK_FROM_HANDLE(pvr_descriptor_set_layout, dsl, device->volcanic.fbcdc_i2b_dsl);
   VkPipeline pipe = batch_layers
      ? (is_int ? device->volcanic.fbcdc_int_i2b_array_pipes
                     [mode - PVR_VOLCANIC_FBCDC_INT_MODE_BASE]
         : stencil ? device->volcanic.fbcdc_stencil_i2b_array_pipe
         : (extra ? device->volcanic.fbcdc_extra_i2b_array_pipe
                  : (wide ? (bgra ? device->volcanic.fbcdc_bgra8_i2b_array_pipe
                                  : device->volcanic.fbcdc_rgba8_i2b_array_pipe)
                          : device->volcanic.fbcdc_i2b_array_pipe)))
      : (is_int ? device->volcanic.fbcdc_int_i2b_pipes
                     [mode - PVR_VOLCANIC_FBCDC_INT_MODE_BASE]
         : stencil ? device->volcanic.fbcdc_stencil_i2b_pipe
         : (extra ? device->volcanic.fbcdc_extra_i2b_pipe
                  : (wide ? (bgra ? device->volcanic.fbcdc_bgra8_i2b_pipe
                                  : device->volcanic.fbcdc_rgba8_i2b_pipe)
                          : device->volcanic.fbcdc_i2b_pipe)));
   const struct pvr_descriptor_set *saved_set0 = cmd_buffer->compute_desc_sets[0];

   const uint32_t dispatch_count = batch_layers ? 1U : layers;
   const uint32_t view_layers = batch_layers ? layers : 1U;
   for (uint32_t l = 0U; l < dispatch_count; l++) {
      const VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = pvr_image_to_handle(img),
         .viewType = batch_layers ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                  : VK_IMAGE_VIEW_TYPE_2D,
         .format = view_fmt,
         .subresourceRange = {
            .aspectMask = r->imageSubresource.aspectMask,
            .baseMipLevel = r->imageSubresource.mipLevel,
            .levelCount = 1U,
            .baseArrayLayer = r->imageSubresource.baseArrayLayer + l,
            .layerCount = view_layers,
         },
      };
      VkImageView src_iv = VK_NULL_HANDLE;
      if (PVR_PER_ARCH(CreateImageView)(dev_h, &ivci, NULL, &src_iv) != VK_SUCCESS) {
         cmd_buffer->compute_desc_sets[0] = saved_set0;
         return false;
      }

      uint8_t tmp_storage[256] = { 0 };
      struct pvr_descriptor_set tmp_set = {
         .layout = dsl,
         .mapping = tmp_storage,
         .update_gen = ++cmd_buffer->desc_tmpl_gen_next,
      };
      const VkDescriptorImageInfo img_info = {
         .sampler = device->volcanic.fbcdc_i2b_sampler,
         .imageView = src_iv,
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      const VkWriteDescriptorSet wds = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0U,
         .descriptorCount = 1U,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &img_info,
      };
      pvr_volcanic_write_descriptor_set(device, &tmp_set, &wds);

      const uint64_t dst_va = base_dst_va + (uint64_t)l * buf_layer_pitch;
      uint32_t flags = fbcdc_buf_align_flags(dst_va, buf_row_pitch);
      uint32_t lanes_x = r->imageExtent.width;
      if (wide) {
         lanes_x = r->imageExtent.width / 4U;
      } else if (extra && (flags & 1U)) {
         if (mode == 7U)
            lanes_x = DIV_ROUND_UP(r->imageExtent.width, 4U);
         else if (mode <= 10U)
            lanes_x = DIV_ROUND_UP(r->imageExtent.width, 2U);
      } else if (!extra && !stencil && !is_int && (flags & 4U)) {
         if (mode <= 1U && (r->imageExtent.width & 3U) == 0U) {
            flags |= 8U;
            lanes_x = r->imageExtent.width / 4U;
         } else if (mode == 2U && (r->imageExtent.width & 1U) == 0U) {
            flags |= 8U;
            lanes_x = r->imageExtent.width / 2U;
         }
      }
      const struct fbcdc_i2b_constants pc = {
         .dst_va = { (uint32_t)dst_va, (uint32_t)(dst_va >> 32) },
         .dst_row_pitch = (uint32_t)buf_row_pitch,
         .width = r->imageExtent.width,
         .height = r->imageExtent.height,
         .src_x0 = (uint32_t)r->imageOffset.x,
         .src_y0 = (uint32_t)r->imageOffset.y,
         .mode = mode,
         .flags = flags,
         .dst_layer_pitch = batch_layers ? (uint32_t)buf_layer_pitch : 0U,
      };

      cmd_buffer->compute_desc_sets[0] = &tmp_set;
      pvr_volcanic_dispatch_internal_compute(
         cmd_buffer,
         pipe,
         device->volcanic.fbcdc_i2b_pl,
         &pc,
         sizeof(pc),
         DIV_ROUND_UP(lanes_x, 8U),
         DIV_ROUND_UP(pc.height, 8U),
         view_layers);
      PVR_PER_ARCH(DestroyImageView)(dev_h, src_iv, NULL);
   }
   cmd_buffer->compute_desc_sets[0] = saved_set0;
   return true;
}

bool pvr_volcanic_try_gpu_fbcdc_b2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_buffer *buf,
   struct pvr_image *img,
   const VkBufferImageCopy2 *r)
{
   struct pvr_device *device = cmd_buffer->device;
   uint32_t mode = 0U, bpp = 0U, layers = 0U;
   uint64_t buf_row_pitch = 0U, buf_layer_pitch = 0U;
   if (!pvr_volcanic_fbcdc_validate_buf_copy(buf, img, r, &mode, &bpp,
                                             &buf_row_pitch, &layers,
                                             &buf_layer_pitch))
      return false;

   const VkImageAspectFlags aspect = r->imageSubresource.aspectMask;
   const bool is_depth = aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   const bool is_stencil = aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   const bool is_ds = is_depth || is_stencil;
   const VkFormat view_fmt = pvr_volcanic_fbcdc_linear_view_format(img->vk.format);

   const VkExtent3D dst_ext =
      vk_image_mip_level_extent(&img->vk, r->imageSubresource.mipLevel);
   const int32_t dx0 = r->imageOffset.x;
   const int32_t dy0 = r->imageOffset.y;
   const int32_t w = (int32_t)r->imageExtent.width;
   const int32_t h = (int32_t)r->imageExtent.height;
   const bool full_cover =
      dx0 == 0 && dy0 == 0 &&
      w == (int32_t)dst_ext.width && h == (int32_t)dst_ext.height;
   /* Single-pass layered rendering handles full-cover color and all D/S
    * copies; partial color LOAD bgnd shaders only fetch layer 0.
    */
   const bool layered =
      layers > 1U && layers <= 256U && (full_cover || is_ds) &&
      buf_layer_pitch <= UINT32_MAX &&
      (uint64_t)(layers - 1U) * buf_layer_pitch <= UINT32_MAX;

   VkPipeline pipe =
      pvr_volcanic_get_fbcdc_b2i_pipeline(device, view_fmt, mode, aspect, layered);
   if (pipe == VK_NULL_HANDLE)
      return false;

   const uint64_t base_src_va = buf->dev_addr.addr + r->bufferOffset;
   struct {
      float dst_ndc[4];
      float src_uv[4];
      uint64_t src_va;
      uint32_t src_row_pitch;
      uint32_t dst_x0;
      uint32_t dst_y0;
      uint32_t mode;
      uint32_t flags;
      uint32_t width;
      uint32_t height;
      uint32_t src_layer_pitch;
   } pc = {
      .dst_ndc = {
         2.0f * (float)dx0 / (float)dst_ext.width - 1.0f,
         2.0f * (float)dy0 / (float)dst_ext.height - 1.0f,
         2.0f * (float)w / (float)dst_ext.width,
         2.0f * (float)h / (float)dst_ext.height,
      },
      .src_va = base_src_va,
      .src_row_pitch = (uint32_t)buf_row_pitch,
      .dst_x0 = (uint32_t)dx0,
      .dst_y0 = (uint32_t)dy0,
      .mode = mode,
      .flags = fbcdc_buf_align_flags(base_src_va, buf_row_pitch),
      .width = (uint32_t)w,
      .height = (uint32_t)h,
      .src_layer_pitch = layered ? (uint32_t)buf_layer_pitch : 0U,
   };
   STATIC_ASSERT(sizeof(pc) == 72U);

   VkDevice dev_h = pvr_device_to_handle(device);
   const struct pvr_volcanic_draw_state saved_draw = cmd_buffer->draw;
   const struct vk_dynamic_graphics_state saved_dyn =
      cmd_buffer->vk.dynamic_graphics_state;

   VkCommandBuffer cb_h = pvr_volcanic_cmd_buffer_to_handle(cmd_buffer);
   const VkViewport vp = {
      .x = 0.0f,
      .y = 0.0f,
      .width = (float)dst_ext.width,
      .height = (float)dst_ext.height,
      .minDepth = 0.0f,
      .maxDepth = 1.0f,
   };
   const VkRect2D scissor = {
      .offset = { dx0, dy0 },
      .extent = { (uint32_t)w, (uint32_t)h },
   };

   const uint32_t pass_count = layered ? 1U : layers;
   const uint32_t pass_layers = layered ? layers : 1U;
   for (uint32_t l = 0U; l < pass_count; l++) {
      const VkImageViewCreateInfo dst_ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = pvr_image_to_handle(img),
         .viewType = layered ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                             : VK_IMAGE_VIEW_TYPE_2D,
         .format = view_fmt,
         .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = r->imageSubresource.mipLevel,
            .levelCount = 1U,
            .baseArrayLayer = r->imageSubresource.baseArrayLayer + l,
            .layerCount = pass_layers,
         },
      };
      VkImageView dst_iv = VK_NULL_HANDLE;
      if (PVR_PER_ARCH(CreateImageView)(dev_h, &dst_ivci, NULL, &dst_iv) != VK_SUCCESS) {
         cmd_buffer->draw = saved_draw;
         cmd_buffer->vk.dynamic_graphics_state = saved_dyn;
         return false;
      }

      const uint64_t src_va = base_src_va + (uint64_t)l * buf_layer_pitch;
      pc.src_va = src_va;
      pc.mode = mode;
      pc.flags = fbcdc_buf_align_flags(src_va, buf_row_pitch);

      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = dst_iv,
         .imageLayout = is_ds ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                              : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = (is_stencil && full_cover) ? VK_ATTACHMENT_LOAD_OP_CLEAR
                   : (full_cover ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                                 : VK_ATTACHMENT_LOAD_OP_LOAD),
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = { { 0, 0 }, { dst_ext.width, dst_ext.height } },
         .layerCount = pass_layers,
         .colorAttachmentCount = is_ds ? 0U : 1U,
         .pColorAttachments = is_ds ? NULL : &att,
         .pDepthAttachment = is_depth ? &att : NULL,
         .pStencilAttachment = is_stencil ? &att : NULL,
      };

      PVR_PER_ARCH(CmdBeginRendering)(cb_h, &ri);
      PVR_PER_ARCH(CmdBindPipeline)(cb_h, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vk_common_CmdSetViewport(cb_h, 0U, 1U, &vp);
      vk_common_CmdSetScissor(cb_h, 0U, 1U, &scissor);
      const VkPushConstantsInfoKHR pci = {
         .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
         .layout = device->volcanic.fbcdc_b2i_pl,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
         .offset = 0U,
         .size = sizeof(pc),
         .pValues = &pc,
      };
      PVR_PER_ARCH(CmdPushConstants2KHR)(cb_h, &pci);
      if (is_stencil) {
         if (!full_cover) {
            vk_common_CmdSetStencilReference(cb_h, VK_STENCIL_FACE_FRONT_AND_BACK, 0U);
            vk_common_CmdSetStencilWriteMask(cb_h, VK_STENCIL_FACE_FRONT_AND_BACK, 0xffU);
            PVR_PER_ARCH(CmdDraw)(cb_h, 4U, pass_layers, 0U, 0U);
         }
         vk_common_CmdSetStencilReference(cb_h, VK_STENCIL_FACE_FRONT_AND_BACK, 0xffU);
         for (uint32_t bit = 1U; bit <= 0x80U; bit <<= 1) {
            vk_common_CmdSetStencilWriteMask(cb_h, VK_STENCIL_FACE_FRONT_AND_BACK, bit);
            PVR_PER_ARCH(CmdDraw)(cb_h, 4U, pass_layers, 0U,
                                  layered ? (bit << 8) : bit);
         }
      } else {
         PVR_PER_ARCH(CmdDraw)(cb_h, 4U, pass_layers, 0U, 0U);
      }
      pvr_volcanic_cmd_end_rendering_now(cmd_buffer);
      PVR_PER_ARCH(DestroyImageView)(dev_h, dst_iv, NULL);
   }

   cmd_buffer->draw = saved_draw;
   cmd_buffer->vk.dynamic_graphics_state = saved_dyn;
   return true;
}

struct fbcdc_raw_copy_constants {
   uint32_t src_va[2];
   uint32_t dst_va[2];
   uint32_t header_size;
   uint32_t hdr_tiles;
   uint32_t occ_tx;
   uint32_t occ_ty;
   uint32_t sq_mask;
   uint32_t min_bits;
   uint32_t hi_shift;
};

static nir_def *fbcdc_raw_pc(nir_builder *b, unsigned offset, unsigned components)
{
   return nir_load_push_constant(b, components, 32, nir_imm_int(b, offset),
                                 .range = sizeof(struct fbcdc_raw_copy_constants));
}

/* Spread two 8-bit tile coordinates in parallel (x in [0..7], y in [16..23]).
 * Exact whenever min(tw_tx, tw_ty) <= 256 (sq_mask <= 0xff), covering up to
 * 2048x2048 32bpp or 4096x4096 8bpp.
 */
static nir_def *fbcdc_morton_low_8(nir_builder *b, nir_def *x, nir_def *y)
{
   nir_def *xy = nir_ior(b, x, nir_ishl_imm(b, y, 16));
   xy = nir_iand_imm(b, nir_ior(b, xy, nir_ishl_imm(b, xy, 4)), 0x0f0f0f0fU);
   xy = nir_iand_imm(b, nir_ior(b, xy, nir_ishl_imm(b, xy, 2)), 0x33333333U);
   xy = nir_iand_imm(b, nir_ior(b, xy, nir_ishl_imm(b, xy, 1)), 0x55555555U);
   return nir_ior(b, nir_iand_imm(b, xy, 0xffffU), nir_ushr_imm(b, xy, 15));
}

/* Non-coherent cached 256B-coalesced raw FBCDC copy (16 lanes x 16B per tile,
 * 16x16 threads = 16 tiles per workgroup). Rows [0, occ_ty) copy only occupied
 * Morton tiles; trailing rows copy the full header linearly so header indexing
 * stays architecture-independent.
 */
static nir_shader *build_fbcdc_raw_tile_copy_cs(bool wide_morton)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL,
      wide_morton ? "pvr_fbcdc_raw_tile_copy_16" : "pvr_fbcdc_raw_tile_copy");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 16;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *src_va = fbcdc_raw_pc(&b, offsetof(struct fbcdc_raw_copy_constants, src_va), 2);
   nir_def *dst_va = fbcdc_raw_pc(&b, offsetof(struct fbcdc_raw_copy_constants, dst_va), 2);
   nir_def *header_size = fbcdc_raw_pc(&b, offsetof(struct fbcdc_raw_copy_constants, header_size), 1);
   nir_def *hdr_tiles = fbcdc_raw_pc(&b, offsetof(struct fbcdc_raw_copy_constants, hdr_tiles), 1);
   nir_def *occ_tx = fbcdc_raw_pc(&b, offsetof(struct fbcdc_raw_copy_constants, occ_tx), 1);
   nir_def *occ_ty = fbcdc_raw_pc(&b, offsetof(struct fbcdc_raw_copy_constants, occ_ty), 1);
   nir_def *sq_mask = fbcdc_raw_pc(&b, offsetof(struct fbcdc_raw_copy_constants, sq_mask), 1);
   nir_def *min_bits = fbcdc_raw_pc(&b, offsetof(struct fbcdc_raw_copy_constants, min_bits), 1);
   nir_def *hi_shift = fbcdc_raw_pc(&b, offsetof(struct fbcdc_raw_copy_constants, hi_shift), 1);

   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *lane = nir_channel(&b, lid, 0);
   nir_def *tx = nir_channel(&b, wg, 0);
   nir_def *ty = nir_iadd(&b, nir_ishl_imm(&b, nir_channel(&b, wg, 1), 4),
                          nir_channel(&b, lid, 1));
   nir_def *lane_off = nir_ishl_imm(&b, lane, 4);

   nir_push_if(&b, nir_ult(&b, ty, occ_ty));
   {
      nir_def *xm = nir_iand(&b, tx, sq_mask);
      nir_def *ym = nir_iand(&b, ty, sq_mask);
      nir_def *low = wide_morton
         ? nir_ior(&b,
                   twiddle_morton_spread_16(&b, xm),
                   nir_ishl_imm(&b, twiddle_morton_spread_16(&b, ym), 1))
         : fbcdc_morton_low_8(&b, xm, ym);
      nir_def *hi = nir_ior(&b, nir_ushr(&b, tx, min_bits), nir_ushr(&b, ty, min_bits));
      nir_def *tile_idx = nir_ior(&b, low, nir_ishl(&b, hi, hi_shift));
      nir_def *off = nir_iadd(&b, header_size,
                              nir_iadd(&b, nir_ishl_imm(&b, tile_idx, 8), lane_off));
      nir_def *sa = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                        nir_var_mem_global, off);
      nir_def *da = nir_build_addr_iadd(&b, dst_va, nir_address_format_2x32bit_global,
                                        nir_var_mem_global, off);
      nir_def *v = nir_load_global_2x32(&b, 4, 32, sa, .align_mul = 16);
      nir_store_global_2x32(&b, v, da, .write_mask = 0xf, .align_mul = 16);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *hdr_idx = nir_iadd(&b, nir_imul(&b, nir_isub(&b, ty, occ_ty), occ_tx), tx);
      nir_push_if(&b, nir_ult(&b, hdr_idx, hdr_tiles));
      {
         nir_def *off = nir_iadd(&b, nir_ishl_imm(&b, hdr_idx, 8), lane_off);
         nir_def *sa = nir_build_addr_iadd(&b, src_va, nir_address_format_2x32bit_global,
                                           nir_var_mem_global, off);
         nir_def *da = nir_build_addr_iadd(&b, dst_va, nir_address_format_2x32bit_global,
                                           nir_var_mem_global, off);
         nir_def *v = nir_load_global_2x32(&b, 4, 32, sa, .align_mul = 16);
         nir_store_global_2x32(&b, v, da, .write_mask = 0xf, .align_mul = 16);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static bool pvr_volcanic_ensure_fbcdc_raw_copy(struct pvr_device *device,
                                               bool wide_morton,
                                               VkPipelineLayout *pl_out,
                                               VkPipeline *pipe_out)
{
   VkPipelineLayout *pl_slot = NULL;
   VkPipeline *pipe_slot = NULL;
   if (!pvr_volcanic_fbcdc_raw_copy_cache_get(device, wide_morton,
                                              &pl_slot, &pipe_slot))
      return false;

   simple_mtx_lock(&device->volcanic.gpu_xfer_mtx);
   if (*pipe_slot != VK_NULL_HANDLE) {
      *pl_out = *pl_slot;
      *pipe_out = *pipe_slot;
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return true;
   }

   VkDevice dev_h = pvr_device_to_handle(device);
   if (*pl_slot == VK_NULL_HANDLE) {
      const VkPushConstantRange pc_range = {
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .offset = 0U,
         .size = sizeof(struct fbcdc_raw_copy_constants),
      };
      const VkPipelineLayoutCreateInfo pl_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .pushConstantRangeCount = 1U,
         .pPushConstantRanges = &pc_range,
      };
      if (vk_common_CreatePipelineLayout(dev_h, &pl_ci, NULL, pl_slot) != VK_SUCCESS) {
         simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
         return false;
      }
   }

   const VkPipelineShaderStageNirCreateInfoMESA stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = build_fbcdc_raw_tile_copy_cs(wide_morton),
   };
   const VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &stage,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *pl_slot,
   };
   VkResult res = PVR_PER_ARCH(CreateComputePipelines)(
      dev_h, VK_NULL_HANDLE, 1U, &cpci, NULL, pipe_slot);
   ralloc_free(stage.nir);
   if (res != VK_SUCCESS) {
      simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
      return false;
   }

   struct pvr_volcanic_pipeline *pipe =
      pvr_volcanic_pipeline_from_handle(*pipe_slot);
   if (pipe) {
      pipe->compute.prof_hash = wide_morton
         ? PVR_KICK_HASH_FBCDC_RAW_I2I_NIR16
         : PVR_KICK_HASH_FBCDC_RAW_I2I_NIR;
   }

   *pl_out = *pl_slot;
   *pipe_out = *pipe_slot;
   simple_mtx_unlock(&device->volcanic.gpu_xfer_mtx);
   return true;
}

static bool pvr_volcanic_try_gpu_fbcdc_raw_i2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img,
   const VkImageCopy2 *r,
   bool stencil_plane)
{
   struct pvr_device *device = cmd_buffer->device;
   uint64_t copy_bytes = 0U;
   uint32_t header_size;
   uint64_t data_bytes;
   bool packed_8x8;
   uint32_t cpp;
   uint64_t s_off;
   uint64_t d_off;

   if (stencil_plane) {
      if (!src_img->fbcdc.split_ds || !dst_img->fbcdc.split_ds ||
          src_img->vk.format != VK_FORMAT_D32_SFLOAT_S8_UINT ||
          dst_img->vk.format != VK_FORMAT_D32_SFLOAT_S8_UINT ||
          !pvr_volcanic_fbcdc_stencil_raw_copy_bytes(&src_img->fbcdc,
                                                     &dst_img->fbcdc,
                                                     &copy_bytes))
         return false;
      header_size = src_img->fbcdc.stencil.header_size;
      data_bytes = src_img->fbcdc.stencil.data_bytes;
      packed_8x8 = src_img->fbcdc.stencil.packed_8x8;
      cpp = 1U;
      s_off = src_img->planes[1].offset;
      d_off = dst_img->planes[1].offset;
   } else {
      if (!pvr_volcanic_fbcdc_raw_copy_bytes(&src_img->fbcdc, &dst_img->fbcdc,
                                             &copy_bytes))
         return false;
      header_size = src_img->fbcdc.header_size;
      data_bytes = src_img->fbcdc.data_bytes;
      packed_8x8 = src_img->fbcdc.packed_8x8;
      cpp = vk_format_get_blocksize(src_img->vk.format);
      s_off = src_img->planes[0].offset;
      d_off = dst_img->planes[0].offset;
   }

   if (src_img->vk.format != dst_img->vk.format ||
       src_img->memlayout != dst_img->memlayout ||
       src_img->memlayout != PVR_MEMLAYOUT_TWIDDLED ||
       !src_img->fbcdc.twiddled ||
       packed_8x8 ||
       src_img->vk.mip_levels != 1U || dst_img->vk.mip_levels != 1U ||
       src_img->vk.array_layers != 1U || dst_img->vk.array_layers != 1U ||
       r->srcSubresource.mipLevel != 0U || r->dstSubresource.mipLevel != 0U ||
       r->srcSubresource.baseArrayLayer != 0U ||
       r->dstSubresource.baseArrayLayer != 0U ||
       r->srcOffset.x != 0 || r->srcOffset.y != 0 ||
       r->dstOffset.x != 0 || r->dstOffset.y != 0 ||
       src_img->vk.extent.width != dst_img->vk.extent.width ||
       src_img->vk.extent.height != dst_img->vk.extent.height ||
       r->extent.width != src_img->vk.extent.width ||
       r->extent.height != src_img->vk.extent.height ||
       src_img->total_size != dst_img->total_size ||
       copy_bytes > src_img->total_size ||
       copy_bytes > UINT32_MAX ||
       (header_size & 255U) != 0U)
      return false;

   if (stencil_plane &&
       (s_off > src_img->total_size ||
        copy_bytes > src_img->total_size - s_off ||
        d_off > dst_img->total_size ||
        copy_bytes > dst_img->total_size - d_off))
      return false;

   uint32_t tile_w = 0U, tile_h = 0U, tslices = 1U;
   if (!cpp ||
       !pvr_volcanic_fbcdc_tile_dims(src_img->fbcdc.tile_shape,
                                     true, cpp * 8U,
                                     &tile_w, &tile_h, &tslices) ||
       tslices != 1U || (uint64_t)tile_w * tile_h * cpp != 256ULL)
      return false;
   if (stencil_plane && (tile_w != 16U || tile_h != 16U))
      return false;

   const uint32_t phys_w = util_next_power_of_two(src_img->vk.extent.width);
   const uint32_t phys_h = util_next_power_of_two(src_img->vk.extent.height);
   if ((phys_w % tile_w) != 0U || (phys_h % tile_h) != 0U)
      return false;

   const uint32_t tw_tx = phys_w / tile_w;
   const uint32_t tw_ty = phys_h / tile_h;
   if (tw_tx == 0U || tw_ty == 0U || tw_tx > 32768U || tw_ty > 32768U ||
       (uint64_t)tw_tx * tw_ty * 256ULL != data_bytes)
      return false;

   const uint32_t occ_tx = DIV_ROUND_UP(src_img->vk.extent.width, tile_w);
   const uint32_t occ_ty = DIV_ROUND_UP(src_img->vk.extent.height, tile_h);
   const uint32_t hdr_tiles = header_size / 256U;
   const uint32_t hdr_rows = hdr_tiles ? DIV_ROUND_UP(hdr_tiles, occ_tx) : 0U;
   const uint32_t total_rows = occ_ty + hdr_rows;
   const uint32_t gy = DIV_ROUND_UP(total_rows, 16U);
   if (occ_tx == 0U || occ_tx > 65535U || gy == 0U || gy > 65535U)
      return false;

   if (src_img->vma->bo_offset > src_img->vma->bo->size ||
       dst_img->vma->bo_offset > dst_img->vma->bo->size ||
       s_off > src_img->vma->bo->size - src_img->vma->bo_offset ||
       d_off > dst_img->vma->bo->size - dst_img->vma->bo_offset)
      return false;

   const uint64_t src_bo_off = src_img->vma->bo_offset + s_off;
   const uint64_t dst_bo_off = dst_img->vma->bo_offset + d_off;
   if (copy_bytes > src_img->vma->bo->size - src_bo_off ||
       copy_bytes > dst_img->vma->bo->size - dst_bo_off)
      return false;

   if (src_img->vma->bo == dst_img->vma->bo &&
       pvr_volcanic_xfer_ranges_overlap(src_bo_off, copy_bytes,
                                        dst_bo_off, copy_bytes))
      return false;

   const uint64_t src_va = src_img->dev_addr.addr + s_off;
   const uint64_t dst_va = dst_img->dev_addr.addr + d_off;
   if (((src_va | dst_va) & 15ULL) != 0ULL)
      return false;

   /* Full power-of-two FBCDC surfaces are contiguous in memory: copy header +
    * Morton payload in one streaming COPY_1D_128B dispatch (no Morton math).
    */
   if (pvr_volcanic_gpu_transfer_enabled(device)) {
      if (occ_tx == tw_tx && occ_ty == tw_ty) {
         if (pvr_volcanic_emit_gpu_linear_copy(cmd_buffer, src_va, dst_va,
                                               copy_bytes) != VK_SUCCESS)
            return false;
         /* copy_bytes is already accounted by emit_gpu_linear_copy(). */
         pvr_volcanic_prof_xfer(cmd_buffer,
                                src_img->vk.extent.width,
                                src_img->vk.extent.height,
                                0U);
         return true;
      }

      const uint32_t raw_gx = DIV_ROUND_UP(occ_tx, 8U);
      const uint32_t raw_gy_occ = DIV_ROUND_UP(occ_ty, 8U);
      const uint32_t hdr_blks =
         header_size ? DIV_ROUND_UP(header_size, 16384U) : 0U;
      const uint32_t hdr_rows = hdr_blks ? DIV_ROUND_UP(hdr_blks, raw_gx) : 0U;
      if (device->volcanic.xfer_progs[PVR_VOLCANIC_XFER_PROG_FBCDC_RAW].usc_bo &&
          tw_tx >= 8U && tw_ty >= 8U &&
          MIN2(tw_tx >> 3, tw_ty >> 3) <= 256U &&
          raw_gx <= 65535U &&
          raw_gy_occ + hdr_rows <= 65535U &&
          (uint64_t)hdr_rows * raw_gx * 16384ULL <= UINT32_MAX) {
         if (pvr_volcanic_emit_gpu_fbcdc_raw_copy(
                cmd_buffer, src_va, dst_va, header_size,
                occ_tx, occ_ty, tw_tx, tw_ty) != VK_SUCCESS)
            return false;
         pvr_volcanic_prof_xfer(cmd_buffer,
                                src_img->vk.extent.width,
                                src_img->vk.extent.height,
                                copy_bytes);
         return true;
      }
   }

   const uint32_t min_dim = MIN2(tw_tx, tw_ty);
   const uint32_t min_bits = util_logbase2(min_dim);
   const bool wide_morton = min_dim > 256U;

   VkPipelineLayout pl = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   if (!pvr_volcanic_ensure_fbcdc_raw_copy(device, wide_morton, &pl, &pipe))
      return false;

   const struct fbcdc_raw_copy_constants pc = {
      .src_va = { (uint32_t)src_va, (uint32_t)(src_va >> 32) },
      .dst_va = { (uint32_t)dst_va, (uint32_t)(dst_va >> 32) },
      .header_size = header_size,
      .hdr_tiles = hdr_tiles,
      .occ_tx = occ_tx,
      .occ_ty = occ_ty,
      .sq_mask = min_dim - 1U,
      .min_bits = min_bits,
      .hi_shift = min_bits << 1,
   };
   pvr_volcanic_dispatch_internal_compute(
      cmd_buffer, pipe, pl, &pc, sizeof(pc), occ_tx, gy, 1U);
   pvr_volcanic_prof_xfer(cmd_buffer,
                          src_img->vk.extent.width,
                          src_img->vk.extent.height,
                          copy_bytes);
   return true;
}

/* Find views to copy the bits of one color image to another one with the integer
 * shaders. Compressed images need a view with their own FBCDC pixel format, while
 * uncompressed ones can take any format of the same size.
 */
static bool fbcdc_int_copy_views(const struct pvr_image *src_img,
                                 const struct pvr_image *dst_img,
                                 VkFormat *src_view_out,
                                 VkFormat *dst_view_out)
{
   const VkFormat src_fmt = src_img->vk.format;
   const VkFormat dst_fmt = dst_img->vk.format;
   VkFormat src_view, dst_view;
   uint32_t src_mode, dst_mode;
   const bool src_ok = pvr_volcanic_fbcdc_int_view(src_fmt, &src_view, &src_mode);
   const bool dst_ok = pvr_volcanic_fbcdc_int_view(dst_fmt, &dst_view, &dst_mode);

   if (!(src_ok && dst_ok && src_mode == dst_mode)) {
      if (vk_format_get_blocksize(src_fmt) != vk_format_get_blocksize(dst_fmt) ||
          vk_format_is_block_compressed(src_fmt) ||
          vk_format_is_block_compressed(dst_fmt) ||
          vk_format_get_ycbcr_info(src_fmt) || vk_format_get_ycbcr_info(dst_fmt))
         return false;

      if (dst_ok && !src_img->fbcdc.bound)
         src_view = dst_view;
      else if (src_ok && !dst_img->fbcdc.bound)
         dst_view = src_view;
      else
         return false;
   }

   *src_view_out = src_view;
   *dst_view_out = dst_view;
   return true;
}

static bool
fbcdc_i2i_resolve_color_formats(const struct pvr_image *src_img,
                                const struct pvr_image *dst_img,
                                VkFormat *src_view_fmt_out,
                                VkFormat *dst_view_fmt_out,
                                uint32_t *swiz_mode_out)
{
   if (!src_img || !dst_img || !src_img->vma || !src_img->vma->bo ||
       !dst_img->vma || !dst_img->vma->bo ||
       src_img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       dst_img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       !pvr_volcanic_fbcdc_layout_ok(src_img) ||
       !pvr_volcanic_fbcdc_layout_ok(dst_img) ||
       src_img->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst_img->vk.image_type != VK_IMAGE_TYPE_2D ||
       src_img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst_img->vk.samples != VK_SAMPLE_COUNT_1_BIT)
      return false;

   if (pvr_volcanic_fbcdc_is_depth_fmt(src_img->vk.format) ||
       pvr_volcanic_fbcdc_is_stencil_fmt(src_img->vk.format) ||
       pvr_volcanic_fbcdc_is_depth_fmt(dst_img->vk.format) ||
       pvr_volcanic_fbcdc_is_stencil_fmt(dst_img->vk.format))
      return false;

   VkFormat src_view_fmt = pvr_volcanic_fbcdc_linear_view_format(src_img->vk.format);
   VkFormat dst_view_fmt = pvr_volcanic_fbcdc_linear_view_format(dst_img->vk.format);
   uint32_t src_mode = 0U, src_bpp = 0U, dst_mode = 0U, dst_bpp = 0U;
   if (!pvr_volcanic_fbcdc_copy_mode_for_aspect(src_img->vk.format,
                                                VK_IMAGE_ASPECT_COLOR_BIT,
                                                &src_mode, &src_bpp) ||
       !pvr_volcanic_fbcdc_copy_mode_for_aspect(dst_img->vk.format,
                                                VK_IMAGE_ASPECT_COLOR_BIT,
                                                &dst_mode, &dst_bpp) ||
       src_bpp != dst_bpp ||
       !(src_mode == dst_mode || (src_mode <= 1U && dst_mode <= 1U))) {
      if (!fbcdc_int_copy_views(src_img, dst_img, &src_view_fmt, &dst_view_fmt))
         return false;
      src_mode = dst_mode = PVR_VOLCANIC_FBCDC_INT_MODE_BASE;
   }

   *src_view_fmt_out = src_view_fmt;
   *dst_view_fmt_out = dst_view_fmt;
   *swiz_mode_out = (src_mode != dst_mode) ? 1U : 0U;
   return true;
}

bool pvr_volcanic_can_gpu_fbcdc_i2i_color_in_pass(
   struct pvr_device *device,
   const struct pvr_image *src_img,
   const struct pvr_image *dst_img,
   VkFormat dst_att_fmt)
{
   if (vk_format_is_srgb(dst_att_fmt))
      return false;

   VkFormat src_view_fmt = VK_FORMAT_UNDEFINED;
   VkFormat dst_view_fmt = VK_FORMAT_UNDEFINED;
   uint32_t swiz_mode = 0U;
   if (!fbcdc_i2i_resolve_color_formats(src_img, dst_img,
                                        &src_view_fmt, &dst_view_fmt,
                                        &swiz_mode))
      return false;

   if (dst_view_fmt != dst_att_fmt)
      return false;

   return pvr_volcanic_get_fbcdc_i2i_pipeline(
             device, dst_view_fmt, VK_IMAGE_ASPECT_COLOR_BIT, false) != VK_NULL_HANDLE;
}

bool pvr_volcanic_emit_fbcdc_i2i_color_in_pass(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img)
{
   if (!cmd_buffer->current_sub_cmd ||
       cmd_buffer->current_sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS)
      return false;

   VkFormat src_view_fmt = VK_FORMAT_UNDEFINED;
   VkFormat dst_view_fmt = VK_FORMAT_UNDEFINED;
   uint32_t swiz_mode = 0U;
   if (!fbcdc_i2i_resolve_color_formats(src_img, dst_img,
                                        &src_view_fmt, &dst_view_fmt,
                                        &swiz_mode))
      return false;

   struct pvr_device *device = cmd_buffer->device;
   VkPipeline pipe = pvr_volcanic_get_fbcdc_i2i_pipeline(
      device, dst_view_fmt, VK_IMAGE_ASPECT_COLOR_BIT, false);
   if (pipe == VK_NULL_HANDLE)
      return false;

   const VkExtent3D dst_ext = dst_img->vk.extent;
   if (dst_ext.width == 0U || dst_ext.height == 0U ||
       src_img->vk.extent.width != dst_ext.width ||
       src_img->vk.extent.height != dst_ext.height)
      return false;

   struct {
      float dst_ndc[4];
      float src_uv[4];
      int32_t off_x;
      int32_t off_y;
      uint32_t swiz_mode;
   } pc = {
      .dst_ndc = { -1.0f, -1.0f, 2.0f, 2.0f },
      .off_x = 0,
      .off_y = 0,
      .swiz_mode = swiz_mode,
   };

   const struct pvr_volcanic_draw_state saved_draw = cmd_buffer->draw;
   const struct vk_dynamic_graphics_state saved_dyn =
      cmd_buffer->vk.dynamic_graphics_state;
   const bool saved_syncing = cmd_buffer->syncing_fbcdc_shadows;
   const bool saved_xfb = cmd_buffer->xfb.active;

   cmd_buffer->syncing_fbcdc_shadows = true;
   cmd_buffer->xfb.active = false;
   cmd_buffer->draw.occlusion_pool = NULL;

   VkDevice dev_h = pvr_device_to_handle(device);
   VkCommandBuffer cb_h = pvr_volcanic_cmd_buffer_to_handle(cmd_buffer);
   VK_FROM_HANDLE(pvr_descriptor_set_layout, dsl, device->volcanic.blit_dsl);

   const VkImageViewCreateInfo src_ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = pvr_image_to_handle(src_img),
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = src_view_fmt,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0U,
         .levelCount = 1U,
         .baseArrayLayer = 0U,
         .layerCount = 1U,
      },
   };
   VkImageView src_iv = VK_NULL_HANDLE;
   if (PVR_PER_ARCH(CreateImageView)(dev_h, &src_ivci, NULL, &src_iv) !=
       VK_SUCCESS) {
      cmd_buffer->draw = saved_draw;
      cmd_buffer->vk.dynamic_graphics_state = saved_dyn;
      cmd_buffer->syncing_fbcdc_shadows = saved_syncing;
      cmd_buffer->xfb.active = saved_xfb;
      return false;
   }

   uint8_t tmp_storage[256] = { 0 };
   struct pvr_descriptor_set tmp_set = {
      .layout = dsl,
      .mapping = tmp_storage,
      .update_gen = ++cmd_buffer->desc_tmpl_gen_next,
   };
   const VkDescriptorImageInfo img_info = {
      .sampler = device->volcanic.blit_samplers[0],
      .imageView = src_iv,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0U,
      .descriptorCount = 1U,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &img_info,
   };
   pvr_volcanic_write_descriptor_set(device, &tmp_set, &wds);

   const VkViewport vp = {
      .x = 0.0f,
      .y = 0.0f,
      .width = (float)dst_ext.width,
      .height = (float)dst_ext.height,
      .minDepth = 0.0f,
      .maxDepth = 1.0f,
   };
   const VkRect2D scissor = {
      .offset = { 0, 0 },
      .extent = { dst_ext.width, dst_ext.height },
   };
   const VkPushConstantsInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
      .layout = device->volcanic.fbcdc_i2i_pl,
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .offset = 0U,
      .size = sizeof(pc),
      .pValues = &pc,
   };

   PVR_PER_ARCH(CmdBindPipeline)(cb_h, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vk_common_CmdSetViewport(cb_h, 0U, 1U, &vp);
   vk_common_CmdSetScissor(cb_h, 0U, 1U, &scissor);
   cmd_buffer->draw.gfx_desc_sets[0] = &tmp_set;
   PVR_PER_ARCH(CmdPushConstants2KHR)(cb_h, &pci);
   PVR_PER_ARCH(CmdDraw)(cb_h, 4U, 1U, 0U, 0U);

   PVR_PER_ARCH(DestroyImageView)(dev_h, src_iv, NULL);

   cmd_buffer->draw = saved_draw;
   cmd_buffer->vk.dynamic_graphics_state = saved_dyn;
   cmd_buffer->syncing_fbcdc_shadows = saved_syncing;
   cmd_buffer->xfb.active = saved_xfb;
   return cmd_buffer->status == VK_SUCCESS;
}

bool pvr_volcanic_try_gpu_fbcdc_i2i(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_image *src_img,
   struct pvr_image *dst_img,
   const VkImageCopy2 *r)
{
   if (!src_img || !dst_img || !src_img->vma || !src_img->vma->bo ||
       !dst_img->vma || !dst_img->vma->bo ||
       src_img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       dst_img->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       !pvr_volcanic_fbcdc_layout_ok(src_img) ||
       !pvr_volcanic_fbcdc_layout_ok(dst_img) ||
       src_img->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst_img->vk.image_type != VK_IMAGE_TYPE_2D ||
       src_img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst_img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       r->extent.depth != 1U || r->srcOffset.z != 0 || r->dstOffset.z != 0 ||
       r->srcOffset.x < 0 || r->srcOffset.y < 0 ||
       r->dstOffset.x < 0 || r->dstOffset.y < 0 ||
       r->srcSubresource.mipLevel >= src_img->vk.mip_levels ||
       r->dstSubresource.mipLevel >= dst_img->vk.mip_levels)
      return false;

   const bool src_is_ds = pvr_volcanic_fbcdc_is_depth_fmt(src_img->vk.format) ||
                          pvr_volcanic_fbcdc_is_stencil_fmt(src_img->vk.format);
   const bool dst_is_ds = pvr_volcanic_fbcdc_is_depth_fmt(dst_img->vk.format) ||
                          pvr_volcanic_fbcdc_is_stencil_fmt(dst_img->vk.format);
   const VkImageAspectFlags src_aspect = r->srcSubresource.aspectMask;
   const VkImageAspectFlags dst_aspect = r->dstSubresource.aspectMask;
   if (src_aspect != dst_aspect ||
       ((src_is_ds || dst_is_ds) && src_img->vk.format != dst_img->vk.format))
      return false;

   const VkImageAspectFlags valid_aspects =
      pvr_volcanic_fbcdc_valid_aspects(src_img->vk.format);
   if (src_aspect == 0U || (src_aspect & ~valid_aspects) != 0U)
      return false;

   const bool combined_ds =
      src_aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
   if (!combined_ds && !util_is_power_of_two_nonzero(src_aspect))
      return false;

   const bool is_depth = src_aspect == VK_IMAGE_ASPECT_DEPTH_BIT;
   const bool is_stencil = src_aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   const bool is_ds = is_depth || is_stencil || combined_ds;

   VkFormat src_view_fmt = pvr_volcanic_fbcdc_linear_view_format(src_img->vk.format);
   VkFormat dst_view_fmt = pvr_volcanic_fbcdc_linear_view_format(dst_img->vk.format);
   uint32_t src_mode = 0U, src_bpp = 0U, dst_mode = 0U, dst_bpp = 0U;
   if (combined_ds) {
      if (!pvr_volcanic_fbcdc_copy_mode_for_aspect(src_img->vk.format,
                                                   VK_IMAGE_ASPECT_DEPTH_BIT,
                                                   &src_mode, &src_bpp) ||
          !pvr_volcanic_fbcdc_copy_mode_for_aspect(dst_img->vk.format,
                                                   VK_IMAGE_ASPECT_DEPTH_BIT,
                                                   &dst_mode, &dst_bpp))
         return false;
   } else if (!pvr_volcanic_fbcdc_copy_mode_for_aspect(src_img->vk.format,
                                                       src_aspect, &src_mode, &src_bpp) ||
              !pvr_volcanic_fbcdc_copy_mode_for_aspect(dst_img->vk.format,
                                                       dst_aspect, &dst_mode, &dst_bpp) ||
              src_bpp != dst_bpp ||
              !(src_mode == dst_mode || (src_mode <= 1U && dst_mode <= 1U))) {
      if (is_ds ||
          !fbcdc_int_copy_views(src_img, dst_img, &src_view_fmt, &dst_view_fmt))
         return false;
      src_mode = dst_mode = PVR_VOLCANIC_FBCDC_INT_MODE_BASE;
   }

   const uint32_t src_layers = bounded_count(
      r->srcSubresource.baseArrayLayer, r->srcSubresource.layerCount,
      src_img->vk.array_layers);
   const uint32_t dst_layers = bounded_count(
      r->dstSubresource.baseArrayLayer, r->dstSubresource.layerCount,
      dst_img->vk.array_layers);
   const uint32_t layers = MIN2(src_layers, dst_layers);
   const VkExtent3D src_ext =
      vk_image_mip_level_extent(&src_img->vk, r->srcSubresource.mipLevel);
   const VkExtent3D dst_ext =
      vk_image_mip_level_extent(&dst_img->vk, r->dstSubresource.mipLevel);
   const uint32_t w = r->extent.width;
   const uint32_t h = r->extent.height;
   if (layers == 0U || w == 0U || h == 0U ||
       (uint32_t)r->srcOffset.x > src_ext.width ||
       w > src_ext.width - (uint32_t)r->srcOffset.x ||
       (uint32_t)r->srcOffset.y > src_ext.height ||
       h > src_ext.height - (uint32_t)r->srcOffset.y ||
       (uint32_t)r->dstOffset.x > dst_ext.width ||
       w > dst_ext.width - (uint32_t)r->dstOffset.x ||
       (uint32_t)r->dstOffset.y > dst_ext.height ||
       h > dst_ext.height - (uint32_t)r->dstOffset.y)
      return false;

   if (src_img == dst_img) {
      const uint32_t src_base = r->srcSubresource.baseArrayLayer;
      const uint32_t dst_base = r->dstSubresource.baseArrayLayer;
      if (src_base <= dst_base ? layers > dst_base - src_base
                               : layers > src_base - dst_base)
         return false;
   }

   /* Full-cover copies of matching internal FBCDC D24S8 (D|S), S8, and
    * split-plane D32S8 stencil images copy header + payload directly in one
    * compute pass instead of running 8-pass stencil feedback draws.
    * Combined D32S8 D|S copies recurse into DEPTH then STENCIL, so enabling
    * the split-plane stencil raw path also accelerates D|S copies.
    */
   const bool split_ds_stencil =
      is_stencil && src_img->fbcdc.split_ds && dst_img->fbcdc.split_ds &&
      src_img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT &&
      dst_img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT;
   if (((combined_ds && src_img->vk.format == VK_FORMAT_D24_UNORM_S8_UINT) ||
        (is_stencil && src_img->vk.format == VK_FORMAT_S8_UINT) ||
        split_ds_stencil) &&
       pvr_volcanic_try_gpu_fbcdc_raw_i2i(cmd_buffer, src_img, dst_img, r,
                                          split_ds_stencil))
      return true;

   struct pvr_device *device = cmd_buffer->device;

   if (combined_ds) {
      const bool ds_layered =
         layers > 1U && layers <= 256U &&
         src_img->memlayout != PVR_MEMLAYOUT_LINEAR;
      if (pvr_volcanic_get_fbcdc_i2i_pipeline(device, dst_view_fmt,
                                              VK_IMAGE_ASPECT_DEPTH_BIT,
                                              ds_layered) == VK_NULL_HANDLE ||
          pvr_volcanic_get_fbcdc_i2i_pipeline(device, dst_view_fmt,
                                              VK_IMAGE_ASPECT_STENCIL_BIT,
                                              ds_layered) == VK_NULL_HANDLE)
         return false;
      VkImageCopy2 sub = *r;
      sub.srcSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
      sub.dstSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
      if (!pvr_volcanic_try_gpu_fbcdc_i2i(cmd_buffer, src_img, dst_img, &sub))
         return false;
      sub.srcSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
      sub.dstSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
      return pvr_volcanic_try_gpu_fbcdc_i2i(cmd_buffer, src_img, dst_img, &sub);
   }

   const int32_t dx0 = r->dstOffset.x;
   const int32_t dy0 = r->dstOffset.y;
   const bool full_cover =
      dx0 == 0 && dy0 == 0 &&
      w == dst_ext.width && h == dst_ext.height;
   /* Single-pass layered rendering handles full-cover color and all D/S
    * copies when the source supports 2D_ARRAY TPU sampling (non-linear).
    */
   const bool layered =
      layers > 1U && layers <= 256U && (full_cover || is_ds) &&
      src_img->memlayout != PVR_MEMLAYOUT_LINEAR;

   VkPipeline pipe =
      pvr_volcanic_get_fbcdc_i2i_pipeline(device, dst_view_fmt, src_aspect, layered);
   if (pipe == VK_NULL_HANDLE)
      return false;

   struct {
      float dst_ndc[4];
      float src_uv[4];
      int32_t off_x;
      int32_t off_y;
      uint32_t swiz_mode;
   } pc = {
      .dst_ndc = {
         2.0f * (float)dx0 / (float)dst_ext.width - 1.0f,
         2.0f * (float)dy0 / (float)dst_ext.height - 1.0f,
         2.0f * (float)w / (float)dst_ext.width,
         2.0f * (float)h / (float)dst_ext.height,
      },
      .off_x = r->srcOffset.x - dx0,
      .off_y = r->srcOffset.y - dy0,
      .swiz_mode = (src_mode != dst_mode) ? 1U : 0U,
   };

   const struct pvr_volcanic_draw_state saved_draw = cmd_buffer->draw;
   const struct vk_dynamic_graphics_state saved_dyn =
      cmd_buffer->vk.dynamic_graphics_state;

   VkDevice dev_h = pvr_device_to_handle(device);
   VkCommandBuffer cb_h = pvr_volcanic_cmd_buffer_to_handle(cmd_buffer);
   VK_FROM_HANDLE(pvr_descriptor_set_layout, dsl, device->volcanic.blit_dsl);

   const VkViewport vp = {
      .x = 0.0f,
      .y = 0.0f,
      .width = (float)dst_ext.width,
      .height = (float)dst_ext.height,
      .minDepth = 0.0f,
      .maxDepth = 1.0f,
   };
   const VkRect2D scissor = {
      .offset = { dx0, dy0 },
      .extent = { w, h },
   };
   VkSampler smp = device->volcanic.blit_samplers[0];

   const uint32_t pass_count = layered ? 1U : layers;
   const uint32_t pass_layers = layered ? layers : 1U;
   for (uint32_t l = 0U; l < pass_count; l++) {
      const VkImageViewCreateInfo src_ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = pvr_image_to_handle(src_img),
         .viewType = layered ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                             : VK_IMAGE_VIEW_TYPE_2D,
         .format = src_view_fmt,
         .subresourceRange = {
            .aspectMask = src_aspect,
            .baseMipLevel = r->srcSubresource.mipLevel,
            .levelCount = 1U,
            .baseArrayLayer = r->srcSubresource.baseArrayLayer + l,
            .layerCount = pass_layers,
         },
      };
      const VkImageViewCreateInfo dst_ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = pvr_image_to_handle(dst_img),
         .viewType = layered ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                             : VK_IMAGE_VIEW_TYPE_2D,
         .format = dst_view_fmt,
         .subresourceRange = {
            .aspectMask = dst_aspect,
            .baseMipLevel = r->dstSubresource.mipLevel,
            .levelCount = 1U,
            .baseArrayLayer = r->dstSubresource.baseArrayLayer + l,
            .layerCount = pass_layers,
         },
      };
      VkImageView src_iv = VK_NULL_HANDLE, dst_iv = VK_NULL_HANDLE;
      if (PVR_PER_ARCH(CreateImageView)(dev_h, &src_ivci, NULL, &src_iv) != VK_SUCCESS ||
          PVR_PER_ARCH(CreateImageView)(dev_h, &dst_ivci, NULL, &dst_iv) != VK_SUCCESS) {
         if (src_iv != VK_NULL_HANDLE)
            PVR_PER_ARCH(DestroyImageView)(dev_h, src_iv, NULL);
         if (dst_iv != VK_NULL_HANDLE)
            PVR_PER_ARCH(DestroyImageView)(dev_h, dst_iv, NULL);
         cmd_buffer->draw = saved_draw;
         cmd_buffer->vk.dynamic_graphics_state = saved_dyn;
         return false;
      }

      uint8_t tmp_storage[256] = { 0 };
      struct pvr_descriptor_set tmp_set = {
         .layout = dsl,
         .mapping = tmp_storage,
         .update_gen = ++cmd_buffer->desc_tmpl_gen_next,
      };
      const VkDescriptorImageInfo img_info = {
         .sampler = smp,
         .imageView = src_iv,
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      const VkWriteDescriptorSet wds = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0U,
         .descriptorCount = 1U,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &img_info,
      };
      pvr_volcanic_write_descriptor_set(device, &tmp_set, &wds);

      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = dst_iv,
         .imageLayout = is_ds ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                              : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = (is_stencil && full_cover) ? VK_ATTACHMENT_LOAD_OP_CLEAR
                   : (full_cover ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                                 : VK_ATTACHMENT_LOAD_OP_LOAD),
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = { { 0, 0 }, { dst_ext.width, dst_ext.height } },
         .layerCount = pass_layers,
         .colorAttachmentCount = is_ds ? 0U : 1U,
         .pColorAttachments = is_ds ? NULL : &att,
         .pDepthAttachment = is_depth ? &att : NULL,
         .pStencilAttachment = is_stencil ? &att : NULL,
      };

      PVR_PER_ARCH(CmdBeginRendering)(cb_h, &ri);
      PVR_PER_ARCH(CmdBindPipeline)(cb_h, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vk_common_CmdSetViewport(cb_h, 0U, 1U, &vp);
      vk_common_CmdSetScissor(cb_h, 0U, 1U, &scissor);
      cmd_buffer->draw.gfx_desc_sets[0] = &tmp_set;
      const VkPushConstantsInfoKHR pci = {
         .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
         .layout = device->volcanic.fbcdc_i2i_pl,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
         .offset = 0U,
         .size = sizeof(pc),
         .pValues = &pc,
      };
      PVR_PER_ARCH(CmdPushConstants2KHR)(cb_h, &pci);
      if (is_stencil) {
         if (!full_cover) {
            vk_common_CmdSetStencilReference(cb_h, VK_STENCIL_FACE_FRONT_AND_BACK, 0U);
            vk_common_CmdSetStencilWriteMask(cb_h, VK_STENCIL_FACE_FRONT_AND_BACK, 0xffU);
            PVR_PER_ARCH(CmdDraw)(cb_h, 4U, pass_layers, 0U, 0U);
         }
         vk_common_CmdSetStencilReference(cb_h, VK_STENCIL_FACE_FRONT_AND_BACK, 0xffU);
         for (uint32_t bit = 1U; bit <= 0x80U; bit <<= 1) {
            vk_common_CmdSetStencilWriteMask(cb_h, VK_STENCIL_FACE_FRONT_AND_BACK, bit);
            PVR_PER_ARCH(CmdDraw)(cb_h, 4U, pass_layers, 0U,
                                  layered ? (bit << 8) : bit);
         }
      } else {
         PVR_PER_ARCH(CmdDraw)(cb_h, 4U, pass_layers, 0U, 0U);
      }
      pvr_volcanic_cmd_end_rendering_now(cmd_buffer);

      PVR_PER_ARCH(DestroyImageView)(dev_h, src_iv, NULL);
      PVR_PER_ARCH(DestroyImageView)(dev_h, dst_iv, NULL);
   }

   cmd_buffer->draw = saved_draw;
   cmd_buffer->vk.dynamic_graphics_state = saved_dyn;
   return true;
}
