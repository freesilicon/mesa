/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Safe no-op stubs for Vulkan entrypoints that are unimplemented on
 * Volcanic. These exist so that callers that probe dispatch pointers (for
 * example Zink during zink_create_screen() or GLES 3.0 context creation)
 * never jump through a NULL function pointer. The real implementations
 * live in the Rogue-only pvr_arch_*.c files, which are not compiled into
 * libpowervr_volcanic.a.
 */

#include <stdint.h>
#include <vulkan/vulkan.h>

#include "pvr_entrypoints.h"
#include "pvr_macros.h"
#include "util/log.h"

void PVR_PER_ARCH(CmdBindTransformFeedbackBuffersEXT)(
   VkCommandBuffer commandBuffer,
   uint32_t firstBinding,
   uint32_t bindingCount,
   const VkBuffer *pBuffers,
   const VkDeviceSize *pOffsets,
   const VkDeviceSize *pSizes)
{
   (void)commandBuffer;
   (void)firstBinding;
   (void)bindingCount;
   (void)pBuffers;
   (void)pOffsets;
   (void)pSizes;
   pvr_finishme("Volcanic CmdBindTransformFeedbackBuffersEXT unimplemented");
}

void PVR_PER_ARCH(CmdBeginTransformFeedbackEXT)(
   VkCommandBuffer commandBuffer,
   uint32_t firstCounterBuffer,
   uint32_t counterBufferCount,
   const VkBuffer *pCounterBuffers,
   const VkDeviceSize *pCounterBufferOffsets)
{
   (void)commandBuffer;
   (void)firstCounterBuffer;
   (void)counterBufferCount;
   (void)pCounterBuffers;
   (void)pCounterBufferOffsets;
   pvr_finishme("Volcanic CmdBeginTransformFeedbackEXT unimplemented");
}

void PVR_PER_ARCH(CmdEndTransformFeedbackEXT)(
   VkCommandBuffer commandBuffer,
   uint32_t firstCounterBuffer,
   uint32_t counterBufferCount,
   const VkBuffer *pCounterBuffers,
   const VkDeviceSize *pCounterBufferOffsets)
{
   (void)commandBuffer;
   (void)firstCounterBuffer;
   (void)counterBufferCount;
   (void)pCounterBuffers;
   (void)pCounterBufferOffsets;
   pvr_finishme("Volcanic CmdEndTransformFeedbackEXT unimplemented");
}

void PVR_PER_ARCH(CmdBeginQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                            VkQueryPool queryPool,
                                            uint32_t query,
                                            VkQueryControlFlags flags,
                                            uint32_t index)
{
   (void)commandBuffer;
   (void)queryPool;
   (void)query;
   (void)flags;
   (void)index;
   pvr_finishme("Volcanic CmdBeginQueryIndexedEXT unimplemented");
}

void PVR_PER_ARCH(CmdEndQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                          VkQueryPool queryPool,
                                          uint32_t query,
                                          uint32_t index)
{
   (void)commandBuffer;
   (void)queryPool;
   (void)query;
   (void)index;
   pvr_finishme("Volcanic CmdEndQueryIndexedEXT unimplemented");
}

void PVR_PER_ARCH(CmdResetQueryPool)(VkCommandBuffer commandBuffer,
                                     VkQueryPool queryPool,
                                     uint32_t firstQuery,
                                     uint32_t queryCount)
{
   (void)commandBuffer;
   (void)queryPool;
   (void)firstQuery;
   (void)queryCount;
   pvr_finishme("Volcanic CmdResetQueryPool unimplemented");
}

void PVR_PER_ARCH(CmdCopyQueryPoolResults)(VkCommandBuffer commandBuffer,
                                           VkQueryPool queryPool,
                                           uint32_t firstQuery,
                                           uint32_t queryCount,
                                           VkBuffer dstBuffer,
                                           VkDeviceSize dstOffset,
                                           VkDeviceSize stride,
                                           VkQueryResultFlags flags)
{
   (void)commandBuffer;
   (void)queryPool;
   (void)firstQuery;
   (void)queryCount;
   (void)dstBuffer;
   (void)dstOffset;
   (void)stride;
   (void)flags;
   pvr_finishme("Volcanic CmdCopyQueryPoolResults unimplemented");
}

void PVR_PER_ARCH(CmdDrawIndirect)(VkCommandBuffer commandBuffer,
                                   VkBuffer buffer,
                                   VkDeviceSize offset,
                                   uint32_t drawCount,
                                   uint32_t stride)
{
   (void)commandBuffer;
   (void)buffer;
   (void)offset;
   (void)drawCount;
   (void)stride;
   pvr_finishme("Volcanic CmdDrawIndirect unimplemented");
}

void PVR_PER_ARCH(CmdDrawIndexedIndirect)(VkCommandBuffer commandBuffer,
                                          VkBuffer buffer,
                                          VkDeviceSize offset,
                                          uint32_t drawCount,
                                          uint32_t stride)
{
   (void)commandBuffer;
   (void)buffer;
   (void)offset;
   (void)drawCount;
   (void)stride;
   pvr_finishme("Volcanic CmdDrawIndexedIndirect unimplemented");
}

void PVR_PER_ARCH(GetRenderingAreaGranularity)(
   VkDevice device,
   const VkRenderingAreaInfoKHR *pRenderingAreaInfo,
   VkExtent2D *pGranularity)
{
   (void)device;
   (void)pRenderingAreaInfo;
   pGranularity->width = 1;
   pGranularity->height = 1;
   pvr_finishme("Volcanic GetRenderingAreaGranularity unimplemented");
}

void PVR_PER_ARCH(CmdClearDepthStencilImage)(
   VkCommandBuffer commandBuffer,
   VkImage image,
   VkImageLayout imageLayout,
   const VkClearDepthStencilValue *pDepthStencil,
   uint32_t rangeCount,
   const VkImageSubresourceRange *pRanges)
{
   (void)commandBuffer;
   (void)image;
   (void)imageLayout;
   (void)pDepthStencil;
   (void)rangeCount;
   (void)pRanges;
   pvr_finishme("Volcanic CmdClearDepthStencilImage unimplemented");
}

void PVR_PER_ARCH(CmdDrawIndirectByteCountEXT)(VkCommandBuffer commandBuffer,
                                               uint32_t drawCount,
                                               uint32_t firstInstance,
                                               VkBuffer counterBuffer,
                                               VkDeviceSize counterBufferOffset,
                                               uint32_t counterOffset,
                                               uint32_t vertexStride)
{
   (void)commandBuffer;
   (void)drawCount;
   (void)firstInstance;
   (void)counterBuffer;
   (void)counterBufferOffset;
   (void)counterOffset;
   (void)vertexStride;
   pvr_finishme("Volcanic CmdDrawIndirectByteCountEXT unimplemented");
}

void PVR_PER_ARCH(CmdExecuteCommands)(VkCommandBuffer commandBuffer,
                                      uint32_t commandBufferCount,
                                      const VkCommandBuffer *pCommandBuffers)
{
   (void)commandBuffer;
   (void)commandBufferCount;
   (void)pCommandBuffers;
   pvr_finishme("Volcanic CmdExecuteCommands unimplemented");
}

void PVR_PER_ARCH(CmdPushDescriptorSet2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   (void)commandBuffer;
   (void)pPushDescriptorSetInfo;
   pvr_finishme("Volcanic CmdPushDescriptorSet2KHR unimplemented");
}

void PVR_PER_ARCH(CmdPushDescriptorSetWithTemplate2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetWithTemplateInfoKHR *pPushDescriptorSetInfo)
{
   (void)commandBuffer;
   (void)pPushDescriptorSetInfo;
   pvr_finishme("Volcanic CmdPushDescriptorSetWithTemplate2KHR unimplemented");
}

void PVR_PER_ARCH(CmdResolveImage2)(VkCommandBuffer commandBuffer,
                                    const VkResolveImageInfo2 *pResolveImageInfo)
{
   (void)commandBuffer;
   (void)pResolveImageInfo;
   pvr_finishme("Volcanic CmdResolveImage2 unimplemented");
}

void PVR_PER_ARCH(CmdSetDepthBounds)(VkCommandBuffer commandBuffer,
                                     float minDepthBounds,
                                     float maxDepthBounds)
{
   (void)commandBuffer;
   (void)minDepthBounds;
   (void)maxDepthBounds;
   mesa_logd("No support for depth bounds testing.");
}

void PVR_PER_ARCH(CmdWriteTimestamp2)(VkCommandBuffer commandBuffer,
                                      VkPipelineStageFlags2 stage,
                                      VkQueryPool queryPool,
                                      uint32_t query)
{
   (void)commandBuffer;
   (void)stage;
   (void)queryPool;
   (void)query;
   pvr_finishme("Volcanic CmdWriteTimestamp2 unimplemented");
}
