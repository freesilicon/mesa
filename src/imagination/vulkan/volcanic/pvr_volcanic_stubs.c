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
