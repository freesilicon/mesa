/*
 * Copyright © 2026 Imagination Technologies Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_ANDROID_H
#define PVR_ANDROID_H

#include "vulkan/vulkan.h"

struct pvr_device;
struct pvr_device_memory;
struct pvr_image;

#ifdef VK_USE_PLATFORM_ANDROID_KHR

VkResult pvr_android_image_init(struct pvr_device *device,
                                struct pvr_image *image,
                                const VkImageCreateInfo *pCreateInfo,
                                const VkAllocationCallbacks *pAllocator);

VkResult pvr_android_bind_image_memory(struct pvr_device *device,
                                       struct pvr_image *image,
                                       const VkBindImageMemoryInfo *info,
                                       struct pvr_device_memory **mem,
                                       VkDeviceSize *offset);

#   if ANDROID_API_LEVEL >= 26
uint64_t pvr_android_get_ahb_usage(VkFormat format,
                                   VkImageCreateFlags flags,
                                   VkImageUsageFlags usage);

VkResult pvr_android_import_ahb(struct pvr_device *device,
                                struct pvr_device_memory *mem,
                                const VkMemoryAllocateInfo *info,
                                VkDeviceSize aligned_alloc_size);
#   endif

#endif /* VK_USE_PLATFORM_ANDROID_KHR */

#endif /* PVR_ANDROID_H */
