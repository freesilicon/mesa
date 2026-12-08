/*
 * Copyright © 2026 Imagination Technologies Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifdef VK_USE_PLATFORM_ANDROID_KHR

#   include "pvr_android.h"

#   include <dlfcn.h>
#   include <errno.h>
#   include <limits.h>
#   include <linux/dma-buf.h>
#   include <stdbool.h>
#   include <stdint.h>
#   include <string.h>
#   include <sys/ioctl.h>
#   include <sys/mman.h>
#   include <sys/stat.h>
#   include <unistd.h>

#   include "c11/threads.h"
#   include "drm-uapi/drm_fourcc.h"
#   include "pvr_device.h"
#   include "pvr_entrypoints.h"
#   include "pvr_formats.h"
#   include "pvr_image.h"
#   include "pvr_physical_device.h"
#   include "pvr_winsys.h"
#   include "util/log.h"
#   include "util/macros.h"
#   include "util/u_math.h"
#   include "vk_android.h"
#   include "vk_enum_defines.h"
#   include "vk_format.h"
#   include "vk_log.h"
#   include "vk_util.h"
#   include "vulkan/vk_android_native_buffer.h"

#   include <cutils/native_handle.h>
#   include <hardware/gralloc.h>
#   if ANDROID_API_LEVEL >= 26
#      include <android/hardware_buffer.h>
#      include <hardware/gralloc1.h>
#   endif

/* Standard Android HAL pixel formats not always exposed in older NDK headers. */
#   ifndef HAL_PIXEL_FORMAT_YV12
#      define HAL_PIXEL_FORMAT_YV12 0x32315659U
#   endif
#   ifndef HAL_PIXEL_FORMAT_YCrCb_420_SP
#      define HAL_PIXEL_FORMAT_YCrCb_420_SP 0x11U
#   endif
#   ifndef HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED
#      define HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED 0x22U
#   endif
#   ifndef HAL_PIXEL_FORMAT_YCbCr_420_888
#      define HAL_PIXEL_FORMAT_YCbCr_420_888 0x23U
#   endif
#   ifndef HAL_PIXEL_FORMAT_YCBCR_P010
#      define HAL_PIXEL_FORMAT_YCBCR_P010 0x36U
#   endif

#   if ANDROID_API_LEVEL >= 26
#      ifndef AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER
#         define AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER \
            AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT
#      endif
#      ifndef AHARDWAREBUFFER_USAGE_FRONT_BUFFER
#         define AHARDWAREBUFFER_USAGE_FRONT_BUFFER (1ULL << 32)
#      endif
#   endif

/* Dual-FD gralloc shared metadata dma-buf layout constants. */
#   define PVR_GRALLOC_META_MIN_SIZE 0x3320U
#   define PVR_GRALLOC_META_OFF_WIDTH 0x6cU
#   define PVR_GRALLOC_META_OFF_HEIGHT 0x70U
#   define PVR_GRALLOC_META_OFF_LAYER_COUNT 0x74U
#   define PVR_GRALLOC_META_OFF_USAGE 0x78U
#   define PVR_GRALLOC_META_OFF_PIXEL_FORMAT_ENUM 0x8cU
#   define PVR_GRALLOC_META_OFF_PIXEL_PAYLOAD_BYTES 0xa0U
#   define PVR_GRALLOC_META_OFF_PLANES 0xa8U
#   define PVR_GRALLOC_META_PLANE_STRIDE 0x58U
#   define PVR_GRALLOC_META_PLANE_MAX 4U
#   define PVR_GRALLOC_META_OFF_CHROMA_SITING 0x3308U
#   define PVR_GRALLOC_META_OFF_COMPRESSION 0x3310U

#   define PVR_GRALLOC_PLANE_OFF_OFFSET 0x00U
#   define PVR_GRALLOC_PLANE_OFF_SAMPLE_OFFSET 0x08U
#   define PVR_GRALLOC_PLANE_OFF_SAMPLE_INC_BITS 0x10U
#   define PVR_GRALLOC_PLANE_OFF_STRIDE 0x18U
#   define PVR_GRALLOC_PLANE_OFF_WIDTH_SAMPLES 0x20U
#   define PVR_GRALLOC_PLANE_OFF_HEIGHT_SAMPLES 0x28U
#   define PVR_GRALLOC_PLANE_OFF_HEADER_SIZE 0x30U
#   define PVR_GRALLOC_PLANE_OFF_BODY_SIZE 0x38U
#   define PVR_GRALLOC_PLANE_OFF_TOTAL_SIZE 0x40U
#   define PVR_GRALLOC_PLANE_OFF_H_SUBSAMPLING 0x48U
#   define PVR_GRALLOC_PLANE_OFF_V_SUBSAMPLING 0x50U

/* DRM format modifiers decoded from the dual-FD metadata compression field. */
#   define PVR_MOD_ARM_AFBC_BASE 0x0800000000000001ULL
#   define PVR_MOD_FBCDC_8x8_V14 0x9200000000000022ULL
#   define PVR_MOD_FBCDC_16x4_V14 0x9200000000000027ULL
#   define PVR_MOD_FBCDC_32x2_V14 0x920000000000002cULL
#   define PVR_MOD_FBCDC_LOSSY50_8x8_V14 0x9200000000000025ULL
#   define PVR_MOD_FBCDC_LOSSY50_16x4_V14 0x920000000000002aULL

struct pvr_gralloc_meta_plane {
   int64_t offset;
   int64_t sample_offset;
   int64_t sample_inc_bits;
   int64_t stride;
   int64_t width_samples;
   int64_t height_samples;
   int64_t header_size;
   int64_t body_size;
   int64_t total_size;
   int64_t h_subsampling;
   int64_t v_subsampling;
};

struct pvr_gralloc_meta {
   uint32_t width;
   uint32_t height;
   uint32_t layer_count;
   uint32_t pixel_format_enum;
   uint64_t usage;
   uint64_t pixel_payload_bytes;
   uint64_t chroma_siting;
   uint64_t compression_enum;
   uint64_t drm_modifier;
   uint32_t plane_count;
   struct pvr_gralloc_meta_plane planes[PVR_GRALLOC_META_PLANE_MAX];
};

static inline uint32_t pvr_read_u32_unaligned(const uint8_t *base, size_t off)
{
   uint32_t val;
   memcpy(&val, base + off, sizeof(val));
   return val;
}

static inline uint64_t pvr_read_u64_unaligned(const uint8_t *base, size_t off)
{
   uint64_t val;
   memcpy(&val, base + off, sizeof(val));
   return val;
}

static inline int64_t pvr_read_i64_unaligned(const uint8_t *base, size_t off)
{
   int64_t val;
   memcpy(&val, base + off, sizeof(val));
   return val;
}

static uint64_t pvr_gralloc_compression_to_modifier(uint64_t compression_enum)
{
   switch (compression_enum) {
   case 0:
      return DRM_FORMAT_MOD_LINEAR;
   case 2:
      return PVR_MOD_ARM_AFBC_BASE;
   case 3:
      return PVR_MOD_FBCDC_8x8_V14;
   case 4:
      return PVR_MOD_FBCDC_16x4_V14;
   case 5:
      return PVR_MOD_FBCDC_32x2_V14;
   case 6:
      return PVR_MOD_FBCDC_LOSSY50_8x8_V14;
   case 7:
      return PVR_MOD_FBCDC_LOSSY50_16x4_V14;
   default:
      return DRM_FORMAT_MOD_INVALID;
   }
}

static int64_t pvr_fd_get_size(int fd)
{
   if (fd < 0)
      return -1;

   off_t size = lseek(fd, 0, SEEK_END);
   if (size > 0)
      return (int64_t)size;

   struct stat st;
   if (fstat(fd, &st) == 0 && st.st_size > 0)
      return (int64_t)st.st_size;

   return -1;
}

/* Read a dual-FD native_handle_t shared metadata dma-buf without linking
 * private gralloc or mapper libraries.
 *
 * Returns true if the handle matches the dual-FD metadata wire format and the
 * metadata buffer was successfully mapped and validated; returns false to allow
 * standard linear gralloc fallback when the handle has another layout or when
 * the metadata FD cannot be mapped in the current sandbox domain.
 */
static bool pvr_android_read_dual_fd_metadata(const native_handle_t *handle,
                                              uint32_t expected_width,
                                              uint32_t expected_height,
                                              struct pvr_gralloc_meta *out)
{
   if (!handle || handle->version != (int)sizeof(native_handle_t) ||
       handle->numFds != 2 || handle->numInts != 1) {
      return false;
   }

   const int pixel_fd = handle->data[0];
   const int meta_fd = handle->data[1];
   const int is_dry = handle->data[2];
   if (pixel_fd < 0 || meta_fd < 0 || is_dry != 0)
      return false;

   struct stat st;
   if (fstat(meta_fd, &st) != 0 || st.st_size < (off_t)PVR_GRALLOC_META_MIN_SIZE)
      return false;

   struct dma_buf_sync sync_start = {
      .flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ,
   };
   (void)ioctl(meta_fd, DMA_BUF_IOCTL_SYNC, &sync_start);

   void *map = mmap(NULL, PVR_GRALLOC_META_MIN_SIZE, PROT_READ, MAP_SHARED,
                    meta_fd, 0);
   if (map == MAP_FAILED) {
      struct dma_buf_sync sync_end = {
         .flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ,
      };
      (void)ioctl(meta_fd, DMA_BUF_IOCTL_SYNC, &sync_end);
      return false;
   }

   const uint8_t *base = (const uint8_t *)map;
   struct pvr_gralloc_meta meta = { 0 };

   meta.width = pvr_read_u32_unaligned(base, PVR_GRALLOC_META_OFF_WIDTH);
   meta.height = pvr_read_u32_unaligned(base, PVR_GRALLOC_META_OFF_HEIGHT);
   meta.layer_count =
      pvr_read_u32_unaligned(base, PVR_GRALLOC_META_OFF_LAYER_COUNT);
   meta.usage = pvr_read_u64_unaligned(base, PVR_GRALLOC_META_OFF_USAGE);
   meta.pixel_format_enum =
      pvr_read_u32_unaligned(base, PVR_GRALLOC_META_OFF_PIXEL_FORMAT_ENUM);
   meta.pixel_payload_bytes =
      pvr_read_u64_unaligned(base, PVR_GRALLOC_META_OFF_PIXEL_PAYLOAD_BYTES);
   meta.chroma_siting =
      pvr_read_u64_unaligned(base, PVR_GRALLOC_META_OFF_CHROMA_SITING);
   meta.compression_enum =
      pvr_read_u64_unaligned(base, PVR_GRALLOC_META_OFF_COMPRESSION);
   meta.drm_modifier =
      pvr_gralloc_compression_to_modifier(meta.compression_enum);

   for (uint32_t p = 0; p < PVR_GRALLOC_META_PLANE_MAX; p++) {
      const size_t poff =
         PVR_GRALLOC_META_OFF_PLANES + (size_t)p * PVR_GRALLOC_META_PLANE_STRIDE;
      struct pvr_gralloc_meta_plane *pl = &meta.planes[p];

      pl->offset = pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_OFFSET);
      pl->sample_offset =
         pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_SAMPLE_OFFSET);
      pl->sample_inc_bits =
         pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_SAMPLE_INC_BITS);
      pl->stride = pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_STRIDE);
      pl->width_samples =
         pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_WIDTH_SAMPLES);
      pl->height_samples =
         pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_HEIGHT_SAMPLES);
      pl->header_size =
         pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_HEADER_SIZE);
      pl->body_size =
         pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_BODY_SIZE);
      pl->total_size =
         pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_TOTAL_SIZE);
      pl->h_subsampling =
         pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_H_SUBSAMPLING);
      pl->v_subsampling =
         pvr_read_i64_unaligned(base, poff + PVR_GRALLOC_PLANE_OFF_V_SUBSAMPLING);

      if (pl->stride > 0 && pl->total_size > 0)
         meta.plane_count = p + 1;
      else
         break;
   }

   struct dma_buf_sync sync_end = {
      .flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ,
   };
   (void)ioctl(meta_fd, DMA_BUF_IOCTL_SYNC, &sync_end);
   munmap(map, PVR_GRALLOC_META_MIN_SIZE);

   if (meta.width == 0 || meta.height == 0 || meta.layer_count == 0 ||
       meta.plane_count == 0) {
      return false;
   }

   if (expected_width > 0 && expected_height > 0 &&
       (meta.width != expected_width || meta.height != expected_height)) {
      return false;
   }

   for (uint32_t p = 0; p < meta.plane_count; p++) {
      if (meta.planes[p].offset < 0 || meta.planes[p].stride <= 0 ||
          meta.planes[p].total_size <= 0) {
         return false;
      }
   }

   *out = meta;
   return true;
}

#   if ANDROID_API_LEVEL >= 26
typedef const native_handle_t *(*pvr_ahb_get_native_handle_fn_t)(
   const struct AHardwareBuffer *);

static pvr_ahb_get_native_handle_fn_t pvr_ahb_get_native_handle_fn;

static void pvr_ahb_resolve_native_handle_once(void)
{
   void *sym = dlsym(RTLD_DEFAULT, "AHardwareBuffer_getNativeHandle");
   if (!sym) {
      void *h = dlopen("libnativewindow.so", RTLD_LAZY | RTLD_NOLOAD);
      if (!h)
         h = dlopen("libnativewindow.so", RTLD_LAZY);
      if (h)
         sym = dlsym(h, "AHardwareBuffer_getNativeHandle");
   }
   if (!sym) {
      void *h = dlopen("libandroid.so", RTLD_LAZY | RTLD_NOLOAD);
      if (!h)
         h = dlopen("libandroid.so", RTLD_LAZY);
      if (h)
         sym = dlsym(h, "AHardwareBuffer_getNativeHandle");
   }
   pvr_ahb_get_native_handle_fn = (pvr_ahb_get_native_handle_fn_t)sym;
}

static const native_handle_t *
pvr_ahb_get_native_handle(const struct AHardwareBuffer *ahb)
{
   static once_flag once = ONCE_FLAG_INIT;
   call_once(&once, pvr_ahb_resolve_native_handle_once);
   if (!pvr_ahb_get_native_handle_fn || !ahb)
      return NULL;
   return pvr_ahb_get_native_handle_fn(ahb);
}
#   endif /* ANDROID_API_LEVEL >= 26 */

static VkResult pvr_validate_gralloc_layout(
   const struct pvr_device *device,
   VkFormat format,
   VkExtent3D extent,
   uint32_t layers,
   int64_t fd_size,
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *mod)
{
   if (mod->drmFormatModifier != DRM_FORMAT_MOD_LINEAR) {
      return vk_errorf(device,
                       VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "Unsupported external modifier 0x%" PRIx64
                       " (only DRM_FORMAT_MOD_LINEAR is supported)",
                       mod->drmFormatModifier);
   }

   if (format == VK_FORMAT_UNDEFINED || vk_format_is_compressed(format))
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   const uint32_t plane_count = vk_format_get_plane_count(format);
   if (plane_count == 0 || plane_count > PVR_MAX_PLANE_COUNT ||
       mod->drmFormatModifierPlaneCount != plane_count) {
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(format);
   const unsigned align_px =
      pvr_get_pbe_stride_align(&device->pdevice->dev_info);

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

      if (layers > 1) {
         if (layout->arrayPitch != 0) {
            if (layout->arrayPitch < min_layer_size ||
                (layout->arrayPitch % cpp) != 0 ||
                layout->arrayPitch > UINT64_MAX / layers) {
               return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
            }
            total_plane_bytes = layout->arrayPitch * layers;
         } else {
            const uint64_t aligned_layer =
               align64(min_layer_size, device->ws->page_size);
            if (aligned_layer < min_layer_size ||
                aligned_layer > UINT64_MAX / layers) {
               return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
            }
            total_plane_bytes = aligned_layer * layers;
         }
      }

      if (layout->offset > UINT64_MAX - total_plane_bytes ||
          (fd_size > 0 && layout->offset + total_plane_bytes > (uint64_t)fd_size)) {
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }
   }

   return VK_SUCCESS;
}

static VkResult pvr_android_extract_handle_layout(
   const struct pvr_device *device,
   const native_handle_t *handle,
   VkFormat vk_format,
   uint32_t hal_format,
   VkExtent3D extent,
   uint32_t layers,
   int32_t fallback_pixel_stride,
   VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_out,
   VkSubresourceLayout layouts_out[PVR_MAX_PLANE_COUNT])
{
   if (!handle || handle->numFds < 1 || handle->data[0] < 0)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   memset(mod_out, 0, sizeof(*mod_out));
   memset(layouts_out, 0, sizeof(VkSubresourceLayout) * PVR_MAX_PLANE_COUNT);
   mod_out->sType =
      VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT;
   mod_out->pPlaneLayouts = layouts_out;

   const int64_t fd_size = pvr_fd_get_size(handle->data[0]);
   struct pvr_gralloc_meta meta;
   if (pvr_android_read_dual_fd_metadata(handle,
                                         extent.width,
                                         extent.height,
                                         &meta)) {
      if (meta.plane_count > PVR_MAX_PLANE_COUNT)
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

      mod_out->drmFormatModifier = meta.drm_modifier;
      mod_out->drmFormatModifierPlaneCount = meta.plane_count;

      uint64_t layer_pitch = 0;
      if (layers > 1) {
         if (meta.pixel_payload_bytes > 0 &&
             (meta.pixel_payload_bytes % layers) == 0) {
            layer_pitch = meta.pixel_payload_bytes / layers;
         } else if (fd_size > 0 && ((uint64_t)fd_size % layers) == 0) {
            layer_pitch = (uint64_t)fd_size / layers;
         }
      }

      for (uint32_t p = 0; p < meta.plane_count; p++) {
         layouts_out[p].offset = (VkDeviceSize)meta.planes[p].offset;
         layouts_out[p].rowPitch = (VkDeviceSize)meta.planes[p].stride;
         layouts_out[p].size = (VkDeviceSize)meta.planes[p].total_size;
         if (layers > 1) {
            layouts_out[p].arrayPitch =
               layer_pitch
                  ? layer_pitch
                  : align64(layouts_out[p].size, device->ws->page_size);
         }
      }

      /* YV12 orders planes as Y, V, U whereas Vulkan 3-plane 420 expects Y, U, V. */
      if (hal_format == HAL_PIXEL_FORMAT_YV12 && meta.plane_count == 3) {
         VkSubresourceLayout tmp = layouts_out[1];
         layouts_out[1] = layouts_out[2];
         layouts_out[2] = tmp;
      }

      return VK_SUCCESS;
   }

   /* Standard linear gralloc fallback using the caller-provided pixel stride. */
   if (vk_format == VK_FORMAT_UNDEFINED ||
       vk_format_get_plane_count(vk_format) != 1 ||
       vk_format_is_compressed(vk_format)) {
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   if (fallback_pixel_stride < 0 ||
       (uint32_t)fallback_pixel_stride < extent.width) {
      return vk_error(device,
                      VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
   }

   const uint32_t cpp = vk_format_get_blocksize(vk_format);
   if (cpp == 0 || (uint64_t)fallback_pixel_stride > UINT32_MAX / cpp) {
      return vk_error(device,
                      VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
   }

   const uint64_t row_pitch = (uint64_t)fallback_pixel_stride * cpp;
   if (row_pitch > UINT32_MAX / MAX2(extent.height, 1U)) {
      return vk_error(device,
                      VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
   }

   mod_out->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
   mod_out->drmFormatModifierPlaneCount = 1;
   layouts_out[0].offset = 0;
   layouts_out[0].rowPitch = row_pitch;
   layouts_out[0].size = row_pitch * extent.height;
   if (layers > 1) {
      const uint64_t aligned_layer =
         align64(layouts_out[0].size, device->ws->page_size);
      if (fd_size > 0 && ((uint64_t)fd_size % layers) == 0 &&
          (uint64_t)fd_size / layers >= layouts_out[0].size) {
         layouts_out[0].arrayPitch = (uint64_t)fd_size / layers;
      } else {
         layouts_out[0].arrayPitch = aligned_layer;
      }
   }

   return VK_SUCCESS;
}

static VkResult pvr_android_anb_image_init(struct pvr_device *device,
                                           struct pvr_image *image,
                                           const VkImageCreateInfo *pCreateInfo,
                                           const VkNativeBufferANDROID *anb)
{
   VkImageDrmFormatModifierExplicitCreateInfoEXT mod;
   VkSubresourceLayout layouts[PVR_MAX_PLANE_COUNT];
   VkImageCreateInfo info = *pCreateInfo;

   if (!anb || !anb->handle || anb->stride < 0)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   info.format = image->vk.format;

   VkResult result = pvr_android_extract_handle_layout(device,
                                                       anb->handle,
                                                       info.format,
                                                       (uint32_t)anb->format,
                                                       info.extent,
                                                       info.arrayLayers,
                                                       anb->stride,
                                                       &mod,
                                                       layouts);
   if (result != VK_SUCCESS)
      return result;

   const int64_t fd_size = pvr_fd_get_size(anb->handle->data[0]);
   result = pvr_validate_gralloc_layout(device,
                                        info.format,
                                        info.extent,
                                        info.arrayLayers,
                                        fd_size,
                                        &mod);
   if (result != VK_SUCCESS)
      return result;

   mod.pNext = pCreateInfo->pNext;
   info.tiling = image->vk.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   info.pNext = &mod;
   return pvr_image_init(device, &info, image);
}

VkResult pvr_android_image_init(struct pvr_device *device,
                                struct pvr_image *image,
                                const VkImageCreateInfo *pCreateInfo,
                                const VkAllocationCallbacks *pAllocator)
{
   if (vk_image_is_android_native_buffer(&image->vk)) {
      const VkNativeBufferANDROID *anb =
         vk_find_struct_const(pCreateInfo->pNext, NATIVE_BUFFER_ANDROID);
      VkResult result =
         pvr_android_anb_image_init(device, image, pCreateInfo, anb);
      if (result != VK_SUCCESS)
         return result;

      return vk_android_import_anb(&device->vk,
                                   pCreateInfo,
                                   pAllocator,
                                   &image->vk);
   }

   if (vk_image_is_android_native_buffer_alias(&image->vk)) {
      VkResult result = pvr_image_init(device, pCreateInfo, image);
      if (result != VK_SUCCESS)
         return result;

      return vk_android_init_deferred_image(&device->vk,
                                            &image->vk,
                                            pCreateInfo,
                                            pAllocator);
   }

   assert(image->vk.android_buffer_type == ANDROID_BUFFER_HARDWARE);

   /* Request linear allocation when exporting an AHB image because only
    * DRM_FORMAT_MOD_LINEAR is currently supported for external surfaces.
    */
   if (!vk_format_is_depth_or_stencil(image->vk.format))
      image->vk.compr_flags |= VK_IMAGE_COMPRESSION_DISABLED_EXT;

   if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT)
      return pvr_image_init(device, pCreateInfo, image);

   const uint64_t linear_modifier = DRM_FORMAT_MOD_LINEAR;
   const VkImageDrmFormatModifierListCreateInfoEXT mod_list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
      .pNext = pCreateInfo->pNext,
      .drmFormatModifierCount = 1,
      .pDrmFormatModifiers = &linear_modifier,
   };
   VkImageCreateInfo info = *pCreateInfo;
   info.format = image->vk.format;
   info.tiling = image->vk.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   info.pNext = &mod_list;
   return pvr_image_init(device, &info, image);
}

VkResult pvr_android_bind_image_memory(struct pvr_device *device,
                                       struct pvr_image *image,
                                       const VkBindImageMemoryInfo *info,
                                       struct pvr_device_memory **mem,
                                       VkDeviceSize *offset)
{
   if (vk_image_is_android_native_buffer_alias(&image->vk)) {
      const VkNativeBufferANDROID *anb =
         vk_find_struct_const(info->pNext, NATIVE_BUFFER_ANDROID);
      if (!anb || !image->vk.android_deferred_create_info ||
          image->vk.anb_memory != VK_NULL_HANDLE) {
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }

      VkResult result =
         pvr_android_anb_image_init(device,
                                    image,
                                    image->vk.android_deferred_create_info,
                                    anb);
      if (result != VK_SUCCESS)
         return result;

      result = vk_android_import_anb_memory(&device->vk,
                                            &image->vk,
                                            anb,
                                            &device->vk.alloc);
      if (result != VK_SUCCESS)
         return result;

      *mem = pvr_device_memory_from_handle(image->vk.anb_memory);
      *offset = 0;
   } else if (*mem && (*mem)->has_ahb_layout) {
      if ((*mem)->ahb_plane_count != image->plane_count)
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

      for (uint8_t p = 0; p < image->plane_count; p++) {
         const VkSubresourceLayout *layout = &(*mem)->ahb_plane_layouts[p];
         const VkFormat plane_format =
            vk_format_get_plane_format(image->vk.format, p);
         const uint32_t cpp = vk_format_get_blocksize(plane_format);
         if (cpp == 0)
            return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

         image->planes[p].physical_extent.width = layout->rowPitch / cpp;
         image->planes[p].explicit_offset = layout->offset;
         image->planes[p].explicit_array_pitch = layout->arrayPitch;
         image->planes[p].has_explicit_layout = true;
      }

      pvr_image_setup_mip_levels(image);
   }

   return VK_SUCCESS;
}

static VkResult pvr_setup_swapchain_gralloc0_usage(
   struct pvr_device *device,
   VkFormat format,
   VkImageUsageFlags image_usage,
   int *out_gralloc_usage)
{
   const VkImageUsageFlags render_usage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   const VkImageUsageFlags texture_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   int gralloc_usage = 0;

   VkFormatProperties2 fmt_props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
   };
   pvr_GetPhysicalDeviceFormatProperties2(
      pvr_physical_device_to_handle(device->pdevice),
      format,
      &fmt_props);
   if (fmt_props.formatProperties.linearTilingFeatures == 0)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   if (image_usage & ~(render_usage | texture_usage))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   if (image_usage & render_usage)
      gralloc_usage |= GRALLOC_USAGE_HW_RENDER;
   if (image_usage & texture_usage)
      gralloc_usage |= GRALLOC_USAGE_HW_TEXTURE;

   if (!gralloc_usage)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   /* Request uncompressed linear allocation until FBCDC swapchain support is
    * wired in.
    */
   gralloc_usage |= GRALLOC_USAGE_SW_WRITE_RARELY;

   *out_gralloc_usage = gralloc_usage;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_GetSwapchainGrallocUsageANDROID(VkDevice _device,
                                    VkFormat format,
                                    VkImageUsageFlags imageUsage,
                                    int *grallocUsage)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   return pvr_setup_swapchain_gralloc0_usage(device,
                                             format,
                                             imageUsage,
                                             grallocUsage);
}

#   if ANDROID_API_LEVEL >= 26
VKAPI_ATTR VkResult VKAPI_CALL
pvr_GetSwapchainGrallocUsage2ANDROID(
   VkDevice _device,
   VkFormat format,
   VkImageUsageFlags imageUsage,
   VkSwapchainImageUsageFlagsANDROID swapchainImageUsage,
   uint64_t *grallocConsumerUsage,
   uint64_t *grallocProducerUsage)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   int gralloc_usage = 0;

   VkResult result = pvr_setup_swapchain_gralloc0_usage(device,
                                                        format,
                                                        imageUsage,
                                                        &gralloc_usage);
   if (result != VK_SUCCESS)
      return result;

   *grallocConsumerUsage = 0;
   *grallocProducerUsage = 0;

   if (gralloc_usage & GRALLOC_USAGE_HW_RENDER)
      *grallocProducerUsage |= GRALLOC1_PRODUCER_USAGE_GPU_RENDER_TARGET;
   if (gralloc_usage & GRALLOC_USAGE_HW_TEXTURE)
      *grallocConsumerUsage |= GRALLOC1_CONSUMER_USAGE_GPU_TEXTURE;

   /* Request linear storage (disabling implicit vendor compression). */
   *grallocProducerUsage |= GRALLOC1_PRODUCER_USAGE_CPU_WRITE;

   if (swapchainImageUsage & VK_SWAPCHAIN_IMAGE_USAGE_SHARED_BIT_ANDROID)
      *grallocProducerUsage |= AHARDWAREBUFFER_USAGE_FRONT_BUFFER;

   return VK_SUCCESS;
}

uint64_t pvr_android_get_ahb_usage(VkFormat format,
                                   VkImageCreateFlags flags,
                                   VkImageUsageFlags usage)
{
   uint64_t ahb_usage = vk_image_usage_to_ahb_usage(flags, usage);

   if (!vk_format_is_depth_or_stencil(format))
      ahb_usage |= AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY;

   return ahb_usage;
}

static VkFormat pvr_android_resolve_external_format(
   const native_handle_t *handle,
   const AHardwareBuffer_Desc *desc,
   VkSamplerYcbcrModelConversion *ycbcr_model,
   VkSamplerYcbcrRange *ycbcr_range,
   VkChromaLocation *x_chroma,
   VkChromaLocation *y_chroma)
{
   struct pvr_gralloc_meta meta;
   const bool has_meta = pvr_android_read_dual_fd_metadata(handle,
                                                           desc->width,
                                                           desc->height,
                                                           &meta);

   if (has_meta && meta.drm_modifier != DRM_FORMAT_MOD_LINEAR)
      return VK_FORMAT_UNDEFINED;

   switch (desc->format) {
   case HAL_PIXEL_FORMAT_YCbCr_420_888:
   case HAL_PIXEL_FORMAT_YCrCb_420_SP:
      *ycbcr_model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
      *ycbcr_range = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
      *x_chroma = VK_CHROMA_LOCATION_MIDPOINT;
      *y_chroma = VK_CHROMA_LOCATION_MIDPOINT;
      if (has_meta && meta.plane_count == 3)
         return VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
      return VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
   case HAL_PIXEL_FORMAT_YV12:
      *ycbcr_model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
      *ycbcr_range = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
      *x_chroma = VK_CHROMA_LOCATION_MIDPOINT;
      *y_chroma = VK_CHROMA_LOCATION_MIDPOINT;
      return VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
   case HAL_PIXEL_FORMAT_YCBCR_P010:
      *ycbcr_model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709;
      *ycbcr_range = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
      *x_chroma = VK_CHROMA_LOCATION_MIDPOINT;
      *y_chroma = VK_CHROMA_LOCATION_MIDPOINT;
      return VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
   case HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED:
      if (has_meta && meta.plane_count == 2) {
         *ycbcr_model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
         *ycbcr_range = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
         return VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
      }
      if (has_meta && meta.plane_count == 3) {
         *ycbcr_model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
         *ycbcr_range = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
         return VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
      }
      return VK_FORMAT_R8G8B8A8_UNORM;
   default:
      return VK_FORMAT_UNDEFINED;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
pvr_GetAndroidHardwareBufferPropertiesANDROID(
   VkDevice _device,
   const struct AHardwareBuffer *buffer,
   VkAndroidHardwareBufferPropertiesANDROID *pProperties)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   AHardwareBuffer_Desc desc;

   if (!buffer || !pProperties)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   AHardwareBuffer_describe(buffer, &desc);

   const bool gpu_usage =
      (desc.usage & (AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
                     AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER |
                     AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER)) != 0;
   if (!gpu_usage)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   const native_handle_t *handle = pvr_ahb_get_native_handle(buffer);
   if (!handle || handle->numFds < 1 || handle->data[0] < 0)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   const int64_t alloc_size = pvr_fd_get_size(handle->data[0]);
   if (alloc_size <= 0)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   VkAndroidHardwareBufferFormatPropertiesANDROID *format_prop = NULL;
   VkAndroidHardwareBufferFormatProperties2ANDROID *format_prop2 = NULL;

   vk_foreach_struct (sType, ext, pProperties->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID:
         format_prop = ext;
         break;
      case VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID:
         format_prop2 = ext;
         break;
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }

   if (format_prop || format_prop2) {
      VkAndroidHardwareBufferFormatProperties2ANDROID local_prop2 = {
         .sType =
            VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID,
      };
      VkAndroidHardwareBufferFormatProperties2ANDROID *p =
         format_prop2 ? format_prop2 : &local_prop2;

      p->samplerYcbcrConversionComponents = (VkComponentMapping){
         .r = VK_COMPONENT_SWIZZLE_IDENTITY,
         .g = VK_COMPONENT_SWIZZLE_IDENTITY,
         .b = VK_COMPONENT_SWIZZLE_IDENTITY,
         .a = VK_COMPONENT_SWIZZLE_IDENTITY,
      };
      p->suggestedYcbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
      p->suggestedYcbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
      p->suggestedXChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;
      p->suggestedYChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;

      p->format = vk_ahb_format_to_image_format(desc.format);
      VkFormat ext_format = p->format;

      if (ext_format == VK_FORMAT_UNDEFINED) {
         ext_format = pvr_android_resolve_external_format(
            handle,
            &desc,
            &p->suggestedYcbcrModel,
            &p->suggestedYcbcrRange,
            &p->suggestedXChromaOffset,
            &p->suggestedYChromaOffset);
         if (ext_format == VK_FORMAT_UNDEFINED)
            return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }

      VkFormatProperties3 fmt_props3 = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
      };
      VkFormatProperties2 fmt_props2 = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
         .pNext = &fmt_props3,
      };
      pvr_GetPhysicalDeviceFormatProperties2(
         pvr_physical_device_to_handle(device->pdevice),
         ext_format,
         &fmt_props2);

      p->formatFeatures =
         fmt_props3.optimalTilingFeatures |
         VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT;
      p->externalFormat = (uint64_t)ext_format;

      if (format_prop) {
         format_prop->format = p->format;
         format_prop->externalFormat = p->externalFormat;
         format_prop->formatFeatures =
            vk_format_features2_to_features(p->formatFeatures);
         format_prop->samplerYcbcrConversionComponents =
            p->samplerYcbcrConversionComponents;
         format_prop->suggestedYcbcrModel = p->suggestedYcbcrModel;
         format_prop->suggestedYcbcrRange = p->suggestedYcbcrRange;
         format_prop->suggestedXChromaOffset = p->suggestedXChromaOffset;
         format_prop->suggestedYChromaOffset = p->suggestedYChromaOffset;
      }
   }

   VkMemoryFdPropertiesKHR fd_props = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
   };
   VkResult result = pvr_GetMemoryFdPropertiesKHR(
      _device,
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      handle->data[0],
      &fd_props);
   if (result != VK_SUCCESS)
      return result;

   pProperties->allocationSize = (VkDeviceSize)alloc_size;
   pProperties->memoryTypeBits = fd_props.memoryTypeBits;

   return VK_SUCCESS;
}

VkResult pvr_android_import_ahb(struct pvr_device *device,
                                struct pvr_device_memory *mem,
                                const VkMemoryAllocateInfo *info,
                                VkDeviceSize aligned_alloc_size)
{
   struct AHardwareBuffer *ahb = mem->vk.ahardware_buffer;
   const native_handle_t *handle = pvr_ahb_get_native_handle(ahb);
   if (!handle || handle->numFds < 1 || handle->data[0] < 0)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   const VkMemoryDedicatedAllocateInfo *dedicated =
      vk_find_struct_const(info->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
   if (dedicated && dedicated->image != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(pvr_image, image, dedicated->image);
      AHardwareBuffer_Desc desc;
      AHardwareBuffer_describe(ahb, &desc);

      VkImageDrmFormatModifierExplicitCreateInfoEXT mod;
      VkSubresourceLayout layouts[PVR_MAX_PLANE_COUNT];
      VkResult result = pvr_android_extract_handle_layout(
         device,
         handle,
         image->vk.format,
         desc.format,
         image->vk.extent,
         image->vk.array_layers,
         (int32_t)desc.stride,
         &mod,
         layouts);
      if (result != VK_SUCCESS)
         return result;

      const int64_t fd_size = pvr_fd_get_size(handle->data[0]);
      result = pvr_validate_gralloc_layout(device,
                                           image->vk.format,
                                           image->vk.extent,
                                           image->vk.array_layers,
                                           fd_size,
                                           &mod);
      if (result != VK_SUCCESS)
         return result;

      mem->has_ahb_layout = true;
      mem->ahb_plane_count = (uint8_t)mod.drmFormatModifierPlaneCount;
      memcpy(mem->ahb_plane_layouts,
             layouts,
             sizeof(VkSubresourceLayout) * mem->ahb_plane_count);
   }

   /* The AHardwareBuffer retains ownership of its backing dma-buf FD. */
   VkResult result = pvr_device_memory_import_fd(device,
                                                 mem,
                                                 handle->data[0],
                                                 aligned_alloc_size);
   if (result == VK_SUCCESS && mem->vk.size == 0)
      mem->vk.size = mem->bo->size;

   return result;
}
#   endif /* ANDROID_API_LEVEL >= 26 */

#endif /* VK_USE_PLATFORM_ANDROID_KHR */
