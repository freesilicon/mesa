/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_volcanic_fbcdc.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_entrypoints.h"
#include "pvr_volcanic_draw_attr.h"
#include "pvr_volcanic_fbcdc_storage.h"
#include "pvr_volcanic_private.h"
#include "pvr_winsys.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_util.h"

static inline void pvr_volcanic_fbcdc_write_barrier(void)
{
#if defined(__aarch64__)
   __asm__ volatile("dsb ishst" ::: "memory");
#else
   __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

static inline void pvr_volcanic_fbcdc_full_barrier(void)
{
#if defined(__aarch64__)
   __asm__ volatile("dsb ish" ::: "memory");
#else
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

bool pvr_volcanic_fbcdc_is_enabled(const struct pvr_device *device)
{
   if (!device || !device->pdevice)
      return false;

   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   return dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
          PVR_HAS_FEATURE(dev_info, fbcdc_algorithm) &&
          PVR_GET_FEATURE_VALUE(dev_info, fbcdc_algorithm, 0U) ==
             VOLCANIC_FBCDC_ALGORITHM &&
          PVR_HAS_FEATURE(dev_info, fbcdc_architecture) &&
          PVR_GET_FEATURE_VALUE(dev_info, fbcdc_architecture, 0U) ==
             VOLCANIC_FBCDC_ARCHITECTURE &&
          device->volcanic.fbcdc_enable &&
          device->volcanic.fbcdc_table != NULL &&
          device->heaps.fbcdc_heap != NULL &&
          device->ws->ops->fbsc_invalidate != NULL;
}

static void pvr_volcanic_fbcdc_pool_init(struct pvr_volcanic_fbcdc_pool *pool,
                                         struct pvr_winsys_heap *heap,
                                         uint32_t max_slots)
{
   memset(pool, 0, sizeof(*pool));
   if (!heap || heap->page_size < VOLCANIC_FBCDC_DESC_SIZE)
      return;

   pool->heap = heap;
   pool->page_size = heap->page_size;
   pool->slots_per_page = pool->page_size / VOLCANIC_FBCDC_DESC_SIZE;
   pool->max_slots = MIN2(max_slots,
                          (uint32_t)(heap->size / VOLCANIC_FBCDC_DESC_SIZE));
   pool->max_slots =
      MIN2(pool->max_slots, PVR_VOLCANIC_FBCDC_MAX_PAGES * pool->slots_per_page);
   pool->next_hint = 0U;
}

static void pvr_volcanic_fbcdc_pool_finish(struct pvr_device *device,
                                           struct pvr_volcanic_fbcdc_pool *pool,
                                           bool unquiesced)
{
   for (uint32_t i = 0U; i < ARRAY_SIZE(pool->pages); i++) {
      if (!pool->pages[i])
         continue;
      if (unquiesced)
         pvr_bo_free_unquiesced_host(device, pool->pages[i]);
      else
         pvr_bo_free(device, pool->pages[i]);
      pool->pages[i] = NULL;
   }
}

VkResult pvr_volcanic_fbcdc_table_init(struct pvr_device *device)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;

   if (!device->volcanic.fbcdc_enable ||
       dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC ||
       !PVR_HAS_FEATURE(dev_info, fbcdc_algorithm) ||
       PVR_GET_FEATURE_VALUE(dev_info, fbcdc_algorithm, 0U) !=
          VOLCANIC_FBCDC_ALGORITHM ||
       !PVR_HAS_FEATURE(dev_info, fbcdc_architecture) ||
       PVR_GET_FEATURE_VALUE(dev_info, fbcdc_architecture, 0U) !=
          VOLCANIC_FBCDC_ARCHITECTURE ||
       !device->heaps.fbcdc_heap || !device->ws->ops->fbsc_invalidate) {
      device->volcanic.fbcdc_table = NULL;
      return VK_SUCCESS;
   }

   struct pvr_volcanic_fbcdc_table *table =
      vk_zalloc(&device->vk.alloc,
                sizeof(*table),
                8U,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!table)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   simple_mtx_init(&table->mtx, mtx_plain);
   simple_mtx_init(&table->storage_mtx, mtx_plain);
   simple_mtx_init(&table->storage_submit_mtx, mtx_plain);
   list_inithead(&table->storage_image_list);
   pvr_volcanic_fbcdc_pool_init(&table->default_pool,
                                device->heaps.fbcdc_heap,
                                VOLCANIC_FBCDC_DEFAULT_MAX_SLOTS);
   pvr_volcanic_fbcdc_pool_init(&table->large_pool,
                                device->heaps.fbcdc_large_heap,
                                VOLCANIC_FBCDC_LARGE_MAX_SLOTS);

   device->volcanic.fbcdc_table = table;
   return VK_SUCCESS;
}

void pvr_volcanic_fbcdc_table_finish(struct pvr_device *device, bool unquiesced)
{
   struct pvr_volcanic_fbcdc_table *table = device->volcanic.fbcdc_table;
   if (!table)
      return;

   if (table->raw_copy_pipe16 != VK_NULL_HANDLE) {
      if (!unquiesced) {
         PVR_PER_ARCH(DestroyPipeline)(
            pvr_device_to_handle(device), table->raw_copy_pipe16, NULL);
      }
      table->raw_copy_pipe16 = VK_NULL_HANDLE;
   }
   if (table->raw_copy_pipe != VK_NULL_HANDLE) {
      if (!unquiesced) {
         PVR_PER_ARCH(DestroyPipeline)(
            pvr_device_to_handle(device), table->raw_copy_pipe, NULL);
      }
      table->raw_copy_pipe = VK_NULL_HANDLE;
   }
   if (table->raw_copy_pl != VK_NULL_HANDLE) {
      vk_common_DestroyPipelineLayout(
         pvr_device_to_handle(device), table->raw_copy_pl, NULL);
      table->raw_copy_pl = VK_NULL_HANDLE;
   }
   pvr_volcanic_fbcdc_pool_finish(device, &table->large_pool, unquiesced);
   pvr_volcanic_fbcdc_pool_finish(device, &table->default_pool, unquiesced);
   if (table->storage_images)
      _mesa_hash_table_u64_destroy(table->storage_images);
   simple_mtx_destroy(&table->storage_submit_mtx);
   simple_mtx_destroy(&table->storage_mtx);
   simple_mtx_destroy(&table->mtx);
   vk_free(&device->vk.alloc, table);
   device->volcanic.fbcdc_table = NULL;
}

bool pvr_volcanic_fbcdc_raw_copy_cache_get(struct pvr_device *device,
                                           bool wide_morton,
                                           VkPipelineLayout **pl_out,
                                           VkPipeline **pipe_out)
{
   if (!device || !device->volcanic.fbcdc_table)
      return false;

   *pl_out = &device->volcanic.fbcdc_table->raw_copy_pl;
   *pipe_out = wide_morton ? &device->volcanic.fbcdc_table->raw_copy_pipe16
                           : &device->volcanic.fbcdc_table->raw_copy_pipe;
   return true;
}

static uint8_t pvr_volcanic_fbcdc_msaa_code(VkSampleCountFlagBits samples)
{
   switch (samples) {
   case VK_SAMPLE_COUNT_2_BIT:
      return 1U;
   case VK_SAMPLE_COUNT_4_BIT:
      return 2U;
   case VK_SAMPLE_COUNT_8_BIT:
      return 3U;
   case VK_SAMPLE_COUNT_1_BIT:
   default:
      return 0U;
   }
}

static bool
pvr_volcanic_fbcdc_mutable_formats_compatible(const VkImageCreateInfo *pCreateInfo,
                                              uint8_t base_pixfmt,
                                              uint8_t base_swizzle)
{
   if (!pCreateInfo)
      return false;

   const VkImageFormatListCreateInfo *format_list =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   if (!format_list || format_list->viewFormatCount == 0U ||
       !format_list->pViewFormats)
      return false;

   for (uint32_t i = 0U; i < format_list->viewFormatCount; i++) {
      uint8_t v_pixfmt = 0U, v_swizzle = 0U;
      if (!pvr_volcanic_fbcdc_format_info(format_list->pViewFormats[i],
                                          &v_pixfmt, &v_swizzle) ||
          v_pixfmt != base_pixfmt || v_swizzle != base_swizzle)
         return false;
   }

   return true;
}

static bool
pvr_volcanic_fbcdc_split_ds_mutable_compatible(const VkImageCreateInfo *pCreateInfo)
{
   if (!pCreateInfo)
      return false;

   const VkImageFormatListCreateInfo *format_list =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   if (!format_list || format_list->viewFormatCount == 0U ||
       !format_list->pViewFormats)
      return false;

   for (uint32_t i = 0U; i < format_list->viewFormatCount; i++) {
      if (format_list->pViewFormats[i] != VK_FORMAT_D32_SFLOAT_S8_UINT)
         return false;
   }

   return true;
}

/* Copies between an image and its shadow are recorded where a descriptor set
 * uses the image, and command buffers leave the compressed image up to date.
 * Storage descriptors that change after recording could refer to any image. That
 * works, but costs copies of all of them, so add no more once there are any.
 */
static bool
pvr_volcanic_fbcdc_storage_supported(const struct pvr_device *device,
                                     const struct pvr_image *image,
                                     const VkImageCreateInfo *pCreateInfo)
{
   return pCreateInfo &&
          (image->vk.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
          !vk_format_is_depth_or_stencil(image->vk.format) &&
          !image->vk.external_handle_types &&
          pCreateInfo->sharingMode == VK_SHARING_MODE_EXCLUSIVE &&
          !p_atomic_read(
             &device->volcanic.fbcdc_table->has_storage_uab_layout) &&
          pvr_volcanic_gpu_transfer_enabled(device) &&
          pvr_volcanic_fbcdc_supports_gpu_transfer(image->vk.format);
}

bool pvr_volcanic_fbcdc_setup_internal_image(const struct pvr_device *device,
                                             struct pvr_image *image,
                                             const VkImageCreateInfo *pCreateInfo)
{
   memset(&image->fbcdc, 0, sizeof(image->fbcdc));

   if (!pvr_volcanic_fbcdc_is_enabled(device))
      return false;

   const VkImageUsageFlags required_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   if (!(image->vk.usage & required_usage))
      return false;

   struct pvr_volcanic_draw_attr *da = device->volcanic.draw_attr;
#define FBCDC_REJ(rsn)                                                         \
   do {                                                                        \
      if (unlikely(da))                                                        \
         pvr_volcanic_draw_attr_record_fbcdc(da, (rsn), image->vk.format,      \
                                             image->vk.extent.width,           \
                                             image->vk.extent.height);         \
      return false;                                                            \
   } while (0)

   /* Keep mip chains whose tail drops below one tile, packed/split D/S arrays,
    * combined mip+array color images, storage arrays/mips, and MSAA gated:
    * - pvr_volcanic_fbcdc_image stores a single descriptor slot/encoded_addr.
    *   Single-plane D16_UNORM/D32_SFLOAT arrays/cubes, non-storage color
    *   arrays/cubes, and non-storage 2D color mip chains (with every mip level
    *   spanning at least one 256B tile) share one slot by adding the
    *   256B-aligned subresource byte offset in ZLS, PBE, and TPU.
    * - Unpacked DIRECT_8X8 handles partial mip tiles (e.g. 320x180 R16F), so
    *   mipmapped color images disable packed_8x8.
    * - MSAA resolve/PBE packing is not wired for compressed MSAA targets.
    */
   const bool is_ds = vk_format_is_depth_or_stencil(image->vk.format);
   const bool storage =
      (image->vk.usage | image->vk.stencil_usage) & VK_IMAGE_USAGE_STORAGE_BIT;
   const bool ds_multi_fmt_ok =
      image->vk.format == VK_FORMAT_D16_UNORM ||
      image->vk.format == VK_FORMAT_D32_SFLOAT ||
      image->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ||
      image->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
      image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT;
   const bool array_depth_ok =
      image->vk.array_layers > 1U && !storage && ds_multi_fmt_ok;
   const bool mip_depth_ok =
      image->vk.mip_levels > 1U && !storage && ds_multi_fmt_ok;
   const bool array_color_ok =
      image->vk.array_layers > 1U && !is_ds && !storage;
   const bool mip_color_ok =
      image->vk.mip_levels > 1U && !is_ds && !storage;
   if (image->vk.mip_levels != 1U && !mip_color_ok && !mip_depth_ok)
      FBCDC_REJ(PVR_DA_FBCDC_REJ_MIP);
   if (image->vk.array_layers != 1U && !array_depth_ok && !array_color_ok)
      FBCDC_REJ(PVR_DA_FBCDC_REJ_ARRAY);
   if (image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       image->vk.image_type != VK_IMAGE_TYPE_2D ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->vk.wsi_legacy_scanout ||
       (image->vk.compr_flags & VK_IMAGE_COMPRESSION_DISABLED_EXT) ||
       vk_format_get_ycbcr_info(image->vk.format) ||
       vk_format_is_block_compressed(image->vk.format) ||
       image->has_bptc_shadow)
      FBCDC_REJ(PVR_DA_FBCDC_REJ_OTHER);

   uint8_t pixfmt = 0U, swizzle = 0U;
   uint8_t s_pixfmt = 0U, s_swizzle = 0U;
   const bool split_ds = image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT;
   const VkFormat fbc_format =
      split_ds ? VK_FORMAT_D32_SFLOAT : image->vk.format;
   const bool fmt_ok =
      pvr_volcanic_fbcdc_format_info(fbc_format, &pixfmt, &swizzle) &&
      (!split_ds ||
       pvr_volcanic_fbcdc_format_info(VK_FORMAT_S8_UINT, &s_pixfmt, &s_swizzle));

   if (storage &&
       !pvr_volcanic_fbcdc_storage_supported(device, image, pCreateInfo))
      FBCDC_REJ(PVR_DA_FBCDC_REJ_STORAGE);

   const bool allow_gpu_xfer =
      (!is_ds || image->vk.format == VK_FORMAT_D32_SFLOAT ||
       image->vk.format == VK_FORMAT_D16_UNORM ||
       image->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
       image->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ||
       split_ds ||
       image->vk.format == VK_FORMAT_S8_UINT) &&
      !device->volcanic.cpu_transfer &&
      pvr_volcanic_fbcdc_supports_gpu_transfer(fbc_format) &&
      (!split_ds || pvr_volcanic_fbcdc_supports_gpu_transfer(VK_FORMAT_S8_UINT));

   VkImageUsageFlags disallowed_usage = VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
   if (!allow_gpu_xfer) {
      /* Keep other D/S + TRANSFER gated until GPU FBCDC D/S copy shaders exist. */
      disallowed_usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   }
   VkImageCreateFlags disallowed_flags =
      VK_IMAGE_CREATE_ALIAS_BIT |
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
   if (!array_depth_ok && !array_color_ok)
      disallowed_flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;

   if (!fmt_ok)
      FBCDC_REJ(split_ds ? PVR_DA_FBCDC_REJ_DS32S8 : PVR_DA_FBCDC_REJ_FMT);
   if ((image->vk.usage | image->vk.stencil_usage) & disallowed_usage)
      FBCDC_REJ(PVR_DA_FBCDC_REJ_USAGE);
   if (image->vk.create_flags & disallowed_flags)
      FBCDC_REJ(PVR_DA_FBCDC_REJ_OTHER);

   if ((image->vk.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
       (split_ds
           ? !pvr_volcanic_fbcdc_split_ds_mutable_compatible(pCreateInfo)
           : !pvr_volcanic_fbcdc_mutable_formats_compatible(pCreateInfo,
                                                            pixfmt,
                                                            swizzle)))
      FBCDC_REJ(PVR_DA_FBCDC_REJ_MUTABLE);

   /* Twiddled DIRECT_8X8 drops a trailing partial tile when the compressor is
    * programmed with the exact extent (80x45 RGBA16F lost rows 40..44). Pad
    * the compressed surface to the tile block and keep image->vk.extent for
    * PBE clip, ISP, TPU and transfers. Require at least one tile block
    * (block_w x block_h) so pad_w <= physical_extent.width and
    * pad_h <= physical_extent.height hold for every format (and skip tiny
    * images where the extra header tiles cost more than compression saves).
    * Split D32S8 combines 8x8 depth and 16x16 stencil tiles, so pad to 16x16.
    */
   const uint32_t cpp = vk_format_get_blocksize(fbc_format);
   uint32_t tw = 0U, th = 0U, tslices = 1U;
   if (!cpp ||
       !pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
                                     true,
                                     cpp * 8U,
                                     &tw,
                                     &th,
                                     &tslices))
      FBCDC_REJ(PVR_DA_FBCDC_REJ_OTHER);
   uint32_t block_w = tw;
   uint32_t block_h = th * tslices;
   if (split_ds) {
      uint32_t stw = 0U, sth = 0U, stslices = 1U;
      if (!pvr_volcanic_fbcdc_tile_dims(VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8,
                                        true,
                                        8U,
                                        &stw,
                                        &sth,
                                        &stslices))
         FBCDC_REJ(PVR_DA_FBCDC_REJ_OTHER);
      block_w = MAX2(block_w, stw);
      block_h = MAX2(block_h, sth * stslices);
   }
   const bool unaligned =
      (image->vk.extent.width & (block_w - 1U)) != 0U ||
      (image->vk.extent.height & (block_h - 1U)) != 0U;
   if (unaligned &&
       (image->vk.extent.width < block_w || image->vk.extent.height < block_h))
      FBCDC_REJ(PVR_DA_FBCDC_REJ_ALIGN);

   const uint32_t phys_w = util_next_power_of_two(image->vk.extent.width);
   const uint32_t phys_h = util_next_power_of_two(image->vk.extent.height);
   if (mip_color_ok || mip_depth_ok) {
      const uint32_t last_mip = image->vk.mip_levels - 1U;
      const uint32_t min_phys_w = u_minify(phys_w, last_mip);
      const uint32_t min_phys_h = u_minify(phys_h, last_mip);
      if (min_phys_w < block_w || min_phys_h < block_h)
         FBCDC_REJ(PVR_DA_FBCDC_REJ_MIP);
      /* Unpacked mip chains still need each mip offset 256B-aligned, which
       * holds when the smallest mip covers at least one full 256B tile.
       */
      if ((uint64_t)min_phys_w * min_phys_h * cpp < VOLCANIC_FBCDC_TILE_BYTES)
         FBCDC_REJ(PVR_DA_FBCDC_REJ_MIP);
      /* ZLS operates on whole blocks without level>0 pad_w/pad_h expansion, so
       * reject mipmapped D/S images whose minified mip extents are not
       * tile-aligned.
       */
      if (mip_depth_ok) {
         for (uint32_t m = 1U; m <= last_mip; m++) {
            const uint32_t mw = u_minify(image->vk.extent.width, m);
            const uint32_t mh = u_minify(image->vk.extent.height, m);
            if ((mw & (block_w - 1U)) != 0U || (mh & (block_h - 1U)) != 0U)
               FBCDC_REJ(PVR_DA_FBCDC_REJ_MIP);
         }
      }
   }
   const uint64_t layer_bytes =
      align64((uint64_t)phys_w * phys_h * cpp, VOLCANIC_FBCDC_TILE_BYTES);
   uint64_t total_data_bytes = 0U;
   const uint64_t mult =
      ((mip_color_ok || mip_depth_ok) ? 2ULL : 1ULL) *
      (uint64_t)image->vk.array_layers;
   if (!phys_w || !phys_h || layer_bytes == 0U || layer_bytes > UINT32_MAX ||
       __builtin_mul_overflow(layer_bytes, mult, &total_data_bytes) ||
       total_data_bytes == 0U ||
       total_data_bytes > (UINT64_C(1) << VOLCANIC_FBCDC_LARGE_SLOT_SHIFT))
      FBCDC_REJ(PVR_DA_FBCDC_REJ_OTHER);

#undef FBCDC_REJ

   const bool is_depth_only =
      vk_format_has_depth(fbc_format) && !vk_format_has_stencil(fbc_format);

   image->fbcdc.requested = true;
   image->fbcdc.is_external = false;
   image->fbcdc.twiddled = true;
   image->fbcdc.lossy = false;
   image->fbcdc.split_ds = split_ds;
   image->fbcdc.storage = storage;
   image->fbcdc.tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8;
   image->fbcdc.pixfmt = pixfmt;
   image->fbcdc.swizzle = swizzle;
   image->fbcdc.msaa = pvr_volcanic_fbcdc_msaa_code(image->vk.samples);

   /* Packed blocks have to fit in the image in both directions. Rendering to a
    * packed 16x272 R8 image causes page faults and corruption, for example.
    * Mipmapped color chains stay unpacked so partial mip tiles (e.g. 320x180
    * R16F) store cleanly without padding each mip level.
    */
   uint32_t packed_w, packed_h;
   pvr_volcanic_fbcdc_packed_block_dims(cpp * 8U, &packed_w, &packed_h);
   image->fbcdc.packed_8x8 =
      !mip_color_ok &&
      !mip_depth_ok &&
      (!is_ds || is_depth_only) &&
      image->vk.extent.width > 8U && image->vk.extent.height > 8U &&
      image->vk.extent.width >= packed_w &&
      image->vk.extent.height >= packed_h;

   /* The PBE can store parts of tiles unless they are packed, but ZLS can't.
    * For split D32S8, block_w and block_h include the stencil tiles.
    */
   if (is_ds) {
      image->fbcdc.store_w = block_w;
      image->fbcdc.store_h = block_h;
   }
   if (image->fbcdc.packed_8x8) {
      image->fbcdc.store_w = MAX2(image->fbcdc.store_w, packed_w);
      image->fbcdc.store_h = MAX2(image->fbcdc.store_h, packed_h);
   }
   if (unaligned) {
      image->fbcdc.store_w = MAX2(image->fbcdc.store_w, (uint8_t)block_w);
      image->fbcdc.store_h = MAX2(image->fbcdc.store_h, (uint8_t)block_h);
      image->fbcdc.pad_w = (uint16_t)ALIGN_POT(image->vk.extent.width,
                                               image->fbcdc.store_w);
      image->fbcdc.pad_h = (uint16_t)ALIGN_POT(image->vk.extent.height,
                                               image->fbcdc.store_h);
   }
   if (split_ds) {
      image->fbcdc.stencil.pixfmt = s_pixfmt;
      image->fbcdc.stencil.swizzle = s_swizzle;
      /* Match standalone VK_FORMAT_S8_UINT FBCDC identically. */
      image->fbcdc.stencil.packed_8x8 = false;
   }

   if (unlikely(da))
      pvr_volcanic_draw_attr_record_fbcdc(da, PVR_DA_FBCDC_ACC,
                                          image->vk.format,
                                          image->vk.extent.width,
                                          image->vk.extent.height);
   return true;
}

bool pvr_volcanic_fbcdc_setup_external_image(const struct pvr_device *device,
                                             struct pvr_image *image,
                                             uint64_t drm_modifier,
                                             uint32_t stride_pixels)
{
   memset(&image->fbcdc, 0, sizeof(image->fbcdc));

   if (!pvr_volcanic_fbcdc_is_enabled(device))
      return false;

   uint32_t tile_shape = 0U;
   bool lossy = false;
   if (!pvr_volcanic_fbcdc_modifier_info(drm_modifier, &tile_shape, &lossy))
      return false;

   if (image->plane_count != 1U ||
       image->vk.image_type != VK_IMAGE_TYPE_2D ||
       image->vk.mip_levels != 1U ||
       image->vk.array_layers != 1U ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       (image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT))
      return false;

   uint8_t pixfmt = 0U, swizzle = 0U;
   if (!pvr_volcanic_fbcdc_format_info(image->vk.format, &pixfmt, &swizzle))
      return false;

   const uint32_t cpp = vk_format_get_blocksize(image->vk.format);
   uint32_t tw = 0U, th = 0U, tslices = 1U;
   if (!cpp ||
       !pvr_volcanic_fbcdc_tile_dims(tile_shape, false, cpp * 8U,
                                     &tw, &th, &tslices))
      return false;

   const uint32_t padded_w = align(MAX2(stride_pixels, image->vk.extent.width), tw);
   const uint32_t padded_h = align(MAX2(image->vk.extent.height, 1U), th);

   image->fbcdc.requested = true;
   image->fbcdc.is_external = true;
   image->fbcdc.twiddled = false;
   image->fbcdc.packed_8x8 = false;
   image->fbcdc.lossy = lossy;
   image->fbcdc.tile_shape = (uint8_t)tile_shape;
   image->fbcdc.pixfmt = pixfmt;
   image->fbcdc.swizzle = swizzle;
   image->fbcdc.msaa = pvr_volcanic_fbcdc_msaa_code(image->vk.samples);
   if (vk_format_is_depth_or_stencil(image->vk.format)) {
      image->fbcdc.store_w = tw;
      image->fbcdc.store_h = th;
   }
   image->fbcdc.data_bytes = (uint64_t)padded_w * padded_h * cpp * tslices;
   image->fbcdc.header_size =
      pvr_volcanic_fbcdc_calc_header_size(image->fbcdc.data_bytes);
   image->fbcdc.is_large =
      image->fbcdc.data_bytes > VOLCANIC_FBCDC_LARGE_THRESHOLD;

   return true;
}

void pvr_volcanic_fbcdc_update_image_geometry(struct pvr_image *image)
{
   if (!image->fbcdc.requested)
      return;

   if (!image->fbcdc.is_external) {
      image->fbcdc.data_bytes = image->planes[0].size;
      image->fbcdc.header_size =
         pvr_volcanic_fbcdc_calc_header_size(image->fbcdc.data_bytes);
      image->fbcdc.is_large =
         image->fbcdc.data_bytes > VOLCANIC_FBCDC_LARGE_THRESHOLD;
      image->total_size = image->fbcdc.header_size + image->fbcdc.data_bytes;
      if (image->fbcdc.split_ds) {
         image->fbcdc.stencil.data_bytes = image->planes[1].size;
         image->fbcdc.stencil.header_size =
            pvr_volcanic_fbcdc_calc_header_size(image->fbcdc.stencil.data_bytes);
         image->fbcdc.stencil.is_large =
            image->fbcdc.stencil.data_bytes > VOLCANIC_FBCDC_LARGE_THRESHOLD;
         const VkDeviceSize align_bytes =
            MAX2(image->alignment, VOLCANIC_FBCDC_HEADER_ALIGN_BYTES);
         image->planes[1].offset = align64(image->total_size, align_bytes);
         image->total_size = image->planes[1].offset +
                             image->fbcdc.stencil.header_size +
                             image->fbcdc.stencil.data_bytes;
      }
   } else {
      image->total_size = MAX2(image->total_size,
                               image->planes[0].offset +
                                  image->fbcdc.header_size +
                                  image->fbcdc.data_bytes);
   }
}

static VkResult pvr_volcanic_fbcdc_alloc_slot(
   struct pvr_device *device,
   struct pvr_volcanic_fbcdc_table *table,
   bool is_large,
   uint32_t *slot_out,
   uint32_t **desc_cpu_out)
{
   struct pvr_volcanic_fbcdc_pool *pool =
      is_large ? &table->large_pool : &table->default_pool;

   if (!pool->heap || pool->max_slots == 0U || pool->slots_per_page == 0U)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   simple_mtx_lock(&table->mtx);

   uint32_t chosen = UINT32_MAX;
   for (uint32_t off = 0U; off < pool->max_slots; off++) {
      const uint32_t cand = (pool->next_hint + off) % pool->max_slots;
      if (!BITSET_TEST(pool->used, cand)) {
         chosen = cand;
         break;
      }
   }

   if (chosen == UINT32_MAX) {
      simple_mtx_unlock(&table->mtx);
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   const uint32_t page_idx = chosen / pool->slots_per_page;
   const uint32_t slot_in_page = chosen % pool->slots_per_page;
   assert(page_idx < ARRAY_SIZE(pool->pages));

   if (!pool->pages[page_idx]) {
      VkResult res = pvr_bo_alloc(device,
                                  pool->heap,
                                  pool->page_size,
                                  pool->page_size,
                                  PVR_BO_ALLOC_FLAG_CPU_MAPPED |
                                     PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                                  &pool->pages[page_idx]);
      if (res != VK_SUCCESS) {
         simple_mtx_unlock(&table->mtx);
         return res;
      }
      memset(pool->pages[page_idx]->bo->map, 0, pool->page_size);
      pvr_volcanic_fbcdc_write_barrier();
   }

   const uint64_t slot_dev_addr =
      pool->pages[page_idx]->vma->dev_addr.addr +
      (uint64_t)slot_in_page * VOLCANIC_FBCDC_DESC_SIZE;
   const uint32_t hw_slot =
      (uint32_t)((slot_dev_addr - pool->heap->base_addr.addr) >> 4);
   assert(hw_slot < pool->max_slots);

   BITSET_SET(pool->used, chosen);
   pool->next_hint = (chosen + 1U) % pool->max_slots;

   uint8_t *page_map = (uint8_t *)pool->pages[page_idx]->bo->map;
   *desc_cpu_out =
      (uint32_t *)(page_map + (size_t)slot_in_page * VOLCANIC_FBCDC_DESC_SIZE);
   *slot_out = hw_slot;

   simple_mtx_unlock(&table->mtx);
   return VK_SUCCESS;
}

static void pvr_volcanic_fbcdc_free_slot(struct pvr_volcanic_fbcdc_table *table,
                                         bool is_large,
                                         uint32_t hw_slot)
{
   struct pvr_volcanic_fbcdc_pool *pool =
      is_large ? &table->large_pool : &table->default_pool;

   if (!pool->heap || pool->slots_per_page == 0U)
      return;

   const uint64_t target_addr =
      pool->heap->base_addr.addr +
      (uint64_t)hw_slot * VOLCANIC_FBCDC_DESC_SIZE;

   simple_mtx_lock(&table->mtx);
   for (uint32_t p = 0U; p < ARRAY_SIZE(pool->pages); p++) {
      if (!pool->pages[p])
         continue;
      const uint64_t base = pool->pages[p]->vma->dev_addr.addr;
      if (target_addr >= base && target_addr < base + pool->page_size) {
         const uint32_t slot_in_page =
            (uint32_t)((target_addr - base) / VOLCANIC_FBCDC_DESC_SIZE);
         const uint32_t bit = p * pool->slots_per_page + slot_in_page;
         if (bit < pool->max_slots)
            BITSET_CLEAR(pool->used, bit);
         break;
      }
   }
   simple_mtx_unlock(&table->mtx);
}

static VkResult pvr_volcanic_fbcdc_zero_headers(struct pvr_device *device,
                                                struct pvr_winsys_bo *bo,
                                                uint64_t surface_vaddr,
                                                VkDeviceSize bo_offset,
                                                uint32_t header_size)
{
   if (!header_size)
      return VK_SUCCESS;

   if (!bo->cpu_accessible) {
      return pvr_volcanic_gpu_fill_range(
         device, NULL, surface_vaddr, header_size, 0U);
   }

   const struct pvr_winsys_ops *ops = device->ws->ops;
   VkResult res = ops->buffer_map(bo, NULL);
   if (res != VK_SUCCESS)
      return res;

   if (ops->buffer_cpu_sync) {
      res = ops->buffer_cpu_sync(bo, true, false, true);
      if (res != VK_SUCCESS) {
         ops->buffer_unmap(bo, false);
         return res;
      }
   }

   memset((uint8_t *)bo->map + bo_offset, 0, header_size);
   pvr_volcanic_fbcdc_full_barrier();

   VkResult sync_res = VK_SUCCESS;
   if (ops->buffer_cpu_sync)
      sync_res = ops->buffer_cpu_sync(bo, false, false, true);

   VkResult unmap_res = ops->buffer_unmap(bo, false);
   return sync_res != VK_SUCCESS ? sync_res : unmap_res;
}

static VkResult pvr_volcanic_fbcdc_bind_plane(struct pvr_device *device,
                                              const struct pvr_image *image,
                                              struct pvr_device_memory *mem,
                                              VkDeviceSize mem_offset,
                                              VkDeviceSize plane_offset,
                                              uint32_t header_size,
                                              uint64_t data_bytes,
                                              bool is_large,
                                              uint8_t pixfmt,
                                              uint8_t swizzle,
                                              bool packed_8x8,
                                              uint32_t *slot_out,
                                              pvr_dev_addr_t *encoded_out)
{
   const uint64_t max_data_bytes =
      UINT64_C(1) << (is_large ? VOLCANIC_FBCDC_LARGE_SLOT_SHIFT
                               : VOLCANIC_FBCDC_DEFAULT_SLOT_SHIFT);
   if (data_bytes == 0U || data_bytes > max_data_bytes)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   const uint64_t surface_vaddr = image->dev_addr.addr + plane_offset;
   const uint64_t data_addr = surface_vaddr + header_size;
   if ((data_addr & (VOLCANIC_FBCDC_HEADER_ALIGN_BYTES - 1U)) != 0ULL) {
      return vk_errorf(device,
                       VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "FBCDC data address 0x%" PRIx64 " is not 256B-aligned",
                       data_addr);
   }

   if (!image->fbcdc.is_external && mem && mem->bo) {
      VkResult zero_res = pvr_volcanic_fbcdc_zero_headers(
         device, mem->bo, surface_vaddr, mem_offset + plane_offset,
         header_size);
      if (zero_res != VK_SUCCESS)
         return zero_res;
   }

   struct pvr_volcanic_fbcdc_table *table = device->volcanic.fbcdc_table;
   uint32_t slot_index = 0U;
   uint32_t *desc_cpu = NULL;
   VkResult res = pvr_volcanic_fbcdc_alloc_slot(device,
                                                table,
                                                is_large,
                                                &slot_index,
                                                &desc_cpu);
   if (res != VK_SUCCESS)
      return res;

   const struct pvr_volcanic_fbcdc_desc_info desc_info = {
      .data_addr = data_addr,
      .pixfmt = pixfmt,
      .swizzle = swizzle,
      .lossy = image->fbcdc.lossy,
      .decorr_mode = 0U,
      .twiddled = image->fbcdc.twiddled,
      .tile_shape = image->fbcdc.tile_shape,
      .msaa = image->fbcdc.msaa,
      .packed_8x8 = packed_8x8,
      .clear_color = 0ULL,
   };

   uint32_t desc[4];
   pvr_volcanic_fbcdc_build_desc(&desc_info, desc);
   desc_cpu[0] = desc[0];
   desc_cpu[1] = desc[1];
   desc_cpu[2] = desc[2];
   desc_cpu[3] = desc[3];
   pvr_volcanic_fbcdc_write_barrier();

   const uint64_t mask = pvr_volcanic_fbcdc_inval_mask(slot_index, is_large);
   res = device->ws->ops->fbsc_invalidate(device->ws, mask);
   if (res != VK_SUCCESS) {
      pvr_volcanic_fbcdc_free_slot(table, is_large, slot_index);
      return res;
   }

   *slot_out = slot_index;
   *encoded_out =
      PVR_DEV_ADDR(pvr_volcanic_fbcdc_encode_vaddr(slot_index, is_large));
   return VK_SUCCESS;
}

struct pvr_image *
pvr_volcanic_fbcdc_storage_image_locked(const struct pvr_device *device,
                                        uint32_t id)
{
   struct pvr_volcanic_fbcdc_table *table = device->volcanic.fbcdc_table;

   simple_mtx_assert_locked(&table->storage_mtx);
   return id && table->storage_images
             ? _mesa_hash_table_u64_search(table->storage_images, id)
             : NULL;
}

/* With the lock, every image is either in the list before the layout can be used,
 * or stays uncompressed.
 */
void pvr_volcanic_fbcdc_note_storage_uab_layout(struct pvr_device *device)
{
   struct pvr_volcanic_fbcdc_table *table = device->volcanic.fbcdc_table;
   if (!table || p_atomic_read(&table->has_storage_uab_layout))
      return;

   simple_mtx_lock(&table->storage_mtx);
   p_atomic_set(&table->has_storage_uab_layout, true);
   simple_mtx_unlock(&table->storage_mtx);
}

/* Clears image->fbcdc.storage if the image can't be compressed anymore. */
static VkResult
pvr_volcanic_fbcdc_register_storage_image(struct pvr_device *device,
                                          struct pvr_image *image)
{
   struct pvr_volcanic_fbcdc_table *table = device->volcanic.fbcdc_table;
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&table->storage_mtx);
   if (table->has_storage_uab_layout) {
      image->fbcdc.storage = false;
      goto out;
   }
   if (!table->storage_images)
      p_atomic_set(&table->storage_images, _mesa_hash_table_u64_create(NULL));
   /* Descriptor sets have 30 bits for the ID, and 0 means none. */
   if (!table->storage_images ||
       table->storage_next_id >= BITFIELD_MASK(30)) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   } else {
      list_inithead(&image->fbcdc.storage_views);
      image->fbcdc.storage_id = ++table->storage_next_id;
      _mesa_hash_table_u64_insert(table->storage_images,
                                  image->fbcdc.storage_id,
                                  image);
      list_addtail(&image->fbcdc.storage_link, &table->storage_image_list);
   }
out:
   simple_mtx_unlock(&table->storage_mtx);

   return result;
}

/* The shadow is an image of its own to the copies: same format and geometry as
 * the compressed image, without the header.
 */
VkResult
pvr_volcanic_fbcdc_ensure_storage_shadow_locked(struct pvr_device *device,
                                                struct pvr_image *image)
{
   simple_mtx_assert_locked(&device->volcanic.fbcdc_table->storage_mtx);
   assert(image->fbcdc.storage && image->fbcdc.bound);

   if (image->fbcdc.storage_shadow)
      return VK_SUCCESS;

   struct pvr_image *shadow = vk_alloc(&device->vk.alloc,
                                       sizeof(*shadow),
                                       8U,
                                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!shadow)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct pvr_bo *bo = NULL;
   const VkResult result = pvr_bo_alloc(device,
                                        device->heaps.general_heap,
                                        image->planes[0].size,
                                        image->alignment,
                                        0U,
                                        &bo);
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, shadow);
      return result;
   }
   list_inithead(&bo->link);

   *shadow = *image;
   vk_object_base_init(&device->vk, &shadow->vk.base, VK_OBJECT_TYPE_IMAGE);
   memset(&shadow->fbcdc, 0, sizeof(shadow->fbcdc));
   shadow->fbcdc.shadow_of = image;
   shadow->memlayout = PVR_MEMLAYOUT_TWIDDLED;
   shadow->planes[0].offset = 0U;
   shadow->total_size = image->planes[0].size;
   shadow->vma = bo->vma;
   shadow->dev_addr = bo->vma->dev_addr;

   image->fbcdc.storage_shadow_bo = bo;
   __atomic_store_n(&image->fbcdc.storage_shadow, shadow, __ATOMIC_RELEASE);
   if (unlikely(device->volcanic.draw_attr))
      pvr_volcanic_draw_attr_record_fbcdc_shadow(device->volcanic.draw_attr,
                                                 PVR_DA_FBCDC_SHADOW_ALLOC);
   return VK_SUCCESS;
}

/* For storage descriptors of the image. */
VkResult pvr_volcanic_fbcdc_ensure_storage_shadow(struct pvr_device *device,
                                                  struct pvr_image *image)
{
   struct pvr_volcanic_fbcdc_table *table = device->volcanic.fbcdc_table;

   simple_mtx_lock(&table->storage_mtx);
   const VkResult result =
      pvr_volcanic_fbcdc_ensure_storage_shadow_locked(device, image);
   image->fbcdc.storage_used |= result == VK_SUCCESS;
   simple_mtx_unlock(&table->storage_mtx);
   return result;
}

static void pvr_volcanic_fbcdc_free_storage(struct pvr_device *device,
                                            struct pvr_image *image)
{
   struct pvr_volcanic_fbcdc_table *table = device->volcanic.fbcdc_table;

   simple_mtx_lock(&table->storage_mtx);
   _mesa_hash_table_u64_remove(table->storage_images, image->fbcdc.storage_id);
   list_del(&image->fbcdc.storage_link);
   image->fbcdc.storage_id = 0U;
   struct pvr_image *shadow = image->fbcdc.storage_shadow;
   struct pvr_bo *bo = image->fbcdc.storage_shadow_bo;
   image->fbcdc.storage_shadow = NULL;
   image->fbcdc.storage_shadow_bo = NULL;
   simple_mtx_unlock(&table->storage_mtx);

   if (!shadow)
      return;

   pvr_volcanic_fbcdc_storage_free_views(device, image);
   vk_object_base_finish(&shadow->vk.base);
   vk_free(&device->vk.alloc, shadow);
   if (p_atomic_read(&device->volcanic_unquiesced_loss) ||
       vk_device_is_lost_no_report(&device->vk)) {
      /* The GPU may still use it: keep it until teardown. */
      simple_mtx_lock(&device->rs_mtx);
      list_addtail(&bo->link, &device->volcanic_deferred_bos);
      simple_mtx_unlock(&device->rs_mtx);
   } else {
      pvr_bo_free(device, bo);
   }
}

VkResult pvr_volcanic_fbcdc_bind_image(struct pvr_device *device,
                                       struct pvr_image *image,
                                       struct pvr_device_memory *mem,
                                       VkDeviceSize offset)
{
   if (!image->fbcdc.requested)
      return VK_SUCCESS;

   if (!pvr_volcanic_fbcdc_is_enabled(device))
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   /* The memory is large enough without compression too. */
   if (image->fbcdc.storage &&
       p_atomic_read(&device->volcanic.fbcdc_table->has_storage_uab_layout)) {
      assert(image->planes[0].size <= image->total_size);
      image->fbcdc.storage = false;
      return VK_SUCCESS;
   }

   uint32_t slot_index = 0U;
   pvr_dev_addr_t encoded_addr = PVR_DEV_ADDR_INVALID;
   VkResult res = pvr_volcanic_fbcdc_bind_plane(device,
                                                image,
                                                mem,
                                                offset,
                                                image->planes[0].offset,
                                                image->fbcdc.header_size,
                                                image->fbcdc.data_bytes,
                                                image->fbcdc.is_large,
                                                image->fbcdc.pixfmt,
                                                image->fbcdc.swizzle,
                                                image->fbcdc.packed_8x8,
                                                &slot_index,
                                                &encoded_addr);
   if (res != VK_SUCCESS)
      return res;

   if (image->fbcdc.split_ds) {
      uint32_t s_slot_index = 0U;
      pvr_dev_addr_t s_encoded_addr = PVR_DEV_ADDR_INVALID;
      res = pvr_volcanic_fbcdc_bind_plane(device,
                                          image,
                                          mem,
                                          offset,
                                          image->planes[1].offset,
                                          image->fbcdc.stencil.header_size,
                                          image->fbcdc.stencil.data_bytes,
                                          image->fbcdc.stencil.is_large,
                                          image->fbcdc.stencil.pixfmt,
                                          image->fbcdc.stencil.swizzle,
                                          image->fbcdc.stencil.packed_8x8,
                                          &s_slot_index,
                                          &s_encoded_addr);
      if (res != VK_SUCCESS) {
         pvr_volcanic_fbcdc_free_slot(device->volcanic.fbcdc_table,
                                      image->fbcdc.is_large,
                                      slot_index);
         return res;
      }
      image->fbcdc.stencil.slot_index = s_slot_index;
      image->fbcdc.stencil.encoded_addr = s_encoded_addr;
   }

   image->fbcdc.slot_index = slot_index;
   image->fbcdc.encoded_addr = encoded_addr;
   image->fbcdc.bound = true;

   /* Last, because other threads can find the image from here on. */
   if (image->fbcdc.storage) {
      res = pvr_volcanic_fbcdc_register_storage_image(device, image);
      if (!image->fbcdc.storage_id) {
         pvr_volcanic_fbcdc_free_slot(device->volcanic.fbcdc_table,
                                      image->fbcdc.is_large,
                                      slot_index);
         image->fbcdc.encoded_addr = PVR_DEV_ADDR_INVALID;
         image->fbcdc.bound = false;
      }
   }

   return res;
}

void pvr_volcanic_fbcdc_unbind_image(struct pvr_device *device,
                                     struct pvr_image *image)
{
   if (!image->fbcdc.bound || !device || !device->volcanic.fbcdc_table)
      return;

   if (image->fbcdc.storage_id)
      pvr_volcanic_fbcdc_free_storage(device, image);

   if (image->fbcdc.split_ds) {
      pvr_volcanic_fbcdc_free_slot(device->volcanic.fbcdc_table,
                                   image->fbcdc.stencil.is_large,
                                   image->fbcdc.stencil.slot_index);
      image->fbcdc.stencil.encoded_addr = PVR_DEV_ADDR_INVALID;
   }
   pvr_volcanic_fbcdc_free_slot(device->volcanic.fbcdc_table,
                                image->fbcdc.is_large,
                                image->fbcdc.slot_index);
   image->fbcdc.bound = false;
   image->fbcdc.encoded_addr = PVR_DEV_ADDR_INVALID;
}
