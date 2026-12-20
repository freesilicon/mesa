/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/volcanic_hw_defs.h"
#include "pvr_bo.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_sampler.h"
#include "pvr_volcanic_private.h"
#include "util/bitset.h"
#include "util/format/u_format.h"
#include "util/format/u_formats.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_sampler.h"

#define PVR_VOLCANIC_TEX_FORMAT_COUNT 256U
#define PVR_VOLCANIC_BORDER_BUILTIN_COUNT (VK_BORDER_COLOR_INT_OPAQUE_WHITE + 1U)

struct pvr_volcanic_border_value {
   uint8_t value[16];
} PACKED;

static_assert(sizeof(struct pvr_volcanic_border_value) == 4U * sizeof(uint32_t),
              "struct pvr_volcanic_border_value must be 4 x u32");

struct pvr_volcanic_border_entry {
   struct pvr_volcanic_border_value values[PVR_VOLCANIC_TEX_FORMAT_COUNT];
} PACKED;

struct pvr_volcanic_border_color_table {
   simple_mtx_t mtx;
   BITSET_DECLARE(unused_entries, VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES);
   struct pvr_bo *table;
};

struct pvr_volcanic_tex_fmt_desc {
   enum pipe_format pipe_format_int;
   enum pipe_format pipe_format_float;
   bool present;
};

struct pvr_volcanic_tex_comp_desc {
   uint32_t tex_format_simple;
   bool present;
};

#define FMT(tex_fmt, p_int, p_flt)                         \
   [VOLCANIC_TEXSTATE_FORMAT_##tex_fmt] = {                \
      .pipe_format_int = PIPE_FORMAT_##p_int,              \
      .pipe_format_float = PIPE_FORMAT_##p_flt,            \
      .present = true,                                     \
   }

static const struct pvr_volcanic_tex_fmt_desc
   volcanic_tex_fmt_table[PVR_VOLCANIC_TEX_FORMAT_COUNT] = {
      FMT(U8,           R8_UINT,           R8_UNORM),
      FMT(S8,           R8_SINT,           R8_SNORM),
      FMT(A4R4G4B4,     A4R4G4B4_UINT,     A4R4G4B4_UNORM),
      FMT(A1R5G5B5,     A1R5G5B5_UINT,     B5G5R5A1_UNORM),
      FMT(R5G6B5,       R5G6B5_UINT,       B5G6R5_UNORM),
      FMT(U8U8,         R8G8_UINT,         R8G8_UNORM),
      FMT(S8S8,         R8G8_SINT,         R8G8_SNORM),
      FMT(U16,          R16_UINT,          R16_UNORM),
      FMT(S16,          R16_SINT,          R16_SNORM),
      FMT(F16,          NONE,              R16_FLOAT),
      FMT(U8U8U8U8,     R8G8B8A8_UINT,     R8G8B8A8_UNORM),
      FMT(S8S8S8S8,     R8G8B8A8_SINT,     R8G8B8A8_SNORM),
      FMT(A2R10B10G10,  R10G10B10A2_UINT,  R10G10B10A2_UNORM),
      FMT(U16U16,       R16G16_UINT,       R16G16_UNORM),
      FMT(S16S16,       R16G16_SINT,       R16G16_SNORM),
      FMT(F16F16,       NONE,              R16G16_FLOAT),
      FMT(F32,          NONE,              R32_FLOAT),
      FMT(X8U24,        NONE,              Z24X8_UNORM),
      FMT(ST8U24,       Z24_UNORM_S8_UINT, Z24_UNORM_S8_UINT),
      FMT(U8X24,        X24S8_UINT,        NONE),
      FMT(U32,          R32_UINT,          R32_UNORM),
      FMT(S32,          R32_SINT,          R32_SNORM),
      FMT(SE9995,       NONE,              R9G9B9E5_FLOAT),
      FMT(F16F16F16F16, NONE,              R16G16B16A16_FLOAT),
      FMT(U16U16U16U16, R16G16B16A16_UINT, R16G16B16A16_UNORM),
      FMT(S16S16S16S16, R16G16B16A16_SINT, R16G16B16A16_SNORM),
      FMT(U16U16U16,    R16G16B16_UINT,    R16G16B16_UNORM),
      FMT(S16S16S16,    R16G16B16_SINT,    R16G16B16_SNORM),
      FMT(F32F32,       NONE,              R32G32_FLOAT),
      FMT(U32U32,       R32G32_UINT,       R32G32_UNORM),
      FMT(S32S32,       R32G32_SINT,       R32G32_SNORM),
      FMT(X24U8F32,     Z32_FLOAT_S8X24_UINT, Z32_FLOAT_S8X24_UINT),
      FMT(X24X8F32,     NONE,              Z32_FLOAT_S8X24_UINT),
      FMT(X24G8X32,     X32_S8X24_UINT,    NONE),
      FMT(U8U8U8,       R8G8B8_UINT,       R8G8B8_UNORM),
      FMT(F32F32F32F32, NONE,              R32G32B32A32_FLOAT),
      FMT(U32U32U32U32, R32G32B32A32_UINT, R32G32B32A32_UNORM),
      FMT(S32S32S32S32, R32G32B32A32_SINT, R32G32B32A32_SNORM),
      FMT(F32F32F32,    NONE,              R32G32B32_FLOAT),
      FMT(U32U32U32,    R32G32B32_UINT,    R32G32B32_UNORM),
      FMT(S32S32S32,    R32G32B32_SINT,    R32G32B32_SNORM),
      FMT(F10F11F11,    NONE,              R11G11B10_FLOAT),
   };

#undef FMT

#define COMP(tex_fmt, simple_fmt)                                \
   [VOLCANIC_TEXSTATE_FORMAT_##tex_fmt] = {                      \
      .tex_format_simple = VOLCANIC_TEXSTATE_FORMAT_##simple_fmt,\
      .present = true,                                           \
   }

static const struct pvr_volcanic_tex_comp_desc
   volcanic_tex_comp_table[PVR_VOLCANIC_TEX_FORMAT_COUNT] = {
      COMP(UBC1,              U8U8U8U8),
      COMP(UBC2,              U8U8U8U8),
      COMP(UBC3,              U8U8U8U8),
      COMP(UBC4,              U8U8U8U8),
      COMP(SBC4,              S8S8S8S8),
      COMP(UBC5,              U8U8U8U8),
      COMP(SBC5,              S8S8S8S8),
      COMP(UBC6,              F16F16F16F16),
      COMP(SBC6,              F16F16F16F16),
      COMP(UBC7,              U8U8U8U8),
      COMP(ETC2_RGB,          U8U8U8U8),
      COMP(ETC2A_RGBA,        U8U8U8U8),
      COMP(ETC2_PUNCHTHROUGHA, U8U8U8U8),
      COMP(EAC_R11_UNSIGNED,  U16U16U16U16),
      COMP(EAC_R11_SIGNED,    S16S16S16S16),
      COMP(EAC_RG11_UNSIGNED, U16U16U16U16),
      COMP(EAC_RG11_SIGNED,   S16S16S16S16),
   };

#undef COMP

static bool pvr_volcanic_invert_swizzle(const unsigned char swz[4],
                                        unsigned char dst[4])
{
   bool found[4] = { false };

   for (unsigned i = 0; i < 4; i++) {
      const unsigned char c = swz[i];
      if (c > PIPE_SWIZZLE_W)
         continue;
      if (found[c])
         return false;
      dst[c] = i;
      found[c] = true;
   }
   return true;
}

static void pvr_volcanic_border_swizzle(
   union pipe_color_union *color,
   VkFormat vk_format,
   const struct pvr_volcanic_tex_fmt_desc *desc,
   bool is_int)
{
   const enum pipe_format tex_pf =
      is_int ? desc->pipe_format_int : desc->pipe_format_float;
   const enum pipe_format color_pf = vk_format_to_pipe_format(vk_format);
   const struct util_format_description *color_desc =
      util_format_description(color_pf);
   const struct util_format_description *tex_desc =
      util_format_description(tex_pf);

   if (color_desc->format == tex_pf ||
       memcmp(color_desc->swizzle, tex_desc->swizzle, sizeof(color_desc->swizzle)) == 0)
      return;

   const unsigned char *tpu_swizzle = pvr_get_format_swizzle_for_tpu(color_desc);
   unsigned char color_unswizzle[4] = {
      PIPE_SWIZZLE_0, PIPE_SWIZZLE_0, PIPE_SWIZZLE_0, PIPE_SWIZZLE_1,
   };
   ASSERTED bool ok = pvr_volcanic_invert_swizzle(tpu_swizzle, color_unswizzle);
   assert(ok);

   unsigned char composed[4];
   util_format_compose_swizzles(color_unswizzle, tex_desc->swizzle, composed);

   union pipe_color_union swizzled;
   util_format_apply_color_swizzle(&swizzled, color, composed, is_int);
   *color = swizzled;
}

static void pvr_volcanic_border_pack_single(
   struct pvr_volcanic_border_value *dst,
   const union pipe_color_union *color,
   const struct pvr_volcanic_tex_fmt_desc *desc,
   bool is_int,
   const struct pvr_device_info *dev_info)
{
   enum pipe_format pf = is_int ? desc->pipe_format_int : desc->pipe_format_float;
   if (pf == PIPE_FORMAT_NONE)
      return;

   memset(dst->value, 0, sizeof(dst->value));

   if (util_format_is_depth_or_stencil(pf)) {
      if (is_int) {
         const uint8_t s_color[4] = {
            color->ui[0], color->ui[1], color->ui[2], color->ui[3],
         };
         util_format_pack_s_8uint(pf, dst->value, s_color, 1);
      } else {
         util_format_pack_z_float(pf, dst->value, color->f, 1);
      }
   } else {
      if (PVR_HAS_FEATURE(dev_info, tpu_border_colour_enhanced) &&
          pf == PIPE_FORMAT_R9G9B9E5_FLOAT)
         pf = PIPE_FORMAT_R16G16B16A16_FLOAT;
      util_format_pack_rgba(pf, dst->value, color, 1);
   }
}

/* The enhanced TPU reads A for scalar formats, AR for pairs and RGA for
 * triples. Keep alternate encodings at fixed offsets from each logical
 * slot so a formatless sampler can be shared by differently sized views.
 */
enum border_bank {
   BORDER_RGBA,
   BORDER_AR,
   BORDER_RGA,
   BORDER_BGRA,
   BORDER_BANK_COUNT,
};

/* The hardware index is 12 bits. The allocation bitmap and the advertised
 * sampler limit count logical slots, not their physical encodings.
 */
static_assert(BORDER_BANK_COUNT * VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES <= 4096U,
              "border color index overflow");

static_assert(BORDER_BANK_COUNT == PCO_VOLCANIC_SAMPLER_BANK_COUNT,
              "one sampler state per border bank");

unsigned pvr_volcanic_border_bank(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8_SINT:
   case VK_FORMAT_R8G8_UINT:
   case VK_FORMAT_R8G8_SINT:
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R16_SINT:
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R16G16_SINT:
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
   case VK_FORMAT_S8_UINT:
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8_SNORM:
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R8G8_SNORM:
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16_SNORM:
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16G16_SNORM:
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_D16_UNORM:
   case VK_FORMAT_D32_SFLOAT:
   case VK_FORMAT_X8_D24_UNORM_PACK32:
   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return BORDER_AR;
   case VK_FORMAT_R8G8B8_UINT:
   case VK_FORMAT_R16G16B16_UINT:
   case VK_FORMAT_R16G16B16_SINT:
   case VK_FORMAT_R32G32B32_UINT:
   case VK_FORMAT_R32G32B32_SINT:
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
   case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
   case VK_FORMAT_B5G6R5_UNORM_PACK16:
      return BORDER_RGA;
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
      return BORDER_BGRA;
   default:
      return BORDER_RGBA;
   }
}

uint32_t pvr_volcanic_border_index(const struct pvr_sampler *sampler,
                                   unsigned bank)
{
   const uint32_t index = sampler->border_color_table_index;
   const struct pvr_device *device = vk_to_pvr_device(sampler->vk.base.device);
   if (bank == BORDER_RGBA ||
       !PVR_HAS_FEATURE(&device->pdevice->dev_info, tpu_border_colour_enhanced))
      return index;

   /* For formats without alpha the image swizzle supplies one. */
   if (bank == BORDER_AR || bank == BORDER_RGA) {
      if (index == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK)
         return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
      if (index == VK_BORDER_COLOR_INT_OPAQUE_BLACK)
         return VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
   }

   if (index < PVR_VOLCANIC_BORDER_BUILTIN_COUNT ||
       sampler->vk.format != VK_FORMAT_UNDEFINED)
      return index;

   return index + bank * VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES;
}

static void pvr_volcanic_border_fill_entry(
   struct pvr_volcanic_border_color_table *table,
   uint32_t index,
   VkFormat vk_format,
   const union pipe_color_union *color,
   bool is_int,
   const struct pvr_device_info *dev_info)
{
   /* With tpu_border_colour_enhanced, Volcanic HW indexes a flat 16-byte
    * RGBA32F/RGBA32U slot per bordercolor_index rather than [entry][texfmt].
    */
   if (PVR_HAS_FEATURE(dev_info, tpu_border_colour_enhanced)) {
      struct pvr_volcanic_border_value *values = table->table->bo->map;
      union pipe_color_union entries[BORDER_BANK_COUNT] = {
         [BORDER_RGBA] = *color,
         [BORDER_AR] = *color,
         [BORDER_RGA] = *color,
         [BORDER_BGRA] = *color,
      };
      entries[BORDER_AR].ui[3] = color->ui[0];
      entries[BORDER_AR].ui[0] = color->ui[1];
      entries[BORDER_RGA].ui[3] = color->ui[2];

      entries[BORDER_BGRA].ui[0] = color->ui[2];
      entries[BORDER_BGRA].ui[2] = color->ui[0];

      /* Typed samplers also work without a combined descriptor. */
      if (vk_format != VK_FORMAT_UNDEFINED)
         entries[BORDER_RGBA] = entries[pvr_volcanic_border_bank(vk_format)];

      for (unsigned i = 0; i < BORDER_BANK_COUNT; i++) {
         const unsigned slot = index + i * VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES;
         memcpy(values[slot].value, &entries[i], sizeof(values[slot].value));
      }
      return;
   }

   struct pvr_volcanic_border_entry *entries = table->table->bo->map;
   struct pvr_volcanic_border_entry *entry = &entries[index];

   for (uint32_t tf = 0U; tf < PVR_VOLCANIC_TEX_FORMAT_COUNT; tf++) {
      if (!volcanic_tex_fmt_table[tf].present)
         continue;
      const struct pvr_volcanic_tex_fmt_desc *desc = &volcanic_tex_fmt_table[tf];
      union pipe_color_union swizzled = *color;
      if (vk_format_is_color(vk_format))
         pvr_volcanic_border_swizzle(&swizzled, vk_format, desc, is_int);
      pvr_volcanic_border_pack_single(&entry->values[tf], &swizzled, desc, is_int, dev_info);
   }

   for (uint32_t tf = 0U; tf < PVR_VOLCANIC_TEX_FORMAT_COUNT; tf++) {
      if (!volcanic_tex_comp_table[tf].present)
         continue;
      const uint32_t simple = volcanic_tex_comp_table[tf].tex_format_simple;
      assert(simple < PVR_VOLCANIC_TEX_FORMAT_COUNT &&
             volcanic_tex_fmt_table[simple].present);
      pvr_volcanic_border_pack_single(&entry->values[tf], color,
                                      &volcanic_tex_fmt_table[simple],
                                      is_int, dev_info);
   }
}

VkResult pvr_volcanic_border_color_table_init(struct pvr_device *device)
{
   struct pvr_volcanic_border_color_table *table =
      vk_zalloc(&device->vk.alloc, sizeof(*table), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!table)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);
   const size_t entry_stride =
      PVR_HAS_FEATURE(dev_info, tpu_border_colour_enhanced)
         ? BORDER_BANK_COUNT * sizeof(struct pvr_volcanic_border_value)
         : sizeof(struct pvr_volcanic_border_entry);
   const uint32_t table_size =
      entry_stride * VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES;

   simple_mtx_init(&table->mtx, mtx_plain);
   BITSET_ONES(table->unused_entries);

   VkResult result = pvr_bo_alloc(device,
                                  device->heaps.general_heap,
                                  table_size,
                                  cache_line_size,
                                  PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                                  &table->table);
   if (result != VK_SUCCESS) {
      simple_mtx_destroy(&table->mtx);
      vk_free(&device->vk.alloc, table);
      return result;
   }

   BITSET_CLEAR_RANGE_INSIDE_WORD(table->unused_entries,
                                  0,
                                  PVR_VOLCANIC_BORDER_BUILTIN_COUNT - 1U);

   for (uint32_t i = 0U; i < PVR_VOLCANIC_BORDER_BUILTIN_COUNT; i++) {
      const VkClearColorValue color = vk_border_color_value(i);
      const bool is_int = vk_border_color_is_int(i);
      pvr_volcanic_border_fill_entry(table,
                                     i,
                                     VK_FORMAT_UNDEFINED,
                                     (const union pipe_color_union *)&color,
                                     is_int,
                                     dev_info);
   }

   pvr_bo_cpu_unmap(device, table->table);
   device->volcanic_border_table = table;
   return VK_SUCCESS;
}

void pvr_volcanic_border_color_table_finish(struct pvr_device *device)
{
   struct pvr_volcanic_border_color_table *table = device->volcanic_border_table;
   if (!table)
      return;

   pvr_bo_free(device, table->table);
   simple_mtx_destroy(&table->mtx);
   vk_free(&device->vk.alloc, table);
   device->volcanic_border_table = NULL;
}

VkResult pvr_volcanic_border_color_table_get_or_create_entry(
   struct pvr_device *device,
   const struct pvr_sampler *sampler,
   uint32_t *index_out)
{
   const VkBorderColor vk_type = sampler->vk.border_color;
   if (vk_type < PVR_VOLCANIC_BORDER_BUILTIN_COUNT) {
      *index_out = vk_type;
      return VK_SUCCESS;
   }

   struct pvr_volcanic_border_color_table *table = device->volcanic_border_table;
   if (!table)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   simple_mtx_lock(&table->mtx);
   const unsigned free_bit =
      BITSET_FFS(table->unused_entries);
   if (!free_bit || free_bit - 1U >= VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES) {
      simple_mtx_unlock(&table->mtx);
      return vk_errorf(sampler, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Volcanic border color table exhausted");
   }
   const uint32_t index = free_bit - 1U;
   BITSET_CLEAR(table->unused_entries, index);

   const bool map_table = !table->table->bo->map;
   if (map_table) {
      VkResult res = pvr_bo_cpu_map_unchanged(device, table->table);
      if (res != VK_SUCCESS) {
         BITSET_SET(table->unused_entries, index);
         simple_mtx_unlock(&table->mtx);
         return res;
      }
   }

   const bool is_int = vk_border_color_is_int(vk_type);
   const VkClearColorValue color = sampler->vk.border_color_value;
   pvr_volcanic_border_fill_entry(table,
                                  index,
                                  sampler->vk.format,
                                  (const union pipe_color_union *)&color,
                                  is_int,
                                  &device->pdevice->dev_info);
   if (map_table)
      pvr_bo_cpu_unmap(device, table->table);

   simple_mtx_unlock(&table->mtx);
   *index_out = index;
   return VK_SUCCESS;
}

void pvr_volcanic_border_color_table_release_entry(struct pvr_device *device,
                                                   uint32_t index)
{
   struct pvr_volcanic_border_color_table *table = device->volcanic_border_table;
   if (!table || index < PVR_VOLCANIC_BORDER_BUILTIN_COUNT ||
       index >= VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES)
      return;

   simple_mtx_lock(&table->mtx);
   BITSET_SET(table->unused_entries, index);
   simple_mtx_unlock(&table->mtx);
}

pvr_dev_addr_t pvr_volcanic_border_color_table_addr(const struct pvr_device *device)
{
   if (device->volcanic_border_table && device->volcanic_border_table->table)
      return device->volcanic_border_table->table->vma->dev_addr;
   if (device->null_state.zero_bo)
      return device->null_state.zero_bo->vma->dev_addr;
   return PVR_DEV_ADDR_INVALID;
}
