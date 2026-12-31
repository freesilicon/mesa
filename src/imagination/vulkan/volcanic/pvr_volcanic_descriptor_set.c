/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_descriptor_set.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "pco/pco.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "vk_alloc.h"
#include "pvr_entrypoints.h"
#include "pvr_iface.h"
#include "pvr_image.h"
#include "pvr_macros.h"
#include "pvr_sampler.h"
#include "pvr_volcanic_fbcdc_storage.h"
#include "pvr_volcanic_private.h"
#include "vk_descriptor_update_template.h"
#include "vk_format.h"
#include "util/u_math.h"

static uint8_t *
pvr_volcanic_desc_dst(struct pvr_descriptor_set *set,
                      const struct pvr_descriptor_set_layout_binding *binding,
                      uint32_t elem)
{
   if (!set->mapping || binding->offset == ~0U)
      return NULL;
   return (uint8_t *)set->mapping + binding->offset + elem * binding->stride;
}

/* Dynamic indexing can make PCO fetch even a small set by device address.
 * Publish the final bytes of each touched element before the update barrier,
 * without overwriting unrelated descriptors or copying dynamic offsets.
 */
static inline void
pvr_volcanic_publish_desc(struct pvr_descriptor_set *set,
                          const struct pvr_descriptor_set_layout_binding *binding,
                          uint32_t elem,
                          uint32_t count)
{
   if (!set->pool_mapping || binding->offset == ~0U || !binding->stride || !count)
      return;

   const size_t off = binding->offset + (size_t)elem * binding->stride;
   const size_t size = (size_t)count * binding->stride;
   assert(off + size <= set->size);
   memcpy((uint8_t *)set->pool_mapping + off,
          (const uint8_t *)set->mapping + off,
          size);
}

struct pvr_volcanic_publish_run {
   struct pvr_descriptor_set *set;
   const struct pvr_descriptor_set_layout_binding *binding;
   uint32_t start;
   uint32_t len;
};

static inline void
pvr_volcanic_publish_run_flush(struct pvr_volcanic_publish_run *run)
{
   if (run->len) {
      pvr_volcanic_publish_desc(run->set, run->binding, run->start, run->len);
      run->len = 0;
   }
}

static inline void
pvr_volcanic_publish_run_add(struct pvr_volcanic_publish_run *run,
                             const struct pvr_descriptor_set_layout_binding *binding,
                             uint32_t elem)
{
   if (!run->set->pool_mapping || binding->offset == ~0U || !binding->stride)
      return;

   if (run->len && run->binding == binding &&
       elem > run->start && elem - run->start == run->len) {
      run->len++;
      return;
   }

   pvr_volcanic_publish_run_flush(run);
   run->binding = binding;
   run->start = elem;
   run->len = 1;
}

static uint8_t *
pvr_volcanic_tex_state_dst(
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem)
{
   if (!set->tex_state_mapping || binding->tex_state_offset == ~0U ||
       !binding->tex_state_stride)
      return NULL;
   return (uint8_t *)set->tex_state_mapping + binding->tex_state_offset +
          elem * binding->tex_state_stride;
}

static uint32_t
pvr_volcanic_binding_elem_count(
   const struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding)
{
   if (binding->flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
      return set->variable_descriptor_count;
   return binding->descriptor_count;
}

static inline void pvr_volcanic_desc_write_barrier(void)
{
#if defined(__aarch64__)
   __asm__ volatile("dsb ishst" ::: "memory");
#else
   __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

static inline VkDescriptorType
pvr_volcanic_get_mutable_type(
   const struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem)
{
   if (binding->type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
      return binding->type;
   if (!set->mutable_types)
      return VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   const uint32_t slot = binding->mutable_slot_offset + elem;
   if (slot >= set->mutable_slot_count)
      return VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   const uint8_t raw = set->mutable_types[slot];
   if (!raw)
      return VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   return (VkDescriptorType)(raw - 1U);
}

static inline void
pvr_volcanic_set_mutable_type(
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   VkDescriptorType desc_type)
{
   if (binding->type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT || !set->mutable_types)
      return;
   const uint32_t slot = binding->mutable_slot_offset + elem;
   if (slot >= set->mutable_slot_count)
      return;
   if (desc_type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
      set->mutable_types[slot] = 0U;
   else
      set->mutable_types[slot] = (uint8_t)((uint32_t)desc_type + 1U);
}

static void pvr_volcanic_write_buffer_desc(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const VkDescriptorBufferInfo *binfo,
   VkDescriptorType type,
   uint32_t dst_binding)
{
   struct pvr_buffer_descriptor desc = { 0 };
   struct pvr_buffer *buf = NULL;

   if (binfo) {
      VK_FROM_HANDLE(pvr_buffer, tmp, binfo->buffer);
      buf = tmp;
   }

   if (buf) {
      desc.addr = PVR_DEV_ADDR_OFFSET(buf->dev_addr, binfo->offset).addr;
      desc.size = (uint32_t)vk_buffer_range(&buf->vk, binfo->offset, binfo->range);
      desc.offset = 0U;
      if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
         fprintf(stderr,
                 "[pvr-volcanic] UpdateDescriptorSets binding=%u elem=%u type=%d "
                 "buf_dev_addr=0x%" PRIx64 " binfo_off=0x%" PRIx64 " desc_addr=0x%" PRIx64
                 " desc_size=%u\n",
                 dst_binding,
                 elem,
                 (int)type,
                 buf->dev_addr.addr,
                 (uint64_t)binfo->offset,
                 desc.addr,
                 desc.size);
      }
   } else if (device && device->null_state.zero_bo &&
              device->null_state.zero_bo->vma) {
      /* nullDescriptor: point at the zero page so a null uniform/storage
       * buffer reads as zero memory instead of asserting. */
      desc.addr = device->null_state.zero_bo->vma->dev_addr.addr;
      desc.size = 0U;
      desc.offset = 0U;
   }

   if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
       type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
      if (binding->dynamic_buffer_idx != ~0U)
         set->dynamic_buffers[binding->dynamic_buffer_idx + elem] = desc;
   } else {
      uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
      if (dst && binding->stride >= sizeof(desc)) {
         if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
            memset(dst, 0, binding->stride);
         memcpy(dst, &desc, sizeof(desc));
      }
      if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
         uint8_t *tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
         if (tex_dst && binding->tex_state_stride)
            memset(tex_dst, 0, binding->tex_state_stride);
         pvr_volcanic_set_mutable_type(set, binding, elem, type);
      }
   }
}

/* Keep the original view format for copies to immutable samplers. The
 * packed image alone cannot distinguish BGRA from a swizzled RGBA view.
 * This metadata is not part of the sampler words sent to the TPU.
 */
#define COMBINED_VIEW_FORMAT PCO_SAMPLER_META_RSVD0

static void pvr_volcanic_write_sampler(
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_sampler *sampler,
   VkFormat format,
   VkDescriptorType desc_type,
   bool zero_mutable)
{
   uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
   uint8_t *tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
   const size_t offset = desc_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                            ? sizeof(struct pvr_image_descriptor) : 0;
   const struct pvr_sampler_descriptor *desc = sampler ? &sampler->descriptor : NULL;
   struct pvr_sampler_descriptor adjusted;

   /* Select the encoding for this pair, not for the shared sampler. */
   if (format != VK_FORMAT_UNDEFINED && sampler &&
       (sampler->border_color_table_index == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK ||
        sampler->border_color_table_index == VK_BORDER_COLOR_INT_OPAQUE_BLACK ||
        vk_border_color_is_custom(sampler->vk.border_color))) {
      const uint32_t index =
         pvr_volcanic_border_index(sampler, pvr_volcanic_border_bank(format));
      if (index != sampler->border_color_table_index) {
         adjusted = *desc;
         adjusted.words[1] = pvr_volcanic_pack_tex_sampler_word1(index);
         adjusted.gather_words[1] = adjusted.words[1];
         desc = &adjusted;
      }
   }

   if (dst && binding->stride >= offset + sizeof(*desc)) {
      if (zero_mutable && binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
         memset(dst, 0, binding->stride);
      if (desc)
         memcpy(dst + offset, desc, sizeof(*desc));
      else
         memset(dst + offset, 0, sizeof(*desc));

      if (desc_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
         struct pvr_combined_image_sampler_descriptor *combined = (void *)dst;
         combined->sampler.meta[COMBINED_VIEW_FORMAT] = format;
      }
   }

   if (tex_dst && desc_type == VK_DESCRIPTOR_TYPE_SAMPLER) {
      /* The view isn't known until the sample instruction. Keep both runs
       * contiguous so every pairing only needs a slot offset, even across
       * descriptor sets. Typed and format-independent entries repeat.
       */
      struct pvr_volcanic_sampler_states states = { 0 };
      assert(binding->tex_state_stride >= sizeof(states));
      if (zero_mutable && binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
         memset(tex_dst, 0, binding->tex_state_stride);
      if (desc) {
         for (unsigned i = 0; i < ARRAY_SIZE(states.normal); i++) {
            const uint32_t index = pvr_volcanic_border_index(sampler, i);
            states.normal[i][0] = desc->words[0];
            states.gather[i][0] = desc->gather_words[0];
            states.normal[i][1] = pvr_volcanic_pack_tex_sampler_word1(index);
            states.gather[i][1] = states.normal[i][1];
         }
      }
      memcpy(tex_dst, &states, sizeof(states));
   } else if (tex_dst && binding->tex_state_stride >= offset + sizeof(desc->words)) {
      if (desc)
         memcpy(tex_dst + offset, desc->words, sizeof(desc->words));
      else
         memset(tex_dst + offset, 0, sizeof(desc->words));
   }

   if (zero_mutable && binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
      pvr_volcanic_set_mutable_type(set, binding, elem, desc_type);
}

static uint32_t
pvr_volcanic_side_array_new_count(uint32_t slot, size_t elem_size)
{
   if (slot == UINT32_MAX || !elem_size)
      return 0U;

   const uint32_t needed = MAX2(slot + 1U, 16U);
   const uint32_t max_count =
      (uint32_t)MIN2((size_t)UINT32_MAX, SIZE_MAX / elem_size);
   if (needed > max_count)
      return 0U;

   /* util_next_power_of_two() shifts signed int 1, so stay at or below 2^30. */
   if (needed > (1U << 30))
      return needed <= (1U << 31) ? MIN2(1U << 31, max_count) : needed;

   return MIN2(util_next_power_of_two(needed), max_count);
}

static uint32_t
pvr_volcanic_fbcdc_slot(const struct pvr_descriptor_set_layout_binding *binding,
                        uint32_t elem)
{
   if (binding->fbcdc_slot_offset == ~0U ||
       elem >= UINT32_MAX - binding->fbcdc_slot_offset)
      return UINT32_MAX;
   return binding->fbcdc_slot_offset + elem;
}

static uint32_t
pvr_volcanic_storage_slot(const struct pvr_descriptor_set_layout_binding *binding,
                          uint32_t elem)
{
   return (binding->offset / (uint32_t)sizeof(struct pvr_image_descriptor)) + elem;
}

static uint32_t
pvr_volcanic_sampled_slot(const struct pvr_descriptor_set *set,
                          const struct pvr_descriptor_set_layout_binding *binding,
                          uint32_t elem)
{
   (void)set;
   if (binding->sampled_slot_offset == ~0U)
      return UINT32_MAX;
   return binding->sampled_slot_offset + elem;
}

static uint32_t
pvr_volcanic_sampled_slot_cap(const struct pvr_descriptor_set *set)
{
   const struct pvr_descriptor_set_layout *layout = set->layout;
   if (layout->has_variable_descriptor_count &&
       layout->variable_binding < layout->binding_count &&
       layout->bindings[layout->variable_binding].sampled_slot_offset != ~0U) {
      const uint32_t var_add =
         MIN2(set->variable_descriptor_count, PVR_VOLCANIC_SAMPLED_SLOT_ELEMS);
      if (layout->fixed_sampled_slot_count <= UINT32_MAX - var_add)
         return layout->fixed_sampled_slot_count + var_add;
   }
   return layout->sampled_slot_count;
}

static void
pvr_volcanic_set_sampled_range(struct pvr_device *device,
                               struct pvr_descriptor_set *set,
                               const struct pvr_descriptor_set_layout_binding *binding,
                               uint32_t elem,
                               uint64_t addr,
                               uint64_t size)
{
   if (!set->layout || elem >= PVR_VOLCANIC_SAMPLED_SLOT_ELEMS ||
       binding->sampled_slot_offset == ~0U)
      return;

   const uint32_t slot = pvr_volcanic_sampled_slot(set, binding, elem);
   if (slot >= set->sampled_image_count) {
      const uint32_t layout_cap = pvr_volcanic_sampled_slot_cap(set);
      if (slot >= layout_cap)
         return;
      uint32_t new_count =
         pvr_volcanic_side_array_new_count(slot, 2U * sizeof(uint64_t));
      if (!new_count)
         return;
      if (new_count > layout_cap)
         new_count = layout_cap;
      if (set->sampled_image_count == 0U) {
         uint64_t *buf = vk_zalloc(&device->vk.alloc,
                                   (size_t)new_count * 2U * sizeof(uint64_t),
                                   8U,
                                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!buf)
            return;
         set->sampled_image_addrs = buf;
         set->sampled_image_sizes = buf + new_count;
         set->sampled_image_count = new_count;
      } else {
         const uint32_t old_count = set->sampled_image_count;
         uint64_t *buf = vk_realloc(&device->vk.alloc,
                                    set->sampled_image_addrs,
                                    (size_t)new_count * 2U * sizeof(uint64_t),
                                    8U,
                                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!buf)
            return;
         uint64_t *new_addrs = buf;
         uint64_t *new_sizes = buf + new_count;
         memmove(new_sizes, buf + old_count, (size_t)old_count * sizeof(uint64_t));
         memset(new_addrs + old_count, 0,
                (size_t)(new_count - old_count) * sizeof(uint64_t));
         memset(new_sizes + old_count, 0,
                (size_t)(new_count - old_count) * sizeof(uint64_t));
         set->sampled_image_addrs = new_addrs;
         set->sampled_image_sizes = new_sizes;
         set->sampled_image_count = new_count;
      }
   }
   set->sampled_image_addrs[slot] = addr;
   set->sampled_image_sizes[slot] = size;
}

static void
pvr_volcanic_sampled_image_range(const struct pvr_image_view *iview,
                                 bool in_shadow,
                                 uint64_t *addr_out,
                                 uint64_t *size_out)
{
   *addr_out = 0U;
   *size_out = 0U;
   if (!iview)
      return;

   const struct pvr_image *image = pvr_image_view_get_image(iview);
   if (in_shadow) {
      const struct pvr_image *shadow =
         __atomic_load_n(&image->fbcdc.storage_shadow, __ATOMIC_ACQUIRE);
      if (shadow && shadow->dev_addr.addr && shadow->total_size) {
         *addr_out = shadow->dev_addr.addr;
         *size_out = shadow->total_size;
      } else {
         *addr_out = 1U;
      }
      return;
   }
   if (image->has_bptc_shadow && image->bptc_shadow_bo &&
       image->bptc_shadow_bo->vma && image->bptc_shadow_plane.size) {
      *addr_out = image->bptc_shadow_bo->vma->dev_addr.addr;
      *size_out = image->bptc_shadow_plane.size;
      return;
   }
   if (pvr_volcanic_image_view_byte_range(image, iview, false,
                                          addr_out, size_out))
      return;
   if (image->fbcdc.bound) {
      if (image->fbcdc.split_ds &&
          (iview->vk.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) &&
          !(iview->vk.aspects & VK_IMAGE_ASPECT_DEPTH_BIT)) {
         const uint64_t st_size =
            (uint64_t)image->fbcdc.stencil.header_size +
            image->fbcdc.stencil.data_bytes;
         if (image->fbcdc.stencil.encoded_addr.addr && st_size) {
            *addr_out = image->fbcdc.stencil.encoded_addr.addr;
            *size_out = st_size;
         } else {
            *addr_out = 1U;
         }
         return;
      }
      const uint64_t enc_size =
         (uint64_t)image->fbcdc.header_size + image->fbcdc.data_bytes;
      if (image->fbcdc.encoded_addr.addr && enc_size) {
         *addr_out = image->fbcdc.encoded_addr.addr;
         *size_out = enc_size;
      } else {
         *addr_out = 1U;
      }
      return;
   }
   if (image->dev_addr.addr && image->total_size) {
      *addr_out = image->dev_addr.addr;
      *size_out = image->total_size;
      return;
   }
   *addr_out = 1U;
}

static void pvr_volcanic_set_storage_pck_info(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   uint32_t pck_info,
   uint64_t image_size,
   VkDescriptorType desc_type)
{
   if (desc_type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
       binding->offset == ~0U || !device)
      return;

   /* In-memory sets keep hardware TEXSTATE in set->mapping and expose
    * formatless pack metadata through meta[PCO_IMAGE_META_PCK_INFO].
    * Write it directly so large bindless arrays never allocate a shadow copy.
    */
   uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
   if (dst && binding->stride >= sizeof(struct pvr_image_descriptor)) {
      struct pvr_image_descriptor *img_desc =
         (struct pvr_image_descriptor *)dst;
      img_desc->meta[PCO_IMAGE_META_PCK_INFO] = pck_info;
   }

   if (set->layout && set->layout->in_memory)
      return;

   const uint32_t slot = pvr_volcanic_storage_slot(binding, elem);
   if (slot >= set->storage_pck_info_count) {
      const uint32_t new_count =
         pvr_volcanic_side_array_new_count(slot, sizeof(uint32_t));
      if (!new_count)
         return;
      uint32_t *new_arr = vk_realloc(&device->vk.alloc,
                                     set->storage_pck_info,
                                     (size_t)new_count * sizeof(uint32_t),
                                     4U,
                                     VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!new_arr)
         return;
      for (uint32_t i = set->storage_pck_info_count; i < new_count; i++)
         new_arr[i] = PVR_PCK_FORMAT_INVALID;
      set->storage_pck_info = new_arr;
      set->storage_pck_info_count = new_count;
   }
   set->storage_pck_info[slot] = pck_info;

   if (slot >= set->storage_image_size_count) {
      const uint32_t new_count =
         pvr_volcanic_side_array_new_count(slot, sizeof(uint64_t));
      if (!new_count)
         return;
      uint64_t *new_sizes = vk_realloc(&device->vk.alloc,
                                       set->storage_image_sizes,
                                       (size_t)new_count * sizeof(uint64_t),
                                       8U,
                                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!new_sizes)
         return;
      for (uint32_t i = set->storage_image_size_count; i < new_count; i++)
         new_sizes[i] = 0U;
      set->storage_image_sizes = new_sizes;
      set->storage_image_size_count = new_count;
   }
   set->storage_image_sizes[slot] = image_size;
}

static bool pvr_volcanic_tracks_fbcdc_storage(
   const struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding)
{
   return set->track_fbcdc_storage && binding->offset != ~0U &&
          !(binding->flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);
}

static void pvr_volcanic_set_fbcdc_storage_ref(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   uint32_t ref)
{
   if (!pvr_volcanic_tracks_fbcdc_storage(set, binding)) {
      /* An untracked descriptor referring to a storage-capable FBCDC image. */
      if (ref && device->volcanic.fbcdc_table) {
         if (ref & PVR_VOLCANIC_FBCDC_REF_SHADOW) {
            p_atomic_set(&device->volcanic.fbcdc_table->storage_unknown_shadows,
                         true);
         }
         /* Sampled/combined UAB descriptors always point to the compressed
          * image; only poison storage_unknown_images once one actually refers
          * to a storage-capable FBCDC image.
          */
         if ((binding->flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) &&
             !(ref & 1U) &&
             !p_atomic_read(&device->volcanic.fbcdc_table->storage_unknown_images)) {
            p_atomic_set(&device->volcanic.fbcdc_table->storage_unknown_images,
                         true);
         }
      }
      return;
   }

   const uint32_t slot = pvr_volcanic_fbcdc_slot(binding, elem);
   if (slot == UINT32_MAX) {
      if (ref)
         set->has_unknown_fbcdc_refs = true;
      return;
   }
   if (slot >= set->fbcdc_storage_ref_count) {
      if (!ref)
         return;
      const uint32_t new_count =
         pvr_volcanic_side_array_new_count(slot, sizeof(uint32_t));
      uint32_t *new_refs =
         new_count ? vk_realloc(&device->vk.alloc,
                                set->fbcdc_storage_refs,
                                (size_t)new_count * sizeof(uint32_t),
                                4U,
                                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT)
                   : NULL;
      if (!new_refs) {
         /* Shaders would see stale texels, and there is no result to return. */
         vk_device_set_lost(&device->vk, "out of memory tracking descriptors");
         return;
      }
      memset(new_refs + set->fbcdc_storage_ref_count,
             0,
             (size_t)(new_count - set->fbcdc_storage_ref_count) *
                sizeof(uint32_t));
      set->fbcdc_storage_refs = new_refs;
      set->fbcdc_storage_ref_count = new_count;
   }

   const uint32_t old_ref = set->fbcdc_storage_refs[slot];
   if (old_ref == ref)
      return;

   const uint32_t old_used = set->fbcdc_storage_refs_used;
   set->fbcdc_storage_refs_used = old_used + (ref != 0U) - (old_ref != 0U);
   set->fbcdc_storage_refs_storage_used +=
      (ref & 1U) - (old_ref & 1U);
   set->fbcdc_storage_refs[slot] = ref;
   if (set->fbcdc_storage_refs_used == 0U) {
      set->fbcdc_storage_ref_first = UINT32_MAX;
      set->fbcdc_storage_ref_last = 0U;
   } else if (ref != 0U) {
      if (old_used == 0U) {
         set->fbcdc_storage_ref_first = slot;
         set->fbcdc_storage_ref_last = slot;
      } else {
         if (slot < set->fbcdc_storage_ref_first)
            set->fbcdc_storage_ref_first = slot;
         if (slot > set->fbcdc_storage_ref_last)
            set->fbcdc_storage_ref_last = slot;
      }
   }
}

/* Remember which descriptors refer to images that may have a storage shadow. */
static void pvr_volcanic_track_image(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_image_view *iview,
   VkDescriptorType desc_type,
   bool in_shadow)
{
   const bool is_storage = desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   const struct pvr_image *image = iview ? pvr_image_view_get_image(iview) : NULL;
   uint32_t ref = 0U;

   if (image && image->fbcdc.storage_id)
      ref = PVR_FBCDC_STORAGE_REF(image->fbcdc.storage_id, is_storage);
   if (in_shadow)
      ref |= PVR_VOLCANIC_FBCDC_REF_SHADOW;
   pvr_volcanic_set_fbcdc_storage_ref(device, set, binding, elem, ref);
}

/* Get the texture state for a descriptor that isn't for storage. Returns whether
 * it refers to the storage shadow of an image that has moved there. Command
 * buffers have to know which one it is.
 */
static bool
pvr_volcanic_sampled_image_state(const struct pvr_descriptor_set *set,
                                 const struct pvr_descriptor_set_layout_binding *binding,
                                 const struct pvr_image_view *iview,
                                 struct pvr_image_descriptor *state)
{
   const struct pvr_image *image = pvr_image_view_get_image(iview);

   if (!pvr_volcanic_fbcdc_storage_has_moved(image) ||
       !pvr_volcanic_tracks_fbcdc_storage(set, binding)) {
      *state = iview->image_state[PVR_TEXTURE_STATE_SAMPLE];
      return false;
   }

   /* It only differs in what CreateImageView() omits, the address. */
   *state = iview->image_state[PVR_TEXTURE_STATE_STORAGE];
   state->words[1] |= image->fbcdc.storage_shadow->dev_addr.addr;
   return true;
}

static void pvr_volcanic_write_image(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_image_view *iview,
   VkDescriptorType desc_type)
{
   const bool is_mutable = binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   struct pvr_image *shadowed = NULL;

   if (desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && iview) {
      struct pvr_image *image =
         container_of(iview->vk.image, struct pvr_image, vk);
      if (image->fbcdc.storage) {
         const VkResult result =
            pvr_volcanic_fbcdc_ensure_storage_shadow(device, image);
         if (result == VK_SUCCESS) {
            shadowed = image;
         } else {
            /* Never let a shader write to compressed tiles. */
            vk_device_set_lost(&device->vk, "no storage shadow (%d)", result);
            iview = NULL;
         }
      }
   }

   const uint32_t pck_info =
      (desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && iview)
         ? pco_setup_pck_info(vk_format_to_pipe_format(iview->vk.format))
         : PVR_PCK_FORMAT_INVALID;

   /* Input attachments are read-only and never cubes, so sampling state fits. */
   struct pvr_image_descriptor state = { 0 };
   bool in_shadow = false;
   if (iview && desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
      state = iview->image_state[PVR_TEXTURE_STATE_STORAGE];
   else if (iview)
      in_shadow = pvr_volcanic_sampled_image_state(set, binding, iview, &state);
   if (shadowed) {
      const uint64_t addr = shadowed->fbcdc.storage_shadow->dev_addr.addr;
      /* The low bits of WORD1 hold the address, see below. */
      assert(addr < (UINT64_C(1) << 45));
      state.words[1] |= addr;
   }

   uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
   if (dst) {
      if (is_mutable && binding->stride > 0U)
         memset(dst, 0, binding->stride);
      if (!iview) {
         if (!is_mutable && binding->stride > 0U)
            memset(dst, 0, binding->stride);
      } else if (binding->stride >= sizeof(state)) {
         memcpy(dst, &state, sizeof(state));
         if (desc_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
            /* Shader copy only. The TPU still gets the original WORD3. */
            struct pvr_image_descriptor *desc = (void *)dst;
            desc->meta[PCO_VOLCANIC_IMAGE_META_BORDER_BANK] =
               pvr_volcanic_border_bank(iview->vk.format);
         }
         if (desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
             iview->vk.layer_count > 1) {
            /* DMA atomics need the physical pitch including mip tails and
             * layer padding. Keep the separate TPU descriptor pristine.
             */
            const struct pvr_image *image = pvr_image_view_get_image(iview);
            struct pvr_image_descriptor *desc = (void *)dst;
            desc->meta[PCO_VOLCANIC_IMAGE_META_LAYER_SIZE] =
               image->planes[0].layer_size;
         }
      }
   }

   /* DMA atomics use WORD1 directly, unlike the TPU which applies
    * BASELEVEL to the start of the chain. Rebase only the shader copy.
    * The address occupies the low bits of WORD1 and the entire allocation
    * lies in one device heap. Save the delta for static TPU uploads.
    */
   if (desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && iview && dst &&
       binding->stride >= sizeof(struct pvr_image_descriptor) &&
       iview->vk.base_mip_level &&
       (iview->vk.format == VK_FORMAT_R32_UINT ||
        iview->vk.format == VK_FORMAT_R32_SINT)) {
      const struct pvr_image *image = pvr_image_view_get_image(iview);
      const uint32_t offset =
         image->planes[0].mip_levels[iview->vk.base_mip_level].offset;
      struct pvr_image_descriptor *desc = (void *)dst;
      desc->words[1] += offset;
      desc->meta[PVR_VOLCANIC_STORAGE_MIP_OFFSET] = offset;
   }

   const uint64_t image_size =
      (desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && iview)
         ? (shadowed ? shadowed->fbcdc.storage_shadow
                     : pvr_image_view_get_image(iview))->total_size
         : 0U;
   pvr_volcanic_set_storage_pck_info(device, set, binding, elem, pck_info,
                                     image_size, desc_type);
   pvr_volcanic_track_image(device, set, binding, elem, iview, desc_type,
                            in_shadow);
   if (desc_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
       desc_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
      uint64_t addr = 0U;
      uint64_t size = 0U;
      pvr_volcanic_sampled_image_range(iview, in_shadow, &addr, &size);
      pvr_volcanic_set_sampled_range(device, set, binding, elem, addr, size);
   }

   uint8_t *tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
   if (tex_dst && binding->tex_state_stride >= sizeof(state)) {
      if (is_mutable)
         memset(tex_dst, 0, binding->tex_state_stride);
      if (iview) {
         memcpy(tex_dst, &state, sizeof(state));
      } else if ((desc_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                  desc_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) &&
                 device && device->null_state.zero_bo) {
         memcpy(tex_dst, &device->null_state.null_image, sizeof(state));
      } else if (!is_mutable) {
         memset(tex_dst, 0, sizeof(state));
      }
   }

   if (is_mutable)
      pvr_volcanic_set_mutable_type(set, binding, elem, desc_type);
}

static void pvr_volcanic_write_buffer_view(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   VkBufferView view,
   VkDescriptorType desc_type)
{
   const bool is_mutable = binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   VK_FROM_HANDLE(pvr_buffer_view, bview, view);
   uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
   if (dst && binding->stride >= sizeof(bview->image_state)) {
      if (is_mutable)
         memset(dst, 0, binding->stride);
      if (bview)
         memcpy(dst, &bview->image_state, sizeof(bview->image_state));
      else if (!is_mutable)
         memset(dst, 0, sizeof(bview->image_state));
   }

   uint8_t *tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
   if (tex_dst && binding->tex_state_stride >= sizeof(bview->image_state)) {
      if (is_mutable)
         memset(tex_dst, 0, binding->tex_state_stride);
      if (bview) {
         memcpy(tex_dst, bview->image_state.words, sizeof(bview->image_state.words));
         memset(tex_dst + sizeof(bview->image_state.words),
                0,
                sizeof(bview->image_state) - sizeof(bview->image_state.words));
      } else if (!is_mutable) {
         memset(tex_dst, 0, sizeof(bview->image_state));
      }
   }

   if (is_mutable)
      pvr_volcanic_set_mutable_type(set, binding, elem, desc_type);

   if (desc_type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) {
      uint64_t addr = 0U;
      uint64_t size = 0U;
      if (bview && bview->vk.buffer) {
         const struct pvr_buffer *buf =
            container_of(bview->vk.buffer, struct pvr_buffer, vk);
         if (buf->dev_addr.addr && bview->vk.range) {
            addr = PVR_DEV_ADDR_OFFSET(buf->dev_addr, bview->vk.offset).addr;
            size = bview->vk.range;
         } else {
            addr = 1U;
         }
      }
      pvr_volcanic_set_sampled_range(device, set, binding, elem, addr, size);
   }
}

static void pvr_volcanic_write_combined(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_image_view *iview,
   const struct pvr_sampler *sampler)
{
   const bool is_mutable = binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
   const size_t img_sz = sizeof(struct pvr_image_descriptor);
   const size_t smp_sz = sizeof(struct pvr_sampler_descriptor);
   struct pvr_image_descriptor state = { 0 };
   const bool in_shadow =
      iview && pvr_volcanic_sampled_image_state(set, binding, iview, &state);
   if (dst) {
      if (is_mutable && binding->stride > 0U)
         memset(dst, 0, binding->stride);
      if (binding->stride < img_sz + smp_sz) {
         if (!is_mutable && binding->stride > 0U)
            memset(dst, 0, binding->stride);
      } else if (iview) {
         memcpy(dst, &state, img_sz);
      } else if (!is_mutable) {
         memset(dst, 0, img_sz);
      }
   }

   uint8_t *tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
   if (tex_dst &&
       binding->tex_state_stride >= img_sz + sizeof(sampler->descriptor.words)) {
      if (is_mutable)
         memset(tex_dst, 0, binding->tex_state_stride);
      if (iview)
         memcpy(tex_dst, &state, img_sz);
      else if (device && device->null_state.zero_bo)
         memcpy(tex_dst, &device->null_state.null_image, img_sz);
      else if (!is_mutable)
         memset(tex_dst, 0, img_sz);
   }

   pvr_volcanic_track_image(device, set, binding, elem, iview,
                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, in_shadow);
   {
      uint64_t addr = 0U;
      uint64_t size = 0U;
      pvr_volcanic_sampled_image_range(iview, in_shadow, &addr, &size);
      pvr_volcanic_set_sampled_range(device, set, binding, elem, addr, size);
   }

   if (binding->immutable_samplers)
      sampler = binding->immutable_samplers[elem];
   pvr_volcanic_write_sampler(set, binding, elem, sampler,
                              iview ? iview->vk.format : VK_FORMAT_UNDEFINED,
                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                              false);

   if (is_mutable)
      pvr_volcanic_set_mutable_type(set, binding, elem,
                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
}

void PVR_PER_ARCH(descriptor_set_write_immutable_samplers)(
   struct pvr_descriptor_set_layout *layout,
   struct pvr_descriptor_set *set)
{
   if (!layout || !set || (!set->mapping && !set->tex_state_mapping))
      return;

   for (uint32_t b = 0; b < layout->binding_count; b++) {
      const struct pvr_descriptor_set_layout_binding *binding =
         &layout->bindings[b];

      if (!binding->immutable_samplers)
         continue;

      const uint32_t elem_count =
         MIN2(binding->immutable_sampler_count,
              pvr_volcanic_binding_elem_count(set, binding));
      for (uint32_t i = 0; i < elem_count; i++) {
         pvr_volcanic_write_sampler(set,
                                    binding,
                                    i,
                                    binding->immutable_samplers[i],
                                    VK_FORMAT_UNDEFINED,
                                    binding->type,
                                    false);
      }
      if (elem_count)
         pvr_volcanic_publish_desc(set, binding, 0, elem_count);
   }
}

/* A write, template entry or copy can continue into consecutive bindings,
 * including across empty binding numbers.
 */
static bool pvr_volcanic_descriptor_element(
   const struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding **binding,
   uint32_t *element)
{
   const struct pvr_descriptor_set_layout *layout = set->layout;
   while (*binding < layout->bindings + layout->binding_count) {
      const uint32_t count = pvr_volcanic_binding_elem_count(set, *binding);
      if (*element < count)
         return true;
      *element -= count;
      ++*binding;
   }
   return false;
}

static void pvr_volcanic_write_inline_block(
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t element,
   const uint8_t *data,
   uint32_t size)
{
   while (size && pvr_volcanic_descriptor_element(set, &binding, &element)) {
      const uint32_t count =
         MIN2(size, pvr_volcanic_binding_elem_count(set, binding) - element);
      uint8_t *dst = pvr_volcanic_desc_dst(set, binding, element);
      if (dst) {
         memcpy(dst, data, count);
         pvr_volcanic_publish_desc(set, binding, element, count);
      }
      data += count;
      size -= count;
      element += count;
   }
}

void pvr_volcanic_write_descriptor_set(struct pvr_device *device,
                                       struct pvr_descriptor_set *set,
                                       const VkWriteDescriptorSet *write)
{
   if (!set || !set->layout || !write)
      return;

   const struct pvr_descriptor_set_layout *layout = set->layout;
   set->update_gen++;
   if (write->dstBinding >= layout->binding_count)
      return;

   const struct pvr_descriptor_set_layout_binding *binding =
      &layout->bindings[write->dstBinding];

   if (write->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      const VkWriteDescriptorSetInlineUniformBlock *block =
         vk_find_struct_const(write->pNext, WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
      if (block) {
         pvr_volcanic_write_inline_block(set, binding, write->dstArrayElement,
                                         block->pData, write->descriptorCount);
      }
      return;
   }

   struct pvr_volcanic_publish_run run = { .set = set };
   uint32_t elem = write->dstArrayElement;
   for (uint32_t j = 0; j < write->descriptorCount; j++, elem++) {
      if (!pvr_volcanic_descriptor_element(set, &binding, &elem))
         break;

      if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
         pvr_volcanic_set_fbcdc_storage_ref(device, set, binding, elem, 0U);

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         pvr_volcanic_write_buffer_view(device, set, binding, elem,
                                        write->pTexelBufferView[j],
                                        write->descriptorType);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         pvr_volcanic_write_buffer_desc(device,
                                        set,
                                        binding,
                                        elem,
                                        &write->pBufferInfo[j],
                                        write->descriptorType,
                                        write->dstBinding);
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLER: {
         if (binding->immutable_samplers)
            break;
         VK_FROM_HANDLE(pvr_sampler, sampler, write->pImageInfo[j].sampler);
         pvr_volcanic_write_sampler(set, binding, elem, sampler,
                                    VK_FORMAT_UNDEFINED,
                                    VK_DESCRIPTOR_TYPE_SAMPLER,
                                    true);
         break;
      }

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
         VK_FROM_HANDLE(pvr_image_view, iview, write->pImageInfo[j].imageView);
         pvr_volcanic_write_image(device, set, binding, elem, iview,
                                  write->descriptorType);
         break;
      }

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
         VK_FROM_HANDLE(pvr_image_view, iview, write->pImageInfo[j].imageView);
         VK_FROM_HANDLE(pvr_sampler,
                        sampler,
                        binding->immutable_samplers ? VK_NULL_HANDLE
                                                    : write->pImageInfo[j].sampler);
         pvr_volcanic_write_combined(device, set, binding, elem, iview, sampler);
         break;
      }

      default:
         break;
      }
      pvr_volcanic_publish_run_add(&run, binding, elem);
   }
   pvr_volcanic_publish_run_flush(&run);
}

void PVR_PER_ARCH(UpdateDescriptorSets)(
   VkDevice _device,
   uint32_t descriptorWriteCount,
   const VkWriteDescriptorSet *pDescriptorWrites,
   uint32_t descriptorCopyCount,
   const VkCopyDescriptorSet *pDescriptorCopies)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   bool wrote_gpu_mem = false;

   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[i];
      VK_FROM_HANDLE(pvr_descriptor_set, set, write->dstSet);
      pvr_volcanic_write_descriptor_set(device, set, write);
      if (write->descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
          write->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
         wrote_gpu_mem = true;
      }
   }

   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[i];
      VK_FROM_HANDLE(pvr_descriptor_set, src, copy->srcSet);
      VK_FROM_HANDLE(pvr_descriptor_set, dst, copy->dstSet);

      if (!src || !dst || !src->layout || !dst->layout)
         continue;
      dst->update_gen++;
      if (copy->srcBinding >= src->layout->binding_count ||
          copy->dstBinding >= dst->layout->binding_count)
         continue;

      const struct pvr_descriptor_set_layout_binding *sb =
         &src->layout->bindings[copy->srcBinding];
      const struct pvr_descriptor_set_layout_binding *db =
         &dst->layout->bindings[copy->dstBinding];

      struct pvr_volcanic_publish_run run = { .set = dst };
      uint32_t si = copy->srcArrayElement, di = copy->dstArrayElement;
      for (unsigned j = 0; j < copy->descriptorCount; j++, si++, di++) {
         if (!pvr_volcanic_descriptor_element(src, &sb, &si) ||
             !pvr_volcanic_descriptor_element(dst, &db, &di))
            break;
         if (sb->dynamic_buffer_idx != ~0U && db->dynamic_buffer_idx != ~0U) {
            dst->dynamic_buffers[db->dynamic_buffer_idx + di] =
               src->dynamic_buffers[sb->dynamic_buffer_idx + si];
         } else {
            wrote_gpu_mem = true;
            const bool src_mutable = sb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
            const bool dst_mutable = db->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
            const VkDescriptorType src_type =
               src_mutable ? pvr_volcanic_get_mutable_type(src, sb, si)
                           : sb->type;
            const VkDescriptorType dst_type = dst_mutable ? src_type : db->type;
            const bool src_unset =
               src_mutable && src_type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;

            uint8_t *src_ptr = pvr_volcanic_desc_dst(src, sb, si);
            uint8_t *dst_ptr = pvr_volcanic_desc_dst(dst, db, di);
            if (src_unset) {
               if (dst_ptr && db->stride)
                  memset(dst_ptr, 0, db->stride);
            } else if (src_ptr && dst_ptr) {
               size_t size = 0;
               if (src_type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
                   !vk_descriptor_type_is_dynamic(src_type)) {
                  size = (!src_mutable && !dst_mutable && sb->stride == db->stride)
                            ? db->stride
                            : pvr_descriptor_size(src_type);
                  size = MIN2(size, MIN2(sb->stride, db->stride));
               }
               if (db->immutable_samplers)
                  size = db->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                            ? sizeof(struct pvr_image_descriptor) : 0;
               if (dst_mutable && db->stride)
                  memset(dst_ptr, 0, db->stride);
               if (size)
                  memcpy(dst_ptr, src_ptr, size);
            }

            uint8_t *src_tex_ptr = pvr_volcanic_tex_state_dst(src, sb, si);
            uint8_t *dst_tex_ptr = pvr_volcanic_tex_state_dst(dst, db, di);
            if (src_unset) {
               if (dst_tex_ptr && db->tex_state_stride)
                  memset(dst_tex_ptr, 0, db->tex_state_stride);
            } else if (dst_tex_ptr && db->tex_state_stride) {
               size_t tex_size = 0;
               if (src_tex_ptr &&
                   src_type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
                   !vk_descriptor_type_is_dynamic(src_type)) {
                  tex_size = (!src_mutable && !dst_mutable &&
                              sb->tex_state_stride == db->tex_state_stride)
                                ? db->tex_state_stride
                                : pvr_descriptor_tex_state_stride(src_type);
                  tex_size = MIN2(tex_size,
                                  MIN2(sb->tex_state_stride, db->tex_state_stride));
               }
               if (db->immutable_samplers)
                  tex_size = db->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                ? sizeof(struct pvr_image_descriptor) : 0;
               if (dst_mutable)
                  memset(dst_tex_ptr, 0, db->tex_state_stride);
               if (tex_size)
                  memcpy(dst_tex_ptr, src_tex_ptr, tex_size);
            }

            if (db->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
                db->immutable_samplers) {
               const struct pvr_combined_image_sampler_descriptor *combined =
                  (const void *)src_ptr;
               const VkFormat format = combined && sb->stride >= sizeof(*combined)
                  ? combined->sampler.meta[COMBINED_VIEW_FORMAT] : VK_FORMAT_UNDEFINED;
               pvr_volcanic_write_sampler(dst, db, di, db->immutable_samplers[di],
                                          format, db->type, false);
            }
            if (dst_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                dst_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                dst_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
                dst_type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) {
               uint64_t addr = 0U;
               uint64_t size = 0U;
               if (!src_unset && src->sampled_image_addrs &&
                   src->sampled_image_sizes &&
                   sb->sampled_slot_offset != ~0U &&
                   si < PVR_VOLCANIC_SAMPLED_SLOT_ELEMS) {
                  const uint32_t src_slot =
                     pvr_volcanic_sampled_slot(src, sb, si);
                  if (src_slot < src->sampled_image_count) {
                     addr = src->sampled_image_addrs[src_slot];
                     size = src->sampled_image_sizes[src_slot];
                  } else {
                     addr = 1U;
                  }
               } else if (!src_unset) {
                  addr = 1U;
               }
               pvr_volcanic_set_sampled_range(device, dst, db, di, addr, size);
            }
            if (dst_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
               uint32_t pck_info = PVR_PCK_FORMAT_INVALID;
               uint64_t image_size = 0U;
               if (src_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
                  if (src->layout->in_memory && src_ptr &&
                      sb->stride >= sizeof(struct pvr_image_descriptor)) {
                     const struct pvr_image_descriptor *src_img =
                        (const void *)src_ptr;
                     pck_info = src_img->meta[PCO_IMAGE_META_PCK_INFO];
                  } else if (src->storage_pck_info) {
                     const uint32_t src_slot = pvr_volcanic_storage_slot(sb, si);
                     if (src_slot < src->storage_pck_info_count)
                        pck_info = src->storage_pck_info[src_slot];
                     if (src->storage_image_sizes &&
                         src_slot < src->storage_image_size_count)
                        image_size = src->storage_image_sizes[src_slot];
                  }
               }
               pvr_volcanic_set_storage_pck_info(device, dst, db, di, pck_info,
                                                 image_size, dst_type);
            }
            if (dst_mutable)
               pvr_volcanic_set_mutable_type(dst, db, di, src_type);
            if ((sb->flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) &&
                !(db->flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) &&
                (src_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                 src_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                 src_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE))
               dst->has_unknown_fbcdc_refs = true;
            const uint32_t src_ref_slot = pvr_volcanic_fbcdc_slot(sb, si);
            pvr_volcanic_set_fbcdc_storage_ref(
               device, dst, db, di,
               (!src_unset && src_ref_slot < src->fbcdc_storage_ref_count)
                  ? src->fbcdc_storage_refs[src_ref_slot]
                  : 0U);
            pvr_volcanic_publish_run_add(&run, db, di);
         }
      }
      pvr_volcanic_publish_run_flush(&run);
   }

   if (wrote_gpu_mem)
      pvr_volcanic_desc_write_barrier();
}

void pvr_volcanic_update_descriptor_set_with_template(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct vk_descriptor_update_template *templ,
   const void *pData)
{
   if (!templ || !set || !set->layout || !pData)
      return;
   set->update_gen++;

   struct pvr_volcanic_publish_run run = { .set = set };
   bool wrote_gpu_mem = false;

   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &templ->entries[i];
      if (entry->binding >= set->layout->binding_count)
         continue;
      const struct pvr_descriptor_set_layout_binding *binding =
         &set->layout->bindings[entry->binding];
      const uint8_t *data = (const uint8_t *)pData + entry->offset;

      if (entry->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         pvr_volcanic_publish_run_flush(&run);
         pvr_volcanic_write_inline_block(set, binding, entry->array_element,
                                         data, entry->array_count);
         wrote_gpu_mem |= entry->array_count != 0U;
         continue;
      }

      uint32_t elem = entry->array_element;
      for (uint32_t j = 0; j < entry->array_count; j++, elem++) {
         if (!pvr_volcanic_descriptor_element(set, &binding, &elem))
            break;
         const void *elem_data = data + j * entry->stride;

         if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
            pvr_volcanic_set_fbcdc_storage_ref(device, set, binding, elem, 0U);

         switch (entry->type) {
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
            VkBufferView view;
            memcpy(&view, elem_data, sizeof(view));
            pvr_volcanic_write_buffer_view(device, set, binding, elem, view,
                                           entry->type);
            wrote_gpu_mem = true;
            break;
         }

         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
            const VkDescriptorBufferInfo *binfo =
               (const VkDescriptorBufferInfo *)elem_data;
            pvr_volcanic_write_buffer_desc(device,
                                           set,
                                           binding,
                                           elem,
                                           binfo,
                                           entry->type,
                                           entry->binding);
            if (entry->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
                entry->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
               wrote_gpu_mem = true;
            break;
         }

         case VK_DESCRIPTOR_TYPE_SAMPLER: {
            if (binding->immutable_samplers)
               break;
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)elem_data;
            VK_FROM_HANDLE(pvr_sampler, sampler, info->sampler);
            pvr_volcanic_write_sampler(set, binding, elem, sampler,
                                       VK_FORMAT_UNDEFINED,
                                       VK_DESCRIPTOR_TYPE_SAMPLER,
                                       true);
            wrote_gpu_mem = true;
            break;
         }

         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)elem_data;
            VK_FROM_HANDLE(pvr_image_view, iview, info->imageView);
            pvr_volcanic_write_image(device, set, binding, elem, iview,
                                     entry->type);
            wrote_gpu_mem = true;
            break;
         }

         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
            const VkDescriptorImageInfo *info =
               (const VkDescriptorImageInfo *)elem_data;
            VK_FROM_HANDLE(pvr_image_view, iview, info->imageView);
            VK_FROM_HANDLE(pvr_sampler, sampler, binding->immutable_samplers ? VK_NULL_HANDLE : info->sampler);
            pvr_volcanic_write_combined(device, set, binding, elem, iview, sampler);
            wrote_gpu_mem = true;
            break;
         }

         default:
            break;
         }
         pvr_volcanic_publish_run_add(&run, binding, elem);
      }
   }

   pvr_volcanic_publish_run_flush(&run);
   if (wrote_gpu_mem)
      pvr_volcanic_desc_write_barrier();
}

void PVR_PER_ARCH(UpdateDescriptorSetWithTemplate)(
   VkDevice _device,
   VkDescriptorSet descriptorSet,
   VkDescriptorUpdateTemplate descriptorUpdateTemplate,
   const void *pData)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, descriptorUpdateTemplate);
   VK_FROM_HANDLE(pvr_descriptor_set, set, descriptorSet);

   pvr_volcanic_update_descriptor_set_with_template(device, set, templ, pData);
}
