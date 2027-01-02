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
   size_t start_off;
   size_t end_off;
};

#define PVR_VOLCANIC_RUN_IMMEDIATE_BIT ((size_t)1U << (sizeof(size_t) * 8U - 1U))

static inline size_t
pvr_volcanic_publish_run_end(const struct pvr_volcanic_publish_run *run)
{
   return run->end_off & ~PVR_VOLCANIC_RUN_IMMEDIATE_BIT;
}

static inline bool
pvr_volcanic_publish_run_immediate(const struct pvr_volcanic_publish_run *run)
{
   return (run->end_off & PVR_VOLCANIC_RUN_IMMEDIATE_BIT) != 0U;
}

static inline void
pvr_volcanic_publish_run_mark_immediate(struct pvr_volcanic_publish_run *run)
{
   run->end_off |= PVR_VOLCANIC_RUN_IMMEDIATE_BIT;
}

static inline void
pvr_volcanic_publish_run_flush(struct pvr_volcanic_publish_run *run)
{
   const size_t end_off = pvr_volcanic_publish_run_end(run);
   if (end_off > run->start_off) {
      memcpy((uint8_t *)run->set->pool_mapping + run->start_off,
             (const uint8_t *)run->set->mapping + run->start_off,
             end_off - run->start_off);
      run->start_off = 0;
      run->end_off &= PVR_VOLCANIC_RUN_IMMEDIATE_BIT;
   }
}

static inline void
pvr_volcanic_publish_run_add(struct pvr_volcanic_publish_run *run,
                             struct pvr_descriptor_set *set,
                             const struct pvr_descriptor_set_layout_binding *binding,
                             uint32_t elem)
{
   if (!set->pool_mapping || binding->offset == ~0U || !binding->stride)
      return;

   const size_t off = binding->offset + (size_t)elem * binding->stride;
   const size_t end = off + binding->stride;
   assert(end <= set->size && !(end & PVR_VOLCANIC_RUN_IMMEDIATE_BIT));

   const size_t imm = run->end_off & PVR_VOLCANIC_RUN_IMMEDIATE_BIT;
   const size_t cur_end = run->end_off & ~PVR_VOLCANIC_RUN_IMMEDIATE_BIT;
   if (cur_end > run->start_off && run->set == set) {
      if (off == cur_end) {
         run->end_off = end | imm;
         return;
      }
      if (off >= run->start_off && end <= cur_end)
         return;
   }

   pvr_volcanic_publish_run_flush(run);
   run->set = set;
   run->start_off = off;
   run->end_off = end | imm;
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

#define PVR_VOLCANIC_DESC_IMMEDIATE_BARRIER_FLAGS \
   (VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | \
    VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT)

static inline void
pvr_volcanic_desc_write_barrier(struct pvr_device *device, bool immediate)
{
   if (likely(device && device->ws &&
              device->ws->features.volcanic_cpu_coherent && !immediate)) {
      /* On Cortex-X925, stlr avoids dsb/dmb ishst's store-buffer drain while
       * preserving inner-shareable release ordering with the submit-time
       * acquire/acq_rel exchange + dsb ishst.
       */
      __atomic_store_n(&device->volcanic.desc_write_pending, 1U,
                       __ATOMIC_RELEASE);
      return;
   }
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

static inline bool
pvr_volcanic_bytes_nonzero(const void *ptr, size_t len)
{
   const uint8_t *p = (const uint8_t *)ptr;
   uint64_t acc = 0ULL;
   size_t i = 0U;
   for (; i + sizeof(uint64_t) <= len; i += sizeof(uint64_t)) {
      uint64_t w;
      memcpy(&w, p + i, sizeof(w));
      acc |= w;
   }
   for (; i < len; i++)
      acc |= p[i];
   return acc != 0ULL;
}

static inline bool
pvr_volcanic_copy_changed(void *dst, const void *src, size_t len)
{
   if (!len || memcmp(dst, src, len) == 0)
      return false;
   memcpy(dst, src, len);
   return true;
}

static inline bool
pvr_volcanic_zero_changed(void *dst, size_t len)
{
   if (!pvr_volcanic_bytes_nonzero(dst, len))
      return false;
   memset(dst, 0, len);
   return true;
}

static inline bool
pvr_volcanic_set_mutable_type(
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   VkDescriptorType desc_type)
{
   if (binding->type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT || !set->mutable_types)
      return false;
   const uint32_t slot = binding->mutable_slot_offset + elem;
   if (slot >= set->mutable_slot_count)
      return false;
   const uint8_t val =
      desc_type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT
         ? 0U
         : (uint8_t)((uint32_t)desc_type + 1U);
   if (set->mutable_types[slot] == val)
      return false;
   set->mutable_types[slot] = val;
   return true;
}

static bool pvr_volcanic_write_buffer_desc(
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
   bool changed = false;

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
      if (binding->dynamic_buffer_idx != ~0U) {
         changed |= pvr_volcanic_copy_changed(
            &set->dynamic_buffers[binding->dynamic_buffer_idx + elem],
            &desc,
            sizeof(desc));
      }
   } else {
      uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
      if (dst && binding->stride >= sizeof(desc)) {
         changed |= pvr_volcanic_copy_changed(dst, &desc, sizeof(desc));
         if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
             binding->stride > sizeof(desc)) {
            changed |= pvr_volcanic_zero_changed(dst + sizeof(desc),
                                                 binding->stride - sizeof(desc));
         }
      }
      if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
         uint8_t *tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
         if (tex_dst && binding->tex_state_stride)
            changed |= pvr_volcanic_zero_changed(tex_dst,
                                                 binding->tex_state_stride);
         changed |= pvr_volcanic_set_mutable_type(set, binding, elem, type);
      }
   }
   return changed;
}

/* Keep the original view format for copies to immutable samplers. The
 * packed image alone cannot distinguish BGRA from a swizzled RGBA view.
 * This metadata is not part of the sampler words sent to the TPU.
 */
#define COMBINED_VIEW_FORMAT PCO_SAMPLER_META_RSVD0
/* For VK_DESCRIPTOR_TYPE_SAMPLER descriptors, distinguish custom border-color
 * samplers created with an explicit format from formatless ones so shadow
 * deduplication cannot alias a recycled border-table index across lifetimes.
 * This metadata is not part of the sampler words sent to the TPU.
 */
#define SAMPLER_BORDER_HAS_FORMAT PCO_SAMPLER_META_RSVD1

static bool pvr_volcanic_write_sampler_at(
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   uint8_t *dst,
   uint8_t *tex_dst,
   const struct pvr_sampler *sampler,
   VkFormat format,
   VkDescriptorType desc_type,
   bool zero_mutable)
{
   bool changed = false;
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

   const bool use_shadow_dst =
      set->pool_mapping != NULL && dst &&
      binding->stride >= offset + sizeof(*desc) &&
      binding->type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
      desc != NULL;
   bool dst_changed = false;
   bool dst_nonzero = false;

   if (dst && binding->stride >= offset + sizeof(*desc)) {
      if (zero_mutable && binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
         if (offset)
            changed |= pvr_volcanic_zero_changed(dst, offset);
         if (binding->stride > offset + sizeof(*desc)) {
            changed |= pvr_volcanic_zero_changed(
               dst + offset + sizeof(*desc),
               binding->stride - (offset + sizeof(*desc)));
         }
      }
      struct pvr_sampler_descriptor final_desc;
      if (desc)
         final_desc = *desc;
      else
         memset(&final_desc, 0, sizeof(final_desc));
      if (desc_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
         final_desc.meta[COMBINED_VIEW_FORMAT] = format;
      else if (desc_type == VK_DESCRIPTOR_TYPE_SAMPLER)
         final_desc.meta[SAMPLER_BORDER_HAS_FORMAT] =
            (sampler && sampler->vk.format != VK_FORMAT_UNDEFINED) ? 1U : 0U;
      dst_changed = pvr_volcanic_copy_changed(dst + offset, &final_desc,
                                              sizeof(final_desc));
      if (use_shadow_dst && !dst_changed) {
         dst_nonzero = (final_desc.words[0] | final_desc.words[1]) != 0U ||
                       pvr_volcanic_bytes_nonzero(&final_desc,
                                                  sizeof(final_desc));
      }
      changed |= dst_changed;
   }

   if (tex_dst && desc_type == VK_DESCRIPTOR_TYPE_SAMPLER) {
      if (use_shadow_dst && !dst_changed && dst_nonzero) {
         /* Cached shadow descriptor matches a non-zero entry already mirrored
          * to tex_state_bo; skip redundant tex_state_bo read-backs/compares.
          */
      } else {
         /* The view isn't known until the sample instruction. Keep both runs
          * contiguous so every pairing only needs a slot offset, even across
          * descriptor sets. Typed and format-independent entries repeat.
          */
         struct pvr_volcanic_sampler_states states = { 0 };
         assert(binding->tex_state_stride >= sizeof(states));
         if (zero_mutable && binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
             binding->tex_state_stride > sizeof(states)) {
            changed |= pvr_volcanic_zero_changed(
               tex_dst + sizeof(states),
               binding->tex_state_stride - sizeof(states));
         }
         if (desc) {
            for (unsigned i = 0; i < ARRAY_SIZE(states.normal); i++) {
               const uint32_t index = pvr_volcanic_border_index(sampler, i);
               states.normal[i][0] = desc->words[0];
               states.gather[i][0] = desc->gather_words[0];
               states.normal[i][1] = pvr_volcanic_pack_tex_sampler_word1(index);
               states.gather[i][1] = states.normal[i][1];
            }
         }
         if (use_shadow_dst && dst_changed)
            memcpy(tex_dst, &states, sizeof(states));
         else
            changed |= pvr_volcanic_copy_changed(tex_dst, &states,
                                                 sizeof(states));
      }
   } else if (tex_dst && binding->tex_state_stride >= offset + sizeof(desc->words)) {
      if (use_shadow_dst && !dst_changed && dst_nonzero) {
         /* Already mirrored in tex_state_bo; skip redundant read-back/compare. */
      } else if (use_shadow_dst && dst_changed) {
         memcpy(tex_dst + offset, desc->words, sizeof(desc->words));
      } else if (desc) {
         changed |= pvr_volcanic_copy_changed(tex_dst + offset, desc->words,
                                              sizeof(desc->words));
      } else {
         changed |= pvr_volcanic_zero_changed(tex_dst + offset,
                                              sizeof(desc->words));
      }
   }

   if (zero_mutable && binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
      changed |= pvr_volcanic_set_mutable_type(set, binding, elem, desc_type);
   return changed;
}

static inline bool pvr_volcanic_write_sampler(
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_sampler *sampler,
   VkFormat format,
   VkDescriptorType desc_type,
   bool zero_mutable)
{
   return pvr_volcanic_write_sampler_at(set, binding, elem,
                                        pvr_volcanic_desc_dst(set, binding, elem),
                                        pvr_volcanic_tex_state_dst(set, binding, elem),
                                        sampler, format, desc_type, zero_mutable);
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

static bool
pvr_volcanic_set_sampled_range(struct pvr_device *device,
                               struct pvr_descriptor_set *set,
                               const struct pvr_descriptor_set_layout_binding *binding,
                               uint32_t elem,
                               uint64_t addr,
                               uint64_t size)
{
   if (!set->layout || elem >= PVR_VOLCANIC_SAMPLED_SLOT_ELEMS ||
       binding->sampled_slot_offset == ~0U)
      return false;

   const uint32_t slot = pvr_volcanic_sampled_slot(set, binding, elem);
   if (slot >= set->sampled_image_count) {
      const uint32_t layout_cap = pvr_volcanic_sampled_slot_cap(set);
      if (slot >= layout_cap)
         return false;
      uint32_t new_count =
         pvr_volcanic_side_array_new_count(slot, 2U * sizeof(uint64_t));
      if (!new_count)
         return false;
      if (new_count > layout_cap)
         new_count = layout_cap;
      if (set->sampled_image_count == 0U) {
         uint64_t *buf = vk_zalloc(&device->vk.alloc,
                                   (size_t)new_count * 2U * sizeof(uint64_t),
                                   8U,
                                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!buf)
            return false;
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
            return false;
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
   if (set->sampled_image_addrs[slot] == addr &&
       set->sampled_image_sizes[slot] == size)
      return false;
   set->sampled_image_addrs[slot] = addr;
   set->sampled_image_sizes[slot] = size;
   return true;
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

   if (likely(!in_shadow && iview->sampled_range_valid)) {
      *addr_out = iview->sampled_range_addr;
      *size_out = iview->sampled_range_size;
      return;
   }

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

static bool pvr_volcanic_set_storage_pck_info_side(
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
      return false;

   if (set->layout && set->layout->in_memory)
      return false;

   bool changed = false;
   const uint32_t slot = pvr_volcanic_storage_slot(binding, elem);
   if (slot >= set->storage_pck_info_count) {
      const uint32_t new_count =
         pvr_volcanic_side_array_new_count(slot, sizeof(uint32_t));
      if (!new_count)
         return false;
      uint32_t *new_arr = vk_realloc(&device->vk.alloc,
                                     set->storage_pck_info,
                                     (size_t)new_count * sizeof(uint32_t),
                                     4U,
                                     VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!new_arr)
         return false;
      for (uint32_t i = set->storage_pck_info_count; i < new_count; i++)
         new_arr[i] = PVR_PCK_FORMAT_INVALID;
      set->storage_pck_info = new_arr;
      set->storage_pck_info_count = new_count;
   }
   if (set->storage_pck_info[slot] != pck_info) {
      set->storage_pck_info[slot] = pck_info;
      changed = true;
   }

   if (slot >= set->storage_image_size_count) {
      const uint32_t new_count =
         pvr_volcanic_side_array_new_count(slot, sizeof(uint64_t));
      if (!new_count)
         return changed;
      uint64_t *new_sizes = vk_realloc(&device->vk.alloc,
                                       set->storage_image_sizes,
                                       (size_t)new_count * sizeof(uint64_t),
                                       8U,
                                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!new_sizes)
         return changed;
      for (uint32_t i = set->storage_image_size_count; i < new_count; i++)
         new_sizes[i] = 0U;
      set->storage_image_sizes = new_sizes;
      set->storage_image_size_count = new_count;
   }
   if (set->storage_image_sizes[slot] != image_size) {
      set->storage_image_sizes[slot] = image_size;
      changed = true;
   }
   return changed;
}

static bool pvr_volcanic_set_storage_pck_info(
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
      return false;

   /* In-memory sets keep hardware TEXSTATE in set->mapping and expose
    * formatless pack metadata through meta[PCO_IMAGE_META_PCK_INFO].
    * Write it directly so large bindless arrays never allocate a shadow copy.
    */
   bool changed = false;
   uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
   if (dst && binding->stride >= sizeof(struct pvr_image_descriptor)) {
      struct pvr_image_descriptor *img_desc =
         (struct pvr_image_descriptor *)dst;
      if (img_desc->meta[PCO_IMAGE_META_PCK_INFO] != pck_info) {
         img_desc->meta[PCO_IMAGE_META_PCK_INFO] = pck_info;
         changed = true;
      }
   }
   changed |= pvr_volcanic_set_storage_pck_info_side(
      device, set, binding, elem, pck_info, image_size, desc_type);
   return changed;
}

static bool pvr_volcanic_tracks_fbcdc_storage(
   const struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding)
{
   return set->track_fbcdc_storage && binding->offset != ~0U &&
          !(binding->flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);
}

static bool pvr_volcanic_set_fbcdc_storage_ref(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   uint32_t ref)
{
   if (!ref && !set->fbcdc_storage_refs_used)
      return false;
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
      return false;
   }

   const uint32_t slot = pvr_volcanic_fbcdc_slot(binding, elem);
   if (slot == UINT32_MAX) {
      if (ref && !set->has_unknown_fbcdc_refs) {
         set->has_unknown_fbcdc_refs = true;
         return true;
      }
      return false;
   }
   if (slot >= set->fbcdc_storage_ref_count) {
      if (!ref)
         return false;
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
         return true;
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
      return false;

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
   return true;
}

static inline bool
pvr_volcanic_device_has_fbcdc_storage_images(const struct pvr_device *device)
{
   struct pvr_volcanic_fbcdc_table *table =
      device ? device->volcanic.fbcdc_table : NULL;
   return unlikely(table != NULL &&
                   p_atomic_read_relaxed(&table->storage_images) != NULL);
}

/* Remember which descriptors refer to images that may have a storage shadow. */
static bool pvr_volcanic_track_image(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_image_view *iview,
   VkDescriptorType desc_type,
   bool in_shadow)
{
   if (likely(!pvr_volcanic_device_has_fbcdc_storage_images(device)))
      return false;

   const bool is_storage = desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   const struct pvr_image *image = iview ? pvr_image_view_get_image(iview) : NULL;
   uint32_t ref = 0U;

   if (image && image->fbcdc.storage_id)
      ref = PVR_FBCDC_STORAGE_REF(image->fbcdc.storage_id, is_storage);
   if (in_shadow)
      ref |= PVR_VOLCANIC_FBCDC_REF_SHADOW;
   return pvr_volcanic_set_fbcdc_storage_ref(device, set, binding, elem, ref);
}

/* Get the texture state for a descriptor that isn't for storage. Returns whether
 * it refers to the storage shadow of an image that has moved there. Command
 * buffers have to know which one it is.
 */
static bool
pvr_volcanic_sampled_image_state(const struct pvr_device *device,
                                 const struct pvr_descriptor_set *set,
                                 const struct pvr_descriptor_set_layout_binding *binding,
                                 const struct pvr_image_view *iview,
                                 struct pvr_image_descriptor *state)
{
   if (likely(!pvr_volcanic_device_has_fbcdc_storage_images(device))) {
      *state = iview->image_state[PVR_TEXTURE_STATE_SAMPLE];
      return false;
   }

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

static bool pvr_volcanic_write_image(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_image_view *iview,
   VkDescriptorType desc_type)
{
   const bool is_mutable = binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   struct pvr_image *shadowed = NULL;
   bool changed = false;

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
      in_shadow = pvr_volcanic_sampled_image_state(device, set, binding, iview, &state);
   if (shadowed) {
      const uint64_t addr = shadowed->fbcdc.storage_shadow->dev_addr.addr;
      /* The low bits of WORD1 hold the address, see below. */
      assert(addr < (UINT64_C(1) << 45));
      state.words[1] |= addr;
   }

   const bool storage_mip_rebased =
      desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
      iview && iview->vk.base_mip_level &&
      (iview->vk.format == VK_FORMAT_R32_UINT ||
       iview->vk.format == VK_FORMAT_R32_SINT);
   uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
   const bool use_shadow_img =
      set->pool_mapping != NULL && dst &&
      binding->stride >= sizeof(state) && !is_mutable && iview != NULL &&
      !storage_mip_rebased;
   bool img_dst_changed = false;
   if (dst) {
      if (binding->stride >= sizeof(state)) {
         struct pvr_image_descriptor desc = { 0 };
         if (iview) {
            desc = state;
            if (desc_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
               /* Shader copy only. The TPU still gets the original WORD3. */
               desc.meta[PCO_VOLCANIC_IMAGE_META_BORDER_BANK] =
                  iview->sampled_border_bank;
            }
            if (desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                iview->vk.layer_count > 1) {
               /* DMA atomics need the physical pitch including mip tails and
                * layer padding. Keep the separate TPU descriptor pristine.
                */
               const struct pvr_image *image = pvr_image_view_get_image(iview);
               desc.meta[PCO_VOLCANIC_IMAGE_META_LAYER_SIZE] =
                  image->planes[0].layer_size;
            }
            /* DMA atomics use WORD1 directly, unlike the TPU which applies
             * BASELEVEL to the start of the chain. Rebase only the shader copy.
             * The address occupies the low bits of WORD1 and the entire
             * allocation lies in one device heap. Save the delta for static
             * TPU uploads.
             */
            if (storage_mip_rebased) {
               const struct pvr_image *image = pvr_image_view_get_image(iview);
               const uint32_t offset =
                  image->planes[0].mip_levels[iview->vk.base_mip_level].offset;
               desc.words[1] += offset;
               desc.meta[PVR_VOLCANIC_STORAGE_MIP_OFFSET] = offset;
            }
         }
         if (desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && device)
            desc.meta[PCO_IMAGE_META_PCK_INFO] = pck_info;

         img_dst_changed = pvr_volcanic_copy_changed(dst, &desc, sizeof(desc));
         changed |= img_dst_changed;
         if (is_mutable && binding->stride > sizeof(desc)) {
            changed |= pvr_volcanic_zero_changed(dst + sizeof(desc),
                                                 binding->stride - sizeof(desc));
         }
      } else if (binding->stride > 0U) {
         changed |= pvr_volcanic_zero_changed(dst, binding->stride);
      }
   }

   const uint64_t image_size =
      (desc_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && iview)
         ? (shadowed ? shadowed->fbcdc.storage_shadow
                     : pvr_image_view_get_image(iview))->total_size
         : 0U;
   changed |= pvr_volcanic_set_storage_pck_info_side(
      device, set, binding, elem, pck_info, image_size, desc_type);
   changed |= pvr_volcanic_track_image(device, set, binding, elem, iview,
                                       desc_type, in_shadow);
   if (desc_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
       desc_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
      uint64_t addr = 0U;
      uint64_t size = 0U;
      pvr_volcanic_sampled_image_range(iview, in_shadow, &addr, &size);
      changed |= pvr_volcanic_set_sampled_range(device, set, binding, elem,
                                                addr, size);
   }

   uint8_t *tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
   if (tex_dst && binding->tex_state_stride >= sizeof(state)) {
      if (use_shadow_img) {
         if (img_dst_changed)
            memcpy(tex_dst, &state, sizeof(state));
      } else if (iview) {
         changed |= pvr_volcanic_copy_changed(tex_dst, &state, sizeof(state));
      } else if ((desc_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                  desc_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) &&
                 device && device->null_state.zero_bo) {
         changed |= pvr_volcanic_copy_changed(
            tex_dst, &device->null_state.null_image, sizeof(state));
      } else {
         changed |= pvr_volcanic_zero_changed(tex_dst, sizeof(state));
      }
      if (is_mutable && binding->tex_state_stride > sizeof(state)) {
         changed |= pvr_volcanic_zero_changed(
            tex_dst + sizeof(state),
            binding->tex_state_stride - sizeof(state));
      }
   }

   if (is_mutable)
      changed |= pvr_volcanic_set_mutable_type(set, binding, elem, desc_type);
   return changed;
}

static bool pvr_volcanic_write_buffer_view(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   VkBufferView view,
   VkDescriptorType desc_type)
{
   const bool is_mutable = binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   bool changed = false;
   VK_FROM_HANDLE(pvr_buffer_view, bview, view);
   uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
   const bool use_shadow_bv =
      set->pool_mapping != NULL && dst &&
      binding->stride >= sizeof(bview->image_state) && !is_mutable && bview != NULL;
   bool bv_dst_changed = false;
   if (dst && binding->stride >= sizeof(bview->image_state)) {
      if (bview) {
         bv_dst_changed = pvr_volcanic_copy_changed(dst, &bview->image_state,
                                                    sizeof(bview->image_state));
         changed |= bv_dst_changed;
      } else {
         changed |= pvr_volcanic_zero_changed(dst, sizeof(bview->image_state));
      }
      if (is_mutable && binding->stride > sizeof(bview->image_state)) {
         changed |= pvr_volcanic_zero_changed(
            dst + sizeof(bview->image_state),
            binding->stride - sizeof(bview->image_state));
      }
   }

   uint8_t *tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
   if (tex_dst && binding->tex_state_stride >= sizeof(bview->image_state)) {
      if (use_shadow_bv) {
         struct pvr_image_descriptor tex_state = { 0 };
         memcpy(tex_state.words, bview->image_state.words,
                sizeof(tex_state.words));
         if (bv_dst_changed)
            memcpy(tex_dst, &tex_state, sizeof(tex_state));
         else if (!pvr_volcanic_bytes_nonzero(&tex_state, sizeof(tex_state)))
            changed |= pvr_volcanic_copy_changed(tex_dst, &tex_state,
                                                 sizeof(tex_state));
      } else if (bview) {
         struct pvr_image_descriptor tex_state = { 0 };
         memcpy(tex_state.words, bview->image_state.words,
                sizeof(tex_state.words));
         changed |= pvr_volcanic_copy_changed(tex_dst, &tex_state,
                                              sizeof(tex_state));
      } else {
         changed |= pvr_volcanic_zero_changed(tex_dst,
                                              sizeof(bview->image_state));
      }
      if (is_mutable &&
          binding->tex_state_stride > sizeof(bview->image_state)) {
         changed |= pvr_volcanic_zero_changed(
            tex_dst + sizeof(bview->image_state),
            binding->tex_state_stride - sizeof(bview->image_state));
      }
   }

   if (is_mutable)
      changed |= pvr_volcanic_set_mutable_type(set, binding, elem, desc_type);

   if (desc_type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
       desc_type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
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
      changed |= pvr_volcanic_set_sampled_range(device, set, binding, elem,
                                                addr, size);
   }
   return changed;
}

static bool pvr_volcanic_write_combined(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_image_view *iview,
   const struct pvr_sampler *sampler)
{
   const bool is_mutable = binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   bool changed = false;
   uint8_t *dst = pvr_volcanic_desc_dst(set, binding, elem);
   const size_t img_sz = sizeof(struct pvr_image_descriptor);
   const size_t smp_sz = sizeof(struct pvr_sampler_descriptor);
   struct pvr_image_descriptor state = { 0 };
   const bool in_shadow =
      iview && pvr_volcanic_sampled_image_state(device, set, binding, iview, &state);
   const bool use_shadow_img =
      set->pool_mapping != NULL && dst &&
      binding->stride >= img_sz + smp_sz && !is_mutable && iview != NULL;
   bool img_dst_changed = false;
   if (dst) {
      if (binding->stride < img_sz + smp_sz) {
         if (binding->stride > 0U)
            changed |= pvr_volcanic_zero_changed(dst, binding->stride);
      } else {
         if (iview) {
            img_dst_changed = pvr_volcanic_copy_changed(dst, &state, img_sz);
            changed |= img_dst_changed;
         } else {
            changed |= pvr_volcanic_zero_changed(dst, img_sz);
         }
         if (is_mutable && binding->stride > img_sz + smp_sz) {
            changed |= pvr_volcanic_zero_changed(
               dst + img_sz + smp_sz,
               binding->stride - (img_sz + smp_sz));
         }
      }
   }

   uint8_t *tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
   if (tex_dst &&
       binding->tex_state_stride >= img_sz + sizeof(sampler->descriptor.words)) {
      if (use_shadow_img) {
         if (img_dst_changed)
            memcpy(tex_dst, &state, img_sz);
      } else if (iview) {
         changed |= pvr_volcanic_copy_changed(tex_dst, &state, img_sz);
      } else if (device && device->null_state.zero_bo) {
         changed |= pvr_volcanic_copy_changed(
            tex_dst, &device->null_state.null_image, img_sz);
      } else {
         changed |= pvr_volcanic_zero_changed(tex_dst, img_sz);
      }
      const size_t used_tex = img_sz + sizeof(sampler->descriptor.words);
      if (is_mutable && binding->tex_state_stride > used_tex) {
         changed |= pvr_volcanic_zero_changed(
            tex_dst + used_tex, binding->tex_state_stride - used_tex);
      }
   }

   changed |= pvr_volcanic_track_image(device, set, binding, elem, iview,
                                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                       in_shadow);
   {
      uint64_t addr = 0U;
      uint64_t size = 0U;
      pvr_volcanic_sampled_image_range(iview, in_shadow, &addr, &size);
      changed |= pvr_volcanic_set_sampled_range(device, set, binding, elem,
                                                addr, size);
   }

   if (binding->immutable_samplers)
      sampler = binding->immutable_samplers[elem];
   changed |= pvr_volcanic_write_sampler_at(
      set, binding, elem, dst, tex_dst, sampler,
      iview ? iview->vk.format : VK_FORMAT_UNDEFINED,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      false);

   if (is_mutable)
      changed |= pvr_volcanic_set_mutable_type(
         set, binding, elem, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   return changed;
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

static bool pvr_volcanic_write_inline_block(
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t element,
   const uint8_t *data,
   uint32_t size)
{
   bool changed = false;
   while (size && pvr_volcanic_descriptor_element(set, &binding, &element)) {
      const uint32_t count =
         MIN2(size, pvr_volcanic_binding_elem_count(set, binding) - element);
      uint8_t *dst = pvr_volcanic_desc_dst(set, binding, element);
      if (dst && pvr_volcanic_copy_changed(dst, data, count)) {
         pvr_volcanic_publish_desc(set, binding, element, count);
         changed = true;
      }
      data += count;
      size -= count;
      element += count;
   }
   return changed;
}

static inline void
pvr_volcanic_mark_dirty_set(struct pvr_descriptor_set **last_dirty_set,
                            struct pvr_descriptor_set *set)
{
   if (*last_dirty_set != set) {
      if (*last_dirty_set)
         (*last_dirty_set)->update_gen++;
      *last_dirty_set = set;
   }
}

static inline bool
pvr_volcanic_write_descriptor_set_batched(struct pvr_device *device,
                                          struct pvr_descriptor_set *set,
                                          const VkWriteDescriptorSet *write,
                                          struct pvr_volcanic_publish_run *run,
                                          struct pvr_descriptor_set **last_dirty_set)
{
   if (!set || !set->layout || !write)
      return false;

   const struct pvr_descriptor_set_layout *layout = set->layout;
   if (write->dstBinding >= layout->binding_count)
      return false;

   const struct pvr_descriptor_set_layout_binding *binding =
      &layout->bindings[write->dstBinding];

   if (write->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      pvr_volcanic_publish_run_flush(run);
      const VkWriteDescriptorSetInlineUniformBlock *block =
         vk_find_struct_const(write->pNext, WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
      if (block && pvr_volcanic_write_inline_block(set, binding,
                                                   write->dstArrayElement,
                                                   block->pData,
                                                   write->descriptorCount)) {
         if (binding->flags & PVR_VOLCANIC_DESC_IMMEDIATE_BARRIER_FLAGS)
            pvr_volcanic_publish_run_mark_immediate(run);
         pvr_volcanic_mark_dirty_set(last_dirty_set, set);
         return true;
      }
      return false;
   }

   uint32_t elem = write->dstArrayElement;
   bool changed = false;

   for (uint32_t j = 0; j < write->descriptorCount; j++, elem++) {
      if (!pvr_volcanic_descriptor_element(set, &binding, &elem))
         break;

      bool elem_changed = false;
      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
             set->fbcdc_storage_refs_used) {
            elem_changed |= pvr_volcanic_set_fbcdc_storage_ref(
               device, set, binding, elem, 0U);
         }
         elem_changed |= pvr_volcanic_write_buffer_view(
            device, set, binding, elem, write->pTexelBufferView[j],
            write->descriptorType);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
             set->fbcdc_storage_refs_used) {
            elem_changed |= pvr_volcanic_set_fbcdc_storage_ref(
               device, set, binding, elem, 0U);
         }
         elem_changed |= pvr_volcanic_write_buffer_desc(
            device, set, binding, elem, &write->pBufferInfo[j],
            write->descriptorType, write->dstBinding);
         break;

      case VK_DESCRIPTOR_TYPE_SAMPLER: {
         if (binding->immutable_samplers)
            break;
         if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
             set->fbcdc_storage_refs_used) {
            elem_changed |= pvr_volcanic_set_fbcdc_storage_ref(
               device, set, binding, elem, 0U);
         }
         VK_FROM_HANDLE(pvr_sampler, sampler, write->pImageInfo[j].sampler);
         elem_changed |= pvr_volcanic_write_sampler(
            set, binding, elem, sampler, VK_FORMAT_UNDEFINED,
            VK_DESCRIPTOR_TYPE_SAMPLER, true);
         break;
      }

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
         VK_FROM_HANDLE(pvr_image_view, iview, write->pImageInfo[j].imageView);
         elem_changed |= pvr_volcanic_write_image(device, set, binding, elem,
                                                  iview, write->descriptorType);
         break;
      }

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
         VK_FROM_HANDLE(pvr_image_view, iview, write->pImageInfo[j].imageView);
         VK_FROM_HANDLE(pvr_sampler,
                        sampler,
                        binding->immutable_samplers ? VK_NULL_HANDLE
                                                    : write->pImageInfo[j].sampler);
         elem_changed |= pvr_volcanic_write_combined(device, set, binding, elem,
                                                     iview, sampler);
         break;
      }

      default:
         break;
      }
      if (elem_changed) {
         changed = true;
         if (binding->flags & PVR_VOLCANIC_DESC_IMMEDIATE_BARRIER_FLAGS)
            pvr_volcanic_publish_run_mark_immediate(run);
         pvr_volcanic_publish_run_add(run, set, binding, elem);
      }
   }
   if (changed)
      pvr_volcanic_mark_dirty_set(last_dirty_set, set);
   return changed;
}

static inline bool
pvr_volcanic_write_descriptor_set_ex(struct pvr_device *device,
                                     struct pvr_descriptor_set *set,
                                     const VkWriteDescriptorSet *write,
                                     bool *needs_immediate_barrier)
{
   struct pvr_volcanic_publish_run run = { 0 };
   struct pvr_descriptor_set *last_dirty_set = NULL;
   const bool changed = pvr_volcanic_write_descriptor_set_batched(
      device, set, write, &run, &last_dirty_set);
   pvr_volcanic_publish_run_flush(&run);
   if (last_dirty_set)
      last_dirty_set->update_gen++;
   if (needs_immediate_barrier)
      *needs_immediate_barrier = pvr_volcanic_publish_run_immediate(&run);
   return changed;
}

bool pvr_volcanic_write_descriptor_set(struct pvr_device *device,
                                       struct pvr_descriptor_set *set,
                                       const VkWriteDescriptorSet *write)
{
   return pvr_volcanic_write_descriptor_set_ex(device, set, write, NULL);
}

static __attribute__((noinline)) void
pvr_volcanic_update_descriptor_sets_slow(
   struct pvr_device *device,
   uint32_t descriptorWriteCount,
   const VkWriteDescriptorSet *pDescriptorWrites,
   uint32_t descriptorCopyCount,
   const VkCopyDescriptorSet *pDescriptorCopies)
{
   struct pvr_volcanic_publish_run run = { 0 };
   struct pvr_descriptor_set *last_dirty_set = NULL;
   bool wrote_gpu_mem = false;

   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[i];
      VK_FROM_HANDLE(pvr_descriptor_set, set, write->dstSet);
      if (pvr_volcanic_write_descriptor_set_batched(device, set, write, &run,
                                                    &last_dirty_set) &&
          write->descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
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
      if (copy->srcBinding >= src->layout->binding_count ||
          copy->dstBinding >= dst->layout->binding_count)
         continue;

      const struct pvr_descriptor_set_layout_binding *sb =
         &src->layout->bindings[copy->srcBinding];
      const struct pvr_descriptor_set_layout_binding *db =
         &dst->layout->bindings[copy->dstBinding];

      uint32_t si = copy->srcArrayElement, di = copy->dstArrayElement;
      for (unsigned j = 0; j < copy->descriptorCount; j++, si++, di++) {
         if (!pvr_volcanic_descriptor_element(src, &sb, &si) ||
             !pvr_volcanic_descriptor_element(dst, &db, &di))
            break;
         if (sb->dynamic_buffer_idx != ~0U && db->dynamic_buffer_idx != ~0U) {
            if (pvr_volcanic_copy_changed(
                   &dst->dynamic_buffers[db->dynamic_buffer_idx + di],
                   &src->dynamic_buffers[sb->dynamic_buffer_idx + si],
                   sizeof(dst->dynamic_buffers[0]))) {
               pvr_volcanic_mark_dirty_set(&last_dirty_set, dst);
            }
         } else {
            const bool src_mutable = sb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
            const bool dst_mutable = db->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
            const VkDescriptorType src_type =
               src_mutable ? pvr_volcanic_get_mutable_type(src, sb, si)
                           : sb->type;
            const VkDescriptorType dst_type = dst_mutable ? src_type : db->type;
            const bool src_unset =
               src_mutable && src_type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
            bool elem_changed = false;
            bool elem_wrote_gpu = false;
            bool dst_bytes_changed = false;
            size_t copy_size = 0;

            uint8_t *src_ptr = pvr_volcanic_desc_dst(src, sb, si);
            uint8_t *dst_ptr = pvr_volcanic_desc_dst(dst, db, di);
            if (src_unset) {
               if (dst_ptr && db->stride) {
                  dst_bytes_changed = pvr_volcanic_zero_changed(dst_ptr, db->stride);
                  elem_changed |= dst_bytes_changed;
                  elem_wrote_gpu |= dst_bytes_changed;
               }
            } else if (src_ptr && dst_ptr) {
               if (src_type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
                   !vk_descriptor_type_is_dynamic(src_type)) {
                  copy_size = (!src_mutable && !dst_mutable && sb->stride == db->stride)
                                 ? db->stride
                                 : pvr_descriptor_size(src_type);
                  copy_size = MIN2(copy_size, MIN2(sb->stride, db->stride));
               }
               if (db->immutable_samplers)
                  copy_size = db->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                 ? sizeof(struct pvr_image_descriptor) : 0;
               if (dst_mutable && db->stride) {
                  if (copy_size) {
                     dst_bytes_changed |= pvr_volcanic_copy_changed(dst_ptr, src_ptr, copy_size);
                     if (db->stride > copy_size)
                        dst_bytes_changed |= pvr_volcanic_zero_changed(
                           dst_ptr + copy_size, db->stride - copy_size);
                  } else {
                     dst_bytes_changed |= pvr_volcanic_zero_changed(dst_ptr, db->stride);
                  }
               } else if (copy_size) {
                  dst_bytes_changed = pvr_volcanic_copy_changed(dst_ptr, src_ptr, copy_size);
               }
               elem_changed |= dst_bytes_changed;
               elem_wrote_gpu |= dst_bytes_changed;
            }

            const bool use_shadow_copy =
               dst->pool_mapping != NULL && dst_ptr && !dst_mutable &&
               !src_mutable && !db->immutable_samplers &&
               sb->stride == db->stride &&
               sb->tex_state_stride == db->tex_state_stride;
            uint8_t *src_tex_ptr = pvr_volcanic_tex_state_dst(src, sb, si);
            uint8_t *dst_tex_ptr = pvr_volcanic_tex_state_dst(dst, db, di);
            if (src_unset) {
               if (dst_tex_ptr && db->tex_state_stride) {
                  bool tc = pvr_volcanic_zero_changed(dst_tex_ptr,
                                                      db->tex_state_stride);
                  elem_changed |= tc;
                  elem_wrote_gpu |= tc;
               }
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
               if (use_shadow_copy) {
                  /* A NULL image/combined descriptor has all-zero mapping bytes
                   * while tex_state_mapping holds non-zero null_image words.
                   * Fall back to comparing tex_state when src mapping is zero
                   * so copying into a freshly zeroed dst preserves null_image.
                   */
                  if (dst_bytes_changed && tex_size) {
                     memcpy(dst_tex_ptr, src_tex_ptr, tex_size);
                     elem_wrote_gpu = true;
                  } else if (tex_size) {
                     const size_t img_check =
                        (src_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                           ? MIN2(copy_size, sizeof(struct pvr_image_descriptor))
                           : copy_size;
                     if (!src_ptr || !img_check ||
                         !pvr_volcanic_bytes_nonzero(src_ptr, img_check)) {
                        bool tc = pvr_volcanic_copy_changed(dst_tex_ptr,
                                                            src_tex_ptr,
                                                            tex_size);
                        elem_changed |= tc;
                        elem_wrote_gpu |= tc;
                     }
                  }
               } else if (dst_mutable) {
                  if (tex_size) {
                     bool tc = pvr_volcanic_copy_changed(dst_tex_ptr, src_tex_ptr,
                                                         tex_size);
                     if (db->tex_state_stride > tex_size)
                        tc |= pvr_volcanic_zero_changed(
                           dst_tex_ptr + tex_size,
                           db->tex_state_stride - tex_size);
                     elem_changed |= tc;
                     elem_wrote_gpu |= tc;
                  } else {
                     bool tc = pvr_volcanic_zero_changed(dst_tex_ptr,
                                                         db->tex_state_stride);
                     elem_changed |= tc;
                     elem_wrote_gpu |= tc;
                  }
               } else if (tex_size) {
                  bool tc = pvr_volcanic_copy_changed(dst_tex_ptr, src_tex_ptr,
                                                      tex_size);
                  elem_changed |= tc;
                  elem_wrote_gpu |= tc;
               }
            }

            if (db->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
                db->immutable_samplers) {
               const struct pvr_combined_image_sampler_descriptor *combined =
                  (const void *)src_ptr;
               const VkFormat format = combined && sb->stride >= sizeof(*combined)
                  ? combined->sampler.meta[COMBINED_VIEW_FORMAT] : VK_FORMAT_UNDEFINED;
               bool sc = pvr_volcanic_write_sampler(dst, db, di,
                                                    db->immutable_samplers[di],
                                                    format, db->type, false);
               elem_changed |= sc;
               elem_wrote_gpu |= sc;
            }
            if (dst_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                dst_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                dst_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
                dst_type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                dst_type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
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
               elem_changed |= pvr_volcanic_set_sampled_range(
                  device, dst, db, di, addr, size);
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
               bool pck_changed = pvr_volcanic_set_storage_pck_info(
                  device, dst, db, di, pck_info, image_size, dst_type);
               elem_changed |= pck_changed;
               if (dst->layout->in_memory)
                  elem_wrote_gpu |= pck_changed;
            }
            if (dst_mutable)
               elem_changed |= pvr_volcanic_set_mutable_type(dst, db, di, src_type);
            if ((sb->flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) &&
                !(db->flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) &&
                (src_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                 src_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                 src_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) &&
                !dst->has_unknown_fbcdc_refs) {
               dst->has_unknown_fbcdc_refs = true;
               elem_changed = true;
            }
            if (unlikely(pvr_volcanic_device_has_fbcdc_storage_images(device))) {
               const uint32_t src_ref_slot = pvr_volcanic_fbcdc_slot(sb, si);
               elem_changed |= pvr_volcanic_set_fbcdc_storage_ref(
                  device, dst, db, di,
                  (!src_unset && src_ref_slot < src->fbcdc_storage_ref_count)
                     ? src->fbcdc_storage_refs[src_ref_slot]
                     : 0U);
            }
            if (elem_changed) {
               pvr_volcanic_mark_dirty_set(&last_dirty_set, dst);
               if (elem_wrote_gpu) {
                  wrote_gpu_mem = true;
                  if (db->flags & PVR_VOLCANIC_DESC_IMMEDIATE_BARRIER_FLAGS)
                     pvr_volcanic_publish_run_mark_immediate(&run);
                  pvr_volcanic_publish_run_add(&run, dst, db, di);
               }
            }
         }
      }
   }

   pvr_volcanic_publish_run_flush(&run);
   if (last_dirty_set)
      last_dirty_set->update_gen++;
   if (wrote_gpu_mem)
      pvr_volcanic_desc_write_barrier(device,
                                      pvr_volcanic_publish_run_immediate(&run));
}

static inline bool
pvr_volcanic_sampler_needs_border_adjust(const struct pvr_sampler *sampler,
                                         VkFormat format)
{
   return format != VK_FORMAT_UNDEFINED && sampler &&
          (sampler->border_color_table_index == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK ||
           sampler->border_color_table_index == VK_BORDER_COLOR_INT_OPAQUE_BLACK ||
           vk_border_color_is_custom(sampler->vk.border_color));
}

static inline bool
pvr_volcanic_copy_changed_16(void *dst, const void *src)
{
   uint64_t d0, d1, s0, s1;
   memcpy(&d0, dst, 8U);
   memcpy(&d1, (const uint8_t *)dst + 8U, 8U);
   memcpy(&s0, src, 8U);
   memcpy(&s1, (const uint8_t *)src + 8U, 8U);
   if (((d0 ^ s0) | (d1 ^ s1)) == 0ULL)
      return false;
   memcpy(dst, src, 16U);
   return true;
}

static inline bool
pvr_volcanic_copy_changed_32(void *dst, const void *src)
{
   const uint8_t *dp = (const uint8_t *)dst;
   const uint8_t *sp = (const uint8_t *)src;
   uint64_t d1, s1;
   /* Check words[1] (GPU image address) first so texture churn exits in one
    * scalar compare without triggering NEON horizontal vector reductions.
    */
   memcpy(&d1, dp + 8U, 8U);
   memcpy(&s1, sp + 8U, 8U);
   if (likely(d1 != s1)) {
      memcpy(dst, src, 32U);
      return true;
   }
   uint64_t d0, d2, d3, s0, s2, s3;
   memcpy(&d0, dp, 8U);
   memcpy(&s0, sp, 8U);
   memcpy(&d2, dp + 16U, 8U);
   memcpy(&s2, sp + 16U, 8U);
   memcpy(&d3, dp + 24U, 8U);
   memcpy(&s3, sp + 24U, 8U);
   if (d0 == s0 && d2 == s2 && d3 == s3)
      return false;
   memcpy(dst, src, 32U);
   return true;
}

static inline bool
pvr_volcanic_copy_changed_32_border_bank_dst(void *dst,
                                             const void *src,
                                             uint32_t border_bank)
{
   STATIC_ASSERT(UTIL_ARCH_LITTLE_ENDIAN);
   STATIC_ASSERT(sizeof(struct pvr_image_descriptor) == 32U);
   STATIC_ASSERT(offsetof(struct pvr_image_descriptor, meta) == 16U);
   STATIC_ASSERT(PCO_VOLCANIC_IMAGE_META_BORDER_BANK == 2U);
   const uint8_t *dp = (const uint8_t *)dst;
   const uint8_t *sp = (const uint8_t *)src;
   uint64_t d0, d1, d2, d3, s0, s1, s2, s3;
   memcpy(&d1, dp + 8U, 8U);
   memcpy(&s1, sp + 8U, 8U);
   memcpy(&s0, sp, 8U);
   memcpy(&s2, sp + 16U, 8U);
   memcpy(&s3, sp + 24U, 8U);
   s3 = (s3 & UINT64_C(0xffffffff00000000)) | (uint64_t)border_bank;
   if (unlikely(d1 == s1)) {
      memcpy(&d0, dp, 8U);
      memcpy(&d2, dp + 16U, 8U);
      memcpy(&d3, dp + 24U, 8U);
      if (d0 == s0 && d2 == s2 && d3 == s3)
         return false;
   }
   uint8_t *wd = (uint8_t *)dst;
   uint64_t hi[2] = { s2, s3 };
   memcpy(wd, sp, 16U);
   memcpy(wd + 16U, hi, 16U);
   return true;
}

static inline bool
pvr_volcanic_copy_changed_32_border_bank(void *dst,
                                         const void *src,
                                         uint32_t border_bank,
                                         void *pool_dst)
{
   STATIC_ASSERT(UTIL_ARCH_LITTLE_ENDIAN);
   STATIC_ASSERT(sizeof(struct pvr_image_descriptor) == 32U);
   STATIC_ASSERT(offsetof(struct pvr_image_descriptor, meta) == 16U);
   STATIC_ASSERT(PCO_VOLCANIC_IMAGE_META_BORDER_BANK == 2U);
   const uint8_t *dp = (const uint8_t *)dst;
   const uint8_t *sp = (const uint8_t *)src;
   uint64_t d0, d1, d2, d3, s0, s1, s2, s3;
   memcpy(&d1, dp + 8U, 8U);
   memcpy(&s1, sp + 8U, 8U);
   memcpy(&s0, sp, 8U);
   memcpy(&s2, sp + 16U, 8U);
   memcpy(&s3, sp + 24U, 8U);
   s3 = (s3 & UINT64_C(0xffffffff00000000)) | (uint64_t)border_bank;
   if (unlikely(d1 == s1)) {
      memcpy(&d0, dp, 8U);
      memcpy(&d2, dp + 16U, 8U);
      memcpy(&d3, dp + 24U, 8U);
      if (d0 == s0 && d2 == s2 && d3 == s3)
         return false;
   }
   uint8_t *wd = (uint8_t *)dst;
   uint64_t hi[2] = { s2, s3 };
   memcpy(wd, sp, 16U);
   memcpy(wd + 16U, hi, 16U);
   uint8_t *pd = (uint8_t *)pool_dst;
   memcpy(pd, sp, 16U);
   memcpy(pd + 16U, hi, 16U);
   return true;
}

static inline bool
pvr_volcanic_copy_changed_48_combined_sampler(
   uint8_t *dst,
   const struct pvr_sampler_descriptor *src,
   VkFormat format,
   uint8_t *pool_dst)
{
   STATIC_ASSERT(UTIL_ARCH_LITTLE_ENDIAN);
   STATIC_ASSERT(sizeof(struct pvr_sampler_descriptor) == 48U);
   STATIC_ASSERT(offsetof(struct pvr_sampler_descriptor, meta) == 16U);
   STATIC_ASSERT(COMBINED_VIEW_FORMAT == 1U);
   uint64_t d0, d1, d2, d3, d4, d5;
   uint64_t s0, s1, s2, s3, s4, s5;
   const uint8_t *sp = (const uint8_t *)src;
   memcpy(&d0, dst, 8U);
   memcpy(&d1, dst + 8U, 8U);
   memcpy(&d2, dst + 16U, 8U);
   memcpy(&d3, dst + 24U, 8U);
   memcpy(&d4, dst + 32U, 8U);
   memcpy(&d5, dst + 40U, 8U);
   memcpy(&s0, sp, 8U);
   memcpy(&s1, sp + 8U, 8U);
   memcpy(&s2, sp + 16U, 8U);
   memcpy(&s3, sp + 24U, 8U);
   memcpy(&s4, sp + 32U, 8U);
   memcpy(&s5, sp + 40U, 8U);
   /* meta[0] is in low 32 bits of s2; meta[1] (COMBINED_VIEW_FORMAT) is in high 32 bits. */
   s2 = (s2 & 0xffffffffULL) | ((uint64_t)(uint32_t)format << 32);
   if (d0 == s0 && d1 == s1 && d2 == s2 &&
       d3 == s3 && d4 == s4 && d5 == s5)
      return false;
   uint64_t mid[2] = { s2, s3 };
   memcpy(dst, sp, 16U);
   memcpy(dst + 16U, mid, 16U);
   memcpy(dst + 32U, sp + 32U, 16U);
   if (pool_dst) {
      memcpy(pool_dst, sp, 16U);
      memcpy(pool_dst + 16U, mid, 16U);
      memcpy(pool_dst + 32U, sp + 32U, 16U);
   }
   return true;
}

static inline bool
pvr_volcanic_combined_sampler_matches(const uint8_t *dst,
                                      const struct pvr_sampler_descriptor *src,
                                      VkFormat format)
{
   STATIC_ASSERT(UTIL_ARCH_LITTLE_ENDIAN);
   STATIC_ASSERT(sizeof(struct pvr_sampler_descriptor) == 48U);
   STATIC_ASSERT(offsetof(struct pvr_sampler_descriptor, meta) == 16U);
   STATIC_ASSERT(COMBINED_VIEW_FORMAT == 1U);
   uint64_t d0, d1, d2, d3, d4, d5;
   uint64_t s0, s1, s2, s3, s4, s5;
   const uint8_t *sp = (const uint8_t *)src;
   memcpy(&d0, dst, 8U);
   memcpy(&d1, dst + 8U, 8U);
   memcpy(&d2, dst + 16U, 8U);
   memcpy(&d3, dst + 24U, 8U);
   memcpy(&d4, dst + 32U, 8U);
   memcpy(&d5, dst + 40U, 8U);
   memcpy(&s0, sp, 8U);
   memcpy(&s1, sp + 8U, 8U);
   memcpy(&s2, sp + 16U, 8U);
   memcpy(&s3, sp + 24U, 8U);
   memcpy(&s4, sp + 32U, 8U);
   memcpy(&s5, sp + 40U, 8U);
   /* meta[0] is in low 32 bits of s2; meta[1] (COMBINED_VIEW_FORMAT) is in high 32 bits. */
   s2 = (s2 & 0xffffffffULL) | ((uint64_t)(uint32_t)format << 32);
   return d0 == s0 && d1 == s1 && d2 == s2 && d3 == s3 && d4 == s4 && d5 == s5;
}

static __attribute__((noinline)) void
pvr_volcanic_update_single_combined_fast(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const VkWriteDescriptorSet *write)
{
   const size_t img_sz = sizeof(struct pvr_image_descriptor);
   const size_t smp_sz = sizeof(struct pvr_sampler_descriptor);
   if (unlikely(!write->pImageInfo || binding->immutable_samplers != NULL ||
                binding->stride < img_sz + smp_sz || !set->pool_mapping)) {
      pvr_volcanic_update_descriptor_sets_slow(device, 1U, write, 0U, NULL);
      return;
   }
   VK_FROM_HANDLE(pvr_image_view, iview, write->pImageInfo[0].imageView);
   VK_FROM_HANDLE(pvr_sampler, sampler, write->pImageInfo[0].sampler);
   if (unlikely(!iview || !sampler || !iview->sampled_range_valid)) {
      pvr_volcanic_update_descriptor_sets_slow(device, 1U, write, 0U, NULL);
      return;
   }
   if (unlikely(pvr_volcanic_device_has_fbcdc_storage_images(device) &&
                (pvr_image_view_get_image(iview)->fbcdc.storage_id != 0U ||
                 set->fbcdc_storage_refs_used != 0U))) {
      pvr_volcanic_update_descriptor_sets_slow(device, 1U, write, 0U, NULL);
      return;
   }
   if (unlikely(pvr_volcanic_sampler_needs_border_adjust(sampler,
                                                         iview->vk.format) ||
                (sampler->descriptor.words[0] | sampler->descriptor.words[1]) == 0ULL)) {
      pvr_volcanic_update_descriptor_sets_slow(device, 1U, write, 0U, NULL);
      return;
   }

   const bool track_sampled =
      binding->sampled_slot_offset != ~0U &&
      elem < PVR_VOLCANIC_SAMPLED_SLOT_ELEMS;
   const uint32_t slot = track_sampled ? (binding->sampled_slot_offset + elem) : 0U;
   if (unlikely(track_sampled && slot >= set->sampled_image_count)) {
      pvr_volcanic_update_descriptor_sets_slow(device, 1U, write, 0U, NULL);
      return;
   }

   const size_t off = binding->offset + (size_t)elem * binding->stride;
   uint8_t *const dst = (uint8_t *)set->mapping + off;
   if (unlikely(!pvr_volcanic_combined_sampler_matches(
                   dst + img_sz, &sampler->descriptor, iview->vk.format))) {
      pvr_volcanic_update_descriptor_sets_slow(device, 1U, write, 0U, NULL);
      return;
   }

   const struct pvr_image_descriptor *img_src =
      &iview->image_state[PVR_TEXTURE_STATE_SAMPLE];
   const bool img_changed = pvr_volcanic_copy_changed_32(dst, img_src);
   bool changed = img_changed;
   if (likely(img_changed)) {
      uint8_t *const tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
      if (likely(tex_dst != NULL &&
                 binding->tex_state_stride >= img_sz + sizeof(sampler->descriptor.words))) {
         memcpy(tex_dst, img_src, img_sz);
      }
      assert(off + binding->stride <= set->size);
      memcpy((uint8_t *)set->pool_mapping + off, img_src, img_sz);
   }

   if (likely(track_sampled)) {
      if (set->sampled_image_addrs[slot] != iview->sampled_range_addr ||
          set->sampled_image_sizes[slot] != iview->sampled_range_size) {
         set->sampled_image_addrs[slot] = iview->sampled_range_addr;
         set->sampled_image_sizes[slot] = iview->sampled_range_size;
         changed = true;
      }
   }

   if (likely(changed)) {
      set->update_gen++;
      pvr_volcanic_desc_write_barrier(
         device, (binding->flags & PVR_VOLCANIC_DESC_IMMEDIATE_BARRIER_FLAGS) != 0U);
   }
}

static __attribute__((noinline)) void
pvr_volcanic_update_single_image_fast(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const VkWriteDescriptorSet *write)
{
   const size_t img_sz = sizeof(struct pvr_image_descriptor);
   if (unlikely(!write->pImageInfo || binding->stride < img_sz ||
                !set->pool_mapping)) {
      pvr_volcanic_update_descriptor_sets_slow(device, 1U, write, 0U, NULL);
      return;
   }
   VK_FROM_HANDLE(pvr_image_view, iview, write->pImageInfo[0].imageView);
   if (unlikely(!iview || !iview->sampled_range_valid)) {
      pvr_volcanic_update_descriptor_sets_slow(device, 1U, write, 0U, NULL);
      return;
   }
   if (unlikely(pvr_volcanic_device_has_fbcdc_storage_images(device) &&
                (pvr_image_view_get_image(iview)->fbcdc.storage_id != 0U ||
                 set->fbcdc_storage_refs_used != 0U))) {
      pvr_volcanic_update_descriptor_sets_slow(device, 1U, write, 0U, NULL);
      return;
   }

   const bool track_sampled =
      binding->sampled_slot_offset != ~0U &&
      elem < PVR_VOLCANIC_SAMPLED_SLOT_ELEMS;
   const uint32_t slot = track_sampled ? (binding->sampled_slot_offset + elem) : 0U;
   if (unlikely(track_sampled && slot >= set->sampled_image_count)) {
      pvr_volcanic_update_descriptor_sets_slow(device, 1U, write, 0U, NULL);
      return;
   }

   const size_t off = binding->offset + (size_t)elem * binding->stride;
   uint8_t *const dst = (uint8_t *)set->mapping + off;
   uint8_t *const pool_dst = (uint8_t *)set->pool_mapping + off;
   const struct pvr_image_descriptor *tex_src =
      &iview->image_state[PVR_TEXTURE_STATE_SAMPLE];

   bool img_changed;
   if (write->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
      assert(off + binding->stride <= set->size);
      img_changed = pvr_volcanic_copy_changed_32_border_bank(
         dst, tex_src, iview->sampled_border_bank, pool_dst);
   } else {
      img_changed = pvr_volcanic_copy_changed_32(dst, tex_src);
      if (likely(img_changed)) {
         assert(off + binding->stride <= set->size);
         memcpy(pool_dst, tex_src, img_sz);
      }
   }

   bool changed = img_changed;
   if (likely(img_changed)) {
      uint8_t *const tex_dst = pvr_volcanic_tex_state_dst(set, binding, elem);
      if (likely(tex_dst != NULL && binding->tex_state_stride >= img_sz))
         memcpy(tex_dst, tex_src, img_sz);
   }

   if (likely(track_sampled)) {
      if (set->sampled_image_addrs[slot] != iview->sampled_range_addr ||
          set->sampled_image_sizes[slot] != iview->sampled_range_size) {
         set->sampled_image_addrs[slot] = iview->sampled_range_addr;
         set->sampled_image_sizes[slot] = iview->sampled_range_size;
         changed = true;
      }
   }

   if (likely(changed)) {
      set->update_gen++;
      pvr_volcanic_desc_write_barrier(
         device, (binding->flags & PVR_VOLCANIC_DESC_IMMEDIATE_BARRIER_FLAGS) != 0U);
   }
}

void PVR_PER_ARCH(UpdateDescriptorSets)(
   VkDevice _device,
   uint32_t descriptorWriteCount,
   const VkWriteDescriptorSet *pDescriptorWrites,
   uint32_t descriptorCopyCount,
   const VkCopyDescriptorSet *pDescriptorCopies)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   if (likely(descriptorWriteCount == 1U && descriptorCopyCount == 0U)) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[0];
      VK_FROM_HANDLE(pvr_descriptor_set, set, write->dstSet);
      if (likely(set && set->layout && set->mapping &&
                 write->descriptorCount == 1U &&
                 write->dstBinding < set->layout->binding_count)) {
         const struct pvr_descriptor_set_layout_binding *binding =
            &set->layout->bindings[write->dstBinding];
         const uint32_t elem = write->dstArrayElement;
         if (likely(binding->type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
                    binding->offset != ~0U &&
                    elem < pvr_volcanic_binding_elem_count(set, binding))) {
            const VkDescriptorType dtype = write->descriptorType;
            if (dtype == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                dtype == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
               if (likely(binding->stride >= sizeof(struct pvr_buffer_descriptor) &&
                          !PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))) {
                  const VkDescriptorBufferInfo *binfo = write->pBufferInfo;
                  struct pvr_buffer_descriptor desc = { 0 };
                  struct pvr_buffer *buf = NULL;
                  if (binfo) {
                     VK_FROM_HANDLE(pvr_buffer, tmp, binfo->buffer);
                     buf = tmp;
                  }
                  if (likely(buf != NULL)) {
                     desc.addr = PVR_DEV_ADDR_OFFSET(buf->dev_addr, binfo->offset).addr;
                     desc.size = (uint32_t)vk_buffer_range(&buf->vk, binfo->offset, binfo->range);
                     desc.offset = 0U;
                  } else if (device && device->null_state.zero_bo &&
                             device->null_state.zero_bo->vma) {
                     desc.addr = device->null_state.zero_bo->vma->dev_addr.addr;
                     desc.size = 0U;
                     desc.offset = 0U;
                  }
                  const size_t off =
                     binding->offset + (size_t)elem * binding->stride;
                  uint8_t *const dst = (uint8_t *)set->mapping + off;
                  if (pvr_volcanic_copy_changed_16(dst, &desc)) {
                     if (set->pool_mapping) {
                        assert(off + binding->stride <= set->size);
                        memcpy((uint8_t *)set->pool_mapping + off, &desc, sizeof(desc));
                     }
                     set->update_gen++;
                     pvr_volcanic_desc_write_barrier(
                        device,
                        (binding->flags & PVR_VOLCANIC_DESC_IMMEDIATE_BARRIER_FLAGS) != 0U);
                  }
                  return;
               }
            } else if (dtype == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
               pvr_volcanic_update_single_combined_fast(
                  device, set, binding, elem, write);
               return;
            } else if (dtype == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                       dtype == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
               pvr_volcanic_update_single_image_fast(
                  device, set, binding, elem, write);
               return;
            }
         }
      }
   }
   pvr_volcanic_update_descriptor_sets_slow(device,
                                            descriptorWriteCount,
                                            pDescriptorWrites,
                                            descriptorCopyCount,
                                            pDescriptorCopies);
}

#define PVR_VOLCANIC_TMPL_CHANGED   BITFIELD_BIT(0)
#define PVR_VOLCANIC_TMPL_WROTE_GPU BITFIELD_BIT(1)
#define PVR_VOLCANIC_TMPL_IMMEDIATE BITFIELD_BIT(2)

static __attribute__((noinline)) uint32_t
pvr_volcanic_update_template_elem_img_slow(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_image_view *iview,
   VkDescriptorType etype,
   bool binding_imm,
   struct pvr_volcanic_publish_run *run)
{
   if (pvr_volcanic_write_image(device, set, binding, elem, iview, etype)) {
      pvr_volcanic_publish_run_add(run, set, binding, elem);
      return PVR_VOLCANIC_TMPL_CHANGED | PVR_VOLCANIC_TMPL_WROTE_GPU |
             (binding_imm ? PVR_VOLCANIC_TMPL_IMMEDIATE : 0U);
   }
   return 0U;
}

static __attribute__((noinline)) uint32_t
pvr_volcanic_update_template_elem_combined_slow(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   const struct pvr_image_view *iview,
   const struct pvr_sampler *sampler,
   bool binding_imm,
   struct pvr_volcanic_publish_run *run)
{
   if (pvr_volcanic_write_combined(device, set, binding, elem, iview, sampler)) {
      pvr_volcanic_publish_run_add(run, set, binding, elem);
      return PVR_VOLCANIC_TMPL_CHANGED | PVR_VOLCANIC_TMPL_WROTE_GPU |
             (binding_imm ? PVR_VOLCANIC_TMPL_IMMEDIATE : 0U);
   }
   return 0U;
}

static __attribute__((noinline)) uint32_t
pvr_volcanic_update_template_entry_slow(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   const struct vk_descriptor_template_entry *entry,
   const uint8_t *data,
   struct pvr_volcanic_publish_run *run)
{
   uint32_t res = 0U;
   if (entry->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      pvr_volcanic_publish_run_flush(run);
      if (pvr_volcanic_write_inline_block(set, binding, entry->array_element,
                                          data, entry->array_count)) {
         res |= PVR_VOLCANIC_TMPL_CHANGED | PVR_VOLCANIC_TMPL_WROTE_GPU;
         if (binding->flags & PVR_VOLCANIC_DESC_IMMEDIATE_BARRIER_FLAGS)
            res |= PVR_VOLCANIC_TMPL_IMMEDIATE;
      }
      return res;
   }

   uint32_t elem = entry->array_element;
   for (uint32_t j = 0; j < entry->array_count; j++, elem++) {
      if (!pvr_volcanic_descriptor_element(set, &binding, &elem))
         break;
      const void *elem_data = data + j * entry->stride;
      bool elem_changed = false;

      switch (entry->type) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
         VkBufferView view;
         memcpy(&view, elem_data, sizeof(view));
         if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
            elem_changed |= pvr_volcanic_set_fbcdc_storage_ref(
               device, set, binding, elem, 0U);
         }
         elem_changed |= pvr_volcanic_write_buffer_view(
            device, set, binding, elem, view, entry->type);
         if (elem_changed)
            res |= PVR_VOLCANIC_TMPL_WROTE_GPU;
         break;
      }

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
         VkDescriptorBufferInfo binfo;
         memcpy(&binfo, elem_data, sizeof(binfo));
         if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
            elem_changed |= pvr_volcanic_set_fbcdc_storage_ref(
               device, set, binding, elem, 0U);
         }
         elem_changed |= pvr_volcanic_write_buffer_desc(
            device, set, binding, elem, &binfo, entry->type, entry->binding);
         if (elem_changed &&
             entry->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
             entry->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
            res |= PVR_VOLCANIC_TMPL_WROTE_GPU;
         break;
      }

      case VK_DESCRIPTOR_TYPE_SAMPLER: {
         if (binding->immutable_samplers)
            break;
         VkDescriptorImageInfo info;
         memcpy(&info, elem_data, sizeof(info));
         VK_FROM_HANDLE(pvr_sampler, sampler, info.sampler);
         if (binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
            elem_changed |= pvr_volcanic_set_fbcdc_storage_ref(
               device, set, binding, elem, 0U);
         }
         elem_changed |= pvr_volcanic_write_sampler(
            set, binding, elem, sampler, VK_FORMAT_UNDEFINED,
            VK_DESCRIPTOR_TYPE_SAMPLER, true);
         if (elem_changed)
            res |= PVR_VOLCANIC_TMPL_WROTE_GPU;
         break;
      }

      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
         VkDescriptorImageInfo info;
         memcpy(&info, elem_data, sizeof(info));
         VK_FROM_HANDLE(pvr_image_view, iview, info.imageView);
         elem_changed |= pvr_volcanic_write_image(device, set, binding, elem,
                                                  iview, entry->type);
         if (elem_changed)
            res |= PVR_VOLCANIC_TMPL_WROTE_GPU;
         break;
      }

      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
         VkDescriptorImageInfo info;
         memcpy(&info, elem_data, sizeof(info));
         VK_FROM_HANDLE(pvr_image_view, iview, info.imageView);
         VK_FROM_HANDLE(pvr_sampler, sampler, binding->immutable_samplers ? VK_NULL_HANDLE : info.sampler);
         elem_changed |= pvr_volcanic_write_combined(device, set, binding,
                                                     elem, iview, sampler);
         if (elem_changed)
            res |= PVR_VOLCANIC_TMPL_WROTE_GPU;
         break;
      }

      default:
         break;
      }
      if (elem_changed) {
         res |= PVR_VOLCANIC_TMPL_CHANGED;
         if (binding->flags & PVR_VOLCANIC_DESC_IMMEDIATE_BARRIER_FLAGS)
            res |= PVR_VOLCANIC_TMPL_IMMEDIATE;
         pvr_volcanic_publish_run_add(run, set, binding, elem);
      }
   }
   return res;
}

bool pvr_volcanic_update_descriptor_set_with_template(
   struct pvr_device *device,
   struct pvr_descriptor_set *set,
   const struct vk_descriptor_update_template *templ,
   const void *pData)
{
   if (unlikely(!templ || !set || !set->layout || !pData))
      return false;

   uint32_t flags = 0U;

   const bool fast_base =
      set->mapping != NULL && !PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM);
   const bool has_fbcdc_storage =
      pvr_volcanic_device_has_fbcdc_storage_images(device);
   const bool has_pool_mapping = set->pool_mapping != NULL;
   const uint32_t binding_count = set->layout->binding_count;

   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &templ->entries[i];
      if (unlikely(entry->binding >= binding_count))
         continue;
      const struct pvr_descriptor_set_layout_binding *const binding =
         &set->layout->bindings[entry->binding];
      const uint32_t count = entry->array_count;
      if (unlikely(count == 0U))
         continue;

      const uint8_t *elem_data = (const uint8_t *)pData + entry->offset;
      const uint32_t elem_count = pvr_volcanic_binding_elem_count(set, binding);
      const bool in_bounds =
         entry->array_element <= elem_count &&
         count <= elem_count - entry->array_element;
      const bool binding_imm =
         (binding->flags & PVR_VOLCANIC_DESC_IMMEDIATE_BARRIER_FLAGS) != 0U;
      const uint32_t imm_bit = binding_imm ? PVR_VOLCANIC_TMPL_IMMEDIATE : 0U;

      if (likely(fast_base && in_bounds &&
                 binding->type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT)) {
         const VkDescriptorType etype = entry->type;
         const uint32_t boff = binding->offset;
         const uint32_t bstride = binding->stride;

         if ((etype == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
              etype == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) &&
             likely(boff != ~0U &&
                    bstride >= sizeof(struct pvr_buffer_descriptor))) {
            const size_t off = boff + (size_t)entry->array_element * bstride;
            uint8_t *dst = (uint8_t *)set->mapping + off;
            uint8_t *pool_dst =
               has_pool_mapping ? ((uint8_t *)set->pool_mapping + off) : NULL;
            const size_t dstride = entry->stride;
            assert(!has_pool_mapping ||
                   off + (size_t)count * bstride <= set->size);
            for (uint32_t j = 0U; j < count;
                 j++, dst += bstride, elem_data += dstride) {
               VkDescriptorBufferInfo binfo;
               memcpy(&binfo, elem_data, sizeof(binfo));
               struct pvr_buffer_descriptor desc = { 0 };
               VK_FROM_HANDLE(pvr_buffer, buf, binfo.buffer);
               if (likely(buf != NULL)) {
                  desc.addr = PVR_DEV_ADDR_OFFSET(buf->dev_addr, binfo.offset).addr;
                  desc.size = (uint32_t)vk_buffer_range(&buf->vk, binfo.offset, binfo.range);
               } else if (device && device->null_state.zero_bo &&
                          device->null_state.zero_bo->vma) {
                  desc.addr = device->null_state.zero_bo->vma->dev_addr.addr;
               }
               if (pvr_volcanic_copy_changed_16(dst, &desc)) {
                  flags |= PVR_VOLCANIC_TMPL_CHANGED | PVR_VOLCANIC_TMPL_WROTE_GPU | imm_bit;
                  if (has_pool_mapping)
                     memcpy(pool_dst, &desc, sizeof(desc));
               }
               if (has_pool_mapping)
                  pool_dst += bstride;
            }
            continue;
         }

         if ((etype == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
              etype == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) &&
             likely(binding->dynamic_buffer_idx != ~0U)) {
            struct pvr_buffer_descriptor *dyn_dst =
               &set->dynamic_buffers[binding->dynamic_buffer_idx + entry->array_element];
            const size_t dstride = entry->stride;
            for (uint32_t j = 0U; j < count;
                 j++, dyn_dst++, elem_data += dstride) {
               VkDescriptorBufferInfo binfo;
               memcpy(&binfo, elem_data, sizeof(binfo));
               struct pvr_buffer_descriptor desc = { 0 };
               VK_FROM_HANDLE(pvr_buffer, buf, binfo.buffer);
               if (likely(buf != NULL)) {
                  desc.addr = PVR_DEV_ADDR_OFFSET(buf->dev_addr, binfo.offset).addr;
                  desc.size = (uint32_t)vk_buffer_range(&buf->vk, binfo.offset, binfo.range);
               } else if (device && device->null_state.zero_bo &&
                          device->null_state.zero_bo->vma) {
                  desc.addr = device->null_state.zero_bo->vma->dev_addr.addr;
               }
               if (pvr_volcanic_copy_changed_16(dyn_dst, &desc))
                  flags |= PVR_VOLCANIC_TMPL_CHANGED | imm_bit;
            }
            continue;
         }

         if ((etype == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
              etype == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) &&
             likely(boff != ~0U &&
                    bstride >= sizeof(struct pvr_image_descriptor))) {
            const size_t img_sz = sizeof(struct pvr_image_descriptor);
            const bool is_sampled = (etype == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
            const size_t dstride = entry->stride;
            uint32_t elem = entry->array_element;
            const size_t off = boff + (size_t)elem * bstride;
            uint8_t *dst = (uint8_t *)set->mapping + off;
            uint8_t *pool_dst =
               has_pool_mapping ? ((uint8_t *)set->pool_mapping + off) : NULL;
            assert(!has_pool_mapping ||
                   off + (size_t)count * bstride <= set->size);
            const uint32_t tstride = binding->tex_state_stride;
            const bool has_tex =
               set->tex_state_mapping != NULL &&
               binding->tex_state_offset != ~0U &&
               tstride >= img_sz;
            uint8_t *tex_dst = has_tex
               ? ((uint8_t *)set->tex_state_mapping +
                  binding->tex_state_offset + (size_t)elem * tstride)
               : NULL;
            const uint32_t sampled_off = binding->sampled_slot_offset;
            for (uint32_t j = 0U; j < count;
                 j++, elem++, dst += bstride, elem_data += dstride) {
               VkDescriptorImageInfo info;
               memcpy(&info, elem_data, sizeof(info));
               VK_FROM_HANDLE(pvr_image_view, iview, info.imageView);
               if (unlikely(!iview || !iview->sampled_range_valid ||
                            (has_fbcdc_storage &&
                             (set->fbcdc_storage_refs_used != 0U ||
                              pvr_image_view_get_image(iview)->fbcdc.storage_id != 0U)))) {
                  struct pvr_volcanic_publish_run run = { 0 };
                  flags |= pvr_volcanic_update_template_elem_img_slow(
                     device, set, binding, elem, iview, etype, binding_imm, &run);
                  pvr_volcanic_publish_run_flush(&run);
                  if (has_pool_mapping)
                     pool_dst += bstride;
                  if (has_tex)
                     tex_dst += tstride;
                  continue;
               }
               const struct pvr_image_descriptor *tex_src =
                  &iview->image_state[PVR_TEXTURE_STATE_SAMPLE];
               bool img_changed;
               if (is_sampled) {
                  img_changed = has_pool_mapping
                     ? pvr_volcanic_copy_changed_32_border_bank(
                          dst, tex_src, iview->sampled_border_bank, pool_dst)
                     : pvr_volcanic_copy_changed_32_border_bank_dst(
                          dst, tex_src, iview->sampled_border_bank);
               } else {
                  img_changed = pvr_volcanic_copy_changed_32(dst, tex_src);
                  if (img_changed && has_pool_mapping)
                     memcpy(pool_dst, tex_src, img_sz);
               }
               if (has_pool_mapping)
                  pool_dst += bstride;
               bool elem_changed = img_changed;
               bool elem_wrote = img_changed;
               if (has_tex) {
                  if (img_changed) {
                     memcpy(tex_dst, tex_src, img_sz);
                  } else if (unlikely(!has_pool_mapping)) {
                     if (pvr_volcanic_copy_changed_32(tex_dst, tex_src)) {
                        elem_changed = true;
                        elem_wrote = true;
                     }
                  }
                  tex_dst += tstride;
               }
               if (likely(sampled_off != ~0U &&
                          elem < PVR_VOLCANIC_SAMPLED_SLOT_ELEMS)) {
                  const uint32_t slot = sampled_off + elem;
                  if (likely(slot < set->sampled_image_count)) {
                     if (set->sampled_image_addrs[slot] != iview->sampled_range_addr ||
                         set->sampled_image_sizes[slot] != iview->sampled_range_size) {
                        set->sampled_image_addrs[slot] = iview->sampled_range_addr;
                        set->sampled_image_sizes[slot] = iview->sampled_range_size;
                        elem_changed = true;
                     }
                  } else {
                     elem_changed |= pvr_volcanic_set_sampled_range(
                        device, set, binding, elem,
                        iview->sampled_range_addr, iview->sampled_range_size);
                  }
               }
               if (elem_changed) {
                  flags |= PVR_VOLCANIC_TMPL_CHANGED;
                  if (elem_wrote)
                     flags |= PVR_VOLCANIC_TMPL_WROTE_GPU | imm_bit;
               }
            }
            continue;
         }

         if (etype == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
             likely(boff != ~0U &&
                    bstride >= sizeof(struct pvr_image_descriptor) +
                               sizeof(struct pvr_sampler_descriptor))) {
            const size_t img_sz = sizeof(struct pvr_image_descriptor);
            const size_t smp_words_sz =
               sizeof(((const struct pvr_sampler *)0)->descriptor.words);
            const size_t dstride = entry->stride;
            uint32_t elem = entry->array_element;
            const size_t off = boff + (size_t)elem * bstride;
            uint8_t *dst = (uint8_t *)set->mapping + off;
            uint8_t *pool_dst =
               has_pool_mapping ? ((uint8_t *)set->pool_mapping + off) : NULL;
            assert(!has_pool_mapping ||
                   off + (size_t)count * bstride <= set->size);
            const uint32_t tstride = binding->tex_state_stride;
            const bool has_tex =
               set->tex_state_mapping != NULL &&
               binding->tex_state_offset != ~0U &&
               tstride >= img_sz + smp_words_sz;
            uint8_t *tex_dst = has_tex
               ? ((uint8_t *)set->tex_state_mapping +
                  binding->tex_state_offset + (size_t)elem * tstride)
               : NULL;
            const uint32_t sampled_off = binding->sampled_slot_offset;
            const bool has_immut = binding->immutable_samplers != NULL;
            for (uint32_t j = 0U; j < count;
                 j++, elem++, dst += bstride, elem_data += dstride) {
               VkDescriptorImageInfo info;
               memcpy(&info, elem_data, sizeof(info));
               VK_FROM_HANDLE(pvr_image_view, iview, info.imageView);
               const struct pvr_sampler *sampler = has_immut
                  ? (elem < binding->immutable_sampler_count
                        ? binding->immutable_samplers[elem] : NULL)
                  : pvr_sampler_from_handle(info.sampler);
               if (unlikely(!iview || !sampler || !iview->sampled_range_valid ||
                            (has_fbcdc_storage &&
                             (set->fbcdc_storage_refs_used != 0U ||
                              pvr_image_view_get_image(iview)->fbcdc.storage_id != 0U)) ||
                            pvr_volcanic_sampler_needs_border_adjust(sampler,
                                                                     iview->vk.format) ||
                            (sampler->descriptor.words[0] |
                             sampler->descriptor.words[1]) == 0ULL)) {
                  struct pvr_volcanic_publish_run run = { 0 };
                  flags |= pvr_volcanic_update_template_elem_combined_slow(
                     device, set, binding, elem, iview,
                     has_immut ? NULL : sampler, binding_imm, &run);
                  pvr_volcanic_publish_run_flush(&run);
                  if (has_pool_mapping)
                     pool_dst += bstride;
                  if (has_tex)
                     tex_dst += tstride;
                  continue;
               }
               const struct pvr_image_descriptor *img_src =
                  &iview->image_state[PVR_TEXTURE_STATE_SAMPLE];
               const bool img_changed = pvr_volcanic_copy_changed_32(dst, img_src);
               if (img_changed && has_pool_mapping)
                  memcpy(pool_dst, img_src, img_sz);
               const bool smp_changed =
                  pvr_volcanic_copy_changed_48_combined_sampler(
                     dst + img_sz, &sampler->descriptor, iview->vk.format,
                     has_pool_mapping ? (pool_dst + img_sz) : NULL);
               if (has_pool_mapping)
                  pool_dst += bstride;
               bool elem_changed = img_changed | smp_changed;
               bool elem_wrote = elem_changed;
               if (has_tex) {
                  if (img_changed) {
                     memcpy(tex_dst, img_src, img_sz);
                  } else if (unlikely(!has_pool_mapping)) {
                     if (pvr_volcanic_copy_changed_32(tex_dst, img_src)) {
                        elem_changed = true;
                        elem_wrote = true;
                     }
                  }
                  if (smp_changed) {
                     memcpy(tex_dst + img_sz, sampler->descriptor.words,
                            smp_words_sz);
                  } else if (unlikely(!has_pool_mapping)) {
                     if (pvr_volcanic_copy_changed_16(
                            tex_dst + img_sz, sampler->descriptor.words)) {
                        elem_changed = true;
                        elem_wrote = true;
                     }
                  }
                  tex_dst += tstride;
               }
               if (likely(sampled_off != ~0U &&
                          elem < PVR_VOLCANIC_SAMPLED_SLOT_ELEMS)) {
                  const uint32_t slot = sampled_off + elem;
                  if (likely(slot < set->sampled_image_count)) {
                     if (set->sampled_image_addrs[slot] != iview->sampled_range_addr ||
                         set->sampled_image_sizes[slot] != iview->sampled_range_size) {
                        set->sampled_image_addrs[slot] = iview->sampled_range_addr;
                        set->sampled_image_sizes[slot] = iview->sampled_range_size;
                        elem_changed = true;
                     }
                  } else {
                     elem_changed |= pvr_volcanic_set_sampled_range(
                        device, set, binding, elem,
                        iview->sampled_range_addr, iview->sampled_range_size);
                  }
               }
               if (elem_changed) {
                  flags |= PVR_VOLCANIC_TMPL_CHANGED;
                  if (elem_wrote)
                     flags |= PVR_VOLCANIC_TMPL_WROTE_GPU | imm_bit;
               }
            }
            continue;
         }
      }

      struct pvr_volcanic_publish_run run = { 0 };
      flags |= pvr_volcanic_update_template_entry_slow(
         device, set, binding, entry, elem_data, &run);
      pvr_volcanic_publish_run_flush(&run);
   }

   const bool changed = (flags & PVR_VOLCANIC_TMPL_CHANGED) != 0U;
   if (changed)
      set->update_gen++;
   if ((flags & PVR_VOLCANIC_TMPL_WROTE_GPU) &&
       ((set->pool && set->pool->pvr_bo) || set->tex_state_bo))
      pvr_volcanic_desc_write_barrier(
         device, (flags & PVR_VOLCANIC_TMPL_IMMEDIATE) != 0U);
   return changed;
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
