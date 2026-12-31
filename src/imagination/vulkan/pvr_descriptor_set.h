/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_DESCRIPTOR_SET_H
#define PVR_DESCRIPTOR_SET_H

#include "util/list.h"
#include "util/vma.h"

#include "vk_descriptor_set_layout.h"

#include "pvr_common.h"
#include "pvr_macros.h"
#include "pvr_types.h"

#define PVR_VOLCANIC_SAMPLED_SLOT_ELEMS 64U

struct pvr_descriptor_set_layout_binding {
   VkDescriptorType type;
   VkDescriptorBindingFlags flags;

   uint32_t stage_flags; /** Which stages can use this binding. */

   uint32_t descriptor_count;
   uint32_t immutable_sampler_count;
   struct pvr_sampler **immutable_samplers;

   unsigned offset; /** Offset within the descriptor set. */
   unsigned dynamic_buffer_idx;
   unsigned stride; /** Stride of each descriptor in this binding. */

   /* Volcanic persistent texture_state_heap layout for in-memory sets. */
   uint32_t tex_state_offset; /** Byte offset inside tex_state_bo (~0U if none). */
   uint32_t tex_state_stride; /** Byte stride inside tex_state_bo (0 if unused). */

   /* VK_EXT_mutable_descriptor_type metadata. */
   uint32_t mutable_types_mask; /** Bitmask of allowed VkDescriptorType (0..10). */
   uint32_t mutable_slot_offset; /** Base index in pvr_descriptor_set::mutable_types. */

   /* Compact Volcanic sampled/combined/input/uniform-texel slot base (~0U if unused). */
   uint32_t sampled_slot_offset;

   /* Compact Volcanic FBCDC storage-tracking slot base (~0U if unused or UAB). */
   uint32_t fbcdc_slot_offset;
};

struct pvr_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;
   VkDescriptorSetLayoutCreateFlagBits flags;

   uint32_t descriptor_count;
   uint32_t dynamic_buffer_count;

   uint32_t binding_count;
   struct pvr_descriptor_set_layout_binding *bindings;

   uint32_t immutable_sampler_count;
   struct pvr_sampler **immutable_samplers;

   uint32_t stage_flags; /** Which stages can use this binding. */

   unsigned size; /** Size in bytes. */

   /* Volcanic descriptor indexing metadata. */
   bool has_update_after_bind;
   /* Like above, but only for bindings with sampled images. */
   bool has_sampled_image_update_after_bind;
   bool has_storage_image_update_after_bind;
   bool has_variable_descriptor_count;
   bool has_mutable_descriptor;
   bool in_memory;
   /* Only in memory because of its size. A draw or dispatch can still have
    * the bindings that its shader uses in shared registers.
    */
   bool in_memory_for_size;
   uint32_t variable_binding;
   uint32_t tex_state_size;
   uint32_t fixed_tex_state_size;
   uint32_t mutable_slot_count;
   uint32_t fixed_mutable_slot_count;
   uint32_t sampled_slot_count;
   uint32_t fixed_sampled_slot_count;
   uint32_t fbcdc_slot_count;
};

struct pvr_descriptor_pool {
   struct vk_object_base base;

   VkDescriptorType type;
   VkAllocationCallbacks alloc;
   VkDescriptorPoolCreateFlags flags;

   /** List of the descriptor sets created using this pool. */
   struct list_head desc_sets;

   struct pvr_suballoc_bo *pvr_bo; /** Pool buffer object. */
   void *mapping; /** Pool buffer CPU mapping. */
   struct util_vma_heap heap; /** Pool (sub)allocation heap. */
};

struct pvr_descriptor_set {
   struct vk_object_base base;
   struct list_head link; /** Link in pvr_descriptor_pool::desc_sets. */

   struct pvr_descriptor_set_layout *layout;
   struct pvr_descriptor_pool *pool;

   unsigned size; /** Descriptor set size. */
   pvr_dev_addr_t dev_addr; /** Descriptor set device address. */
   void *mapping; /** Descriptor bytes used by the CPU. */
   void *pool_mapping; /** GPU backing when mapping is a separate host copy. */
   uint32_t update_gen; /** Monotonic generation bumped on descriptor writes. */

   /* Volcanic persistent texture_state_heap slice for bindless/UAB sets. */
   uint32_t variable_descriptor_count;
   uint32_t tex_state_size;
   struct pvr_suballoc_bo *tex_state_bo;
   void *tex_state_mapping;
   uint32_t tex_state_base_idx;

   /* Host-side PCO_IMAGE_META_PCK_INFO and total image size for Volcanic
    * STORAGE_IMAGE bindings.
    */
   uint32_t *storage_pck_info;
   uint32_t storage_pck_info_count;
   uint64_t *storage_image_sizes;
   uint32_t storage_image_size_count;

   /* Host-side sampled/combined/texel BO ranges stored in one contiguous
    * allocation owned by sampled_image_addrs ([0..count) addrs,
    * [count..2*count) sizes). Volcanic image meta holds TEXSTATE WORD2/WORD3,
    * so draw-time hazard checks cannot recover size from the descriptor mapping.
    */
   uint64_t *sampled_image_addrs;
   uint64_t *sampled_image_sizes;
   uint32_t sampled_image_count;

   /* FBCDC images with STORAGE usage that descriptors in this set refer to, as
    * PVR_FBCDC_STORAGE_REF() per slot. Only tracked for application sets, and
    * not for update-after-bind bindings: these can change after recording, and
    * several threads may update them at once.
    */
   bool track_fbcdc_storage;
   uint32_t *fbcdc_storage_refs;
   uint32_t fbcdc_storage_ref_count;
   uint32_t fbcdc_storage_refs_used; /** Number of slots that aren't 0. */
   uint32_t fbcdc_storage_refs_storage_used; /** Number of storage (ref & 1) slots. */
   uint32_t fbcdc_storage_ref_first; /** Conservative lowest non-zero slot (UINT32_MAX if empty). */
   uint32_t fbcdc_storage_ref_last; /** Conservative highest non-zero slot (0 if empty). */
   /* Has copies of update-after-bind descriptors, which aren't tracked. */
   bool has_unknown_fbcdc_refs;

   /* Active VkDescriptorType + 1 (0 = unset) per mutable descriptor slot. */
   uint8_t *mutable_types;
   uint32_t mutable_slot_count;

   struct pvr_buffer_descriptor dynamic_buffers[];
};

#define PVR_FBCDC_STORAGE_REF(id, is_storage) \
   (((uint32_t)(id) << 1) | ((is_storage) ? 1U : 0U))

struct pvr_push_descriptor_set {
   struct pvr_descriptor_set_layout *layout;
   uint8_t data[PVR_MAX_PUSH_DESCRIPTORS * PVR_MAX_DESCRIPTOR_SIZE];      /* CPU-side descriptor blob */

   /* descriptor set record instantiated at flush time */
   struct pvr_descriptor_set instantiate_set;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_descriptor_set_layout,
                               vk.base,
                               VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_descriptor_set,
                               base,
                               VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_descriptor_pool,
                               base,
                               VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)

static inline struct pvr_descriptor_set_layout *
vk_to_pvr_descriptor_set_layout(struct vk_descriptor_set_layout *layout)
{
   return container_of(layout, struct pvr_descriptor_set_layout, vk);
}

unsigned pvr_descriptor_size(VkDescriptorType type);
uint32_t pvr_descriptor_tex_state_stride(VkDescriptorType type);

#ifdef PVR_PER_ARCH

void PVR_PER_ARCH(descriptor_set_write_immutable_samplers)(
   struct pvr_descriptor_set_layout *layout,
   struct pvr_descriptor_set *set);

void PVR_PER_ARCH(push_descriptor_set_update)(
   struct pvr_push_descriptor_set *push_set,
   struct pvr_descriptor_set_layout *layout,
   uint32_t descriptorWriteCount,
   const VkWriteDescriptorSet *pDescriptorWrites,
   const struct pvr_device_info *dev_info);

void PVR_PER_ARCH(push_descriptor_set_update_template)(
   struct pvr_push_descriptor_set *push_set,
   struct pvr_descriptor_set_layout *layout,
   const VkPushDescriptorSetWithTemplateInfoKHR *info,
   const struct pvr_device_info *dev_info);

#endif

#endif /* PVR_DESCRIPTOR_SET_H */
