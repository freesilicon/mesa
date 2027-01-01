/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "pvr_descriptor_set.h"

#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hwdef/rogue_hw_utils.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_sampler.h"
#include "pvr_types.h"
#include "util/compiler.h"
#include "util/list.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/vma.h"
#include "vk_alloc.h"
#include "vk_descriptor_update_template.h"
#include "vk_descriptors.h"
#include "vk_descriptor_set_layout.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"
#include "vulkan/util/vk_enum_to_str.h"

/* Larger sets have no copy in host memory, and stay in memory for all shaders. */
#define PVR_MAX_HOST_DESCRIPTOR_SET_SIZE 16384U

static bool
binding_has_immutable_samplers(const VkDescriptorSetLayoutBinding *binding)
{
   switch (binding->descriptorType) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return binding->pImmutableSamplers != NULL;

   default:
      return false;
   }
}

static bool
binding_has_dynamic_buffers(const VkDescriptorSetLayoutBinding *binding)
{
   return vk_descriptor_type_is_dynamic(binding->descriptorType);
}

static bool
binding_has_combined_image_samplers(const VkDescriptorSetLayoutBinding *binding)
{
   return binding->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
}

unsigned pvr_descriptor_size(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return sizeof(struct pvr_buffer_descriptor);

   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return sizeof(struct pvr_sampler_descriptor);

   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return sizeof(struct pvr_combined_image_sampler_descriptor);

   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return sizeof(struct pvr_image_descriptor);

   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return 1u;

   default:
      mesa_loge("Unsupported descriptor type %s.\n",
                vk_DescriptorType_to_str(type));
      UNREACHABLE("");
   }
}

uint32_t pvr_descriptor_tex_state_stride(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return sizeof(struct pvr_volcanic_sampler_states);

   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      /* Keep 2-slot (32B) alignment for every image_state in Volcanic arrays. */
      return 64U;

   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return 32U;

   default:
      return 0U;
   }
}

static bool pvr_mutable_type_supported(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return true;

   default:
      return false;
   }
}

static const VkDescriptorType pvr_all_mutable_types[] = {
   VK_DESCRIPTOR_TYPE_SAMPLER,
   VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
   VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
   VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
   VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
};

static bool pvr_mutable_descriptor_info(
   const VkMutableDescriptorTypeListEXT *list,
   uint32_t *stride_out,
   uint32_t *tex_state_stride_out,
   uint32_t *mask_out)
{
   const VkDescriptorType *types =
      (list && list->descriptorTypeCount > 0U) ? list->pDescriptorTypes
                                               : pvr_all_mutable_types;
   const uint32_t count =
      (list && list->descriptorTypeCount > 0U) ? list->descriptorTypeCount
                                               : ARRAY_SIZE(pvr_all_mutable_types);
   uint32_t stride = 0U;
   uint32_t tex_state_stride = 0U;
   uint32_t mask = 0U;

   for (uint32_t i = 0; i < count; i++) {
      const VkDescriptorType t = types[i];
      if (!pvr_mutable_type_supported(t))
         return false;
      stride = MAX2(stride, pvr_descriptor_size(t));
      tex_state_stride = MAX2(tex_state_stride,
                              pvr_descriptor_tex_state_stride(t));
      mask |= BITFIELD_BIT((uint32_t)t);
   }

   if (stride_out)
      *stride_out = stride;
   if (tex_state_stride_out)
      *tex_state_stride_out = tex_state_stride;
   if (mask_out)
      *mask_out = mask;
   return true;
}

VkResult pvr_CreateDescriptorSetLayout(
   VkDevice _device,
   const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   uint32_t binding_count = 0;
   uint32_t immutable_sampler_count = 0;
   uint32_t dynamic_buffer_count = 0;
   uint32_t descriptor_count = 0;
   VkResult result = VK_SUCCESS;
   struct vk_sorted_bindings *sorted;

   for (unsigned u = 0; u < pCreateInfo->bindingCount; ++u) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[u];

      descriptor_count += binding->descriptorCount;

      if (binding_has_immutable_samplers(binding))
         immutable_sampler_count += binding->descriptorCount;
      else if (binding_has_dynamic_buffers(binding))
         dynamic_buffer_count += binding->descriptorCount;
   }

   result = vk_create_sorted_bindings(&device->vk, pCreateInfo, pAllocator, &sorted);

   if (result != VK_SUCCESS)
      return vk_error(device, result);

   const VkDescriptorSetLayoutBinding *bindings = sorted->bindings;
   if (bindings)
      binding_count = bindings[pCreateInfo->bindingCount - 1].binding + 1;

   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct pvr_descriptor_set_layout, layout, 1);
   VK_MULTIALLOC_DECL(&ma,
                      struct pvr_descriptor_set_layout_binding,
                      layout_bindings,
                      binding_count);
   VK_MULTIALLOC_DECL(&ma,
                      struct pvr_sampler *,
                      immutable_samplers,
                      immutable_sampler_count);

   if (!vk_descriptor_set_layout_multizalloc(&device->vk, &ma, pCreateInfo)) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto err_free_bindings;
   }

   layout->flags = pCreateInfo->flags;

   layout->descriptor_count = descriptor_count;
   layout->dynamic_buffer_count = dynamic_buffer_count;

   layout->binding_count = binding_count;
   layout->bindings = layout_bindings;

   layout->immutable_sampler_count = immutable_sampler_count;
   layout->immutable_samplers = immutable_samplers;

   const bool is_volcanic =
      device->pdevice->dev_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   layout->has_update_after_bind =
      is_volcanic &&
      (layout->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT);

   unsigned dynamic_buffer_idx = 0;
   for (unsigned i = 0; i < binding_count; ++i) {
      layout_bindings[i].sampled_slot_offset = ~0U;
      layout_bindings[i].fbcdc_slot_offset = ~0U;
   }

   for (unsigned b = 0; b < pCreateInfo->bindingCount; ++b) {
      const VkDescriptorSetLayoutBinding *binding = &bindings[b];
      const VkDescriptorBindingFlags bflags = sorted->flags[b];

      if (!binding->descriptorCount &&
          !(bflags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))
         continue;

      struct pvr_descriptor_set_layout_binding *layout_binding =
         &layout_bindings[binding->binding];

      if (binding->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
         if (!is_volcanic) {
            result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
            goto err_free_bindings;
         }
         uint32_t stride = 0U, tex_state_stride = 0U, mask = 0U;
         if (!pvr_mutable_descriptor_info(&sorted->mutable_type_lists[b],
                                          &stride,
                                          &tex_state_stride,
                                          &mask)) {
            result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
            goto err_free_bindings;
         }
         layout_binding->stride = stride;
         layout_binding->tex_state_stride = tex_state_stride;
         layout_binding->mutable_types_mask = mask;
         layout_binding->mutable_slot_offset = layout->mutable_slot_count;
         layout->has_mutable_descriptor = true;
      } else {
         layout_binding->stride = pvr_descriptor_size(binding->descriptorType);
         layout_binding->tex_state_stride =
            is_volcanic ? pvr_descriptor_tex_state_stride(binding->descriptorType)
                        : 0U;
      }

      if (vk_descriptor_type_is_dynamic(binding->descriptorType)) {
         layout_binding->offset = ~0;
         layout_binding->dynamic_buffer_idx = dynamic_buffer_idx;
         layout_binding->tex_state_offset = ~0U;

         dynamic_buffer_idx += binding->descriptorCount;
      } else {
         layout_binding->dynamic_buffer_idx = ~0;
         if (layout_binding->tex_state_stride >= 32U)
            layout->tex_state_size = ALIGN_POT(layout->tex_state_size, 32U);
         layout_binding->offset = layout->size;
         layout_binding->tex_state_offset =
            layout_binding->tex_state_stride ? layout->tex_state_size : ~0U;

         if (bflags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
            layout->has_variable_descriptor_count = true;
            layout->variable_binding = binding->binding;
            layout->fixed_tex_state_size = layout->tex_state_size;
            layout->fixed_mutable_slot_count = layout->mutable_slot_count;
            layout->fixed_sampled_slot_count = layout->sampled_slot_count;
         }

         if (is_volcanic &&
             (binding->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
              binding->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
              binding->descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
              binding->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
              binding->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
              binding->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)) {
            const uint32_t add =
               MIN2(binding->descriptorCount, PVR_VOLCANIC_SAMPLED_SLOT_ELEMS);
            if (layout->sampled_slot_count <= UINT32_MAX - add) {
               layout_binding->sampled_slot_offset = layout->sampled_slot_count;
               layout->sampled_slot_count += add;
            }
         }

         if (is_volcanic &&
             !(bflags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) &&
             (binding->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
              binding->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
              binding->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
              binding->descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
              binding->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)) {
            if (layout->fbcdc_slot_count <= UINT32_MAX - binding->descriptorCount) {
               layout_binding->fbcdc_slot_offset = layout->fbcdc_slot_count;
               layout->fbcdc_slot_count += binding->descriptorCount;
            }
         }

         layout->size += binding->descriptorCount * layout_binding->stride;
         layout->tex_state_size +=
            binding->descriptorCount * layout_binding->tex_state_stride;
         if (binding->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
            layout->mutable_slot_count += binding->descriptorCount;
      }

      if (bflags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) {
         layout->has_update_after_bind = true;
         layout->has_sampled_image_update_after_bind |=
            binding->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
            binding->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
            binding->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
         layout->has_storage_image_update_after_bind |=
            binding->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
            binding->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
      }

      layout_binding->type = binding->descriptorType;

      layout_binding->flags = bflags;

      layout_binding->descriptor_count = binding->descriptorCount;
      layout_binding->stage_flags = binding->stageFlags;
      layout->stage_flags |= binding->stageFlags;

      if (binding_has_immutable_samplers(binding)) {
         layout_binding->immutable_sampler_count = binding->descriptorCount;
         layout_binding->immutable_samplers = immutable_samplers;
         immutable_samplers += binding->descriptorCount;

         for (unsigned s = 0; s < layout_binding->immutable_sampler_count;
              ++s) {
            VK_FROM_HANDLE(pvr_sampler,
                           sampler,
                           binding->pImmutableSamplers[s]);
            layout_binding->immutable_samplers[s] = sampler;
         }
      }
   }

   const bool changes_after_recording =
      layout->has_update_after_bind || layout->has_variable_descriptor_count ||
      layout->has_mutable_descriptor;
   layout->in_memory =
      is_volcanic &&
      !(layout->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) &&
      (changes_after_recording || layout->size > 512U);
   layout->in_memory_for_size =
      layout->in_memory && !changes_after_recording &&
      (layout->stage_flags & (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                              VK_SHADER_STAGE_COMPUTE_BIT |
                              VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                              VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                              VK_SHADER_STAGE_GEOMETRY_BIT)) &&
      layout->size <= PVR_MAX_HOST_DESCRIPTOR_SET_SIZE;

   assert(dynamic_buffer_count == dynamic_buffer_idx);

   if (layout->has_storage_image_update_after_bind)
      pvr_volcanic_fbcdc_note_storage_uab_layout(device);

   vk_destroy_sorted_bindings(&device->vk, pAllocator, sorted);

   *pSetLayout = pvr_descriptor_set_layout_to_handle(layout);

   return VK_SUCCESS;

err_free_bindings:
   vk_destroy_sorted_bindings(&device->vk, pAllocator, sorted);

   return result;
}

VkResult pvr_CreateDescriptorPool(VkDevice _device,
                                  const VkDescriptorPoolCreateInfo *pCreateInfo,
                                  const VkAllocationCallbacks *pAllocator,
                                  VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   struct pvr_descriptor_pool *pool;
   uint64_t bo_size = 0;
   VkResult result;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);

   pool = vk_object_zalloc(&device->vk,
                           pAllocator,
                           sizeof(*pool),
                           VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (pAllocator)
      pool->alloc = *pAllocator;
   else
      pool->alloc = device->vk.alloc;

   pool->flags = pCreateInfo->flags;

   const VkMutableDescriptorTypeCreateInfoEXT *mutable_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);
   const bool is_volcanic =
      device->pdevice->dev_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   const bool host_only =
      (pool->flags & VK_DESCRIPTOR_POOL_CREATE_HOST_ONLY_BIT_EXT) != 0;

   list_inithead(&pool->desc_sets);

   if (pCreateInfo->maxSets > 0) {
      for (uint32_t i = 0; i < pCreateInfo->poolSizeCount; i++) {
         const VkDescriptorType type = pCreateInfo->pPoolSizes[i].type;
         const uint32_t descriptor_count =
            pCreateInfo->pPoolSizes[i].descriptorCount;

         if (vk_descriptor_type_is_dynamic(type))
            continue;

         if (type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
            if (!is_volcanic) {
               result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
               goto err_free_pool;
            }
            uint32_t stride = PVR_MAX_DESCRIPTOR_SIZE;
            if (mutable_info &&
                i < mutable_info->mutableDescriptorTypeListCount &&
                mutable_info->pMutableDescriptorTypeLists[i].descriptorTypeCount > 0U) {
               if (!pvr_mutable_descriptor_info(
                      &mutable_info->pMutableDescriptorTypeLists[i],
                      &stride,
                      NULL,
                      NULL)) {
                  result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
                  goto err_free_pool;
               }
            } else {
               pvr_mutable_descriptor_info(NULL, &stride, NULL, NULL);
            }
            bo_size += (uint64_t)descriptor_count * stride;
            continue;
         }

         bo_size += (uint64_t)descriptor_count * pvr_descriptor_size(type);
      }
   }

   if (bo_size == 0U)
      bo_size = cache_line_size;

   if (host_only) {
      pool->mapping = vk_alloc(&device->vk.alloc,
                               (size_t)MIN2(bo_size, (uint64_t)SIZE_MAX),
                               16U,
                               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pool->mapping) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free_pool;
      }
      util_vma_heap_init(&pool->heap, 0x10000ULL, bo_size);
   } else {
      result = pvr_bo_suballoc(&device->suballoc_general,
                               (uint32_t)MIN2(bo_size, (uint64_t)UINT32_MAX),
                               cache_line_size,
                               false,
                               &pool->pvr_bo);

      if (result != VK_SUCCESS)
         goto err_free_pool;

      pool->mapping = pvr_bo_suballoc_get_map_addr(pool->pvr_bo);
      assert(pool->mapping);

      util_vma_heap_init(&pool->heap, pool->pvr_bo->dev_addr.addr, bo_size);
   }

   *pDescriptorPool = pvr_descriptor_pool_to_handle(pool);

   return VK_SUCCESS;

err_free_pool:
   vk_object_free(&device->vk, pAllocator, pool);

   return result;
}

static VkResult pvr_pool_alloc(struct pvr_descriptor_pool *pool,
                               unsigned size,
                               pvr_dev_addr_t *dev_addr,
                               void **mapping)
{
   uint64_t _dev_addr = util_vma_heap_alloc(&pool->heap, size, 1);
   if (!_dev_addr)
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   const uint64_t base_addr = pool->pvr_bo ? pool->pvr_bo->dev_addr.addr : 0x10000ULL;
   *mapping = (uint8_t *)pool->mapping + (_dev_addr - base_addr);

   *dev_addr = PVR_DEV_ADDR(_dev_addr);

   return VK_SUCCESS;
}

static void pvr_pool_free(struct pvr_descriptor_pool *pool,
                          pvr_dev_addr_t *dev_addr,
                          unsigned size)
{
   util_vma_heap_free(&pool->heap, dev_addr->addr, size);
}

static void pvr_free_descriptor_set(struct pvr_device *device,
                                    struct pvr_descriptor_pool *pool,
                                    struct pvr_descriptor_set *set)
{
   list_del(&set->link);
   vk_descriptor_set_layout_unref(&device->vk, &set->layout->vk);
   vk_free(&device->vk.alloc, set->storage_pck_info);
   vk_free(&device->vk.alloc, set->storage_image_sizes);
   vk_free(&device->vk.alloc, set->sampled_image_addrs);
   vk_free(&device->vk.alloc, set->fbcdc_storage_refs);
   vk_free(&device->vk.alloc, set->mutable_types);
   if (set->tex_state_bo)
      pvr_bo_suballoc_free(set->tex_state_bo);
   else
      vk_free(&device->vk.alloc, set->tex_state_mapping);
   if (set->size > 0)
      pvr_pool_free(pool, &set->dev_addr, set->size);
   vk_object_free(&device->vk, &pool->alloc, set);
}

void pvr_DestroyDescriptorPool(VkDevice _device,
                               VkDescriptorPool _pool,
                               const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_descriptor_pool, pool, _pool);

   if (!pool)
      return;

   list_for_each_entry_safe (struct pvr_descriptor_set,
                             set,
                             &pool->desc_sets,
                             link) {
      pvr_free_descriptor_set(device, pool, set);
   }

   util_vma_heap_finish(&pool->heap);
   if (pool->pvr_bo)
      pvr_bo_suballoc_free(pool->pvr_bo);
   else
      vk_free(&device->vk.alloc, pool->mapping);

   vk_object_free(&device->vk, pAllocator, pool);
}

VkResult pvr_ResetDescriptorPool(VkDevice _device,
                                 VkDescriptorPool descriptorPool,
                                 VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(pvr_descriptor_pool, pool, descriptorPool);
   VK_FROM_HANDLE(pvr_device, device, _device);

   list_for_each_entry_safe (struct pvr_descriptor_set,
                             set,
                             &pool->desc_sets,
                             link) {
      pvr_free_descriptor_set(device, pool, set);
   }

   return VK_SUCCESS;
}

#define PER_ARCH_FUNCS(arch)                                  \
   void pvr_##arch##_descriptor_set_write_immutable_samplers( \
      struct pvr_descriptor_set_layout *layout,               \
      struct pvr_descriptor_set *set)

PER_ARCH_FUNCS(rogue);
PER_ARCH_FUNCS(volcanic);

static VkResult
pvr_descriptor_set_create(struct pvr_device *device,
                          struct pvr_descriptor_pool *pool,
                          struct pvr_descriptor_set_layout *layout,
                          uint32_t variable_descriptor_count,
                          struct pvr_descriptor_set **const descriptor_set_out)
{
   struct pvr_descriptor_set *set;
   const enum pvr_device_arch arch = device->pdevice->dev_info.ident.arch;
   const size_t set_alloc_size =
      sizeof(*set) + layout->dynamic_buffer_count * sizeof(*set->dynamic_buffers);

   /* Volcanic reads small static descriptors repeatedly while assembling
    * shared registers. Keep those bytes in ordinary host memory rather than
    * reading the pool BO on every cache miss. In-memory layouts (including
    * variable counts and update-after-bind) keep just the pool mapping, unless
    * draws may read them as well.
    */
   const bool host_only =
      ((pool->flags & VK_DESCRIPTOR_POOL_CREATE_HOST_ONLY_BIT_EXT) != 0) ||
      ((layout->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_HOST_ONLY_POOL_BIT_EXT) != 0);
   const size_t host_size =
      arch == PVR_DEVICE_ARCH_VOLCANIC &&
            (!layout->in_memory || layout->in_memory_for_size) && !host_only
         ? layout->size
         : 0;
   VkResult result;

   *descriptor_set_out = NULL;

   set = vk_object_zalloc(&device->vk,
                          &pool->alloc,
                          set_alloc_size + host_size,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
   if (!set)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (layout->has_variable_descriptor_count) {
      const struct pvr_descriptor_set_layout_binding *vb =
         &layout->bindings[layout->variable_binding];
      const uint32_t count = MIN2(variable_descriptor_count, vb->descriptor_count);
      set->variable_descriptor_count = count;
      set->size = vb->offset + count * vb->stride;
      set->tex_state_size =
         vb->tex_state_stride ? (vb->tex_state_offset + count * vb->tex_state_stride)
                              : layout->fixed_tex_state_size;
      set->mutable_slot_count =
         (vb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
            ? (vb->mutable_slot_offset + count)
            : layout->fixed_mutable_slot_count;
   } else {
      set->size = layout->size;
      set->tex_state_size = layout->tex_state_size;
      set->mutable_slot_count = layout->mutable_slot_count;
   }

   if (set->size > 0) {
      result = pvr_pool_alloc(pool, set->size, &set->dev_addr, &set->mapping);
      if (result != VK_SUCCESS)
         goto err_free_descriptor_set;

      /* Zero descriptor storage so partially-bound sets never expose stale
       * descriptors from previously freed pool slots. */
      memset(set->mapping, 0, set->size);
      if (host_size) {
         assert(host_size == set->size);
         set->pool_mapping = set->mapping;
         set->mapping = (uint8_t *)set + set_alloc_size;
      }
   }

   if (arch == PVR_DEVICE_ARCH_VOLCANIC &&
       !(layout->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) &&
       set->tex_state_size > 0U &&
       (host_only || device->heaps.texture_state_heap)) {
      if (host_only) {
         set->tex_state_mapping = vk_zalloc(&device->vk.alloc,
                                            MAX2(set->tex_state_size, 64U),
                                            16U,
                                            VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!set->tex_state_mapping) {
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto err_free_pool_mem;
         }
         set->tex_state_base_idx = 0U;
      } else {
         result = pvr_bo_suballoc(&device->suballoc_texture_state,
                                  MAX2(set->tex_state_size, 64U),
                                  128U,
                                  true,
                                  &set->tex_state_bo);
         if (result != VK_SUCCESS)
            goto err_free_pool_mem;

         set->tex_state_mapping = pvr_bo_suballoc_get_map_addr(set->tex_state_bo);
         set->tex_state_base_idx =
            (uint32_t)((set->tex_state_bo->dev_addr.addr -
                        device->heaps.texture_state_heap->base_addr.addr) >> 4);
      }
   }

   if (set->mutable_slot_count > 0U) {
      set->mutable_types = vk_zalloc(&device->vk.alloc,
                                     set->mutable_slot_count,
                                     1U,
                                     VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!set->mutable_types) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free_tex_state;
      }
   }

   vk_descriptor_set_layout_ref(&layout->vk);
   set->layout = layout;
   set->pool = pool;
   set->track_fbcdc_storage = true;
   set->fbcdc_storage_ref_first = UINT32_MAX;

   list_addtail(&set->link, &pool->desc_sets);

   /* Setup immutable samplers. */
   PVR_ARCH_DISPATCH(descriptor_set_write_immutable_samplers, arch, layout, set);

   *descriptor_set_out = set;

   return VK_SUCCESS;

err_free_tex_state:
   if (set->tex_state_bo)
      pvr_bo_suballoc_free(set->tex_state_bo);
   else
      vk_free(&device->vk.alloc, set->tex_state_mapping);

err_free_pool_mem:
   if (set->size > 0)
      pvr_pool_free(pool, &set->dev_addr, set->size);

err_free_descriptor_set:
   vk_object_free(&device->vk, &pool->alloc, set);

   return result;
}

VkResult
pvr_AllocateDescriptorSets(VkDevice _device,
                           const VkDescriptorSetAllocateInfo *pAllocateInfo,
                           VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(pvr_descriptor_pool, pool, pAllocateInfo->descriptorPool);
   VK_FROM_HANDLE(pvr_device, device, _device);
   const VkDescriptorSetVariableDescriptorCountAllocateInfo *var_info =
      vk_find_struct_const(
         pAllocateInfo->pNext,
         DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);
   VkResult result;
   uint32_t i;

   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(pvr_descriptor_set_layout,
                     layout,
                     pAllocateInfo->pSetLayouts[i]);
      struct pvr_descriptor_set *set;
      uint32_t var_count = 0U;

      if (layout->has_variable_descriptor_count) {
         if (var_info && i < var_info->descriptorSetCount)
            var_count = var_info->pDescriptorCounts[i];
         else
            var_count = layout->bindings[layout->variable_binding].descriptor_count;
      }

      result =
         pvr_descriptor_set_create(device, pool, layout, var_count, &set);
      if (result != VK_SUCCESS)
         goto err_free_descriptor_sets;

      pDescriptorSets[i] = pvr_descriptor_set_to_handle(set);
   }

   return VK_SUCCESS;

err_free_descriptor_sets:
   pvr_FreeDescriptorSets(_device,
                          pAllocateInfo->descriptorPool,
                          i,
                          pDescriptorSets);

   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++)
      pDescriptorSets[i] = VK_NULL_HANDLE;

   return result;
}

VkResult pvr_FreeDescriptorSets(VkDevice _device,
                                VkDescriptorPool descriptorPool,
                                uint32_t count,
                                const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(pvr_descriptor_pool, pool, descriptorPool);
   VK_FROM_HANDLE(pvr_device, device, _device);

   for (uint32_t i = 0; i < count; i++) {
      struct pvr_descriptor_set *set;

      if (!pDescriptorSets[i])
         continue;

      set = pvr_descriptor_set_from_handle(pDescriptorSets[i]);
      pvr_free_descriptor_set(device, pool, set);
   }

   return VK_SUCCESS;
}

void pvr_GetDescriptorSetLayoutSupport(
   VkDevice _device,
   const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
   VkDescriptorSetLayoutSupport *pSupport)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const bool is_volcanic =
      device->pdevice->dev_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo *flags_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   const VkMutableDescriptorTypeCreateInfoEXT *mutable_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);
   const bool is_push =
      (pCreateInfo->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) != 0;
   const bool is_host_only =
      (pCreateInfo->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_HOST_ONLY_POOL_BIT_EXT) != 0;
   bool has_uab =
      is_volcanic &&
      (pCreateInfo->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0;
   bool has_var = false;
   uint32_t max_binding = 0U;
   VkDescriptorBindingFlags max_binding_flags = 0U;
   uint64_t descriptor_count = 0;
   uint32_t inline_ub_count = 0;
   uint64_t inline_ub_bytes = 0;
   bool supported = true;

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[i];
      const VkDescriptorBindingFlags bflags =
         (flags_info && i < flags_info->bindingCount) ? flags_info->pBindingFlags[i]
                                                      : 0U;
      if (bflags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT)
         has_uab = true;
      if (bflags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
         has_var = true;
         if (!is_volcanic || is_push || vk_descriptor_type_is_dynamic(binding->descriptorType))
            supported = false;
      }
      if (binding->binding >= max_binding) {
         max_binding = binding->binding;
         max_binding_flags = bflags;
      }
      if (binding->descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
         if (!is_volcanic || is_push || !mutable_info ||
             i >= mutable_info->mutableDescriptorTypeListCount) {
            supported = false;
         } else if (!pvr_mutable_descriptor_info(
                       &mutable_info->pMutableDescriptorTypeLists[i],
                       NULL,
                       NULL,
                       NULL)) {
            supported = false;
         }
      }
      if (binding->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         if (binding->descriptorCount > 256U && !(is_volcanic && has_uab))
            supported = false;
         inline_ub_count += 1U;
         inline_ub_bytes += binding->descriptorCount;
         descriptor_count += 1U;
      } else {
         descriptor_count += binding->descriptorCount;
      }
   }

   if (is_push && (has_uab || has_var || is_host_only))
      supported = false;
   if (is_host_only && !is_volcanic)
      supported = false;

   const uint32_t max_descriptors =
      is_push ? PVR_MAX_PUSH_DESCRIPTORS
              : (is_volcanic ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
                             : PVR_MAX_DESCRIPTORS_PER_SET);

   if (descriptor_count > max_descriptors ||
       ((!is_volcanic || is_push) && (inline_ub_count > 4U || inline_ub_bytes > 4U * 256U)))
      supported = false;

   VkDescriptorSetVariableDescriptorCountLayoutSupport *var_support =
      vk_find_struct(pSupport->pNext,
                     DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT);
   if (var_support) {
      var_support->maxVariableDescriptorCount =
         (supported && is_volcanic && !is_push &&
          (max_binding_flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))
            ? max_descriptors
            : 0U;
   }

   pSupport->supported = supported;
}
