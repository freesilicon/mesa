/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_image.h"
#include "pvr_sampler.h"
#include "util/hash_table.h"
#include "volcanic/pvr_volcanic_fbcdc.h"
#include "volcanic/pvr_volcanic_fbcdc_storage.h"

#define LOAD_INST(name) \
   PFN_##name p_##name = (PFN_##name)p_vkGetInstanceProcAddr(instance, #name); \
   assert(p_##name != NULL)

#define LOAD_DEV(name) \
   PFN_##name p_##name = (PFN_##name)p_vkGetDeviceProcAddr(device, #name); \
   assert(p_##name != NULL)

struct test_vk {
   VkDevice device;
   VkBuffer buf;
   VkDeviceMemory mem;
   PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout;
   PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout;
   PFN_vkCreateDescriptorPool CreateDescriptorPool;
   PFN_vkDestroyDescriptorPool DestroyDescriptorPool;
   PFN_vkAllocateDescriptorSets AllocateDescriptorSets;
   PFN_vkUpdateDescriptorSets UpdateDescriptorSets;
   PFN_vkCreateDescriptorUpdateTemplate CreateDescriptorUpdateTemplate;
   PFN_vkDestroyDescriptorUpdateTemplate DestroyDescriptorUpdateTemplate;
   PFN_vkUpdateDescriptorSetWithTemplate UpdateDescriptorSetWithTemplate;
   PFN_vkCreateSampler CreateSampler;
   PFN_vkDestroySampler DestroySampler;
   PFN_vkCreateImage CreateImage;
   PFN_vkDestroyImage DestroyImage;
   PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
   PFN_vkBindImageMemory BindImageMemory;
   PFN_vkCreateImageView CreateImageView;
   PFN_vkDestroyImageView DestroyImageView;
   PFN_vkAllocateMemory AllocateMemory;
   PFN_vkFreeMemory FreeMemory;
   VkPhysicalDeviceMemoryProperties mem_props;
};

static uint8_t *
pool_bytes(const struct pvr_descriptor_set *set)
{
   const struct pvr_descriptor_pool *pool = set->pool;
   const uint64_t off = set->dev_addr.addr - pool->pvr_bo->dev_addr.addr;
   return (uint8_t *)pool->mapping + off;
}

static void
poison_set(struct pvr_descriptor_set *set, uint8_t host_val, uint8_t pool_val)
{
   assert(set->size > 0);
   memset(set->mapping, host_val, set->size);
   if (set->pool_mapping) {
      assert(set->pool_mapping == pool_bytes(set));
      memset(set->pool_mapping, pool_val, set->size);
   }
}

static void
assert_desc_eq_buf(const struct pvr_descriptor_set *set,
                   uint32_t binding_idx,
                   uint32_t elem,
                   uint64_t expected_size,
                   bool check_pool)
{
   const struct pvr_descriptor_set_layout_binding *b =
      &set->layout->bindings[binding_idx];
   const size_t off = b->offset + (size_t)elem * b->stride;
   assert(off + sizeof(struct pvr_buffer_descriptor) <= set->size);

   const struct pvr_buffer_descriptor *host_d =
      (const void *)((const uint8_t *)set->mapping + off);
   assert(host_d->size == expected_size);
   if (check_pool) {
      assert(set->pool_mapping != NULL);
      const struct pvr_buffer_descriptor *pool_d =
         (const void *)((const uint8_t *)set->pool_mapping + off);
      assert(memcmp(host_d, pool_d, b->stride) == 0);
   }
}

static void
assert_canary(const struct pvr_descriptor_set *set,
              uint32_t binding_idx,
              uint32_t elem,
              uint8_t host_val,
              uint8_t pool_val)
{
   const struct pvr_descriptor_set_layout_binding *b =
      &set->layout->bindings[binding_idx];
   const size_t off = b->offset + (size_t)elem * b->stride;
   const uint8_t *h = (const uint8_t *)set->mapping + off;
   const uint8_t *p = set->pool_mapping
                         ? (const uint8_t *)set->pool_mapping + off
                         : NULL;
   for (uint32_t k = 0; k < b->stride; k++) {
      assert(h[k] == host_val);
      if (p)
         assert(p[k] == pool_val);
   }
}

static void
assert_range_eq_model(const uint8_t *pool,
                      const uint8_t *model,
                      size_t size)
{
   assert(memcmp(pool, model, size) == 0);
}

static void
model_publish(uint8_t *model,
              const struct pvr_descriptor_set *set,
              uint32_t binding_idx,
              uint32_t elem)
{
   const struct pvr_descriptor_set_layout_binding *b =
      &set->layout->bindings[binding_idx];
   if (b->offset == ~0U || !b->stride)
      return;
   const size_t off = b->offset + (size_t)elem * b->stride;
   memcpy(model + off, (const uint8_t *)set->mapping + off, b->stride);
}

static void
test_write_contiguous_runs(const struct test_vk *tv)
{
   const VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   const uint32_t counts[2] = { 16, 64 };

   for (unsigned ci = 0; ci < 2; ci++) {
      const uint32_t n = counts[ci];
      const VkDescriptorSetLayoutBinding b = {
         0, type, n, VK_SHADER_STAGE_COMPUTE_BIT, NULL,
      };
      VkDescriptorSetLayout layout;
      assert(tv->CreateDescriptorSetLayout(tv->device,
         &(VkDescriptorSetLayoutCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1, .pBindings = &b,
         }, NULL, &layout) == VK_SUCCESS);

      VkDescriptorPoolSize ps = { type, n };
      VkDescriptorPool pool;
      assert(tv->CreateDescriptorPool(tv->device,
         &(VkDescriptorPoolCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps,
         }, NULL, &pool) == VK_SUCCESS);

      VkDescriptorSet set;
      assert(tv->AllocateDescriptorSets(tv->device,
         &(VkDescriptorSetAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
         }, &set) == VK_SUCCESS);

      struct pvr_descriptor_set *drv = pvr_descriptor_set_from_handle(set);
      assert(drv->pool_mapping != NULL && drv->pool_mapping != drv->mapping);
      poison_set(drv, 0x5A, 0xA5);

      uint8_t *model = malloc(drv->size);
      assert(model != NULL);
      memset(model, 0xA5, drv->size);

      VkDescriptorBufferInfo infos[64];
      for (uint32_t i = 0; i < n; i++)
         infos[i] = (VkDescriptorBufferInfo){ tv->buf, (VkDeviceSize)i * 64, 64 + i * 4 };

      /* Sub-range write first (middle slice), check untouched ends stay 0xA5. */
      const uint32_t sub_start = n / 4;
      const uint32_t sub_len = n / 2;
      tv->UpdateDescriptorSets(tv->device, 1, &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set, .dstBinding = 0,
         .dstArrayElement = sub_start, .descriptorCount = sub_len,
         .descriptorType = type, .pBufferInfo = &infos[sub_start],
      }, 0, NULL);

      for (uint32_t i = 0; i < n; i++) {
         if (i >= sub_start && i < sub_start + sub_len) {
            assert_desc_eq_buf(drv, 0, i, 64 + i * 4, true);
            model_publish(model, drv, 0, i);
         } else {
            assert_canary(drv, 0, i, 0x5A, 0xA5);
         }
      }
      assert_range_eq_model(drv->pool_mapping, model, drv->size);

      /* Full contiguous write. */
      poison_set(drv, 0x33, 0xCC);
      memset(model, 0xCC, drv->size);
      tv->UpdateDescriptorSets(tv->device, 1, &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set, .dstBinding = 0,
         .dstArrayElement = 0, .descriptorCount = n,
         .descriptorType = type, .pBufferInfo = infos,
      }, 0, NULL);
      for (uint32_t i = 0; i < n; i++) {
         assert_desc_eq_buf(drv, 0, i, 64 + i * 4, true);
         model_publish(model, drv, 0, i);
      }
      assert_range_eq_model(drv->pool_mapping, model, drv->size);

      free(model);
      tv->DestroyDescriptorPool(tv->device, pool, NULL);
      tv->DestroyDescriptorSetLayout(tv->device, layout, NULL);
   }
   printf("PASS: write contiguous runs (16, 64)\n");
}

static void
test_write_rollover_and_early_exit(const struct test_vk *tv)
{
   const VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   const VkDescriptorSetLayoutBinding bindings[] = {
      { 0, type, 4, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 1, type, 0, VK_SHADER_STAGE_COMPUTE_BIT, NULL }, /* empty binding */
      { 2, type, 4, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 3, type, 2, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
   };
   VkDescriptorSetLayout layout;
   assert(tv->CreateDescriptorSetLayout(tv->device,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(bindings), .pBindings = bindings,
      }, NULL, &layout) == VK_SUCCESS);

   VkDescriptorPoolSize ps = { type, 10 };
   VkDescriptorPool pool;
   assert(tv->CreateDescriptorPool(tv->device,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps,
      }, NULL, &pool) == VK_SUCCESS);

   VkDescriptorSet set;
   assert(tv->AllocateDescriptorSets(tv->device,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
      }, &set) == VK_SUCCESS);

   struct pvr_descriptor_set *drv = pvr_descriptor_set_from_handle(set);
   assert(drv->pool_mapping != NULL);
   poison_set(drv, 0x5A, 0xA5);

   VkDescriptorBufferInfo infos[8];
   for (uint32_t i = 0; i < 8; i++)
      infos[i] = (VkDescriptorBufferInfo){ tv->buf, (VkDeviceSize)i * 64, 100 + i * 16 };

   /* Roll from b0[2..3] across empty b1 into b2[0..3]. */
   tv->UpdateDescriptorSets(tv->device, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set, .dstBinding = 0, .dstArrayElement = 2,
      .descriptorCount = 6, .descriptorType = type, .pBufferInfo = infos,
   }, 0, NULL);

   assert_canary(drv, 0, 0, 0x5A, 0xA5);
   assert_canary(drv, 0, 1, 0x5A, 0xA5);
   assert_desc_eq_buf(drv, 0, 2, 100, true);
   assert_desc_eq_buf(drv, 0, 3, 116, true);
   assert_desc_eq_buf(drv, 2, 0, 132, true);
   assert_desc_eq_buf(drv, 2, 1, 148, true);
   assert_desc_eq_buf(drv, 2, 2, 164, true);
   assert_desc_eq_buf(drv, 2, 3, 180, true);
   assert_canary(drv, 3, 0, 0x5A, 0xA5);
   assert_canary(drv, 3, 1, 0x5A, 0xA5);

   /* Overflow past last binding: must flush b2[2..3] and b3[0..1] on break. */
   poison_set(drv, 0x5A, 0xA5);
   tv->UpdateDescriptorSets(tv->device, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set, .dstBinding = 2, .dstArrayElement = 2,
      .descriptorCount = 8, .descriptorType = type, .pBufferInfo = infos,
   }, 0, NULL);

   assert_canary(drv, 0, 0, 0x5A, 0xA5);
   assert_canary(drv, 2, 0, 0x5A, 0xA5);
   assert_canary(drv, 2, 1, 0x5A, 0xA5);
   assert_desc_eq_buf(drv, 2, 2, 100, true);
   assert_desc_eq_buf(drv, 2, 3, 116, true);
   assert_desc_eq_buf(drv, 3, 0, 132, true);
   assert_desc_eq_buf(drv, 3, 1, 148, true);

   tv->DestroyDescriptorPool(tv->device, pool, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, layout, NULL);
   printf("PASS: write rollover across empty binding & early break\n");
}

static void
test_copy_runs_self_and_rollover(const struct test_vk *tv)
{
   const VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   const VkDescriptorType dyn_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
   const VkDescriptorSetLayoutBinding bindings[] = {
      { 0, type, 16, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 1, type, 4, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 2, dyn_type, 2, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
   };
   VkDescriptorSetLayout layout;
   assert(tv->CreateDescriptorSetLayout(tv->device,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(bindings), .pBindings = bindings,
      }, NULL, &layout) == VK_SUCCESS);

   VkDescriptorPoolSize ps[] = { { type, 40 }, { dyn_type, 4 } };
   VkDescriptorPool pool;
   assert(tv->CreateDescriptorPool(tv->device,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 2, .poolSizeCount = ARRAY_SIZE(ps), .pPoolSizes = ps,
      }, NULL, &pool) == VK_SUCCESS);

   VkDescriptorSet sets[2];
   VkDescriptorSetLayout layouts[2] = { layout, layout };
   assert(tv->AllocateDescriptorSets(tv->device,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool, .descriptorSetCount = 2, .pSetLayouts = layouts,
      }, sets) == VK_SUCCESS);

   struct pvr_descriptor_set *src = pvr_descriptor_set_from_handle(sets[0]);
   struct pvr_descriptor_set *dst = pvr_descriptor_set_from_handle(sets[1]);
   assert(src->pool_mapping != NULL && dst->pool_mapping != NULL);

   VkDescriptorBufferInfo infos[20];
   for (uint32_t i = 0; i < 20; i++)
      infos[i] = (VkDescriptorBufferInfo){ tv->buf, (VkDeviceSize)i * 64, 256 + i * 8 };
   VkDescriptorBufferInfo dyn_infos[2] = {
      { tv->buf, 0, 1024 }, { tv->buf, 64, 2048 },
   };

   tv->UpdateDescriptorSets(tv->device, 2, (VkWriteDescriptorSet[]){
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[0],
        .dstBinding = 0, .descriptorCount = 20, .descriptorType = type,
        .pBufferInfo = infos },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[0],
        .dstBinding = 2, .descriptorCount = 2, .descriptorType = dyn_type,
        .pBufferInfo = dyn_infos },
   }, 0, NULL);

   /* 1. Contiguous cross-binding copy rolling into dynamic binding. */
   poison_set(dst, 0x5A, 0xA5);
   tv->UpdateDescriptorSets(tv->device, 0, NULL, 1, &(VkCopyDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = sets[0], .srcBinding = 0, .srcArrayElement = 12,
      .dstSet = sets[1], .dstBinding = 0, .dstArrayElement = 12,
      .descriptorCount = 10, /* b0[12..15] + b1[0..3] + b2[0..1] (dyn) */
   });
   for (uint32_t i = 0; i < 12; i++)
      assert_canary(dst, 0, i, 0x5A, 0xA5);
   for (uint32_t i = 12; i < 16; i++)
      assert_desc_eq_buf(dst, 0, i, 256 + i * 8, true);
   for (uint32_t i = 0; i < 4; i++)
      assert_desc_eq_buf(dst, 1, i, 256 + (16 + i) * 8, true);
   assert(dst->dynamic_buffers[0].size == 1024);
   assert(dst->dynamic_buffers[1].size == 2048);

   /* 2. Self-copy overlapping forward (b0[0..7] -> b0[1..8]) matches sequential
    * per-element copy semantics (propagates elem 0 through elem 8).
    */
   poison_set(dst, 0x5A, 0xA5);
   tv->UpdateDescriptorSets(tv->device, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = sets[1], .dstBinding = 0, .descriptorCount = 1,
      .descriptorType = type, .pBufferInfo = &infos[0],
   }, 0, NULL);
   tv->UpdateDescriptorSets(tv->device, 0, NULL, 1, &(VkCopyDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = sets[1], .srcBinding = 0, .srcArrayElement = 0,
      .dstSet = sets[1], .dstBinding = 0, .dstArrayElement = 1,
      .descriptorCount = 8,
   });
   for (uint32_t i = 0; i <= 8; i++)
      assert_desc_eq_buf(dst, 0, i, 256, true);
   for (uint32_t i = 9; i < 16; i++)
      assert_canary(dst, 0, i, 0x5A, 0xA5);

   /* 3. Copy with early break past end of dst layout. */
   poison_set(dst, 0x5A, 0xA5);
   tv->UpdateDescriptorSets(tv->device, 0, NULL, 1, &(VkCopyDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = sets[0], .srcBinding = 0, .srcArrayElement = 0,
      .dstSet = sets[1], .dstBinding = 1, .dstArrayElement = 2,
      .descriptorCount = 10, /* b1[2..3] + b2[0..1] (dyn), then break */
   });
   assert_canary(dst, 1, 0, 0x5A, 0xA5);
   assert_canary(dst, 1, 1, 0x5A, 0xA5);
   assert_desc_eq_buf(dst, 1, 2, 256 + 0 * 8, true);
   assert_desc_eq_buf(dst, 1, 3, 256 + 1 * 8, true);

   tv->DestroyDescriptorPool(tv->device, pool, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, layout, NULL);
   printf("PASS: copy contiguous, self-overlap, dynamic rollover & early break\n");
}

static void
test_template_runs_mixed_and_inline(const struct test_vk *tv)
{
   const VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   const VkDescriptorType dyn_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
   const VkDescriptorType i_type = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
   const VkDescriptorSetLayoutBinding bindings[] = {
      { 0, type, 8, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 1, dyn_type, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 2, type, 8, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 3, i_type, 16, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
   };
   VkDescriptorSetLayout layout;
   assert(tv->CreateDescriptorSetLayout(tv->device,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(bindings), .pBindings = bindings,
      }, NULL, &layout) == VK_SUCCESS);

   VkDescriptorPoolSize ps[] = {
      { type, 16 }, { dyn_type, 1 }, { i_type, 16 },
   };
   VkDescriptorPoolInlineUniformBlockCreateInfo ip = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO,
      .maxInlineUniformBlockBindings = 1,
   };
   VkDescriptorPool pool;
   assert(tv->CreateDescriptorPool(tv->device,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .pNext = &ip, .maxSets = 1, .poolSizeCount = ARRAY_SIZE(ps), .pPoolSizes = ps,
      }, NULL, &pool) == VK_SUCCESS);

   VkDescriptorSet set;
   assert(tv->AllocateDescriptorSets(tv->device,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
      }, &set) == VK_SUCCESS);

   struct pvr_descriptor_set *drv = pvr_descriptor_set_from_handle(set);
   assert(drv->pool_mapping != NULL);
   poison_set(drv, 0x5A, 0xA5);

   struct payload {
      VkDescriptorBufferInfo b0_a[3];
      VkDescriptorBufferInfo b0_b[3];
      VkDescriptorBufferInfo dyn;
      VkDescriptorBufferInfo b0_c[2];
      VkDescriptorBufferInfo b2_jump;
      VkDescriptorBufferInfo b2_back[2];
      uint8_t inline_data[8];
      VkDescriptorBufferInfo b2_tail[2];
   } data;

   for (unsigned i = 0; i < 3; i++)
      data.b0_a[i] = (VkDescriptorBufferInfo){ tv->buf, i * 64, 10 + i };
   for (unsigned i = 0; i < 3; i++)
      data.b0_b[i] = (VkDescriptorBufferInfo){ tv->buf, (3 + i) * 64, 13 + i };
   data.dyn = (VkDescriptorBufferInfo){ tv->buf, 0, 777 };
   for (unsigned i = 0; i < 2; i++)
      data.b0_c[i] = (VkDescriptorBufferInfo){ tv->buf, (6 + i) * 64, 16 + i };
   data.b2_jump = (VkDescriptorBufferInfo){ tv->buf, 0, 205 };
   data.b2_back[0] = (VkDescriptorBufferInfo){ tv->buf, 0, 202 };
   data.b2_back[1] = (VkDescriptorBufferInfo){ tv->buf, 64, 203 };
   for (unsigned i = 0; i < 8; i++)
      data.inline_data[i] = (uint8_t)(0xD0 + i);
   data.b2_tail[0] = (VkDescriptorBufferInfo){ tv->buf, 0, 200 };
   data.b2_tail[1] = (VkDescriptorBufferInfo){ tv->buf, 64, 201 };

   const VkDescriptorUpdateTemplateEntry entries[] = {
      /* Contiguous across entries 0, 1, and (after dyn entry 2) entry 3. */
      { 0, 0, 3, type, offsetof(struct payload, b0_a), sizeof(VkDescriptorBufferInfo) },
      { 0, 3, 3, type, offsetof(struct payload, b0_b), sizeof(VkDescriptorBufferInfo) },
      { 1, 0, 1, dyn_type, offsetof(struct payload, dyn), sizeof(VkDescriptorBufferInfo) },
      { 0, 6, 2, type, offsetof(struct payload, b0_c), sizeof(VkDescriptorBufferInfo) },
      /* Non-contiguous jump + backward jump on b2. */
      { 2, 5, 1, type, offsetof(struct payload, b2_jump), sizeof(VkDescriptorBufferInfo) },
      { 2, 2, 2, type, offsetof(struct payload, b2_back), sizeof(VkDescriptorBufferInfo) },
      /* Inline block flushes pending run. */
      { 3, 4, 8, i_type, offsetof(struct payload, inline_data), 0 },
      /* Out-of-bounds entry skipped cleanly. */
      { 99, 0, 1, type, offsetof(struct payload, b2_jump), sizeof(VkDescriptorBufferInfo) },
      /* Tail run on b2[0..1]. */
      { 2, 0, 2, type, offsetof(struct payload, b2_tail), sizeof(VkDescriptorBufferInfo) },
   };
   VkDescriptorUpdateTemplate templ;
   assert(tv->CreateDescriptorUpdateTemplate(tv->device,
      &(VkDescriptorUpdateTemplateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
         .descriptorUpdateEntryCount = ARRAY_SIZE(entries),
         .pDescriptorUpdateEntries = entries,
         .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
         .descriptorSetLayout = layout,
      }, NULL, &templ) == VK_SUCCESS);

   tv->UpdateDescriptorSetWithTemplate(tv->device, set, templ, &data);

   for (uint32_t i = 0; i < 8; i++)
      assert_desc_eq_buf(drv, 0, i, 10 + i, true);
   assert(drv->dynamic_buffers[0].size == 777);
   assert_desc_eq_buf(drv, 2, 0, 200, true);
   assert_desc_eq_buf(drv, 2, 1, 201, true);
   assert_desc_eq_buf(drv, 2, 2, 202, true);
   assert_desc_eq_buf(drv, 2, 3, 203, true);
   assert_canary(drv, 2, 4, 0x5A, 0xA5);
   assert_desc_eq_buf(drv, 2, 5, 205, true);
   assert_canary(drv, 2, 6, 0x5A, 0xA5);
   assert_canary(drv, 2, 7, 0x5A, 0xA5);

   const size_t ioff = drv->layout->bindings[3].offset;
   const uint8_t *pb = drv->pool_mapping;
   for (uint32_t i = 0; i < 4; i++)
      assert(pb[ioff + i] == 0xA5);
   assert(memcmp(pb + ioff + 4, data.inline_data, 8) == 0);
   for (uint32_t i = 12; i < 16; i++)
      assert(pb[ioff + i] == 0xA5);

   tv->DestroyDescriptorUpdateTemplate(tv->device, templ, NULL);
   tv->DestroyDescriptorPool(tv->device, pool, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, layout, NULL);
   printf("PASS: template coalescing, jumps, dyn interleave, inline flush & skip\n");
}

static void
test_template_early_break(const struct test_vk *tv)
{
   const VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   const VkDescriptorSetLayoutBinding bindings[] = {
      { 0, type, 4, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 1, type, 2, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
   };
   VkDescriptorSetLayout layout;
   assert(tv->CreateDescriptorSetLayout(tv->device,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(bindings), .pBindings = bindings,
      }, NULL, &layout) == VK_SUCCESS);

   VkDescriptorPoolSize ps = { type, 6 };
   VkDescriptorPool pool;
   assert(tv->CreateDescriptorPool(tv->device,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps,
      }, NULL, &pool) == VK_SUCCESS);

   VkDescriptorSet set;
   assert(tv->AllocateDescriptorSets(tv->device,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
      }, &set) == VK_SUCCESS);

   struct pvr_descriptor_set *drv = pvr_descriptor_set_from_handle(set);
   assert(drv->pool_mapping != NULL);
   poison_set(drv, 0x5A, 0xA5);

   VkDescriptorBufferInfo infos[8];
   for (unsigned i = 0; i < 8; i++)
      infos[i] = (VkDescriptorBufferInfo){ tv->buf, 0, 500 + i };

   const VkDescriptorUpdateTemplateEntry entry = {
      0, 2, 8, type, 0, sizeof(VkDescriptorBufferInfo), /* b0[2..3], b1[0..1], break */
   };
   VkDescriptorUpdateTemplate templ;
   assert(tv->CreateDescriptorUpdateTemplate(tv->device,
      &(VkDescriptorUpdateTemplateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
         .descriptorUpdateEntryCount = 1, .pDescriptorUpdateEntries = &entry,
         .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
         .descriptorSetLayout = layout,
      }, NULL, &templ) == VK_SUCCESS);

   tv->UpdateDescriptorSetWithTemplate(tv->device, set, templ, infos);

   assert_canary(drv, 0, 0, 0x5A, 0xA5);
   assert_canary(drv, 0, 1, 0x5A, 0xA5);
   assert_desc_eq_buf(drv, 0, 2, 500, true);
   assert_desc_eq_buf(drv, 0, 3, 501, true);
   assert_desc_eq_buf(drv, 1, 0, 502, true);
   assert_desc_eq_buf(drv, 1, 1, 503, true);

   tv->DestroyDescriptorUpdateTemplate(tv->device, templ, NULL);
   tv->DestroyDescriptorPool(tv->device, pool, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, layout, NULL);
   printf("PASS: template rollover & early break\n");
}

static void
test_immutable_samplers_batched(const struct test_vk *tv)
{
   VkSampler samplers[4];
   for (unsigned i = 0; i < 4; i++) {
      assert(tv->CreateSampler(tv->device, &(VkSamplerCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = (i & 1) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
         .minFilter = (i & 2) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
      }, NULL, &samplers[i]) == VK_SUCCESS);
   }

   const VkDescriptorSetLayoutBinding b = {
      0, VK_DESCRIPTOR_TYPE_SAMPLER, 4, VK_SHADER_STAGE_FRAGMENT_BIT, samplers,
   };
   VkDescriptorSetLayout layout;
   assert(tv->CreateDescriptorSetLayout(tv->device,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1, .pBindings = &b,
      }, NULL, &layout) == VK_SUCCESS);

   VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_SAMPLER, 4 };
   VkDescriptorPool pool;
   assert(tv->CreateDescriptorPool(tv->device,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps,
      }, NULL, &pool) == VK_SUCCESS);

   VkDescriptorSet set;
   assert(tv->AllocateDescriptorSets(tv->device,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
      }, &set) == VK_SUCCESS);

   struct pvr_descriptor_set *drv = pvr_descriptor_set_from_handle(set);
   assert(drv->pool_mapping != NULL && drv->pool_mapping != drv->mapping);
   const struct pvr_descriptor_set_layout_binding *lb = &drv->layout->bindings[0];
   assert(memcmp(drv->mapping, drv->pool_mapping, drv->size) == 0);
   for (unsigned i = 0; i < 4; i++) {
      struct pvr_sampler *s = pvr_sampler_from_handle(samplers[i]);
      const uint8_t *p = (const uint8_t *)drv->pool_mapping + lb->offset +
                         (size_t)i * lb->stride;
      assert(memcmp(p, &s->descriptor, sizeof(s->descriptor)) == 0);
   }

   tv->DestroyDescriptorPool(tv->device, pool, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, layout, NULL);
   for (unsigned i = 0; i < 4; i++)
      tv->DestroySampler(tv->device, samplers[i], NULL);
   printf("PASS: immutable samplers batched publish\n");
}

static void
test_pool_mapping_null_fast_path(const struct test_vk *tv)
{
   const VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   const VkDescriptorSetLayoutBinding b = {
      0, type, 64, VK_SHADER_STAGE_COMPUTE_BIT, NULL,
   };
   const VkDescriptorBindingFlags bflags =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo bfci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1, .pBindingFlags = &bflags,
   };
   VkDescriptorSetLayout layout;
   assert(tv->CreateDescriptorSetLayout(tv->device,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &bfci,
         .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         .bindingCount = 1, .pBindings = &b,
      }, NULL, &layout) == VK_SUCCESS);

   VkDescriptorPoolSize ps = { type, 64 };
   VkDescriptorPool pool;
   assert(tv->CreateDescriptorPool(tv->device,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
         .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps,
      }, NULL, &pool) == VK_SUCCESS);

   VkDescriptorSet set;
   assert(tv->AllocateDescriptorSets(tv->device,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
      }, &set) == VK_SUCCESS);

   struct pvr_descriptor_set *drv = pvr_descriptor_set_from_handle(set);
   assert(drv->pool_mapping == NULL);

   VkDescriptorBufferInfo infos[64];
   for (uint32_t i = 0; i < 64; i++)
      infos[i] = (VkDescriptorBufferInfo){ tv->buf, i * 64, 32 + i };
   tv->UpdateDescriptorSets(tv->device, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set, .descriptorCount = 64,
      .descriptorType = type, .pBufferInfo = infos,
   }, 0, NULL);
   for (uint32_t i = 0; i < 64; i++)
      assert_desc_eq_buf(drv, 0, i, 32 + i, false);

   tv->DestroyDescriptorPool(tv->device, pool, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, layout, NULL);
   printf("PASS: pool_mapping == NULL fast path\n");
}

static uint64_t
now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t
now_ns(void);

static void
test_compact_fbcdc_slot_offsets_and_refs(const struct test_vk *tv)
{
   /* Layout A: bindless UAB combined samplers + UBOs + tracked storage/sampled. */
   const VkDescriptorSetLayoutBinding bindings_a[4] = {
      { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16384, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
      { 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1024, VK_SHADER_STAGE_VERTEX_BIT, NULL },
      { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
   };
   const VkDescriptorBindingFlags flags_a[4] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
         VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
      0, 0, 0,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo bfci_a = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 4, .pBindingFlags = flags_a,
   };
   VkDescriptorSetLayout layout_a = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorSetLayout(tv->device,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &bfci_a,
         .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         .bindingCount = 4, .pBindings = bindings_a,
      }, NULL, &layout_a) == VK_SUCCESS);

   const struct pvr_descriptor_set_layout *la =
      pvr_descriptor_set_layout_from_handle(layout_a);
   assert(la->bindings[0].fbcdc_slot_offset == ~0U);
   assert(la->bindings[1].fbcdc_slot_offset == ~0U);
   assert(la->bindings[2].fbcdc_slot_offset == 0U);
   assert(la->bindings[3].fbcdc_slot_offset == 1U);
   assert(la->fbcdc_slot_count == 2U);

   /* Layout B: non-UAB combined samplers + UBOs + tracked storage/sampled.
    * Compact offsets charge 1 slot per combined descriptor instead of stride/16.
    */
   const VkDescriptorSetLayoutBinding bindings_b[4] = {
      { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1024, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
      { 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1024, VK_SHADER_STAGE_VERTEX_BIT, NULL },
      { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
   };
   VkDescriptorSetLayout layout_b = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorSetLayout(tv->device,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 4, .pBindings = bindings_b,
      }, NULL, &layout_b) == VK_SUCCESS);

   const struct pvr_descriptor_set_layout *lb =
      pvr_descriptor_set_layout_from_handle(layout_b);
   assert(lb->bindings[0].fbcdc_slot_offset == 0U);
   assert(lb->bindings[1].fbcdc_slot_offset == ~0U);
   assert(lb->bindings[2].fbcdc_slot_offset == 1024U);
   assert(lb->bindings[3].fbcdc_slot_offset == 1025U);
   assert(lb->fbcdc_slot_count == 1026U);

   /* Allocate a set from layout A and verify side-array footprint & bounds. */
   const VkDescriptorPoolSize sizes_a[4] = {
      { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16384 },
      { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1024 },
      { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1 },
      { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1 },
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorPool(tv->device,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
         .maxSets = 1, .poolSizeCount = 4, .pPoolSizes = sizes_a,
      }, NULL, &pool) == VK_SUCCESS);

   VkDescriptorSet set = VK_NULL_HANDLE;
   assert(tv->AllocateDescriptorSets(tv->device,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout_a,
      }, &set) == VK_SUCCESS);

   struct pvr_descriptor_set *drv = pvr_descriptor_set_from_handle(set);
   assert(drv->fbcdc_storage_ref_first == UINT32_MAX);
   assert(drv->fbcdc_storage_ref_last == 0U);
   assert(drv->fbcdc_storage_refs_used == 0U);
   assert(drv->fbcdc_storage_refs_storage_used == 0U);

   VkImage img = VK_NULL_HANDLE;
   assert(tv->CreateImage(tv->device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_STORAGE_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   }, NULL, &img) == VK_SUCCESS);

   VkMemoryRequirements req;
   tv->GetImageMemoryRequirements(tv->device, img, &req);
   uint32_t mem_idx = 0;
   for (; mem_idx < tv->mem_props.memoryTypeCount; mem_idx++) {
      if (req.memoryTypeBits & (1U << mem_idx))
         break;
   }
   assert(mem_idx < tv->mem_props.memoryTypeCount);
   VkDeviceMemory img_mem = VK_NULL_HANDLE;
   assert(tv->AllocateMemory(tv->device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size, .memoryTypeIndex = mem_idx,
   }, NULL, &img_mem) == VK_SUCCESS);
   assert(tv->BindImageMemory(tv->device, img, img_mem, 0) == VK_SUCCESS);

   VkImageView view = VK_NULL_HANDLE;
   assert(tv->CreateImageView(tv->device, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   }, NULL, &view) == VK_SUCCESS);

   struct pvr_device *pvr_dev = pvr_device_from_handle(tv->device);
   struct pvr_image *pimg = pvr_image_from_handle(img);
   /* Exercise tracked-ref storage/sampled counts and bounds directly when the
    * noop drm-shim lacks an FBCDC heap (image->fbcdc.storage remains false so
    * no shadow BO is allocated; restore storage_id and table before DestroyImage).
    */
   const bool fake_sid = (pimg->fbcdc.storage_id == 0U);
   struct pvr_volcanic_fbcdc_table fake_table = { 0 };
   struct pvr_volcanic_fbcdc_table *saved_table = pvr_dev->volcanic.fbcdc_table;
   struct hash_table_u64 *fake_ht = NULL;
   bool installed_fake_table = false;
   bool installed_fake_ht = false;
   if (fake_sid) {
      pimg->fbcdc.storage_id = 42U;
      if (!saved_table) {
         fake_ht = _mesa_hash_table_u64_create(NULL);
         assert(fake_ht != NULL);
         fake_table.storage_images = fake_ht;
         pvr_dev->volcanic.fbcdc_table = &fake_table;
         installed_fake_table = true;
      } else if (!saved_table->storage_images) {
         fake_ht = _mesa_hash_table_u64_create(NULL);
         assert(fake_ht != NULL);
         saved_table->storage_images = fake_ht;
         installed_fake_ht = true;
      }
   }
   const uint32_t sid = pimg->fbcdc.storage_id;
   assert(sid != 0U);
   {
      const VkDescriptorImageInfo ii = {
         .imageView = view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkDescriptorImageInfo null_ii = {
         .imageView = VK_NULL_HANDLE,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };

      /* Sampled ref at binding 3 -> compact slot 1 (cap 16 = 64 B vs old 256 KiB). */
      tv->UpdateDescriptorSets(tv->device, 1, &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set, .dstBinding = 3, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &ii,
      }, 0, NULL);
      assert(drv->fbcdc_storage_ref_count == 16U);
      assert(drv->fbcdc_storage_refs_used == 1U);
      assert(drv->fbcdc_storage_refs_storage_used == 0U);
      assert(drv->fbcdc_storage_ref_first == 1U);
      assert(drv->fbcdc_storage_ref_last == 1U);
      assert(drv->fbcdc_storage_refs[1] == PVR_FBCDC_STORAGE_REF(sid, false));

      /* Add storage ref at binding 2 -> compact slot 0. */
      tv->UpdateDescriptorSets(tv->device, 1, &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &ii,
      }, 0, NULL);
      assert(drv->fbcdc_storage_ref_count == 16U);
      assert(drv->fbcdc_storage_refs_used == 2U);
      assert(drv->fbcdc_storage_refs_storage_used == 1U);
      assert(drv->fbcdc_storage_ref_first == 0U);
      assert(drv->fbcdc_storage_ref_last == 1U);
      assert((drv->fbcdc_storage_refs[0] & ~PVR_VOLCANIC_FBCDC_REF_SHADOW) ==
             PVR_FBCDC_STORAGE_REF(sid, true));

      /* Clear storage ref only -> sampled count remains 1, storage count 0. */
      tv->UpdateDescriptorSets(tv->device, 1, &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &null_ii,
      }, 0, NULL);
      assert(drv->fbcdc_storage_refs_used == 1U);
      assert(drv->fbcdc_storage_refs_storage_used == 0U);
      assert(drv->fbcdc_storage_ref_first <= 1U);
      assert(drv->fbcdc_storage_ref_last >= 1U);

      /* Clear remaining sampled ref -> reset bounds to empty. */
      tv->UpdateDescriptorSets(tv->device, 1, &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set, .dstBinding = 3, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &null_ii,
      }, 0, NULL);
      assert(drv->fbcdc_storage_refs_used == 0U);
      assert(drv->fbcdc_storage_refs_storage_used == 0U);
      assert(drv->fbcdc_storage_ref_first == UINT32_MAX);
      assert(drv->fbcdc_storage_ref_last == 0U);
   }
   if (fake_sid) {
      pimg->fbcdc.storage_id = 0U;
      if (installed_fake_table)
         pvr_dev->volcanic.fbcdc_table = saved_table;
      else if (installed_fake_ht)
         saved_table->storage_images = NULL;
      if (fake_ht)
         _mesa_hash_table_u64_destroy(fake_ht);
   }

   /* Copying from UAB binding 0 into non-UAB binding 3 must still fail closed. */
   assert(!drv->has_unknown_fbcdc_refs);
   tv->UpdateDescriptorSets(tv->device, 0, NULL, 1, &(VkCopyDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = set, .srcBinding = 0, .srcArrayElement = 0,
      .dstSet = set, .dstBinding = 3, .dstArrayElement = 0,
      .descriptorCount = 1,
   });
   assert(drv->has_unknown_fbcdc_refs);

   tv->DestroyImageView(tv->device, view, NULL);
   tv->DestroyImage(tv->device, img, NULL);
   tv->FreeMemory(tv->device, img_mem, NULL);
   tv->DestroyDescriptorPool(tv->device, pool, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, layout_b, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, layout_a, NULL);
   printf("PASS: compact fbcdc_slot_offset and tracked refs (storage_id=%u%s, ref_cap=16)\n",
          sid, fake_sid ? "/synthetic" : "");
}

static void
test_dynamic_only_template(const struct test_vk *tv)
{
   const VkDescriptorSetLayoutBinding bindings[2] = {
      { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2, VK_SHADER_STAGE_VERTEX_BIT, NULL },
      { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
   };
   VkDescriptorSetLayout layout = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorSetLayout(tv->device,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2, .pBindings = bindings,
      }, NULL, &layout) == VK_SUCCESS);

   const VkDescriptorPoolSize sizes[2] = {
      { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2 },
      { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1 },
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorPool(tv->device,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = sizes,
      }, NULL, &pool) == VK_SUCCESS);

   VkDescriptorSet set = VK_NULL_HANDLE;
   assert(tv->AllocateDescriptorSets(tv->device,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
      }, &set) == VK_SUCCESS);

   const VkDescriptorUpdateTemplateEntry entries[2] = {
      { 0, 0, 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 0, sizeof(VkDescriptorBufferInfo) },
      { 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 2 * sizeof(VkDescriptorBufferInfo), sizeof(VkDescriptorBufferInfo) },
   };
   VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorUpdateTemplate(tv->device,
      &(VkDescriptorUpdateTemplateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
         .descriptorUpdateEntryCount = 2,
         .pDescriptorUpdateEntries = entries,
         .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
         .descriptorSetLayout = layout,
      }, NULL, &tmpl) == VK_SUCCESS);

   const VkDescriptorBufferInfo data[3] = {
      { tv->buf, 0, 128 },
      { tv->buf, 256, 64 },
      { tv->buf, 512, 256 },
   };
   tv->UpdateDescriptorSetWithTemplate(tv->device, set, tmpl, data);

   const struct pvr_descriptor_set *drv = pvr_descriptor_set_from_handle(set);
   assert(drv->dynamic_buffers[0].size == 128U);
   assert(drv->dynamic_buffers[1].size == 64U);
   assert(drv->dynamic_buffers[2].size == 256U);
   assert(drv->dynamic_buffers[1].addr - drv->dynamic_buffers[0].addr == 256U);
   assert(drv->dynamic_buffers[2].addr - drv->dynamic_buffers[0].addr == 512U);

   if (getenv("PVR_DESC_PUBLISH_BENCH")) {
      const uint32_t iters = 200000;
      for (uint32_t i = 0; i < 2000; i++)
         tv->UpdateDescriptorSetWithTemplate(tv->device, set, tmpl, data);
      const uint64_t t0 = now_ns();
      for (uint32_t i = 0; i < iters; i++)
         tv->UpdateDescriptorSetWithTemplate(tv->device, set, tmpl, data);
      const uint64_t dt = now_ns() - t0;
      printf("BENCH: dyn_template iters=%u total_ms=%.2f ns_per_call=%.1f\n",
             iters, (double)dt / 1e6, (double)dt / iters);
   }

   tv->DestroyDescriptorUpdateTemplate(tv->device, tmpl, NULL);
   tv->DestroyDescriptorPool(tv->device, pool, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, layout, NULL);
   printf("PASS: dynamic-only update template\n");
}

static void
test_template_fast_paths_parity(const struct test_vk *tv)
{
   /* Create 2 sampled images + views, 2 regular samplers, 1 border-adjust
    * sampler (OPAQUE_BLACK), and 1 immutable sampler.
    */
   VkImage imgs[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
   VkDeviceMemory img_mems[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
   VkImageView views[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
   const VkFormat formats[2] = {
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R16G16B16A16_SFLOAT,
   };
   for (unsigned i = 0; i < 2; i++) {
      assert(tv->CreateImage(tv->device, &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = formats[i],
         .extent = { 32U + i * 16U, 32U, 1U },
         .mipLevels = 1U,
         .arrayLayers = 1U,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      }, NULL, &imgs[i]) == VK_SUCCESS);

      VkMemoryRequirements req;
      tv->GetImageMemoryRequirements(tv->device, imgs[i], &req);
      uint32_t midx = 0U;
      for (; midx < tv->mem_props.memoryTypeCount; midx++) {
         if (req.memoryTypeBits & (1U << midx))
            break;
      }
      assert(midx < tv->mem_props.memoryTypeCount);
      assert(tv->AllocateMemory(tv->device, &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = midx,
      }, NULL, &img_mems[i]) == VK_SUCCESS);
      assert(tv->BindImageMemory(tv->device, imgs[i], img_mems[i], 0U) == VK_SUCCESS);
      assert(tv->CreateImageView(tv->device, &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = imgs[i],
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = formats[i],
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
      }, NULL, &views[i]) == VK_SUCCESS);
   }

   VkSampler smp_a = VK_NULL_HANDLE, smp_b = VK_NULL_HANDLE;
   VkSampler smp_border = VK_NULL_HANDLE, smp_immut = VK_NULL_HANDLE;
   assert(tv->CreateSampler(tv->device, &(VkSamplerCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
   }, NULL, &smp_a) == VK_SUCCESS);
   assert(tv->CreateSampler(tv->device, &(VkSamplerCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
   }, NULL, &smp_b) == VK_SUCCESS);
   assert(tv->CreateSampler(tv->device, &(VkSamplerCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
   }, NULL, &smp_border) == VK_SUCCESS);
   assert(tv->CreateSampler(tv->device, &(VkSamplerCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
   }, NULL, &smp_immut) == VK_SUCCESS);

   const VkDescriptorSetLayoutBinding bindings[6] = {
      { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
      { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
      { 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
      { 3, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
      { 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
      { 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &smp_immut },
   };
   VkDescriptorSetLayout layout = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorSetLayout(tv->device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   }, NULL, &layout) == VK_SUCCESS);

   const VkDescriptorPoolSize psizes[5] = {
      { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4 },
      { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 },
      { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4 },
      { VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 2 },
      { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6 },
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorPool(tv->device, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2,
      .poolSizeCount = ARRAY_SIZE(psizes),
      .pPoolSizes = psizes,
   }, NULL, &pool) == VK_SUCCESS);

   VkDescriptorSet sets[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
   const VkDescriptorSetLayout layouts[2] = { layout, layout };
   assert(tv->AllocateDescriptorSets(tv->device, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 2,
      .pSetLayouts = layouts,
   }, sets) == VK_SUCCESS);

   struct pvr_descriptor_set *drv_tmpl = pvr_descriptor_set_from_handle(sets[0]);
   struct pvr_descriptor_set *drv_ref = pvr_descriptor_set_from_handle(sets[1]);
   assert(drv_tmpl->pool_mapping != NULL && drv_ref->pool_mapping != NULL);

   struct payload {
      VkDescriptorBufferInfo ubos[2];
      VkDescriptorBufferInfo ssbo;
      VkDescriptorImageInfo sampled[2];
      VkDescriptorImageInfo input_att;
      VkDescriptorImageInfo combined[2];
      VkDescriptorImageInfo combined_immut;
   };
   const VkDescriptorUpdateTemplateEntry entries[6] = {
      { 0, 0, 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, offsetof(struct payload, ubos), sizeof(VkDescriptorBufferInfo) },
      { 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, offsetof(struct payload, ssbo), sizeof(VkDescriptorBufferInfo) },
      { 2, 0, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, offsetof(struct payload, sampled), sizeof(VkDescriptorImageInfo) },
      { 3, 0, 1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, offsetof(struct payload, input_att), sizeof(VkDescriptorImageInfo) },
      { 4, 0, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, offsetof(struct payload, combined), sizeof(VkDescriptorImageInfo) },
      { 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, offsetof(struct payload, combined_immut), sizeof(VkDescriptorImageInfo) },
   };
   VkDescriptorUpdateTemplate tmpl = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorUpdateTemplate(tv->device, &(VkDescriptorUpdateTemplateCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = ARRAY_SIZE(entries),
      .pDescriptorUpdateEntries = entries,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = layout,
   }, NULL, &tmpl) == VK_SUCCESS);

   struct payload p = {
      .ubos = { { tv->buf, 0, 128 }, { tv->buf, 256, 64 } },
      .ssbo = { tv->buf, 512, 256 },
      .sampled = {
         { VK_NULL_HANDLE, views[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
         { VK_NULL_HANDLE, views[1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
      },
      .input_att = { VK_NULL_HANDLE, views[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
      .combined = {
         { smp_a, views[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
         { smp_b, views[1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
      },
      .combined_immut = { VK_NULL_HANDLE, views[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
   };

   const uint64_t gen0 = drv_tmpl->update_gen;
   tv->UpdateDescriptorSetWithTemplate(tv->device, sets[0], tmpl, &p);
   assert(drv_tmpl->update_gen == gen0 + 1U);

   const VkWriteDescriptorSet ref_writes[6] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[1], .dstBinding = 0, .descriptorCount = 2, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = p.ubos },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[1], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &p.ssbo },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[1], .dstBinding = 2, .descriptorCount = 2, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = p.sampled },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[1], .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, .pImageInfo = &p.input_att },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[1], .dstBinding = 4, .descriptorCount = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = p.combined },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[1], .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &p.combined_immut },
   };
   tv->UpdateDescriptorSets(tv->device, ARRAY_SIZE(ref_writes), ref_writes, 0, NULL);

   assert(memcmp(drv_tmpl->mapping, drv_ref->mapping, drv_tmpl->size) == 0);
   assert(memcmp(drv_tmpl->pool_mapping, drv_ref->pool_mapping, drv_tmpl->size) == 0);
   if (drv_tmpl->tex_state_size) {
      assert(memcmp(drv_tmpl->tex_state_mapping, drv_ref->tex_state_mapping,
                    drv_tmpl->tex_state_size) == 0);
   }
   assert(drv_tmpl->sampled_image_count == drv_ref->sampled_image_count);
   for (uint32_t s = 0; s < drv_tmpl->sampled_image_count; s++) {
      assert(drv_tmpl->sampled_image_addrs[s] == drv_ref->sampled_image_addrs[s]);
      assert(drv_tmpl->sampled_image_sizes[s] == drv_ref->sampled_image_sizes[s]);
   }

   /* Exact repeat must be a no-op (no update_gen bump). */
   tv->UpdateDescriptorSetWithTemplate(tv->device, sets[0], tmpl, &p);
   assert(drv_tmpl->update_gen == gen0 + 1U);

   /* Churn buffers, images, samplers, and immutable view format; verify parity. */
   p.ubos[0] = (VkDescriptorBufferInfo){ tv->buf, 64, 192 };
   p.sampled[0].imageView = views[1];
   p.sampled[1].imageView = views[0];
   p.input_att.imageView = views[1];
   p.combined[0] = (VkDescriptorImageInfo){ smp_b, views[1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   p.combined[1] = (VkDescriptorImageInfo){ smp_a, views[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   p.combined_immut.imageView = views[1];

   tv->UpdateDescriptorSetWithTemplate(tv->device, sets[0], tmpl, &p);
   assert(drv_tmpl->update_gen == gen0 + 2U);
   tv->UpdateDescriptorSets(tv->device, ARRAY_SIZE(ref_writes), ref_writes, 0, NULL);
   assert(memcmp(drv_tmpl->mapping, drv_ref->mapping, drv_tmpl->size) == 0);
   assert(memcmp(drv_tmpl->pool_mapping, drv_ref->pool_mapping, drv_tmpl->size) == 0);
   if (drv_tmpl->tex_state_size) {
      assert(memcmp(drv_tmpl->tex_state_mapping, drv_ref->tex_state_mapping,
                    drv_tmpl->tex_state_size) == 0);
   }
   for (uint32_t s = 0; s < drv_tmpl->sampled_image_count; s++) {
      assert(drv_tmpl->sampled_image_addrs[s] == drv_ref->sampled_image_addrs[s]);
      assert(drv_tmpl->sampled_image_sizes[s] == drv_ref->sampled_image_sizes[s]);
   }

   /* Per-element fallback parity: NULL buffer, NULL imageView, border-adjust sampler. */
   p.ssbo = (VkDescriptorBufferInfo){ VK_NULL_HANDLE, 0, VK_WHOLE_SIZE };
   p.sampled[1].imageView = VK_NULL_HANDLE;
   p.combined[0] = (VkDescriptorImageInfo){ smp_border, views[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
   tv->UpdateDescriptorSetWithTemplate(tv->device, sets[0], tmpl, &p);
   assert(drv_tmpl->update_gen == gen0 + 3U);
   tv->UpdateDescriptorSets(tv->device, ARRAY_SIZE(ref_writes), ref_writes, 0, NULL);
   assert(memcmp(drv_tmpl->mapping, drv_ref->mapping, drv_tmpl->size) == 0);
   assert(memcmp(drv_tmpl->pool_mapping, drv_ref->pool_mapping, drv_tmpl->size) == 0);
   if (drv_tmpl->tex_state_size) {
      assert(memcmp(drv_tmpl->tex_state_mapping, drv_ref->tex_state_mapping,
                    drv_tmpl->tex_state_size) == 0);
   }
   for (uint32_t s = 0; s < drv_tmpl->sampled_image_count; s++) {
      assert(drv_tmpl->sampled_image_addrs[s] == drv_ref->sampled_image_addrs[s]);
      assert(drv_tmpl->sampled_image_sizes[s] == drv_ref->sampled_image_sizes[s]);
   }

   /* Also verify UAB (pool_mapping == NULL) template parity + no-op stability. */
   const VkDescriptorSetLayoutBinding uab_bindings[3] = {
      { 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
      { 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
      { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
   };
   const VkDescriptorBindingFlags uab_flags[3] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
   };
   VkDescriptorSetLayout uab_layout = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorSetLayout(tv->device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &(VkDescriptorSetLayoutBindingFlagsCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 3, .pBindingFlags = uab_flags,
      },
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      .bindingCount = 3, .pBindings = uab_bindings,
   }, NULL, &uab_layout) == VK_SUCCESS);
   const VkDescriptorPoolSize uab_ps[3] = {
      { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 },
      { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1 },
      { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 },
   };
   VkDescriptorPool uab_pool = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorPool(tv->device, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
      .maxSets = 1, .poolSizeCount = 3, .pPoolSizes = uab_ps,
   }, NULL, &uab_pool) == VK_SUCCESS);
   VkDescriptorSet uab_set = VK_NULL_HANDLE;
   assert(tv->AllocateDescriptorSets(tv->device, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = uab_pool, .descriptorSetCount = 1, .pSetLayouts = &uab_layout,
   }, &uab_set) == VK_SUCCESS);
   struct pvr_descriptor_set *drv_uab = pvr_descriptor_set_from_handle(uab_set);
   assert(drv_uab->pool_mapping == NULL);

   struct uab_payload {
      VkDescriptorBufferInfo ubo;
      VkDescriptorImageInfo img;
      VkDescriptorImageInfo comb;
   } up = {
      .ubo = { tv->buf, 0, 128 },
      .img = { VK_NULL_HANDLE, views[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
      .comb = { smp_a, views[1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
   };
   const VkDescriptorUpdateTemplateEntry uab_entries[3] = {
      { 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, offsetof(struct uab_payload, ubo), sizeof(VkDescriptorBufferInfo) },
      { 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, offsetof(struct uab_payload, img), sizeof(VkDescriptorImageInfo) },
      { 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, offsetof(struct uab_payload, comb), sizeof(VkDescriptorImageInfo) },
   };
   VkDescriptorUpdateTemplate uab_tmpl = VK_NULL_HANDLE;
   assert(tv->CreateDescriptorUpdateTemplate(tv->device, &(VkDescriptorUpdateTemplateCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 3,
      .pDescriptorUpdateEntries = uab_entries,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = uab_layout,
   }, NULL, &uab_tmpl) == VK_SUCCESS);

   const uint64_t ugen0 = drv_uab->update_gen;
   tv->UpdateDescriptorSetWithTemplate(tv->device, uab_set, uab_tmpl, &up);
   assert(drv_uab->update_gen == ugen0 + 1U);
   tv->UpdateDescriptorSetWithTemplate(tv->device, uab_set, uab_tmpl, &up);
   assert(drv_uab->update_gen == ugen0 + 1U);

   tv->DestroyDescriptorUpdateTemplate(tv->device, uab_tmpl, NULL);
   tv->DestroyDescriptorPool(tv->device, uab_pool, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, uab_layout, NULL);

   tv->DestroyDescriptorUpdateTemplate(tv->device, tmpl, NULL);
   tv->DestroyDescriptorPool(tv->device, pool, NULL);
   tv->DestroyDescriptorSetLayout(tv->device, layout, NULL);
   tv->DestroySampler(tv->device, smp_immut, NULL);
   tv->DestroySampler(tv->device, smp_border, NULL);
   tv->DestroySampler(tv->device, smp_b, NULL);
   tv->DestroySampler(tv->device, smp_a, NULL);
   for (unsigned i = 0; i < 2; i++) {
      tv->DestroyImageView(tv->device, views[i], NULL);
      tv->DestroyImage(tv->device, imgs[i], NULL);
      tv->FreeMemory(tv->device, img_mems[i], NULL);
   }
   printf("PASS: template fast paths parity (UBO/SSBO/sampled/IA/combined/immut/fallbacks/UAB)\n");
}

static void
bench_contiguous_writes(const struct test_vk *tv)
{
   const VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   const uint32_t sizes[2] = { 16, 64 };
   const uint32_t iters = 20000;

   for (unsigned si = 0; si < 2; si++) {
      const uint32_t n = sizes[si];
      const VkDescriptorSetLayoutBinding b = {
         0, type, n, VK_SHADER_STAGE_COMPUTE_BIT, NULL,
      };
      VkDescriptorSetLayout layout;
      assert(tv->CreateDescriptorSetLayout(tv->device,
         &(VkDescriptorSetLayoutCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1, .pBindings = &b,
         }, NULL, &layout) == VK_SUCCESS);

      VkDescriptorPoolSize ps = { type, n };
      VkDescriptorPool pool;
      assert(tv->CreateDescriptorPool(tv->device,
         &(VkDescriptorPoolCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps,
         }, NULL, &pool) == VK_SUCCESS);

      VkDescriptorSet set;
      assert(tv->AllocateDescriptorSets(tv->device,
         &(VkDescriptorSetAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
         }, &set) == VK_SUCCESS);

      VkDescriptorBufferInfo infos[64];
      for (uint32_t i = 0; i < n; i++)
         infos[i] = (VkDescriptorBufferInfo){ tv->buf, i * 64, 64 };
      const VkWriteDescriptorSet w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set, .descriptorCount = n,
         .descriptorType = type, .pBufferInfo = infos,
      };

      /* Warmup */
      for (uint32_t i = 0; i < 200; i++)
         tv->UpdateDescriptorSets(tv->device, 1, &w, 0, NULL);

      const uint64_t t0 = now_ns();
      for (uint32_t i = 0; i < iters; i++)
         tv->UpdateDescriptorSets(tv->device, 1, &w, 0, NULL);
      const uint64_t dt = now_ns() - t0;
      printf("BENCH: write_%u iters=%u total_ms=%.2f ns_per_call=%.1f\n",
             n, iters, (double)dt / 1e6, (double)dt / iters);

      tv->DestroyDescriptorPool(tv->device, pool, NULL);
      tv->DestroyDescriptorSetLayout(tv->device, layout, NULL);
   }
}

int
main(void)
{
   void *lib = dlopen("libvulkan.so.1", RTLD_NOW);
   if (!lib)
      lib = dlopen("libvulkan.so", RTLD_NOW);
   assert(lib != NULL);

   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);

   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(NULL, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3,
      },
   }, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pd_count = 1;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   assert(p_vkEnumeratePhysicalDevices(instance, &pd_count, &pdev) == VK_SUCCESS);
   assert(pd_count == 1);

   const float prio = 1.0f;
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &prio,
      },
   }, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkDestroyDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkUpdateDescriptorSets);
   LOAD_DEV(vkCreateDescriptorUpdateTemplate);
   LOAD_DEV(vkDestroyDescriptorUpdateTemplate);
   LOAD_DEV(vkUpdateDescriptorSetWithTemplate);
   LOAD_DEV(vkCreateSampler);
   LOAD_DEV(vkDestroySampler);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);

   VkBuffer buf = VK_NULL_HANDLE;
   assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 16384,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
   }, NULL, &buf) == VK_SUCCESS);

   VkMemoryRequirements req;
   p_vkGetBufferMemoryRequirements(device, buf, &req);
   VkPhysicalDeviceMemoryProperties mp;
   p_vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t mem_idx = 0;
   for (; mem_idx < mp.memoryTypeCount; mem_idx++) {
      if ((req.memoryTypeBits & (1U << mem_idx)) &&
          (mp.memoryTypes[mem_idx].propertyFlags &
           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         break;
   }
   assert(mem_idx < mp.memoryTypeCount);

   VkDeviceMemory mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size, .memoryTypeIndex = mem_idx,
   }, NULL, &mem) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, buf, mem, 0) == VK_SUCCESS);

   const struct test_vk tv = {
      .device = device,
      .buf = buf,
      .mem = mem,
      .CreateDescriptorSetLayout = p_vkCreateDescriptorSetLayout,
      .DestroyDescriptorSetLayout = p_vkDestroyDescriptorSetLayout,
      .CreateDescriptorPool = p_vkCreateDescriptorPool,
      .DestroyDescriptorPool = p_vkDestroyDescriptorPool,
      .AllocateDescriptorSets = p_vkAllocateDescriptorSets,
      .UpdateDescriptorSets = p_vkUpdateDescriptorSets,
      .CreateDescriptorUpdateTemplate = p_vkCreateDescriptorUpdateTemplate,
      .DestroyDescriptorUpdateTemplate = p_vkDestroyDescriptorUpdateTemplate,
      .UpdateDescriptorSetWithTemplate = p_vkUpdateDescriptorSetWithTemplate,
      .CreateSampler = p_vkCreateSampler,
      .DestroySampler = p_vkDestroySampler,
      .CreateImage = p_vkCreateImage,
      .DestroyImage = p_vkDestroyImage,
      .GetImageMemoryRequirements = p_vkGetImageMemoryRequirements,
      .BindImageMemory = p_vkBindImageMemory,
      .CreateImageView = p_vkCreateImageView,
      .DestroyImageView = p_vkDestroyImageView,
      .AllocateMemory = p_vkAllocateMemory,
      .FreeMemory = p_vkFreeMemory,
      .mem_props = mp,
   };

   test_write_contiguous_runs(&tv);
   test_write_rollover_and_early_exit(&tv);
   test_copy_runs_self_and_rollover(&tv);
   test_template_runs_mixed_and_inline(&tv);
   test_template_early_break(&tv);
   test_immutable_samplers_batched(&tv);
   test_pool_mapping_null_fast_path(&tv);
   test_compact_fbcdc_slot_offsets_and_refs(&tv);
   test_dynamic_only_template(&tv);
   test_template_fast_paths_parity(&tv);
   if (getenv("PVR_DESC_PUBLISH_BENCH"))
      bench_contiguous_writes(&tv);

   p_vkDestroyBuffer(device, buf, NULL);
   p_vkFreeMemory(device, mem, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(lib);
   return 0;
}
