/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pvr_volcanic_ra_test.c
 *
 * \brief Compiles shaders that used to get registers which can't be encoded.
 *
 * The encoder rejects such instructions, so creating the pipeline is enough.
 */

#undef NDEBUG
#include <assert.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <vulkan/vulkan.h>

#include "pvr_volcanic_ra_store_spv.h"
#include "pvr_volcanic_ra_unpack_spv.h"

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))

static const struct {
   const char *name;
   const uint32_t *code;
   size_t size;
} shaders[] = {
   /* Unpacks both halves of a two dword load. The conversion's four
    * destinations must not overlap the half that it reads.
    */
   { "unpack", pvr_volcanic_ra_unpack_spv, sizeof(pvr_volcanic_ra_unpack_spv) },
   /* Stores a constant while spilling. Store data must be in a register. */
   { "store", pvr_volcanic_ra_store_spv, sizeof(pvr_volcanic_ra_store_spv) },
};

int main(void)
{
   void *lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(lib);
   PFN_vkGetInstanceProcAddr get_proc =
      (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
   assert(get_proc);

#define INSTANCE_PROC(name)                                                   \
   PFN_##name name = (PFN_##name)get_proc(instance, #name);                   \
   assert(name)

   VkInstance instance = VK_NULL_HANDLE;
   INSTANCE_PROC(vkCreateInstance);
   assert(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3,
      },
   }, NULL, &instance) == VK_SUCCESS);

   INSTANCE_PROC(vkCreateDevice);
   INSTANCE_PROC(vkDestroyInstance);
   INSTANCE_PROC(vkEnumeratePhysicalDevices);
   INSTANCE_PROC(vkGetDeviceProcAddr);

   uint32_t count = 1;
   VkPhysicalDevice pdev;
   assert(vkEnumeratePhysicalDevices(instance, &count, &pdev) == VK_SUCCESS);
   assert(count == 1);

   VkDevice device;
   assert(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan12Features){
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
         .bufferDeviceAddress = VK_TRUE,
      },
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1,
         .pQueuePriorities = &(float){ 1.0f },
      },
   }, NULL, &device) == VK_SUCCESS);

#define DEVICE_PROC(name)                                                     \
   PFN_##name name = (PFN_##name)vkGetDeviceProcAddr(device, #name);          \
   assert(name)
   DEVICE_PROC(vkCreateComputePipelines);
   DEVICE_PROC(vkCreateDescriptorSetLayout);
   DEVICE_PROC(vkCreatePipelineLayout);
   DEVICE_PROC(vkCreateShaderModule);
   DEVICE_PROC(vkDestroyDescriptorSetLayout);
   DEVICE_PROC(vkDestroyDevice);
   DEVICE_PROC(vkDestroyPipeline);
   DEVICE_PROC(vkDestroyPipelineLayout);
   DEVICE_PROC(vkDestroyShaderModule);

   VkDescriptorSetLayoutBinding bindings[2];
   for (unsigned i = 0; i < ARRAY_SIZE(bindings); i++) {
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
   }
   VkDescriptorSetLayout set_layout;
   assert(vkCreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   }, NULL, &set_layout) == VK_SUCCESS);
   VkPipelineLayout layout;
   assert(vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .size = 3 * sizeof(VkDeviceAddress),
      },
   }, NULL, &layout) == VK_SUCCESS);

   bool pass = true;
   for (unsigned i = 0; i < ARRAY_SIZE(shaders); i++) {
      VkShaderModule module;
      assert(vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = shaders[i].size,
         .pCode = shaders[i].code,
      }, NULL, &module) == VK_SUCCESS);

      VkPipeline pipeline = VK_NULL_HANDLE;
      VkResult result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1,
         &(VkComputePipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .stage = VK_SHADER_STAGE_COMPUTE_BIT,
               .module = module,
               .pName = "main",
            },
            .layout = layout,
         }, NULL, &pipeline);
      printf("%s: %s (%d)\n", result == VK_SUCCESS ? "PASS" : "FAIL",
             shaders[i].name, result);
      pass &= result == VK_SUCCESS;

      vkDestroyPipeline(device, pipeline, NULL);
      vkDestroyShaderModule(device, module, NULL);
   }

   vkDestroyPipelineLayout(device, layout, NULL);
   vkDestroyDescriptorSetLayout(device, set_layout, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   dlclose(lib);
   return pass ? 0 : 1;
}
