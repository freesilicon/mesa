/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pvr_volcanic_missing_binding_test.c
 *
 * \brief Creates pipelines whose layout lacks a binding that a shader uses.
 *
 * This is invalid usage, but it used to write past the end of the compiler's
 * binding array. Creation randomly passed, failed or crashed.
 */

#undef NDEBUG
#include <assert.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <vulkan/vulkan.h>

#include "pvr_volcanic_missing_binding_comp_spv.h"
#include "pvr_volcanic_missing_binding_frag_spv.h"
#include "pvr_volcanic_missing_binding_vert_spv.h"

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))

/* The compute and vertex shaders use binding 12, the fragment shader 13. */
static const struct {
   const char *name;
   uint32_t binding_count;
   VkShaderStageFlags stages;
   bool compute_ok, graphics_ok;
} cases[] = {
   { "all bindings", 14, VK_SHADER_STAGE_ALL, true, true },
   { "no fragment binding", 13, VK_SHADER_STAGE_ALL, true, false },
   { "no table binding", 12, VK_SHADER_STAGE_ALL, false, false },
   { "one binding", 1, VK_SHADER_STAGE_ALL, false, false },
   { "no bindings", 0, VK_SHADER_STAGE_ALL, false, false },
   { "only compute stage", 14, VK_SHADER_STAGE_COMPUTE_BIT, true, false },
   { "only vertex stage", 14, VK_SHADER_STAGE_VERTEX_BIT, false, false },
};

static bool check_result(const char *name, const char *type, VkResult result,
                         VkPipeline pipeline, bool ok)
{
   const bool pass = result == (ok ? VK_SUCCESS : VK_ERROR_INITIALIZATION_FAILED) &&
                     (pipeline != VK_NULL_HANDLE) == ok;
   printf("%s: %s, %s (%d)\n", pass ? "PASS" : "FAIL", name, type, result);
   return pass;
}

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
      .pNext = &(VkPhysicalDeviceVulkan13Features){
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
         .pNext = &(VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT){
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
            .graphicsPipelineLibrary = VK_TRUE,
         },
         .dynamicRendering = VK_TRUE,
      },
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1,
         .pQueuePriorities = &(float){ 1.0f },
      },
      .enabledExtensionCount = 2,
      .ppEnabledExtensionNames = (const char *[]){
         VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
         VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME,
      },
   }, NULL, &device) == VK_SUCCESS);

#define DEVICE_PROC(name)                                                     \
   PFN_##name name = (PFN_##name)vkGetDeviceProcAddr(device, #name);          \
   assert(name)
   DEVICE_PROC(vkCreateComputePipelines);
   DEVICE_PROC(vkCreateDescriptorSetLayout);
   DEVICE_PROC(vkCreateGraphicsPipelines);
   DEVICE_PROC(vkCreatePipelineLayout);
   DEVICE_PROC(vkCreateShaderModule);
   DEVICE_PROC(vkDestroyDescriptorSetLayout);
   DEVICE_PROC(vkDestroyDevice);
   DEVICE_PROC(vkDestroyPipeline);
   DEVICE_PROC(vkDestroyPipelineLayout);
   DEVICE_PROC(vkDestroyShaderModule);

   enum { COMP, VERT, FRAG, STAGES };
   const struct {
      VkShaderStageFlagBits stage;
      const uint32_t *code;
      size_t size;
   } shaders[STAGES] = {
      [COMP] = { VK_SHADER_STAGE_COMPUTE_BIT, pvr_volcanic_missing_binding_comp_spv,
                 sizeof(pvr_volcanic_missing_binding_comp_spv) },
      [VERT] = { VK_SHADER_STAGE_VERTEX_BIT, pvr_volcanic_missing_binding_vert_spv,
                 sizeof(pvr_volcanic_missing_binding_vert_spv) },
      [FRAG] = { VK_SHADER_STAGE_FRAGMENT_BIT, pvr_volcanic_missing_binding_frag_spv,
                 sizeof(pvr_volcanic_missing_binding_frag_spv) },
   };
   VkPipelineShaderStageCreateInfo stages[STAGES];
   for (unsigned i = 0; i < STAGES; i++) {
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = shaders[i].stage,
         .pName = "main",
      };
      assert(vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = shaders[i].size,
         .pCode = shaders[i].code,
      }, NULL, &stages[i].module) == VK_SUCCESS);
   }

   bool pass = true;
   for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
      VkDescriptorSetLayoutBinding bindings[14];
      for (unsigned i = 0; i < ARRAY_SIZE(bindings); i++) {
         bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = i == 13 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                      : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = cases[c].stages,
         };
      }

      for (unsigned type = 0; type < 3; type++) {
         static const char *const names[] = { "compute", "graphics", "library" };
         const bool compute = type == 0, library = type == 2;
         const bool ok = compute ? cases[c].compute_ok : cases[c].graphics_ok;
         bindings[12].descriptorType = compute ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                               : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;

         VkDescriptorSetLayout set_layout;
         assert(vkCreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = cases[c].binding_count,
            .pBindings = bindings,
         }, NULL, &set_layout) == VK_SUCCESS);
         VkPipelineLayout layout;
         assert(vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &set_layout,
         }, NULL, &layout) == VK_SUCCESS);

         VkPipeline pipeline = VK_NULL_HANDLE;
         VkResult result;
         if (compute) {
            result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1,
               &(VkComputePipelineCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                  .stage = stages[COMP],
                  .layout = layout,
               }, NULL, &pipeline);
         } else {
            const VkGraphicsPipelineLibraryCreateInfoEXT library_info = {
               .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
               .flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT |
                        VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT |
                        VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT |
                        VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
            };
            const VkPipelineRenderingCreateInfo rendering = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
               .pNext = library ? &library_info : NULL,
               .colorAttachmentCount = 1,
               .pColorAttachmentFormats = &(VkFormat){ VK_FORMAT_R8G8B8A8_UNORM },
            };
            result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1,
               &(VkGraphicsPipelineCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                  .pNext = &rendering,
                  .flags = library ? VK_PIPELINE_CREATE_LIBRARY_BIT_KHR : 0,
                  .stageCount = 2,
                  .pStages = &stages[VERT],
                  .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
                     .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                  },
                  .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
                     .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                     .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                  },
                  .pViewportState = &(VkPipelineViewportStateCreateInfo){
                     .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                     .viewportCount = 1,
                     .pViewports = &(VkViewport){ 0, 0, 64, 64, 0, 1 },
                     .scissorCount = 1,
                     .pScissors = &(VkRect2D){ { 0, 0 }, { 64, 64 } },
                  },
                  .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
                     .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                     .lineWidth = 1,
                  },
                  .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
                     .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                     .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
                  },
                  .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
                     .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                     .attachmentCount = 1,
                     .pAttachments = &(VkPipelineColorBlendAttachmentState){
                        .colorWriteMask = 0xf,
                     },
                  },
                  .layout = layout,
               }, NULL, &pipeline);
         }
         pass &= check_result(cases[c].name, names[type], result, pipeline, ok);

         vkDestroyPipeline(device, pipeline, NULL);
         vkDestroyPipelineLayout(device, layout, NULL);
         vkDestroyDescriptorSetLayout(device, set_layout, NULL);
      }
   }

   for (unsigned i = 0; i < STAGES; i++)
      vkDestroyShaderModule(device, stages[i].module, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   dlclose(lib);
   return pass ? 0 : 1;
}
