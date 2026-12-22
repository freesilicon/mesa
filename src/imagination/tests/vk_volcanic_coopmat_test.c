/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file vk_volcanic_coopmat_test.c
 *
 * \brief Checks how VK_KHR_cooperative_matrix is exposed under the DRM shim.
 *
 * usage: vk_volcanic_coopmat_test KSIZE...
 *
 * where the KSIZEs are those of the supported configurations. The extension must
 * not be exposed if there are none.
 */

#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "vk_volcanic_coopmat_f16_spv.h"
#include "vk_volcanic_coopmat_s8_spv.h"
#include "vk_volcanic_coopmat_u8_spv.h"

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))

#define check(cond, ...)                                                      \
   do {                                                                       \
      if (!(cond)) {                                                          \
         fprintf(stderr, "FAIL: %s:%d: ", __FILE__, __LINE__);                \
         fprintf(stderr, __VA_ARGS__);                                        \
         fprintf(stderr, "\n");                                               \
         exit(1);                                                             \
      }                                                                       \
   } while (0)

#define check_vk(expr)                                                        \
   do {                                                                       \
      VkResult result_ = (expr);                                              \
      check(result_ == VK_SUCCESS, "%s returned %d", #expr, result_);         \
   } while (0)

static PFN_vkGetInstanceProcAddr get_instance_proc;

#define INSTANCE_PROC(instance, name)                                         \
   PFN_##name name = (PFN_##name)get_instance_proc(instance, #name)
#define DEVICE_PROC(name)                                                     \
   PFN_##name name = (PFN_##name)vkGetDeviceProcAddr(device, #name)

static const struct {
   VkComponentTypeKHR operand, result;
} types[] = {
   { VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR },
   { VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR },
   { VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT32_KHR },
};
static const uint32_t m_sizes[] = { 16, 64 };

#define MAX_K_SIZES 2
#define MAX_CONFIGS (ARRAY_SIZE(types) * ARRAY_SIZE(m_sizes) * MAX_K_SIZES)

static uint32_t k_sizes[MAX_K_SIZES];
static uint32_t num_k_sizes;

static void test_properties(VkInstance instance, VkPhysicalDevice pdev)
{
   INSTANCE_PROC(instance, vkGetPhysicalDeviceProperties2);
   INSTANCE_PROC(instance, vkGetPhysicalDeviceFeatures2);
   INSTANCE_PROC(instance, vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);

   VkPhysicalDeviceCooperativeMatrixFeaturesKHR features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
      .cooperativeMatrixRobustBufferAccess = VK_TRUE,
   };
   VkPhysicalDeviceFeatures2 features2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &features,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &features2);
   check(features.cooperativeMatrix, "cooperativeMatrix");
   check(!features.cooperativeMatrixRobustBufferAccess,
         "cooperativeMatrixRobustBufferAccess");

   VkPhysicalDeviceSubgroupProperties subgroup = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
   };
   VkPhysicalDeviceCooperativeMatrixPropertiesKHR props = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
      .pNext = &subgroup,
   };
   VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &props,
   };
   vkGetPhysicalDeviceProperties2(pdev, &props2);
   check(props.cooperativeMatrixSupportedStages == VK_SHADER_STAGE_COMPUTE_BIT,
         "stages 0x%x", props.cooperativeMatrixSupportedStages);
   check(subgroup.subgroupSize == 128, "subgroupSize %u", subgroup.subgroupSize);

   const uint32_t num_configs =
      ARRAY_SIZE(types) * ARRAY_SIZE(m_sizes) * num_k_sizes;
   uint32_t count = 0;
   check_vk(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pdev, &count, NULL));
   check(count == num_configs, "%u configurations", count);

   VkCooperativeMatrixPropertiesKHR configs[MAX_CONFIGS + 1];
   for (unsigned i = 0; i < ARRAY_SIZE(configs); ++i) {
      configs[i] = (VkCooperativeMatrixPropertiesKHR){
         .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
         .saturatingAccumulation = VK_TRUE,
      };
   }

   count = num_configs - 1;
   check(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(
            pdev, &count, configs) == VK_INCOMPLETE &&
            count == num_configs - 1,
         "short arrays must return VK_INCOMPLETE");

   count = ARRAY_SIZE(configs);
   check_vk(
      vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pdev, &count, configs));
   check(count == num_configs, "%u configurations", count);
   for (unsigned i = 0; i < count; ++i) {
      const VkCooperativeMatrixPropertiesKHR *c = &configs[i];
      check(c->sType == VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
            "sType was overwritten");
      const uint32_t k = k_sizes[i % num_k_sizes];
      const uint32_t m = m_sizes[i / num_k_sizes % ARRAY_SIZE(m_sizes)];
      const unsigned t = i / num_k_sizes / ARRAY_SIZE(m_sizes);
      check(c->MSize == m && c->KSize == k && c->NSize == 16,
            "configuration %u is %ux%ux%u", i, c->MSize, c->KSize, c->NSize);
      check(c->AType == types[t].operand && c->BType == types[t].operand &&
               c->CType == types[t].result && c->ResultType == types[t].result,
            "configuration %u has the wrong types", i);
      check(!c->saturatingAccumulation && c->scope == VK_SCOPE_SUBGROUP_KHR,
            "configuration %u saturates or has the wrong scope", i);
      /* Every matrix has to split evenly. */
      check(c->MSize * c->KSize % subgroup.subgroupSize == 0 &&
               c->KSize * c->NSize % subgroup.subgroupSize == 0 &&
               c->MSize * c->NSize % subgroup.subgroupSize == 0,
            "configuration %u doesn't fit the subgroup", i);
   }
}

static void test_pipelines(VkInstance instance, VkPhysicalDevice pdev)
{
   INSTANCE_PROC(instance, vkCreateDevice);
   INSTANCE_PROC(instance, vkGetDeviceProcAddr);

   const VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopmat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
      .cooperativeMatrix = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = (void *)&coopmat,
      .subgroupSizeControl = VK_TRUE,
      .computeFullSubgroups = VK_TRUE,
      .maintenance4 = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &vk13,
      .storageBuffer8BitAccess = VK_TRUE,
      .shaderFloat16 = VK_TRUE,
      .shaderInt8 = VK_TRUE,
      .vulkanMemoryModel = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features vk11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &vk12,
      .storageBuffer16BitAccess = VK_TRUE,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const char *const extension = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &vk11,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = &extension,
   };
   VkDevice device;
   check_vk(vkCreateDevice(pdev, &device_info, NULL, &device));

   DEVICE_PROC(vkCreateDescriptorSetLayout);
   DEVICE_PROC(vkCreatePipelineLayout);
   DEVICE_PROC(vkCreateShaderModule);
   DEVICE_PROC(vkCreateComputePipelines);
   DEVICE_PROC(vkDestroyPipeline);
   DEVICE_PROC(vkDestroyShaderModule);
   DEVICE_PROC(vkDestroyPipelineLayout);
   DEVICE_PROC(vkDestroyDescriptorSetLayout);
   DEVICE_PROC(vkDestroyDevice);

   VkDescriptorSetLayoutBinding bindings[3];
   for (unsigned i = 0; i < ARRAY_SIZE(bindings); ++i) {
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
   }
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   VkDescriptorSetLayout set_layout;
   check_vk(vkCreateDescriptorSetLayout(device, &set_layout_info, NULL,
                                        &set_layout));

   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = 16,
   };
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push_range,
   };
   VkPipelineLayout layout;
   check_vk(vkCreatePipelineLayout(device, &layout_info, NULL, &layout));

   const struct {
      const uint32_t *code;
      size_t size;
   } shaders[] = {
      { (const uint32_t *)vk_volcanic_coopmat_f16_spv,
        sizeof(vk_volcanic_coopmat_f16_spv) },
      { (const uint32_t *)vk_volcanic_coopmat_s8_spv,
        sizeof(vk_volcanic_coopmat_s8_spv) },
      { (const uint32_t *)vk_volcanic_coopmat_u8_spv,
        sizeof(vk_volcanic_coopmat_u8_spv) },
   };
   /* 0 leaves the subgroup size up to the implementation. */
   static const uint32_t subgroup_sizes[] = { 0, 32, 64, 128 };

   for (unsigned s = 0; s < ARRAY_SIZE(shaders); ++s) {
      const VkShaderModuleCreateInfo module_info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = shaders[s].size,
         .pCode = shaders[s].code,
      };
      VkShaderModule module;
      check_vk(vkCreateShaderModule(device, &module_info, NULL, &module));

      for (unsigned i = 0;
           i < ARRAY_SIZE(m_sizes) * num_k_sizes * ARRAY_SIZE(subgroup_sizes);
           ++i) {
         const uint32_t subgroup_size =
            subgroup_sizes[i % ARRAY_SIZE(subgroup_sizes)];
         const unsigned shape = i / ARRAY_SIZE(subgroup_sizes);
         const uint32_t constants[] = {
            m_sizes[shape / num_k_sizes],
            k_sizes[shape % num_k_sizes],
         };
         const VkSpecializationMapEntry entries[] = {
            { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
            { .constantID = 1, .offset = 4, .size = sizeof(uint32_t) },
         };
         const VkSpecializationInfo spec = {
            .mapEntryCount = ARRAY_SIZE(entries),
            .pMapEntries = entries,
            .dataSize = sizeof(constants),
            .pData = constants,
         };
         const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size = {
            .sType =
               VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            .requiredSubgroupSize = subgroup_size,
         };
         const VkComputePipelineCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .pNext = subgroup_size ? &size : NULL,
               .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
               .stage = VK_SHADER_STAGE_COMPUTE_BIT,
               .module = module,
               .pName = "main",
               .pSpecializationInfo = &spec,
            },
            .layout = layout,
         };
         VkPipeline pipeline;
         check_vk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info,
                                           NULL, &pipeline));
         vkDestroyPipeline(device, pipeline, NULL);
      }
      vkDestroyShaderModule(device, module, NULL);
   }

   vkDestroyPipelineLayout(device, layout, NULL);
   vkDestroyDescriptorSetLayout(device, set_layout, NULL);
   vkDestroyDevice(device, NULL);
}

int main(int argc, char **argv)
{
   check(argc <= 1 + MAX_K_SIZES, "usage: %s KSIZE...", argv[0]);
   for (int i = 1; i < argc; ++i)
      k_sizes[num_k_sizes++] = strtoul(argv[i], NULL, 10);
   const bool want = num_k_sizes != 0;

   void *lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   check(lib, "%s", dlerror());
   get_instance_proc =
      (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
   check(get_instance_proc, "vkGetInstanceProcAddr");

   INSTANCE_PROC(NULL, vkCreateInstance);
   const VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };
   VkInstance instance;
   check_vk(vkCreateInstance(&instance_info, NULL, &instance));

   INSTANCE_PROC(instance, vkEnumeratePhysicalDevices);
   INSTANCE_PROC(instance, vkEnumerateDeviceExtensionProperties);
   INSTANCE_PROC(instance, vkDestroyInstance);

   uint32_t count = 1;
   VkPhysicalDevice pdev;
   check_vk(vkEnumeratePhysicalDevices(instance, &count, &pdev));
   check(count == 1, "no device");

   check_vk(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, NULL));
   VkExtensionProperties *exts = calloc(count, sizeof(*exts));
   check_vk(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, exts));
   bool found = false;
   for (uint32_t i = 0; i < count; ++i) {
      found |= !strcmp(exts[i].extensionName,
                       VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
   }
   free(exts);
   check(found == want, "extension is%s exposed", found ? "" : " not");

   if (want) {
      test_properties(instance, pdev);
      test_pipelines(instance, pdev);
   }

   vkDestroyInstance(instance, NULL);
   printf("PASS: vk_volcanic_coopmat, %u KSizes\n", num_k_sizes);
   return 0;
}
