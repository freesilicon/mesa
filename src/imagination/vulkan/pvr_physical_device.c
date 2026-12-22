/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on v3dv driver which is:
 * Copyright © 2019 Raspberry Pi
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_physical_device.h"

#include <sys/sysmacros.h>

#include "git_sha1.h"

#include "util/disk_cache.h"
#include "util/ralloc.h"
#include "util/os_misc.h"

#include "vk_util.h"
#include "vk_log.h"

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"
#include "hwdef/volcanic_hw_defs.h"

#include "pco/pco.h"
#include "pco_uscgen_programs.h"

#include "pvr_device.h"
#include "pvr_dump_info.h"
#include "pvr_entrypoints.h"
#include "pvr_instance.h"
#include "pvr_macros.h"
#include "pvr_winsys.h"
#include "pvr_wsi.h"

#define VK_VENDOR_ID_IMAGINATION 0x1010

void pvr_physical_device_dump_info(const struct pvr_physical_device *pdevice,
                                   char *const *comp_display,
                                   char *const *comp_render)
{
   drmVersionPtr version_display = NULL, version_render;
   struct pvr_device_dump_info info = { 0 };

   if (pdevice->ws->display_fd >= 0)
      version_display = drmGetVersion(pdevice->ws->display_fd);

   version_render = drmGetVersion(pdevice->ws->render_fd);
   if (!version_render) {
      drmFreeVersion(version_display);
      return;
   }

   info.device_info = &pdevice->dev_info;
   info.device_runtime_info = &pdevice->dev_runtime_info;
   if (version_display) {
      info.drm_display.patchlevel = version_display->version_patchlevel;
      info.drm_display.major = version_display->version_major;
      info.drm_display.minor = version_display->version_minor;
      info.drm_display.name = version_display->name;
      info.drm_display.date = version_display->date;
      info.drm_display.comp = comp_display;
   }
   info.drm_render.patchlevel = version_render->version_patchlevel;
   info.drm_render.major = version_render->version_major;
   info.drm_render.minor = version_render->version_minor;
   info.drm_render.name = version_render->name;
   info.drm_render.date = version_render->date;
   info.drm_render.comp = comp_render;

   pvr_dump_physical_device_info(&info);

   drmFreeVersion(version_display);
   drmFreeVersion(version_render);
}

void pvr_physical_device_destroy(struct vk_physical_device *vk_pdevice)
{
   struct pvr_physical_device *pdevice =
      container_of(vk_pdevice, struct pvr_physical_device, vk);

   /* Be careful here. The device might not have been initialized. This can
    * happen since initialization is done in vkEnumeratePhysicalDevices() but
    * finish is done in vkDestroyInstance(). Make sure that you check for NULL
    * before freeing or that the freeing functions accept NULL pointers.
    */

   ralloc_free(pdevice->pco_ctx);

   pvr_wsi_finish(pdevice);

   pvr_physical_device_free_pipeline_cache(pdevice);

   if (pdevice->ws)
      pvr_winsys_destroy(pdevice->ws);

   vk_free(&pdevice->vk.instance->alloc, pdevice->render_path);
   vk_free(&pdevice->vk.instance->alloc, pdevice->display_path);

   vk_physical_device_finish(&pdevice->vk);

   vk_free(&pdevice->vk.instance->alloc, pdevice);
}

void pvr_physical_device_free_pipeline_cache(
   struct pvr_physical_device *const pdevice)
{
#ifdef ENABLE_SHADER_CACHE
   if (!pdevice->vk.disk_cache)
      return;

   disk_cache_destroy(pdevice->vk.disk_cache);
   pdevice->vk.disk_cache = NULL;
#else
   assert(pdevice->vk.disk_cache);
#endif /* ENABLE_SHADER_CACHE */
}

static void pvr_physical_device_get_supported_extensions(
   const struct pvr_device_info *const dev_info,
   struct vk_device_extension_table *extensions,
   struct pvr_instance *instance)
{
   const bool is_volcanic = dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;

   *extensions = (struct vk_device_extension_table){
      .KHR_16bit_storage = is_volcanic,
      .KHR_8bit_storage = is_volcanic,
      .KHR_bind_memory2 = true,
      .KHR_buffer_device_address = is_volcanic,
      .KHR_cooperative_matrix = is_volcanic,
      .KHR_copy_commands2 = true,
      .KHR_create_renderpass2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_group = true,
      .KHR_draw_indirect_count = is_volcanic,
      .KHR_driver_properties = true,
      .KHR_dynamic_rendering = true,
      .KHR_dynamic_rendering_local_read = is_volcanic,
      .KHR_external_fence = true,
      .KHR_external_fence_fd = true,
      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .KHR_external_semaphore = true,
      .KHR_external_semaphore_fd = true,
      .KHR_format_feature_flags2 = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_global_priority = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
      .KHR_incremental_present = PVR_USE_WSI_PLATFORM,
      .KHR_index_type_uint8 = true,
      .KHR_internally_synchronized_queues = true,
      .KHR_line_rasterization = true,
      .KHR_load_store_op_none = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_maintenance4 = true,
      .KHR_maintenance5 = true,
      .KHR_maintenance6 = is_volcanic,
      .KHR_maintenance7 = true,
      .KHR_map_memory2 = true,
      .KHR_multiview = true,
      .KHR_pipeline_executable_properties = true,
      .KHR_pipeline_library = is_volcanic,
      .KHR_present_id = PVR_USE_WSI_PLATFORM,
      .KHR_present_id2 = PVR_USE_WSI_PLATFORM,
      .KHR_present_wait = PVR_USE_WSI_PLATFORM,
      .KHR_present_wait2 = PVR_USE_WSI_PLATFORM,
      .KHR_push_descriptor = true,
      .KHR_relaxed_block_layout = true,
      .KHR_robustness2 = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_shader_draw_parameters = true,
      .KHR_shader_expect_assume = true,
      .KHR_shader_float_controls = true,
      .KHR_shader_float_controls2 = true,
      .KHR_shader_float16_int8 = is_volcanic,
      .KHR_shader_fma = true,
      .KHR_shader_integer_dot_product = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_shader_relaxed_extended_instruction = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_shader_subgroup_rotate = true,
      .KHR_shader_subgroup_uniform_control_flow = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_shader_untyped_pointers = true,
      .KHR_spirv_1_4 = true,
      .KHR_storage_buffer_storage_class = true,
      .KHR_swapchain = PVR_USE_WSI_PLATFORM,
      .KHR_swapchain_maintenance1 = PVR_USE_WSI_PLATFORM,
      .KHR_swapchain_mutable_format = PVR_USE_WSI_PLATFORM,
      .KHR_synchronization2 = true,
      .KHR_timeline_semaphore = true,
      .KHR_unified_image_layouts = true,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_vertex_attribute_divisor = true,
      .KHR_vulkan_memory_model = true,
      .KHR_workgroup_memory_explicit_layout = true,
      .KHR_zero_initialize_workgroup_memory = true,
#ifdef VK_USE_PLATFORM_ANDROID_KHR
      .ANDROID_external_memory_android_hardware_buffer = true,
      .ANDROID_native_buffer = true,
#endif
      .EXT_4444_formats = is_volcanic,
      .EXT_border_color_swizzle = true,
      .EXT_color_write_enable = true,
      .EXT_custom_border_color = true,
      .EXT_debug_marker = true,
      .EXT_depth_clamp_zero_one = true,
      .EXT_depth_clip_enable = true,
      .EXT_descriptor_indexing = is_volcanic,
      .EXT_device_memory_report = true,
      .EXT_display_control = PVR_USE_WSI_PLATFORM_DISPLAY,
      .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_extended_dynamic_state3 = true,
      .EXT_external_memory_acquire_unmodified = true,
      .EXT_external_memory_dma_buf = true,
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      .EXT_graphics_pipeline_library = is_volcanic,
      .EXT_host_query_reset = true,
      .EXT_image_2d_view_of_3d = true,
      .EXT_image_drm_format_modifier = true,
      .EXT_image_sliced_view_of_3d = true,
      .EXT_index_type_uint8 = true,
      .EXT_inline_uniform_block = true,
      .EXT_line_rasterization = true,
      .EXT_load_store_op_none = true,
      .EXT_map_memory_placed = true,
      .EXT_mutable_descriptor_type = is_volcanic,
      .EXT_non_seamless_cube_map = true,
      .EXT_physical_device_drm = true,
      .EXT_pipeline_creation_cache_control = is_volcanic,
      .EXT_pipeline_creation_feedback = is_volcanic,
      .EXT_pipeline_robustness = is_volcanic,
      .EXT_primitive_topology_list_restart = true,
      .EXT_private_data = true,
      .EXT_provoking_vertex = true,
      .EXT_queue_family_foreign = true,
      .EXT_robustness2 = true,
      .EXT_scalar_block_layout = true,
      .EXT_separate_stencil_usage = true,
      .EXT_shader_demote_to_helper_invocation = true,
      .EXT_shader_replicated_composites = true,
      .EXT_shader_subgroup_ballot = true,
      .EXT_shader_subgroup_vote = true,
      .EXT_shader_viewport_index_layer = false,
      .EXT_subgroup_size_control = true,
      .EXT_texel_buffer_alignment = true,
      .EXT_tooling_info = true,
      .EXT_transform_feedback = true,
      .EXT_vertex_attribute_divisor = true,
      .EXT_zero_initialize_device_memory = true,
#ifdef PVR_USE_WSI_PLATFORM
      .GOOGLE_display_timing =
         wsi_instance_supports_google_display_timing(&instance->vk,
                                                     &instance->drirc.options),
#endif
      .IMG_filter_linear_2d = true,
   };
}

static void pvr_physical_device_get_supported_features(
   const struct pvr_device_info *const dev_info,
   struct vk_features *const features)
{
   const bool is_volcanic = dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;

   *features = (struct vk_features){
      /* Vulkan 1.0 */
      .robustBufferAccess = true,
      .fullDrawIndexUint32 = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .geometryShader = is_volcanic,
      .tessellationShader = is_volcanic,
      .sampleRateShading = true,
      .dualSrcBlend = is_volcanic,
      .logicOp = true,
      .multiDrawIndirect = true,
      .drawIndirectFirstInstance = true,
      .depthClamp = is_volcanic,
      .depthBiasClamp = true,
      .fillModeNonSolid = is_volcanic,
      .depthBounds = false,
      .wideLines = true,
      .largePoints = true,
      .alphaToOne = true,
      .multiViewport = is_volcanic,
      .samplerAnisotropy = true,
      .textureCompressionETC2 = true,
      .textureCompressionASTC_LDR = false,
      .textureCompressionBC = is_volcanic,
      .occlusionQueryPrecise = true,
      .pipelineStatisticsQuery = false,
      .vertexPipelineStoresAndAtomics = is_volcanic,
      .fragmentStoresAndAtomics = true,
      .shaderTessellationAndGeometryPointSize = false,
      .shaderImageGatherExtended = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageMultisample = false,
      .shaderStorageImageReadWithoutFormat = true,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderClipDistance = true,
      .shaderCullDistance = true,
      .shaderFloat64 = false,
      .shaderInt64 = is_volcanic,
      .shaderInt16 = is_volcanic,
      .shaderResourceResidency = false,
      .shaderResourceMinLod = false,
      .sparseBinding = false,
      .sparseResidencyBuffer = false,
      .sparseResidencyImage2D = false,
      .sparseResidencyImage3D = false,
      .sparseResidency2Samples = false,
      .sparseResidency4Samples = false,
      .sparseResidency8Samples = false,
      .sparseResidency16Samples = false,
      .sparseResidencyAliased = false,
      .variableMultisampleRate = false,
      .inheritedQueries = false,

      /* Vulkan 1.1 */
      .storageBuffer16BitAccess = is_volcanic,
      .uniformAndStorageBuffer16BitAccess = is_volcanic,
      .storagePushConstant16 = is_volcanic,
      .storageInputOutput16 = false,
      .variablePointers = false,
      .protectedMemory = false,
      .samplerYcbcrConversion = true,

      /* Vulkan 1.2 */
      .samplerMirrorClampToEdge = true,
      .drawIndirectCount = is_volcanic,
      .storageBuffer8BitAccess = is_volcanic,
      .uniformAndStorageBuffer8BitAccess = is_volcanic,
      .storagePushConstant8 = is_volcanic,
      .shaderBufferInt64Atomics = false,
      .shaderSharedInt64Atomics = false,
      .shaderFloat16 = is_volcanic,
      .shaderInt8 = is_volcanic,
      .descriptorIndexing = is_volcanic,
      .shaderInputAttachmentArrayDynamicIndexing = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .shaderUniformBufferArrayNonUniformIndexing = is_volcanic,
      .shaderSampledImageArrayNonUniformIndexing = is_volcanic,
      .shaderStorageBufferArrayNonUniformIndexing = is_volcanic,
      .shaderStorageImageArrayNonUniformIndexing = is_volcanic,
      .shaderInputAttachmentArrayNonUniformIndexing = is_volcanic,
      .shaderUniformTexelBufferArrayNonUniformIndexing = is_volcanic,
      .shaderStorageTexelBufferArrayNonUniformIndexing = is_volcanic,
      .descriptorBindingUniformBufferUpdateAfterBind = is_volcanic,
      .descriptorBindingSampledImageUpdateAfterBind = is_volcanic,
      .descriptorBindingStorageImageUpdateAfterBind = is_volcanic,
      .descriptorBindingStorageBufferUpdateAfterBind = is_volcanic,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = is_volcanic,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = is_volcanic,
      .descriptorBindingUpdateUnusedWhilePending = is_volcanic,
      .descriptorBindingPartiallyBound = is_volcanic,
      .descriptorBindingVariableDescriptorCount = is_volcanic,
      .runtimeDescriptorArray = is_volcanic,
      .samplerFilterMinmax = false,
      .vulkanMemoryModel = true,
      .vulkanMemoryModelDeviceScope = true,
      .vulkanMemoryModelAvailabilityVisibilityChains = false,
      /* CXTP silicon / DDK does not expose VS ViewportIndex output cleanly. */
      .shaderOutputViewportIndex = false,
      .shaderOutputLayer = is_volcanic,
      .subgroupBroadcastDynamicId = true,

      /* VK_EXT_depth_clamp_zero_one */
      .depthClampZeroOne = true,

      /* VK_KHR_index_type_uint8 */
      .indexTypeUint8 = true,

      /* Vulkan 1.2 / VK_KHR_imageless_framebuffer */
      .imagelessFramebuffer = true,

      /* Vulkan 1.1 / VK_KHR_multiview */
      .multiview = true,
      .multiviewGeometryShader = false,
      .multiviewTessellationShader = false,

      /* Vulkan 1.3 / VK_KHR_maintenance4 */
      .maintenance4 = true,

      /* Vulkan 1.4 / VK_KHR_maintenance5 */
      .maintenance5 = true,

      /* Vulkan 1.4 / VK_KHR_maintenance6 */
      .maintenance6 = is_volcanic,

      /* VK_KHR_maintenance7 */
      .maintenance7 = true,

      /* Vulkan 1.1 / VK_KHR_shader_draw_parameters */
      .shaderDrawParameters = true,

      /* VK_KHR_shader_fma */
      .shaderFmaFloat16 = false,
      .shaderFmaFloat32 = true,
      .shaderFmaFloat64 = false,

      /* Vulkan 1.3 / VK_KHR_shader_integer_dot_product */
      .shaderIntegerDotProduct = true,

      /* Vulkan 1.2 / VK_KHR_timeline_semaphore */
      .timelineSemaphore = true,

      /* Vulkan 1.2 / VK_KHR_separate_depth_stencil_layouts */
      .separateDepthStencilLayouts = true,

      /* Vulkan 1.4 / VK_KHR_shader_float_controls2 */
      .shaderFloatControls2 = true,

      /* VK_KHR_shader_relaxed_extended_instruction */
      .shaderRelaxedExtendedInstruction = true,

      /* Vulkan 1.2 / VK_KHR_shader_subgroup_extended_types */
      .shaderSubgroupExtendedTypes = true,

      /* Vulkan 1.4 / VK_KHR_shader_subgroup_rotate */
      .shaderSubgroupRotate = true,
      .shaderSubgroupRotateClustered = true,

      /* VK_KHR_shader_subgroup_uniform_control_flow */
      .shaderSubgroupUniformControlFlow = true,

      /* Vulkan 1.1 / VK_KHR_robustness2 */
      .robustBufferAccess2 = is_volcanic,
      .robustImageAccess2 = is_volcanic,
      .nullDescriptor = true,

      /* Vulkan 1.2 / VK_KHR_uniform_buffer_standard_layout */
      .uniformBufferStandardLayout = true,

      /* VK_EXT_color_write_enable */
      .colorWriteEnable = true,

      /* Vulkan 1.3 / VK_EXT_extended_dynamic_state */
      .extendedDynamicState = true,

      /* Vulkan 1.3 / VK_EXT_extended_dynamic_state2 */
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = false,
      .extendedDynamicState2PatchControlPoints = is_volcanic,

      /* VK_EXT_extended_dynamic_state3 */
      .extendedDynamicState3TessellationDomainOrigin = is_volcanic,
      .extendedDynamicState3DepthClampEnable = is_volcanic,
      .extendedDynamicState3PolygonMode = is_volcanic,
      .extendedDynamicState3RasterizationSamples = !is_volcanic,
      .extendedDynamicState3SampleMask = !is_volcanic,
      .extendedDynamicState3AlphaToCoverageEnable = !is_volcanic,
      .extendedDynamicState3AlphaToOneEnable = !is_volcanic,
      .extendedDynamicState3LogicOpEnable = false,
      .extendedDynamicState3ColorBlendEnable = false,
      .extendedDynamicState3ColorBlendEquation = false,
      .extendedDynamicState3ColorWriteMask = false,
      .extendedDynamicState3RasterizationStream = false,
      .extendedDynamicState3ConservativeRasterizationMode = false,
      .extendedDynamicState3ExtraPrimitiveOverestimationSize = false,
      .extendedDynamicState3DepthClipEnable = is_volcanic,
      .extendedDynamicState3SampleLocationsEnable = false,
      .extendedDynamicState3ColorBlendAdvanced = false,
      .extendedDynamicState3ProvokingVertexMode = false,
      .extendedDynamicState3LineRasterizationMode = false,
      .extendedDynamicState3LineStippleEnable = false,
      .extendedDynamicState3DepthClipNegativeOneToOne = false,
      .extendedDynamicState3ViewportWScalingEnable = false,
      .extendedDynamicState3ViewportSwizzle = false,
      .extendedDynamicState3CoverageToColorEnable = false,
      .extendedDynamicState3CoverageToColorLocation = false,
      .extendedDynamicState3CoverageModulationMode = false,
      .extendedDynamicState3CoverageModulationTableEnable = false,
      .extendedDynamicState3CoverageModulationTable = false,
      .extendedDynamicState3CoverageReductionMode = false,
      .extendedDynamicState3RepresentativeFragmentTestEnable = false,
      .extendedDynamicState3ShadingRateImageEnable = false,

      /* Vulkan 1.4 / VK_KHR_global_priority / VK_EXT_global_priority_query */
      .globalPriorityQuery = true,

      /* Vulkan 1.2 / VK_EXT_host_query_reset */
      .hostQueryReset = true,

      /* Vulkan 1.3 / VK_EXT_inline_uniform_block */
      .inlineUniformBlock = true,
      .descriptorBindingInlineUniformBlockUpdateAfterBind = is_volcanic,

      /* VK_EXT_image_2d_view_of_3d */
      .image2DViewOf3D = true,
      .sampler2DViewOf3D = true,

      /* VK_EXT_image_sliced_view_of_3d */
      .imageSlicedViewOf3D = true,

      /* VK_EXT_map_memory_placed */
      .memoryMapPlaced = true,
      .memoryMapRangePlaced = false,
      .memoryUnmapReserve = true,

      /* VK_EXT_mutable_descriptor_type */
      .mutableDescriptorType = is_volcanic,

      /* VK_EXT_non_seamless_cube_map */
      .nonSeamlessCubeMap = true,

      /* Vulkan 1.3 / VK_EXT_pipeline_creation_cache_control */
      .pipelineCreationCacheControl = is_volcanic,

      /* Vulkan 1.4 / VK_EXT_pipeline_robustness */
      .pipelineRobustness = is_volcanic,

      /* Vulkan 1.4 optional features (honest false) */
      .pipelineProtectedAccess = false,
      .hostImageCopy = false,

      /* Vulkan 1.3 / VK_EXT_private_data */
      .privateData = true,

      /* VK_EXT_provoking_vertex */
      .provokingVertexLast = true,
      .transformFeedbackPreservesProvokingVertex = false,

      /* Vulkan 1.4 / VK_KHR_push_descriptor */
      .pushDescriptor = true,

      /* Vulkan 1.2 / VK_EXT_scalar_block_layout */
      .scalarBlockLayout = true,

      /* Vulkan 1.3 / VK_EXT_texel_buffer_alignment */
      .texelBufferAlignment = true,

      /* VK_EXT_transform_feedback */
      .transformFeedback = true,
      .geometryStreams = is_volcanic,

      /* Vulkan 1.2 / VK_KHR_buffer_device_address */
      .bufferDeviceAddress = is_volcanic,
      .bufferDeviceAddressCaptureReplay = false,
      .bufferDeviceAddressMultiDevice = false,

      /* VK_KHR_cooperative_matrix */
      .cooperativeMatrix = is_volcanic,
      .cooperativeMatrixRobustBufferAccess = false,

      /* VK_KHR_shader_expect_assume */
      .shaderExpectAssume = true,

      /* VK_EXT_shader_demote_to_helper_invocation */
      .shaderDemoteToHelperInvocation = true,

      /* VK_EXT_shader_replicated_composites */
      .shaderReplicatedComposites = true,

      /* VK_KHR_shader_terminate_invocation */
      .shaderTerminateInvocation = true,

      /* VK_KHR_shader_untyped_pointers */
      .shaderUntypedPointers = true,

      /* Vulkan 1.3 / VK_EXT_subgroup_size_control */
      .subgroupSizeControl = true,
      .computeFullSubgroups = true,

      /* VK_KHR_present_id */
      .presentId = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_wait */
      .presentWait = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_id2 */
      .presentId2 = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_wait2 */
      .presentWait2 = PVR_USE_WSI_PLATFORM,

      /* Vulkan 1.3 / VK_KHR_synchronization2 */
      .synchronization2 = true,

      /* Vulkan 1.4 / VK_EXT_vertex_attribute_divisor /
         VK_KHR_vertex_attribute_divisor */
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,

      /* VK_KHR_workgroup_memory_explicit_layout */
      .workgroupMemoryExplicitLayout = true,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = true,
      .workgroupMemoryExplicitLayout8BitAccess = is_volcanic,
      .workgroupMemoryExplicitLayout16BitAccess = is_volcanic,

      /* Vulkan 1.3 / VK_KHR_zero_initialize_workgroup_memory */
      .shaderZeroInitializeWorkgroupMemory = true,

      /* VK_EXT_border_color_swizzle */
      .borderColorSwizzle = true,
      .borderColorSwizzleFromImage = true,

      /* VK_EXT_primitive_topology_list_restart */
      .primitiveTopologyListRestart = true,

      /* VK_EXT_custom_border_color */
      .customBorderColors = true,
      .customBorderColorWithoutFormat = is_volcanic,

      /* VK_EXT_4444_formats */
      .formatA4R4G4B4 = is_volcanic,
      .formatA4B4G4R4 = is_volcanic,

      /* VK_EXT_depth_clip_enable */
      .depthClipEnable = true,

      /* VK_EXT_device_memory_report */
      .deviceMemoryReport = true,

      /* VK_KHR_line_rasterization */
      .bresenhamLines = true,

      /* VK_EXT_zero_initialize_device_memory */
      .zeroInitializeDeviceMemory = true,

      /* Vulkan 1.3 / VK_KHR_dynamic_rendering */
      .dynamicRendering = true,

      /* Vulkan 1.4 / VK_KHR_dynamic_rendering_local_read */
      .dynamicRenderingLocalRead = is_volcanic,

      /* VK_KHR_pipeline_executable_properties */
      .pipelineExecutableInfo = true,

      /* VK_EXT_swapchain_maintenance1 / VK_KHR_swapchain_maintenance1 */
      .swapchainMaintenance1 = PVR_USE_WSI_PLATFORM,

      /* KHR_unifiedImageLayouts */
      .unifiedImageLayouts = true,

      /* VK_KHR_internally_synchronized_queues */
      .internallySynchronizedQueues = true,

      /* VK_EXT_graphics_pipeline_library */
      .graphicsPipelineLibrary = is_volcanic,
   };
}

static uint32_t get_api_version(const struct pvr_device_info *const dev_info)
{
   const uint32_t version_override = vk_get_version_override();
   if (version_override)
      return version_override;

   if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      return VK_MAKE_API_VERSION(0, 1, 4, VK_HEADER_VERSION);

   return VK_MAKE_API_VERSION(0, 1, 2, VK_HEADER_VERSION);
}

static unsigned
get_custom_border_color_samplers(const struct pvr_device_info *dev_info);

static bool pvr_physical_device_get_properties(
   const struct pvr_physical_device *const pdevice,
   struct vk_properties *const properties)
{
   const struct pvr_device_info *const dev_info = &pdevice->dev_info;
   const struct pvr_device_runtime_info *dev_runtime_info =
      &pdevice->dev_runtime_info;

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t max_multisample =
      PVR_GET_FEATURE_VALUE(dev_info, max_multisample, 4);

   UNUSED const uint32_t sub_pixel_precision =
      PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) ? 4U : 8U;

   const uint32_t max_render_size = rogue_get_render_size_max(dev_info);

   const uint32_t max_sample_bits = ((max_multisample << 1) - 1);

   UNUSED const uint32_t max_user_vertex_components =
      pvr_get_max_user_vertex_output_components(dev_info);

   const bool usc_alu_roundingmode_rne =
      PVR_HAS_FEATURE(dev_info, usc_alu_roundingmode_rne);

   /* The workgroup invocations are limited by the case where we have a compute
    * barrier - each slot has a fixed number of invocations, the whole workgroup
    * may need to span multiple slots. As each slot will WAIT at the barrier
    * until the last invocation completes, all have to be schedulable at the
    * same time.
    *
    * Typically all Rogue cores have 16 slots. Some of the smallest cores are
    * reduced to 14.
    *
    * The compute barrier slot exhaustion scenario can be tested with:
    * dEQP-VK.memory_model.message_passing*u32.coherent.fence_fence
    *    .atomicwrite*guard*comp
    */

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t usc_slots = PVR_GET_FEATURE_VALUE(dev_info, usc_slots, 14);

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t max_instances_per_pds_task =
      pvr_get_max_instances_per_task(dev_info);

   const uint32_t subgroup_size =
      dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
         ? max_instances_per_pds_task
         : ROGUE_MAX_INSTANCES_PER_TASK;

   const uint32_t max_compute_wg_invocations =
      dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
         ? PVR_VOLCANIC_MAX_COMPUTE_WORKGROUP_INVOCATIONS
         : 128U;

   UNUSED const uint32_t max_compute_work_group_invocations =
      (usc_slots * max_instances_per_pds_task >= 512U) ? 512U : 384U;

   assert(pdevice->memory.memoryHeapCount == 1);
   const VkDeviceSize max_memory_alloc_size =
      pdevice->memory.memoryHeaps[0].size;

   const uint32_t line_sub_pixel_precision_bits =
      PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) ? 4U : 8U;

   const bool is_volcanic =
      dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;

   *properties = (struct vk_properties){
      /* Vulkan 1.0 */
      .apiVersion = get_api_version(dev_info),
      .driverVersion = vk_get_driver_version(),
      .vendorID = pdevice->instance->drirc.debug.force_vk_vendor ?
                  pdevice->instance->drirc.debug.force_vk_vendor : VK_VENDOR_ID_IMAGINATION,
      .deviceID = dev_info->ident.device_id,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
      /* deviceName and pipelineCacheUUID are filled below .*/

      .maxImageDimension1D = max_render_size,
      .maxImageDimension2D = max_render_size,
      .maxImageDimension3D = pvr_get_texture_extent_max_z(dev_info),
      .maxImageDimensionCube = max_render_size,
      .maxImageArrayLayers = rogue_get_render_size_max_z(dev_info),
      .maxTexelBufferElements =
         is_volcanic ? (128U * 1024U * 1024U) : (64U * 1024U),
      .maxUniformBufferRange = is_volcanic ? (64U * 1024U) : (16U * 1024U),
      .maxStorageBufferRange =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? (uint32_t)MIN2(max_memory_alloc_size, 0x80000000ULL)
            : 128U * 1024U * 1024U,
      .maxPushConstantsSize = PVR_MAX_PUSH_CONSTANTS_SIZE,
      .maxMemoryAllocationCount = is_volcanic ? UINT32_MAX : 4096U,
      .maxSamplerAllocationCount = 4000U,
      .bufferImageGranularity = 1U,
      .sparseAddressSpaceSize = 0U, /* Requires sparseBinding */
      .maxBoundDescriptorSets = 4U,
      .maxPerStageDescriptorSamplers = 16,
      .maxPerStageDescriptorUniformBuffers = 13,
      .maxPerStageDescriptorStorageBuffers = 16,
      .maxPerStageDescriptorSampledImages = 16,
      .maxPerStageDescriptorStorageImages = is_volcanic ? 16U : 4U,
      .maxPerStageDescriptorInputAttachments = 4,
      .maxPerStageResources = is_volcanic ? 128U : 57U,
      .maxDescriptorSetSamplers = 3U * 16U,
      .maxDescriptorSetUniformBuffers = 3U * 12U,
      .maxDescriptorSetUniformBuffersDynamic =
         PVR_MAX_DESCRIPTOR_SET_UNIFORM_DYNAMIC_BUFFERS,
      .maxDescriptorSetStorageBuffers = 3U * 4U,
      .maxDescriptorSetStorageBuffersDynamic =
         PVR_MAX_DESCRIPTOR_SET_STORAGE_DYNAMIC_BUFFERS,
      .maxDescriptorSetSampledImages = 3U * 16U,
      .maxDescriptorSetStorageImages = is_volcanic ? (3U * 16U) : (3U * 4U),
      .maxDescriptorSetInputAttachments = 4U,

      /* Vertex Shader Limits */
      .maxVertexInputAttributes = 16U,
      .maxVertexInputBindings = 16U,
      .maxVertexInputAttributeOffset = is_volcanic ? 65535U : (2048U - 1U),
      .maxVertexInputBindingStride = is_volcanic ? 0x80000000U : 2048U,
      .maxVertexOutputComponents = is_volcanic ? 128U : 64U,

      /* Tessellation Limits */
      /* Requires tessellationShader */
      .maxTessellationGenerationLevel = is_volcanic ? 64U : 0U,
      .maxTessellationPatchSize = is_volcanic ? 32U : 0U,
      .maxTessellationControlPerVertexInputComponents = is_volcanic ? 64U : 0U,
      .maxTessellationControlPerVertexOutputComponents = is_volcanic ? 64U : 0U,
      .maxTessellationControlPerPatchOutputComponents = is_volcanic ? 120U : 0U,
      .maxTessellationControlTotalOutputComponents = is_volcanic ? 2048U : 0U,
      .maxTessellationEvaluationInputComponents = is_volcanic ? 64U : 0U,
      .maxTessellationEvaluationOutputComponents = is_volcanic ? 64U : 0U,

      /* Geometry Shader Limits */
      /* Requires geometryShader */
      .maxGeometryShaderInvocations =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 32U : 0U,
      .maxGeometryInputComponents =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 64U : 0U,
      .maxGeometryOutputComponents =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 64U : 0U,
      .maxGeometryOutputVertices =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 256U : 0U,
      .maxGeometryTotalOutputComponents =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 1024U : 0U,

      /* Fragment Shader Limits */
      .maxFragmentInputComponents = is_volcanic ? 128U : 64U,
      .maxFragmentOutputAttachments = 4U,
      .maxFragmentDualSrcAttachments =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 1U : 0U,
      .maxFragmentCombinedOutputResources = is_volcanic ? 36U : 4U,

      /* Compute Shader Limits */
      .maxComputeSharedMemorySize =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? (32U * 1024U)
                                                          : (16U * 1024U),
      .maxComputeWorkGroupCount = {
         [0] = (64U * 1024U) - 1,
         [1] = (64U * 1024U) - 1,
         [2] = (64U * 1024U) - 1,
      },
      .maxComputeWorkGroupInvocations = max_compute_wg_invocations,
      .maxComputeWorkGroupSize = {
         [0] = max_compute_wg_invocations,
         [1] = max_compute_wg_invocations,
         [2] = 64U,
      },

      /* Rasterization Limits */
      .subPixelPrecisionBits = 4U,
      .subTexelPrecisionBits = 8U,
      .mipmapPrecisionBits = 8U,

      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = 2U * 1024U * 1024U * 1024U,
      .maxSamplerLodBias = 16.0f,
      .maxSamplerAnisotropy = 16.0f, /* Requires samplerAnisotropy */
      .maxViewports =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 16U : 1U,

      .maxViewportDimensions[0] = max_render_size,
      .maxViewportDimensions[1] = max_render_size,
      .viewportBoundsRange[0] = -(int32_t)(2U * max_render_size),
      .viewportBoundsRange[1] = 2U * max_render_size,

      .viewportSubPixelBits = 0U,
      .minMemoryMapAlignment = pdevice->ws->page_size,
      .minTexelBufferOffsetAlignment = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .minUniformBufferOffsetAlignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
      .minStorageBufferOffsetAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,

      .minTexelOffset = -8,
      .maxTexelOffset = 7U,

      /* Requires shaderImageGatherExtended */
      .minTexelGatherOffset = -8,
      .maxTexelGatherOffset = 7U,

      /* Requires sampleRateShading */
      .minInterpolationOffset = -0.5f,
      .maxInterpolationOffset = 0.5f,
      .subPixelInterpolationOffsetBits = 4U,

      .maxFramebufferWidth = max_render_size,
      .maxFramebufferHeight = max_render_size,
      .maxFramebufferLayers = 256U,

      /* Note: update nir_shader_compiler_options.max_samples when changing this. */
      .framebufferColorSampleCounts = max_sample_bits,
      .framebufferDepthSampleCounts = max_sample_bits,
      .framebufferStencilSampleCounts = max_sample_bits,
      .framebufferNoAttachmentsSampleCounts = max_sample_bits,
      .maxColorAttachments = 4U,
      .sampledImageColorSampleCounts = max_sample_bits,
      .sampledImageIntegerSampleCounts = max_sample_bits,
      .sampledImageDepthSampleCounts = max_sample_bits,
      .sampledImageStencilSampleCounts = max_sample_bits,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT, /* Requires shaderStorageImageMultisample */
      .maxSampleMaskWords = 1U,
      .timestampComputeAndGraphics =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC,
      .timestampPeriod =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 1.0f : 0.0f,

      .maxClipDistances = PVR_MAX_USER_PLANES,
      .maxCullDistances = PVR_MAX_USER_PLANES,
      .maxCombinedClipAndCullDistances = PVR_MAX_USER_PLANES,

      .discreteQueuePriorities = 2U,

      .pointSizeRange[0] = PVR_POINT_SIZE_RANGE_MIN,
      .pointSizeRange[1] = PVR_POINT_SIZE_RANGE_MAX,
      .pointSizeGranularity = PVR_POINT_SIZE_GRANULARITY,

      .lineWidthRange[0] = PVR_LINE_WIDTH_MIN,
      .lineWidthRange[1] = PVR_LINE_WIDTH_MAX,
      .lineWidthGranularity = PVR_LINE_WIDTH_GRANULARITY,

      .strictLines = false,
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .optimalBufferCopyRowPitchAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .nonCoherentAtomSize = 1U,

      /* Vulkan 1.1 */
      .subgroupSize = subgroup_size,
      .subgroupSupportedStages =
         is_volcanic ? (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT)
                     : VK_SHADER_STAGE_COMPUTE_BIT,
      .subgroupSupportedOperations =
         VK_SUBGROUP_FEATURE_BASIC_BIT |
         VK_SUBGROUP_FEATURE_VOTE_BIT |
         VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
         VK_SUBGROUP_FEATURE_BALLOT_BIT |
         VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
         VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
         VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
         (is_volcanic ? VK_SUBGROUP_FEATURE_QUAD_BIT : 0) |
         VK_SUBGROUP_FEATURE_ROTATE_BIT |
         VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT,
      .subgroupQuadOperationsInAllStages = is_volcanic,
      .protectedNoFault = false,

      /* Vulkan 1.2 */
      .maxUpdateAfterBindDescriptorsInAllPools =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0,
      .shaderUniformBufferArrayNonUniformIndexingNative = false,
      .shaderSampledImageArrayNonUniformIndexingNative = false,
      .shaderStorageBufferArrayNonUniformIndexingNative = false,
      .shaderStorageImageArrayNonUniformIndexingNative = false,
      .shaderInputAttachmentArrayNonUniformIndexingNative = false,
      .robustBufferAccessUpdateAfterBind = false,
      .quadDivergentImplicitLod = false,
      .maxPerStageDescriptorUpdateAfterBindSamplers =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxPerStageDescriptorUpdateAfterBindUniformBuffers =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxPerStageDescriptorUpdateAfterBindStorageBuffers =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxPerStageDescriptorUpdateAfterBindSampledImages =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxPerStageDescriptorUpdateAfterBindStorageImages =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxPerStageDescriptorUpdateAfterBindInputAttachments =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 4U : 0U,
      .maxPerStageUpdateAfterBindResources =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxDescriptorSetUpdateAfterBindSamplers =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxDescriptorSetUpdateAfterBindUniformBuffers =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 8U : 0U,
      .maxDescriptorSetUpdateAfterBindStorageBuffers =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 4U : 0U,
      .maxDescriptorSetUpdateAfterBindSampledImages =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxDescriptorSetUpdateAfterBindStorageImages =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : 0U,
      .maxDescriptorSetUpdateAfterBindInputAttachments =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC ? 4U : 0U,
      .filterMinmaxSingleComponentFormats = false,
      .filterMinmaxImageComponentMapping = false,
      .framebufferIntegerColorSampleCounts = max_sample_bits,

      /* Vulkan 1.0 / VK_KHR_maintenance2 */
      .pointClippingBehavior =
         VK_POINT_CLIPPING_BEHAVIOR_USER_CLIP_PLANES_ONLY,

      /* Vulkan 1.1 / VK_KHR_maintenance3 */
      .maxPerSetDescriptors =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? PVR_VOLCANIC_MAX_BINDLESS_DESCRIPTORS
            : PVR_MAX_DESCRIPTORS_PER_SET,
      .maxMemoryAllocationSize = max_memory_alloc_size,

      /* Vulkan 1.1 / VK_KHR_multiview */
      .maxMultiviewViewCount = PVR_MAX_MULTIVIEW,
      .maxMultiviewInstanceIndex = (1 << 27) - 1,

      /* Vulkan 1.2 / VK_KHR_driver_properties */
      .driverID = VK_DRIVER_ID_IMAGINATION_OPEN_SOURCE_MESA,
      .driverName = "FreePVR",
      .driverInfo = "https://freesilicon.org | Mesa " PACKAGE_VERSION MESA_GIT_SHA1,
      .conformanceVersion = {
         .major = 1,
         .minor = 4,
         .subminor = 5,
         .patch = 3,
      },

      /* VK_EXT_extended_dynamic_state3 */
      .dynamicPrimitiveTopologyUnrestricted = false,

      /* Vulkan 1.3 / VK_EXT_inline_uniform_block */
      .maxInlineUniformBlockSize = 256U,
      .maxPerStageDescriptorInlineUniformBlocks = 4U,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4U,
      .maxDescriptorSetInlineUniformBlocks = 4U,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4U,
      .maxInlineUniformTotalSize = 4U * 256U,

      /* VK_EXT_map_memory_placed */
      .minPlacedMemoryMapAlignment = pdevice->ws->page_size,

      /* Vulkan 1.4 / VK_EXT_pipeline_robustness */
      .defaultRobustnessStorageBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .defaultRobustnessUniformBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .defaultRobustnessVertexInputs =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .defaultRobustnessImages =
         VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,

      /* VK_EXT_provoking_vertex */
      .provokingVertexModePerPipeline = true,
      .transformFeedbackPreservesTriangleFanProvokingVertex = false,

      /* Vulkan 1.1 / VK_KHR_robustness2 */
      .robustStorageBufferAccessSizeAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .robustUniformBufferAccessSizeAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,

      /* Vulkan 1.2 / VK_KHR_shader_float_controls */
      .denormBehaviorIndependence =
         VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY,
      .roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE,
      .shaderSignedZeroInfNanPreserveFloat16 = true,
      .shaderSignedZeroInfNanPreserveFloat32 = true,
      .shaderSignedZeroInfNanPreserveFloat64 = true,
      .shaderDenormPreserveFloat16 = true,
      .shaderDenormPreserveFloat32 = false,
      .shaderDenormPreserveFloat64 = true,
      .shaderDenormFlushToZeroFloat16 = false,
      .shaderDenormFlushToZeroFloat32 = false,
      .shaderDenormFlushToZeroFloat64 = false,
      .shaderRoundingModeRTEFloat16 = usc_alu_roundingmode_rne,
      .shaderRoundingModeRTEFloat32 = usc_alu_roundingmode_rne,
      .shaderRoundingModeRTEFloat64 = usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat16 = !usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat32 = !usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat64 = !usc_alu_roundingmode_rne,

      /* Vulkan 1.3 / VK_KHR_shader_integer_dot_product */
      .integerDotProduct8BitUnsignedAccelerated = false,
      .integerDotProduct8BitSignedAccelerated = false,
      .integerDotProduct8BitMixedSignednessAccelerated = false,
      .integerDotProduct4x8BitPackedUnsignedAccelerated =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC,
      /* Volcanic hardware only provides unsigned UDOT8; signed 4x8 dot is
       * lowered to multiple UDOT8 + XOR instructions and is slower than FP16.
       */
      .integerDotProduct4x8BitPackedSignedAccelerated = false,
      .integerDotProduct4x8BitPackedMixedSignednessAccelerated = false,
      .integerDotProduct16BitUnsignedAccelerated = false,
      .integerDotProduct16BitSignedAccelerated = false,
      .integerDotProduct16BitMixedSignednessAccelerated = false,
      .integerDotProduct32BitUnsignedAccelerated = false,
      .integerDotProduct32BitSignedAccelerated = false,
      .integerDotProduct32BitMixedSignednessAccelerated = false,
      .integerDotProduct64BitUnsignedAccelerated = false,
      .integerDotProduct64BitSignedAccelerated = false,
      .integerDotProduct64BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated = false,

      /* Vulkan 1.3 / VK_EXT_subgroup_size_control */
      .minSubgroupSize = is_volcanic ? 32U : subgroup_size,
      .maxSubgroupSize = subgroup_size,
      .maxComputeWorkgroupSubgroups =
         is_volcanic ? max_compute_wg_invocations / 32U
                     : max_compute_wg_invocations / subgroup_size,
      .requiredSubgroupSizeStages =
         is_volcanic ? (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT)
                     : VK_SHADER_STAGE_COMPUTE_BIT,

      /* Vulkan 1.2 / VK_KHR_timeline_semaphore */
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,

      /* Vulkan 1.3 / VK_EXT_texel_buffer_alignment */
      .storageTexelBufferOffsetAlignmentBytes = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .storageTexelBufferOffsetSingleTexelAlignment = true,
      .uniformTexelBufferOffsetAlignmentBytes = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .uniformTexelBufferOffsetSingleTexelAlignment = false,

      /* Vulkan 1.3 / VK_KHR_maintenance4 */
      .maxBufferSize = max_memory_alloc_size,

      /* Vulkan 1.4 / VK_KHR_maintenance5 */
      .earlyFragmentMultisampleCoverageAfterSampleCounting = true,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = false,
      .depthStencilSwizzleOneSupport = false,
      .polygonModePointSize = false,
      .nonStrictSinglePixelWideLinesUseParallelogram = false,
      .nonStrictWideLinesUseParallelogram = true,

      /* Vulkan 1.4 / VK_KHR_maintenance6 */
      .blockTexelViewCompatibleMultipleLayers = false,
      .maxCombinedImageSamplerDescriptorCount = 3U,
      .fragmentShadingRateClampCombinerInputs = false,

      /* Vulkan 1.4 / VK_KHR_dynamic_rendering_local_read */
      .dynamicRenderingLocalReadDepthStencilAttachments = false,
      .dynamicRenderingLocalReadMultisampledAttachments = false,

      /* Vulkan 1.4 / VK_EXT_host_image_copy (disabled) */
      .identicalMemoryTypeRequirements = false,

      /* Vulkan 1.4 / VK_EXT_vertex_attribute_divisor / VK_KHR_vertex_attribute_divisor */
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,

      /* VK_EXT_custom_border_color */
      .maxCustomBorderColorSamplers =
         get_custom_border_color_samplers(&pdevice->dev_info),

      /* EXT_transform_feedback */
      .maxTransformFeedbackStreams =
         is_volcanic ? PVR_VOLCANIC_XFB_MAX_STREAMS : PVR_XFB_MAX_STREAMS,
      .maxTransformFeedbackBuffers = PVR_XFB_MAX_BUFFERS,
      .maxTransformFeedbackBufferSize = UINT32_MAX,
      .maxTransformFeedbackStreamDataSize = PVR_XFB_MAX_DATA_SIZE,
      .maxTransformFeedbackBufferDataSize = PVR_XFB_MAX_DATA_SIZE,
      .maxTransformFeedbackBufferDataStride = PVR_XFB_MAX_DATA_STRIDE,
      .transformFeedbackQueries = is_volcanic,
      .transformFeedbackStreamsLinesTriangles = false,
      .transformFeedbackRasterizationStreamSelect = false,
      .transformFeedbackDraw = true,

      /* VK_EXT_physical_device_drm */
      .drmHasPrimary = pdevice->has_primary,
      .drmPrimaryMajor = (int64_t) major(pdevice->primary_devid),
      .drmPrimaryMinor = (int64_t) minor(pdevice->primary_devid),
      .drmHasRender = true,
      .drmRenderMajor = (int64_t) major(pdevice->render_devid),
      .drmRenderMinor = (int64_t) minor(pdevice->render_devid),

      /* Vulkan 1.2 / VK_KHR_depth_stencil_resolve */
      .supportedDepthResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
         (is_volcanic ? VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT : 0),
      .supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
         (is_volcanic ? VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT : 0),
      .independentResolveNone = true,
      .independentResolve = true,

      /* VK_KHR_push_descriptor */
      .maxPushDescriptors = PVR_MAX_PUSH_DESCRIPTORS,

      /* VK_KHR_cooperative_matrix */
      .cooperativeMatrixSupportedStages =
         is_volcanic ? VK_SHADER_STAGE_COMPUTE_BIT : 0,

      /* VK_KHR_line_rasterization */
      .lineSubPixelPrecisionBits = line_sub_pixel_precision_bits,

      /* VK_KHR_maintenance7 */
      .robustFragmentShadingRateAttachmentAccess = false,
      .separateDepthStencilAttachmentAccess = false,
      .maxDescriptorSetTotalUniformBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_UNIFORM_DYNAMIC_BUFFERS,
      .maxDescriptorSetTotalStorageBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_STORAGE_DYNAMIC_BUFFERS,
      .maxDescriptorSetTotalBuffersDynamic = PVR_MAX_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_UNIFORM_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_STORAGE_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = PVR_MAX_DYNAMIC_BUFFERS,

      /* VK_EXT_graphics_pipeline_library */
      .graphicsPipelineLibraryFastLinking =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC,
      .graphicsPipelineLibraryIndependentInterpolationDecoration = false,
   };

   if (strlen(pdevice->instance->drirc.debug.force_vk_devicename) > 0) {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "%s",
               pdevice->instance->drirc.debug.force_vk_devicename);
   } else if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "PowerVR %s %s MC%u (FreePVR — FreeSilicon.org)",
               dev_info->ident.series_name,
               dev_info->ident.public_name,
               dev_runtime_info->core_count);
   } else {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "PowerVR %s %s (FreePVR — FreeSilicon.org)",
               dev_info->ident.series_name,
               dev_info->ident.public_name);
   }

   return true;
}

static bool pvr_physical_device_setup_pipeline_cache(
   struct pvr_physical_device *const pdevice)
{
#ifdef ENABLE_SHADER_CACHE
   const struct pvr_instance *instance = pdevice->instance;
   char device_id[BLAKE3_KEY_LEN * 2 + 1];
   char driver_id[BLAKE3_KEY_LEN * 2 + 1];

   _mesa_blake3_format(device_id, pdevice->device_uuid);
   _mesa_blake3_format(driver_id, instance->driver_build_sha);

   pdevice->vk.disk_cache = disk_cache_create(device_id, driver_id, 0U);
   return !!pdevice->vk.disk_cache;
#else
   return true;
#endif /* ENABLE_SHADER_CACHE */
}

static void
pvr_get_device_uuid(const struct pvr_device_info *dev_info,
                    uint8_t uuid_out[const static BLAKE3_KEY_LEN])
{
   uint64_t bvnc = pvr_get_packed_bvnc(dev_info);
   static const char *device_str = "pvr";
   blake3_hasher blake3_ctx;

   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, device_str, strlen(device_str));
   _mesa_blake3_update(&blake3_ctx, &bvnc, sizeof(bvnc));
   _mesa_blake3_final(&blake3_ctx, uuid_out);
}

static void
pvr_get_cache_uuid(const struct pvr_physical_device *const pdevice,
                   uint8_t uuid_out[const static BLAKE3_KEY_LEN])
{
   const struct pvr_instance *instance = pdevice->instance;
   static const char *cache_str = "cache";
   blake3_hasher blake3_ctx;

   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, cache_str, strlen(cache_str));
   _mesa_blake3_update(&blake3_ctx,
                     pdevice->device_uuid,
                     sizeof(pdevice->device_uuid));
   _mesa_blake3_update(&blake3_ctx,
                     instance->driver_build_sha,
                     sizeof(instance->driver_build_sha));
   _mesa_blake3_final(&blake3_ctx, uuid_out);
}

static void
pvr_physical_device_setup_uuids(struct pvr_physical_device *const pdevice)
{
   const struct pvr_instance *instance = pdevice->instance;

   pvr_get_device_uuid(&pdevice->dev_info, pdevice->device_uuid);
   pvr_get_cache_uuid(pdevice, pdevice->cache_uuid);

   memcpy(pdevice->vk.properties.driverUUID,
          instance->driver_build_sha,
          sizeof(pdevice->vk.properties.driverUUID));

   memcpy(pdevice->vk.properties.deviceUUID,
          pdevice->device_uuid,
          sizeof(pdevice->vk.properties.deviceUUID));

   memcpy(pdevice->vk.properties.pipelineCacheUUID,
          pdevice->cache_uuid,
          sizeof(pdevice->vk.properties.pipelineCacheUUID));

   memcpy(pdevice->vk.properties.shaderBinaryUUID,
          pdevice->cache_uuid,
          sizeof(pdevice->vk.properties.shaderBinaryUUID));
}

static bool pvr_device_is_conformant(const struct pvr_device_info *info)
{
   const uint64_t bvnc = pvr_get_packed_bvnc(info);
   switch (bvnc) {
   case PVR_BVNC_PACK(36, 52, 104, 182):
   case PVR_BVNC_PACK(36, 53, 104, 796):
      return true;

   default:
      break;
   }

   return false;
}

/* Minimum required by the Vulkan spec Limits (maxMemoryAllocationSize) */
#define PVR_MAX_MEMORY_ALLOCATION_SIZE (1ull << 30)

static inline uint64_t pvr_compute_heap_size(struct pvr_instance *instance)
{
   uint64_t available_ram =
      os_get_gpu_heap_size(instance->drirc.misc.heap_memory_percent, NULL);
   return MAX2(available_ram, PVR_MAX_MEMORY_ALLOCATION_SIZE);
}

static void
pvr_physical_device_setup_formats(struct pvr_physical_device *const pdevice);

static void pvr_physical_device_init_pdsc(struct pvr_physical_device *pdevice)
{
   pdevice->pdsc_features = 0;
   if (PVR_HAS_FEATURE(&pdevice->dev_info, pds_ddmadt))
      pdevice->pdsc_features |= PDSC_FEATURE_DDMADT;

   pdsc_init();
}

VkResult pvr_physical_device_init(struct pvr_physical_device *pdevice,
                                  struct pvr_instance *instance,
                                  drmDevicePtr drm_render_device,
                                  drmDevicePtr drm_display_device)
{
   struct vk_physical_device_dispatch_table dispatch_table;
   struct vk_device_extension_table supported_extensions;
   struct vk_properties supported_properties;
   struct vk_features supported_features;
   struct pvr_winsys *ws;
   struct stat primary_stat = { 0 }, render_stat = { 0 };
   char *primary_path;
   char *display_path;
   char *render_path;
   VkResult result;

   render_path = vk_strdup(&instance->vk.alloc,
                           drm_render_device->nodes[DRM_NODE_RENDER],
                           VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!render_path) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto err_out;
   }

   if (instance->vk.enabled_extensions.KHR_display && drm_display_device) {
      display_path = vk_strdup(&instance->vk.alloc,
                               drm_display_device->nodes[DRM_NODE_PRIMARY],
                               VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
      if (!display_path) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto err_vk_free_render_path;
      }
   } else {
      display_path = NULL;
   }

   primary_path = drm_render_device->nodes[DRM_NODE_PRIMARY];
   pdevice->has_primary = false;
   pdevice->primary_devid = 0;
   if (primary_path && !stat(primary_path, &primary_stat)) {
      pdevice->has_primary = true;
      pdevice->primary_devid = primary_stat.st_rdev;
   }

   if (stat(render_path, &render_stat) != 0) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "failed to stat DRM render node %s",
                         render_path);
      goto err_vk_free_display_path;
   }
   pdevice->render_devid = render_stat.st_rdev;

   result =
      pvr_winsys_create(render_path, display_path, true,
                        &instance->vk.alloc, &ws);
   if (result != VK_SUCCESS)
      goto err_vk_free_display_path;

   pdevice->instance = instance;
   pdevice->render_path = render_path;
   pdevice->display_path = display_path;
   pdevice->ws = ws;

   result = ws->ops->device_info_init(ws,
                                      &pdevice->dev_info,
                                      &pdevice->dev_runtime_info);
   if (result != VK_SUCCESS)
      goto err_pvr_winsys_destroy;

   if (!pvr_device_is_conformant(&pdevice->dev_info)) {
#ifndef __ANDROID__
      if (!os_get_option("PVR_I_WANT_A_BROKEN_VULKAN_DRIVER")) {
         result = vk_errorf(instance,
                            VK_ERROR_INCOMPATIBLE_DRIVER,
                            "WARNING: powervr is not a conformant Vulkan "
                            "implementation for %s. Pass "
                            "PVR_I_WANT_A_BROKEN_VULKAN_DRIVER=1 if you know "
                            "what you're doing.",
                            pdevice->dev_info.ident.public_name);
         goto err_pvr_winsys_destroy;
      }
#endif

      vk_warn_non_conformant_implementation("FreePVR");
   }

   /* Setup available memory heaps and types.
    * Expose a DEVICE_LOCAL-only type first (matching stock PowerVR, allowing
    * Android wrappers to skip dma-buf/FD placement for device-only resources
    * and allowing pvrsrvkm to enable GPU SLC caching), followed by the
    * HOST_VISIBLE | HOST_COHERENT type.
    */
   pdevice->memory.memoryHeapCount = 1;
   pdevice->memory.memoryHeaps[0].size = pvr_compute_heap_size(instance);
   pdevice->memory.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;

   pdevice->memory.memoryTypeCount = 2;
   pdevice->memory.memoryTypes[0].propertyFlags =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   pdevice->memory.memoryTypes[0].heapIndex = 0;

   pdevice->memory.memoryTypes[1].propertyFlags =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   pdevice->memory.memoryTypes[1].heapIndex = 0;

   pvr_physical_device_get_supported_extensions(&pdevice->dev_info,
                                                &supported_extensions,
                                                instance);
   pvr_physical_device_get_supported_features(&pdevice->dev_info,
                                              &supported_features);
   if (!pvr_physical_device_get_properties(pdevice, &supported_properties)) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to collect physical device properties");
      goto err_pvr_winsys_destroy;
   }

   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table,
      &pvr_physical_device_entrypoints,
      true);

   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table,
      &wsi_physical_device_entrypoints,
      false);

   result = vk_physical_device_init(&pdevice->vk,
                                    &instance->vk,
                                    &supported_extensions,
                                    &supported_features,
                                    &supported_properties,
                                    &dispatch_table);
   if (result != VK_SUCCESS)
      goto err_pvr_winsys_destroy;

   pvr_physical_device_setup_formats(pdevice);

   pvr_physical_device_setup_uuids(pdevice);

   if (!pvr_physical_device_setup_pipeline_cache(pdevice)) {
      result = vk_errorf(NULL,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to get driver build sha.");
      goto err_vk_physical_device_finish;
   }

   pdevice->vk.supported_sync_types = ws->sync_types;

   pvr_physical_device_init_pdsc(pdevice);

   pdevice->pco_ctx =
      pco_ctx_create(&pdevice->dev_info, &pdevice->dev_runtime_info, NULL);
   if (!pdevice->pco_ctx) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to initialize PCO compiler context");
      goto err_free_pipeline_cache;
   }
   pco_ctx_setup_usclib(pdevice->pco_ctx,
                        pco_usclib_0_nir,
                        sizeof(pco_usclib_0_nir));

   result = pvr_wsi_init(pdevice);
   if (result != VK_SUCCESS) {
      vk_error(instance, result);
      goto err_free_pco_ctx;
   }

   return VK_SUCCESS;

err_free_pco_ctx:
   ralloc_free(pdevice->pco_ctx);

err_free_pipeline_cache:
   pvr_physical_device_free_pipeline_cache(pdevice);

err_vk_physical_device_finish:
   vk_physical_device_finish(&pdevice->vk);

err_pvr_winsys_destroy:
   pvr_winsys_destroy(ws);

err_vk_free_display_path:
   vk_free(&instance->vk.alloc, display_path);

err_vk_free_render_path:
   vk_free(&instance->vk.alloc, render_path);

err_out:
   return result;
}

const static VkQueueFamilyProperties pvr_queue_family_properties = {
   .queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT |
                 VK_QUEUE_TRANSFER_BIT,
   .queueCount = PVR_MAX_QUEUES,
   .timestampValidBits = 0,
   .minImageTransferGranularity = { 1, 1, 1 },
};

void pvr_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice,
   uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2,
                          out,
                          pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);

   vk_outarray_append_typed (VkQueueFamilyProperties2, &out, p) {
      p->queueFamilyProperties = pvr_queue_family_properties;
      if (pdevice->dev_info.ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
         p->queueFamilyProperties.timestampValidBits = 64U;

      vk_foreach_struct (sType, ext, p->pNext) {
         switch (sType) {
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES: {
            VkQueueFamilyGlobalPriorityProperties
               *pvr_queue_global_family_properties =
                  (VkQueueFamilyGlobalPriorityProperties *)ext;
            uint32_t priority_index = 0;

            pvr_queue_global_family_properties->priorities[priority_index++] =
               VK_QUEUE_GLOBAL_PRIORITY_LOW;
            pvr_queue_global_family_properties->priorities[priority_index++] =
               VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
            pvr_queue_global_family_properties->priorityCount = priority_index;
            break;
         }
         default:
            vk_debug_ignored_stype(sType);
            break;
         }
      }
   }
}

void pvr_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   pMemoryProperties->memoryProperties = pdevice->memory;

   vk_foreach_struct (sType, ext, pMemoryProperties->pNext) {
      vk_debug_ignored_stype(sType);
   }
}

VkResult pvr_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
   VkPhysicalDevice physicalDevice,
   uint32_t *pPropertyCount,
   VkCooperativeMatrixPropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixPropertiesKHR,
                          out,
                          pProperties,
                          pPropertyCount);

   /* Shapes that spread evenly over a 128-lane subgroup, with operand types
    * that have a packed dot product. See pco_nir_cmat.c.
    */
   static const struct {
      VkComponentTypeKHR operand;
      VkComponentTypeKHR result;
   } types[] = {
      { VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR },
      { VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR },
      { VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT32_KHR },
   };
   static const uint32_t m_sizes[] = { 16U, 64U };
   static const uint32_t k_sizes[] = { 16U, 32U };

   /* The lowering handles KSize = 32 on every Volcanic core, but only expose it
    * on CSF4 (CXTP) for now.
    */
   const uint32_t cdm_csf = PVR_GET_FEATURE_VALUE(&pdevice->dev_info,
                                                  cdm_control_stream_format,
                                                  5U);
   const uint32_t num_k_sizes = cdm_csf < 5U ? ARRAY_SIZE(k_sizes) : 1U;

   if (!pdevice->vk.supported_extensions.KHR_cooperative_matrix) {
      *pPropertyCount = 0U;
      return VK_SUCCESS;
   }

   for (uint32_t t = 0; t < ARRAY_SIZE(types); t++) {
      for (uint32_t m = 0; m < ARRAY_SIZE(m_sizes); m++) {
         for (uint32_t k = 0; k < num_k_sizes; k++) {
            vk_outarray_append_typed (VkCooperativeMatrixPropertiesKHR,
                                      &out,
                                      p) {
               p->MSize = m_sizes[m];
               p->NSize = 16U;
               p->KSize = k_sizes[k];
               p->AType = types[t].operand;
               p->BType = types[t].operand;
               p->CType = types[t].result;
               p->ResultType = types[t].result;
               p->saturatingAccumulation = VK_FALSE;
               p->scope = VK_SCOPE_SUBGROUP_KHR;
            }
         }
      }
   }

   return vk_outarray_status(&out);
}

#define PER_ARCH_FUNCS(arch)                                                  \
   VkResult pvr_##arch##_create_device(                                       \
      struct pvr_physical_device *physical_device,                            \
      const VkDeviceCreateInfo *pCreateInfo,                                  \
      const VkAllocationCallbacks *pAllocator,                                \
      VkDevice *pDevice);                                                     \
                                                                              \
   void pvr_##arch##_destroy_device(struct pvr_device *device,                \
                                    const VkAllocationCallbacks *pAllocator); \
                                                                              \
   struct pvr_format_table pvr_##arch##_get_format_table(void)

PER_ARCH_FUNCS(rogue);
PER_ARCH_FUNCS(volcanic);

VkResult pvr_CreateDevice(VkPhysicalDevice physicalDevice,
                          const VkDeviceCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkDevice *pDevice)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   enum pvr_device_arch arch = pdevice->dev_info.ident.arch;
   VkResult result = VK_ERROR_INITIALIZATION_FAILED;
   PVR_ARCH_DISPATCH_RET(create_device,
                         arch,
                         result,
                         pdevice,
                         pCreateInfo,
                         pAllocator,
                         pDevice);

   return result;
}

void pvr_DestroyDevice(VkDevice _device,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   enum pvr_device_arch arch = device->pdevice->dev_info.ident.arch;
   PVR_ARCH_DISPATCH(destroy_device, arch, device, pAllocator);
}

static void
pvr_physical_device_setup_formats(struct pvr_physical_device *const pdevice)
{
   enum pvr_device_arch arch = pdevice->dev_info.ident.arch;
   PVR_ARCH_DISPATCH_RET(get_format_table, arch, pdevice->formats);
}

/* Leave this at the very end, to avoid leakage of HW-defs here */
#define PVR_BUILD_ARCH_ROGUE
#include "pvr_border.h"

static unsigned
get_custom_border_color_samplers(const struct pvr_device_info *dev_info)
{
   switch (dev_info->ident.arch) {
   case PVR_DEVICE_ARCH_ROGUE:
      return PVR_BORDER_COLOR_TABLE_NR_CUSTOM_ENTRIES;
   case PVR_DEVICE_ARCH_VOLCANIC:
      return VOLCANIC_BORDER_COLOR_TABLE_NR_ENTRIES -
             PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES;
   default:
      UNREACHABLE("Unsupported architecture");
   }
}
