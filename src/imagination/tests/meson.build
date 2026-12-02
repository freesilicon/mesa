# Copyright © 2026 Omamobile Contributors
# SPDX-License-Identifier: MIT

pvr_volcanic_device_info_test = executable(
  'pvr_volcanic_device_info_test',
  files('pvr_volcanic_device_info_test.c'),
  include_directories : [
    inc_imagination,
    inc_include,
    inc_src,
  ],
  link_with : [libpowervr_common],
  dependencies : [dep_csbgen, idep_mesautil],
  c_args : [imagination_c_args, no_override_init_args],
)

test(
  'pvr_volcanic_device_info',
  pvr_volcanic_device_info_test,
  suite : ['imagination'],
)

pvr_volcanic_csbgen_test = executable(
  'pvr_volcanic_csbgen_test',
  [
    files('pvr_volcanic_csbgen_test.c'),
    files('../vulkan/volcanic/pvr_volcanic_csb.c'),
    files('../vulkan/volcanic/pvr_volcanic_formats.c'),
  ],
  include_directories : [
    include_directories('../vulkan'),
    include_directories('../vulkan/winsys'),
    inc_imagination,
    inc_include,
    inc_src,
  ],
  link_with : [libpowervr_common],
  dependencies : [dep_csbgen, idep_mesautil, idep_vulkan_runtime_headers, idep_vulkan_util],
  c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
)

test(
  'pvr_volcanic_csbgen',
  pvr_volcanic_csbgen_test,
  suite : ['imagination', 'csbgen'],
)

pvr_volcanic_compiler_test = executable(
  'pvr_volcanic_compiler_test',
  files('pvr_volcanic_compiler_test.c'),
  include_directories : [
    inc_imagination,
    inc_powervr_compiler,
    inc_include,
    inc_compiler,
    inc_src,
  ],
  link_with : [libpowervr_compiler, libpowervr_common],
  dependencies : [dep_csbgen, idep_nir, idep_mesautil],
  c_args : [imagination_c_args, no_override_init_args],
)

test(
  'pvr_volcanic_compiler',
  pvr_volcanic_compiler_test,
  suite : ['imagination', 'compiler'],
)

if with_imagination_vk and with_tools.contains('drm-shim')
  pvr_volcanic_drm_shim_test = executable(
    'pvr_volcanic_drm_shim_test',
    files('pvr_volcanic_drm_shim_test.c'),
    include_directories : [
      inc_include,
      inc_src,
    ],
    dependencies : [dep_dl],
    c_args : [imagination_c_args, no_override_init_args],
  )

  test(
    'pvr_volcanic_drm_shim',
    pvr_volcanic_drm_shim_test,
    depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
    env : {
      'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
      'VK_DRIVER_FILES' : _dev_icd.full_path(),
      'PVR_SHIM_DEVICE_BVNC' : '71.2.2448.1212',
      'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
      'PVR_IGNORE_FINISHME_WARNINGS' : '1',
    },
    suite : ['imagination', 'drm-shim'],
  )

  vk_volcanic_compute_smoke = executable(
    'vk_volcanic_compute_smoke',
    files('vk_volcanic_compute_smoke.c'),
    include_directories : [
      inc_include,
      inc_src,
    ],
    dependencies : [dep_dl],
    c_args : [imagination_c_args, no_override_init_args],
  )

  test(
    'vk_volcanic_compute_smoke',
    vk_volcanic_compute_smoke,
    args : ['--require-binary'],
    depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
    env : {
      'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
      'VK_DRIVER_FILES' : _dev_icd.full_path(),
      'PVR_SHIM_DEVICE_BVNC' : '71.2.2448.1212',
      'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
      'PVR_IGNORE_FINISHME_WARNINGS' : '1',
    },
    suite : ['imagination', 'drm-shim'],
  )

  vk_volcanic_3d_smoke = executable(
    'vk_volcanic_3d_smoke',
    files('vk_volcanic_3d_smoke.c'),
    include_directories : [
      inc_include,
      inc_src,
    ],
    dependencies : [dep_dl],
    c_args : [imagination_c_args, no_override_init_args],
  )

  test(
    'vk_volcanic_3d_smoke',
    vk_volcanic_3d_smoke,
    args : ['--mode', 'both', '--require-binary'],
    depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
    env : {
      'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
      'VK_DRIVER_FILES' : _dev_icd.full_path(),
      'PVR_SHIM_DEVICE_BVNC' : '71.2.2448.1212',
      'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
      'PVR_IGNORE_FINISHME_WARNINGS' : '1',
    },
    suite : ['imagination', 'drm-shim'],
  )

  test(
    'vk_volcanic_3d_smoke_vbo',
    vk_volcanic_3d_smoke,
    args : ['--mode', 'vbo-color', '--require-binary'],
    depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
    env : {
      'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
      'VK_DRIVER_FILES' : _dev_icd.full_path(),
      'PVR_SHIM_DEVICE_BVNC' : '71.2.2448.1212',
      'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
      'PVR_IGNORE_FINISHME_WARNINGS' : '1',
    },
    suite : ['imagination', 'drm-shim'],
  )

  test(
    'vk_volcanic_3d_smoke_quad',
    vk_volcanic_3d_smoke,
    args : ['--mode', 'quad', '--require-binary'],
    depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
    env : {
      'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
      'VK_DRIVER_FILES' : _dev_icd.full_path(),
      'PVR_SHIM_DEVICE_BVNC' : '71.2.2448.1212',
      'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
      'PVR_IGNORE_FINISHME_WARNINGS' : '1',
    },
    suite : ['imagination', 'drm-shim'],
  )
endif
