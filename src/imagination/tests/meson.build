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

pvr_volcanic_diag_telemetry_test = executable(
  'pvr_volcanic_diag_telemetry_test',
  files('pvr_volcanic_diag_telemetry_test.c'),
  include_directories : [
    include_directories('../vulkan', '../vulkan/volcanic'),
    inc_imagination,
    inc_include,
    inc_src,
  ],
  dependencies : [idep_mesautil],
  c_args : [imagination_c_args, no_override_init_args, '-DPVR_VOLCANIC_DIAG_TELEMETRY'],
)

test(
  'pvr_volcanic_diag_telemetry',
  pvr_volcanic_diag_telemetry_test,
  suite : ['imagination'],
)

pvr_volcanic_draw_attr_test = executable(
  'pvr_volcanic_draw_attr_test',
  [
    files('pvr_volcanic_draw_attr_test.c'),
    files('../vulkan/volcanic/pvr_volcanic_draw_attr.c'),
  ],
  include_directories : [
    include_directories('../vulkan', '../vulkan/volcanic'),
    inc_imagination,
    inc_include,
    inc_src,
  ],
  dependencies : [idep_mesautil],
  c_args : [imagination_c_args, no_override_init_args],
)

test(
  'pvr_volcanic_draw_attr',
  pvr_volcanic_draw_attr_test,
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

pvr_volcanic_fbcdc_test_deps = [dep_csbgen, idep_mesautil, idep_vulkan_runtime_headers, idep_vulkan_util]
pvr_volcanic_fbcdc_test_c_args = [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC']
if with_imagination_vk
  pvr_volcanic_fbcdc_test_deps += [idep_pvr_volcanic_blit_spv]
  pvr_volcanic_fbcdc_test_c_args += ['-DHAVE_PVR_VK_BLIT_SPV=1']
endif

pvr_volcanic_fbcdc_test = executable(
  'pvr_volcanic_fbcdc_test',
  [
    files('pvr_volcanic_fbcdc_test.c'),
    files('../vulkan/volcanic/pvr_volcanic_fbcdc_info.c'),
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
  dependencies : pvr_volcanic_fbcdc_test_deps,
  c_args : pvr_volcanic_fbcdc_test_c_args,
)

test(
  'pvr_volcanic_fbcdc',
  pvr_volcanic_fbcdc_test,
  suite : ['imagination'],
)

pvr_volcanic_srv_3d_test = executable(
  'pvr_volcanic_srv_3d_test',
  [
    files('pvr_volcanic_srv_3d_test.c'),
    files('../vulkan/winsys/pvrsrvkm/pvr_srv_job_render.c'),
    files('../vulkan/volcanic/pvr_volcanic_csb.c'),
    files('../vulkan/volcanic/pvr_volcanic_formats.c'),
  ],
  include_directories : [
    include_directories('../vulkan'),
    include_directories('../vulkan/winsys'),
    include_directories('../vulkan/winsys/pvrsrvkm'),
    inc_imagination,
    inc_include,
    inc_src,
  ],
  link_with : [libpowervr_common],
  dependencies : [dep_csbgen, idep_mesautil, idep_vulkan_runtime_headers, idep_vulkan_util],
  c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
)

test(
  'pvr_volcanic_srv_3d',
  pvr_volcanic_srv_3d_test,
  suite : ['imagination'],
)

pvr_volcanic_srv_pmr_oom_test = executable(
  'pvr_volcanic_srv_pmr_oom_test',
  [
    files('pvr_volcanic_srv_pmr_oom_test.c'),
    files('../vulkan/winsys/pvrsrvkm/pvr_srv_bridge.c'),
  ],
  include_directories : [
    include_directories('../vulkan'),
    include_directories('../vulkan/winsys'),
    include_directories('../vulkan/winsys/pvrsrvkm'),
    inc_imagination,
    inc_include,
    inc_src,
  ],
  dependencies : [dep_libdrm, dep_valgrind, idep_mesautil, idep_vulkan_runtime],
  c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC', '-ffunction-sections'],
  link_args : ['-Wl,--gc-sections,--wrap=drmIoctl'],
)

test(
  'pvr_volcanic_srv_pmr_oom',
  pvr_volcanic_srv_pmr_oom_test,
  suite : ['imagination'],
)

pvr_volcanic_srv_dmabuf_test = executable(
  'pvr_volcanic_srv_dmabuf_test',
  [
    files('pvr_volcanic_srv_dmabuf_test.c'),
    files('../vulkan/winsys/pvrsrvkm/pvr_srv_bo.c'),
  ],
  include_directories : [
    include_directories('../vulkan'),
    include_directories('../vulkan/winsys'),
    include_directories('../vulkan/winsys/pvrsrvkm'),
    inc_imagination,
    inc_include,
    inc_src,
  ],
  dependencies : [dep_libdrm, dep_valgrind, idep_mesautil, idep_vulkan_runtime],
  c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC', '-ffunction-sections'],
  link_args : ['-Wl,--gc-sections'],
)

test(
  'pvr_volcanic_srv_dmabuf',
  pvr_volcanic_srv_dmabuf_test,
  suite : ['imagination'],
)

pvr_volcanic_srv_bo_test = executable(
  'pvr_volcanic_srv_bo_test',
  [
    files('pvr_volcanic_srv_bo_test.c'),
    files('../vulkan/winsys/pvrsrvkm/pvr_srv_bo.c'),
  ],
  include_directories : [
    include_directories('../vulkan'),
    include_directories('../vulkan/winsys'),
    include_directories('../vulkan/winsys/pvrsrvkm'),
    inc_imagination,
    inc_include,
    inc_src,
  ],
  dependencies : [dep_libdrm, dep_valgrind, idep_mesautil, idep_vulkan_runtime],
  c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
)

test(
  'pvr_volcanic_srv_bo',
  pvr_volcanic_srv_bo_test,
  suite : ['imagination'],
)

pvr_volcanic_timeline_wbs_test = executable(
  'pvr_volcanic_timeline_wbs_test',
  files('pvr_volcanic_timeline_wbs_test.c'),
  include_directories : [
    inc_imagination,
    inc_include,
    inc_src,
  ],
  dependencies : [idep_mesautil, idep_vulkan_runtime],
  c_args : [imagination_c_args, no_override_init_args],
)

test(
  'pvr_volcanic_timeline_wbs',
  pvr_volcanic_timeline_wbs_test,
  suite : ['imagination'],
)

pvr_volcanic_dxvk_zink_test = executable(
  'pvr_volcanic_dxvk_zink_test',
  [
    files('pvr_volcanic_dxvk_zink_test.c'),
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
  'pvr_volcanic_dxvk_zink',
  pvr_volcanic_dxvk_zink_test,
  suite : ['imagination'],
)

pvr_volcanic_compiler_test_deps = [
  dep_csbgen,
  idep_nir,
  idep_vtn,
  idep_mesautil,
  idep_pco_uscgen_programs_headers,
]
pvr_volcanic_compiler_test_c_args = [imagination_c_args, no_override_init_args]
if with_imagination_vk
  pvr_volcanic_compiler_test_deps += [idep_pvr_volcanic_tess_gen_spv]
  pvr_volcanic_compiler_test_c_args += ['-DHAVE_PVR_VK_TESS_GEN_SPV=1']
endif

pvr_volcanic_compiler_test = executable(
  'pvr_volcanic_compiler_test',
  files('pvr_volcanic_compiler_test.c', '../pco/pco_robust_test.c'),
  include_directories : [
    inc_imagination,
    inc_powervr_compiler,
    inc_include,
    inc_compiler,
    inc_src,
  ],
  link_with : [libpowervr_compiler, libpowervr_common, libpowervr_uscgen],
  dependencies : pvr_volcanic_compiler_test_deps,
  c_args : pvr_volcanic_compiler_test_c_args,
)

test(
  'pvr_volcanic_compiler',
  pvr_volcanic_compiler_test,
  suite : ['imagination', 'compiler'],
)

pvr_volcanic_coopmat_test = executable(
  'pvr_volcanic_coopmat_test',
  files('pvr_volcanic_coopmat_test.c'),
  include_directories : [
    inc_imagination,
    inc_powervr_compiler,
    inc_include,
    inc_compiler,
    inc_src,
  ],
  link_with : [libpowervr_compiler, libpowervr_common, libpowervr_uscgen],
  dependencies : [
    dep_csbgen,
    idep_nir,
    idep_vtn,
    idep_mesautil,
    idep_pco_uscgen_programs_headers,
  ],
  c_args : [imagination_c_args, no_override_init_args],
)

test(
  'pvr_volcanic_coopmat',
  pvr_volcanic_coopmat_test,
  suite : ['imagination', 'compiler'],
  timeout : 120,
)

if with_imagination_vk
  pvr_srv_sync_test = executable(
    'pvr_srv_sync_test',
    [
      files('pvr_srv_sync_test.c'),
      files('../vulkan/winsys/pvrsrvkm/pvr_srv_sync.c'),
    ],
    include_directories : [
      include_directories('../vulkan'),
      include_directories('../vulkan/winsys'),
      include_directories('../vulkan/winsys/pvrsrvkm'),
      pvr_includes,
      inc_compiler,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    dependencies : [
      dep_csbgen,
      dep_libdrm,
      dep_thread,
      idep_mesautil,
      idep_vulkan_runtime,
      idep_vulkan_wsi_headers,
    ],
    # Fortified headers call __ppoll_chk() instead, which --wrap=ppoll misses.
    c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC', '-U_FORTIFY_SOURCE'],
    link_args : ['-Wl,--gc-sections,--wrap=pthread_cond_broadcast,--wrap=ppoll,--wrap=sched_yield,--wrap=ioctl'],
  )

  test(
    'pvr_srv_sync',
    pvr_srv_sync_test,
    suite : ['imagination'],
  )

  pvr_volcanic_srv_ddk25_abi_test = executable(
    'pvr_volcanic_srv_ddk25_abi_test',
    [
      files('pvr_volcanic_srv_ddk25_abi_test.c'),
      files('../vulkan/winsys/pvrsrvkm/pvr_srv_bridge.c'),
      files('../vulkan/winsys/pvrsrvkm/pvr_srv_job_common.c'),
      files('../vulkan/winsys/pvrsrvkm/pvr_srv_job_compute.c'),
    ],
    include_directories : [
      include_directories('../vulkan'),
      include_directories('../vulkan/winsys'),
      include_directories('../vulkan/winsys/pvrsrvkm'),
      pvr_includes,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    link_with : [libpowervr_common],
    dependencies : [
      dep_csbgen,
      dep_libdrm,
      dep_valgrind,
      idep_mesautil,
      idep_vulkan_runtime,
    ],
    c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
    link_args : ['-Wl,--wrap=drmIoctl'],
  )

  test(
    'pvr_volcanic_srv_ddk25_abi',
    pvr_volcanic_srv_ddk25_abi_test,
    suite : ['imagination'],
  )

  pvr_volcanic_regression_corpus_test = executable(
    'pvr_volcanic_regression_corpus_test',
    [
      files('pvr_volcanic_regression_corpus_test.c'),
      files('../vulkan/volcanic/pvr_volcanic_csb.c'),
      files('../vulkan/volcanic/pvr_volcanic_formats.c'),
      files('../vulkan/volcanic/pvr_volcanic_fbcdc_info.c'),
    ],
    include_directories : [
      include_directories('../vulkan'),
      pvr_includes,
      inc_imagination,
      inc_powervr_compiler,
      inc_include,
      inc_compiler,
      inc_src,
    ],
    link_with : [libpowervr_compiler, libpowervr_common, libpowervr_uscgen],
    dependencies : [
      dep_csbgen,
      dep_libdrm,
      idep_nir,
      idep_vtn,
      idep_mesautil,
      idep_pco_uscgen_programs_headers,
      idep_vulkan_runtime_headers,
      idep_vulkan_wsi_headers,
      idep_vulkan_util,
    ],
    c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
  )

  test(
    'pvr_volcanic_regression_corpus',
    pvr_volcanic_regression_corpus_test,
    suite : ['imagination', 'compiler'],
  )
endif

if with_imagination_vk and with_tools.contains('drm-shim')
  # The generic DRM shim does not implement PRIME. Exercise the real BO
  # cache and map paths with a fixed PRIME handle and observable sync ioctls.
  pvr_drm_bo_reimport_test = executable(
    'pvr_drm_bo_reimport_test',
    files('pvr_drm_bo_reimport_test.c', '../vulkan/winsys/powervr/pvr_drm_bo.c'),
    include_directories : [
      include_directories('../vulkan', '../vulkan/winsys'),
      inc_imagination, inc_include, inc_src,
    ],
    dependencies : [dep_libdrm, dep_valgrind, idep_mesautil, idep_vulkan_runtime],
    c_args : [imagination_c_args, '-ffunction-sections'],
    link_args : ['-Wl,--gc-sections,--wrap=drmPrimeFDToHandle,--wrap=drmIoctl,--wrap=ioctl'],
  )
  test('pvr_drm_bo_reimport', pvr_drm_bo_reimport_test, suite : ['imagination'])

  pvr_volcanic_drm_shim_c_args = [
    imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC',
  ]
  if get_option('freepvr-diag-telemetry')
    pvr_volcanic_drm_shim_c_args += ['-DPVR_VOLCANIC_DIAG_TELEMETRY']
  endif

  pvr_volcanic_drm_shim_test = executable(
    'pvr_volcanic_drm_shim_test',
    files('pvr_volcanic_drm_shim_test.c'),
    include_directories : [
      include_directories('../vulkan'), pvr_includes,
      inc_compiler,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    link_with : [libpowervr_compiler],
    dependencies : [
      dep_csbgen, dep_libdrm, idep_nir, idep_vulkan_wsi_headers,
      dep_dl, dep_valgrind, idep_mesautilformat,
      idep_vulkan_runtime_headers, idep_vulkan_util_headers,
    ],
    c_args : pvr_volcanic_drm_shim_c_args,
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

  pvr_volcanic_matrix_drm_shim_test = executable(
    'pvr_volcanic_matrix_drm_shim_test',
    files('pvr_volcanic_matrix_drm_shim_test.c'),
    include_directories : [
      include_directories('../vulkan'), pvr_includes,
      inc_compiler,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    link_with : [libpowervr_compiler],
    dependencies : [
      dep_csbgen, dep_libdrm, idep_nir, idep_vulkan_wsi_headers,
      dep_dl, dep_valgrind, idep_mesautilformat,
      idep_vulkan_runtime_headers, idep_vulkan_util_headers,
    ],
    c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
  )

  test(
    'pvr_volcanic_matrix_drm_shim',
    pvr_volcanic_matrix_drm_shim_test,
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

  # export_dynamic lets the test's ioctl() and poll() take precedence over the
  # shim's for the driver.
  pvr_volcanic_timestamp_test = executable(
    'pvr_volcanic_timestamp_test',
    files('pvr_volcanic_timestamp_test.c'),
    include_directories : [inc_include, inc_src],
    dependencies : [dep_dl, dep_thread, idep_mesautil],
    c_args : [no_override_init_args],
    export_dynamic : true,
  )

  test(
    'pvr_volcanic_timestamp',
    pvr_volcanic_timestamp_test,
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

  pvr_volcanic_cdm_coalesce_spv = []
  foreach name, defines : {
    'pvr_volcanic_cdm_coalesce_spv' : [],
    'pvr_volcanic_cdm_coalesce_texel_buffer_spv' : [
      '-DSOURCE=utextureBuffer',
      '-DFETCH=texelFetch(src, int(gl_GlobalInvocationID.x)).x',
    ],
    'pvr_volcanic_cdm_coalesce_sampled_image_spv' : [
      '-DSOURCE=utexture2D',
      '-DFETCH=texelFetch(src, ivec2(gl_LocalInvocationID.x), 0).x',
    ],
    'pvr_volcanic_cdm_coalesce_storage_image_spv' : [
      '-DSOURCE=layout(r32ui) readonly uimage2D',
      '-DFETCH=imageLoad(src, ivec2(gl_LocalInvocationID.x)).x',
    ],
    'pvr_volcanic_cdm_coalesce_group_barrier_spv' : ['-DGROUP_BARRIER'],
  }
    pvr_volcanic_cdm_coalesce_spv += custom_target(
      name + '.h',
      input : files('pvr_volcanic_cdm_coalesce.comp'),
      output : name + '.h',
      command : [
        prog_glslang, '-V', '--target-env', 'vulkan1.3', '-x', '--vn', name,
        defines, glslang_quiet, '-o', '@OUTPUT@', '@INPUT@',
      ],
    )
  endforeach

  pvr_volcanic_cdm_coalesce_test = executable(
    'pvr_volcanic_cdm_coalesce_test',
    [files('pvr_volcanic_cdm_coalesce_test.c'), pvr_volcanic_cdm_coalesce_spv],
    include_directories : [
      include_directories('../vulkan'), pvr_includes,
      inc_compiler,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    dependencies : [
      dep_csbgen, dep_libdrm, idep_nir, idep_vulkan_wsi_headers,
      dep_dl, dep_valgrind, idep_mesautilformat,
      idep_vulkan_runtime_headers, idep_vulkan_util_headers,
    ],
    c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
  )

  test(
    'pvr_volcanic_cdm_coalesce',
    pvr_volcanic_cdm_coalesce_test,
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

  pvr_volcanic_compute_overlap_test = executable(
    'pvr_volcanic_compute_overlap_test',
    [files('pvr_volcanic_compute_overlap_test.c'), pvr_volcanic_cdm_coalesce_spv],
    include_directories : [
      include_directories('../vulkan'), pvr_includes,
      inc_compiler,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    dependencies : [
      dep_csbgen, dep_libdrm, idep_nir, idep_vulkan_wsi_headers,
      dep_dl, dep_valgrind, idep_mesautilformat,
      idep_vulkan_runtime_headers, idep_vulkan_util_headers,
    ],
    c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
  )

  test(
    'pvr_volcanic_compute_overlap',
    pvr_volcanic_compute_overlap_test,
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
    'pvr_volcanic_compute_overlap_draw_attr',
    pvr_volcanic_compute_overlap_test,
    depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
    env : {
      'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
      'VK_DRIVER_FILES' : _dev_icd.full_path(),
      'PVR_SHIM_DEVICE_BVNC' : '71.2.2448.1212',
      'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
      'PVR_IGNORE_FINISHME_WARNINGS' : '1',
      'PVR_VOLCANIC_DRAW_ATTR' : '1',
    },
    suite : ['imagination', 'drm-shim'],
  )

  pvr_volcanic_memory_limit_spv = []
  foreach name, defines : {
    'pvr_volcanic_memory_limit_spv' : [],
    'pvr_volcanic_memory_limit_small_spv' : ['-DTILES=7'],
  }
    pvr_volcanic_memory_limit_spv += custom_target(
      name + '.h',
      input : files('pvr_volcanic_memory_limit.comp'),
      output : name + '.h',
      command : [
        prog_glslang, '-V', '--target-env', 'vulkan1.3', '-x', '--vn', name,
        defines, glslang_quiet, '-o', '@OUTPUT@', '@INPUT@',
      ],
    )
  endforeach
  pvr_volcanic_memory_limit_spv += custom_target(
    'pvr_volcanic_memory_limit_no_shmem_spv.h',
    input : files('pvr_volcanic_memory_limit_no_shmem.comp'),
    output : 'pvr_volcanic_memory_limit_no_shmem_spv.h',
    command : [
      prog_glslang, '-V', '--target-env', 'vulkan1.3', '-x', '--vn',
      'pvr_volcanic_memory_limit_no_shmem_spv', glslang_quiet,
      '-o', '@OUTPUT@', '@INPUT@',
    ],
  )

  # export_dynamic lets the test's ioctl() take precedence over the shim's for
  # the driver.
  pvr_volcanic_memory_limit_test = executable(
    'pvr_volcanic_memory_limit_test',
    [files('pvr_volcanic_memory_limit_test.c'), pvr_volcanic_memory_limit_spv],
    include_directories : [
      include_directories('../vulkan'), pvr_includes,
      inc_compiler,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    dependencies : [
      dep_csbgen, dep_libdrm, idep_nir, idep_vulkan_wsi_headers,
      dep_dl, dep_thread, dep_valgrind, idep_mesautilformat,
      idep_vulkan_runtime_headers, idep_vulkan_util_headers,
    ],
    c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
    export_dynamic : true,
  )

  test(
    'pvr_volcanic_memory_limit',
    pvr_volcanic_memory_limit_test,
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

  pvr_volcanic_unfenced_gfx_test = executable(
    'pvr_volcanic_unfenced_gfx_test',
    files('pvr_volcanic_unfenced_gfx_test.c'),
    include_directories : [
      include_directories('../vulkan'), pvr_includes,
      inc_compiler,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    dependencies : [
      dep_csbgen, dep_libdrm, idep_nir, idep_vulkan_wsi_headers,
      dep_dl, dep_thread, dep_valgrind, idep_mesautilformat,
      idep_vulkan_runtime_headers, idep_vulkan_util_headers,
    ],
    c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
    export_dynamic : true,
  )

  test(
    'pvr_volcanic_unfenced_gfx',
    pvr_volcanic_unfenced_gfx_test,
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

  pvr_volcanic_ra_spv = []
  foreach name : ['pvr_volcanic_ra_store', 'pvr_volcanic_ra_unpack']
    pvr_volcanic_ra_spv += custom_target(
      name + '_spv.h',
      input : files(name + '.comp'),
      output : name + '_spv.h',
      command : [
        prog_glslang, '-V', '--target-env', 'vulkan1.3', '-x', '--vn', name + '_spv',
        glslang_quiet, '-o', '@OUTPUT@', '@INPUT@',
      ],
    )
  endforeach

  pvr_volcanic_ra_test = executable(
    'pvr_volcanic_ra_test',
    [files('pvr_volcanic_ra_test.c'), pvr_volcanic_ra_spv],
    include_directories : [inc_include, inc_src],
    dependencies : [dep_dl],
  )

  test(
    'pvr_volcanic_ra',
    pvr_volcanic_ra_test,
    depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
    env : {
      'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
      'VK_DRIVER_FILES' : _dev_icd.full_path(),
      'PVR_SHIM_DEVICE_BVNC' : '71.2.2448.1212',
      'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
      'PVR_IGNORE_FINISHME_WARNINGS' : '1',
    },
    suite : ['imagination', 'drm-shim', 'compiler'],
  )

  pvr_volcanic_missing_binding_spv = []
  foreach stage : ['comp', 'vert', 'frag']
    _name = 'pvr_volcanic_missing_binding_' + stage + '_spv'
    pvr_volcanic_missing_binding_spv += custom_target(
      _name + '.h',
      input : files('pvr_volcanic_missing_binding.' + stage),
      output : _name + '.h',
      command : [
        prog_glslang, '-V', '--target-env', 'vulkan1.3', '-x', '--vn', _name,
        glslang_quiet, '-o', '@OUTPUT@', '@INPUT@',
      ],
    )
  endforeach

  pvr_volcanic_missing_binding_test = executable(
    'pvr_volcanic_missing_binding_test',
    [files('pvr_volcanic_missing_binding_test.c'), pvr_volcanic_missing_binding_spv],
    include_directories : [inc_include, inc_src],
    dependencies : [dep_dl],
  )

  test(
    'pvr_volcanic_missing_binding',
    pvr_volcanic_missing_binding_test,
    depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
    env : {
      'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
      'VK_DRIVER_FILES' : _dev_icd.full_path(),
      'PVR_SHIM_DEVICE_BVNC' : '71.2.2448.1212',
      'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
      'PVR_IGNORE_FINISHME_WARNINGS' : '1',
    },
    suite : ['imagination', 'drm-shim', 'compiler'],
  )

  pvr_volcanic_desc_publish_test = executable(
    'pvr_volcanic_desc_publish_test',
    files('pvr_volcanic_desc_publish_test.c'),
    include_directories : [
      include_directories('../vulkan'), pvr_includes,
      inc_compiler,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    dependencies : [
      dep_csbgen, dep_libdrm, idep_nir, idep_vulkan_wsi_headers,
      dep_dl, dep_valgrind, idep_mesautilformat,
      idep_vulkan_runtime_headers, idep_vulkan_util_headers,
    ],
    c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
  )

  test(
    'pvr_volcanic_desc_publish',
    pvr_volcanic_desc_publish_test,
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

  pvr_volcanic_event_race_test = executable(
    'pvr_volcanic_event_race_test',
    files('pvr_volcanic_event_race_test.c'),
    include_directories : [
      include_directories('../vulkan'), pvr_includes,
      inc_compiler,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    dependencies : [
      dep_csbgen, dep_libdrm, idep_nir, idep_vulkan_wsi_headers,
      dep_dl, dep_thread, dep_valgrind, idep_mesautilformat,
      idep_vulkan_runtime_headers, idep_vulkan_util_headers,
    ],
    c_args : [imagination_c_args, no_override_init_args, '-DPVR_BUILD_ARCH_VOLCANIC'],
  )

  test(
    'pvr_volcanic_event_race',
    pvr_volcanic_event_race_test,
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

  vk_volcanic_coopmat_spv = []
  foreach t : [['f16', 'float16_t', 'float'],
               ['s8', 'int8_t', 'int'],
               ['u8', 'uint8_t', 'uint']]
    _name = 'vk_volcanic_coopmat_@0@_spv'.format(t[0])
    _spv = custom_target(
      _name + '.spv',
      input : files('vk_volcanic_coopmat.comp'),
      output : _name + '.spv',
      command : [
        prog_glslang, '-V', '--target-env', 'vulkan1.3',
        '-DOPERAND=' + t[1], '-DACC=' + t[2],
        glslang_quiet, '-o', '@OUTPUT@', '@INPUT@',
      ],
    )
    vk_volcanic_coopmat_spv += custom_target(
      _name + '.h',
      input : _spv,
      output : _name + '.h',
      command : [prog_python, files_xxd, '-b', '@INPUT@', '@OUTPUT@', '--name', _name],
      depend_files : files_xxd,
    )
  endforeach

  vk_volcanic_coopmat_test = executable(
    'vk_volcanic_coopmat_test',
    [files('vk_volcanic_coopmat_test.c'), vk_volcanic_coopmat_spv],
    include_directories : [
      inc_include,
      inc_src,
    ],
    dependencies : [dep_dl],
    c_args : [imagination_c_args, no_override_init_args],
  )

  # Name, BVNC, and the KSizes to expect.
  foreach t : [['dxt', '71.2.2448.1212', ['16']],
               ['cxtp', '70.3.2448.1042', ['16', '32']],
               ['rogue', '36.53.104.796', []]]
    test(
      'vk_volcanic_coopmat_' + t[0],
      vk_volcanic_coopmat_test,
      args : t[2],
      depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
      env : {
        'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
        'VK_DRIVER_FILES' : _dev_icd.full_path(),
        'PVR_SHIM_DEVICE_BVNC' : t[1],
        'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
        'PVR_IGNORE_FINISHME_WARNINGS' : '1',
      },
      suite : ['imagination', 'drm-shim'],
    )
  endforeach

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

  foreach mode : ['quad', 'pvr02-iadd', 'pvr05-pbe', 'xfb', 'load-texel-etc2', 'msaa4x']
    smoke_env = {
      'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
      'VK_DRIVER_FILES' : _dev_icd.full_path(),
      'PVR_SHIM_DEVICE_BVNC' : '71.2.2448.1212',
      'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
      'PVR_IGNORE_FINISHME_WARNINGS' : '1',
    }
    if mode == 'load-texel-etc2'
      # Noop drm-shim does not execute GPU CDM shaders, so force the CPU
      # transfer fallback for the host-verified ETC2 upload/readback check.
      smoke_env += {'PVR_VOLCANIC_CPU_TRANSFER' : '1'}
    endif
    test(
      'vk_volcanic_3d_smoke_' + mode,
      vk_volcanic_3d_smoke,
      args : ['--mode', mode, '--require-binary'],
      depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
      env : smoke_env,
      suite : ['imagination', 'drm-shim'],
    )
  endforeach

  vk_volcanic_dxvk_zink_smoke = executable(
    'vk_volcanic_dxvk_zink_smoke',
    files('vk_volcanic_dxvk_zink_smoke.c'),
    include_directories : [
      inc_include,
      inc_src,
    ],
    dependencies : [dep_dl],
    c_args : [imagination_c_args, no_override_init_args],
  )

  test(
    'vk_volcanic_dxvk_zink_smoke',
    vk_volcanic_dxvk_zink_smoke,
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

  test(
    'vk_volcanic_dxvk_zink_smoke_cpu_xfer',
    vk_volcanic_dxvk_zink_smoke,
    args : ['--require-binary'],
    depends : [libvulkan_powervr_mesa, libpowervr_noop_drm_shim, _dev_icd],
    env : {
      'LD_PRELOAD' : libpowervr_noop_drm_shim.full_path(),
      'VK_DRIVER_FILES' : _dev_icd.full_path(),
      'PVR_SHIM_DEVICE_BVNC' : '71.2.2448.1212',
      'PVR_I_WANT_A_BROKEN_VULKAN_DRIVER' : '1',
      'PVR_IGNORE_FINISHME_WARNINGS' : '1',
      'PVR_VOLCANIC_CPU_TRANSFER' : '1',
    },
    suite : ['imagination', 'drm-shim'],
  )
endif
