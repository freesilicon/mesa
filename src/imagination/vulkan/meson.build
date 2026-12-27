# Copyright © 2022 Imagination Technologies Ltd.
# SPDX-License-Identifier: MIT

subdir('pds')

pvr_entrypoints = custom_target(
  'pvr_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['pvr_entrypoints.h', 'pvr_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'pvr',
    '--device-prefix', 'pvr_rogue',
    '--device-prefix', 'pvr_volcanic',
    vulkan_gen_beta_arg,
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

pvr_drirc = custom_target(
  'pvr_drirc',
  input  : [files('pvr_drirc_gen.py'), drirc_gen, '00-pvr-defaults.conf'],
  output : ['pvr_drirc.c', 'pvr_drirc.h'],
  command : [
    prog_python, '@INPUT0@',
    '--import-path', join_paths(dir_source_root, 'src/util'),
    '--drirc-src', '@OUTPUT0@',
    '--drirc-hdr', '@OUTPUT1@',
    '--validate', '@INPUT2@',
  ],
)

pvr_files = files(
  'winsys/powervr/pvr_drm.c',
  'winsys/powervr/pvr_drm_bo.c',
  'winsys/powervr/pvr_drm_job_compute.c',
  'winsys/powervr/pvr_drm_job_null.c',
  'winsys/powervr/pvr_drm_job_render.c',
  'winsys/powervr/pvr_drm_job_transfer.c',
  'winsys/pvr_winsys.c',
  'winsys/pvr_winsys_helper.c',
  'pvr_bo.c',
  'pvr_csb.c',
  'pvr_descriptor_set.c',
  'pvr_device.c',
  'pvr_dump_bo.c',
  'pvr_free_list.c',
  'pvr_formats.c',
  'pvr_image.c',
  'pvr_instance.c',
  'pvr_nir_lower_ycbcr.c',
  'pvr_physical_device.c',
  'pvr_transfer_frag_store.c',
  'pvr_query.c',
  'pvr_robustness.c',
  'pvr_rt_dataset.c',
  'pvr_spm.c',
  'pvr_usc.c',
  'pvr_wsi.c',
  'pvr_utrace.c',
)

if with_platform_android
  pvr_files += files('pvr_android.c')
endif

pvr_includes = [
  include_directories('winsys'),
  libpowervr_pds_includes,
]

pvr_deps = [
  dep_csbgen,
  dep_libdrm,
  dep_valgrind,
  idep_mesautil,
  idep_pco_uscgen_programs,
  idep_pdsc_precomp_programs,
  idep_pvr_driver_ds,
  idep_vulkan_runtime,
  idep_vulkan_util,
  idep_vulkan_wsi,
]

pvr_flags = [
  imagination_c_args,
  no_override_init_args,
]

common_per_arch_files = [
  pvr_entrypoints[0],
  pvr_drirc[1],
  sha1_h,
]

common_per_arch_files += files(
  'pvr_arch_border.c',
  'pvr_arch_cmd_buffer.c',
  'pvr_arch_cmd_query.c',
  'pvr_arch_csb.c',
  'pvr_arch_descriptor_set.c',
  'pvr_arch_device.c',
  'pvr_arch_formats.c',
  'pvr_arch_framebuffer.c',
  'pvr_arch_hw_pass.c',
  'pvr_arch_pass.c',
  'pvr_arch_pipeline.c',
  'pvr_arch_image.c',
  'pvr_arch_job_common.c',
  'pvr_arch_job_compute.c',
  'pvr_arch_job_context.c',
  'pvr_arch_job_render.c',
  'pvr_arch_job_transfer.c',
  'pvr_arch_mrt.c',
  'pvr_arch_queue.c',
  'pvr_arch_query_compute.c',
  'pvr_arch_sampler.c',
  'pvr_arch_spm.c',
  'pvr_arch_tex_state.c',
  'pvr_arch_xfb.c',
)

if with_imagination_srv
  pvr_files += files(
    'winsys/pvrsrvkm/pvr_srv.c',
    'winsys/pvrsrvkm/pvr_srv_bo.c',
    'winsys/pvrsrvkm/pvr_srv_bridge.c',
    'winsys/pvrsrvkm/pvr_srv_job_common.c',
    'winsys/pvrsrvkm/pvr_srv_job_compute.c',
    'winsys/pvrsrvkm/pvr_srv_job_null.c',
    'winsys/pvrsrvkm/pvr_srv_job_render.c',
    'winsys/pvrsrvkm/pvr_srv_job_transfer.c',
    'winsys/pvrsrvkm/pvr_srv_sync.c',
    'winsys/pvrsrvkm/pvr_srv_sync_prim.c',
  )
  common_per_arch_files += files(
    'winsys/pvrsrvkm/pvr_arch_srv_job_compute.c',
    'winsys/pvrsrvkm/pvr_arch_srv_job_render.c',
    'winsys/pvrsrvkm/pvr_arch_srv_job_transfer.c',
  )
  pvr_flags += '-DPVR_SUPPORT_SERVICES_DRIVER'
endif

rogue_files = files(
  'rogue/pvr_blit.c',
  'rogue/pvr_clear.c',
  'rogue/pvr_dump_csb.c',
)

volcanic_files = files(
  'volcanic/pvr_volcanic_border.c',
  'volcanic/pvr_volcanic_cmd_buffer.c',
  'volcanic/pvr_volcanic_csb.c',
  'volcanic/pvr_volcanic_descriptor_set.c',
   'volcanic/pvr_volcanic_device.c',
   'volcanic/pvr_volcanic_draw_attr.c',
   'volcanic/pvr_volcanic_fbcdc.c',
   'volcanic/pvr_volcanic_fbcdc_info.c',
   'volcanic/pvr_volcanic_fbcdc_storage.c',
   'volcanic/pvr_volcanic_formats.c',
  'volcanic/pvr_volcanic_gs.c',
  'volcanic/pvr_volcanic_image.c',
  'volcanic/pvr_volcanic_pass.c',
  'volcanic/pvr_volcanic_pipeline.c',
  'volcanic/pvr_volcanic_queue.c',
  'volcanic/pvr_volcanic_stubs.c',
  'volcanic/pvr_volcanic_tess.c',
  'volcanic/pvr_volcanic_transfer.c',
)

if get_option('freepvr-diag-telemetry')
  volcanic_files += files('volcanic/pvr_volcanic_diag_telemetry.c')
  pvr_flags += '-DPVR_VOLCANIC_DIAG_TELEMETRY'
endif

pvr_volcanic_tess_gen_spv = custom_target(
  'pvr_volcanic_tess_gen.spv',
  input : files('volcanic/pvr_volcanic_tess_gen.cl'),
  output : 'pvr_volcanic_tess_gen.spv',
  command : [
    prog_mesa_clc,
    '-o', '@OUTPUT@', '--depfile', '@DEPFILE@',
    '@INPUT@', '--',
    '-I' + join_paths(meson.project_source_root(), 'include'),
    '-I' + join_paths(meson.project_source_root(), 'src/compiler/libcl'),
    '-I' + join_paths(meson.current_source_dir(), '../pco/usclib'),
    '-I' + join_paths(meson.current_source_dir(), '..'),
    '-I' + join_paths(meson.current_source_dir(), '../include'),
    '-I' + join_paths(meson.current_source_dir(), '../..'),
    '-I' + join_paths(meson.current_build_dir(), '..'),
    cl_args,
  ],
  depends : [pco_pygen_sources, pvr_xml_pack],
  depfile : 'pvr_volcanic_tess_gen.spv.d',
)

pvr_volcanic_tess_gen_spv_h = custom_target(
  'pvr_volcanic_tess_gen_spv.h',
  input : pvr_volcanic_tess_gen_spv,
  output : 'pvr_volcanic_tess_gen_spv.h',
  command : [prog_python, files_xxd, '-b', '@INPUT@', '@OUTPUT@', '--name', 'pvr_volcanic_tess_gen_spv'],
  depend_files : files_xxd,
)

idep_pvr_volcanic_tess_gen_spv = declare_dependency(
  sources : [pvr_volcanic_tess_gen_spv_h],
  include_directories : include_directories('.'),
)

if not prog_glslang.found()
  error('glslangValidator is required to build Imagination Vulkan volcanic blit shaders.')
endif
prog_spirv_opt = find_program('spirv-opt', native : true, required : true)

_pvr_volcanic_blit_shaders = [
  ['pvr_volcanic_blit_vs_spv', 'volcanic/pvr_volcanic_blit.vert', false],
  ['pvr_volcanic_blit_fs_spv', 'volcanic/pvr_volcanic_blit.frag', false],
  ['pvr_volcanic_twiddle_copy_cs_spv', 'volcanic/pvr_volcanic_twiddle_copy.comp', false],
  ['pvr_volcanic_twiddle3d_b2i_cs_spv', 'volcanic/pvr_volcanic_twiddle3d_b2i.comp', true],
  ['pvr_volcanic_fbcdc_i2b_cs_spv', 'volcanic/pvr_volcanic_fbcdc_i2b.comp', true],
  ['pvr_volcanic_fbcdc_i2i_fs_spv', 'volcanic/pvr_volcanic_fbcdc_i2i.frag', false],
]

_pvr_volcanic_blit_spv_inputs = []
_pvr_volcanic_blit_spv_args = []
_pvr_volcanic_blit_idx = 0
foreach s : _pvr_volcanic_blit_shaders
  _name = s[0]
  _src = s[1]
  _opt = s[2]
  _raw_out = _opt ? _name + '.raw.spv' : _name + '.spv'
  _raw = custom_target(
    _raw_out,
    input : files(_src),
    output : _raw_out,
    command : [
      prog_glslang, '-V', '--target-env', 'vulkan1.2',
      glslang_quiet, glslang_depfile,
      '-o', '@OUTPUT@', '@INPUT@',
    ],
    depfile : _raw_out + '.d',
  )
  if _opt
    _spv = custom_target(
      _name + '.spv',
      input : _raw,
      output : _name + '.spv',
      command : [prog_spirv_opt, '-O', '@INPUT@', '-o', '@OUTPUT@'],
    )
  else
    _spv = _raw
  endif
  _pvr_volcanic_blit_spv_inputs += _spv
  _pvr_volcanic_blit_spv_args += ['--shader', _name, '@INPUT@0@@'.format(_pvr_volcanic_blit_idx)]
  _pvr_volcanic_blit_idx += 1
endforeach

pvr_volcanic_blit_spv_h = custom_target(
  'pvr_volcanic_blit_spv.h',
  input : _pvr_volcanic_blit_spv_inputs,
  output : 'pvr_volcanic_blit_spv.h',
  command : [prog_python, files('volcanic/pvr_volcanic_spv_gen.py'), '@OUTPUT@'] + _pvr_volcanic_blit_spv_args,
  depend_files : files('volcanic/pvr_volcanic_spv_gen.py'),
)

idep_pvr_volcanic_blit_spv = declare_dependency(
  sources : [pvr_volcanic_blit_spv_h],
  include_directories : include_directories('.'),
)

powervr_per_arch_libs = []

foreach arch : ['rogue', 'volcanic']
  if arch == 'rogue'
    per_arch_files = common_per_arch_files + rogue_files
  elif arch == 'volcanic'
    per_arch_files = [
      pvr_entrypoints[0],
      pvr_drirc[1],
      sha1_h,
      pvr_volcanic_tess_gen_spv_h,
      pvr_volcanic_blit_spv_h,
    ] + volcanic_files
  endif

  powervr_per_arch_libs += static_library(
    'powervr_@0@'.format(arch),
    per_arch_files,
    include_directories : [
      pvr_includes,
      inc_imagination,
      inc_include,
      inc_src,
    ],
    dependencies : [
      dep_csbgen,
      dep_libdrm,
      dep_valgrind,
      idep_nir_headers,
      idep_pco_uscgen_programs_headers,
      idep_pdsc_precomp_programs_headers,
      idep_pvr_driver_ds_headers,
      idep_vulkan_runtime_headers,
      idep_vulkan_util_headers,
      idep_vulkan_wsi_headers,
    ],
    c_args : [pvr_flags, '-DPVR_BUILD_ARCH_@0@'.format(arch.to_upper())],
    gnu_symbol_visibility : 'hidden',
  )
endforeach


pvr_icd_link_args = vulkan_icd_link_args
pvr_icd_link_depends = vulkan_icd_link_depends
pvr_icd_symbols = vulkan_icd_symbols

if with_platform_android
  pvr_icd_symbols = files('pvr-icd-android-symbols.txt')
  if with_ld_version_script
    pvr_icd_link_args = ['-Wl,--version-script', join_paths(meson.current_source_dir(), 'pvr-android.sym')]
    pvr_icd_link_depends = files('pvr-android.sym')
  endif
endif

if host_machine.system() == 'android'
  pvr_icd_link_args += cc.get_supported_link_arguments(['-Wl,-z,max-page-size=16384'])
endif

libvulkan_powervr_mesa = shared_library(
  'vulkan_powervr_mesa',
  [pvr_files, pvr_entrypoints, pvr_drirc, u_format_pack_h],
  include_directories : [
    pvr_includes,
    inc_imagination,
    inc_include,
    inc_src,
  ],
  link_whole : [powervr_per_arch_libs],
  link_with : [
    libpowervr_common,
    libpowervr_compiler,
    libpowervr_pds,
    libpowervr_pdsc,
    libpowervr_pdsc_precomp,
    libpowervr_uscgen,
    libvulkan_wsi,
  ],
  dependencies : [
    pvr_deps,
    idep_nir_headers,
  ],
  c_args : pvr_flags,
  link_args : [
    pvr_icd_link_args,
    ld_args_build_id,
    ld_args_bsymbolic,
    ld_args_gc_sections
  ],
  link_depends : pvr_icd_link_depends,
  gnu_symbol_visibility : 'hidden',
  install : true,
)

if with_symbols_check
  test(
    'pvr symbols check',
    symbols_check,
    args : [
      '--lib', libvulkan_powervr_mesa,
      '--symbols-file', pvr_icd_symbols,
      symbols_check_args,
    ],
    suite : ['imagination'],
  )
endif

icd_file_name = libname_prefix + 'vulkan_powervr_mesa.' + libname_suffix

powervr_mesa_icd = custom_target(
  'powervr_mesa_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'powervr_mesa_icd.' + vulkan_manifest_suffix,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.4', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', vulkan_icd_lib_path,
    '--icd-filename', icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
  install_dir : with_vulkan_icd_dir,
  install_tag : 'runtime',
  install : true,
)

_dev_icd = custom_target(
  'powervr_mesa_devenv_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'powervr_mesa_devenv_icd.@0@.json'.format(host_machine.cpu()),
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.4', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', meson.current_build_dir(),
    '--icd-filename', icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
)

devenv.append('VK_DRIVER_FILES', _dev_icd.full_path())
