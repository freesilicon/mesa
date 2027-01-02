/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir.c
 *
 * \brief NIR-specific functions.
 */

#include "hwdef/volcanic_hw_defs.h"
#include "pco_volcanic_isa.h"
#include "nir/nir_builder.h"
#include "nir/nir_instr_set.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_range_analysis.h"
#include "nir/nir_xfb_info.h"
#include "pco.h"
#include "pco_internal.h"
#include "pvr_limits.h"
#include "util/set.h"
#include "util/u_dynarray.h"

#include <stdio.h>

/* TODO: Spill only if needed rather than requiring on a threshold. */
/** Shared memory spill threshold (0.0f-1.0f). */
#define PCO_SHMEM_THRESHOLD (0.75f)

/** SPIR-V to NIR options. */
static const struct spirv_to_nir_options spirv_options = {
   .environment = NIR_SPIRV_VULKAN,

   .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .phys_ssbo_addr_format = nir_address_format_2x32bit_global,
   .push_const_addr_format = nir_address_format_32bit_offset,
   .shared_addr_format = nir_address_format_32bit_offset,

   .min_ubo_alignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
   .min_ssbo_alignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
};

/** NIR options. */
static const nir_shader_compiler_options nir_options = {
   .discard_is_demote = true,
   .has_imad32 = true,
   .float_mul_add32 = nir_float_muladd_support_has_ffma |
                      nir_float_muladd_support_fuse,

   .has_f2i32_rtne = true,
   .has_fused_comp_and_csel = true,

   .instance_id_includes_base_index = true,

   .lower_device_index_to_zero = true,

   .lower_fdiv = true,
   .lower_ffract = true,
   .lower_find_lsb = true,
   .lower_fquantize2f16 = true,
   .lower_flrp32 = true,
   .lower_fminmax_signed_zero = true,
   .lower_fmod = true,
   .lower_fpow = true,
   .lower_fsqrt = true,
   .lower_iadd_sat = true,
   .lower_ifind_msb = true,
   .lower_layer_fs_input_to_sysval = true,
   .lower_mul_2x32_64 = true,
   .compact_arrays = true,
   .scalarize_ddx = true,

   .lower_int64_options = ~0U,
   .lower_pack_64_2x32 = true,

   .lower_interpolate_at = true,

   .lower_helper_invocation = true,

   .max_unroll_iterations = 16,
   .max_samples = 4,

   .io_options = nir_io_vectorizer_ignores_types |
                 nir_io_use_frag_result_dual_src_blend,
};

/**
 * \brief Returns the SPIR-V to NIR options.
 *
 * \return The SPIR-V to NIR options.
 */
const struct spirv_to_nir_options *pco_spirv_options(void)
{
   return &spirv_options;
}

/**
 * \brief Returns the NIR options for a PCO compiler
 * context.
 *
 * \return The NIR options.
 */
const nir_shader_compiler_options *pco_nir_options(void)
{
   return &nir_options;
}

void pco_setup_spirv_options(
   UNUSED const struct pvr_device_info *dev_info,
   UNUSED const struct pvr_device_runtime_info *dev_runtime_info,
   struct spirv_to_nir_options *out_spirv_options)
{
   *out_spirv_options = spirv_options;
}

void pco_setup_nir_options(
   const struct pvr_device_info *dev_info,
   UNUSED const struct pvr_device_runtime_info *dev_runtime_info,
   nir_shader_compiler_options *out_nir_options)
{
   *out_nir_options = nir_options;

   if (dev_info && dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      /* Volcanic DXT-48-1536 supports up to 4x MSAA and 128-wide subgroups.
       * Lower complex/unverified ALU ops to verified Volcanic FOP/INT/BIT_LUT16
       * sequences.
       */
      out_nir_options->max_samples =
         PVR_GET_FEATURE_VALUE(dev_info, max_multisample, 4U);
      out_nir_options->has_udot_4x8 = true;
      out_nir_options->has_sdot_4x8 = true;
      out_nir_options->lower_bitfield_extract = true;
      out_nir_options->lower_bitfield_extract8 = true;
      out_nir_options->lower_bitfield_extract16 = true;
      out_nir_options->lower_bitfield_insert = true;
      out_nir_options->lower_bitfield_reverse = true;
      out_nir_options->lower_bit_count = true;
      out_nir_options->lower_ufind_msb = true;
      out_nir_options->lower_mul_high = true;
      out_nir_options->lower_mul_high16 = true;
      out_nir_options->lower_fceil = true;
      out_nir_options->lower_fminmax_signed_zero = false; /* pco_nir_lower_alu */
      out_nir_options->lower_fsqrt = false;
      out_nir_options->lower_fsign = true;
      out_nir_options->lower_isign = true;
      out_nir_options->lower_uadd_sat = true;
      out_nir_options->lower_usub_sat = true;
      out_nir_options->lower_extract_byte = true;
      out_nir_options->lower_extract_word = true;
      out_nir_options->lower_insert_byte = true;
      out_nir_options->lower_insert_word = true;
      out_nir_options->lower_pack_32_2x16 = true;
      out_nir_options->lower_pack_32_2x16_split = true;
      out_nir_options->lower_unpack_32_2x16_split = true;
      out_nir_options->lower_pack_half_2x16 = true;
      out_nir_options->lower_unpack_half_2x16 = true;
      out_nir_options->lower_pack_split = true;
   }
}

static nir_mem_access_size_align
volcanic_mem_access_size_align(nir_intrinsic_op intrin,
                               uint8_t bytes,
                               uint8_t bit_size,
                               uint32_t align_mul,
                               uint32_t align_offset,
                               UNUSED bool offset_is_const,
                               enum gl_access_qualifier access,
                               const void *cb_data)
{
   uint32_t align = nir_combined_align(align_mul, align_offset);
   bool local = *(const bool *)cb_data &&
                (intrin == nir_intrinsic_load_shared ||
                 intrin == nir_intrinsic_store_shared);
   unsigned min_align = intrin == nir_intrinsic_load_ssbo ? 2 : 4;
   if (bytes >= 4 && align >= min_align) {
      unsigned max_components =
         !local && intrin == nir_intrinsic_load_shared && (access & ACCESS_COHERENT) ? 8 : 4;
      return (nir_mem_access_size_align){
         .num_components = MIN2(bytes / 4, max_components),
         .bit_size = 32,
         .align = min_align,
         .shift = nir_mem_access_shift_method_scalar,
      };
   }

   if (local) {
      unsigned elem_bytes = align >= 2 && bytes >= 2 ? 2 : 1;
      return (nir_mem_access_size_align){
         .num_components = 1,
         .bit_size = elem_bytes * 8,
         .align = elem_bytes,
         .shift = nir_mem_access_shift_method_scalar,
      };
   }

   return (nir_mem_access_size_align){
      .num_components = 1,
      .bit_size = 32,
      .align = 4,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

static unsigned
volcanic_lower_bit_size_cb(const nir_instr *instr, UNUSED void *data)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      const nir_op_info *info = &nir_op_infos[alu->op];
      if (info->is_conversion)
         return 0;
      if (alu->def.bit_size == 8 || alu->def.bit_size == 16)
         return 32;
      if (alu->def.bit_size == 1 && info->num_inputs > 0) {
         unsigned src_bits = alu->src[0].src.ssa->bit_size;
         if (src_bits == 8 || src_bits == 16)
            return 32;
      }
      return 0;
   }
   case nir_instr_type_phi: {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      if (phi->def.bit_size == 8 || phi->def.bit_size == 16)
         return 32;
      return 0;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_read_invocation:
      case nir_intrinsic_read_first_invocation:
      case nir_intrinsic_shuffle:
      case nir_intrinsic_shuffle_xor:
      case nir_intrinsic_shuffle_up:
      case nir_intrinsic_shuffle_down:
      case nir_intrinsic_quad_broadcast:
      case nir_intrinsic_quad_swap_horizontal:
      case nir_intrinsic_quad_swap_vertical:
      case nir_intrinsic_quad_swap_diagonal:
      case nir_intrinsic_reduce:
      case nir_intrinsic_inclusive_scan:
      case nir_intrinsic_exclusive_scan:
         if (intr->def.bit_size == 8 || intr->def.bit_size == 16)
            return 32;
         return 0;
      case nir_intrinsic_vote_feq:
      case nir_intrinsic_vote_ieq:
         if (intr->src[0].ssa->bit_size == 8 || intr->src[0].ssa->bit_size == 16)
            return 32;
         return 0;
      default:
         return 0;
      }
   }
   default:
      return 0;
   }
}

static bool
fold_volcanic_upper16_zero_roundtrips(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl (impl, nir) {
      nir_index_ssa_defs(impl);
      if (!impl->ssa_alloc)
         continue;

      unsigned words = BITSET_WORDS(impl->ssa_alloc);
      BITSET_WORD *upper16_zero = calloc(words, sizeof(*upper16_zero));
      if (!upper16_zero)
         continue;

      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || def->bit_size != 32)
               continue;

            bool is_zext16 = false;
            switch (instr->type) {
            case nir_instr_type_load_const: {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               is_zext16 = true;
               for (unsigned c = 0; c < lc->def.num_components; c++) {
                  if (lc->value[c].u32 > 0xffffU) {
                     is_zext16 = false;
                     break;
                  }
               }
               break;
            }
            case nir_instr_type_phi:
               is_zext16 = !exec_list_is_empty(&nir_instr_as_phi(instr)->srcs);
               break;
            case nir_instr_type_alu: {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if ((alu->op == nir_op_u2u32 || alu->op == nir_op_b2i32) &&
                   alu->src[0].src.ssa->bit_size <= 16) {
                  is_zext16 = true;
               } else if (alu->op == nir_op_ushr && nir_src_is_const(alu->src[1].src)) {
                  nir_const_value *shift = nir_src_as_const_value(alu->src[1].src);
                  unsigned shift_bits = alu->src[1].src.ssa->bit_size;
                  is_zext16 = true;
                  for (unsigned c = 0; c < alu->def.num_components; c++) {
                     uint64_t s =
                        nir_const_value_as_uint(shift[alu->src[1].swizzle[c]], shift_bits);
                     if (s < 16U || s >= 32U) {
                        is_zext16 = false;
                        break;
                     }
                  }
               } else if (alu->op == nir_op_iand) {
                  for (unsigned s = 0; s < 2 && !is_zext16; s++) {
                     if (!nir_src_is_const(alu->src[s].src))
                        continue;
                     nir_const_value *mask = nir_src_as_const_value(alu->src[s].src);
                     is_zext16 = true;
                     for (unsigned c = 0; c < alu->def.num_components; c++) {
                        if (mask[alu->src[s].swizzle[c]].u32 > 0xffffU) {
                           is_zext16 = false;
                           break;
                        }
                     }
                  }
               } else if (alu->op == nir_op_mov || alu->op == nir_op_bcsel) {
                  is_zext16 = true;
               }
               break;
            }
            default:
               break;
            }
            if (is_zext16)
               BITSET_SET(upper16_zero, def->index);
         }
      }

      bool changed;
      do {
         pco_diag_inc_iter();
         changed = false;
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               nir_def *def = nir_instr_def(instr);
               if (!def || !BITSET_TEST(upper16_zero, def->index))
                  continue;

               bool keep = true;
               if (instr->type == nir_instr_type_phi) {
                  nir_phi_instr *phi = nir_instr_as_phi(instr);
                  nir_foreach_phi_src (psrc, phi) {
                     if (!BITSET_TEST(upper16_zero, psrc->src.ssa->index)) {
                        keep = false;
                        break;
                     }
                  }
               } else if (instr->type == nir_instr_type_alu) {
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if (alu->op == nir_op_mov) {
                     keep = BITSET_TEST(upper16_zero, alu->src[0].src.ssa->index);
                  } else if (alu->op == nir_op_bcsel) {
                     keep = BITSET_TEST(upper16_zero, alu->src[1].src.ssa->index) &&
                            BITSET_TEST(upper16_zero, alu->src[2].src.ssa->index);
                  }
               }

               if (!keep) {
                  BITSET_CLEAR(upper16_zero, def->index);
                  changed = true;
               }
            }
         }
      } while (changed);

      nir_builder b = nir_builder_create(impl);
      bool impl_changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_u2u32 || alu->def.bit_size != 32 ||
                alu->src[0].src.ssa->bit_size != 16 ||
                nir_def_instr(alu->src[0].src.ssa)->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *narrow = nir_instr_as_alu(nir_def_instr(alu->src[0].src.ssa));
            if (narrow->op != nir_op_u2u16 || narrow->src[0].src.ssa->bit_size != 32 ||
                !BITSET_TEST(upper16_zero, narrow->src[0].src.ssa->index))
               continue;

            nir_def *inner = narrow->src[0].src.ssa;
            b.cursor = nir_before_instr(&alu->instr);
            nir_def *rep;
            if (alu->def.num_components == 1 && inner->num_components == 1 &&
                alu->src[0].swizzle[0] == 0 && narrow->src[0].swizzle[0] == 0) {
               rep = inner;
            } else {
               nir_def *chans[NIR_MAX_VEC_COMPONENTS];
               for (unsigned c = 0; c < alu->def.num_components; c++) {
                  unsigned s = narrow->src[0].swizzle[alu->src[0].swizzle[c]];
                  chans[c] = nir_channel(&b, inner, s);
               }
               rep = nir_vec(&b, chans, alu->def.num_components);
            }
            nir_def_rewrite_uses(&alu->def, rep);
            nir_instr_remove(&alu->instr);
            impl_changed = true;
         }
      }

      free(upper16_zero);
      progress |= nir_progress(impl_changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

static void pco_nir_lower_volcanic_sub32(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_bit_size, volcanic_lower_bit_size_cb, NULL);
   NIR_PASS(_, nir, pco_nir_lower_volcanic_fp16);
   bool folded = false;
   NIR_PASS(folded, nir, fold_volcanic_upper16_zero_roundtrips);
   if (folded) {
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   }
}

/**
 * \brief Returns the GLSL type size.
 *
 * \param[in] type Type.
 * \param[in] bindless Whether the access is bindless.
 * \return The size.
 */
static unsigned glsl_type_size(const struct glsl_type *type, UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/**
 * \brief Returns the vectorization with for a given instruction.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return The vectorization width.
 */
static uint8_t vectorize_filter(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type == nir_instr_type_load_const)
      return 1;

   if (instr->type != nir_instr_type_alu)
      return 0;

   /* TODO */
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   default:
      break;
   }

   /* Basic for now. */
   return 2;
}

/**
 * \brief Filter for fragment shader inputs that need to be scalar.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return True if the instruction was found.
 */
static bool frag_in_scalar_filter(const nir_intrinsic_instr *intr,
                                  const void *data)
{
   nir_shader *nir = (nir_shader *)data;

   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input) {
      return false;
   }

   gl_varying_slot location = nir_intrinsic_io_semantics(intr).location;
   if (location == VARYING_SLOT_POS)
      return true;

   nir_variable *var =
      nir_find_variable_with_location(nir, nir_var_shader_in, location);
   assert(var);

   enum glsl_interp_mode interp_mode = var->data.interpolation;

   if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
      assert(bary);

      interp_mode = nir_intrinsic_interp_mode(bary);
   }

   if (interp_mode == INTERP_MODE_FLAT)
      return true;

   return false;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

/**
 * \brief Checks whether two varying variables are the same.
 *
 * \param[in] out_var The first varying being compared.
 * \param[in] in_var The second varying being compared.
 * \return True if the varyings match.
 */
static bool varyings_match(nir_variable *out_var, nir_variable *in_var)
{
   return in_var->data.location == out_var->data.location &&
          in_var->data.location_frac == out_var->data.location_frac &&
          in_var->type == out_var->type;
}

/**
 * \brief Gather fragment shader data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_fs_data_pass(struct nir_builder *b,
                                nir_intrinsic_instr *intr,
                                void *cb_data)
{
   pco_data *data = cb_data;

   switch (intr->intrinsic) {
   /* Check whether the shader accesses z/w. */
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      unsigned chans = intr->def.num_components;
      assert(component == 2 || chans == 1);

      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component + chans > 3);
      break;
   }

   case nir_intrinsic_load_fs_coeffs_pco: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      b->shader->info.inputs_read |= BITFIELD64_BIT(io_semantics.location);

      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component == 3);
      break;
   }

   case nir_intrinsic_load_blend_const_color_rgba:
   case nir_intrinsic_load_blend_const_color_r_float:
   case nir_intrinsic_load_blend_const_color_g_float:
   case nir_intrinsic_load_blend_const_color_b_float:
   case nir_intrinsic_load_blend_const_color_a_float:
      data->fs.blend_consts_needed |=
         pco_nir_blend_load_to_mask(intr->intrinsic);
      break;

   case nir_intrinsic_load_front_face_op_pco:
      BITSET_SET(b->shader->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      break;

   default:
      break;
   }

   return false;
}

/**
 * \brief Gathers fragment shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_fs_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir, gather_fs_data_pass, nir_metadata_all, data);

   /* If any inputs use smooth shading, then w is needed. */
   if (!data->fs.uses.w) {
      nir_foreach_shader_in_variable (var, nir) {
         if (var->data.interpolation > INTERP_MODE_SMOOTH)
            continue;

         data->fs.uses.w = true;
         break;
      }
   }

   data->fs.uses.fbfetch = nir->info.fs.uses_fbfetch_output;
   data->fs.uses.fbfetch |= data->fs.meta_present.color_write_enable;

   data->fs.uses.sample_shading |= nir->info.fs.uses_sample_shading;
   data->fs.uses.sample_shading |= data->fs.uses.sample_locations;
}

static void gather_vs_xfb_data(nir_shader *nir, pco_vs_data *vs_data)
{
   if (nir->info.internal)
      return;

   nir_gather_xfb_info_from_intrinsics(nir);
   if (!nir->xfb_info)
      return;

   unsigned xfb_info_size = nir_xfb_info_size(nir->xfb_info->output_count);
   vs_data->xfb_info = rzalloc_size(NULL, xfb_info_size);
   memcpy(vs_data->xfb_info, nir->xfb_info, xfb_info_size);
}

/**
 * \brief Gathers vertex shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_vs_data(nir_shader *nir, pco_data *data)
{
   pco_vs_data *vs_data = &data->vs;
   gather_vs_xfb_data(nir, vs_data);

   vs_data->clip_count = nir->info.clip_distance_array_size;
   vs_data->cull_count = nir->info.cull_distance_array_size;
}

/**
 * \brief Gathers compute shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_cs_data(nir_shader *nir, pco_data *data)
{
   for (unsigned u = 0; u < ARRAY_SIZE(data->cs.workgroup_size); ++u)
      data->cs.workgroup_size[u] = nir->info.workgroup_size[u];
}

/**
 * \brief Checks whether a NIR intrinsic op is atomic.
 *
 * \param[in] op The NIR intrinsic op.
 * \return True if the intrinsic op is atomic, else false.
 */
/* TODO: what about emulated atomic ops? */
static inline bool intr_op_is_atomic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_global_atomic_pco:
   case nir_intrinsic_global_atomic_swap_pco:
      return true;

   default:
      break;
   }
   return false;
}

static void gather_common_store_data(nir_intrinsic_instr *intr,
                                     pco_common_data *common)
{
   nir_src *offset_src;
   unsigned num_components;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      offset_src = &intr->src[0];
      num_components = intr->def.num_components;
      break;

   default:
      return;
   }

   if (nir_src_is_const(*offset_src) && common->push_consts.used != ~0U) {
      unsigned offset = nir_src_as_uint(*offset_src);
      common->push_consts.used =
         MAX2(common->push_consts.used, offset + num_components);
   } else {
      common->push_consts.used = ~0U;
   }
}

/**
 * \brief Gather common data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_common_data_pass(UNUSED struct nir_builder *b,
                                    nir_intrinsic_instr *intr,
                                    void *cb_data)
{
   pco_data *data = cb_data;
   data->common.uses.atomics |= intr_op_is_atomic(intr->intrinsic);
   gather_common_store_data(intr, &data->common);

   return false;
}

/**
 * \brief Gathers data common to all shader stages.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_common_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir,
                              gather_common_data_pass,
                              nir_metadata_all,
                              data);

   data->common.scratch = nir->scratch_size;
}

/**
 * \brief Gathers shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_data(nir_shader *nir, pco_data *data)
{
   gather_common_data(nir, data);

   switch (nir->info.stage) {
   case MESA_SHADER_FRAGMENT:
      return gather_fs_data(nir, data);

   case MESA_SHADER_VERTEX:
      return gather_vs_data(nir, data);

   case MESA_SHADER_COMPUTE:
      return gather_cs_data(nir, data);

   default:
      break;
   }

   UNREACHABLE("");
}

static inline bool is_inline_ubo(unsigned desc_set,
                                 unsigned binding,
                                 const pco_common_data *common)
{
   if (desc_set >= ARRAY_SIZE(common->desc_sets))
      return false;

   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   if (!desc_set_data->bindings || binding >= desc_set_data->binding_count)
      return false;

   const pco_binding_data *binding_data = &desc_set_data->bindings[binding];
   return binding_data->is_inline_ubo;
}

static bool should_vectorize_mem_cb(unsigned align_mul,
                                    unsigned align_offset,
                                    unsigned bit_size,
                                    unsigned num_components,
                                    int64_t hole_size,
                                    nir_intrinsic_instr *low,
                                    nir_intrinsic_instr *high,
                                    void *data)
{
   /* Don't bother with derefs, only try to vectorize after we're lowered. */
   switch (low->intrinsic) {
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_ssbo_atomic:

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ubo:

   case nir_intrinsic_store_global:
   case nir_intrinsic_store_ssbo:
      break;

   default:
      return false;
   }

   if (bit_size > 32 || hole_size > 0)
      return false;

   if (!nir_num_components_valid(num_components))
      return false;

   if (low->intrinsic == nir_intrinsic_load_ubo) {
      const pco_common_data *common = data;
      unsigned desc_set;
      unsigned binding;

      nir_scalar scalar = nir_scalar_resolved(low->src[0].ssa, 0);
      if (!nir_scalar_is_const(scalar))
         return false;
      uint32_t packed_desc = nir_scalar_as_uint(scalar);

      pco_unpack_desc(packed_desc, &desc_set, &binding);
      if (desc_set < ARRAY_SIZE(common->desc_sets) &&
          common->desc_sets[desc_set].in_memory)
         return true;
      return !is_inline_ubo(desc_set, binding, common);
   }

   return true;
}

static bool vectorize_short_loads(unsigned align_mul, unsigned align_offset,
                                  unsigned bit_size, unsigned num_components,
                                  int64_t hole_size, nir_intrinsic_instr *low,
                                  nir_intrinsic_instr *high, void *data)
{
   if (low->intrinsic == nir_intrinsic_load_ssbo && bit_size * num_components > 128 &&
       !(bit_size == 32 && num_components == 8 &&
         nir_combined_align(align_mul, align_offset) >= 16 &&
         nir_intrinsic_can_reorder(low) && nir_intrinsic_can_reorder(high)))
      return false;
   return should_vectorize_mem_cb(align_mul, align_offset, bit_size, num_components,
                                  hole_size, low, high, data);
}

struct volcanic_packed_io_ctx {
   bool dwords_only;
   bool local_shmem;
   bool cap_shared_load_64;
};

static bool volcanic_has_loop_shared_load(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         bool in_loop = false;
         for (const nir_cf_node *node = block->cf_node.parent; node;
              node = node->parent) {
            if (node->type == nir_cf_node_loop) {
               in_loop = true;
               break;
            }
         }
         if (!in_loop)
            continue;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_shared)
               return true;
         }
      }
   }
   return false;
}

static bool vectorize_volcanic_packed_io(unsigned align_mul, unsigned align_offset,
                                        unsigned bit_size, unsigned num_components,
                                        int64_t hole_size, nir_intrinsic_instr *low,
                                        UNUSED nir_intrinsic_instr *high,
                                        void *data)
{
   const struct volcanic_packed_io_ctx *ctx = data;
   const bool dwords_only = ctx && ctx->dwords_only;
   const bool cap_shared_load_64 = ctx && ctx->cap_shared_load_64;
   bool shared = low->intrinsic == nir_intrinsic_load_shared ||
                 low->intrinsic == nir_intrinsic_store_shared;
   /* Keep tiled/looping global-backed shared loads with strided alignment
    * capped at 64 bits to limit live-range pressure across FMAs; allow
    * 128-bit vectorization (e.g. 12B vec3 DMA.LD) on flat-local LDMOV and
    * non-tiled global-backed shaders.
    */
   unsigned max_bits = cap_shared_load_64 &&
                       low->intrinsic == nir_intrinsic_load_shared &&
                       !(nir_intrinsic_access(low) & ACCESS_COHERENT) &&
                       nir_combined_align(align_mul, align_offset) < 16 ? 64 : 128;
   unsigned min_align = low->intrinsic == nir_intrinsic_load_ssbo ? 2 : 4;
   return hole_size == 0 && nir_combined_align(align_mul, align_offset) >= min_align &&
          ((!dwords_only && bit_size == 16) || (shared && bit_size == 32)) &&
          bit_size * num_components <= max_bits;
}

struct volcanic_local_addr_base {
   nir_def *a;
   nir_def *b; /* non-NULL iff base is a * b (imad/imul) */
   uint32_t const_off;
   bool is_const;
};

static struct volcanic_local_addr_base
decompose_volcanic_local_addr(nir_def *addr)
{
   uint32_t const_off = 0U;
   nir_def *cur = addr;

   while (cur) {
      nir_scalar s = nir_scalar_resolved(cur, 0);
      if (nir_scalar_is_const(s)) {
         return (struct volcanic_local_addr_base){
            .const_off = const_off + (uint32_t)nir_scalar_as_uint(s),
            .is_const = true,
         };
      }
      if (!nir_scalar_is_alu(s))
         break;

      nir_alu_instr *alu = nir_scalar_as_alu(s);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32)
         break;

      if (alu->op == nir_op_iadd) {
         nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
         if (nir_scalar_is_const(s0) && s1.def->num_components == 1 && s1.comp == 0) {
            const_off += (uint32_t)nir_scalar_as_uint(s0);
            cur = s1.def;
            continue;
         }
         if (nir_scalar_is_const(s1) && s0.def->num_components == 1 && s0.comp == 0) {
            const_off += (uint32_t)nir_scalar_as_uint(s1);
            cur = s0.def;
            continue;
         }
      } else if (alu->op == nir_op_imad) {
         nir_scalar s2 = nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
         if (nir_scalar_is_const(s2)) {
            nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
            nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
            if (s0.def->num_components == 1 && s1.def->num_components == 1 &&
                s0.comp == 0 && s1.comp == 0) {
               return (struct volcanic_local_addr_base){
                  .a = s0.def,
                  .b = s1.def,
                  .const_off = const_off + (uint32_t)nir_scalar_as_uint(s2),
               };
            }
         }
      }
      break;
   }

   return (struct volcanic_local_addr_base){
      .a = cur,
      .const_off = const_off,
   };
}

struct volcanic_local_addr_ctx {
   unsigned base_bytes;
   bool local_ap_atomics;
   bool additive_tag;
};

static bool tag_volcanic_local_address(nir_builder *b, nir_intrinsic_instr *intr,
                                       void *data)
{
   const struct volcanic_local_addr_ctx *ctx = data;
   const unsigned base_bytes = ctx ? ctx->base_bytes : 0U;

   if (intr->intrinsic == nir_intrinsic_shared_atomic ||
       intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
      if (!ctx || !ctx->local_ap_atomics || !base_bytes)
         return false;
      assert(!(base_bytes & 3U));
      assert(!nir_intrinsic_base(intr));
      b->cursor = nir_before_instr(&intr->instr);
      nir_src *offset = nir_get_io_offset_src(intr);
      nir_src_rewrite(offset, nir_iadd_imm(b, offset->ssa, base_bytes / 4U));
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_load_shared &&
       intr->intrinsic != nir_intrinsic_store_shared)
      return false;

   assert(!nir_intrinsic_base(intr));
   b->cursor = nir_before_instr(&intr->instr);
   nir_src *offset = nir_get_io_offset_src(intr);
   nir_def *addr = offset->ssa;
   if (!ctx || !ctx->additive_tag) {
      if (base_bytes)
         addr = nir_iadd_imm(b, addr, base_bytes);
      nir_src_rewrite(offset, nir_ior_imm(b, addr, PCO_VOLCANIC_FLAT_LOCAL_TAG));
      return true;
   }

   /* When base_bytes + ALIGN_POT(shared_size, 16) <= 0x10000, every in-bounds
    * offset has bit 16 clear, so (off + base_bytes) | 0x10000 == off + (base_bytes + 0x10000).
    * Folding the tag into the constant term avoids per-access iadd32 + logical.or.
    */
   const uint32_t folded_base = base_bytes + PCO_VOLCANIC_FLAT_LOCAL_TAG;
   const struct volcanic_local_addr_base parts = decompose_volcanic_local_addr(addr);
   if (parts.is_const) {
      nir_src_rewrite(offset, nir_imm_int(b, folded_base + parts.const_off));
      return true;
   }

   const uint32_t folded = folded_base + parts.const_off;
   nir_def *res = parts.b
      ? nir_imad(b, parts.a, parts.b, nir_imm_int(b, folded))
      : nir_iadd_imm(b, parts.a, folded);
   nir_src_rewrite(offset, res);
   return true;
}

static nir_def *match_packed_index(nir_def *index, nir_op op, uint32_t imm)
{
   if (!nir_def_is_alu(index))
      return NULL;

   nir_alu_instr *alu = nir_def_as_alu(index);
   uint64_t value;
   if (alu->op != op)
      return NULL;
   if (nir_alu_src_comp_get_uint(alu->src[1], 0, &value) && value == imm)
      return alu->src[0].src.ssa;
   if ((nir_op_infos[op].algebraic_properties & NIR_OP_IS_2SRC_COMMUTATIVE) &&
       nir_alu_src_comp_get_uint(alu->src[0], 0, &value) && value == imm)
      return alu->src[1].src.ssa;
   return NULL;
}

static nir_deref_instr *packed_halfword(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return NULL;

   nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
   if (load->intrinsic != nir_intrinsic_load_deref || load->def.bit_size != 16 ||
       load->def.num_components != 1 || !nir_intrinsic_can_reorder(load))
      return NULL;

   nir_deref_instr *elem = nir_src_as_deref(load->src[0]);
   return elem->deref_type == nir_deref_type_array && elem->arr.in_bounds &&
          nir_deref_mode_is(elem, nir_var_mem_ssbo) ? elem : NULL;
}

/* Identify the descriptor-relative base of an array of 34-byte records.
 * Some views of the same descriptor have different struct types.
 */
static nir_deref_instr *volcanic_packed_record_root(nir_deref_instr *record)
{
   if (record->deref_type != nir_deref_type_array || !record->arr.in_bounds ||
       nir_deref_instr_array_stride(record) != 34)
      return NULL;

   nir_deref_instr *records = nir_deref_instr_parent(record);
   if (!records || records->deref_type != nir_deref_type_struct)
      return NULL;
   nir_deref_instr *root = nir_deref_instr_parent(records);
   if (!root || root->deref_type != nir_deref_type_cast || nir_deref_instr_parent(root) ||
       root->cast.align_mul < 4 || root->cast.align_offset % 4 != 0 ||
       !nir_def_is_intrinsic(root->parent.ssa) ||
       nir_def_as_intrinsic(root->parent.ssa)->intrinsic != nir_intrinsic_load_vulkan_descriptor ||
       glsl_get_struct_field_offset(root->type, records->strct.index) != 0)
      return NULL;
   return root;
}

static nir_def *load_volcanic_packed_words(nir_builder *b, nir_deref_instr *root,
                                          nir_def *offset, unsigned words,
                                          enum gl_access_qualifier access)
{
   nir_deref_instr *base = nir_build_deref_cast(b, &root->def, nir_var_mem_ssbo,
                                               glsl_uint8_t_type(), 1);
   nir_deref_instr *ptr = nir_build_deref_ptr_as_array(b, base, offset);
   nir_deref_instr *vec = nir_build_deref_cast_with_alignment(
      b, &ptr->def, nir_var_mem_ssbo, glsl_vector_type(GLSL_TYPE_UINT, words), 0, 2, 0);
   return nir_load_deref_with_access(b, vec, access);
}

/* Combine consecutive payload halfwords before pointer lowering obscures
 * their common base. The burst spans exactly the original accesses.
 */
static bool lower_packed_halfwords(nir_builder *b, nir_intrinsic_instr *intr,
                                   void *data)
{
   nir_deref_instr *first = packed_halfword(&intr->instr);
   if (!first || nir_def_is_unused(&intr->def))
      return false;

   nir_deref_instr *payload = nir_deref_instr_parent(first);
   if (payload->deref_type != nir_deref_type_struct || glsl_get_length(payload->type) != 16 ||
       nir_deref_instr_array_stride(first) != 2)
      return false;

   nir_deref_instr *record = nir_deref_instr_parent(payload);
   if (!record)
      return false;
   nir_deref_instr *root = volcanic_packed_record_root(record);
   if (!root || glsl_get_struct_field_offset(record->type, payload->strct.index) != 2)
      return false;

   nir_def *index = first->arr.index.ssa;
   if (nir_def_num_lsb_zero(data, nir_get_scalar(index, 0)) < 1)
      return false;
   nir_def *byte = match_packed_index(index, nir_op_ushr, 1);
   unsigned limit = byte && match_packed_index(byte, nir_op_iand, 31) &&
      nir_def_num_lsb_zero(data, nir_get_scalar(byte, 0)) >= 3 ? 4 : 2;

   nir_instr *loads[4] = { &intr->instr };
   unsigned found = 1;
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   for (nir_instr *next = nir_instr_next(&intr->instr); next; next = nir_instr_next(next)) {
      nir_deref_instr *elem = packed_halfword(next);
      if (!elem || nir_deref_instr_parent(elem) != payload)
         continue;

      nir_def *at = elem->arr.index.ssa;
      if (found & 1)
         at = match_packed_index(at, nir_op_iadd, 1);
      if (at && found >= 2)
         at = match_packed_index(at, nir_op_ushr, 1);
      if ((found < 2 ? at != index : !at || match_packed_index(at, nir_op_iadd, 4) != byte) ||
          nir_intrinsic_access(nir_instr_as_intrinsic(next)) != access)
         break;

      loads[found++] = next;
      if (found == limit)
         break;
   }
   unsigned words = found / 2;
   if (!words)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *record_offset = nir_imul_imm(b, record->arr.index.ssa, 34);
   nir_def *payload_offset = words == 2 ? byte : nir_ishl_imm(b, index, 1);
   nir_def *offset = nir_iadd(b, record_offset, nir_iadd_imm(b, payload_offset, 2));
   nir_def *burst = load_volcanic_packed_words(b, root, offset, words, access);
   for (unsigned i = 0; i < words; i++) {
      nir_def *word = nir_channel(b, burst, i);
      nir_def_rewrite_uses(nir_instr_def(loads[2 * i]), nir_u2u16(b, word));
      nir_def_rewrite_uses(nir_instr_def(loads[2 * i + 1]), nir_u2u16(b, nir_ushr_imm(b, word, 16)));
   }

   /* Here both the header and the payload execute in the same block of
    * an unguarded shader. The payload proves the four-byte header fetch
    * is in bounds, including when the header is the last half of a page.
    */
   if (b->shader->info.shared_size >= 8192)
      return true;
   nir_foreach_instr_safe(instr, intr->instr.block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *header = nir_instr_as_intrinsic(instr);
      if (header->intrinsic != nir_intrinsic_load_deref ||
          header->def.bit_size != 16 || header->def.num_components != 1 ||
          nir_def_is_unused(&header->def) ||
          nir_intrinsic_access(header) != access)
         continue;
      nir_deref_instr *field = nir_src_as_deref(header->src[0]);
      if (field->deref_type != nir_deref_type_struct)
         continue;
      nir_deref_instr *header_record = nir_deref_instr_parent(field);
      if (!header_record)
         continue;
      nir_deref_instr *header_root = volcanic_packed_record_root(header_record);
      if (!header_root || header_root->parent.ssa != root->parent.ssa ||
          header_record->arr.index.ssa != record->arr.index.ssa ||
          glsl_get_struct_field_offset(header_record->type, field->strct.index) != 0)
         continue;

      b->cursor = nir_before_instr(instr);
      nir_def *header_offset = nir_imul_imm(b, header_record->arr.index.ssa, 34);
      nir_def *word = load_volcanic_packed_words(b, header_root, header_offset, 1, access);
      nir_def_rewrite_uses(&header->def, nir_u2u16(b, word));
   }
   return true;
}

static bool pco_nir_has_wg_barrier_cb(UNUSED nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      void *cb_data)
{
   bool *has_barrier = cb_data;
   if (intr->intrinsic == nir_intrinsic_mutex_pco ||
       (intr->intrinsic == nir_intrinsic_barrier &&
        nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP)) {
      *has_barrier = true;
   }
   return false;
}

static bool pco_nir_is_volcanic_multi_slot_barrier(const pco_ctx *ctx,
                                                   nir_shader *nir,
                                                   const pco_data *data)
{
   if (!ctx->dev_info ||
       ctx->dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC ||
       nir->info.stage != MESA_SHADER_COMPUTE || nir->info.internal) {
      return false;
   }

   unsigned wg_size = nir->info.workgroup_size[0] *
                      nir->info.workgroup_size[1] *
                      nir->info.workgroup_size[2];
   if (wg_size && wg_size <= pco_ctx_subgroup_size(ctx))
      return false;

   if (data && data->common.uses.barriers)
      return true;

   bool has_barrier = false;
   nir_shader_intrinsics_pass(nir,
                              pco_nir_has_wg_barrier_cb,
                              nir_metadata_all,
                              &has_barrier);
   return has_barrier;
}

static bool
volcanic_cf_list_has_barrier(const struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_barrier ||
                intr->intrinsic == nir_intrinsic_mutex_pco)
               return true;
         }
      } else if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         if (volcanic_cf_list_has_barrier(&nif->then_list) ||
             volcanic_cf_list_has_barrier(&nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         if (volcanic_cf_list_has_barrier(&nir_cf_node_as_loop(node)->body))
            return true;
      }
   }
   return false;
}

static bool
volcanic_cf_list_has_loop(const struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         if (volcanic_cf_list_has_loop(&nif->then_list) ||
             volcanic_cf_list_has_loop(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
volcanic_loop_has_indirect_func_temp(nir_loop *loop)
{
   if (volcanic_cf_list_has_loop(&loop->body))
      return false;

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref &&
             intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (deref &&
             nir_deref_mode_is(deref, nir_var_function_temp) &&
             nir_deref_instr_has_indirect(deref))
            return true;
      }
   }

   return false;
}

static void
volcanic_collect_loops(const struct exec_list *list, struct util_dynarray *loops)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         volcanic_collect_loops(&nif->then_list, loops);
         volcanic_collect_loops(&nif->else_list, loops);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         util_dynarray_append(loops, loop);
         volcanic_collect_loops(&loop->body, loops);
      }
   }
}

/* On multi-slot barrier shaders, full unrolling is disabled to contain code size
 * and register pressure across barriers. Unroll only small bounded inner loops
 * that indirectly index function_temp arrays before indirect deref lowering
 * expands them into wide mux trees.
 */
static bool
volcanic_unroll_small_indirect_temp_loops(nir_shader *nir)
{
   struct saved_loop_ctl {
      nir_loop *loop;
      nir_loop_control control;
   };
   struct util_dynarray saved = UTIL_DYNARRAY_INIT;
   struct util_dynarray loops = UTIL_DYNARRAY_INIT;
   bool has_candidate = false;

   unsigned wg_size = nir->info.workgroup_size[0] *
                      nir->info.workgroup_size[1] *
                      nir->info.workgroup_size[2];
   bool tight_multi_slot_wg = nir->info.workgroup_size_variable || wg_size > 256U;

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_loop_analysis,
                           nir_var_function_temp, 0);
      volcanic_collect_loops(&impl->body, &loops);
      util_dynarray_foreach(&loops, nir_loop *, loop_ptr) {
         nir_loop *loop = *loop_ptr;
         if (loop->control == nir_loop_control_dont_unroll)
            continue;

         bool trivial_single =
            loop->info && !loop->info->complex_loop &&
            loop->info->exact_trip_count_known &&
            loop->info->max_trip_count <= 1U &&
            !volcanic_cf_list_has_loop(&loop->body) &&
            !volcanic_cf_list_has_barrier(&loop->body);
         bool qual = loop->info &&
                     !loop->info->complex_loop &&
                     loop->info->exact_trip_count_known &&
                     (trivial_single ||
                      (loop->info->max_trip_count <= 8U &&
                       volcanic_loop_has_indirect_func_temp(loop) &&
                       (!tight_multi_slot_wg ||
                        (loop->info->max_trip_count <= 2U &&
                         loop->info->instr_cost <= 32U &&
                         !volcanic_cf_list_has_barrier(&loop->body)))));
         if (qual) {
            has_candidate = true;
         } else {
            struct saved_loop_ctl entry = {
               .loop = loop,
               .control = loop->control,
            };
            util_dynarray_append(&saved, entry);
            loop->control = nir_loop_control_dont_unroll;
         }
      }
      util_dynarray_clear(&loops);
   }
   util_dynarray_fini(&loops);

   bool progress = false;
   if (has_candidate)
      progress = nir_opt_loop_unroll(nir);

   util_dynarray_foreach(&saved, struct saved_loop_ctl, entry) {
      entry->loop->control = entry->control;
   }
   util_dynarray_fini(&saved);
   return progress;
}

/* Unroll innermost constant-bound loops up to 32 iterations when they
 * indirectly index function_temp arrays, preventing lower_indirect_derefs
 * from exploding into bcsel mux trees and occupancy-killing TEMP counts.
 */
static bool volcanic_cse_dynamic_shift_masks(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || nir->info.internal)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      bool changed = false;
      nir_builder b = nir_builder_create(impl);
      struct hash_table_u64 *counts = _mesa_hash_table_u64_create(NULL);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu) continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_ushr && alu->op != nir_op_ishr && alu->op != nir_op_ishl)
               continue;
            nir_def *sh = alu->src[1].src.ssa;
            if (sh->bit_size != 32 || sh->num_components != 1) continue;
            nir_instr *si = nir_def_instr(sh);
            if (si->type == nir_instr_type_load_const) continue;
            if (si->type == nir_instr_type_alu &&
                nir_instr_as_alu(si)->op == nir_op_iand) {
               nir_alu_instr *aa = nir_instr_as_alu(si);
               if (nir_src_is_const(aa->src[1].src) && nir_src_as_uint(aa->src[1].src) <= 31U)
                  continue;
            }
            uintptr_t c = (uintptr_t)_mesa_hash_table_u64_search(counts, (uintptr_t)sh);
            _mesa_hash_table_u64_insert(counts, (uintptr_t)sh, (void *)(c + 1));
         }
      }
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu) continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_ushr && alu->op != nir_op_ishr && alu->op != nir_op_ishl)
               continue;
            nir_def *sh = alu->src[1].src.ssa;
            if ((uintptr_t)_mesa_hash_table_u64_search(counts, (uintptr_t)sh) < 2)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *masked = nir_iand_imm(&b, sh, 31U);
            nir_src_rewrite(&alu->src[1].src, masked);
            changed = true;
         }
      }
      _mesa_hash_table_u64_destroy(counts);
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool volcanic_unroll_indirect_func_temp_loops(nir_shader *nir)
{
   bool marked = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_loop_analysis, nir_var_all);
      nir_foreach_block (block, impl) {
         nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
         if (!prev || prev->type != nir_cf_node_loop)
            continue;
         nir_loop *loop = nir_cf_node_as_loop(prev);
         if (loop->control == nir_loop_control_none &&
             loop->info && !loop->info->complex_loop &&
             loop->info->exact_trip_count_known &&
             loop->info->max_trip_count <= 32U &&
             loop->info->instr_cost <= 64U &&
             !volcanic_cf_list_has_loop(&loop->body) &&
             !volcanic_cf_list_has_barrier(&loop->body) &&
             volcanic_loop_has_indirect_func_temp(loop)) {
            loop->control = nir_loop_control_unroll;
            marked = true;
         }
      }
   }
   return marked ? nir_opt_loop_unroll(nir) : false;
}

/* A constant UBO offset lets the graphics pipeline stage the load in SH.
 * Look for a direct induction-variable subscript before lowering derefs.
 */
static bool volcanic_loop_indexes_ubo(nir_loop *loop)
{
   nir_foreach_block_in_cf_node (block, &loop->cf_node) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;

         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->deref_type != nir_deref_type_array ||
             !nir_deref_mode_is(deref, nir_var_mem_ubo))
            continue;

         const struct hash_entry *entry = _mesa_hash_table_search(
            loop->info->induction_vars, deref->arr.index.ssa);
         if (!entry)
            continue;

         const nir_loop_induction_variable *iv = entry->data;
         if (nir_src_is_const(*iv->init_src) &&
             nir_src_is_const(iv->update_src->src))
            return true;
      }
   }
   return false;
}

/* After ordinary unrolling, allow one extra bounded expansion for fragment
 * UBO reads. Keep the estimated cost below twice the normal 16 * 26
 * budget. Count the final iteration too: a bottom-tested loop executes
 * its body once more than it takes the back edge.
 */

static bool
volcanic_instr_is_pure_for_if_fuse(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
      return true;
   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      /* Only allow explicit-LOD / non-implicit-derivative fetches. */
      return tex->op == nir_texop_txd || tex->op == nir_texop_txl ||
             tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms ||
             tex->op == nir_texop_txs || tex->op == nir_texop_query_levels ||
             tex->op == nir_texop_tg4;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_input:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_barycentric_centroid:
      case nir_intrinsic_load_barycentric_sample:
      case nir_intrinsic_load_barycentric_at_offset:
      case nir_intrinsic_load_barycentric_at_sample:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_front_face:
      case nir_intrinsic_load_sample_id:
      case nir_intrinsic_load_sample_mask_in:
      case nir_intrinsic_load_layer_id:
      case nir_intrinsic_load_primitive_id:
      case nir_intrinsic_load_subgroup_id:
      case nir_intrinsic_load_vulkan_descriptor:
      case nir_intrinsic_vulkan_resource_index:
      case nir_intrinsic_vulkan_resource_reindex:
         return true;
      case nir_intrinsic_load_deref: {
         nir_variable *v = nir_intrinsic_get_var(intr, 0);
         return v && (v->data.mode == nir_var_shader_in ||
                      v->data.mode == nir_var_uniform ||
                      v->data.mode == nir_var_mem_ubo ||
                      v->data.mode == nir_var_mem_push_const);
      }
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static bool
volcanic_cf_list_is_pure_for_if_fuse(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, cf, node, list) {
      if (cf->type == nir_cf_node_block) {
         nir_block *b = nir_cf_node_as_block(cf);
         if (nir_block_ends_in_jump(b))
            return false;
         nir_foreach_instr(instr, b) {
            if (!volcanic_instr_is_pure_for_if_fuse(instr))
               return false;
         }
      } else if (cf->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(cf);
         if (!volcanic_cf_list_is_pure_for_if_fuse(&nif->then_list) ||
             !volcanic_cf_list_is_pure_for_if_fuse(&nif->else_list))
            return false;
      } else {
         return false;
      }
   }
   return true;
}

struct if_fuse_def_set {
   struct set *defs;
   bool conflict;
};

static bool
if_fuse_check_src(nir_src *src, void *state)
{
   struct if_fuse_def_set *s = state;
   if (_mesa_set_search(s->defs, src->ssa)) {
      s->conflict = true;
      return false;
   }
   return true;
}

static bool
if_fuse_collect_def(nir_def *def, void *state)
{
   _mesa_set_add(state, def);
   return true;
}

static bool
volcanic_if_uses_defs(nir_if *nif, struct set *defs)
{
   struct if_fuse_def_set state = { .defs = defs, .conflict = false };
   nir_foreach_block_in_cf_node(b, &nif->cf_node) {
      nir_foreach_instr(instr, b) {
         if (!nir_foreach_src(instr, if_fuse_check_src, &state))
            return true;
      }
      nir_if *sub = nir_block_get_following_if(b);
      if (sub && _mesa_set_search(defs, sub->condition.ssa))
         return true;
   }
   return state.conflict;
}

static bool
volcanic_def_is_phi_in_block(nir_def *def, nir_block *block)
{
   nir_instr *parent = nir_def_instr(def);
   return parent->type == nir_instr_type_phi && parent->block == block;
}

static bool
volcanic_if_uses_any_phi(nir_if *nif, nir_block *after1)
{
   nir_foreach_phi(phi, after1) {
      nir_foreach_use_including_if(use, &phi->def) {
         nir_cf_node *n = &nir_src_get_block(use)->cf_node;
         while (n) {
            if (n == &nif->cf_node)
               return true;
            n = n->parent;
         }
      }
   }
   return false;
}

/* Fuse pure same-condition nir_if pairs separated only by pure, independent
 * CF nodes.  Recreates the second if's merge-block phis at the head of the
 * first if's merge block using exact then/else predecessors after reinsert.
 */
static bool
volcanic_fuse_same_cond_ifs_in_list(nir_shader *nir, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, cf, node, list) {
      if (cf->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(cf);
         progress |= volcanic_fuse_same_cond_ifs_in_list(nir, &nif->then_list);
         progress |= volcanic_fuse_same_cond_ifs_in_list(nir, &nif->else_list);
      } else if (cf->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(cf);
         progress |= volcanic_fuse_same_cond_ifs_in_list(nir, &loop->body);
         if (nir_loop_has_continue_construct(loop))
            progress |= volcanic_fuse_same_cond_ifs_in_list(nir, &loop->continue_list);
      }
   }

   struct set *mid_defs = _mesa_pointer_set_create(NULL);
   bool local_prog;
   do {
      local_prog = false;
      foreach_list_typed(nir_cf_node, cf1, node, list) {
         if (cf1->type != nir_cf_node_if)
            continue;
         nir_if *first = nir_cf_node_as_if(cf1);
         if (!volcanic_cf_list_is_pure_for_if_fuse(&first->then_list) ||
             !volcanic_cf_list_is_pure_for_if_fuse(&first->else_list))
            continue;

         nir_block *after1 = nir_cf_node_as_block(nir_cf_node_next(cf1));
         if (nir_block_ends_in_jump(after1))
            continue;
         _mesa_set_clear(mid_defs, NULL);
         bool mid_ok = true;
         nir_foreach_instr(instr, after1) {
            if (instr->type == nir_instr_type_phi)
               continue;
            if (!volcanic_instr_is_pure_for_if_fuse(instr)) {
               mid_ok = false;
               break;
            }
            nir_foreach_def(instr, if_fuse_collect_def, mid_defs);
         }
         if (!mid_ok)
            continue;

         nir_cf_node *cur = nir_cf_node_next(&after1->cf_node);
         while (cur) {
            if (cur->type == nir_cf_node_if) {
               nir_if *cand = nir_cf_node_as_if(cur);
               if (cand->condition.ssa == first->condition.ssa &&
                   volcanic_cf_list_is_pure_for_if_fuse(&cand->then_list) &&
                   volcanic_cf_list_is_pure_for_if_fuse(&cand->else_list) &&
                   !volcanic_if_uses_defs(cand, mid_defs) &&
                   !volcanic_if_uses_any_phi(cand, after1)) {
                  nir_block *after2 = nir_cf_node_as_block(nir_cf_node_next(cur));
                  nir_block *t1_last = nir_if_last_then_block(first);
                  nir_block *e1_last = nir_if_last_else_block(first);
                  nir_block *t2_last = nir_if_last_then_block(cand);
                  nir_block *e2_last = nir_if_last_else_block(cand);

                  struct saved_phi {
                     nir_phi_instr *phi;
                     nir_def *then_val;
                     nir_def *else_val;
                  };
                  struct util_dynarray phis = UTIL_DYNARRAY_INIT;
                  bool phis_ok = true;
                  nir_foreach_phi(phi, after2) {
                     nir_phi_src *ts = nir_phi_get_src_from_block(phi, t2_last);
                     nir_phi_src *es = nir_phi_get_src_from_block(phi, e2_last);
                     if (!ts || !es ||
                         _mesa_set_search(mid_defs, ts->src.ssa) ||
                         _mesa_set_search(mid_defs, es->src.ssa) ||
                         volcanic_def_is_phi_in_block(ts->src.ssa, after1) ||
                         volcanic_def_is_phi_in_block(es->src.ssa, after1)) {
                        phis_ok = false;
                        break;
                     }
                     struct saved_phi sp = {
                        .phi = phi,
                        .then_val = ts->src.ssa,
                        .else_val = es->src.ssa,
                     };
                     util_dynarray_append(&phis, sp);
                  }
                  if (!phis_ok) {
                     util_dynarray_fini(&phis);
                     break;
                  }

                  nir_cf_list t_list, e_list;
                  nir_cf_extract(&t_list, nir_before_cf_list(&cand->then_list),
                                 nir_after_cf_list(&cand->then_list));
                  nir_cf_extract(&e_list, nir_before_cf_list(&cand->else_list),
                                 nir_after_cf_list(&cand->else_list));

                  nir_cf_reinsert(&t_list, nir_after_block(t1_last));
                  nir_cf_reinsert(&e_list, nir_after_block(e1_last));

                  nir_block *new_t_last = nir_if_last_then_block(first);
                  nir_block *new_e_last = nir_if_last_else_block(first);

                  util_dynarray_foreach(&phis, struct saved_phi, sp) {
                     nir_phi_instr *np = nir_phi_instr_create(nir);
                     nir_def_init(&np->instr, &np->def,
                                  sp->phi->def.num_components,
                                  sp->phi->def.bit_size);
                     nir_phi_instr_add_src(np, new_t_last, sp->then_val);
                     nir_phi_instr_add_src(np, new_e_last, sp->else_val);
                     nir_instr_insert(nir_before_block(after1), &np->instr);
                     nir_def_rewrite_uses(&sp->phi->def, &np->def);
                     nir_instr_remove(&sp->phi->instr);
                  }
                  util_dynarray_fini(&phis);

                  nir_cf_node_remove(&cand->cf_node);
                  local_prog = true;
                  progress = true;
                  break;
               }
               if (!volcanic_cf_list_is_pure_for_if_fuse(&cand->then_list) ||
                   !volcanic_cf_list_is_pure_for_if_fuse(&cand->else_list))
                  break;
               nir_foreach_block_in_cf_node(b, cur) {
                  nir_foreach_instr(instr, b)
                     nir_foreach_def(instr, if_fuse_collect_def, mid_defs);
               }
            } else if (cur->type == nir_cf_node_block) {
               nir_block *b = nir_cf_node_as_block(cur);
               if (nir_block_ends_in_jump(b))
                  break;
               bool ok = true;
               nir_foreach_instr(instr, b) {
                  if (!volcanic_instr_is_pure_for_if_fuse(instr)) {
                     ok = false;
                     break;
                  }
                  nir_foreach_def(instr, if_fuse_collect_def, mid_defs);
               }
               if (!ok)
                  break;
            } else {
               break;
            }
            cur = nir_cf_node_next(cur);
         }
         if (local_prog)
            break;
      }
   } while (local_prog);

   _mesa_set_destroy(mid_defs, NULL);
   return progress;
}

static bool
volcanic_fuse_same_cond_ifs(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (volcanic_fuse_same_cond_ifs_in_list(nir, &impl->body)) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }
   return progress;
}

static bool volcanic_unroll_fragment_ubo_loop(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_loop_analysis,
                        nir->options->force_indirect_unrolling,
                        (int)nir->options->force_indirect_unrolling_sampler);

   nir_foreach_block (block, impl) {
      nir_loop *loop = nir_block_get_following_loop(block);
      if (!loop || block->cf_node.parent->type != nir_cf_node_function ||
          loop->control != nir_loop_control_none)
         continue;

      const nir_loop_info *info = loop->info;
      if (!info || info->complex_loop || !info->exact_trip_count_known ||
          !info->flattens_all_control_flow || info->max_trip_count >= 8 ||
          info->instr_cost > 768 / (info->max_trip_count + 1) ||
          volcanic_cf_list_has_loop(&loop->body) ||
          !volcanic_loop_indexes_ubo(loop))
         continue;

      loop->control = nir_loop_control_unroll;
      return nir_opt_loop_unroll(nir);
   }
   return false;
}

/* For i = local_index; i < N; i += group_size, all lanes take exactly
 * N / group_size trips if N is a whole number of groups. Batch four
 * iterations at a time to amortize the loop test without full expansion.
 */
static bool volcanic_batch_lane_loop(nir_block *pre, nir_loop *loop, unsigned step)
{
   if (!step || loop->control != nir_loop_control_none ||
       nir_loop_has_continue_construct(loop) || !nir_loop_has_back_edge(loop))
      return false;

   nir_block *header = nir_loop_first_block(loop);
   nir_block *body = nir_loop_last_block(loop);
   nir_if *nif = nir_block_get_following_if(header);
   if (!nif || nir_cf_node_next(&nif->cf_node) != &body->cf_node ||
       !nir_block_ends_in_break(nir_if_first_then_block(nif)) ||
       nir_if_first_else_block(nif) != nir_if_last_else_block(nif) ||
       !exec_list_is_empty(&nir_if_first_else_block(nif)->instr_list) ||
       nir_block_ends_in_jump(body) || nir_block_num_preds(header) != 2 ||
       !nir_def_is_alu(nif->condition.ssa))
      return false;

   nir_alu_instr *cmp = nir_def_as_alu(nif->condition.ssa);
   if (cmp->op != nir_op_uge || !nir_src_is_const(cmp->src[1].src))
      return false;
   nir_def *iv = cmp->src[0].src.ssa;
   if (!nir_def_is_phi(iv) || nir_def_instr(iv)->block != header ||
       iv->bit_size != 32 || iv->num_components != 1)
      return false;

   /* Only intercept longer loops within the usual full-unroll budget.
    * At most 16 single-slot strides plus the lane fits easily in u32.
    */
   const unsigned limit = nir_alu_src_as_uint(cmp->src[1]);
   if (limit % (4 * step) || limit / step <= 8 || limit / step > 16)
      return false;

   nir_phi_instr *phi = nir_def_as_phi(iv);
   nir_def *lane = nir_phi_get_src_from_block(phi, pre)->src.ssa;
   if (!nir_def_is_intrinsic(lane) ||
       nir_def_as_intrinsic(lane)->intrinsic != nir_intrinsic_load_local_invocation_index)
      return false;
   nir_phi_src *back = nir_phi_get_src_from_block(phi, body);
   nir_def *update = back->src.ssa;
   if (nir_def_instr(update)->block != body || !nir_def_is_alu(update) ||
       nir_def_as_alu(update)->op != nir_op_iadd)
      return false;
   nir_alu_instr *add = nir_def_as_alu(update);
   unsigned c = add->src[0].src.ssa == iv ? 1 : 0;
   if (add->src[1 - c].src.ssa != iv || !nir_src_is_const(add->src[c].src) ||
       nir_alu_src_as_uint(add->src[c]) != step)
      return false;

   /* No other carried values, side effects or varying inputs from the
    * header. Keep the cloned body small and straight-line, without barriers.
    */
   nir_foreach_instr (instr, header) {
      if (instr != &phi->instr && instr->type != nir_instr_type_load_const &&
          !(instr->type == nir_instr_type_alu &&
            nir_def_only_used_by_if(nir_instr_def(instr))))
         return false;
   }
   unsigned count = 0;
   bool shared = false;
   nir_foreach_instr (instr, body) {
      if (++count > 24)
         return false;
      if (instr->type == nir_instr_type_alu || instr->type == nir_instr_type_deref ||
          instr->type == nir_instr_type_load_const)
         continue;
      if (instr->type != nir_instr_type_intrinsic)
         return false;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_vulkan_resource_index ||
          intr->intrinsic == nir_intrinsic_load_vulkan_descriptor)
         continue;
      if (intr->intrinsic != nir_intrinsic_load_deref &&
          intr->intrinsic != nir_intrinsic_store_deref)
         return false;
      shared |= nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_mem_shared);
   }
   if (!shared)
      return false;

   nir_builder b = nir_builder_at(nir_after_block(body));
   nir_instr *last = nir_block_last_instr(body);
   struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
   nir_def *next = update;
   for (unsigned i = 1; i < 4; i++) {
      _mesa_hash_table_insert(map, iv, next);
      nir_foreach_instr (instr, body) {
         nir_instr *copy = nir_instr_clone_deep(b.shader, instr, map);
         nir_builder_instr_insert(&b, copy);
         if (instr == nir_def_instr(update))
            next = nir_instr_def(copy);
         if (instr == last)
            break;
      }
   }
   _mesa_hash_table_destroy(map, NULL);
   nir_src_rewrite(&back->src, next);
   loop->control = nir_loop_control_dont_unroll;
   return true;
}

static bool volcanic_batch_lane_loops(nir_shader *nir)
{
   const unsigned step = nir_static_workgroup_size(nir);
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      bool changed = false;
      nir_foreach_block (pre, impl) {
         nir_loop *loop = nir_block_get_following_loop(pre);
         if (loop)
            changed |= volcanic_batch_lane_loop(pre, loop, step);
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* All slots of a barrier workgroup have to be resident together. Above
 * four slots on DXT, a single 16-dword UBO vector can consume the entire
 * TEMP budget, before accounting for accumulators and shared addresses.
 */
static bool volcanic_tight_ubo_budget(const pco_ctx *ctx, const nir_shader *nir)
{
   return PVR_GET_FEATURE_VALUE(ctx->dev_info, cdm_control_stream_format, 5U) == 5U &&
          nir_static_workgroup_size(nir) > 4U * pco_ctx_subgroup_size(ctx);
}

bool pco_volcanic_can_try_cross_block_load_merge(const pco_ctx *ctx,
                                                 nir_shader *nir,
                                                 const pco_data *data)
{
   return ctx && ctx->dev_info &&
          ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
          nir && nir->info.stage == MESA_SHADER_COMPUTE &&
          !nir->info.internal && data && data->common.robust_buffer_access &&
          !volcanic_tight_ubo_budget(ctx, nir) &&
          pco_nir_is_volcanic_multi_slot_barrier(ctx, nir, data);
}

void pco_nir_opt(pco_ctx *ctx, nir_shader *nir, pco_data *data, bool algebraic)
{
   const bool avoid_unroll =
      pco_nir_is_volcanic_multi_slot_barrier(ctx, nir, data);
   bool progress;

   pco_diag_set_phase(PCO_COMPILE_PHASE_NIR_OPT);
   unsigned count = 0;
   do {
      pco_diag_inc_iter();
      progress = false;

      if (count++ > 1000) {
         printf("WARNING! Infinite opt loop!\n");
         break;
      }

      pco_diag_set_substep(1U);
      NIR_PASS(progress, nir, nir_shrink_vec_array_vars, nir_var_function_temp);
      pco_diag_set_substep(2U);
      NIR_PASS(progress, nir, nir_opt_deref);

      bool progress_opt_memcpy = false;
      pco_diag_set_substep(3U);
      NIR_PASS(progress_opt_memcpy, nir, nir_opt_memcpy);
      progress |= progress_opt_memcpy;

      if (progress_opt_memcpy) {
         pco_diag_set_substep(4U);
         NIR_PASS(progress, nir, nir_split_var_copies);
      }

      pco_diag_set_substep(5U);
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);

      if (!nir->info.var_copies_lowered) {
         pco_diag_set_substep(6U);
         NIR_PASS(progress, nir, nir_opt_find_array_copies);
      }
      pco_diag_set_substep(7U);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      pco_diag_set_substep(8U);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);

      pco_diag_set_substep(9U);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      pco_diag_set_substep(10U);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      pco_diag_set_substep(11U);
      NIR_PASS(progress, nir, nir_opt_dce);
      pco_diag_set_substep(12U);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      pco_diag_set_substep(13U);
      NIR_PASS(progress, nir, nir_opt_cse);
      pco_diag_set_substep(14U);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      nir_opt_peephole_select_options peep_opts = {
         .limit = nir->info.stage == MESA_SHADER_FRAGMENT && ctx->dev_info &&
                        ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
                     ? 8 : 64,
         .expensive_alu_ok = true,
      };
      pco_diag_set_substep(15U);
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peep_opts);

      pco_diag_set_substep(16U);
      NIR_PASS(progress, nir, nir_lower_int64);

      pco_diag_set_substep(17U);
      NIR_PASS(progress, nir, nir_opt_phi_precision);
      pco_diag_set_substep(18U);
      NIR_PASS(progress, nir, nir_lower_alu);
      pco_diag_set_substep(19U);
      /* pco_nir_opt_volcanic_minmax has removed the checks by the last call. */
      NIR_PASS(progress, nir, pco_nir_lower_alu, algebraic || !ctx->dev_info ||
               ctx->dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC);
      pco_diag_set_substep(20U);
      NIR_PASS(progress, nir, nir_lower_pack);

      if (algebraic) {
         pco_diag_set_substep(21U);
         NIR_PASS(progress, nir, nir_opt_algebraic);
         pco_diag_set_substep(22U);
         NIR_PASS(progress, nir, pco_nir_lower_algebraic);
      }

      pco_diag_set_substep(23U);
      NIR_PASS(progress, nir, nir_opt_constant_folding);

      nir_load_store_vectorize_options vectorize_opts = {
         .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_global,
         .callback = ctx->dev_info &&
                     ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
                     nir->info.stage == MESA_SHADER_COMPUTE &&
                     !nir->info.workgroup_size_variable &&
                     nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                        nir->info.workgroup_size[2] <= 128 &&
                     data->cs.global_shmem
                        ? vectorize_short_loads : should_vectorize_mem_cb,
         .cb_data = &data->common,
      };

      if (avoid_unroll && volcanic_tight_ubo_budget(ctx, nir))
         vectorize_opts.modes &= ~nir_var_mem_ubo;

      if (data->common.robust_buffer_access)
         vectorize_opts.robust_modes = nir_var_mem_ubo | nir_var_mem_ssbo;
      else if (data->common.robust_ssbo_access)
         vectorize_opts.robust_modes = nir_var_mem_ssbo;

      pco_diag_set_substep(24U);
      NIR_PASS(progress, nir, nir_opt_load_store_vectorize, &vectorize_opts);

      pco_diag_set_substep(25U);
      NIR_PASS(progress, nir, nir_opt_shrink_stores, false);
      pco_diag_set_substep(26U);
      NIR_PASS(progress, nir, nir_opt_shrink_vectors, true);

      pco_diag_set_substep(27U);
      NIR_PASS(progress, nir, nir_opt_loop);
      pco_diag_set_substep(28U);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
      pco_diag_set_substep(29U);
      NIR_PASS(progress, nir, nir_opt_undef);
      if (!avoid_unroll) {
         pco_diag_set_substep(30U);
         NIR_PASS(progress, nir, nir_opt_loop_unroll);
         if (ctx->dev_info &&
             ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
            pco_diag_set_substep(31U);
            NIR_PASS(progress, nir, volcanic_unroll_indirect_func_temp_loops);
         }
      } else {
         pco_diag_set_substep(32U);
         NIR_PASS(progress, nir, volcanic_unroll_small_indirect_temp_loops);
      }
   } while (progress);
}

static bool check_mem_writes(nir_builder *b,
                             nir_intrinsic_instr *intr,
                             UNUSED void *cb_data)
{
   b->shader->info.writes_memory |= nir_intrinsic_writes_external_memory(intr);
   return false;
}

/**
 * \brief Runs pre-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
void pco_preprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   pco_diag_set_phase(PCO_COMPILE_PHASE_NIR_PREPROCESS);
   bool internal = nir->info.internal;

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      nir_shader_intrinsics_pass(nir, check_mem_writes, nir_metadata_all, NULL);

   if (nir->info.stage == MESA_SHADER_COMPUTE && !internal) {
      NIR_PASS(_, nir, nir_lower_returns);
      NIR_PASS(_, nir, pco_nir_compute_instance_check);
   }

   if (internal)
      NIR_PASS(_, nir, nir_lower_returns);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const struct nir_lower_sysvals_to_varyings_options sysvals_to_varyings = {
         .frag_coord = true,
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals_to_varyings);
      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);
   }

   NIR_PASS(_, nir, nir_lower_system_values);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_,
               nir,
               nir_lower_compute_system_values,
               &(nir_lower_compute_system_values_options){
                  .lower_cs_local_id_to_index = true,
               });
   }

   const bool is_volcanic =
      ctx->dev_info && ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   if (is_volcanic)
      pco_nir_lower_volcanic_sub32(nir);

   const unsigned hw_subgroup_size = pco_ctx_subgroup_size(ctx);
   const bool volcanic_sg_stage =
      is_volcanic && (nir->info.stage == MESA_SHADER_COMPUTE ||
                      nir->info.stage == MESA_SHADER_FRAGMENT ||
                      nir->info.stage == MESA_SHADER_VERTEX);
   const unsigned subgroup_size =
      (volcanic_sg_stage &&
       nir->info.api_subgroup_size &&
       util_is_power_of_two_nonzero(nir->info.api_subgroup_size) &&
       nir->info.api_subgroup_size >= ROGUE_MAX_INSTANCES_PER_TASK &&
       nir->info.api_subgroup_size <= hw_subgroup_size)
         ? nir->info.api_subgroup_size
         : hw_subgroup_size;
   const unsigned ballot_components = DIV_ROUND_UP(subgroup_size, 32U);
   assert(util_is_power_of_two_nonzero(hw_subgroup_size) &&
          hw_subgroup_size >= ROGUE_MAX_INSTANCES_PER_TASK &&
          hw_subgroup_size <= VOLCANIC_MAX_INSTANCES_PER_TASK);
   assert(util_is_power_of_two_nonzero(subgroup_size) &&
          subgroup_size >= ROGUE_MAX_INSTANCES_PER_TASK &&
          subgroup_size <= hw_subgroup_size);
   assert(ballot_components >= 1U && ballot_components <= 4U);

   if (is_volcanic && !internal)
      NIR_PASS(_, nir, pco_nir_lower_volcanic_cmat, subgroup_size);

   if (is_volcanic && !internal && nir->info.stage == MESA_SHADER_COMPUTE) {
      const bool avoid_unroll =
         pco_nir_is_volcanic_multi_slot_barrier(ctx, nir, data);
      bool pre_progress;
      unsigned pre_iters = 0U;
      do {
         pco_diag_inc_iter();
         pre_progress = false;
         NIR_PASS(pre_progress, nir, nir_opt_deref);
         NIR_PASS(pre_progress, nir, nir_lower_vars_to_ssa);
         NIR_PASS(pre_progress, nir, nir_opt_copy_prop_vars);
         NIR_PASS(pre_progress, nir, nir_opt_dead_write_vars);
         NIR_PASS(pre_progress, nir, nir_opt_copy_prop);
         NIR_PASS(pre_progress, nir, nir_opt_remove_phis);
         NIR_PASS(pre_progress, nir, nir_opt_dce);
         NIR_PASS(pre_progress, nir, nir_opt_dead_cf);
         NIR_PASS(pre_progress, nir, nir_opt_cse);
         NIR_PASS(pre_progress,
                  nir,
                  nir_opt_if,
                  nir_opt_if_optimize_phi_true_false);
         NIR_PASS(pre_progress, nir, nir_opt_constant_folding);
         NIR_PASS(pre_progress, nir, nir_opt_algebraic);
         NIR_PASS(pre_progress, nir, nir_opt_loop);
         if (!nir->info.workgroup_size_variable &&
             PVR_GET_FEATURE_VALUE(ctx->dev_info, cdm_control_stream_format, 0U) == 5U &&
             nir_static_workgroup_size(nir) <= hw_subgroup_size)
            NIR_PASS(pre_progress, nir, volcanic_batch_lane_loops);
         if (!avoid_unroll)
            NIR_PASS(pre_progress, nir, nir_opt_loop_unroll);
         else
            NIR_PASS(pre_progress, nir, volcanic_unroll_small_indirect_temp_loops);
      } while (pre_progress && ++pre_iters < 32U);
   }

   NIR_PASS(_, nir, nir_lower_subgroups, &(nir_lower_subgroups_options){
         .subgroup_size = subgroup_size,
         .ballot_bit_size = 32,
         .ballot_components = ballot_components,
         .lower_to_scalar = !is_volcanic,
         .lower_vote_feq = true,
         .lower_vote_ieq = true,
         .lower_vote_bool_eq = true,
         .lower_read_first_invocation =
            (nir->info.stage == MESA_SHADER_COMPUTE ||
             nir->info.stage == MESA_SHADER_FRAGMENT ||
             nir->info.stage == MESA_SHADER_VERTEX) ||
            !is_volcanic,
         .lower_subgroup_masks = true,
         .lower_relative_shuffle = true,
         .lower_quad = is_volcanic && nir->info.stage != MESA_SHADER_FRAGMENT,
         .lower_quad_vote = true,
         .lower_elect = true,
         .lower_rotate_to_shuffle = true,
         .lower_rotate_clustered_to_shuffle = true,
         .lower_inverse_ballot = true,
         /* nir_lower_subgroups asserts ballot_components == 1 for boolean
          * reduce/shuffle; on 64/128-wide Volcanic, pco_nir_lower_subgroups
          * lowers boolean reduce/scan/shuffle/read_invocation directly.
          */
         .lower_boolean_reduce = ballot_components == 1U,
         .lower_boolean_shuffle = ballot_components == 1U,
      });

   /* Volcanic has no PCO_OP_VOTE emitter, and PCO_OP_VOTE's legalized
    * ALLINST/ANYINST is task-wide (128 lanes). Lower vote_any/vote_all
    * (including those emitted by lower_vote_eq above) to ballot in VS/FS and
    * whenever a sub-subgroup size (32/64) is active.
    */
   if (is_volcanic &&
       (nir->info.stage == MESA_SHADER_FRAGMENT ||
        nir->info.stage == MESA_SHADER_VERTEX ||
        subgroup_size < hw_subgroup_size)) {
      NIR_PASS(_, nir, nir_lower_subgroups, &(nir_lower_subgroups_options){
            .subgroup_size = subgroup_size,
            .ballot_bit_size = 32,
            .ballot_components = ballot_components,
            .lower_vote = true,
         });
   }

   if (is_volcanic)
      NIR_PASS(_, nir, nir_opt_cse);

   NIR_PASS(_, nir, pco_nir_lower_subgroups, subgroup_size, hw_subgroup_size,
            is_volcanic);

   NIR_PASS(_,
            nir,
            nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir),
            nir_var_shader_out | nir_var_shader_in);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_,
            nir,
            nir_split_struct_vars,
            nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(_,
            nir,
            nir_split_array_vars,
            nir_var_function_temp | nir_var_shader_temp);

   pco_nir_opt(ctx, nir, data, true);

   if (is_volcanic && !internal && nir->info.stage == MESA_SHADER_FRAGMENT &&
       volcanic_unroll_fragment_ubo_loop(nir))
      pco_nir_opt(ctx, nir, data, true);

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_shader_in | nir_var_shader_out,
            UINT32_MAX);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   if (is_volcanic && !internal && nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, volcanic_fuse_same_cond_ifs);
      NIR_PASS(_, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      NIR_PASS(_, nir, nir_opt_cse);
   }

   if (is_volcanic && !internal && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, pco_nir_opt_dead_quads);

   if (!internal && !is_volcanic) {
      /* TODO: test with different size_threshold values. */
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_scratch,
               8,
               glsl_get_natural_size_align_bytes,
               glsl_get_word_size_align_bytes);
   }

   /* Volcanic cannot encode Rogue's indexed shared-register moves. Split
    * push constant array accesses while the derefs still carry their bounds
    * and strides, before explicit I/O turns the index into a byte offset.
    */
   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp |
               (is_volcanic ? nir_var_shader_temp | nir_var_mem_push_const : 0),
            UINT32_MAX);
   if (is_volcanic)
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   pco_nir_opt(ctx, nir, data, true);
   NIR_PASS(_, nir, nir_opt_idiv_const, 32);
   NIR_PASS(_,
            nir,
            nir_lower_idiv,
            &(nir_lower_idiv_options){
               .allow_fp16 = false,
               .fp32_udiv_correction =
                  is_volcanic && nir->info.stage == MESA_SHADER_COMPUTE &&
                  debug_get_bool_option("PVR_VOLCANIC_FP32_IDIV", true),
            });

   NIR_PASS(_, nir, nir_scale_fdiv);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_flrp, 32, true);

   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_opt_undef);
   NIR_PASS(_, nir, nir_lower_undef_to_zero, NULL);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_,
            nir,
            nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp,
            NULL);

   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io_array_vars_to_elements_no_indirects,
            nir->info.stage == MESA_SHADER_VERTEX);

   pco_nir_opt(ctx, nir, data, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_preprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool can_remove_var(nir_variable *var, UNUSED void *data)
{
   return !var->data.always_active_io;
}

/**
 * \brief Performs linking optimizations on consecutive NIR shader stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 * \param[in,out] producer_data Producer shader data.
 * \param[in,out] consumer_data Consumer shader data.
 */
void pco_link_nir(pco_ctx *ctx,
                  nir_shader *producer,
                  nir_shader *consumer,
                  pco_data *producer_data,
                  pco_data *consumer_data)
{
   pco_diag_set_phase(PCO_COMPILE_PHASE_NIR_LINK);
   pco_diag_set_substep(1U);
   pco_nir_link_multiview(producer, consumer, consumer_data);
   pco_diag_set_substep(2U);
   pco_nir_link_clip_cull_vars(producer, consumer);

   pco_diag_set_substep(3U);
   nir_lower_io_array_vars_to_elements(producer, consumer);
   nir_validate_shader(producer, "after nir_lower_io_array_vars_to_elements");
   nir_validate_shader(consumer, "after nir_lower_io_array_vars_to_elements");

   pco_diag_set_substep(4U);
   NIR_PASS(_, producer, nir_lower_io_vars_to_scalar, nir_var_shader_out);
   pco_diag_set_substep(5U);
   NIR_PASS(_, consumer, nir_lower_io_vars_to_scalar, nir_var_shader_in);

   pco_diag_set_substep(6U);
   pco_nir_opt(ctx, producer, producer_data, true);
   pco_diag_set_phase(PCO_COMPILE_PHASE_NIR_LINK);
   pco_diag_set_substep(7U);
   pco_nir_opt(ctx, consumer, consumer_data, true);

   pco_diag_set_phase(PCO_COMPILE_PHASE_NIR_LINK);
   pco_diag_set_substep(8U);
   if (nir_link_opt_varyings(producer, consumer)) {
      pco_diag_set_substep(9U);
      pco_nir_opt(ctx, consumer, consumer_data, true);
      pco_diag_set_phase(PCO_COMPILE_PHASE_NIR_LINK);
   }

   nir_remove_dead_variables_options rdv = {
      .can_remove_var = can_remove_var,
   };

   pco_diag_set_substep(10U);
   NIR_PASS(_, producer, nir_remove_dead_variables, nir_var_shader_out, &rdv);
   NIR_PASS(_, consumer, nir_remove_dead_variables, nir_var_shader_in, &rdv);

   pco_diag_set_substep(11U);
   bool progress = nir_remove_unused_varyings(producer, consumer);
   pco_diag_set_substep(12U);
   nir_compact_varyings(producer, consumer, true);

   if (progress) {
      pco_diag_set_substep(13U);
      NIR_PASS(_, producer, nir_lower_global_vars_to_local);
      NIR_PASS(_, consumer, nir_lower_global_vars_to_local);

      pco_diag_set_substep(14U);
      NIR_PASS(_,
               producer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);
      pco_diag_set_substep(15U);
      NIR_PASS(_,
               consumer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);

      pco_diag_set_substep(16U);
      pco_nir_opt(ctx, producer, producer_data, true);
      pco_diag_set_phase(PCO_COMPILE_PHASE_NIR_LINK);
      pco_diag_set_substep(17U);
      pco_nir_opt(ctx, consumer, consumer_data, true);
      pco_diag_set_phase(PCO_COMPILE_PHASE_NIR_LINK);
   }

   pco_diag_set_substep(18U);
   NIR_PASS(_, producer, nir_opt_vectorize_io_vars, nir_var_shader_out);
   NIR_PASS(_, producer, nir_opt_combine_stores, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_opt_vectorize_io_vars, nir_var_shader_in);

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/**
 * \brief Performs reverse linking optimizations on consecutive NIR shader
 * stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 */
void pco_rev_link_nir(pco_ctx *ctx, nir_shader *producer, nir_shader *consumer)
{
   /* Propagate back/adjust the interpolation qualifiers. */
   nir_foreach_shader_in_variable (in_var, consumer) {
      if (in_var->data.location == VARYING_SLOT_POS ||
          in_var->data.location == VARYING_SLOT_PNTC) {
         in_var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      } else if (in_var->data.interpolation == INTERP_MODE_NONE) {
         in_var->data.interpolation = INTERP_MODE_SMOOTH;
      }

      nir_foreach_shader_out_variable (out_var, producer) {
         if (!varyings_match(out_var, in_var))
            continue;

         out_var->data.interpolation = in_var->data.interpolation;
         break;
      }
   }

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_rev_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_rev_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

static bool
lower_volcanic_sdot_4x8_instr(nir_builder *b, nir_alu_instr *alu)
{
   if (alu->op != nir_op_sdot_4x8_iadd)
      return false;

   if (nir_def_is_unused(&alu->def)) {
      nir_instr_remove(&alu->instr);
      return true;
   }

   nir_alu_instr *chain[16] = { alu };
   unsigned count = 1;
   if (alu->def.num_components == 1) {
      while (count < ARRAY_SIZE(chain)) {
         nir_def *acc = chain[count - 1]->src[2].src.ssa;
         nir_instr *producer = nir_def_instr(acc);
         if (acc->num_components != 1 || !list_is_singular(&acc->uses) ||
             producer->block != alu->instr.block || producer->type != nir_instr_type_alu ||
             nir_instr_as_alu(producer)->op != nir_op_sdot_4x8_iadd)
            break;
         chain[count++] = nir_instr_as_alu(producer);
      }
   }

   b->cursor = nir_before_instr(&alu->instr);
   /* With u = a + 128 and v = b + 128 per byte, the signed dot is
    * dot(u, v) - 128 * sum(u) - 128 * sum(v) + 65536, modulo 2^32.
    * Keep the two operand corrections separate across the chain so CSE
    * can share them between rows and columns of an outer-product tile.
    */
   nir_def *bias_mask = nir_imm_int(b, 0x80808080U);
   nir_def *su = nir_imm_int(b, 0);
   nir_def *sv = su;
   nir_def *dot = nir_iadd_imm(b, nir_ssa_for_alu_src(b, chain[count - 1], 2),
                              count * 65536U);
   for (unsigned i = count; i-- > 0;) {
      nir_def *u = nir_ixor(b, nir_ssa_for_alu_src(b, chain[i], 0), bias_mask);
      nir_def *v = nir_ixor(b, nir_ssa_for_alu_src(b, chain[i], 1), bias_mask);
      su = nir_udot_4x8_uadd(b, u, bias_mask, su);
      sv = nir_udot_4x8_uadd(b, v, bias_mask, sv);
      dot = nir_udot_4x8_uadd(b, u, v, dot);
   }
   nir_def_replace(&alu->def, nir_isub(b, nir_isub(b, dot, su), sv));
   return true;
}

static bool
pco_nir_lower_volcanic_sdot_4x8(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_reverse_safe(instr, block) {
            if (instr->type == nir_instr_type_alu)
               changed |= lower_volcanic_sdot_4x8_instr(&b, nir_instr_as_alu(instr));
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* Scalarize static graphics UBO vectors before guarding them: a descriptor
 * can end between channels, including when SH allocation later falls back.
 * Explicit IO offsets still include load_vulkan_descriptor.z (zero).
 */
static bool static_gfx_ubo(const nir_intrinsic_instr *intr, const void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_ubo || intr->def.bit_size != 32)
      return false;

   nir_scalar off = nir_scalar_resolved(intr->src[1].ssa, 0);
   /* Block members and array indices can each add a displacement. */
   uint64_t offset = 0;
   while (nir_scalar_is_alu(off) && nir_scalar_alu_op(off) == nir_op_iadd) {
      nir_scalar a = nir_scalar_chase_alu_src(off, 0);
      nir_scalar c = nir_scalar_chase_alu_src(off, 1);
      if (nir_scalar_is_const(a))
         SWAP(a, c);
      if (!nir_scalar_is_const(c))
         return false;
      offset += nir_scalar_as_uint(c);
      off = a;
   }
   if (nir_scalar_is_const(off))
      offset += nir_scalar_as_uint(off);
   else if (off.def != nir_scalar_resolved(intr->src[0].ssa, 0).def || off.comp != 2)
      return false;

   return !(offset & 3) && offset <= 65536 - intr->def.num_components * 4U;
}

static bool robustness_filter(const nir_intrinsic_instr *intr, const void *data)
{
   const pco_common_data *common = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return true;

   case nir_intrinsic_load_ubo: {
      if (!common->robust_buffer_access)
         return false;

      nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
      if (!nir_scalar_is_intrinsic(scalar))
         return false;
      nir_intrinsic_instr *load_vk_desc = nir_scalar_as_intrinsic(scalar);
      if (load_vk_desc->intrinsic != nir_intrinsic_load_vulkan_descriptor)
         return false;

      nir_def *idx_def = load_vk_desc->src[0].ssa;
      while (idx_def && nir_def_is_intrinsic(idx_def)) {
         nir_intrinsic_instr *idx_intr = nir_def_as_intrinsic(idx_def);
         if (idx_intr->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
            idx_def = idx_intr->src[0].ssa;
            continue;
         }
         assert(idx_intr->intrinsic == nir_intrinsic_vulkan_resource_index);
         unsigned desc_set = nir_intrinsic_desc_set(idx_intr);
         unsigned binding = nir_intrinsic_binding(idx_intr);
         return !is_inline_ubo(desc_set, binding, common);
      }
      UNREACHABLE("Expected vulkan_resource_index");
   }

   default:
      break;
   }

   return false;
}

/* Scalarization adds a byte displacement per channel. If the last channel
 * can wrap, cap the vector base at a congruent, always out-of-bounds offset.
 * Volcanic buffer ranges are at most 2 GiB and align_mul <= 2^30.
 */
static bool clamp_volcanic_vector_offset(nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         void *data)
{
   if (intr->num_components <= 1 ||
       (intr->intrinsic != nir_intrinsic_load_ubo &&
        intr->intrinsic != nir_intrinsic_load_ssbo &&
        intr->intrinsic != nir_intrinsic_store_ssbo) ||
       !robustness_filter(intr, data))
      return false;

   const unsigned bits = intr->intrinsic == nir_intrinsic_store_ssbo
                            ? nir_src_bit_size(intr->src[0]) : intr->def.bit_size;
   const unsigned last = (intr->num_components - 1) * (bits / 8);
   const unsigned residue = nir_intrinsic_align_offset(intr);
   if (nir_intrinsic_align_mul(intr) - residue > last)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src *off = nir_get_io_offset_src(intr);
   nir_def *cap = nir_imm_int(b, 0x80000000u + residue);
   nir_src_rewrite(off, nir_umin(b, off->ssa, cap));
   return true;
}

static const pco_binding_data *volcanic_load_binding(const nir_intrinsic_instr *intr,
                                                     const pco_common_data *common)
{
   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   if (!nir_scalar_is_intrinsic(scalar))
      return NULL;
   nir_intrinsic_instr *desc = nir_scalar_as_intrinsic(scalar);
   if (desc->intrinsic != nir_intrinsic_load_vulkan_descriptor ||
       !nir_def_is_intrinsic(desc->src[0].ssa))
      return NULL;
   nir_intrinsic_instr *idx = nir_def_as_intrinsic(desc->src[0].ssa);
   if (idx->intrinsic != nir_intrinsic_vulkan_resource_index ||
       !nir_src_is_const(idx->src[0]) || nir_src_as_uint(idx->src[0]) != 0)
      return NULL;

   const unsigned set = nir_intrinsic_desc_set(idx);
   const unsigned binding = nir_intrinsic_binding(idx);
   if (set >= ARRAY_SIZE(common->desc_sets))
      return NULL;
   const pco_descriptor_set_data *ds = &common->desc_sets[set];
   if (!ds->bindings || binding >= ds->binding_count)
      return NULL;
   return &ds->bindings[binding];
}

static bool volcanic_bounded_ubo(nir_intrinsic_instr *intr,
                                 const pco_common_data *common)
{
   if (intr->intrinsic != nir_intrinsic_load_ubo || intr->def.bit_size != 32 ||
       intr->def.num_components != 1 || nir_intrinsic_align(intr) < 4)
      return false;

   const pco_binding_data *binding = volcanic_load_binding(intr, common);
   if (!binding)
      return false;
   if (binding->ubo_sh_eligible)
      return true;

   /* In-memory UBOs (and read-only compute loads from storage descriptors)
    * cannot be promoted to shared registers, but their aligned reads can
    * still use predicated DMA instead of control flow.
    */
   const mesa_shader_stage stage =
      nir_cf_node_get_function(&intr->instr.block->cf_node)
         ->function->shader->info.stage;
   return (stage == MESA_SHADER_FRAGMENT ||
           stage == MESA_SHADER_VERTEX ||
           stage == MESA_SHADER_COMPUTE) &&
          !binding->is_inline_ubo &&
          binding->buffer_offset_is_zero &&
          !(nir_intrinsic_access(intr) & (ACCESS_COHERENT | ACCESS_VOLATILE)) &&
          (binding->is_ubo ||
           (stage == MESA_SHADER_COMPUTE && nir_intrinsic_can_reorder(intr)));
}

/* A read-only dword of a storage buffer. */
static bool volcanic_block_ssbo(nir_intrinsic_instr *intr,
                                const pco_common_data *common)
{
   if (intr->intrinsic != nir_intrinsic_load_ssbo || intr->def.bit_size != 32 ||
       intr->def.num_components != 1 || nir_intrinsic_align(intr) < 4 ||
       nir_intrinsic_offset_shift(intr) != 0 ||
       !nir_intrinsic_can_reorder(intr) ||
       (nir_intrinsic_access(intr) & (ACCESS_COHERENT | ACCESS_VOLATILE)))
      return false;

   const pco_binding_data *binding = volcanic_load_binding(intr, common);
   return binding && !binding->is_inline_ubo && binding->buffer_offset_is_zero;
}

/* offset = (base << shift) + a constant, or only a constant. */
struct volcanic_offset {
   nir_scalar base;
   unsigned shift;
   uint32_t constant;
};

static bool volcanic_split_offset(nir_scalar s, unsigned shift, nir_def *desc,
                                  struct volcanic_offset *off)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      off->constant += nir_scalar_as_uint(s) << shift;
      return true;
   }

   /* The offset of a descriptor. Volcanic sets it to 0. */
   if (s.def == desc && s.comp == 2)
      return true;

   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iadd) {
      struct volcanic_offset sum = *off;
      if (volcanic_split_offset(nir_scalar_chase_alu_src(s, 0), shift, desc, &sum) &&
          volcanic_split_offset(nir_scalar_chase_alu_src(s, 1), shift, desc, &sum)) {
         *off = sum;
         return true;
      }
   } else if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_ishl) {
      const nir_scalar amount = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(amount) &&
          shift + (nir_scalar_as_uint(amount) & 31) < 32)
         return volcanic_split_offset(nir_scalar_chase_alu_src(s, 0),
                                      shift + (nir_scalar_as_uint(amount) & 31),
                                      desc, off);
   }

   if (off->base.def)
      return false;
   off->base = s;
   off->shift = shift;
   return true;
}

struct volcanic_dword_load {
   nir_intrinsic_instr *intr;
   struct volcanic_offset block; /* Offset of the 16-byte block. */
   unsigned dword;
   unsigned epoch;
   bool may_alias_write;
   bool local_use;
};

static bool volcanic_instr_may_write_buffer(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ssbo_block_pco:
   case nir_intrinsic_load_ssbo_bounded_pco:
   case nir_intrinsic_get_ubo_size:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_load_vulkan_descriptor:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_load_reg:
   case nir_intrinsic_store_reg:
   case nir_intrinsic_load_scratch:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_store_output:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
      return false;
   default:
      return !(nir_intrinsic_infos[intr->intrinsic].flags &
               NIR_INTRINSIC_CAN_ELIMINATE);
   }
}

static bool volcanic_same_block(const struct volcanic_dword_load *a,
                                const struct volcanic_dword_load *b)
{
   if ((a->may_alias_write || b->may_alias_write) && a->epoch != b->epoch)
      return false;
   return a->intr->src[0].ssa == b->intr->src[0].ssa &&
          nir_scalar_equal(a->block.base, b->block.base) &&
          a->block.shift == b->block.shift && a->block.constant == b->block.constant;
}

/* Games read the components of a vec4 one by one. Load them together, but keep
 * the bounds check of each dword. Blocks are aligned to 16 bytes from the start
 * of the buffer, so that the offset of a dword can't wrap.
 */
static bool volcanic_used_in_block(nir_def *def, const nir_block *block)
{
   nir_foreach_use_including_if (use, def) {
      if (nir_src_get_block(use) != block)
         return false;
   }
   return true;
}

static bool volcanic_merge_block_loads(nir_shader *nir, const pco_common_data *common,
                                       bool local_only, bool split_xblock,
                                       bool *has_cross_block,
                                       bool *has_mixed_cross_block)
{
   bool progress = false;
   struct hash_table *lsb = _mesa_pointer_hash_table_create(NULL);
   struct util_dynarray loads;
   util_dynarray_init(&loads, NULL);

   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block (block, impl) {
         util_dynarray_clear(&loads);
         unsigned write_epoch = 0;
         nir_foreach_instr (instr, block) {
            if (volcanic_instr_may_write_buffer(instr)) {
               write_epoch++;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!volcanic_bounded_ubo(intr, common) && !volcanic_block_ssbo(intr, common))
               continue;
            const bool local_use =
               (local_only || split_xblock || has_cross_block || has_mixed_cross_block)
                  ? volcanic_used_in_block(&intr->def, block)
                  : true;
            if (local_only && !local_use && !has_cross_block && !has_mixed_cross_block)
               continue;

            const pco_binding_data *binding =
               intr->intrinsic == nir_intrinsic_load_ubo
                  ? volcanic_load_binding(intr, common)
                  : NULL;
            const bool may_alias_write =
               binding && !binding->is_ubo &&
               !(nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE);

            struct volcanic_dword_load load = {
               .intr = intr,
               .epoch = write_epoch,
               .may_alias_write = may_alias_write,
               .local_use = local_use,
            };
            nir_def *desc = nir_scalar_resolved(intr->src[0].ssa, 0).def;
            if (!volcanic_split_offset(nir_get_scalar(intr->src[1].ssa, 0), 0, desc,
                                       &load.block) ||
                (load.block.base.def &&
                 nir_def_num_lsb_zero(lsb, load.block.base) + load.block.shift < 4))
               continue;
            load.dword = (load.block.constant & 15) / 4;
            load.block.constant &= ~15u;
            util_dynarray_append(&loads, load);
         }

         util_dynarray_foreach (&loads, struct volcanic_dword_load, first) {
            if (!first->intr)
               continue;
            const struct volcanic_dword_load *end = util_dynarray_end(&loads);
            unsigned all_mask = 0;
            unsigned local_mask = 0;
            for (struct volcanic_dword_load *load = first; load < end; load++) {
               if (load->intr && volcanic_same_block(first, load)) {
                  const unsigned bit = BITFIELD_BIT(load->dword);
                  all_mask |= bit;
                  if (load->local_use)
                     local_mask |= bit;
               }
            }
            const unsigned xblock_mask = all_mask & ~local_mask;
            bool disjoint_split = false;
            if (local_mask && xblock_mask) {
               const unsigned xblock_span =
                  ((1u << util_last_bit(xblock_mask)) - 1u) &
                  ~((1u << (ffs(xblock_mask) - 1)) - 1u);
               const unsigned local_span =
                  ((1u << util_last_bit(local_mask)) - 1u) &
                  ~((1u << (ffs(local_mask) - 1)) - 1u);
               disjoint_split = !(local_mask & xblock_span) &&
                                !(xblock_mask & local_span);
            }
            if (local_only && all_mask != local_mask &&
                !util_is_power_of_two_nonzero(all_mask)) {
               if (has_cross_block)
                  *has_cross_block = true;
               if (has_mixed_cross_block && disjoint_split &&
                   (!util_is_power_of_two_nonzero(xblock_mask) ||
                    !util_is_power_of_two_nonzero(local_mask)))
                  *has_mixed_cross_block = true;
            }

            if (local_only && !first->local_use)
               continue;
            unsigned mask = local_only ? local_mask : all_mask;
            if (split_xblock && disjoint_split)
               mask = first->local_use ? local_mask : xblock_mask;
            if (util_is_power_of_two_nonzero(mask))
               continue;

            const struct volcanic_dword_load ref = *first;
            const unsigned start = ffs(mask) - 1;
            b.cursor = nir_before_instr(&ref.intr->instr);
            nir_def *offset = nir_imm_int(&b, ref.block.constant + 4 * start);
            if (ref.block.base.def) {
               nir_def *base = nir_mov_scalar(&b, ref.block.base);
               offset = nir_iadd(&b, nir_ishl_imm(&b, base, ref.block.shift), offset);
            }
            nir_def *size = ref.intr->intrinsic == nir_intrinsic_load_ubo
                               ? nir_get_ubo_size(&b, 32, ref.intr->src[0].ssa)
                               : nir_get_ssbo_size(&b, 32, ref.intr->src[0].ssa);
            nir_def *vec = nir_load_ssbo_block_pco(
               &b, util_last_bit(mask) - start, ref.intr->src[0].ssa, offset,
               nir_iand_imm(&b, size, -4), nir_iand_imm(&b, size, -16),
               .access = nir_intrinsic_access(ref.intr) & ~ACCESS_CAN_SPECULATE);
            for (struct volcanic_dword_load *load = first; load < end; load++) {
               if (!load->intr || !volcanic_same_block(&ref, load))
                  continue;
               if (!(mask & BITFIELD_BIT(load->dword)))
                  continue;
               nir_def_replace(&load->intr->def, nir_channel(&b, vec, load->dword - start));
               load->intr = NULL;
            }
            impl_progress = true;
         }
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   util_dynarray_fini(&loads);
   _mesa_hash_table_destroy(lsb, NULL);
   return progress;
}

static unsigned volcanic_offset_lsb_zero(nir_scalar s, nir_def *desc,
                                         unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      uint32_t v = nir_scalar_as_uint(s);
      return v ? (unsigned)ffs((int)v) - 1U : 32U;
   }
   /* The offset of a descriptor. Volcanic sets it to 0. */
   if (desc && s.def == desc && s.comp == 2)
      return 32U;
   if (depth == 0U || !nir_scalar_is_alu(s))
      return 0U;

   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_iadd || op == nir_op_ior || op == nir_op_ixor) {
      unsigned a = volcanic_offset_lsb_zero(nir_scalar_chase_alu_src(s, 0), desc, depth - 1U);
      if (a == 0U)
         return 0U;
      unsigned b = volcanic_offset_lsb_zero(nir_scalar_chase_alu_src(s, 1), desc, depth - 1U);
      return MIN2(a, b);
   }
   if (op == nir_op_iand) {
      unsigned a = volcanic_offset_lsb_zero(nir_scalar_chase_alu_src(s, 0), desc, depth - 1U);
      unsigned b = volcanic_offset_lsb_zero(nir_scalar_chase_alu_src(s, 1), desc, depth - 1U);
      return MAX2(a, b);
   }
   if (op == nir_op_ishl) {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh)) {
         unsigned amt = nir_scalar_as_uint(sh) & 31U;
         unsigned a = volcanic_offset_lsb_zero(nir_scalar_chase_alu_src(s, 0), desc, depth - 1U);
         return MIN2(32U, a + amt);
      }
   }
   if (op == nir_op_imul) {
      unsigned a = volcanic_offset_lsb_zero(nir_scalar_chase_alu_src(s, 0), desc, depth - 1U);
      unsigned b = volcanic_offset_lsb_zero(nir_scalar_chase_alu_src(s, 1), desc, depth - 1U);
      return MIN2(32U, a + b);
   }
   return 0U;
}

/* Keep a potential DOUTD read as a single bounded buffer operation until
 * SH allocation. A promoted read gets per-dword zero fill without control
 * flow; if it doesn't fit, LD.BOUNDED still tests the original access.
 * Leave subword loads to the normal predicate *before* dword widening.
 */
static bool lower_volcanic_bounded_ubo_load(nir_builder *b,
                                            nir_intrinsic_instr *intr,
                                            void *data)
{
   /* Dynamic 16-byte-aligned vec2..vec4 vertex UBO loads (such as skinning
    * matrix rows) skip static_gfx_ubo() scalarization; lower them directly to
    * load_ssbo_block_pco so Volcanic emits predicated DMA instead of per-load
    * robust bounds-check if/else diamonds.
    */
   if (intr->intrinsic == nir_intrinsic_load_ubo && intr->def.bit_size == 32 &&
       intr->def.num_components >= 2 && intr->def.num_components <= 4 &&
       nir_src_bit_size(intr->src[1]) == 32 &&
       nir_cf_node_get_function(&intr->instr.block->cf_node)
             ->function->shader->info.stage == MESA_SHADER_VERTEX) {
      const pco_binding_data *binding = volcanic_load_binding(intr, data);
      if (binding && binding->buffer_offset_is_zero &&
          (binding->ubo_sh_eligible ||
           (binding->is_ubo && !binding->is_inline_ubo))) {
         nir_def *desc = nir_scalar_resolved(intr->src[0].ssa, 0).def;
         const bool aligned16 =
            (nir_intrinsic_align_mul(intr) >= 16 &&
             nir_intrinsic_align_offset(intr) == 0) ||
            volcanic_offset_lsb_zero(nir_get_scalar(intr->src[1].ssa, 0),
                                     desc, 8U) >= 4U;
         if (aligned16) {
            b->cursor = nir_before_instr(&intr->instr);
            nir_def *size = nir_get_ubo_size(b, 32, intr->src[0].ssa);
            nir_def *offset = intr->src[1].ssa;
            nir_def *load = nir_load_ssbo_block_pco(
               b, intr->def.num_components, intr->src[0].ssa, offset,
               nir_iand_imm(b, size, -4), nir_iand_imm(b, size, -16),
               .access = nir_intrinsic_access(intr) & ~ACCESS_CAN_SPECULATE);
            nir_def_replace(&intr->def, load);
            return true;
         }
      }
   }

   if (!volcanic_bounded_ubo(intr, data))
      return false;

   /* For aligned offsets, offset < round_down(size, 4) iff the entire
    * dword fits. Neither offset + 3 nor size - 4 needs to be formed.
    */
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *size = nir_get_ubo_size(b, 32, intr->src[0].ssa);
   nir_def *offset = intr->src[1].ssa;
   nir_def *load = nir_load_ssbo_bounded_pco(
      b, 1, intr->src[0].ssa, offset, offset, nir_iand_imm(b, size, -4),
      .access = nir_intrinsic_access(intr) & ~ACCESS_CAN_SPECULATE);
   nir_def_replace(&intr->def, load);
   return true;
}

static bool lower_volcanic_bounded_ssbo_load(nir_builder *b,
                                            nir_intrinsic_instr *intr,
                                            void *data)
{
   const pco_common_data *common = data;
   if (intr->intrinsic != nir_intrinsic_load_ssbo ||
       !util_is_power_of_two_nonzero(intr->def.num_components) ||
       nir_intrinsic_offset_shift(intr) != 0 ||
       (nir_intrinsic_access(intr) & (ACCESS_COHERENT | ACCESS_VOLATILE)))
      return false;

   if (common && (common->robust_buffer_access || common->robust_ssbo_access)) {
      const pco_binding_data *binding = volcanic_load_binding(intr, common);
      if (!binding || binding->is_inline_ubo || !binding->buffer_offset_is_zero)
         return false;
   }

   const unsigned align = nir_combined_align(nir_intrinsic_align_mul(intr),
                                              nir_intrinsic_align_offset(intr));
   const unsigned bits = intr->def.bit_size;
   const unsigned bytes = intr->def.num_components * (bits / 8);
   const bool scalar_half = bits == 16 && bytes == 2 && align >= 2;
   if (!scalar_half && ((bits != 32 && bits != 16) || align < 4))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *descriptor = intr->src[0].ssa;
   nir_def *offset = intr->src[1].ssa;
   nir_def *size = nir_get_ssbo_size(b, 32, descriptor);
   nir_def *limit;
   if (align >= bytes) {
      limit = nir_iand_imm(b, size, -bytes);
   } else {
      /* The last valid start is size - bytes. Saturating also suppresses
       * all reads when the descriptor holds less than one burst.
       */
      limit = nir_isub(b, size, nir_umin(b, size, nir_imm_int(b, bytes - 1)));
   }

   /* Apply the original halfword bound before widening. An aligned dword
    * containing an in-bounds halfword fits in the page-backed allocation.
    */
   nir_def *read_offset = scalar_half && align < 4 ? nir_iand_imm(b, offset, -4) : offset;
   nir_def *load = nir_load_ssbo_bounded_pco(
      b, MAX2(1, bytes / 4), descriptor, read_offset, offset, limit,
      .access = nir_intrinsic_access(intr) & ~ACCESS_CAN_SPECULATE);
   if (scalar_half) {
      if (align < 4)
         load = nir_ushr(b, load, nir_ishl_imm(b, nir_iand_imm(b, offset, 2), 3));
      load = nir_u2u16(b, load);
   } else if (bits == 16) {
      load = nir_bitcast_vector(b, load, 16);
   }
   nir_def_replace(&intr->def, load);
   return true;
}

/**
 * \brief Returns if shared memory should be spilled according to the threshold.
 *
 * \param[in,out] ctx PCO compiler context.
 * \param[in] shared_size The shared memory size in bytes.
 * \return True if shared memory should be spilled, else false.
 */
static inline bool should_spill_shmem(const pco_ctx *ctx, unsigned shared_size)
{
   if (!shared_size)
      return false;

   const unsigned max_shmem_regs =
      ctx->dev_runtime_info->cdm_max_local_mem_size_regs;
   assert(max_shmem_regs);

   /* Dword -> byte granularity. */
   const unsigned max_shmem = max_shmem_regs << 2u;

   return ((float)shared_size / (float)max_shmem) > PCO_SHMEM_THRESHOLD;
}

static bool volcanic_cs_atomic_op_supported(nir_intrinsic_instr *intr)
{
   if (intr->def.bit_size != 32U || intr->def.num_components != 1U)
      return false;

   switch (nir_intrinsic_atomic_op(intr)) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_imin:
   case nir_atomic_op_umin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
   case nir_atomic_op_xchg:
   case nir_atomic_op_cmpxchg:
   case nir_atomic_op_fadd:
   case nir_atomic_op_fmin:
   case nir_atomic_op_fmax:
      return true;
   default:
      return false;
   }
}

static bool volcanic_cs_has_supported_atomics(nir_shader *nir,
                                              unsigned max_instances,
                                              bool *has_atomics_out,
                                              bool *all_supported_out,
                                              bool *buffer_atomics_out)
{
   const unsigned wg_size = nir->info.workgroup_size[0] *
                            nir->info.workgroup_size[1] *
                            nir->info.workgroup_size[2];
   const bool single_slot = !nir->info.workgroup_size_variable &&
                            wg_size > 0U && wg_size <= max_instances;
   bool has_atomics = false;
   bool all_supported = single_slot;
   bool buffer_atomics = false;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            bool is_shared_atomic =
               intr->intrinsic == nir_intrinsic_shared_atomic ||
               intr->intrinsic == nir_intrinsic_shared_atomic_swap;
            if (!is_shared_atomic &&
                (intr->intrinsic == nir_intrinsic_deref_atomic ||
                 intr->intrinsic == nir_intrinsic_deref_atomic_swap)) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               is_shared_atomic = d && nir_deref_mode_is(d, nir_var_mem_shared);
            }
            if (!is_shared_atomic) {
               switch (intr->intrinsic) {
               case nir_intrinsic_ssbo_atomic:
               case nir_intrinsic_ssbo_atomic_swap:
               case nir_intrinsic_global_atomic:
               case nir_intrinsic_global_atomic_swap:
               case nir_intrinsic_global_atomic_2x32:
               case nir_intrinsic_global_atomic_swap_2x32:
                  buffer_atomics = true;
                  break;
               default:
                  break;
               }
               continue;
            }
            has_atomics = true;
            if (!volcanic_cs_atomic_op_supported(intr))
               all_supported = false;
         }
      }
   }

   if (has_atomics_out)
      *has_atomics_out = has_atomics;
   if (all_supported_out)
      *all_supported_out = all_supported;
   if (buffer_atomics_out)
      *buffer_atomics_out = buffer_atomics;
   return has_atomics;
}

unsigned pco_volcanic_shmem_budget(const pco_ctx *ctx)
{
   const unsigned cdm_csf =
      PVR_GET_FEATURE_VALUE(ctx->dev_info, cdm_control_stream_format, 5U);

   /* KERNEL8 counts 16-dword units. A 4 KiB tile plus WorkGroupID
    * requests 65 units on DXT, where this dispatch was rejected. Keep
    * CSF5 within 64 units. CSF4 accepts the extra unit.
    */
   const uint64_t regs = ctx->dev_runtime_info->cdm_max_local_mem_size_regs;
   const unsigned units = MIN2(regs / 16U, cdm_csf >= 5U ? 64U : 256U);

   /* Reserve the aligned prefix before the final system values are known:
    * WorkGroupID on CSF5, plus the possible slot broadcast on CSF4.
    */
   const unsigned coeffs =
      cdm_csf < 5U ? PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG + 1U : 3U;
   const unsigned prefix = ALIGN_POT(coeffs * 4U, 16U);
   if (!units)
      return 0;

   /* On DXT (CSF5), even a 512-byte flat-local tile can stall the USC.
    * The same dispatch and WGBARRIER complete without the local MOVs.
    * Default to per-workgroup global backing before partitioning so hybrid
    * shaders cannot retain a local tile. Keep the opt-in for diagnostics.
    */
   const int64_t requested =
      debug_get_num_option("PVR_VOLCANIC_CS_SHMEM_MAX_BYTES",
                           cdm_csf == 5U ? 0 : 4096);
   return CLAMP(requested, INT64_C(0), (int64_t)units * 64 - prefix);
}

static bool volcanic_ap_atomic_op_supported(nir_intrinsic_instr *intr)
{
   if (intr->def.bit_size != 32U || intr->def.num_components != 1U)
      return false;

   if (nir_intrinsic_has_base(intr) && (nir_intrinsic_base(intr) & 3U) != 0U)
      return false;

   switch (nir_intrinsic_atomic_op(intr)) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_imin:
   case nir_atomic_op_umin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
   case nir_atomic_op_xchg:
   case nir_atomic_op_cmpxchg:
      return true;
   default:
      return false;
   }
}

static bool volcanic_cs_ap_atomics_eligible(nir_shader *nir,
                                            unsigned max_bytes,
                                            bool *has_atomics_out,
                                            bool *all_supported_out)
{
   /* Keep ISA_AP within the 10-bit CS dword range after reserving the CSF4 prefix. */
   const unsigned ap_prefix =
      ALIGN_POT((PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG + 1U) * 4U, 16U);
   const unsigned ap_max_bytes =
      MIN2(max_bytes, 4096U > ap_prefix ? 4096U - ap_prefix : 0U);
   bool has_atomics = false;
   bool all_supported = nir->info.shared_size <= ap_max_bytes;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            bool is_shared_atomic =
               intr->intrinsic == nir_intrinsic_shared_atomic ||
               intr->intrinsic == nir_intrinsic_shared_atomic_swap;
            if (!is_shared_atomic &&
                (intr->intrinsic == nir_intrinsic_deref_atomic ||
                 intr->intrinsic == nir_intrinsic_deref_atomic_swap)) {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               is_shared_atomic = d && nir_deref_mode_is(d, nir_var_mem_shared);
            }
            if (!is_shared_atomic)
               continue;
            has_atomics = true;
            if (!volcanic_ap_atomic_op_supported(intr))
               all_supported = false;
            if (intr->intrinsic == nir_intrinsic_shared_atomic ||
                intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
               nir_src *off_src = nir_get_io_offset_src(intr);
               uint64_t base = nir_intrinsic_has_base(intr) ?
                  (uint64_t)(uint32_t)nir_intrinsic_base(intr) : 0U;
               if (nir_src_is_const(*off_src)) {
                  uint64_t byte_off = nir_src_as_uint(*off_src) + base;
                  if ((byte_off & 3U) != 0U || byte_off >= ap_max_bytes ||
                      (byte_off >> 2) > 1023U)
                     all_supported = false;
               } else if (base >= ap_max_bytes || (base >> 2) > 1023U) {
                  all_supported = false;
               }
            }
         }
      }
   }

   if (has_atomics_out)
      *has_atomics_out = has_atomics;
   if (all_supported_out)
      *all_supported_out = has_atomics && all_supported;
   return has_atomics && all_supported;
}

static bool volcanic_spill_shmem(nir_shader *nir,
                                 unsigned subgroup_scratch_bytes,
                                 unsigned max_instances,
                                 unsigned max_bytes,
                                 bool two_slot_csf4,
                                 bool cxtp_ap,
                                 bool *use_ap_atomics_out)
{
   if (use_ap_atomics_out)
      *use_ap_atomics_out = false;

   /* Subgroup scratch (128-wide ballot/shuffle) uses 8-dword global DMA
    * bursts and expects cached global_shmem.
    */
   if (subgroup_scratch_bytes > 0U)
      return true;

   if (cxtp_ap) {
      bool has_ap_atomics = false;
      bool all_ap_supported = false;
      if (volcanic_cs_ap_atomics_eligible(nir, max_bytes,
                                          &has_ap_atomics, &all_ap_supported)) {
         if (use_ap_atomics_out)
            *use_ap_atomics_out = true;
         return false;
      }
   }

   bool has_atomics = false;
   bool all_supported = true;
   bool buffer_atomics = false;
   volcanic_cs_has_supported_atomics(nir, max_instances,
                                     &has_atomics, &all_supported, &buffer_atomics);
   /* The single-slot restriction is for atomic emulation, not ordinary
    * local loads and stores. Two-slot CSF4 already uses those in hybrid
    * tiles, with an AP rendezvous between phases. Keep the old placement
    * for buffer atomics: moving an exchange tile to Common Store slowed
    * a contended SSBO min/max by 9% without removing any DMA atomics.
    */
   if (!all_supported && (has_atomics || !two_slot_csf4 || buffer_atomics))
      return true;

   unsigned required_bytes = nir->info.shared_size;
   if (has_atomics)
      required_bytes = ALIGN_POT(required_bytes, 16U) +
                       PCO_VOLCANIC_CS_ATOMIC_SCRATCH_BYTES;

   return required_bytes > max_bytes;
}

static void
nir_remove_non_entrypoints_or_preamble(nir_shader *nir)
{
   nir_foreach_function_safe(func, nir) {
      if (!func->is_entrypoint && !func->is_preamble)
         exec_node_remove(&func->node);
   }
}

static bool fold_invocation_bound(nir_builder *b, nir_alu_instr *alu, void *data)
{
   uint64_t limit;
   if (alu->op != nir_op_ilt && alu->op != nir_op_ult)
      return false;
   nir_intrinsic_instr *index = nir_src_as_intrinsic(alu->src[0].src);
   if (alu->def.num_components != 1 || !index ||
       index->intrinsic != nir_intrinsic_load_local_invocation_index ||
       index->def.bit_size != 32 ||
       !nir_alu_src_comp_get_uint(alu->src[1], 0, &limit) ||
       (alu->op == nir_op_ilt && limit > INT32_MAX) ||
       limit < *(const unsigned *)data)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_imm_true(b));
   return true;
}

static bool
volcanic_zero_initialize_shared_memory_variable(nir_shader *shader,
                                                const unsigned shared_size,
                                                const unsigned chunk_size)
{
   assert(shared_size > 0);
   assert(chunk_size > 0);
   assert(chunk_size % 4 == 0);
   assert(shared_size % chunk_size == 0);

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   const unsigned chunk_comps = chunk_size / 4;

   nir_def *local_index = nir_load_local_invocation_index(&b);
   nir_push_if(&b, nir_ieq_imm(&b, local_index, 0));
   {
      nir_variable *it = nir_local_variable_create(b.impl, glsl_uint_type(),
                                                   "zero_init_iterator");
      nir_store_var(&b, it, nir_imm_int(&b, 0), 0x1);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *offset = nir_load_var(&b, it);
         nir_break_if(&b, nir_uge_imm(&b, offset, shared_size));

         nir_store_shared(&b, nir_imm_zero(&b, chunk_comps, 32), offset,
                          .align_mul = chunk_size,
                          .write_mask = ((1 << chunk_comps) - 1));

         nir_store_var(&b, it, nir_iadd_imm(&b, offset, chunk_size), 0x1);
      }
      nir_pop_loop(&b, loop);
   }
   nir_pop_if(&b, NULL);

   nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
               nir_var_mem_shared);

   return nir_progress(true, impl, nir_metadata_none);
}

/* Multi-slot shared barriers have already been split into a memory fence
 * followed by the hardware rendezvous. Require both halves on each side.
 */
bool volcanic_reduction_barrier(nir_instr *instr)
{
   if (!instr || instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *fence = nir_instr_as_intrinsic(instr);
   nir_instr *next = nir_instr_next(instr);
   if (fence->intrinsic != nir_intrinsic_barrier ||
       !(nir_intrinsic_memory_modes(fence) & nir_var_mem_shared) ||
       nir_intrinsic_memory_scope(fence) != SCOPE_WORKGROUP ||
       nir_intrinsic_memory_semantics(fence) != NIR_MEMORY_ACQ_REL ||
       !next || next->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *mutex = nir_instr_as_intrinsic(next);
   return mutex->intrinsic == nir_intrinsic_mutex_pco &&
          nir_intrinsic_mutex_id_pco(mutex) == PCO_MUTEX_ID_BARRIER &&
          nir_intrinsic_mutex_op_pco(mutex) == PCO_MUTEX_OP_RELEASE_WAKEUP;
}

static bool volcanic_fixed_shared_atomic(nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_deref_atomic ||
       intr->def.bit_size != 32 || nir_intrinsic_access(intr))
      return false;

   nir_deref_instr *addr = nir_src_as_deref(intr->src[0]);
   if (!addr || !nir_deref_mode_is(addr, nir_var_mem_shared) ||
       nir_deref_instr_has_indirect(addr))
      return false;

   nir_variable *var = nir_deref_instr_get_variable(addr);
   return var && !(var->data.access & (ACCESS_VOLATILE | ACCESS_COHERENT));
}

static bool volcanic_reduction_atomic(nir_intrinsic_instr *intr)
{
   if (!volcanic_fixed_shared_atomic(intr) || !nir_def_is_unused(&intr->def))
      return false;

   nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   return op == nir_atomic_op_iadd || op == nir_atomic_op_umin ||
          op == nir_atomic_op_umax || op == nir_atomic_op_imin ||
          op == nir_atomic_op_imax;
}

enum volcanic_reduction {
   VOLCANIC_REDUCTION_NONE,
   VOLCANIC_REDUCTION_HYBRID,
   VOLCANIC_REDUCTION_LOCAL,
};

/* The first phase assigned each leader its own column of the input array.
 * After the rendezvous, invocation zero folds the partials into the original
 * destinations, including their old values in program order even for aliases.
 * The original closing barrier still follows these stores.
 */
static void volcanic_finish_local_reduction(nir_builder *b, nir_variable *scratch,
                                            nir_def *id, unsigned stride,
                                            nir_intrinsic_instr **updates,
                                            unsigned count)
{
   nir_barrier(b, SCOPE_NONE, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
               nir_var_mem_shared);
   nir_mutex_pco(b, .mutex_id_pco = PCO_MUTEX_ID_BARRIER,
                 .mutex_op_pco = PCO_MUTEX_OP_RELEASE_WAKEUP);
   nir_push_if(b, nir_ieq_imm(b, id, 0));
   for (unsigned k = 0; k < count; k++) {
      nir_intrinsic_instr *intr = updates[k];
      nir_deref_instr *addr = nir_src_as_deref(intr->src[0]);
      nir_op op = nir_atomic_op_to_alu(nir_intrinsic_atomic_op(intr));
      nir_def *result = nir_load_deref(b, addr);
      for (unsigned j = 0; j < stride; j++) {
         nir_def *v = nir_load_array_var_imm(b, scratch, k * stride + j);
         result = nir_build_alu2(b, op, result, v);
      }
      nir_store_deref(b, addr, result, 1);
      nir_instr_remove(&intr->instr);
   }
   nir_pop_if(b, NULL);
}

/* Combine contended updates in Common Store.
 * With no intervening observers, processing all lanes of one instruction
 * before the next is a legal serialization. Only combine integer reductions
 * at fixed addresses, with no live return value or volatile accesses.
 */
static enum volcanic_reduction
volcanic_combine_shared_atomics(nir_shader *nir, unsigned lanes,
                                bool two_slot_csf4, unsigned local_atomics)
{
   enum { max_width = 16 };
   if (lanes % (two_slot_csf4 ? max_width : 4))
      return VOLCANIC_REDUCTION_NONE;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (start, block) {
         if (!volcanic_reduction_barrier(start))
            continue;

         nir_instr *first = nir_instr_next(nir_instr_next(start));
         nir_instr *end = first;
         nir_intrinsic_instr *updates[2];
         unsigned count = 0;
         nir_def *value = NULL;
         for (; end; end = nir_instr_next(end)) {
            if (end->type == nir_instr_type_deref ||
                end->type == nir_instr_type_load_const)
               continue;
            if (end->type != nir_instr_type_intrinsic)
               break;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(end);
            if (!volcanic_reduction_atomic(intr))
               break;
            if (count < ARRAY_SIZE(updates))
               updates[count] = intr;
            count++;
            if (!nir_src_is_const(intr->src[1])) {
               if (value && value != intr->src[1].ssa)
                  break;
               value = intr->src[1].ssa;
            }
         }
         if (!value || nir_def_is_deref(value) ||
             !volcanic_reduction_barrier(end))
            continue;

         /* Only derefs and constants can occur between the first barrier
          * and the updates, so the common input dominates the barrier.
          */
         nir_builder b = nir_builder_at(nir_before_instr(start));
         const struct glsl_type *type = glsl_array_type(glsl_uint_type(), lanes, 0);
         nir_variable *scratch = nir_variable_create(nir, nir_var_mem_shared,
                                                     type, "atomic_inputs");
         nir_def *id = nir_load_local_invocation_index(&b);
         nir_store_array_var(&b, scratch, id, value, 1);

         /* Bound the serial tail to two rows. Extra or unmatched atomics
          * keep the hybrid path, as does a tile too large to keep local.
          */
         const bool local = count == local_atomics && count <= ARRAY_SIZE(updates);

         /* For hybrid groups, read contiguous runs that can be combined
          * into vec4 Common Store loads. Eight inputs halve the live row
          * and double the number of leaders vs sixteen stripes. Local
          * reductions must keep disjoint columns: their leaders overwrite
          * the inputs with partials before the next rendezvous.
          */
         const bool rows = two_slot_csf4 && !local;
         const unsigned width = rows ? 8 : two_slot_csf4 ? max_width : 4;
         b.cursor = nir_before_instr(end);
         const unsigned stride = lanes / width;
         nir_def *leader = nir_ult_imm(&b, id, stride);
         nir_push_if(&b, leader);
         nir_def *inputs[max_width] = { value };
         nir_def *base = rows ? nir_imul_imm(&b, id, width) : id;
         for (unsigned j = rows ? 0 : 1; j < width; j++) {
            nir_def *index = nir_iadd_imm(&b, base, rows ? j : j * stride);
            inputs[j] = nir_load_array_var(&b, scratch, index);
         }

         /* Leave derefs and constants in the predecessor: they can have
          * uses after the region. Move only the updates under the branch.
          */
         unsigned row = 0;
         for (nir_instr *i = first, *next; i != nir_def_instr(leader); i = next) {
            next = nir_instr_next(i);
            if (i->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(i);
            nir_op op = nir_atomic_op_to_alu(nir_intrinsic_atomic_op(intr));
            nir_def *partial = intr->src[1].ssa;
            if (partial == value) {
               partial = inputs[0];
               for (unsigned j = 1; j < width; j++)
                  partial = nir_build_alu2(&b, op, partial, inputs[j]);
            } else if (op == nir_op_iadd) {
               /* Min/max of a constant is unchanged. */
               partial = nir_imul_imm(&b, partial, width);
            }
            if (local) {
               /* All inputs have been read. Each leader overwrites only
                * its own column, one scratch row per update.
                */
               nir_def *index = nir_iadd_imm(&b, id, row++ * stride);
               nir_store_array_var(&b, scratch, index, partial, 1);
            } else {
               nir_src_rewrite(&intr->src[1], partial);
               nir_instr_remove(i);
               nir_builder_instr_insert(&b, i);
            }
         }
         nir_pop_if(&b, NULL);

         if (local)
            volcanic_finish_local_reduction(&b, scratch, id, stride, updates, count);

         nir_progress(true, impl, nir_metadata_none);
         return local ? VOLCANIC_REDUCTION_LOCAL : VOLCANIC_REDUCTION_HYBRID;
      }
   }
   return VOLCANIC_REDUCTION_NONE;
}

static bool volcanic_ticket(nir_intrinsic_instr *intr)
{
   return volcanic_fixed_shared_atomic(intr) && !nir_def_is_unused(&intr->def) &&
          nir_intrinsic_atomic_op(intr) == nir_atomic_op_iadd &&
          nir_src_is_const(intr->src[1]) && nir_src_as_uint(intr->src[1]) == 1;
}

/* If lane zero initializes a shared scalar, then a fixed prefix takes
 * one ticket each, the exclusive scan is just LocalInvocationIndex. Fold
 * the entire reservation into the initialization. The original barriers
 * still publish the counter and the consumers' writes, respectively.
 */
static bool
volcanic_fold_ticket(nir_function_impl *impl, nir_intrinsic_instr *ticket)
{
   nir_deref_instr *addr = nir_src_as_deref(ticket->src[0]);
   nir_block *block = ticket->instr.block;
   if (addr->deref_type != nir_deref_type_var ||
       block->cf_node.parent->type != nir_cf_node_if)
      return false;

   nir_if *take = nir_cf_node_as_if(block->cf_node.parent);
   nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(&take->cf_node));
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&take->cf_node));
   nir_cf_node *prev = nir_cf_node_prev(&before->cf_node);
   if (!prev || prev->type != nir_cf_node_if || nir_if_first_then_block(take) != block)
      return false;
   nir_if *init = nir_cf_node_as_if(prev);
   for (nir_cf_node *n = prev->parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return false;
   }

   nir_alu_instr *test = nir_src_as_alu(take->condition);
   nir_alu_instr *zero = nir_src_as_alu(init->condition);
   uint64_t count, lane;
   if (!test || !zero || zero->op != nir_op_ieq ||
       !nir_alu_src_comp_get_uint(zero->src[1], 0, &lane) || lane ||
       zero->src[0].src.ssa != test->src[0].src.ssa)
      return false;

   /* The one-lane prefix canonicalizes to the initializer's predicate. */
   if (test == zero) {
      count = 1;
   } else if (test->op != nir_op_ult ||
              !nir_alu_src_comp_get_uint(test->src[1], 0, &count) ||
              !count || count > 256) {
      return false;
   }
   nir_intrinsic_instr *id = nir_src_as_intrinsic(test->src[0].src);
   if (!id || id->intrinsic != nir_intrinsic_load_local_invocation_index)
      return false;

   /* Require sibling ifs around a workgroup rendezvous, outside loops.
    * Check every pointer use, not just the deref feeding the add. Accept
    * reads only via derefs formed after the closing rendezvous.
    */
   bool opened = false, closed = false;
   nir_intrinsic_instr *store = NULL;
   nir_foreach_block (b, impl) {
      nir_foreach_instr (instr, b) {
         if (b == before && volcanic_reduction_barrier(instr))
            opened = true;
         if (b == after && volcanic_reduction_barrier(instr))
            closed = true;
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *d = nir_instr_as_deref(instr);
         if (d->deref_type != nir_deref_type_var || d->var != addr->var)
            continue;
         nir_foreach_use_including_if (src, &d->def) {
            if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_intrinsic)
               return false;
            nir_intrinsic_instr *use = nir_instr_as_intrinsic(nir_src_use_instr(src));
            if (use == ticket)
               continue;
            if (use->intrinsic == nir_intrinsic_load_deref &&
                closed && !nir_intrinsic_access(use))
               continue;
            if (use->intrinsic != nir_intrinsic_store_deref || store ||
                use->instr.block != nir_if_first_then_block(init) ||
                nir_intrinsic_access(use) || !nir_src_is_const(use->src[1]))
               return false;
            store = use;
         }
      }
   }
   if (!store || !opened || !closed)
      return false;

   uint32_t base = nir_src_as_uint(store->src[1]);
   nir_builder b = nir_builder_at(nir_before_instr(&store->instr));
   nir_src_rewrite(&store->src[1], nir_imm_int(&b, base + (uint32_t)count));
   b.cursor = nir_before_instr(&ticket->instr);
   nir_def_replace(&ticket->def, nir_iadd_imm(&b, &id->def, base));
   return nir_progress(true, impl, nir_metadata_control_flow);
}

/* Each group of four consecutive local indices is entirely within one
 * lockstep 128-lane slot. As in cs_shared_atomic_emit_add1, use byte
 * stores to vote and word loads to broadcast. No workgroup rendezvous is
 * legal inside divergent control flow. The *counter* remains a coherent
 * DMA atomic, so other groups and the other slot can run independently.
 */
static void
volcanic_combine_tickets(nir_shader *nir, struct util_dynarray *tickets)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   /* Avoid growing already register-heavy loops. Counting SSA definitions
    * is a pressure heuristic, not an estimate of physical occupancy.
    * Small ticket loops benefited at 16 live-ins; by 43, the extra
    * instructions and scratch no longer paid for the saved reservations.
    */
   nir_metadata_require(impl, nir_metadata_live_defs);
   nir_foreach_block (block, impl) {
      if (u_sparse_bitset_count(&block->live_in) > 32)
         return;
   }

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_variable *scratch = nir_variable_create(
      nir, nir_var_mem_shared, glsl_array_type(glsl_uint_type(), 64, 0),
      "ticket_flags");
   nir_deref_instr *base = nir_build_deref_var(&b, scratch);
   nir_deref_instr *bytes = nir_build_deref_cast(&b, &base->def, nir_var_mem_shared,
                                                  glsl_uint8_t_type(), 1);
   nir_deref_instr *flag = nir_build_deref_ptr_as_array(&b, bytes, id);
   nir_deref_instr *word = nir_build_deref_array(&b, base, nir_ushr_imm(&b, id, 2));
   nir_store_deref_with_access(&b, flag, nir_imm_intN_t(&b, 0, 8), 1, ACCESS_VOLATILE);

   util_dynarray_foreach (tickets, nir_intrinsic_instr *, p) {
      nir_intrinsic_instr *intr = *p;
      b.cursor = nir_before_instr(&intr->instr);
      nir_store_deref_with_access(&b, flag, nir_imm_intN_t(&b, 1, 8), 1, ACCESS_VOLATILE);
      nir_def *mask = nir_load_deref_with_access(&b, word, ACCESS_VOLATILE);
      /* Prefix sums of four 0/1 bytes cannot carry into the next byte.
       * The high byte counts active lanes, and our own byte includes us.
       */
      nir_def *scan = nir_imul_imm(&b, mask, 0x01010101U);
      nir_def *shift = nir_imul_imm(&b, nir_iand_imm(&b, id, 3), 8);
      nir_def *prefix = nir_iand_imm(&b, nir_ushr(&b, scan, shift), 255);
      nir_def *rank = nir_iadd_imm(&b, prefix, -1);
      nir_def *first = nir_ieq_imm(&b, rank, 0);
      nir_push_if(&b, first);
      nir_def *old = nir_deref_atomic(&b, 32, intr->src[0].ssa,
                                      nir_ushr_imm(&b, scan, 24),
                                      .atomic_op = nir_atomic_op_iadd);
      nir_store_deref_with_access(&b, word, old, 1, ACCESS_VOLATILE);
      nir_pop_if(&b, NULL);

      /* Restore the entire word after reading the base, including the
       * inactive bytes. The next site or loop iteration may change masks.
       * base + rank and the atomic add both wrap modulo 2^32.
       */
      nir_def *start = nir_load_deref_with_access(&b, word, ACCESS_VOLATILE);
      nir_push_if(&b, first);
      nir_store_deref_with_access(&b, word, nir_imm_int(&b, 0), 1, ACCESS_VOLATILE);
      nir_pop_if(&b, NULL);
      nir_def_replace(&intr->def, nir_iadd(&b, start, rank));
   }
   nir_progress(true, impl, nir_metadata_none);
}

static bool
volcanic_partition_atomic_shared_vars(nir_shader *nir,
                                      pco_data *data,
                                      unsigned subgroup_scratch_bytes,
                                      unsigned max_instances,
                                      unsigned max_bytes,
                                      unsigned shmem_usc_slots,
                                      unsigned shmem_max_inst,
                                      bool shmem_multislot_slot_cs,
                                      bool two_slot_csf4,
                                      bool cxtp_ap)
{
   if (PCO_DEBUG(GLOBAL_SHMEM) || data->cs.global_shmem ||
       subgroup_scratch_bytes > 0U || !max_bytes)
      return false;

   bool allow_tickets = two_slot_csf4 && !nir->info.shared_size &&
                        !nir->info.shared_memory_explicit_layout;
   struct util_dynarray tickets = UTIL_DYNARRAY_INIT;
   unsigned num_atomics = 0;
   struct set *atomic_vars = _mesa_pointer_set_create(NULL);
   bool can_partition = true;

   nir_foreach_function_impl(impl, nir) {
      if (!impl->function->is_entrypoint)
         allow_tickets = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (nir_deref_mode_is(d, nir_var_mem_shared) &&
                   d->deref_type == nir_deref_type_cast) {
                  can_partition = false;
                  break;
               }
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_shared:
            case nir_intrinsic_store_shared:
            case nir_intrinsic_shared_atomic:
            case nir_intrinsic_shared_atomic_swap:
               can_partition = false;
               break;
            case nir_intrinsic_copy_deref:
            case nir_intrinsic_memcpy_deref: {
               nir_deref_instr *d0 = nir_src_as_deref(intr->src[0]);
               nir_deref_instr *d1 = nir_src_as_deref(intr->src[1]);
               if ((d0 && nir_deref_mode_is(d0, nir_var_mem_shared)) ||
                   (d1 && nir_deref_mode_is(d1, nir_var_mem_shared)))
                  can_partition = false;
               break;
            }
            case nir_intrinsic_deref_atomic:
            case nir_intrinsic_deref_atomic_swap: {
               nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
               if (d && nir_deref_mode_is(d, nir_var_mem_shared)) {
                  num_atomics++;
                  if (allow_tickets && volcanic_ticket(intr))
                     util_dynarray_append(&tickets, intr);
                  nir_variable *var = nir_deref_instr_get_variable(d);
                  if (!var)
                     can_partition = false;
                  else
                     _mesa_set_add(atomic_vars, var);
               }
               break;
            }
            default:
               break;
            }
            if (!can_partition)
               break;
         }
         if (!can_partition)
            break;
      }
      if (!can_partition)
         break;
   }

   bool partitioned = false;
   if (can_partition && atomic_vars->entries > 0U) {
      bool all_supported = true;
      volcanic_cs_has_supported_atomics(nir, max_instances, NULL, &all_supported, NULL);

      /* Resolve an isolated prefix before deciding which variables to
       * spill. A separate reduction can now finish in Common Store.
       */
      if (allow_tickets && util_dynarray_num_elements(&tickets, nir_intrinsic_instr *) == 1) {
         nir_intrinsic_instr *ticket = util_dynarray_top(&tickets, nir_intrinsic_instr *);
         nir_deref_instr *addr = nir_src_as_deref(ticket->src[0]);
         if (volcanic_fold_ticket(nir_shader_get_entrypoint(nir), ticket)) {
            _mesa_set_remove_key(atomic_vars, addr->var);
            util_dynarray_clear(&tickets);
            num_atomics--;
         }
      }

      unsigned atomic_bytes = 0U, local_bytes = 0U, total_bytes = 0U;
      nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared) {
         unsigned sz = 0U, align = 4U;
         glsl_get_explicit_type_for_size_align(var->type, shared_var_info, &sz, &align);
         align = MAX2(align, 1U);
         total_bytes = ALIGN_POT(total_bytes, align) + sz;
         if (_mesa_set_search(atomic_vars, var)) {
            atomic_bytes = ALIGN_POT(atomic_bytes, align);
            var->data.driver_location = atomic_bytes;
            atomic_bytes += sz;
         } else {
            local_bytes = ALIGN_POT(local_bytes, align);
            local_bytes += sz;
         }
      }

      /* If all shared vars fit in Common Store and CXTP ISA_AP handles all
       * atomic ops natively (no scratch needed), skip global_shmem partitioning.
       */
      if (cxtp_ap && total_bytes <= max_bytes) {
         bool has_ap_atomics = false;
         bool all_ap_supported = false;
         volcanic_cs_ap_atomics_eligible(nir, max_bytes,
                                         &has_ap_atomics, &all_ap_supported);
         if (has_ap_atomics && all_ap_supported)
            goto out;
      }

      /* If all shared vars + atomic CS scratch fit in Common Store and all
       * atomic ops are supported 32-bit ops, keep everything in Common Store
       * and skip global_shmem partitioning altogether.
       */
      const unsigned total_with_cs_atomics =
         ALIGN_POT(total_bytes, 16U) + PCO_VOLCANIC_CS_ATOMIC_SCRATCH_BYTES;
      if (all_supported && total_with_cs_atomics <= max_bytes) {
         goto out;
      }

      /* Only append scratch when all local storage is accounted for by
       * the variables above. An explicit layout can also alias variables.
       */
      const unsigned lanes = nir->info.workgroup_size[0] *
                             nir->info.workgroup_size[1] *
                             nir->info.workgroup_size[2];
      const unsigned with_inputs = ALIGN_POT(local_bytes, 4U) + lanes * 4U;
      if (!nir->info.workgroup_size_variable && lanes > max_instances &&
          !nir->info.shared_size && !nir->info.shared_memory_explicit_layout &&
          with_inputs <= max_bytes) {
         /* Only pay for a second phase if it removes the entire global
          * partition, including the slot broadcast and its two barriers.
          */
         const bool fits = ALIGN_POT(total_bytes, 4U) + lanes * 4U <= max_bytes;
         enum volcanic_reduction reduction = volcanic_combine_shared_atomics(
            nir, lanes, two_slot_csf4, two_slot_csf4 && fits ? num_atomics : 0);
         if (reduction == VOLCANIC_REDUCTION_LOCAL)
            goto out;
         if (reduction == VOLCANIC_REDUCTION_HYBRID)
            local_bytes = with_inputs;
      }

      const bool reserve = two_slot_csf4 && !nir->info.shared_size &&
                           !nir->info.shared_memory_explicit_layout &&
                           ALIGN_POT(local_bytes, 4U) + lanes <= max_bytes;
      if (atomic_bytes > 0U && local_bytes > 0U &&
          local_bytes <= max_bytes) {
         if (allow_tickets && tickets.size &&
             ALIGN_POT(local_bytes, 4U) + lanes <= max_bytes)
            volcanic_combine_tickets(nir, &tickets);

         pco_nir_lower_shared_derefs_to_global(nir, data, atomic_vars,
                                               atomic_bytes, shmem_usc_slots,
                                               shmem_max_inst,
                                               shmem_multislot_slot_cs, reserve,
                                               shared_var_info);
         nir_foreach_variable_with_modes_safe(var, nir, nir_var_mem_shared) {
            if (_mesa_set_search(atomic_vars, var))
               exec_node_remove(&var->node);
         }
         data->cs.global_shmem = true;
         data->cs.global_shmem_size = atomic_bytes;
         data->cs.local_shmem = true;
         partitioned = true;
      }
   }

out:
   util_dynarray_fini(&tickets);
   _mesa_set_destroy(atomic_vars, NULL);
   return partitioned;
}

struct volcanic_coverage_state {
   unsigned samples;
   bool allow_uniform_rank;
};

static bool volcanic_uniform_alpha(nir_def *alpha)
{
   /* nir_lower_alpha_to_coverage selects between the original alpha and
    * 1.0 using draw metadata. Trace just the alpha lane, not the RGB inputs.
    */
   nir_scalar s = nir_scalar_resolved(alpha, 0);
   if (nir_scalar_is_alu(s) && nir_scalar_as_alu(s)->op == nir_op_bcsel)
      s = nir_scalar_chase_alu_src(s, 1);

   if (nir_scalar_is_const(s))
      return true;
   if (!nir_scalar_is_intrinsic(s))
      return false;

   nir_intrinsic_instr *load = nir_scalar_as_intrinsic(s);
   return load->intrinsic == nir_intrinsic_load_push_constant &&
          nir_src_is_const(load->src[0]);
}

/* Distribute four thresholds per sample across a 2x2 quad with dither
 * ranks [0, 2; 3, 1]. Each nibble below is the mask for one more covered
 * sample, in order 0, 1 at 2x and 0, 3, 1, 2 at 4x.
 */
static bool volcanic_lower_coverage(nir_builder *b, nir_intrinsic_instr *intr,
                                    void *data)
{
   if (intr->intrinsic != nir_intrinsic_alpha_to_coverage)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   const struct volcanic_coverage_state *state = data;
   nir_def *rank;
   /* CSF5 uses the first threshold of each group for a constant or
    * directly pushed alpha, even if the other color lanes vary. For
    * example, the first covered sample at 4x starts at code 8, not 32.
    */
   if (state->allow_uniform_rank && volcanic_uniform_alpha(intr->src[0].ssa)) {
      rank = nir_imm_int(b, 0);
   } else {
      nir_def *xy = nir_f2u32(b, nir_load_tile_coord_pco(b, 2));
      nir_def *x = nir_iand_imm(b, nir_channel(b, xy, 0), 1);
      nir_def *y = nir_iand_imm(b, nir_channel(b, xy, 1), 1);
      rank = nir_ixor(b, nir_ishl_imm(b, x, 1), nir_imul_imm(b, y, 3));
   }
   nir_def *a = nir_fsat(b, nir_f2f32(b, intr->src[0].ssa));
   /* Round alpha to eight bits before rounding to a coverage step. */
   const unsigned samples = state->samples;
   const unsigned step = 256 / (samples * 4);
   nir_def *unorm = nir_f2u32(b, nir_fadd_imm(b, nir_fmul_imm(b, a, 255), 0.5f));
   nir_def *steps = nir_ushr_imm(b, nir_iadd_imm(b, unorm, step / 2),
                                 util_logbase2(step));
   nir_def *bias = nir_ixor(b, rank, nir_imm_int(b, 3));
   nir_def *shift = nir_iand_imm(b, nir_iadd(b, steps, bias), ~3u);
   nir_def *masks = nir_imm_int(b, samples == 4 ? 0xfb910 : 0x310);
   nir_def *mask = nir_ushr(b, masks, shift);
   nir_def_replace(&intr->def, nir_u2u16(b, nir_iand_imm(b, mask, 0xf)));
   return true;
}

/* These attachments live in signed half lanes until PBE emit. Restore the
 * destination domain for blending before PFO adds any loads for disabled
 * writes or discarded fragments.
 */
static bool volcanic_lower_blend_dst(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_output || intr->def.num_components != 4)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (!sem.fb_fetch_output || sem.location < FRAG_RESULT_DATA0)
      return false;

   const nir_lower_blend_options *opts = data;
   const unsigned rt = sem.location - FRAG_RESULT_DATA0;
   if (rt >= ARRAY_SIZE(opts->rt) || !opts->rt[rt].colormask)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *dst = &intr->def;
   if (opts->rt[rt].format == PIPE_FORMAT_R10G10B10A2_UNORM ||
       opts->rt[rt].format == PIPE_FORMAT_B10G10R10A2_UNORM) {
      /* A previous draw can leave an out-of-range result or fractional
       * destination alpha on tile. Reconstruct the attachment codes before
       * applying factors, including DST_ALPHA for RGB-only writes.
       */
      nir_def *scale = nir_imm_vec4(b, 1023.0f, 1023.0f, 1023.0f, 3.0f);
      nir_def *codes = nir_f2i32_rtne(b, nir_fmul(b, nir_fsat(b, dst), scale));
      nir_def *color = nir_fdiv(b, nir_i2f32(b, codes), scale);
      nir_def_rewrite_uses_after(dst, color);
      return true;
   }

   if (opts->rt[rt].format != PIPE_FORMAT_R11G11B10_FLOAT)
      return false;

   /* A negative value must not cancel a later contribution. */
   nir_def *clamped = nir_fmax_imm(b, dst, 0.0);
   nir_def *color = nir_color_mask(b, clamped, dst, opts->rt[rt].colormask);
   nir_def_rewrite_uses_after(dst, color);
   return true;
}

/* nir_lower_helper_writes handles global addresses but not the split
 * addresses used for physical storage buffers. Guard these before packing
 * the address and operands into PCO atomics, including after demote.
 */
static bool volcanic_guard_global_write(nir_builder *b,
                                        nir_intrinsic_instr *intr,
                                        UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_global_2x32:
   case nir_intrinsic_global_atomic_2x32:
   case nir_intrinsic_global_atomic_swap_2x32:
      break;
   default:
      return false;
   }

   if (nir_intrinsic_access(intr) & ACCESS_INCLUDE_HELPERS)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_push_if(b, nir_inot(b, nir_is_helper_invocation(b, 1)));
   nir_instr *write = nir_instr_clone(b->shader, &intr->instr);
   nir_builder_instr_insert(b, write);
   nir_pop_if(b, NULL);

   nir_def *result = nir_instr_def(write);
   if (result && !nir_def_is_unused(&intr->def)) {
      /* Helper invocations have an undefined atomic return value. */
      nir_def *undef = nir_undef(b, result->num_components, result->bit_size);
      nir_def_replace(&intr->def, nir_if_phi(b, result, undef));
   } else {
      nir_instr_remove(&intr->instr);
   }

   return true;
}

static void volcanic_blend_precision(nir_lower_blend_options *opts)
{
   for (unsigned i = 0; i < ARRAY_SIZE(opts->rt); ++i) {
      nir_lower_blend_rt *rt = &opts->rt[i];
      /* sRGB also uses a linear RGBA16F tile until PBE emit. Ordinary
       * RGBA8/BGRA8 UNORM instead read and write packed bytes.
       */
      if (rt->format != PIPE_FORMAT_R16G16B16A16_FLOAT &&
          rt->format != PIPE_FORMAT_R8G8B8A8_SRGB &&
          rt->format != PIPE_FORMAT_B8G8R8A8_SRGB)
         continue;

      /* Model the two half lanes in each output word. Complete RG and BA
       * pairs round both weighted terms; an unpaired channel accumulates
       * in FP32. A constant zero alpha equation leaves B unpaired too.
       */
      unsigned mask = rt->colormask;
      if (rt->alpha.func != PIPE_BLEND_MIN && rt->alpha.func != PIPE_BLEND_MAX &&
          rt->alpha.src_factor == PIPE_BLENDFACTOR_ZERO &&
          rt->alpha.dst_factor == PIPE_BLENDFACTOR_ZERO)
         mask &= ~BITFIELD_BIT(3);

      rt->fp16_inputs = true;
      rt->fp16_products = ((mask & 0x3) == 0x3 ? 0x3 : 0) |
                          ((mask & 0xc) == 0xc ? 0xc : 0);
   }
}

/**
 * \brief Lowers a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
void pco_lower_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   pco_diag_set_phase(PCO_COMPILE_PHASE_NIR_LOWER);
   bool internal = nir->info.internal;

   if (nir->info.stage == MESA_SHADER_VERTEX && nir->xfb_info)
      pco_nir_link_clip_cull_vars(nir, NULL);

   NIR_PASS(_,
            nir,
            nir_opt_access,
            &(nir_opt_access_options){ .is_vulkan = true });

   const unsigned max_instances = pco_ctx_subgroup_size(ctx);
   const bool is_volcanic =
      ctx->dev_info && ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;

   unsigned wg_size = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                      nir->info.workgroup_size[2];
   if (is_volcanic && nir->info.stage == MESA_SHADER_COMPUTE &&
       !nir->info.workgroup_size_variable && wg_size && wg_size <= max_instances) {
      NIR_PASS(_, nir, nir_shader_alu_pass, fold_invocation_bound,
               nir_metadata_control_flow, &wg_size);
      NIR_PASS(_, nir, pco_nir_forward_lane_loads);
   }

   /* Turn availability/visibility semantics into ACCESS_COHERENT while the
    * barriers that carry them still have all of their modes.
    */
   NIR_PASS(_, nir, nir_lower_memory_model);

   /* Explicit shared loads/stores have no derefs for opt_barrier_modes
    * to inspect. Their single-slot memory barriers must survive lowering.
    */
   if (!is_volcanic ||
       (nir->info.stage != MESA_SHADER_COMPUTE &&
        nir->info.stage != MESA_SHADER_FRAGMENT &&
        nir->info.stage != MESA_SHADER_VERTEX) ||
       !nir->info.shared_size) {
      if (is_volcanic && nir->info.stage == MESA_SHADER_COMPUTE)
         NIR_PASS(_, nir, pco_nir_opt_barrier_modes);
      else
         NIR_PASS(_, nir, nir_opt_barrier_modes);
   }
   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);
   if (is_volcanic && nir->info.stage == MESA_SHADER_COMPUTE)
      NIR_PASS(_, nir, pco_nir_widen_image_barriers);

   NIR_PASS(_, nir, pco_nir_lower_barriers, data, max_instances, is_volcanic);

   NIR_PASS(_, nir, nir_opt_licm, NULL);

   NIR_PASS(_, nir, nir_lower_memcpy);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_opt_vectorize_io_vars, nir_var_shader_out);

   NIR_PASS(_, nir, pco_nir_prop_access);

   if (is_volcanic && !data->common.robust_buffer_access &&
       nir->info.stage == MESA_SHADER_COMPUTE &&
       !nir->info.workgroup_size_variable && wg_size == 128) {
      struct hash_table numlsb_ht;
      _mesa_hash_table_init(&numlsb_ht, NULL, _mesa_hash_pointer, _mesa_key_pointer_equal);
      bool packed_progress = false;
      NIR_PASS(packed_progress, nir, nir_shader_intrinsics_pass, lower_packed_halfwords,
               nir_metadata_control_flow, &numlsb_ht);
      if (packed_progress)
         NIR_PASS(_, nir, nir_opt_dce);
      _mesa_hash_table_fini(&numlsb_ht, NULL);
   }

   bool progress = false;
   NIR_PASS(progress,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_vec2_index_32bit_offset);

   if (progress)
      NIR_PASS(_, nir, nir_opt_idiv_const, 32);

   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_global,
            nir_address_format_2x32bit_global);

   nir_move_options move_options = nir_move_load_global | nir_move_load_ubo |
                                   nir_move_load_ssbo | nir_move_load_input |
                                   nir_move_load_frag_coord | nir_move_alu |
                                   nir_move_comparisons | nir_move_copies;

   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   unsigned subgroup_scratch_bytes = 0U;
   unsigned cmat_stage_bytes = 0U;
   if (is_volcanic && (nir->info.stage == MESA_SHADER_COMPUTE ||
                       nir->info.stage == MESA_SHADER_FRAGMENT ||
                       nir->info.stage == MESA_SHADER_VERTEX)) {
      nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared) {
         if (var->name &&
             (!strcmp(var->name, "per_invoc_var") ||
              !strcmp(var->name, "per_subgroup_var") ||
              !strcmp(var->name, "per_subgroup_ballot_var") ||
              !strcmp(var->name, "per_invoc_vec4_var") ||
              !strcmp(var->name, "per_subgroup_vec4_var") ||
              !strcmp(var->name, "per_invoc_vec8_var") ||
              !strcmp(var->name, "per_subgroup_vec8_var"))) {
            assert(glsl_type_is_array(var->type));
            const glsl_type *elem = glsl_get_array_element(var->type);
            unsigned elem_bytes = glsl_get_vector_elements(elem) * 4U;
            subgroup_scratch_bytes += glsl_array_size(var->type) * elem_bytes;
         } else if (var->name &&
                    !strncmp(var->name, PCO_CMAT_STAGE_VAR_PREFIX,
                             strlen(PCO_CMAT_STAGE_VAR_PREFIX))) {
            cmat_stage_bytes += glsl_array_size(var->type) * 16U;
         }
      }
   }

   const uint32_t cdm_csf =
      (is_volcanic && ctx->dev_info)
         ? PVR_GET_FEATURE_VALUE(ctx->dev_info, cdm_control_stream_format, 5U)
         : 5U;
   const unsigned shmem_usc_slots =
      is_volcanic ? 128U : PVR_GET_FEATURE_VALUE(ctx->dev_info, usc_slots, 0U);
   const unsigned shmem_max_inst =
      (is_volcanic && cdm_csf >= 5U) ? UINT32_MAX : max_instances;
   const bool shmem_multislot_slot_cs = is_volcanic && cdm_csf < 5U;

   const bool cxtp_ap = is_volcanic && cdm_csf == 4U && !PCO_DEBUG(GLOBAL_SHMEM);
   const bool two_slot_csf4 = is_volcanic && cdm_csf == 4 &&
                              max_instances == 128 && wg_size == 256 &&
                              !nir->info.workgroup_size_variable &&
                              data->common.uses.barriers;
   unsigned shmem_budget = 0;
   if (is_volcanic && nir->info.stage == MESA_SHADER_COMPUTE) {
      shmem_budget = pco_volcanic_shmem_budget(ctx);
      volcanic_partition_atomic_shared_vars(nir, data, subgroup_scratch_bytes,
                                            max_instances, shmem_budget,
                                            shmem_usc_slots, shmem_max_inst,
                                            shmem_multislot_slot_cs, two_slot_csf4,
                                            cxtp_ap);
   }

   NIR_PASS(_,
            nir,
            nir_lower_vars_to_explicit_types,
            nir_var_mem_shared,
            shared_var_info);

   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_push_const | nir_var_mem_shared,
            nir_address_format_32bit_offset);
   /* Keep Volcanic shared accesses together for burst lowering. */
   if (!is_volcanic)
      NIR_PASS(_, nir, nir_lower_io_to_scalar,
               nir_var_mem_push_const | nir_var_mem_shared, NULL, NULL);

   if (is_volcanic && nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir->info.shared_size) {
      data->fs.global_shmem = true;
      data->fs.global_shmem_size = nir->info.shared_size;
   }
   if (is_volcanic && nir->info.stage == MESA_SHADER_VERTEX &&
       nir->info.shared_size) {
      data->vs.global_shmem = true;
      data->vs.global_shmem_size = nir->info.shared_size;
   }
   if (!data->cs.local_shmem && nir->info.stage == MESA_SHADER_COMPUTE &&
       nir->info.shared_size) {
      bool use_ap_atomics = false;
      data->cs.global_shmem |=
         PCO_DEBUG(GLOBAL_SHMEM) ||
         (is_volcanic ? volcanic_spill_shmem(nir, subgroup_scratch_bytes,
                                             max_instances, shmem_budget,
                                             two_slot_csf4, cxtp_ap,
                                             &use_ap_atomics)
                      : should_spill_shmem(ctx, nir->info.shared_size));
      if (is_volcanic && !data->cs.global_shmem) {
         data->cs.local_shmem = true;
         data->cs.local_ap_atomics = use_ap_atomics;
      }
   }
   bool local_shmem = data->cs.local_shmem;
   if (is_volcanic && nir->info.stage == MESA_SHADER_COMPUTE &&
       nir->info.shared_size && nir->info.zero_initialize_shared_memory) {
      const unsigned zero_size =
         !local_shmem ? pco_global_shmem_stride(nir->info.shared_size)
                      : ALIGN_POT(nir->info.shared_size, 16);
      const unsigned wg_size = nir->info.workgroup_size[0] *
                               nir->info.workgroup_size[1] *
                               nir->info.workgroup_size[2];
      if (!nir->info.workgroup_size_variable && wg_size > 0U) {
         NIR_PASS(_, nir, nir_zero_initialize_shared_memory, zero_size, 16);
      } else {
         NIR_PASS(_, nir, volcanic_zero_initialize_shared_memory_variable,
                  zero_size, 16);
      }
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, pco_nir_lower_barriers, data, max_instances, is_volcanic);
   }

   if (is_volcanic && local_shmem && !data->cs.global_shmem &&
       !data->cs.local_ap_atomics &&
       nir->info.stage == MESA_SHADER_COMPUTE && nir->info.shared_size) {
      bool lowered_cs_atomics = false;
      NIR_PASS(lowered_cs_atomics, nir, pco_nir_lower_shared_atomics_to_cs,
               max_instances);
      if (lowered_cs_atomics) {
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
         NIR_PASS(_, nir, nir_opt_cse);
      }
   }

   if (is_volcanic) {
      /* Explicit IO can leave a separate copy of the buffer index on
       * each load. Canonicalize those indices before merging halfwords.
       */
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_cse);
      /* Cooperative matrix staging doesn't make a shader a tiled compute
       * shader: matrix loads never leave the bounds of their matrix.
       */
      const unsigned app_shared_size =
         nir->info.shared_size > cmat_stage_bytes
            ? nir->info.shared_size - cmat_stage_bytes
            : 0U;
      const unsigned effective_shared_size =
         app_shared_size > subgroup_scratch_bytes
            ? app_shared_size - subgroup_scratch_bytes
            : app_shared_size;
      if (data->common.robust_buffer_access &&
          (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_FRAGMENT)) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_mem_ubo, static_gfx_ubo, NULL);
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, volcanic_merge_block_loads, &data->common, false, false, NULL, NULL);
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  lower_volcanic_bounded_ubo_load,
                  nir_metadata_control_flow, &data->common);
      }
      const bool tiled_compute = nir->info.stage == MESA_SHADER_COMPUTE &&
                                 effective_shared_size >= 1536;
      const bool robust_ssbos = data->common.robust_buffer_access ||
                                data->common.robust_ssbo_access;
      if (robust_ssbos || tiled_compute) {
         /* Tiled compute can fetch beyond the logical matrix dimensions.
          * Guard the original access before widening subword loads to
          * dwords so a halfword at the end of a descriptor stays readable.
          * The widened fetch stays within the page-aligned buffer backing.
          */
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_cse);
         if (data->common.robust_buffer_access &&
             nir->info.stage == MESA_SHADER_COMPUTE) {
            /* A descriptor can end between two components of a vector. */
            NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                     clamp_volcanic_vector_offset,
                     nir_metadata_control_flow, &data->common);
            NIR_PASS(_, nir, nir_lower_io_to_scalar,
                     nir_var_mem_ubo | nir_var_mem_ssbo,
                     robustness_filter, &data->common);
            NIR_PASS(_, nir, nir_opt_cse);
            {
               const bool xblock_ok =
                  !volcanic_tight_ubo_budget(ctx, nir) &&
                  pco_nir_is_volcanic_multi_slot_barrier(ctx, nir, data);
               const bool local_only =
                  !xblock_ok || !data->volcanic.merge_cross_block_loads;
               const bool split_xblock =
                  xblock_ok && data->volcanic.split_cross_block_loads;
               bool has_cross_block = false;
               bool has_mixed_cross_block = false;
               NIR_PASS(_, nir, volcanic_merge_block_loads, &data->common,
                        local_only, split_xblock,
                        (xblock_ok && local_only) ? &has_cross_block : NULL,
                        (xblock_ok && local_only) ? &has_mixed_cross_block : NULL);
               if (has_cross_block)
                  data->volcanic.has_cross_block_loads = true;
               if (has_mixed_cross_block)
                  data->volcanic.has_mixed_cross_block_loads = true;
            }
            NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                     lower_volcanic_bounded_ubo_load,
                     nir_metadata_control_flow, &data->common);
         }
         /* Use predicated pre-zeroed LD.BOUNDED for aligned compute SSBO loads
          * (both tiled compute and robustBufferAccess=1).
          */
         if ((tiled_compute ||
              (robust_ssbos && nir->info.stage == MESA_SHADER_COMPUTE)) &&
             debug_get_bool_option("PVR_VOLCANIC_LD_BOUNDED", true))
            NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                     lower_volcanic_bounded_ssbo_load,
                     nir_metadata_control_flow, &data->common);
         NIR_PASS(_, nir, nir_lower_robust_access_predicated, robustness_filter,
                  &data->common);
      }

      struct volcanic_packed_io_ctx packed_io_ctx = {
         .dwords_only = false,
         .local_shmem = local_shmem,
         .cap_shared_load_64 =
            !local_shmem &&
            (data->volcanic.shared_load_pairs ||
             data->volcanic.stream_shared_loads ||
             data->volcanic.schedule_for_pressure ||
             volcanic_has_loop_shared_load(nir)),
      };
      NIR_PASS(_, nir, nir_opt_load_store_vectorize,
               &(nir_load_store_vectorize_options){
                  .modes = nir_var_mem_shared | nir_var_mem_ssbo,
                  .callback = vectorize_volcanic_packed_io,
                  .robust_modes = robust_ssbos ? nir_var_mem_ssbo : 0,
                  .cb_data = &packed_io_ctx,
               });
      NIR_PASS(_,
               nir,
               nir_lower_mem_access_bit_sizes,
               &(nir_lower_mem_access_bit_sizes_options){
                  .callback = volcanic_mem_access_size_align,
                  .modes = nir_var_mem_ssbo | nir_var_mem_ubo |
                           nir_var_mem_global | nir_var_mem_shared |
                           nir_var_mem_push_const,
                  .may_lower_unaligned_stores_to_atomics = true,
                  .cb_data = &local_shmem,
               });
      /* Splitting a 64-bit push load creates a vec2. Scalarize it while
       * offsets are still in bytes: after pco_nir_lower_io, shrinking to
       * the high word would add four dwords instead of one.
       */
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_mem_push_const, NULL, NULL);

      /* Robust loads merge the value and zero through a phi. Split that
       * phi too so algebraic can cancel the 64-bit packs and unpacks.
       */
      NIR_PASS(_, nir, nir_lower_64bit_phis);
      NIR_PASS(_, nir, pco_nir_lower_global_2x32_access);
      pco_nir_lower_volcanic_sub32(nir);
      NIR_PASS(_, nir, pco_nir_lower_volcanic_sdot_4x8);
      NIR_PASS(_, nir, nir_opt_cse);
      NIR_PASS(_, nir, nir_opt_licm, NULL);
   }

   if (!is_volcanic && data->common.robust_buffer_access) {
      NIR_PASS(_,
               nir,
               nir_lower_robust_access,
               robustness_filter,
               &data->common);
   }

   if ((nir->info.stage == MESA_SHADER_COMPUTE && data->cs.global_shmem &&
        !data->cs.local_shmem) ||
       (nir->info.stage == MESA_SHADER_FRAGMENT && data->fs.global_shmem) ||
       (nir->info.stage == MESA_SHADER_VERTEX && data->vs.global_shmem)) {
      /* On Volcanic CSF5+, SR[9]*128 + SR[56] (cluster * 128 + local_addr_inst)
       * uniquely identifies each resident workgroup across all clusters and
       * multi-slot workgroups. On CSF4, SR[56] reads 0, so single-slot
       * workgroups use SR[9]*128 + SR[11] (cluster * 128 + hardware USC slot)
       * and multi-slot workgroups (> max_instances) broadcast Wave 0's SR[11]
       * through Common Store cs[3] across prologue/epilogue barriers.
       * Fragment/vertex shaders are single-slot tasks and use SR[9]*128+SR[11].
       */
      const bool gfx_sg_shmem = nir->info.stage != MESA_SHADER_COMPUTE;
      NIR_PASS(_,
               nir,
               pco_nir_lower_shared_io_to_global,
               data,
               shmem_usc_slots,
               gfx_sg_shmem ? UINT32_MAX : shmem_max_inst,
               gfx_sg_shmem ? false : shmem_multislot_slot_cs);
   }

   if (!is_volcanic && data->common.null_descriptor) {
      NIR_PASS(_,
               nir,
               pco_nir_lower_null_descriptors,
               pco_nir_lower_null_descriptor_all);
   }

   if (is_volcanic) {
      NIR_PASS(_,
               nir,
               nir_lower_non_uniform_access,
               &(nir_lower_non_uniform_access_options){
                  .types = nir_lower_non_uniform_texture_access |
                           nir_lower_non_uniform_texture_query |
                           nir_lower_non_uniform_image_access |
                           nir_lower_non_uniform_image_query,
               });
   }

   NIR_PASS(_, nir, pco_nir_lower_vk, data);
   if (is_volcanic) {
      pco_nir_lower_null_descriptor_options guards = 0;
      if (data->common.null_descriptor)
         guards |= pco_nir_lower_volcanic_null_images;
      if (data->common.robust_buffer_access)
         guards |= pco_nir_lower_volcanic_robust_texel_buffers;
      if (data->common.robust_image_access2)
         guards |= pco_nir_lower_volcanic_robust_images;
      if (guards)
         NIR_PASS(_, nir, pco_nir_lower_null_descriptors, guards);

      /* Fold the zero byte displacement from load_vulkan_descriptor before
       * distinguishing constant and indexed inline loads.
       */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      for (unsigned s = 0; s < ARRAY_SIZE(data->common.desc_sets); ++s) {
         pco_descriptor_set_data *set_data = &data->common.desc_sets[s];
         if (set_data->dynamic_access)
            set_data->in_memory = true;
      }
   }
   NIR_PASS(_, nir, pco_nir_lower_io, data, local_shmem);

   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   nir_variable_mode vec_modes = nir->info.stage == MESA_SHADER_FRAGMENT
                                    ? nir_var_shader_out
                                    : nir_var_shader_in;
   NIR_PASS(_, nir, nir_lower_io_to_scalar, vec_modes, NULL, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_vectorize_io, vec_modes, false);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && !internal) {
      NIR_PASS(_, nir, nir_lower_helper_writes, true);
      if (is_volcanic)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  volcanic_guard_global_write, nir_metadata_none, NULL);
   }

   /* Internal shaders will be using invalid32 types at this stage. */
   if (!internal)
      NIR_PASS(_, nir, nir_unlower_io_to_vars, true);

   if (nir->info.stage == MESA_SHADER_VERTEX && !internal)
      pco_nir_lower_clip_cull_vars(nir);

   NIR_PASS(_, nir, pco_nir_lower_images, data, ctx);
   NIR_PASS(_, nir, pco_nir_lower_atomics, data, max_instances, is_volcanic);
   NIR_PASS(_,
            nir,
            nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txd_cube_map = !is_volcanic ||
                                     (cdm_csf != 4U && cdm_csf != 5U),
               .lower_tg4_offsets = true,
            });
   NIR_PASS(_, nir, pco_nir_lower_tex, data, ctx);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      const bool is_volcanic =
         ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
      /* Snapshot the application rate before coverage lowering can force
       * sample-rate execution for its own discard checks. Those still test
       * SampleId, but must not narrow a pixel shader's SampleMask input.
       */
      const bool use_input_coverage =
         is_volcanic && !internal && data->fs.rasterization_samples > 1 &&
         !data->fs.uses.sample_shading && !nir->info.fs.uses_sample_shading &&
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);
      const bool writes_sample_mask =
         (nir->info.outputs_written &
          BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) != 0;
      const bool writes_depth =
         (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)) != 0;
      /* The mask store becomes a discard indexed by SampleId. At pixel
       * rate that would apply one bit to the entire fragment.
       */
      if (is_volcanic && writes_sample_mask && data->fs.rasterization_samples > 1)
         data->fs.uses.sample_shading = true;

      const bool reads_coverage_or_helper =
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN) ||
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_HELPER_INVOCATION) ||
         nir->info.fs.uses_sample_shading;
      const bool color_only_discard =
         is_volcanic && !internal && data->fs.uses.color_only_discard &&
         data->fs.rasterization_samples <= 1U &&
         !writes_sample_mask && !reads_coverage_or_helper &&
         !data->fs.uses.alpha_to_coverage &&
         !writes_depth && !nir->info.writes_memory &&
         data->fs.z_replicate == ~0u;
      const bool no_isp_feedback =
         is_volcanic && !internal && !data->fs.depth_clamp.count &&
         !writes_sample_mask &&
         (!nir->info.fs.uses_discard || color_only_discard) &&
         !data->fs.uses.alpha_to_coverage && !writes_depth &&
         !nir->info.writes_memory && data->fs.z_replicate == ~0u;
      data->fs.uses.no_isp_feedback = no_isp_feedback;
      data->fs.uses.color_only_discard =
         no_isp_feedback && color_only_discard && nir->info.fs.uses_discard;

      /* A fast-link epilogue is internal, but owns the application's
       * alpha operations. If the body already needs ISP feedback, fold
       * coverage into that test instead: the enable comes from fs.meta
       * at draw time and the linker selects the execution rate.
       */
      const bool lower_alpha = !internal || data->fs.gpl_epilogue;
      if (lower_alpha && !no_isp_feedback) {
         const bool body_feedback = data->fs.gpl_defer_epilogue &&
                                    !nir->info.fs.early_fragment_tests;
         if (!is_volcanic || data->fs.uses.alpha_to_coverage || body_feedback) {
            const bool sample_shading = data->fs.uses.sample_shading;
            NIR_PASS(_, nir, pco_nir_lower_alpha_to_coverage);
            /* The sample check discards individual invocations. At pixel
             * rate it would apply the sample-zero decision to every sample.
             */
            if (is_volcanic) {
               const bool csf5 = cdm_csf == 5;
               /* The fast-link epilogue sees alpha through an ABI temp.
                * Folding coverage into body feedback must use the same
                * pixel rank even when the body can prove alpha uniform.
                */
               struct volcanic_coverage_state state = {
                  .samples = data->fs.rasterization_samples,
                  .allow_uniform_rank = csf5 && !body_feedback,
               };
               if (state.samples > 1)
                  data->fs.uses.sample_shading = true;
               if ((state.samples == 1 && csf5) ||
                   state.samples == 2 || state.samples == 4)
                  NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                           volcanic_lower_coverage, nir_metadata_control_flow,
                           &state);
            }
            if (body_feedback)
               data->fs.uses.sample_shading = sample_shading;
         }
      }

      if (!data->fs.gpl_defer_epilogue) {
         if ((!internal && !no_isp_feedback) ||
             (lower_alpha && data->fs.uses.alpha_to_one))
            NIR_PASS(_, nir, pco_nir_lower_alpha_to_one);

         if (is_volcanic)
            volcanic_blend_precision(&data->fs.blend_opts);

         NIR_PASS(_, nir, nir_lower_blend, &data->fs.blend_opts);
         if (is_volcanic && nir->info.fs.uses_fbfetch_output)
            NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                     volcanic_lower_blend_dst, nir_metadata_control_flow,
                     &data->fs.blend_opts);
      }

      nir_opt_peephole_select_options peep_opts = {
         .limit = 0,
         .discard_ok = true,
      };
      NIR_PASS(_, nir, nir_opt_peephole_select, &peep_opts);
      if (!data->fs.gpl_epilogue)
         NIR_PASS(_, nir, pco_nir_lower_interpolation, &data->fs);
      /* Volcanic already applies raster coverage and the draw sample mask.
       * ISP feedback alone doesn't imply sample-rate execution: inserting
       * a SampleId test here can reject a whole pixel missing sample zero.
       */
      if (!internal && !no_isp_feedback &&
          (!is_volcanic || writes_sample_mask || data->fs.uses.alpha_to_coverage))
         NIR_PASS(_, nir, pco_nir_lower_sample_mask_out);
      NIR_PASS(_, nir, pco_nir_pfo, &data->fs);
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
      NIR_PASS(_, nir, pco_nir_lower_fs_intrinsics, use_input_coverage);
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* If needed, duplicate the point size for xfb prior to it being clamped.
       */
      NIR_PASS(_, nir, pco_nir_point_size_xfb);

      NIR_PASS(_,
               nir,
               nir_lower_point_size,
               PVR_POINT_SIZE_RANGE_MIN,
               PVR_POINT_SIZE_RANGE_MAX);

      if (!internal)
         NIR_PASS(_, nir, pco_nir_point_size);

      NIR_PASS(_, nir, pco_nir_pvi, &data->vs);
      NIR_PASS(_, nir, pco_nir_lower_vs_intrinsics);
   }

   if (!nir->info.internal && !is_volcanic && PCO_DEBUG(PREAMBLE)) {
      NIR_PASS(_, nir, nir_opt_reassociate, nir_reassociate_cse_heuristic);

      NIR_PASS(_, nir, pco_nir_opt_preamble, data, false);
      NIR_PASS(_, nir, pco_nir_lower_preamble_to_scalar);
   }

   if (data->common.uses.usclib) {
      assert(ctx->usclib);

      nir_link_shader_functions(nir, ctx->usclib);
      NIR_PASS(_, nir, nir_inline_functions);
      nir_remove_non_entrypoints_or_preamble(nir);
      if (is_volcanic && data->cs.global_shmem) {
         NIR_PASS(_,
                  nir,
                  pco_nir_lower_shared_io_to_global,
                  data,
                  shmem_usc_slots,
                  shmem_max_inst,
                  shmem_multislot_slot_cs);
      }
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_derefs);
      NIR_PASS(_,
               nir,
               nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp,
               NULL);
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_explicit_types,
               nir_var_shader_temp | nir_var_function_temp,
               glsl_get_cl_type_size_align);

      NIR_PASS(_, nir, nir_opt_idiv_const, 32);
      NIR_PASS(_,
               nir,
               nir_lower_idiv,
               &(nir_lower_idiv_options){
                  .allow_fp16 = false,
               });
   }

   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out,
            NULL,
            NULL);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   pco_nir_opt(ctx, nir, data, true);

   if (is_volcanic) {
      NIR_PASS(_, nir, pco_nir_share_image_desc_loads);
      if (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_FRAGMENT)
         NIR_PASS(_, nir, pco_nir_batch_image_desc_loads, data);
      if (data->common.null_descriptor) {
         /* Equal checks have to be the same value to be recognized. */
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, pco_nir_join_null_guards);
      }
   }

   NIR_PASS(_, nir, nir_opt_vectorize_io, nir_var_shader_in, false);

   /* Special case for frag coords:
    * - x,y come from (non-consecutive) special regs - always scalar.
    * - z,w are iterated and driver will make sure they're consecutive.
    *   - TODO: keep scalar for now, but add pass to vectorize.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_,
               nir,
               nir_lower_io_to_scalar,
               nir_var_shader_in,
               frag_in_scalar_filter,
               nir);
   }

   pco_nir_opt(ctx, nir, data, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_lower_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool
fold_trivial_and_deriv_neg_cb(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.num_components != 1U)
         return false;

      const unsigned bit_size = alu->def.bit_size;
      const uint64_t all_ones =
         bit_size == 64U ? ~0ULL : ((1ULL << bit_size) - 1ULL);

      nir_def *repl = NULL;
      switch (alu->op) {
      case nir_op_bcsel:
         if (nir_src_is_const(alu->src[0].src)) {
            unsigned idx = nir_src_comp_as_bool(alu->src[0].src,
                                                alu->src[0].swizzle[0])
                              ? 1U
                              : 2U;
            b->cursor = nir_before_instr(instr);
            repl = nir_mov_alu(b, alu->src[idx], 1U);
         }
         break;

      case nir_op_iand:
         for (unsigned i = 0; i < 2U; i++) {
            if (!nir_src_is_const(alu->src[i].src))
               continue;
            uint64_t c = nir_src_comp_as_uint(alu->src[i].src,
                                              alu->src[i].swizzle[0]);
            if (c == 0U) {
               b->cursor = nir_before_instr(instr);
               repl = nir_imm_intN_t(b, 0, bit_size);
               break;
            }
            if (c == all_ones) {
               b->cursor = nir_before_instr(instr);
               repl = nir_mov_alu(b, alu->src[1U - i], 1U);
               break;
            }
         }
         break;

      case nir_op_ior:
         for (unsigned i = 0; i < 2U; i++) {
            if (!nir_src_is_const(alu->src[i].src))
               continue;
            uint64_t c = nir_src_comp_as_uint(alu->src[i].src,
                                              alu->src[i].swizzle[0]);
            if (c == 0U) {
               b->cursor = nir_before_instr(instr);
               repl = nir_mov_alu(b, alu->src[1U - i], 1U);
               break;
            }
            if (c == all_ones) {
               b->cursor = nir_before_instr(instr);
               repl = nir_imm_intN_t(b, all_ones, bit_size);
               break;
            }
         }
         break;

      case nir_op_ixor:
         for (unsigned i = 0; i < 2U; i++) {
            if (!nir_src_is_const(alu->src[i].src))
               continue;
            uint64_t c = nir_src_comp_as_uint(alu->src[i].src,
                                              alu->src[i].swizzle[0]);
            if (c == 0U) {
               b->cursor = nir_before_instr(instr);
               repl = nir_mov_alu(b, alu->src[1U - i], 1U);
               break;
            }
         }
         break;

      default:
         break;
      }

      if (!repl)
         return false;

      nir_def_rewrite_uses(&alu->def, repl);
      nir_instr_remove(instr);
      return true;
   }

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddy_coarse:
      case nir_intrinsic_ddy_fine:
         break;
      default:
         return false;
      }

      if (intr->def.num_components != 1U || intr->def.bit_size != 32U)
         return false;

      nir_instr *src_instr = nir_def_instr(intr->src[0].ssa);
      if (src_instr->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *src_alu = nir_instr_as_alu(src_instr);
      if (src_alu->op != nir_op_fneg || src_alu->def.num_components != 1U ||
          src_alu->def.bit_size != 32U)
         return false;

      b->cursor = nir_before_instr(instr);
      nir_def *inner = nir_mov_alu(b, src_alu->src[0], 1U);
      nir_src_rewrite(&intr->src[0], inner);

      b->cursor = nir_after_instr(instr);
      nir_def *neg = nir_fneg(b, &intr->def);
      nir_def_rewrite_uses_after(&intr->def, neg);
      return true;
   }

   return false;
}

bool
pco_nir_fold_trivial_and_deriv_neg(nir_shader *nir)
{
   return nir_shader_instructions_pass(nir,
                                       fold_trivial_and_deriv_neg_cb,
                                       nir_metadata_control_flow,
                                       NULL);
}

static bool
lower_phi_with_undefs(nir_builder *b, nir_phi_instr *phi, UNUSED void *cb_data)
{
   bool progress = false;
   nir_foreach_phi_src (phi_src, phi) {
      if (nir_src_is_undef(phi_src->src)) {
         b->cursor = nir_after_block(phi_src->pred);
         nir_src_rewrite(&phi_src->src,
                         nir_imm_intN_t(b, 0, phi_src->src.ssa->bit_size));
         progress = true;
      }
   }

   return progress;
}

static bool
remat_load_const(nir_builder *b, nir_instr *instr, void *cb_data)
{
   if (instr->type != nir_instr_type_load_const)
      return false;

   nir_load_const_instr *nconst = nir_instr_as_load_const(instr);

   if (list_is_singular(&nconst->def.uses))
      return false;

   const bool reuse_pooled = cb_data && *(const bool *)cb_data;
   if (reuse_pooled && nconst->def.num_components == 1 &&
       nconst->def.bit_size == 32 &&
       pco_volcanic_sc_lookup(nconst->value[0].u32) < 0) {
      unsigned uses = 0;
      nir_foreach_use(src, &nconst->def) {
         nir_instr *use = nir_src_use_instr(src);
         if (use->type == nir_instr_type_alu &&
             nir_instr_as_alu(use)->op == nir_op_udot_4x8_uadd)
            return false;
         if (use->block == instr->block)
            uses++;
      }
      if (uses >= 4)
         return false;
   }

   nir_foreach_use (src, &nconst->def) {
      nir_instr *use = nir_src_use_instr(src);
      if (use->type == nir_instr_type_alu && nir_instr_as_alu(use)->op == nir_op_usub_sat)
         return false;
   }

   nir_foreach_use_safe (src, &nconst->def) {
      nir_instr *use_instr = nir_src_use_instr(src);
      b->cursor = nir_before_instr(use_instr);

      nir_def *remat_const = nir_build_imm(b,
                                           nconst->def.num_components,
                                           nconst->def.bit_size,
                                           nconst->value);

      nir_src_rewrite(src, remat_const);
   }

   nir_instr_remove(instr);

   return true;
}

static unsigned block_loop_depth(const nir_block *block)
{
   unsigned depth = 0U;
   for (const nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         depth++;
   }
   return depth;
}

static bool remat_cheap_alu(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;

   switch (alu->op) {
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_ineg:
   case nir_op_inot:
      break;
   default:
      return false;
   }

   unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
   if (num_srcs == 2 &&
       !nir_src_is_const(alu->src[0].src) &&
       !nir_src_is_const(alu->src[1].src)) {
      return false;
   }

   if (list_is_singular(&alu->def.uses))
      return false;

   /* Do not clone high-fanout values, values that must stay live for a phi/if
    * use anyway, or loop-invariant ALU ops into deeper loops (e.g. rounded
    * buffer sizes shared across many bounded loads).
    */
   const unsigned def_depth = block_loop_depth(instr->block);
   unsigned uses = 0U;
   nir_foreach_use_including_if (src, &alu->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *use_instr = nir_src_use_instr(src);
      if (use_instr->type == nir_instr_type_phi)
         return false;
      if (block_loop_depth(use_instr->block) > def_depth)
         return false;
      if (++uses > 8U)
         return false;
   }

   bool progress = false;
   nir_foreach_use_safe (src, &alu->def) {
      nir_instr *use_instr = nir_src_use_instr(src);
      nir_instr *clone = nir_instr_clone(b->shader, instr);
      nir_instr_insert_before(use_instr, clone);
      nir_src_rewrite(src, &nir_instr_as_alu(clone)->def);
      progress = true;
   }

   if (nir_def_is_unused(&alu->def))
      nir_instr_remove(instr);

   return progress;
}

enum volcanic_half_val_kind {
   VOLCANIC_HALF_VAL_INVALID = 0,
   VOLCANIC_HALF_VAL_CONST,
   VOLCANIC_HALF_VAL_F2F16,
   VOLCANIC_HALF_VAL_SELF_REG,
};

struct volcanic_half_val_rec {
   enum volcanic_half_val_kind kind;
   nir_op f2f16_op;
   uint16_t const_u16;
   nir_def *val16;
};

struct volcanic_half_store_rec {
   nir_intrinsic_instr *store;
   nir_block *block;
   bool is_bcsel;
   nir_scalar bcsel_cond;
   struct volcanic_half_val_rec val_t;
   struct volcanic_half_val_rec val_f;
};

struct volcanic_half_reg_rec {
   nir_intrinsic_instr *decl;
   bool ineligible;
   bool paired;
   struct volcanic_half_store_rec *stores;
   unsigned num_stores;
   unsigned cap_stores;
   nir_intrinsic_instr **loads;
   unsigned num_loads;
   unsigned cap_loads;
};

static bool
classify_volcanic_half_val(nir_scalar s,
                           nir_def *self_reg_def,
                           struct volcanic_half_val_rec *out)
{
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_mov &&
          s.def->num_components == 1)
      s = nir_scalar_resolved(nir_scalar_chase_alu_src(s, 0).def,
                              nir_scalar_chase_alu_src(s, 0).comp);

   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *ld = nir_instr_as_intrinsic(nir_def_instr(s.def));
      if (ld->intrinsic == nir_intrinsic_load_reg &&
          ld->src[0].ssa == self_reg_def &&
          nir_intrinsic_base(ld) == 0 &&
          !nir_intrinsic_legacy_fabs(ld) &&
          !nir_intrinsic_legacy_fneg(ld) &&
          ld->def.num_components == 1 && ld->def.bit_size == 32 &&
          list_is_singular(&ld->def.uses)) {
         *out = (struct volcanic_half_val_rec){
            .kind = VOLCANIC_HALF_VAL_SELF_REG,
         };
         return true;
      }
      return false;
   }

   if (nir_scalar_is_const(s)) {
      uint64_t val = nir_scalar_as_uint(s);
      if (val >> 16)
         return false;
      *out = (struct volcanic_half_val_rec){
         .kind = VOLCANIC_HALF_VAL_CONST,
         .const_u16 = (uint16_t)val,
      };
      return true;
   }

   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_u2u32 ||
       s.def->bit_size != 32 || s.def->num_components != 1)
      return false;

   nir_scalar v16 = nir_scalar_chase_alu_src(s, 0);
   v16 = nir_scalar_resolved(v16.def, v16.comp);
   if (v16.def->bit_size != 16 || v16.def->num_components != 1 ||
       !nir_scalar_is_alu(v16))
      return false;

   nir_op fop = nir_scalar_alu_op(v16);
   if (fop != nir_op_f2f16 && fop != nir_op_f2f16_rtne &&
       fop != nir_op_f2f16_rtz)
      return false;

   *out = (struct volcanic_half_val_rec){
      .kind = VOLCANIC_HALF_VAL_F2F16,
      .f2f16_op = fop,
      .val16 = v16.def,
   };
   return true;
}

static bool
classify_volcanic_half_store(nir_intrinsic_instr *store,
                             struct volcanic_half_store_rec *out)
{
   if (nir_intrinsic_base(store) != 0 ||
       nir_intrinsic_write_mask(store) != 1 ||
       nir_intrinsic_legacy_fsat(store))
      return false;

   nir_scalar s = nir_scalar_resolved(store->src[0].ssa, 0);
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_mov &&
          s.def->num_components == 1) {
      nir_scalar next = nir_scalar_chase_alu_src(s, 0);
      s = nir_scalar_resolved(next.def, next.comp);
   }

   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_bcsel &&
       s.def->bit_size == 32 && s.def->num_components == 1) {
      nir_scalar cond = nir_scalar_chase_alu_src(s, 0);
      cond = nir_scalar_resolved(cond.def, cond.comp);
      nir_scalar arm_t = nir_scalar_chase_alu_src(s, 1);
      arm_t = nir_scalar_resolved(arm_t.def, arm_t.comp);
      nir_scalar arm_f = nir_scalar_chase_alu_src(s, 2);
      arm_f = nir_scalar_resolved(arm_f.def, arm_f.comp);

      struct volcanic_half_val_rec val_t;
      struct volcanic_half_val_rec val_f;
      if (!classify_volcanic_half_val(arm_t, store->src[1].ssa, &val_t) ||
          !classify_volcanic_half_val(arm_f, store->src[1].ssa, &val_f))
         return false;

      *out = (struct volcanic_half_store_rec){
         .store = store,
         .block = store->instr.block,
         .is_bcsel = true,
         .bcsel_cond = cond,
         .val_t = val_t,
         .val_f = val_f,
      };
      return true;
   }

   struct volcanic_half_val_rec val;
   if (!classify_volcanic_half_val(s, store->src[1].ssa, &val))
      return false;

   *out = (struct volcanic_half_store_rec){
      .store = store,
      .block = store->instr.block,
      .val_t = val,
   };
   return true;
}

static bool
volcanic_half_val_compatible(const struct volcanic_half_val_rec *a,
                             const struct volcanic_half_val_rec *b)
{
   if (a->kind != b->kind)
      return false;
   if (a->kind == VOLCANIC_HALF_VAL_F2F16 && a->f2f16_op != b->f2f16_op)
      return false;
   return true;
}

static bool
volcanic_half_u16_to_f32_valid(nir_def *u16_def)
{
   nir_foreach_use_including_if (u16_use, u16_def) {
      if (nir_src_is_if(u16_use))
         return false;
      nir_instr *fuser = nir_src_use_instr(u16_use);
      if (fuser->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *cvt = nir_instr_as_alu(fuser);
      if (cvt->op != nir_op_f2f32 || cvt->def.num_components != 1 ||
          cvt->def.bit_size != 32)
         return false;
   }
   return true;
}

static bool
volcanic_half_narrow_use_valid(nir_def *def)
{
   nir_foreach_use_including_if (use, def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *narrow = nir_instr_as_alu(user);
      if (narrow->op != nir_op_u2u16 || narrow->def.num_components != 1 ||
          narrow->def.bit_size != 16 ||
          !volcanic_half_u16_to_f32_valid(&narrow->def))
         return false;
   }
   return true;
}

static bool
is_volcanic_half_store_self_load(nir_intrinsic_instr *load)
{
   if (!list_is_singular(&load->def.uses))
      return false;
   nir_src *use = list_first_entry(&load->def.uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return false;
   nir_instr *user = nir_src_use_instr(use);
   if (user->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(user);
   if (alu->op != nir_op_bcsel || !list_is_singular(&alu->def.uses))
      return false;
   nir_src *st_use = list_first_entry(&alu->def.uses, nir_src, use_link);
   if (nir_src_is_if(st_use))
      return false;
   nir_instr *st_instr = nir_src_use_instr(st_use);
   if (st_instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *st = nir_instr_as_intrinsic(st_instr);
   return st->intrinsic == nir_intrinsic_store_reg &&
          st->src[0].ssa == &alu->def &&
          st->src[1].ssa == load->src[0].ssa &&
          st->instr.block == load->instr.block;
}

static bool
validate_volcanic_half_load(nir_intrinsic_instr *load, bool *is_store_self)
{
   *is_store_self = false;
   if (nir_intrinsic_base(load) != 0 ||
       nir_intrinsic_legacy_fabs(load) ||
       nir_intrinsic_legacy_fneg(load) ||
       load->def.num_components != 1 || load->def.bit_size != 32)
      return false;

   if (is_volcanic_half_store_self_load(load)) {
      *is_store_self = true;
      return true;
   }

   nir_foreach_use_including_if (use, &load->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(user);
      if (alu->op == nir_op_bcsel && alu->def.num_components == 1 &&
          alu->def.bit_size == 32 && volcanic_half_narrow_use_valid(&alu->def))
         continue;
      if (alu->op != nir_op_u2u16 || alu->def.num_components != 1 ||
          alu->def.bit_size != 16 || !volcanic_half_u16_to_f32_valid(&alu->def))
         return false;
   }
   return true;
}

static bool
volcanic_half_pair_compatible(struct volcanic_half_reg_rec *a,
                              struct volcanic_half_reg_rec *b,
                              struct volcanic_half_store_rec **b_stores_ordered)
{
   if (a->num_stores == 0 || a->num_stores != b->num_stores)
      return false;

   for (unsigned i = 0; i < a->num_stores; ++i) {
      struct volcanic_half_store_rec *sa = &a->stores[i];
      struct volcanic_half_store_rec *sb = NULL;
      for (unsigned j = 0; j < b->num_stores; ++j) {
         if (b->stores[j].block == sa->block) {
            sb = &b->stores[j];
            break;
         }
      }
      if (!sb || sa->is_bcsel != sb->is_bcsel ||
          !volcanic_half_val_compatible(&sa->val_t, &sb->val_t))
         return false;
      if (sa->is_bcsel &&
          (sa->bcsel_cond.def != sb->bcsel_cond.def ||
           sa->bcsel_cond.comp != sb->bcsel_cond.comp ||
           !volcanic_half_val_compatible(&sa->val_f, &sb->val_f)))
         return false;

      uint32_t idx_a = sa->store->instr.index;
      uint32_t idx_b = sb->store->instr.index;
      uint32_t min_idx = MIN2(idx_a, idx_b);
      uint32_t max_idx = MAX2(idx_a, idx_b);
      for (unsigned k = 0; k < a->num_loads; ++k) {
         if (a->loads[k]->instr.block == sa->block &&
             a->loads[k]->instr.index > min_idx &&
             a->loads[k]->instr.index < max_idx)
            return false;
      }
      for (unsigned k = 0; k < b->num_loads; ++k) {
         if (b->loads[k]->instr.block == sa->block &&
             b->loads[k]->instr.index > min_idx &&
             b->loads[k]->instr.index < max_idx)
            return false;
      }
      b_stores_ordered[i] = sb;
   }
   return true;
}

static nir_cursor
volcanic_pack_insert_cursor(nir_def *lo16, nir_def *hi16, nir_instr *fallback)
{
   nir_instr *i_lo = nir_def_instr(lo16);
   nir_instr *i_hi = nir_def_instr(hi16);
   nir_block *b_lo = i_lo->block;
   nir_block *b_hi = i_hi->block;
   nir_block *b_fb = fallback->block;

   if (nir_block_dominates(b_lo, b_fb) && nir_block_dominates(b_hi, b_fb)) {
      if (b_lo == b_hi && b_lo != b_fb)
         return nir_after_instr(i_lo->index >= i_hi->index ? i_lo : i_hi);
      if (b_lo != b_hi) {
         if (nir_block_dominates(b_lo, b_hi) && b_hi != b_fb)
            return nir_after_instr(i_hi);
         if (nir_block_dominates(b_hi, b_lo) && b_lo != b_fb)
            return nir_after_instr(i_lo);
      }
   }
   return nir_before_instr(fallback);
}

struct volcanic_half_pack_entry {
   nir_def *lo;
   nir_def *hi;
   nir_def *packed;
   nir_block *block;
};

struct volcanic_half_pack_cache {
   struct volcanic_half_pack_entry *items;
   unsigned count;
   unsigned cap;
};

static nir_def *
emit_volcanic_half_val_pack(nir_builder *b,
                            void *mem_ctx,
                            struct volcanic_half_pack_cache *cache,
                            nir_def *packed_reg_def,
                            const struct volcanic_half_val_rec *lo,
                            const struct volcanic_half_val_rec *hi,
                            nir_instr *fallback)
{
   if (lo->kind == VOLCANIC_HALF_VAL_CONST) {
      b->cursor = nir_before_instr(fallback);
      uint32_t imm = (uint32_t)lo->const_u16 | ((uint32_t)hi->const_u16 << 16);
      return nir_imm_int(b, imm);
   }

   if (lo->kind == VOLCANIC_HALF_VAL_SELF_REG) {
      b->cursor = nir_before_instr(fallback);
      return nir_load_reg(b, packed_reg_def);
   }

   for (unsigned i = 0; i < cache->count; ++i) {
      const struct volcanic_half_pack_entry *e = &cache->items[i];
      if (e->lo == lo->val16 && e->hi == hi->val16 &&
          e->block != fallback->block &&
          nir_block_dominates(e->block, fallback->block))
         return e->packed;
   }

   b->cursor = volcanic_pack_insert_cursor(lo->val16, hi->val16, fallback);
   nir_def *lo32 = nir_u2u32(b, lo->val16);
   nir_def *hi32 = nir_ishl_imm(b, nir_u2u32(b, hi->val16), 16);
   nir_def *packed = nir_ior(b, lo32, hi32);
   nir_block *pblock = nir_def_instr(packed)->block;

   if (pblock != fallback->block) {
      if (cache->count == cache->cap) {
         cache->cap = cache->cap ? cache->cap * 2 : 16;
         cache->items = reralloc(mem_ctx, cache->items,
                                 struct volcanic_half_pack_entry, cache->cap);
      }
      cache->items[cache->count++] = (struct volcanic_half_pack_entry){
         .lo = lo->val16,
         .hi = hi->val16,
         .packed = packed,
         .block = pblock,
      };
   }

   return packed;
}

static bool
pack_volcanic_half_regs(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_instr_index | nir_metadata_dominance);

      unsigned num_recs = 0;
      nir_foreach_reg_decl (decl, impl) {
         if (decl->def.num_components == 1 && decl->def.bit_size == 32 &&
             nir_intrinsic_num_array_elems(decl) == 0)
            num_recs++;
      }
      if (num_recs < 2)
         continue;

      struct volcanic_half_reg_rec *recs =
         rzalloc_array_size(nir, sizeof(*recs), num_recs);
      struct hash_table *by_decl = _mesa_pointer_hash_table_create(nir);

      unsigned idx = 0;
      nir_foreach_reg_decl (decl, impl) {
         if (decl->def.num_components != 1 || decl->def.bit_size != 32 ||
             nir_intrinsic_num_array_elems(decl) != 0)
            continue;
         recs[idx].decl = decl;
         _mesa_hash_table_insert(by_decl, &decl->def, &recs[idx]);
         idx++;
      }

      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_def *reg_def = NULL;
            if (intr->intrinsic == nir_intrinsic_load_reg)
               reg_def = intr->src[0].ssa;
            else if (intr->intrinsic == nir_intrinsic_store_reg)
               reg_def = intr->src[1].ssa;
            else {
               for (unsigned s = 0; s < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++s) {
                  struct hash_entry *e =
                     _mesa_hash_table_search(by_decl, intr->src[s].ssa);
                  if (e)
                     ((struct volcanic_half_reg_rec *)e->data)->ineligible = true;
               }
               continue;
            }

            struct hash_entry *e = _mesa_hash_table_search(by_decl, reg_def);
            if (!e)
               continue;
            struct volcanic_half_reg_rec *rec = e->data;
            if (rec->ineligible)
               continue;

            if (intr->intrinsic == nir_intrinsic_store_reg) {
               struct volcanic_half_store_rec srec;
               if (!classify_volcanic_half_store(intr, &srec)) {
                  rec->ineligible = true;
                  continue;
               }
               for (unsigned s = 0; s < rec->num_stores; ++s) {
                  if (rec->stores[s].block == block) {
                     rec->ineligible = true;
                     break;
                  }
               }
               if (rec->ineligible)
                  continue;
               if (rec->num_stores == rec->cap_stores) {
                  rec->cap_stores = rec->cap_stores ? rec->cap_stores * 2 : 4;
                  rec->stores = reralloc(recs, rec->stores,
                                         struct volcanic_half_store_rec,
                                         rec->cap_stores);
               }
               rec->stores[rec->num_stores++] = srec;
            } else {
               bool is_store_self = false;
               if (!validate_volcanic_half_load(intr, &is_store_self)) {
                  rec->ineligible = true;
                  continue;
               }
               if (is_store_self)
                  continue;
               if (rec->num_loads == rec->cap_loads) {
                  rec->cap_loads = rec->cap_loads ? rec->cap_loads * 2 : 4;
                  rec->loads = reralloc(recs, rec->loads,
                                        nir_intrinsic_instr *,
                                        rec->cap_loads);
               }
               rec->loads[rec->num_loads++] = intr;
            }
         }
      }

      bool impl_changed = false;
      nir_builder b = nir_builder_create(impl);
      struct volcanic_half_store_rec **matched_b = NULL;
      unsigned matched_cap = 0;
      struct volcanic_half_pack_cache pack_cache = { 0 };

      for (unsigned i = 0; i < num_recs; ++i) {
         struct volcanic_half_reg_rec *lo = &recs[i];
         if (lo->ineligible || lo->paired || !lo->num_stores || !lo->num_loads)
            continue;

         if (lo->num_stores > matched_cap) {
            matched_cap = lo->num_stores;
            matched_b = reralloc(recs, matched_b,
                                 struct volcanic_half_store_rec *, matched_cap);
         }

         for (unsigned j = i + 1; j < num_recs; ++j) {
            struct volcanic_half_reg_rec *hi = &recs[j];
            if (hi->ineligible || hi->paired || !hi->num_loads ||
                !volcanic_half_pair_compatible(lo, hi, matched_b))
               continue;

            lo->paired = true;
            hi->paired = true;

            for (unsigned s = 0; s < lo->num_stores; ++s) {
               const struct volcanic_half_store_rec *slo = &lo->stores[s];
               const struct volcanic_half_store_rec *shi = matched_b[s];
               nir_intrinsic_instr *first_st =
                  slo->store->instr.index < shi->store->instr.index ? slo->store : shi->store;
               nir_intrinsic_instr *second_st =
                  first_st == slo->store ? shi->store : slo->store;

               nir_def *packed;
               if (slo->is_bcsel) {
                  nir_def *packed_t =
                     emit_volcanic_half_val_pack(&b, recs, &pack_cache,
                                                 &lo->decl->def,
                                                 &slo->val_t, &shi->val_t,
                                                 &second_st->instr);
                  nir_def *packed_f =
                     emit_volcanic_half_val_pack(&b, recs, &pack_cache,
                                                 &lo->decl->def,
                                                 &slo->val_f, &shi->val_f,
                                                 &second_st->instr);
                  nir_def *cond = slo->bcsel_cond.def;
                  b.cursor = nir_before_instr(&second_st->instr);
                  if (cond->num_components != 1)
                     cond = nir_channel(&b, cond, slo->bcsel_cond.comp);
                  packed = nir_bcsel(&b, cond, packed_t, packed_f);
               } else {
                  packed = emit_volcanic_half_val_pack(&b, recs, &pack_cache,
                                                       &lo->decl->def,
                                                       &slo->val_t, &shi->val_t,
                                                       &second_st->instr);
               }

               nir_src_rewrite(&second_st->src[0], packed);
               nir_src_rewrite(&second_st->src[1], &lo->decl->def);
               nir_instr_remove(&first_st->instr);
            }

            for (unsigned l = 0; l < hi->num_loads; ++l) {
               nir_intrinsic_instr *ld = hi->loads[l];
               nir_src_rewrite(&ld->src[0], &lo->decl->def);
               b.cursor = nir_after_instr(&ld->instr);
               nir_def *shifted = nir_ushr_imm(&b, &ld->def, 16);
               nir_foreach_use_safe (use, &ld->def) {
                  if (!nir_src_is_if(use) &&
                      nir_src_use_instr(use) != nir_def_instr(shifted))
                     nir_src_rewrite(use, shifted);
               }
            }

            impl_changed = true;
            break;
         }
      }

      ralloc_free(recs);
      _mesa_hash_table_destroy(by_decl, NULL);
      progress |= nir_progress(impl_changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool
remat_volcanic_shared_base_ptrs(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      nir_intrinsic_instr **bases = NULL;
      unsigned count = 0;
      unsigned cap = 0;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_shared_base_ptr)
               continue;
            if (count == cap) {
               cap = cap ? cap * 2 : 8;
               bases = reralloc(shader, bases, nir_intrinsic_instr *, cap);
            }
            bases[count++] = intr;
         }
      }

      for (unsigned i = 0; i < count; i++) {
         nir_intrinsic_instr *intr = bases[i];
         bool changed = false;

         for (;;) {
            nir_instr *use_instr = NULL;
            nir_foreach_use (src, &intr->def) {
               if (nir_src_is_if(src))
                  continue;
               nir_instr *cand = nir_src_use_instr(src);
               if (cand->type == nir_instr_type_phi)
                  continue;
               use_instr = cand;
               break;
            }
            if (!use_instr)
               break;

            nir_instr *clone = nir_instr_clone(shader, &intr->instr);
            nir_instr_insert_before(use_instr, clone);
            nir_def *clone_def = &nir_instr_as_intrinsic(clone)->def;
            nir_foreach_use_safe (src, &intr->def) {
               if (!nir_src_is_if(src) && nir_src_use_instr(src) == use_instr)
                  nir_src_rewrite(src, clone_def);
            }
            changed = true;
         }

         if (changed) {
            if (nir_def_is_unused(&intr->def))
               nir_instr_remove(&intr->instr);
            progress = true;
         }
      }
      ralloc_free(bases);
      if (progress)
         nir_progress(true, impl, nir_metadata_control_flow);
   }
   return progress;
}
/* Group pairs of short buffer reads inside a straight-line ALU sequence.
 * Move only values whose users all follow the second read. This leaves both
 * address calculations and every memory operation in dependency order.
 */
static bool group_short_buffer_loads(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      nir_metadata_require(impl, nir_metadata_instr_index);
      bool changed = false;
      nir_foreach_block(block, impl) {
         nir_instr *first = NULL;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu ||
                instr->type == nir_instr_type_load_const)
               continue;
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_load_ssbo ||
                nir_instr_as_intrinsic(instr)->def.num_components > 8 ||
                !nir_intrinsic_can_reorder(nir_instr_as_intrinsic(instr))) {
               first = NULL;
               continue;
            }
            /* Leave room for the address ALU between packed weight and
             * activation reads while bounding each group to two loads.
             */
            if (!first || instr->index - first->index > 32) {
               first = instr;
               continue;
            }

            nir_instr *prev;
            for (nir_instr *alu = nir_instr_prev(instr); alu != first; alu = prev) {
               prev = nir_instr_prev(alu);
               bool needed = false;
               nir_foreach_use(use, nir_instr_def(alu)) {
                  nir_instr *user = nir_src_use_instr(use);
                  if (user->block == block && user->index <= instr->index) {
                     needed = true;
                     break;
                  }
               }
               if (!needed) {
                  nir_instr_move(nir_after_instr(instr), alu);
                  alu->index = instr->index + 1;
                  changed = true;
               }
            }
            first = NULL;
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* The generic move pass leaves shifts with two varying operands in place.
 * Sink unpacking to its sign extension so the shifted word stays short-lived.
 */
static bool sink_volcanic_byte_shift(UNUSED nir_builder *b, nir_alu_instr *alu,
                                     UNUSED void *data)
{
   uint64_t amount;
   if (alu->op != nir_op_ishr || alu->def.bit_size != 32 ||
       alu->def.num_components != 1 ||
       !nir_alu_src_comp_get_uint(alu->src[1], 0, &amount) || amount != 24)
      return false;

   nir_def *left = alu->src[0].src.ssa;
   nir_instr *instr = nir_def_instr(left);
   if (instr->type != nir_instr_type_alu ||
       nir_instr_as_alu(instr)->op != nir_op_ishl ||
       instr->block != alu->instr.block || !list_is_singular(&left->uses))
      return false;

   return nir_instr_move(nir_before_instr(&alu->instr), instr);
}

static bool volcanic_tile_read(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global_2x32:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ssbo_bounded_pco:
      return !(nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT));
   default:
      return false;
   }
}

static bool volcanic_signed_byte(nir_scalar s)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_i2f32)
      return false;
   s = nir_scalar_chase_alu_src(s, 0);
   if (s.def->bit_size == 8)
      return true;
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_ishr)
      return false;
   nir_scalar shift = nir_scalar_chase_alu_src(s, 1);
   return nir_scalar_is_const(shift) && nir_scalar_as_uint(shift) == 24;
}

/* Match the dot after FMA fusion. Only the local products and sum are
 * reassociated. The scaling FMA and loop-carried accumulator keep their order.
 */
static bool volcanic_dot_tree(nir_builder *b, nir_alu_instr *root, void *data)
{
   if (root->op != nir_op_ffma || root->def.bit_size != 32 ||
       root->def.num_components != 1 || root->fp_math_ctrl ||
       !list_is_singular(&root->def.uses))
      return false;

   nir_src *use = list_first_entry(&root->def.uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return false;
   nir_instr *consumer = nir_src_use_instr(use);
   if (!consumer || consumer->block != root->instr.block ||
       consumer->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *scale = nir_instr_as_alu(consumer);
   if (scale->op != nir_op_ffma || scale->fp_math_ctrl ||
       (&scale->src[0].src != use && &scale->src[1].src != use))
      return false;

   nir_scalar a[8], q[8];
   nir_alu_instr *terms[8];
   nir_scalar term = nir_get_scalar(&root->def, 0);
   for (unsigned i = 8; i--;) {
      if (!nir_scalar_is_alu(term) || term.def->num_components != 1 ||
          !list_is_singular(&term.def->uses))
         return false;
      nir_alu_instr *alu = nir_scalar_as_alu(term);
      if (alu->instr.block != root->instr.block || alu->fp_math_ctrl ||
          alu->op != (i ? nir_op_ffma : nir_op_fmul))
         return false;
      terms[i] = alu;
      a[i] = nir_scalar_chase_alu_src(term, 0);
      q[i] = nir_scalar_chase_alu_src(term, 1);
      if (volcanic_signed_byte(a[i]))
         SWAP(a[i], q[i]);
      if (!volcanic_signed_byte(q[i]) || !nir_scalar_is_intrinsic(a[i]) ||
          nir_scalar_intrinsic_op(a[i]) != nir_intrinsic_load_ssbo ||
          a[i].def != a[7].def)
         return false;
      if (i)
         term = nir_scalar_chase_alu_src(term, 2);
   }

   const unsigned width = *(const unsigned *)data;
   nir_def *parts[4];
   for (unsigned base = 0; base < ARRAY_SIZE(terms); base += width) {
      /* Consume each group before unpacking more weights so its dead
       * input channels are available for the partial sums.
       */
      b->cursor = nir_before_instr(&terms[base + width - 1]->instr);
      for (unsigned i = 0; i < width; ++i) {
         nir_def *x = nir_mov_scalar(b, a[base + i]);
         nir_def *y = nir_mov_scalar(b, q[base + i]);
         parts[i] = base ? nir_ffma(b, x, y, parts[i]) : nir_fmul(b, x, y);
      }
   }

   nir_def *sum = nir_fadd(b, parts[0], parts[1]);
   if (width == 4) {
      nir_def *hi = nir_fadd(b, parts[2], parts[3]);
      sum = nir_fadd(b, sum, hi);
   }
   nir_def_replace(&root->def, sum);
   return true;
}

bool pco_nir_volcanic_dot_tree(nir_shader *nir, unsigned width)
{
   assert(width == 2 || width == 4);
   return nir_shader_alu_pass(nir, volcanic_dot_tree, nir_metadata_control_flow, &width);
}

static bool volcanic_tile_address(nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_op op = nir_instr_as_alu(instr)->op;
   return op == nir_op_iadd || op == nir_op_imad || op == nir_op_ishl ||
          op == nir_op_uadd64_32;
}

static bool volcanic_is_push_const_pair(nir_scalar lo, nir_scalar hi)
{
   if (!nir_scalar_is_intrinsic(lo) || !nir_scalar_is_intrinsic(hi))
      return false;
   nir_intrinsic_instr *ilo = nir_scalar_as_intrinsic(lo);
   nir_intrinsic_instr *ihi = nir_scalar_as_intrinsic(hi);
   if (ilo->intrinsic != nir_intrinsic_load_push_constant ||
       ihi->intrinsic != nir_intrinsic_load_push_constant ||
       ilo->def.num_components != 1 || ihi->def.num_components != 1 ||
       ilo->def.bit_size != 32 || ihi->def.bit_size != 32 ||
       !nir_src_is_const(ilo->src[0]) || !nir_src_is_const(ihi->src[0]))
      return false;
   unsigned lo_off = nir_src_as_uint(ilo->src[0]);
   unsigned hi_off = nir_src_as_uint(ihi->src[0]);
   return (lo_off & 1U) == 0U && hi_off == lo_off + 1U;
}

/* Fold 64-bit buffer-device-address additions against an even-aligned push
 * constant pointer pair into nir_op_uadd64_32 so the Volcanic backend can
 * emit DMA(addr_base = SH, addr_off = off32) without 64-bit carry math.
 */
static bool fold_volcanic_bda_add64_32(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool changed = false;
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            unsigned addr_src;
            if (intr->intrinsic == nir_intrinsic_load_global_2x32)
               addr_src = 0U;
            else if (intr->intrinsic == nir_intrinsic_store_global_2x32)
               addr_src = 1U;
            else
               continue;

            nir_def *addr = intr->src[addr_src].ssa;
            if (addr->bit_size != 32 || addr->num_components != 2 ||
                !nir_def_is_alu(addr))
               continue;

            nir_scalar sum_lo = nir_scalar_resolved(addr, 0);
            nir_scalar sum_hi = nir_scalar_resolved(addr, 1);
            if (!nir_scalar_is_alu(sum_hi) ||
                nir_scalar_alu_op(sum_hi) != nir_op_iadd)
               continue;

            nir_scalar hi0 = nir_scalar_chase_alu_src(sum_hi, 0);
            nir_scalar hi1 = nir_scalar_chase_alu_src(sum_hi, 1);
            nir_scalar base_hi, carry_s;
            nir_scalar base_lo, off_s;
            bool matched = false;

            for (unsigned h = 0; h < 2 && !matched; h++) {
               base_hi = h ? hi1 : hi0;
               carry_s = h ? hi0 : hi1;
               if (!nir_scalar_is_alu(carry_s))
                  continue;

               nir_op cop = nir_scalar_alu_op(carry_s);
               if (cop == nir_op_uadd_with_carry_out &&
                   nir_scalar_is_alu(sum_lo) &&
                   nir_scalar_alu_op(sum_lo) == nir_op_uadd_with_carry_out &&
                   sum_lo.def == carry_s.def &&
                   sum_lo.comp == 0 && carry_s.comp == 1) {
                  nir_scalar a0 = nir_scalar_chase_alu_src(sum_lo, 0);
                  nir_scalar a1 = nir_scalar_chase_alu_src(sum_lo, 1);
                  if (volcanic_is_push_const_pair(a0, base_hi)) {
                     base_lo = a0;
                     off_s = a1;
                     matched = true;
                  } else if (volcanic_is_push_const_pair(a1, base_hi)) {
                     base_lo = a1;
                     off_s = a0;
                     matched = true;
                  }
               } else if (cop == nir_op_b2i32 &&
                          nir_scalar_is_alu(sum_lo) &&
                          nir_scalar_alu_op(sum_lo) == nir_op_iadd) {
                  nir_scalar cmp = nir_scalar_chase_alu_src(carry_s, 0);
                  if (!nir_scalar_is_alu(cmp) ||
                      nir_scalar_alu_op(cmp) != nir_op_ult)
                     continue;
                  nir_scalar c0 = nir_scalar_chase_alu_src(cmp, 0);
                  nir_scalar c1 = nir_scalar_chase_alu_src(cmp, 1);
                  if (c0.def != sum_lo.def || c0.comp != sum_lo.comp)
                     continue;
                  nir_scalar a0 = nir_scalar_chase_alu_src(sum_lo, 0);
                  nir_scalar a1 = nir_scalar_chase_alu_src(sum_lo, 1);
                  bool cmp_matches = (c1.def == a0.def && c1.comp == a0.comp) ||
                                     (c1.def == a1.def && c1.comp == a1.comp);
                  if (!cmp_matches)
                     continue;
                  if (volcanic_is_push_const_pair(a0, base_hi)) {
                     base_lo = a0;
                     off_s = a1;
                     matched = true;
                  } else if (volcanic_is_push_const_pair(a1, base_hi)) {
                     base_lo = a1;
                     off_s = a0;
                     matched = true;
                  }
               }
            }

            if (!matched || base_lo.def->bit_size != 32 ||
                base_hi.def->bit_size != 32 || off_s.def->bit_size != 32)
               continue;

            b.cursor = nir_before_instr(instr);
            nir_def *u64 = nir_uadd64_32(&b,
                                         nir_mov_scalar(&b, base_lo),
                                         nir_mov_scalar(&b, base_hi),
                                         nir_mov_scalar(&b, off_s));
            nir_src_rewrite(&intr->src[addr_src], u64);
            changed = true;
         }
      }

      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool volcanic_is_readonly_vec_load(nir_instr *instr)
{
   if (!volcanic_tile_read(instr))
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->def.bit_size == 32 && intr->def.num_components >= 2;
}

/* Sink reorderable read-only vector loads (and their single-use address ALU)
 * to their first use in the block without crossing stores, atomics, barriers,
 * or non-reorderable intrinsics.
 */
static bool volcanic_is_readonly_load_sink_barrier(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return false;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_global_2x32:
      case nir_intrinsic_load_ssbo:
         return (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT)) != 0;
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_reg:
      case nir_intrinsic_store_reg:
         return false;
      default:
         return true;
      }
   }
   default:
      return true;
   }
}


static unsigned volcanic_count_func_v16_loads(nir_function_impl *impl)
{
   unsigned n = 0;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(in, blk) {
         if (volcanic_is_readonly_vec_load(in) &&
             nir_instr_as_intrinsic(in)->def.num_components == 16U)
            n++;
      }
   }
   return n;
}

static bool volcanic_split_load_halves_sequential(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (volcanic_count_func_v16_loads(impl) < 20U)
         continue;
      bool changed = false;
      nir_foreach_block(block, impl) {
         nir_intrinsic_instr *v16[32];
         unsigned nv16 = 0;
         nir_foreach_instr(instr, block) {
            if (volcanic_is_readonly_vec_load(instr) &&
                nir_instr_as_intrinsic(instr)->def.num_components == 16U) {
               if (nv16 < ARRAY_SIZE(v16))
                  v16[nv16++] = nir_instr_as_intrinsic(instr);
            }
         }
         if (nv16 < 4U)
            continue;

         for (unsigned g = 0; g + 3U < nv16; g += 4U) {
            nir_index_instrs(impl);
            nir_instr *l0 = &v16[g]->instr;
            nir_instr *l1 = &v16[g + 1U]->instr;
            nir_instr *l2 = &v16[g + 2U]->instr;
            nir_instr *l3 = &v16[g + 3U]->instr;

            if (l0->index >= l1->index || l1->index >= l2->index || l2->index >= l3->index)
               continue;

            nir_instr *region_end = (g + 4U < nv16) ? &v16[g + 4U]->instr : NULL;

            struct set *lo_set = _mesa_pointer_set_create(NULL);
            struct set *hi_set = _mesa_pointer_set_create(NULL);
            struct set *merge_set = _mesa_pointer_set_create(NULL);
            struct set *written_regs = _mesa_pointer_set_create(NULL);
            _mesa_set_add(lo_set, l0);
            _mesa_set_add(lo_set, l1);
            _mesa_set_add(hi_set, l2);
            _mesa_set_add(hi_set, l3);

            nir_instr *last_lohi = l3;
            bool ok = true;
            for (nir_instr *scan = nir_instr_next(l0); scan && scan != region_end; scan = nir_instr_next(scan)) {
               if (scan == l1 || scan == l2 || scan == l3) continue;
               if (volcanic_is_readonly_load_sink_barrier(scan)) {
                  region_end = scan;
                  break;
               }
               if (scan->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(scan);
                  if (intr->intrinsic == nir_intrinsic_store_reg) {
                     nir_instr *v = nir_def_instr(intr->src[0].ssa);
                     if (_mesa_set_search(lo_set, v) ||
                         _mesa_set_search(hi_set, v) ||
                         _mesa_set_search(merge_set, v)) {
                        _mesa_set_add(merge_set, scan);
                        _mesa_set_add(written_regs, intr->src[1].ssa);
                     }
                  } else if (intr->intrinsic == nir_intrinsic_load_reg) {
                     if (_mesa_set_search(written_regs, intr->src[0].ssa)) {
                        region_end = scan;
                        break;
                     }
                  }
                  continue;
               }
               if (scan->type != nir_instr_type_alu) continue;
               nir_alu_instr *alu = nir_instr_as_alu(scan);
               unsigned nsrc = nir_op_infos[alu->op].num_inputs;
               bool rl = false, rh = false, rm = false;
               for (unsigned k = 0; k < nsrc; k++) {
                  nir_instr *si = nir_def_instr(alu->src[k].src.ssa);
                  if (_mesa_set_search(lo_set, si)) rl = true;
                  if (_mesa_set_search(hi_set, si)) rh = true;
                  if (_mesa_set_search(merge_set, si)) rm = true;
               }
               if (rm || (rl && rh)) {
                  _mesa_set_add(merge_set, scan);
               } else if (rl) {
                  _mesa_set_add(lo_set, scan);
                  last_lohi = scan;
               } else if (rh) {
                  _mesa_set_add(hi_set, scan);
                  last_lohi = scan;
               }
            }

            nir_instr *stop = nir_instr_next(last_lohi);
            if (!stop || lo_set->entries < 20U || hi_set->entries < 20U) {
               _mesa_set_destroy(written_regs, NULL);
               _mesa_set_destroy(lo_set, NULL);
               _mesa_set_destroy(hi_set, NULL);
               _mesa_set_destroy(merge_set, NULL);
               continue;
            }

            struct set *deps_lo = _mesa_pointer_set_create(NULL);
            struct set *deps_hi = _mesa_pointer_set_create(NULL);

            nir_instr *hld[2] = { l2, l3 };
            for (int i = 0; i < 2; i++) {
               nir_instr *ai = nir_def_instr(nir_instr_as_intrinsic(hld[i])->src[0].ssa);
               if (ai->block == block && ai->index > l0->index && ai->index < stop->index &&
                   !_mesa_set_search(lo_set, ai) && !_mesa_set_search(merge_set, ai)) {
                  _mesa_set_add(deps_hi, ai);
                  if (ai->type == nir_instr_type_alu) {
                     nir_alu_instr *aa = nir_instr_as_alu(ai);
                     for (unsigned k = 0; k < nir_op_infos[aa->op].num_inputs; k++) {
                        nir_instr *di = nir_def_instr(aa->src[k].src.ssa);
                        if (di->block == block && di->index > l0->index && di->index < stop->index &&
                            !_mesa_set_search(lo_set, di) && !_mesa_set_search(merge_set, di))
                           _mesa_set_add(deps_hi, di);
                     }
                  }
               }
            }

            for (nir_instr *scan = l0; scan && scan != stop; scan = nir_instr_next(scan)) {
               if (scan->type != nir_instr_type_alu) continue;
               nir_alu_instr *alu = nir_instr_as_alu(scan);
               if (alu->op != nir_op_unpack_unorm_4x8) continue;
               bool ul = false, uh = false, uo = false;
               nir_foreach_use_including_if(u, &alu->def) {
                  if (nir_src_is_if(u)) { uo = true; break; }
                  nir_instr *ui = nir_src_use_instr(u);
                  if (_mesa_set_search(lo_set, ui)) ul = true;
                  else if (_mesa_set_search(hi_set, ui)) uh = true;
                  else uo = true;
               }
               if (!uo && ul && !uh) _mesa_set_add(deps_lo, scan);
               else if (!uo && uh && !ul) _mesa_set_add(deps_hi, scan);
            }

            struct util_dynarray other_arr = UTIL_DYNARRAY_INIT;
            struct util_dynarray lo_arr = UTIL_DYNARRAY_INIT;
            struct util_dynarray hi_arr = UTIL_DYNARRAY_INIT;
            struct util_dynarray merge_arr = UTIL_DYNARRAY_INIT;
            struct set *deferred_writes = _mesa_pointer_set_create(NULL);

            for (nir_instr *scan = l0; scan && scan != stop; scan = nir_instr_next(scan)) {
               bool il = _mesa_set_search(lo_set, scan) || _mesa_set_search(deps_lo, scan);
               bool ih = _mesa_set_search(hi_set, scan) || _mesa_set_search(deps_hi, scan);
               bool im = _mesa_set_search(merge_set, scan) != NULL;
               if ((il && ih) || ((il || ih) && im)) { ok = false; break; }
               if (il) util_dynarray_append(&lo_arr, scan);
               else if (ih) util_dynarray_append(&hi_arr, scan);
               else if (im) {
                  if (scan->type == nir_instr_type_intrinsic &&
                      nir_instr_as_intrinsic(scan)->intrinsic == nir_intrinsic_store_reg)
                     _mesa_set_add(deferred_writes, nir_instr_as_intrinsic(scan)->src[1].ssa);
                  util_dynarray_append(&merge_arr, scan);
               } else {
                  if (scan->type == nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(scan);
                     if (intr->intrinsic == nir_intrinsic_load_reg &&
                         _mesa_set_search(deferred_writes, intr->src[0].ssa)) {
                        ok = false; break;
                     }
                     if (intr->intrinsic == nir_intrinsic_store_reg &&
                         _mesa_set_search(deferred_writes, intr->src[1].ssa)) {
                        ok = false; break;
                     }
                  }
                  util_dynarray_append(&other_arr, scan);
               }
            }
            _mesa_set_destroy(deferred_writes, NULL);

            if (ok) {
               struct set *placed = _mesa_pointer_set_create(NULL);
               struct util_dynarray *order[4] = { &other_arr, &lo_arr, &hi_arr, &merge_arr };
               for (int p = 0; p < 4 && ok; p++) {
                  util_dynarray_foreach(order[p], nir_instr *, pi) {
                     nir_instr *ins = *pi;
                     if (ins->type == nir_instr_type_alu) {
                        nir_alu_instr *a = nir_instr_as_alu(ins);
                        for (unsigned k = 0; k < nir_op_infos[a->op].num_inputs; k++) {
                           nir_instr *si = nir_def_instr(a->src[k].src.ssa);
                           if (si->block == block && si->index >= l0->index && si->index < stop->index &&
                               !_mesa_set_search(placed, si)) {
                              ok = false; break;
                           }
                        }
                     } else if (ins->type == nir_instr_type_intrinsic) {
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
                        for (unsigned k = 0; k < nir_intrinsic_infos[intr->intrinsic].num_srcs; k++) {
                           nir_instr *si = nir_def_instr(intr->src[k].ssa);
                           if (si->block == block && si->index >= l0->index && si->index < stop->index &&
                               !_mesa_set_search(placed, si)) {
                              ok = false; break;
                           }
                        }
                     }
                     if (!ok) break;
                     _mesa_set_add(placed, ins);
                  }
               }
               _mesa_set_destroy(placed, NULL);
            }

            if (ok) {
               util_dynarray_foreach(&lo_arr, nir_instr *, pi)
                  nir_instr_move(nir_before_instr(stop), *pi);
               util_dynarray_foreach(&hi_arr, nir_instr *, pi)
                  nir_instr_move(nir_before_instr(stop), *pi);
               util_dynarray_foreach(&merge_arr, nir_instr *, pi)
                  nir_instr_move(nir_before_instr(stop), *pi);
               changed = true;
            }
            util_dynarray_fini(&other_arr);
            util_dynarray_fini(&lo_arr);
            util_dynarray_fini(&hi_arr);
            util_dynarray_fini(&merge_arr);
            _mesa_set_destroy(deps_lo, NULL);
            _mesa_set_destroy(deps_hi, NULL);
            _mesa_set_destroy(written_regs, NULL);
            _mesa_set_destroy(merge_set, NULL);
            _mesa_set_destroy(hi_set, NULL);
            _mesa_set_destroy(lo_set, NULL);
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool sink_volcanic_readonly_loads(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool changed = false;
      nir_foreach_block(block, impl) {
         unsigned vec_loads = 0;
         nir_foreach_instr(instr, block) {
            if (volcanic_is_readonly_vec_load(instr))
               vec_loads++;
         }
         if (vec_loads < 8U)
            continue;

         nir_index_instrs(impl);
         nir_instr *barrier = NULL;
         nir_foreach_instr_reverse_safe(instr, block) {
            nir_instr *first = NULL;
            if (volcanic_tile_read(instr)) {
               first = barrier;
               nir_def *def = nir_instr_def(instr);
               nir_foreach_use_including_if(use, def) {
                  if (nir_src_is_if(use)) {
                     first = NULL;
                     break;
                  }
                  nir_instr *user = nir_src_use_instr(use);
                  if (user->block == block && (!first || user->index < first->index))
                     first = user;
               }
            } else if (volcanic_tile_address(instr)) {
               nir_def *def = nir_instr_def(instr);
               if (!list_is_singular(&def->uses))
                  continue;
               nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
               if (nir_src_is_if(use))
                  continue;
               nir_instr *user = nir_src_use_instr(use);
               if (user->block == block &&
                   (volcanic_tile_read(user) || volcanic_tile_address(user)))
                  first = user;
            } else if (volcanic_is_readonly_load_sink_barrier(instr)) {
               barrier = instr;
               continue;
            } else {
               continue;
            }

            if (!first || first == instr || first->index <= instr->index ||
                first == nir_instr_next(instr))
               continue;

            /* Keep already-sunk loads/addresses ordered before their user. */
            if (volcanic_tile_address(instr)) {
               nir_instr_move(nir_before_instr(first), instr);
               instr->index = first->index;
               changed = true;
            } else {
               for (nir_instr *prev = nir_instr_prev(first);
                    prev && prev->index == first->index;
                    prev = nir_instr_prev(first))
                  first = prev;
               if (first != nir_instr_next(instr)) {
                  nir_instr_move(nir_before_instr(first), instr);
                  instr->index = first->index;
                  changed = true;
               }
            }
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool volcanic_bda_vec_offset(nir_instr *instr,
                                    unsigned want_comps,
                                    nir_scalar *pc_lo,
                                    nir_scalar *pc_hi,
                                    nir_scalar *base,
                                    int32_t *disp)
{
   if (!volcanic_is_readonly_vec_load(instr))
      return false;
   nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
   if (load->intrinsic != nir_intrinsic_load_global_2x32 ||
       load->def.num_components != want_comps ||
       nir_intrinsic_align(load) < 16)
      return false;

   nir_scalar addr0 = nir_scalar_resolved(load->src[0].ssa, 0);
   nir_scalar addr1 = nir_scalar_resolved(load->src[0].ssa, 1);
   if (addr0.def != addr1.def || addr0.comp != 0 || addr1.comp != 1 ||
       !nir_scalar_is_alu(addr0) || nir_scalar_alu_op(addr0) != nir_op_uadd64_32)
      return false;

   nir_scalar lo = nir_scalar_chase_alu_src(addr0, 0);
   nir_scalar hi = nir_scalar_chase_alu_src(addr0, 1);
   if (!volcanic_is_push_const_pair(lo, hi))
      return false;

   *pc_lo = lo;
   *pc_hi = hi;
   *base = nir_scalar_chase_alu_src(addr0, 2);
   *disp = 0;
   if (nir_scalar_is_alu(*base) && nir_scalar_alu_op(*base) == nir_op_iadd) {
      for (unsigned i = 0; i < 2; i++) {
         nir_scalar imm = nir_scalar_chase_alu_src(*base, i);
         if (nir_scalar_is_const(imm)) {
            *base = nir_scalar_chase_alu_src(*base, 1 - i);
            *disp = (int32_t)nir_scalar_as_uint(imm);
            break;
         }
      }
   }
   return true;
}

/* Coalesce contiguous push-constant BDA vec4 -> vec8 -> vec16 loads into
 * wider bursts (cutting DMA packet count, address ALU, and cache lookups)
 * without crossing memory barriers or non-reorderable ops.
 */
static bool coalesce_volcanic_bda_loads_width(nir_shader *nir,
                                              unsigned src_comps,
                                              unsigned min_loads)
{
   const unsigned dst_comps = src_comps * 2U;
   const int64_t want_delta = (int64_t)src_comps * 4;
   const unsigned low_mask = (1U << src_comps) - 1U;
   const unsigned high_mask = low_mask << src_comps;
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool changed = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         unsigned vec_loads = 0;
         nir_foreach_instr(instr, block) {
            if (volcanic_is_readonly_vec_load(instr) &&
                nir_instr_as_intrinsic(instr)->def.num_components == src_comps)
               vec_loads++;
         }
         if (vec_loads < min_loads)
            continue;

         for (nir_instr *first = nir_block_first_instr(block); first;
              first = nir_instr_next(first)) {
            nir_scalar lo0, hi0, base0;
            int32_t off0;
            if (!volcanic_bda_vec_offset(first, src_comps, &lo0, &hi0, &base0, &off0))
               continue;

            nir_intrinsic_instr *l0 = nir_instr_as_intrinsic(first);
            unsigned access = nir_intrinsic_access(l0);
            nir_intrinsic_instr *l1 = NULL;
            for (nir_instr *scan = nir_instr_next(first); scan;
                 scan = nir_instr_next(scan)) {
               if (volcanic_is_readonly_load_sink_barrier(scan))
                  break;
               nir_scalar lo1, hi1, base1;
               int32_t off1;
               if (!volcanic_bda_vec_offset(scan, src_comps, &lo1, &hi1, &base1, &off1))
                  continue;
               if (nir_intrinsic_access(nir_instr_as_intrinsic(scan)) != access ||
                   !nir_scalar_equal(lo0, lo1) || !nir_scalar_equal(hi0, hi1) ||
                   !nir_scalar_equal(base0, base1))
                  continue;
               if ((int64_t)off1 - (int64_t)off0 == want_delta) {
                  l1 = nir_instr_as_intrinsic(scan);
                  break;
               }
            }
            if (!l1)
               continue;

            b.cursor = nir_before_instr(first);
            nir_def *burst = nir_load_global_2x32(&b, dst_comps, 32, l0->src[0].ssa,
               .access = access,
               .align_mul = nir_intrinsic_align_mul(l0),
               .align_offset = nir_intrinsic_align_offset(l0));
            nir_def *c0 = nir_channels(&b, burst, low_mask);
            nir_def *c1 = nir_channels(&b, burst, high_mask);
            nir_def_replace(&l0->def, c0);
            nir_def_replace(&l1->def, c1);
            first = nir_def_instr(c1);
            changed = true;
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool coalesce_volcanic_bda_loads(nir_shader *nir)
{
   bool progress = coalesce_volcanic_bda_loads_width(nir, 4U, 8U);
   progress |= coalesce_volcanic_bda_loads_width(nir, 8U, 4U);
   return progress;
}

static bool volcanic_collect_load_addr_deps(nir_instr *instr,
                                            nir_block *block,
                                            unsigned anchor_idx,
                                            nir_instr **deps,
                                            unsigned *num_deps,
                                            unsigned max_deps)
{
   unsigned num_srcs = 0;
   nir_src *srcs[4] = { NULL };

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      num_srcs = info->num_srcs;
      if (num_srcs > ARRAY_SIZE(srcs))
         return false;
      for (unsigned i = 0; i < num_srcs; i++)
         srcs[i] = &intr->src[i];
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      num_srcs = nir_op_infos[alu->op].num_inputs;
      if (num_srcs > ARRAY_SIZE(srcs))
         return false;
      for (unsigned i = 0; i < num_srcs; i++)
         srcs[i] = &alu->src[i].src;
   } else {
      return false;
   }

   for (unsigned i = 0; i < num_srcs; i++) {
      nir_instr *di = nir_def_instr(srcs[i]->ssa);
      if (di->block != block || di->type == nir_instr_type_phi || di->index < anchor_idx)
         continue;

      bool seen = false;
      for (unsigned k = 0; k < *num_deps; k++) {
         if (deps[k] == di) {
            seen = true;
            break;
         }
      }
      if (seen)
         continue;

      bool movable_const = di->type == nir_instr_type_load_const ||
                           di->type == nir_instr_type_undef;
      bool movable_pc = di->type == nir_instr_type_intrinsic &&
                        (nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_push_constant ||
                         nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_local_invocation_id ||
                         nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_local_invocation_index ||
                         nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_workgroup_id ||
                         nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_global_invocation_id);
      bool movable_addr = volcanic_tile_address(di);
      if (!movable_const && !movable_pc && !movable_addr)
         return false;

      if (movable_addr &&
          !volcanic_collect_load_addr_deps(di, block, anchor_idx,
                                           deps, num_deps, max_deps))
         return false;

      if (*num_deps >= max_deps)
         return false;
      deps[(*num_deps)++] = di;
   }

   return true;
}

/* Group consecutive reorderable read-only vector loads into bounded chunks
 * (up to 4 loads / 16 dwords) with their address ALU hoisted strictly ahead
 * of the chunk so the Volcanic backend can issue them back-to-back under a
 * single D0 deschedule without W0/W1 ping-pong clobbering ld_batch.
 */
static bool batch_volcanic_readonly_loads(nir_shader *nir)
{
   enum {
      MAX_BATCH_LOADS = 6U,
      MAX_BATCH_DWORDS = 72U,
      MAX_BATCH_DEPS = 32U,
   };
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool changed = false;
      nir_foreach_block(block, impl) {
         unsigned vec_loads = 0;
         unsigned nv16_blk = 0;
         nir_foreach_instr(instr, block) {
            if (volcanic_is_readonly_vec_load(instr)) {
               vec_loads++;
               if (nir_instr_as_intrinsic(instr)->def.num_components == 16U)
                  nv16_blk++;
            }
         }
         if (vec_loads < 4U)
            continue;
         /* High-pressure tiled blocks keep disjoint halves sequential at b128
          * to avoid exceeding the 128-temp occupancy tier while preserving b256
          * batching on smaller kernels.
          */
         const unsigned max_batch_dwords =
            (volcanic_count_func_v16_loads(impl) >= 20U) ? 32U : MAX_BATCH_DWORDS;

         nir_index_instrs(impl);
         nir_instr *loads[MAX_BATCH_LOADS];
         nir_instr *deps[MAX_BATCH_DEPS];
         unsigned num_loads = 0;
         unsigned num_dwords = 0;
         unsigned num_deps = 0;
         unsigned anchor_idx = 0;

         nir_instr *instr = nir_block_first_instr(block);
         while (instr) {
            nir_instr *next = nir_instr_next(instr);
            if (volcanic_is_readonly_load_sink_barrier(instr)) {
               if (num_loads >= 2U) {
                  for (unsigned k = 0; k < num_deps; k++)
                     nir_instr_move(nir_before_instr(loads[0]), deps[k]);
                  for (unsigned k = 1; k < num_loads; k++)
                     nir_instr_move(nir_after_instr(loads[k - 1]), loads[k]);
                  changed = true;
                  nir_index_instrs(impl);
               }
               num_loads = 0;
               num_dwords = 0;
               num_deps = 0;
               instr = next;
               continue;
            }

            if (!volcanic_is_readonly_vec_load(instr)) {
               instr = next;
               continue;
            }

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            unsigned comps = intr->def.num_components;
            if (num_loads == 0) {
               loads[0] = instr;
               num_loads = 1;
               num_dwords = comps;
               num_deps = 0;
               anchor_idx = instr->index;
               instr = next;
               continue;
            }

            unsigned saved_deps = num_deps;
            bool fits = num_loads < MAX_BATCH_LOADS &&
                        num_dwords + comps <= max_batch_dwords &&
                        volcanic_collect_load_addr_deps(instr, block, anchor_idx,
                                                        deps, &num_deps,
                                                        MAX_BATCH_DEPS);
            if (fits) {
               loads[num_loads++] = instr;
               num_dwords += comps;
               instr = next;
               continue;
            }

            num_deps = saved_deps;
            if (num_loads >= 2U) {
               for (unsigned k = 0; k < num_deps; k++)
                  nir_instr_move(nir_before_instr(loads[0]), deps[k]);
               for (unsigned k = 1; k < num_loads; k++)
                  nir_instr_move(nir_after_instr(loads[k - 1]), loads[k]);
               changed = true;
               nir_index_instrs(impl);
            }
            loads[0] = instr;
            num_loads = 1;
            num_dwords = comps;
            num_deps = 0;
            anchor_idx = instr->index;
            instr = next;
         }

         if (num_loads >= 2U) {
            for (unsigned k = 0; k < num_deps; k++)
               nir_instr_move(nir_before_instr(loads[0]), deps[k]);
            for (unsigned k = 1; k < num_loads; k++)
               nir_instr_move(nir_after_instr(loads[k - 1]), loads[k]);
            changed = true;
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

/* After batching read-only vector loads, sink multi-component unorm unpacks
 * (and their single-use mask/shift feeding ALU) to first use in the same
 * block so 4-wide unpack results are not kept live across DMA batches.
 */
static bool volcanic_is_unpack_sink_alu(nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_op op = nir_instr_as_alu(instr)->op;
   return op == nir_op_iand || op == nir_op_ushr || op == nir_op_ishl ||
          op == nir_op_unpack_unorm_4x8;
}

/* Hoist the first batched read-only DMA chunk (plus its pure address deps)
 * to the start of its block when doing so skips >= 8 independent ALU
 * instructions (and zero barriers), allowing the encoder to defer the D0
 * wait past that ALU so it overlaps with the DRAM round trip.
 */
static bool volcanic_block_has_store_reg(nir_block *block, nir_def *reg,
                                         unsigned start_idx, unsigned end_idx)
{
   nir_foreach_instr(instr, block) {
      if (instr->index < start_idx)
         continue;
      if (instr->index >= end_idx)
         break;
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_reg &&
             intr->src[1].ssa == reg)
            return true;
      }
   }
   return false;
}

static bool volcanic_collect_load_addr_deps_hoist(nir_instr *instr,
                                                  nir_block *block,
                                                  unsigned anchor_idx,
                                                  unsigned end_idx,
                                                  nir_instr **deps,
                                                  unsigned *num_deps,
                                                  unsigned max_deps)
{
   unsigned num_srcs = 0;
   nir_src *srcs[4] = { NULL };

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      num_srcs = info->num_srcs;
      if (num_srcs > ARRAY_SIZE(srcs))
         return false;
      for (unsigned i = 0; i < num_srcs; i++)
         srcs[i] = &intr->src[i];
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      num_srcs = nir_op_infos[alu->op].num_inputs;
      if (num_srcs > ARRAY_SIZE(srcs))
         return false;
      for (unsigned i = 0; i < num_srcs; i++)
         srcs[i] = &alu->src[i].src;
   } else {
      return false;
   }

   for (unsigned i = 0; i < num_srcs; i++) {
      nir_instr *di = nir_def_instr(srcs[i]->ssa);
      if (di->block != block || di->type == nir_instr_type_phi ||
          di->index < anchor_idx)
         continue;

      bool seen = false;
      for (unsigned k = 0; k < *num_deps; k++) {
         if (deps[k] == di) {
            seen = true;
            break;
         }
      }
      if (seen)
         continue;

      bool movable_const = di->type == nir_instr_type_load_const ||
                           di->type == nir_instr_type_undef;
      bool movable_reg = di->type == nir_instr_type_intrinsic &&
                         nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_reg &&
                         !volcanic_block_has_store_reg(block,
                            nir_instr_as_intrinsic(di)->src[0].ssa,
                            anchor_idx, di->index);
      bool movable_pc = di->type == nir_instr_type_intrinsic &&
                        (nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_push_constant ||
                         nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_local_invocation_id ||
                         nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_local_invocation_index ||
                         nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_workgroup_id ||
                         nir_instr_as_intrinsic(di)->intrinsic ==
                            nir_intrinsic_load_global_invocation_id);
      bool movable_addr = volcanic_tile_address(di);
      if (!movable_const && !movable_reg && !movable_pc && !movable_addr)
         return false;

      if (movable_addr &&
          !volcanic_collect_load_addr_deps_hoist(di, block, anchor_idx, end_idx,
                                                 deps, num_deps, max_deps))
         return false;

      if (*num_deps >= max_deps)
         return false;
      deps[(*num_deps)++] = di;
   }

   return true;
}

static bool hoist_volcanic_first_dma_batch(nir_shader *nir)
{
   enum { MAX_HOIST_LOADS = 6U, MAX_HOIST_DEPS = 96U };
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool changed = false;
      nir_foreach_block(block, impl) {
         nir_index_instrs(impl);
         nir_instr *loads[MAX_HOIST_LOADS];
         unsigned num_loads = 0;
         unsigned alu_before = 0;
         bool hit_barrier = false;

         nir_instr *anchor = NULL;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_phi)
               continue;
            if (!anchor)
               anchor = instr;
            if (volcanic_is_readonly_vec_load(instr)) {
               loads[num_loads++] = instr;
               nir_instr *scan = nir_instr_next(instr);
               while (scan && num_loads < MAX_HOIST_LOADS &&
                      volcanic_is_readonly_vec_load(scan)) {
                  loads[num_loads++] = scan;
                  scan = nir_instr_next(scan);
               }
               break;
            }
            if (volcanic_is_readonly_load_sink_barrier(instr)) {
               hit_barrier = true;
               break;
            }
            if (instr->type == nir_instr_type_alu)
               alu_before++;
         }

         if (!anchor || hit_barrier || num_loads < 2U || alu_before < 8U)
            continue;

         nir_instr *deps[MAX_HOIST_DEPS];
         unsigned num_deps = 0;
         bool ok = true;
         for (unsigned k = 0; k < num_loads; k++) {
            if (!volcanic_collect_load_addr_deps_hoist(loads[k], block,
                                                       anchor->index,
                                                       loads[k]->index,
                                                       deps, &num_deps,
                                                       MAX_HOIST_DEPS)) {
               ok = false;
               break;
            }
         }
         if (!ok)
            continue;

         /* Move deps strictly after phis in ascending original order so no
          * dep can ever be placed ahead of its own input (including anchor).
          */
         for (unsigned i = 0; i < num_deps; i++) {
            for (unsigned j = i + 1; j < num_deps; j++) {
               if (deps[j]->index < deps[i]->index) {
                  nir_instr *tmp = deps[i];
                  deps[i] = deps[j];
                  deps[j] = tmp;
               }
            }
         }
         /* Ensure every dep actually exists before moving; place at
          * block-after-phis via a stable advancing cursor.
          */
         nir_instr *last_placed = NULL;
         nir_foreach_instr(it, block) {
            if (it->type == nir_instr_type_phi)
               last_placed = it;
            else
               break;
         }
         for (unsigned k = 0; k < num_deps; k++) {
            nir_cursor c = last_placed ? nir_after_instr(last_placed)
                                       : nir_before_block(block);
            if (deps[k] != last_placed)
               nir_instr_move(c, deps[k]);
            last_placed = deps[k];
         }
         for (unsigned k = 0; k < num_loads; k++) {
            nir_cursor c = last_placed ? nir_after_instr(last_placed)
                                       : nir_before_block(block);
            nir_instr_move(c, loads[k]);
            last_placed = loads[k];
         }
         changed = true;
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool sink_volcanic_unpack_to_use(nir_shader *nir, bool sink_tight)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool changed = false;
      nir_foreach_block(block, impl) {
         unsigned vec_loads = 0;
         nir_foreach_instr(instr, block) {
            if (volcanic_is_readonly_vec_load(instr))
               vec_loads++;
         }
         if (vec_loads < 4U)
            continue;

         nir_index_instrs(impl);
         nir_instr *barrier = NULL;
         nir_foreach_instr_reverse_safe(instr, block) {
            if (volcanic_is_readonly_load_sink_barrier(instr)) {
               barrier = instr;
               continue;
            }
            if (!volcanic_is_unpack_sink_alu(instr))
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            bool is_root = alu->op == nir_op_unpack_unorm_4x8;
            if (!is_root && !list_is_singular(&alu->def.uses))
               continue;

            nir_instr *first = barrier;
            nir_foreach_use_including_if(use, &alu->def) {
               if (nir_src_is_if(use)) {
                  first = NULL;
                  break;
               }
               nir_instr *user = nir_src_use_instr(use);
               if (user->block == block && (!first || user->index < first->index))
                  first = user;
            }
            if (!first || first == instr || first->index <= instr->index ||
                first == nir_instr_next(instr))
               continue;

            if (!is_root) {
               if (!volcanic_is_unpack_sink_alu(first))
                  continue;
            } else if (!sink_tight) {
               bool crosses_load = false;
               for (nir_instr *scan = nir_instr_next(instr);
                    scan && scan != first; scan = nir_instr_next(scan)) {
                  if (volcanic_is_readonly_vec_load(scan)) {
                     crosses_load = true;
                     break;
                  }
               }
               if (!crosses_load)
                  continue;
            }

            nir_instr_move(nir_before_instr(first), instr);
            instr->index = first->index;
            changed = true;
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

/* When a Volcanic compute block defines many unpack_unorm_4x8 results that
 * stay live across subsequent blocks (e.g. a peeled token tile keeping 64
 * unpacked weight floats live instead of packed uints), clone only the
 * unpack_unorm_4x8 instruction into each consuming block so its masked/shifted
 * operand stays hoisted once in the producer block instead of repeating bit
 * ops in every consumer.
 */
static nir_def *volcanic_clone_unpack_to_block(nir_builder *b,
                                               nir_alu_instr *alu)
{
   nir_alu_instr *clone = nir_alu_instr_create(b->shader, alu->op);
   nir_def_init(&clone->instr, &clone->def, alu->def.num_components,
                alu->def.bit_size);
   unsigned nsrc = nir_op_infos[alu->op].num_inputs;
   for (unsigned i = 0; i < nsrc; i++) {
      clone->src[i].src = nir_src_for_ssa(alu->src[i].src.ssa);
      for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(clone, i); c++)
         clone->src[i].swizzle[c] = alu->src[i].swizzle[c];
   }
   nir_builder_instr_insert(b, &clone->instr);
   return &clone->def;
}

static bool remat_volcanic_cross_block_unpacks(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      unsigned cross_unpacks = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu ||
                nir_instr_as_alu(instr)->op != nir_op_unpack_unorm_4x8)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            bool cross = false;
            nir_foreach_use_including_if(use, &alu->def) {
               if (!nir_src_is_if(use) && nir_src_use_instr(use)->block != block) {
                  cross = true;
                  break;
               }
            }
            if (cross)
               cross_unpacks++;
         }
      }
      if (cross_unpacks < 8U)
         continue;

      bool changed = false;
      nir_builder b = nir_builder_create(impl);
      nir_index_blocks(impl);
      nir_index_instrs(impl);

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu ||
                nir_instr_as_alu(instr)->op != nir_op_unpack_unorm_4x8)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);

            struct hash_table *per_block =
               _mesa_pointer_hash_table_create(NULL);
            nir_foreach_use_safe(use, &alu->def) {
               nir_instr *user = nir_src_use_instr(use);
               if (user->block == block)
                  continue;

               struct hash_entry *he =
                  _mesa_hash_table_search(per_block, user->block);
               nir_def *repl = he ? he->data : NULL;
               if (!repl) {
                  nir_instr *first = user;
                  nir_foreach_use(u2, &alu->def) {
                     nir_instr *ui = nir_src_use_instr(u2);
                     if (ui->block == user->block && ui->index < first->index)
                        first = ui;
                  }
                  b.cursor = nir_before_instr(first);
                  repl = volcanic_clone_unpack_to_block(&b, alu);
                  _mesa_hash_table_insert(per_block, user->block, repl);
               }
               nir_src_rewrite(use, repl);
               changed = true;
            }
            _mesa_hash_table_destroy(per_block, NULL);
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

/* Move pure binary fadd reduction nodes immediately after their operands'
 * latest definition or non-fadd use in the same block. Preserves exact
 * IEEE-754 operand order while allowing vector loads to die before the rest
 * of the block executes.
 */
static bool pull_up_volcanic_fadd_trees(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool changed = false;
      nir_foreach_block(block, impl) {
         unsigned vec_loads = 0;
         nir_foreach_instr(instr, block) {
            if (volcanic_is_readonly_vec_load(instr))
               vec_loads++;
         }
         if (vec_loads < 8U)
            continue;

         for (unsigned iter = 0; iter < 128U; iter++) {
            bool iter_changed = false;
            nir_index_instrs(impl);
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op != nir_op_fadd || alu->def.bit_size != 32 ||
                   alu->def.num_components != 1)
                  continue;

               nir_instr *anchor = NULL;
               bool eligible = false;
               for (unsigned s = 0; s < 2; s++) {
                  nir_def *d = alu->src[s].src.ssa;
                  nir_instr *di = nir_def_instr(d);
                  if (di->block != block)
                     continue;
                  if (volcanic_is_readonly_vec_load(di) ||
                      (di->type == nir_instr_type_alu &&
                       nir_instr_as_alu(di)->op == nir_op_fadd))
                     eligible = true;
                  if (!anchor || di->index > anchor->index)
                     anchor = di;
                  nir_foreach_use_including_if(use, d) {
                     if (nir_src_is_if(use))
                        continue;
                     nir_instr *user = nir_src_use_instr(use);
                     if (user->block != block || user->index >= instr->index)
                        continue;
                     if (user->type == nir_instr_type_alu &&
                         nir_instr_as_alu(user)->op == nir_op_fadd)
                        continue;
                     if (!anchor || user->index > anchor->index)
                        anchor = user;
                  }
               }
               if (!eligible || !anchor || anchor->index >= instr->index)
                  continue;

               nir_instr *next_after = nir_instr_next(anchor);
               if (!next_after || next_after == instr)
                  continue;
               bool non_fadd_between = false;
               bool barrier_between = false;
               for (nir_instr *scan = next_after; scan && scan != instr;
                    scan = nir_instr_next(scan)) {
                  if (volcanic_is_readonly_load_sink_barrier(scan)) {
                     barrier_between = true;
                     break;
                  }
                  if (scan->type != nir_instr_type_alu ||
                      nir_instr_as_alu(scan)->op != nir_op_fadd) {
                     non_fadd_between = true;
                  }
               }
               if (barrier_between || !non_fadd_between)
                  continue;
               nir_instr_move(nir_after_instr(anchor), instr);
               iter_changed = true;
               break;
            }
            if (!iter_changed)
               break;
            changed = true;
         }
         if (changed)
            nir_progress(true, impl, nir_metadata_control_flow);
      }
      progress |= changed;
   }

   return progress;
}

/* Delay tile reads to their first use without crossing stores or barriers.
 * Keep their single-use address calculations at the point of use as well.
 */
static bool sink_volcanic_tile_reads(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_instr_index);
      bool changed = false;
      nir_foreach_block(block, impl) {
         nir_instr *end = NULL;
         nir_foreach_instr_reverse_safe(instr, block) {
            nir_instr *first = NULL;
            if (volcanic_tile_read(instr)) {
               first = end;
               nir_foreach_use(use, nir_instr_def(instr)) {
                  nir_instr *user = nir_src_use_instr(use);
                  if (user->block == block && (!first || first->index > user->index))
                     first = user;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_def *def = nir_instr_def(instr);
               if (!volcanic_tile_address(instr) || !list_is_singular(&def->uses))
                  continue;
               nir_foreach_use(use, def) {
                  nir_instr *user = nir_src_use_instr(use);
                  if (user->block == block &&
                      (volcanic_tile_read(user) || volcanic_tile_address(user)))
                     first = user;
               }
            } else if (instr->type != nir_instr_type_load_const) {
               end = instr;
            }
            if (!first)
               continue;

            /* Loads already moved to this point may use this load's result. */
            for (nir_instr *prev = nir_instr_prev(first);
                 prev && prev->index == first->index;
                 prev = nir_instr_prev(first)) {
               first = prev;
            }
            if (first != nir_instr_next(instr)) {
               nir_instr_move(nir_before_instr(first), instr);
               instr->index = first->index;
               changed = true;
            }
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

static unsigned volcanic_batch_load_words(nir_instr *instr, bool batch_xyz)
{
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *ubo = nir_instr_as_intrinsic(instr);
      if (ubo->intrinsic == nir_intrinsic_load_ubo) {
         if (ubo->def.bit_size != 32 ||
             (ubo->def.num_components == 3 && !batch_xyz) ||
             ubo->def.num_components > 8 ||
             !nir_src_is_const(ubo->src[0]))
            return 0;
         return ubo->def.num_components;
      }
   }
   if (!volcanic_tile_read(instr))
      return 0;
   nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
   if (load->def.bit_size != 32 ||
       (load->def.num_components == 3 && !batch_xyz))
      return 0;
   switch (load->intrinsic) {
   case nir_intrinsic_load_ssbo:
      return nir_intrinsic_can_reorder(load) ? load->def.num_components : 0;
   case nir_intrinsic_load_global_2x32: {
      nir_scalar addr = nir_scalar_resolved(load->src[0].ssa, 0);
      if (!nir_scalar_is_alu(addr) || nir_scalar_alu_op(addr) != nir_op_uadd64_32)
         return 0;
      nir_scalar base = nir_scalar_chase_alu_src(addr, 0);
      return nir_scalar_is_intrinsic(base) &&
             nir_scalar_intrinsic_op(base) == nir_intrinsic_load_shared_base_ptr
         ? load->def.num_components : 0;
   }
   default:
      return 0;
   }
}

struct volcanic_load_deps {
   nir_instr *first;
   nir_instr *instrs[24];
   unsigned count;
};

static bool collect_volcanic_load_deps(nir_src *src, void *data)
{
   struct volcanic_load_deps *deps = data;
   nir_instr *instr = nir_def_instr(src->ssa);
   if (instr->block != deps->first->block ||
       (instr->index <= deps->first->index && instr != deps->first))
      return true;
   if (instr->type != nir_instr_type_alu && instr->type != nir_instr_type_load_const)
      return false;
   for (unsigned i = 0; i < deps->count; ++i) {
      if (deps->instrs[i] == instr)
         return true;
   }
   if (!nir_foreach_src(instr, collect_volcanic_load_deps, deps) ||
       deps->count == ARRAY_SIZE(deps->instrs))
      return false;
   deps->instrs[deps->count++] = instr;
   return true;
}

static bool volcanic_group_load_run(nir_instr **loads, unsigned count)
{
   struct volcanic_load_deps deps = { .first = loads[0] };
   for (unsigned i = 1; i < count; i++) {
      if (!nir_foreach_src(loads[i], collect_volcanic_load_deps, &deps))
         return false;
   }
   bool changed = false;
   for (unsigned i = 0; i < deps.count; i++)
      changed |= nir_instr_move(nir_before_instr(loads[0]), deps.instrs[i]);
   for (unsigned i = 1; i < count; i++)
      changed |= nir_instr_move(nir_after_instr(loads[i - 1]), loads[i]);
   return changed;
}

/* Batch two complete, independent groups of three reads. Only consider
 * four-group blocks, so shorter tails keep their existing register pressure.
 */
bool pco_nir_volcanic_batch_matvec(nir_shader *nir)
{
   static const unsigned q8[] = { 1, 2, 8 };
   static const unsigned f16[] = { 2, 4, 2 };
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_instr_index);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_instr *loads[12];
         unsigned count = 0;
         const unsigned *pattern = NULL;
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_alu || instr->type == nir_instr_type_load_const)
               continue;
            unsigned words = volcanic_batch_load_words(instr, false);
            if (!words || nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_load_ssbo) {
               count = 0;
               continue;
            }
            if (!count)
               pattern = words == 1 ? q8 : f16;
            if (words != pattern[count % 3]) {
               count = 0;
               continue;
            }
            loads[count++] = instr;
            if (count != ARRAY_SIZE(loads))
               continue;
            count = 0;
            changed |= volcanic_group_load_run(loads, 6);
            changed |= volcanic_group_load_run(loads + 6, 6);
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool volcanic_batch_short_reads(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_instr_index);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_instr *loads[4];
         unsigned count = 0;
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_alu || instr->type == nir_instr_type_load_const)
               continue;
            unsigned words = volcanic_batch_load_words(instr, false);
            if (!words || nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_load_ssbo) {
               count = 0;
            } else if (words == 2) {
               loads[0] = instr;
               count = 1;
            } else if (count && words == 4) {
               loads[count++] = instr;
               if (count == ARRAY_SIZE(loads)) {
                  changed |= volcanic_group_load_run(loads, count);
                  count = 0;
               }
            } else {
               count = 0;
            }
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool volcanic_shared_store(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
   if (store->intrinsic != nir_intrinsic_store_global_2x32 ||
       (nir_intrinsic_access(store) & (ACCESS_VOLATILE | ACCESS_COHERENT)))
      return false;
   nir_scalar addr = nir_scalar_resolved(store->src[1].ssa, 0);
   if (!nir_scalar_is_alu(addr) || nir_scalar_alu_op(addr) != nir_op_uadd64_32)
      return false;
   nir_scalar base = nir_scalar_chase_alu_src(addr, 0);
   return nir_scalar_is_intrinsic(base) &&
          nir_scalar_intrinsic_op(base) == nir_intrinsic_load_shared_base_ptr;
}

static bool volcanic_ubo_desc_equal(nir_src a, nir_src b)
{
   if (!nir_src_is_const(a) || !nir_src_is_const(b))
      return false;
   unsigned comps = nir_src_num_components(a);
   if (!comps || comps != nir_src_num_components(b))
      return false;
   for (unsigned i = 0; i < comps; i++) {
      if (nir_src_comp_as_uint(a, i) != nir_src_comp_as_uint(b, i))
         return false;
   }
   return true;
}

/* Pull independent reads and their addresses together before allocating
 * TEMPs. Bound the amount of live data so address hoisting stays local.
 */
bool pco_nir_group_volcanic_dma_loads(nir_shader *nir, unsigned width,
                                      bool scalar_batches, bool batch_staging,
                                      bool keep_tile_order)
{
   bool progress = false;
   const bool batch_xyz = debug_get_bool_option("PVR_VOLCANIC_BATCH_XYZ", true);

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_instr_index);
      bool changed = false;
      nir_foreach_block(block, impl) {
         for (nir_instr *first = nir_block_first_instr(block), *last; first;
              first = nir_instr_next(last)) {
            last = first;
            unsigned words = volcanic_batch_load_words(first, batch_xyz);
            if (!words || words > 8)
               continue;
            nir_intrinsic_op kind = nir_instr_as_intrinsic(first)->intrinsic;
            bool scalar = scalar_batches && kind == nir_intrinsic_load_ssbo && words == 1;
            unsigned first_words = words;
            unsigned batch_width = scalar ? MAX2(3, width) : width;
            bool shared = kind == nir_intrinsic_load_global_2x32;
            bool ubo = kind == nir_intrinsic_load_ubo;
            bool staging = batch_staging && kind == nir_intrinsic_load_ssbo;
            if (staging || ubo)
               batch_width = MAX2(batch_width, 5);
            unsigned window = shared ? (width > 5 ? 160 : 96) : ubo ? 96 : 64;
            unsigned word_limit = shared ? (width > 5 ? 24 : 20) : ubo ? 20 : 12;
            unsigned count = 1;
            for (nir_instr *scan = nir_instr_next(first), *next; scan; scan = next) {
               next = nir_instr_next(scan);
               if (scan->index - first->index > window || count == batch_width)
                  break;
               if (keep_tile_order && shared && scan->type == nir_instr_type_alu &&
                   nir_instr_as_alu(scan)->op == nir_op_ffma)
                  break;
               if (scan->type == nir_instr_type_alu || scan->type == nir_instr_type_load_const)
                  continue;
               /* Register traffic does not order buffer reads. Address
                * dependencies on a register load still stop the group.
                */
               if (scalar_batches && kind == nir_intrinsic_load_ssbo &&
                   scan->type == nir_instr_type_intrinsic &&
                   (nir_instr_as_intrinsic(scan)->intrinsic == nir_intrinsic_load_reg ||
                    nir_instr_as_intrinsic(scan)->intrinsic == nir_intrinsic_store_reg))
                  continue;
               /* Reorderable SSBO reads cannot alias the private shared BO. */
               if (staging && volcanic_shared_store(scan))
                  continue;
               /* On compute with batch_xyz && dma_ld_batch, a cached xyz load
                * can also follow an earlier load (when its offset is already in
                * wf[1], or after flushing any deferred D0 batch before
                * republishing W1). Keep this check conservative for non-compute
                * or unbatched paths.
                */
               unsigned load_words = volcanic_batch_load_words(scan, false);
               if (!load_words || (!staging && scalar && load_words != 1) ||
                   words + load_words > word_limit ||
                   nir_instr_as_intrinsic(scan)->intrinsic != kind ||
                   (ubo && !volcanic_ubo_desc_equal(nir_instr_as_intrinsic(scan)->src[0],
                                                    nir_instr_as_intrinsic(first)->src[0])))
                  break;
               struct volcanic_load_deps deps = { .first = first };
               if (!nir_foreach_src(scan, collect_volcanic_load_deps, &deps))
                  break;
               for (unsigned i = 0; i < deps.count; ++i) {
                  nir_instr_move(nir_before_instr(first), deps.instrs[i]);
                  /* Later candidates already have this dependency in the prefix. */
                  deps.instrs[i]->index = first->index;
               }
               if (kind == nir_intrinsic_load_ssbo && count == 1 &&
                   words == 8 && load_words == 1) {
                  /* The scalar offset is dead first. Prefer letting the
                   * scalar result share that TEMP over clobbering the
                   * outstanding activation address during the batch.
                   */
                  changed |= nir_instr_move(nir_before_instr(first), scan);
                  break;
               }
               if (kind == nir_intrinsic_load_ssbo &&
                   (first_words == 2 || first_words == 3) &&
                   words == first_words + 8 && load_words == 1) {
                  /* Issue the scale before the wide activation destination
                   * can overwrite its address.
                   */
                  changed |= nir_instr_move(nir_before_instr(last), scan);
                  break;
               }
               changed |= nir_instr_move(nir_after_instr(last), scan);
               changed |= deps.count != 0;
               last = scan;
               words += load_words;
               count++;
            }
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* The global-shared lowering keeps a common backing-buffer address and
 * dword-aligned, workgroup-relative offsets. Split off a constant tile
 * displacement to identify adjacent pairs within that buffer.
 */
static bool volcanic_shared_load_offset(nir_instr *instr, nir_scalar *buffer,
                                       nir_scalar *base, int32_t *displacement)
{
   if (volcanic_batch_load_words(instr, false) != 2)
      return false;
   nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
   if (load->intrinsic != nir_intrinsic_load_global_2x32 ||
       nir_intrinsic_align(load) < 4)
      return false;

   nir_scalar addr = nir_scalar_resolved(load->src[0].ssa, 0);
   nir_scalar hi = nir_scalar_resolved(load->src[0].ssa, 1);
   if (hi.def != addr.def || addr.comp != 0 || hi.comp != 1)
      return false;
   nir_scalar shmem_lo = nir_scalar_chase_alu_src(addr, 0);
   nir_scalar shmem_hi = nir_scalar_chase_alu_src(hi, 1);
   if (shmem_lo.def != shmem_hi.def || shmem_lo.comp != 0 || shmem_hi.comp != 1)
      return false;

   *buffer = shmem_lo;
   *base = nir_scalar_chase_alu_src(addr, 2);
   *displacement = 0;
   if (nir_scalar_is_alu(*base) && nir_scalar_alu_op(*base) == nir_op_iadd) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar imm = nir_scalar_chase_alu_src(*base, i);
         if (nir_scalar_is_const(imm)) {
            *base = nir_scalar_chase_alu_src(*base, 1 - i);
            *displacement = (int32_t)nir_scalar_as_uint(imm);
            break;
         }
      }
   }
   return true;
}

static bool coalesce_volcanic_shared_loads(nir_shader *nir, unsigned pair_limit,
                                          unsigned max_words, bool stream)
{
   /* Six 32-byte reads each cover three later two-word reads. The streaming
    * scheduler shortens their lifetimes after the full group is widened.
    */
   enum { STREAM_LOOKAHEAD = 6 * 3 };
   if (stream)
      pair_limit = STREAM_LOOKAHEAD;
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_instr_index);
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block (block, impl) {
         unsigned pending[STREAM_LOOKAHEAD] = { 0 };
         assert(pair_limit <= ARRAY_SIZE(pending));
         for (nir_instr *first = nir_block_first_instr(block); first;
              first = nir_instr_next(first)) {
            nir_scalar buffer, base;
            int32_t offset;
            if (!volcanic_shared_load_offset(first, &buffer, &base, &offset))
               continue;

            /* Cap how many upper halves are loaded ahead of their
             * original read, where they would compete for TEMPs.
             */
            unsigned slots[ARRAY_SIZE(pending)];
            unsigned available = 0;
            for (unsigned i = 0; i < pair_limit; ++i) {
               if (pending[i] <= first->index)
                  slots[available++] = i;
            }
            if (!available)
               continue;

            nir_intrinsic_instr *loads[4] = { nir_instr_as_intrinsic(first) };
            unsigned limit = MIN2(available + 1, max_words / 2);
            unsigned count = 1;
            unsigned access = nir_intrinsic_access(loads[0]);
            /* Stop at any operation that could change memory or the
             * set of active lanes, including barriers.
             */
            for (nir_instr *scan = nir_instr_next(first); scan && count < limit;
                 scan = nir_instr_next(scan)) {
               if (scan->type == nir_instr_type_alu || scan->type == nir_instr_type_load_const)
                  continue;
               if (!volcanic_tile_read(scan))
                  break;

               nir_scalar other_buffer, other_base;
               int32_t other_offset;
               if (!volcanic_shared_load_offset(scan, &other_buffer, &other_base,
                                                &other_offset) ||
                   !nir_scalar_equal(buffer, other_buffer) ||
                   !nir_scalar_equal(base, other_base) ||
                   nir_intrinsic_access(nir_instr_as_intrinsic(scan)) != access)
                  continue;

               int64_t delta = (int64_t)other_offset - offset;
               if (delta > 0 && delta % 8 == 0 && delta / 8 < limit &&
                   !loads[delta / 8]) {
                  loads[delta / 8] = nir_instr_as_intrinsic(scan);
                  count++;
               }
            }
            count = loads[3] && loads[2] && loads[1] ? 4 : loads[1] ? 2 : 1;
            if (count == 1)
               continue;

            nir_intrinsic_instr *lo = loads[0];
            b.cursor = nir_before_instr(first);
            nir_def *burst = nir_load_global_2x32(&b, 2 * count, 32, lo->src[0].ssa,
               .access = access,
               .align_mul = nir_intrinsic_align_mul(lo),
               .align_offset = nir_intrinsic_align_offset(lo));
            for (unsigned i = 0; i < count; ++i) {
               if (i)
                  pending[slots[i - 1]] = loads[i]->instr.index;
               nir_def *words = nir_channels(&b, burst, 0x3 << (2 * i));
               nir_def_replace(&loads[i]->def, words);
               first = nir_def_instr(words);
            }
            changed = true;
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* Finish independent packed-half accumulator chains before the next tile
 * read when all their operands are available. This shortens the lifetime
 * of the earlier burst without changing any accumulation order.
 */
static bool schedule_volcanic_tile_fmas(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_instr_index);
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_instr *last_load = NULL;
         nir_foreach_instr_safe (instr, block) {
            if (volcanic_batch_load_words(instr, false) &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_global_2x32) {
               last_load = instr;
               continue;
            }
            if (instr->type != nir_instr_type_alu) {
               if (instr->type != nir_instr_type_load_const)
                  last_load = NULL;
               continue;
            }

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (!last_load || alu->op != nir_op_ffma || alu->def.num_components != 1 ||
                alu->def.bit_size != 32)
               continue;

            struct volcanic_load_deps deps = { .first = last_load };
            if (!nir_foreach_src(instr, collect_volcanic_load_deps, &deps))
               continue;

            for (unsigned i = 0; i < deps.count; i++) {
               nir_instr_move(nir_before_instr(last_load), deps.instrs[i]);
               deps.instrs[i]->index = last_load->index;
            }
            changed |= nir_instr_move(nir_before_instr(last_load), instr);
            instr->index = last_load->index;
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* Track a packed half operand back to its tile read. */
static nir_instr *volcanic_tile_operand(nir_scalar scalar)
{
   while (nir_scalar_is_alu(scalar)) {
      switch (nir_scalar_alu_op(scalar)) {
      case nir_op_f2f32:
      case nir_op_u2u16:
      case nir_op_ushr:
         scalar = nir_scalar_chase_alu_src(scalar, 0);
         break;
      default:
         return NULL;
      }
   }
   nir_instr *instr = nir_def_instr(scalar.def);
   return volcanic_batch_load_words(instr, false) == 8 &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_global_2x32
       ? instr : NULL;
}

struct volcanic_tile_order {
   nir_instr *loads[6];
   nir_instr *first;
   nir_instr *end;
   struct util_dynarray instrs;
   BITSET_WORD *scheduled;
};

static bool collect_volcanic_tile_instr(nir_src *src, void *data);

static bool plan_volcanic_tile_instr(nir_instr *instr,
                                     struct volcanic_tile_order *tile)
{
   if (instr->block != tile->first->block || instr->index < tile->first->index ||
       BITSET_TEST(tile->scheduled, instr->index))
      return true;
   if (tile->end && instr->index >= tile->end->index)
      return false;
   if (instr->type != nir_instr_type_alu && instr->type != nir_instr_type_load_const) {
      bool tile_read = false;
      for (unsigned i = 0; i < ARRAY_SIZE(tile->loads); i++)
         tile_read |= instr == tile->loads[i];
      if (!tile_read)
         return false;
   }
   if (!nir_foreach_src(instr, collect_volcanic_tile_instr, tile))
      return false;
   BITSET_SET(tile->scheduled, instr->index);
   util_dynarray_append(&tile->instrs, instr);
   return true;
}

static bool collect_volcanic_tile_instr(nir_src *src, void *data)
{
   return plan_volcanic_tile_instr(nir_def_instr(src->ssa), data);
}

/* A widened K step has six reads feeding eight independent FMA chains.
 * Keep the columns resident and advance one or two rows at a time. Issue
 * all chains for a K term before the next term, preserving each chain's
 * original accumulation order.
 */
static bool stream_volcanic_tile(nir_instr *first, nir_instr **end,
                                BITSET_WORD *scheduled, unsigned words,
                                unsigned rows_per_group, bool legacy,
                                bool batch_row_addresses)
{
   struct volcanic_tile_order tile = { .first = first, .scheduled = scheduled };
   nir_instr *rows[4] = { NULL }, *cols[2] = { NULL };
   nir_instr *fmas[4][2][16];
   unsigned nloads = 0, nrows = 0, ncols = 0, counts[4][2] = { 0 };
   for (nir_instr *instr = first; instr; instr = nir_instr_next(instr)) {
      *end = instr;
      if (instr->type == nir_instr_type_intrinsic) {
         if (volcanic_batch_load_words(instr, false) != 8 ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_load_global_2x32 ||
             nloads == ARRAY_SIZE(tile.loads))
            break;
         tile.loads[nloads++] = instr;
      } else if (instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == nir_op_ffma) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1 || alu->def.bit_size != 32)
            return false;
         nir_scalar result = nir_get_scalar(&alu->def, 0);
         nir_instr *a = volcanic_tile_operand(nir_scalar_chase_alu_src(result, 0));
         nir_instr *b = volcanic_tile_operand(nir_scalar_chase_alu_src(result, 1));
         if (!a || !b || a == b || a->index < first->index || b->index < first->index)
            return false;
         unsigned row = 0, col = 0;
         while (row < nrows && rows[row] != a)
            row++;
         while (col < ncols && cols[col] != b)
            col++;
         if (row == ARRAY_SIZE(rows) || col == ARRAY_SIZE(cols) ||
             counts[row][col] == ARRAY_SIZE(fmas[0][0]))
            return false;
         if (row == nrows)
            rows[nrows++] = a;
         if (col == ncols)
            cols[ncols++] = b;
         fmas[row][col][counts[row][col]++] = instr;
      } else if (instr->type != nir_instr_type_alu &&
                 instr->type != nir_instr_type_load_const) {
         break;
      }
      *end = nir_instr_next(instr);
   }
   if (nloads != ARRAY_SIZE(tile.loads) || nrows != ARRAY_SIZE(rows) ||
       ncols != ARRAY_SIZE(cols))
      return false;
   for (unsigned i = 0; i < nrows; i++) {
      for (unsigned j = 0; j < ncols; j++) {
         if (counts[i][j] != ARRAY_SIZE(fmas[0][0]))
            return false;
      }
   }

   tile.end = *end;
   memset(scheduled, 0, words * sizeof(*scheduled));
   util_dynarray_init(&tile.instrs, NULL);
   bool valid = true;
   if (batch_row_addresses) {
      /* Prepare all four addresses before issuing the first batch. */
      for (unsigned j = 0; valid && j < ncols; j++)
         valid = nir_foreach_src(cols[j], collect_volcanic_tile_instr, &tile);
      for (unsigned r = 0; valid && r < rows_per_group; r++)
         valid = nir_foreach_src(rows[r], collect_volcanic_tile_instr, &tile);
   }
   valid = valid && plan_volcanic_tile_instr(cols[0], &tile) &&
                   plan_volcanic_tile_instr(cols[1], &tile);
   for (unsigned i = 0; valid && i < nrows; i += rows_per_group) {
      if (legacy) {
         for (unsigned j = 0; valid && j < ncols; j++) {
            for (unsigned k = 0; valid && k < counts[i][j]; k++)
               valid = plan_volcanic_tile_instr(fmas[i][j][k], &tile);
         }
      } else {
         if (batch_row_addresses) {
            for (unsigned r = i; valid && r < i + rows_per_group; r++)
               valid = nir_foreach_src(rows[r], collect_volcanic_tile_instr, &tile);
            for (unsigned r = i; valid && r < i + rows_per_group; r++)
               valid = plan_volcanic_tile_instr(rows[r], &tile);
         }
         for (unsigned k = 0; valid && k < counts[i][0]; k++) {
            for (unsigned r = i; valid && r < i + rows_per_group; r++) {
               for (unsigned j = 0; valid && j < ncols; j++)
                  valid = plan_volcanic_tile_instr(fmas[r][j][k], &tile);
            }
         }
      }
   }
   if (valid) {
      nir_cursor cursor = nir_before_instr(first);
      util_dynarray_foreach(&tile.instrs, nir_instr *, instr) {
         nir_instr_move(cursor, *instr);
         cursor = nir_after_instr(*instr);
      }
   }
   util_dynarray_fini(&tile.instrs);
   return valid;
}

static bool stream_volcanic_shared_loads(nir_shader *nir, bool row_pairs, bool legacy,
                                         bool packed)
{
   bool progress = false;
   const bool batch_row_addresses =
      (row_pairs || packed) && !legacy && pco_volcanic_wf_tail_enabled();
   nir_foreach_function_impl (impl, nir) {
      unsigned words = BITSET_WORDS(nir_index_instrs(impl));
      BITSET_WORD *scheduled = malloc(words * sizeof(*scheduled));
      if (!scheduled)
         continue;
      bool changed = false;
      nir_foreach_block (block, impl) {
         for (nir_instr *instr = nir_block_first_instr(block), *next;
              instr; instr = next) {
            next = nir_instr_next(instr);
            if (volcanic_batch_load_words(instr, false) != 8 ||
                nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_load_global_2x32)
               continue;
            nir_instr *end = NULL;
            if (stream_volcanic_tile(instr, &end, scheduled, words, row_pairs ? 2 : 1,
                                     legacy, batch_row_addresses)) {
               next = end;
               changed = true;
            }
         }
      }
      free(scheduled);
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* A loop-header register snapshot can be read at a use if every incoming
 * path preserves the register between the snapshot and the use.
 */
static bool volcanic_reg_value_reaches(nir_intrinsic_instr *load, nir_instr *use,
                                       nir_block **blocks, BITSET_WORD *seen,
                                       unsigned num_blocks)
{
   memset(seen, 0, BITSET_WORDS(num_blocks) * sizeof(*seen));
   nir_block *block = use->block;
   nir_instr *scan = nir_instr_prev(use);
   unsigned pending = 0;
   bool reaches = false;
   do {
      for (; scan; scan = nir_instr_prev(scan)) {
         if (scan == &load->instr) {
            reaches = true;
            break;
         }
         if (scan->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(scan);
         if ((intr->intrinsic == nir_intrinsic_store_reg ||
              intr->intrinsic == nir_intrinsic_store_reg_indirect) &&
             intr->src[1].ssa == load->src[0].ssa)
            return false;
      }
      if (!scan) {
         if (!nir_block_num_preds(block))
            return false;
         nir_foreach_pred(pred, block) {
            if (!BITSET_TEST(seen, pred->index)) {
               BITSET_SET(seen, pred->index);
               blocks[pending++] = pred;
            }
         }
      }
      if (!pending)
         break;
      block = blocks[--pending];
      scan = nir_block_last_instr(block);
   } while (true);
   return reaches;
}

static bool
remat_volcanic_half_accumulators(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_block_index);
      nir_block **blocks = malloc(impl->num_blocks * sizeof(*blocks));
      BITSET_WORD *seen = malloc(BITSET_WORDS(impl->num_blocks) * sizeof(*seen));
      if (!blocks || !seen) {
         free(blocks);
         free(seen);
         continue;
      }
      bool changed = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_u2u16) {
               nir_alu_instr *narrow = nir_instr_as_alu(instr);
               nir_instr *src = nir_def_instr(narrow->src[0].src.ssa);
               if (src->block != block || src->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *load = nir_instr_as_intrinsic(src);
               if (load->intrinsic != nir_intrinsic_load_reg || load->def.num_components != 1 ||
                   !list_is_singular(&load->def.uses))
                  continue;
               bool cross_block = false, valid = true;
               nir_foreach_use_including_if (use, &narrow->def) {
                  if (nir_src_is_if(use)) {
                     valid = false;
                     break;
                  }
                  nir_instr *user = nir_src_use_instr(use);
                  if (user->type == nir_instr_type_phi ||
                      !volcanic_reg_value_reaches(load, user, blocks, seen, impl->num_blocks)) {
                     valid = false;
                     break;
                  }
                  cross_block |= user->block != block;
               }
               if (!valid || !cross_block)
                  continue;
               nir_foreach_use_safe (use, &narrow->def) {
                  nir_instr *user = nir_src_use_instr(use);
                  nir_instr *copy = nir_instr_clone(nir, src);
                  nir_instr_insert_before(user, copy);
                  nir_instr *cast = nir_instr_clone(nir, instr);
                  nir_instr_insert_before(user, cast);
                  nir_src_rewrite(&nir_instr_as_alu(cast)->src[0].src, nir_instr_def(copy));
                  nir_src_rewrite(use, nir_instr_def(cast));
               }
               changed = true;
               continue;
            }

            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            if (load->intrinsic != nir_intrinsic_load_reg || load->def.num_components != 1)
               continue;
            if (list_is_singular(&load->def.uses)) {
               nir_src *sole = list_first_entry(&load->def.uses, nir_src, use_link);
               if (!nir_src_is_if(sole)) {
                  nir_instr *sole_user = nir_src_use_instr(sole);
                  if (sole_user->block == block &&
                      sole_user->type == nir_instr_type_alu &&
                      nir_instr_as_alu(sole_user)->op == nir_op_u2u16)
                     continue;
               }
            }
            bool cross_block = false, valid = true;
            nir_foreach_use_including_if (use, &load->def) {
               if (nir_src_is_if(use)) {
                  valid = false;
                  break;
               }
               nir_instr *user = nir_src_use_instr(use);
               if (user->type == nir_instr_type_phi ||
                   !volcanic_reg_value_reaches(load, user, blocks, seen, impl->num_blocks)) {
                  valid = false;
                  break;
               }
               cross_block |= user->block != block;
            }
            if (!valid || !cross_block)
               continue;
            nir_foreach_use_safe (use, &load->def) {
               nir_instr *user = nir_src_use_instr(use);
               nir_instr *copy = nir_instr_clone(nir, instr);
               nir_instr_insert_before(user, copy);
               nir_src_rewrite(use, nir_instr_def(copy));
            }
            changed = true;
         }
      }
      free(seen);
      free(blocks);
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool separate_volcanic_shared_base(nir_builder *b, nir_alu_instr *addr,
                                         void *cb_data)
{
   const unsigned shared_stride = *(const unsigned *)cb_data;
   if (addr->op != nir_op_uadd64_32)
      return false;

   nir_scalar base = nir_scalar_resolved(addr->src[0].src.ssa, addr->src[0].swizzle[0]);
   nir_scalar off = nir_scalar_resolved(addr->src[2].src.ssa, addr->src[2].swizzle[0]);
   if (!nir_scalar_is_intrinsic(base) ||
       nir_scalar_intrinsic_op(base) != nir_intrinsic_load_shared_base_ptr ||
       off.def->num_components != 1 || !nir_scalar_is_alu(off) ||
       nir_scalar_alu_op(off) != nir_op_imad)
      return false;

   nir_alu_instr *mad = nir_scalar_as_alu(off);
   uint64_t stride;
   unsigned c = nir_src_is_const(mad->src[0].src) ? 0 : 1;
   if (!nir_alu_src_comp_get_uint(mad->src[c], 0, &stride) ||
       stride != shared_stride)
      return false;

   b->cursor = nir_before_instr(&addr->instr);
   nir_def *group = nir_ssa_for_alu_src(b, mad, 1 - c);
   nir_def *lane = nir_ssa_for_alu_src(b, mad, 2);
   nir_def *offset = nir_iadd(b, nir_imul_imm(b, group, stride), lane);
   nir_src_rewrite(&addr->src[2].src, offset);
   addr->src[2].swizzle[0] = 0;
   return true;
}

static bool volcanic_scalar_intrinsic(nir_scalar s, nir_intrinsic_op op)
{
   return nir_scalar_is_intrinsic(s) && nir_scalar_intrinsic_op(s) == op;
}

static bool volcanic_epilogue_def(nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu || instr->type == nir_instr_type_load_const)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_push_constant:
      return !(nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT));
   case nir_intrinsic_load_shared_base_ptr:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_local_invocation_index:
      return true;
   default:
      return false;
   }
}

static bool volcanic_is_barrier(nir_instr *instr)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier;
}

/* A masked or shifted local index is cheap to reconstruct at a use.
 * Keeping these values across the loop can cost a wave at a TEMP boundary.
 */
static bool volcanic_lane_expression(nir_instr *instr, unsigned depth)
{
   if (instr->type == nir_instr_type_intrinsic)
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_local_invocation_index;
   if (!depth || instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   unsigned input;
   switch (alu->op) {
   case nir_op_ishl:
   case nir_op_ushr:
      input = 0;
      break;
   case nir_op_iand:
      input = nir_src_is_const(alu->src[0].src) ? 1 : 0;
      break;
   default:
      return false;
   }
   return nir_src_is_const(alu->src[1 - input].src) &&
          volcanic_lane_expression(nir_def_instr(alu->src[input].src.ssa), depth - 1);
}

static nir_instr *remat_lane_alu(nir_shader *nir, nir_instr *instr, nir_instr *user)
{
   nir_instr *clone = nir_instr_clone(nir, instr);
   nir_alu_instr *alu = nir_instr_as_alu(clone);
   nir_instr_insert_before(user, clone);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      nir_instr *src = nir_def_instr(alu->src[i].src.ssa);
      if (src->type == nir_instr_type_alu && src->block != user->block)
         nir_src_rewrite(&alu->src[i].src, nir_instr_def(remat_lane_alu(nir, src, clone)));
   }
   return clone;
}

static bool
remat_volcanic_block_inputs(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_instr_index |
                                 nir_metadata_block_index);
      bool changed = false;
      nir_block **use_blocks = rzalloc_array_size(nir, sizeof(*use_blocks),
                                                  impl->num_blocks);
      nir_instr **first_user = rzalloc_array_size(nir, sizeof(*first_user),
                                                  impl->num_blocks);

      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            bool is_push = false;
            bool is_lane = false;
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               is_push = intr->intrinsic == nir_intrinsic_load_push_constant &&
                         nir_src_is_const(intr->src[0]) &&
                         !(nir_intrinsic_access(intr) &
                           (ACCESS_VOLATILE | ACCESS_COHERENT));
            } else if (instr->type == nir_instr_type_alu) {
               is_lane = volcanic_lane_expression(instr, 2);
            }
            if (!is_push && !is_lane)
               continue;

            nir_def *def = nir_instr_def(instr);
            bool has_phi = false;
            bool cross_block = false;
            unsigned num_use_blocks = 0;

            nir_foreach_use_including_if (use, def) {
               nir_block *ub = nir_src_get_block(use);
               if (ub == block)
                  continue;
               if (!nir_src_is_if(use) &&
                   nir_src_use_instr(use)->type == nir_instr_type_phi) {
                  has_phi = true;
                  break;
               }
               if (nir_src_is_if(use))
                  continue;
               cross_block = true;
               if (!first_user[ub->index]) {
                  use_blocks[num_use_blocks++] = ub;
                  first_user[ub->index] = nir_src_use_instr(use);
               } else if (nir_src_use_instr(use)->index <
                          first_user[ub->index]->index) {
                  first_user[ub->index] = nir_src_use_instr(use);
               }
            }

            if (has_phi || !cross_block) {
               for (unsigned i = 0; i < num_use_blocks; ++i)
                  first_user[use_blocks[i]->index] = NULL;
               continue;
            }

            for (unsigned i = 0; i < num_use_blocks; ++i) {
               nir_block *ub = use_blocks[i];
               nir_instr *anchor = first_user[ub->index];
               first_user[ub->index] = NULL;
               if (!anchor)
                  continue;

               nir_instr *clone = is_lane ? remat_lane_alu(nir, instr, anchor)
                                          : nir_instr_clone(nir, instr);
               if (!is_lane)
                  nir_instr_insert_before(anchor, clone);

               nir_def *cdef = nir_instr_def(clone);
               nir_foreach_use_including_if_safe (use, def) {
                  if (nir_src_get_block(use) == ub &&
                      (nir_src_is_if(use) || nir_src_use_instr(use) != clone))
                     nir_src_rewrite(use, cdef);
               }
            }

            if (nir_def_is_unused(def))
               nir_instr_remove(instr);
            changed = true;
         }
      }

      ralloc_free(first_user);
      ralloc_free(use_blocks);
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool remat_volcanic_loop_inputs(nir_shader *nir, bool keep_lane_inputs)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_instr_index | nir_metadata_dominance);
      bool changed = false;
      nir_foreach_block_reverse (block, impl) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         if (!next || next->type != nir_cf_node_loop)
            continue;

         nir_block *exit = nir_cf_node_as_block(nir_cf_node_next(next));
         nir_foreach_instr_reverse_safe (instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_workgroup_id &&
                   (intr->intrinsic != nir_intrinsic_load_push_constant ||
                    !nir_src_is_const(intr->src[0]) || !volcanic_epilogue_def(instr)))
                  continue;

               bool before = false, after = false;
               nir_foreach_use_including_if (use, &intr->def) {
                  nir_block *consumer = nir_src_get_block(use);
                  if (consumer == block)
                     before = true;
                  else if (nir_block_dominates(exit, consumer))
                     after = true;
                  else {
                     before = after = false;
                     break;
                  }
               }
               if (!before || !after)
                  continue;

               /* Split immutable inputs used in both the prefix and exit.
                * The original load stays in place for prefix users.
                */
               nir_instr *clone = nir_instr_clone(nir, instr);
               nir_instr_insert(nir_after_phis(exit), clone);
               nir_foreach_use_including_if_safe (use, &intr->def) {
                  if (nir_block_dominates(exit, nir_src_get_block(use)))
                     nir_src_rewrite(use, nir_instr_def(clone));
               }
               changed = true;
               continue;
            }
            if (keep_lane_inputs || instr->type != nir_instr_type_alu ||
                !volcanic_lane_expression(instr, 2))
               continue;

            nir_def *def = nir_instr_def(instr);
            nir_instr *previous_use = NULL;
            nir_def *local = NULL;
            nir_foreach_use_safe (use, def) {
               nir_instr *user = nir_src_use_instr(use);
               if (user->block == block || user->type == nir_instr_type_phi)
                  continue;
               if (!previous_use || previous_use->block != user->block ||
                   previous_use->index > user->index ||
                   user->index - previous_use->index > 24) {
                  local = nir_instr_def(remat_lane_alu(nir, instr, user));
               }
               previous_use = user;
               nir_src_rewrite(use, local);
               changed = true;
            }
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* WorkGroupID is immutable, including across all slots of a workgroup. */
static bool hoist_volcanic_workgroup_id(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_block *entry = nir_start_block(impl);
      b.cursor = nir_after_block_before_jump(entry);
      nir_def *id = NULL;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_workgroup_id)
               continue;
            if (!id) {
               if (block == entry)
                  b.cursor = nir_before_instr(instr);
               id = nir_load_workgroup_id(&b);
            }
            nir_def_replace(&intr->def, id);
         }
      }
      progress |= nir_progress(id != NULL, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* Low bits of an affine expression are base + bias + iteration * step.
 * A right shift can shorten that range even when its stride is aligned:
 * wrapping the input by 2^32 wraps the quotient by 2^(32 - shift).
 * Slope is the change per unit of the original IV. It lets a following loop
 * use the previous recurrence when both loops can express the same slope.
 */
struct volcanic_affine {
   nir_def *base;
   uint32_t bias;
   uint32_t step;
   uint32_t slope;
   unsigned bits;
   unsigned cost;
   bool zero_extend;
   bool step_only;
};

struct volcanic_address_iv {
   nir_builder b;
   nir_block *preheader;
   nir_block *header;
   nir_block *latch;
   nir_def *iv;
   nir_def *initial;
   nir_def *origin;
   struct volcanic_affine seed;
   struct set *bases;
   struct util_dynarray *recurrences;
   struct volcanic_affine *cache;
   BITSET_WORD *analyzed;
   BITSET_WORD *rewritten;
   unsigned num_defs;
   bool progress;
};

struct volcanic_address_recurrence {
   nir_def *iv;
   nir_def *origin;
   nir_def *base;
   nir_def *value;
   uint32_t step;
   uint32_t slope;
   unsigned bits;
   bool step_only;
};

static bool volcanic_affine_base_dominates(const nir_instr *old, const nir_instr *instr)
{
   return nir_block_dominates(old->block, instr->block);
}

static nir_def *volcanic_affine_base(struct volcanic_address_iv *state, nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   nir_instr *match = nir_instr_set_add_or_rewrite(state->bases, instr, NULL, NULL,
                                             volcanic_affine_base_dominates);
   if (!match)
      return def;

   state->b.cursor = nir_instr_remove(instr);
   nir_instr_free(instr);
   return nir_instr_def(match);
}

static nir_def *volcanic_affine_bias(nir_builder *b, nir_def *base, uint32_t bias)
{
   if (!base)
      return nir_imm_int(b, bias);
   return bias ? nir_iadd_imm(b, base, bias) : base;
}

static nir_def *volcanic_affine_imm_op(struct volcanic_address_iv *state, nir_op op,
                                       nir_def *base, uint32_t imm)
{
   nir_def *constant = volcanic_affine_base(state, nir_imm_int(&state->b, imm));
   return volcanic_affine_base(state, nir_build_alu(&state->b, op, base, constant, NULL, NULL));
}

static struct volcanic_affine
volcanic_affine_add(struct volcanic_address_iv *state,
                     struct volcanic_affine a, struct volcanic_affine b)
{
   nir_def *base = a.base ? a.base : b.base;
   if (a.base && b.base)
      base = volcanic_affine_base(state, nir_iadd(&state->b, a.base, b.base));

   return (struct volcanic_affine){
      .base = base,
      .bias = a.bias + b.bias,
      .step = a.step + b.step,
      .slope = a.slope + b.slope,
      .step_only = a.step_only || b.step_only,
      .bits = MIN2(a.bits, b.bits),
      .cost = MAX2(a.cost, b.cost) + 1,
   };
}

static struct volcanic_affine
volcanic_affine_scale(struct volcanic_address_iv *state, struct volcanic_affine a,
                       uint32_t scale, unsigned shift)
{
   if (!scale)
      return (struct volcanic_affine){ .bits = 32 };
   if (a.base && scale != 1) {
      a.base = volcanic_affine_imm_op(state, shift ? nir_op_ishl : nir_op_imul,
                                       a.base, shift ? shift : scale);
   }
   a.bias *= scale;
   a.step *= scale;
   a.slope *= scale;
   a.bits = MIN2(32, a.bits + (unsigned)(ffs(scale) - 1));
   a.cost++;
   a.zero_extend &= shift != 0;
   return a;
}

static struct volcanic_affine
volcanic_analyze_address(struct volcanic_address_iv *state, nir_scalar value,
                          unsigned depth);

static struct volcanic_affine
volcanic_analyze_address_alu(struct volcanic_address_iv *state, nir_scalar value,
                              unsigned depth)
{
   nir_alu_instr *alu = nir_scalar_as_alu(value);
   nir_scalar src[3];
   struct volcanic_affine expr[3];
   unsigned count = nir_op_infos[alu->op].num_inputs;
   if (!count || count > ARRAY_SIZE(src) || nir_op_infos[alu->op].output_size ||
       (nir_op_infos[alu->op].output_type != nir_type_int &&
        nir_op_infos[alu->op].output_type != nir_type_uint))
      return (struct volcanic_affine){ 0 };

   bool invariant = true;
   for (unsigned i = 0; i < count; i++) {
      src[i] = nir_scalar_chase_alu_src(value, i);
      expr[i] = volcanic_analyze_address(state, src[i], depth + 1);
      if (!expr[i].bits)
         return (struct volcanic_affine){ 0 };
      invariant &= !expr[i].step && !expr[i].slope && !expr[i].step_only &&
                   expr[i].bits == 32;
   }

   struct volcanic_affine a = expr[0];
   struct volcanic_affine b = count >= 2 ? expr[1] : (struct volcanic_affine){ 0 };
   switch (alu->op) {
   case nir_op_iadd:
      return volcanic_affine_add(state, a, b);
   case nir_op_ineg:
      return volcanic_affine_scale(state, a, -1, 0);
   case nir_op_imad:
      if (a.step || b.step || a.slope || b.slope || a.step_only || b.step_only ||
          a.bits != 32 || b.bits != 32)
         break;
      if (a.base && b.base) {
         a.base = volcanic_affine_base(state,
             nir_imul(&state->b, volcanic_affine_bias(&state->b, a.base, a.bias),
                                 volcanic_affine_bias(&state->b, b.base, b.bias)));
         a.bias = 0;
      } else {
         if (!a.base)
            SWAP(a, b);
         a = volcanic_affine_scale(state, a, b.bias, 0);
      }
      return volcanic_affine_add(state, a, expr[2]);
   case nir_op_imul:
      if (!a.base && !a.step)
         SWAP(a, b);
      if (!b.base && !b.step && !b.slope && !b.step_only && b.bits == 32)
         return volcanic_affine_scale(state, a, b.bias, 0);
      break;
   case nir_op_ishl:
      if (!b.base && !b.step && !b.slope && !b.step_only && b.bits == 32) {
         unsigned shift = b.bias & 31;
         return volcanic_affine_scale(state, a, 1u << shift, shift);
      }
      break;
   case nir_op_ushr:
      if (!b.base && !b.step && !b.slope && !b.step_only && b.bits == 32) {
         unsigned shift = b.bias & 31;
         uint32_t mask = u_bit_consecutive(0, shift);
         if (a.bits <= shift || (a.step & mask))
            break;
         uint32_t low_bias = a.bias & mask;
         if (a.base && low_bias)
            a.base = volcanic_affine_imm_op(state, nir_op_iadd, a.base, low_bias);
         if (a.base && shift)
            a.base = volcanic_affine_imm_op(state, nir_op_ushr, a.base, shift);
         a.bias >>= shift;
         a.step >>= shift;
         a.step_only |= (a.slope & mask) != 0;
         a.slope >>= shift;
         a.zero_extend |= a.bits == 32;
         a.bits -= shift;
         a.cost++;
         return a;
      }
      break;
   case nir_op_iand:
      if (!a.base && !a.step)
         SWAP(a, b);
      if (!b.base && !b.step && !b.slope && !b.step_only && b.bits == 32 &&
          !(b.bias & ~u_bit_consecutive(0, a.bits)) &&
          !(b.bias & ~u_bit_consecutive(0, (a.step | a.bias) ? ffs(a.step | a.bias) - 1 : 32))) {
         if (a.base)
            a.base = volcanic_affine_imm_op(state, nir_op_iand, a.base, b.bias);
         unsigned low_bits = a.slope ? ffs(a.slope) - 1 : 32;
         return (struct volcanic_affine){
            .base = a.base, .bits = 32, .cost = a.cost + 1,
            .step_only = a.step_only || (b.bias & ~u_bit_consecutive(0, low_bits)),
         };
      }
      break;
   default:
      break;
   }

   if (!invariant)
      return (struct volcanic_affine){ 0 };

   nir_def *args[3];
   for (unsigned i = 0; i < count; i++)
      args[i] = volcanic_affine_bias(&state->b, expr[i].base, expr[i].bias);
   nir_def *base = nir_build_alu(&state->b, alu->op, args[0],
                                 count >= 2 ? args[1] : NULL,
                                 count == 3 ? args[2] : NULL, NULL);
   return (struct volcanic_affine){
      .base = volcanic_affine_base(state, base),
      .bits = 32,
      .cost = 1,
   };
}

static struct volcanic_affine
volcanic_analyze_address(struct volcanic_address_iv *state, nir_scalar value,
                          unsigned depth)
{
   if (value.def->bit_size != 32)
      return (struct volcanic_affine){ 0 };
   if (nir_scalar_is_const(value))
      return (struct volcanic_affine){ .bias = nir_scalar_as_uint(value), .bits = 32 };
   if (value.def == state->iv)
      return state->seed;
   if (nir_block_dominates(nir_def_block(value.def), state->preheader)) {
      nir_def *base = nir_channel(&state->b, value.def, value.comp);
      if (base != value.def)
         base = volcanic_affine_base(state, base);
      return (struct volcanic_affine){ .base = base, .bits = 32 };
   }

   if (depth == 24 || !nir_scalar_is_alu(value) ||
       value.def->num_components != 1 || value.def->index >= state->num_defs)
      return (struct volcanic_affine){ 0 };

   unsigned index = value.def->index;
   if (!BITSET_TEST(state->analyzed, index)) {
      BITSET_SET(state->analyzed, index);
      state->cache[index] = volcanic_analyze_address_alu(state, value, depth);
   }
   return state->cache[index];
}

static nir_def *volcanic_affine_initial(struct volcanic_address_iv *state,
                                         struct volcanic_affine expr)
{
   if (state->origin == state->initial || !expr.slope)
      return expr.base;

   util_dynarray_foreach (state->recurrences, struct volcanic_address_recurrence, rec) {
      if (rec->iv == state->initial && rec->base == expr.base &&
          rec->slope == expr.slope && rec->bits == expr.bits && !rec->step_only)
         return rec->value;
   }

   /* Later tail loops may start at the previous loop's final IV. Rebase
    * expressions that did not already have a recurrence in that loop.
    */
   state->b.cursor = nir_after_block_before_jump(state->preheader);
   nir_def *delta = nir_iadd(&state->b, state->initial, nir_ineg(&state->b, state->origin));
   nir_def *offset = nir_imul_imm(&state->b, delta, expr.slope);
   return expr.base ? nir_iadd(&state->b, expr.base, offset) : offset;
}

static nir_def *volcanic_address_recurrence(struct volcanic_address_iv *state,
                                            struct volcanic_affine expr)
{
   util_dynarray_foreach (state->recurrences, struct volcanic_address_recurrence, rec) {
      if (rec->iv == state->iv && rec->base == expr.base && rec->step == expr.step &&
          rec->slope == expr.slope && rec->bits == expr.bits &&
          rec->step_only == expr.step_only)
         return rec->value;
   }

   nir_phi_instr *phi = nir_phi_instr_create(state->b.shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_def *initial = volcanic_affine_initial(state, expr);
   if (!initial) {
      state->b.cursor = nir_after_block_before_jump(state->preheader);
      initial = nir_imm_int(&state->b, 0);
   }
   nir_phi_instr_add_src(phi, state->preheader, initial);
   state->b.cursor = nir_after_block_before_jump(state->latch);
   nir_def *next = nir_iadd_imm(&state->b, &phi->def, expr.step);
   nir_phi_instr_add_src(phi, state->latch, next);
   nir_instr_insert(nir_before_block(state->header), &phi->instr);
   util_dynarray_append(state->recurrences, ((struct volcanic_address_recurrence){
      .iv = state->iv, .origin = state->origin, .base = expr.base, .value = &phi->def,
      .step = expr.step, .slope = expr.slope, .bits = expr.bits,
      .step_only = expr.step_only,
   }));
   return &phi->def;
}

/* Offset = (invariant + index) * scale. Keep the wrapping index
 * intact and precompute the invariant product for a single MAD.
 */
static void volcanic_scale_offset(nir_alu_instr *mul, struct volcanic_address_iv *state)
{
   if (mul->op != nir_op_imul)
      return;
   nir_scalar value = nir_get_scalar(&mul->def, 0);
   nir_scalar index = nir_scalar_chase_alu_src(value, 0);
   nir_scalar scale = nir_scalar_chase_alu_src(value, 1);
   if (nir_scalar_is_const(index))
      SWAP(index, scale);
   if (!nir_scalar_is_const(scale) || !nir_scalar_is_alu(index))
      return;
   nir_op op = nir_scalar_alu_op(index);
   if (op != nir_op_iadd && op != nir_op_imad)
      return;

   nir_scalar a = nir_scalar_chase_alu_src(index, 0);
   nir_scalar b = nir_scalar_chase_alu_src(index, 1);
   nir_scalar x = op == nir_op_imad ? nir_scalar_chase_alu_src(index, 2) : b;
   if (op == nir_op_iadd && nir_block_dominates(nir_def_block(x.def), state->preheader))
      SWAP(a, x);
   if (!nir_block_dominates(nir_def_block(a.def), state->preheader) ||
       (op == nir_op_imad && !nir_block_dominates(nir_def_block(b.def), state->preheader)) ||
       nir_block_dominates(nir_def_block(x.def), state->preheader))
      return;
   /* Only fold a path whose varying input we reduced. */
   if (x.def->index < state->num_defs)
      return;

   state->b.cursor = nir_after_block_before_jump(state->preheader);
   nir_def *base = nir_channel(&state->b, a.def, a.comp);
   if (op == nir_op_imad)
      base = nir_imul(&state->b, base, nir_channel(&state->b, b.def, b.comp));
   base = volcanic_affine_imm_op(state, nir_op_imul, base, nir_scalar_as_uint(scale));
   state->b.cursor = nir_before_instr(&mul->instr);
   nir_def *result = nir_imad(&state->b, nir_channel(&state->b, x.def, x.comp),
                              nir_imm_int(&state->b, nir_scalar_as_uint(scale)), base);
   nir_def_rewrite_uses(&mul->def, result);
}

static void volcanic_reduce_address(struct volcanic_address_iv *state, nir_src *src,
                                     unsigned depth)
{
   nir_def *def = src->ssa;
   if (depth == 24 || def->bit_size != 32 || def->num_components != 1 ||
       def == state->iv || def->index >= state->num_defs ||
       BITSET_TEST(state->rewritten, def->index) ||
       !nir_block_dominates(state->header, nir_def_block(def)))
      return;

   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return;

   BITSET_SET(state->rewritten, def->index);
   state->b.cursor = nir_after_block_before_jump(state->preheader);
   struct volcanic_affine expr = volcanic_analyze_address(state, nir_get_scalar(def, 0), 0);
   if ((expr.bits == 32 || (expr.bits && expr.zero_extend)) && expr.cost &&
       (!expr.step_only || state->origin == state->initial) &&
       (expr.step == 0 || expr.cost > 1 || expr.step != state->seed.step)) {
      nir_def *value = expr.step ? volcanic_address_recurrence(state, expr) :
                                   volcanic_affine_initial(state, expr);
      state->b.cursor = expr.step ? nir_before_instr(instr) :
                                   nir_after_block_before_jump(state->preheader);
      value = volcanic_affine_bias(&state->b, value, expr.bias);
      if (expr.bits < 32)
         value = nir_iand_imm(&state->b, value, u_bit_consecutive(0, expr.bits));
      /* Leave the old instruction in place until all offset uses have
       * been visited. Its SSA index is still used by the analysis cache.
       */
      nir_def_rewrite_uses(def, value);
      state->progress = true;
      return;
   }

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      volcanic_reduce_address(state, &alu->src[i].src, depth + 1);
   volcanic_scale_offset(alu, state);
}

bool pco_nir_opt_volcanic_address_ivs(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance);
      bool changed = false;
      struct set bases;
      struct util_dynarray recurrences;
      nir_instr_set_init(&bases, NULL);
      util_dynarray_init(&recurrences, NULL);
      nir_foreach_block (preheader, impl) {
         nir_loop *loop = nir_block_get_following_loop(preheader);
         if (!loop || !nir_loop_has_back_edge(loop))
            continue;

         nir_block *header = nir_loop_first_block(loop);
         if (nir_block_num_preds(header) != 2)
            continue;

         nir_foreach_phi_safe (phi, header) {
            if (phi->def.bit_size != 32 || phi->def.num_components != 1)
               continue;
            nir_phi_src *entry = NULL, *back = NULL;
            nir_foreach_phi_src (src, phi) {
               if (src->pred == preheader)
                  entry = src;
               else
                  back = src;
            }
            if (!entry || !back || !nir_block_dominates(header, back->pred))
               continue;

            nir_scalar update = nir_get_scalar(back->src.ssa, 0);
            if (!nir_scalar_is_alu(update) || nir_scalar_alu_op(update) != nir_op_iadd)
               continue;
            nir_scalar a = nir_scalar_chase_alu_src(update, 0);
            nir_scalar b = nir_scalar_chase_alu_src(update, 1);
            if (b.def == &phi->def)
               SWAP(a, b);
            if (a.def != &phi->def || !nir_scalar_is_const(b) || !nir_scalar_as_uint(b))
               continue;

            nir_def *origin = entry->src.ssa;
            util_dynarray_foreach (&recurrences, struct volcanic_address_recurrence, rec) {
               if (rec->iv == entry->src.ssa && !rec->step_only) {
                  origin = rec->origin;
                  break;
               }
            }

            nir_index_ssa_defs(impl);
            struct volcanic_address_iv state = {
               .b = nir_builder_create(impl),
               .preheader = preheader, .header = header, .latch = back->pred,
               .iv = &phi->def, .initial = entry->src.ssa, .origin = origin,
               .seed = { .base = origin, .step = nir_scalar_as_uint(b), .slope = 1, .bits = 32 },
               .bases = &bases, .recurrences = &recurrences,
               .num_defs = impl->ssa_alloc,
            };
            if (nir_def_instr(origin)->type == nir_instr_type_load_const &&
                !nir_scalar_as_uint(nir_get_scalar(origin, 0)))
               state.seed.base = NULL;
            state.cache = calloc(state.num_defs, sizeof(*state.cache));
            state.analyzed = calloc(BITSET_WORDS(state.num_defs), sizeof(*state.analyzed));
            state.rewritten = calloc(BITSET_WORDS(state.num_defs), sizeof(*state.rewritten));
            if (state.cache && state.analyzed && state.rewritten) {
               nir_foreach_block_in_cf_node (block, &loop->cf_node) {
                  nir_foreach_instr_safe (instr, block) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic == nir_intrinsic_load_ssbo)
                        volcanic_reduce_address(&state, &intr->src[1], 0);
                     else if (intr->intrinsic == nir_intrinsic_store_ssbo)
                        volcanic_reduce_address(&state, &intr->src[2], 0);
                  }
               }
            }
            free(state.rewritten);
            free(state.analyzed);
            free(state.cache);
            changed |= state.progress;
         }
      }
      util_dynarray_fini(&recurrences);
      nir_instr_set_fini(&bases);
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

struct volcanic_imad {
   nir_scalar a, b;
   nir_alu_instr *mad;
   nir_def *product;
   bool grouped;
};

static bool hoist_volcanic_imad_products(nir_shader *nir, unsigned mask)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_builder b = nir_builder_create(impl);
      bool changed = false;
      nir_foreach_block_reverse (preheader, impl) {
         nir_loop *loop = nir_block_get_following_loop(preheader);
         if (!loop || !nir_loop_has_back_edge(loop))
            continue;

         struct util_dynarray mads;
         util_dynarray_init(&mads, NULL);
         nir_foreach_block_in_cf_node (block, &loop->cf_node) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *mad = nir_instr_as_alu(instr);
               if (mad->op != nir_op_imad || mad->def.bit_size != 32 ||
                   mad->def.num_components != 1)
                  continue;

               nir_scalar s[3];
               for (unsigned i = 0; i < 3; i++)
                  s[i] = nir_scalar_resolved(mad->src[i].src.ssa, mad->src[i].swizzle[0]);
               if (!nir_block_dominates(nir_def_block(s[0].def), preheader) ||
                   !nir_block_dominates(nir_def_block(s[1].def), preheader) ||
                   nir_block_dominates(nir_def_block(s[2].def), preheader))
                  continue;

               util_dynarray_append(&mads, ((struct volcanic_imad){
                  .a = s[0], .b = s[1], .mad = mad,
               }));
            }
         }

         /* Materialize only products shared by multiple MADs. Integer
          * multiplication wraps, so it is safe to execute on loop entry.
          */
         unsigned remaining = mask;
         util_dynarray_foreach (&mads, struct volcanic_imad, entry) {
            if (!entry->grouped && remaining) {
               bool repeated = false;
               util_dynarray_foreach (&mads, struct volcanic_imad, other) {
                  if (other == entry || other->grouped ||
                      !((nir_scalar_equal(entry->a, other->a) &&
                         nir_scalar_equal(entry->b, other->b)) ||
                        (nir_scalar_equal(entry->a, other->b) &&
                         nir_scalar_equal(entry->b, other->a))))
                     continue;

                  if (!entry->product && (remaining & 1)) {
                     b.cursor = nir_after_block_before_jump(preheader);
                     entry->product = nir_imul(&b, nir_channel(&b, entry->a.def, entry->a.comp),
                                                  nir_channel(&b, entry->b.def, entry->b.comp));
                  }
                  repeated = other->grouped = true;
                  other->product = entry->product;
               }
               if (repeated)
                  remaining >>= 1;
               entry->grouped = true;
            }
            if (!entry->product)
               continue;
            b.cursor = nir_before_instr(&entry->mad->instr);
            nir_def *addend = nir_ssa_for_alu_src(&b, entry->mad, 2);
            nir_def_replace(&entry->mad->def, nir_iadd(&b, entry->product, addend));
            changed = true;
         }
         util_dynarray_fini(&mads);
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* Move epilogue-only definitions from the loop preheader to its exit.
 * Walking backward lets dependent instructions move before their inputs.
 */
static bool sink_volcanic_post_loop_defs(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance);
      bool changed = false;
      nir_foreach_block_reverse (block, impl) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         if (!next || next->type != nir_cf_node_loop)
            continue;

         nir_block *exit = nir_cf_node_as_block(nir_cf_node_next(next));
         bool barrier = false;
         for (nir_block *body = nir_block_cf_tree_next(block);
              body != exit && !barrier; body = nir_block_cf_tree_next(body)) {
            nir_foreach_instr (instr, body) {
               if (volcanic_is_barrier(instr)) {
                  barrier = true;
                  break;
               }
            }
         }
         if (barrier)
            continue;

         nir_foreach_instr_reverse_safe (instr, block) {
            if (volcanic_is_barrier(instr))
               break;
            if (!volcanic_epilogue_def(instr))
               continue;

            nir_def *def = nir_instr_def(instr);
            bool epilogue = !nir_def_is_unused(def);
            nir_foreach_use_including_if (use, def) {
               if (!nir_block_dominates(exit, nir_src_get_block(use))) {
                  epilogue = false;
                  break;
               }
            }
            if (epilogue)
               changed |= nir_instr_move(nir_after_phis(exit), instr);
         }
      }
      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool volcanic_shared_slot_intrinsic(nir_scalar slot, bool multislot_slot_cs)
{
   if (!multislot_slot_cs)
      return volcanic_scalar_intrinsic(slot, nir_intrinsic_load_slot_num_pco);
   if (!volcanic_scalar_intrinsic(slot, nir_intrinsic_load_coeff_pco))
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(slot.def));
   return nir_src_is_const(intr->src[0]) &&
          nir_src_as_uint(intr->src[0]) == PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG;
}

static nir_def *volcanic_shared_base_group(nir_alu_instr *mul,
                                         unsigned shared_size,
                                         bool multislot_slot_cs)
{
   if (mul->def.num_components != 1 || mul->def.bit_size != 32)
      return NULL;

   nir_scalar group;
   if (mul->op == nir_op_imul) {
      unsigned c = nir_src_is_const(mul->src[0].src) ? 0 : 1;
      uint64_t stride;
      if (!nir_alu_src_comp_get_uint(mul->src[c], 0, &stride) || stride != shared_size)
         return NULL;
      group = nir_scalar_chase_alu_src(nir_get_scalar(&mul->def, 0), 1 - c);
   } else if (mul->op == nir_op_ishl &&
              util_is_power_of_two_nonzero(shared_size)) {
      uint64_t shift;
      if (!nir_alu_src_comp_get_uint(mul->src[1], 0, &shift) ||
          shift != util_logbase2(shared_size))
         return NULL;
      group = nir_scalar_chase_alu_src(nir_get_scalar(&mul->def, 0), 0);
   } else {
      return NULL;
   }

   if (!nir_scalar_is_alu(group) || nir_scalar_alu_op(group) != nir_op_iadd)
      return NULL;
   nir_scalar cluster = nir_scalar_chase_alu_src(group, 0);
   nir_scalar slot = nir_scalar_chase_alu_src(group, 1);
   if (volcanic_shared_slot_intrinsic(cluster, multislot_slot_cs))
      SWAP(cluster, slot);
   if (!volcanic_shared_slot_intrinsic(slot, multislot_slot_cs) ||
       !nir_scalar_is_alu(cluster) || nir_scalar_alu_op(cluster) != nir_op_ishl)
      return NULL;
   nir_scalar shift = nir_scalar_chase_alu_src(cluster, 1);
   if (!nir_scalar_is_const(shift) || nir_scalar_as_uint(shift) != 7 ||
       !volcanic_scalar_intrinsic(nir_scalar_chase_alu_src(cluster, 0),
                                  nir_intrinsic_load_cluster_num_pco))
      return NULL;
   return group.def;
}

static nir_intrinsic_instr *
find_volcanic_multislot_prologue_barrier(nir_function_impl *impl)
{
   bool saw_slot_store = false;
   nir_foreach_block(block, impl) {
      bool top_level = block->cf_node.parent == &impl->cf_node;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_coeff_pco &&
             nir_src_is_const(intr->src[1]) &&
             nir_src_as_uint(intr->src[1]) == PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG) {
            saw_slot_store = true;
            continue;
         }
         if (top_level && saw_slot_store &&
             intr->intrinsic == nir_intrinsic_mutex_pco &&
             nir_intrinsic_mutex_id_pco(intr) == PCO_MUTEX_ID_BARRIER &&
             nir_intrinsic_mutex_op_pco(intr) == PCO_MUTEX_OP_RELEASE_WAKEUP)
            return intr;
      }
   }
   return NULL;
}

/* Keep the workgroup term live across the loops without hoisting unrelated
 * tile displacements and their constants into the same live range.
 */
static bool hoist_volcanic_shared_base(nir_shader *nir, bool multislot_slot_cs,
                                       unsigned shared_stride)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_instr_index);

      nir_intrinsic_instr *prologue_barrier = NULL;
      nir_builder b;
      nir_block *hoist_block;
      if (multislot_slot_cs) {
         prologue_barrier = find_volcanic_multislot_prologue_barrier(impl);
         if (!prologue_barrier)
            continue;
         b = nir_builder_at(nir_after_instr(&prologue_barrier->instr));
         hoist_block = prologue_barrier->instr.block;
      } else {
         b = nir_builder_at(nir_before_impl(impl));
         hoist_block = nir_start_block(impl);
      }

      bool in_loop = false;
      unsigned match_count = 0;
      nir_foreach_block(block, impl) {
         if (!nir_block_dominates(hoist_block, block))
            continue;
         const nir_cf_node *parent = block->cf_node.parent;
         while (parent && parent->type == nir_cf_node_if)
            parent = parent->parent;
         bool block_in_loop = parent && parent->type == nir_cf_node_loop;
         nir_foreach_instr(instr, block) {
            if (prologue_barrier && block == hoist_block &&
                instr->index <= prologue_barrier->instr.index)
               continue;
            if (instr->type == nir_instr_type_alu &&
                volcanic_shared_base_group(nir_instr_as_alu(instr), shared_stride,
                                           multislot_slot_cs)) {
               in_loop |= block_in_loop;
               match_count++;
            }
         }
      }
      if (!in_loop && match_count < 2)
         continue;

      nir_def *cluster = nir_ishl_imm(&b, nir_load_cluster_num_pco(&b), 7);
      nir_def *slot = multislot_slot_cs
         ? nir_load_coeff_pco(&b, 1, nir_imm_int(&b, PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG))
         : nir_load_slot_num_pco(&b);
      nir_def *group = nir_iadd(&b, cluster, slot);
      nir_def *base = util_is_power_of_two_nonzero(shared_stride)
         ? nir_ishl_imm(&b, group, util_logbase2(shared_stride))
         : nir_imul_imm(&b, group, shared_stride);
      nir_foreach_block(block, impl) {
         if (!nir_block_dominates(hoist_block, block))
            continue;
         nir_foreach_instr_safe(instr, block) {
            if (prologue_barrier && block == hoist_block &&
                instr->index <= prologue_barrier->instr.index)
               continue;
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            nir_def *old_group =
               &alu->def == base ? NULL
                                 : volcanic_shared_base_group(alu, shared_stride,
                                                              multislot_slot_cs);
            if (!old_group)
               continue;
            nir_def_replace(&alu->def, base);
            if (nir_def_is_unused(old_group)) {
               nir_alu_instr *g_alu = nir_instr_as_alu(nir_def_instr(old_group));
               nir_def *s0 = g_alu->src[0].src.ssa;
               nir_def *s1 = g_alu->src[1].src.ssa;
               nir_instr_remove(&g_alu->instr);
               nir_def *dead[] = { s0, s1 };
               for (unsigned d = 0; d < 2; ++d) {
                  if (!nir_def_is_unused(dead[d]))
                     continue;
                  nir_instr *di = nir_def_instr(dead[d]);
                  if (di->type == nir_instr_type_alu) {
                     nir_alu_instr *ca = nir_instr_as_alu(di);
                     nir_def *c0 = ca->src[0].src.ssa;
                     nir_instr_remove(di);
                     if (nir_def_is_unused(c0))
                        nir_instr_remove(nir_def_instr(c0));
                  } else if (di->type == nir_instr_type_intrinsic) {
                     nir_instr_remove(di);
                  }
               }
            }
         }
      }
      progress |= nir_progress(true, impl, nir_metadata_control_flow);
   }
   if (progress)
      nir_opt_dce(nir);
   return progress;
}

/**
 * \brief Runs post-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
bool pco_lower_vertex_inputs(nir_shader *nir, pco_data *data)
{
   bool progress = false;
   NIR_PASS(progress, nir, pco_nir_pvi, &data->vs);
   return progress;
}

static bool
sink_volcanic_phi_edge_f2f16(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance);
      bool changed = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_f2f16 &&
                alu->op != nir_op_f2f16_rtne &&
                alu->op != nir_op_f2f16_rtz)
               continue;
            if (alu->def.num_components != 1U ||
                !list_is_singular(&alu->def.uses) ||
                list_is_singular(&alu->src[0].src.ssa->uses))
               continue;

            nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
            if (nir_src_is_if(use))
               continue;
            nir_instr *user = nir_src_use_instr(use);
            if (user->type != nir_instr_type_phi)
               continue;

            nir_block *pred = NULL;
            unsigned matches = 0U;
            nir_foreach_phi_src(psrc, nir_instr_as_phi(user)) {
               if (psrc->src.ssa == &alu->def) {
                  pred = psrc->pred;
                  matches++;
               }
            }
            if (matches != 1U || !pred || pred == block ||
                !nir_block_dominates(block, pred))
               continue;

            nir_instr_move(nir_after_block_before_jump(pred), instr);
            changed = true;
         }
      }

      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}

/* All components of a vector are live until the last use of any of them. Only
 * split it if that is a while after the first use, as it takes more packets.
 */
static bool input_has_distant_uses(const nir_intrinsic_instr *intr,
                                   UNUSED const void *data)
{
   const nir_block *block = NULL;
   unsigned first = UINT_MAX;
   unsigned last = 0;

   nir_foreach_use_including_if (use, &intr->def) {
      if (nir_src_is_if(use))
         return true;

      const nir_instr *user = nir_src_use_instr(use);
      if (user->type == nir_instr_type_phi || (block && user->block != block))
         return true;

      block = user->block;
      first = MIN2(first, user->index);
      last = MAX2(last, user->index);
   }

   return last > first + 32;
}

struct volcanic_licm {
   nir_function_impl *impl;
   nir_block *pre;
   nir_block *exit;
   unsigned *set; /* Union-find parent + 1 per def; zero if it has to stay. */
   int *net; /* Per set: values that become live around the loop. */
   unsigned *ops; /* Per set: instructions that are not free modifiers. */
   uint8_t *size; /* Registers per def. */
   BITSET_WORD *live; /* Scratch; also operands known to die in the preheader. */
   unsigned num_live;
};

static bool volcanic_licm_in_loop(const struct volcanic_licm *licm, const nir_def *def)
{
   unsigned index = nir_def_block(def)->index;
   return index > licm->pre->index && index < licm->exit->index;
}

static unsigned volcanic_licm_find(const struct volcanic_licm *licm, unsigned i)
{
   while (licm->set[i] != i + 1U)
      i = licm->set[i] - 1U;
   return i;
}

static nir_alu_instr *volcanic_licm_candidate(const struct volcanic_licm *licm,
                                              nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return NULL;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return licm->set[alu->def.index] ? alu : NULL;
}

/* The operand dies in the preheader if only this set reads it. Inputs,
 * uniforms and comparisons may not be in a temp to begin with.
 */
static bool volcanic_licm_frees(const struct volcanic_licm *licm, nir_def *def,
                                unsigned set)
{
   if (nir_def_instr(def)->type != nir_instr_type_alu || def->bit_size == 1)
      return false;

   nir_foreach_use_including_if (use, def) {
      nir_alu_instr *user =
         nir_src_is_if(use) ? NULL
                            : volcanic_licm_candidate(licm, nir_src_use_instr(use));
      if (!user || volcanic_licm_find(licm, user->def.index) != set)
         return false;
   }
   return true;
}

static bool volcanic_licm_def_size(nir_def *def, void *data)
{
   struct volcanic_licm *licm = data;
   nir_instr_type type = nir_def_instr(def)->type;
   licm->size[def->index] =
      type == nir_instr_type_load_const || type == nir_instr_type_undef
         ? 0U
         : def->num_components;
   return true;
}

static bool volcanic_licm_def(nir_def *def, void *data)
{
   struct volcanic_licm *licm = data;
   if (BITSET_TEST(licm->live, def->index)) {
      BITSET_CLEAR(licm->live, def->index);
      licm->num_live -= licm->size[def->index];
   }
   return true;
}

static bool volcanic_licm_use(nir_src *src, void *data)
{
   struct volcanic_licm *licm = data;
   if (!BITSET_TEST(licm->live, src->ssa->index)) {
      BITSET_SET(licm->live, src->ssa->index);
      licm->num_live += licm->size[src->ssa->index];
   }
   return true;
}

/* How many more values can be live in the loop before it needs more
 * registers than the rest of the shader does.
 */
static int volcanic_licm_headroom(struct volcanic_licm *licm)
{
   nir_function_impl *impl = licm->impl;
   unsigned peak = 0U;
   unsigned loop_peak = 0U;

   nir_metadata_require(impl, nir_metadata_live_defs);
   nir_foreach_block (block, impl) {
      memset(licm->live, 0, BITSET_BYTES(impl->ssa_alloc));
      licm->num_live = 0U;
      U_SPARSE_BITSET_FOREACH_SET (&block->live_out, i) {
         BITSET_SET(licm->live, i);
         licm->num_live += licm->size[i];
      }
      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         volcanic_licm_use(&nif->condition, licm);

      unsigned block_peak = licm->num_live;
      nir_foreach_instr_reverse (instr, block) {
         if (instr->type == nir_instr_type_phi)
            break;
         nir_foreach_def(instr, volcanic_licm_def, licm);
         nir_foreach_src(instr, volcanic_licm_use, licm);
         block_peak = MAX2(block_peak, licm->num_live);
      }

      peak = MAX2(peak, block_peak);
      if (block->index > licm->pre->index && block->index < licm->exit->index)
         loop_peak = MAX2(loop_peak, block_peak);
   }
   return (int)peak - (int)loop_peak;
}

static bool volcanic_licm_loop(struct volcanic_licm *licm, nir_loop *loop)
{
   if (!nir_loop_has_back_edge(loop))
      return false;

   unsigned num_defs = licm->impl->ssa_alloc;
   licm->pre = nir_loop_predecessor_block(loop);
   licm->exit = nir_loop_successor_block(loop);
   memset(licm->set, 0, num_defs * sizeof(*licm->set));
   memset(licm->net, 0, num_defs * sizeof(*licm->net));
   memset(licm->ops, 0, num_defs * sizeof(*licm->ops));
   memset(licm->live, 0, BITSET_BYTES(num_defs));

   /* Group invariant instructions that feed each other. */
   bool found = false;
   nir_foreach_block_in_cf_node (block, &loop->cf_node) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
         bool invariant = true;
         for (unsigned i = 0; i < num_srcs && invariant; i++) {
            nir_def *src = alu->src[i].src.ssa;
            invariant = !volcanic_licm_in_loop(licm, src) || licm->set[src->index] ||
                        nir_src_is_const(alu->src[i].src);
         }
         if (!invariant)
            continue;

         unsigned set = alu->def.index;
         licm->set[set] = set + 1U;
         for (unsigned i = 0; i < num_srcs; i++) {
            nir_def *src = alu->src[i].src.ssa;
            if (licm->set[src->index])
               licm->set[volcanic_licm_find(licm, src->index)] = set + 1U;
         }
         found = true;
      }
   }
   if (!found)
      return false;

   /* Each result still read in the loop takes a register for all of it,
    * each operand read nowhere else gives one back.
    */
   nir_foreach_block_in_cf_node (block, &loop->cf_node) {
      nir_foreach_instr (instr, block) {
         nir_alu_instr *alu = volcanic_licm_candidate(licm, instr);
         if (!alu)
            continue;
         unsigned set = volcanic_licm_find(licm, alu->def.index);
         licm->ops[set] += alu->op != nir_op_mov && alu->op != nir_op_fneg &&
                           alu->op != nir_op_fabs;

         nir_foreach_use_including_if (use, &alu->def) {
            if (nir_src_is_if(use) ||
                !volcanic_licm_candidate(licm, nir_src_use_instr(use))) {
               licm->net[set] += alu->def.num_components;
               break;
            }
         }

         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            nir_def *src = alu->src[i].src.ssa;
            if (nir_src_is_const(alu->src[i].src) || volcanic_licm_in_loop(licm, src) ||
                BITSET_TEST(licm->live, src->index) ||
                !volcanic_licm_frees(licm, src, set))
               continue;
            BITSET_SET(licm->live, src->index);
            licm->net[set] -= util_bitcount(nir_def_components_read(src));
         }
      }
   }

   /* Sets that add live values have to fit in the headroom. */
   int headroom = volcanic_licm_headroom(licm);
   for (unsigned i = 0; i < num_defs; i++) {
      if (licm->set[i] != i + 1U || !licm->ops[i] || licm->net[i] <= 0)
         continue;
      if (licm->net[i] > headroom)
         licm->ops[i] = 0U;
      else
         headroom -= licm->net[i];
   }

   bool progress = false;
   nir_foreach_block_in_cf_node (block, &loop->cf_node) {
      nir_foreach_instr_safe (instr, block) {
         nir_alu_instr *alu = volcanic_licm_candidate(licm, instr);
         if (!alu || !licm->ops[volcanic_licm_find(licm, alu->def.index)])
            continue;

         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            nir_def *src = alu->src[i].src.ssa;
            if (nir_src_is_const(alu->src[i].src) && volcanic_licm_in_loop(licm, src))
               nir_instr_move(nir_after_block(licm->pre), nir_def_instr(src));
         }
         nir_instr_move(nir_after_block(licm->pre), instr);
         progress = true;
      }
   }
   return nir_progress(progress, licm->impl, nir_metadata_control_flow);
}

static bool volcanic_licm_cf_list(struct volcanic_licm *licm, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= volcanic_licm_cf_list(licm, &nif->then_list);
         progress |= volcanic_licm_cf_list(licm, &nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= volcanic_licm_cf_list(licm, &loop->body);
         progress |= volcanic_licm_loop(licm, loop);
      }
   }
   return progress;
}

/* Hoist loop-invariant arithmetic, also out of conditional blocks, as long as
 * the loop does not end up needing more registers than the rest of the shader.
 */
bool pco_nir_opt_volcanic_licm(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_block_index);
      unsigned num_defs = impl->ssa_alloc;
      struct volcanic_licm licm = {
         .impl = impl,
         .set = malloc(num_defs * sizeof(*licm.set)),
         .net = malloc(num_defs * sizeof(*licm.net)),
         .ops = malloc(num_defs * sizeof(*licm.ops)),
         .size = malloc(num_defs),
         .live = malloc(BITSET_BYTES(num_defs)),
      };
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block)
            nir_foreach_def(instr, volcanic_licm_def_size, &licm);
      }
      progress |= volcanic_licm_cf_list(&licm, &impl->body);
      free(licm.set);
      free(licm.net);
      free(licm.ops);
      free(licm.size);
      free(licm.live);
   }
   return progress;
}

/* Coordinate arithmetic which can move down to the sample using it. */
static nir_alu_instr *sinkable_coord(nir_def *def, nir_instr *use)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu || !list_is_singular(&def->uses))
      return NULL;

   nir_cf_node *parent = use->block->cf_node.parent;
   if (instr->block != use->block &&
       (parent->type != nir_cf_node_if ||
        instr->block != nir_cf_node_cf_tree_prev(parent)))
      return NULL;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return nir_op_is_vec_or_mov(alu->op) || alu->op == nir_op_fadd ||
                alu->op == nir_op_fmul || alu->op == nir_op_ffma
             ? alu
             : NULL;
}

/* The number of values which would live longer if \p def was computed at
 * \p use: those which nothing else needs.
 */
static unsigned sink_cost(nir_def *def, nir_instr *use, unsigned depth)
{
   nir_alu_instr *alu = depth ? sinkable_coord(def, use) : NULL;
   if (!alu)
      return nir_def_instr(def)->type != nir_instr_type_load_const &&
             list_is_singular(&def->uses);

   unsigned cost = 0U;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      cost += sink_cost(alu->src[i].src.ssa, use, depth - 1);
   return cost;
}

/* Keep single-use coordinate arithmetic next to the sample. Otherwise
 * each live pair can pin the sample's entire address tuple during RA.
 */
static bool sink_sample_src(nir_def *def, nir_instr *use, unsigned depth)
{
   nir_alu_instr *alu = depth ? sinkable_coord(def, use) : NULL;
   if (!alu || (!nir_op_is_vec_or_mov(alu->op) &&
                sink_cost(def, use, depth) > def->num_components))
      return false;

   bool progress = nir_instr_move(nir_before_instr(use), &alu->instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      progress |= sink_sample_src(alu->src[i].src.ssa, &alu->instr, depth - 1);
   return progress;
}

static bool sink_sample_coords(UNUSED nir_builder *b, nir_intrinsic_instr *intr,
                               UNUSED void *data)
{
   return intr->intrinsic == nir_intrinsic_smp_pco &&
          sink_sample_src(intr->src[0].ssa, &intr->instr, 4);
}

static bool pco_blk_instr_blocks_load_hoist(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_call:
      return true;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_ssbo_block_pco:
      case nir_intrinsic_load_ssbo_bounded_pco:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_get_ubo_size:
      case nir_intrinsic_get_ssbo_size:
      case nir_intrinsic_load_input:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_barycentric_centroid:
      case nir_intrinsic_load_barycentric_sample:
      case nir_intrinsic_load_barycentric_at_offset:
      case nir_intrinsic_load_barycentric_at_sample:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_front_face:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_vulkan_descriptor:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_instance_id:
      case nir_intrinsic_load_vertex_id:
      case nir_intrinsic_load_sample_id:
      case nir_intrinsic_load_sample_pos:
      case nir_intrinsic_load_sample_mask_in:
      case nir_intrinsic_load_helper_invocation:
      case nir_intrinsic_load_layer_id:
      case nir_intrinsic_load_primitive_id:
      case nir_intrinsic_is_helper_invocation:
         return false;
      default:
         return true;
      }
   }
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_tex:
   case nir_instr_type_phi:
      return false;
   default:
      return true;
   }
}

static bool pco_is_hoistable_pco_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_ssbo_block_pco &&
       intr->intrinsic != nir_intrinsic_load_ssbo_bounded_pco)
      return false;
   const unsigned access = nir_intrinsic_access(intr);
   if (access & (ACCESS_COHERENT | ACCESS_VOLATILE))
      return false;
   return true;
}

static bool pco_load_srcs_match_for_hoist(const nir_intrinsic_instr *a,
                                          const nir_intrinsic_instr *b,
                                          nir_block *prev_blk)
{
   if (a->intrinsic != b->intrinsic ||
       a->def.num_components != b->def.num_components ||
       a->def.bit_size != b->def.bit_size ||
       nir_intrinsic_access(a) != nir_intrinsic_access(b))
      return false;
   const unsigned n = nir_intrinsic_infos[a->intrinsic].num_srcs;
   for (unsigned i = 0; i < n; i++) {
      const nir_def *sa = a->src[i].ssa;
      const nir_def *sb = b->src[i].ssa;
      if (sa->bit_size != sb->bit_size ||
          sa->num_components != sb->num_components)
         return false;
      const nir_instr *ia = nir_def_instr(sa);
      const nir_instr *ib = nir_def_instr(sb);
      if (ia->type == nir_instr_type_load_const &&
          ib->type == nir_instr_type_load_const) {
         const nir_load_const_instr *ca = nir_instr_as_load_const(ia);
         const nir_load_const_instr *cb = nir_instr_as_load_const(ib);
         if (memcmp(ca->value, cb->value,
                    sa->num_components * sizeof(nir_const_value)) != 0)
            return false;
      } else if (sa == sb && nir_block_dominates(ia->block, prev_blk)) {
         continue;
      } else {
         return false;
      }
   }
   return true;
}

static bool pco_hoist_if_else_loads_list(nir_shader *nir, struct exec_list *cf_list)
{
   bool progress = false;
   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= pco_hoist_if_else_loads_list(nir, &loop->body);
         if (nir_loop_has_continue_construct(loop))
            progress |= pco_hoist_if_else_loads_list(nir, &loop->continue_list);
         continue;
      }
      if (node->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(node);
      progress |= pco_hoist_if_else_loads_list(nir, &nif->then_list);
      progress |= pco_hoist_if_else_loads_list(nir, &nif->else_list);

      nir_cf_node *prev = nir_cf_node_prev(node);
      if (!prev || prev->type != nir_cf_node_block)
         continue;
      nir_block *prev_blk = nir_cf_node_as_block(prev);
      nir_block *then_blk = nir_if_first_then_block(nif);
      nir_block *else_blk = nir_if_first_else_block(nif);

      /* Collect prefix hoistable loads in else_blk before any barrier/store. */
      nir_intrinsic_instr *else_loads[32];
      unsigned n_else = 0;
      nir_foreach_instr (instr, else_blk) {
         if (pco_blk_instr_blocks_load_hoist(instr))
            break;
         if (pco_is_hoistable_pco_load(instr) && n_else < ARRAY_SIZE(else_loads))
            else_loads[n_else++] = nir_instr_as_intrinsic(instr);
      }
      if (!n_else)
         continue;

      nir_foreach_instr_safe (instr, then_blk) {
         if (pco_blk_instr_blocks_load_hoist(instr))
            break;
         if (!pco_is_hoistable_pco_load(instr))
            continue;
         nir_intrinsic_instr *ti = nir_instr_as_intrinsic(instr);
         for (unsigned e = 0; e < n_else; e++) {
            nir_intrinsic_instr *ei = else_loads[e];
            if (!ei || !pco_load_srcs_match_for_hoist(ti, ei, prev_blk))
               continue;
            const unsigned n = nir_intrinsic_infos[ti->intrinsic].num_srcs;
            nir_instr_move(nir_before_cf_node(node), &ti->instr);
            for (unsigned i = 0; i < n; i++) {
               nir_instr *si = nir_def_instr(ti->src[i].ssa);
               if (si->type == nir_instr_type_load_const) {
                  nir_instr *clone = nir_instr_clone(nir, si);
                  nir_instr_insert_before(&ti->instr, clone);
                  nir_src_rewrite(&ti->src[i], nir_instr_def(clone));
               }
            }
            nir_def_replace(&ei->def, &ti->def);
            else_loads[e] = NULL;
            progress = true;
            break;
         }
      }
   }
   return progress;
}

static bool
pco_nir_fold_orshl_cb(nir_builder *b, nir_alu_instr *alu, UNUSED void *cb_data)
{
   if (alu->op != nir_op_ishl || alu->def.bit_size != 32U ||
       alu->def.num_components != 1U || !nir_src_is_const(alu->src[1].src))
      return false;

   const unsigned c2 =
      nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) & 31U;
   if (!c2)
      return false;

   nir_def *src0 = alu->src[0].src.ssa;
   if (src0->num_components != 1U || !nir_def_is_alu(src0))
      return false;

   nir_alu_instr *ora = nir_def_as_alu(src0);
   if (ora->op != nir_op_ior)
      return false;

   for (unsigned i = 0; i < 2U; i++) {
      if (!nir_src_is_const(ora->src[1 - i].src))
         continue;
      const uint32_t k =
         nir_src_comp_as_uint(ora->src[1 - i].src, ora->src[1 - i].swizzle[0]);
      nir_def *sh_def = ora->src[i].src.ssa;
      if (sh_def->num_components != 1U || !nir_def_is_alu(sh_def))
         continue;
      nir_alu_instr *sh = nir_def_as_alu(sh_def);
      if (sh->op != nir_op_ishl || !nir_src_is_const(sh->src[1].src))
         continue;
      const unsigned c1 =
         nir_src_comp_as_uint(sh->src[1].src, sh->src[1].swizzle[0]) & 31U;
      if (!c1 || c1 + c2 >= 32U || (k & ~((1U << c1) - 1U)) != 0U)
         continue;

      b->cursor = nir_before_instr(&alu->instr);
      nir_def *x = nir_channel(b, sh->src[0].src.ssa, sh->src[0].swizzle[0]);
      nir_def *res = nir_iadd_imm(b, nir_ishl_imm(b, x, c1 + c2), k << c2);
      nir_def_replace(&alu->def, res);
      return true;
   }
   return false;
}

static bool
pco_nir_fold_orshl(nir_shader *nir)
{
   return nir_shader_alu_pass(nir, pco_nir_fold_orshl_cb,
                              nir_metadata_control_flow, NULL);
}

static bool
pco_nir_fold_bool_roundtrip_cb(nir_builder *b, nir_alu_instr *alu, void *cb_data)
{
   const bool same_block_only = *(const bool *)cb_data;
   if ((alu->op != nir_op_ine && alu->op != nir_op_ieq) ||
       alu->def.num_components != 1U)
      return false;

   nir_def *x = NULL;
   for (unsigned i = 0; i < 2U; i++) {
      if (nir_src_is_const(alu->src[1 - i].src) &&
          nir_src_comp_as_uint(alu->src[1 - i].src,
                               alu->src[1 - i].swizzle[0]) == 0U &&
          alu->src[i].swizzle[0] == 0U) {
         x = alu->src[i].src.ssa;
         break;
      }
   }
   if (!x || x->num_components != 1U || !nir_def_is_alu(x))
      return false;

   nir_alu_instr *xa = nir_def_as_alu(x);
   if (xa->op == nir_op_ineg) {
      if (xa->src[0].swizzle[0] != 0U || xa->src[0].src.ssa->num_components != 1U ||
          !nir_def_is_alu(xa->src[0].src.ssa))
         return false;
      xa = nir_def_as_alu(xa->src[0].src.ssa);
   }
   if (xa->op != nir_op_b2i32)
      return false;

   nir_def *orig_def = xa->src[0].src.ssa;
   if (orig_def->bit_size != alu->def.bit_size)
      return false;
   if (same_block_only && nir_def_instr(orig_def)->block != alu->instr.block)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *orig = nir_channel(b, orig_def, xa->src[0].swizzle[0]);
   nir_def *res = alu->op == nir_op_ine ? orig : nir_inot(b, orig);
   nir_def_replace(&alu->def, res);
   return true;
}

static bool
pco_nir_fold_bool_roundtrip(nir_shader *nir, bool same_block_only)
{
   return nir_shader_alu_pass(nir, pco_nir_fold_bool_roundtrip_cb,
                              nir_metadata_control_flow, &same_block_only);
}

bool pco_nir_hoist_if_else_ubo_loads(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance);
      progress |= nir_progress(pco_hoist_if_else_loads_list(nir, &impl->body),
                               impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool
cs_is_gap_remat_alu(nir_op op)
{
   switch (op) {
   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_inot:
   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_f2i32:
   case nir_op_f2u32:
   case nir_op_f2f16:
   case nir_op_f2f32:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
      return true;
   default:
      return false;
   }
}

static nir_loop *
cs_enclosing_loop(nir_block *blk)
{
   for (nir_cf_node *n = blk->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(n);
   }
   return NULL;
}

/* Split long-lived pure scalar ALU instructions across high-pressure regions
 * in compute shaders by rematerializing them right before distant uses
 * whenever every non-constant source SSA is already live at those uses (zero
 * extra register pins, zero memory/barrier side effects).
 */
bool
pco_nir_remat_cs_alu_gaps(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_live_defs |
                                 nir_metadata_dominance |
                                 nir_metadata_instr_index |
                                 nir_metadata_block_index);
      const unsigned orig_defs = impl->ssa_alloc;
      if (!orig_defs)
         continue;

      /* Pre-collect candidates so inserting clones never triggers revisits. */
      struct util_dynarray cands = UTIL_DYNARRAY_INIT;
      nir_foreach_block (blk, impl) {
         nir_foreach_instr (instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.num_components != 1U ||
                !cs_is_gap_remat_alu(alu->op))
               continue;
            if (alu->def.bit_size != 32U && alu->def.bit_size != 16U &&
                alu->def.bit_size != 1U)
               continue;
            const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
            bool ok_srcs = (nsrc >= 1U && nsrc <= 2U);
            bool any_nonconst = false;
            for (unsigned k = 0; k < nsrc && ok_srcs; k++) {
               nir_def *sk = alu->src[k].src.ssa;
               if (sk->num_components != 1U ||
                   (sk->bit_size != 32U && sk->bit_size != 16U &&
                    sk->bit_size != 1U)) {
                  ok_srcs = false;
                  break;
               }
               nir_instr *sik = nir_def_instr(sk);
               if (sik->type != nir_instr_type_load_const &&
                   sik->type != nir_instr_type_undef)
                  any_nonconst = true;
            }
            if (!ok_srcs || !any_nonconst)
               continue;
            util_dynarray_append_typed(&cands, nir_alu_instr *, alu);
         }
      }

      bool impl_prog = false;
      util_dynarray_foreach (&cands, nir_alu_instr *, p_alu) {
         nir_alu_instr *alu = *p_alu;
         nir_instr *instr = &alu->instr;
         nir_block *blk = instr->block;
         nir_loop *def_loop = cs_enclosing_loop(blk);
         const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
         unsigned max_ok_ip = UINT_MAX;
         bool bad_src = false;
         for (unsigned k = 0; k < nsrc; k++) {
            nir_def *sk = alu->src[k].src.ssa;
            nir_instr *sik = nir_def_instr(sk);
            if (sik->type == nir_instr_type_load_const ||
                sik->type == nir_instr_type_undef)
               continue;
            if (sk->index >= orig_defs) {
               bad_src = true;
               break;
            }
            if (!u_sparse_bitset_test(&blk->live_out, sk->index)) {
               unsigned last_src_ip = 0U;
               nir_foreach_use_including_if (su, sk) {
                  if (nir_src_is_if(su)) {
                     if (nir_src_get_block(su) == blk)
                        last_src_ip = blk->end_ip;
                     continue;
                  }
                  nir_instr *sui = nir_src_use_instr(su);
                  if (sui == instr)
                     continue;
                  if (sui->block == blk && sui->index > last_src_ip)
                     last_src_ip = sui->index;
               }
               if (last_src_ip < max_ok_ip)
                  max_ok_ip = last_src_ip;
            }
         }
         if (bad_src)
            continue;

         bool ok = true;
         unsigned late_count = 0U;
         nir_foreach_use_including_if (use, &alu->def) {
            if (nir_src_is_if(use)) {
               ok = false;
               break;
            }
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->type == nir_instr_type_phi) {
               ok = false;
               break;
            }
            if (ui->block == blk) {
               if (ui->index > instr->index + 128U) {
                  if (ui->index > max_ok_ip) {
                     ok = false;
                     break;
                  }
                  late_count++;
               }
            } else {
               if (cs_enclosing_loop(ui->block) != def_loop ||
                   !nir_block_dominates(blk, ui->block)) {
                  ok = false;
                  break;
               }
               for (unsigned k = 0; k < nsrc; k++) {
                  nir_def *sk = alu->src[k].src.ssa;
                  nir_instr *sik = nir_def_instr(sk);
                  if (sik->type == nir_instr_type_load_const ||
                      sik->type == nir_instr_type_undef)
                     continue;
                  if (!u_sparse_bitset_test(&ui->block->live_in, sk->index)) {
                     ok = false;
                     break;
                  }
               }
               if (!ok)
                  break;
               late_count++;
            }
         }
         if (!ok || late_count == 0U || late_count > (nsrc == 1U ? 6U : 2U))
            continue;

         nir_foreach_use_including_if_safe (use, &alu->def) {
            nir_instr *ui = nir_src_use_instr(use);
            bool distant = (ui->block != blk) || (ui->index > instr->index + 128U);
            if (!distant)
               continue;
            nir_instr *c = nir_instr_clone(nir, instr);
            nir_instr_insert(nir_before_instr(ui), c);
            nir_src_rewrite(use, nir_instr_def(c));
         }
         if (nir_def_is_unused(&alu->def))
            nir_instr_remove(instr);
         impl_prog = true;
      }
      util_dynarray_fini(&cands);
      if (impl_prog) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }
   return progress;
}

/* Resolve a source of an ALU in block to the value it has on one of the edges
 * into the block.
 */
static nir_def *phi_edge_value(nir_def *def, const nir_block *block,
                               nir_block *pred)
{
   if (nir_def_block(def) != block || nir_def_is_const(def))
      return def;
   if (!nir_def_is_phi(def))
      return NULL;
   return nir_phi_get_src_from_block(nir_def_as_phi(def), pred)->src.ssa;
}

static bool phi_edge_bool(nir_def *cond, const nir_block *block,
                          nir_block *pred, bool *val)
{
   nir_op op = nir_op_mov;
   uint64_t cmp = 0U;

   if (nir_def_is_alu(cond) && cond->bit_size == 1U) {
      nir_alu_instr *alu = nir_def_as_alu(cond);
      if ((alu->op != nir_op_ine && alu->op != nir_op_ieq) ||
          nir_src_num_components(alu->src[0].src) != 1U ||
          nir_src_num_components(alu->src[1].src) != 1U ||
          !nir_src_is_const(alu->src[1].src))
         return false;
      op = alu->op;
      cmp = nir_src_as_uint(alu->src[1].src);
      cond = alu->src[0].src.ssa;
   }

   if (!nir_def_is_phi(cond) || nir_def_block(cond) != block)
      return false;

   const nir_scalar scalar =
      nir_get_scalar(phi_edge_value(cond, block, pred), 0U);
   if (!nir_scalar_is_const(scalar))
      return false;

   const uint64_t v = nir_scalar_as_uint(scalar);
   *val = op == nir_op_mov ? v != 0U : (op == nir_op_ine) == (v != cmp);
   return true;
}

/* Whether def is, or compares, a phi which is dead without this use. */
static bool phi_only_used_once(nir_def *def, const nir_block *block)
{
   if (!list_is_singular(&def->uses))
      return false;
   if (nir_def_is_alu(def) && def->bit_size == 1U)
      def = nir_def_as_alu(def)->src[0].src.ssa;
   return nir_def_is_phi(def) && nir_def_block(def) == block &&
          list_is_singular(&def->uses);
}

/* A loop with several exits records which one it took and selects its result
 * after the loop:
 *
 *    found = phi(limit: 0, hit: ~0)
 *    index = phi(limit: 0, hit: i)
 *    res = bcsel(found != 0, index, -1)
 *
 * Since every edge fixes the condition, res is just another phi. This drops a
 * copy from each iteration of the loop, where phis are lowered to predicated
 * moves in front of the break.
 */
static bool volcanic_fold_select_of_phis(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl (impl, nir) {
      bool impl_progress = false;

      nir_foreach_block (block, impl) {
         /* Loop headers have edges from blocks which they dominate. */
         if (nir_block_num_preds(block) < 2U ||
             (block->cf_node.parent->type == nir_cf_node_loop &&
              nir_cf_node_is_first(&block->cf_node)))
            continue;

         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *sel = nir_instr_as_alu(instr);
            if (sel->op != nir_op_bcsel || sel->def.num_components != 1U ||
                nir_src_num_components(sel->src[0].src) != 1U ||
                nir_src_num_components(sel->src[1].src) != 1U ||
                nir_src_num_components(sel->src[2].src) != 1U)
               continue;

            /* Every phi is a copy on each edge, so don't add more of them. */
            if (!phi_only_used_once(sel->src[0].src.ssa, block) &&
                !phi_only_used_once(sel->src[1].src.ssa, block) &&
                !phi_only_used_once(sel->src[2].src.ssa, block))
               continue;

            nir_phi_instr *phi = nir_phi_instr_create(nir);
            nir_def_init(&phi->instr, &phi->def, 1U, sel->def.bit_size);
            phi->def.divergent = sel->def.divergent;

            bool ok = true;
            nir_foreach_pred (pred, block) {
               bool cond;
               nir_def *val = NULL;
               ok = ok &&
                    phi_edge_bool(sel->src[0].src.ssa, block, pred, &cond) &&
                    (val = phi_edge_value(sel->src[cond ? 1 : 2].src.ssa,
                                          block, pred));
               if (!ok)
                  break;
               nir_phi_instr_add_src(phi, pred, val);
            }
            if (!ok) {
               nir_instr_free(&phi->instr);
               continue;
            }

            /* Make constants from this block available on its edges. */
            nir_foreach_phi_src (src, phi) {
               if (nir_def_block(src->src.ssa) == block &&
                   nir_def_is_const(src->src.ssa))
                  nir_instr_move(nir_before_impl(impl),
                                 nir_def_instr(src->src.ssa));
            }

            nir_instr_insert_before_block(block, &phi->instr);
            nir_def_replace(&sel->def, &phi->def);
            impl_progress = true;
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool
volcanic_vec_all_uses_are_u8888_pack(const nir_alu_instr *va)
{
   bool any_use = false;
   nir_foreach_use_including_if (u, &va->def) {
      any_use = true;
      if (nir_src_is_if(u))
         return false;
      nir_instr *ui = nir_src_use_instr(u);
      if (ui->type != nir_instr_type_intrinsic)
         return false;
      nir_intrinsic_instr *ii = nir_instr_as_intrinsic(ui);
      if (ii->intrinsic != nir_intrinsic_pack_pco ||
          nir_intrinsic_format(ii) != PIPE_FORMAT_R8G8B8A8_UNORM)
         return false;
   }
   return any_use;
}

static bool
volcanic_alu_const_f32(const nir_alu_src *src, float *f_out)
{
   if (!nir_src_is_const(src->src))
      return false;
   uint32_t u = nir_src_comp_as_uint(src->src, src->swizzle[0]);
   uint32_t mag = u & 0x7fffffffU;
   if ((mag != 0U && mag < 0x00800000U) || mag >= 0x7f800000U || u == 0x80000000U)
      return false;
   float f;
   memcpy(&f, &u, sizeof(f));
   *f_out = f;
   return true;
}

/* Collapse redundant 3-op nested float32 clamps (exact for IEEE-754 including
 * NaN under Volcanic FMOVC semantics, excluding -0.0 constants):
 *   fmin(fmax(fmin(x, a), b), c) -> fmax(fmin(x, c), b)   for b <= c <= a
 *   fmax(fmin(fmax(x, a), b), c) -> fmin(fmax(x, c), b)   for a <= c <= b
 */
static bool
fold_volcanic_nested_clamps_instr(nir_builder *b, nir_instr *instr, void *unused)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *outer = nir_instr_as_alu(instr);
   if ((outer->op != nir_op_fmin && outer->op != nir_op_fmax) ||
       outer->def.num_components != 1 || outer->def.bit_size != 32)
      return false;

   const nir_op mid_op = (outer->op == nir_op_fmin) ? nir_op_fmax : nir_op_fmin;
   const nir_op inner_op = outer->op;

   int oc = -1;
   float c = 0.0f;
   for (unsigned k = 0U; k < 2U; k++) {
      if (volcanic_alu_const_f32(&outer->src[k], &c)) {
         oc = (int)k;
         break;
      }
   }
   if (oc < 0)
      return false;
   nir_alu_src *mid_src = &outer->src[1 - oc];
   if (mid_src->swizzle[0] != 0)
      return false;
   nir_instr *mid_i = nir_def_instr(mid_src->src.ssa);
   if (mid_i->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *mid = nir_instr_as_alu(mid_i);
   if (mid->op != mid_op || mid->def.num_components != 1 ||
       mid->def.bit_size != 32 || !list_is_singular(&mid->def.uses))
      return false;

   int mb = -1;
   float bv = 0.0f;
   for (unsigned k = 0U; k < 2U; k++) {
      if (volcanic_alu_const_f32(&mid->src[k], &bv)) {
         mb = (int)k;
         break;
      }
   }
   if (mb < 0)
      return false;
   nir_alu_src *in_src = &mid->src[1 - mb];
   if (in_src->swizzle[0] != 0)
      return false;
   nir_instr *in_i = nir_def_instr(in_src->src.ssa);
   if (in_i->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *inner = nir_instr_as_alu(in_i);
   if (inner->op != inner_op || inner->def.num_components != 1 ||
       inner->def.bit_size != 32 || !list_is_singular(&inner->def.uses))
      return false;

   int ia = -1;
   float av = 0.0f;
   for (unsigned k = 0U; k < 2U; k++) {
      if (volcanic_alu_const_f32(&inner->src[k], &av)) {
         ia = (int)k;
         break;
      }
   }
   if (ia < 0)
      return false;

   if (outer->op == nir_op_fmin) {
      if (!(bv <= c && c <= av))
         return false;
   } else {
      if (!(av <= c && c <= bv))
         return false;
   }

   unsigned orig_ctrl = outer->fp_math_ctrl | mid->fp_math_ctrl | inner->fp_math_ctrl;
   if (orig_ctrl & (nir_fp_exact | nir_fp_no_transform))
      return false;
   if ((av == 0.0f || bv == 0.0f || c == 0.0f) &&
       ((orig_ctrl & nir_fp_preserve_signed_zero) ||
        oc == 0 || mb == 0 || ia == 0))
      return false;

   nir_alu_src *x = &inner->src[1 - ia];
   unsigned ctrl = orig_ctrl | nir_fp_preserve_nan | nir_fp_preserve_inf;
   b->cursor = nir_before_instr(instr);
   nir_def *xd = nir_channel(b, x->src.ssa, x->swizzle[0]);
   nir_def *cd = nir_imm_float(b, c);
   nir_def *bd = nir_imm_float(b, bv);
   nir_def *t1 = (outer->op == nir_op_fmin) ? nir_fmin(b, xd, cd)
                                            : nir_fmax(b, xd, cd);
   nir_def_as_alu(t1)->fp_math_ctrl = ctrl;
   nir_def *t2 = (outer->op == nir_op_fmin) ? nir_fmax(b, t1, bd)
                                            : nir_fmin(b, t1, bd);
   nir_def_as_alu(t2)->fp_math_ctrl = ctrl;
   nir_def_rewrite_uses(&outer->def, t2);
   nir_instr_remove(instr);
   return true;
}

static bool
fold_volcanic_nested_clamps(nir_shader *nir)
{
   return nir_shader_instructions_pass(nir, fold_volcanic_nested_clamps_instr,
                                       nir_metadata_control_flow, NULL);
}

static bool
fold_volcanic_shift_mask_shift_instr(nir_builder *b, nir_instr *instr, void *unused)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *outer = nir_instr_as_alu(instr);
   if ((outer->op != nir_op_ishl && outer->op != nir_op_ushr) ||
       outer->def.num_components != 1 || outer->def.bit_size != 32 ||
       !nir_src_is_const(outer->src[1].src))
      return false;

   uint32_t d = nir_src_comp_as_uint(outer->src[1].src, outer->src[1].swizzle[0]) & 31U;
   if (d == 0U)
      return false;

   nir_instr *and_i = nir_def_instr(outer->src[0].src.ssa);
   if (and_i->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *and_a = nir_instr_as_alu(and_i);
   if (and_a->op != nir_op_iand || and_a->def.num_components != 1 ||
       and_a->def.bit_size != 32 || !list_is_singular(&and_a->def.uses))
      return false;

   unsigned const_idx;
   if (nir_src_is_const(and_a->src[1].src))
      const_idx = 1U;
   else if (nir_src_is_const(and_a->src[0].src))
      const_idx = 0U;
   else
      return false;

   uint32_t c = nir_src_comp_as_uint(and_a->src[const_idx].src,
                                     and_a->src[const_idx].swizzle[0]);
   nir_alu_src *inner_src = &and_a->src[1U - const_idx];
   nir_instr *inner_i = nir_def_instr(inner_src->src.ssa);
   if (inner_i->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *inner = nir_instr_as_alu(inner_i);
   if ((inner->op != nir_op_ishl && inner->op != nir_op_ushr) ||
       inner->def.num_components != 1 || inner->def.bit_size != 32 ||
       inner->src[0].src.ssa->num_components != 1 ||
       inner->src[0].swizzle[0] != 0 ||
       !nir_src_is_const(inner->src[1].src))
      return false;

   uint32_t sh1 = nir_src_comp_as_uint(inner->src[1].src, inner->src[1].swizzle[0]) & 31U;
   if (sh1 == 0U)
      return false;

   nir_def *a = inner->src[0].src.ssa;
   b->cursor = nir_before_instr(instr);

   uint32_t new_mask = (outer->op == nir_op_ishl) ? (c << d) : (c >> d);
   nir_def *rep = NULL;
   if (new_mask == 0U) {
      rep = nir_imm_int(b, 0);
   } else if (inner->op != outer->op && sh1 == d) {
      rep = nir_iand_imm(b, a, new_mask);
   } else if (new_mask > 0xffU && c <= 0xffU) {
      /* Avoid trading a compact low-byte mask for a wider mask constant. */
      return false;
   } else if (new_mask > 0xffffU && c <= 0xffffU) {
      return false;
   } else if (inner->op != outer->op) {
      if (list_is_singular(&inner->def.uses)) {
         nir_def *shifted;
         if (inner->op == nir_op_ushr) {
            shifted = (sh1 > d) ? nir_ushr_imm(b, a, sh1 - d)
                                : nir_ishl_imm(b, a, d - sh1);
         } else {
            shifted = (d > sh1) ? nir_ushr_imm(b, a, d - sh1)
                                : nir_ishl_imm(b, a, sh1 - d);
         }
         rep = nir_iand_imm(b, shifted, new_mask);
      }
   } else {
      if (sh1 + d >= 32U)
         rep = nir_imm_int(b, 0);
      else if (list_is_singular(&inner->def.uses))
         rep = nir_iand_imm(b,
                            (outer->op == nir_op_ishl)
                               ? nir_ishl_imm(b, a, sh1 + d)
                               : nir_ushr_imm(b, a, sh1 + d),
                            new_mask);
   }
   if (!rep)
      return false;

   nir_def_rewrite_uses(&outer->def, rep);
   nir_instr_remove(instr);
   return true;
}

static bool
fold_volcanic_shift_mask_shift(nir_shader *nir)
{
   return nir_shader_instructions_pass(nir, fold_volcanic_shift_mask_shift_instr,
                                       nir_metadata_control_flow, NULL);
}

static bool
fold_volcanic_fsat_nan_guards(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl (impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (blk, impl) {
         nir_foreach_instr_safe (ins, blk) {
            if (ins->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *ba = nir_instr_as_alu(ins);
            if (ba->op != nir_op_bcsel ||
                ba->def.num_components != 1 ||
                ba->def.bit_size != 32)
               continue;
            nir_instr *fi = nir_def_instr(ba->src[0].src.ssa);
            if (fi->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *ca = nir_instr_as_alu(fi);
            if (ca->op != nir_op_fneu ||
                ca->def.num_components != 1 ||
                ba->src[0].swizzle[0] != 0)
               continue;
            nir_def *ad = ca->src[0].src.ssa;
            unsigned asw = ca->src[0].swizzle[0];
            if (ad->bit_size != 32 ||
                ca->src[1].src.ssa != ad ||
                ca->src[1].swizzle[0] != asw)
               continue;
            nir_instr *ti = nir_def_instr(ba->src[1].src.ssa);
            if (ti->type != nir_instr_type_load_const)
               continue;
            uint32_t tu =
               nir_instr_as_load_const(ti)->value[ba->src[1].swizzle[0]].u32;
            float tf;
            memcpy(&tf, &tu, sizeof(tf));
            if (!isfinite(tf) || tu == 0x80000000U)
               continue;
            nir_instr *ei = nir_def_instr(ba->src[2].src.ssa);
            if (ei->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *ea = nir_instr_as_alu(ei);
            if (ea->def.num_components != 1 || ba->src[2].swizzle[0] != 0)
               continue;

            bool matched = false;
            nir_def *res = NULL;
            /* fmul(fadd(fsat(a), #d), #e) with f32((1.0f + d) * e) == tf. */
            if (ea->op == nir_op_fmul) {
               for (int side = 0; side < 2 && !matched; side++) {
                  nir_instr *l0 = nir_def_instr(ea->src[side].src.ssa);
                  nir_instr *l1 = nir_def_instr(ea->src[1 - side].src.ssa);
                  if (l0->type != nir_instr_type_alu ||
                      l1->type != nir_instr_type_load_const)
                     continue;
                  nir_alu_instr *add = nir_instr_as_alu(l0);
                  if (add->op != nir_op_fadd ||
                      add->def.num_components != 1 ||
                      ea->src[side].swizzle[0] != 0)
                     continue;
                  uint32_t eu =
                     nir_instr_as_load_const(l1)->value[ea->src[1 - side].swizzle[0]].u32;
                  float ef;
                  memcpy(&ef, &eu, sizeof(ef));
                  if (!isfinite(ef))
                     continue;
                  for (int s2 = 0; s2 < 2; s2++) {
                     nir_instr *k0 = nir_def_instr(add->src[s2].src.ssa);
                     nir_instr *k1 = nir_def_instr(add->src[1 - s2].src.ssa);
                     if (k0->type != nir_instr_type_alu ||
                         k1->type != nir_instr_type_load_const)
                        continue;
                     nir_alu_instr *sat = nir_instr_as_alu(k0);
                     if (sat->op != nir_op_fsat ||
                         sat->def.num_components != 1 ||
                         add->src[s2].swizzle[0] != 0 ||
                         sat->src[0].src.ssa != ad ||
                         sat->src[0].swizzle[0] != asw)
                        continue;
                     uint32_t du =
                        nir_instr_as_load_const(k1)->value[add->src[1 - s2].swizzle[0]].u32;
                     float df;
                     memcpy(&df, &du, sizeof(df));
                     if (!isfinite(df))
                        continue;
                     float ref = (1.0f + df) * ef;
                     uint32_t refu;
                     memcpy(&refu, &ref, sizeof(refu));
                     if (refu == tu) {
                        b.cursor = nir_before_instr(&ba->instr);
                        nir_def *mn = nir_fmin(&b, nir_channel(&b, ad, asw),
                                               nir_imm_float(&b, 1.0f));
                        nir_def_as_alu(mn)->fp_math_ctrl =
                           nir_fp_preserve_nan | nir_fp_preserve_inf;
                        nir_def *cl = nir_fmax(&b, mn, nir_imm_float(&b, 0.0f));
                        nir_def_as_alu(cl)->fp_math_ctrl =
                           nir_fp_preserve_nan | nir_fp_preserve_inf;
                        nir_def *add_def =
                           nir_fadd(&b, cl, nir_imm_float(&b, df));
                        nir_alu_instr *new_add = nir_def_as_alu(add_def);
                        new_add->fp_math_ctrl = add->fp_math_ctrl;
                        res = nir_fmul(&b, add_def, nir_imm_float(&b, ef));
                        nir_alu_instr *new_mul = nir_def_as_alu(res);
                        new_mul->fp_math_ctrl = ea->fp_math_ctrl;
                        matched = true;
                        break;
                     }
                  }
               }
            } else if (ea->op == nir_op_ffma &&
                       nir_def_instr(ea->src[0].src.ssa)->type == nir_instr_type_alu &&
                       nir_def_instr(ea->src[1].src.ssa)->type == nir_instr_type_load_const &&
                       nir_def_instr(ea->src[2].src.ssa)->type == nir_instr_type_load_const) {
               /* ffma(fsat(a), #b, #c) with f32(fmaf(1.0f, b, c)) == tf. */
               nir_alu_instr *sat = nir_instr_as_alu(nir_def_instr(ea->src[0].src.ssa));
               if (sat->op == nir_op_fsat &&
                   sat->def.num_components == 1 &&
                   ea->src[0].swizzle[0] == 0 &&
                   sat->src[0].src.ssa == ad &&
                   sat->src[0].swizzle[0] == asw) {
                  uint32_t bu =
                     nir_instr_as_load_const(nir_def_instr(ea->src[1].src.ssa))->value[ea->src[1].swizzle[0]].u32;
                  uint32_t cu =
                     nir_instr_as_load_const(nir_def_instr(ea->src[2].src.ssa))->value[ea->src[2].swizzle[0]].u32;
                  float bf, cf;
                  memcpy(&bf, &bu, sizeof(bf));
                  memcpy(&cf, &cu, sizeof(cf));
                  if (isfinite(bf) && isfinite(cf)) {
                     float ref = fmaf(1.0f, bf, cf);
                     uint32_t refu;
                     memcpy(&refu, &ref, sizeof(refu));
                     if (refu == tu) {
                        b.cursor = nir_before_instr(&ba->instr);
                        nir_def *mn = nir_fmin(&b, nir_channel(&b, ad, asw),
                                               nir_imm_float(&b, 1.0f));
                        nir_def_as_alu(mn)->fp_math_ctrl =
                           nir_fp_preserve_nan | nir_fp_preserve_inf;
                        nir_def *cl = nir_fmax(&b, mn, nir_imm_float(&b, 0.0f));
                        nir_def_as_alu(cl)->fp_math_ctrl =
                           nir_fp_preserve_nan | nir_fp_preserve_inf;
                        res = nir_ffma(&b, cl, nir_imm_float(&b, bf),
                                       nir_imm_float(&b, cf));
                        nir_alu_instr *new_fma = nir_def_as_alu(res);
                        new_fma->fp_math_ctrl = ea->fp_math_ctrl;
                        matched = true;
                     }
                  }
               }
            }

            if (!matched && tu == 0x00000000U && ea->op == nir_op_fsat) {
               /* Volcanic fsat(NaN) == +0.0f and fsat(+-0.0f) == +0.0f, so
                * drop bcsel(fneu(a, a), +0.0f, fsat(expr)) when a == NaN
                * guarantees expr evaluates to NaN or +-0.0f (or fsat(a)*x ->
                * 0.0*x -> +-0.0f/NaN -> fsat -> +0.0f).
                */
               nir_instr *si = nir_def_instr(ea->src[0].src.ssa);
               if (ea->src[0].swizzle[0] == 0 &&
                   si->type == nir_instr_type_alu) {
                  nir_alu_instr *sa = nir_instr_as_alu(si);
                  bool nan_to_zero = false;
                  if (sa->def.num_components == 1 &&
                      sa->def.bit_size == 32 &&
                      (sa->op == nir_op_fmul || sa->op == nir_op_fadd)) {
                     for (int k = 0; k < 2; k++) {
                        if (sa->src[k].src.ssa == ad &&
                            sa->src[k].swizzle[0] == asw) {
                           nan_to_zero = true;
                        } else if (sa->op == nir_op_fmul) {
                           nir_instr *ki = nir_def_instr(sa->src[k].src.ssa);
                           if (sa->src[k].swizzle[0] == 0 &&
                               ki->type == nir_instr_type_alu) {
                              nir_alu_instr *ka = nir_instr_as_alu(ki);
                              if (ka->op == nir_op_fsat &&
                                  ka->def.num_components == 1 &&
                                  ka->def.bit_size == 32 &&
                                  ka->src[0].src.ssa == ad &&
                                  ka->src[0].swizzle[0] == asw)
                                 nan_to_zero = true;
                           }
                        }
                     }
                  } else if (sa->def.num_components == 1 &&
                             sa->def.bit_size == 32 &&
                             sa->op == nir_op_ffma) {
                     for (int k = 0; k < 3; k++) {
                        if (sa->src[k].src.ssa == ad &&
                            sa->src[k].swizzle[0] == asw)
                           nan_to_zero = true;
                     }
                  }
                  if (nan_to_zero) {
                     res = &ea->def;
                     matched = true;
                  }
               }
            }

            if (matched) {
               nir_def_replace(&ba->def, res);
               progress = true;
            }
         }
      }
      nir_progress(progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

void pco_postprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   pco_diag_set_phase(PCO_COMPILE_PHASE_NIR_POSTPROCESS);
   bool internal = nir->info.internal;
   const bool volcanic = ctx->dev_info &&
      ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   const bool volcanic_compute = volcanic && nir->info.stage == MESA_SHADER_COMPUTE;
   const bool schedule_buffers = volcanic_compute && nir->info.shared_size &&
      !pco_nir_is_volcanic_multi_slot_barrier(ctx, nir, data);

   nir_move_options move_options = nir_move_const_undef | nir_move_copies |
                                   nir_move_comparisons | nir_move_alu;

   if (ctx->dev_info && ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       nir->info.stage == MESA_SHADER_FRAGMENT && !internal) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_metadata_require(impl, nir_metadata_instr_index);

      /* Iterating an input takes one instruction and no other registers, so do
       * it where the value is needed. In short shaders that isn't worth the
       * additional waits.
       */
      if (nir_impl_last_block(impl)->end_ip > 128) {
         NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in,
                  input_has_distant_uses, NULL);
         move_options |= nir_move_load_input;
      }

      NIR_PASS(_, nir, pco_nir_opt_volcanic_licm);
   } else if (volcanic_compute && !internal) {
      NIR_PASS(_, nir, pco_nir_opt_volcanic_licm);
   }

   NIR_PASS(_, nir, nir_opt_sink, move_options);
   if (volcanic_compute)
      NIR_PASS(_, nir, sink_volcanic_phi_edge_f2f16);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   bool progress;
   do {
      progress = false;

      NIR_PASS(_, nir, nir_opt_algebraic_late);
      NIR_PASS(_, nir, pco_nir_lower_algebraic_late);
      /* Removing one check copies the modifier of the source. The pattern for
       * the check of the other source needs both uses to share it again.
       */
      bool folded = volcanic;
      while (folded) {
         folded = false;
         NIR_PASS(folded, nir, pco_nir_opt_volcanic_minmax);
         if (volcanic) {
            bool fsat_folded = false;
            NIR_PASS(fsat_folded, nir, fold_volcanic_fsat_nan_guards);
            folded |= fsat_folded;
         }
         if (folded)
            NIR_PASS(_, nir, nir_opt_cse);
      }
      if (volcanic) {
         bool sms_folded = false;
         bool clamp_folded = false;
         NIR_PASS(sms_folded, nir, fold_volcanic_shift_mask_shift);
         NIR_PASS(clamp_folded, nir, fold_volcanic_nested_clamps);
         if (sms_folded || clamp_folded)
            NIR_PASS(_, nir, nir_opt_dce);
      }
      if (volcanic && !internal && nir->info.stage == MESA_SHADER_FRAGMENT &&
          (ctx->dev_info->ident.device_id == 0x71244812 ||
           ctx->dev_info->ident.device_id == 0x70244810)) {
         /* On devices 0x71244812 and 0x70244810, pck.scale.u8888
          * (PIPE_FORMAT_R8G8B8A8_UNORM) maps all NaN bit patterns
          * (qNaN/nqNaN/sNaN) to byte 0x00, identical to +0.0f. Drop redundant
          * bcsel(fneu(a, a), +0.0f, a) NaN guards directly feeding
          * vec2/3/4 -> pack_pco(R8G8B8A8_UNORM).
          */
         bool packed_nan_folded = false;
         nir_foreach_function_impl (impl_p, nir) {
            nir_foreach_block (blk_p, impl_p) {
               nir_foreach_instr (ins_p, blk_p) {
                  if (ins_p->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *ii = nir_instr_as_intrinsic(ins_p);
                  if (ii->intrinsic != nir_intrinsic_pack_pco ||
                      nir_intrinsic_format(ii) != PIPE_FORMAT_R8G8B8A8_UNORM)
                     continue;
                  nir_instr *si = nir_def_instr(ii->src[0].ssa);
                  if (si->type != nir_instr_type_alu)
                     continue;
                  nir_alu_instr *va = nir_instr_as_alu(si);
                  if (va->op != nir_op_vec2 && va->op != nir_op_vec3 &&
                      va->op != nir_op_vec4)
                     continue;
                  if (!volcanic_vec_all_uses_are_u8888_pack(va))
                     continue;
                  unsigned nc = nir_op_infos[va->op].num_inputs;
                  for (unsigned c = 0; c < nc; c++) {
                     nir_instr *ci = nir_def_instr(va->src[c].src.ssa);
                     if (ci->type != nir_instr_type_alu)
                        continue;
                     nir_alu_instr *ba = nir_instr_as_alu(ci);
                     if (ba->op != nir_op_bcsel ||
                         ba->def.num_components != 1 ||
                         ba->def.bit_size != 32 ||
                         va->src[c].swizzle[0] != 0)
                        continue;
                     nir_instr *fi = nir_def_instr(ba->src[0].src.ssa);
                     if (fi->type != nir_instr_type_alu)
                        continue;
                     nir_alu_instr *ca = nir_instr_as_alu(fi);
                     if (ca->op != nir_op_fneu ||
                         ca->def.num_components != 1 ||
                         ba->src[0].swizzle[0] != 0)
                        continue;
                     nir_def *ad = ca->src[0].src.ssa;
                     unsigned asw = ca->src[0].swizzle[0];
                     if (ad->bit_size != 32 ||
                         ca->src[1].src.ssa != ad ||
                         ca->src[1].swizzle[0] != asw)
                        continue;
                     if (ba->src[2].src.ssa != ad ||
                         ba->src[2].swizzle[0] != asw)
                        continue;
                     nir_instr *ti = nir_def_instr(ba->src[1].src.ssa);
                     if (ti->type != nir_instr_type_load_const)
                        continue;
                     uint32_t tu =
                        nir_instr_as_load_const(ti)->value[ba->src[1].swizzle[0]].u32;
                     if (tu != 0x00000000U)
                        continue;
                     nir_src_rewrite(&va->src[c].src, ad);
                     va->src[c].swizzle[0] = asw;
                     packed_nan_folded = true;
                  }
               }
            }
         }
         if (packed_nan_folded)
            NIR_PASS(_, nir, nir_opt_dce);
      }
      if (volcanic_compute) {
         NIR_PASS(_, nir, pco_nir_opt_volcanic_int);
         if (volcanic_cse_dynamic_shift_masks(nir))
            NIR_PASS(_, nir, nir_opt_cse);
      }
      if (schedule_buffers)
         NIR_PASS(_, nir, pco_nir_opt_volcanic_packed);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
      NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
   } while (progress);

   NIR_PASS(_, nir, nir_opt_uadd_carry, 32);

   pco_nir_opt(ctx, nir, data, false);

   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);

   /* Temporary: lower phi undefs to zero because at this stage we don't want to
    * lower *all* undefs to zero, but still want to avoid undefined behaviour...
    */
   nir_shader_phi_pass(nir,
                       lower_phi_with_undefs,
                       nir_metadata_control_flow,
                       NULL);

   if (volcanic && !internal) {
      for (unsigned iter = 0; iter < 4U; iter++) {
         bool folded = false;
         NIR_PASS(folded, nir, pco_nir_fold_trivial_and_deriv_neg);
         if (!folded)
            break;
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   if (ctx->dev_info && ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      pco_nir_lower_volcanic_sub32(nir);

   if (volcanic_compute && data->volcanic.reduce_address_ivs) {
      bool reduced = false;
      NIR_PASS(reduced, nir, pco_nir_opt_volcanic_address_ivs);
      data->volcanic.reduce_address_ivs = reduced;
      if (reduced) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_cse);
      }
      NIR_PASS(_, nir, nir_opt_dce);
   }

   if (pco_nir_is_volcanic_multi_slot_barrier(ctx, nir, data)) {
      nir_shader_instructions_pass(nir,
                                   remat_cheap_alu,
                                   nir_metadata_control_flow,
                                   NULL);
   }

   if (schedule_buffers) {
      /* Sink reorderable buffer reads and scalar unpacking to first use. */
      NIR_PASS(_, nir, nir_opt_move, move_options | nir_move_load_ssbo);
      NIR_PASS(_, nir, nir_shader_alu_pass, sink_volcanic_byte_shift,
               nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, group_short_buffer_loads);
   }

   if (volcanic_compute && nir->info.shared_size &&
       (data->cs.local_shmem || !data->cs.global_shmem)) {
      struct volcanic_packed_io_ctx packed_io_ctx = {
         .dwords_only = true,
         .local_shmem = true,
      };
      NIR_PASS(_, nir, nir_opt_load_store_vectorize,
               &(nir_load_store_vectorize_options){
                  .modes = nir_var_mem_shared,
                  .callback = vectorize_volcanic_packed_io,
                  .cb_data = &packed_io_ctx,
               });
      const uint32_t cdm_csf =
         ctx->dev_info ? PVR_GET_FEATURE_VALUE(ctx->dev_info,
                                               cdm_control_stream_format, 5U)
                       : 5U;
      unsigned reserved_coeffs = data->common.coeffs;
      if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_WORKGROUP_ID))
         reserved_coeffs = MAX2(reserved_coeffs, 3U);
      if (cdm_csf < 5U && data->common.uses.barriers)
         reserved_coeffs = MAX2(reserved_coeffs, PCO_VOLCANIC_CSF4_BARRIER_CS_REG + 1U);
      if (data->cs.multislot_slot_cs)
         reserved_coeffs = MAX2(reserved_coeffs, PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG + 1U);
      unsigned local_base_bytes = ALIGN_POT(reserved_coeffs * 4U, 16U);
      struct volcanic_local_addr_ctx local_addr_ctx = {
         .base_bytes = local_base_bytes,
         .local_ap_atomics = data->cs.local_ap_atomics,
         .additive_tag =
            nir->info.shared_size <= PCO_VOLCANIC_FLAT_LOCAL_TAG &&
            local_base_bytes <=
               PCO_VOLCANIC_FLAT_LOCAL_TAG - ALIGN_POT(nir->info.shared_size, 16U),
      };
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, tag_volcanic_local_address,
               nir_metadata_control_flow, &local_addr_ctx);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_cse);
   }

   if (volcanic_compute && data->cs.global_shmem) {
      const bool hoist_shmem_base =
         debug_get_bool_option("PVR_VOLCANIC_HOIST_SHMEM_BASE", true);
      unsigned global_stride = pco_global_shmem_stride(
         data->cs.global_shmem_size ? data->cs.global_shmem_size : nir->info.shared_size);
      bool shared_offsets = false;
      NIR_PASS(shared_offsets, nir, pco_nir_opt_volcanic_shared_offsets);
      if (hoist_shmem_base) {
         NIR_PASS(shared_offsets, nir, nir_shader_alu_pass,
                  separate_volcanic_shared_base, nir_metadata_control_flow, &global_stride);
      }
      if (shared_offsets) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, nir_opt_licm, NULL);
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, nir_opt_dce);
         if (schedule_buffers) {
            NIR_PASS(_, nir, nir_opt_move, nir_move_alu);
         } else {
            NIR_PASS(_, nir, nir_opt_sink, move_options);
            NIR_PASS(_, nir, nir_opt_move, move_options | nir_move_load_ssbo);
         }
      }
      if (schedule_buffers) {
         NIR_PASS(_, nir, sink_volcanic_tile_reads);
         NIR_PASS(_, nir, nir_opt_move, move_options);
         if (data->volcanic.shared_load_pairs) {
            bool coalesced = false;
            NIR_PASS(coalesced, nir, coalesce_volcanic_shared_loads,
                     data->volcanic.shared_load_pairs, data->volcanic.shared_load_words,
                     data->volcanic.stream_shared_loads);
            data->volcanic.shared_loads_coalesced = coalesced;
            if (coalesced) {
               NIR_PASS(_, nir, nir_opt_copy_prop);
               NIR_PASS(_, nir, nir_opt_dce);
               NIR_PASS(_, nir, nir_opt_move, move_options);
               NIR_PASS(_, nir, sink_volcanic_tile_reads);
               if (data->volcanic.stream_shared_loads) {
                  data->volcanic.stream_shared_loads = false;
                  NIR_PASS(data->volcanic.stream_shared_loads, nir,
                           stream_volcanic_shared_loads, data->volcanic.stream_row_pairs,
                           data->volcanic.stream_legacy_schedule,
                           data->volcanic.stream_packed_mma);
               } else if (data->volcanic.schedule_for_pressure) {
                  NIR_PASS(_, nir, schedule_volcanic_tile_fmas);
               }
            }
         }
         unsigned width = data->volcanic.dma_batch_width ?: 5;
         bool scalar_batches = data->volcanic.schedule_for_pressure;
         bool batch_staging = data->volcanic.stream_shared_loads &&
                              data->volcanic.batch_staging_loads;
         if ((width > 1 || scalar_batches || batch_staging) &&
             debug_get_bool_option("PVR_VOLCANIC_DMA_LD_BATCH", true))
            NIR_PASS(_, nir, pco_nir_group_volcanic_dma_loads, width, scalar_batches,
                     batch_staging,
                     data->volcanic.stream_shared_loads && data->volcanic.stream_packed_mma);
      }
      if (!schedule_buffers && data->volcanic.schedule_for_pressure) {
         NIR_PASS(_, nir, nir_opt_sink,
                  move_options | nir_move_load_ubo | nir_move_load_ssbo);
         NIR_PASS(_, nir, nir_opt_move,
                  move_options | nir_move_load_ubo | nir_move_load_ssbo);
      }
      if (!schedule_buffers &&
          debug_get_bool_option("PVR_VOLCANIC_DMA_LD_BATCH", true))
         NIR_PASS(_, nir, pco_nir_group_volcanic_dma_loads, 5, true, false, false);
      /* Five batched vec4 UBO loads can exceed the same budget. Keep
       * unrelated DMA batches, but move uniforms back to first use.
       */
      if (!schedule_buffers && volcanic_tight_ubo_budget(ctx, nir))
         NIR_PASS(_, nir, nir_opt_move, nir_move_load_ubo);
      unsigned wg_size = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                         nir->info.workgroup_size[2];
      if (hoist_shmem_base && !data->volcanic.stream_shared_loads &&
          !nir->info.workgroup_size_variable && wg_size &&
          (wg_size <= pco_ctx_subgroup_size(ctx) ||
           data->cs.multislot_slot_cs ||
           (ctx->dev_info &&
            PVR_GET_FEATURE_VALUE(ctx->dev_info, cdm_control_stream_format, 5U) >= 5U))) {
         bool hoisted = false;
         NIR_PASS(hoisted, nir, hoist_volcanic_shared_base, data->cs.multislot_slot_cs,
                  global_stride);
         if (hoisted)
            NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   if (volcanic_compute)
      NIR_PASS(_, nir, sink_volcanic_post_loop_defs);
   if (schedule_buffers && data->cs.global_shmem) {
      bool rematerialized = false;
      NIR_PASS(rematerialized, nir, remat_volcanic_loop_inputs, data->volcanic.keep_lane_inputs);
      if (rematerialized)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   /* Single-slot streaming tiles keep WorkGroupID reads near their uses so
    * the whole XYZ vector does not occupy TEMPs across the K loop.
    */
   if (volcanic_compute && data->cs.global_shmem &&
       ((data->volcanic.stream_shared_loads && data->volcanic.stream_legacy_schedule) ||
        (!nir->info.workgroup_size_variable &&
         nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
            nir->info.workgroup_size[2] > pco_ctx_subgroup_size(ctx))))
      NIR_PASS(_, nir, hoist_volcanic_workgroup_id);

   if (pco_nir_is_volcanic_multi_slot_barrier(ctx, nir, data) &&
       data->cs.global_shmem) {
      NIR_PASS(_, nir, remat_volcanic_shared_base_ptrs);
   }

   if (data->volcanic.hoist_imad_products) {
      bool hoisted = false;
      NIR_PASS(hoisted, nir, hoist_volcanic_imad_products,
               data->volcanic.hoist_imad_products);
      if (!hoisted)
         data->volcanic.hoist_imad_products = 0;
      if (hoisted) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   if (schedule_buffers && data->volcanic.matvec_dual_batch)
      data->volcanic.matvec_dual_batch = pco_nir_volcanic_batch_matvec(nir);
   if (schedule_buffers && data->volcanic.batch_short_reads)
      data->volcanic.batch_short_reads = volcanic_batch_short_reads(nir);

   if (schedule_buffers && data->volcanic.dot_tree) {
      bool lowered = false;
      NIR_PASS(lowered, nir, pco_nir_volcanic_dot_tree, data->volcanic.dot_tree);
      if (!lowered)
         data->volcanic.dot_tree = 0;
      if (lowered) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   /* Hybrid CSF4 kernels bypass the global-only batch scheduler. Split
    * long-lived inputs before phi lowering obscures SSA lifetimes.
    */
   data->volcanic.loop_pressure = false;
   if (volcanic_compute && data->cs.global_shmem && data->cs.local_shmem &&
       PVR_GET_FEATURE_VALUE(ctx->dev_info, cdm_control_stream_format, 5U) == 4U) {
      bool scheduled = false;
      NIR_PASS(scheduled, nir, pco_nir_reduce_loop_pressure, data);
      if (scheduled)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   const bool volcanic_cs_barrier =
      pco_nir_is_volcanic_multi_slot_barrier(ctx, nir, data);
   bool has_any_barrier = data->common.uses.barriers;
   if (volcanic_compute && !internal && !has_any_barrier && !volcanic_cs_barrier)
      nir_shader_intrinsics_pass(nir, pco_nir_has_wg_barrier_cb,
                                 nir_metadata_all, &has_any_barrier);
   const bool volcanic_nonbarrier_cs_pressure =
      volcanic_compute && !internal && !volcanic_cs_barrier &&
      !has_any_barrier && !nir->info.shared_size &&
      !data->volcanic.stream_shared_loads &&
      !data->volcanic.stream_packed_mma &&
      pco_nir_has_high_reg_pressure(nir, 52U);
   const bool volcanic_draw_pressure_retry =
      volcanic &&
      (nir->info.stage == MESA_SHADER_FRAGMENT ||
       nir->info.stage == MESA_SHADER_VERTEX) &&
      !internal && data->volcanic.high_reg_pressure &&
      data->volcanic.temp_limit > 0U;
   if (!data->volcanic.loop_pressure &&
       (volcanic_cs_barrier || volcanic_nonbarrier_cs_pressure ||
        volcanic_draw_pressure_retry)) {
      NIR_PASS(_, nir, pco_nir_sink_to_lca);
      NIR_PASS(_, nir, pco_nir_schedule_high_pressure_blocks);
      if (!volcanic_draw_pressure_retry || nir->info.stage == MESA_SHADER_VERTEX) {
         bool rematerialized = false;
         NIR_PASS(rematerialized, nir, pco_nir_remat_loop_inputs);
         if (rematerialized) {
            NIR_PASS(_, nir, nir_opt_dce);
            bool sunk = false;
            NIR_PASS(sunk, nir, pco_nir_sink_to_lca);
            NIR_PASS(sunk, nir, pco_nir_schedule_high_pressure_blocks);
            if (sunk) {
               bool remat2 = false;
               NIR_PASS(remat2, nir, pco_nir_remat_loop_inputs);
               if (remat2) {
                  NIR_PASS(_, nir, nir_opt_dce);
                  NIR_PASS(_, nir, pco_nir_sink_to_lca);
                  NIR_PASS(_, nir, pco_nir_schedule_high_pressure_blocks);
               }
            }
            NIR_PASS(_, nir, nir_opt_dce);
         }
      }
      if (volcanic_nonbarrier_cs_pressure || volcanic_draw_pressure_retry) {
         const unsigned remat_thresh =
            volcanic_draw_pressure_retry
               ? (data->volcanic.temp_limit > 8U
                     ? data->volcanic.temp_limit - 8U
                     : data->volcanic.temp_limit)
               : 56U;
         bool remat_lt = false;
         NIR_PASS(remat_lt, nir, pco_nir_remat_live_through, remat_thresh);
         if (remat_lt)
            NIR_PASS(_, nir, nir_opt_dce);
      }
      data->volcanic.high_reg_pressure =
         volcanic_draw_pressure_retry || pco_nir_has_high_reg_pressure(nir, 52U);
   }

   if (volcanic && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, sink_sample_coords,
               nir_metadata_control_flow, NULL);

   if (volcanic && !internal) {
      bool folded_select = false;
      NIR_PASS(folded_select, nir, volcanic_fold_select_of_phis);
      if (folded_select)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   if (volcanic && !internal) {
      bool folded_orshl = false;
      NIR_PASS(folded_orshl, nir, pco_nir_fold_orshl);
      if (folded_orshl) {
         NIR_PASS(_, nir, nir_opt_cse);
         NIR_PASS(_, nir, nir_opt_dce);
      }
      bool folded_bool = false;
      NIR_PASS(folded_bool, nir, pco_nir_fold_bool_roundtrip,
               nir->info.stage == MESA_SHADER_VERTEX);
      if (folded_bool)
         NIR_PASS(_, nir, nir_opt_dce);
      bool hoisted_if_loads = false;
      NIR_PASS(hoisted_if_loads, nir, pco_nir_hoist_if_else_ubo_loads);
      if (hoisted_if_loads)
         NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, pco_nir_hoist_narrow_extracts);
      if (nir->info.stage != MESA_SHADER_COMPUTE) {
         NIR_PASS(_, nir, pco_nir_sink_to_lca);
         NIR_PASS(_, nir, pco_nir_schedule_pressure_monotone);
         NIR_PASS(_, nir, pco_nir_remat_sh_const_alu);
      }
   }

   if (volcanic_compute && !internal &&
       !data->volcanic.stream_shared_loads &&
       !data->volcanic.stream_packed_mma &&
       pco_nir_has_high_reg_pressure(nir, 56U)) {
      bool remat_gaps = false;
      NIR_PASS(remat_gaps, nir, pco_nir_remat_cs_alu_gaps);
      if (remat_gaps)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_move_vec_src_uses_to_dest, true);
   NIR_PASS(_, nir, nir_opt_dce);

   progress = false;
   NIR_PASS(progress, nir, nir_opt_rematerialize_compares);
   if (progress)
      NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_trivialize_registers);

   if (volcanic_compute &&
       (!data->volcanic.stream_shared_loads || !data->volcanic.stream_legacy_schedule)) {
      bool remat_acc = false;
      NIR_PASS(remat_acc, nir, remat_volcanic_half_accumulators);
      if (remat_acc)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   if (volcanic_compute && ctx->dev_info &&
       ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       debug_get_bool_option("PVR_VOLCANIC_PACK_HALF", true)) {
      bool packed_half_regs = false;
      NIR_PASS(packed_half_regs, nir, pack_volcanic_half_regs);
      if (packed_half_regs) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   if (volcanic_compute) {
      bool bda_folded = false;
      NIR_PASS(bda_folded, nir, fold_volcanic_bda_add64_32);
      if (bda_folded) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
         NIR_PASS(_, nir, nir_opt_cse);
      }
   }

   if (volcanic_compute && !data->cs.global_shmem) {
      NIR_PASS(_, nir, coalesce_volcanic_bda_loads);
      NIR_PASS(_, nir, pull_up_volcanic_fadd_trees);
      NIR_PASS(_, nir, sink_volcanic_readonly_loads);
      NIR_PASS(_, nir, batch_volcanic_readonly_loads);
      bool remat_xblk = false;
      NIR_PASS(remat_xblk, nir, remat_volcanic_cross_block_unpacks);
      NIR_PASS(_, nir, sink_volcanic_unpack_to_use, remat_xblk);
      if (remat_xblk) {
         bool remat_inputs = false;
         NIR_PASS(remat_inputs, nir, remat_volcanic_block_inputs);
         if (remat_inputs)
            NIR_PASS(_, nir, nir_opt_dce);
      }
      NIR_PASS(_, nir, volcanic_split_load_halves_sequential);
      NIR_PASS(_, nir, hoist_volcanic_first_dma_batch);
   }

   if (volcanic_compute && data->cs.global_shmem) {
      bool remat_inputs = false;
      NIR_PASS(remat_inputs, nir, remat_volcanic_block_inputs);
      if (remat_inputs)
         NIR_PASS(_, nir, nir_opt_dce);
   }

   if (!internal && volcanic) {
      bool preamble_progress = false;
      NIR_PASS(preamble_progress, nir, pco_nir_opt_preamble, data, true);
      if (preamble_progress) {
         NIR_PASS(_, nir, pco_nir_lower_preamble_to_scalar);
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   if (!internal) {
      /* Volcanic graphics stages share non-SC constants through SH regs, so
       * rematerializing load_const avoids pinning TEMPs across blocks/loops.
       */
      bool reuse_pooled =
         schedule_buffers && !data->volcanic.remat_pooled_constants;
      nir_shader_instructions_pass(nir,
                                   remat_load_const,
                                   nir_metadata_none,
                                   &reuse_pooled);
   }

   /* Re-index everything. */
   nir_foreach_function_with_impl (_, impl, nir) {
      nir_index_blocks(impl);
      nir_index_instrs(impl);
      nir_index_ssa_defs(impl);
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   gather_data(nir, data);

   if (!data->volcanic.quiet && pco_should_print_nir(nir)) {
      puts("after pco_postprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}
