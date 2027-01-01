/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_tex.c
 *
 * \brief PCO NIR texture/image/sampler lowering passes.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_common.h"
#include "pco_internal.h"
#include "pco_usclib.h"
#include "pvr_iface.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

struct state {
   pco_data *data;
   pco_ctx *ctx;
};

static inline nir_def *get_src_def(nir_tex_instr *tex,
                                   nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   return src_idx >= 0 ? tex->src[src_idx].src.ssa : NULL;
}

/**
 * \brief Lowers a basic texture query (no sampling required).
 *
 * \param[in] b NIR builder.
 * \param[in] tex NIR texture instruction.
 * \param[in] tex_state Texture state words.
 * \return True if progress was made.
 */
static bool lower_tex_query_basic(nir_builder *b,
                                  nir_tex_instr *tex,
                                  nir_def *tex_state,
                                  nir_def *tex_meta,
                                  nir_def *tex_elem,
                                  unsigned tex_desc_set,
                                  unsigned tex_binding,
                                  bool is_volcanic,
                                  pco_data *data)
{
   nir_def *new_def;
   nir_def *tex_word2 = NULL;

   b->cursor = nir_before_instr(&tex->instr);

   if (is_volcanic && tex->sampler_dim != GLSL_SAMPLER_DIM_BUF) {
      tex_word2 = nir_load_tex_meta_pco(b,
                                        2U,
                                        tex_elem,
                                        .desc_set = tex_desc_set,
                                        .binding = tex_binding);
   }

   switch (tex->op) {
   case nir_texop_query_levels:
      data->common.uses.usclib = true;
      new_def = is_volcanic ? usclib_volcanic_tex_state_levels(b, tex_word2)
                            : usclib_tex_state_levels(b, tex_state);
      break;

   case nir_texop_texture_samples:
      data->common.uses.usclib = true;
      new_def = is_volcanic ? usclib_volcanic_tex_state_samples(b, tex_word2)
                            : usclib_tex_state_samples(b, tex_state);
      break;

   case nir_texop_txs: {
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(tex->def.num_components == 1);
         assert(!tex->is_array);

         new_def = nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         break;
      }

      nir_def *num_comps = nir_imm_int(b, tex->def.num_components);
      nir_def *dim = nir_imm_int(b, tex->sampler_dim);
      nir_def *is_array = nir_imm_bool(b, tex->is_array);
      nir_def *is_image = nir_imm_bool(b, false);
      nir_def *lod = get_src_def(tex, nir_tex_src_lod);
      nir_def *size_comps =
         is_volcanic
            ? usclib_volcanic_tex_state_size(b,
                                             nir_channels(b, tex_state, 0x3),
                                             nir_channels(b, tex_state, 0xc),
                                             tex_word2,
                                             num_comps,
                                             dim,
                                             is_array,
                                             is_image,
                                             lod)
            : usclib_tex_state_size(b,
                                    tex_state,
                                    num_comps,
                                    dim,
                                    is_array,
                                    is_image,
                                    lod);

      data->common.uses.usclib = true;

      new_def = nir_trim_vector(b, size_comps, tex->def.num_components);
      break;
   }

   default:
      UNREACHABLE("");
   }

   nir_def_rewrite_uses(&tex->def, new_def);
   return true;
}

static inline enum pco_dim to_pco_dim(enum glsl_sampler_dim dim)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_BUF:
      return PCO_DIM_1D;

   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      return PCO_DIM_2D;

   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      return PCO_DIM_3D;

   /* case GLSL_SAMPLER_DIM_RECT: */
   /* case GLSL_SAMPLER_DIM_EXTERNAL: */
   default:
      break;
   }

   UNREACHABLE("");
}

static nir_def *lower_tex_query_lod(nir_builder *b,
                                    nir_def *coords,
                                    nir_def *smp_coeffs,
                                    pco_smp_params *params,
                                    pco_data *data,
                                    pco_ctx *ctx)
{
   nir_def *lod_dval_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_POST_CLAMP);
   nir_def *lod_dval_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_PRE_CLAMP);
   nir_def *tfrac_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_POST_CLAMP);
   nir_def *tfrac_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_PRE_CLAMP);

   /* Unpack. */
   lod_dval_post_clamp = nir_fmul_imm(b, lod_dval_post_clamp, 255.0f);
   lod_dval_pre_clamp = nir_fmul_imm(b, lod_dval_pre_clamp, 255.0f);

   tfrac_post_clamp = nir_fmul_imm(b, tfrac_post_clamp, 255.0f);
   tfrac_pre_clamp = nir_fmul_imm(b, tfrac_pre_clamp, 255.0f);

   /* Scale. */
   tfrac_post_clamp = nir_fdiv_imm(b, tfrac_post_clamp, 256.0f);
   tfrac_pre_clamp = nir_fdiv_imm(b, tfrac_pre_clamp, 256.0f);

   if (PVR_HAS_QUIRK(ctx->dev_info, 74056)) {
      lod_dval_post_clamp =
         usclib_tex_lod_dval_post_clamp_resource_to_view_space(
            b,
            params->tex_state,
            params->smp_state,
            lod_dval_post_clamp);

      data->common.uses.usclib = true;
   }

   /* Calculate coord deltas. */
   nir_def *coord_deltas = nir_imm_int(b, 0);
   for (unsigned c = 0; c < coords->num_components; ++c) {
      nir_def *coord = nir_channel(b, coords, c);
      coord_deltas = nir_fadd(b,
                              coord_deltas,
                              nir_fadd(b,
                                       nir_fabs(b, nir_ddx(b, coord)),
                                       nir_fabs(b, nir_ddy(b, coord))));
   }

   nir_def *lod_comps[2] = {
      [0] = nir_fadd(b, lod_dval_post_clamp, tfrac_post_clamp),
      [1] = nir_fadd(
         b,
         nir_fadd_imm(b, tfrac_pre_clamp, -128.0f),
         nir_fcsel(b, coord_deltas, lod_dval_pre_clamp, nir_imm_float(b, 0.0f))),
   };

   return nir_vec(b, lod_comps, ARRAY_SIZE(lod_comps));
}

static inline unsigned process_coords(nir_builder *b,
                                      bool is_array,
                                      bool coords_are_float,
                                      nir_def *coords,
                                      nir_def **float_coords,
                                      nir_def **int_coords,
                                      nir_def **float_array_index,
                                      nir_def **int_array_index)
{
   unsigned num_comps = coords->num_components;

   *float_coords = coords_are_float ? coords : nir_i2f32(b, coords);
   *int_coords = !coords_are_float ? coords : nir_f2i32(b, coords);
   *float_array_index = NULL;
   *int_array_index = NULL;

   if (!is_array)
      return num_comps;

   *float_array_index = nir_channel(b, *float_coords, num_comps - 1);
   *int_array_index = coords_are_float
                         ? nir_f2i32_rtne(b, *float_array_index)
                         : nir_channel(b, *int_coords, num_comps - 1);

   *float_coords = nir_trim_vector(b, *float_coords, num_comps - 1);
   *int_coords = nir_trim_vector(b, *int_coords, num_comps - 1);

   return num_comps - 1;
}

static inline bool tex_src_is_float(nir_tex_instr *tex,
                                    nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   assert(src_idx >= 0);
   return nir_tex_instr_src_type(tex, src_idx) == nir_type_float;
}

static nir_intrinsic_instr *
emit_nir_smp_impl(nir_builder *b, pco_smp_params *params,
                  bool volcanic_scalar_lod0)
{
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   unsigned count = 0;
   pco_smp_flags smp_flags = {
      .dim = to_pco_dim(params->sampler_dim),
      .fcnorm = nir_alu_type_get_base_type(params->dest_type) == nir_type_float,
      .nncoords = params->nncoords,
      .lod_mode = PCO_LOD_MODE_NORMAL,
      .integer = params->int_mode,
   };

   /* Emit coords (excluding array component if present). */
   for (unsigned c = 0; c < params->coords->num_components; ++c)
      comps[count++] = nir_channel(b, params->coords, c);

   /* Emit projector (if present). */
   if (params->proj) {
      comps[count++] = params->proj;
      smp_flags.proj = true;
   }

   /* Emit hardware array component (if present). */
   if (params->array_index) {
      comps[count++] = params->array_index;
      smp_flags.array = true;
   }

   /* Volcanic compares each tap before filtering. Dref follows the layer
    * and precedes the LOD or gradients.
    */
   if (params->dref) {
      comps[count++] = params->dref;
      smp_flags.dref = true;
   }

   /* Emit LOD (if present). */
   bool lod_present = false;
   assert(!!params->lod_ddx == !!params->lod_ddy);
   assert((!!params->lod_bias + !!params->lod_replace + !!params->lod_ddx) < 2);
   if (params->lod_bias) {
      lod_present = true;
      comps[count++] = params->lod_bias;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
   } else if (params->lod_replace) {
      lod_present = true;
      /* On Volcanic, pass constant +0.0f replace LOD out-of-band via SMP
       * src[4] so the coord vector drops a register and avoids per-tap zero
       * moves. Keep raw/coeffs/write/TAO paths per-pixel.
       */
      if (volcanic_scalar_lod0 &&
          !params->addr_lo &&
          !params->sample_coeffs &&
          !params->sample_raw &&
          !params->write_data &&
          params->lod_replace->num_components == 1 &&
          params->lod_replace->bit_size == 32 &&
          nir_src_is_const(nir_src_for_ssa(params->lod_replace)) &&
          nir_src_as_uint(nir_src_for_ssa(params->lod_replace)) == 0U) {
         smp_flags.pplod = false;
      } else {
         comps[count++] = params->lod_replace;
         smp_flags.pplod = true;
      }
      smp_flags.lod_mode = PCO_LOD_MODE_REPLACE;
   } else if (params->lod_ddx) {
      lod_present = true;

      for (unsigned c = 0; c < params->lod_ddx->num_components; ++c) {
         comps[count++] = nir_channel(b, params->lod_ddx, c);
         comps[count++] = nir_channel(b, params->lod_ddy, c);
      }

      smp_flags.lod_mode = PCO_LOD_MODE_GRADIENTS;
   }

   /* Emit address override (if present). */
   assert(!!params->addr_lo == !!params->addr_hi);
   if (params->addr_lo) {
      /* Set a per-pixel lod bias of 0 if none has been set yet. */
      if (!lod_present) {
         comps[count++] = nir_imm_int(b, 0);
         smp_flags.pplod = true;
         smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
         lod_present = true;
      }

      comps[count++] = params->addr_lo;
      comps[count++] = params->addr_hi;

      smp_flags.tao = true;
   }

   /* Emit lookup options (if present). */
   if (params->offset || params->ms_index) {
      nir_def *lookup = nir_imm_int(b, 0);

      if (params->offset) {
         const unsigned packed_offset_start[] = { ROGUE_SMP_LOOKUP_U_OFF_START,
                                                  ROGUE_SMP_LOOKUP_V_OFF_START,
                                                  ROGUE_SMP_LOOKUP_W_OFF_START };
         const unsigned packed_offset_size[] = { ROGUE_SMP_LOOKUP_U_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_V_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_W_OFF_BITS };

         for (unsigned c = 0; c < params->offset->num_components; ++c) {
            lookup = nir_bitfield_insert(b,
                                         lookup,
                                         nir_channel(b, params->offset, c),
                                         nir_imm_int(b, packed_offset_start[c]),
                                         nir_imm_int(b, packed_offset_size[c]));
         }

         smp_flags.soo = true;
      }

      if (params->ms_index) {
         lookup =
            nir_bitfield_insert(b,
                                lookup,
                                params->ms_index,
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_START),
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_BITS));

         smp_flags.sno = true;
      }

      comps[count++] = lookup;
   }

   /* Emit write data (if present). */
   if (params->write_data) {
      for (unsigned c = 0; c < params->write_data->num_components; ++c)
         comps[count++] = nir_channel(b, params->write_data, c);
   }

   /* Pad out the rest of the data words. */
   assert(count <= NIR_MAX_VEC_COMPONENTS);

   nir_def *undef = nir_undef(b, 1, 32);
   for (unsigned c = count; c < ARRAY_SIZE(comps); ++c)
      comps[c] = undef;

   nir_def *smp_data = nir_vec(b, comps, ARRAY_SIZE(comps));

   if (params->sample_coeffs) {
      assert(!params->sample_raw);
      assert(!params->sample_components);
      assert(!params->write_data);

      nir_def *def = nir_smp_coeffs_pco(b,
                                        smp_data,
                                        params->tex_state,
                                        params->smp_state,
                                        .smp_flags_pco = smp_flags._,
                                        .range = count);

      return nir_def_as_intrinsic(def);
   }

   if (params->sample_raw) {
      assert(!params->sample_coeffs);
      assert(params->sample_components >= 1 && params->sample_components <= 4);
      assert(!params->write_data);

      nir_def *def = nir_smp_raw_pco(b,
                                     smp_data,
                                     params->tex_state,
                                     params->smp_state,
                                     .smp_flags_pco = smp_flags._,
                                     .range = count,
                                     .enabled_channels = params->sample_components);

      return nir_def_as_intrinsic(def);
   }

   if (params->write_data) {
      assert(!params->sample_coeffs);
      assert(!params->sample_raw);
      assert(!params->sample_components);

      if (params->write_bytes == 1U || params->write_bytes == 2U)
         smp_flags.wrt_subdw_bytes = params->write_bytes;

      return nir_smp_write_pco(b,
                               smp_data,
                               params->tex_state,
                               params->smp_state,
                               .smp_flags_pco = smp_flags._,
                               .range = count);
   }

   assert(!params->sample_coeffs);
   assert(!params->sample_raw);
   assert(!params->write_data);

   if (!params->sample_components)
      params->sample_components = 4;

   nir_def *def = nir_smp_pco(b,
                              params->sample_components,
                              smp_data,
                              params->tex_state,
                              params->smp_state,
                              .smp_flags_pco = smp_flags._,
                              .range = count);

   return nir_def_as_intrinsic(def);
}

nir_intrinsic_instr *pco_emit_nir_smp(nir_builder *b, pco_smp_params *params)
{
   return emit_nir_smp_impl(b, params, false);
}

static nir_def *
lower_tex_gather(nir_builder *b, nir_tex_instr *tex, nir_def *raw_data)
{
   assert(!nir_tex_instr_has_explicit_tg4_offsets(tex));

#define TG4_SEL(sample) (((sample) * (tex->component + 1)) + tex->component)
   unsigned swiz[] = { TG4_SEL(2), TG4_SEL(3), TG4_SEL(1), TG4_SEL(0) };
#undef TG4_SEL

   return nir_swizzle(b, raw_data, swiz, ARRAY_SIZE(swiz));
}

static nir_def *lower_tex_shadow(nir_builder *b,
                                 nir_def *data,
                                 nir_def *comparator,
                                 nir_def *compare_op)
{
   nir_def *result_comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned u = 0; u < data->num_components; ++u) {
      result_comps[u] =
         nir_alphatst_pco(b, nir_channel(b, data, u), comparator, compare_op);
   }

   return nir_vec(b, result_comps, data->num_components);
}

/* Volcanic samples a cube with the original direction but consumes gradients
 * in normalized face coordinates. Replacing them with a scalar LOD loses
 * the orientation and minor axis needed for anisotropic filtering.
 */
static void project_cube_gradients(nir_builder *b,
                                   nir_def *coord,
                                   pco_smp_params *params)
{
   /* Select the major axis once for both derivatives, preferring Z then Y
    * on ties. Move it to the last component and order the other two as S,T.
    */
   nir_def *a = nir_fabs(b, coord);
   nir_def *x = nir_channel(b, a, 0);
   nir_def *y = nir_channel(b, a, 1);
   nir_def *z = nir_channel(b, a, 2);
   nir_def *use_z = nir_fge(b, z, nir_fmax(b, x, y));
   nir_def *use_y = nir_fge(b, y, x);
   unsigned xzy[] = { 0, 2, 1 };
   unsigned zyx[] = { 2, 1, 0 };
   nir_def *q[] = { coord, params->lod_ddx, params->lod_ddy };
   for (unsigned i = 0; i < ARRAY_SIZE(q); i++) {
      nir_def *xy = nir_bcsel(b, use_y,
                             nir_swizzle(b, q[i], xzy, 3),
                             nir_swizzle(b, q[i], zyx, 3));
      q[i] = nir_bcsel(b, use_z, q[i], xy);
   }

   /* Vulkan cube map face selection: (+/-X) -> (-/+Z,-Y),
    * (+/-Y) -> (X,+/-Z), (+/-Z) -> (+/-X,-Y).
    */
   nir_def *major = nir_channel(b, q[0], 2);
   nir_def *one = nir_imm_float(b, 1.0f);
   nir_def *neg = nir_imm_float(b, -1.0f);
   nir_def *sign = nir_bcsel(b, nir_flt_imm(b, major, 0.0f), neg, one);
   nir_def *sx = nir_bcsel(b, use_y, one, nir_fneg(b, sign));
   nir_def *sy = nir_bcsel(b, use_y, sign, neg);
   nir_def *orientation = nir_bcsel(b, use_z, nir_vec2(b, sign, neg),
                                   nir_vec2(b, sx, sy));

   /* Differentiate 0.5 * (1 + orientation * st / abs(major)). The
    * quotient correction uses the signed major, even on negative faces.
    */
   nir_def *inv = nir_frcp(b, major);
   nir_def *ratio = nir_fmul(b, nir_trim_vector(b, q[0], 2), inv);
   nir_def *half_inv = nir_fmul_imm(b, nir_fabs(b, inv), 0.5f);
   nir_def *scale = nir_fmul(b, orientation, half_inv);
   for (unsigned i = 1; i < ARRAY_SIZE(q); i++) {
      nir_def *correction = nir_fmul(b, ratio, nir_channel(b, q[i], 2));
      nir_def *d = nir_fsub(b, nir_trim_vector(b, q[i], 2), correction);
      nir_def *grad = nir_fmul(b, scale, d);
      /* A negative zero from a face flip can shift an anisotropic tap. */
      nir_def *zero = nir_imm_vec2(b, 0.0f, 0.0f);
      grad = nir_bcsel(b, nir_feq(b, grad, zero), zero, grad);
      q[i] = nir_pad_vector_imm_int(b, grad, 0, 3);
   }
   params->lod_ddx = q[1];
   params->lod_ddy = q[2];
}

/**
 * \brief Loads the border color bank of an image.
 *
 * Separate samplers have a heap slot for each kind of border color, and the
 * image knows which one it needs. If its descriptor is in memory, load that
 * here so that samples from the same image can share it. Otherwise it is in a
 * shared register, where the backend can read it directly.
 *
 * \param[in] b NIR builder.
 * \param[in] data Shader data.
 * \param[in] tex_elem Image descriptor array element.
 * \param[in] tex_desc_set Image descriptor set.
 * \param[in] tex_binding Image binding.
 * \param[in] smp_desc_set Sampler descriptor set.
 * \param[in] smp_binding Sampler binding.
 * \return The bank, or undef if the backend has to get it.
 */
static nir_def *load_border_bank(nir_builder *b,
                                 const pco_data *data,
                                 nir_def *tex_elem,
                                 unsigned tex_desc_set,
                                 unsigned tex_binding,
                                 unsigned smp_desc_set,
                                 unsigned smp_binding)
{
   const pco_descriptor_set_data *sets = data->common.desc_sets;

   if (tex_desc_set >= ARRAY_SIZE(data->common.desc_sets) ||
       smp_desc_set >= ARRAY_SIZE(data->common.desc_sets) ||
       !sets[tex_desc_set].in_memory ||
       !sets[smp_desc_set].bindings[smp_binding].is_separate_sampler)
      return nir_undef(b, 1, 32);

   const pco_binding_data *image = &sets[tex_desc_set].bindings[tex_binding];
   if (image->offset == ~0U || image->tex_slot_offset == ~0U)
      return nir_undef(b, 1, 32);

   return nir_load_tex_meta_pco(b,
                                1,
                                tex_elem,
                                .desc_set = tex_desc_set,
                                .binding = tex_binding,
                                .component =
                                   PCO_VOLCANIC_IMAGE_META_BORDER_BANK);
}

/**
 * \brief Lowers a texture instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] instr NIR texture instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static unsigned
volcanic_live_sample_components(const nir_def *def,
                                const struct pvr_device_info *dev_info)
{
   if (dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC ||
       def->bit_size != 32 ||
       def->num_components <= 1 ||
       def->num_components > 4)
      return def->num_components;

   nir_component_mask_t read_mask = nir_def_components_read(def);
   if (!read_mask)
      return def->num_components;

   unsigned live_comps = util_last_bit(read_mask);
   return MIN2(live_comps, def->num_components);
}

static bool lower_tex(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   unsigned tex_desc_set;
   unsigned tex_binding;
   pco_unpack_desc(tex->texture_index, &tex_desc_set, &tex_binding);

   unsigned smp_desc_set;
   unsigned smp_binding;
   pco_unpack_desc(tex->sampler_index, &smp_desc_set, &smp_binding);

   bool hw_array_support =
      dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
      !PCO_DEBUG(VOLCANIC_ARRAY_TAO);
   bool hw_int_support =
      PCO_DEBUG(INT_SMP)
         ? PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)
         : false;

   b->cursor = nir_before_instr(&tex->instr);

   /* Process tex sources, build up the smp flags and data words. */
   BITSET_DECLARE(tex_src_set, nir_num_tex_src_types) = { 0 };
   nir_def *tex_srcs[nir_num_tex_src_types];
   pco_smp_params params = {
      .dest_type = tex->dest_type,
      .sampler_dim = tex->sampler_dim,
   };

   for (unsigned s = 0; s < nir_num_tex_src_types; ++s)
      if ((tex_srcs[s] = get_src_def(tex, s)) != NULL)
         BITSET_SET(tex_src_set, s);

   nir_def *tex_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend1)) {
      tex_elem = tex_srcs[nir_tex_src_backend1];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend1);
   }

   nir_def *smp_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend2)) {
      smp_elem = tex_srcs[nir_tex_src_backend2];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend2);
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               tex_elem,
                                               .desc_set = tex_desc_set,
                                               .binding = tex_binding);

   nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                             PCO_IMAGE_META_COUNT,
                                             tex_elem,
                                             .desc_set = tex_desc_set,
                                             .binding = tex_binding);

   if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod)
      return lower_tex_query_basic(b,
                                   tex,
                                   tex_state,
                                   tex_meta,
                                   tex_elem,
                                   tex_desc_set,
                                   tex_binding,
                                   dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC,
                                   data);

   /* Volcanic lowers texelFetch to a non-normalized sample. Even with
    * a combined descriptor, OpImageFetch must ignore the bound sampler's
    * filtering and LOD clamps. Keep the image element, not the sampler.
    */
   if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms)) {
      data->common.uses.point_sampler = true;
      smp_desc_set = smp_binding = PCO_POINT_SAMPLER;
      smp_elem = nir_imm_int(b, 0);
   }

   unsigned smp_flags =
      tex->op == nir_texop_tg4 ? PCO_SMP_STATE_FLAG_GATHER : 0U;
   if (tex->backend_flags & PCO_TEX_BACKEND_FLAG_BARE_SAMPLER)
      smp_flags |= PCO_SMP_STATE_FLAG_BARE_SAMPLER;
   if (tex->backend_flags & PCO_TEX_BACKEND_FLAG_COMBINED)
      smp_flags |= PCO_SMP_STATE_FLAG_COMBINED;

   nir_def *border_bank = load_border_bank(b,
                                           data,
                                           tex_elem,
                                           tex_desc_set,
                                           tex_binding,
                                           smp_desc_set,
                                           smp_binding);

   nir_def *smp_state =
      nir_load_smp_state_pco(b,
                             ROGUE_NUM_TEXSTATE_DWORDS,
                             smp_elem,
                             border_bank,
                             .desc_set = smp_desc_set,
                             .binding = smp_binding,
                             .flags = smp_flags);

   params.tex_state = tex_state;
   params.smp_state = smp_state;

   bool is_cube_array = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
                        tex->is_array;
   bool is_2d_view_of_3d = false;

   /* Special case, override buffers to be 2D. */
   if ((tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) &&
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      assert(!tex_src_is_float(tex, nir_tex_src_coord));

      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      params.sampler_dim = tex->sampler_dim;
      nir_def *index = tex_srcs[nir_tex_src_coord];
      if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
          !data->common.robust_buffer_access) {
         /* Only unguarded accesses need clamping away from row padding. */
         nir_def *elements = nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         nir_def *last = nir_bcsel(b, nir_ieq_imm(b, elements, 0),
                                   nir_imm_int(b, 0),
                                   nir_iadd_imm(b, elements, -1));
         index = nir_umin(b, index, last);
      }
      tex_srcs[nir_tex_src_coord] =
         nir_vec2(b, nir_umod_imm(b, index, PVR_BUFFER_VIEW_WIDTH),
                  nir_udiv_imm(b, index, PVR_BUFFER_VIEW_WIDTH));
   } else if (data->common.image_2d_view_of_3d && tex->op != nir_texop_lod &&
              tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array) {
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      params.sampler_dim = tex->sampler_dim;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                tex_elem,
                                                .desc_set = tex_desc_set,
                                                .binding = tex_binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      if (tex_src_is_float(tex, nir_tex_src_coord))
         z_slice = nir_i2f32(b, z_slice);

      tex_srcs[nir_tex_src_coord] =
         nir_pad_vector(b, tex_srcs[nir_tex_src_coord], 3);
      tex_srcs[nir_tex_src_coord] =
         nir_vector_insert_imm(b, tex_srcs[nir_tex_src_coord], z_slice, 2);

      is_2d_view_of_3d = true;
   }

   assert((BITSET_TEST(tex_src_set, nir_tex_src_bias) +
           BITSET_TEST(tex_src_set, nir_tex_src_lod) +
           BITSET_TEST(tex_src_set, nir_tex_src_ddx)) < 2);

   bool lod_set = false;
   if (BITSET_TEST(tex_src_set, nir_tex_src_bias)) {
      params.lod_bias = tex_src_is_float(tex, nir_tex_src_bias)
                           ? tex_srcs[nir_tex_src_bias]
                           : nir_i2f32(b, tex_srcs[nir_tex_src_bias]);

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_bias);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_lod)) {
      nir_def *lod = tex_srcs[nir_tex_src_lod];
      if (tex_src_is_float(tex, nir_tex_src_lod)) {
         params.lod_replace = lod;
      } else if (nir_src_is_const(nir_src_for_ssa(lod)) &&
                 nir_src_as_int(nir_src_for_ssa(lod)) == 0) {
         params.lod_replace = nir_imm_float(b, 0.0f);
      } else {
         params.lod_replace = nir_i2f32(b, lod);
      }

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_lod);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_ddx)) {
      assert(BITSET_TEST(tex_src_set, nir_tex_src_ddy));
      assert(tex_src_is_float(tex, nir_tex_src_ddx) &&
             tex_src_is_float(tex, nir_tex_src_ddy));

      params.lod_ddx = tex_srcs[nir_tex_src_ddx];
      params.lod_ddy = tex_srcs[nir_tex_src_ddy];

      if (is_2d_view_of_3d) {
         params.lod_ddx = nir_pad_vector(b, params.lod_ddx, 3);
         params.lod_ddx =
            nir_vector_insert_imm(b, params.lod_ddx, nir_imm_int(b, 0), 2);

         params.lod_ddy = nir_pad_vector(b, params.lod_ddy, 3);
         params.lod_ddy =
            nir_vector_insert_imm(b, params.lod_ddy, nir_imm_int(b, 0), 2);
      }

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddx);
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddy);
   }

   /* Disable integer coordinate support if LOD is present due to lack of
    * clamping in this scenario.
    */
   if (lod_set)
      hw_int_support = false;

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   process_coords(b,
                  tex->is_array && tex->op != nir_texop_lod,
                  tex_src_is_float(tex, nir_tex_src_coord),
                  tex_srcs[nir_tex_src_coord],
                  &float_coords,
                  &int_coords,
                  &float_array_index,
                  &int_array_index);

   bool use_int_coords = !tex_src_is_float(tex, nir_tex_src_coord) &&
                         hw_int_support;

   params.int_mode = use_int_coords,

   assert(BITSET_TEST(tex_src_set, nir_tex_src_coord));
   if (BITSET_TEST(tex_src_set, nir_tex_src_coord)) {
      params.coords = use_int_coords ? int_coords : float_coords;
      BITSET_CLEAR(tex_src_set, nir_tex_src_coord);
   }

   /* Only the direction contributes to the footprint. Use the coordinates
    * after process_coords() has split off any array layer.
    */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && params.lod_ddx)
      project_cube_gradients(b, params.coords, &params);

   nir_def *proj = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_projector)) {
      assert(tex_src_is_float(tex, nir_tex_src_projector));
      proj = tex_srcs[nir_tex_src_projector];
      params.proj = use_int_coords ? nir_f2i32(b, proj) : proj;
      BITSET_CLEAR(tex_src_set, nir_tex_src_projector);
   }

   if (tex->op == nir_texop_tg4) {
      assert(!lod_set);
      params.lod_replace = nir_imm_int(b, 0);
      lod_set = true;
   }

   if (!lod_set && is_2d_view_of_3d) {
      params.lod_bias = nir_imm_int(b, 0);
      lod_set = true;
   }

   if (tex->is_array && tex->op != nir_texop_lod &&
       !(dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
         !PCO_DEBUG(VOLCANIC_ARRAY_TAO) && !hw_array_support)) {
      if (hw_array_support) {
         params.array_index = float_array_index;
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max =
            dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
               ? usclib_volcanic_tex_state_array_max(
                    b, nir_channels(b, tex_state, 0xc))
               : usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);
         if (is_cube_array)
            array_index = nir_imul_imm(b, array_index, 6);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   tex_elem,
                                                   .desc_set = tex_desc_set,
                                                   .binding = tex_binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr =
            dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
               ? usclib_volcanic_tex_state_address(
                    b, nir_channels(b, tex_state, 0xc))
               : usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_offset)) {
      params.offset = tex_srcs[nir_tex_src_offset];
      BITSET_CLEAR(tex_src_set, nir_tex_src_offset);
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_ms_index)) {
      params.ms_index = tex_srcs[nir_tex_src_ms_index];
      BITSET_CLEAR(tex_src_set, nir_tex_src_ms_index);
   }

   /* Shadow comparator. */
   nir_def *comparator = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_comparator)) {
      comparator = tex_srcs[nir_tex_src_comparator];

      if (proj)
         comparator = nir_fdiv(b, comparator, proj);

      if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC && tex->is_shadow &&
          (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
           tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) &&
          tex->op != nir_texop_tg4)
         params.dref = comparator;

      BITSET_CLEAR(tex_src_set, nir_tex_src_comparator);
   }

   assert(BITSET_IS_EMPTY(tex_src_set));

   nir_def *result;
   nir_intrinsic_instr *smp;
   switch (tex->op) {
   case nir_texop_lod:
      params.sample_coeffs = true;
      smp = pco_emit_nir_smp(b, &params);
      result =
         lower_tex_query_lod(b, float_coords, &smp->def, &params, data, ctx);
      break;

   case nir_texop_txf:
   case nir_texop_txf_ms:
      params.nncoords = !use_int_coords;
      FALLTHROUGH;

   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txl:
      params.sample_components =
         tex->is_sparse ? tex->def.num_components
                        : volcanic_live_sample_components(&tex->def, dev_info);
      smp = emit_nir_smp_impl(b, &params,
                              dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC);
      result = &smp->def;
      break;

   case nir_texop_tg4:
      params.sample_raw = true;
      params.sample_components = tex->component + 1;
      smp = pco_emit_nir_smp(b, &params);
      result = lower_tex_gather(b, tex, &smp->def);
      break;

   default:
      UNREACHABLE("");
   }

   nir_intrinsic_set_access(smp,
                            (enum gl_access_qualifier)(tex->backend_flags &
                                                       ~PCO_TEX_BACKEND_FLAG_MASK));

   if (tex->is_shadow && !params.dref) {
      nir_def *compare_op =
         nir_load_smp_meta_pco(b,
                               1,
                               smp_elem,
                               .desc_set = smp_desc_set,
                               .binding = smp_binding,
                               .component = PCO_SAMPLER_META_COMPARE_OP);

      /*
       * From the Vulkan 1.4.339 spec, 17.2.4. Depth Compare Operation:
       *
       * "If the image being sampled has an unsigned normalized fixed-point
       * format, then Dref is clamped to [0,1] before the compare operation."
       *
       * -> Clamp the comparator to the range 0.0 - 1.0 for unorm formats.
       */

      /* Volcanic stores hardware IMAGE_WORD2..3 in tex_meta rather than Rogue's
       * PCO_IMAGE_META_PCK_INFO.
       */
      if (dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC) {
         nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
         nir_def *is_unorm = nir_ubitfield_extract_imm(b, pck_info, 8, 1);
         is_unorm = nir_ine_imm(b, is_unorm, 0);

         comparator = nir_bcsel(b, is_unorm, nir_fsat(b, comparator), comparator);
      }

      result = lower_tex_shadow(b, result, comparator, compare_op);
   }
   if (result->num_components < tex->def.num_components)
      result = nir_pad_vector(b, result, tex->def.num_components);
   nir_def_rewrite_uses(&tex->def, result);
   return true;
}

/**
 * \brief Texture lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \param[in] ctx PCO compiler context.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_tex(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };

   return nir_shader_tex_pass(shader,
                              lower_tex,
                              nir_metadata_none,
                              &state);
}

static enum util_format_type nir_type_to_util_type(nir_alu_type nir_type)
{
   switch (nir_alu_type_get_base_type(nir_type)) {
   case nir_type_int:
      return UTIL_FORMAT_TYPE_SIGNED;

   case nir_type_uint:
      return UTIL_FORMAT_TYPE_UNSIGNED;

   case nir_type_float:
      return UTIL_FORMAT_TYPE_FLOAT;

   default:
      break;
   }

   UNREACHABLE("Unsupported nir_alu_type.");
}

static enum pipe_format nir_type_to_pipe_format(nir_alu_type nir_type,
                                                unsigned num_components)
{
   enum util_format_type format_type = nir_type_to_util_type(nir_type);
   unsigned bits = nir_alu_type_get_type_size(nir_type);
   bool pure_integer = format_type != UTIL_FORMAT_TYPE_FLOAT;

   return util_format_get_array(format_type,
                                bits,
                                num_components,
                                false,
                                pure_integer);
}

struct nonatomic_ctx {
   unsigned desc_set;
   unsigned binding;
   bool has_nonatomic_io;
};

static bool check_nonatomic_io(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
      break;

   default:
      return false;
   }

   struct nonatomic_ctx *ctx = cb_data;

   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   unsigned desc_set = nir_scalar_as_uint(scalar);
   if (desc_set != ctx->desc_set)
      return false;

   scalar = nir_scalar_resolved(intr->src[0].ssa, 1);
   unsigned binding = nir_scalar_as_uint(scalar);
   if (binding != ctx->binding)
      return false;

   ctx->has_nonatomic_io = true;

   return false;
}

static bool
image_desc_has_nonatomic_io(nir_shader *shader, unsigned desc_set, unsigned binding)
{
   struct nonatomic_ctx ctx = {
      .desc_set = desc_set,
      .binding = binding,
      .has_nonatomic_io = false,
   };

   nir_shader_intrinsics_pass(shader,
                              check_nonatomic_io,
                              nir_metadata_none,
                              &ctx);

   return ctx.has_nonatomic_io;
}

static nir_def *volcanic_pack_int_image_data(nir_builder *b,
                                             enum pipe_format format,
                                             nir_def *write_data)
{
   const struct util_format_description *desc = util_format_description(format);
   const unsigned nr_chans = desc->nr_channels;
   const bool is_signed = util_format_is_pure_sint(format);
   nir_def *undef = nir_undef(b, 1, 32);

   if (format == PIPE_FORMAT_R10G10B10A2_UINT) {
      nir_def *r = nir_umin_imm(b, nir_channel(b, write_data, 0), 0x3ffU);
      nir_def *g = nir_ishl_imm(b, nir_umin_imm(b, nir_channel(b, write_data, 1), 0x3ffU), 10);
      nir_def *bl = nir_ishl_imm(b, nir_umin_imm(b, nir_channel(b, write_data, 2), 0x3ffU), 20);
      nir_def *a = nir_ishl_imm(b, nir_umin_imm(b, nir_channel(b, write_data, 3), 0x3U), 30);
      nir_def *p = nir_ior(b, nir_ior(b, r, g), nir_ior(b, bl, a));
      return nir_vec4(b, p, undef, undef, undef);
   }

   const unsigned bits = desc->channel[0].size;
   assert(bits == 8U || bits == 16U);
   const int32_t smin = (bits == 8U) ? -128 : -32768;
   const int32_t smax = (bits == 8U) ? 127 : 32767;
   const uint32_t mask = (bits == 8U) ? 0xffU : 0xffffU;

   nir_def *ch[4];
   for (unsigned i = 0; i < 4U; i++) {
      if (i >= nr_chans) {
         ch[i] = nir_imm_int(b, 0);
      } else {
         nir_def *v = nir_channel(b, write_data, i);
         if (is_signed)
            v = nir_iand_imm(b, nir_imax_imm(b, nir_imin_imm(b, v, smax), smin), mask);
         else
            v = nir_umin_imm(b, v, mask);
         ch[i] = v;
      }
   }

   if (bits == 8U) {
      nir_def *dw0 = nir_ior(b,
                             nir_ior(b, ch[0], nir_ishl_imm(b, ch[1], 8)),
                             nir_ior(b, nir_ishl_imm(b, ch[2], 16),
                                     nir_ishl_imm(b, ch[3], 24)));
      return nir_vec4(b, dw0, undef, undef, undef);
   }

   nir_def *dw0 = nir_ior(b, ch[0], nir_ishl_imm(b, ch[1], 16));
   nir_def *dw1 = nir_ior(b, ch[2], nir_ishl_imm(b, ch[3], 16));
   return nir_vec4(b, dw0, dw1, undef, undef);
}

/* Packs data for a texel of the given size to all formats it may have, and
 * selects the right one. Common formats are those with PVR_PCK_INFO_STORE_*.
 */
static nir_def *volcanic_pack_formatless(nir_builder *b,
                                         nir_def *write_data,
                                         nir_def *pck_format,
                                         unsigned size,
                                         bool common)
{
   static const struct {
      enum pco_pck_format format;
      uint8_t sizes;
      bool scale;
      bool split;
      bool common;
   } packs[] = {
      { PCO_PCK_FORMAT_U8888, 1U | 2U | 4U, .scale = true, .common = true },
      { PCO_PCK_FORMAT_F16F16, 2U | 4U | 8U, .split = true, .common = true },
      { PCO_PCK_FORMAT_F111110, 4U, .common = true },
      { PCO_PCK_FORMAT_S8888, 1U | 2U | 4U, .scale = true },
      { PCO_PCK_FORMAT_U1616, 2U | 4U | 8U, .scale = true, .split = true },
      { PCO_PCK_FORMAT_S1616, 2U | 4U | 8U, .scale = true, .split = true },
      { PCO_PCK_FORMAT_U1010102, 4U, .scale = true },
      { PCO_PCK_FORMAT_S1010102, 4U, .scale = true },
   };
   nir_def *dwords[4];

   for (unsigned i = 0; i < DIV_ROUND_UP(size, 4U); i++) {
      /* 32-bit channels are stored as they are. */
      dwords[i] = size >= 4U ? nir_channel(b, write_data, i) : NULL;

      for (unsigned p = 0; p < ARRAY_SIZE(packs); p++) {
         if (!(packs[p].sizes & size) || packs[p].common != common)
            continue;

         nir_def *src = (packs[p].split && (i > 0U || size == 8U))
                           ? nir_channels(b, write_data, 0b0011 << (2U * i))
                           : write_data;
         nir_def *packed = nir_pck_prog_pco(b,
                                            src,
                                            nir_imm_int(b, packs[p].format),
                                            .scale = packs[p].scale);
         packed = nir_channel(b, packed, 0);
         dwords[i] = !dwords[i]
                        ? packed
                        : nir_bcsel(b,
                                    nir_ieq_imm(b, pck_format, packs[p].format),
                                    packed,
                                    dwords[i]);
      }
   }

   return nir_vec(b, dwords, DIV_ROUND_UP(size, 4U));
}

/* The same for the integer formats with PVR_PCK_INFO_INT_BITS_*. */
static nir_def *volcanic_pack_formatless_int(nir_builder *b,
                                             nir_def *write_data,
                                             nir_def *pck_info,
                                             unsigned size,
                                             bool is_signed)
{
   static const struct {
      uint8_t size;
      uint8_t bits;
      enum pipe_format format;
      enum pipe_format signed_format;
   } packs[] = {
      { 2U, 8U, PIPE_FORMAT_R8G8_UINT, PIPE_FORMAT_R8G8_SINT },
      { 4U, 8U, PIPE_FORMAT_R8G8B8A8_UINT, PIPE_FORMAT_R8G8B8A8_SINT },
      { 4U, 16U, PIPE_FORMAT_R16G16_UINT, PIPE_FORMAT_R16G16_SINT },
      { 4U, 10U, PIPE_FORMAT_R10G10B10A2_UINT, PIPE_FORMAT_NONE },
      { 8U, 16U, PIPE_FORMAT_R16G16B16A16_UINT, PIPE_FORMAT_R16G16B16A16_SINT },
   };
   nir_def *int_bits = nir_ubitfield_extract_imm(b,
                                                 pck_info,
                                                 PVR_PCK_INFO_INT_BITS_OFFSET,
                                                 PVR_PCK_INFO_INT_BITS_LENGTH);
   nir_def *result = NULL;

   for (unsigned p = 0; p < ARRAY_SIZE(packs); p++) {
      const enum pipe_format format =
         is_signed ? packs[p].signed_format : packs[p].format;
      if (packs[p].size != size || format == PIPE_FORMAT_NONE)
         continue;

      nir_def *packed = volcanic_pack_int_image_data(b, format, write_data);
      packed = nir_trim_vector(b, packed, DIV_ROUND_UP(size, 4U));
      result = !result ? packed
                       : nir_bcsel(b,
                                   nir_ieq_imm(b, int_bits, packs[p].bits),
                                   packed,
                                   result);
   }

   return result ? result : nir_trim_vector(b, write_data, DIV_ROUND_UP(size, 4U));
}

struct volcanic_formatless_store {
   pco_smp_params params;
   nir_def *pck_info;
   enum gl_access_qualifier access;
};

static void volcanic_store_texel(nir_builder *b,
                                 const struct volcanic_formatless_store *store,
                                 nir_def *pck_format,
                                 unsigned size,
                                 bool common)
{
   pco_smp_params params = store->params;
   const nir_alu_type base_type = nir_alu_type_get_base_type(params.dest_type);

   if (base_type == nir_type_float) {
      assert(pck_format != NULL);
      params.write_data = volcanic_pack_formatless(b,
                                                   params.write_data,
                                                   pck_format,
                                                   size,
                                                   common);
   } else if (!common) {
      params.write_data = volcanic_pack_formatless_int(b,
                                                       params.write_data,
                                                       store->pck_info,
                                                       size,
                                                       base_type == nir_type_int);
   } else {
      params.write_data =
         nir_trim_vector(b, params.write_data, DIV_ROUND_UP(size, 4U));
   }
   params.write_bytes = size;
   nir_intrinsic_instr *smp = pco_emit_nir_smp(b, &params);
   nir_intrinsic_set_access(smp, store->access);
}

/* Stores to an image whose format is only known from its descriptor. Each
 * branch has a high cost even if all instances take the same way, so get to the
 * store with as few of them as possible.
 */
static void
volcanic_store_formatless_group(nir_builder *b,
                                const struct volcanic_formatless_store *stores,
                                unsigned count)
{
   assert(count >= 1U);
   nir_def *pck_info = stores[0].pck_info;
   bool need_pck_format = false;
   for (unsigned s = 0; s < count; s++) {
      if (nir_alu_type_get_base_type(stores[s].params.dest_type) == nir_type_float) {
         need_pck_format = true;
         break;
      }
   }
   nir_def *pck_format =
      need_pck_format ? nir_ubitfield_extract_imm(b,
                                                  pck_info,
                                                  PVR_PCK_INFO_FORMAT_OFFSET,
                                                  PVR_PCK_INFO_FORMAT_LENGTH)
                      : NULL;

   nir_push_if(b, nir_test_mask(b, pck_info, PVR_PCK_INFO_STORE_LARGE_BIT));
   {
      nir_push_if(b, nir_test_mask(b, pck_info, PVR_PCK_INFO_STORE_DOUBLE_BIT));
      for (unsigned s = 0; s < count; s++)
         volcanic_store_texel(b, &stores[s], pck_format, 8U, true);
      nir_push_else(b, NULL);
      for (unsigned s = 0; s < count; s++)
         volcanic_store_texel(b, &stores[s], pck_format, 4U, true);
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      nir_push_if(b, nir_test_mask(b, pck_info, PVR_PCK_INFO_STORE_BYTE_BIT));
      for (unsigned s = 0; s < count; s++)
         volcanic_store_texel(b, &stores[s], pck_format, 1U, true);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_test_mask(b, pck_info, PVR_PCK_INFO_STORE_DOUBLE_BIT));
      for (unsigned s = 0; s < count; s++)
         volcanic_store_texel(b, &stores[s], pck_format, 2U, true);
      nir_push_else(b, NULL);
      {
         /* Other formats. Null images have no size, so nothing gets stored. */
         static const uint8_t sizes[] = { 16U, 4U, 8U, 2U, 1U };
         nir_def *texel_size = nir_ubitfield_extract_imm(b,
                                                         pck_info,
                                                         PVR_PCK_INFO_BYTES_OFFSET,
                                                         PVR_PCK_INFO_BYTES_LENGTH);
         for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++) {
            nir_push_if(b, nir_ieq_imm(b, texel_size, sizes[i]));
            for (unsigned s = 0; s < count; s++)
               volcanic_store_texel(b, &stores[s], pck_format, sizes[i], false);
            if (i + 1U < ARRAY_SIZE(sizes))
               nir_push_else(b, NULL);
         }
         for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++)
            nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static void
volcanic_store_formatless(nir_builder *b,
                          const struct volcanic_formatless_store *store)
{
   volcanic_store_formatless_group(b, store, 1U);
}

static bool
volcanic_formatless_store_eligible(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_image_deref_store)
      return false;
   if (nir_intrinsic_format(intr) != PIPE_FORMAT_NONE)
      return false;
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   if (dim == GLSL_SAMPLER_DIM_MS || dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      return false;
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   if (access & (ACCESS_COHERENT | ACCESS_VOLATILE))
      return false;
   return intr->num_components == 4 && intr->src[3].ssa->num_components == 4;
}

static bool
volcanic_same_formatless_image(const nir_intrinsic_instr *a,
                               const nir_intrinsic_instr *b)
{
   if (nir_intrinsic_image_dim(a) != nir_intrinsic_image_dim(b) ||
       nir_intrinsic_image_array(a) != nir_intrinsic_image_array(b))
      return false;

   const nir_scalar sa0 = nir_scalar_resolved(a->src[0].ssa, 0);
   const nir_scalar sb0 = nir_scalar_resolved(b->src[0].ssa, 0);
   const nir_scalar sa1 = nir_scalar_resolved(a->src[0].ssa, 1);
   const nir_scalar sb1 = nir_scalar_resolved(b->src[0].ssa, 1);
   if (!nir_scalar_is_const(sa0) || !nir_scalar_is_const(sb0) ||
       !nir_scalar_is_const(sa1) || !nir_scalar_is_const(sb1))
      return false;
   if (nir_scalar_as_uint(sa0) != nir_scalar_as_uint(sb0) ||
       nir_scalar_as_uint(sa1) != nir_scalar_as_uint(sb1))
      return false;

   return nir_scalar_equal(nir_scalar_resolved(a->src[0].ssa, 2),
                           nir_scalar_resolved(b->src[0].ssa, 2));
}

static bool
volcanic_tex_may_alias_image(const nir_tex_instr *tex,
                             unsigned desc_set,
                             unsigned binding)
{
   unsigned tex_desc_set, tex_binding;
   pco_unpack_desc(tex->texture_index, &tex_desc_set, &tex_binding);
   return tex_desc_set == desc_set && tex_binding == binding;
}

static bool
volcanic_is_global_shmem_addr(nir_def *addr_def)
{
   nir_scalar addr = nir_scalar_resolved(addr_def, 0);
   if (!nir_scalar_is_alu(addr) || nir_scalar_alu_op(addr) != nir_op_uadd64_32)
      return false;
   nir_scalar base = nir_scalar_chase_alu_src(addr, 0);
   return nir_scalar_is_intrinsic(base) &&
          nir_scalar_intrinsic_op(base) == nir_intrinsic_load_shared_base_ptr;
}

static bool
volcanic_instr_blocks_store_group(const nir_instr *instr,
                                  unsigned desc_set,
                                  unsigned binding)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
   case nir_instr_type_phi:
      return false;

   case nir_instr_type_tex:
      return volcanic_tex_may_alias_image(nir_instr_as_tex(instr),
                                          desc_set, binding);

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ssbo_bounded_pco:
      case nir_intrinsic_load_ssbo_block_pco:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_vulkan_descriptor:
      case nir_intrinsic_vulkan_resource_index:
      case nir_intrinsic_vulkan_resource_reindex:
      case nir_intrinsic_load_tex_state_pco:
      case nir_intrinsic_load_tex_meta_pco:
      case nir_intrinsic_load_smp_state_pco:
      case nir_intrinsic_load_shared:
      case nir_intrinsic_store_shared:
      case nir_intrinsic_load_cluster_num_pco:
      case nir_intrinsic_load_slot_num_pco:
      case nir_intrinsic_load_shared_base_ptr:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_subgroup_id:
      case nir_intrinsic_load_num_subgroups:
      case nir_intrinsic_load_subgroup_size:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_barycentric_centroid:
      case nir_intrinsic_load_barycentric_sample:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_input:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_get_ubo_size:
      case nir_intrinsic_get_ssbo_size:
         return false;
      case nir_intrinsic_load_global_2x32:
         return (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT)) ||
                !volcanic_is_global_shmem_addr(intr->src[0].ssa);
      case nir_intrinsic_store_global_2x32:
         return (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT)) ||
                !volcanic_is_global_shmem_addr(intr->src[1].ssa);
      case nir_intrinsic_load_ssbo:
         return !nir_intrinsic_can_reorder(intr);
      default:
         return true;
      }
   }

   default:
      return true;
   }
}

static bool
volcanic_cf_list_blocks_store_group(const struct exec_list *cf_list,
                                    unsigned desc_set,
                                    unsigned binding)
{
   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr (instr, nir_cf_node_as_block(node)) {
            if (volcanic_instr_blocks_store_group(instr, desc_set, binding))
               return true;
         }
      } else if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         if (volcanic_cf_list_blocks_store_group(&nif->then_list,
                                                 desc_set, binding) ||
             volcanic_cf_list_blocks_store_group(&nif->else_list,
                                                 desc_set, binding))
            return true;
      } else {
         return true;
      }
   }
   return false;
}

static void
volcanic_prep_formatless_store(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               struct state *state,
                               nir_def *tex_state,
                               nir_def *smp_state,
                               nir_def *tex_meta,
                               nir_def *pck_info,
                               struct volcanic_formatless_store *out)
{
   pco_data *data = state->data;
   enum glsl_sampler_dim image_dim = nir_intrinsic_image_dim(intr);
   bool is_array = nir_intrinsic_image_array(intr);
   nir_def *coords = nir_trim_vector(b, intr->src[1].ssa,
                                     nir_image_intrinsic_coord_components(intr));
   nir_def *write_data = intr->src[3].ssa;
   nir_alu_type type = nir_intrinsic_src_type(intr);
   bool hw_array_support = !PCO_DEBUG(VOLCANIC_ARRAY_TAO);

   if (data->common.image_sliced_view_of_3d &&
       image_dim == GLSL_SAMPLER_DIM_3D) {
      nir_def *z_slice_pck = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
      nir_def *z_offset = nir_ubitfield_extract_imm(b,
                                                    z_slice_pck,
                                                    PVR_SLICED_VIEW_OFFSET_OFFSET,
                                                    PVR_SLICED_VIEW_OFFSET_LENGTH);
      nir_def *z = nir_iadd(b, nir_channel(b, coords, 2), z_offset);
      coords = nir_vector_insert_imm(b, coords, z, 2);
   }

   if (image_dim == GLSL_SAMPLER_DIM_BUF && !data->common.robust_buffer_access) {
      nir_def *elements = nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
      nir_def *last = nir_bcsel(b, nir_ieq_imm(b, elements, 0),
                                nir_imm_int(b, 0),
                                nir_iadd_imm(b, elements, -1));
      coords = nir_umin(b, coords, last);
   }

   if (image_dim == GLSL_SAMPLER_DIM_BUF) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      coords = nir_vec2(b,
                        nir_umod_imm(b, coords, PVR_BUFFER_VIEW_WIDTH),
                        nir_udiv_imm(b, coords, PVR_BUFFER_VIEW_WIDTH));
   } else if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      is_array = true;
   } else if (data->common.image_2d_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_2D && !is_array) {
      image_dim = GLSL_SAMPLER_DIM_3D;
      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, z_slice, 2);
   }

   nir_def *float_coords, *int_coords, *float_array_index, *int_array_index;
   process_coords(b, is_array, false, coords, &float_coords, &int_coords,
                  &float_array_index, &int_array_index);

   pco_smp_params params = {
      .tex_state = tex_state,
      .smp_state = smp_state,
      .dest_type = type,
      .sampler_dim = image_dim,
      .nncoords = false,
      .coords = int_coords,
      .write_data = write_data,
      .int_mode = true,
   };

   if (is_array) {
      if (hw_array_support) {
         params.array_index = int_array_index;
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);
         nir_def *array_max =
            usclib_volcanic_tex_state_array_max(b, nir_channels(b, tex_state, 0xc));
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);
         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);
         nir_def *array_offset = nir_imul(b, array_index, array_stride);
         nir_def *base_addr =
            usclib_volcanic_tex_state_address(b, nir_channels(b, tex_state, 0xc));
         nir_def *addr = nir_uadd64_32(b,
                                       nir_channel(b, base_addr, 0),
                                       nir_channel(b, base_addr, 1),
                                       array_offset);
         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);
         data->common.uses.usclib = true;
      }
   }

   *out = (struct volcanic_formatless_store){
      .params = params,
      .pck_info = pck_info,
      .access = nir_intrinsic_access(intr),
   };
}

struct volcanic_store_group {
   unsigned count;
   nir_intrinsic_instr **intrs;
};

static bool
volcanic_record_store_group(nir_function_impl *impl,
                            struct util_dynarray *groups,
                            struct util_dynarray *group)
{
   const unsigned count = util_dynarray_num_elements(group, nir_intrinsic_instr *);
   if (count >= 2U) {
      struct volcanic_store_group *rec =
         util_dynarray_grow(groups, struct volcanic_store_group, 1);
      rec->count = count;
      rec->intrs = ralloc_array(impl, nir_intrinsic_instr *, count);
      memcpy(rec->intrs, util_dynarray_begin(group),
             count * sizeof(nir_intrinsic_instr *));
   }
   util_dynarray_clear(group);
   return count >= 2U;
}

static bool
volcanic_emit_store_group(nir_function_impl *impl,
                          struct state *state,
                          const struct volcanic_store_group *rec)
{
   const unsigned count = rec->count;
   nir_intrinsic_instr **intrs = rec->intrs;
   nir_intrinsic_instr *first = intrs[0];
   nir_intrinsic_instr *last = intrs[count - 1U];
   const unsigned desc_set =
      nir_scalar_as_uint(nir_scalar_resolved(first->src[0].ssa, 0));
   const unsigned binding =
      nir_scalar_as_uint(nir_scalar_resolved(first->src[0].ssa, 1));

   nir_builder b = nir_builder_at(nir_before_instr(&last->instr));
   nir_def *elem = nir_channel(&b, first->src[0].ssa, 2);
   nir_def *tex_state = nir_load_tex_state_pco(&b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               elem,
                                               .desc_set = desc_set,
                                               .binding = binding);
   nir_def *tex_meta = nir_load_tex_meta_pco(&b,
                                             PCO_IMAGE_META_COUNT,
                                             elem,
                                             .desc_set = desc_set,
                                             .binding = binding);
   nir_def *smp_state = nir_load_smp_state_pco(&b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               nir_imm_int(&b, 0),
                                               nir_undef(&b, 1, 32),
                                               .desc_set = PCO_POINT_SAMPLER,
                                               .binding = PCO_POINT_SAMPLER);
   nir_def *pck_info = nir_channel(&b, tex_meta, PCO_IMAGE_META_PCK_INFO);

   struct volcanic_formatless_store *stores =
      ralloc_array(impl, struct volcanic_formatless_store, count);
   for (unsigned i = 0; i < count; i++) {
      volcanic_prep_formatless_store(&b, intrs[i], state, tex_state, smp_state,
                                     tex_meta, pck_info, &stores[i]);
   }
   volcanic_store_formatless_group(&b, stores, count);
   ralloc_free(stores);

   for (unsigned i = 0; i < count; i++)
      nir_instr_remove(&intrs[i]->instr);

   return true;
}

static nir_intrinsic_instr *
volcanic_guarded_formatless_store(const nir_if *nif)
{
   foreach_list_typed (nir_cf_node, node, node, &nif->else_list) {
      if (node->type != nir_cf_node_block)
         return NULL;
      if (!exec_list_is_empty(&nir_cf_node_as_block(node)->instr_list))
         return NULL;
   }

   nir_intrinsic_instr *found = NULL;
   foreach_list_typed (nir_cf_node, node, node, &nif->then_list) {
      if (node->type != nir_cf_node_block)
         return NULL;
      nir_foreach_instr (instr, nir_cf_node_as_block(node)) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!found && volcanic_formatless_store_eligible(intr)) {
               const nir_scalar s0 = nir_scalar_resolved(intr->src[0].ssa, 0);
               const nir_scalar s1 = nir_scalar_resolved(intr->src[0].ssa, 1);
               if (nir_scalar_is_const(s0) && nir_scalar_is_const(s1)) {
                  found = intr;
                  continue;
               }
            }
         }
         return NULL;
      }
   }
   return found;
}

static void
volcanic_scan_cf_list_for_stores(nir_function_impl *impl,
                                 const struct exec_list *cf_list,
                                 struct util_dynarray *groups,
                                 struct util_dynarray *group)
{
   nir_intrinsic_instr *anchor = NULL;
   nir_scalar anchor_cond = { 0 };
   bool anchor_guarded = false;
   unsigned desc_set = 0U, binding = 0U;
   util_dynarray_clear(group);

   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr (instr, nir_cf_node_as_block(node)) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (volcanic_formatless_store_eligible(intr)) {
                  const nir_scalar s0 = nir_scalar_resolved(intr->src[0].ssa, 0);
                  const nir_scalar s1 = nir_scalar_resolved(intr->src[0].ssa, 1);
                  if (nir_scalar_is_const(s0) && nir_scalar_is_const(s1)) {
                     if (!anchor) {
                        anchor = intr;
                        anchor_guarded = false;
                        desc_set = nir_scalar_as_uint(s0);
                        binding = nir_scalar_as_uint(s1);
                        util_dynarray_append(group, intr);
                        continue;
                     }
                     if (!anchor_guarded && volcanic_same_formatless_image(anchor, intr)) {
                        util_dynarray_append(group, intr);
                        continue;
                     }
                     volcanic_record_store_group(impl, groups, group);
                     anchor = intr;
                     anchor_guarded = false;
                     desc_set = nir_scalar_as_uint(s0);
                     binding = nir_scalar_as_uint(s1);
                     util_dynarray_append(group, intr);
                     continue;
                  }
               }
            }

            if (anchor && volcanic_instr_blocks_store_group(instr, desc_set,
                                                            binding)) {
               volcanic_record_store_group(impl, groups, group);
               anchor = NULL;
            }
         }
      } else if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         nir_intrinsic_instr *guarded = volcanic_guarded_formatless_store(nif);
         if (guarded) {
            const nir_scalar cond =
               nir_scalar_chase_movs(nir_get_scalar(nif->condition.ssa, 0));
            const nir_scalar s0 = nir_scalar_resolved(guarded->src[0].ssa, 0);
            const nir_scalar s1 = nir_scalar_resolved(guarded->src[0].ssa, 1);
            if (!anchor) {
               anchor = guarded;
               anchor_guarded = true;
               anchor_cond = cond;
               desc_set = nir_scalar_as_uint(s0);
               binding = nir_scalar_as_uint(s1);
               util_dynarray_append(group, guarded);
               continue;
            }
            if (anchor_guarded && nir_scalar_equal(anchor_cond, cond) &&
                volcanic_same_formatless_image(anchor, guarded)) {
               util_dynarray_append(group, guarded);
               continue;
            }
            volcanic_record_store_group(impl, groups, group);
            anchor = guarded;
            anchor_guarded = true;
            anchor_cond = cond;
            desc_set = nir_scalar_as_uint(s0);
            binding = nir_scalar_as_uint(s1);
            util_dynarray_append(group, guarded);
            continue;
         }
         if (anchor &&
             !volcanic_cf_list_blocks_store_group(&nif->then_list, desc_set,
                                                  binding) &&
             !volcanic_cf_list_blocks_store_group(&nif->else_list, desc_set,
                                                  binding)) {
            continue;
         }
         if (anchor) {
            volcanic_record_store_group(impl, groups, group);
            anchor = NULL;
         }
         struct util_dynarray sub = UTIL_DYNARRAY_INIT;
         volcanic_scan_cf_list_for_stores(impl, &nif->then_list, groups, &sub);
         volcanic_scan_cf_list_for_stores(impl, &nif->else_list, groups, &sub);
         util_dynarray_fini(&sub);
      } else if (node->type == nir_cf_node_loop) {
         if (anchor) {
            volcanic_record_store_group(impl, groups, group);
            anchor = NULL;
         }
         struct util_dynarray sub = UTIL_DYNARRAY_INIT;
         volcanic_scan_cf_list_for_stores(impl, &nir_cf_node_as_loop(node)->body,
                                          groups, &sub);
         util_dynarray_fini(&sub);
      }
   }

   if (anchor)
      volcanic_record_store_group(impl, groups, group);
}

static bool
volcanic_share_formatless_image_stores(nir_shader *shader, struct state *state)
{
   bool progress = false;
   struct util_dynarray group = UTIL_DYNARRAY_INIT;
   struct util_dynarray groups = UTIL_DYNARRAY_INIT;

   nir_foreach_function_impl (impl, shader) {
      util_dynarray_clear(&groups);
      volcanic_scan_cf_list_for_stores(impl, &impl->body, &groups, &group);

      bool impl_progress = false;
      util_dynarray_foreach (&groups, struct volcanic_store_group, rec) {
         impl_progress |= volcanic_emit_store_group(impl, state, rec);
         ralloc_free(rec->intrs);
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   util_dynarray_fini(&groups);
   util_dynarray_fini(&group);
   return progress;
}

static bool
lower_image(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   b->cursor = nir_before_instr(&intr->instr);

   bool ia = false;
   nir_def *lod = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
      lod = intr->src[3].ssa;
      break;

   case nir_intrinsic_image_deref_store:
      lod = intr->src[4].ssa;
      break;

   case nir_intrinsic_image_deref_size:
      lod = intr->src[1].ssa;
      break;

   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      lod = nir_imm_int(b, 0);
      break;

   case nir_intrinsic_image_deref_input_attachment_load:
   case nir_intrinsic_image_deref_depth_input_attachment_load:
   case nir_intrinsic_image_deref_stencil_input_attachment_load:
      ia = true;
      lod = nir_imm_int(b, 0);
      break;

   default:
      return false;
   }

   enum glsl_sampler_dim image_dim = nir_intrinsic_image_dim(intr);
   bool is_array = nir_intrinsic_image_array(intr);
   enum pipe_format format = nir_intrinsic_format(intr);

   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   unsigned desc_set = nir_scalar_as_uint(scalar);

   scalar = nir_scalar_resolved(intr->src[0].ssa, 1);
   unsigned binding = nir_scalar_as_uint(scalar);

   nir_def *elem = nir_channel(b, intr->src[0].ssa, 2);

   if (intr->intrinsic == nir_intrinsic_image_deref_size) {
      if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(intr->def.num_components == 1);
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         nir_def *buf_elems =
            nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         nir_def_rewrite_uses(&intr->def, buf_elems);
         nir_instr_remove(&intr->instr);
         return true;
      }

      nir_def *tex_state = nir_load_tex_state_pco(b,
                                                  ROGUE_NUM_TEXSTATE_DWORDS,
                                                  elem,
                                                  .desc_set = desc_set,
                                                  .binding = binding);

      nir_def *num_comps = nir_imm_int(b, intr->def.num_components);
      nir_def *dim = nir_imm_int(b, image_dim);
      nir_def *is_array_ = nir_imm_bool(b, is_array);
      nir_def *is_image = nir_imm_bool(b, true);
      nir_def *size_comps;
      if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
         nir_def *tex_word2 = nir_load_tex_meta_pco(b,
                                                    2U,
                                                    elem,
                                                    .desc_set = desc_set,
                                                    .binding = binding);
         size_comps =
            usclib_volcanic_tex_state_size(b,
                                           nir_channels(b, tex_state, 0x3),
                                           nir_channels(b, tex_state, 0xc),
                                           tex_word2,
                                           num_comps,
                                           dim,
                                           is_array_,
                                           is_image,
                                           lod);
      } else {
         size_comps = usclib_tex_state_size(b,
                                            tex_state,
                                            num_comps,
                                            dim,
                                            is_array_,
                                            is_image,
                                            lod);
      }

      data->common.uses.usclib = true;

      nir_def *image_size =
         nir_trim_vector(b, size_comps, intr->def.num_components);

      if (data->common.image_sliced_view_of_3d &&
          image_dim == GLSL_SAMPLER_DIM_3D) {
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *z_slice_pck =
            nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
         nir_def *z_count =
            nir_ubitfield_extract_imm(b,
                                      z_slice_pck,
                                      PVR_SLICED_VIEW_COUNT_OFFSET,
                                      PVR_SLICED_VIEW_COUNT_LENGTH);
         image_size = nir_vector_insert_imm(b, image_size, z_count, 2);
      }

      nir_def_rewrite_uses(&intr->def, image_size);
      nir_instr_remove(&intr->instr);
      return true;
   }

   bool is_load = intr->intrinsic == nir_intrinsic_image_deref_load ||
      intr->intrinsic == nir_intrinsic_image_deref_input_attachment_load ||
      intr->intrinsic == nir_intrinsic_image_deref_depth_input_attachment_load ||
      intr->intrinsic == nir_intrinsic_image_deref_stencil_input_attachment_load;
   nir_alu_type type = nir_type_invalid;
   if (is_load)
      type = nir_intrinsic_dest_type(intr);
   else if (intr->intrinsic == nir_intrinsic_image_deref_store)
      type = nir_intrinsic_src_type(intr);

   bool msaa = image_dim == GLSL_SAMPLER_DIM_MS ||
               image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;

   nir_def *coords = intr->src[1].ssa;
   nir_def *sample_index = msaa ? intr->src[2].ssa : NULL;

   nir_def *write_data = intr->intrinsic == nir_intrinsic_image_deref_store
                            ? intr->src[3].ssa
                            : NULL;

   bool hw_array_support =
      dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
      !PCO_DEBUG(VOLCANIC_ARRAY_TAO);
   bool hw_int_support =
      PCO_DEBUG(INT_SMP)
         ? PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)
         : false;

    if (data->common.image_sliced_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_3D) {
      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice_pck = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
      nir_def *z_offset =
         nir_ubitfield_extract_imm(b,
               z_slice_pck,
               PVR_SLICED_VIEW_OFFSET_OFFSET,
               PVR_SLICED_VIEW_OFFSET_LENGTH);

      nir_def *z = nir_channel(b, coords, 2);
      z = nir_iadd(b, z, z_offset);
      coords = nir_vector_insert_imm(b, coords, z, 2);
   }

   nir_def *formatless_pck_info = NULL;
   unsigned typed_write_bytes = 0U;
   if (write_data) {
      assert(intr->num_components == 4);
      assert(write_data->num_components == 4);

      if (format != PIPE_FORMAT_NONE) {
         typed_write_bytes = util_format_get_blocksize(format);
         const struct util_format_description *desc =
            util_format_description(format);

         enum pipe_format data_format =
            nir_type_to_pipe_format(type, desc->nr_channels);

         if (format != data_format) {
            bool scale = false;
            bool roundzero = false;
            bool split = false;
            enum pco_pck_format pck_format =
               pco_pipe_to_pck_format(format, &scale, &roundzero, &split);

            if (pck_format != ~0) {
               if (split) {
                  nir_def *lower =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b0011),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);
                  nir_def *upper =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b1100),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);

                  if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
                     nir_def *undef = nir_undef(b, 1, 32);
                     write_data = nir_vec4(b,
                                           nir_channel(b, lower, 0),
                                           nir_channel(b, upper, 0),
                                           undef,
                                           undef);
                  } else {
                     write_data = nir_vec4(b,
                                           nir_channel(b, lower, 0),
                                           nir_channel(b, lower, 1),
                                           nir_channel(b, upper, 0),
                                           nir_channel(b, upper, 1));
                  }
               } else {
                  write_data = nir_pck_prog_pco(b,
                                                write_data,
                                                nir_imm_int(b, pck_format),
                                                .scale = scale,
                                                .roundzero = roundzero);
               }
            } else if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
                       util_format_is_pure_integer(format)) {
               write_data = volcanic_pack_int_image_data(b, format, write_data);
            }
         }
      } else {
         /* Formatless write. */
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);

         if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
            /* Packed in volcanic_store_formatless(). */
            formatless_pck_info = pck_info;
         } else {
            nir_def *pck_format =
               nir_ubitfield_extract_imm(b,
                                         pck_info,
                                         PVR_PCK_INFO_FORMAT_OFFSET,
                                         PVR_PCK_INFO_FORMAT_LENGTH);
            nir_def *pck_skip = nir_ieq_imm(b, pck_format, PVR_PCK_FORMAT_INVALID);
            nir_def *pck_split =
               nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SPLIT_OFFSET, 1);
            pck_split = nir_ine_imm(b, pck_split, 0);
            nir_def *pck_scale =
               nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SCALE_OFFSET, 1);
            pck_scale = nir_ine_imm(b, pck_scale, 0);

            nir_def *write_data_scale =
               nir_pck_prog_pco(b, write_data, pck_format, .scale = true);
            nir_def *write_data_noscale =
               nir_pck_prog_pco(b, write_data, pck_format, .scale = false);

            nir_def *split_lower_scale =
               nir_pck_prog_pco(b,
                                nir_channels(b, write_data, 0b0011),
                                pck_format,
                                .scale = true);
            nir_def *split_upper_scale =
               nir_pck_prog_pco(b,
                                nir_channels(b, write_data, 0b1100),
                                pck_format,
                                .scale = true);
            nir_def *write_data_split_scale =
               nir_vec4(b,
                        nir_channel(b, split_lower_scale, 0),
                        nir_channel(b, split_lower_scale, 1),
                        nir_channel(b, split_upper_scale, 0),
                        nir_channel(b, split_upper_scale, 1));

            nir_def *split_lower_noscale =
               nir_pck_prog_pco(b,
                                nir_channels(b, write_data, 0b0011),
                                pck_format,
                                .scale = false);
            nir_def *split_upper_noscale =
               nir_pck_prog_pco(b,
                                nir_channels(b, write_data, 0b1100),
                                pck_format,
                                .scale = false);
            nir_def *write_data_split_noscale =
               nir_vec4(b,
                        nir_channel(b, split_lower_noscale, 0),
                        nir_channel(b, split_lower_noscale, 1),
                        nir_channel(b, split_upper_noscale, 0),
                        nir_channel(b, split_upper_noscale, 1));

            nir_def *write_data_split = nir_bcsel(b,
                                                  pck_scale,
                                                  write_data_split_scale,
                                                  write_data_split_noscale);

            nir_def *write_data_unsplit =
               nir_bcsel(b, pck_scale, write_data_scale, write_data_noscale);

            write_data = nir_bcsel(
               b,
               pck_skip,
               write_data,
               nir_bcsel(b, pck_split, write_data_split, write_data_unsplit));
         }
      }
   }

   if (ia) {
      assert(!is_array);

      bool onchip = intr->src[0].ssa->num_components == 4;

      if (onchip) {
         unsigned ia_idx = nir_src_comp_as_uint(intr->src[0], 3);
         nir_def *loaded_ia = nir_load_output(b,
                                              intr->def.num_components,
                                              intr->def.bit_size,
                                              nir_imm_int(b, 0),
                                              .base = ia_idx,
                                              .component = 0,
                                              .dest_type = nir_intrinsic_dest_type(intr),
                                              .io_semantics.location = FRAG_RESULT_COLOR,
                                              .io_semantics.num_slots = 1/*,
                                              .io_semantics.fb_fetch_output = true*/);
         nir_def_rewrite_uses(&intr->def, loaded_ia);
         nir_instr_remove(&intr->instr);
         return true;
      }
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               elem,
                                               .desc_set = desc_set,
                                               .binding = binding);

   unsigned num_coord_comps = nir_image_intrinsic_coord_components(intr);
   if (coords)
      coords = nir_trim_vector(b, coords, num_coord_comps);

   const bool volcanic_buffer = image_dim == GLSL_SAMPLER_DIM_BUF &&
                                dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   if (volcanic_buffer && !data->common.robust_buffer_access) {
      nir_def *meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem,
                                            .desc_set = desc_set, .binding = binding);
      nir_def *elements = nir_channel(b, meta, PCO_IMAGE_META_BUFFER_ELEMS);
      nir_def *last = nir_bcsel(b, nir_ieq_imm(b, elements, 0),
                                nir_imm_int(b, 0),
                                nir_iadd_imm(b, elements, -1));
      coords = nir_umin(b, coords, last);
   }

   if (intr->intrinsic == nir_intrinsic_image_deref_atomic ||
       intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
      nir_atomic_op atomic_op = nir_intrinsic_atomic_op(intr);
      enum gl_access_qualifier access = nir_intrinsic_access(intr);
      /* On DXT a cached DMA atomic can return the right old value while
       * subsequent TPU reads still see the pre-atomic texel. Request bypass
       * here, before lowering loses the distinction from buffer atomics.
       */
      if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
          PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U) == 5U)
         access |= ACCESS_NON_TEMPORAL;

      assert(util_format_is_plain(format));

      /* xchg doesn't care about format/type. */
      assert(util_format_is_pure_integer(format) ||
             atomic_op == nir_atomic_op_xchg);

      assert(util_format_get_nr_components(format) == 1);
      assert(util_format_get_blockwidth(format) == 1);
      assert(util_format_get_blockheight(format) == 1);
      assert(util_format_get_blockdepth(format) == 1);
      assert(util_format_get_blocksize(format) == sizeof(uint32_t));

      if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
         image_dim = GLSL_SAMPLER_DIM_2D;
         is_array = true;
      } else if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         image_dim = GLSL_SAMPLER_DIM_1D;
      }

      nir_def *twiddled_offset = NULL;
      nir_def *array_index = NULL;
      switch (image_dim) {
      case GLSL_SAMPLER_DIM_1D: {
         twiddled_offset = nir_channel(b, coords, 0);
         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));
         if (is_array)
            array_index = nir_channel(b, coords, 1);
         break;
      }

      case GLSL_SAMPLER_DIM_2D: {
         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 2);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         const bool is_volcanic =
            dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
         nir_def *size_comps;
         if (is_volcanic) {
            nir_def *tex_word2 = nir_load_tex_meta_pco(b,
                                                       2U,
                                                       elem,
                                                       .desc_set = desc_set,
                                                       .binding = binding);
            /* The size helper discounts the array component before
             * minifying. Both width and height determine the twiddle.
             */
            size_comps =
               usclib_volcanic_tex_state_size(b,
                                              nir_channels(b, tex_state, 0x3),
                                              nir_channels(b, tex_state, 0xc),
                                              tex_word2,
                                              nir_imm_int(b, is_array ? 3 : 2),
                                              dim,
                                              _is_array,
                                              is_image,
                                              lod);
            twiddled_offset =
               usclib_volcanic_image_offset2d(b,
                                              nir_channels(b, coords, 0b11),
                                              nir_channels(b, size_comps, 0b11),
                                              tex_state);
         } else {
            size_comps = usclib_tex_state_size(b,
                                               tex_state,
                                               num_comps,
                                               dim,
                                               _is_array,
                                               is_image,
                                               lod);
            twiddled_offset =
               usclib_twiddle2d(b,
                                nir_channels(b, coords, 0b11),
                                nir_channels(b, size_comps, 0b11));
         }
         data->common.uses.usclib = true;

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         if (is_array)
            array_index = nir_channel(b, coords, 2);

         break;
      }

      case GLSL_SAMPLER_DIM_3D: {
         assert(!is_array);

         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 3);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         nir_def *size_comps;
         if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
            nir_def *tex_word2 = nir_load_tex_meta_pco(b,
                                                       2U,
                                                       elem,
                                                       .desc_set = desc_set,
                                                       .binding = binding);
            size_comps =
               usclib_volcanic_tex_state_size(b,
                                              nir_channels(b, tex_state, 0x3),
                                              nir_channels(b, tex_state, 0xc),
                                              tex_word2,
                                              num_comps,
                                              dim,
                                              _is_array,
                                              is_image,
                                              lod);
         } else {
            size_comps = usclib_tex_state_size(b,
                                               tex_state,
                                               num_comps,
                                               dim,
                                               _is_array,
                                               is_image,
                                               lod);
         }

         /* The helper interleaves Y before X. Volcanic uses X first,
          * including the cube indices, so transpose the extents too.
          */
         if (dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
            const unsigned yxz[] = { 1, 0, 2 };
            coords = nir_swizzle(b, coords, yxz, 3);
            size_comps = nir_swizzle(b, size_comps, yxz, 3);
         }
         twiddled_offset = usclib_twiddle3d(b, coords, size_comps);
         data->common.uses.usclib = true;

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         break;
      }

      default:
         UNREACHABLE("");
      }

      assert(twiddled_offset);

      if (is_array) {
         assert(array_index);
         nir_def *array_max =
            dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
               ? usclib_volcanic_tex_state_array_max(
                    b, nir_channels(b, tex_state, 0xc))
               : usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         /* Request IMAGE_WORD2 as a pair so shared-register descriptors
          * account for the leading heap index, unlike in-memory sets.
          */
         const bool volcanic = dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   volcanic ? 2U : PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         unsigned layer_size = volcanic ? PCO_VOLCANIC_IMAGE_META_LAYER_SIZE
                                        : PCO_IMAGE_META_LAYER_SIZE;
         nir_def *array_stride = nir_channel(b, tex_meta, layer_size);
         nir_def *array_offset = nir_imul(b, array_index, array_stride);
         twiddled_offset = nir_iadd(b, twiddled_offset, array_offset);
      }

      /* Buffer atomics use the linear byte address in STRIDE_IMAGE_WORD1.
       * The shared heap index occupies WORD0 and does not affect WORD1.
       */
      nir_def *base_addr =
         dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
            ? usclib_volcanic_tex_state_address(
                 b, nir_channels(b, tex_state, 0xc))
            : usclib_tex_state_address(b, tex_state);
      data->common.uses.usclib = true;
      nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
      nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

      nir_def *addr =
         nir_uadd64_32(b, base_addr_lo, base_addr_hi, twiddled_offset);

      nir_def *addr_lo = nir_channel(b, addr, 0);
      nir_def *addr_hi = nir_channel(b, addr, 1);

      if (intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
         nir_def *compare = intr->src[3].ssa;
         nir_def *dma_data = intr->src[4].ssa;

         nir_def *addr_data = nir_vec4(b, addr_lo, addr_hi, compare, dma_data);

         nir_def *atomic_swap = nir_global_atomic_swap_pco(
            b,
            intr->num_components,
            addr_data,
            .access = access,
            .atomic_op = atomic_op);
         nir_def_rewrite_uses(&intr->def, atomic_swap);
         nir_instr_remove(&intr->instr);

         if (image_desc_has_nonatomic_io(b->shader, desc_set, binding))
            nir_dma_flush_pco(b, addr);

         return true;
      }

      nir_def *dma_data = intr->src[3].ssa;

      nir_def *addr_data = nir_vec3(b, addr_lo, addr_hi, dma_data);

      nir_def *atomic =
         nir_global_atomic_pco(b,
                               intr->num_components,
                               addr_data,
                               .access = access,
                               .atomic_op = atomic_op);
      nir_def_rewrite_uses(&intr->def, atomic);
      nir_instr_remove(&intr->instr);

      if (image_desc_has_nonatomic_io(b->shader, desc_set, binding))
         nir_dma_flush_pco(b, addr);

      return true;
   }

   unsigned smp_desc = ia ? PCO_IA_SAMPLER : PCO_POINT_SAMPLER;
   nir_def *smp_state = nir_load_smp_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               nir_imm_int(b, 0),
                                               nir_undef(b, 1, 32),
                                               .desc_set = smp_desc,
                                               .binding = smp_desc);

   /* Special case, override buffers to be 2D. */
   if (image_dim == GLSL_SAMPLER_DIM_BUF) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      coords = nir_vec2(b,
                        nir_umod_imm(b, coords, PVR_BUFFER_VIEW_WIDTH),
                        nir_udiv_imm(b, coords, PVR_BUFFER_VIEW_WIDTH));
   }
   /* Special case; lower image cube to arrayed 2d textures. */
   else if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      is_array = true;
   } else if (ia) {
      nir_variable *pos = nir_get_variable_with_location(b->shader,
                                                         nir_var_shader_in,
                                                         VARYING_SLOT_POS,
                                                         glsl_vec4_type());
      pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      nir_def *frag_coords = nir_load_input(b,
                                            2,
                                            32,
                                            nir_imm_int(b, 0),
                                            .dest_type = nir_type_float32,
                                            .io_semantics = (nir_io_semantics){
                                               .location = VARYING_SLOT_POS,
                                               .num_slots = 1,
                                            });

      frag_coords = nir_f2i32(b, frag_coords);
      coords = nir_iadd(b, frag_coords, coords);

      /* Volcanic samples non-layered 2D input attachments directly through
       * indirect TPU image state without Rogue's TAO array-layer address
       * override (which requires PCO_SR_RENDER_TGT_ID). */
      if (dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC ||
          data->common.multiview) {
         nir_def *layer = nir_load_layer_id(b);

         /* Use the view index instead if we're in multiview. */
         if (data->common.multiview) {
            assert(data->fs.view_index_slot >= VARYING_SLOT_VAR0 &&
                   data->fs.view_index_slot < VARYING_SLOT_MAX);
            layer = nir_load_input(b,
                                   1,
                                   32,
                                   nir_imm_int(b, 0),
                                   .dest_type = nir_type_uint32,
                                   .io_semantics = (nir_io_semantics){
                                      .location = data->fs.view_index_slot,
                                      .num_slots = 1,
                                   });

            nir_variable *view_index_var =
               nir_get_variable_with_location(b->shader,
                                              nir_var_shader_in,
                                              data->fs.view_index_slot,
                                              glsl_uint_type());

            view_index_var->data.interpolation = INTERP_MODE_FLAT;
         }

         coords = nir_pad_vector(b, coords, 3);
         coords = nir_vector_insert_imm(b, coords, layer, 2);
         is_array = true;
      }
   } else if (data->common.image_2d_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_2D && !is_array) {
      image_dim = GLSL_SAMPLER_DIM_3D;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, z_slice, 2);
   }

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   num_coord_comps = process_coords(b,
                                    is_array,
                                    false,
                                    coords,
                                    &float_coords,
                                    &int_coords,
                                    &float_array_index,
                                    &int_array_index);

   const bool volcanic_wrt =
      write_data && dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;

   pco_smp_params params = {
      .tex_state = tex_state,
      .smp_state = smp_state,

      .dest_type = type,

      .sampler_dim = image_dim,

      .nncoords = volcanic_wrt ? false : !hw_int_support,
      .coords = (volcanic_wrt || hw_int_support) ? int_coords : float_coords,

      .ms_index = sample_index,

      .write_data = write_data,

      .lod_replace = volcanic_wrt ? NULL : lod,

      .sample_components = is_load ? volcanic_live_sample_components(&intr->def, dev_info) : 0,
      .int_mode = volcanic_wrt ? true : hw_int_support,
   };

   if (is_array) {
      if (hw_array_support) {
         params.array_index = (volcanic_wrt || hw_int_support)
                                 ? int_array_index
                                 : float_array_index;
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max =
            dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
               ? usclib_volcanic_tex_state_array_max(
                    b, nir_channels(b, tex_state, 0xc))
               : usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr =
            dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC
               ? usclib_volcanic_tex_state_address(
                    b, nir_channels(b, tex_state, 0xc))
               : usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   if (volcanic_wrt && typed_write_bytes) {
      params.write_data =
         nir_trim_vector(b, write_data, DIV_ROUND_UP(typed_write_bytes, 4U));
      params.write_bytes = typed_write_bytes;
      nir_intrinsic_instr *smp = pco_emit_nir_smp(b, &params);
      nir_intrinsic_set_access(smp, nir_intrinsic_access(intr));
   } else if (formatless_pck_info) {
      volcanic_store_formatless(b,
                                &(struct volcanic_formatless_store){
                                   .params = params,
                                   .pck_info = formatless_pck_info,
                                   .access = nir_intrinsic_access(intr),
                                });
   } else {
      const bool volcanic_scalar_lod0 =
         is_load && ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
      nir_intrinsic_instr *smp =
         emit_nir_smp_impl(b, &params, volcanic_scalar_lod0);
      nir_intrinsic_set_access(smp, nir_intrinsic_access(intr));
      if (is_load) {
         nir_def *res = &smp->def;
         if (res->num_components < intr->def.num_components)
            res = nir_pad_vector(b, res, intr->def.num_components);
         nir_def_rewrite_uses(&intr->def, res);
      }
   }

   nir_instr_remove(&intr->instr);
   return true;
}

bool pco_nir_lower_images(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };

   bool progress = false;
   if (ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      progress |= volcanic_share_formatless_image_stores(shader, &state);

   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_image,
                                          nir_metadata_none,
                                          &state);
   return progress;
}

struct image_desc_load {
   nir_intrinsic_instr *intr;
   nir_block *block;
};

static bool same_image_desc_load(const nir_intrinsic_instr *a,
                                 const nir_intrinsic_instr *b)
{
   return a->intrinsic == b->intrinsic &&
          a->def.num_components == b->def.num_components &&
          nir_intrinsic_desc_set(a) == nir_intrinsic_desc_set(b) &&
          nir_intrinsic_binding(a) == nir_intrinsic_binding(b) &&
          nir_intrinsic_component(a) == nir_intrinsic_component(b) &&
          nir_src_as_uint(a->src[0]) == nir_src_as_uint(b->src[0]);
}

static bool share_image_desc_loads(nir_function_impl *impl)
{
   struct util_dynarray loads = UTIL_DYNARRAY_INIT;
   bool progress = false;

   nir_metadata_require(impl, nir_metadata_dominance_lca);

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if ((intr->intrinsic != nir_intrinsic_load_tex_meta_pco &&
              intr->intrinsic != nir_intrinsic_load_tex_state_pco) ||
             !nir_src_is_const(intr->src[0]))
            continue;

         struct image_desc_load *shared = NULL;
         util_dynarray_foreach (&loads, struct image_desc_load, load) {
            if (same_image_desc_load(load->intr, intr)) {
               shared = load;
               break;
            }
         }

         if (!shared) {
            const struct image_desc_load load = { intr, block };
            util_dynarray_append(&loads, load);
            continue;
         }

         nir_block *lca = nir_dominance_lca(shared->block, block);
         if (lca != shared->block) {
            nir_builder b = nir_builder_at(nir_after_block_before_jump(lca));
            nir_def *elem = nir_imm_int(&b, nir_src_as_uint(intr->src[0]));
            nir_src_rewrite(&shared->intr->src[0], elem);
            nir_instr_move(b.cursor, &shared->intr->instr);
            shared->block = lca;
         }

         nir_def_replace(&intr->def, &shared->intr->def);
         progress = true;
      }
   }

   util_dynarray_fini(&loads);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/**
 * \brief Shares equal loads from image descriptors.
 *
 * Other than CSE, this moves a load up if neither of two blocks dominates the
 * other. Descriptors can't change while the shader runs, and there is a
 * descriptor in memory whether or not the shader gets to using it.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_share_image_desc_loads(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader)
      progress |= share_image_desc_loads(impl);

   return progress;
}

#define IMAGE_DESC_DWORDS (ROGUE_NUM_TEXSTATE_DWORDS + PCO_IMAGE_META_COUNT)

/* Descriptors to load at once. Each one takes registers until its image is
 * accessed, and there is little to gain once the loads hide their latency.
 */
#define MAX_IMAGE_DESC_BATCH 4U

struct image_desc {
   unsigned desc_set;
   unsigned binding;
   unsigned elem;
   nir_component_mask_t dwords;
   nir_block *block; /** Block that dominates all accesses. */
   nir_instr *before; /** First load, if it is in that block. */
};

struct image_desc_access {
   nir_intrinsic_instr *intr;
   unsigned dword;
   unsigned desc; /** Index of the descriptor. */
};

/* Loads one after the other, for blocks which all run if the first one does. */
struct image_desc_batch {
   nir_block *block;
   nir_instr *last;
   unsigned count;
};

/* Returns the first dword that is loaded, or -1 if this can't be combined. */
static int image_desc_load_dword(const nir_instr *instr, const pco_common_data *common)
{
   if (instr->type != nir_instr_type_intrinsic)
      return -1;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if ((intr->intrinsic != nir_intrinsic_load_tex_state_pco &&
        intr->intrinsic != nir_intrinsic_load_tex_meta_pco) ||
       !nir_src_is_const(intr->src[0]))
      return -1;

   const unsigned set = nir_intrinsic_desc_set(intr);
   if (set >= ARRAY_SIZE(common->desc_sets) || !common->desc_sets[set].in_memory)
      return -1;

   return nir_intrinsic_component(intr) +
          (intr->intrinsic == nir_intrinsic_load_tex_meta_pco ? ROGUE_NUM_TEXSTATE_DWORDS : 0U);
}

static bool same_image_desc(const struct image_desc *desc, const nir_intrinsic_instr *intr)
{
   return desc->desc_set == nir_intrinsic_desc_set(intr) &&
          desc->binding == nir_intrinsic_binding(intr) &&
          desc->elem == nir_src_as_uint(intr->src[0]);
}

/* Returns all dwords of the descriptor. The ones that aren't read are undefined. */
static nir_def *load_image_desc(const struct image_desc *desc,
                                struct util_dynarray *batches)
{
   struct image_desc_batch *batch = NULL;
   util_dynarray_foreach (batches, struct image_desc_batch, it) {
      if (it->count < MAX_IMAGE_DESC_BATCH &&
          it->block->cf_node.parent == desc->block->cf_node.parent &&
          nir_block_dominates(it->block, desc->block))
         batch = it;
   }

   nir_builder b = nir_builder_at(
      batch          ? nir_after_instr(batch->last)
      : desc->before ? nir_before_instr(desc->before)
                     : nir_after_block_before_jump(desc->block));

   unsigned first = ffs(desc->dwords) - 1;
   unsigned count = util_last_bit(desc->dwords) - first;
   if (!nir_num_components_valid(count)) {
      first = 0;
      count = IMAGE_DESC_DWORDS;
   }
   nir_def *load = nir_load_tex_state_pco(&b, count, nir_imm_int(&b, desc->elem),
                                          .desc_set = desc->desc_set,
                                          .binding = desc->binding,
                                          .component = first);

   if (!batch) {
      batch = util_dynarray_grow(batches, struct image_desc_batch, 1);
      *batch = (struct image_desc_batch){ .block = desc->block };
   }

   nir_def *dwords[IMAGE_DESC_DWORDS];
   for (unsigned i = 0; i < IMAGE_DESC_DWORDS; i++) {
      dwords[i] = i >= first && i < first + count ? nir_channel(&b, load, i - first)
                                                  : nir_undef(&b, 1, 32);
   }
   nir_def *vec = nir_vec(&b, dwords, IMAGE_DESC_DWORDS);
   batch->last = nir_def_instr(vec);
   batch->count++;
   return vec;
}

static bool batch_image_desc_loads(nir_function_impl *impl, const pco_common_data *common)
{
   struct util_dynarray descs = UTIL_DYNARRAY_INIT;
   struct util_dynarray accesses = UTIL_DYNARRAY_INIT;
   nir_metadata_require(impl, nir_metadata_dominance_lca);

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         const int dword = image_desc_load_dword(instr, common);
         if (dword < 0)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_component_mask_t read = 0;
         nir_foreach_use_including_if (use, &intr->def)
            read |= nir_src_components_read(use);
         if (!read)
            continue;

         struct image_desc *desc = NULL;
         util_dynarray_foreach (&descs, struct image_desc, it) {
            if (same_image_desc(it, intr)) {
               desc = it;
               break;
            }
         }
         if (!desc) {
            desc = util_dynarray_grow(&descs, struct image_desc, 1);
            *desc = (struct image_desc){
               .desc_set = nir_intrinsic_desc_set(intr),
               .binding = nir_intrinsic_binding(intr),
               .elem = nir_src_as_uint(intr->src[0]),
               .block = block,
               .before = instr,
            };
         }
         desc->dwords |= read << dword;

         nir_block *lca = nir_dominance_lca(desc->block, block);
         if (lca != desc->block) {
            desc->block = lca;
            desc->before = NULL;
         }

         const struct image_desc_access access = {
            .intr = intr,
            .dword = dword,
            .desc = desc - (struct image_desc *)util_dynarray_begin(&descs),
         };
         util_dynarray_append(&accesses, access);
      }
   }

   const unsigned count = util_dynarray_num_elements(&descs, struct image_desc);
   struct util_dynarray batches = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < count; i++) {
      nir_def *dwords =
         load_image_desc(util_dynarray_element(&descs, struct image_desc, i), &batches);

      util_dynarray_foreach (&accesses, struct image_desc_access, access) {
         if (access->desc != i)
            continue;

         nir_builder b = nir_builder_at(nir_before_instr(&access->intr->instr));
         nir_def *value = nir_channels(
            &b, dwords,
            BITFIELD_RANGE(access->dword, access->intr->def.num_components));
         nir_foreach_use_including_if_safe (use, &access->intr->def)
            nir_src_rewrite(use, value);
      }
   }

   util_dynarray_fini(&batches);
   util_dynarray_fini(&accesses);
   util_dynarray_fini(&descs);
   return nir_progress(count > 0, impl, nir_metadata_control_flow);
}

/**
 * \brief Loads image descriptors in memory with few round trips.
 *
 * A sample first needs to know if there is an image, and which kind of border
 * color it has. Each of the two was a load, and only then could the next image
 * start with its own. Load all of an image at once, and several images in a row.
 *
 * \param[in,out] shader NIR shader.
 * \param[in] data Shader data.
 * \return True if the pass made progress.
 */
bool pco_nir_batch_image_desc_loads(nir_shader *shader, const pco_data *data)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader)
      progress |= batch_image_desc_loads(impl, &data->common);

   return progress;
}
