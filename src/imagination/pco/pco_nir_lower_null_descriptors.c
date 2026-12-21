/*
 * Copyright © 2025 Imagination Technologies Ltd.
 * Copyright (C) 2020-2021 Collabora, Ltd.
 * Copyright © 2020 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pco_internal.h"

static nir_def *get_is_null(nir_builder *b,
                            nir_instr *instr,
                            nir_def **def,
                            pco_nir_lower_null_descriptor_options options)
{
   bool is_deref = false;
   *def = NULL;

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_image_deref_levels:
      case nir_intrinsic_image_deref_samples:
      case nir_intrinsic_image_deref_load:
      case nir_intrinsic_image_deref_store:
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_deref_atomic_swap:
         if (!(options & pco_nir_lower_null_descriptor_image))
            return NULL;

         is_deref = true;
         break;

      case nir_intrinsic_get_ubo_size:
      case nir_intrinsic_load_ubo:
         if (!(options & pco_nir_lower_null_descriptor_ubo))
            return NULL;

         break;

      case nir_intrinsic_get_ssbo_size:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_ssbo_atomic:
      case nir_intrinsic_ssbo_atomic_swap:
      case nir_intrinsic_store_ssbo:
         if (!(options & pco_nir_lower_null_descriptor_ssbo))
            return NULL;

         break;

      default:
         return NULL;
      }

      nir_src *index = nir_get_io_index_src(intr);
      assert(index || is_deref);

      if (nir_intrinsic_infos[intr->intrinsic].has_dest)
         *def = &intr->def;

      return nir_is_null_descriptor(b,
                                    is_deref ? intr->src[0].ssa : index->ssa);
   }

   if (instr->type == nir_instr_type_tex) {
      if (!(options & pco_nir_lower_null_descriptor_texture))
         return NULL;

      nir_tex_instr *tex = nir_instr_as_tex(instr);
      nir_def *deref_def = nir_get_tex_src(tex, nir_tex_src_texture_deref);
      if (!deref_def)
         return NULL;

      *def = &tex->def;
      return nir_is_null_descriptor(b, deref_def);
   }

   return NULL;
}

/* Per VK_EXT_robustness2 / VK_KHR_robustness2, OOB image reads return
 * (0, 0, 0, 0) for formats with alpha and (0, 0, 0, 1) for formats without
 * alpha, then apply the view swizzle. Volcanic IMAGE_WORD0 encodes the
 * composed format+view swizzle at bits [14:3] (SWIZ_SRC_ONE == 4).
 */
static nir_def *volcanic_swiz_oob_value(nir_builder *b,
                                        nir_def *state,
                                        nir_alu_type dest_type,
                                        const nir_def *def)
{
   assert(def->num_components <= 4);
   nir_def *w0_lo = nir_channel(b, state, 0);
   const bool is_float =
      nir_alu_type_get_base_type(dest_type) == nir_type_float;
   nir_def *one = is_float ? nir_imm_floatN_t(b, 1.0, def->bit_size)
                           : nir_imm_intN_t(b, 1, def->bit_size);
   nir_def *zero = nir_imm_intN_t(b, 0, def->bit_size);
   nir_def *comps[4];
   for (unsigned c = 0; c < def->num_components; c++) {
      unsigned shift = 12U - 3U * c;
      nir_def *swiz = nir_ubitfield_extract_imm(b, w0_lo, shift, 3U);
      comps[c] = nir_bcsel(b, nir_ieq_imm(b, swiz, 4U), one, zero);
   }
   return nir_vec(b, comps, def->num_components);
}

static nir_def *volcanic_image_oob(nir_builder *b,
                                   nir_def *state,
                                   nir_def *meta,
                                   enum glsl_sampler_dim dim,
                                   bool is_array,
                                   nir_def *coord,
                                   nir_def *lod,
                                   nir_def *sample_index)
{
   nir_def *w0_lo = nir_channel(b, state, 0);
   nir_def *w0_hi = nir_channel(b, state, 1);
   nir_def *w1_hi = nir_channel(b, state, 3);
   nir_def *w2_lo = nir_channel(b, meta, 0);

   /* IMAGE_WORD0: width-1 in bits [41:27], height-1 in bits [56:42].
    * IMAGE_WORD1: depth-1 (or layer_count-1) in bits [58:48].
    * IMAGE_WORD2: baselevel in bits [3:0], smpcnt in bits [7:6],
    *              num_mip_levels-1 in bits [13:10].
    */
   nir_def *w_m1 = nir_ior(b,
                           nir_ushr_imm(b, w0_lo, 27U),
                           nir_ishl_imm(b, nir_iand_imm(b, w0_hi, 0x3ffU), 5U));
   nir_def *base_w = nir_iadd_imm(b, w_m1, 1);
   nir_def *base_h = nir_iadd_imm(b, nir_ubitfield_extract_imm(b, w0_hi, 10U, 15U), 1);
   nir_def *base_d = nir_iadd_imm(b, nir_ubitfield_extract_imm(b, w1_hi, 16U, 11U), 1);

   nir_def *baselevel = nir_iand_imm(b, w2_lo, 0xfU);
   nir_def *max_lod = nir_ubitfield_extract_imm(b, w2_lo, 10U, 4U);

   nir_def *oob = nir_imm_false(b);
   nir_def *eff_lod = baselevel;
   if (lod) {
      /* Unsigned compare rejects both negative LODs and LOD >= level_count. */
      oob = nir_ior(b, oob, nir_ult(b, max_lod, lod));
      eff_lod = nir_iadd(b, baselevel, lod);
   }

   nir_def *one = nir_imm_int(b, 1);
   nir_def *w = nir_umax(b, nir_ushr(b, base_w, eff_lod), one);
   oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 0), w));

   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      if (is_array)
         oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 1), base_d));
      break;
   case GLSL_SAMPLER_DIM_3D: {
      nir_def *h = nir_umax(b, nir_ushr(b, base_h, eff_lod), one);
      nir_def *d = nir_umax(b, nir_ushr(b, base_d, eff_lod), one);
      oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 1), h));
      oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 2), d));
      break;
   }
   default: {
      nir_def *h = nir_umax(b, nir_ushr(b, base_h, eff_lod), one);
      oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 1), h));
      if (is_array || dim == GLSL_SAMPLER_DIM_CUBE)
         oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 2), base_d));
      break;
   }
   }

   if (sample_index) {
      nir_def *samples =
         nir_ishl(b, one, nir_ubitfield_extract_imm(b, w2_lo, 6U, 2U));
      oob = nir_ior(b, oob, nir_uge(b, sample_index, samples));
   }

   return oob;
}

struct volcanic_guard {
   nir_def *is_null;
   nir_def *is_oob;
   nir_def *state;
   nir_alu_type dest_type;
   bool is_load;
};

/* Run after non-uniform and Vulkan lowering so the check and the access
 * use the same descriptor array element. Guard the original operation,
 * including atomics, before buffer coordinates become a padded 2D lookup.
 */
static struct volcanic_guard
volcanic_invalid_access(nir_builder *b,
                        nir_instr *instr,
                        pco_nir_lower_null_descriptor_options options)
{
   struct volcanic_guard g = {0};
   unsigned set, binding;
   nir_def *elem, *coord = NULL, *lod = NULL, *sample_index = NULL;
   enum glsl_sampler_dim dim;
   bool buffer, is_array = false, check_oob = false;
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      elem = nir_get_tex_src(tex, nir_tex_src_backend1);
      if (!elem)
         return g;

      pco_unpack_desc(tex->texture_index, &set, &binding);
      dim = tex->sampler_dim;
      is_array = tex->is_array;
      buffer = dim == GLSL_SAMPLER_DIM_BUF;
      if (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) {
         coord = nir_get_tex_src(tex, nir_tex_src_coord);
         nir_def *offset = nir_get_tex_src(tex, nir_tex_src_offset);
         if (coord && offset) {
            nir_def *padded = nir_pad_vector_imm_int(b, offset, 0,
                                                     coord->num_components);
            coord = nir_iadd(b, coord, padded);
         }
         lod = nir_get_tex_src(tex, nir_tex_src_lod);
         if (tex->op == nir_texop_txf_ms)
            sample_index = nir_get_tex_src(tex, nir_tex_src_ms_index);
         check_oob = !!(options & pco_nir_lower_volcanic_robust_images);
         g.is_load = true;
         g.dest_type = tex->dest_type;
      }
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_image_deref_load:
         coord = intr->src[1].ssa;
         if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS)
            sample_index = intr->src[2].ssa;
         check_oob = !!(options & pco_nir_lower_volcanic_robust_images);
         g.is_load = true;
         g.dest_type = nir_intrinsic_dest_type(intr);
         break;
      case nir_intrinsic_image_deref_store:
         coord = intr->src[1].ssa;
         /* Non-buffer Volcanic image stores already drop OOB lanes via
          * TAP.oob_pred_en -> DMA.ST under !p0.
          */
         break;
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_deref_atomic_swap:
         coord = intr->src[1].ssa;
         check_oob = !!(options & pco_nir_lower_volcanic_robust_images);
         break;
      case nir_intrinsic_image_deref_size:
         break;
      default:
         return g;
      }

      dim = nir_intrinsic_image_dim(intr);
      is_array = nir_intrinsic_image_array(intr);
      buffer = dim == GLSL_SAMPLER_DIM_BUF;
      nir_def *index = intr->src[0].ssa;
      set = nir_scalar_as_uint(nir_scalar_resolved(index, 0));
      binding = nir_scalar_as_uint(nir_scalar_resolved(index, 1));
      elem = nir_channel(b, index, 2);
   } else {
      return g;
   }

   if (buffer) {
      /* A null view has zero elements. Size queries already return this
       * count directly. Unsigned comparison also rejects negative indices.
       */
      if (!coord)
         return g;
      nir_def *meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem,
                                            .desc_set = set, .binding = binding);
      nir_def *count = nir_channel(b, meta, PCO_IMAGE_META_BUFFER_ELEMS);
      if (options & pco_nir_lower_volcanic_null_images)
         g.is_null = nir_ieq_imm(b, count, 0);
      if (options & (pco_nir_lower_volcanic_robust_texel_buffers |
                     pco_nir_lower_volcanic_robust_images)) {
         g.is_oob = nir_uge(b, nir_channel(b, coord, 0), count);
         if (g.is_load && (options & pco_nir_lower_volcanic_robust_images))
            g.state = nir_load_tex_state_pco(b, 4, elem,
                                             .desc_set = set, .binding = binding);
      }
      return g;
   }

   const bool need_null = !!(options & pco_nir_lower_volcanic_null_images);
   const bool need_oob = check_oob && coord != NULL;
   if (!need_null && !need_oob)
      return g;

   /* Test IMAGE_WORD1 (contains the address), not the heap index or
    * packing metadata, which can be nonzero even for a null image.
    */
   g.state = nir_load_tex_state_pco(b, 4, elem,
                                    .desc_set = set, .binding = binding);
   if (need_null) {
      g.is_null = nir_ieq_imm(b, nir_ior(b, nir_channel(b, g.state, 2),
                                         nir_channel(b, g.state, 3)), 0);
   }
   if (need_oob) {
      nir_def *meta = nir_load_tex_meta_pco(b, 2U, elem,
                                            .desc_set = set, .binding = binding);
      g.is_oob = volcanic_image_oob(b, g.state, meta, dim, is_array,
                                    coord, lod, sample_index);
   }
   return g;
}

static bool lower(nir_builder *b, nir_instr *instr, void *data)
{
   pco_nir_lower_null_descriptor_options *options = data;
   b->cursor = nir_before_instr(instr);

   nir_def *def = NULL, *skip = NULL;
   struct volcanic_guard vg = {0};
   if (*options & (pco_nir_lower_volcanic_null_images |
                   pco_nir_lower_volcanic_robust_texel_buffers |
                   pco_nir_lower_volcanic_robust_images)) {
      vg = volcanic_invalid_access(b, instr, *options);
      if (vg.is_null && vg.is_oob)
         skip = nir_ior(b, vg.is_null, vg.is_oob);
      else
         skip = vg.is_null ? vg.is_null : vg.is_oob;
      def = nir_instr_def(instr);
   } else {
      skip = get_is_null(b, instr, &def, *options);
   }

   if (!skip)
      return false;

   nir_def *fallback = NULL;
   nir_if *nif = nir_push_if(b, nir_inot(b, skip));
   nir_instr_remove(instr);
   nir_builder_instr_insert(b, instr);
   if (def) {
      nir_push_else(b, nif);
      nir_def *zero = nir_imm_zero(b, def->num_components, def->bit_size);
      if (vg.is_load && vg.is_oob && vg.state) {
         nir_def *oob_val =
            volcanic_swiz_oob_value(b, vg.state, vg.dest_type, def);
         fallback = vg.is_null ? nir_bcsel(b, vg.is_null, zero, oob_val)
                               : oob_val;
      } else {
         fallback = zero;
      }
   }
   nir_pop_if(b, nif);

   if (def) {
      nir_def *phi = nir_if_phi(b, def, fallback);

      /* We can't use nir_def_rewrite_uses_after on phis, so use the global
       * version and fixup the phi manually
       */
      nir_def_rewrite_uses(def, phi);

      nir_instr *phi_instr = nir_def_instr(phi);
      nir_phi_instr *phi_as_phi = nir_instr_as_phi(phi_instr);
      nir_phi_src *phi_src =
         nir_phi_get_src_from_block(phi_as_phi, instr->block);
      nir_src_rewrite(&phi_src->src, def);
   }

   return true;
}

bool pco_nir_lower_null_descriptors(
   nir_shader *shader,
   pco_nir_lower_null_descriptor_options options)
{
   return nir_shader_instructions_pass(shader,
                                       lower,
                                       nir_metadata_none,
                                       &options);
}
