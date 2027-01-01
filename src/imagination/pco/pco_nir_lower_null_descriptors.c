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
                                        nir_def *is_null,
                                        nir_alu_type dest_type,
                                        const nir_def *def)
{
   assert(def->num_components <= 4);
   nir_def *w0_lo = nir_channel(b, state, 0);
   /* Fragment shaders decode ahead of the fetch, see lower(). Clear all ONE
    * selectors of a null view with one select rather than masking the decoded
    * vector.
    */
   const bool share = b->shader->info.stage == MESA_SHADER_FRAGMENT;
   if (share && is_null)
      w0_lo = nir_bcsel(b, is_null, nir_imm_int(b, 0), w0_lo);
   const bool is_float =
      nir_alu_type_get_base_type(dest_type) == nir_type_float;
   nir_def *one = is_float ? nir_imm_floatN_t(b, 1.0, def->bit_size)
                           : nir_imm_intN_t(b, 1, def->bit_size);
   nir_def *zero = nir_imm_intN_t(b, 0, def->bit_size);
   nir_def *comps[4];
   for (unsigned c = 0; c < def->num_components; c++) {
      unsigned shift = 12U - 3U * c;
      nir_def *swiz = nir_iand_imm(b, w0_lo, 7U << shift);
      comps[c] = nir_bcsel(b, nir_ieq_imm(b, swiz, 4U << shift), one, zero);
   }
   nir_def *value = nir_vec(b, comps, def->num_components);
   return share || !is_null
             ? value
             : nir_bcsel(b, is_null,
                         nir_imm_zero(b, def->num_components, def->bit_size),
                         value);
}

static bool volcanic_scalar_is_zero(nir_def *def, unsigned chan)
{
   if (chan >= def->num_components)
      return false;
   nir_scalar s = nir_scalar_resolved(def, chan);
   return nir_scalar_is_const(s) && nir_scalar_as_uint(s) == 0U;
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
    * Every decoded extent (w, h, d, base_d, samples) is strictly >= 1, so a
    * compile-time-zero coordinate/sample index can never be out of bounds.
    * Likewise an unsigned constant-zero LOD can never exceed max_lod.
    */
   const bool x_zero = volcanic_scalar_is_zero(coord, 0);
   const bool y_needed = dim != GLSL_SAMPLER_DIM_1D || is_array;
   const bool y_zero = !y_needed || volcanic_scalar_is_zero(coord, 1);
   const bool z_needed = dim == GLSL_SAMPLER_DIM_3D || is_array ||
                         dim == GLSL_SAMPLER_DIM_CUBE;
   const bool z_zero = !z_needed || volcanic_scalar_is_zero(coord, 2);
   const bool lod_check = lod && !volcanic_scalar_is_zero(lod, 0);
   const bool s_check = sample_index && !volcanic_scalar_is_zero(sample_index, 0);

   nir_def *oob = nir_imm_false(b);
   nir_def *baselevel = NULL;
   nir_def *eff_lod = NULL;
   if (lod_check) {
      nir_def *max_lod = nir_ubitfield_extract_imm(b, w2_lo, 10U, 4U);
      /* Unsigned compare rejects both negative LODs and LOD >= level_count. */
      oob = nir_ior(b, oob, nir_ult(b, max_lod, lod));
   }

   const bool need_h_dim = !y_zero && dim != GLSL_SAMPLER_DIM_1D;
   const bool need_d_dim = (dim == GLSL_SAMPLER_DIM_1D && !y_zero) ||
                           (dim != GLSL_SAMPLER_DIM_1D && !z_zero);
   const bool need_eff_lod = !x_zero || need_h_dim ||
                             (dim == GLSL_SAMPLER_DIM_3D && !z_zero);
   nir_def *one = nir_imm_int(b, 1);
   if (need_eff_lod) {
      baselevel = nir_iand_imm(b, w2_lo, 0xfU);
      eff_lod = lod_check ? nir_iadd(b, baselevel, lod) : baselevel;
   }

   if (!x_zero) {
      nir_def *w_m1 = nir_ior(b,
                              nir_ushr_imm(b, w0_lo, 27U),
                              nir_ishl_imm(b, nir_iand_imm(b, w0_hi, 0x3ffU), 5U));
      nir_def *base_w = nir_iadd_imm(b, w_m1, 1);
      nir_def *w = nir_umax(b, nir_ushr(b, base_w, eff_lod), one);
      oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 0), w));
   }

   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      if (is_array && !y_zero) {
         nir_def *base_d =
            nir_iadd_imm(b, nir_ubitfield_extract_imm(b, w1_hi, 16U, 11U), 1);
         oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 1), base_d));
      }
      break;
   case GLSL_SAMPLER_DIM_3D:
      if (need_h_dim) {
         nir_def *base_h =
            nir_iadd_imm(b, nir_ubitfield_extract_imm(b, w0_hi, 10U, 15U), 1);
         nir_def *h = nir_umax(b, nir_ushr(b, base_h, eff_lod), one);
         oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 1), h));
      }
      if (need_d_dim) {
         nir_def *base_d =
            nir_iadd_imm(b, nir_ubitfield_extract_imm(b, w1_hi, 16U, 11U), 1);
         nir_def *d = nir_umax(b, nir_ushr(b, base_d, eff_lod), one);
         oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 2), d));
      }
      break;
   default:
      if (need_h_dim) {
         nir_def *base_h =
            nir_iadd_imm(b, nir_ubitfield_extract_imm(b, w0_hi, 10U, 15U), 1);
         nir_def *h = nir_umax(b, nir_ushr(b, base_h, eff_lod), one);
         oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 1), h));
      }
      if (need_d_dim) {
         nir_def *base_d =
            nir_iadd_imm(b, nir_ubitfield_extract_imm(b, w1_hi, 16U, 11U), 1);
         oob = nir_ior(b, oob, nir_uge(b, nir_channel(b, coord, 2), base_d));
      }
      break;
   }

   if (s_check) {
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

   /* Non-buffer texture samples/fetches read the zero-page dummy TPU
    * descriptor (swizzle ZERO), so only queries, software-emulated shadow
    * compares (where compare runs after sampling 0), buffer descriptors, and
    * storage images still need null guards. Keep in sync with params.dref in
    * pco_nir_tex.c.
    */
   bool need_null = !!(options & pco_nir_lower_volcanic_null_images);
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      const bool sw_shadow =
         tex->is_shadow &&
         ((tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
           tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE) ||
          tex->op == nir_texop_tg4 ||
          !nir_get_tex_src(tex, nir_tex_src_comparator));
      if (!nir_tex_instr_is_query(tex) && !sw_shadow)
         need_null = false;
   }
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
   const bool decode_swiz = def && vg.is_load && vg.is_oob && vg.state;
   if (instr->type == nir_instr_type_tex && !vg.is_null && vg.is_oob && def) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if ((tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) &&
          tex->sampler_dim != GLSL_SAMPLER_DIM_BUF && !tex->is_sparse) {
         /* Non-buffer texture fetches read the zero-page dummy TPU descriptor
          * when null, and Volcanic TPU handles OOB texel fetches safely.
          * Replace the branch with a select so multi-tap fetches can CSE
          * descriptor math and batch sample instructions.
          */
         b->cursor = nir_after_instr(instr);
         fallback = decode_swiz
                       ? volcanic_swiz_oob_value(b, vg.state, NULL,
                                                 vg.dest_type, def)
                       : nir_imm_zero(b, def->num_components, def->bit_size);
         nir_def *sel = nir_bcsel(b, vg.is_oob, fallback, def);
         nir_def_rewrite_uses_after(def, sel);
         return true;
      }
   }
   /* Fragment shaders decode the swizzle before branching, so that repeated
    * fetches can share it. That keeps it live across the fetch, which costs
    * large compute shaders more registers than it saves.
    */
   const bool share = b->shader->info.stage == MESA_SHADER_FRAGMENT;
   if (decode_swiz && share)
      fallback = volcanic_swiz_oob_value(b, vg.state, vg.is_null, vg.dest_type,
                                         def);
   nir_if *nif = nir_push_if(b, nir_inot(b, skip));
   nir_instr_remove(instr);
   nir_builder_instr_insert(b, instr);
   if (def && !fallback) {
      nir_push_else(b, nif);
      fallback = decode_swiz
                    ? volcanic_swiz_oob_value(b, vg.state, vg.is_null,
                                              vg.dest_type, def)
                    : nir_imm_zero(b, def->num_components, def->bit_size);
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

/* Only one of the two copies runs, and nothing moves past anything else, so
 * loads are fine even if they can't be reordered.
 */
static bool can_copy_between_guards(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      return intr->intrinsic == nir_intrinsic_load_ssbo_bounded_pco ||
             nir_intrinsic_can_reorder(intr);
   }

   default:
      return false;
   }
}

static nir_def *remap_def(struct hash_table *remap, nir_def *def)
{
   struct hash_entry *entry = _mesa_hash_table_search(remap, def);
   return entry ? entry->data : def;
}

static bool remap_src(nir_src *src, void *remap)
{
   nir_def *def = remap_def(remap, src->ssa);
   if (def != src->ssa)
      nir_src_rewrite(src, def);
   return true;
}

/* Returns the block if there is nothing else, and no jump. */
static nir_block *get_only_block(struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return NULL;

   nir_block *block = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_head(list), node));
   return nir_block_ends_in_jump(block) ? NULL : block;
}

/* Longest code between two ifs to have twice. */
#define MAX_INSTRS_BETWEEN_GUARDS 64U

/* Most between-guard instructions that may be recomputed in the else branch
 * (see join_guards) before the join stops paying off.
 */
#define MAX_RECOMPUTED_INSTRS_BETWEEN_GUARDS 28U

/* Turns
 *
 *    if (c) { A } else { B }
 *    X
 *    if (c) { C } else { D }
 *
 * into
 *
 *    if (c) { A; X; C } else { B; X; D }
 *
 * In the else side, X mostly folds to constants.
 */
struct join_cost_state {
   struct hash_table *defs, *recomputed;
   bool livein, is_recomputed;
};
static bool
join_cost_cb(nir_src *src, void *state)
{
   struct join_cost_state *st = state;
   if (!_mesa_hash_table_search(st->defs, src->ssa))
      st->livein = true;
   else if (_mesa_hash_table_search(st->recomputed, src->ssa))
      st->is_recomputed = true;
   return true;
}

static bool join_guards(nir_builder *b, nir_if *first, nir_if *second)
{
   nir_block *between = nir_cf_node_as_block(nir_cf_node_next(&first->cf_node));
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&second->cf_node));
   nir_block *sides[2] = { get_only_block(&first->then_list),
                           get_only_block(&first->else_list) };
   nir_block *second_sides[2] = { get_only_block(&second->then_list),
                                  get_only_block(&second->else_list) };
   if (!sides[0] || !sides[1] || !second_sides[0] || !second_sides[1])
      return false;

   unsigned count = 0;
   nir_foreach_instr (instr, between) {
      if (instr->type == nir_instr_type_phi)
         continue;
      if (!can_copy_between_guards(instr) ||
          ++count > MAX_INSTRS_BETWEEN_GUARDS)
         return false;
   }

   /* The else side gets a copy of the between code. Instructions that only
    * use phis of the between block, constants, or other instructions that
    * are already cheap in the else branch fold or rename away there.
    * Instructions that read values defined before the first guard (and
    * everything depending on them) are recomputed for real: each one makes
    * the else branch, and the binary, larger without hiding any latency.
    * Joining is only a win while that recomputation stays small; beyond it
    * the extra branch is cheaper than the duplicated work.
    */
   {
      void *cost_ctx = ralloc_context(NULL);
      struct hash_table *defs = _mesa_pointer_hash_table_create(cost_ctx);
      struct hash_table *recomputed = _mesa_pointer_hash_table_create(cost_ctx);
      unsigned n_recomputed = 0;

      nir_foreach_instr (instr, between) {
         nir_def *d = nir_instr_def(instr);
         if (d)
            _mesa_hash_table_insert(defs, d, d);
      }
      nir_foreach_instr (instr, between) {
         if (instr->type == nir_instr_type_phi)
            continue;
         struct join_cost_state st = { defs, recomputed, false, false };
         nir_foreach_src(instr, join_cost_cb, &st);
         if (st.livein || st.is_recomputed) {
            if (++n_recomputed > MAX_RECOMPUTED_INSTRS_BETWEEN_GUARDS) {
               ralloc_free(cost_ctx);
               return false;
            }
            _mesa_hash_table_insert(recomputed, nir_instr_def(instr),
                                    nir_instr_def(instr));
         }
      }
      ralloc_free(cost_ctx);
   }

   /* What each value of the block in between is in either side. */
   void *mem_ctx = ralloc_context(NULL);
   struct hash_table *remap[2];
   for (unsigned s = 0; s < ARRAY_SIZE(sides); s++) {
      remap[s] = _mesa_pointer_hash_table_create(mem_ctx);
      nir_foreach_phi (phi, between) {
         nir_phi_src *src = nir_phi_get_src_from_block(phi, sides[s]);
         _mesa_hash_table_insert(remap[s], &phi->def, src->src.ssa);
      }
   }

   /* The else side gets the copy. */
   struct util_dynarray moved = UTIL_DYNARRAY_INIT;
   nir_foreach_instr_safe (instr, between) {
      if (instr->type == nir_instr_type_phi)
         continue;

      nir_instr *copy = nir_instr_clone_deep(b->shader, instr, remap[1]);
      nir_instr_insert(nir_after_block(sides[1]), copy);

      nir_instr_remove(instr);
      nir_instr_insert(nir_after_block(sides[0]), instr);
      nir_foreach_src(instr, remap_src, remap[0]);
      util_dynarray_append(&moved, instr);
   }

   for (unsigned s = 0; s < ARRAY_SIZE(sides); s++) {
      nir_foreach_instr_safe (instr, second_sides[s]) {
         nir_instr_remove(instr);
         nir_instr_insert(nir_after_block(sides[s]), instr);
         nir_foreach_src(instr, remap_src, remap[s]);
      }
   }

   b->cursor = nir_after_phis(between);
   nir_foreach_phi_safe (phi, after) {
      nir_def *defs[2];
      for (unsigned s = 0; s < ARRAY_SIZE(sides); s++) {
         nir_phi_src *src = nir_phi_get_src_from_block(phi, second_sides[s]);
         defs[s] = remap_def(remap[s], src->src.ssa);
      }
      nir_def_replace(&phi->def, nir_if_phi(b, defs[0], defs[1]));
   }

   /* Anything else that is still used needs a phi, too. */
   util_dynarray_foreach (&moved, nir_instr *, instr) {
      nir_def *def = nir_instr_def(*instr);
      nir_def *phi = NULL;

      nir_foreach_use_including_if_safe (use, def) {
         if (!nir_src_is_if(use)) {
            nir_instr *user = nir_src_use_instr(use);
            /* The phis in between read it at the end of the side. */
            if (user->block == sides[0] ||
                (user->block == between && user->type == nir_instr_type_phi))
               continue;
         }

         if (!phi) {
            b->cursor = nir_after_phis(between);
            phi = nir_if_phi(b, def, remap_def(remap[1], def));
         }
         nir_src_rewrite(use, phi);
      }
   }

   util_dynarray_fini(&moved);
   ralloc_free(mem_ctx);

   nir_cf_node_remove(&second->cf_node);
   return true;
}

static bool join_guards_in_list(nir_builder *b, struct exec_list *list)
{
   bool progress = false;

   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= join_guards_in_list(b, &loop->body);
         progress |= join_guards_in_list(b, &loop->continue_list);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);

         /* If invocations could disagree, they would run both copies. */
         while (!nir_src_is_divergent(&nif->condition)) {
            nir_cf_node *next = nir_cf_node_next(nir_cf_node_next(node));
            if (!next || next->type != nir_cf_node_if ||
                !nir_srcs_equal(nif->condition,
                                nir_cf_node_as_if(next)->condition) ||
                !join_guards(b, nif, nir_cf_node_as_if(next)))
               break;
            progress = true;
         }

         progress |= join_guards_in_list(b, &nif->then_list);
         progress |= join_guards_in_list(b, &nif->else_list);
      }
   }

   return progress;
}

/**
 * \brief Joins ifs with the same uniform condition.
 *
 * Each access to a descriptor that may be null has its own if. For samples from
 * the same image that is a branch each, and one can't start before the last one
 * is done.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_join_null_guards(nir_shader *shader)
{
   bool progress = false;

   nir_divergence_analysis(shader);

   nir_foreach_function_impl (impl, shader) {
      nir_builder b = nir_builder_create(impl);
      progress |= nir_progress(join_guards_in_list(&b, &impl->body),
                               impl,
                               nir_metadata_none);
   }

   return progress;
}
