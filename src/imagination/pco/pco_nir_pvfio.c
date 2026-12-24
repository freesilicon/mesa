/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_pvfio.c
 *
 * \brief PCO NIR per-vertex/fragment input/output passes.
 */

#include "compiler/glsl_types.h"
#include "compiler/shader_enums.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_format_convert.h"
#include "nir_xfb_info.h"
#include "pvr_iface.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

/** Per-fragment output pass state. */
struct pfo_state {
   struct util_dynarray loads; /** List of fragment loads. */
   struct util_dynarray stores; /** List of fragment stores. */

   /* Src for depth feedback (NULL if unused). */
   nir_def *depth_feedback_src;

   pco_fs_data *fs; /** Fragment-specific data. */
};

/** Per-vertex input pass state. */
struct pvi_state {
   nir_def *attribs[PCO_MAX_VERTEX_ATTRIBS]; /** Loaded vertex attribs. */
   pco_vs_data *vs; /** Vertex-specific data. */
};

/**
 * \brief Returns the GLSL base type equivalent of a pipe format.
 *
 * \param[in] format Pipe format.
 * \return The GLSL base type, or GLSL_TYPE_ERROR if unsupported/invalid.
 */
static inline enum glsl_base_type base_type_from_fmt(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   int chan = util_format_get_first_non_void_channel(format);
   if (chan < 0)
      return GLSL_TYPE_ERROR;

   switch (desc->channel[chan].type) {
   case UTIL_FORMAT_TYPE_UNSIGNED:
      return GLSL_TYPE_UINT;

   case UTIL_FORMAT_TYPE_SIGNED:
      return GLSL_TYPE_INT;

   case UTIL_FORMAT_TYPE_FLOAT:
      return GLSL_TYPE_FLOAT;

   default:
      break;
   }

   return GLSL_TYPE_ERROR;
}

static enum pipe_format
to_pbe_format(nir_builder *b, enum pipe_format format, nir_def **input)
{
   switch (format) {
   case PIPE_FORMAT_R5G6B5_UNORM:
   case PIPE_FORMAT_B5G6R5_UNORM:
      return PIPE_FORMAT_R8G8B8_UNORM;

   case PIPE_FORMAT_A4R4G4B4_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      return PIPE_FORMAT_R8G8B8A8_UNORM;

   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
      if (input)
         *input = nir_fsat(b, *input);
      FALLTHROUGH;

   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
      return PIPE_FORMAT_R16G16B16A16_FLOAT;

   case PIPE_FORMAT_R11G11B10_FLOAT:
      return PIPE_FORMAT_R16G16B16_FLOAT;

   /* For loadops. */
   case PIPE_FORMAT_Z32_FLOAT:
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z16_UNORM:
   case PIPE_FORMAT_Z24X8_UNORM:
      assert(b->shader->info.internal);
      return PIPE_FORMAT_R32_FLOAT;

   default:
      break;
   }

   return format;
}

static unsigned format_chans_per_dword(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   unsigned accum_bits = 0;

   for (unsigned u = 0; u < desc->nr_channels; ++u) {
      /* Exactly one dword, great! */
      if (accum_bits == 32)
         return u;

      /* Went over, back off by one. */
      if (accum_bits > 32) {
         /* We don't support formats with channels > 1 dword. */
         assert(u > 1);
         return u - 1;
      }

      accum_bits += desc->channel[u].size;
   }

   /* Loop finished, all channels can fit. */
   return desc->nr_channels;
}

static nir_def *pack_to_format(nir_builder *b,
                               nir_def *input,
                               nir_alu_type src_type,
                               enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one = nir_alu_type_get_base_type(src_type) == nir_type_float
                     ? nir_imm_float(b, 1.0f)
                     : nir_imm_int(b, 1);

   nir_def *input_comps[4];
   /* Populate any missing components .*/
   for (unsigned u = 0; u < ARRAY_SIZE(input_comps); ++u) {
      enum pipe_swizzle s = desc->swizzle[u];

      if (s <= PIPE_SWIZZLE_W)
         input_comps[u] = nir_channel(b, input, s);
      else if (s == PIPE_SWIZZLE_0)
         input_comps[u] = zero;
      else if (s == PIPE_SWIZZLE_1)
         input_comps[u] = one;
      else
         UNREACHABLE("");
   }

   unsigned format_bits = util_format_get_blocksizebits(format);
   unsigned format_dwords = DIV_ROUND_UP(format_bits, 32);
   nir_def *packed_comps[] = { zero, zero, zero, zero };

   /* Special case: no packing required. */
   if (util_format_get_max_channel_size(format) == 32)
      return nir_vec(b, input_comps, format_dwords);

   /* Special case: can't be packed with op, need bit-packing instead. */
   if (util_format_is_pure_integer(format)) {
      for (unsigned u = 0; u < desc->nr_channels; ++u) {
         unsigned dword = desc->channel[u].shift / 32;
         unsigned offset = desc->channel[u].shift % 32;
         unsigned size = desc->channel[u].size;

         packed_comps[dword] = nir_bitfield_insert_imm(b,
                                                       packed_comps[dword],
                                                       input_comps[u],
                                                       offset,
                                                       size);
      }

      return nir_vec(b, packed_comps, format_dwords);
   }

   unsigned chans_per_dword = format_chans_per_dword(format);
   unsigned chans_remaining = desc->nr_channels;
   input = nir_vec(b, input_comps, desc->nr_channels);
   for (unsigned u = 0; u < format_dwords; ++u) {
      unsigned chans_to_pack =
         chans_remaining > chans_per_dword ? chans_per_dword : chans_remaining;
      unsigned chans_packed = desc->nr_channels - chans_remaining;

      nir_def *input_chans =
         nir_channels(b, input, BITFIELD_RANGE(chans_packed, chans_to_pack));
      packed_comps[u] = nir_pack_pco(b, input_chans, .format = format);

      chans_remaining -= chans_to_pack;
   }

   assert(!chans_remaining);
   return nir_vec(b, packed_comps, format_dwords);
}

static nir_def *unpack_from_format(nir_builder *b,
                                   nir_def *packed_comps[static 4],
                                   nir_alu_type dest_type,
                                   enum pipe_format format,
                                   unsigned components_needed)
{
   const struct util_format_description *desc = util_format_description(format);

   nir_def *unpacked_comps[4];

   unsigned format_bits = util_format_get_blocksizebits(format);
   unsigned format_dwords = DIV_ROUND_UP(format_bits, 32);

   /* Special case: no unpacking required. */
   if (util_format_get_max_channel_size(format) == 32) {
      for (unsigned u = 0; u < desc->nr_channels; ++u)
         unpacked_comps[u] = packed_comps[u];
   }

   /* Special case: can't be unpacked with op, need bit-unpacking instead. */
   else if (util_format_is_pure_integer(format) ||
            util_format_is_scaled(format)) {
      const bool is_signed = !util_format_is_pure_uint(format) &&
                             desc->channel[0].type == UTIL_FORMAT_TYPE_SIGNED;
      nir_def *(*extract_imm)(nir_builder *, nir_def *, uint32_t, uint32_t) =
         is_signed ? nir_ibitfield_extract_imm : nir_ubitfield_extract_imm;

      for (unsigned u = 0; u < desc->nr_channels; ++u) {
         unsigned dword = desc->channel[u].shift / 32;
         unsigned offset = desc->channel[u].shift % 32;
         unsigned size = desc->channel[u].size;

         nir_def *extracted = extract_imm(b, packed_comps[dword], offset, size);
         if (util_format_is_scaled(format)) {
            unpacked_comps[u] =
               is_signed ? nir_i2f32(b, extracted) : nir_u2f32(b, extracted);
         } else {
            unpacked_comps[u] = extracted;
         }
      }
   }

   else {
      unsigned chans_per_dword = format_chans_per_dword(format);
      unsigned chans_remaining = desc->nr_channels;

      for (unsigned u = 0; u < format_dwords; ++u) {
         unsigned chans_to_unpack = chans_remaining > chans_per_dword
                                       ? chans_per_dword
                                       : chans_remaining;

         nir_def *unpacked = nir_unpack_pco(b,
                                            chans_to_unpack,
                                            packed_comps[u],
                                            .format = format);

         unsigned chans_unpacked = desc->nr_channels - chans_remaining;
         for (unsigned v = 0; v < chans_to_unpack; ++v)
            unpacked_comps[chans_unpacked + v] = nir_channel(b, unpacked, v);

         chans_remaining -= chans_to_unpack;
      }

      assert(!chans_remaining);
   }

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one = nir_alu_type_get_base_type(dest_type) == nir_type_float
                     ? nir_imm_float(b, 1.0f)
                     : nir_imm_int(b, 1);

   nir_def *output_comps[4];
   /* Populate any missing components .*/
   for (unsigned u = 0; u < ARRAY_SIZE(output_comps); ++u) {
      enum pipe_swizzle s = desc->swizzle[u];

      if (s <= PIPE_SWIZZLE_W)
         output_comps[u] = unpacked_comps[s];
      else if (s == PIPE_SWIZZLE_0)
         output_comps[u] = zero;
      else if (s == PIPE_SWIZZLE_1)
         output_comps[u] = one;
      else
         UNREACHABLE("");
   }

   return nir_vec(b, output_comps, components_needed);
}

static inline bool is_processed(nir_intrinsic_instr *intr)
{
   nir_alu_type type;

   if (nir_intrinsic_has_src_type(intr))
      type = nir_intrinsic_src_type(intr);
   else if (nir_intrinsic_has_dest_type(intr))
      type = nir_intrinsic_dest_type(intr);
   else
      return true;

   return nir_alu_type_get_base_type(type) == nir_type_invalid;
}

static bool lower_pfo_store(nir_builder *b,
                            nir_intrinsic_instr *intr,
                            struct pfo_state *state)
{
   /* Skip stores we've already processed. */
   if (is_processed(intr) || state->fs->gpl_defer_epilogue) {
      util_dynarray_append(&state->stores, intr);
      return false;
   }

   nir_def *input = intr->src[0].ssa;
   nir_src *offset = &intr->src[1];
   assert(nir_src_as_uint(*offset) == 0);

   ASSERTED unsigned bit_size = input->bit_size;
   assert(bit_size == 32);

   unsigned component = nir_intrinsic_component(intr);
   assert(!component);

   struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
   gl_frag_result location = io_semantics.location;

   b->cursor = nir_before_instr(&intr->instr);

   enum pipe_format format = state->fs->output_formats[location];
   if (format == PIPE_FORMAT_NONE) {
      nir_instr_remove(&intr->instr);
      return true;
   }

   format = to_pbe_format(b, format, &input);

   nir_alu_type src_type = nir_intrinsic_src_type(intr);
   nir_def *output = pack_to_format(b, input, src_type, format);

   /* Emit and track the new store. */
   nir_intrinsic_instr *store =
      nir_store_output(b,
                       output,
                       offset->ssa,
                       .base = nir_intrinsic_base(intr),
                       .write_mask = BITFIELD_MASK(output->num_components),
                       .src_type = nir_type_invalid | 32,
                       .component = component,
                       .io_semantics = io_semantics,
                       .io_xfb = nir_intrinsic_io_xfb(intr));

   util_dynarray_append(&state->stores, store);

   /* Update the type of the stored variable matching dual-source index. */
   nir_variable *var = NULL;
   nir_foreach_shader_out_variable (candidate, b->shader) {
      if (candidate->data.location == location &&
          candidate->data.index == io_semantics.dual_source_blend_index) {
         var = candidate;
         break;
      }
   }
   if (!var)
      var = nir_find_variable_with_location(b->shader, nir_var_shader_out, location);
   assert(var);
   var->type = glsl_uvec_type(output->num_components);

   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_pfo_load(nir_builder *b,
                           nir_intrinsic_instr *intr,
                           struct pfo_state *state)
{
   /* Skip loads we've already processed. */
   if (is_processed(intr)) {
      util_dynarray_append(&state->loads, intr);
      return false;
   }

   unsigned base = nir_intrinsic_base(intr);

   nir_src *offset = &intr->src[0];
   assert(nir_src_as_uint(*offset) == 0);

   struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
   gl_frag_result location = io_semantics.location;

   enum pipe_format format;
   /* Special case for input attachments. */
   if (location == FRAG_RESULT_COLOR) {
      assert(base < ARRAY_SIZE(state->fs->ia_formats));
      format = state->fs->ia_formats[base];
   } else {
      assert(location >= FRAG_RESULT_DATA0);
      assert(!base);
      format = state->fs->output_formats[location];
   }

   nir_def *repl;
   if (format == PIPE_FORMAT_NONE)
      repl = nir_undef(b, intr->def.num_components, intr->def.bit_size);
   else {
      format = to_pbe_format(b, format, NULL);

      nir_def *packed_comps[4];
      for (unsigned c = 0; c < ARRAY_SIZE(packed_comps); ++c) {
         packed_comps[c] = nir_load_output(b,
                                           1,
                                           32,
                                           offset->ssa,
                                           .base = base,
                                           .component = c,
                                           .dest_type = nir_type_invalid | 32,
                                           .io_semantics = io_semantics);

         nir_intrinsic_instr *load = nir_def_as_intrinsic(packed_comps[c]);

         util_dynarray_append(&state->loads, load);
      }

      nir_alu_type dest_type = nir_intrinsic_dest_type(intr);
      repl = unpack_from_format(b,
                                packed_comps,
                                dest_type,
                                format,
                                intr->def.num_components);
   }

   nir_def_rewrite_uses(&intr->def, repl);
   nir_instr_remove(&intr->instr);

   return true;
}

/**
 * \brief Lowers a PFO-related instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool lower_pfo(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct pfo_state *state = cb_data;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_store_output: {
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      if (sem.location >= FRAG_RESULT_DATA0)
         return lower_pfo_store(b, intr, state);

      if (sem.location == FRAG_RESULT_DEPTH) {
         assert(!state->depth_feedback_src);
         state->depth_feedback_src = intr->src[0].ssa;

         nir_instr_remove(&intr->instr);
         return true;
      }

      UNREACHABLE("Unhandled fragment output location.");
   }

   case nir_intrinsic_load_output:
      return lower_pfo_load(b, intr, state);

   default:
      break;
   }

   return false;
}

static inline void insert_sample_check(nir_builder *b, nir_def *sample_mask_out)
{
   nir_def *mask = nir_ishl(b, nir_imm_int(b, 1), nir_load_sample_id(b));
   mask = nir_iand(b, mask, nir_load_sample_mask_in(b));
   if (sample_mask_out)
      mask = nir_iand(b, mask, sample_mask_out);

   nir_discard_if(b, nir_ieq_imm(b, mask, 0));
}

static bool lower_sample_mask_out(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *cb_data)
{
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   if (nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_SAMPLE_MASK)
      return false;

   insert_sample_check(b, intr->src[0].ssa);
   nir_instr_remove(&intr->instr);

   return true;
}

bool pco_nir_lower_sample_mask_out(nir_shader *shader)
{
   bool progress = nir_shader_intrinsics_pass(shader, lower_sample_mask_out, nir_metadata_control_flow, NULL);
   if (progress)
      return true;

   /* If the sample check isn't present, then add one ourselves. */
   nir_builder b = nir_builder_at(
      nir_before_block(nir_start_block(nir_shader_get_entrypoint(shader))));

   insert_sample_check(&b, NULL);

   return true;
}

static bool shader_can_discard(const nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)shader);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_terminate:
         case nir_intrinsic_terminate_if:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}

static bool lower_isp_fb(nir_builder *b, struct pfo_state *state)
{
   nir_shader *shader = b->shader;
   const pco_range clamp = state->fs->depth_clamp;
   if ((shader->info.writes_memory || state->fs->z_replicate != ~0u || clamp.count) &&
       !state->depth_feedback_src) {
      nir_variable *var_pos = nir_get_variable_with_location(shader,
                                                             nir_var_shader_in,
                                                             VARYING_SLOT_POS,
                                                             glsl_vec4_type());
      var_pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      b->cursor = nir_before_block(
         nir_start_block(nir_shader_get_entrypoint(shader)));

      state->depth_feedback_src =
         nir_load_input(b,
                        1,
                        32,
                        nir_imm_int(b, 0),
                        .component = 2,
                        .dest_type = nir_type_float32,
                        .io_semantics = (nir_io_semantics){
                           .location = VARYING_SLOT_POS,
                           .num_slots = 1,
                        });
   }

   /* Insert isp feedback instruction before the first store,
    * or if there are no stores, at the end.
    */
   if (state->stores.size > 0)
      b->cursor = nir_before_instr(
         &(*(nir_intrinsic_instr **)util_dynarray_begin(&state->stores))->instr);
   else
      b->cursor = nir_after_block(
         nir_impl_last_block(nir_shader_get_entrypoint(shader)));

   nir_def *undef = nir_undef(b, 1, 32);

   nir_def *discard_cond =
      shader_can_discard(shader) ? nir_is_helper_invocation(b, 1) : NULL;

   /* Drop depth writes and discard cond if early fragment tests. */
   if (shader->info.fs.early_fragment_tests) {
      state->depth_feedback_src = NULL;
      discard_cond = NULL;
   } else if (clamp.count) {
      /* Clamp the interpolated plane, not the vertices defining it. */
      nir_def *lo = nir_load_preamble(b, 1, 32, .base = clamp.start);
      nir_def *hi = nir_load_preamble(b, 1, 32, .base = clamp.start + 1);
      state->depth_feedback_src = nir_fclamp(b, state->depth_feedback_src, lo, hi);
   } else if (state->depth_feedback_src) {
      /* Clamp depth to [0..1] */
      state->depth_feedback_src = nir_fsat(b, state->depth_feedback_src);
   }

   if (discard_cond || state->depth_feedback_src) {
      nir_isp_feedback_pco(b,
            discard_cond ? discard_cond : undef,
            state->depth_feedback_src ? state->depth_feedback_src : undef);
   }

   state->fs->uses.discard = !!discard_cond;
   state->fs->uses.depth_feedback = !!state->depth_feedback_src;

   return true;
}

static void cond_disable_frag_store(nir_builder *b,
                                    nir_intrinsic_instr *store,
                                    nir_def *cond)
{
   b->cursor = nir_before_instr(&store->instr);

   nir_src *input_src = &store->src[0];
   nir_def *input = input_src->ssa;
   nir_def *offset = store->src[1].ssa;

   struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(store);
   io_semantics.fb_fetch_output = true;

   nir_def *prev_input =
      nir_load_output(b,
                      input->num_components,
                      input->bit_size,
                      offset,
                      .base = nir_intrinsic_base(store),
                      .range = nir_intrinsic_range(store),
                      .component = nir_intrinsic_component(store),
                      .dest_type = nir_intrinsic_src_type(store),
                      .io_semantics = io_semantics);

   nir_src_rewrite(input_src,
                   nir_bcsel(b, cond, prev_input, input));
}

/* When early fragment testing is enabled, rather than using ISP feedback to
 * suppress pixel writes, use the accumulated discard conditions (via
 * is_helper_invocation) to disable the writes by selecting between the previous
 * framebuffer values and the ones being written instead.
 */
static bool handle_early_frag(nir_shader *shader, struct pfo_state *state)
{
   if (!state->stores.size)
      return false;

   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(shader));
   b.cursor = nir_before_instr(
      &(*(nir_intrinsic_instr **)util_dynarray_begin(&state->stores))->instr);

   /* TODO: should this actually be emitted before every store rather than just
    * after the first one? is_helper_invocation result is position-dependent (on
    * discards)!
    */
   nir_def *is_helper = nir_is_helper_invocation(&b, 1);

   util_dynarray_foreach (&state->stores, nir_intrinsic_instr *, store) {
      cond_disable_frag_store(&b, *store, is_helper);
   }

   return true;
}

static bool track_volcanic_discard_intr(nir_builder *b,
                                        nir_intrinsic_instr *intr,
                                        void *cb_data)
{
   nir_deref_instr *discarded_deref = cb_data;

   switch (intr->intrinsic) {
   case nir_intrinsic_demote:
      b->cursor = nir_before_instr(&intr->instr);
      nir_store_deref(b, discarded_deref, nir_imm_true(b), 1);
      return true;
   case nir_intrinsic_demote_if: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *cur = nir_load_deref(b, discarded_deref);
      nir_def *upd = nir_ior(b, cur, intr->src[0].ssa);
      nir_store_deref(b, discarded_deref, upd, 1);
      return true;
   }
   default:
      return false;
   }
}

/* On Volcanic color-only 1x UNORM draws without a depth/stencil aspect,
 * preserve the previous packed accumulator color for demoted invocations
 * without emitting ISP feedback or SAVMSK (hardware coverage already masks
 * uncovered quad helper lanes on PSB_WR). Must run after sink_outputs() so
 * all stores reside in the reconverged exit block after every demote.
 */
static bool handle_volcanic_color_only_discard(nir_shader *shader,
                                               struct pfo_state *state)
{
   if (!state->stores.size)
      return false;

   nir_function_impl *entrypoint = nir_shader_get_entrypoint(shader);
   nir_variable *discarded_var =
      nir_local_variable_create(entrypoint, glsl_bool_type(), "volcanic_discarded");
   nir_builder b = nir_builder_at(nir_before_impl(entrypoint));
   nir_deref_instr *discarded_deref = nir_build_deref_var(&b, discarded_var);
   nir_store_deref(&b, discarded_deref, nir_imm_false(&b), 1);

   nir_shader_intrinsics_pass(shader,
                              track_volcanic_discard_intr,
                              nir_metadata_control_flow,
                              discarded_deref);

   b.cursor = nir_before_instr(
      &(*(nir_intrinsic_instr **)util_dynarray_begin(&state->stores))->instr);
   nir_def *discarded = nir_load_deref(&b, discarded_deref);

   util_dynarray_foreach (&state->stores, nir_intrinsic_instr *, store) {
      cond_disable_frag_store(&b, *store, discarded);
   }

   return true;
}

static bool sink_outputs(nir_shader *shader, struct pfo_state *state)
{
   bool progress = false;

   nir_cursor cursor =
      nir_after_block(nir_impl_last_block(nir_shader_get_entrypoint(shader)));

   util_dynarray_foreach (&state->stores, nir_intrinsic_instr *, store) {
      nir_instr *instr = &(*store)->instr;

      progress |= nir_instr_move(cursor, instr);
      cursor = nir_after_instr(instr);
   }

   return progress;
}

static bool z_replicate(nir_shader *shader, struct pfo_state *state)
{
   if (state->fs->z_replicate == ~0u)
      return false;

   assert(!nir_find_variable_with_location(shader,
                                           nir_var_shader_out,
                                           state->fs->z_replicate));

   nir_create_variable_with_location(shader,
                                     nir_var_shader_out,
                                     state->fs->z_replicate,
                                     glsl_float_type());

   assert(state->depth_feedback_src);

   nir_builder b = nir_builder_at(
      nir_after_block(nir_impl_last_block(nir_shader_get_entrypoint(shader))));
   nir_store_output(&b,
                    state->depth_feedback_src,
                    nir_imm_int(&b, 0),
                    .write_mask = 1,
                    .src_type = nir_type_invalid | 32,
                    .io_semantics = (nir_io_semantics){
                       .location = state->fs->z_replicate,
                       .num_slots = 1,
                    });

   return true;
}

static bool lower_demote_samples(nir_builder *b,
                                 nir_intrinsic_instr *intr,
                                 UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_demote_samples)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   /* Demote only the requested samples. In particular, a dynamically
    * disabled alpha test produces an empty demote mask and must be a
    * no-op even when a pixel-rate invocation doesn't cover sample zero.
    */
   nir_def *demote = nir_u2u32(b, intr->src[0].ssa);
   nir_def *bit = nir_ishl(b, nir_imm_int(b, 1), nir_load_sample_id(b));
   nir_discard_if(b, nir_ine_imm(b, nir_iand(b, demote, bit), 0));
   nir_instr_remove(&intr->instr);

   return true;
}

bool pco_nir_lower_alpha_to_coverage(nir_shader *shader)
{
   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(shader));
   b.cursor =
      nir_before_block(nir_start_block(nir_shader_get_entrypoint(shader)));
   nir_def *a2c_enabled = nir_ine_imm(
      &b,
      nir_ubitfield_extract_imm(&b,
                                nir_load_fs_meta_pco(&b),
                                PVR_FS_META_ALPHA_TO_COVERAGE_OFFSET,
                                PVR_FS_META_ALPHA_TO_COVERAGE_LENGTH),
      0);

   nir_lower_alpha_to_coverage(shader, true, a2c_enabled);

   nir_shader_intrinsics_pass(shader,
                              lower_demote_samples,
                              nir_metadata_control_flow,
                              NULL);

   return true;
}

static bool lower_alpha_to_one(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   gl_frag_result location = nir_intrinsic_io_semantics(intr).location;
   if (!(location >= FRAG_RESULT_DATA0 && location < FRAG_RESULT_MAX))
      return false;

   nir_src *input_src = &intr->src[0];
   nir_def *input = input_src->ssa;
   nir_src *offset = &intr->src[1];
   assert(nir_src_as_uint(*offset) == 0);

   /* Vulkan skips alpha-to-one for integer outputs and outputs without alpha. */
   if (nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) != nir_type_float ||
       nir_intrinsic_component(intr) != 0 ||
       input->num_components != 4)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *alpha_to_one_enabled =
      nir_ine_imm(b,
                  nir_ubitfield_extract_imm(b,
                                            nir_load_fs_meta_pco(b),
                                            PVR_FS_META_ALPHA_TO_ONE_OFFSET,
                                            PVR_FS_META_ALPHA_TO_ONE_LENGTH),
                  0);

   nir_def *alpha = nir_bcsel(b,
                              alpha_to_one_enabled,
                              nir_imm_floatN_t(b, 1.0, input->bit_size),
                              nir_channel(b, input, 3));

   nir_src_rewrite(input_src, nir_vector_insert_imm(b, input, alpha, 3));

   return true;
}

bool pco_nir_lower_alpha_to_one(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_intrinsics_pass(shader,
                                     lower_alpha_to_one,
                                     nir_metadata_control_flow,
                                     NULL);
}

static bool lower_color_write_enable(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   gl_frag_result location = nir_intrinsic_io_semantics(intr).location;
   if (!(location >= FRAG_RESULT_DATA0 && location < FRAG_RESULT_MAX))
      return false;

   struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
   unsigned color_write_index = io_semantics.location - FRAG_RESULT_DATA0;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *color_write_disabled = nir_ieq_imm(
      b,
      nir_ubitfield_extract_imm(b,
                                nir_load_fs_meta_pco(b),
                                PVR_FS_META_COLOR_WRITE_ENABLE_OFFSET +
                                   color_write_index,
                                1u),
      0);

   cond_disable_frag_store(b, intr, color_write_disabled);
   return true;
}

/**
 * \brief Per-fragment output pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] fs Fragment shader-specific data.
 * \return True if the pass made progress.
 */
bool pco_nir_pfo(nir_shader *shader, pco_fs_data *fs)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(shader));
   b.cursor =
      nir_before_block(nir_start_block(nir_shader_get_entrypoint(shader)));

   struct pfo_state state = {
      .fs = fs,
   };

   state.loads = UTIL_DYNARRAY_INIT;
   state.stores = UTIL_DYNARRAY_INIT;

   bool progress = false;

   /* TODO: instead of doing multiple passes, probably better to just cache all
    * the stores
    */
   if (fs->meta_present.color_write_enable) {
      progress |= nir_shader_intrinsics_pass(shader,
                                             lower_color_write_enable,
                                             nir_metadata_control_flow,
                                             NULL);
   }

   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_pfo,
                                          nir_metadata_control_flow,
                                          &state);

   /* TODO: Move this check and others to outside the pass to align with
    * rest of the codebase.
    */
   if ((!shader->info.internal && !fs->uses.no_isp_feedback) ||
       (fs->gpl_epilogue && fs->uses.alpha_to_coverage))
      progress |= lower_isp_fb(&b, &state);

   progress |= sink_outputs(shader, &state);

   if (fs->uses.color_only_discard)
      progress |= handle_volcanic_color_only_discard(shader, &state);
   else if (shader->info.fs.early_fragment_tests)
      progress |= handle_early_frag(shader, &state);

   if (!shader->info.internal)
      progress |= z_replicate(shader, &state);

   util_dynarray_fini(&state.stores);
   util_dynarray_fini(&state.loads);

   return progress;
}

static bool pco_pvi_find_load_input_type(const nir_shader *shader,
                                         gl_vert_attrib location,
                                         nir_alu_type *type_out)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_input ||
                is_processed(intr))
               continue;

            unsigned loc = nir_intrinsic_io_semantics(intr).location;
            if (nir_src_is_const(intr->src[0]))
               loc += nir_src_as_uint(intr->src[0]);
            if (loc != location)
               continue;

            *type_out = nir_intrinsic_dest_type(intr);
            return true;
         }
      }
   }

   return false;
}

static bool lower_pvi(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct pvi_state *state = cb_data;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   if (is_processed(intr))
      return false;

   unsigned start_comp = nir_intrinsic_component(intr);
   unsigned num_comps = intr->def.num_components;

   gl_vert_attrib location = nir_intrinsic_io_semantics(intr).location;
   nir_src *offset = &intr->src[0];
   nir_def *attrib = NULL;
   if (nir_src_is_const(*offset)) {
      unsigned eff_loc = location + nir_src_as_uint(*offset);
      if (eff_loc >= VERT_ATTRIB_GENERIC0 &&
          eff_loc < VERT_ATTRIB_GENERIC0 + ARRAY_SIZE(state->attribs)) {
         attrib = state->attribs[eff_loc - VERT_ATTRIB_GENERIC0];
      }
   }

   b->cursor = nir_before_instr(&intr->instr);
   if (!attrib) {
      /* Unbound or missing vertex attributes read Vulkan default (0, 0, 0, 1). */
      const bool is_float =
         nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) ==
         nir_type_float;
      const unsigned bit_size = intr->def.bit_size;
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < num_comps; ++c) {
         const unsigned comp = start_comp + c;
         if (comp == 3) {
            comps[c] = is_float ? nir_imm_floatN_t(b, 1.0, bit_size)
                                : nir_imm_intN_t(b, 1, bit_size);
         } else {
            comps[c] = is_float ? nir_imm_floatN_t(b, 0.0, bit_size)
                                : nir_imm_intN_t(b, 0, bit_size);
         }
      }
      attrib = nir_vec(b, comps, num_comps);
   } else {
      attrib = nir_channels(b, attrib, BITFIELD_RANGE(start_comp, num_comps));
   }

   nir_def_rewrite_uses(&intr->def, attrib);
   nir_instr_remove(&intr->instr);
   return true;
}

/**
 * \brief Per-vertex input pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] vs Vertex shader-specific data.
 * \return True if the pass made progress.
 */
bool pco_nir_pvi(nir_shader *shader, pco_vs_data *vs)
{
   assert(shader->info.stage == MESA_SHADER_VERTEX);

   struct pvi_state state = { .vs = vs };

   nir_builder b = nir_builder_at(
      nir_before_block(nir_start_block(nir_shader_get_entrypoint(shader))));
   for (unsigned u = 0; u < ARRAY_SIZE(state.attribs); ++u) {
      gl_vert_attrib location = u + VERT_ATTRIB_GENERIC0;
      enum pipe_format format = vs->attrib_formats[location];
      if (format == PIPE_FORMAT_NONE) {
         nir_foreach_variable_with_modes_safe (iter_var,
                                               shader,
                                               nir_var_shader_in) {
            if (iter_var->data.location == location)
               exec_node_remove(&iter_var->node);
         }
         continue;
      }

      /* Update the type of the stored variable, remove any fractional vars. */
      nir_variable *var = NULL;
      nir_alu_type base_type = 0;
      nir_foreach_variable_with_modes_safe (iter_var,
                                            shader,
                                            nir_var_shader_in) {
         if (iter_var->data.location != location)
            continue;

         const struct glsl_type *elem_type =
            glsl_without_array_or_matrix(iter_var->type);
         nir_alu_type var_type = nir_get_nir_type_for_glsl_type(elem_type);
         if (!base_type)
            base_type = var_type;

         if (!iter_var->data.location_frac) {
            if (!var) {
               var = iter_var;
               continue;
            }
         }

         exec_node_remove(&iter_var->node);
      }

      if (!var && !base_type) {
         nir_alu_type load_type = 0;
         if (!pco_pvi_find_load_input_type(shader, location, &load_type))
            continue;
         base_type = nir_alu_type_get_base_type(load_type);
         if (!base_type) {
            enum glsl_base_type fmt_gtype = base_type_from_fmt(format);
            if (fmt_gtype != GLSL_TYPE_ERROR)
               base_type = nir_get_nir_type_for_glsl_base_type(fmt_gtype);
         }
      }

      if (!var) {
         if (!base_type)
            continue;

         /* An attrib var was missing or fractional; create the canonical slot var. */
         var = nir_variable_create(shader, nir_var_shader_in, NULL, NULL);
         var->data.location = location;
      }

      unsigned format_dwords =
         DIV_ROUND_UP(util_format_get_blocksize(format), sizeof(uint32_t));
      var->type = glsl_uvec_type(format_dwords);

      nir_def *packed_comps[4];
      for (unsigned c = 0; c < ARRAY_SIZE(packed_comps); ++c) {
         packed_comps[c] = nir_load_input(&b,
                                          1,
                                          32,
                                          nir_imm_int(&b, 0),
                                          .range = 1,
                                          .component = c,
                                          .dest_type = nir_type_invalid | 32,
                                          .io_semantics = (nir_io_semantics){
                                             .location = location,
                                             .num_slots = 1,
                                          });
      }

      state.attribs[u] =
         unpack_from_format(&b, packed_comps, base_type, format, 4);
   }

   nir_shader_intrinsics_pass(shader,
                              lower_pvi,
                              nir_metadata_control_flow,
                              &state);

   return true;
}

/**
 * \brief Checks if the point size is written, saving the intrinsic if so.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if the instruction was lowered.
 */
static bool
find_psiz_write(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
   if (io_semantics.location == VARYING_SLOT_PSIZ) {
      nir_intrinsic_instr **psiz_write = cb_data;
      *psiz_write = intr;
   }

   return false;
}

static inline nir_xfb_output_info *
xfb_output_info_for_varying(const nir_shader *shader, gl_varying_slot location)
{
   if (!shader->xfb_info)
      return NULL;

   for (unsigned u = 0; u < shader->xfb_info->output_count; ++u)
      if (shader->xfb_info->outputs[u].location == location)
         return &shader->xfb_info->outputs[u];

   return NULL;
}

static bool
alloc_free_varying_slots(const nir_shader *producer,
                         const nir_shader *consumer,
                         unsigned num_slots,
                         gl_varying_slot *out_slot);

/**
 * \brief Vertex shader point size pass for xfb.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_point_size_xfb(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_VERTEX);

   nir_intrinsic_instr *psiz_write = NULL;
   nir_shader_intrinsics_pass(shader,
                              find_psiz_write,
                              nir_metadata_all,
                              &psiz_write);

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);

   /* No point size written, nothing to do. */
   if (!psiz_write)
      return nir_no_progress(impl);

   nir_xfb_output_info *xfb_output_info =
      xfb_output_info_for_varying(shader, VARYING_SLOT_PSIZ);

   /* No xfb outputs using point size. */
   if (!xfb_output_info)
      return nir_no_progress(impl);

   /* Find unused varying slot to use and create the new variable. */
   gl_varying_slot clone_slot;
   if (!alloc_free_varying_slots(shader, NULL, 1, &clone_slot))
      return nir_no_progress(impl);

   nir_create_variable_with_location(shader,
                                     nir_var_shader_out,
                                     clone_slot,
                                     glsl_float_type());

   xfb_output_info->location = clone_slot;

   nir_builder b = nir_builder_at(
         nir_after_block(nir_impl_last_block(impl)));

   nir_store_output(&b,
         psiz_write->src[0].ssa,
         psiz_write->src[1].ssa,
         .base = 0,
         .range = 1,
         .write_mask = 1,
         .component = 0,
         .src_type = nir_type_float32,
         .io_semantics = (nir_io_semantics){
         .location = clone_slot,
         .num_slots = 1,
         });

   return nir_progress(true, impl, nir_metadata_control_flow);
}

/**
 * \brief Vertex shader point size pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_point_size(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_VERTEX);

   nir_intrinsic_instr *psiz_write = NULL;
   nir_shader_intrinsics_pass(shader,
                              find_psiz_write,
                              nir_metadata_all,
                              &psiz_write);

   /* Nothing to do if the shader already writes the point size. */
   if (psiz_write)
      return false;

   /* Create a point size variable if there isn't one. */
   nir_get_variable_with_location(shader,
                                  nir_var_shader_out,
                                  VARYING_SLOT_PSIZ,
                                  glsl_float_type());

   nir_function_impl *entrypoint = nir_shader_get_entrypoint(shader);
   /* Add a point size write. */
   nir_builder b = nir_builder_at(
      nir_after_block(nir_impl_last_block(entrypoint)));

   nir_store_output(&b,
                    nir_imm_float(&b, PVR_POINT_SIZE_RANGE_MIN),
                    nir_imm_int(&b, 0),
                    .base = 0,
                    .range = 1,
                    .write_mask = 1,
                    .component = 0,
                    .src_type = nir_type_float32,
                    .io_semantics = (nir_io_semantics){
                       .location = VARYING_SLOT_PSIZ,
                       .num_slots = 1,
                    });

   return nir_progress(true, entrypoint,
                nir_metadata_control_flow);
}

static bool lower_front_face(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *face_ccw = nir_load_face_ccw_pco(b);
   nir_def *front_face = nir_ieq_imm(b, face_ccw, 0);

   nir_def *ff_op = nir_load_front_face_op_pco(b);
   nir_def *ff_elems[] = {
      [PCO_FRONT_FACE_OP_NOP] = front_face,
      [PCO_FRONT_FACE_OP_SWAP] = nir_inot(b, front_face),
      [PCO_FRONT_FACE_OP_TRUE] = nir_imm_true(b),
   };

   nir_def *ff_selected =
      nir_select_from_ssa_def_array(b, ff_elems, ARRAY_SIZE(ff_elems), ff_op);
   nir_def_rewrite_uses(&intr->def, ff_selected);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_sample_mask_in(nir_builder *b,
                                 nir_intrinsic_instr *intr,
                                 bool use_input_coverage)
{
   nir_def *mask =
      nir_ubitfield_extract_imm(b,
                                nir_load_fs_meta_pco(b),
                                PVR_FS_META_SAMPLE_MASK_OFFSET,
                                PVR_FS_META_SAMPLE_MASK_LENGTH);
   /* Leave the pixel's input coverage for SAVMSK.ICM. VM is limited to
    * the current invocation, which may serve just one sample.
    */
   nir_def *coverage = use_input_coverage ? nir_load_sample_mask_in(b)
                                          : nir_load_savmsk_vm_pco(b);
   mask = nir_iand(b, mask, coverage);
   nir_def_rewrite_uses(&intr->def, mask);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_fs_intr(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_front_face:
      return lower_front_face(b, intr);

   case nir_intrinsic_load_sample_mask_in:
      return lower_sample_mask_in(b, intr, *(const bool *)cb_data);

   /* Drop these, already handled by nir_lower_is_helper_invocation. */
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
      nir_instr_remove(&intr->instr);
      return true;

   default:
      break;
   }

   return false;
}

bool pco_nir_lower_fs_intrinsics(nir_shader *shader, bool use_input_coverage)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_intrinsics_pass(shader,
                                     lower_fs_intr,
                                     nir_metadata_control_flow,
                                     &use_input_coverage);
}

static bool
lower_vs_intr(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *cb_data)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   /* First vs base vertex is handled in the PDS, so they're equivalent. */
   case nir_intrinsic_load_first_vertex:
      nir_def_replace(&intr->def, nir_load_base_vertex(b));
      nir_instr_free(&intr->instr);
      return true;

   default:
      break;
   }

   return false;
}

bool pco_nir_lower_vs_intrinsics(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_VERTEX);

   return nir_shader_intrinsics_pass(shader,
                                     lower_vs_intr,
                                     nir_metadata_control_flow,
                                     NULL);
}

void pco_nir_lower_clip_cull_vars(nir_shader *shader)
{
   unsigned clip_cull_comps = shader->info.clip_distance_array_size +
                              shader->info.cull_distance_array_size;
   if (!clip_cull_comps)
      return;

   /* Remove the old variables. */
   const gl_varying_slot clip_cull_locations[] = {
      VARYING_SLOT_CLIP_DIST0,
      VARYING_SLOT_CLIP_DIST1,
   };

   nir_variable *var;
   for (unsigned u = 0; u < ARRAY_SIZE(clip_cull_locations); ++u) {
      gl_varying_slot location = clip_cull_locations[u];
      while ((var = nir_find_variable_with_location(shader,
                                                    nir_var_shader_out,
                                                    location))) {
         exec_node_remove(&var->node);
      }
   }

   /* Create new variables. */
   nir_create_variable_with_location(shader,
                                     nir_var_shader_out,
                                     VARYING_SLOT_CLIP_DIST0,
                                     glsl_vec_type(MIN2(clip_cull_comps, 4)));

   if (clip_cull_comps > 4) {
      nir_create_variable_with_location(shader,
                                        nir_var_shader_out,
                                        VARYING_SLOT_CLIP_DIST1,
                                        glsl_vec_type(clip_cull_comps - 4));
   }
}

static bool
clone_clip_cull_stores(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!deref || deref->deref_type != nir_deref_type_array ||
       !nir_deref_mode_is(deref, nir_var_shader_out))
      return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || (var->data.location != VARYING_SLOT_CLIP_DIST0 &&
                var->data.location != VARYING_SLOT_CLIP_DIST1))
      return false;

   b->cursor = nir_after_instr(&intr->instr);

   unsigned var_index = var->data.location - VARYING_SLOT_CLIP_DIST0;
   nir_def *index =
      nir_iadd_imm(b, deref->arr.index.ssa, var->data.location_frac);
   index = nir_iadd_imm(b, index, var_index * 4);

   nir_variable *clone_var = data;
   nir_store_array_var(b, clone_var, index, intr->src[1].ssa, 1);

   return true;
}

static bool
swap_clip_cull_load(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!deref || deref->deref_type != nir_deref_type_array ||
       !nir_deref_mode_is(deref, nir_var_shader_in))
      return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || (var->data.location != VARYING_SLOT_CLIP_DIST0 &&
                var->data.location != VARYING_SLOT_CLIP_DIST1))
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   unsigned var_index = var->data.location - VARYING_SLOT_CLIP_DIST0;
   nir_def *index =
      nir_iadd_imm(b, deref->arr.index.ssa, var->data.location_frac);
   index = nir_iadd_imm(b, index, var_index * 4);

   nir_variable *clone_var = cb_data;
   nir_def *loaded_clone_var = nir_load_array_var(b, clone_var, index);
   nir_def_rewrite_uses(&intr->def, loaded_clone_var);
   nir_instr_remove(&intr->instr);
   return true;
}

static uint64_t
used_generic_varying_mask(const nir_shader *shader, nir_variable_mode mode)
{
   STATIC_ASSERT(MAX_VARYING <= 64);

   if (!shader)
      return 0;

   uint64_t mask = 0;
   nir_foreach_variable_with_modes (var, shader, mode) {
      if (var->data.location < VARYING_SLOT_VAR0 ||
          var->data.location >= VARYING_SLOT_MAX) {
         continue;
      }

      unsigned slot = var->data.location - VARYING_SLOT_VAR0;
      unsigned count = nir_variable_count_slots(var, var->type);
      if (!count)
         continue;

      unsigned clamped = MIN2(count, MAX_VARYING - slot);
      mask |= BITFIELD64_RANGE(slot, clamped);
   }

   return mask;
}

static bool
alloc_free_varying_slots(const nir_shader *producer,
                         const nir_shader *consumer,
                         unsigned num_slots,
                         gl_varying_slot *out_slot)
{
   if (!num_slots || num_slots > MAX_VARYING)
      return false;

   uint64_t used_mask =
      used_generic_varying_mask(producer, nir_var_shader_out) |
      used_generic_varying_mask(consumer, nir_var_shader_in);

   if (producer && producer->xfb_info) {
      for (unsigned u = 0; u < producer->xfb_info->output_count; ++u) {
         gl_varying_slot loc = producer->xfb_info->outputs[u].location;
         if (loc >= VARYING_SLOT_VAR0 && loc < VARYING_SLOT_MAX)
            used_mask |= BITFIELD64_BIT(loc - VARYING_SLOT_VAR0);
      }
   }

   for (unsigned slot = 0; slot + num_slots <= MAX_VARYING; ++slot) {
      uint64_t need = BITFIELD64_RANGE(slot, num_slots);
      if (!(used_mask & need)) {
         *out_slot = VARYING_SLOT_VAR0 + slot;
         return true;
      }
   }

   return false;
}

bool pco_nir_link_clip_cull_vars(nir_shader *producer, nir_shader *consumer)
{
   if (producer->info.stage != MESA_SHADER_VERTEX ||
       (consumer && consumer->info.stage != MESA_SHADER_FRAGMENT)) {
      return false;
   }

   unsigned clip_cull_comps;
   if (consumer) {
      clip_cull_comps = consumer->info.clip_distance_array_size +
                        consumer->info.cull_distance_array_size;
   } else {
      clip_cull_comps = producer->info.clip_distance_array_size +
                        producer->info.cull_distance_array_size;
   }

   /* Skip if clip/cull comps aren't actually consumed. */
   if (!clip_cull_comps || (!consumer && !producer->xfb_info))
      return false;

   const glsl_type *clone_var_type =
      glsl_array_type(glsl_float_type(), clip_cull_comps, 0);

   /* Find contiguous unused generic varying slots and create the variables. */
   unsigned num_slots = glsl_count_attribute_slots(clone_var_type, false);
   if (!consumer && producer->xfb_info) {
      nir_xfb_info *xfb_info = producer->xfb_info;
      for (unsigned u = 0; u < xfb_info->output_count; ++u) {
         gl_varying_slot location = xfb_info->outputs[u].location;
         if (location != VARYING_SLOT_CLIP_DIST0 &&
             location != VARYING_SLOT_CLIP_DIST1) {
            continue;
         }

         unsigned last_comp = util_last_bit(xfb_info->outputs[u].component_mask);
         if (!last_comp)
            continue;

         unsigned offset = (location - VARYING_SLOT_CLIP_DIST0) * 4;
         num_slots = MAX2(num_slots, offset + last_comp);
      }
   }

   gl_varying_slot clone_slot;
   if (!alloc_free_varying_slots(producer, consumer, num_slots, &clone_slot))
      return false;

   nir_variable *clone_var =
      nir_variable_create(producer, nir_var_shader_out, clone_var_type, NULL);
   clone_var->data.location = clone_slot;

   nir_shader_intrinsics_pass(producer,
                              clone_clip_cull_stores,
                              nir_metadata_control_flow,
                              clone_var);

   if (consumer) {
      clone_var =
         nir_variable_create(consumer, nir_var_shader_in, clone_var_type, NULL);
      clone_var->data.location = clone_slot;

      nir_shader_intrinsics_pass(consumer,
                                 swap_clip_cull_load,
                                 nir_metadata_control_flow,
                                 clone_var);
   } else if (producer->xfb_info) {
      /* TODO: we do this in this manner because of the cloned clip/cull
       * array(s) being "scalarised" to one varying per element... there are
       * better ways.
       */
      unsigned output_count = 0;
      nir_xfb_info *xfb_info = producer->xfb_info;

      for (unsigned u = 0; u < xfb_info->output_count; ++u) {
         gl_varying_slot location = xfb_info->outputs[u].location;

         if (location != VARYING_SLOT_CLIP_DIST0 &&
             location != VARYING_SLOT_CLIP_DIST1) {
            ++output_count;
            continue;
         }

         output_count += util_bitcount(xfb_info->outputs[u].component_mask);
      }

      nir_xfb_info *xfb =
         rzalloc_size(producer, nir_xfb_info_size(output_count));
      memcpy(xfb, xfb_info, sizeof(*xfb));
      xfb->output_count = output_count;

      unsigned output = 0;
      for (unsigned u = 0; u < xfb_info->output_count; ++u) {
         gl_varying_slot location = xfb_info->outputs[u].location;

         if (location != VARYING_SLOT_CLIP_DIST0 &&
             location != VARYING_SLOT_CLIP_DIST1) {
            memcpy(&xfb->outputs[output++],
                   &xfb_info->outputs[u],
                   sizeof(*xfb->outputs));
            continue;
         }

         unsigned offset = (location - VARYING_SLOT_CLIP_DIST0) * 4;

         unsigned comp = 0;
         u_foreach_bit (b, xfb_info->outputs[u].component_mask) {
            xfb->outputs[output++] = (nir_xfb_output_info){
               .buffer = xfb_info->outputs[u].buffer,
               .offset = xfb_info->outputs[u].offset + comp,
               .location = clone_slot + offset + b,
               .high_16bits = xfb_info->outputs[u].high_16bits,
               .component_mask = 1,
               .component_offset = 0,
            };

            /* TODO: hardcoded size of 4 for now... might be ok overall since
             * clip/cull array types are fixed?
             */
            comp += 4;
         }
      }
      assert(output == output_count);

      ralloc_free(producer->xfb_info);
      producer->xfb_info = xfb;
   }

   return true;
}

static nir_def *alu_iter(nir_builder *b,
                         nir_def *coords,
                         unsigned component,
                         struct nir_io_semantics io_semantics)
{
   nir_def *coeffs = nir_load_fs_coeffs_pco(b,
                                            .component = component,
                                            .io_semantics = io_semantics);

   nir_def *result = nir_ffma_weak(b,
                                   nir_channel(b, coeffs, 1),
                                   nir_channel(b, coords, 1),
                                   nir_channel(b, coeffs, 2));
   result =
      nir_ffma_weak(b, nir_channel(b, coeffs, 0), nir_channel(b, coords, 0), result);

   return result;
}

static nir_def *fs_is_single_sampled_covmsk(nir_builder *b)
{
   nir_def *msaa_samples = nir_bit_count(
      b,
      nir_u2u32(b, nir_alpha_to_coverage(b, nir_imm_float(b, 1.0f))));

   return nir_ieq_imm(b, msaa_samples, 1);
}

static nir_def *fs_is_single_sampled_meta(nir_builder *b)
{
   return nir_ieq_imm(
      b,
      nir_ubitfield_extract_imm(b,
                                nir_load_fs_meta_pco(b),
                                PVR_FS_META_SAMPLE_SHADING,
                                PVR_FS_META_SAMPLE_SHADING_LENGTH),
      0);
}

/* TODO: revisit */
static nir_def *fs_is_single_sampled(nir_builder *b)
{
   return b->shader->info.internal ? fs_is_single_sampled_covmsk(b)
                                   : fs_is_single_sampled_meta(b);
}

static bool
lower_sample_pos(nir_builder *b, nir_intrinsic_instr *intr, pco_fs_data *fs)
{
   b->cursor = nir_before_instr(&intr->instr);

   fs->uses.sample_locations = true;
   if (fs->rasterization_samples == 1) {
      nir_def_replace(&intr->def, nir_imm_vec2(b, 0.5f, 0.5f));
      nir_instr_free(&intr->instr);
      return true;
   }

   nir_def *sample_id = intr->intrinsic == nir_intrinsic_load_sample_pos
                           ? nir_load_sample_id(b)
                           : intr->src[0].ssa;
   nir_def *packed_sample_location;

   /* Volcanic specializes the fragment shader for a fixed sample count.
    * Inline the standard positions (low nibble X, high nibble Y, in
    * sixteenths of a pixel) instead of indexing a shared table.
    */
   switch (fs->rasterization_samples) {
   case 2:
      packed_sample_location = nir_imm_int(b, 0x44cc);
      break;
   case 4:
      packed_sample_location = nir_imm_int(b, 0xeaa26e26);
      break;
   case 8:
      packed_sample_location = nir_bcsel(b,
                                         nir_ult_imm(b, sample_id, 4),
                                         nir_imm_int(b, 0x359db759),
                                         nir_imm_int(b, 0x1ffb71d3));
      break;
   default: {
      /* Rogue leaves the sample count dynamic (zero). */
      nir_def *msaa_samples = nir_bit_count(
         b, nir_u2u32(b, nir_alpha_to_coverage(b, nir_imm_float(b, 1.0f))));
      nir_def *dword_index =
         nir_ishr_imm(b, nir_iadd(b, msaa_samples, sample_id), 2);
      packed_sample_location = nir_load_packed_sample_location_pco(b, dword_index);
      break;
   }
   }

   nir_def *byte_index = nir_iand_imm(b, sample_id, 0b11);

   packed_sample_location =
      nir_extract_u8(b, packed_sample_location, byte_index);

   nir_def *sample_location =
      nir_vec2(b,
               nir_ubitfield_extract_imm(b, packed_sample_location, 0, 4),
               nir_ubitfield_extract_imm(b, packed_sample_location, 4, 4));

   sample_location = nir_u2f32(b, sample_location);
   sample_location = nir_fdiv_imm(b, sample_location, 16.0f);
   if (!fs->rasterization_samples)
      sample_location = nir_bcsel(b,
                                  fs_is_single_sampled(b),
                                  nir_imm_vec2(b, 0.5f, 0.5f),
                                  sample_location);

   nir_def_replace(&intr->def, sample_location);
   nir_instr_free(&intr->instr);

   return true;
}

static bool
lower_interp(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   pco_fs_data *fs = cb_data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_from_id:
      return lower_sample_pos(b, intr, fs);

   case nir_intrinsic_load_interpolated_input:
      break;

   default:
      return false;
   }

   nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
   assert(bary);

   /* Skip cases that don't need handling. */
   if (bary->intrinsic != nir_intrinsic_load_barycentric_at_offset)
      return false;

   assert(nir_src_as_uint(intr->src[1]) == 0);

   nir_def *coords = nir_load_tile_coord_pco(b, 2);
   coords = nir_fadd(b, coords, bary->src[0].ssa);

   enum glsl_interp_mode interp_mode = nir_intrinsic_interp_mode(bary);
   nir_def *rhw = alu_iter(b,
                           coords,
                           3,
                           (struct nir_io_semantics){
                              .location = VARYING_SLOT_POS,
                              .num_slots = 1,
                           });

   nir_def *comps[4];
   for (unsigned u = 0; u < intr->def.num_components; ++u) {
      comps[u] = alu_iter(b, coords, u, nir_intrinsic_io_semantics(intr));
      if (interp_mode != INTERP_MODE_NOPERSPECTIVE)
         comps[u] = nir_fdiv(b, comps[u], rhw);
   }

   nir_def *repl = nir_vec(b, comps, intr->def.num_components);
   nir_def_replace(&intr->def, repl);
   nir_instr_free(&intr->instr);

   return true;
}

bool pco_nir_lower_interpolation(nir_shader *shader, pco_fs_data *fs)
{
   bool progress = false;

   progress |= nir_opt_barycentric(shader, true);
   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_interp,
                                          nir_metadata_control_flow,
                                          fs);

   return progress;
}

static bool lower_load_view_index_fs(struct nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_load_view_index)
      return false;

   nir_variable *view_index_var = cb_data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_var(b, view_index_var));
   nir_instr_free(&intr->instr);

   return true;
}

bool pco_nir_link_multiview(nir_shader *producer,
                            nir_shader *consumer,
                            pco_data *consumer_data)
{
   if (producer->info.stage != MESA_SHADER_VERTEX ||
       consumer->info.stage != MESA_SHADER_FRAGMENT ||
       !consumer_data->common.multiview) {
      return false;
   }

   /* Find unused generic varying slot for the view index. */
   gl_varying_slot view_index_slot;
   if (!alloc_free_varying_slots(producer, consumer, 1, &view_index_slot))
      return false;
   consumer_data->fs.view_index_slot = view_index_slot;

   /* Create output variable in the producer. */
   nir_variable *view_index_var = nir_variable_create(producer,
                                                      nir_var_shader_out,
                                                      glsl_uint_type(),
                                                      "view_index");
   view_index_var->data.location = view_index_slot;
   view_index_var->data.interpolation = INTERP_MODE_FLAT;
   view_index_var->data.always_active_io = true;

   /* Store view index in the producer. */
   nir_builder b = nir_builder_at(nir_after_block(
      nir_impl_last_block(nir_shader_get_entrypoint(producer))));
   nir_store_var(&b, view_index_var, nir_load_view_index(&b), 1);

   /* Create input variable in the consumer. */
   view_index_var = nir_variable_create(consumer,
                                        nir_var_shader_in,
                                        glsl_uint_type(),
                                        "view_index");
   view_index_var->data.location = view_index_slot;
   view_index_var->data.interpolation = INTERP_MODE_FLAT;
   view_index_var->data.always_active_io = true;

   /* Lower view index loads in the consumer. */
   nir_shader_intrinsics_pass(consumer,
                              lower_load_view_index_fs,
                              nir_metadata_control_flow,
                              view_index_var);

   return true;
}
