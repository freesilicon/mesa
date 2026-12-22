/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_cmat.c
 *
 * \brief Lowers subgroup-scope cooperative matrices for Volcanic.
 *
 * Every matrix is cut into equally sized slices, one per subgroup lane, by
 * walking its components in "line" order: A and accumulator matrices are
 * walked row by row, B matrices column by column. A slice lives in the lane's
 * registers as packed dwords, so both sides of a multiply always have
 * consecutive K components next to each other in a dword. With 128 lanes:
 *
 *    64x32 (A)                lane = row * 2 + col / 16    16 components
 *    64x16 (A, accumulator)   lane = row * 2 + col / 8     8 components
 *    16x32 (A)                lane = row * 8 + col / 4     4 components
 *    16x16 (A, accumulator)   lane = row * 8 + col / 2     2 components
 *    32x16 (B)                lane = col * 8 + row / 4     4 components
 *    16x16 (B)                lane = col * 8 + row / 2     2 components
 *
 * A result component needs a whole row of A and a whole column of B, neither
 * of which fits in a slice. cmat_muladd therefore stages both operands in
 * shared memory, loads them back one block of K components at a time to limit
 * the number of live registers, and accumulates with packed dot products:
 *
 *    FP16   ffma(a.lo, b.lo, ffma(a.hi, b.hi, acc)), folded by the PCO
 *           translation to one FOP.FMAD with F16X2 operands
 *    INT8   udot_4x8_uadd, i.e. one DOT8
 *
 * Products are always summed up in 32 bits. FP16 accumulators are widened
 * before the first one and rounded once, after the last.
 *
 * Staging takes two subgroup barriers: one between the stores and the loads,
 * and one after the loads, because the next operation (or loop iteration)
 * overwrites the staging area. No other operation needs a barrier, apart from
 * transposing an accumulator.
 */

#include "nir.h"
#include "nir_builder.h"
#include "nir_deref.h"
#include "pco.h"
#include "pco_internal.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/u_math.h"

#include <assert.h>
#include <stdbool.h>
#include <string.h>

/* 64x32 components, or 64x16 32-bit ones, over the smallest (32-lane) subgroup.
 */
#define CMAT_MAX_SLICE_COMPS 64U
#define CMAT_MAX_SLICE_WORDS 32U

/* Packed dwords of each row of A/column of B that are in registers at a time.
 * This is the size of a staging load, so smaller blocks would take more loads.
 */
#define CMAT_K_BLOCK_WORDS 4U

/** How a cooperative matrix is distributed over the subgroup. */
struct cmat_layout {
   enum glsl_base_type type;
   bool by_column; /** Lines are columns (B) rather than rows (A, C). */
   unsigned rows;
   unsigned cols;
   unsigned line; /** Components per line. */
   unsigned bits; /** Bits per component. */
   unsigned comps; /** Components per slice. */
   unsigned words; /** Dwords per slice. */
};

struct cmat_state {
   unsigned lanes;
   struct hash_table *types;

   /** Per-subgroup staging copies of the operands of a multiply. */
   nir_variable *stage[2];
   unsigned stage_words[2];
};

enum cmat_stage {
   CMAT_STAGE_A, /** Also used to transpose accumulators. */
   CMAT_STAGE_B,
};

static struct cmat_layout cmat_get_layout(const struct cmat_state *state,
                                          struct glsl_cmat_description desc)
{
   const unsigned bits = glsl_base_type_bit_size(desc.element_type);
   const unsigned comps = desc.rows * desc.cols / state->lanes;
   const bool by_column = desc.use == GLSL_CMAT_USE_B;

   assert(desc.scope == SCOPE_SUBGROUP);
   assert(util_is_power_of_two_nonzero(desc.rows) &&
          util_is_power_of_two_nonzero(desc.cols));
   assert(comps && comps <= CMAT_MAX_SLICE_COMPS);

   return (struct cmat_layout){
      .type = desc.element_type,
      .by_column = by_column,
      .rows = desc.rows,
      .cols = desc.cols,
      .line = by_column ? desc.rows : desc.cols,
      .bits = bits,
      .comps = comps,
      .words = DIV_ROUND_UP(comps * bits, 32U),
   };
}

static struct glsl_cmat_description cmat_src_desc(nir_src src)
{
   return *glsl_get_cmat_description(nir_src_as_deref(src)->type);
}

static struct cmat_layout cmat_src_layout(const struct cmat_state *state,
                                          nir_src src)
{
   return cmat_get_layout(state, cmat_src_desc(src));
}

/* Slices are arrays of dwords. */
static const struct glsl_type *cmat_slice_type(const struct cmat_layout *layout)
{
   return glsl_array_type(glsl_uint_type(), layout->words, 0);
}

static const struct glsl_type *cmat_remap_type(struct cmat_state *state,
                                               const struct glsl_type *type)
{
   struct hash_entry *entry = _mesa_hash_table_search(state->types, type);
   if (entry)
      return entry->data;

   const struct glsl_type *new_type = type;
   if (glsl_type_is_cmat(type)) {
      struct cmat_layout layout =
         cmat_get_layout(state, *glsl_get_cmat_description(type));
      new_type = cmat_slice_type(&layout);
   } else if (glsl_type_is_array(type)) {
      const struct glsl_type *elem = glsl_get_array_element(type);
      const struct glsl_type *new_elem = cmat_remap_type(state, elem);
      if (new_elem != elem) {
         new_type = glsl_array_type(new_elem,
                                    glsl_get_length(type),
                                    glsl_get_explicit_stride(type));
      }
   }

   _mesa_hash_table_insert(state->types, type, (void *)new_type);
   return new_type;
}

/* The variable behind a matrix deref is only retyped once all of its users
 * have been lowered, so go through a cast that nir_opt_deref later drops.
 */
static nir_deref_instr *cmat_slice_deref(nir_builder *b,
                                         const struct cmat_layout *layout,
                                         nir_src src)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   return nir_build_deref_cast(b, &deref->def, deref->modes,
                               cmat_slice_type(layout), 0);
}

static void cmat_load_slice(nir_builder *b, const struct cmat_layout *layout,
                            nir_src src, nir_def **words)
{
   nir_deref_instr *slice = cmat_slice_deref(b, layout, src);
   for (unsigned w = 0; w < layout->words; ++w)
      words[w] = nir_load_deref(b, nir_build_deref_array_imm(b, slice, w));
}

static void cmat_store_slice(nir_builder *b, const struct cmat_layout *layout,
                             nir_src dst, nir_def **words)
{
   nir_deref_instr *slice = cmat_slice_deref(b, layout, dst);
   for (unsigned w = 0; w < layout->words; ++w)
      nir_store_deref(b, nir_build_deref_array_imm(b, slice, w), words[w], 1);
}

static nir_def *cmat_unpack_comp(nir_builder *b, unsigned bits,
                                 nir_def *const *words, unsigned comp)
{
   const unsigned bit = comp * bits;
   return nir_u2uN(b, nir_ushr_imm(b, words[bit / 32U], bit % 32U), bits);
}

static void cmat_unpack_slice(nir_builder *b, const struct cmat_layout *layout,
                              nir_def *const *words, nir_def **comps)
{
   for (unsigned c = 0; c < layout->comps; ++c)
      comps[c] = cmat_unpack_comp(b, layout->bits, words, c);
}

static void cmat_pack_slice(nir_builder *b, const struct cmat_layout *layout,
                            nir_def *const *comps, nir_def **words)
{
   memset(words, 0, layout->words * sizeof(*words));
   for (unsigned c = 0; c < layout->comps; ++c) {
      const unsigned bit = c * layout->bits;
      nir_def *comp =
         nir_ishl_imm(b, nir_u2u32(b, comps[c]), bit % 32U);
      nir_def **word = &words[bit / 32U];
      *word = *word ? nir_ior(b, *word, comp) : comp;
   }
}

/* Returns the line, and the position within it, of a component of the calling
 * lane's slice. Slices either evenly divide a line or are made of whole lines.
 */
static void cmat_comp_position(nir_builder *b, const struct cmat_state *state,
                               const struct cmat_layout *layout, unsigned comp,
                               nir_def **line, nir_def **pos)
{
   nir_def *lane = nir_load_subgroup_invocation(b);

   assert(comp < layout->comps);
   if (layout->comps < layout->line) {
      const unsigned slices = layout->line / layout->comps;
      *line = nir_udiv_imm(b, lane, slices);
      *pos = nir_iadd_imm(b,
                          nir_imul_imm(b, nir_umod_imm(b, lane, slices),
                                       layout->comps),
                          comp);
   } else {
      const unsigned lines = layout->comps / layout->line;
      *line = nir_iadd_imm(b, nir_imul_imm(b, lane, lines), comp / layout->line);
      *pos = nir_imm_int(b, comp % layout->line);
   }
}

static bool lower_cmat_load_store(nir_builder *b, struct cmat_state *state,
                                  nir_intrinsic_instr *intr)
{
   const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
   const struct cmat_layout layout = cmat_src_layout(state, intr->src[!is_load]);
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   const unsigned comp_bytes = layout.bits / 8U;
   nir_def *stride = nir_u2u32(b, intr->src[2].ssa);

   /* The stride counts elements of the pointed-to type. */
   nir_deref_instr *ptr = nir_src_as_deref(intr->src[is_load]);
   ptr = nir_build_deref_cast(b, &ptr->def, ptr->modes, ptr->type,
                              glsl_get_bit_size(ptr->type) / 8U *
                                 glsl_get_vector_elements(ptr->type));
   const unsigned ptr_bits = ptr->def.bit_size;

   /* When memory holds consecutive components of our lines, move whole dwords
    * (bursts of up to four). Vulkan requires the pointer and the stride to be
    * aligned to the smaller of 16 bytes and the size of a line in memory.
    */
   const bool contiguous =
      layout.by_column == (nir_intrinsic_matrix_layout(intr) ==
                           GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   const unsigned mem_line_bytes =
      (contiguous ? layout.line : layout.rows * layout.cols / layout.line) *
      comp_bytes;
   const unsigned align = MIN2(mem_line_bytes, 16U);
   const unsigned run_bytes = MIN2(layout.comps, layout.line) * comp_bytes;

   unsigned bits = layout.bits;
   unsigned burst = 1;
   if (contiguous) {
      bits = MIN2(run_bytes * 8U, 32U);
      burst = MIN2(run_bytes * 8U / bits, 4U);
   }
   const unsigned comps_per_unit = bits / layout.bits;
   const struct glsl_type *unit_type =
      glsl_vector_type(glsl_get_base_type(glsl_uintN_t_type(bits)), burst);
   const unsigned num_units = layout.comps / comps_per_unit;

   nir_def *words[CMAT_MAX_SLICE_WORDS];
   nir_def *units[CMAT_MAX_SLICE_COMPS];
   if (!is_load) {
      cmat_load_slice(b, &layout, intr->src[1], words);
      for (unsigned u = 0; u < num_units; ++u)
         units[u] = cmat_unpack_comp(b, bits, words, u);
   }

   for (unsigned u = 0; u < num_units; u += burst) {
      nir_def *line, *pos;
      cmat_comp_position(b, state, &layout, u * comps_per_unit, &line, &pos);
      if (!contiguous)
         SWAP(line, pos);

      nir_deref_instr *base = nir_build_deref_ptr_as_array(
         b, ptr, nir_u2uN(b, nir_imul(b, line, stride), ptr_bits));
      base = nir_build_deref_cast_with_alignment(b, &base->def, base->modes,
                                                 glsl_uintN_t_type(bits),
                                                 bits / 8U, align, 0);
      nir_deref_instr *elem = nir_build_deref_ptr_as_array(
         b, base, nir_u2uN(b, nir_udiv_imm(b, pos, comps_per_unit), ptr_bits));
      if (burst > 1) {
         elem = nir_build_deref_cast(b, &elem->def, elem->modes, unit_type,
                                     burst * bits / 8U);
      }

      if (is_load) {
         nir_def *vec = nir_load_deref_with_access(b, elem, access);
         for (unsigned c = 0; c < burst; ++c)
            units[u + c] = nir_channel(b, vec, c);
      } else {
         nir_store_deref_with_access(b, elem, nir_vec(b, &units[u], burst),
                                     nir_component_mask(burst), access);
      }
   }

   if (is_load) {
      struct cmat_layout unit_layout = layout;
      unit_layout.bits = bits;
      unit_layout.comps = num_units;
      cmat_pack_slice(b, &unit_layout, units, words);
      cmat_store_slice(b, &layout, intr->src[0], words);
   }

   nir_instr_remove(&intr->instr);
   return true;
}

/* Slices smaller than a dword are staged in a dword each, rather than with
 * subword stores that would need atomics in global memory. The payload is
 * already shifted into place, so a reader just has to OR the slots together.
 */
static unsigned cmat_slots_per_word(const struct cmat_layout *layout)
{
   return MAX2(32U / (layout->comps * layout->bits), 1U);
}

static unsigned cmat_stage_num_words(const struct cmat_state *state,
                                     const struct cmat_layout *layout)
{
   return state->lanes * layout->words;
}

static nir_deref_instr *cmat_stage_deref(nir_builder *b,
                                         const struct cmat_state *state,
                                         enum cmat_stage stage, nir_def *word,
                                         unsigned count)
{
   nir_deref_instr *deref = nir_build_deref_var(b, state->stage[stage]);
   nir_def *base =
      nir_imul_imm(b, nir_load_subgroup_id(b), state->stage_words[stage]);

   deref = nir_build_deref_cast(b, &deref->def, nir_var_mem_shared,
                                glsl_uint_type(), 4);
   deref = nir_build_deref_ptr_as_array(b, deref, nir_iadd(b, base, word));
   if (count > 1) {
      deref = nir_build_deref_cast(b, &deref->def, nir_var_mem_shared,
                                   glsl_vector_type(GLSL_TYPE_UINT, count),
                                   count * 4U);
   }
   return deref;
}

static void cmat_stage_store(nir_builder *b, const struct cmat_state *state,
                             const struct cmat_layout *layout,
                             enum cmat_stage stage, nir_def **words)
{
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *base = nir_imul_imm(b, lane, layout->words);
   const unsigned slots = cmat_slots_per_word(layout);

   if (slots > 1) {
      nir_def *shift =
         nir_imul_imm(b, nir_umod_imm(b, lane, slots), 32U / slots);
      nir_def *word = nir_ishl(b, words[0], shift);
      nir_store_deref(b, cmat_stage_deref(b, state, stage, base, 1), word, 1);
      return;
   }

   for (unsigned w = 0; w < layout->words; w += 4) {
      const unsigned count = MIN2(layout->words - w, 4U);
      nir_store_deref(b,
                      cmat_stage_deref(b, state, stage,
                                       nir_iadd_imm(b, base, w), count),
                      nir_vec(b, &words[w], count),
                      nir_component_mask(count));
   }
}

/* Loads one K-block of a staged line as packed dwords. */
static void cmat_stage_load_block(nir_builder *b,
                                  const struct cmat_state *state,
                                  const struct cmat_layout *layout,
                                  enum cmat_stage stage, nir_def *line,
                                  unsigned first_word, nir_def **words)
{
   const unsigned slots = cmat_slots_per_word(layout);
   const unsigned line_slots = layout->line * layout->bits / 32U * slots;
   const unsigned num_slots = CMAT_K_BLOCK_WORDS * slots;
   nir_def *base = nir_iadd_imm(b, nir_imul_imm(b, line, line_slots),
                                first_word * slots);

   assert(first_word * slots + num_slots <= line_slots);
   memset(words, 0, CMAT_K_BLOCK_WORDS * sizeof(*words));
   for (unsigned s = 0; s < num_slots; s += 4) {
      nir_def *vec = nir_load_deref(
         b, cmat_stage_deref(b, state, stage, nir_iadd_imm(b, base, s), 4));
      for (unsigned c = 0; c < 4; ++c) {
         nir_def **word = &words[(s + c) / slots];
         nir_def *slot = nir_channel(b, vec, c);
         *word = *word ? nir_ior(b, *word, slot) : slot;
      }
   }
}

/* Loads any staged component. */
static nir_def *cmat_stage_load_comp(nir_builder *b,
                                     const struct cmat_state *state,
                                     const struct cmat_layout *layout,
                                     enum cmat_stage stage, nir_def *line,
                                     nir_def *pos)
{
   nir_def *comp = nir_iadd(b, nir_imul_imm(b, line, layout->line), pos);
   nir_def *word =
      nir_udiv_imm(b, comp, MIN2(32U / layout->bits, layout->comps));
   nir_def *shift = nir_imul_imm(b, nir_umod_imm(b, comp, 32U / layout->bits),
                                 layout->bits);
   nir_def *val =
      nir_load_deref(b, cmat_stage_deref(b, state, stage, word, 1));
   return nir_u2uN(b, nir_ushr(b, val, shift), layout->bits);
}

/* Orders the staging accesses of every lane before those of its peers that
 * follow. This has to separate the stores from the loads, and the loads from
 * the stores of whichever operation stages something next.
 *
 * The latter barrier belongs after the loads, not before the stores: the only
 * operation of a loop would have a barrier that dominates every staging access,
 * which nir_opt_barrier_modes takes to be useless in spite of the back edge.
 */
static void cmat_stage_barrier(nir_builder *b)
{
   nir_barrier(b,
               .execution_scope = SCOPE_SUBGROUP,
               .memory_scope = SCOPE_SUBGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

/* acc[c] += dot(a, b[c]) for a K-block, two FP16 products at a time. The high
 * product goes first to match the evaluation order of FOP.FMAD with F16X2
 * operands, which makes that fold legal for exact operations. They have to be
 * exact, or else the products would be summed up in half precision (see
 * trans_packed_mma).
 */
static void cmat_muladd_f16(nir_builder *b, nir_def *const *a,
                            nir_def *(*cols)[CMAT_K_BLOCK_WORDS],
                            unsigned num_cols, nir_def **acc)
{
   const unsigned fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   for (unsigned w = 0; w < CMAT_K_BLOCK_WORDS; ++w) {
      nir_def *a_lo = nir_f2f32(b, cmat_unpack_comp(b, 16, &a[w], 0));
      nir_def *a_hi = nir_f2f32(b, cmat_unpack_comp(b, 16, &a[w], 1));
      for (unsigned c = 0; c < num_cols; ++c) {
         nir_def *b_lo = nir_f2f32(b, cmat_unpack_comp(b, 16, &cols[c][w], 0));
         nir_def *b_hi = nir_f2f32(b, cmat_unpack_comp(b, 16, &cols[c][w], 1));
         acc[c] = nir_ffma(b, a_lo, b_lo, nir_ffma(b, a_hi, b_hi, acc[c]));
      }
   }
   b->fp_math_ctrl = fp_math_ctrl;
}

/* DOT8 only multiplies unsigned bytes. Signed operands are staged with their
 * sign bits flipped, which adds 128 to every component. Modulo 2^32:
 *
 *    dot(u - 128, v - 128) = dot(u, v) - 128 * sum(u) - 128 * sum(v)
 *                            + 128 * 128 * K
 *
 * where the first sum is only needed when B is signed, the second one when A
 * is signed, and the constant when both are.
 */
static nir_def *cmat_bias_sum(nir_builder *b, nir_def *const *words)
{
   nir_def *sum = nir_imm_int(b, 0);
   for (unsigned w = 0; w < CMAT_K_BLOCK_WORDS; ++w)
      sum = nir_udot_4x8_uadd(b, words[w], nir_imm_int(b, 0x80808080), sum);
   return sum;
}

static void cmat_muladd_i8(nir_builder *b, nir_def *const *a,
                           nir_def *(*cols)[CMAT_K_BLOCK_WORDS],
                           unsigned num_cols, bool a_signed, bool b_signed,
                           nir_def **acc)
{
   nir_def *bias = nir_imm_int(
      b, a_signed && b_signed ? 128 * 128 * 4 * CMAT_K_BLOCK_WORDS : 0);
   if (b_signed)
      bias = nir_isub(b, bias, cmat_bias_sum(b, a));

   for (unsigned c = 0; c < num_cols; ++c) {
      acc[c] = nir_iadd(b, acc[c], bias);
      if (a_signed)
         acc[c] = nir_isub(b, acc[c], cmat_bias_sum(b, cols[c]));
   }

   for (unsigned w = 0; w < CMAT_K_BLOCK_WORDS; ++w) {
      for (unsigned c = 0; c < num_cols; ++c)
         acc[c] = nir_udot_4x8_uadd(b, a[w], cols[c][w], acc[c]);
   }
}

static void cmat_flip_signs(nir_builder *b, const struct cmat_layout *layout,
                            nir_def **words)
{
   const unsigned word_bits = MIN2(layout->comps * layout->bits, 32U);
   nir_def *signs = nir_imm_int(b, 0x80808080 & BITFIELD_MASK(word_bits));
   for (unsigned w = 0; w < layout->words; ++w)
      words[w] = nir_ixor(b, words[w], signs);
}

static bool lower_cmat_muladd(nir_builder *b, struct cmat_state *state,
                              nir_intrinsic_instr *intr)
{
   const struct cmat_layout la = cmat_src_layout(state, intr->src[1]);
   const struct cmat_layout lb = cmat_src_layout(state, intr->src[2]);
   const struct cmat_layout lc = cmat_src_layout(state, intr->src[3]);
   const nir_cmat_signed signed_mask = nir_intrinsic_cmat_signed_mask(intr);
   const bool a_signed = signed_mask & NIR_CMAT_A_SIGNED;
   const bool b_signed = signed_mask & NIR_CMAT_B_SIGNED;
   const bool is_float = la.type == GLSL_TYPE_FLOAT16;
   const bool acc_f16 = lc.type == GLSL_TYPE_FLOAT16;

   /* Guaranteed by the advertised VkCooperativeMatrixPropertiesKHR, except that
    * these have no FP16 accumulators. Applications use them regardless.
    */
   assert(!nir_intrinsic_saturate(intr));
   assert(!la.by_column && lb.by_column && !lc.by_column);
   assert(la.rows == lc.rows && lb.cols == lc.cols && la.cols == lb.rows);
   assert(la.bits == lb.bits);
   assert(is_float ? lb.type == GLSL_TYPE_FLOAT16 &&
                        (lc.type == GLSL_TYPE_FLOAT || acc_f16)
                   : la.bits == 8 && lc.bits == 32 &&
                        glsl_base_type_is_integer(lc.type));

   nir_def *a[CMAT_MAX_SLICE_WORDS];
   nir_def *b_slice[CMAT_MAX_SLICE_WORDS];
   nir_def *acc_words[CMAT_MAX_SLICE_WORDS];
   /* One 32-bit value per component, however many fit in a dword of C. */
   nir_def *acc[CMAT_MAX_SLICE_COMPS];
   cmat_load_slice(b, &la, intr->src[1], a);
   cmat_load_slice(b, &lb, intr->src[2], b_slice);
   cmat_load_slice(b, &lc, intr->src[3], acc_words);
   cmat_unpack_slice(b, &lc, acc_words, acc);
   if (acc_f16) {
      for (unsigned c = 0; c < lc.comps; ++c)
         acc[c] = nir_f2f32(b, acc[c]);
   }

   if (!is_float && a_signed)
      cmat_flip_signs(b, &la, a);
   if (!is_float && b_signed)
      cmat_flip_signs(b, &lb, b_slice);

   cmat_stage_store(b, state, &la, CMAT_STAGE_A, a);
   cmat_stage_store(b, state, &lb, CMAT_STAGE_B, b_slice);
   cmat_stage_barrier(b);

   const unsigned num_words = la.line * la.bits / 32U;
   const unsigned num_rows = DIV_ROUND_UP(lc.comps, lc.cols);
   const unsigned num_cols = lc.comps / num_rows;
   nir_def *row_words[CMAT_K_BLOCK_WORDS];
   nir_def *col_words[CMAT_MAX_SLICE_COMPS][CMAT_K_BLOCK_WORDS];

   assert(num_words % CMAT_K_BLOCK_WORDS == 0);
   for (unsigned w = 0; w < num_words; w += CMAT_K_BLOCK_WORDS) {
      for (unsigned c = 0; c < num_cols; ++c) {
         nir_def *row, *col;
         cmat_comp_position(b, state, &lc, c, &row, &col);
         cmat_stage_load_block(b, state, &lb, CMAT_STAGE_B, col, w,
                               col_words[c]);
      }

      for (unsigned r = 0; r < num_rows; ++r) {
         nir_def *row, *col;
         cmat_comp_position(b, state, &lc, r * num_cols, &row, &col);
         cmat_stage_load_block(b, state, &la, CMAT_STAGE_A, row, w, row_words);

         if (is_float) {
            cmat_muladd_f16(b, row_words, col_words, num_cols,
                            &acc[r * num_cols]);
         } else {
            cmat_muladd_i8(b, row_words, col_words, num_cols, a_signed, b_signed,
                           &acc[r * num_cols]);
         }
      }
   }
   cmat_stage_barrier(b);

   if (acc_f16) {
      /* The result has to be rounded, even if the next multiply widens it. */
      const unsigned fp_math_ctrl = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_exact;
      for (unsigned c = 0; c < lc.comps; ++c)
         acc[c] = nir_f2f16(b, acc[c]);
      b->fp_math_ctrl = fp_math_ctrl;
   }
   cmat_pack_slice(b, &lc, acc, acc_words);
   cmat_store_slice(b, &lc, intr->src[0], acc_words);
   nir_instr_remove(&intr->instr);
   return true;
}

/* Transposing swaps rows and columns, which are also what tells the
 * distribution of a B matrix from the others: only transposes that stay on the
 * same side have to move components between lanes.
 */
static bool cmat_transpose_moves(const struct cmat_layout *dst,
                                 const struct cmat_layout *src)
{
   return dst->by_column == src->by_column;
}

static bool lower_cmat_convert(nir_builder *b, struct cmat_state *state,
                               nir_intrinsic_instr *intr)
{
   const struct cmat_layout dst = cmat_src_layout(state, intr->src[0]);
   const struct cmat_layout src = cmat_src_layout(state, intr->src[1]);
   const nir_cmat_signed signed_mask = nir_intrinsic_cmat_signed_mask(intr);
   const enum glsl_base_type dst_type =
      glsl_apply_signedness_to_base_type(dst.type,
                                         signed_mask & NIR_CMAT_RESULT_SIGNED);
   const enum glsl_base_type src_type =
      glsl_apply_signedness_to_base_type(src.type,
                                         signed_mask & NIR_CMAT_A_SIGNED);
   nir_def *words[CMAT_MAX_SLICE_WORDS];
   nir_def *comps[CMAT_MAX_SLICE_COMPS];

   assert(!nir_intrinsic_saturate(intr));
   assert(dst.comps == src.comps);
   cmat_load_slice(b, &src, intr->src[1], words);

   if (intr->intrinsic == nir_intrinsic_cmat_transpose &&
       cmat_transpose_moves(&dst, &src)) {
      cmat_stage_store(b, state, &src, CMAT_STAGE_A, words);
      cmat_stage_barrier(b);
      for (unsigned c = 0; c < dst.comps; ++c) {
         nir_def *line, *pos;
         cmat_comp_position(b, state, &dst, c, &line, &pos);
         comps[c] = cmat_stage_load_comp(b, state, &src, CMAT_STAGE_A, pos, line);
      }
      cmat_stage_barrier(b);
   } else {
      /* KHR_cooperative_matrix conversions preserve the use. */
      assert(intr->intrinsic == nir_intrinsic_cmat_transpose ||
             dst.by_column == src.by_column);
      cmat_unpack_slice(b, &src, words, comps);
   }

   if (src_type != dst_type) {
      nir_op op =
         nir_type_conversion_op(nir_get_nir_type_for_glsl_base_type(src_type),
                                nir_get_nir_type_for_glsl_base_type(dst_type),
                                nir_rounding_mode_undef);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
      for (unsigned c = 0; c < dst.comps; ++c)
         comps[c] = nir_build_alu1(b, op, comps[c]);
      b->fp_math_ctrl = nir_fp_fast_math;
   }

   cmat_pack_slice(b, &dst, comps, words);
   cmat_store_slice(b, &dst, intr->src[0], words);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_cmat_alu(nir_builder *b, struct cmat_state *state,
                           nir_intrinsic_instr *intr)
{
   const struct cmat_layout dst = cmat_src_layout(state, intr->src[0]);
   const struct cmat_layout src = cmat_src_layout(state, intr->src[1]);
   const nir_op op = nir_intrinsic_alu_op(intr);
   nir_def *words[CMAT_MAX_SLICE_WORDS];
   nir_def *src0[CMAT_MAX_SLICE_COMPS];
   nir_def *src1[CMAT_MAX_SLICE_COMPS];

   cmat_load_slice(b, &src, intr->src[1], words);
   cmat_unpack_slice(b, &src, words, src0);

   if (intr->intrinsic == nir_intrinsic_cmat_binary_op) {
      cmat_load_slice(b, &src, intr->src[2], words);
      cmat_unpack_slice(b, &src, words, src1);
   }

   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
   for (unsigned c = 0; c < src.comps; ++c) {
      switch (intr->intrinsic) {
      case nir_intrinsic_cmat_unary_op:
         src0[c] = nir_build_alu1(b, op, src0[c]);
         break;
      case nir_intrinsic_cmat_binary_op:
         src0[c] = nir_build_alu2(b, op, src0[c], src1[c]);
         break;
      case nir_intrinsic_cmat_scalar_op:
         src0[c] = nir_build_alu2(b, op, src0[c], intr->src[2].ssa);
         break;
      default:
         UNREACHABLE("Unexpected cooperative matrix ALU intrinsic.");
      }
   }
   b->fp_math_ctrl = nir_fp_fast_math;

   cmat_pack_slice(b, &dst, src0, words);
   cmat_store_slice(b, &dst, intr->src[0], words);
   nir_instr_remove(&intr->instr);
   return true;
}

/* OpCopyObject and bitcasts between types of the same size. */
static bool lower_cmat_copy(nir_builder *b, struct cmat_state *state,
                            nir_intrinsic_instr *intr)
{
   const struct cmat_layout layout = cmat_src_layout(state, intr->src[0]);
   nir_def *words[CMAT_MAX_SLICE_WORDS];

   assert(cmat_src_layout(state, intr->src[1]).words == layout.words);
   cmat_load_slice(b, &layout, intr->src[1], words);
   cmat_store_slice(b, &layout, intr->src[0], words);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_cmat_construct(nir_builder *b, struct cmat_state *state,
                                 nir_intrinsic_instr *intr)
{
   const struct cmat_layout layout = cmat_src_layout(state, intr->src[0]);
   nir_def *comps[CMAT_MAX_SLICE_COMPS];
   nir_def *words[CMAT_MAX_SLICE_WORDS];

   for (unsigned c = 0; c < layout.comps; ++c)
      comps[c] = intr->src[1].ssa;

   cmat_pack_slice(b, &layout, comps, words);
   cmat_store_slice(b, &layout, intr->src[0], words);
   nir_instr_remove(&intr->instr);
   return true;
}

static void cmat_index(nir_builder *b, const struct cmat_layout *layout,
                       nir_def *index, nir_def **word, nir_def **shift)
{
   const unsigned comps_per_word = 32U / layout->bits;

   index = nir_u2u32(b, index);
   *word = nir_udiv_imm(b, index, comps_per_word);
   *shift = nir_imul_imm(b, nir_umod_imm(b, index, comps_per_word),
                         layout->bits);
}

static bool lower_cmat_extract(nir_builder *b, struct cmat_state *state,
                               nir_intrinsic_instr *intr)
{
   const struct cmat_layout layout = cmat_src_layout(state, intr->src[0]);
   nir_def *words[CMAT_MAX_SLICE_WORDS];
   nir_def *index, *shift;

   cmat_load_slice(b, &layout, intr->src[0], words);
   cmat_index(b, &layout, intr->src[1].ssa, &index, &shift);
   nir_def *word = nir_select_from_ssa_def_array(b, words, layout.words, index);
   nir_def_replace(&intr->def,
                   nir_u2uN(b, nir_ushr(b, word, shift), layout.bits));
   return true;
}

static bool lower_cmat_insert(nir_builder *b, struct cmat_state *state,
                              nir_intrinsic_instr *intr)
{
   const struct cmat_layout layout = cmat_src_layout(state, intr->src[2]);
   nir_def *words[CMAT_MAX_SLICE_WORDS];
   nir_def *index, *shift;

   cmat_load_slice(b, &layout, intr->src[2], words);
   cmat_index(b, &layout, intr->src[3].ssa, &index, &shift);

   nir_def *mask = nir_ishl(b, nir_imm_int(b, BITFIELD_MASK(layout.bits)), shift);
   nir_def *val = nir_ishl(b, nir_u2u32(b, intr->src[1].ssa), shift);
   for (unsigned w = 0; w < layout.words; ++w) {
      nir_def *merged = nir_ior(b, nir_iand(b, words[w], nir_inot(b, mask)), val);
      words[w] = nir_bcsel(b, nir_ieq_imm(b, index, w), merged, words[w]);
   }

   cmat_store_slice(b, &layout, intr->src[0], words);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_cmat_length(nir_builder *b, struct cmat_state *state,
                              nir_intrinsic_instr *intr)
{
   struct cmat_layout layout =
      cmat_get_layout(state, nir_intrinsic_cmat_desc(intr));
   nir_def_replace(&intr->def, nir_imm_int(b, layout.comps));
   return true;
}

static bool lower_cmat_intrinsic(nir_builder *b, struct cmat_state *state,
                                 nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_load:
   case nir_intrinsic_cmat_store:
      return lower_cmat_load_store(b, state, intr);
   case nir_intrinsic_cmat_muladd:
      return lower_cmat_muladd(b, state, intr);
   case nir_intrinsic_cmat_convert:
   case nir_intrinsic_cmat_transpose:
      return lower_cmat_convert(b, state, intr);
   case nir_intrinsic_cmat_unary_op:
   case nir_intrinsic_cmat_binary_op:
   case nir_intrinsic_cmat_scalar_op:
      return lower_cmat_alu(b, state, intr);
   case nir_intrinsic_cmat_copy:
   case nir_intrinsic_cmat_bitcast:
      return lower_cmat_copy(b, state, intr);
   case nir_intrinsic_cmat_construct:
      return lower_cmat_construct(b, state, intr);
   case nir_intrinsic_cmat_extract:
      return lower_cmat_extract(b, state, intr);
   case nir_intrinsic_cmat_insert:
      return lower_cmat_insert(b, state, intr);
   case nir_intrinsic_cmat_length:
      return lower_cmat_length(b, state, intr);
   default:
      return false;
   }
}

/* Size the staging areas for the largest operands in the shader. */
static void cmat_gather_stages(nir_function_impl *impl, struct cmat_state *state)
{
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         unsigned words[2] = { 0, 0 };
         if (intr->intrinsic == nir_intrinsic_cmat_muladd) {
            for (unsigned s = 0; s < ARRAY_SIZE(words); ++s) {
               struct cmat_layout layout =
                  cmat_src_layout(state, intr->src[1 + s]);
               words[s] = cmat_stage_num_words(state, &layout);
            }
         } else if (intr->intrinsic == nir_intrinsic_cmat_transpose) {
            struct cmat_layout dst = cmat_src_layout(state, intr->src[0]);
            struct cmat_layout src = cmat_src_layout(state, intr->src[1]);
            if (cmat_transpose_moves(&dst, &src))
               words[CMAT_STAGE_A] = cmat_stage_num_words(state, &src);
         }

         for (unsigned s = 0; s < ARRAY_SIZE(words); ++s)
            state->stage_words[s] = MAX2(state->stage_words[s], words[s]);
      }
   }
}

static void cmat_create_stages(nir_shader *shader, struct cmat_state *state)
{
   static const char *const names[] = {
      [CMAT_STAGE_A] = PCO_CMAT_STAGE_VAR_PREFIX "_a",
      [CMAT_STAGE_B] = PCO_CMAT_STAGE_VAR_PREFIX "_b",
   };
   const unsigned num_subgroups =
      DIV_ROUND_UP(MAX2(nir_static_workgroup_size(shader), 1U), state->lanes);

   for (unsigned s = 0; s < ARRAY_SIZE(names); ++s) {
      if (!state->stage_words[s])
         continue;

      state->stage_words[s] = ALIGN_POT(state->stage_words[s], 4U);
      const struct glsl_type *type =
         glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 4),
                         state->stage_words[s] / 4U * num_subgroups,
                         0);
      state->stage[s] =
         nir_variable_create(shader, nir_var_mem_shared, type, names[s]);
   }
}

static bool cmat_remap_var(struct cmat_state *state, nir_variable *var)
{
   const struct glsl_type *type = cmat_remap_type(state, var->type);
   if (type == var->type)
      return false;

   var->type = type;
   return true;
}

static bool lower_cmat_impl(nir_function_impl *impl, struct cmat_state *state)
{
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_function_temp_variable (var, impl)
      progress |= cmat_remap_var(state, var);

   /* Walk backwards, so that a deref keeps its matrix type until every user
    * has been lowered.
    */
   nir_foreach_block_reverse_safe (block, impl) {
      nir_foreach_instr_reverse_safe (instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            b.cursor = nir_before_instr(instr);
            progress |=
               lower_cmat_intrinsic(&b, state, nir_instr_as_intrinsic(instr));
         } else if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            const struct glsl_type *type = cmat_remap_type(state, deref->type);
            progress |= type != deref->type;
            deref->type = type;
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/**
 * \brief Lowers VK_KHR_cooperative_matrix operations.
 *
 * \param[in,out] shader NIR shader.
 * \param[in] subgroup_size Number of lanes a matrix is distributed over.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_volcanic_cmat(nir_shader *shader, unsigned subgroup_size)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       !shader->info.cs.has_cooperative_matrix)
      return false;

   assert(!shader->info.workgroup_size_variable);

   struct cmat_state state = {
      .lanes = subgroup_size,
      .types = _mesa_pointer_hash_table_create(NULL),
   };
   bool progress = false;

   nir_foreach_function_impl (impl, shader)
      cmat_gather_stages(impl, &state);
   cmat_create_stages(shader, &state);

   nir_foreach_variable_with_modes (var, shader, nir_var_shader_temp)
      progress |= cmat_remap_var(&state, var);

   nir_foreach_function_impl (impl, shader)
      progress |= lower_cmat_impl(impl, &state);

   _mesa_hash_table_destroy(state.types, NULL);
   return progress;
}
