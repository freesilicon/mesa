/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_sync.c
 *
 * \brief PCO NIR sync-related passes.
 */

#include "hwdef/rogue_hw_defs.h"
#include "hwdef/volcanic_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_usclib.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

/** Context struct for barrier lowering. */
struct pco_barrier_ctx {
   bool *uses_usclib;
   bool emitted_barrier;
   bool is_volcanic;
   unsigned cnt_seq_offset;
   unsigned max_instances;
};

/**
 * \brief Lowers a barrier instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool
lower_barrier(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_barrier)
      return false;

   struct shader_info *info = &b->shader->info;
   struct pco_barrier_ctx *ctx = cb_data;

   mesa_scope exec_scope = nir_intrinsic_execution_scope(intr);

   unsigned wg_size = info->workgroup_size[0] * info->workgroup_size[1] *
                      info->workgroup_size[2];

   const bool single_slot = wg_size <= ctx->max_instances &&
                            (!ctx->is_volcanic || (wg_size && !info->workgroup_size_variable));
   if (single_slot || exec_scope == SCOPE_NONE ||
       exec_scope == SCOPE_SUBGROUP) {
      /* A single slot executes in lockstep, but its spilled shared stores
       * still need a memory fence before peer lanes read them. Keep the
       * barrier visible to NIR memory optimizations until PCO translation.
       */
      if (ctx->is_volcanic && info->stage == MESA_SHADER_COMPUTE &&
          (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared))
         return false;

      nir_instr_remove(&intr->instr);
      return true;
   }

   /* On Volcanic, lower multi-slot workgroup barriers to a single native
    * hardware CTRL.WGBARRIER (tagged via mutex_pco BARRIER/RELEASE_WAKEUP)
    * rather than Rogue's software mutex-sleep loop over zero-initialized
    * shared memory counters.
    */
   if (ctx->is_volcanic) {
      ctx->emitted_barrier = true;
      /* Keep shared-memory release before the hardware rendezvous. The
       * translation to IDF needs the SH base assigned to spilled shared IO.
       */
      bool shared = nir_intrinsic_memory_modes(intr) & nir_var_mem_shared;
      if (shared)
         nir_intrinsic_set_execution_scope(intr, SCOPE_NONE);
      b->cursor = nir_after_instr(&intr->instr);
      nir_mutex_pco(b,
                    .mutex_id_pco = PCO_MUTEX_ID_BARRIER,
                    .mutex_op_pco = PCO_MUTEX_OP_RELEASE_WAKEUP);
      if (!shared)
         nir_instr_remove(&intr->instr);
      return true;
   }

   if (ctx->cnt_seq_offset == ~0) {
      ctx->cnt_seq_offset = info->shared_size;
      /* Reserve 2x 32-bit coeffs for the barrier and sequence counters. */
      info->shared_size += 2 * sizeof(uint32_t);
      info->zero_initialize_shared_memory = true;
   }

   unsigned counter_offset = ctx->cnt_seq_offset;
   unsigned sequence_offset = counter_offset + sizeof(uint32_t);

   *ctx->uses_usclib = true;
   ctx->emitted_barrier = true;

   unsigned num_slots = DIV_ROUND_UP(wg_size, ctx->max_instances);

   b->cursor = nir_before_instr(&intr->instr);
   usclib_barrier(b,
                  nir_imm_int(b, num_slots),
                  nir_imm_int(b, counter_offset),
                  nir_imm_int(b, sequence_offset));
   nir_instr_remove(&intr->instr);
   return true;
}

/**
 * \brief Barrier lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \param[in] max_instances Max instances per hardware task/slot.
 * \param[in] is_volcanic True when targeting Volcanic hardware.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_barriers(nir_shader *shader,
                            pco_data *data,
                            unsigned max_instances,
                            bool is_volcanic)
{
   assert(util_is_power_of_two_nonzero(max_instances));

   struct pco_barrier_ctx ctx = {
      .uses_usclib = &data->common.uses.usclib,
      .emitted_barrier = false,
      .is_volcanic = is_volcanic,
      .cnt_seq_offset = ~0,
      .max_instances = max_instances,
   };

   bool progress = nir_shader_intrinsics_pass(shader,
                                              lower_barrier,
                                              nir_metadata_none,
                                              &ctx);

   /* Only mark uses.barriers when an actual multi-slot barrier was lowered;
    * removing single-slot (wg_size <= max_instances) barriers leaves zero
    * barrier instructions and must not set Volcanic DOUTU.mode=1.
    */
   data->common.uses.barriers |= ctx.emitted_barrier;

   return progress;
}

struct pco_atomic_ctx {
   bool *uses_usclib;
   unsigned max_instances;
   bool is_volcanic;
};

static bool
lower_usclib_atomic(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct pco_atomic_ctx *ctx = cb_data;

   if (intr->intrinsic != nir_intrinsic_ssbo_atomic_swap &&
       (ctx->is_volcanic ||
        intr->intrinsic != nir_intrinsic_global_atomic_swap_pco))
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic == nir_intrinsic_ssbo_atomic_swap) {
      nir_def *buffer = intr->src[0].ssa;
      nir_def *offset = intr->src[1].ssa;
      nir_def *value = intr->src[2].ssa;
      nir_def *value_swap = intr->src[3].ssa;

      ASSERTED enum gl_access_qualifier access = nir_intrinsic_access(intr);
      ASSERTED unsigned num_components = intr->def.num_components;
      ASSERTED unsigned bit_size = intr->def.bit_size;
      assert(access & ACCESS_COHERENT);
      assert(num_components == 1 && bit_size == 32);

      *ctx->uses_usclib = true;
      nir_def *emulated =
         usclib_emu_ssbo_atomic_comp_swap(b,
                                          buffer,
                                          offset,
                                          value,
                                          value_swap,
                                          nir_imm_int(b, ctx->max_instances));
      nir_def_rewrite_uses(&intr->def, emulated);
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_def *addr_data = intr->src[0].ssa;
   nir_def *addr = nir_channels(b, addr_data, BITFIELD_RANGE(0, 2));
   nir_def *value = nir_channel(b, addr_data, 2);
   nir_def *value_swap = nir_channel(b, addr_data, 3);

   ASSERTED unsigned num_components = intr->def.num_components;
   ASSERTED unsigned bit_size = intr->def.bit_size;
   assert(num_components == 1 && bit_size == 32);

   *ctx->uses_usclib = true;

   nir_def *emulated =
      usclib_emu_global_atomic_comp_swap(b,
                                         addr,
                                         value,
                                         value_swap,
                                         nir_imm_int(b, ctx->max_instances));
   nir_def_rewrite_uses(&intr->def, emulated);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_global_atomic_intrinsic(nir_builder *b,
                                          nir_intrinsic_instr *intrin,
                                          UNUSED void *data)
{
   nir_intrinsic_op op;
   bool is_swap = false;
   switch (intrin->intrinsic) {
   case nir_intrinsic_global_atomic_2x32:
      op = nir_intrinsic_global_atomic_pco;
      break;
   case nir_intrinsic_global_atomic_swap_2x32:
      op = nir_intrinsic_global_atomic_swap_pco;
      is_swap = true;
      break;
   default:
      return false;
   }

   nir_src *addr_src = &intrin->src[0];
   nir_src *data_src = &intrin->src[1];
   nir_src *data2_src;
   if (is_swap)
      data2_src = &intrin->src[2];

   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *new_src = nir_pad_vector(b, addr_src->ssa, is_swap ? 4 : 3);
   new_src = nir_vector_insert_imm(b, new_src, data_src->ssa, 2);
   if (is_swap)
      new_src = nir_vector_insert_imm(b, new_src, data2_src->ssa, 3);

   nir_intrinsic_instr *new_intrin = nir_intrinsic_instr_create(b->shader, op);
   new_intrin->num_components = intrin->num_components;
   nir_def_init(&new_intrin->instr,
                &new_intrin->def,
                intrin->def.num_components,
                intrin->def.bit_size);
   new_intrin->src[0] = nir_src_for_ssa(new_src);
   nir_intrinsic_set_access(new_intrin, nir_intrinsic_access(intrin));
   assert(nir_intrinsic_has_atomic_op(intrin));
   nir_intrinsic_set_atomic_op(new_intrin, nir_intrinsic_atomic_op(intrin));

   nir_builder_instr_insert(b, &new_intrin->instr);
   nir_def_rewrite_uses(&intrin->def, &new_intrin->def);
   nir_instr_remove(&intrin->instr);

   return true;
}

/**
 * \brief Atomics lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \param[in] max_instances Max instances per hardware task/slot.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_atomics(nir_shader *shader,
                           pco_data *data,
                           unsigned max_instances,
                           bool is_volcanic)
{
   assert(util_is_power_of_two_nonzero(max_instances));

   struct pco_atomic_ctx ctx = {
      .uses_usclib = &data->common.uses.usclib,
      .max_instances = max_instances,
      .is_volcanic = is_volcanic,
   };

   bool progress = false;

   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_global_atomic_intrinsic,
                                          nir_metadata_control_flow,
                                          NULL);
   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_usclib_atomic,
                                          nir_metadata_none,
                                          &ctx);

   return progress;
}

struct subgroup_state {
   unsigned subgroup_size;
   unsigned ballot_components;
   nir_variable *per_subgroup_var;
   nir_variable *per_subgroup_ballot_var;
   nir_variable *per_invoc_var;
};

static unsigned
subgroup_num_invocations(const nir_shader *shader,
                         const struct subgroup_state *state)
{
   const struct shader_info *info = &shader->info;
   unsigned num_invocations =
      info->workgroup_size[0] *
      info->workgroup_size[1] *
      info->workgroup_size[2];

   return num_invocations ? num_invocations : state->subgroup_size;
}

static nir_variable *
subgroup_var(nir_shader *shader, struct subgroup_state *state, bool per_invoc)
{
   unsigned num_invocations = subgroup_num_invocations(shader, state);
   unsigned num_subgroups = DIV_ROUND_UP(num_invocations, state->subgroup_size);

   if (!per_invoc) {
      /* Allocate a 32-bit var for each subgroup. */
      if (!state->per_subgroup_var) {
         const glsl_type *var_type =
            glsl_array_type(glsl_uint_type(), num_subgroups, 0);

         state->per_subgroup_var = nir_variable_create(shader,
                                                       nir_var_mem_shared,
                                                       var_type,
                                                       "per_subgroup_var");
      }

      return state->per_subgroup_var;
   }

   /* Allocate a 32-bit var for each subgroup invocation
    * aligned to the subgroup size.
    */
   if (!state->per_invoc_var) {
      unsigned num_invocations_aligned =
         ALIGN_POT(num_invocations, state->subgroup_size);

      const glsl_type *var_type =
         glsl_array_type(glsl_uint_type(), num_invocations_aligned, 0);

      state->per_invoc_var = nir_variable_create(shader,
                                                 nir_var_mem_shared,
                                                 var_type,
                                                 "per_invoc_var");
   }

   return state->per_invoc_var;
}

static nir_variable *
subgroup_ballot_var(nir_shader *shader, struct subgroup_state *state)
{
   if (state->ballot_components == 1U)
      return subgroup_var(shader, state, false);

   if (!state->per_subgroup_ballot_var) {
      unsigned num_invocations = subgroup_num_invocations(shader, state);
      unsigned num_subgroups =
         DIV_ROUND_UP(num_invocations, state->subgroup_size);
      const glsl_type *var_type =
         glsl_array_type(glsl_uint_type(),
                         num_subgroups * state->ballot_components,
                         0);

      state->per_subgroup_ballot_var =
         nir_variable_create(shader,
                             nir_var_mem_shared,
                             var_type,
                             "per_subgroup_ballot_var");
   }

   return state->per_subgroup_ballot_var;
}

static inline nir_def *
subgroup_val_to_u32(nir_builder *b, nir_def *value)
{
   switch (value->bit_size) {
   case 32:
      return value;
   case 1:
      return nir_b2i32(b, value);
   case 8:
   case 16:
      return nir_u2u32(b, value);
   default:
      UNREACHABLE("Unsupported subgroup scalar bit size.");
   }
}

static inline nir_def *
subgroup_u32_to_val(nir_builder *b, nir_def *value, unsigned bit_size)
{
   switch (bit_size) {
   case 32:
      return value;
   case 1:
      return nir_i2b(b, value);
   case 8:
   case 16:
      return nir_u2uN(b, value, bit_size);
   default:
      UNREACHABLE("Unsupported subgroup scalar bit size.");
   }
}

static nir_def *
lower_read_invocation(nir_builder *b,
                      nir_intrinsic_instr *intr,
                      struct subgroup_state *state)
{
   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   state->subgroup_size);

   nir_def *value = intr->src[0].ssa;
   nir_def *invoc = intr->src[1].ssa;
   unsigned bit_size = value->bit_size;

   nir_variable *var = subgroup_var(b->shader, state, false);
   nir_deref_instr *deref = nir_build_deref_var(b, var);
   deref = nir_build_deref_array(b, deref, subgroup_id);

   nir_def *invocation_id =
      (b->shader->info.stage == MESA_SHADER_COMPUTE)
         ? nir_iand_imm(b,
                        nir_load_local_invocation_index(b),
                        state->subgroup_size - 1U)
         : nir_load_instance_num_pco(b);
   nir_def *stored_val = subgroup_val_to_u32(b, value);

   nir_if *nif = nir_push_if(b, nir_ieq(b, invoc, invocation_id));
   {
      nir_store_deref(b, deref, stored_val, 1);
   }
   nir_pop_if(b, nif);

   /* Retrieve the value. */
   return subgroup_u32_to_val(b, nir_load_deref(b, deref), bit_size);
}

static inline nir_def *elect(nir_builder *b)
{
   return nir_ieq(b, nir_load_instance_num_pco(b), nir_first_invocation(b));
}

static nir_def *
lower_ballot(nir_builder *b,
             nir_intrinsic_instr *intr,
             struct subgroup_state *state)
{
   assert(intr->def.bit_size == 32);
   assert(intr->def.num_components == state->ballot_components);

   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   state->subgroup_size);

   nir_variable *var = subgroup_ballot_var(b->shader, state);
   nir_deref_instr *base_deref = nir_build_deref_var(b, var);

   if (state->ballot_components == 1U) {
      nir_deref_instr *deref = nir_build_deref_array(b, base_deref, subgroup_id);

      /* Initialize the ballot shared var to zero. */
      nir_if *nif = nir_push_if(b, elect(b));
      {
         nir_store_deref(b, deref, nir_imm_int(b, 0), 1);
      }
      nir_pop_if(b, nif);

      /* Each mask = value << invocation_num */
      nir_def *ballot_mask =
         nir_ishl(b,
                  nir_b2i32(b, intr->src[0].ssa),
                  nir_load_instance_num_pco(b));

      /* OR all the masks together. */
      nir_deref_atomic(b,
                       32,
                       &deref->def,
                       ballot_mask,
                       .atomic_op = nir_atomic_op_ior);

      /* Retrieve the value. */
      return nir_load_deref(b, deref);
   }

   /* Wide ballot (e.g. Volcanic 128-wide uvec4): each subgroup owns
    * ballot_components consecutive 32-bit shared words.
    */
   nir_def *ballot_base =
      nir_imul_imm(b, subgroup_id, state->ballot_components);

   /* Initialize all ballot words for this subgroup to zero. */
   nir_if *nif = nir_push_if(b, elect(b));
   {
      for (unsigned c = 0; c < state->ballot_components; ++c) {
         nir_def *idx = c ? nir_iadd_imm(b, ballot_base, c) : ballot_base;
         nir_deref_instr *elem = nir_build_deref_array(b, base_deref, idx);
         nir_store_deref(b, elem, nir_imm_int(b, 0), 1);
      }
   }
   nir_pop_if(b, nif);

   /* Each active lane sets bit (invoc & 31) in word (invoc >> 5). */
   nir_def *invoc = nir_load_instance_num_pco(b);
   nir_def *word_idx = nir_ushr_imm(b, invoc, 5);
   nir_def *bit_idx = nir_iand_imm(b, invoc, 31);
   nir_def *ballot_mask =
      nir_ishl(b, nir_b2i32(b, intr->src[0].ssa), bit_idx);

   nir_deref_instr *lane_deref =
      nir_build_deref_array(b, base_deref, nir_iadd(b, ballot_base, word_idx));

   nir_deref_atomic(b,
                    32,
                    &lane_deref->def,
                    ballot_mask,
                    .atomic_op = nir_atomic_op_ior);

   /* Retrieve all words and assemble the uvecN ballot vector. */
   nir_def *words[4];
   assert(state->ballot_components <= ARRAY_SIZE(words));
   for (unsigned c = 0; c < state->ballot_components; ++c) {
      nir_def *idx = c ? nir_iadd_imm(b, ballot_base, c) : ballot_base;
      nir_deref_instr *elem = nir_build_deref_array(b, base_deref, idx);
      words[c] = nir_load_deref(b, elem);
   }

   return nir_vec(b, words, state->ballot_components);
}

static inline nir_def *
reduction_op_init_val(nir_op reduction_op, nir_builder *b, unsigned bit_size)
{
   switch (reduction_op) {
   case nir_op_iadd:
   case nir_op_umax:
      return nir_imm_intN_t(b, 0, bit_size);

   case nir_op_imul:
      return nir_imm_intN_t(b, 1, bit_size);

   case nir_op_imin:
      return nir_imm_intN_t(b, u_intN_max(bit_size), bit_size);

   case nir_op_imax:
      return nir_imm_intN_t(b, u_intN_min(bit_size), bit_size);

   case nir_op_umin:
      return nir_imm_intN_t(b, u_uintN_max(bit_size), bit_size);

   case nir_op_iand:
      return nir_imm_boolN_t(b, true, bit_size);

   case nir_op_ior:
   case nir_op_ixor:
      return nir_imm_boolN_t(b, false, bit_size);

   case nir_op_fadd:
      return nir_imm_floatN_t(b, 0.0f, bit_size);

   case nir_op_fmul:
      return nir_imm_floatN_t(b, 1.0f, bit_size);

   case nir_op_fmin:
      return nir_imm_floatN_t(b, INFINITY, bit_size);

   case nir_op_fmax:
      return nir_imm_floatN_t(b, -INFINITY, bit_size);

   default:
      break;
   }

   UNREACHABLE("Unknown reduction op.");
}

static inline nir_def *
do_reduction_op(nir_builder *b, nir_op op, nir_def *accum, nir_def *value)
{
   switch (op) {
   case nir_op_iadd:
      return nir_iadd(b, accum, value);

   case nir_op_imul:
      return nir_imul(b, accum, value);

   case nir_op_umin:
      return nir_umin(b, accum, value);

   case nir_op_imin:
      return nir_imin(b, accum, value);

   case nir_op_umax:
      return nir_umax(b, accum, value);

   case nir_op_imax:
      return nir_imax(b, accum, value);

   case nir_op_iand:
      return nir_iand(b, accum, value);

   case nir_op_ior:
      return nir_ior(b, accum, value);

   case nir_op_ixor:
      return nir_ixor(b, accum, value);

   case nir_op_fadd:
      return nir_fadd(b, accum, value);

   case nir_op_fmul:
      return nir_fmul(b, accum, value);

   case nir_op_fmin:
      return nir_fmin(b, accum, value);

   case nir_op_fmax:
      return nir_fmax(b, accum, value);

   default:
      break;
   }

   UNREACHABLE("Unknown reduction op.");
}

static nir_def *
lower_reduction(nir_builder *b,
                nir_intrinsic_instr *intr,
                struct subgroup_state *state)
{
   nir_def *value = intr->src[0].ssa;

   unsigned bit_size = value->bit_size;
   bool is_bool = bit_size == 1;
   assert(bit_size == 32 || is_bool);

   nir_op reduction_op = nir_intrinsic_reduction_op(intr);

   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   state->subgroup_size);

   nir_def *invocation_id =
      (b->shader->info.stage == MESA_SHADER_COMPUTE)
         ? nir_iand_imm(b,
                        nir_load_local_invocation_index(b),
                        state->subgroup_size - 1U)
         : nir_load_instance_num_pco(b);

   unsigned cluster_size = intr->intrinsic == nir_intrinsic_reduce ?
      nir_intrinsic_cluster_size(intr) :
      0;

   if (!cluster_size || cluster_size > state->subgroup_size)
      cluster_size = state->subgroup_size;

   assert(cluster_size <= state->subgroup_size);

   nir_def *cluster_num = nir_udiv_imm(b, invocation_id, cluster_size);
   nir_def *cluster_id = nir_umod_imm(b, invocation_id, cluster_size);

   nir_variable *var = subgroup_var(b->shader, state, true);
   nir_deref_instr *deref = nir_build_deref_var(b, var);

   nir_def *reduction_base =
      nir_imul_imm(b, subgroup_id, state->subgroup_size);

   nir_def *init_val;
   nir_def *stored_val;
   if (is_bool) {
      assert(reduction_op == nir_op_iand ||
             reduction_op == nir_op_ior ||
             reduction_op == nir_op_ixor);
      stored_val = nir_b2i32(b, value);
      init_val = (reduction_op == nir_op_iand) ? nir_imm_int(b, 1)
                                               : nir_imm_int(b, 0);
   } else {
      stored_val = value;
      init_val = reduction_op_init_val(reduction_op, b, bit_size);
   }

   nir_variable *i_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "reduction_iter");

   /* Initialise the reduction vars to the initial value in each subgroup.
    * Keep the elected-lane guard inside the loop so the loop break (CNDSM)
    * executes uniformly across all active subgroup lanes without nesting a
    * loop inside a single-lane divergent branch.
    */
   nir_def *is_elected =
      (b->shader->info.stage == MESA_SHADER_COMPUTE)
         ? nir_ieq(b, invocation_id, nir_first_invocation(b))
         : elect(b);
   nir_store_var(b, i_var, nir_imm_int(b, 0), 1);

   nir_loop *init_loop = nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, i_var);
      nir_break_if(b, nir_uge_imm(b, i, state->subgroup_size));

      nir_if *nif = nir_push_if(b, is_elected);
      {
         nir_def *invoc_index = nir_iadd(b, reduction_base, i);

         nir_deref_instr *deref_invoc =
            nir_build_deref_array(b, deref, invoc_index);

         nir_store_deref(b, deref_invoc, init_val, 1);
      }
      nir_pop_if(b, nif);

      nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, init_loop);

   /* Have each running invocation store its value. */
   nir_deref_instr *deref_invoc =
      nir_build_deref_array(b,
                            deref,
                            nir_iadd(b, reduction_base, invocation_id));

   nir_store_deref(b, deref_invoc, stored_val, 1);

   nir_def *cluster_base = nir_iadd(b,
                                    reduction_base,
                                    nir_imul_imm(b, cluster_num, cluster_size));

   /* Reset iterator. */
   nir_store_var(b, i_var, nir_imm_int(b, 0), 1);

   /* Create accumulator. */
   nir_variable *accum_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "reduction_accum");
   nir_store_var(b, accum_var, init_val, 1);

   /* Perform reduction op and accumulate. */
   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, i_var);

      nir_def *break_cond;

      switch (intr->intrinsic) {
      case nir_intrinsic_reduce:
         break_cond = nir_uge_imm(b, i, cluster_size);
         break;

      case nir_intrinsic_inclusive_scan:
         break_cond = nir_uge(b, i, nir_iadd_imm(b, cluster_id, 1));
         break;

      case nir_intrinsic_exclusive_scan:
         break_cond = nir_uge(b, i, cluster_id);
         break;

      default:
         UNREACHABLE("Unexpected intrinsic.");
      }

      nir_break_if(b, break_cond);

      nir_def *accum = nir_load_var(b, accum_var);

      nir_def *invoc_index = nir_iadd(b, cluster_base, i);

      nir_deref_instr *deref_invoc =
         nir_build_deref_array(b, deref, invoc_index);

      nir_def *iter_value = nir_load_deref(b, deref_invoc);

      accum = do_reduction_op(b, reduction_op, accum, iter_value);

      nir_store_var(b, accum_var, accum, 1);

      nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, loop);

   nir_def *result = nir_load_var(b, accum_var);
   return is_bool ? nir_i2b(b, result) : result;
}

static nir_def *
lower_shuffle(nir_builder *b,
              nir_intrinsic_instr *intr,
              struct subgroup_state *state)
{
   nir_def *value = intr->src[0].ssa;
   nir_def *index = intr->src[1].ssa;

   unsigned bit_size = value->bit_size;

   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   state->subgroup_size);

   nir_def *invocation_id =
      (b->shader->info.stage == MESA_SHADER_COMPUTE)
         ? nir_iand_imm(b,
                        nir_load_local_invocation_index(b),
                        state->subgroup_size - 1U)
         : nir_load_instance_num_pco(b);

   nir_variable *var = subgroup_var(b->shader, state, true);
   nir_deref_instr *deref = nir_build_deref_var(b, var);

   nir_def *subgroup_base =
      nir_imul_imm(b, subgroup_id, state->subgroup_size);

   /* Have each running invocation store its value. */
   nir_deref_instr *deref_invoc =
      nir_build_deref_array(b,
                            deref,
                            nir_iadd(b, subgroup_base, invocation_id));

   nir_store_deref(b, deref_invoc, subgroup_val_to_u32(b, value), 1);

   /* Load the value from the specified invocation. */
   nir_def *invoc_index = nir_iadd(b, subgroup_base, index);

   deref_invoc = nir_build_deref_array(b, deref, invoc_index);

   nir_def *iter_value = nir_load_deref(b, deref_invoc);

   return subgroup_u32_to_val(b, iter_value, bit_size);
}

static bool lower_subgroup_intrinsic(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     void *cb_data)
{
   const struct shader_info *info = &b->shader->info;
   struct subgroup_state *state = cb_data;
   nir_def *new_def;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
      new_def = nir_imm_int(b,
                            info->api_subgroup_size ? info->api_subgroup_size
                                                    : state->subgroup_size);
      break;

   case nir_intrinsic_load_num_subgroups:
      new_def = nir_imm_int(b,
                            DIV_ROUND_UP(subgroup_num_invocations(b->shader,
                                                                  state),
                                         state->subgroup_size));
      break;

   case nir_intrinsic_load_subgroup_invocation:
      new_def = nir_load_instance_num_pco(b);
      break;

   case nir_intrinsic_load_subgroup_id:
      new_def = nir_udiv_imm(b,
                             nir_load_local_invocation_index(b),
                             state->subgroup_size);
      break;

   case nir_intrinsic_read_invocation:
      new_def = lower_read_invocation(b, intr, state);
      break;

   case nir_intrinsic_ballot:
   case nir_intrinsic_ballot_relaxed:
      new_def = lower_ballot(b, intr, state);
      break;

   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      new_def = lower_reduction(b, intr, state);
      break;

   case nir_intrinsic_shuffle:
      new_def = lower_shuffle(b, intr, state);
      break;

   default:
      return false;
   }

   nir_def_rewrite_uses(&intr->def, new_def);
   nir_instr_remove(&intr->instr);
   assert(intr->def.num_components == 1 ||
          ((intr->intrinsic == nir_intrinsic_ballot ||
            intr->intrinsic == nir_intrinsic_ballot_relaxed) &&
           intr->def.num_components == state->ballot_components));
   return true;
}

bool pco_nir_lower_subgroups(nir_shader *shader, unsigned subgroup_size)
{
   if (shader->info.internal)
      return false;

   assert(util_is_power_of_two_nonzero(subgroup_size) &&
          subgroup_size >= ROGUE_MAX_INSTANCES_PER_TASK &&
          subgroup_size <= VOLCANIC_MAX_INSTANCES_PER_TASK);
   assert(!shader->info.api_subgroup_size ||
          shader->info.api_subgroup_size == subgroup_size);

   struct subgroup_state state = {
      .subgroup_size = subgroup_size,
      .ballot_components = DIV_ROUND_UP(subgroup_size, 32U),
   };
   return nir_shader_intrinsics_pass(shader,
                                     lower_subgroup_intrinsic,
                                     nir_metadata_none,
                                     &state);
}
