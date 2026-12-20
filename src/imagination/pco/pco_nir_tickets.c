/* SPDX-License-Identifier: MIT */

#include "nir.h"
#include "nir_builder.h"
#include "nir_deref.h"
#include "pco_internal.h"

/* Match for (uint i = 0; i < limit; ++i). The limit must already be
 * available at the insertion point. Four byte-sized counts must sum to
 * less than 256, so that a packed prefix sum cannot carry between bytes.
 */
static nir_def *ticket_limit(nir_loop *loop, nir_if *stop, nir_def **index)
{
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   if (!stop || nir_loop_has_continue_construct(loop) ||
       !nir_block_has_pred(header, pre) || !nir_block_has_pred(header, latch) ||
       nir_block_num_preds(header) != 2 ||
       !nir_block_ends_in_break(nir_if_first_then_block(stop)) ||
       !nir_cf_list_is_empty_block(&stop->else_list))
      return NULL;

   nir_alu_instr *cmp = nir_src_as_alu(stop->condition);
   if (!cmp || cmp->op != nir_op_uge)
      return NULL;
   nir_def *iv = cmp->src[0].src.ssa;
   nir_def *limit = cmp->src[1].src.ssa;
   if (iv->num_components != 1 || iv->bit_size != 32 ||
       !nir_def_is_phi(iv) || nir_def_block(iv) != header ||
       limit->num_components != 1 || nir_def_block(limit) != pre ||
       !nir_def_is_alu(limit))
      return NULL;

   nir_alu_instr *bound = nir_def_as_alu(limit);
   uint64_t max, step;
   if ((bound->op != nir_op_iand && bound->op != nir_op_umin) ||
       !nir_alu_src_comp_get_uint(bound->src[1], 0, &max) || max > 63)
      return NULL;

   nir_phi_instr *phi = nir_def_as_phi(iv);
   nir_src init = nir_phi_get_src_from_block(phi, pre)->src;
   nir_alu_instr *inc = nir_src_as_alu(nir_phi_get_src_from_block(phi, latch)->src);
   if (!nir_src_is_const(init) || nir_src_as_uint(init) || !inc ||
       inc->op != nir_op_iadd || inc->src[0].src.ssa != iv ||
       !nir_alu_src_comp_get_uint(inc->src[1], 0, &step) || step != 1)
      return NULL;

   *index = iv;
   return limit;
}

/* No other exits, observers, synchronization or external effects. Stores
 * into other shared variables are fine: the phase ends at a workgroup
 * barrier. Only accept one scalar counter and one static ticket site.
 */
static nir_intrinsic_instr *ticket_site(nir_loop *loop, nir_if *stop)
{
   nir_intrinsic_instr *ticket = NULL;
   nir_foreach_block_in_cf_node (block, &loop->cf_node) {
      if (block->cf_node.parent->type == nir_cf_node_loop &&
          block->cf_node.parent != &loop->cf_node)
         return NULL;
      nir_foreach_instr (i, block) {
         switch (i->type) {
         case nir_instr_type_alu:
         case nir_instr_type_load_const:
         case nir_instr_type_phi:
         case nir_instr_type_deref:
            continue;
         case nir_instr_type_jump:
            if (block != nir_if_first_then_block(stop))
               return NULL;
            continue;
         case nir_instr_type_intrinsic:
            break;
         default:
            return NULL;
         }
         nir_intrinsic_instr *u = nir_instr_as_intrinsic(i);
         if (u->intrinsic == nir_intrinsic_store_deref && !nir_intrinsic_access(u))
            continue;
         if (u->intrinsic != nir_intrinsic_deref_atomic || ticket ||
             u->def.bit_size != 32 || nir_def_is_unused(&u->def) ||
             nir_intrinsic_atomic_op(u) != nir_atomic_op_iadd ||
             nir_intrinsic_access(u) || !nir_src_is_const(u->src[1]) ||
             nir_src_as_uint(u->src[1]) != 1)
            return NULL;
         ticket = u;
      }
   }
   if (!ticket)
      return NULL;
   nir_deref_instr *addr = nir_src_as_deref(ticket->src[0]);
   if (!addr || addr->deref_type != nir_deref_type_var ||
       !nir_deref_mode_is(addr, nir_var_mem_shared) || addr->var->data.access)
      return NULL;

   nir_foreach_block_in_cf_node (block, &loop->cf_node) {
      nir_foreach_instr (i, block) {
         if (i->type != nir_instr_type_intrinsic || i == &ticket->instr)
            continue;
         nir_deref_instr *d = nir_src_as_deref(nir_instr_as_intrinsic(i)->src[0]);
         nir_variable *var = d ? nir_deref_instr_get_variable(d) : NULL;
         if (!var || var->data.mode != nir_var_mem_shared || var == addr->var ||
             (var->data.access & (ACCESS_VOLATILE | ACCESS_COHERENT)))
            return NULL;
      }
   }
   return ticket;
}

static bool reserve_loop(nir_shader *nir, nir_loop *loop)
{
   nir_if *stop = nir_block_get_following_if(nir_loop_first_block(loop));
   nir_def *iv;
   nir_def *limit = ticket_limit(loop, stop, &iv);
   nir_block *exit = nir_loop_successor_block(loop);
   if (!limit || !volcanic_reduction_barrier(nir_block_first_instr(exit)))
      return false;
   nir_intrinsic_instr *ticket = ticket_site(loop, stop);
   if (!ticket)
      return false;
   nir_variable *counter = nir_src_as_deref(ticket->src[0])->var;

   /* The counter may have been initialized before the opening barrier.
    * Subsequent reads of independent reduction results are harmless.
    */
   bool opened = false;
   nir_foreach_instr_reverse (i, nir_loop_predecessor_block(loop)) {
      if (i->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *u = nir_instr_as_intrinsic(i);
      if (u->intrinsic == nir_intrinsic_mutex_pco) {
         opened = volcanic_reduction_barrier(nir_instr_prev(i));
         break;
      }
      if (u->intrinsic != nir_intrinsic_load_deref || nir_intrinsic_access(u))
         return false;
      nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(u->src[0]));
      if (!var || var == counter || var->data.mode != nir_var_mem_shared)
         return false;
   }
   if (!opened)
      return false;

   /* Either the first straight-line block, or the first block of an
    * invariant lane-prefix guard immediately following the exit test.
    */
   nir_block *body = nir_cf_node_as_block(nir_cf_node_next(&stop->cf_node));
   uint64_t prefix = 256;
   if (ticket->instr.block != body) {
      nir_if *take = nir_block_get_following_if(body);
      if (!take || ticket->instr.block != nir_if_first_then_block(take))
         return false;
      nir_alu_instr *test = nir_src_as_alu(take->condition);
      if (!test || test->op != nir_op_ult ||
          !nir_alu_src_comp_get_uint(test->src[1], 0, &prefix) || prefix > 256)
         return false;
      nir_intrinsic_instr *id = nir_src_as_intrinsic(test->src[0].src);
      if (!id || id->intrinsic != nir_intrinsic_load_local_invocation_index)
         return false;
   }

   /* All four adjacent invocations are in the same lockstep slot and are
    * present in the preheader, even those that won't enter the loop. Each
    * writes its own byte. Multiplication gives four inclusive prefix sums;
    * the high byte is the reservation size. Reuse that word to broadcast
    * the old counter. No cross-slot communication except the original
    * coherent atomic, and no barrier inside divergent control flow. This
    * uses the same byte vote and word broadcast as cs_shared_atomic_emit_add1.
    * Every invocation gets a consecutive range (modulo 2^32), equivalent
    * to one legal serialization of the original relaxed atomic adds.
    */
   nir_builder b = nir_builder_at(nir_before_cf_node(&loop->cf_node));
   nir_def *id = nir_load_local_invocation_index(&b);
   nir_variable *scratch = nir_variable_create(
      nir, nir_var_mem_shared, glsl_array_type(glsl_uint_type(), 64, 0),
      "reservation_counts");
   nir_deref_instr *base = nir_build_deref_var(&b, scratch);
   nir_deref_instr *bytes = nir_build_deref_cast(&b, &base->def, nir_var_mem_shared,
                                                 glsl_uint8_t_type(), 1);
   nir_deref_instr *flag = nir_build_deref_ptr_as_array(&b, bytes, id);
   nir_deref_instr *word = nir_build_deref_array(&b, base, nir_ushr_imm(&b, id, 2));
   nir_def *trips = prefix == 256 ? limit :
      nir_bcsel(&b, nir_ult_imm(&b, id, prefix), limit, nir_imm_int(&b, 0));
   nir_store_deref_with_access(&b, flag, nir_u2u8(&b, trips), 1, ACCESS_VOLATILE);
   nir_def *counts = nir_load_deref_with_access(&b, word, ACCESS_VOLATILE);
   nir_def *scan = nir_imul_imm(&b, counts, 0x01010101);
   nir_def *lane = nir_iand_imm(&b, id, 3);
   nir_def *shift = nir_imul_imm(&b, lane, 8);
   nir_def *rank = nir_isub(&b, nir_iand_imm(&b, nir_ushr(&b, scan, shift), 255), trips);
   nir_def *total = nir_ushr_imm(&b, scan, 24);
   nir_push_if(&b, nir_iand(&b, nir_ieq_imm(&b, lane, 0), nir_ine_imm(&b, total, 0)));
   nir_def *old = nir_deref_atomic(&b, 32, &nir_build_deref_var(&b, counter)->def,
                                   total, .atomic_op = nir_atomic_op_iadd);
   nir_store_deref_with_access(&b, word, old, 1, ACCESS_VOLATILE);
   nir_pop_if(&b, NULL);
   nir_def *start = nir_load_deref_with_access(&b, word, ACCESS_VOLATILE);
   nir_def *first = nir_iadd(&b, start, rank);
   b.cursor = nir_before_instr(&ticket->instr);
   nir_def_replace(&ticket->def, nir_iadd(&b, first, iv));
   return nir_progress(true, b.impl, nir_metadata_none);
}

bool pco_nir_reserve_ticket_loop(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   /* Keep scratch private to one transformation. In particular, don't
    * stack this allocation on an earlier packed byte/word voting pass,
    * or try to disambiguate shared pointer casts.
    */
   nir_foreach_block (block, impl) {
      nir_foreach_instr (i, block) {
         if (i->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *d = nir_instr_as_deref(i);
         if (d->deref_type == nir_deref_type_cast &&
             nir_deref_mode_may_be(d, nir_var_mem_shared))
            return false;
      }
   }

   /* The opening workgroup rendezvous in the preheader, not the
    * syntactic nesting depth, guarantees participation of all lanes.
    */
   nir_foreach_block (block, impl) {
      nir_loop *loop = nir_block_get_following_loop(block);
      if (loop && reserve_loop(nir, loop))
         return true;
   }
   return false;
}
