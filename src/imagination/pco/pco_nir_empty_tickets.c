/* SPDX-License-Identifier: MIT */

#include "nir.h"
#include "nir_builder.h"
#include "nir_deref.h"
#include "pco_internal.h"

/* The two-slot partition puts just the atomic variables in a private DMA
 * allocation. A loop with an unsigned upper bound of zero can't touch this
 * allocation, regardless of the induction variable's initial value or step.
 * Guard the rest of its lifetime too, if we can account for every access.
 */
struct ticket_bound {
   nir_instr *deps[64];
   unsigned count;
   unsigned budget;
};

/* Require a fixed descriptor and byte offset. Follow the address arithmetic
 * left by explicit IO lowering, not arbitrary invariant expressions (which
 * could depend on a subgroup, an undefined value or another memory load).
 */
static bool collect_bound_src(nir_src *src, void *data)
{
   struct ticket_bound *bound = data;
   nir_instr *i = nir_def_instr(src->ssa);
   if (!bound->budget)
      return false;
   bound->budget--;
   for (unsigned j = 0; j < bound->count; j++) {
      if (bound->deps[j] == i)
         return true;
   }
   if (i->type == nir_instr_type_intrinsic) {
      nir_intrinsic_op op = nir_instr_as_intrinsic(i)->intrinsic;
      if (op != nir_intrinsic_vulkan_resource_index &&
          op != nir_intrinsic_load_vulkan_descriptor)
         return false;
   } else if (i->type == nir_instr_type_alu) {
      nir_op op = nir_instr_as_alu(i)->op;
      if (!nir_op_is_vec_or_mov(op) && op != nir_op_iadd && op != nir_op_ishl)
         return false;
   } else if (i->type != nir_instr_type_load_const) {
      return false;
   }
   if (!nir_foreach_src(i, collect_bound_src, bound) ||
       bound->count == ARRAY_SIZE(bound->deps))
      return false;
   bound->deps[bound->count++] = i;
   return true;
}

/* An optional reduction before the loop can feed ALU in the preheader.
 * Its result must be dead when the header takes the immediate break. In
 * particular, don't accept a use in a header phi or in the exit test.
 */
static bool only_used_in_body(nir_def *def, nir_loop *loop, unsigned *budget)
{
   nir_foreach_use_including_if (src, def) {
      if (!*budget || nir_src_is_if(src))
         return false;
      (*budget)--;
      nir_instr *use = nir_src_use_instr(src);
      if (use->block == nir_loop_predecessor_block(loop)) {
         if (use->type != nir_instr_type_alu ||
             !only_used_in_body(nir_instr_def(use), loop, budget))
            return false;
      } else if (use->block->index <= nir_loop_first_block(loop)->index ||
                 use->block->index >= nir_loop_successor_block(loop)->index) {
         return false;
      }
   }
   return true;
}

struct ticket_counter {
   nir_variable *var;
   bool reduced;
   uint32_t initial;
};

struct ticket_phase {
   nir_block *init;
   struct ticket_counter counters[4];
   unsigned num_counters;
   nir_intrinsic_instr *ops[24];
   uint32_t fallback[24];
   unsigned count;
   unsigned tickets;
};

/* No external writes or synchronization between initialization and the
 * original uniform read. Only the compiler's reduction may intervene.
 */
static bool can_cross(nir_intrinsic_instr *u)
{
   switch (u->intrinsic) {
   case nir_intrinsic_store_deref:
   case nir_intrinsic_load_deref:
   case nir_intrinsic_deref_atomic: {
      nir_deref_instr *d = nir_src_as_deref(u->src[0]);
      return d && nir_deref_mode_is(d, nir_var_mem_shared);
   }
   case nir_intrinsic_load_vulkan_descriptor:
   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_load_local_invocation_index:
      return true;
   case nir_intrinsic_load_ubo:
      return !nir_intrinsic_access(u);
   case nir_intrinsic_mutex_pco:
      return nir_intrinsic_mutex_id_pco(u) == PCO_MUTEX_ID_BARRIER &&
             nir_intrinsic_mutex_op_pco(u) == PCO_MUTEX_OP_RELEASE_WAKEUP;
   case nir_intrinsic_barrier:
      return nir_intrinsic_memory_modes(u) == nir_var_mem_shared;
   default:
      return false;
   }
}

static bool match_ticket_phase(nir_function_impl *impl, nir_loop *loop,
                               const struct set *vars, struct ticket_phase *phase)
{
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *exit = nir_loop_successor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_foreach_block (block, impl) {
      bool in_loop = block->index >= header->index && block->index < exit->index;
      nir_foreach_instr (i, block) {
         if (i->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *u = nir_instr_as_intrinsic(i);
         if (u->intrinsic == nir_intrinsic_barrier) {
            if (nir_intrinsic_memory_modes(u) != nir_var_mem_shared ||
                !volcanic_reduction_barrier(i))
               continue;
            if (in_loop || !phase->init || block->index > exit->index ||
                phase->count == ARRAY_SIZE(phase->ops))
               return false;
            phase->ops[phase->count++] = u;
            continue;
         }
         if (u->intrinsic != nir_intrinsic_load_deref &&
             u->intrinsic != nir_intrinsic_store_deref &&
             u->intrinsic != nir_intrinsic_deref_atomic &&
             u->intrinsic != nir_intrinsic_deref_atomic_swap)
            continue;

         nir_deref_instr *d = nir_src_as_deref(u->src[0]);
         if (!d)
            return false;
         nir_variable *var = nir_deref_instr_get_variable(d);
         if (!var || !_mesa_set_search(vars, var))
            continue;
         /* Partitioning has already ruled out shared casts, copies and
          * explicit layout. Require a single, directly addressed dword.
          */
         if (nir_intrinsic_access(u) || var->data.access ||
             !glsl_type_is_scalar(d->type) || glsl_get_bit_size(d->type) != 32 ||
             (d->deref_type != nir_deref_type_var &&
              !(d->deref_type == nir_deref_type_array &&
                nir_deref_instr_parent(d)->deref_type == nir_deref_type_var &&
                glsl_get_length(var->type) == 1 && nir_src_is_const(d->arr.index) &&
                nir_src_as_uint(d->arr.index) == 0)))
            return false;
         unsigned k = 0;
         while (k < phase->num_counters && phase->counters[k].var != var)
            k++;
         if (k == ARRAY_SIZE(phase->counters) || phase->count == ARRAY_SIZE(phase->ops))
            return false;
         struct ticket_counter *counter = &phase->counters[k];
         if (u->intrinsic == nir_intrinsic_store_deref) {
            if (counter->var || block->index >= pre->index ||
                (phase->init && phase->init != block) || !nir_src_is_const(u->src[1]))
               return false;
            phase->init = block;
            counter->var = var;
            counter->initial = nir_src_as_uint(u->src[1]);
            phase->num_counters++;
         } else if (!counter->var) {
            return false;
         } else if (u->intrinsic == nir_intrinsic_load_deref) {
            if (block->index >= exit->index) {
               if (counter->reduced || !nir_block_dominates(exit, block))
                  return false;
               phase->fallback[phase->count] = counter->initial;
            } else {
               unsigned budget = 256;
               if (block != pre || !only_used_in_body(&u->def, loop, &budget))
                  return false;
            }
         } else if (u->intrinsic != nir_intrinsic_deref_atomic) {
            return false;
         } else if (in_loop) {
            if (block == header || nir_intrinsic_atomic_op(u) != nir_atomic_op_iadd)
               return false;
            phase->tickets++;
            continue;
         } else {
            if (block->index > pre->index || !nir_def_is_unused(&u->def))
               return false;
            counter->reduced = true;
         }
         phase->ops[phase->count++] = u;
      }
   }
   return phase->tickets && phase->init;
}

/* A combined reduction has already put its reads and arithmetic under a
 * leader test. Narrow that test instead of branching at each update.
 */
static nir_block *guard_leaders(nir_block *pre, const struct ticket_phase *phase,
                                nir_def *work)
{
   nir_cf_node *node = nir_cf_node_prev(&pre->cf_node);
   if (!node || node->type != nir_cf_node_if || node == phase->init->cf_node.parent)
      return NULL;
   nir_if *leaders = nir_cf_node_as_if(node);
   nir_block *block = nir_if_first_then_block(leaders);
   if (block != nir_if_last_then_block(leaders) ||
       !nir_cf_list_is_empty_block(&leaders->else_list) || nir_first_phi_in_block(pre))
      return NULL;
   bool found = false;
   nir_foreach_instr (i, block) {
      if (i->type == nir_instr_type_load_const || i->type == nir_instr_type_alu ||
          i->type == nir_instr_type_deref)
         continue;
      if (i->type != nir_instr_type_intrinsic)
         return NULL;
      nir_intrinsic_instr *u = nir_instr_as_intrinsic(i);
      if (u->intrinsic == nir_intrinsic_load_deref && !nir_intrinsic_access(u)) {
         nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(u->src[0]));
         if (var && !var->data.access && var->data.mode == nir_var_mem_shared)
            continue;
      }
      if (u->intrinsic != nir_intrinsic_deref_atomic)
         return NULL;
      unsigned j = 0;
      while (j < phase->count && phase->ops[j] != u)
         j++;
      if (j == phase->count)
         return NULL;
      found = true;
   }
   if (!found)
      return NULL;
   nir_builder b = nir_builder_at(nir_before_cf_node(node));
   nir_src_rewrite(&leaders->condition, nir_iand(&b, work, leaders->condition.ssa));
   return block;
}

static bool guard_loop(nir_function_impl *impl, nir_loop *loop, const struct set *vars)
{
   nir_if *stop = nir_block_get_following_if(nir_loop_first_block(loop));
   if (!stop || nir_loop_has_continue_construct(loop) ||
       !nir_block_ends_in_break(nir_if_first_then_block(stop)) ||
       nir_if_first_then_block(stop) != nir_if_last_then_block(stop) ||
       nir_block_first_instr(nir_if_first_then_block(stop)) !=
          nir_block_last_instr(nir_if_first_then_block(stop)) ||
       !nir_cf_list_is_empty_block(&stop->else_list) ||
       !volcanic_reduction_barrier(nir_block_first_instr(nir_loop_successor_block(loop))))
      return false;
   for (nir_cf_node *n = loop->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return false;
   }
   nir_alu_instr *cmp = nir_src_as_alu(stop->condition);
   if (!cmp || cmp->op != nir_op_uge)
      return false;
   nir_intrinsic_instr *limit = nir_src_as_intrinsic(cmp->src[1].src);
   struct ticket_bound bound = { .budget = 128 };
   nir_block *pre = nir_loop_predecessor_block(loop);
   if (!limit || limit->intrinsic != nir_intrinsic_load_ubo ||
       limit->def.num_components != 1 || limit->def.bit_size != 32 ||
       nir_intrinsic_access(limit) || limit->instr.block != pre ||
       !nir_foreach_src(&limit->instr, collect_bound_src, &bound))
      return false;

   struct ticket_phase phase = { 0 };
   if (!match_ticket_phase(impl, loop, vars, &phase))
      return false;
   nir_cf_node *init = phase.init->cf_node.parent;
   if (init->type != nir_cf_node_if || init->parent != loop->cf_node.parent ||
       nir_if_first_then_block(nir_cf_node_as_if(init)) != phase.init ||
       nir_if_last_then_block(nir_cf_node_as_if(init)) != phase.init ||
       !nir_cf_list_is_empty_block(&nir_cf_node_as_if(init)->else_list))
      return false;
   nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(init));
   if (!nir_block_dominates(before, pre))
      return false;
   for (unsigned j = 0; j < phase.count; j++) {
      if (!nir_block_dominates(before, phase.ops[j]->instr.block))
         return false;
   }
   /* Don't speculate the read past an early exit or an external effect. */
   for (nir_block *block = phase.init; block && block->index <= pre->index;
        block = nir_block_cf_tree_next(block)) {
      nir_foreach_instr (i, block) {
         if (i->type != nir_instr_type_load_const && i->type != nir_instr_type_alu &&
             i->type != nir_instr_type_deref &&
             !(i->type == nir_instr_type_intrinsic && can_cross(nir_instr_as_intrinsic(i))))
            return false;
      }
   }
   for (unsigned j = 0; j < bound.count; j++) {
      if (bound.deps[j]->block != pre && !nir_block_dominates(bound.deps[j]->block, before))
         return false;
   }
   /* Move, don't duplicate, the read. All invocations already reach the
    * closing rendezvous. No extra read or host inspection of buffer data.
    */
   for (unsigned j = 0; j < bound.count; j++) {
      if (bound.deps[j]->block == pre)
         nir_instr_move(nir_before_cf_node(init), bound.deps[j]);
   }
   nir_instr_move(nir_before_cf_node(init), &limit->instr);
   nir_builder b = nir_builder_at(nir_before_cf_node(init));
   nir_def *work = nir_ine_imm(&b, &limit->def, 0);
   nir_block *leaders = guard_leaders(pre, &phase, work);
   for (unsigned j = 0; j < phase.count; j++) {
      nir_intrinsic_instr *u = phase.ops[j];
      if (u->instr.block == leaders)
         continue;
      b.cursor = nir_before_instr(&u->instr);
      nir_if *when = nir_push_if(&b, work);
      if (u->intrinsic == nir_intrinsic_barrier) {
         /* Add the backing fence only on the path using the backing.
          * Keep the original shared fence and AP on BOTH paths.
          */
         nir_barrier(&b, SCOPE_NONE, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                     nir_var_mem_global | nir_var_mem_shared);
      } else {
         nir_instr_remove(&u->instr);
         nir_builder_instr_insert(&b, &u->instr);
      }
      if (u->intrinsic == nir_intrinsic_load_deref) {
         nir_push_else(&b, when);
         nir_def *initial = nir_imm_int(&b, phase.fallback[j]);
         nir_pop_if(&b, when);
         nir_def *v = nir_if_phi(&b, &u->def, initial);
         nir_def_rewrite_uses(&u->def, v);
         nir_src_rewrite(&nir_phi_get_src_from_block(nir_def_as_phi(v),
                                                      u->instr.block)->src, &u->def);
      } else {
         nir_pop_if(&b, when);
      }
   }
   return nir_progress(true, impl, nir_metadata_none);
}

bool pco_nir_guard_empty_tickets(nir_shader *nir, const struct set *vars)
{
   if (nir->info.zero_initialize_shared_memory || nir->info.shared_memory_explicit_layout)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance);
   nir_foreach_block (block, impl) {
      nir_loop *loop = nir_block_get_following_loop(block);
      if (loop && guard_loop(impl, loop, vars))
         return true;
   }
   return nir_no_progress(impl);
}
