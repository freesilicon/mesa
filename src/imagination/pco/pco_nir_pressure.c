/* SPDX-License-Identifier: MIT */

#include "nir/nir_builder.h"
#include "pco_internal.h"

/* Work on SSA before register lowering. Only duplicate scalar arithmetic:
 * in particular, never move or duplicate a load, even a uniform one.
 */
static bool
scalar_alu(nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.num_components != 1)
      return false;

   switch (alu->op) {
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fsat:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_fadd:
   case nir_op_fge:
   case nir_op_flt:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_seq:
   case nir_op_inot:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_iadd:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_u2f32:
   case nir_op_i2f32:
      return true;
   default:
      return false;
   }
}

/* These inputs normally come directly from VI, coefficients or SH. If a
 * constant UBO range wasn't promoted we still reuse the original SSA load.
 */
static bool
cheap_input(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_local_invocation_index:
      return true;
   case nir_intrinsic_load_ubo:
      return nir_src_is_const(intr->src[0]) && nir_src_is_const(intr->src[1]);
   default:
      return false;
   }
}

struct loop_input {
   unsigned cost;
   bool live_in;
   nir_def *local;
};

struct loop_schedule {
   nir_shader *nir;
   struct loop_input *inputs;
   unsigned num_defs;
   nir_block *exit;
   nir_instr *user;
   unsigned copies;
};

/* A recipe may end at an operand that's live across the loop anyway. Count
 * shared subexpressions twice to bound both recursion depth and total work.
 */
static unsigned
recipe_cost(nir_alu_instr *alu, nir_block *header, struct loop_input *inputs)
{
   unsigned cost = 1;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      nir_def *src = alu->src[i].src.ssa;
      if (inputs[src->index].cost)
         cost += inputs[src->index].cost;
      else if (!u_sparse_bitset_test(&header->live_in, src->index) &&
               !cheap_input(src))
         return 0;
   }
   return cost <= 6 ? cost : 0;
}

static bool
localize_input(nir_src *src, void *data)
{
   struct loop_schedule *s = data;
   if (src->ssa->index >= s->num_defs)
      return true;

   struct loop_input *input = &s->inputs[src->ssa->index];
   if (!input->cost)
      return true;

   nir_instr *instr = nir_def_instr(src->ssa);
   /* Reconstructing dot products in the epilogue can extend all three
    * operands through the rest of the shader. Keep the shared result.
    */
   if (s->user->block->index >= s->exit->index &&
       nir_instr_as_alu(instr)->op == nir_op_ffma)
      return true;

   if (!input->local ||
       !nir_block_dominates(nir_def_block(input->local), s->user->block)) {
      /* Bound code growth even for large trees of sibling branches. */
      if (s->copies >= 256)
         return true;
      s->copies++;
      nir_instr *user = s->user;
      nir_instr *clone = nir_instr_clone(s->nir, instr);
      /* Share address arithmetic between sibling output paths. Once we
       * are past the exit block, append there rather than reconstructing
       * the same coordinates on every branch.
       */
      if (user->block != s->exit && nir_block_dominates(s->exit, user->block) &&
          nir_block_dominates(instr->block, s->exit) &&
          nir_instr_as_alu(instr)->op == nir_op_iadd &&
          !list_is_singular(&src->ssa->uses))
         nir_instr_insert(nir_after_block_before_jump(s->exit), clone);
      else
         nir_instr_insert_before(user, clone);
      s->user = clone;
      nir_foreach_src(clone, localize_input, s);
      s->user = user;
      input->local = nir_instr_def(clone);
   }
   nir_src_rewrite(src, input->local);
   return true;
}

/* Subexpressions may die before the header. Only start a new recipe at
 * a live-in, not at an unrelated use in a sibling branch.
 */
static bool
localize_live_input(nir_src *src, void *data)
{
   struct loop_schedule *s = data;
   if (src->ssa->index < s->num_defs && s->inputs[src->ssa->index].live_in)
      return localize_input(src, data);
   return true;
}

/* When a loop-invariant value is only used by a scale, carry the scaled
 * result instead. This avoids pinning both across branches in the loop.
 */
static bool
hoist_scale(nir_shader *nir, nir_instr *instr, nir_block *pre)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_fmul || alu->def.num_components != 1)
      return false;

   unsigned c = nir_src_is_const(alu->src[0].src) ? 0 : 1;
   nir_def *x = alu->src[1 - c].src.ssa;
   if (!nir_src_is_const(alu->src[c].src) || !list_is_singular(&x->uses) ||
       !nir_block_dominates(nir_def_block(x), pre))
      return false;

   nir_instr *constant = nir_instr_clone(nir, nir_def_instr(alu->src[c].src.ssa));
   nir_instr_insert(nir_after_block_before_jump(pre), constant);
   nir_src_rewrite(&alu->src[c].src, nir_instr_def(constant));
   return nir_instr_move(nir_after_block_before_jump(pre), instr);
}

static bool
schedule_loop(nir_shader *nir, nir_function_impl *impl, nir_loop *loop)
{
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   struct loop_schedule s = {
      .nir = nir,
      .inputs = calloc(impl->ssa_alloc, sizeof(*s.inputs)),
      .num_defs = impl->ssa_alloc,
      .exit = nir_loop_successor_block(loop),
   };
   if (!s.inputs)
      return false;

   bool changed = false;
   nir_foreach_block (block, impl) {
      if (block->index < header->index) {
         nir_foreach_instr (instr, block) {
            if (!scalar_alu(instr))
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            struct loop_input *input = &s.inputs[alu->def.index];
            input->cost = recipe_cost(alu, header, s.inputs);
            input->live_in = u_sparse_bitset_test(&header->live_in, alu->def.index);
         }
         continue;
      }

      /* Visit consumers in program order, reusing copies in dominated
       * blocks. Phi operands belong on incoming edges.
       */
      nir_foreach_instr_safe (instr, block) {
         if (instr->type == nir_instr_type_phi)
            continue;
         if (block->index < s.exit->index && hoist_scale(nir, instr, pre)) {
            changed = true;
            continue;
         }
         s.user = instr;
         nir_foreach_src(instr, localize_live_input, &s);
      }
   }
   free(s.inputs);

   /* Feed each reduction one chain at a time rather than keeping a whole
    * row of scalar results alive until the comparisons at the end.
    */
   nir_foreach_block (block, impl) {
      if (block->index < header->index || block->index >= s.exit->index)
         continue;
      nir_foreach_instr_reverse_safe (instr, block) {
         if (!scalar_alu(instr) || !list_is_singular(&nir_instr_def(instr)->uses))
            continue;
         nir_foreach_use (use, nir_instr_def(instr)) {
            nir_instr *user = nir_src_use_instr(use);
            if (user->block == block && user->type == nir_instr_type_alu)
               changed |= nir_instr_move(nir_before_instr(user), instr);
         }
      }
   }
   return changed || s.copies;
}

bool
pco_nir_reduce_loop_pressure(nir_shader *nir, pco_data *data)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_live_defs | nir_metadata_dominance |
                                 nir_metadata_block_index);
      /* Pick one pressure peak, not every nested loop. Live SSA values are
       * a heuristic, not a count of physical TEMPs or resident slots.
       */
      unsigned peak = 32;
      nir_loop *target = NULL;
      nir_foreach_block (block, impl) {
         nir_loop *loop = nir_block_get_following_loop(block);
         if (!loop)
            continue;
         unsigned live = u_sparse_bitset_count(&nir_loop_first_block(loop)->live_in);
         if (live > peak) {
            peak = live;
            target = loop;
         }
      }
      if (target) {
         data->volcanic.loop_pressure = true;
         progress |= nir_progress(schedule_loop(nir, impl, target), impl,
                                  nir_metadata_control_flow);
      }
   }
   return progress;
}
