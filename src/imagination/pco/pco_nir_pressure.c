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
                                 nir_metadata_block_index | nir_metadata_instr_index);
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

/* Volcanic keeps every slot of a workgroup with barriers resident, so the TEMP
 * peak limits how many workgroups run at once. When that peak is inside a loop,
 * don't carry a value around it that a few instructions can recompute from
 * others that are carried anyway.
 */
#define REMAT_MIN_PEAK 56U
#define REMAT_MAX_OPS 6U
#define REMAT_MAX_POST_OPS 12U
#define REMAT_MAX_LOOP_COST 6U
#define REMAT_MAX_LEAF_FREE_COST 12U
#define REMAT_NONE 0xffU

struct loop_remat {
   nir_shader *nir;
   nir_loop *loop;
   nir_block *pre;
   nir_block *header;
   nir_block *exit;
   unsigned num_defs;
   BITSET_WORD *removed; /* Values that are no longer carried around the loop. */
   nir_def **copies;     /* By index of the original, in the block below. */
   nir_block **copied_in;
   nir_block *block;
   nir_cursor cursor;
};

static bool
remat_alu(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (scalar_alu(instr))
      return true;
   if (instr->type != nir_instr_type_alu || def->num_components != 1)
      return false;

   switch (nir_instr_as_alu(instr)->op) {
   case nir_op_mov:
   case nir_op_imul:
   case nir_op_isub:
   case nir_op_fsub:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_b2f32:
   case nir_op_b2i32:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ige:
   case nir_op_ilt:
   case nir_op_uge:
   case nir_op_ult:
      return true;
   default:
      return false;
   }
}

/* Source modifiers and copies don't take an instruction. */
static bool
remat_free(nir_op op)
{
   return op == nir_op_mov || op == nir_op_fneg || op == nir_op_fabs;
}

/* Constants, and buffer reads at constant offsets, which are usually promoted
 * to shared registers. Copies use the original read; it is never repeated.
 */
static bool
remat_input(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_undef || instr->type == nir_instr_type_load_const)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo_bounded_pco:
   case nir_intrinsic_load_ssbo_block_pco:
      return nir_src_is_const(intr->src[0]) && nir_src_is_const(intr->src[1]);
   case nir_intrinsic_load_tex_state_pco:
   case nir_intrinsic_load_tex_meta_pco:
      return nir_src_is_const(intr->src[0]);
   default:
      return false;
   }
}

/* Pure hardware inputs and constant-descriptor sizes that can be cloned at
 * their use sites without duplicating memory traffic.
 */
static bool
remat_cloneable(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_local_invocation_index:
      return true;
   case nir_intrinsic_get_ubo_size:
   case nir_intrinsic_get_ssbo_size:
      return nir_src_is_const(intr->src[0]);
   default:
      return false;
   }
}

/* Number of instructions that recompute a value from those carried around the
 * loop, or REMAT_NONE.
 */
static unsigned
remat_ops(const struct loop_remat *r, nir_def *def, bool root, unsigned max_ops)
{
   if (remat_input(def))
      return 0U;
   if (!root && !BITSET_TEST(r->removed, def->index) &&
       u_sparse_bitset_test(&r->header->live_in, def->index))
      return 0U;
   if (remat_cloneable(def)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(def);
      return intr->intrinsic == nir_intrinsic_load_workgroup_id ? 1U : 0U;
   }
   if (!remat_alu(def))
      return REMAT_NONE;

   nir_alu_instr *alu = nir_def_as_alu(def);
   unsigned ops = !remat_free(alu->op);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      if (ops > max_ops)
         return REMAT_NONE;
      const unsigned src_ops = remat_ops(r, alu->src[i].src.ssa, false, max_ops);
      if (src_ops == REMAT_NONE)
         return REMAT_NONE;
      ops += src_ops;
   }
   return ops <= max_ops ? ops : REMAT_NONE;
}

static bool
in_loop(const struct loop_remat *r, const nir_block *block)
{
   return block->index > r->pre->index && block->index < r->exit->index;
}

static nir_loop *
enclosing_loop(nir_cf_node *node)
{
   do {
      node = node->parent;
   } while (node && node->type != nir_cf_node_loop);
   return node ? nir_cf_node_as_loop(node) : NULL;
}

/* Find the merge block of the innermost enclosing `if` (within the same
 * enclosing loop) that dominates `use_blk`, or NULL.
 */
static nir_block *
remat_enclosing_merge(const struct loop_remat *r, nir_block *use_blk)
{
   for (nir_cf_node *node = r->loop->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         break;
      if (node->type != nir_cf_node_if)
         continue;
      nir_cf_node *next = nir_cf_node_next(node);
      if (!next || next->type != nir_cf_node_block)
         continue;
      nir_block *merge = nir_cf_node_as_block(next);
      if (nir_block_dominates(merge, use_blk))
         return merge;
   }
   return NULL;
}

static bool
remat_cloneable_dominates(nir_def *def, nir_block *target)
{
   if (!target)
      return true;
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(def);
   for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; i++) {
      if (!nir_block_dominates(nir_def_block(intr->src[i].ssa), target))
         return false;
   }
   return true;
}

/* True if every leaf operand of `def`'s remat recipe is either free/cloneable
 * or already live-in at `merge` (and dominates `merge`), so rematerializing
 * `def` once at `merge` adds zero live-in registers there.
 */
static bool
remat_leaves_live_at(const struct loop_remat *r, nir_def *def,
                     nir_block *merge, bool root, unsigned depth)
{
   if (remat_input(def))
      return nir_block_dominates(nir_def_block(def), merge);
   if (remat_cloneable(def))
      return remat_cloneable_dominates(def, merge);
   if (!root && !BITSET_TEST(r->removed, def->index) &&
       u_sparse_bitset_test(&r->header->live_in, def->index)) {
      return u_sparse_bitset_test(&merge->live_in, def->index) &&
             nir_block_dominates(nir_def_block(def), merge);
   }
   if (depth >= REMAT_MAX_POST_OPS || !remat_alu(def))
      return false;

   nir_alu_instr *alu = nir_def_as_alu(def);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      if (!remat_leaves_live_at(r, alu->src[i].src.ssa, merge, false, depth + 1U))
         return false;
   }
   return true;
}

static void
remat_pin_leaves(const struct loop_remat *r, nir_def *def,
                 BITSET_WORD *pinned, bool root, unsigned depth)
{
   if (remat_input(def) || remat_cloneable(def))
      return;
   if (!root && !BITSET_TEST(r->removed, def->index) &&
       u_sparse_bitset_test(&r->header->live_in, def->index)) {
      BITSET_SET(pinned, def->index);
      return;
   }
   if (depth >= REMAT_MAX_POST_OPS || !remat_alu(def))
      return;

   nir_alu_instr *alu = nir_def_as_alu(def);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      remat_pin_leaves(r, alu->src[i].src.ssa, pinned, false, depth + 1U);
}

/* True if def can be recomputed solely from constants, promoted reads, and
 * cloneable hardware inputs, without referencing any other loop-carried temp.
 */
static bool
remat_leaf_free(nir_def *def, nir_block *target, unsigned depth)
{
   if (remat_input(def))
      return !target || nir_block_dominates(nir_def_block(def), target);
   if (remat_cloneable(def))
      return remat_cloneable_dominates(def, target);
   if (depth >= REMAT_MAX_POST_OPS || !remat_alu(def))
      return false;

   nir_alu_instr *alu = nir_def_as_alu(def);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      if (!remat_leaf_free(alu->src[i].src.ssa, target, depth + 1U))
         return false;
   }
   return true;
}

static nir_block *
remat_use_block(nir_src *use)
{
   if (!nir_src_is_if(use) &&
       nir_src_use_instr(use)->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(nir_src_use_instr(use));
      nir_foreach_phi_src (phi_src, phi) {
         if (&phi_src->src == use)
            return phi_src->pred;
      }
      return NULL;
   }
   return nir_src_get_block(use);
}

/* Number of blocks in the loop that need the value, or REMAT_NONE if one of its
 * uses can't be served by a copy in the same block or after the loop.
 */
static unsigned
remat_blocks(const struct loop_remat *r, nir_def *def, bool *uses_merge)
{
   const nir_block *last = NULL;
   unsigned blocks = 0;
   nir_loop *outer_loop = enclosing_loop(&r->loop->cf_node);
   *uses_merge = false;

   nir_foreach_use_including_if (use, def) {
      nir_block *block = nir_src_get_block(use);
      if (block->index <= r->pre->index)
         continue;
      if (!in_loop(r, block)) {
         if (nir_block_dominates(r->exit, block))
            continue;
         nir_block *target = remat_use_block(use);
         if (!target || target->index <= r->pre->index || in_loop(r, target))
            return REMAT_NONE;
         nir_block *merge = remat_enclosing_merge(r, target);
         if (merge && remat_leaves_live_at(r, def, merge, true, 0U)) {
            *uses_merge = true;
            continue;
         }
         if (enclosing_loop(&target->cf_node) != outer_loop)
            return REMAT_NONE;
         if (!remat_leaf_free(def, target, 0U))
            return REMAT_NONE;
         continue;
      }
      if (!nir_src_is_if(use) && nir_src_use_instr(use)->type == nir_instr_type_phi)
         return REMAT_NONE;
      /* Don't repeat the work in nested loops. */
      for (nir_cf_node *node = block->cf_node.parent; node != &r->loop->cf_node;
           node = node->parent) {
         if (node->type == nir_cf_node_loop)
            return REMAT_NONE;
      }
      blocks += block != last;
      last = block;
   }
   return MIN2(blocks, REMAT_NONE - 1U);
}

static nir_def *
remat_copy(struct loop_remat *r, nir_def *def, bool root)
{
   if (remat_input(def) ||
       (!root && !BITSET_TEST(r->removed, def->index) &&
        u_sparse_bitset_test(&r->header->live_in, def->index)))
      return def;
   if (r->copied_in[def->index] == r->block)
      return r->copies[def->index];

   if (remat_cloneable(def)) {
      nir_instr *clone = nir_instr_clone(r->nir, nir_def_instr(def));
      nir_instr_insert(r->cursor, clone);
      nir_def *clone_def = nir_instr_def(clone);
      r->copied_in[def->index] = r->block;
      r->copies[def->index] = clone_def;
      return clone_def;
   }

   nir_alu_instr *alu =
      nir_instr_as_alu(nir_instr_clone(r->nir, nir_def_instr(def)));
   nir_alu_instr *orig = nir_def_as_alu(def);
   nir_def *srcs[NIR_ALU_MAX_INPUTS];
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      srcs[i] = remat_copy(r, orig->src[i].src.ssa, false);

   nir_instr_insert(r->cursor, &alu->instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      nir_src_rewrite(&alu->src[i].src, srcs[i]);
   r->copied_in[def->index] = r->block;
   r->copies[def->index] = &alu->def;
   return &alu->def;
}

static bool
remat_src(nir_src *src, void *data)
{
   struct loop_remat *r = data;
   if (src->ssa->index < r->num_defs && BITSET_TEST(r->removed, src->ssa->index))
      nir_src_rewrite(src, remat_copy(r, src->ssa, true));
   return true;
}

struct live_count {
   BITSET_WORD *live;
   unsigned count;
};

static nir_def *
unwrap_free_mod(nir_def *def)
{
   for (unsigned depth = 0; depth < 4U; depth++) {
      nir_instr *instr = nir_def_instr(def);
      if (instr->type != nir_instr_type_alu)
         break;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (!remat_free(alu->op) || def->num_components != 1U ||
          alu->src[0].src.ssa->num_components != 1U)
         break;
      def = alu->src[0].src.ssa;
   }
   return def;
}

static bool
live_count_def(nir_def *def, void *data)
{
   struct live_count *c = data;
   if (unwrap_free_mod(def) != def)
      return true;
   if (BITSET_TEST(c->live, def->index)) {
      BITSET_CLEAR(c->live, def->index);
      c->count -= def->num_components;
   }
   return true;
}

static bool
live_count_use(nir_src *src, void *data)
{
   struct live_count *c = data;
   nir_def *def = unwrap_free_mod(src->ssa);
   if (!remat_input(def) && !BITSET_TEST(c->live, def->index)) {
      BITSET_SET(c->live, def->index);
      c->count += def->num_components;
   }
   return true;
}

static unsigned
block_pressure(nir_block *block, nir_def **defs, struct live_count *c,
               unsigned num_defs)
{
   memset(c->live, 0, BITSET_BYTES(num_defs));
   c->count = 0U;
   U_SPARSE_BITSET_FOREACH_SET (&block->live_out, i) {
      nir_src src = nir_src_for_ssa(defs[i]);
      live_count_use(&src, c);
   }
   nir_if *nif = nir_block_get_following_if(block);
   if (nif)
      live_count_use(&nif->condition, c);

   unsigned peak = c->count;
   nir_foreach_instr_reverse (instr, block) {
      if (instr->type == nir_instr_type_phi)
         break;
      nir_foreach_def(instr, live_count_def, c);
      nir_foreach_src(instr, live_count_use, c);
      peak = MAX2(peak, c->count);
   }
   return peak;
}

static bool
record_def(nir_def *def, void *data)
{
   nir_def **defs = data;
   defs[def->index] = def;
   return true;
}

/* Every value that was dropped has to stay cheap without this one. */
static bool
try_remove(struct loop_remat *r, nir_def **defs, nir_def *def,
           uint8_t *def_max_ops, unsigned max_ops)
{
   BITSET_SET(r->removed, def->index);
   def_max_ops[def->index] = (uint8_t)max_ops;
   unsigned i;
   BITSET_FOREACH_SET (i, r->removed, r->num_defs) {
      if (remat_ops(r, defs[i], true, def_max_ops[i]) == REMAT_NONE) {
         BITSET_CLEAR(r->removed, def->index);
         return false;
      }
   }
   return true;
}

static nir_instr *
block_first_non_phi(nir_block *block)
{
   nir_instr *first = nir_block_first_instr(block);
   while (first && first->type == nir_instr_type_phi)
      first = nir_instr_next(first);
   return first;
}

static nir_cursor
block_anchor_cursor(nir_block *block, nir_instr **anchors)
{
   return anchors[block->index] ? nir_before_instr(anchors[block->index])
                                : nir_after_block(block);
}

static nir_loop *
outermost_loop(nir_cf_node *node)
{
   nir_loop *loop = enclosing_loop(node);
   if (!loop)
      return NULL;
   for (nir_loop *outer; (outer = enclosing_loop(&loop->cf_node));)
      loop = outer;
   return loop;
}

static bool
remat_one_loop(nir_shader *nir, nir_function_impl *impl, nir_loop *loop,
               unsigned target)
{
   const unsigned num_defs = impl->ssa_alloc;
   void *mem_ctx = ralloc_context(NULL);
   nir_def **defs = rzalloc_array(mem_ctx, nir_def *, num_defs);
   struct live_count count = {
      .live = BITSET_RZALLOC(mem_ctx, num_defs),
   };
   struct loop_remat r = {
      .nir = nir,
      .loop = loop,
      .pre = nir_loop_predecessor_block(loop),
      .header = nir_loop_first_block(loop),
      .exit = nir_loop_successor_block(loop),
      .num_defs = num_defs,
      .removed = BITSET_RZALLOC(mem_ctx, num_defs),
      .copies = rzalloc_array(mem_ctx, nir_def *, num_defs),
      .copied_in = rzalloc_array(mem_ctx, nir_block *, num_defs),
   };
   bool progress = false;

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block)
         nir_foreach_def(instr, record_def, defs);
   }

   unsigned peak = 0U;
   nir_foreach_block (block, impl) {
      if (in_loop(&r, block))
         peak = MAX2(peak, block_pressure(block, defs, &count, num_defs));
   }
   if (peak <= target)
      goto out;

   /* Start with the values that add the least work to the loop. Zero-loop-cost
    * values (blocks == 0, used only after the loop) can still lower the
    * post-loop target once sunk, so allow them down to REMAT_MIN_PEAK and up to
    * REMAT_MAX_POST_OPS. Beyond REMAT_MAX_LOOP_COST, only allow 1-op leaf-free
    * values (e.g. masked buffer sizes) up to REMAT_MAX_LEAF_FREE_COST blocks.
    */
   BITSET_WORD *pinned = BITSET_RZALLOC(mem_ctx, num_defs);
   uint8_t *def_max_ops = rzalloc_array(mem_ctx, uint8_t, num_defs);
   for (unsigned max_cost = 0U; max_cost <= REMAT_MAX_LEAF_FREE_COST; max_cost++) {
      const unsigned goal =
         (max_cost == 0U || max_cost > REMAT_MAX_LOOP_COST) ? REMAT_MIN_PEAK : target;
      const unsigned max_ops = max_cost == 0U ? REMAT_MAX_POST_OPS : REMAT_MAX_OPS;
      U_SPARSE_BITSET_FOREACH_SET (&r.header->live_in, i) {
         if (peak <= goal)
            break;
         if (BITSET_TEST(r.removed, i) || BITSET_TEST(pinned, i) ||
             remat_input(defs[i]) || nir_def_block(defs[i])->index > r.pre->index)
            continue;
         const unsigned ops = remat_ops(&r, defs[i], true, max_ops);
         if (ops == REMAT_NONE)
            continue;
         if (max_cost > REMAT_MAX_LOOP_COST &&
             (ops > 1U || !remat_leaf_free(defs[i], NULL, 0U)))
            continue;
         bool uses_merge = false;
         const unsigned blocks = remat_blocks(&r, defs[i], &uses_merge);
         if (blocks != REMAT_NONE && blocks * ops <= max_cost &&
             (blocks == 0U || ops <= REMAT_MAX_OPS) &&
             try_remove(&r, defs, defs[i], def_max_ops,
                        blocks == 0U ? REMAT_MAX_POST_OPS : REMAT_MAX_OPS)) {
            if (uses_merge)
               remat_pin_leaves(&r, defs[i], pinned, true, 0U);
            peak -= MIN2(peak, defs[i]->num_components);
         }
      }
   }

   nir_foreach_block (block, impl) {
      if (!in_loop(&r, block))
         continue;
      r.block = block;
      nir_foreach_instr_safe (instr, block) {
         if (instr->type == nir_instr_type_phi)
            continue;
         r.cursor = nir_before_instr(instr);
         nir_foreach_src(instr, remat_src, &r);
      }
      nir_if *nif = nir_block_get_following_if(block);
      if (nif) {
         r.cursor = nir_after_block(block);
         remat_src(&nif->condition, &r);
      }
   }

   nir_instr **anchors = rzalloc_array(mem_ctx, nir_instr *, impl->num_blocks);
   nir_foreach_block (block, impl)
      anchors[block->index] = block_first_non_phi(block);

   unsigned i;
   r.block = r.exit;
   r.cursor = block_anchor_cursor(r.exit, anchors);
   BITSET_FOREACH_SET (i, r.removed, num_defs) {
      progress = true;
      nir_foreach_use_including_if_safe (use, defs[i]) {
         nir_block *use_blk = nir_src_get_block(use);
         if (use_blk->index >= r.exit->index &&
             nir_block_dominates(r.exit, use_blk))
            nir_src_rewrite(use, remat_copy(&r, defs[i], true));
      }
   }
   /* Rematerialize once at each enclosing if-merge block (e.g. after a
    * loop-guard `if`) so downstream loops and blocks reuse a single copy.
    */
   for (nir_cf_node *node = r.loop->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         break;
      if (node->type != nir_cf_node_if)
         continue;
      nir_cf_node *next = nir_cf_node_next(node);
      if (!next || next->type != nir_cf_node_block)
         continue;
      nir_block *merge = nir_cf_node_as_block(next);
      r.block = merge;
      r.cursor = block_anchor_cursor(merge, anchors);
      BITSET_FOREACH_SET (i, r.removed, num_defs) {
         if (!remat_leaves_live_at(&r, defs[i], merge, true, 0U))
            continue;
         nir_foreach_use_including_if_safe (use, defs[i]) {
            nir_block *target = remat_use_block(use);
            if (target && target->index >= merge->index &&
                nir_block_dominates(merge, target))
               nir_src_rewrite(use, remat_copy(&r, defs[i], true));
         }
      }
   }
   BITSET_FOREACH_SET (i, r.removed, num_defs) {
      nir_foreach_use_including_if_safe (use, defs[i]) {
         nir_block *use_blk = nir_src_get_block(use);
         if (use_blk->index < r.exit->index ||
             nir_block_dominates(r.exit, use_blk))
            continue;
         bool is_phi = !nir_src_is_if(use) &&
                       nir_src_use_instr(use)->type == nir_instr_type_phi;
         nir_block *target = remat_use_block(use);
         r.block = target;
         r.cursor = is_phi ? nir_after_block_before_jump(target)
                           : block_anchor_cursor(target, anchors);
         nir_src_rewrite(use, remat_copy(&r, defs[i], true));
      }
   }

out:
   ralloc_free(mem_ctx);
   return progress;
}

static bool
remat_loop_inputs(nir_shader *nir, nir_function_impl *impl)
{
   const unsigned num_defs = impl->ssa_alloc;
   void *mem_ctx = ralloc_context(NULL);
   nir_def **defs = rzalloc_array(mem_ctx, nir_def *, num_defs);
   struct live_count count = {
      .live = BITSET_RZALLOC(mem_ctx, num_defs),
   };

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block)
         nir_foreach_def(instr, record_def, defs);
   }

   /* Compute the non-loop pressure floor and collect all outermost loops
    * exceeding it so multi-loop shaders don't deadlock each other's targets.
    */
   unsigned non_loop_peak = REMAT_MIN_PEAK;
   nir_loop *loops[16];
   unsigned num_loops = 0U;

   nir_foreach_block (block, impl) {
      nir_loop *outer = outermost_loop(&block->cf_node);
      const unsigned pressure = block_pressure(block, defs, &count, num_defs);
      if (!outer) {
         non_loop_peak = MAX2(non_loop_peak, pressure);
         continue;
      }
      if (pressure <= REMAT_MIN_PEAK)
         continue;
      bool seen = false;
      for (unsigned k = 0; k < num_loops; k++) {
         if (loops[k] == outer) {
            seen = true;
            break;
         }
      }
      if (!seen && num_loops < ARRAY_SIZE(loops))
         loops[num_loops++] = outer;
   }

   ralloc_free(mem_ctx);

   bool progress = false;
   for (unsigned k = 0; k < num_loops; k++) {
      if (k > 0U && progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         nir_metadata_require(impl, nir_metadata_live_defs |
                                    nir_metadata_dominance |
                                    nir_metadata_block_index);
      }
      progress |= remat_one_loop(nir, impl, loops[k], non_loop_peak);
   }
   return progress;
}

struct sink_live_state {
   nir_block *lca;
   nir_def *seen[NIR_ALU_MAX_INPUTS];
   unsigned num_seen;
   unsigned new_live;
};

static bool
sink_count_src(nir_src *src, void *data)
{
   struct sink_live_state *st = data;
   nir_def *def = src->ssa;
   if (remat_input(def) || remat_cloneable(def))
      return true;
   for (unsigned i = 0; i < st->num_seen; i++) {
      if (st->seen[i] == def)
         return true;
   }
   if (st->num_seen < ARRAY_SIZE(st->seen))
      st->seen[st->num_seen++] = def;
   if (!u_sparse_bitset_test(&st->lca->live_in, def->index))
      st->new_live += def->num_components;
   return true;
}

struct sink_clone_state {
   nir_shader *nir;
   nir_instr *before;
};

static bool
sink_clone_src(nir_src *src, void *data)
{
   struct sink_clone_state *st = data;
   if (!remat_cloneable(src->ssa))
      return true;
   if (nir_def_block(src->ssa) == st->before->block)
      return true;

   nir_instr *clone = nir_instr_clone(st->nir, nir_def_instr(src->ssa));
   nir_instr_insert_before(st->before, clone);
   nir_src_rewrite(src, nir_instr_def(clone));
   return true;
}

static bool
sink_pure_instr(nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_def *def = nir_instr_def(instr);
   return def && remat_cloneable(def);
}

/* Sink pure instructions across same-loop control flow (such as if/else
 * diamonds) to the dominance LCA of their uses whenever doing so does not
 * widen the live set at the destination block.
 */
static bool
sink_to_lca_impl(nir_shader *nir, nir_function_impl *impl)
{
   bool progress = false;

   nir_foreach_block_reverse (block, impl) {
      nir_loop *def_loop = enclosing_loop(&block->cf_node);
      nir_foreach_instr_reverse_safe (instr, block) {
         if (!sink_pure_instr(instr))
            continue;
         nir_def *def = nir_instr_def(instr);
         if (!def || nir_def_is_unused(def))
            continue;

         nir_block *lca = NULL;
         nir_foreach_use_including_if (use, def) {
            nir_block *use_block = NULL;
            if (!nir_src_is_if(use) &&
                nir_src_use_instr(use)->type == nir_instr_type_phi) {
               nir_phi_instr *phi = nir_instr_as_phi(nir_src_use_instr(use));
               nir_foreach_phi_src (phi_src, phi) {
                  if (&phi_src->src == use) {
                     use_block = phi_src->pred;
                     break;
                  }
               }
            } else {
               use_block = nir_src_get_block(use);
            }
            if (!use_block) {
               lca = block;
               break;
            }
            lca = lca ? nir_dominance_lca(lca, use_block) : use_block;
            if (lca == block)
               break;
         }

         if (!lca || lca == block || !nir_block_dominates(block, lca))
            continue;
         if (enclosing_loop(&lca->cf_node) != def_loop)
            continue;

         struct sink_live_state st = { .lca = lca };
         nir_foreach_src(instr, sink_count_src, &st);
         if (st.new_live > def->num_components)
            continue;

         nir_instr_move(nir_after_phis(lca), instr);
         struct sink_clone_state clone_st = { .nir = nir, .before = instr };
         nir_foreach_src(instr, sink_clone_src, &clone_st);
         u_sparse_bitset_clear(&lca->live_in, def->index);
         for (unsigned i = 0; i < st.num_seen; i++)
            u_sparse_bitset_set(&lca->live_in, st.seen[i]->index);
         progress = true;
      }
   }

   return progress;
}

bool
pco_nir_sink_to_lca(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_live_defs |
                                 nir_metadata_block_index |
                                 nir_metadata_dominance |
                                 nir_metadata_dominance_lca);
      progress |= nir_progress(sink_to_lca_impl(nir, impl), impl,
                               nir_metadata_control_flow);
   }
   return progress;
}

static bool
sched_reorderable(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
      return nir_op_infos[nir_instr_as_alu(instr)->op].num_inputs <= 16U;
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ssbo_bounded_pco:
      case nir_intrinsic_load_ssbo_block_pco:
      case nir_intrinsic_load_tex_state_pco:
      case nir_intrinsic_load_tex_meta_pco:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_get_ubo_size:
      case nir_intrinsic_get_ssbo_size:
         return true;
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

static bool
sched_is_mem_load(nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_load_ubo ||
          intr->intrinsic == nir_intrinsic_load_ssbo_bounded_pco ||
          intr->intrinsic == nir_intrinsic_load_ssbo_block_pco;
}

struct sched_src_collect {
   int *def_to_node;
   unsigned *ext_uses;
   unsigned num_defs;
   unsigned node_idx;
   int *preds;
   unsigned num_preds;
   unsigned max_preds;
   unsigned *ext_srcs;
   unsigned num_ext;
   unsigned max_ext;
};

static bool
sched_is_free_def(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   return instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef;
}

static bool
sched_collect_src(nir_src *src, void *data)
{
   struct sched_src_collect *c = data;
   nir_def *def = src->ssa;
   if (def->index >= c->num_defs)
      return true;
   int p = c->def_to_node[def->index];
   if (p >= 0) {
      for (unsigned i = 0; i < c->num_preds; i++) {
         if (c->preds[i] == p)
            return true;
      }
      if (c->num_preds < c->max_preds)
         c->preds[c->num_preds++] = p;
   } else if (!sched_is_free_def(def)) {
      for (unsigned i = 0; i < c->num_ext; i++) {
         if (c->ext_srcs[i] == def->index)
            return true;
      }
      if (c->num_ext < c->max_ext)
         c->ext_srcs[c->num_ext++] = def->index;
   }
   return true;
}

static bool
sched_mark_after_src(nir_src *src, void *data)
{
   BITSET_WORD *used_after = data;
   BITSET_SET(used_after, src->ssa->index);
   return true;
}

#define SCHED_MAX_REGION 512U
#define SCHED_MAX_SRCS 16U

static bool
schedule_region(nir_block *block, nir_instr **nodes, unsigned n,
                nir_instr *after_region, nir_def **defs, unsigned num_defs,
                int *def_to_node, BITSET_WORD *used_after, void *mem_ctx)
{
   if (n < 4U || n > SCHED_MAX_REGION)
      return false;

   for (unsigned i = 0; i < n; i++) {
      nir_def *d = nir_instr_def(nodes[i]);
      if (d)
         def_to_node[d->index] = (int)i;
   }

   /* Mark any defs used outside this region (after_region..end of block,
    * following if, or live_out).
    */
   memset(used_after, 0, BITSET_BYTES(num_defs));
   U_SPARSE_BITSET_FOREACH_SET (&block->live_out, idx)
      BITSET_SET(used_after, idx);
   nir_if *nif = nir_block_get_following_if(block);
   if (nif)
      BITSET_SET(used_after, nif->condition.ssa->index);
   for (nir_instr *it = after_region; it; it = nir_instr_next(it))
      nir_foreach_src(it, sched_mark_after_src, used_after);

   int (*preds)[SCHED_MAX_SRCS] = rzalloc_array_size(mem_ctx, sizeof(*preds), n);
   unsigned *num_preds = rzalloc_array(mem_ctx, unsigned, n);
   unsigned (*ext_srcs)[SCHED_MAX_SRCS] =
      rzalloc_array_size(mem_ctx, sizeof(*ext_srcs), n);
   unsigned *num_ext = rzalloc_array(mem_ctx, unsigned, n);
   unsigned *in_deg = rzalloc_array(mem_ctx, unsigned, n);
   unsigned *rem_uses = rzalloc_array(mem_ctx, unsigned, n);
   unsigned *total_uses = rzalloc_array(mem_ctx, unsigned, n);
   unsigned *def_comps = rzalloc_array(mem_ctx, unsigned, n);
   unsigned *ext_rem = rzalloc_array(mem_ctx, unsigned, num_defs);
   bool *is_const_like = rzalloc_array(mem_ctx, bool, n);
   bool *is_load = rzalloc_array(mem_ctx, bool, n);

   for (unsigned i = 0; i < n; i++) {
      nir_def *d = nir_instr_def(nodes[i]);
      is_const_like[i] = !d || sched_is_free_def(d);
      is_load[i] = sched_is_mem_load(nodes[i]);
      def_comps[i] = (d && !is_const_like[i]) ? d->num_components : 0U;
      if (d && BITSET_TEST(used_after, d->index))
         rem_uses[i] = 1U;

      struct sched_src_collect col = {
         .def_to_node = def_to_node,
         .num_defs = num_defs,
         .node_idx = i,
         .preds = preds[i],
         .max_preds = SCHED_MAX_SRCS,
         .ext_srcs = ext_srcs[i],
         .max_ext = SCHED_MAX_SRCS,
      };
      nir_foreach_src(nodes[i], sched_collect_src, &col);
      num_preds[i] = col.num_preds;
      num_ext[i] = col.num_ext;
      in_deg[i] = col.num_preds;
      for (unsigned k = 0; k < col.num_preds; k++)
         rem_uses[preds[i][k]]++;
      for (unsigned k = 0; k < col.num_ext; k++) {
         unsigned ei = ext_srcs[i][k];
         if (!BITSET_TEST(used_after, ei))
            ext_rem[ei]++;
      }
   }
   for (unsigned i = 0; i < n; i++)
      total_uses[i] = rem_uses[i];

   /* Compute original peak relative to region entry live-in, plus peak at
    * memory loads / integer multiplies (which require contiguous tuples or
    * binary-emitter scratch TEMPs).
    */
   unsigned *orig_rem = ralloc_array(mem_ctx, unsigned, n);
   unsigned *orig_ext = ralloc_array(mem_ctx, unsigned, num_defs);
   memcpy(orig_rem, rem_uses, n * sizeof(unsigned));
   memcpy(orig_ext, ext_rem, num_defs * sizeof(unsigned));
   int cur = 0, orig_peak = 0, orig_load_peak = 0;
   for (unsigned i = 0; i < n; i++) {
      cur += (int)def_comps[i];
      if (cur > orig_peak)
         orig_peak = cur;
      if (is_load[i] && cur > orig_load_peak)
         orig_load_peak = cur;
      for (unsigned k = 0; k < num_preds[i]; k++) {
         int p = preds[i][k];
         if (orig_rem[p] && --orig_rem[p] == 0U)
            cur -= (int)def_comps[p];
      }
      for (unsigned k = 0; k < num_ext[i]; k++) {
         unsigned ei = ext_srcs[i][k];
         if (orig_ext[ei] && --orig_ext[ei] == 0U)
            cur -= (int)defs[ei]->num_components;
      }
      if (def_comps[i] && orig_rem[i] == 0U)
         cur -= (int)def_comps[i];
   }

   /* Build adjacency lists for successors so we decrement in_deg in O(E). */
   unsigned *succ_cnt = rzalloc_array(mem_ctx, unsigned, n);
   for (unsigned i = 0; i < n; i++)
      for (unsigned k = 0; k < num_preds[i]; k++)
         succ_cnt[preds[i][k]]++;
   unsigned *succ_off = rzalloc_array(mem_ctx, unsigned, n + 1U);
   for (unsigned i = 0; i < n; i++)
      succ_off[i + 1U] = succ_off[i] + succ_cnt[i];
   unsigned *succ_list = rzalloc_array(mem_ctx, unsigned, succ_off[n] + 1U);
   memset(succ_cnt, 0, n * sizeof(unsigned));
   for (unsigned i = 0; i < n; i++) {
      for (unsigned k = 0; k < num_preds[i]; k++) {
         int p = preds[i][k];
         succ_list[succ_off[p] + succ_cnt[p]++] = i;
      }
   }

   bool *scheduled = rzalloc_array(mem_ctx, bool, n);
   unsigned *order = rzalloc_array(mem_ctx, unsigned, n);
   unsigned *best_order = rzalloc_array(mem_ctx, unsigned, n);
   unsigned *height = rzalloc_array(mem_ctx, unsigned, n);
   bool *feeds_load = rzalloc_array(mem_ctx, bool, n);
   for (int i = (int)n - 1; i >= 0; i--) {
      unsigned h = 0U;
      bool fl = is_load[i];
      for (unsigned e = succ_off[i]; e < succ_off[i + 1U]; e++) {
         unsigned s = succ_list[e];
         h = MAX2(h, height[s] + 1U);
         fl |= feeds_load[s];
      }
      height[i] = h;
      feeds_load[i] = fl;
   }

   unsigned *work_in_deg = ralloc_array(mem_ctx, unsigned, n);
   unsigned *work_rem = ralloc_array(mem_ctx, unsigned, n);
   unsigned *work_ext = ralloc_array(mem_ctx, unsigned, num_defs);
   int best_peak = orig_peak;
   int best_load_peak = orig_load_peak;
   bool improved = false;

   /* Run three complementary min-pressure passes and keep the strictly lowest
    * peak (breaking ties by lowest peak at memory loads):
    *   pass 0: min-delta greedy (favors leaf loads & immediate consumers).
    *   pass 1: take any non-increasing (delta <= 0) node first, otherwise
    *           start the deepest dependency chain first so shallow leaves
    *           are delayed until their consumers are ready.
    *   pass 2: issue memory loads (and their address chains) first while
    *           in-block live count is low, then min-delta greedy.
    */
   for (unsigned pass = 0U; pass < 3U; pass++) {
      memset(scheduled, 0, n * sizeof(bool));
      memcpy(work_in_deg, in_deg, n * sizeof(unsigned));
      memcpy(work_rem, rem_uses, n * sizeof(unsigned));
      memcpy(work_ext, ext_rem, num_defs * sizeof(unsigned));
      cur = 0;
      int new_peak = 0;
      int new_load_peak = 0;

      for (unsigned step = 0; step < n; step++) {
         int best = -1;
         int best_delta = INT_MAX;
         bool best_const = false;
         bool best_load = true;
         bool best_feeds_load = false;
         unsigned best_uses = UINT_MAX;
         unsigned best_height = 0U;

         for (unsigned u = 0; u < n; u++) {
            if (scheduled[u] || work_in_deg[u] != 0U)
               continue;

            int kills = 0;
            for (unsigned k = 0; k < num_preds[u]; k++) {
               int p = preds[u][k];
               if (work_rem[p] == 1U)
                  kills += (int)def_comps[p];
            }
            for (unsigned k = 0; k < num_ext[u]; k++) {
               unsigned ei = ext_srcs[u][k];
               if (work_ext[ei] == 1U)
                  kills += (int)defs[ei]->num_components;
            }
            int delta = (int)def_comps[u] - kills;
            bool c_like = is_const_like[u];
            bool ld = is_load[u];
            bool fl = feeds_load[u];
            unsigned uses = total_uses[u];
            unsigned h = height[u];

            bool better = false;
            if (best < 0) {
               better = true;
            } else if (pass == 0U || pass == 2U) {
               if (pass == 2U && fl != best_feeds_load) {
                  better = fl;
               } else if (delta != best_delta) {
                  better = delta < best_delta;
               } else if (c_like != best_const) {
                  better = c_like;
               } else if (ld != best_load) {
                  better = !ld;
               } else if (ld && uses != best_uses) {
                  better = uses < best_uses;
               }
            } else {
               bool non_inc = delta <= 0;
               bool best_non_inc = best_delta <= 0;
               if (c_like != best_const) {
                  better = c_like;
               } else if (non_inc != best_non_inc) {
                  better = non_inc;
               } else if (non_inc) {
                  if (delta != best_delta)
                     better = delta < best_delta;
                  else if (h != best_height)
                     better = h > best_height;
               } else {
                  if (h != best_height)
                     better = h > best_height;
                  else if (delta != best_delta)
                     better = delta < best_delta;
               }
            }

            if (better) {
               best = (int)u;
               best_delta = delta;
               best_const = c_like;
               best_load = ld;
               best_feeds_load = fl;
               best_uses = uses;
               best_height = h;
            }
         }

         assert(best >= 0);
         unsigned u = (unsigned)best;
         scheduled[u] = true;
         order[step] = u;

         cur += (int)def_comps[u];
         if (cur > new_peak)
            new_peak = cur;
         if (is_load[u] && cur > new_load_peak)
            new_load_peak = cur;
         for (unsigned k = 0; k < num_preds[u]; k++) {
            int p = preds[u][k];
            if (work_rem[p] && --work_rem[p] == 0U)
               cur -= (int)def_comps[p];
         }
         for (unsigned k = 0; k < num_ext[u]; k++) {
            unsigned ei = ext_srcs[u][k];
            if (work_ext[ei] && --work_ext[ei] == 0U)
               cur -= (int)defs[ei]->num_components;
         }
         if (def_comps[u] && work_rem[u] == 0U)
            cur -= (int)def_comps[u];

         for (unsigned e = succ_off[u]; e < succ_off[u + 1U]; e++)
            work_in_deg[succ_list[e]]--;
      }

      if (new_peak < best_peak ||
          (new_peak == best_peak && new_load_peak < best_load_peak)) {
         best_peak = new_peak;
         best_load_peak = new_load_peak;
         improved = true;
         memcpy(best_order, order, n * sizeof(unsigned));
      }
   }

   for (unsigned i = 0; i < n; i++) {
      nir_def *d = nir_instr_def(nodes[i]);
      if (d)
         def_to_node[d->index] = -1;
   }

   if (!improved)
      return false;

   nir_cursor cur_pos = after_region ? nir_before_instr(after_region)
                                     : nir_after_block_before_jump(block);
   for (unsigned step = 0; step < n; step++)
      nir_instr_move(cur_pos, nodes[best_order[step]]);

   return true;
}

static bool
schedule_high_pressure_impl(nir_function_impl *impl)
{
   const unsigned num_defs = impl->ssa_alloc;
   void *mem_ctx = ralloc_context(NULL);
   nir_def **defs = rzalloc_array(mem_ctx, nir_def *, num_defs);
   struct live_count count = {
      .live = BITSET_RZALLOC(mem_ctx, num_defs),
   };
   BITSET_WORD *used_after = BITSET_RZALLOC(mem_ctx, num_defs);
   int *def_to_node = ralloc_array(mem_ctx, int, num_defs);
   for (unsigned i = 0; i < num_defs; i++)
      def_to_node[i] = -1;

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block)
         nir_foreach_def(instr, record_def, defs);
   }

   bool progress = false;
   nir_instr *region[SCHED_MAX_REGION];

   nir_foreach_block (block, impl) {
      if (block_pressure(block, defs, &count, num_defs) <= 44U)
         continue;

      unsigned n = 0U;
      nir_foreach_instr_safe (instr, block) {
         if (instr->type == nir_instr_type_phi)
            continue;
         if (sched_reorderable(instr) && n < SCHED_MAX_REGION) {
            region[n++] = instr;
         } else {
            if (n >= 4U)
               progress |= schedule_region(block, region, n, instr, defs,
                                           num_defs, def_to_node, used_after,
                                           mem_ctx);
            n = 0U;
         }
      }
      if (n >= 4U)
         progress |= schedule_region(block, region, n, NULL, defs, num_defs,
                                     def_to_node, used_after, mem_ctx);
   }

   ralloc_free(mem_ctx);
   return progress;
}

bool
pco_nir_schedule_high_pressure_blocks(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_live_defs |
                                 nir_metadata_block_index);
      progress |= nir_progress(schedule_high_pressure_impl(impl), impl,
                               nir_metadata_control_flow);
   }
   return progress;
}

bool
pco_nir_has_high_reg_pressure(nir_shader *nir, unsigned threshold)
{
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_live_defs |
                                 nir_metadata_block_index);
      const unsigned num_defs = impl->ssa_alloc;
      void *mem_ctx = ralloc_context(NULL);
      nir_def **defs = rzalloc_array(mem_ctx, nir_def *, num_defs);
      struct live_count count = {
         .live = BITSET_RZALLOC(mem_ctx, num_defs),
      };
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block)
            nir_foreach_def(instr, record_def, defs);
      }
      bool high = false;
      nir_foreach_block (block, impl) {
         if (block_pressure(block, defs, &count, num_defs) > threshold) {
            high = true;
            break;
         }
      }
      ralloc_free(mem_ctx);
      if (high)
         return true;
   }
   return false;
}

bool
pco_nir_remat_loop_inputs(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_live_defs | nir_metadata_dominance |
                                 nir_metadata_block_index);
      progress |= nir_progress(remat_loop_inputs(nir, impl), impl,
                               nir_metadata_control_flow);
   }
   return progress;
}

static bool
lt_is_unary_remat_op(nir_op op)
{
   switch (op) {
   case nir_op_inot:
   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_i2f32:
   case nir_op_u2f32:
      return true;
   default:
      return false;
   }
}

static bool
lt_is_binary_remat_op(nir_op op)
{
   switch (op) {
   case nir_op_fmul:
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ishl:
   case nir_op_ushr:
      return true;
   default:
      return false;
   }
}

static bool
lt_is_free_sh_src(nir_def *def, bool has_store_preamble)
{
   if (remat_input(def))
      return true;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_preamble:
      return !has_store_preamble;
   case nir_intrinsic_get_ubo_size:
   case nir_intrinsic_get_ssbo_size:
      return nir_src_is_const(intr->src[0]);
   case nir_intrinsic_load_ubo:
      return nir_src_is_const(intr->src[0]) && nir_src_is_const(intr->src[1]);
   default:
      return false;
   }
}

static bool
lt_has_store_preamble(nir_function_impl *impl)
{
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_store_preamble ||
             op == nir_intrinsic_store_preamble_dynamic)
            return true;
      }
   }
   return false;
}

static nir_def *
lt_unwrap_free_mod(nir_def *def)
{
   for (unsigned depth = 0; depth < 4U; depth++) {
      nir_instr *instr = nir_def_instr(def);
      if (instr->type != nir_instr_type_alu)
         break;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (!remat_free(alu->op) || def->num_components != 1U)
         break;
      def = alu->src[0].src.ssa;
   }
   return def;
}

static bool
lt_src_free_or_live(nir_def *src, nir_block *high_blk,
                    bool loop_bypass, bool has_store_preamble,
                    nir_def **pin)
{
   nir_def *base = loop_bypass ? lt_unwrap_free_mod(src) : src;
   bool is_const = nir_def_instr(base)->type == nir_instr_type_load_const ||
                   nir_def_instr(base)->type == nir_instr_type_undef;
   bool is_free = is_const ||
                  (loop_bypass && lt_is_free_sh_src(base, has_store_preamble));
   if (is_free) {
      *pin = NULL;
      return true;
   }
   if (base->num_components != 1U)
      return false;
   if (!u_sparse_bitset_test(&high_blk->live_in, base->index) ||
       !u_sparse_bitset_test(&high_blk->live_out, base->index))
      return false;
   *pin = base;
   return true;
}

static nir_def *
lt_clone_free_chain(nir_shader *nir, nir_def *def, nir_instr *before,
                    unsigned depth)
{
   if (depth >= 4U)
      return def;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return def;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (!remat_free(alu->op) || def->num_components != 1U)
      return def;
   nir_def *inner =
      lt_clone_free_chain(nir, alu->src[0].src.ssa, before, depth + 1U);
   nir_instr *clone = nir_instr_clone(nir, instr);
   nir_instr_insert_before(before, clone);
   nir_alu_instr *calu = nir_instr_as_alu(clone);
   if (inner != alu->src[0].src.ssa)
      nir_src_rewrite(&calu->src[0].src, inner);
   return nir_instr_def(clone);
}

static bool
lt_binary_candidate(nir_def *def, nir_block *high_blk,
                    bool loop_bypass, bool has_store_preamble,
                    nir_def **pin0, nir_def **pin1)
{
   if (def->num_components != 1U)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (!lt_is_binary_remat_op(alu->op))
      return false;

   nir_def *s0 = alu->src[0].src.ssa;
   nir_def *s1 = alu->src[1].src.ssa;
   if (!lt_src_free_or_live(s0, high_blk, loop_bypass, has_store_preamble, pin0) ||
       !lt_src_free_or_live(s1, high_blk, loop_bypass, has_store_preamble, pin1))
      return false;
   return true;
}

static bool
lt_unary_candidate(nir_def *def, nir_block *high_blk,
                   bool loop_bypass, bool has_store_preamble,
                   nir_def **pin0)
{
   if (def->num_components != 1U)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (!lt_is_unary_remat_op(alu->op))
      return false;
   nir_def *src = alu->src[0].src.ssa;
   if (nir_def_instr(src)->type == nir_instr_type_load_const ||
       nir_def_instr(src)->type == nir_instr_type_undef)
      return false;
   if (alu->op == nir_op_inot &&
       nir_def_instr(src)->type == nir_instr_type_alu &&
       nir_instr_as_alu(nir_def_instr(src))->op == nir_op_inot)
      return false;
   if (!lt_src_free_or_live(src, high_blk, loop_bypass, has_store_preamble, pin0))
      return false;
   return true;
}

static bool
lt_def_used_in_block(nir_def *def, nir_block *block)
{
   nir_foreach_use_including_if (use, def) {
      if (nir_src_get_block(use) == block)
         return true;
   }
   return false;
}

static bool
lt_has_discard(nir_shader *nir, nir_function_impl *impl)
{
   if (nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.fs.uses_discard)
      return true;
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

static bool
lt_is_fs_bary_pixel(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   return nir_instr_as_intrinsic(instr)->intrinsic ==
          nir_intrinsic_load_barycentric_pixel;
}

static bool
lt_is_fs_pure_input(nir_shader *nir, nir_def *def, bool has_discard,
                    bool *uses_savmsk)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT || has_discard)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_input &&
       nir_src_is_const(intr->src[0]))
      return true;
   if (intr->intrinsic == nir_intrinsic_load_barycentric_pixel)
      return true;
   if (intr->intrinsic == nir_intrinsic_load_interpolated_input &&
       lt_is_fs_bary_pixel(intr->src[0].ssa) &&
       nir_src_is_const(intr->src[1]))
      return true;
   if (intr->intrinsic == nir_intrinsic_load_fs_meta_pco)
      return true;
   if (intr->intrinsic == nir_intrinsic_load_savmsk_vm_pco) {
      *uses_savmsk = true;
      return true;
   }
   return false;
}

static bool
lt_is_chain_alu_op(nir_op op)
{
   if (lt_is_unary_remat_op(op) || lt_is_binary_remat_op(op))
      return true;
   switch (op) {
   case nir_op_mov:
   case nir_op_ffma:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fsat:
   case nir_op_flrp:
   case nir_op_bcsel:
   case nir_op_fcsel:
   case nir_op_fcsel_gt:
   case nir_op_fcsel_ge:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_f2f32:
   case nir_op_f2i32:
   case nir_op_f2u32:
   case nir_op_i2i32:
   case nir_op_u2u32:
   case nir_op_i2i16:
   case nir_op_u2u16:
   case nir_op_b2f32:
   case nir_op_b2i32:
   case nir_op_b2b32:
   case nir_op_b2b1:
   case nir_op_i2i1:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_imul:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_ixor:
   case nir_op_ishr:
   case nir_op_extract_u8:
   case nir_op_extract_i8:
   case nir_op_extract_u16:
   case nir_op_extract_i16:
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract:
   case nir_op_pack_half_2x16_split:
   case nir_op_pack_half_2x16_rtz_split:
   case nir_op_pack_32_2x16_split:
   case nir_op_unpack_32_2x16_split_x:
   case nir_op_unpack_32_2x16_split_y:
      return true;
   default:
      return false;
   }
}

#define LT_LOOP_BYPASS_MAX_REMAT 32U
#define LT_CHAIN_MAX_OPS 12U
/* Acyclic tree of <= 12 non-free ops with <= 4 unwrapped mods each stays well
 * under depth 64.
 */
#define LT_CHAIN_MAX_DEPTH 64U

static bool
lt_pure_chain_ok(nir_shader *nir, nir_def *def, nir_block *high_blk,
                 bool has_store_preamble, bool has_discard,
                 unsigned *ops, unsigned max_ops,
                 bool *uses_savmsk, nir_def **pins, unsigned *num_pins,
                 unsigned max_pins)
{
   nir_def *base = lt_unwrap_free_mod(def);
   nir_instr *instr = nir_def_instr(base);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef ||
       lt_is_free_sh_src(base, has_store_preamble) ||
       lt_is_fs_pure_input(nir, base, has_discard, uses_savmsk))
      return true;
   if (base->num_components != 1U)
      return false;
   if (*ops > 0U &&
       u_sparse_bitset_test(&high_blk->live_in, base->index) &&
       u_sparse_bitset_test(&high_blk->live_out, base->index)) {
      if (*num_pins >= max_pins)
         return false;
      pins[(*num_pins)++] = base;
      return true;
   }
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (!lt_is_chain_alu_op(alu->op) || *ops >= max_ops)
      return false;
   (*ops)++;
   for (unsigned k = 0; k < nir_op_infos[alu->op].num_inputs; k++) {
      if (!lt_pure_chain_ok(nir, alu->src[k].src.ssa, high_blk,
                            has_store_preamble, has_discard, ops, max_ops,
                            uses_savmsk, pins, num_pins, max_pins))
         return false;
   }
   return true;
}

static nir_def *
lt_clone_pure_chain(nir_shader *nir, nir_def *def, nir_block *high_blk,
                    bool has_store_preamble, bool has_discard,
                    nir_instr *before, unsigned depth);

static void
lt_clone_fs_input_srcs(nir_shader *nir, nir_instr *clone, nir_block *high_blk,
                       bool has_store_preamble, bool has_discard,
                       unsigned depth)
{
   nir_intrinsic_instr *ci = nir_instr_as_intrinsic(clone);
   if (ci->intrinsic != nir_intrinsic_load_interpolated_input)
      return;
   nir_def *bary = lt_clone_pure_chain(nir, ci->src[0].ssa, high_blk,
                                       has_store_preamble, has_discard,
                                       clone, depth + 1U);
   if (bary != ci->src[0].ssa)
      nir_src_rewrite(&ci->src[0], bary);
}

static nir_def *
lt_clone_pure_chain(nir_shader *nir, nir_def *def, nir_block *high_blk,
                    bool has_store_preamble, bool has_discard,
                    nir_instr *before, unsigned depth)
{
   if (depth > LT_CHAIN_MAX_DEPTH)
      return def;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef) {
      nir_instr *c = nir_instr_clone(nir, instr);
      nir_instr_insert_before(before, c);
      return nir_instr_def(c);
   }
   if (lt_is_free_sh_src(def, has_store_preamble))
      return def;
   bool dummy_savmsk = false;
   if (lt_is_fs_pure_input(nir, def, has_discard, &dummy_savmsk)) {
      nir_instr *c = nir_instr_clone(nir, instr);
      nir_instr_insert_before(before, c);
      lt_clone_fs_input_srcs(nir, c, high_blk, has_store_preamble, has_discard,
                             depth);
      return nir_instr_def(c);
   }
   if (u_sparse_bitset_test(&high_blk->live_in, def->index) &&
       u_sparse_bitset_test(&high_blk->live_out, def->index))
      return def;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_instr *c = nir_instr_clone(nir, instr);
   nir_instr_insert_before(before, c);
   nir_alu_instr *calu = nir_instr_as_alu(c);
   for (unsigned k = 0; k < nir_op_infos[alu->op].num_inputs; k++) {
      nir_def *ns = lt_clone_pure_chain(nir, alu->src[k].src.ssa, high_blk,
                                        has_store_preamble, has_discard,
                                        c, depth + 1U);
      if (ns != alu->src[k].src.ssa)
         nir_src_rewrite(&calu->src[k].src, ns);
   }
   return nir_instr_def(c);
}

static bool
remat_loop_bypass_impl(nir_shader *nir, nir_function_impl *impl,
                       nir_def **defs, unsigned num_defs,
                       unsigned *pressure, nir_block *high_loop_blk,
                       unsigned threshold)
{
   nir_loop *loop = outermost_loop(&high_loop_blk->cf_node);
   if (!loop)
      return false;
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *exit = nir_loop_successor_block(loop);
   if (!pre || !exit || enclosing_loop(&exit->cf_node) != NULL)
      return false;

   const bool has_store_preamble = lt_has_store_preamble(impl);
   const bool has_discard = lt_has_discard(nir, impl);
   const bool exit_top_level = exit->cf_node.parent == &impl->cf_node;
   void *mem_ctx = ralloc_context(NULL);
   BITSET_WORD *pinned = BITSET_RZALLOC(mem_ctx, num_defs);
   BITSET_WORD *removed = BITSET_RZALLOC(mem_ctx, num_defs);

   bool progress = false;
   unsigned rematted = 0U;

   /* Process the peak loop block first, then any remaining blocks in the same
    * outermost loop that exceed threshold.
    */
   for (unsigned pass = 0; pass < 2U && rematted < LT_LOOP_BYPASS_MAX_REMAT;
        pass++) {
      nir_foreach_block (blk, impl) {
         if (rematted >= LT_LOOP_BYPASS_MAX_REMAT)
            break;
         if (pass == 0U ? blk != high_loop_blk
                        : (blk == high_loop_blk ||
                           blk->index <= pre->index ||
                           blk->index >= exit->index ||
                           pressure[blk->index] <= threshold))
            continue;

         U_SPARSE_BITSET_FOREACH_SET (&blk->live_in, idx) {
            if (rematted >= LT_LOOP_BYPASS_MAX_REMAT)
               break;
            if (idx >= num_defs || !defs[idx] || BITSET_TEST(pinned, idx) ||
                BITSET_TEST(removed, idx))
               continue;
            if (!u_sparse_bitset_test(&blk->live_out, idx))
               continue;

            nir_def *def = defs[idx];
            if (nir_def_block(def)->index > pre->index)
               continue;

            nir_def *pins[16];
            unsigned num_pins = 0U;
            nir_def *pin0 = NULL, *pin1 = NULL;
            bool uses_savmsk = false;
            bool is_unary = lt_unary_candidate(def, blk, true,
                                               has_store_preamble, &pin0);
            bool is_bin = !is_unary &&
                          lt_binary_candidate(def, blk, true,
                                              has_store_preamble, &pin0, &pin1);
            bool is_chain = false;
            if (is_unary || is_bin) {
               if (pin0)
                  pins[num_pins++] = pin0;
               if (pin1)
                  pins[num_pins++] = pin1;
            } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
               unsigned cops = 0U;
               is_chain =
                  lt_pure_chain_ok(nir, def, blk, has_store_preamble,
                                   has_discard, &cops, LT_CHAIN_MAX_OPS,
                                   &uses_savmsk, pins, &num_pins,
                                   ARRAY_SIZE(pins)) &&
                  (cops > 0U ||
                   lt_is_fs_pure_input(nir, def, has_discard, &uses_savmsk));
            }
            bool is_fs_input =
               is_chain &&
               nir_def_instr(def)->type == nir_instr_type_intrinsic;
            if (!is_unary && !is_bin && !is_chain)
               continue;
            if (uses_savmsk && !exit_top_level)
               continue;

            bool pin_bad = false;
            for (unsigned i = 0; i < num_pins; i++) {
               if (pins[i]->index < num_defs &&
                   BITSET_TEST(removed, pins[i]->index)) {
                  pin_bad = true;
                  break;
               }
               /* Keep secondary-block remats from introducing a new live-through
                * register in the peak loop block.
                */
               if (blk != high_loop_blk &&
                   (!u_sparse_bitset_test(&high_loop_blk->live_in,
                                          pins[i]->index) ||
                    !u_sparse_bitset_test(&high_loop_blk->live_out,
                                          pins[i]->index))) {
                  pin_bad = true;
                  break;
               }
            }
            if (pin_bad)
               continue;

            /* Require ZERO uses inside the enclosing loop (including nested
             * loops and exit phis), at least one post-loop use, and never place
             * a clone inside any loop.
             */
            unsigned post_uses = 0U;
            nir_block *single_use_blk = NULL;
            bool safe = true;
            nir_foreach_use_including_if (use, def) {
               if (!nir_src_is_if(use) &&
                   nir_src_use_instr(use)->type == nir_instr_type_phi) {
                  safe = false;
                  break;
               }
               nir_block *use_blk = nir_src_get_block(use);
               if (use_blk->index <= pre->index)
                  continue;
               if (use_blk->index < exit->index) {
                  safe = false;
                  break;
               }
               if (enclosing_loop(&use_blk->cf_node) != NULL ||
                   !nir_block_dominates(exit, use_blk)) {
                  safe = false;
                  break;
               }
               single_use_blk = use_blk;
               post_uses++;
            }
            if (!safe || !post_uses)
               continue;

            nir_block *place_blk =
               (!uses_savmsk && post_uses == 1U &&
                pressure[single_use_blk->index] <= threshold)
                  ? single_use_blk
                  : exit;
            if (enclosing_loop(&place_blk->cf_node) != NULL ||
                pressure[place_blk->index] > threshold)
               continue;

            nir_instr *clone = nir_instr_clone(nir, nir_def_instr(def));
            nir_instr_insert(nir_after_phis(place_blk), clone);
            if (is_fs_input) {
               lt_clone_fs_input_srcs(nir, clone, blk, has_store_preamble,
                                      has_discard, 0U);
            } else {
               nir_alu_instr *calu = nir_instr_as_alu(clone);
               for (unsigned k = 0; k < nir_op_infos[calu->op].num_inputs; k++) {
                  nir_def *orig_s = calu->src[k].src.ssa;
                  nir_def *new_s = is_chain
                     ? lt_clone_pure_chain(nir, orig_s, blk, has_store_preamble,
                                           has_discard, clone, 0U)
                     : lt_clone_free_chain(nir, orig_s, clone, 0U);
                  if (new_s != orig_s)
                     nir_src_rewrite(&calu->src[k].src, new_s);
               }
            }
            nir_def *rep = nir_instr_def(clone);

            nir_foreach_use_including_if_safe (use, def) {
               nir_block *use_blk = nir_src_get_block(use);
               if (use_blk->index < exit->index)
                  continue;
               nir_src_rewrite(use, rep);
            }

            for (unsigned i = 0; i < num_pins; i++) {
               if (pins[i]->index < num_defs)
                  BITSET_SET(pinned, pins[i]->index);
            }
            BITSET_SET(removed, idx);

            progress = true;
            rematted++;
         }
      }
   }

   ralloc_free(mem_ctx);
   return progress;
}

static bool
remat_live_through_impl(nir_shader *nir, nir_function_impl *impl,
                        unsigned threshold)
{
   const unsigned num_defs = impl->ssa_alloc;
   if (!num_defs)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   nir_def **defs = rzalloc_array(mem_ctx, nir_def *, num_defs);
   struct live_count count = {
      .live = BITSET_RZALLOC(mem_ctx, num_defs),
   };
   unsigned *pressure = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block)
         nir_foreach_def(instr, record_def, defs);
   }

   nir_block *high_blk = NULL;
   unsigned max_pressure = threshold;
   nir_block *high_loop_blk = NULL;
   unsigned max_loop_pressure = threshold;
   nir_foreach_block (block, impl) {
      unsigned p = block_pressure(block, defs, &count, num_defs);
      pressure[block->index] = p;
      if (enclosing_loop(&block->cf_node) == NULL) {
         if (p > max_pressure) {
            max_pressure = p;
            high_blk = block;
         }
      } else if (p > max_loop_pressure) {
         max_loop_pressure = p;
         high_loop_blk = block;
      }
   }

   bool progress = false;
   if (high_blk) {
      /* Compute and lowered tessellation kernels run this pass outside #429's
       * strict occupancy-cliff retry gate, so restrict chain/SH/multi-block
       * expansion to graphics FS/VS where non-crossing retries are discarded.
       */
      const bool gfx_draw = nir->info.stage == MESA_SHADER_FRAGMENT ||
                            nir->info.stage == MESA_SHADER_VERTEX;
      const bool has_store_preamble =
         gfx_draw ? lt_has_store_preamble(impl) : true;
      const bool has_discard = gfx_draw ? lt_has_discard(nir, impl) : true;
      const unsigned max_pass = gfx_draw ? 2U : 1U;
      unsigned rematted = 0U;

      nir_block **copied_in = rzalloc_array(mem_ctx, nir_block *, impl->num_blocks);
      nir_def **copies = rzalloc_array(mem_ctx, nir_def *, impl->num_blocks);
      BITSET_WORD *pinned = BITSET_RZALLOC(mem_ctx, num_defs);
      BITSET_WORD *removed = BITSET_RZALLOC(mem_ctx, num_defs);
      unsigned epoch = 0U;
      unsigned *seen_epoch = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);

      /* Process the peak non-loop block first, then (for FS/VS) any remaining
       * non-loop blocks exceeding threshold.
       */
      for (unsigned pass = 0; pass < max_pass && rematted < 16U; pass++) {
         nir_foreach_block (blk, impl) {
            if (rematted >= 16U)
               break;
            if (pass == 0U ? blk != high_blk
                           : (blk == high_blk ||
                              enclosing_loop(&blk->cf_node) != NULL ||
                              pressure[blk->index] <= threshold))
               continue;

            U_SPARSE_BITSET_FOREACH_SET (&blk->live_in, idx) {
               if (rematted >= 16U)
                  break;
               if (idx >= num_defs || !defs[idx] || BITSET_TEST(pinned, idx) ||
                   BITSET_TEST(removed, idx))
                  continue;
               if (!u_sparse_bitset_test(&blk->live_out, idx))
                  continue;

               nir_def *def = defs[idx];
               if (lt_def_used_in_block(def, blk))
                  continue;

               nir_def *pins[16];
               unsigned num_pins = 0U;
               nir_def *pin0 = NULL, *pin1 = NULL;
               bool uses_savmsk = false;
               bool is_unary = lt_unary_candidate(def, blk, gfx_draw,
                                                  has_store_preamble, &pin0);
               bool is_bin = !is_unary &&
                             lt_binary_candidate(def, blk, gfx_draw,
                                                 has_store_preamble, &pin0,
                                                 &pin1);
               bool is_chain = false;
               if (is_unary || is_bin) {
                  if (pin0)
                     pins[num_pins++] = pin0;
                  if (pin1)
                     pins[num_pins++] = pin1;
               } else if (gfx_draw) {
                  unsigned cops = 0U;
                  is_chain =
                     lt_pure_chain_ok(nir, def, blk, has_store_preamble,
                                      has_discard, &cops, LT_CHAIN_MAX_OPS,
                                      &uses_savmsk, pins, &num_pins,
                                      ARRAY_SIZE(pins)) &&
                     (cops > 0U ||
                      lt_is_fs_pure_input(nir, def, has_discard, &uses_savmsk));
               }
               bool is_fs_input =
                  is_chain &&
                  nir_def_instr(def)->type == nir_instr_type_intrinsic;
               if (!is_unary && !is_bin && !is_chain)
                  continue;

               bool pin_bad = false;
               for (unsigned i = 0; i < num_pins; i++) {
                  if (pins[i]->index < num_defs &&
                      BITSET_TEST(removed, pins[i]->index)) {
                     pin_bad = true;
                     break;
                  }
                  /* Keep secondary-block remats from introducing a new
                   * live-through register in the peak non-loop block.
                   */
                  if (blk != high_blk &&
                      (!u_sparse_bitset_test(&high_blk->live_in,
                                             pins[i]->index) ||
                       !u_sparse_bitset_test(&high_blk->live_out,
                                             pins[i]->index))) {
                     pin_bad = true;
                     break;
                  }
               }
               if (pin_bad)
                  continue;

               /* Require at least one post-blk use, and reject if any such use
                * sits in a phi, inside a loop, or inside another high-pressure
                * block.
                */
               unsigned post_uses = 0U;
               bool safe = true;
               nir_foreach_use_including_if (use, def) {
                  nir_block *use_blk = nir_src_get_block(use);
                  if (use_blk->index <= blk->index)
                     continue;
                  if (!nir_src_is_if(use) &&
                      nir_src_use_instr(use)->type == nir_instr_type_phi) {
                     safe = false;
                     break;
                  }
                  if (enclosing_loop(&use_blk->cf_node) != NULL ||
                      pressure[use_blk->index] > threshold) {
                     safe = false;
                     break;
                  }
                  if (uses_savmsk && use_blk->cf_node.parent != &impl->cf_node) {
                     safe = false;
                     break;
                  }
                  post_uses++;
               }
               if (!safe || !post_uses ||
                   ((is_bin || (is_chain && !is_fs_input)) && post_uses > 4U))
                  continue;

               epoch++;
               nir_foreach_use_including_if_safe (use, def) {
                  nir_block *use_blk = nir_src_get_block(use);
                  if (use_blk->index <= blk->index)
                     continue;

                  nir_def *rep;
                  if (seen_epoch[use_blk->index] == epoch &&
                      copied_in[use_blk->index] == use_blk) {
                     rep = copies[use_blk->index];
                  } else {
                     nir_instr *clone = nir_instr_clone(nir, nir_def_instr(def));
                     nir_instr_insert(nir_after_phis(use_blk), clone);
                     if (is_fs_input) {
                        lt_clone_fs_input_srcs(nir, clone, blk,
                                               has_store_preamble, has_discard,
                                               0U);
                     } else {
                        nir_alu_instr *calu = nir_instr_as_alu(clone);
                        for (unsigned k = 0;
                             k < nir_op_infos[calu->op].num_inputs; k++) {
                           nir_def *orig_s = calu->src[k].src.ssa;
                           nir_def *new_s = is_chain
                              ? lt_clone_pure_chain(nir, orig_s, blk,
                                                    has_store_preamble,
                                                    has_discard, clone, 0U)
                              : (gfx_draw
                                    ? lt_clone_free_chain(nir, orig_s, clone, 0U)
                                    : orig_s);
                           if (new_s != orig_s)
                              nir_src_rewrite(&calu->src[k].src, new_s);
                        }
                     }
                     rep = nir_instr_def(clone);
                     seen_epoch[use_blk->index] = epoch;
                     copied_in[use_blk->index] = use_blk;
                     copies[use_blk->index] = rep;
                  }
                  nir_src_rewrite(use, rep);
               }

               for (unsigned i = 0; i < num_pins; i++) {
                  if (pins[i]->index < num_defs)
                     BITSET_SET(pinned, pins[i]->index);
               }
               BITSET_SET(removed, idx);

               progress = true;
               rematted++;
            }
         }
      }
   }

   if (high_loop_blk &&
       (nir->info.stage == MESA_SHADER_FRAGMENT ||
        nir->info.stage == MESA_SHADER_VERTEX)) {
      progress |= remat_loop_bypass_impl(nir, impl, defs, num_defs, pressure,
                                         high_loop_blk, threshold);
   }

   ralloc_free(mem_ctx);
   return progress;
}

bool
pco_nir_remat_live_through(nir_shader *nir, unsigned threshold)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_live_defs | nir_metadata_dominance |
                                 nir_metadata_block_index);
      progress |= nir_progress(remat_live_through_impl(nir, impl, threshold),
                               impl, nir_metadata_control_flow);
   }
   return progress;
}

static bool
is_sh_const_remat_op(nir_op op)
{
   switch (op) {
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_uge:
   case nir_op_ult:
   case nir_op_ige:
   case nir_op_ilt:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_inot:
      return true;
   default:
      return false;
   }
}

static bool
is_guaranteed_sh_src(nir_def *def, bool has_store_preamble)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_preamble:
      return !has_store_preamble;
   case nir_intrinsic_get_ubo_size:
   case nir_intrinsic_get_ssbo_size:
      return nir_src_is_const(intr->src[0]);
   default:
      return false;
   }
}

/* Rematerialize pure 1-op scalar ALU expressions whose operands are all
 * constants or guaranteed shared-register sources (buffer sizes / read-only
 * preamble) at their out-of-block use sites when they would otherwise stay
 * pinned across a high-pressure block. Uses zero extra TEMP pins.
 */
static bool
remat_sh_const_alu_impl(nir_shader *nir, nir_function_impl *impl)
{
   const unsigned num_defs = impl->ssa_alloc;
   if (!num_defs)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   nir_def **defs = rzalloc_array(mem_ctx, nir_def *, num_defs);
   struct live_count count = {
      .live = BITSET_RZALLOC(mem_ctx, num_defs),
   };
   bool *high_blk = rzalloc_array(mem_ctx, bool, impl->num_blocks);
   bool any_high = false;

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block)
         nir_foreach_def(instr, record_def, defs);
   }

   nir_foreach_block (block, impl) {
      if (block_pressure(block, defs, &count, num_defs) > 52U) {
         high_blk[block->index] = true;
         any_high = true;
      }
   }
   if (!any_high) {
      ralloc_free(mem_ctx);
      return false;
   }

   const bool has_store_preamble = lt_has_store_preamble(impl);
   nir_def **blk_copy = rzalloc_array(mem_ctx, nir_def *, impl->num_blocks);
   unsigned *blk_epoch = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
   unsigned *blk_idx = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
   unsigned epoch = 0U;
   bool progress = false;

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1U ||
             (alu->def.bit_size != 32U && alu->def.bit_size != 1U))
            continue;
         if (!is_sh_const_remat_op(alu->op))
            continue;

         const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
         bool has_sh = false;
         bool all_ok = true;
         for (unsigned k = 0; k < nsrc; k++) {
            nir_def *s = alu->src[k].src.ssa;
            if (!is_guaranteed_sh_src(s, has_store_preamble)) {
               all_ok = false;
               break;
            }
            nir_instr_type st = nir_def_instr(s)->type;
            if (st != nir_instr_type_load_const && st != nir_instr_type_undef)
               has_sh = true;
         }
         if (!all_ok || !has_sh)
            continue;

         bool has_phi = false;
         bool crosses_high = false;
         bool any_in_loop = false;
         unsigned n_ext_blks = 0U;
         epoch++;
         nir_foreach_use_including_if (use, &alu->def) {
            if (!nir_src_is_if(use) &&
                nir_src_use_instr(use)->type == nir_instr_type_phi) {
               has_phi = true;
               break;
            }
            nir_block *ub = nir_src_get_block(use);
            if (enclosing_loop(&ub->cf_node) != NULL) {
               any_in_loop = true;
               break;
            }
            if (ub != block && blk_epoch[ub->index] != epoch) {
               blk_epoch[ub->index] = epoch;
               n_ext_blks++;
            }
         }
         if (has_phi || any_in_loop || !n_ext_blks || n_ext_blks > 16U)
            continue;

         nir_foreach_block (hb, impl) {
            if (!high_blk[hb->index])
               continue;
            if (u_sparse_bitset_test(&hb->live_in, alu->def.index) &&
                u_sparse_bitset_test(&hb->live_out, alu->def.index)) {
               crosses_high = true;
               break;
            }
         }
         if (!crosses_high)
            continue;

         epoch++;
         nir_foreach_use_including_if_safe (use, &alu->def) {
            nir_block *ub = nir_src_get_block(use);
            if (ub == block)
               continue;
            unsigned uidx = nir_src_is_if(use) ? UINT_MAX
                                               : nir_src_use_instr(use)->index;
            nir_def *rep;
            if (blk_epoch[ub->index] == epoch) {
               rep = blk_copy[ub->index];
               if (uidx < blk_idx[ub->index]) {
                  nir_instr *ci = nir_def_instr(rep);
                  nir_instr *ui = nir_src_use_instr(use);
                  nir_instr_move(nir_before_instr(ui), ci);
                  /* Move local constant operands directly before ci as well. */
                  nir_alu_instr *calu = nir_instr_as_alu(ci);
                  for (unsigned k = 0; k < nsrc; k++) {
                     nir_instr *si = nir_def_instr(calu->src[k].src.ssa);
                     if (si->type == nir_instr_type_load_const && si->block == ub)
                        nir_instr_move(nir_before_instr(ci), si);
                  }
                  blk_idx[ub->index] = uidx;
               }
            } else {
               nir_instr *clone = nir_instr_clone(nir, instr);
               if (nir_src_is_if(use)) {
                  nir_instr_insert(nir_before_cf_node(&nir_src_use_if(use)->cf_node), clone);
               } else {
                  nir_instr_insert(nir_before_instr(nir_src_use_instr(use)), clone);
               }
               /* Rewrite any load_const operands to local constants so we don't
                * extend constant lifetimes either.
                */
               nir_alu_instr *calu = nir_instr_as_alu(clone);
               for (unsigned k = 0; k < nsrc; k++) {
                  nir_def *orig = calu->src[k].src.ssa;
                  if (nir_def_instr(orig)->type == nir_instr_type_load_const) {
                     nir_instr *cc = nir_instr_clone(nir, nir_def_instr(orig));
                     nir_instr_insert_before(clone, cc);
                     nir_src_rewrite(&calu->src[k].src, nir_instr_def(cc));
                  }
               }
               rep = nir_instr_def(clone);
               blk_epoch[ub->index] = epoch;
               blk_copy[ub->index] = rep;
               blk_idx[ub->index] = uidx;
            }
            nir_src_rewrite(use, rep);
         }
         progress = true;
      }
   }

   ralloc_free(mem_ctx);
   return progress;
}

static bool
lt_has_terminate(nir_function_impl *impl)
{
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_terminate || op == nir_intrinsic_terminate_if)
            return true;
      }
   }
   return false;
}

static bool
remat_fs_inputs_across_peak_impl(nir_shader *nir, nir_function_impl *impl)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   if (lt_has_terminate(impl))
      return false;
   /* Note: fitrp.pixel reads immutable cf* coeff regs, so non-derivative
    * rematerialization stays safe across demote (helper lanes stay alive).
    */
   const bool has_discard = false;

   const unsigned num_defs = impl->ssa_alloc;
   if (!num_defs)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   nir_def **defs = rzalloc_array(mem_ctx, nir_def *, num_defs);
   struct live_count count = {
      .live = BITSET_RZALLOC(mem_ctx, num_defs),
   };

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block)
         nir_foreach_def(instr, record_def, defs);
   }

   nir_block *peak_blk = NULL;
   unsigned max_p = 60U;
   nir_foreach_block (block, impl) {
      unsigned p = block_pressure(block, defs, &count, num_defs);
      if (enclosing_loop(&block->cf_node) == NULL && p > max_p) {
         max_p = p;
         peak_blk = block;
      }
   }
   if (!peak_blk) {
      ralloc_free(mem_ctx);
      return false;
   }

   const bool tight_fs_band = max_p <= 72U;
   bool progress = false;
   nir_def **blk_copy = rzalloc_array(mem_ctx, nir_def *, impl->num_blocks);
   unsigned *blk_epoch = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
   unsigned *blk_idx = rzalloc_array(mem_ctx, unsigned, impl->num_blocks);
   unsigned epoch = 0U;
   const bool has_store_preamble = lt_has_store_preamble(impl);

   bool *blk_has_tex = NULL;
   if (tight_fs_band) {
      /* On large DOOM/W3 CFGs, fitrp shares drc0 with texture and DMA reads;
       * require a compact CFG, skip blocks containing texture reads, and
       * require that eligible inputs can cross the next 8-temp occupancy cliff
       * (480 / ALIGN_POT(T, 8)).
       */
      if (max_p <= 48U || impl->num_blocks > 64U) {
         ralloc_free(mem_ctx);
         return false;
      }
      blk_has_tex = rzalloc_array(mem_ctx, bool, impl->num_blocks);
      nir_foreach_block (b, impl) {
         nir_foreach_instr (ins, b) {
            if (ins->type == nir_instr_type_tex) {
               blk_has_tex[b->index] = true;
               break;
            }
            if (ins->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
               nir_intrinsic_op iop = intr->intrinsic;
               if (iop == nir_intrinsic_load_ssbo ||
                   iop == nir_intrinsic_load_global ||
                   iop == nir_intrinsic_load_global_2x32 ||
                   ((iop == nir_intrinsic_load_ssbo_block_pco ||
                     iop == nir_intrinsic_load_ssbo_bounded_pco) &&
                    !nir_src_is_const(intr->src[1]))) {
                  blk_has_tex[b->index] = true;
                  break;
               }
            }
         }
      }
   }

   /* For tight_fs_band, check total eligible components against the next
    * lower 8-temp bucket ceiling before cloning anything.
    */
   unsigned remat_budget_goal = 0U;
   unsigned cur_p = max_p;
   if (tight_fs_band) {
      /* Next lower 8-temp cliff below max_p. */
      unsigned bucket_ceil = ((max_p - 1U) / 8U) * 8U;
      unsigned avail_comps = 0U;
      U_SPARSE_BITSET_FOREACH_SET (&peak_blk->live_in, idx) {
         if (idx >= num_defs || !defs[idx] ||
             !u_sparse_bitset_test(&peak_blk->live_out, idx))
            continue;
         nir_def *def = defs[idx];
         bool uses_savmsk = false;
         if (!lt_is_fs_pure_input(nir, def, has_discard, &uses_savmsk) ||
             uses_savmsk)
            continue;
         nir_instr *instr = nir_def_instr(def);
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_load_interpolated_input ||
             nir_intrinsic_io_semantics(nir_instr_as_intrinsic(instr)).location ==
                VARYING_SLOT_POS)
            continue;
         bool ok = true;
         unsigned ext_blks = 0U;
         epoch++;
         nir_foreach_use_including_if (use, def) {
            nir_block *ub = nir_src_get_block(use);
            if (ub == instr->block)
               continue;
            if (!nir_src_is_if(use)) {
               nir_instr *ui = nir_src_use_instr(use);
               if (ui->type == nir_instr_type_phi ||
                   enclosing_loop(&ui->block->cf_node) != NULL) {
                  ok = false;
                  break;
               }
               if (ui->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_op iop = nir_instr_as_intrinsic(ui)->intrinsic;
                  if (iop == nir_intrinsic_ddx || iop == nir_intrinsic_ddy ||
                      iop == nir_intrinsic_ddx_coarse || iop == nir_intrinsic_ddy_coarse ||
                      iop == nir_intrinsic_ddx_fine || iop == nir_intrinsic_ddy_fine) {
                     if (ub->index > peak_blk->index) {
                        ok = false;
                        break;
                     }
                     continue;
                  }
               }
            }
            if (blk_has_tex[ub->index]) {
               ok = false;
               break;
            }
            if (blk_epoch[ub->index] != epoch) {
               blk_epoch[ub->index] = epoch;
               ext_blks++;
            }
         }
         if (ok && ext_blks > 0U && ext_blks <= 2U)
            avail_comps += def->num_components;
      }
      if (avail_comps < max_p - bucket_ceil) {
         ralloc_free(mem_ctx);
         return false;
      }
      remat_budget_goal = bucket_ceil;
   }

   U_SPARSE_BITSET_FOREACH_SET (&peak_blk->live_in, idx) {
      if (idx >= num_defs || !defs[idx])
         continue;
      if (!u_sparse_bitset_test(&peak_blk->live_out, idx))
         continue;
      nir_def *def = defs[idx];
      bool uses_savmsk = false;
      if (!lt_is_fs_pure_input(nir, def, has_discard, &uses_savmsk) ||
          uses_savmsk)
         continue;
      nir_instr *instr = nir_def_instr(def);
      if (instr->type != nir_instr_type_intrinsic ||
          nir_instr_as_intrinsic(instr)->intrinsic !=
             nir_intrinsic_load_interpolated_input ||
          nir_intrinsic_io_semantics(nir_instr_as_intrinsic(instr)).location ==
             VARYING_SLOT_POS)
         continue;

      /* Keep early/derivative uses untouched; rematerialize only
       * non-derivative out-of-block uses after def's block so the varying
       * stops staying live across the peak block.
       */
      bool any_deriv_after = false;
      bool any_phi_or_loop = false;
      bool any_tex_blk = false;
      unsigned ext_uses = 0U;
      unsigned ext_blks = 0U;
      epoch++;
      nir_foreach_use_including_if (use, def) {
         nir_block *ub = nir_src_get_block(use);
         if (ub == instr->block)
            continue;
         if (!nir_src_is_if(use)) {
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->type == nir_instr_type_phi ||
                enclosing_loop(&ui->block->cf_node) != NULL) {
               any_phi_or_loop = true;
               break;
            }
            if (ui->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op iop = nir_instr_as_intrinsic(ui)->intrinsic;
               if (iop == nir_intrinsic_ddx || iop == nir_intrinsic_ddy ||
                   iop == nir_intrinsic_ddx_coarse || iop == nir_intrinsic_ddy_coarse ||
                   iop == nir_intrinsic_ddx_fine || iop == nir_intrinsic_ddy_fine) {
                  if (ub->index > peak_blk->index) {
                     any_deriv_after = true;
                     break;
                  }
                  continue;
               }
            }
         }
         if (tight_fs_band && blk_has_tex[ub->index])
            any_tex_blk = true;
         if (blk_epoch[ub->index] != epoch) {
            blk_epoch[ub->index] = epoch;
            ext_blks++;
         }
         ext_uses++;
      }
      if (any_phi_or_loop || any_deriv_after || !ext_uses)
         continue;
      if (tight_fs_band && (ext_blks > 2U || any_tex_blk))
         continue;
      if (tight_fs_band) {
         if (cur_p <= remat_budget_goal)
            break;
         /* Do not clone more varyings than needed to cross the cliff. */
      }

      /* Only rewrite uses in blocks strictly after the last derivative use
       * (or strictly after def's block if there are no derivative uses).
       */
      unsigned last_deriv_blk = instr->block->index;
      nir_foreach_use_including_if (use, def) {
         if (nir_src_is_if(use))
            continue;
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op iop = nir_instr_as_intrinsic(ui)->intrinsic;
            if (iop == nir_intrinsic_ddx || iop == nir_intrinsic_ddy ||
                iop == nir_intrinsic_ddx_coarse || iop == nir_intrinsic_ddy_coarse ||
                iop == nir_intrinsic_ddx_fine || iop == nir_intrinsic_ddy_fine)
               last_deriv_blk = MAX2(last_deriv_blk, ui->block->index);
         }
      }

      /* Uses at or before last_deriv_blk stay on the original def so
       * derivatives remain valid; all later uses are rematerialized.
       */
      epoch++;
      bool rewrote = false;
      nir_foreach_use_including_if_safe (use, def) {
         nir_block *ub = nir_src_get_block(use);
         if (ub->index <= last_deriv_blk)
            continue;
         unsigned uidx = nir_src_is_if(use) ? UINT_MAX
                                            : nir_src_use_instr(use)->index;
         nir_def *rep;
         if (blk_epoch[ub->index] == epoch) {
            rep = blk_copy[ub->index];
            if (uidx < blk_idx[ub->index]) {
               nir_instr *ci = nir_def_instr(rep);
               nir_instr *ui = nir_src_use_instr(use);
               nir_instr_move(nir_before_instr(ui), ci);
               nir_intrinsic_instr *cint = nir_instr_as_intrinsic(ci);
               nir_instr *bary = nir_def_instr(cint->src[0].ssa);
               if (bary->block == ub &&
                   list_is_singular(&cint->src[0].ssa->uses))
                  nir_instr_move(nir_before_instr(ci), bary);
               nir_instr *off = nir_def_instr(cint->src[1].ssa);
               if (off->type == nir_instr_type_load_const && off->block == ub &&
                   list_is_singular(&cint->src[1].ssa->uses))
                  nir_instr_move(nir_before_instr(ci), off);
               blk_idx[ub->index] = uidx;
            }
         } else {
            nir_instr *clone = nir_instr_clone(nir, instr);
            if (nir_src_is_if(use))
               nir_instr_insert(nir_before_cf_node(&nir_src_use_if(use)->cf_node), clone);
            else
               nir_instr_insert(nir_before_instr(nir_src_use_instr(use)), clone);
            lt_clone_fs_input_srcs(nir, clone, peak_blk, has_store_preamble,
                                   has_discard, 0U);
            rep = nir_instr_def(clone);
            blk_epoch[ub->index] = epoch;
            blk_copy[ub->index] = rep;
            blk_idx[ub->index] = uidx;
         }
         nir_src_rewrite(use, rep);
         rewrote = true;
      }
      progress |= rewrote;
      if (rewrote && tight_fs_band)
         cur_p -= MIN2(cur_p, def->num_components);
   }

   ralloc_free(mem_ctx);
   return progress;
}

bool
pco_nir_remat_sh_const_alu(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_live_defs | nir_metadata_dominance |
                                 nir_metadata_block_index | nir_metadata_instr_index);
      bool p1 = nir_progress(remat_sh_const_alu_impl(nir, impl),
                             impl, nir_metadata_control_flow);
      if (p1) {
         nir_metadata_require(impl, nir_metadata_live_defs | nir_metadata_dominance |
                                    nir_metadata_block_index | nir_metadata_instr_index);
      }
      bool p2 = nir_progress(remat_fs_inputs_across_peak_impl(nir, impl),
                             impl, nir_metadata_control_flow);
      progress |= p1 || p2;
   }
   return progress;
}

static unsigned
nir_def_reg_width(nir_def *def)
{
   if (!def)
      return 0U;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return 0U;
   if (def->bit_size == 1U)
      return 1U;
   return def->num_components * (def->bit_size > 32U ? 2U : 1U);
}

static bool
is_narrowing_extract_of(const nir_instr *user, const nir_def *vec,
                        nir_alu_instr **out_alu)
{
   if (user->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(user);
   if (alu->op != nir_op_mov || alu->src[0].src.ssa != vec)
      return false;
   if (alu->def.bit_size != vec->bit_size || alu->def.bit_size == 1U)
      return false;
   if (alu->def.num_components >= vec->num_components)
      return false;
   for (unsigned c = 0; c < alu->def.num_components; c++) {
      if (alu->src[0].swizzle[c] >= vec->num_components)
         return false;
   }
   if (out_alu)
      *out_alu = (nir_alu_instr *)alu;
   return true;
}

static bool
extract_movs_match(const nir_alu_instr *a, const nir_alu_instr *b)
{
   if (a->def.num_components != b->def.num_components ||
       a->def.bit_size != b->def.bit_size)
      return false;
   for (unsigned c = 0; c < a->def.num_components; c++) {
      if (a->src[0].swizzle[c] != b->src[0].swizzle[c])
         return false;
   }
   return true;
}

/* When a wide vector defined in B_def is only consumed outside B_def via
 * scalar ALU channel reads (or narrowing mov extracts) whose union of
 * referenced channels is strictly narrower than the vector width, materialize
 * one scalar extract per referenced channel right after the definition (or
 * hoist/deduplicate existing narrowing movs) so only the narrow channels
 * remain live across blocks and loops.
 */
static bool
hoist_narrow_extracts_impl(nir_shader *nir, nir_function_impl *impl)
{
   bool progress = false;
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         nir_def *v = nir_instr_def(instr);
         if (!v || v->bit_size == 1U || v->num_components < 2U ||
             v->num_components > 32U)
            continue;
         if (instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_undef)
            continue;
         const unsigned vw = nir_def_reg_width(v);
         if (vw < 2U)
            continue;

         nir_alu_instr *ext_movs[32];
         unsigned num_ext_movs = 0U;
         bool all_ext_narrow = true;
         bool has_ext_use = false;
         uint32_t lane_mask = 0U;
         const unsigned elem_w = v->bit_size > 32U ? 2U : 1U;

         nir_foreach_use_including_if (use, v) {
            if (nir_src_is_if(use)) {
               all_ext_narrow = false;
               break;
            }
            nir_instr *user = nir_src_use_instr(use);
            if (user->block == block)
               continue;

            has_ext_use = true;
            if (!nir_block_dominates(block, user->block) ||
                user->type != nir_instr_type_alu) {
               all_ext_narrow = false;
               break;
            }

            nir_alu_instr *alu = nir_instr_as_alu(user);
            nir_alu_instr *mov = NULL;
            if (is_narrowing_extract_of(user, v, &mov)) {
               if (num_ext_movs >= ARRAY_SIZE(ext_movs)) {
                  all_ext_narrow = false;
                  break;
               }
               ext_movs[num_ext_movs++] = mov;
               for (unsigned c = 0; c < mov->def.num_components; c++)
                  lane_mask |= 1U << mov->src[0].swizzle[c];
               continue;
            }

            /* Direct folded ALU swizzle: only rewrite single-component reads
             * so we don't emit extra vecN reassemblies across blocks.
             */
            bool ok = true;
            for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; s++) {
               if (alu->src[s].src.ssa != v)
                  continue;
               unsigned ncomp = nir_ssa_alu_instr_src_components(alu, s);
               if (ncomp != 1U || alu->src[s].swizzle[0] >= v->num_components) {
                  ok = false;
                  break;
               }
               lane_mask |= 1U << alu->src[s].swizzle[0];
            }
            if (!ok) {
               all_ext_narrow = false;
               break;
            }
         }

         if (!all_ext_narrow || !has_ext_use)
            continue;

         const unsigned unique_w = util_bitcount(lane_mask) * elem_w;
         if (unique_w == 0U || unique_w >= vw)
            continue;

         /* Check whether hoisting existing narrowing movs alone would still
          * stay strictly narrower than v.
          */
         nir_cursor ins = (instr->type == nir_instr_type_phi)
                             ? nir_after_phis(block)
                             : nir_after_instr(instr);

         /* Materialize one scalar extract per referenced channel right after
          * v, reusing any existing single-component mov extract when present.
          */
         nir_def *chan_defs[32] = { 0 };
         nir_alu_instr *hoisted[32];
         unsigned num_hoisted = 0U;
         unsigned hoisted_w = 0U;
         bool can_hoist = true;

         for (unsigned i = 0; i < num_ext_movs; i++) {
            nir_alu_instr *m = ext_movs[i];
            if (m->def.num_components == 1U) {
               unsigned ch = m->src[0].swizzle[0];
               if (!chan_defs[ch]) {
                  chan_defs[ch] = &m->def;
                  hoisted_w += elem_w;
               }
               continue;
            }
            bool dup = false;
            for (unsigned j = 0; j < num_hoisted; j++) {
               if (extract_movs_match(hoisted[j], m)) {
                  dup = true;
                  break;
               }
            }
            if (!dup) {
               hoisted_w += nir_def_reg_width(&m->def);
               hoisted[num_hoisted++] = m;
            }
         }

         for (unsigned ch = 0; ch < v->num_components; ch++) {
            if ((lane_mask & (1U << ch)) && !chan_defs[ch])
               hoisted_w += elem_w;
         }
         if (hoisted_w >= vw)
            can_hoist = false;
         if (!can_hoist)
            continue;

         /* First hoist/deduplicate existing narrowing movs. */
         num_hoisted = 0U;
         for (unsigned i = 0; i < num_ext_movs; i++) {
            nir_alu_instr *m = ext_movs[i];
            if (m->def.num_components == 1U) {
               unsigned ch = m->src[0].swizzle[0];
               if (chan_defs[ch] == &m->def) {
                  nir_instr_move(ins, &m->instr);
                  ins = nir_after_instr(&m->instr);
               } else {
                  nir_def_rewrite_uses(&m->def, chan_defs[ch]);
                  nir_instr_remove(&m->instr);
               }
               progress = true;
               continue;
            }
            nir_alu_instr *dup = NULL;
            for (unsigned j = 0; j < num_hoisted; j++) {
               if (extract_movs_match(hoisted[j], m)) {
                  dup = hoisted[j];
                  break;
               }
            }
            if (dup) {
               nir_def_rewrite_uses(&m->def, &dup->def);
               nir_instr_remove(&m->instr);
            } else {
               nir_instr_move(ins, &m->instr);
               ins = nir_after_instr(&m->instr);
               hoisted[num_hoisted++] = m;
            }
            progress = true;
         }

         /* Materialize scalar channel extracts for remaining folded uses. */
         b.cursor = ins;
         for (unsigned ch = 0; ch < v->num_components; ch++) {
            if ((lane_mask & (1U << ch)) && !chan_defs[ch]) {
               chan_defs[ch] = nir_channel(&b, v, ch);
               progress = true;
            }
         }

         /* Rewrite external folded single-component ALU uses. */
         nir_foreach_use_safe (use, v) {
            nir_instr *user = nir_src_use_instr(use);
            if (user->block == block || user->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(user);
            for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; s++) {
               if (&alu->src[s].src != use)
                  continue;
               if (nir_ssa_alu_instr_src_components(alu, s) == 1U) {
                  unsigned ch = alu->src[s].swizzle[0];
                  nir_def *rep = chan_defs[ch];
                  if (rep) {
                     nir_src_rewrite(&alu->src[s].src, rep);
                     alu->src[s].swizzle[0] = 0U;
                     progress = true;
                  }
               }
            }
         }
      }
   }

   return progress;
}

bool
pco_nir_hoist_narrow_extracts(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance |
                                 nir_metadata_block_index);
      progress |= nir_progress(hoist_narrow_extracts_impl(nir, impl), impl,
                               nir_metadata_control_flow);
   }
   return progress;
}

/* Strict monotone non-increasing peak-pressure bidirectional intra-block
 * scheduler. Splits each basic block into maximal segments separated by hard
 * barriers and only moves side-effect-free instructions when peak register
 * pressure never increases at any position in the segment.
 */
#define MONO_MAX_SEGMENT 4096U
#define MONO_MAX_ROUNDS 2U
#define MONO_LIVE_AFTER INT_MAX

enum mono_instr_kind {
   MONO_BARRIER = 0,
   MONO_CROSSABLE,
   MONO_MOVABLE,
};

static enum mono_instr_kind
mono_classify_instr(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_alu:
      return MONO_MOVABLE;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_input:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_per_vertex_input:
      case nir_intrinsic_load_tex_state_pco:
      case nir_intrinsic_load_tex_meta_pco:
      case nir_intrinsic_load_smp_state_pco:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_barycentric_centroid:
      case nir_intrinsic_load_barycentric_sample:
      case nir_intrinsic_load_barycentric_at_offset:
      case nir_intrinsic_load_barycentric_at_sample:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_load_point_coord:
      case nir_intrinsic_load_front_face:
      case nir_intrinsic_load_sample_id:
      case nir_intrinsic_load_sample_pos:
      case nir_intrinsic_load_sample_mask_in:
      case nir_intrinsic_load_vertex_id:
      case nir_intrinsic_load_vertex_id_zero_base:
      case nir_intrinsic_load_instance_id:
      case nir_intrinsic_load_base_vertex:
      case nir_intrinsic_load_base_instance:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_subgroup_size:
      case nir_intrinsic_get_ubo_size:
      case nir_intrinsic_get_ssbo_size:
         return MONO_CROSSABLE;
      default:
         return MONO_BARRIER;
      }
   }
   default:
      return MONO_BARRIER;
   }
}

struct mono_node {
   nir_instr *instr;
   int result_val;
   unsigned op_begin, op_end;
   unsigned dep_begin, dep_end;
   unsigned user_begin, user_end;
   bool movable;
};

struct mono_value {
   unsigned width;
   bool live_after;
   int def_pos;
   unsigned user_begin, user_end;
   int last_use;
   int prev_use;
};

struct mono_op_use {
   int other_last;
   unsigned width;
};

struct mono_move {
   int64_t delta;
   int target;
};

struct mono_sched {
   struct mono_node *nodes;
   unsigned num_nodes;
   struct mono_value *values;
   unsigned num_values;
   unsigned *op_pool;
   unsigned *dep_pool;
   unsigned *user_pool;
   unsigned *val_user_pool;
   unsigned *order;
   int *pos;
   int64_t *live_weight;
   int64_t *pressure;
   int64_t live_weight_in;
   int64_t max_pressure;
   unsigned *val_stamp;
   unsigned stamp;
   struct mono_op_use *op_uses;
   unsigned num_op_uses;
};

struct mono_collect_ctx {
   struct mono_sched *s;
   int *ssa_to_val;
   int *ssa_to_node;
   unsigned num_defs;
   unsigned cur_node;
   unsigned *ops;
   unsigned num_ops;
   unsigned cap_ops;
   unsigned *deps;
   unsigned num_deps;
   unsigned cap_deps;
};

static bool
mono_collect_src_cb(nir_src *src, void *data)
{
   struct mono_collect_ctx *c = data;
   nir_def *def = src->ssa;
   if (!def || def->index >= c->num_defs)
      return true;

   int dn = c->ssa_to_node[def->index];
   if (dn >= 0) {
      bool dup = false;
      for (unsigned i = 0; i < c->num_deps; i++) {
         if (c->deps[i] == (unsigned)dn) {
            dup = true;
            break;
         }
      }
      if (!dup && c->num_deps < c->cap_deps)
         c->deps[c->num_deps++] = (unsigned)dn;
   }

   int v = c->ssa_to_val[def->index];
   if (v >= 0) {
      bool dup = false;
      for (unsigned i = 0; i < c->num_ops; i++) {
         if (c->ops[i] == (unsigned)v) {
            dup = true;
            break;
         }
      }
      if (!dup && c->num_ops < c->cap_ops)
         c->ops[c->num_ops++] = (unsigned)v;
   }
   return true;
}

static bool
mono_mark_live_after_cb(nir_src *src, void *data)
{
   BITSET_WORD *live_after = data;
   if (src->ssa)
      BITSET_SET(live_after, src->ssa->index);
   return true;
}

static void
mono_recompute_uses(struct mono_sched *s, struct mono_value *v)
{
   v->last_use = -1;
   v->prev_use = -1;
   for (unsigned i = v->user_begin; i < v->user_end; i++) {
      int p = s->pos[s->val_user_pool[i]];
      if (p > v->last_use) {
         v->prev_use = v->last_use;
         v->last_use = p;
      } else if (p > v->prev_use) {
         v->prev_use = p;
      }
   }
}

static int
mono_other_last_use(const struct mono_sched *s, unsigned vidx, int p)
{
   const struct mono_value *v = &s->values[vidx];
   if (v->live_after)
      return MONO_LIVE_AFTER;
   return v->last_use == p ? v->prev_use : v->last_use;
}

static void
mono_collect_op_uses(struct mono_sched *s, unsigned k)
{
   const struct mono_node *node = &s->nodes[k];
   const int p = s->pos[k];
   s->num_op_uses = 0U;
   for (unsigned i = node->op_begin; i < node->op_end; i++) {
      unsigned vidx = s->op_pool[i];
      int u = mono_other_last_use(s, vidx, p);
      if (u != MONO_LIVE_AFTER) {
         s->op_uses[s->num_op_uses].other_last = u;
         s->op_uses[s->num_op_uses].width = s->values[vidx].width;
         s->num_op_uses++;
      }
   }
}

static int64_t
mono_sink_delta_at(const struct mono_sched *s, int64_t rw, int j)
{
   int64_t d = -rw;
   for (unsigned i = 0; i < s->num_op_uses; i++) {
      if (s->op_uses[i].other_last <= j)
         d += (int64_t)s->op_uses[i].width;
   }
   return d;
}

static int64_t
mono_hoist_delta_at(const struct mono_sched *s, int64_t rw, int j)
{
   int64_t d = rw;
   for (unsigned i = 0; i < s->num_op_uses; i++) {
      if (s->op_uses[i].other_last <= j)
         d -= (int64_t)s->op_uses[i].width;
   }
   return d;
}

static void
mono_try_sink_target(struct mono_sched *s, int p, int last_target,
                     int64_t rw, int t, struct mono_move *best)
{
   if (t <= p || t > last_target)
      return;
   const int64_t new_p = s->live_weight[t];
   if (new_p > s->max_pressure)
      return;
   int64_t delta = -(int64_t)(t - p) * rw;
   for (unsigned i = 0; i < s->num_op_uses; i++) {
      int first = MAX2(p + 1, s->op_uses[i].other_last);
      if (first <= t)
         delta += (int64_t)(t - first + 1) * (int64_t)s->op_uses[i].width;
   }
   delta += new_p - s->pressure[p];
   if (delta > 0 || (best->target >= 0 && delta >= best->delta))
      return;
   if (mono_sink_delta_at(s, rw, t) > 0) {
      for (int j = p + 1; j <= t; j++) {
         if (s->pressure[j] + mono_sink_delta_at(s, rw, j) > s->max_pressure)
            return;
      }
   }
   best->delta = delta;
   best->target = t;
}

static struct mono_move
mono_eval_sink(struct mono_sched *s, unsigned k)
{
   struct mono_move best = { .delta = 0, .target = -1 };
   const struct mono_node *node = &s->nodes[k];
   const int p = s->pos[k];
   const int64_t rw =
      node->result_val >= 0 ? (int64_t)s->values[node->result_val].width : 0;

   int last_target = (int)s->num_nodes - 1;
   for (unsigned i = node->user_begin; i < node->user_end; i++)
      last_target = MIN2(last_target, s->pos[s->user_pool[i]] - 1);
   if (last_target <= p)
      return best;

   mono_collect_op_uses(s, k);
   mono_try_sink_target(s, p, last_target, rw, last_target, &best);
   for (unsigned i = 0; i < s->num_op_uses; i++)
      mono_try_sink_target(s, p, last_target, rw,
                           s->op_uses[i].other_last - 1, &best);
   return best;
}

static void
mono_try_hoist_target(struct mono_sched *s, int p, int first_target,
                      int64_t rw, int t, struct mono_move *best)
{
   if (t < first_target || t >= p)
      return;
   int64_t new_p = (t == 0 ? s->live_weight_in : s->live_weight[t - 1]) + rw;
   int64_t delta = (int64_t)(p - t) * rw;
   for (unsigned i = 0; i < s->num_op_uses; i++) {
      int first = MAX2(t, s->op_uses[i].other_last);
      if (first < p)
         delta -= (int64_t)(p - first) * (int64_t)s->op_uses[i].width;
      if (s->op_uses[i].other_last < t)
         new_p -= (int64_t)s->op_uses[i].width;
   }
   if (new_p > s->max_pressure)
      return;
   delta += new_p - s->pressure[p];
   if (delta >= 0 || (best->target >= 0 && delta >= best->delta))
      return;
   if (mono_hoist_delta_at(s, rw, t) > 0) {
      for (int j = t; j < p; j++) {
         if (s->pressure[j] + mono_hoist_delta_at(s, rw, j) > s->max_pressure)
            return;
      }
   }
   best->delta = delta;
   best->target = t;
}

static struct mono_move
mono_eval_hoist(struct mono_sched *s, unsigned k)
{
   struct mono_move best = { .delta = 0, .target = -1 };
   const struct mono_node *node = &s->nodes[k];
   const int p = s->pos[k];
   const int64_t rw =
      node->result_val >= 0 ? (int64_t)s->values[node->result_val].width : 0;

   int first_target = 0;
   for (unsigned i = node->dep_begin; i < node->dep_end; i++)
      first_target = MAX2(first_target, s->pos[s->dep_pool[i]] + 1);
   if (first_target >= p)
      return best;

   mono_collect_op_uses(s, k);
   mono_try_hoist_target(s, p, first_target, rw, first_target, &best);
   for (unsigned i = 0; i < s->num_op_uses; i++)
      mono_try_hoist_target(s, p, first_target, rw,
                            s->op_uses[i].other_last, &best);
   return best;
}

static void
mono_shift_positions(struct mono_sched *s, int first, int last, int shift,
                     unsigned moved)
{
   s->stamp++;
   const int old_first = first - shift;
   const int old_last = last - shift;
   for (int q = first; q <= last; q++) {
      const struct mono_node *node = &s->nodes[s->order[q]];
      if (node->result_val >= 0)
         s->values[node->result_val].def_pos += shift;
      for (unsigned i = node->op_begin; i < node->op_end; i++) {
         unsigned vidx = s->op_pool[i];
         if (s->val_stamp[vidx] == s->stamp)
            continue;
         s->val_stamp[vidx] = s->stamp;
         struct mono_value *v = &s->values[vidx];
         if (v->last_use >= old_first && v->last_use <= old_last)
            v->last_use += shift;
         if (v->prev_use >= old_first && v->prev_use <= old_last)
            v->prev_use += shift;
      }
   }
   const struct mono_node *m = &s->nodes[moved];
   if (m->result_val >= 0)
      s->values[m->result_val].def_pos = s->pos[moved];
   for (unsigned i = m->op_begin; i < m->op_end; i++)
      mono_recompute_uses(s, &s->values[s->op_pool[i]]);
}

static void
mono_apply_sink(struct mono_sched *s, unsigned k, int target)
{
   const struct mono_node *node = &s->nodes[k];
   const int p = s->pos[k];
   const int64_t rw =
      node->result_val >= 0 ? (int64_t)s->values[node->result_val].width : 0;
   mono_collect_op_uses(s, k);
   for (int j = p + 1; j <= target; j++) {
      int64_t d = mono_sink_delta_at(s, rw, j);
      s->live_weight[j - 1] = s->live_weight[j] + d;
      s->pressure[j - 1] = s->pressure[j] + d;
      s->order[j - 1] = s->order[j];
      s->pos[s->order[j - 1]] = j - 1;
   }
   s->pressure[target] = s->live_weight[target];
   s->order[target] = k;
   s->pos[k] = target;
   mono_shift_positions(s, p, target - 1, -1, k);
}

static void
mono_apply_hoist(struct mono_sched *s, unsigned k, int target)
{
   const struct mono_node *node = &s->nodes[k];
   const int p = s->pos[k];
   const int64_t rw =
      node->result_val >= 0 ? (int64_t)s->values[node->result_val].width : 0;
   mono_collect_op_uses(s, k);
   int64_t new_w =
      (target == 0 ? s->live_weight_in : s->live_weight[target - 1]) + rw;
   for (unsigned i = 0; i < s->num_op_uses; i++) {
      if (s->op_uses[i].other_last < target)
         new_w -= (int64_t)s->op_uses[i].width;
   }
   for (int j = p - 1; j >= target; j--) {
      int64_t d = mono_hoist_delta_at(s, rw, j);
      s->live_weight[j + 1] = s->live_weight[j] + d;
      s->pressure[j + 1] = s->pressure[j] + d;
      s->order[j + 1] = s->order[j];
      s->pos[s->order[j + 1]] = j + 1;
   }
   s->live_weight[target] = new_w;
   s->pressure[target] = new_w;
   s->order[target] = k;
   s->pos[k] = target;
   mono_shift_positions(s, target + 1, p, 1, k);
}

struct mono_ext_ctx {
   void *seg_ctx;
   struct mono_sched *s;
   int *ssa_to_node;
   int *ssa_to_val;
   unsigned num_defs;
   BITSET_WORD *live_after;
   unsigned *val_cap;
   int **touched_ssa;
   unsigned *num_touched;
   unsigned *touched_cap;
};

static bool
mono_collect_ext_val_cb(nir_src *src, void *data)
{
   struct mono_ext_ctx *c = data;
   nir_def *def = src->ssa;
   if (!def || def->index >= c->num_defs)
      return true;
   if (c->ssa_to_val[def->index] >= 0 || c->ssa_to_node[def->index] >= 0)
      return true;
   unsigned w = nir_def_reg_width(def);
   if (w == 0U)
      return true;
   if (c->s->num_values >= *c->val_cap) {
      *c->val_cap *= 2U;
      c->s->values = reralloc(c->seg_ctx, c->s->values, struct mono_value,
                              *c->val_cap);
   }
   unsigned vidx = c->s->num_values++;
   c->s->values[vidx].width = w;
   c->s->values[vidx].live_after = BITSET_TEST(c->live_after, def->index);
   c->s->values[vidx].def_pos = -1;
   c->ssa_to_val[def->index] = (int)vidx;
   if (*c->num_touched >= *c->touched_cap) {
      *c->touched_cap *= 2U;
      *c->touched_ssa = reralloc(c->seg_ctx, *c->touched_ssa, int,
                                 *c->touched_cap);
   }
   (*c->touched_ssa)[(*c->num_touched)++] = (int)def->index;
   return true;
}

static bool
mono_schedule_segment(nir_block *block, nir_instr **seg, unsigned n,
                      nir_instr *after_seg, unsigned num_defs,
                      int *ssa_to_node, int *ssa_to_val,
                      BITSET_WORD *live_after, void *mem_ctx)
{
   if (n < 2U || n > MONO_MAX_SEGMENT)
      return false;

   /* Mark values live after the segment. */
   memset(live_after, 0, BITSET_BYTES(num_defs));
   U_SPARSE_BITSET_FOREACH_SET (&block->live_out, idx)
      BITSET_SET(live_after, idx);
   nir_if *nif = nir_block_get_following_if(block);
   if (nif && nif->condition.ssa)
      BITSET_SET(live_after, nif->condition.ssa->index);
   for (nir_instr *it = after_seg; it; it = nir_instr_next(it))
      nir_foreach_src(it, mono_mark_live_after_cb, live_after);

   void *seg_ctx = ralloc_context(mem_ctx);
   struct mono_sched s = { 0 };
   s.num_nodes = n;
   s.nodes = rzalloc_array(seg_ctx, struct mono_node, n);

   /* First pass: register node indices and nonzero-width values defined in
    * or entering the segment.
    */
   unsigned val_cap = n * 2U + 16U;
   unsigned touched_cap = val_cap + n;
   s.values = rzalloc_array(seg_ctx, struct mono_value, val_cap);
   int *touched_ssa = ralloc_array(seg_ctx, int, touched_cap);
   unsigned num_touched = 0U;

   for (unsigned i = 0; i < n; i++) {
      s.nodes[i].instr = seg[i];
      s.nodes[i].movable = mono_classify_instr(seg[i]) == MONO_MOVABLE;
      s.nodes[i].result_val = -1;
      nir_def *d = nir_instr_def(seg[i]);
      if (!d || d->index >= num_defs)
         continue;
      ssa_to_node[d->index] = (int)i;
      touched_ssa[num_touched++] = (int)d->index;
      unsigned w = nir_def_reg_width(d);
      if (w > 0U) {
         if (s.num_values >= val_cap) {
            val_cap *= 2U;
            s.values = reralloc(seg_ctx, s.values, struct mono_value, val_cap);
         }
         unsigned vidx = s.num_values++;
         s.values[vidx].width = w;
         s.values[vidx].live_after = BITSET_TEST(live_after, d->index);
         s.values[vidx].def_pos = (int)i;
         ssa_to_val[d->index] = (int)vidx;
         s.nodes[i].result_val = (int)vidx;
      }
   }

   /* Collect external nonzero-width operands. */
   struct mono_ext_ctx ext_ctx = {
      .seg_ctx = seg_ctx,
      .s = &s,
      .ssa_to_node = ssa_to_node,
      .ssa_to_val = ssa_to_val,
      .num_defs = num_defs,
      .live_after = live_after,
      .val_cap = &val_cap,
      .touched_ssa = &touched_ssa,
      .num_touched = &num_touched,
      .touched_cap = &touched_cap,
   };
   for (unsigned i = 0; i < n; i++)
      nir_foreach_src(seg[i], mono_collect_ext_val_cb, &ext_ctx);

   /* Build per-node operand/dep pools. */
   unsigned op_cap = n * 4U + 32U;
   unsigned dep_cap = n * 4U + 32U;
   s.op_pool = ralloc_array(seg_ctx, unsigned, op_cap);
   s.dep_pool = ralloc_array(seg_ctx, unsigned, dep_cap);
   unsigned op_total = 0U, dep_total = 0U;
   unsigned max_node_ops = 0U;
   unsigned tmp_ops[128], tmp_deps[128];

   for (unsigned i = 0; i < n; i++) {
      struct mono_collect_ctx col = {
         .s = &s,
         .ssa_to_val = ssa_to_val,
         .ssa_to_node = ssa_to_node,
         .num_defs = num_defs,
         .cur_node = i,
         .ops = tmp_ops,
         .cap_ops = ARRAY_SIZE(tmp_ops),
         .deps = tmp_deps,
         .cap_deps = ARRAY_SIZE(tmp_deps),
      };
      nir_foreach_src(seg[i], mono_collect_src_cb, &col);
      if (op_total + col.num_ops > op_cap) {
         op_cap = (op_total + col.num_ops) * 2U;
         s.op_pool = reralloc(seg_ctx, s.op_pool, unsigned, op_cap);
      }
      if (dep_total + col.num_deps > dep_cap) {
         dep_cap = (dep_total + col.num_deps) * 2U;
         s.dep_pool = reralloc(seg_ctx, s.dep_pool, unsigned, dep_cap);
      }
      s.nodes[i].op_begin = op_total;
      memcpy(&s.op_pool[op_total], tmp_ops, col.num_ops * sizeof(unsigned));
      op_total += col.num_ops;
      s.nodes[i].op_end = op_total;
      if (col.num_ops > max_node_ops)
         max_node_ops = col.num_ops;

      s.nodes[i].dep_begin = dep_total;
      memcpy(&s.dep_pool[dep_total], tmp_deps, col.num_deps * sizeof(unsigned));
      dep_total += col.num_deps;
      s.nodes[i].dep_end = dep_total;
   }

   /* Invert deps -> node users, and ops -> value users. */
   unsigned *user_cnt = rzalloc_array(seg_ctx, unsigned, n);
   for (unsigned i = 0; i < dep_total; i++)
      user_cnt[s.dep_pool[i]]++;
   unsigned u_off = 0U;
   for (unsigned i = 0; i < n; i++) {
      s.nodes[i].user_begin = u_off;
      s.nodes[i].user_end = u_off;
      u_off += user_cnt[i];
   }
   s.user_pool = ralloc_array(seg_ctx, unsigned, dep_total + 1U);
   for (unsigned i = 0; i < n; i++) {
      for (unsigned e = s.nodes[i].dep_begin; e < s.nodes[i].dep_end; e++) {
         unsigned d = s.dep_pool[e];
         s.user_pool[s.nodes[d].user_end++] = i;
      }
   }

   unsigned *vu_cnt = rzalloc_array(seg_ctx, unsigned, s.num_values + 1U);
   for (unsigned i = 0; i < op_total; i++)
      vu_cnt[s.op_pool[i]]++;
   unsigned vu_off = 0U;
   for (unsigned v = 0; v < s.num_values; v++) {
      s.values[v].user_begin = vu_off;
      s.values[v].user_end = vu_off;
      vu_off += vu_cnt[v];
   }
   s.val_user_pool = ralloc_array(seg_ctx, unsigned, op_total + 1U);
   for (unsigned i = 0; i < n; i++) {
      for (unsigned e = s.nodes[i].op_begin; e < s.nodes[i].op_end; e++) {
         unsigned v = s.op_pool[e];
         s.val_user_pool[s.values[v].user_end++] = i;
      }
   }

   /* Initialize order, positions, use positions, and pressure profile. */
   s.order = ralloc_array(seg_ctx, unsigned, n);
   s.pos = ralloc_array(seg_ctx, int, n);
   s.live_weight = rzalloc_array(seg_ctx, int64_t, n);
   s.pressure = rzalloc_array(seg_ctx, int64_t, n);
   s.val_stamp = rzalloc_array(seg_ctx, unsigned, s.num_values + 1U);
   s.op_uses = ralloc_array(seg_ctx, struct mono_op_use, max_node_ops + 1U);

   for (unsigned i = 0; i < n; i++) {
      s.order[i] = i;
      s.pos[i] = (int)i;
   }
   for (unsigned v = 0; v < s.num_values; v++)
      mono_recompute_uses(&s, &s.values[v]);

   bool *live = rzalloc_array(seg_ctx, bool, s.num_values + 1U);
   int64_t weight = 0;
   for (unsigned v = 0; v < s.num_values; v++) {
      if (s.values[v].live_after) {
         live[v] = true;
         weight += (int64_t)s.values[v].width;
      }
   }
   s.max_pressure = weight;
   for (int p = (int)n - 1; p >= 0; p--) {
      const struct mono_node *node = &s.nodes[s.order[p]];
      s.live_weight[p] = weight;
      s.pressure[p] = weight;
      if (node->result_val >= 0) {
         unsigned rv = (unsigned)node->result_val;
         if (live[rv]) {
            live[rv] = false;
            weight -= (int64_t)s.values[rv].width;
         } else {
            s.pressure[p] += (int64_t)s.values[rv].width;
         }
      }
      if (s.pressure[p] > s.max_pressure)
         s.max_pressure = s.pressure[p];
      for (unsigned e = node->op_begin; e < node->op_end; e++) {
         unsigned ov = s.op_pool[e];
         if (!live[ov]) {
            live[ov] = true;
            weight += (int64_t)s.values[ov].width;
         }
      }
   }
   s.live_weight_in = weight;
   if (weight > s.max_pressure)
      s.max_pressure = weight;

   bool changed = false;
   for (unsigned round = 0U; round < MONO_MAX_ROUNDS; round++) {
      bool round_changed = false;
      for (unsigned i = 0; i < n; i++) {
         const unsigned k = (round % 2U == 0U) ? n - 1U - i : i;
         const struct mono_node *node = &s.nodes[k];
         if (!node->movable)
            continue;
         bool res_live =
            node->result_val >= 0
               ? (s.values[node->result_val].live_after ||
                  s.values[node->result_val].user_begin !=
                     s.values[node->result_val].user_end)
               : (node->user_begin != node->user_end);
         if (!res_live)
            continue;

         struct mono_move sink = mono_eval_sink(&s, k);
         struct mono_move hoist = mono_eval_hoist(&s, k);
         if (sink.target >= 0 &&
             (hoist.target < 0 || sink.delta <= hoist.delta)) {
            mono_apply_sink(&s, k, sink.target);
            round_changed = true;
         } else if (hoist.target >= 0) {
            mono_apply_hoist(&s, k, hoist.target);
            round_changed = true;
         }
      }
      if (!round_changed)
         break;
      changed = true;
   }

   /* Sink zero-width movable defs right before their first user without
    * extending any nonzero-width operand lifetime.
    */
   for (int q = (int)n - 1; q >= 0; q--) {
      const unsigned k = s.order[q];
      const struct mono_node *node = &s.nodes[k];
      if (!node->movable || node->user_begin == node->user_end ||
          (node->result_val >= 0 && s.values[node->result_val].width != 0U))
         continue;
      int target = (int)n - 1;
      for (unsigned i = node->user_begin; i < node->user_end; i++)
         target = MIN2(target, s.pos[s.user_pool[i]] - 1);
      for (unsigned i = node->op_begin; i < node->op_end; i++) {
         int u = mono_other_last_use(&s, s.op_pool[i], q);
         if (u != MONO_LIVE_AFTER)
            target = MIN2(target, u);
      }
      if (target <= q)
         continue;
      for (int j = q + 1; j <= target; j++) {
         s.order[j - 1] = s.order[j];
         s.pos[s.order[j - 1]] = j - 1;
      }
      s.order[target] = k;
      s.pos[k] = target;
      s.stamp++;
      for (int j = q; j < target; j++) {
         const struct mono_node *sn = &s.nodes[s.order[j]];
         for (unsigned i = sn->op_begin; i < sn->op_end; i++) {
            unsigned vidx = s.op_pool[i];
            if (s.val_stamp[vidx] == s.stamp)
               continue;
            s.val_stamp[vidx] = s.stamp;
            mono_recompute_uses(&s, &s.values[vidx]);
         }
      }
      for (unsigned i = node->op_begin; i < node->op_end; i++)
         mono_recompute_uses(&s, &s.values[s.op_pool[i]]);
      changed = true;
   }

   /* Clear mapping tables for next segment. */
   for (unsigned i = 0; i < num_touched; i++) {
      ssa_to_node[touched_ssa[i]] = -1;
      ssa_to_val[touched_ssa[i]] = -1;
   }

   if (changed) {
      bool reordered = false;
      for (unsigned i = 0; i < n; i++) {
         if (s.order[i] != i) {
            reordered = true;
            break;
         }
      }
      changed = reordered;
   }

   if (changed) {
      nir_cursor cur_pos = after_seg ? nir_before_instr(after_seg)
                                     : nir_after_block_before_jump(block);
      for (unsigned i = 0; i < n; i++)
         nir_instr_move(cur_pos, s.nodes[s.order[i]].instr);
   }

   ralloc_free(seg_ctx);
   return changed;
}

static bool
schedule_pressure_monotone_impl(nir_function_impl *impl)
{
   const unsigned num_defs = impl->ssa_alloc;
   if (!num_defs)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   int *ssa_to_node = ralloc_array(mem_ctx, int, num_defs);
   int *ssa_to_val = ralloc_array(mem_ctx, int, num_defs);
   BITSET_WORD *live_after = BITSET_RZALLOC(mem_ctx, num_defs);
   for (unsigned i = 0; i < num_defs; i++) {
      ssa_to_node[i] = -1;
      ssa_to_val[i] = -1;
   }

   bool progress = false;
   nir_instr **seg = ralloc_array(mem_ctx, nir_instr *, MONO_MAX_SEGMENT);

   nir_foreach_block (block, impl) {
      unsigned n = 0U;
      nir_foreach_instr_safe (instr, block) {
         if (instr->type == nir_instr_type_phi)
            continue;
         enum mono_instr_kind kind = mono_classify_instr(instr);
         if (kind != MONO_BARRIER && n < MONO_MAX_SEGMENT) {
            seg[n++] = instr;
         } else {
            if (n >= 2U)
               progress |= mono_schedule_segment(block, seg, n, instr, num_defs,
                                                 ssa_to_node, ssa_to_val,
                                                 live_after, mem_ctx);
            n = 0U;
            if (kind != MONO_BARRIER && n < MONO_MAX_SEGMENT)
               seg[n++] = instr;
         }
      }
      if (n >= 2U)
         progress |= mono_schedule_segment(block, seg, n, NULL, num_defs,
                                           ssa_to_node, ssa_to_val,
                                           live_after, mem_ctx);
   }

   ralloc_free(mem_ctx);
   return progress;
}

bool
pco_nir_schedule_pressure_monotone(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_metadata_require(impl, nir_metadata_live_defs |
                                 nir_metadata_block_index);
      progress |= nir_progress(schedule_pressure_monotone_impl(impl), impl,
                               nir_metadata_control_flow);
   }
   return progress;
}
