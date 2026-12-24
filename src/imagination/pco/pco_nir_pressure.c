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

/* Volcanic keeps every slot of a workgroup with barriers resident, so the TEMP
 * peak limits how many workgroups run at once. When that peak is inside a loop,
 * don't carry a value around it that a few instructions can recompute from
 * others that are carried anyway.
 */
#define REMAT_MIN_PEAK 64U
#define REMAT_MAX_OPS 3U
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
   return intr->intrinsic == nir_intrinsic_load_ssbo_bounded_pco &&
          nir_src_is_const(intr->src[0]) && nir_src_is_const(intr->src[1]);
}

/* Number of instructions that recompute a value from those carried around the
 * loop, or REMAT_NONE.
 */
static unsigned
remat_ops(const struct loop_remat *r, nir_def *def, bool root)
{
   if (remat_input(def))
      return 0U;
   if (!root && !BITSET_TEST(r->removed, def->index) &&
       u_sparse_bitset_test(&r->header->live_in, def->index))
      return 0U;
   if (!remat_alu(def))
      return REMAT_NONE;

   nir_alu_instr *alu = nir_def_as_alu(def);
   unsigned ops = !remat_free(alu->op);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      if (ops > REMAT_MAX_OPS)
         return REMAT_NONE;
      const unsigned src_ops = remat_ops(r, alu->src[i].src.ssa, false);
      if (src_ops == REMAT_NONE)
         return REMAT_NONE;
      ops += src_ops;
   }
   return ops <= REMAT_MAX_OPS ? ops : REMAT_NONE;
}

static bool
in_loop(const struct loop_remat *r, const nir_block *block)
{
   return block->index > r->pre->index && block->index < r->exit->index;
}

/* Number of blocks in the loop that need the value, or REMAT_NONE if one of its
 * uses can't be served by a copy in the same block or after the loop.
 */
static unsigned
remat_blocks(const struct loop_remat *r, nir_def *def)
{
   const nir_block *last = NULL;
   unsigned blocks = 0;

   nir_foreach_use_including_if (use, def) {
      nir_block *block = nir_src_get_block(use);
      if (block->index <= r->pre->index)
         continue;
      if (!in_loop(r, block)) {
         if (!nir_block_dominates(r->exit, block))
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

static nir_loop *
enclosing_loop(nir_cf_node *node)
{
   do {
      node = node->parent;
   } while (node && node->type != nir_cf_node_loop);
   return node ? nir_cf_node_as_loop(node) : NULL;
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

static bool
live_count_def(nir_def *def, void *data)
{
   struct live_count *c = data;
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
   if (!remat_input(src->ssa) && !BITSET_TEST(c->live, src->ssa->index)) {
      BITSET_SET(c->live, src->ssa->index);
      c->count += src->ssa->num_components;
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
try_remove(struct loop_remat *r, nir_def **defs, nir_def *def)
{
   BITSET_SET(r->removed, def->index);
   unsigned i;
   BITSET_FOREACH_SET (i, r->removed, r->num_defs) {
      if (remat_ops(r, defs[i], true) == REMAT_NONE) {
         BITSET_CLEAR(r->removed, def->index);
         return false;
      }
   }
   return true;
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
   struct loop_remat r = {
      .nir = nir,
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
   nir_block *peak_block = NULL;
   nir_foreach_block (block, impl) {
      const unsigned pressure = block_pressure(block, defs, &count, num_defs);
      if (pressure > peak) {
         peak = pressure;
         peak_block = block;
      }
   }
   if (peak > REMAT_MIN_PEAK)
      r.loop = enclosing_loop(&peak_block->cf_node);
   if (!r.loop)
      goto out;
   for (nir_loop *outer; (outer = enclosing_loop(&r.loop->cf_node));)
      r.loop = outer;

   r.pre = nir_loop_predecessor_block(r.loop);
   r.header = nir_loop_first_block(r.loop);
   r.exit = nir_loop_successor_block(r.loop);

   /* It doesn't help to go below the peak of the rest of the shader. */
   unsigned target = REMAT_MIN_PEAK;
   nir_foreach_block (block, impl) {
      if (!in_loop(&r, block))
         target = MAX2(target, block_pressure(block, defs, &count, num_defs));
   }

   /* Start with the values that add the least work to the loop. */
   for (unsigned max_cost = 0U; max_cost <= REMAT_MAX_OPS; max_cost++) {
      U_SPARSE_BITSET_FOREACH_SET (&r.header->live_in, i) {
         if (peak <= target)
            break;
         if (BITSET_TEST(r.removed, i) || remat_input(defs[i]) ||
             nir_def_block(defs[i])->index > r.pre->index)
            continue;
         const unsigned ops = remat_ops(&r, defs[i], true);
         if (ops == REMAT_NONE)
            continue;
         const unsigned blocks = remat_blocks(&r, defs[i]);
         if (blocks != REMAT_NONE && blocks * ops <= max_cost &&
             try_remove(&r, defs, defs[i]))
            peak--;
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

   r.block = r.exit;
   nir_instr *first = nir_block_first_instr(r.exit);
   while (first && first->type == nir_instr_type_phi)
      first = nir_instr_next(first);
   r.cursor = first ? nir_before_instr(first) : nir_after_block(r.exit);
   unsigned i;
   BITSET_FOREACH_SET (i, r.removed, num_defs) {
      progress = true;
      nir_foreach_use_including_if_safe (use, defs[i]) {
         if (nir_src_get_block(use)->index >= r.exit->index)
            nir_src_rewrite(use, remat_copy(&r, defs[i], true));
      }
   }

out:
   ralloc_free(mem_ctx);
   return progress;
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
