/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_io.c
 *
 * \brief PCO NIR I/O lowering pass.
 */

#include "nir.h"
#include "nir_builder.h"
#include "nir_deref.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_volcanic_isa.h"
#include "util/macros.h"
#include "util/set.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

static inline bool is_inline_ubo(unsigned desc_set,
                                 unsigned binding,
                                 const pco_common_data *common)
{
   const pco_descriptor_set_data *desc_set_data = &common->desc_sets[desc_set];
   assert(desc_set_data->bindings && binding < desc_set_data->binding_count);

   const pco_binding_data *binding_data = &desc_set_data->bindings[binding];
   return binding_data->is_inline_ubo;
}

static inline bool is_in_memory_desc_set(unsigned desc_set,
                                         const pco_common_data *common)
{
   return desc_set < ARRAY_SIZE(common->desc_sets) &&
          common->desc_sets[desc_set].in_memory;
}

/* Volcanic has no indexed SH move. Select per lane among direct loads,
 * retaining only offsets consistent with the array stride. The incoming
 * offset is in bytes; the replacement SH loads take dword offsets.
 */
static void lower_indexed_inline_ubo(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     unsigned size)
{
   nir_def *offset = intr->src[1].ssa;
   unsigned first, step = 16;
   while (step > 4 &&
          !nir_mod_analysis(nir_get_scalar(offset, 0), nir_type_uint, step, &first))
      step /= 2;
   if (step == 4)
      first = 0;

   /* Compare byte offsets exactly. Never truncate a misaligned residue or
    * read a vector that would extend past the end of the block.
    */
   const unsigned chans = intr->def.num_components;
   nir_def *result = nir_imm_zero(b, chans, 32);
   for (unsigned i = first; i % 4 == 0 && i + 4 * chans <= size; i += step) {
      nir_def *value = nir_load_ubo(b, chans, 32, intr->src[0].ssa,
                                    nir_imm_int(b, i / 4),
                                    .access = nir_intrinsic_access(intr),
                                    .align_mul = 4, .range = 4 * chans);
      result = nir_bcsel(b, nir_ieq_imm(b, offset, i), value, result);
   }
   nir_def_replace(&intr->def, result);
}

struct lower_io_ctx {
   pco_common_data *common;
   bool local_shmem;
};

/**
 * \brief Lowers an I/O instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool
lower_io(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   const struct lower_io_ctx *ctx = cb_data;
   b->cursor = nir_before_instr(&intr->instr);

   bool flat_local = false;
   switch (intr->intrinsic) {
   case nir_intrinsic_barrier:
      /* Multi-slot barriers already have a mutex rendezvous and no longer
       * carry an execution scope. Emit one for flat-local single-slot
       * workgroups too, leaving the memory barrier visible to NIR.
       */
      if (!ctx->local_shmem ||
          nir_intrinsic_execution_scope(intr) != SCOPE_WORKGROUP ||
          !(nir_intrinsic_memory_modes(intr) & nir_var_mem_shared))
         return false;
      b->cursor = nir_after_instr(&intr->instr);
      nir_mutex_pco(b, .mutex_id_pco = PCO_MUTEX_ID_BARRIER,
                    .mutex_op_pco = PCO_MUTEX_OP_RELEASE_WAKEUP);
      ctx->common->uses.barriers = true;
      return true;

   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
      flat_local = ctx->local_shmem;
      break;

   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      break;

   case nir_intrinsic_load_ubo: {
      unsigned desc_set;
      unsigned binding;

      nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
      uint32_t packed_desc = nir_scalar_as_uint(scalar);

      pco_unpack_desc(packed_desc, &desc_set, &binding);

      if (!is_inline_ubo(desc_set, binding, ctx->common) ||
          is_in_memory_desc_set(desc_set, ctx->common))
         return false;

      const unsigned size =
         ctx->common->desc_sets[desc_set].bindings[binding].inline_ubo_size;
      if (size && !nir_src_is_const(intr->src[1])) {
         ctx->common->uses.indexed_inline_ubo = true;
         lower_indexed_inline_ubo(b, intr, size);
         return true;
      }
      break;
   }

   default:
      return false;
   }

   nir_src *offset_src = nir_get_io_offset_src(intr);

   nir_def *byte_off = offset_src->ssa;
   if (nir_intrinsic_has_base(intr) && nir_intrinsic_base(intr)) {
      byte_off = nir_iadd_imm(b, byte_off, nir_intrinsic_base(intr));
      nir_intrinsic_set_base(intr, 0);
   }

   /* Keep flat-local addresses in bytes so that memory optimizations can
    * work with normal byte offsets until the space tag is added.
    */
   nir_src_rewrite(offset_src, flat_local ? byte_off : nir_ushr_imm(b, byte_off, 2));

   return true;
}

/**
 * \brief I/O lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_io(nir_shader *shader, pco_data *data, bool local_shmem)
{
   struct lower_io_ctx ctx = { .common = &data->common, .local_shmem = local_shmem };
   return nir_shader_intrinsics_pass(shader, lower_io, nir_metadata_control_flow, &ctx);
}

/* A reduction often reads its own element as well as its peer's after
 * each barrier. If every writer owns its element, a per-invocation copy
 * stays current across barriers. Peer reads still need the shared stores.
 */
static bool is_lane_index(nir_def *def)
{
   return nir_def_is_intrinsic(def) &&
          nir_def_as_intrinsic(def)->intrinsic == nir_intrinsic_load_local_invocation_index;
}

static bool lane_equals(nir_block *block, uint64_t lane)
{
   /* The last reduction step often spells array[lane] as array[0]
    * inside if (lane == 0).
    */
   for (nir_cf_node *parent = block->cf_node.parent; parent; parent = parent->parent) {
      if (parent->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(parent);
      nir_def *cond = nif->condition.ssa;
      if (!nir_def_is_alu(cond) || nir_def_as_alu(cond)->op != nir_op_ieq ||
          !nir_block_dominates(nir_if_first_then_block(nif), block))
         continue;
      nir_alu_instr *cmp = nir_def_as_alu(cond);
      for (unsigned i = 0; i < 2; i++) {
         uint64_t value;
         if (is_lane_index(cmp->src[i].src.ssa) &&
             nir_alu_src_comp_get_uint(cmp->src[1 - i], 0, &value) &&
             value == lane)
            return true;
      }
   }
   return false;
}

/* For a single slot, lane + a positive signed dword index cannot wrap. */
static bool excludes_element_zero(nir_src index)
{
   if (nir_src_is_const(index))
      return nir_src_as_uint(index) != 0;
   if (!nir_def_is_alu(index.ssa) || index.ssa->bit_size != 32)
      return false;
   nir_alu_instr *alu = nir_def_as_alu(index.ssa);
   if (alu->op != nir_op_iadd)
      return false;
   for (unsigned i = 0; i < 2; i++) {
      uint64_t offset;
      if (is_lane_index(alu->src[i].src.ssa) &&
          nir_alu_src_comp_get_uint(alu->src[1 - i], 0, &offset) &&
          offset > 0 && offset <= INT32_MAX)
         return true;
   }
   return false;
}

#define REDUCTION_ROUNDS 7
#define REDUCTION_LANES (1U << REDUCTION_ROUNDS)
#define REDUCTION_ROWS 4
#define REDUCTION_BURST 8

/* Match seven shared-memory halving steps before spilling shared memory to
 * global storage. Usually 16 lanes gather one octet each and lane zero
 * gathers two octets of partials. Shared max/sum phases use eight lanes with
 * two sequential input gathers to keep lane zero's live set small.
 */

struct reduction_step {
   nir_if *branch;
   nir_intrinsic_instr *barrier;
   nir_intrinsic_instr *stores[REDUCTION_ROWS];
   nir_intrinsic_instr *own[REDUCTION_ROWS];
   nir_intrinsic_instr *peer[REDUCTION_ROWS];
   nir_alu_instr *combine[REDUCTION_ROWS];
};

struct shared_reduction {
   struct reduction_step steps[REDUCTION_ROUNDS];
   nir_intrinsic_instr *initial[REDUCTION_ROWS];
   nir_deref_instr *rows[REDUCTION_ROWS];
   nir_intrinsic_instr *last_barrier;
   unsigned num_rows;
};

static bool equal_derefs(nir_deref_instr *a, nir_deref_instr *b)
{
   return a == b || (nir_compare_derefs(a, b) & nir_derefs_equal_bit);
}

static bool is_uint(nir_src src, unsigned value)
{
   return nir_src_is_const(src) && nir_src_as_uint(src) == value;
}

static bool lane_op(nir_def *def, nir_op op, unsigned value)
{
   if (!nir_def_is_alu(def))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(def);
   if (alu->op != op || alu->src[0].swizzle[0] || alu->src[1].swizzle[0])
      return false;
   if (is_lane_index(alu->src[0].src.ssa) && is_uint(alu->src[1].src, value))
      return true;
   return op != nir_op_ult && is_lane_index(alu->src[1].src.ssa) &&
          is_uint(alu->src[0].src, value);
}

static nir_intrinsic_instr *reduction_barrier(nir_instr *instr)
{
   if (!instr || instr->type != nir_instr_type_intrinsic)
      return NULL;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP &&
          nir_intrinsic_memory_scope(intr) == SCOPE_WORKGROUP &&
          nir_intrinsic_memory_semantics(intr) == NIR_MEMORY_ACQ_REL &&
          nir_intrinsic_memory_modes(intr) == nir_var_mem_shared ? intr : NULL;
}

static nir_intrinsic_instr *reduction_load(nir_def *def, nir_deref_instr *row)
{
   if (!nir_def_is_intrinsic(def) ||
       def->bit_size != 32 || def->num_components != 1)
      return NULL;
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(def);
   if (intr->intrinsic != nir_intrinsic_load_deref || nir_intrinsic_access(intr))
      return NULL;
   nir_deref_instr *elem = nir_src_as_deref(intr->src[0]);
   if (elem->deref_type != nir_deref_type_array ||
       !equal_derefs(row, nir_deref_instr_parent(elem)))
      return NULL;
   return intr;
}

static bool is_reduction_op(nir_op op)
{
   return op == nir_op_fadd || op == nir_op_fmax;
}

static bool match_reduction_step(struct shared_reduction *tree,
                                 nir_if *branch,
                                 unsigned round)
{
   const unsigned stride = REDUCTION_LANES >> (round + 1);
   struct reduction_step *step = &tree->steps[round];
   if (!lane_op(branch->condition.ssa, stride == 1 ? nir_op_ieq : nir_op_ult,
                stride == 1 ? 0 : stride))
      return false;

   step->branch = branch;
   nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(&branch->cf_node));
   nir_foreach_instr(instr, before) {
      nir_intrinsic_instr *barrier = reduction_barrier(instr);
      if (barrier && (!round || !step->barrier)) {
         step->barrier = barrier;
      } else if (instr->type != nir_instr_type_phi &&
                 instr->type != nir_instr_type_load_const &&
                 (instr->type != nir_instr_type_alu ||
                  &nir_instr_as_alu(instr)->def != branch->condition.ssa)) {
         if (round)
            return false;
         /* A preceding shared phase can end in this same block. */
         step->barrier = NULL;
      }
   }
   if (!step->barrier)
      return false;

   nir_block *then = nir_if_first_then_block(branch);
   if (then != nir_if_last_then_block(branch) ||
       nir_if_first_else_block(branch) != nir_if_last_else_block(branch) ||
       !exec_list_is_empty(&nir_if_first_else_block(branch)->instr_list))
      return false;

   unsigned count = 0, loads = 0, combines = 0;
   nir_foreach_instr(instr, then) {
      switch (instr->type) {
      case nir_instr_type_deref:
      case nir_instr_type_load_const:
         continue;
      case nir_instr_type_alu:
         if (is_reduction_op(nir_instr_as_alu(instr)->op)) {
            combines++;
            continue;
         }
         if (nir_instr_as_alu(instr)->op == nir_op_iadd)
            continue;
         return false;
      case nir_instr_type_intrinsic:
         break;
      default:
         return false;
      }

      nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
      if (store->intrinsic == nir_intrinsic_load_deref) {
         loads++;
         continue;
      }
      if (store->intrinsic != nir_intrinsic_store_deref ||
          nir_intrinsic_access(store) || nir_intrinsic_write_mask(store) != 1 ||
          count >= REDUCTION_ROWS)
         return false;

      nir_deref_instr *elem = nir_src_as_deref(store->src[0]);
      if (elem->deref_type != nir_deref_type_array ||
          !nir_deref_mode_is(elem, nir_var_mem_shared) ||
          !is_lane_index(elem->arr.index.ssa))
         return false;
      nir_deref_instr *row = nir_deref_instr_parent(elem);
      if (!glsl_type_is_array(row->type) || glsl_get_length(row->type) != REDUCTION_LANES ||
          glsl_get_base_type(elem->type) != GLSL_TYPE_FLOAT)
         return false;

      if (round == 0) {
         for (unsigned i = 0; i < count; i++) {
            if (equal_derefs(tree->rows[i], row))
               return false;
         }

         /* Every row must be initialized for all lanes before the first
          * barrier. Restrict outer indices to fixed, in-bounds arrays.
          */
         nir_deref_instr *outer = row;
         while (outer->deref_type == nir_deref_type_array) {
            nir_deref_instr *parent = nir_deref_instr_parent(outer);
            if (!glsl_type_is_array(parent->type) ||
                !nir_src_is_const(outer->arr.index) ||
                nir_src_as_uint(outer->arr.index) >= glsl_get_length(parent->type))
               return false;
            outer = parent;
         }
         if (outer->deref_type != nir_deref_type_var ||
             outer->var->data.access & ACCESS_VOLATILE)
            return false;

         bool before_barrier = false;
         nir_foreach_instr_reverse(prior, before) {
            if (prior->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *init = nir_instr_as_intrinsic(prior);
            if (init == step->barrier) {
               before_barrier = true;
               continue;
            }
            if (!before_barrier)
               continue;
            if (init->intrinsic == nir_intrinsic_barrier)
               break;
            if (init->intrinsic != nir_intrinsic_store_deref ||
                nir_intrinsic_access(init) || nir_intrinsic_write_mask(init) != 1)
               continue;
            if (equal_derefs(elem, nir_src_as_deref(init->src[0]))) {
               tree->initial[count] = init;
               break;
            }
         }
         if (!tree->initial[count])
            return false;
         tree->rows[count] = row;
      } else if (count >= tree->num_rows || !equal_derefs(row, tree->rows[count])) {
         return false;
      }

      nir_def *value = store->src[1].ssa;
      if (!nir_def_is_alu(value) || value->num_components != 1 ||
          value->bit_size != 32)
         return false;
      nir_alu_instr *combine = nir_def_as_alu(value);
      if (!is_reduction_op(combine->op) || combine->instr.block != then ||
          combine->src[0].swizzle[0] || combine->src[1].swizzle[0])
         return false;
      nir_intrinsic_instr *peer = reduction_load(combine->src[1].src.ssa, row);
      if (!peer || peer->instr.block != then)
         return false;
      nir_src peer_index = nir_src_as_deref(peer->src[0])->arr.index;
      if (stride == 1 ? !is_uint(peer_index, 1)
                      : !lane_op(peer_index.ssa, nir_op_iadd, stride))
         return false;

      nir_def *left = combine->src[0].src.ssa;
      nir_intrinsic_instr *own = reduction_load(left, row);
      if (own) {
         if (own->instr.block != then ||
             !is_lane_index(nir_src_as_deref(own->src[0])->arr.index.ssa))
            return false;
         loads--;
      } else if (round == 0) {
         if (left != tree->initial[count]->src[1].ssa)
            return false;
      } else {
         if (nir_def_instr(left)->type != nir_instr_type_phi ||
             nir_def_instr(left)->block != before)
            return false;
         nir_phi_instr *phi = nir_instr_as_phi(nir_def_instr(left));
         nir_block *pred = nir_if_first_then_block(tree->steps[round - 1].branch);
         nir_phi_src *incoming = nir_phi_get_src_from_block(phi, pred);
         if (!incoming || incoming->src.ssa != &tree->steps[round - 1].combine[count]->def)
            return false;
      }

      step->stores[count] = store;
      step->own[count] = own;
      step->peer[count] = peer;
      step->combine[count++] = combine;
   }

   if (round == 0)
      tree->num_rows = count;
   return count > 0 && count == tree->num_rows && count == loads && count == combines;
}

static bool match_shared_reduction(nir_if *branch, struct shared_reduction *tree)
{
   for (unsigned i = 0; i < REDUCTION_ROUNDS; i++) {
      if (!match_reduction_step(tree, branch, i))
         return false;
      if (i + 1 == REDUCTION_ROUNDS)
         break;
      nir_cf_node *next = nir_cf_node_next(nir_cf_node_next(&branch->cf_node));
      if (!next || next->type != nir_cf_node_if)
         return false;
      branch = nir_cf_node_as_if(next);
   }
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&branch->cf_node));
   nir_foreach_instr(instr, after) {
      if (instr->type == nir_instr_type_phi)
         continue;
      tree->last_barrier = reduction_barrier(instr);
      break;
   }
   return tree->last_barrier != NULL;
}

static bool uses_stay_in_reduction(nir_def *def, void *data)
{
   const struct shared_reduction *tree = data;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      nir_block *block = nir_src_use_instr(use)->block;
      bool inside = false;
      for (unsigned i = 0; i < REDUCTION_ROUNDS; i++) {
         nir_if *branch = tree->steps[i].branch;
         inside |= block == nir_if_first_then_block(branch) ||
                   (i &&
                    block == nir_cf_node_as_block(nir_cf_node_prev(&branch->cf_node)));
      }
      if (!inside)
         return false;
   }
   return true;
}

static bool lane_zero_access(nir_intrinsic_instr *intr)
{
   nir_deref_instr *elem = nir_src_as_deref(intr->src[0]);
   if (elem->deref_type != nir_deref_type_array ||
       !glsl_type_is_scalar(elem->type))
      return false;
   if (is_uint(elem->arr.index, 0))
      return true;
   if (!is_lane_index(elem->arr.index.ssa))
      return false;
   if (lane_equals(intr->instr.block, 0))
      return true;
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;

   /* NIR can hoist a lane-indexed result read above its lane-zero test. */
   nir_foreach_use_including_if(use, &intr->def) {
      if (!lane_equals(nir_src_get_block(use), 0))
         return false;
   }
   return true;
}

static nir_deref_instr *reduction_array(nir_intrinsic_instr *store)
{
   return nir_deref_instr_parent(nir_src_as_deref(store->src[0]));
}

static nir_def *reduction_octet_base(nir_builder *b, nir_def *lane)
{
   return nir_iand_imm(b, nir_ishl_imm(b, lane, util_logbase2(REDUCTION_BURST)),
                       REDUCTION_LANES - REDUCTION_BURST);
}

static nir_def *reduce_bursts(nir_builder *b, const struct shared_reduction *tree,
                              unsigned row, nir_deref_instr *array, nir_def *index,
                              unsigned count, unsigned first_round)
{
   nir_def *values[REDUCTION_LANES / REDUCTION_BURST];
   for (unsigned i = 0; i < count; i += REDUCTION_BURST) {
      nir_deref_instr *elem =
         nir_build_deref_array(b, array, nir_iadd_imm(b, index, i));
      nir_deref_instr *burst =
         nir_build_deref_cast(b, &elem->def, nir_var_mem_shared,
                              glsl_vector_type(GLSL_TYPE_FLOAT, REDUCTION_BURST),
                              REDUCTION_BURST * 4);
      nir_def *load = nir_load_deref_with_access(b, burst, ACCESS_COHERENT);
      for (unsigned j = 0; j < REDUCTION_BURST; j++)
         values[i + j] = nir_channel(b, load, j);
   }

   const nir_fp_math_control saved = b->fp_math_ctrl;
   for (unsigned stride = count / 2, i = first_round; stride; stride /= 2, i++) {
      const nir_alu_instr *alu = tree->steps[i].combine[row];
      b->fp_math_ctrl = alu->fp_math_ctrl | nir_fp_exact;
      for (unsigned j = 0; j < stride; j++)
         values[j] = nir_build_alu2(b, alu->op, values[j], values[j + stride]);
   }
   b->fp_math_ctrl = saved;
   return values[0];
}

static bool lower_shared_reductions(nir_builder *b, nir_variable *var,
                                    struct util_dynarray *inputs)
{
   struct util_dynarray trees = UTIL_DYNARRAY_INIT;
   struct set *covered = _mesa_pointer_set_create(NULL);
   unsigned num_rows = 0;
   unsigned input_count = REDUCTION_BURST;
   bool progress = false;

   nir_foreach_block(block, b->impl) {
      nir_cf_node *next = nir_cf_node_next(&block->cf_node);
      if (!next || next->type != nir_cf_node_if)
         continue;
      struct shared_reduction tree = { 0 };
      if (!match_shared_reduction(nir_cf_node_as_if(next), &tree) ||
          nir_deref_instr_get_variable(tree.rows[0]) != var)
         continue;
      for (unsigned row = 0; row < tree.num_rows; row++) {
         if (nir_deref_instr_get_variable(tree.rows[row]) != var)
            goto out;
         _mesa_set_add(covered, tree.initial[row]);
         for (unsigned i = 0; i < REDUCTION_ROUNDS; i++) {
            struct reduction_step *step = &tree.steps[i];
            _mesa_set_add(covered, step->stores[row]);
            _mesa_set_add(covered, step->peer[row]);
            if (step->own[row])
               _mesa_set_add(covered, step->own[row]);
            if (step->combine[row]->op == nir_op_fmax)
               input_count = 2 * REDUCTION_BURST;
         }
      }

      for (unsigned i = 0; i < REDUCTION_ROUNDS; i++) {
         nir_foreach_instr(instr, nir_if_first_then_block(tree.steps[i].branch)) {
            if (instr->type != nir_instr_type_load_const &&
                !nir_foreach_def(instr, uses_stay_in_reduction, &tree))
               goto out;
         }
         if (i) {
            nir_foreach_phi(phi, tree.steps[i].barrier->instr.block) {
               if (!uses_stay_in_reduction(&phi->def, &tree))
                  goto out;
            }
         }
      }
      num_rows = MAX2(num_rows, tree.num_rows);
      util_dynarray_append(&trees, tree);
   }

   if (!util_dynarray_num_elements(&trees, struct shared_reduction))
      goto out;

   /* All nonzero elements must be private to the recognized reductions.
    * Outside those regions only element zero may be read or modified.
    */
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if ((intr->intrinsic == nir_intrinsic_load_deref ||
              intr->intrinsic == nir_intrinsic_store_deref) &&
             nir_intrinsic_get_var(intr, 0) == var &&
             !_mesa_set_search(covered, intr) && !lane_zero_access(intr))
            goto out;
      }
   }

   /* Keep partials disjoint from the input bursts, even when different
    * lanes finish their loads at different times.
    */
   const unsigned input_rounds = util_logbase2(input_count);
   const unsigned num_partials = REDUCTION_LANES / input_count;
   const struct glsl_type *partial_row =
      glsl_array_type(glsl_float_type(), num_partials, 0);
   nir_variable *partials =
      nir_variable_create(b->shader, nir_var_mem_shared,
                          glsl_array_type(partial_row, num_rows, 0), "reduction_partials");
   util_dynarray_foreach(&trees, struct shared_reduction, tree) {
      struct reduction_step *middle = &tree->steps[input_rounds - 1];
      struct reduction_step *last = &tree->steps[REDUCTION_ROUNDS - 1];
      for (unsigned row = 0; row < tree->num_rows; row++) {
         nir_intrinsic_instr *init = tree->initial[row];
         nir_def *lane = nir_src_as_deref(init->src[0])->arr.index.ssa;
         b->cursor = nir_before_instr(&middle->stores[row]->instr);
         nir_deref_instr *array =
            nir_build_deref_array_imm(b, nir_build_deref_var(b, partials), row);
         nir_deref_instr *input = reduction_array(init);
         nir_def *base = reduction_octet_base(b, lane);
         nir_def *partial = reduce_bursts(b, tree, row, input, base, REDUCTION_BURST, 0);
         if (input_count > REDUCTION_BURST) {
            nir_def *right = reduce_bursts(b, tree, row, input,
                                           nir_iadd_imm(b, base, REDUCTION_LANES / 2),
                                           REDUCTION_BURST, 0);
            const nir_alu_instr *alu = middle->combine[row];
            const nir_fp_math_control saved = b->fp_math_ctrl;
            b->fp_math_ctrl = alu->fp_math_ctrl | nir_fp_exact;
            partial = nir_build_alu2(b, alu->op, partial, right);
            b->fp_math_ctrl = saved;
         }
         nir_store_deref(b, nir_build_deref_array(b, array, lane), partial, 1);

         b->cursor = nir_before_instr(&last->stores[row]->instr);
         array = nir_build_deref_array_imm(b, nir_build_deref_var(b, partials), row);
         nir_def *result = reduce_bursts(b, tree, row, array, nir_imm_int(b, 0),
                                        num_partials, input_rounds);
         nir_src_rewrite(&last->stores[row]->src[1], result);
         util_dynarray_append(inputs, init);
         for (unsigned i = 0; i + 1 < REDUCTION_ROUNDS; i++)
            nir_instr_remove(&tree->steps[i].stores[row]->instr);
      }
      for (unsigned i = 1; i + 1 < REDUCTION_ROUNDS; i++)
         nir_instr_remove(&tree->steps[i].barrier->instr);
   }
   progress = true;

out:
   _mesa_set_destroy(covered, NULL);
   util_dynarray_fini(&trees);
   return progress;
}

static void transpose_reduction_inputs(nir_builder *b, struct util_dynarray *inputs)
{
   util_dynarray_foreach(inputs, nir_intrinsic_instr *, store) {
      nir_def *lane = nir_src_as_deref((*store)->src[0])->arr.index.ssa;
      b->cursor = nir_before_instr(&(*store)->instr);
      /* Each octet holds lanes tid + j * 16 in tree order. The optional
       * second octet for a lane is in the opposite half of the row.
       */
      nir_def *position = nir_ushr_imm(b, lane,
                                      util_logbase2(REDUCTION_LANES / REDUCTION_BURST));
      nir_def *index = nir_ior(b, reduction_octet_base(b, lane), position);
      nir_deref_instr *elem = nir_build_deref_array(b, reduction_array(*store), index);
      nir_src_rewrite(&(*store)->src[0], &elem->def);
   }
}

struct lane_row {
   nir_deref_instr *array;
   struct util_dynarray loads;
   struct util_dynarray stores;
   bool reads_zero;
};

static struct lane_row *get_lane_row(struct util_dynarray *rows,
                                     nir_deref_instr *element)
{
   nir_deref_instr *array = nir_deref_instr_parent(element);
   util_dynarray_foreach(rows, struct lane_row, row) {
      if (equal_derefs(row->array, array))
         return row;
   }
   util_dynarray_append(rows, ((struct lane_row){ .array = array }));
   return util_dynarray_top_ptr(rows, struct lane_row);
}

static bool collect_lane_accesses(nir_deref_instr *deref,
                                  struct util_dynarray *rows,
                                  bool allow_multiple_rows)
{
   nir_foreach_use_including_if(src, &deref->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *instr = nir_src_use_instr(src);
      if (instr->type == nir_instr_type_deref) {
         nir_deref_instr *child = nir_instr_as_deref(instr);
         /* The generated input bursts only read the initial publication.
          * The tail's bursts read the separate partials array.
          */
         if (child->deref_type == nir_deref_type_cast)
            continue;
         if (child->deref_type != nir_deref_type_array || src != &child->parent ||
             !glsl_type_is_array(deref->type) ||
             (!glsl_type_is_scalar(child->type) &&
              ((!allow_multiple_rows && glsl_get_length(deref->type) != 1) ||
               !nir_src_is_const(child->arr.index) ||
               nir_src_as_uint(child->arr.index) >= glsl_get_length(deref->type))) ||
             !collect_lane_accesses(child, rows, allow_multiple_rows))
            return false;
         continue;
      }
      if (instr->type != nir_instr_type_intrinsic ||
          deref->deref_type != nir_deref_type_array ||
          !glsl_type_is_scalar(deref->type) || glsl_get_bit_size(deref->type) != 32)
         return false;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if ((intr->intrinsic != nir_intrinsic_load_deref &&
           intr->intrinsic != nir_intrinsic_store_deref) ||
          src != &intr->src[0] || nir_intrinsic_access(intr) & ACCESS_VOLATILE)
         return false;
      nir_src index = deref->arr.index;
      bool own = is_lane_index(index.ssa) ||
                 (nir_src_is_const(index) && lane_equals(instr->block, nir_src_as_uint(index)));
      struct lane_row *row = get_lane_row(rows, deref);
      if (intr->intrinsic == nir_intrinsic_store_deref) {
         if (!own || nir_intrinsic_write_mask(intr) != 1)
            return false;
         util_dynarray_append(&row->stores, intr);
      } else if (own) {
         util_dynarray_append(&row->loads, intr);
      } else if (!excludes_element_zero(index)) {
         row->reads_zero = true;
      }
   }
   return true;
}

static bool collect_var_lane_accesses(nir_function_impl *impl, nir_variable *var,
                                       struct util_dynarray *rows,
                                       bool allow_multiple_rows)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *d = nir_instr_as_deref(instr);
         if (d->deref_type == nir_deref_type_var && d->var == var &&
             !collect_lane_accesses(d, rows, allow_multiple_rows))
            return false;
      }
   }
   return true;
}

static void fini_lane_rows(struct util_dynarray *rows)
{
   util_dynarray_foreach(rows, struct lane_row, row) {
      util_dynarray_fini(&row->stores);
      util_dynarray_fini(&row->loads);
   }
   util_dynarray_fini(rows);
}

static bool forward_lane_row(nir_builder *b, struct lane_row *row)
{
   nir_variable *shadow = NULL;
   util_dynarray_foreach(&row->loads, nir_intrinsic_instr *, load) {
      /* Keep reads of the initial shared contents in memory. */
      bool defined = false;
      util_dynarray_foreach(&row->stores, nir_intrinsic_instr *, store) {
         if ((*store)->instr.index < (*load)->instr.index &&
             nir_block_dominates((*store)->instr.block, (*load)->instr.block)) {
            defined = true;
            break;
         }
      }
      if (!defined) {
         row->reads_zero = true;
         continue;
      }
      if (!shadow)
         shadow = nir_local_variable_create(b->impl, glsl_uint_type(), "lane_value");
      b->cursor = nir_before_instr(&(*load)->instr);
      nir_def_replace(&(*load)->def, nir_load_var(b, shadow));
   }
   if (!shadow)
      return false;

   util_dynarray_foreach(&row->stores, nir_intrinsic_instr *, store) {
      b->cursor = nir_after_instr(&(*store)->instr);
      nir_store_var(b, shadow, (*store)->src[1].ssa, 1);
      if (!row->reads_zero && lane_equals((*store)->instr.block, 0))
         nir_instr_remove(&(*store)->instr);
   }
   return true;
}

bool pco_nir_forward_lane_loads(nir_shader *shader)
{
   if (shader->info.shared_memory_explicit_layout ||
       !exec_list_is_singular(&shader->functions))
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   /* Mixed explicit-address and variable accesses cannot establish which
    * invocation owns a location through the variable's deref uses alone.
    */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type == nir_deref_type_cast &&
                nir_deref_mode_may_be(deref, nir_var_mem_shared))
               return false;
         } else if (instr->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_load_shared:
            case nir_intrinsic_store_shared:
            case nir_intrinsic_shared_atomic:
            case nir_intrinsic_shared_atomic_swap:
               return false;
            default:
               break;
            }
         }
      }
   }

   nir_builder b = nir_builder_create(impl);
   const unsigned wg_size = shader->info.workgroup_size[0] *
                            shader->info.workgroup_size[1] *
                            shader->info.workgroup_size[2];
   bool progress = false;
   nir_foreach_variable_with_modes_safe(var, shader, nir_var_mem_shared) {
      if (!glsl_type_is_array(var->type) || var->data.access & ACCESS_VOLATILE)
         continue;
      nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_instr_index);
      struct util_dynarray rows = UTIL_DYNARRAY_INIT;
      struct util_dynarray inputs = UTIL_DYNARRAY_INIT;
      bool reduced = wg_size == REDUCTION_LANES &&
                     collect_var_lane_accesses(impl, var, &rows, true) &&
                     lower_shared_reductions(&b, var, &inputs);
      fini_lane_rows(&rows);
      rows = (struct util_dynarray)UTIL_DYNARRAY_INIT;
      if (reduced) {
         nir_progress(true, impl, nir_metadata_control_flow);
         nir_opt_dce(shader);
         nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_instr_index);
         progress = true;
      }
      bool eligible = collect_var_lane_accesses(impl, var, &rows, reduced);
      if (eligible) {
         util_dynarray_foreach(&rows, struct lane_row, row) {
            if (forward_lane_row(&b, row)) {
               nir_progress(true, impl, nir_metadata_control_flow);
               progress = true;
            }
         }
      }
      /* Forward lane-zero results while scalar owner stores are still
       * expressed with the original lane index.
       */
      if (reduced) {
         transpose_reduction_inputs(&b, &inputs);
         nir_progress(true, impl, nir_metadata_control_flow);
      }
      util_dynarray_fini(&inputs);
      fini_lane_rows(&rows);
   }
   if (progress)
      nir_lower_vars_to_ssa(shader);
   return progress;
}

struct shared_io_global_ctx {
   unsigned usc_slots;
   unsigned max_instances;
   unsigned shared_bytes;
   bool multislot_slot_broadcast;
   bool lowered_multislot;
};

static nir_def *
build_volcanic_global_shmem_addr(nir_builder *b,
                                 struct shared_io_global_ctx *ctx,
                                 const struct shader_info *info,
                                 nir_def *byte_off)
{
   unsigned usc_slots = ctx->usc_slots;
   assert(usc_slots);
   assert(ctx->max_instances);

   uint64_t local_size = (uint64_t)info->workgroup_size[0] *
                         (uint64_t)info->workgroup_size[1] *
                         (uint64_t)info->workgroup_size[2];
   const bool single_slot =
      (ctx->max_instances == UINT32_MAX) ||
      (!info->workgroup_size_variable && local_size > 0U &&
       local_size <= ctx->max_instances);

   /* Single-slot workgroups stay isolated per hardware slot:
    *
    * wg_idx = (cluster_num * slots_per_cluster) + slot_num
    *
    * On CSF4 where SR[56] reads 0, multi-slot workgroups broadcast Wave 0's
    * SR[11] slot through Common Store cs[4] across a prologue barrier (leaving
    * cs[3] for the ISA_AP barrier counter) so all waves index by
    * (cluster_num * slots_per_cluster) + cs[4] while Wave 0 stays resident
    * until an epilogue barrier. Rogue indexes per cluster.
    */
   nir_def *wg_idx;
   if (single_slot) {
      wg_idx = nir_load_cluster_num_pco(b);
      wg_idx = nir_imul_imm(b, wg_idx, usc_slots);
      wg_idx = nir_iadd(b, wg_idx, nir_load_slot_num_pco(b));
   } else if (ctx->multislot_slot_broadcast) {
      nir_def *wg_slot = nir_load_coeff_pco(
         b, 1, nir_imm_int(b, PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG));
      wg_idx = nir_load_cluster_num_pco(b);
      wg_idx = nir_imul_imm(b, wg_idx, usc_slots);
      wg_idx = nir_iadd(b, wg_idx, wg_slot);
      ctx->lowered_multislot = true;
   } else {
      wg_idx = nir_load_cluster_num_pco(b);
   }

   nir_def *shmem_buf_offset =
      nir_imul_imm(b, wg_idx, pco_global_shmem_stride(ctx->shared_bytes));
   nir_def *offset = nir_iadd(b, byte_off, shmem_buf_offset);

   nir_def *shared_base_ptr = nir_load_shared_base_ptr(b, 2, 32);
   nir_def *shared_base_ptr_lo = nir_channel(b, shared_base_ptr, 0);
   nir_def *shared_base_ptr_hi = nir_channel(b, shared_base_ptr, 1);
   return nir_uadd64_32(b, shared_base_ptr_lo, shared_base_ptr_hi, offset);
}

static void
finish_volcanic_multislot_slot_broadcast(nir_shader *shader, pco_data *data)
{
   if (data && data->cs.multislot_slot_cs)
      return;

   nir_lower_returns(shader);

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
   {
      nir_def *slot = nir_load_slot_num_pco(&b);
      nir_store_coeff_pco(
         &b, slot, nir_imm_int(&b, PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG));
   }
   nir_pop_if(&b, NULL);
   nir_mutex_pco(&b,
                 .mutex_id_pco = PCO_MUTEX_ID_BARRIER,
                 .mutex_op_pco = PCO_MUTEX_OP_RELEASE_WAKEUP);

   b.cursor = nir_after_impl(impl);
   nir_mutex_pco(&b,
                 .mutex_id_pco = PCO_MUTEX_ID_BARRIER,
                 .mutex_op_pco = PCO_MUTEX_OP_RELEASE_WAKEUP);
   nir_progress(true, impl, nir_metadata_none);

   if (data) {
      data->cs.multislot_slot_cs = true;
      data->common.uses.barriers = true;
   }
   nir_shader_gather_info(shader, impl);
}

static bool lower_shared_io_to_global(nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_barrier: {
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & nir_var_mem_shared))
         return false;

      /* Order the backing global accesses. Preserve shared-only provenance
       * for the encoder's single-slot store drain.
       */
      if (modes != nir_var_mem_shared)
         modes &= ~nir_var_mem_shared;
      nir_intrinsic_set_memory_modes(intr, modes | nir_var_mem_global);
      return true;
   }

   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      break;

   default:
      return false;
   }

   struct shared_io_global_ctx *ctx = cb_data;
   b->cursor = nir_before_instr(&intr->instr);

   nir_src *offset_src = nir_get_io_offset_src(intr);
   nir_def *byte_off = offset_src->ssa;
   if (nir_intrinsic_has_base(intr))
      byte_off = nir_iadd_imm(b, byte_off, nir_intrinsic_base(intr));
   nir_def *addr =
      build_volcanic_global_shmem_addr(b, ctx, &b->shader->info, byte_off);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared: {
      enum gl_access_qualifier access =
         (b->shader->info.stage != MESA_SHADER_COMPUTE) ? ACCESS_COHERENT : 0;
      nir_def *repl =
         nir_load_global_2x32(b,
                              intr->def.num_components,
                              intr->def.bit_size,
                              addr,
                              .access = access,
                              .align_mul = nir_intrinsic_align_mul(intr),
                              .align_offset = nir_intrinsic_align_offset(intr));

      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   case nir_intrinsic_store_shared: {
      nir_def *value = intr->src[0].ssa;
      nir_store_global_2x32(b,
                            value,
                            addr,
                            .write_mask = nir_intrinsic_write_mask(intr),
                            .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr));

      nir_instr_remove(&intr->instr);
      break;
   }

   case nir_intrinsic_shared_atomic: {
      nir_def *data = intr->src[1].ssa;
      nir_def *repl =
         nir_global_atomic_2x32(b,
                                intr->def.bit_size,
                                addr,
                                data,
                                .atomic_op = nir_intrinsic_atomic_op(intr),
                                .access = nir_intrinsic_access(intr));

      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   case nir_intrinsic_shared_atomic_swap: {
      nir_def *data = intr->src[1].ssa;
      nir_def *data2 = intr->src[2].ssa;
      nir_def *repl =
         nir_global_atomic_swap_2x32(b,
                                     intr->def.bit_size,
                                     addr,
                                     data,
                                     data2,
                                     .atomic_op = nir_intrinsic_atomic_op(intr),
                                     .access = nir_intrinsic_access(intr));

      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   default:
      UNREACHABLE("Unexpected intrinsic.");
   }

   return true;
}

bool pco_nir_lower_shared_io_to_global(nir_shader *shader,
                                       pco_data *data,
                                       unsigned usc_slots,
                                       unsigned max_instances,
                                       bool multislot_slot_broadcast)
{
   struct shared_io_global_ctx ctx = {
      .usc_slots = usc_slots,
      .max_instances = max_instances,
      .shared_bytes = (data && shader->info.stage == MESA_SHADER_FRAGMENT &&
                       data->fs.global_shmem_size)
                         ? data->fs.global_shmem_size
                         : (data && shader->info.stage == MESA_SHADER_VERTEX &&
                            data->vs.global_shmem_size)
                         ? data->vs.global_shmem_size
                         : (data && shader->info.stage == MESA_SHADER_COMPUTE &&
                            data->cs.global_shmem_size)
                         ? data->cs.global_shmem_size
                         : shader->info.shared_size,
      .multislot_slot_broadcast = multislot_slot_broadcast,
      .lowered_multislot = false,
   };

   bool progress = nir_shader_intrinsics_pass(shader,
                                              lower_shared_io_to_global,
                                              nir_metadata_control_flow,
                                              &ctx);
   if (progress && ctx.lowered_multislot)
      finish_volcanic_multislot_slot_broadcast(shader, data);

   return progress;
}

struct shared_deref_global_ctx {
   struct shared_io_global_ctx global;
   const struct set *vars;
   bool guarded;
   glsl_type_size_align_func size_align;
};

static bool lower_shared_deref_to_global(nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         void *cb_data)
{
   struct shared_deref_global_ctx *ctx = cb_data;

   if (intr->intrinsic == nir_intrinsic_barrier) {
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & nir_var_mem_shared))
         return false;

      /* The guarded phase already has a separate global fence. */
      if (ctx->guarded && modes == nir_var_mem_shared &&
          volcanic_reduction_barrier(&intr->instr))
         return false;
      nir_intrinsic_set_memory_modes(intr, modes | nir_var_mem_global);
      return true;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      break;
   default:
      return false;
   }

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!deref || !nir_deref_mode_is(deref, nir_var_mem_shared))
      return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || !_mesa_set_search(ctx->vars, var))
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *byte_off = nir_iadd_imm(
      b, nir_build_deref_offset(b, deref, ctx->size_align), var->data.driver_location);
   nir_def *addr =
      build_volcanic_global_shmem_addr(b, &ctx->global, &b->shader->info, byte_off);

   unsigned align = 4U;
   if (glsl_type_is_vector_or_scalar(deref->type)) {
      unsigned unused_size = 0U;
      ctx->size_align(deref->type, &unused_size, &align);
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref: {
      unsigned bit_size = intr->def.bit_size;
      nir_def *repl =
         nir_load_global_2x32(b,
                              intr->num_components,
                              bit_size == 1 ? 32 : bit_size,
                              addr,
                              .align_mul = align);
      if (bit_size == 1)
         repl = nir_b2b1(b, repl);
      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   case nir_intrinsic_store_deref: {
      nir_def *value = intr->src[1].ssa;
      if (value->bit_size == 1)
         value = nir_b2b32(b, value);
      nir_store_global_2x32(b,
                            value,
                            addr,
                            .write_mask = nir_intrinsic_write_mask(intr),
                            .align_mul = align);
      nir_instr_remove(&intr->instr);
      break;
   }

   case nir_intrinsic_deref_atomic: {
      nir_def *repl =
         nir_global_atomic_2x32(b,
                                intr->def.bit_size,
                                addr,
                                intr->src[1].ssa,
                                .atomic_op = nir_intrinsic_atomic_op(intr),
                                .access = nir_intrinsic_access(intr));
      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   case nir_intrinsic_deref_atomic_swap: {
      nir_def *repl =
         nir_global_atomic_swap_2x32(b,
                                     intr->def.bit_size,
                                     addr,
                                     intr->src[1].ssa,
                                     intr->src[2].ssa,
                                     .atomic_op = nir_intrinsic_atomic_op(intr),
                                     .access = nir_intrinsic_access(intr));
      nir_def_replace(&intr->def, repl);
      nir_instr_free(&intr->instr);
      break;
   }

   default:
      UNREACHABLE("Unexpected intrinsic.");
   }

   nir_deref_instr_remove_if_unused(deref);
   return true;
}

bool pco_nir_lower_shared_derefs_to_global(nir_shader *shader,
                                           pco_data *data,
                                           const struct set *atomic_vars,
                                           unsigned atomic_bytes,
                                           unsigned usc_slots,
                                           unsigned max_instances,
                                           bool multislot_slot_broadcast,
                                           bool reserve_tickets,
                                           glsl_type_size_align_func size_align)
{
   bool guarded = false;
   if (reserve_tickets) {
      NIR_PASS(guarded, shader, pco_nir_guard_empty_tickets, atomic_vars);
      if (guarded)
         data->cs.guarded_tickets = true;
      else
         NIR_PASS(_, shader, pco_nir_reserve_ticket_loop);
   }

   struct shared_deref_global_ctx ctx = {
      .global = {
         .usc_slots = usc_slots,
         .max_instances = max_instances,
         .shared_bytes = atomic_bytes,
         .multislot_slot_broadcast = multislot_slot_broadcast,
         .lowered_multislot = false,
      },
      .vars = atomic_vars,
      .guarded = guarded,
      .size_align = size_align,
   };

   bool progress = nir_shader_intrinsics_pass(shader,
                                              lower_shared_deref_to_global,
                                              nir_metadata_control_flow,
                                              &ctx);

   if (shader->info.zero_initialize_shared_memory && atomic_bytes > 0U) {
      const unsigned zero_size = ALIGN_POT(atomic_bytes, 16U);
      nir_function_impl *impl = nir_shader_get_entrypoint(shader);
      nir_builder b = nir_builder_at(nir_before_impl(impl));
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
      {
         for (unsigned off = 0U; off < zero_size; off += 16U) {
            nir_def *addr =
               build_volcanic_global_shmem_addr(&b, &ctx.global, &shader->info,
                                                nir_imm_int(&b, off));
            nir_store_global_2x32(&b, nir_imm_zero(&b, 4, 32), addr,
                                  .write_mask = 0xfU, .align_mul = 16U);
         }
      }
      nir_pop_if(&b, NULL);
      nir_progress(true, impl, nir_metadata_none);
      progress = true;
   }

   if (progress && ctx.global.lowered_multislot)
      finish_volcanic_multislot_slot_broadcast(shader, data);

   return progress;
}

/**
 * \brief Propagages coherent/volatile access qualifiers on deref intrinsics to
 *        the intrinsics respective nir_variable.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in] cb_data User callback data.
 * \return True if progress was made.
 */
static bool prop_intr_access_to_vars(nir_builder *b,
                                     nir_intrinsic_instr *intr,
                                     void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      break;

   default:
      return false;
   }

   assert(nir_intrinsic_has_access(intr));

   struct util_dynarray *intrs = cb_data;

   nir_variable *var =
      nir_get_binding_variable(b->shader, nir_chase_binding(intr->src[0]));
   if (!var)
      return false;

   enum gl_access_qualifier intr_access = nir_intrinsic_access(intr);

   util_dynarray_append(intrs, intr);

   bool progress = false;

   if (intr_access & ACCESS_COHERENT) {
      var->data.access |= ACCESS_COHERENT;
      progress = true;
   }

   if (intr_access & ACCESS_VOLATILE) {
      var->data.access |= ACCESS_VOLATILE;
      progress = true;
   }

   return progress;
}

/**
 * \brief Access qualifier propagating pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \return True if the pass made progress.
 */
bool pco_nir_prop_access(nir_shader *shader)
{
   struct util_dynarray intrs = UTIL_DYNARRAY_INIT;

   bool progress = false;

   progress |= nir_shader_intrinsics_pass(shader,
                                          prop_intr_access_to_vars,
                                          nir_metadata_none,
                                          &intrs);

   /* Propagate coherent access qualifier from nir_variable's to their
    * respective deref intrinsics. Avoid propagating any other access
    * qualifiers that could have other effects.
    */
   util_dynarray_foreach (&intrs, nir_intrinsic_instr *, pintr) {
      nir_intrinsic_instr *intr = *pintr;

      nir_variable *var =
         nir_get_binding_variable(shader, nir_chase_binding(intr->src[0]));

      nir_intrinsic_set_access(intr,
                               nir_intrinsic_access(intr) | var->data.access);
      progress = true;
   }

   util_dynarray_fini(&intrs);

   return progress;
}

static nir_def *
addr_2x32_add_imm(nir_builder *b, nir_def *addr, uint32_t offset)
{
   if (offset == 0)
      return addr;

   return nir_build_addr_iadd_imm(b,
                                  addr,
                                  nir_address_format_2x32bit_global,
                                  nir_var_mem_global,
                                  offset);
}

static nir_def *
addr_2x32_align_down(nir_builder *b, nir_def *addr, uint32_t align_mask)
{
   nir_def *lo = nir_iand_imm(b, nir_channel(b, addr, 0), ~align_mask);
   return nir_vec2(b, lo, nir_channel(b, addr, 1));
}

static bool
lower_global_2x32_load(nir_builder *b, nir_intrinsic_instr *intr)
{
   const unsigned bit_size = intr->def.bit_size;
   const unsigned num_components = intr->def.num_components;
   uint32_t align_mul = nir_intrinsic_align_mul(intr);
   uint32_t whole_align_offset = nir_intrinsic_align_offset(intr);
   if (align_mul == 0) {
      align_mul = 1;
      whole_align_offset = 0;
   } else {
      whole_align_offset %= align_mul;
   }

   const uint32_t whole_align = nir_combined_align(align_mul, whole_align_offset);
   if (bit_size == 32 && num_components <= 4 && whole_align >= 4)
      return false;

   assert(bit_size >= 8 && util_is_power_of_two_nonzero(bit_size));

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *addr = intr->src[0].ssa;
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   const unsigned bytes_read = num_components * (bit_size / 8);

   nir_def *chunks[NIR_MAX_VEC_COMPONENTS * sizeof(uint64_t)];
   unsigned num_chunks = 0;
   unsigned chunk_start = 0;

   while (chunk_start < bytes_read) {
      const unsigned bytes_left = bytes_read - chunk_start;
      const uint32_t chunk_align_offset = (whole_align_offset + chunk_start) % align_mul;
      const uint32_t chunk_align = nir_combined_align(align_mul, chunk_align_offset);
      nir_def *chunk_addr = addr_2x32_add_imm(b, addr, chunk_start);

      unsigned chunk_bytes;
      if (chunk_align >= 4 && bytes_left >= 4) {
         const unsigned chunk_dwords = MIN2(4U, bytes_left / 4U);
         chunk_bytes = chunk_dwords * 4U;

         nir_def *load = nir_load_global_2x32(b, chunk_dwords, 32, chunk_addr,
                                              .access = access,
                                              .align_mul = chunk_align,
                                              .align_offset = 0);
         assert(num_chunks < ARRAY_SIZE(chunks));
         chunks[num_chunks++] = load;
      } else {
         nir_def *aligned_addr =
            chunk_align < 4 ? addr_2x32_align_down(b, chunk_addr, 3) : chunk_addr;
         const unsigned max_pad = chunk_align < 4 ? 4 - chunk_align : 0;
         chunk_bytes = MIN2(bytes_left, 4U - max_pad);

         nir_def *load = nir_load_global_2x32(b, 1, 32, aligned_addr,
                                              .access = access,
                                              .align_mul = 4,
                                              .align_offset = 0);
         if (chunk_align < 4) {
            nir_def *pad = nir_iand_imm(b, nir_channel(b, chunk_addr, 0), 3);
            load = nir_ushr(b, load, nir_imul_imm(b, pad, 8));
         }

         const unsigned chunk_bit_size =
            MIN2(8U << (ffs(chunk_bytes) - 1), bit_size);
         const unsigned chunk_num_components =
            chunk_bytes / (chunk_bit_size / 8);

         for (unsigned i = 0; i < chunk_num_components; i++) {
            assert(num_chunks < ARRAY_SIZE(chunks));
            chunks[num_chunks++] =
               nir_extract_bits(b, &load, 1, i * chunk_bit_size,
                                1, chunk_bit_size);
         }
      }

      chunk_start += chunk_bytes;
   }

   nir_def *result =
      nir_extract_bits(b, chunks, num_chunks, 0, num_components, bit_size);
   nir_def_replace(&intr->def, result);
   return true;
}

static bool
lower_global_2x32_store(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *value = intr->src[0].ssa;
   const unsigned bit_size = value->bit_size;
   const unsigned byte_size = bit_size / 8;
   const unsigned num_components = value->num_components;
   const unsigned bytes_written = num_components * byte_size;

   uint32_t align_mul = nir_intrinsic_align_mul(intr);
   uint32_t whole_align_offset = nir_intrinsic_align_offset(intr);
   if (align_mul == 0) {
      align_mul = 1;
      whole_align_offset = 0;
   } else {
      whole_align_offset %= align_mul;
   }

   const uint32_t whole_align = nir_combined_align(align_mul, whole_align_offset);
   const nir_component_mask_t writemask = nir_intrinsic_write_mask(intr);

   if (bit_size == 32 && num_components <= 4 && whole_align >= 4 &&
       writemask == BITFIELD_MASK(num_components))
      return false;

   assert(bit_size >= 8 && byte_size <= sizeof(uint64_t));

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *addr = intr->src[1].ssa;
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);

   BITSET_DECLARE(mask, NIR_MAX_VEC_COMPONENTS * sizeof(uint64_t));
   BITSET_ZERO(mask);

   for (unsigned i = 0; i < num_components; i++) {
      if (writemask & (1u << i)) {
         for (unsigned byte = 0; byte < byte_size; byte++)
            BITSET_SET(mask, i * byte_size + byte);
      }
   }

   while (BITSET_FFS(mask) != 0) {
      const uint32_t chunk_start = BITSET_FFS(mask) - 1;
      uint32_t end;
      for (end = chunk_start + 1; end < bytes_written; end++) {
         if (!BITSET_TEST(mask, end))
            break;
      }

      const uint32_t max_chunk_bytes = end - chunk_start;
      const uint32_t chunk_align_offset =
         (whole_align_offset + chunk_start) % align_mul;
      const uint32_t chunk_align =
         nir_combined_align(align_mul, chunk_align_offset);
      nir_def *chunk_addr = addr_2x32_add_imm(b, addr, chunk_start);

      unsigned chunk_bytes;
      if (chunk_align >= 4 && max_chunk_bytes >= 4) {
         const unsigned chunk_dwords = MIN2(4U, max_chunk_bytes / 4U);
         chunk_bytes = chunk_dwords * 4U;

         nir_def *chunk_data =
            nir_extract_bits(b, &value, 1, chunk_start * 8, chunk_dwords, 32);
         nir_store_global_2x32(b, chunk_data, chunk_addr,
                               .write_mask = BITFIELD_MASK(chunk_dwords),
                               .access = access,
                               .align_mul = chunk_align,
                               .align_offset = 0);
      } else {
         nir_def *aligned_addr =
            chunk_align < 4 ? addr_2x32_align_down(b, chunk_addr, 3) : chunk_addr;
         const unsigned max_pad = chunk_align < 4 ? 4 - chunk_align : 0;
         chunk_bytes = MIN2(max_chunk_bytes, 4U - max_pad);
         const unsigned chunk_bits = chunk_bytes * 8;

         nir_def *data;
         if (chunk_bits == 24) {
            nir_def *bytes =
               nir_extract_bits(b, &value, 1, chunk_start * 8, 3, 8);
            data = nir_pack_bits(b, nir_pad_vector_imm_int(b, bytes, 0, 4), 32);
         } else {
            data = nir_u2u32(
               b, nir_extract_bits(b, &value, 1, chunk_start * 8, 1, chunk_bits));
         }

         const uint32_t mask_imm =
            chunk_bits == 32 ? 0xffffffffu : (1u << chunk_bits) - 1;
         nir_def *iand_mask = nir_imm_int(b, mask_imm);

         if (chunk_align < 4) {
            nir_def *pad = nir_iand_imm(b, nir_channel(b, chunk_addr, 0), 3);
            nir_def *shift = nir_imul_imm(b, pad, 8);
            data = nir_ishl(b, data, shift);
            iand_mask = nir_ishl(b, iand_mask, shift);
         }

         iand_mask = nir_inot(b, iand_mask);

         nir_global_atomic_2x32(b, 32, aligned_addr, iand_mask,
                                .atomic_op = nir_atomic_op_iand,
                                .access = access);
         nir_global_atomic_2x32(b, 32, aligned_addr, data,
                                .atomic_op = nir_atomic_op_ior,
                                .access = access);
      }

      for (unsigned byte = 0; byte < chunk_bytes; byte++)
         BITSET_CLEAR(mask, chunk_start + byte);
   }

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_global_2x32_access_instr(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               UNUSED void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global_2x32:
      return lower_global_2x32_load(b, intr);
   case nir_intrinsic_store_global_2x32:
      return lower_global_2x32_store(b, intr);
   default:
      return false;
   }
}

/**
 * \brief Lowers load_global_2x32 / store_global_2x32 accesses to aligned
 *        32-bit chunks (up to 4 dwords) and read-modify-write atomics for
 *        unaligned or sub-dword stores.
 *
 * \param[in,out] shader NIR shader.
 * \return True if progress was made.
 */
bool pco_nir_lower_global_2x32_access(nir_shader *shader)
{
   return nir_shader_intrinsics_pass(shader,
                                     lower_global_2x32_access_instr,
                                     nir_metadata_control_flow,
                                     NULL);
}
