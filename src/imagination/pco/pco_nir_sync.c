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
#include "nir_deref.h"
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
   /* Device memory modes with coherent loads or stores (Volcanic compute). */
   nir_variable_mode coherent_modes;
};

/* SSBOs and physical pointers can refer to the same memory. */
#define BUFFER_MODES (nir_var_mem_ssbo | nir_var_mem_global)

static bool is_coherent(nir_shader *shader, nir_intrinsic_instr *intr, bool is_deref)
{
   enum gl_access_qualifier access = nir_intrinsic_access(intr);
   if (is_deref) {
      /* The qualifiers may only be on the variable at this point. */
      const nir_variable *var =
         nir_get_binding_variable(shader, nir_chase_binding(intr->src[0]));
      if (var)
         access |= var->data.access;
   }

   return access & (ACCESS_COHERENT | ACCESS_VOLATILE);
}

/* Atomics don't count. They are uncached and complete in order, so they only
 * need ordering against the plain accesses gathered here.
 */
static bool gather_coherent_modes(nir_builder *b,
                                  nir_intrinsic_instr *intr,
                                  void *cb_data)
{
   nir_variable_mode *modes = cb_data;
   nir_variable_mode mode = BUFFER_MODES;
   bool is_deref = true;

   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
      mode = nir_var_image;
      break;

   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
      if (!nir_deref_mode_may_be(nir_src_as_deref(intr->src[0]), BUFFER_MODES))
         return false;
      break;

   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_load_global:
   case nir_intrinsic_store_global:
   case nir_intrinsic_load_global_2x32:
   case nir_intrinsic_store_global_2x32:
      is_deref = false;
      break;

   default:
      return false;
   }

   if (is_coherent(b->shader, intr, is_deref))
      *modes |= mode;

   return false;
}

/**
 * \brief nir_opt_barrier_modes() for Volcanic compute shaders.
 *
 * That pass drops the modes of accesses which are all dominated by the barrier,
 * as if it only had to order this invocation's own accesses. An acquire must
 * also drop texels that other invocations left in the texture cache, so keep
 * the coherent modes of barriers that reach other invocations.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_opt_barrier_modes(nir_shader *shader)
{
   nir_variable_mode coherent_modes = 0;
   nir_shader_intrinsics_pass(shader,
                              gather_coherent_modes,
                              nir_metadata_all,
                              &coherent_modes);
   if (!coherent_modes)
      return nir_opt_barrier_modes(shader);

   struct saved_barrier {
      nir_intrinsic_instr *intr;
      nir_variable_mode modes;
      mesa_scope scope;
   };
   struct util_dynarray saved = UTIL_DYNARRAY_INIT;

   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_barrier ||
                nir_intrinsic_memory_scope(intr) < SCOPE_WORKGROUP)
               continue;

            struct saved_barrier barrier = {
               .intr = intr,
               .modes = nir_intrinsic_memory_modes(intr) & coherent_modes,
               .scope = nir_intrinsic_memory_scope(intr),
            };
            if (barrier.modes)
               util_dynarray_append(&saved, barrier);
         }
      }
   }

   bool progress = nir_opt_barrier_modes(shader);

   util_dynarray_foreach (&saved, struct saved_barrier, barrier) {
      nir_intrinsic_set_memory_modes(
         barrier->intr,
         nir_intrinsic_memory_modes(barrier->intr) | barrier->modes);
      nir_intrinsic_set_memory_scope(barrier->intr, barrier->scope);
   }
   util_dynarray_fini(&saved);

   return progress;
}

static bool instr_is_shared_atomic(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_shared_atomic ||
       intr->intrinsic == nir_intrinsic_shared_atomic_swap)
      return true;

   if (intr->intrinsic == nir_intrinsic_deref_atomic ||
       intr->intrinsic == nir_intrinsic_deref_atomic_swap) {
      return nir_deref_mode_is(nir_src_as_deref(intr->src[0]),
                               nir_var_mem_shared);
   }

   return false;
}

static bool instr_is_shared_read(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_shared)
      return true;

   if (intr->intrinsic == nir_intrinsic_load_deref) {
      return nir_deref_mode_is(nir_src_as_deref(intr->src[0]),
                               nir_var_mem_shared);
   }

   return false;
}

static bool instr_is_shared_store(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_store_shared)
      return true;

   if (intr->intrinsic == nir_intrinsic_store_deref) {
      return nir_deref_mode_is(nir_src_as_deref(intr->src[0]),
                               nir_var_mem_shared);
   }

   return false;
}

static bool instr_is_workgroup_barrier(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return (intr->intrinsic == nir_intrinsic_barrier &&
           nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP) ||
          (intr->intrinsic == nir_intrinsic_mutex_pco &&
           nir_intrinsic_mutex_id_pco(intr) == PCO_MUTEX_ID_BARRIER);
}

static bool cf_walk_forward_no_shared_read(nir_cf_node *start_node,
                                         bool *hit_barrier,
                                         unsigned depth)
{
   if (depth > 4U)
      return false;

   for (nir_cf_node *node = start_node;
        node != NULL;
        node = nir_cf_node_next(node)) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr (instr, blk) {
            if (instr_is_shared_read(instr))
               return false;
            if (instr_is_workgroup_barrier(instr)) {
               *hit_barrier = true;
               return true;
            }
         }
         continue;
      }

      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         bool then_bar = false;
         bool else_bar = false;
         if (!cf_walk_forward_no_shared_read(
                &nir_if_first_then_block(nif)->cf_node, &then_bar, depth + 1U) ||
             !cf_walk_forward_no_shared_read(
                &nir_if_first_else_block(nif)->cf_node, &else_bar, depth + 1U))
            return false;
         if (then_bar && else_bar) {
            *hit_barrier = true;
            return true;
         }
         continue;
      }

      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_continue_construct(loop))
            return false;
         bool loop_bar = false;
         if (!cf_walk_forward_no_shared_read(
                &nir_loop_first_block(loop)->cf_node, &loop_bar, depth + 1U))
            return false;
         continue;
      }

      return false;
   }

   nir_cf_node *parent = start_node ? start_node->parent : NULL;
   if (parent && parent->type == nir_cf_node_if)
      return cf_walk_forward_no_shared_read(nir_cf_node_next(parent),
                                            hit_barrier, depth);
   if (parent && parent->type == nir_cf_node_loop) {
      nir_loop *loop = nir_cf_node_as_loop(parent);
      if (nir_loop_has_continue_construct(loop))
         return false;
      /* Verify the loop header/body before start_node has no shared reads
       * reachable across the backedge before hitting a workgroup barrier.
       */
      for (nir_cf_node *n = &nir_loop_first_block(loop)->cf_node;
           n != NULL && n != start_node;
           n = nir_cf_node_next(n)) {
         if (n->type == nir_cf_node_block) {
            nir_foreach_instr (instr, nir_cf_node_as_block(n)) {
               if (instr_is_shared_read(instr))
                  return false;
               if (instr_is_workgroup_barrier(instr)) {
                  *hit_barrier = true;
                  return true;
               }
            }
         } else {
            return false;
         }
      }
      return cf_walk_forward_no_shared_read(nir_cf_node_next(parent),
                                            hit_barrier, depth + 1U);
   }
   if (parent && parent->type == nir_cf_node_function)
      return true;

   return false;
}

static bool volcanic_atomic_barrier_is_redundant(nir_intrinsic_instr *intr)
{
   if (nir_intrinsic_execution_scope(intr) != SCOPE_NONE ||
       nir_intrinsic_memory_modes(intr) != nir_var_mem_shared ||
       nir_intrinsic_memory_scope(intr) > SCOPE_WORKGROUP)
      return false;

   const unsigned sem = nir_intrinsic_memory_semantics(intr);
   if (sem == NIR_MEMORY_RELEASE) {
      for (nir_instr *next = nir_instr_next(&intr->instr);
           next != NULL;
           next = nir_instr_next(next)) {
         if (instr_is_shared_atomic(next))
            return true;
         if (instr_is_shared_read(next) || instr_is_shared_store(next))
            return false;
         if (next->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(next)->intrinsic == nir_intrinsic_barrier)
            return false;
      }
      return false;
   }

   if (sem == NIR_MEMORY_ACQUIRE) {
      bool preceded_by_atomic = false;
      for (nir_instr *prev = nir_instr_prev(&intr->instr);
           prev != NULL;
           prev = nir_instr_prev(prev)) {
         if (instr_is_shared_atomic(prev)) {
            preceded_by_atomic = true;
            break;
         }
         if (instr_is_shared_read(prev) || instr_is_shared_store(prev) ||
             instr_is_workgroup_barrier(prev))
            return false;
      }
      if (!preceded_by_atomic)
         return false;

      for (nir_instr *next = nir_instr_next(&intr->instr);
           next != NULL;
           next = nir_instr_next(next)) {
         if (instr_is_shared_read(next))
            return false;
         if (instr_is_workgroup_barrier(next))
            return true;
      }

      nir_block *blk = intr->instr.block;
      nir_cf_node *next_cf = nir_cf_node_next(&blk->cf_node);
      bool hit_barrier = false;
      if (next_cf)
         return cf_walk_forward_no_shared_read(next_cf, &hit_barrier, 0U);

      nir_cf_node *parent = blk->cf_node.parent;
      if (parent && parent->type == nir_cf_node_if)
         return cf_walk_forward_no_shared_read(nir_cf_node_next(parent),
                                               &hit_barrier, 0U);
      return parent && parent->type == nir_cf_node_function;
   }

   return false;
}

/* Drop texels cached before the stores of other invocations arrived. This must
 * follow both the store drain and the workgroup rendezvous, if any.
 */
static void invalidate_images(nir_builder *b)
{
   nir_barrier(b,
               .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_ACQUIRE,
               .memory_modes = nir_var_image);
}

/* Coherent image accesses, as arrays of nir_intrinsic_instr pointers. */
struct image_accesses {
   struct util_dynarray loads;
   struct util_dynarray stores;
};

/* Unlike in gather_coherent_modes(), atomics count as stores here: a later load
 * can still hit an old texel in the texture cache.
 */
static bool gather_coherent_image_accesses(nir_builder *b,
                                           nir_intrinsic_instr *intr,
                                           void *cb_data)
{
   struct image_accesses *accesses = cb_data;

   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
      if (is_coherent(b->shader, intr, true))
         util_dynarray_append(&accesses->loads, intr);
      break;

   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      if (is_coherent(b->shader, intr, true))
         util_dynarray_append(&accesses->stores, intr);
      break;

   default:
      break;
   }

   return false;
}

static bool may_access_same_image(nir_intrinsic_instr *a, nir_intrinsic_instr *b)
{
   nir_deref_instr *a_deref = nir_src_as_deref(a->src[0]);
   nir_deref_instr *b_deref = nir_src_as_deref(b->src[0]);
   const nir_variable *a_var = nir_deref_instr_get_variable(a_deref);
   const nir_variable *b_var = nir_deref_instr_get_variable(b_deref);

   /* Different SPIR-V variables only alias if both are decorated Aliased, which
    * nir_compare_derefs() does not check for images.
    */
   if (a_var && b_var && a_var != b_var)
      return !((a_var->data.access | b_var->data.access) & ACCESS_RESTRICT);

   return nir_compare_derefs(a_deref, b_deref) & nir_derefs_may_alias_bit;
}

static bool any_may_access_same_image(const struct util_dynarray *stores,
                                      const struct util_dynarray *loads)
{
   util_dynarray_foreach (stores, nir_intrinsic_instr *, store) {
      util_dynarray_foreach (loads, nir_intrinsic_instr *, load) {
         if (may_access_same_image(*store, *load))
            return true;
      }
   }

   return false;
}

static bool is_image_rendezvous(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP &&
          nir_intrinsic_memory_scope(intr) >= SCOPE_WORKGROUP &&
          (nir_intrinsic_memory_semantics(intr) & NIR_MEMORY_ACQUIRE) &&
          (nir_intrinsic_memory_modes(intr) & nir_var_image);
}

/**
 * \brief Gathers the coherent image accesses on one side of a barrier.
 *
 * The forward search stops at the next workgroup rendezvous on image memory. All
 * invocations run that one too, so it can flush on behalf of this barrier.
 *
 * \param[in] b NIR builder.
 * \param[in] barrier Barrier to start from.
 * \param[in] backwards True to gather what may run before the barrier, false to
 *                      gather what may run after it.
 * \param[in,out] accesses Accesses found.
 */
static void gather_from_barrier(nir_builder *b,
                                nir_intrinsic_instr *barrier,
                                bool backwards,
                                struct image_accesses *accesses)
{
   nir_block *block = barrier->instr.block;
   nir_function_impl *impl = nir_cf_node_get_function(&block->cf_node);
   nir_metadata_require(impl, nir_metadata_block_index);

   BITSET_WORD *visited =
      rzalloc_array(NULL, BITSET_WORD, BITSET_WORDS(impl->num_blocks));
   struct util_dynarray stack = UTIL_DYNARRAY_INIT;
   nir_instr *instr = backwards ? nir_instr_prev(&barrier->instr)
                                : nir_instr_next(&barrier->instr);

   while (block) {
      bool stop = false;
      while (instr && !stop) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            gather_coherent_image_accesses(b, intr, accesses);
            stop = !backwards && is_image_rendezvous(intr);
         }
         instr = backwards ? nir_instr_prev(instr) : nir_instr_next(instr);
      }

      if (backwards) {
         nir_foreach_pred (pred, block)
            util_dynarray_append(&stack, pred);
      } else if (!stop) {
         for (unsigned i = 0; i < ARRAY_SIZE(block->successors); ++i) {
            if (block->successors[i] && block->successors[i] != impl->end_block)
               util_dynarray_append(&stack, block->successors[i]);
         }
      }

      /* The barrier's own block is only marked once a loop leads back to it, as
       * the first visit skips the instructions on its other side.
       */
      block = NULL;
      while (!block && util_dynarray_contains(&stack, nir_block *)) {
         nir_block *next = util_dynarray_pop(&stack, nir_block *);
         if (!BITSET_TEST(visited, next->index))
            block = next;
      }
      if (block) {
         BITSET_SET(visited, block->index);
         instr = backwards ? nir_block_last_instr(block)
                           : nir_block_first_instr(block);
      }
   }

   util_dynarray_fini(&stack);
   ralloc_free(visited);
}

static void image_accesses_fini(struct image_accesses *accesses)
{
   util_dynarray_fini(&accesses->loads);
   util_dynarray_fini(&accesses->stores);
}

static bool widen_image_barrier(nir_builder *b,
                                nir_intrinsic_instr *intr,
                                void *cb_data)
{
   const struct image_accesses *all = cb_data;

   if (intr->intrinsic != nir_intrinsic_barrier ||
       nir_intrinsic_memory_scope(intr) != SCOPE_WORKGROUP ||
       !(nir_intrinsic_memory_modes(intr) & nir_var_image))
      return false;

   struct image_accesses before = { UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT };
   struct image_accesses after = { UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT };
   gather_from_barrier(b, intr, true, &before);
   gather_from_barrier(b, intr, false, &after);

   /* Without a rendezvous, the storing and the loading invocations can use
    * different barriers, so only one of the accesses has to be next to this one.
    */
   const bool widen =
      nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP
         ? any_may_access_same_image(&before.stores, &after.loads)
         : any_may_access_same_image(&before.stores, &all->loads) ||
              any_may_access_same_image(&all->stores, &after.loads);
   if (widen) {
      nir_intrinsic_set_memory_scope(intr, SCOPE_QUEUE_FAMILY);

      /* The load often follows at once, and may then still hit an old texel
       * after a single invalidate. A second one makes that far less likely, but
       * is not a guarantee. Only loads that bypass the texture cache would be.
       */
      b->cursor = nir_after_instr(&intr->instr);
      invalidate_images(b);
   }

   image_accesses_fini(&before);
   image_accesses_fini(&after);
   return widen;
}

/**
 * \brief Widens workgroup barriers that make coherent image stores visible.
 *
 * Image loads go through the texture cache even within one workgroup, so
 * groupMemoryBarrier() then needs a flush like a wider barrier. Leave it alone
 * unless it is between a coherent store and a coherent load of what may be
 * the same image. Single-pass downsamplers use it after every mip, but pass
 * texels on in shared memory. They only load one coherent mip, which is stored
 * after all of those barriers.
 *
 * This must run once, after nir_opt_combine_barriers has merged
 * groupMemoryBarrier() with barrier() and before pco_nir_lower_barriers.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_widen_image_barriers(nir_shader *shader)
{
   struct image_accesses all = { UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT };
   nir_shader_intrinsics_pass(shader,
                              gather_coherent_image_accesses,
                              nir_metadata_all,
                              &all);

   bool progress = false;
   if (any_may_access_same_image(&all.stores, &all.loads))
      progress = nir_shader_intrinsics_pass(shader,
                                            widen_image_barrier,
                                            nir_metadata_control_flow,
                                            &all);

   image_accesses_fini(&all);
   return progress;
}

/**
 * \brief Splits the cross-workgroup part out of a Volcanic compute barrier.
 *
 * Coherent accesses bypass or write through the MCU, but a store can still be
 * in flight when a later atomic lands, and image loads go through the texture
 * cache. Emit barriers that keep a memory scope above workgroup for those; they
 * become DMA.MEMBARRIERs. Every other barrier is limited to workgroup scope.
 *
 * \param[in] b NIR builder.
 * \param[in,out] intr Barrier, left with the modes that still need lowering.
 * \param[in] ctx Barrier lowering context.
 * \param[out] invalidate Whether the texture cache must be invalidated once the
 *                        barrier has completed.
 * \return True if progress was made.
 */
static bool split_device_barrier(nir_builder *b,
                                 nir_intrinsic_instr *intr,
                                 const struct pco_barrier_ctx *ctx,
                                 bool *invalidate)
{
   const mesa_scope mem_scope = nir_intrinsic_memory_scope(intr);
   if (mem_scope <= SCOPE_WORKGROUP)
      return false;

   const nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
   const nir_memory_semantics sem = nir_intrinsic_memory_semantics(intr);
   const nir_variable_mode device_modes = nir_var_image | BUFFER_MODES;

   nir_intrinsic_set_memory_scope(intr, SCOPE_WORKGROUP);
   if (!(modes & ctx->coherent_modes) || !(sem & NIR_MEMORY_ACQ_REL))
      return true;

   b->cursor = nir_before_instr(&intr->instr);
   nir_barrier(b,
               .execution_scope = SCOPE_NONE,
               .memory_scope = mem_scope,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = modes & device_modes);
   nir_intrinsic_set_memory_modes(intr, modes & ~device_modes);

   *invalidate = (sem & NIR_MEMORY_ACQUIRE) &&
                 (modes & ctx->coherent_modes & nir_var_image);
   return true;
}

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

   bool progress = false;
   bool invalidate = false;
   if (ctx->is_volcanic && info->stage == MESA_SHADER_COMPUTE) {
      progress = split_device_barrier(b, intr, ctx, &invalidate);
      if (invalidate) {
         b->cursor = nir_after_instr(&intr->instr);
         invalidate_images(b);
      }
   }

   unsigned wg_size = info->workgroup_size[0] * info->workgroup_size[1] *
                      info->workgroup_size[2];

   const bool single_slot =
      (info->stage == MESA_SHADER_FRAGMENT ||
       info->stage == MESA_SHADER_VERTEX) ||
      (wg_size <= ctx->max_instances &&
       (!ctx->is_volcanic || (wg_size && !info->workgroup_size_variable)));
   if (single_slot || exec_scope == SCOPE_NONE ||
       exec_scope == SCOPE_SUBGROUP) {
      /* A single slot executes in lockstep, but its spilled shared stores
       * still need a memory fence before peer lanes read them. Keep the
       * barrier visible to NIR memory optimizations until PCO translation,
       * except for redundant SPIR-V acquire/release wrappers around coherent
       * global_shmem atomics on multi-slot Volcanic workgroups.
       */
      if (ctx->is_volcanic &&
          (info->stage == MESA_SHADER_COMPUTE ||
           info->stage == MESA_SHADER_FRAGMENT ||
           info->stage == MESA_SHADER_VERTEX) &&
          (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared) &&
          (single_slot || !volcanic_atomic_barrier_is_redundant(intr)))
         return progress;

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

   if (is_volcanic && shader->info.stage == MESA_SHADER_COMPUTE)
      nir_shader_intrinsics_pass(shader,
                                 gather_coherent_modes,
                                 nir_metadata_all,
                                 &ctx.coherent_modes);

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
};

static bool
lower_usclib_atomic(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct pco_atomic_ctx *ctx = cb_data;

   if (intr->intrinsic != nir_intrinsic_ssbo_atomic_swap &&
       intr->intrinsic != nir_intrinsic_global_atomic_swap_pco)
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
   };

   bool progress = false;

   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_global_atomic_intrinsic,
                                          nir_metadata_control_flow,
                                          NULL);
   /* Volcanic supports native DMA.ATOM32 compare-exchange for both address
    * forms. The per-instance mutex loop can lock up a CDM task there.
    */
   if (!is_volcanic)
      progress |= nir_shader_intrinsics_pass(shader,
                                             lower_usclib_atomic,
                                             nir_metadata_none,
                                             &ctx);

   return progress;
}

struct subgroup_state {
   unsigned subgroup_size;
   unsigned hw_subgroup_size;
   unsigned ballot_components;
   bool is_volcanic;
   nir_variable *per_subgroup_var;
   nir_variable *per_subgroup_ballot_var;
   nir_variable *per_invoc_var;
   nir_variable *per_invoc_pair_var;
   nir_variable *per_subgroup_vec4_var;
   nir_variable *per_invoc_vec4_var;
   nir_variable *per_subgroup_vec8_var;
   nir_variable *per_invoc_vec8_var;
};

static unsigned
subgroup_num_invocations(const nir_shader *shader,
                         const struct subgroup_state *state)
{
   const struct shader_info *info = &shader->info;
   if (info->stage != MESA_SHADER_COMPUTE)
      return state->is_volcanic ? state->hw_subgroup_size : state->subgroup_size;

   unsigned num_invocations =
      info->workgroup_size[0] *
      info->workgroup_size[1] *
      info->workgroup_size[2];

   return num_invocations ? num_invocations : state->subgroup_size;
}

static inline nir_def *
volcanic_task_base(nir_builder *b, const struct subgroup_state *state)
{
   const struct shader_info *info = &b->shader->info;
   if (info->stage != MESA_SHADER_COMPUTE)
      return nir_imm_int(b, 0);

   if (!info->workgroup_size_variable &&
       subgroup_num_invocations(b->shader, state) <= state->hw_subgroup_size)
      return nir_imm_int(b, 0);

   return nir_iand_imm(b,
                       nir_load_local_invocation_index(b),
                       ~(state->hw_subgroup_size - 1U));
}

static inline nir_def *
volcanic_is_task_elected(nir_builder *b)
{
   nir_def *inv = nir_load_instance_num_pco(b);
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      /* On Volcanic DXT-48-1536, fragment helper/demoted invocations stay in
       * EXEC_MASK for ALU/SETL yet have DMA.ST suppressed by hardware. Elect
       * the lowest non-helper active lane so scratch init/reduction stores
       * always commit.
       */
      nir_def *not_helper = nir_inot(b, nir_is_helper_invocation(b, 1));
      nir_variable *res =
         nir_local_variable_create(b->impl, glsl_bool_type(), "fs_is_elected");
      nir_store_var(b, res, nir_imm_false(b), 1);
      nir_if *nif = nir_push_if(b, not_helper);
      {
         nir_store_var(b, res, nir_ieq(b, inv, nir_first_invocation(b)), 1);
      }
      nir_pop_if(b, nif);
      return nir_load_var(b, res);
   }
   return nir_ieq(b, inv, nir_first_invocation(b));
}

static nir_variable *
subgroup_var(nir_shader *shader, struct subgroup_state *state, bool per_invoc)
{
   unsigned num_invocations = subgroup_num_invocations(shader, state);
   unsigned align = state->is_volcanic ? state->hw_subgroup_size
                                       : state->subgroup_size;
   unsigned num_invocations_aligned = ALIGN_POT(num_invocations, align);
   unsigned num_subgroups =
      DIV_ROUND_UP(num_invocations_aligned, state->subgroup_size);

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
    * aligned to the hardware task size (Volcanic) or subgroup size.
    */
   if (!state->per_invoc_var) {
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
      unsigned align = state->is_volcanic ? state->hw_subgroup_size
                                          : state->subgroup_size;
      unsigned num_invocations_aligned = ALIGN_POT(num_invocations, align);
      unsigned num_subgroups =
         DIV_ROUND_UP(num_invocations_aligned, state->subgroup_size);
      const glsl_type *var_type =
         state->is_volcanic
            ? glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT,
                                               state->ballot_components),
                              num_subgroups, 0)
            : glsl_array_type(glsl_uint_type(),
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

static nir_variable *
subgroup_vec_var(nir_shader *shader,
                 struct subgroup_state *state,
                 bool per_invoc,
                 unsigned vec4_slots)
{
   assert(vec4_slots == 1U || vec4_slots == 2U);
   unsigned num_invocations = subgroup_num_invocations(shader, state);
   unsigned num_subgroups = DIV_ROUND_UP(num_invocations, state->subgroup_size);
   nir_variable **slot =
      per_invoc ? (vec4_slots == 2U ? &state->per_invoc_vec8_var
                                    : &state->per_invoc_vec4_var)
                : (vec4_slots == 2U ? &state->per_subgroup_vec8_var
                                    : &state->per_subgroup_vec4_var);
   if (!*slot) {
      unsigned count =
         per_invoc ? ALIGN_POT(num_invocations, state->subgroup_size)
                   : num_subgroups;
      const char *name =
         per_invoc ? (vec4_slots == 2U ? "per_invoc_vec8_var"
                                       : "per_invoc_vec4_var")
                   : (vec4_slots == 2U ? "per_subgroup_vec8_var"
                                       : "per_subgroup_vec4_var");
      const glsl_type *var_type =
         glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 4),
                         count * vec4_slots,
                         0);
      *slot = nir_variable_create(shader, nir_var_mem_shared, var_type, name);
   }
   return *slot;
}

static nir_deref_instr *
volcanic_shared_vec_deref(nir_builder *b,
                          nir_deref_instr *base,
                          nir_def *idx,
                          unsigned count)
{
   nir_deref_instr *deref = nir_build_deref_array(b, base, idx);
   if (count < 4U)
      deref = nir_build_deref_cast(b, &deref->def, nir_var_mem_shared,
                                   glsl_vector_type(GLSL_TYPE_UINT, count), 16);
   return deref;
}

static inline nir_def *
subgroup_id_val(nir_builder *b, const struct subgroup_state *state)
{
   const struct shader_info *info = &b->shader->info;
   if (info->stage != MESA_SHADER_COMPUTE) {
      if (state->is_volcanic && state->subgroup_size < state->hw_subgroup_size)
         return nir_udiv_imm(b, nir_load_instance_num_pco(b),
                             state->subgroup_size);
      return nir_imm_int(b, 0);
   }

   if (state->is_volcanic && !info->workgroup_size_variable &&
       subgroup_num_invocations(b->shader, state) <= state->subgroup_size)
      return nir_imm_int(b, 0);

   return nir_udiv_imm(b,
                       nir_load_local_invocation_index(b),
                       state->subgroup_size);
}

static inline nir_def *
subgroup_invocation_id(nir_builder *b, const struct subgroup_state *state)
{
   if (b->shader->info.stage == MESA_SHADER_COMPUTE) {
      const struct shader_info *info = &b->shader->info;
      if (state->is_volcanic && !info->workgroup_size_variable &&
          subgroup_num_invocations(b->shader, state) <= state->subgroup_size)
         return nir_load_local_invocation_index(b);
      return nir_iand_imm(b,
                          nir_load_local_invocation_index(b),
                          state->subgroup_size - 1U);
   }

   nir_def *inst = nir_load_instance_num_pco(b);
   if (state->is_volcanic && state->subgroup_size < state->hw_subgroup_size)
      return nir_iand_imm(b, inst, state->subgroup_size - 1U);
   return inst;
}

static inline void
volcanic_subgroup_barrier(nir_builder *b)
{
   nir_barrier(b,
               .execution_scope = SCOPE_SUBGROUP,
               .memory_scope = SCOPE_SUBGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

static void
volcanic_init_invoc_var_range(nir_builder *b,
                              nir_variable *var,
                              nir_def *base,
                              unsigned count,
                              nir_def *init_val_u32,
                              nir_def *is_elected)
{
   nir_deref_instr *base_deref = nir_build_deref_var(b, var);
   nir_variable *idx_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "sg_init_i");
   nir_store_var(b, idx_var, nir_imm_int(b, 0), 1);
   /* Each store fills four scalar slots or two pairs of low/high words. */
   assert(init_val_u32->num_components == 1 || init_val_u32->num_components == 2);
   const unsigned slots = 4 / init_val_u32->num_components;
   nir_def *splat4 =
      slots == 4 ? nir_replicate(b, init_val_u32, 4)
                 : nir_swizzle(b, init_val_u32, (unsigned[]){ 0, 1, 0, 1 }, 4);

   nir_loop *init_loop = nir_push_loop(b);
   init_loop->control = nir_loop_control_dont_unroll;
   {
      nir_def *off = nir_load_var(b, idx_var);
      nir_break_if(b, nir_uge_imm(b, off, count));

      nir_if *nif = nir_push_if(b, is_elected);
      {
         nir_def *iter_base = nir_iadd(b, base, off);
         for (unsigned u = 0; u < 4U; ++u) {
            nir_def *idx = u ? nir_iadd_imm(b, iter_base, u * slots) : iter_base;
            nir_deref_instr *elem = nir_build_deref_array(b, base_deref, idx);
            nir_deref_instr *vec4_deref =
               nir_build_deref_cast(b,
                                    &elem->def,
                                    nir_var_mem_shared,
                                    glsl_vector_type(GLSL_TYPE_UINT, 4),
                                    16);
            nir_store_deref(b, vec4_deref, splat4, 0xf);
         }
      }
      nir_pop_if(b, nif);

      nir_store_var(b, idx_var, nir_iadd_imm(b, off, 4 * slots), 1);
   }
   nir_pop_loop(b, init_loop);

   volcanic_subgroup_barrier(b);
}

static void
volcanic_init_invoc_var(nir_builder *b,
                        nir_variable *var,
                        nir_def *subgroup_base,
                        nir_def *init_val_u32,
                        nir_def *is_elected,
                        const struct subgroup_state *state)
{
   volcanic_init_invoc_var_range(b, var, subgroup_base, state->subgroup_size,
                                 init_val_u32, is_elected);
}

static nir_def *
volcanic_load_u32_burst(nir_builder *b,
                        nir_deref_instr *base_deref,
                        nir_def *offset,
                        unsigned count)
{
   nir_deref_instr *elem = nir_build_deref_array(b, base_deref, offset);
   if (count == 1U)
      return nir_load_deref_with_access(b, elem, ACCESS_COHERENT);

   nir_deref_instr *burst =
      nir_build_deref_cast(b,
                           &elem->def,
                           nir_var_mem_shared,
                           glsl_vector_type(GLSL_TYPE_UINT, count),
                           count * 4U);
   return nir_load_deref_with_access(b, burst, ACCESS_COHERENT);
}

static inline unsigned
pack_val_dword_count(const nir_def *val)
{
   if (val->bit_size == 1U)
      return 1U;
   if (val->bit_size == 64U)
      return val->num_components * 2U;
   return DIV_ROUND_UP(val->num_components * val->bit_size, 32U);
}

static void
pack_val_to_u32_words(nir_builder *b,
                      nir_def *val,
                      nir_def **words_out,
                      unsigned *num_words_out)
{
   const unsigned comps = val->num_components;
   const unsigned bs = val->bit_size;

   if (bs == 32U) {
      for (unsigned c = 0; c < comps; ++c)
         words_out[c] = nir_channel(b, val, c);
      *num_words_out = comps;
      return;
   }

   if (bs == 64U) {
      for (unsigned c = 0; c < comps; ++c) {
         nir_def *v64 = nir_channel(b, val, c);
         nir_def *u2 = nir_unpack_64_2x32(b, v64);
         words_out[c * 2U] = nir_channel(b, u2, 0);
         words_out[c * 2U + 1U] = nir_channel(b, u2, 1);
      }
      *num_words_out = comps * 2U;
      return;
   }

   if (bs == 1U) {
      nir_def *acc = nir_b2i32(b, nir_channel(b, val, 0));
      for (unsigned c = 1; c < comps; ++c) {
         nir_def *bit = nir_ishl_imm(b, nir_b2i32(b, nir_channel(b, val, c)), c);
         acc = nir_ior(b, acc, bit);
      }
      words_out[0] = acc;
      *num_words_out = 1U;
      return;
   }

   if (bs == 16U) {
      unsigned nw = DIV_ROUND_UP(comps, 2U);
      for (unsigned w = 0; w < nw; ++w) {
         nir_def *lo = nir_u2u32(b, nir_channel(b, val, w * 2U));
         if (w * 2U + 1U < comps) {
            nir_def *hi =
               nir_ishl_imm(b, nir_u2u32(b, nir_channel(b, val, w * 2U + 1U)), 16);
            words_out[w] = nir_ior(b, lo, hi);
         } else {
            words_out[w] = lo;
         }
      }
      *num_words_out = nw;
      return;
   }

   assert(bs == 8U);
   nir_def *acc = nir_u2u32(b, nir_channel(b, val, 0));
   for (unsigned c = 1; c < comps; ++c) {
      nir_def *shifted =
         nir_ishl_imm(b, nir_u2u32(b, nir_channel(b, val, c)), c * 8U);
      acc = nir_ior(b, acc, shifted);
   }
   words_out[0] = acc;
   *num_words_out = 1U;
}

static nir_def *
unpack_u32_words_to_val(nir_builder *b,
                        nir_def *const *words,
                        unsigned comps,
                        unsigned bit_size)
{
   if (bit_size == 32U)
      return comps == 1U ? words[0] : nir_vec(b, (nir_def **)words, comps);

   if (bit_size == 64U) {
      nir_def *ch[4];
      assert(comps <= ARRAY_SIZE(ch));
      for (unsigned c = 0; c < comps; ++c)
         ch[c] = nir_pack_64_2x32_split(b, words[c * 2U], words[c * 2U + 1U]);
      return comps == 1U ? ch[0] : nir_vec(b, ch, comps);
   }

   if (bit_size == 1U) {
      nir_def *ch[4];
      assert(comps <= ARRAY_SIZE(ch));
      for (unsigned c = 0; c < comps; ++c) {
         nir_def *shifted = c ? nir_ushr_imm(b, words[0], c) : words[0];
         ch[c] = nir_i2b(b, nir_iand_imm(b, shifted, 1));
      }
      return comps == 1U ? ch[0] : nir_vec(b, ch, comps);
   }

   if (bit_size == 16U) {
      nir_def *ch[4];
      assert(comps <= ARRAY_SIZE(ch));
      for (unsigned c = 0; c < comps; ++c) {
         nir_def *w = words[c / 2U];
         nir_def *shifted = (c & 1U) ? nir_ushr_imm(b, w, 16) : w;
         ch[c] = nir_u2u16(b, shifted);
      }
      return comps == 1U ? ch[0] : nir_vec(b, ch, comps);
   }

   assert(bit_size == 8U);
   nir_def *ch[4];
   assert(comps <= ARRAY_SIZE(ch));
   for (unsigned c = 0; c < comps; ++c) {
      nir_def *shifted = c ? nir_ushr_imm(b, words[0], c * 8U) : words[0];
      ch[c] = nir_u2u8(b, shifted);
   }
   return comps == 1U ? ch[0] : nir_vec(b, ch, comps);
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
   nir_def *value = intr->src[0].ssa;
   nir_def *invoc = intr->src[1].ssa;
   unsigned bit_size = value->bit_size;

   if (state->is_volcanic) {
      nir_def *words[4] = { NULL };
      unsigned num_words = 0;
      pack_val_to_u32_words(b, value, words, &num_words);
      assert(num_words <= 4U);

      nir_def *subgroup_id = subgroup_id_val(b, state);
      nir_def *invocation_id = subgroup_invocation_id(b, state);

      nir_variable *var = subgroup_vec_var(b->shader, state, false, 1U);
      nir_deref_instr *cast =
         volcanic_shared_vec_deref(b, nir_build_deref_var(b, var),
                                   subgroup_id, num_words);
      nir_def *packed =
         num_words == 1U ? words[0] : nir_vec(b, words, num_words);

      nir_if *nif = nir_push_if(b, nir_ieq(b, invoc, invocation_id));
      {
         nir_store_deref(b, cast, packed, BITFIELD_MASK(num_words));
      }
      nir_pop_if(b, nif);

      volcanic_subgroup_barrier(b);

      nir_def *loaded = nir_load_deref(b, cast);
      nir_def *out_words[4];
      for (unsigned w = 0; w < num_words; ++w)
         out_words[w] = num_words == 1U ? loaded : nir_channel(b, loaded, w);
      return unpack_u32_words_to_val(b, out_words, value->num_components, bit_size);
   }

   nir_def *subgroup_id =
      nir_udiv_imm(b,
                   nir_load_local_invocation_index(b),
                   state->subgroup_size);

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

static inline nir_def *
do_reduction_op(nir_builder *b, nir_op op, nir_def *accum, nir_def *value);

static inline nir_def *
combine_tree(nir_builder *b, nir_op op, nir_def **vals, unsigned count)
{
   assert(util_is_power_of_two_nonzero(count));
   for (unsigned n = count; n > 1U; n >>= 1U) {
      unsigned half = n >> 1U;
      for (unsigned i = 0; i < half; ++i)
         vals[i] = do_reduction_op(b, op, vals[i], vals[i + half]);
   }
   return vals[0];
}

static nir_def *
lower_ballot_volcanic_val(nir_builder *b,
                          nir_def *cond,
                          struct subgroup_state *state)
{
   const bool sub_sg = state->subgroup_size < state->hw_subgroup_size;
   nir_def *subgroup_id = subgroup_id_val(b, state);
   nir_def *invoc = subgroup_invocation_id(b, state);
   nir_def *is_elected =
      (sub_sg || b->shader->info.stage == MESA_SHADER_FRAGMENT)
         ? volcanic_is_task_elected(b)
         : nir_ieq(b, invoc, nir_first_invocation(b));

   nir_variable *inv_var = subgroup_var(b->shader, state, true);
   nir_deref_instr *inv_base = nir_build_deref_var(b, inv_var);
   nir_def *init_base =
      sub_sg ? volcanic_task_base(b, state)
             : nir_imul_imm(b, subgroup_id, state->subgroup_size);
   unsigned init_count = sub_sg ? state->hw_subgroup_size : state->subgroup_size;

   volcanic_init_invoc_var_range(b,
                                 inv_var,
                                 init_base,
                                 init_count,
                                 nir_imm_int(b, 0),
                                 is_elected);

   nir_def *lane_idx =
      sub_sg ? (b->shader->info.stage == MESA_SHADER_COMPUTE
                   ? nir_load_local_invocation_index(b)
                   : nir_load_instance_num_pco(b))
             : nir_iadd(b, init_base, invoc);
   nir_def *bit_mask =
      nir_ishl(b, nir_b2i32(b, cond), nir_iand_imm(b, invoc, 31));
   nir_deref_instr *lane_deref = nir_build_deref_array(b, inv_base, lane_idx);
   nir_store_deref(b, lane_deref, bit_mask, 1);

   volcanic_subgroup_barrier(b);

   nir_variable *ballot_var = subgroup_ballot_var(b->shader, state);
   nir_deref_instr *ballot_base = nir_build_deref_var(b, ballot_var);
   nir_deref_instr *ballot_elem =
      nir_build_deref_array(b, ballot_base, subgroup_id);

   /* Reduce 128 lanes across 4 32-lane words in MCU-L1 using 4x LD8 bursts per
    * word inside one task-elected lane, then broadcast per API subgroup.
    */
   nir_if *nif = nir_push_if(b, is_elected);
   {
      nir_def *words[4];
      for (unsigned c = 0; c < 4U; ++c) {
         nir_def *word_vals[4];
         for (unsigned o = 0; o < 4U; ++o) {
            nir_def *off =
               nir_iadd_imm(b, init_base, c * 32U + o * 8U);
            nir_def *ld8 = volcanic_load_u32_burst(b, inv_base, off, 8U);
            nir_def *ch[8];
            for (unsigned j = 0; j < 8U; ++j)
               ch[j] = nir_channel(b, ld8, j);
            word_vals[o] = combine_tree(b, nir_op_ior, ch, 8U);
         }
         words[c] = combine_tree(b, nir_op_ior, word_vals, 4U);
      }
      if (!sub_sg) {
         nir_store_deref(b, ballot_elem, nir_vec(b, words, 4), 0xf);
      } else {
         nir_def *task_sg_base =
            nir_udiv_imm(b, init_base, state->subgroup_size);
         unsigned sgs_per_task =
            state->hw_subgroup_size / state->subgroup_size;
         for (unsigned s = 0; s < sgs_per_task; ++s) {
            nir_deref_instr *dst =
               nir_build_deref_array(b, ballot_base,
                                     s ? nir_iadd_imm(b, task_sg_base, s)
                                       : task_sg_base);
            if (state->ballot_components == 1U) {
               nir_store_deref(b, dst, words[s], 0x1);
            } else {
               assert(state->ballot_components == 2U);
               nir_store_deref(b, dst,
                               nir_vec2(b, words[s * 2U], words[s * 2U + 1U]),
                               0x3);
            }
         }
      }
   }
   nir_pop_if(b, nif);

   volcanic_subgroup_barrier(b);

   return nir_load_deref(b, ballot_elem);
}

static nir_def *
lower_ballot_volcanic(nir_builder *b,
                      nir_intrinsic_instr *intr,
                      struct subgroup_state *state)
{
   return lower_ballot_volcanic_val(b, intr->src[0].ssa, state);
}

static nir_def *
lower_first_invocation_volcanic(nir_builder *b, struct subgroup_state *state)
{
   nir_def *mask = lower_ballot_volcanic_val(b, nir_imm_true(b), state);
   if (state->ballot_components == 1U)
      return nir_find_lsb(b, mask);
   if (state->ballot_components == 2U) {
      nir_def *lo = nir_channel(b, mask, 0);
      nir_def *hi = nir_channel(b, mask, 1);
      return nir_bcsel(b, nir_ine_imm(b, lo, 0),
                       nir_find_lsb(b, lo),
                       nir_iadd_imm(b, nir_find_lsb(b, hi), 32U));
   }
   assert(state->ballot_components == 4U);
   nir_def *res = nir_imm_int(b, -1);
   for (int c = 3; c >= 0; --c) {
      nir_def *w = nir_channel(b, mask, (unsigned)c);
      nir_def *idx = nir_iadd_imm(b, nir_find_lsb(b, w), (unsigned)c * 32U);
      res = nir_bcsel(b, nir_ine_imm(b, w, 0), idx, res);
   }
   return res;
}

static nir_def *
lower_ballot(nir_builder *b,
             nir_intrinsic_instr *intr,
             struct subgroup_state *state)
{
   assert(intr->def.bit_size == 32);
   assert(intr->def.num_components == state->ballot_components);

   if (state->is_volcanic)
      return lower_ballot_volcanic(b, intr, state);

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

static bool
reduction_op_is_float(nir_op op)
{
   return op == nir_op_fadd || op == nir_op_fmul ||
          op == nir_op_fmin || op == nir_op_fmax;
}

static bool
reduction_op_is_signed(nir_op op)
{
   return op == nir_op_imin || op == nir_op_imax;
}

static nir_def *
prepare_volcanic_reduction_word(nir_builder *b,
                                nir_op reduction_op,
                                nir_def *value,
                                nir_def **init_val_out)
{
   unsigned orig_bit_size = value->bit_size;
   if (orig_bit_size == 1U) {
      assert(reduction_op == nir_op_iand ||
             reduction_op == nir_op_ior ||
             reduction_op == nir_op_ixor);
      *init_val_out = (reduction_op == nir_op_iand) ? nir_imm_int(b, 1)
                                                    : nir_imm_int(b, 0);
      return nir_b2i32(b, value);
   }

   *init_val_out = reduction_op_init_val(reduction_op, b, 32U);
   if (orig_bit_size < 32U) {
      if (reduction_op_is_float(reduction_op)) {
         assert(orig_bit_size == 16U);
         return nir_f2f32(b, value);
      }
      if (reduction_op_is_signed(reduction_op))
         return nir_i2i32(b, value);
      return nir_u2u32(b, value);
   }
   return value;
}

static nir_def *
finish_volcanic_reduction_word(nir_builder *b,
                               nir_op reduction_op,
                               nir_def *word,
                               unsigned orig_bit_size)
{
   if (orig_bit_size == 1U)
      return nir_i2b(b, word);
   if (orig_bit_size < 32U) {
      if (reduction_op_is_float(reduction_op))
         return nir_f2f16(b, word);
      return nir_u2uN(b, word, orig_bit_size);
   }
   return word;
}

static bool
impl_has_nonuniform_exit(nir_function_impl *impl)
{
   nir_foreach_block (block, impl) {
      nir_instr *last = nir_block_last_instr(block);
      if (last && last->type == nir_instr_type_jump) {
         nir_jump_type jt = nir_instr_as_jump(last)->type;
         if (jt == nir_jump_return || jt == nir_jump_halt)
            return true;
      }
   }
   return false;
}

static bool
is_full_wg_instance_bound_if(const nir_if *nif, unsigned wg_size)
{
   nir_instr *cond_instr = nir_def_instr(nif->condition.ssa);
   if (cond_instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(cond_instr);
   if (alu->op != nir_op_ilt && alu->op != nir_op_ult)
      return false;

   nir_intrinsic_instr *idx = nir_src_as_intrinsic(alu->src[0].src);
   uint64_t limit = 0;
   if (!idx || idx->intrinsic != nir_intrinsic_load_local_invocation_index ||
       !nir_alu_src_comp_get_uint(alu->src[1], 0, &limit))
      return false;

   if (alu->op == nir_op_ilt && limit > INT32_MAX)
      return false;

   return limit >= wg_size;
}

static bool
is_lane_id_intrinsic(nir_scalar s, unsigned cluster_size, unsigned subgroup_size)
{
   if (!nir_scalar_is_intrinsic(s))
      return false;

   switch (nir_scalar_intrinsic_op(s)) {
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_instance_num_pco:
      return true;
   case nir_intrinsic_load_local_invocation_index:
      return (subgroup_size & (cluster_size - 1U)) == 0U;
   default:
      return false;
   }
}

static bool
scalar_is_cluster_uniform(nir_scalar s,
                          const nir_block *use_block,
                          unsigned cshift,
                          unsigned subgroup_size,
                          unsigned depth)
{
   if (!s.def || !depth)
      return false;

   s = nir_scalar_resolved(s.def, s.comp);
   if (!nir_def_is_divergent_at_use_block(s.def, use_block))
      return true;

   const unsigned cluster_size = 1U << cshift;
   if (nir_scalar_is_intrinsic(s)) {
      const nir_intrinsic_instr *intr =
         nir_instr_as_intrinsic(nir_def_instr(s.def));
      switch (intr->intrinsic) {
      case nir_intrinsic_load_subgroup_id:
      case nir_intrinsic_vote_all:
      case nir_intrinsic_vote_any:
      case nir_intrinsic_vote_ieq:
      case nir_intrinsic_vote_feq:
      case nir_intrinsic_read_first_invocation:
      case nir_intrinsic_ballot:
      case nir_intrinsic_ballot_relaxed:
         return true;
      case nir_intrinsic_reduce: {
         unsigned cs = nir_intrinsic_cluster_size(intr);
         return cs == 0U || (cs >= cluster_size && (cs % cluster_size) == 0U);
      }
      case nir_intrinsic_load_deref: {
         nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
         if (!d || !nir_deref_mode_is(d, nir_var_mem_shared))
            return false;
         for (; d; d = nir_src_as_deref(d->parent)) {
            if (d->deref_type == nir_deref_type_var)
               return true;
            if (d->deref_type == nir_deref_type_array) {
               if (depth <= 1U ||
                   !scalar_is_cluster_uniform(nir_get_scalar(d->arr.index.ssa, 0),
                                              use_block, cshift, subgroup_size,
                                              depth - 1U))
                  return false;
               continue;
            }
            if (d->deref_type == nir_deref_type_array_wildcard ||
                d->deref_type == nir_deref_type_struct)
               continue;
            return false;
         }
         return false;
      }
      default:
         return false;
      }
   }

   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ushr || op == nir_op_ishr) {
      nir_scalar sh = nir_scalar_resolved(nir_scalar_chase_alu_src(s, 1).def,
                                          nir_scalar_chase_alu_src(s, 1).comp);
      if (nir_scalar_is_const(sh) && nir_scalar_as_uint(sh) >= cshift) {
         nir_scalar base = nir_scalar_chase_alu_src(s, 0);
         if (is_lane_id_intrinsic(nir_scalar_resolved(base.def, base.comp),
                                  cluster_size, subgroup_size))
            return true;
      }
   } else if (op == nir_op_iand) {
      for (unsigned c = 0; c < 2U; ++c) {
         nir_scalar mask = nir_scalar_chase_alu_src(s, c);
         if (nir_scalar_is_const(mask) &&
             (nir_scalar_as_uint(mask) & (cluster_size - 1ULL)) == 0ULL) {
            nir_scalar other = nir_scalar_chase_alu_src(s, 1U - c);
            if (is_lane_id_intrinsic(nir_scalar_resolved(other.def, other.comp),
                                     cluster_size, subgroup_size))
               return true;
         }
      }
   } else if (op == nir_op_ult || op == nir_op_uge) {
      nir_scalar lhs = nir_scalar_resolved(nir_scalar_chase_alu_src(s, 0).def,
                                           nir_scalar_chase_alu_src(s, 0).comp);
      nir_scalar rhs = nir_scalar_resolved(nir_scalar_chase_alu_src(s, 1).def,
                                           nir_scalar_chase_alu_src(s, 1).comp);
      if (nir_scalar_is_const(rhs) &&
          (nir_scalar_as_uint(rhs) & (cluster_size - 1ULL)) == 0ULL &&
          is_lane_id_intrinsic(lhs, cluster_size, subgroup_size))
         return true;
      if (nir_scalar_is_const(lhs) &&
          ((nir_scalar_as_uint(lhs) + 1ULL) & (cluster_size - 1ULL)) == 0ULL &&
          is_lane_id_intrinsic(rhs, cluster_size, subgroup_size))
         return true;
   }

   const unsigned num_srcs = nir_op_infos[op].num_inputs;
   if (!num_srcs)
      return false;

   for (unsigned i = 0; i < num_srcs; ++i) {
      if (nir_op_infos[op].input_sizes[i] != 1U ||
          !scalar_is_cluster_uniform(nir_scalar_chase_alu_src(s, i),
                                     use_block, cshift, subgroup_size, depth - 1U))
         return false;
   }
   return true;
}

static bool
block_is_uniform_for_cluster(const nir_shader *shader,
                             const nir_block *block,
                             unsigned cluster_size,
                             const struct subgroup_state *state)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable)
      return false;

   unsigned wg_size = subgroup_num_invocations(shader, state);
   if (wg_size == 0U || (wg_size % state->subgroup_size) != 0U)
      return false;

   nir_function_impl *impl =
      nir_cf_node_get_function(&((nir_block *)block)->cf_node);
   if (impl_has_nonuniform_exit(impl))
      return false;

   const bool check_cluster =
      cluster_size > 1U && util_is_power_of_two_nonzero(cluster_size);
   const unsigned cshift = check_cluster ? util_logbase2(cluster_size) : 0U;

   for (const nir_cf_node *n = block->cf_node.parent;
        n && n->type != nir_cf_node_function;
        n = n->parent) {
      if (n->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if((nir_cf_node *)n);
         if (nir_src_is_divergent(&nif->condition) &&
             !is_full_wg_instance_bound_if(nif, wg_size) &&
             (!check_cluster ||
              !scalar_is_cluster_uniform(nir_get_scalar(nif->condition.ssa, 0),
                                         nir_src_get_block((nir_src *)&nif->condition),
                                         cshift, state->subgroup_size, 12U)))
            return false;
      } else if (n->type == nir_cf_node_loop) {
         const nir_loop *loop = nir_cf_node_as_loop((nir_cf_node *)n);
         if (loop->divergent_break || loop->divergent_continue)
            return false;
      }
   }

   return true;
}

static bool
block_is_subgroup_uniform(const nir_shader *shader,
                          const nir_block *block,
                          const struct subgroup_state *state)
{
   return block_is_uniform_for_cluster(shader, block, state->subgroup_size, state);
}

static inline void
volcanic_reduce_chunk16(nir_builder *b,
                        nir_deref_instr *deref,
                        nir_def *off,
                        nir_op reduction_op,
                        nir_variable *accum_var)
{
   nir_def *ld_lo = volcanic_load_u32_burst(b, deref, off, 8U);
   nir_def *ld_hi = volcanic_load_u32_burst(b, deref, nir_iadd_imm(b, off, 8U), 8U);
   nir_def *vals[16];
   for (unsigned k = 0; k < 8U; ++k) {
      vals[k] = nir_channel(b, ld_lo, k);
      vals[8U + k] = nir_channel(b, ld_hi, k);
   }
   nir_def *chunk = combine_tree(b, reduction_op, vals, 16U);
   nir_store_var(b, accum_var,
                 do_reduction_op(b, reduction_op, nir_load_var(b, accum_var), chunk),
                 1);
}

static bool
is_lane0_index_scalar(const nir_shader *shader,
                       nir_scalar s,
                       const struct subgroup_state *state,
                       unsigned depth)
{
   if (!s.def || !depth)
      return false;

   s = nir_scalar_resolved(s.def, s.comp);
   if (nir_scalar_is_intrinsic(s)) {
      switch (nir_scalar_intrinsic_op(s)) {
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_instance_num_pco:
      case nir_intrinsic_load_local_invocation_index:
         return true;
      case nir_intrinsic_load_local_invocation_id:
         return s.comp == 0U && shader->info.stage == MESA_SHADER_COMPUTE &&
                !shader->info.workgroup_size_variable &&
                shader->info.workgroup_size[1] == 1U &&
                shader->info.workgroup_size[2] == 1U;
      default:
         return false;
      }
   }

   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iand) {
      const unsigned mask_req = state->subgroup_size - 1U;
      for (unsigned c = 0; c < 2U; ++c) {
         nir_scalar m = nir_scalar_chase_alu_src(s, c);
         m = nir_scalar_resolved(m.def, m.comp);
         if (nir_scalar_is_const(m) &&
             (nir_scalar_as_uint(m) & mask_req) == mask_req)
            return is_lane0_index_scalar(shader,
                                         nir_scalar_chase_alu_src(s, 1U - c),
                                         state, depth - 1U);
      }
   }

   return false;
}

static bool
cond_guarantees_lane0(const nir_shader *shader,
                      nir_scalar cond,
                      const struct subgroup_state *state,
                      unsigned depth)
{
   if (!cond.def || !depth)
      return false;

   cond = nir_scalar_resolved(cond.def, cond.comp);
   if (nir_scalar_is_intrinsic(cond))
      return nir_scalar_intrinsic_op(cond) == nir_intrinsic_elect;

   if (!nir_scalar_is_alu(cond))
      return false;

   const nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_iand) {
      return cond_guarantees_lane0(shader, nir_scalar_chase_alu_src(cond, 0),
                                   state, depth - 1U) ||
             cond_guarantees_lane0(shader, nir_scalar_chase_alu_src(cond, 1),
                                   state, depth - 1U);
   }

   nir_scalar lhs = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar rhs = nir_scalar_chase_alu_src(cond, 1);
   if (op == nir_op_ieq) {
      nir_scalar rl = nir_scalar_resolved(lhs.def, lhs.comp);
      nir_scalar rr = nir_scalar_resolved(rhs.def, rhs.comp);
      if (nir_scalar_is_const(rr) && nir_scalar_as_uint(rr) == 0ULL &&
          is_lane0_index_scalar(shader, rl, state, depth - 1U))
         return true;
      if (nir_scalar_is_const(rl) && nir_scalar_as_uint(rl) == 0ULL &&
          is_lane0_index_scalar(shader, rr, state, depth - 1U))
         return true;
   } else if (op == nir_op_ult) {
      nir_scalar rr = nir_scalar_resolved(rhs.def, rhs.comp);
      if (nir_scalar_is_const(rr) && nir_scalar_as_uint(rr) == 1ULL &&
          is_lane0_index_scalar(shader, lhs, state, depth - 1U))
         return true;
   }

   return false;
}

static bool
block_guarantees_lane0(const nir_shader *shader,
                       const nir_block *block,
                       const struct subgroup_state *state)
{
   const nir_cf_node *child = &block->cf_node;
   for (const nir_cf_node *n = child->parent;
        n && n->type != nir_cf_node_function;
        child = n, n = n->parent) {
      if (n->type != nir_cf_node_if)
         continue;
      const nir_if *nif = nir_cf_node_as_if((nir_cf_node *)n);
      bool in_then = false;
      foreach_list_typed(nir_cf_node, item, node, &nif->then_list) {
         if (item == child) {
            in_then = true;
            break;
         }
      }
      if (in_then &&
          cond_guarantees_lane0(shader,
                                nir_get_scalar(nif->condition.ssa, 0),
                                state, 8U))
         return true;
   }
   return false;
}

static bool
def_only_used_on_lane0(const nir_shader *shader,
                       const nir_def *def,
                       const struct subgroup_state *state,
                       unsigned depth)
{
   if (!depth)
      return false;

   nir_foreach_use_including_if (src, def) {
      if (nir_src_is_if(src)) {
         if (!block_guarantees_lane0(shader, nir_src_get_block(src), state))
            return false;
         continue;
      }

      nir_instr *use_i = nir_src_use_instr(src);
      if (use_i->type == nir_instr_type_phi) {
         nir_cf_node *prev = nir_cf_node_prev(&use_i->block->cf_node);
         if (!prev || prev->type != nir_cf_node_if ||
             !def_only_used_on_lane0(shader, &nir_instr_as_phi(use_i)->def,
                                     state, depth - 1U))
            return false;
         continue;
      }

      if (use_i->type == nir_instr_type_alu &&
          nir_instr_as_alu(use_i)->op == nir_op_mov) {
         if (!def_only_used_on_lane0(shader, &nir_instr_as_alu(use_i)->def,
                                     state, depth - 1U))
            return false;
         continue;
      }

      if (!block_guarantees_lane0(shader, use_i->block, state))
         return false;
   }
   return true;
}

static bool
is_int64_reduction(const nir_intrinsic_instr *intr)
{
   return intr->src[0].ssa->bit_size == 64 &&
          !reduction_op_is_float(nir_intrinsic_reduction_op(intr));
}

/* A 64-bit integer is one reduction operand, not two independent reductions.
 * Keep the shared slots and loop phi as word pairs, and let nir_lower_int64
 * handle carries, cross products and signed comparisons on the packed ALU op.
 */
static nir_def *
volcanic_reduce_int64(nir_builder *b,
                      nir_intrinsic_instr *intr,
                      nir_def *value,
                      unsigned cluster_size,
                      struct subgroup_state *state)
{
   const glsl_type *pair = glsl_vector_type(GLSL_TYPE_UINT, 2);
   if (!state->per_invoc_pair_var) {
      unsigned count = ALIGN_POT(subgroup_num_invocations(b->shader, state),
                                 state->hw_subgroup_size);
      state->per_invoc_pair_var =
         nir_variable_create(b->shader, nir_var_mem_shared,
                             glsl_array_type(pair, count, 0), "per_invoc_pair");
   }

   nir_op op = nir_intrinsic_reduction_op(intr);
   nir_def *identity = nir_unpack_64_2x32(b, reduction_op_init_val(op, b, 64));
   nir_def *lane = subgroup_invocation_id(b, state);
   nir_def *base = nir_imul_imm(b, subgroup_id_val(b, state), state->subgroup_size);
   nir_variable *var = state->per_invoc_pair_var;
   /* Uniformity also requires a whole number of subgroups. Seed holes in
    * divergent, partial, and sub-hardware subgroups before publishing pairs.
    */
   const bool sub_sg = state->subgroup_size < state->hw_subgroup_size;
   if (sub_sg || !block_is_subgroup_uniform(b->shader, intr->instr.block, state)) {
      nir_def *elected =
         sub_sg ? volcanic_is_task_elected(b)
                : nir_ieq(b, lane, nir_first_invocation(b));
      nir_def *init_base = sub_sg ? volcanic_task_base(b, state) : base;
      unsigned init_count = sub_sg ? state->hw_subgroup_size : state->subgroup_size;
      volcanic_init_invoc_var_range(b, var, init_base, init_count, identity, elected);
   }

   nir_deref_instr *array = nir_build_deref_var(b, var);
   nir_deref_instr *dst = nir_build_deref_array(b, array, nir_iadd(b, base, lane));
   nir_store_deref(b, dst, nir_unpack_64_2x32(b, value), 3);
   volcanic_subgroup_barrier(b);

   nir_def *start = nir_iadd(b, base, nir_iand_imm(b, lane, ~(cluster_size - 1)));
   nir_def *count = nir_imm_int(b, cluster_size);
   if (intr->intrinsic == nir_intrinsic_inclusive_scan)
      count = nir_iadd_imm(b, lane, 1);
   else if (intr->intrinsic == nir_intrinsic_exclusive_scan)
      count = lane;

   nir_variable *idx = nir_local_variable_create(b->impl, glsl_uint_type(), "idx");
   nir_variable *acc = nir_local_variable_create(b->impl, pair, "acc");
   nir_store_var(b, idx, nir_imm_int(b, 0), 1);
   nir_store_var(b, acc, identity, 3);
   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   {
      nir_def *i = nir_load_var(b, idx);
      nir_break_if(b, nir_uge(b, i, count));
      nir_deref_instr *src = nir_build_deref_array(b, array, nir_iadd(b, start, i));
      nir_def *lhs = nir_pack_64_2x32(b, nir_load_var(b, acc));
      nir_def *rhs = nir_pack_64_2x32(b, nir_load_deref(b, src));
      nir_def *result = do_reduction_op(b, op, lhs, rhs);
      nir_store_var(b, acc, nir_unpack_64_2x32(b, result), 3);
      nir_store_var(b, idx, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, loop);
   volcanic_subgroup_barrier(b);
   return nir_pack_64_2x32(b, nir_load_var(b, acc));
}

static nir_def *
lower_reduction_volcanic_scalar(nir_builder *b,
                                nir_intrinsic_instr *intr,
                                nir_def *value,
                                struct subgroup_state *state)
{
   unsigned orig_bit_size = value->bit_size;
   nir_op reduction_op = nir_intrinsic_reduction_op(intr);

   unsigned cluster_size =
      intr->intrinsic == nir_intrinsic_reduce ? nir_intrinsic_cluster_size(intr)
                                              : 0U;
   if (!cluster_size || cluster_size > state->subgroup_size)
      cluster_size = state->subgroup_size;

   if (intr->intrinsic == nir_intrinsic_reduce && cluster_size == 1U)
      return value;

   if (is_int64_reduction(intr))
      return volcanic_reduce_int64(b, intr, value, cluster_size, state);

   nir_def *init_val = NULL;
   nir_def *stored_val =
      prepare_volcanic_reduction_word(b, reduction_op, value, &init_val);

   const bool sub_sg =
      state->is_volcanic && state->subgroup_size < state->hw_subgroup_size;
   nir_def *subgroup_id = subgroup_id_val(b, state);
   nir_def *invocation_id = subgroup_invocation_id(b, state);

   nir_variable *var = subgroup_var(b->shader, state, true);
   nir_deref_instr *deref = nir_build_deref_var(b, var);
   nir_def *reduction_base = nir_imul_imm(b, subgroup_id, state->subgroup_size);
   nir_def *init_base = sub_sg ? volcanic_task_base(b, state) : reduction_base;
   unsigned init_count = sub_sg ? state->hw_subgroup_size : state->subgroup_size;

   bool uniform_sg =
      state->is_volcanic && state->subgroup_size == 128U &&
      intr->intrinsic == nir_intrinsic_reduce &&
      (cluster_size <= 8U || cluster_size == state->subgroup_size) &&
      block_is_subgroup_uniform(b->shader, intr->instr.block, state);
   bool uniform_cluster =
      !uniform_sg && state->is_volcanic && state->subgroup_size == 128U &&
      intr->intrinsic == nir_intrinsic_reduce && cluster_size <= 8U &&
      block_is_uniform_for_cluster(b->shader, intr->instr.block, cluster_size,
                                   state);
   bool skip_init = uniform_sg || uniform_cluster;

   nir_def *is_elected =
      skip_init ? NULL
                : ((sub_sg || b->shader->info.stage == MESA_SHADER_FRAGMENT)
                      ? volcanic_is_task_elected(b)
                      : nir_ieq(b, invocation_id, nir_first_invocation(b)));
   if (!skip_init)
      volcanic_init_invoc_var_range(b, var, init_base, init_count, init_val,
                                    is_elected);

   nir_deref_instr *deref_invoc =
      nir_build_deref_array(b,
                            deref,
                            nir_iadd(b, reduction_base, invocation_id));
   nir_store_deref(b, deref_invoc, stored_val, 1);

   volcanic_subgroup_barrier(b);

   nir_def *result;
   if (intr->intrinsic == nir_intrinsic_reduce && cluster_size <= 8U) {
      nir_def *cluster_off =
         nir_iand_imm(b, invocation_id, ~(cluster_size - 1U));
      nir_def *burst =
         volcanic_load_u32_burst(b,
                                 deref,
                                 nir_iadd(b, reduction_base, cluster_off),
                                 cluster_size);
      nir_def *vals[8];
      for (unsigned i = 0; i < cluster_size; ++i)
         vals[i] = nir_channel(b, burst, i);
      result = combine_tree(b, reduction_op, vals, cluster_size);
   } else if (intr->intrinsic == nir_intrinsic_reduce && uniform_sg &&
              cluster_size == state->subgroup_size) {
      nir_if *s1 = nir_push_if(b, nir_ult_imm(b, invocation_id, 16U));
      {
         nir_def *off =
            nir_iadd(b, reduction_base, nir_ishl_imm(b, invocation_id, 3U));
         nir_def *burst = volcanic_load_u32_burst(b, deref, off, 8U);
         nir_def *vals[8];
         for (unsigned i = 0; i < 8U; ++i)
            vals[i] = nir_channel(b, burst, i);
         nir_def *r8 = combine_tree(b, reduction_op, vals, 8U);
         nir_deref_instr *dst =
            nir_build_deref_array(b,
                                  deref,
                                  nir_iadd(b, reduction_base, invocation_id));
         nir_store_deref(b, dst, r8, 1);
      }
      nir_pop_if(b, s1);

      volcanic_subgroup_barrier(b);

      bool lane0_only =
         def_only_used_on_lane0(b->shader, &intr->def, state, 8U);
      nir_deref_instr *sg_deref =
         lane0_only ? NULL : nir_build_deref_array(b, deref, reduction_base);
      nir_variable *lane0_var =
         lane0_only ? nir_local_variable_create(b->impl, glsl_uint_type(),
                                                "red_lane0")
                    : NULL;

      nir_if *s2 = nir_push_if(b, nir_ieq_imm(b, invocation_id, 0U));
      {
         nir_def *ld_lo = volcanic_load_u32_burst(b, deref, reduction_base, 8U);
         nir_def *lo_vals[8];
         for (unsigned i = 0; i < 8U; ++i)
            lo_vals[i] = nir_channel(b, ld_lo, i);
         nir_def *r_lo = combine_tree(b, reduction_op, lo_vals, 8U);

         nir_def *ld_hi =
            volcanic_load_u32_burst(b,
                                    deref,
                                    nir_iadd_imm(b, reduction_base, 8U),
                                    8U);
         nir_def *hi_vals[8];
         for (unsigned i = 0; i < 8U; ++i)
            hi_vals[i] = nir_channel(b, ld_hi, i);
         nir_def *r_hi = combine_tree(b, reduction_op, hi_vals, 8U);

         nir_def *reduced_word = do_reduction_op(b, reduction_op, r_lo, r_hi);
         if (lane0_var)
            nir_store_var(b, lane0_var, reduced_word, 1);
         else
            nir_store_deref(b, sg_deref, reduced_word, 1);
      }
      nir_pop_if(b, s2);

      if (lane0_var) {
         result = nir_load_var(b, lane0_var);
      } else {
         volcanic_subgroup_barrier(b);

         result = nir_load_deref(b, sg_deref);
      }
   } else if (intr->intrinsic == nir_intrinsic_reduce) {
      nir_variable *accum_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "red_accum");

      if (!sub_sg && cluster_size == state->subgroup_size) {
         nir_variable *i_var =
            nir_local_variable_create(b->impl, glsl_uint_type(), "red_iter");
         nir_store_var(b, i_var, nir_imm_int(b, 0), 1);
         nir_store_var(b, accum_var, init_val, 1);

         nir_loop *loop = nir_push_loop(b);
         loop->control = nir_loop_control_dont_unroll;
         {
            nir_def *i = nir_load_var(b, i_var);
            nir_break_if(b, nir_uge_imm(b, i, state->subgroup_size));

            nir_if *nif = nir_push_if(b, is_elected);
            {
               volcanic_reduce_chunk16(b, deref, nir_iadd(b, reduction_base, i),
                                       reduction_op, accum_var);
            }
            nir_pop_if(b, nif);

            nir_store_var(b, i_var, nir_iadd_imm(b, i, 16U), 1);
         }
         nir_pop_loop(b, loop);

         nir_variable *sg_var = subgroup_var(b->shader, state, false);
         nir_deref_instr *sg_deref =
            nir_build_deref_array(b, nir_build_deref_var(b, sg_var), subgroup_id);
         nir_if *nif = nir_push_if(b, is_elected);
         {
            nir_store_deref(b, sg_deref, nir_load_var(b, accum_var), 1);
         }
         nir_pop_if(b, nif);

         volcanic_subgroup_barrier(b);

         result = nir_load_deref(b, sg_deref);
      } else {
         nir_def *reduce_base = sub_sg ? init_base : reduction_base;
         unsigned reduce_span =
            sub_sg ? state->hw_subgroup_size : state->subgroup_size;
         nir_variable *c_var =
            nir_local_variable_create(b->impl, glsl_uint_type(), "red_cluster");
         nir_variable *j_var =
            nir_local_variable_create(b->impl, glsl_uint_type(), "red_inner");
         nir_store_var(b, c_var, nir_imm_int(b, 0), 1);

         nir_loop *cloop = nir_push_loop(b);
         cloop->control = nir_loop_control_dont_unroll;
         {
            nir_def *c = nir_load_var(b, c_var);
            nir_break_if(b, nir_uge_imm(b, c, reduce_span));

            nir_store_var(b, j_var, nir_imm_int(b, 0), 1);
            nir_store_var(b, accum_var, init_val, 1);

            nir_loop *iloop = nir_push_loop(b);
            iloop->control = nir_loop_control_dont_unroll;
            {
               nir_def *j = nir_load_var(b, j_var);
               nir_break_if(b, nir_uge_imm(b, j, cluster_size));

               nir_if *nif = nir_push_if(b, is_elected);
               {
                  volcanic_reduce_chunk16(b, deref,
                                          nir_iadd(b, reduce_base,
                                                   nir_iadd(b, c, j)),
                                          reduction_op, accum_var);
               }
               nir_pop_if(b, nif);

               nir_store_var(b, j_var, nir_iadd_imm(b, j, 16U), 1);
            }
            nir_pop_loop(b, iloop);

            nir_if *nif = nir_push_if(b, is_elected);
            {
               nir_deref_instr *dst_deref =
                  nir_build_deref_array(b, deref, nir_iadd(b, reduce_base, c));
               nir_store_deref(b, dst_deref, nir_load_var(b, accum_var), 1);
            }
            nir_pop_if(b, nif);

            nir_store_var(b, c_var, nir_iadd_imm(b, c, cluster_size), 1);
         }
         nir_pop_loop(b, cloop);

         volcanic_subgroup_barrier(b);

         nir_def *leader =
            nir_iadd(b,
                     reduction_base,
                     nir_iand_imm(b, invocation_id, ~(cluster_size - 1U)));
         result = nir_load_deref(b, nir_build_deref_array(b, deref, leader));
      }
   } else {
      nir_def *cluster_num = nir_udiv_imm(b, invocation_id, cluster_size);
      nir_def *cluster_id = nir_umod_imm(b, invocation_id, cluster_size);
      nir_def *cluster_base =
         nir_iadd(b, reduction_base, nir_imul_imm(b, cluster_num, cluster_size));
      nir_variable *i_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "reduction_iter");
      nir_store_var(b, i_var, nir_imm_int(b, 0), 1);

      nir_variable *accum_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "reduction_accum");
      nir_store_var(b, accum_var, init_val, 1);

      nir_loop *loop = nir_push_loop(b);
      loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *i = nir_load_var(b, i_var);
         nir_def *break_cond =
            intr->intrinsic == nir_intrinsic_inclusive_scan
               ? nir_uge(b, i, nir_iadd_imm(b, cluster_id, 1))
               : nir_uge(b, i, cluster_id);
         nir_break_if(b, break_cond);

         nir_def *accum = nir_load_var(b, accum_var);
         nir_deref_instr *elem =
            nir_build_deref_array(b, deref, nir_iadd(b, cluster_base, i));
         nir_def *iter_value = nir_load_deref(b, elem);
         accum = do_reduction_op(b, reduction_op, accum, iter_value);
         nir_store_var(b, accum_var, accum, 1);
         nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 1);
      }
      nir_pop_loop(b, loop);

      result = nir_load_var(b, accum_var);
   }

   return finish_volcanic_reduction_word(b,
                                         reduction_op,
                                         result,
                                         orig_bit_size);
}

static void
volcanic_lower_reduction_words(nir_builder *b,
                               nir_op reduction_op,
                               nir_def **words,
                               unsigned count,
                               unsigned orig_bit_size,
                               nir_block *block,
                               nir_def **out_words,
                               bool lane0_only,
                               struct subgroup_state *state);

static nir_def *
lower_reduction(nir_builder *b,
                nir_intrinsic_instr *intr,
                struct subgroup_state *state)
{
   nir_def *value = intr->src[0].ssa;

   if (state->is_volcanic) {
      if (value->num_components == 1U)
         return lower_reduction_volcanic_scalar(b, intr, value, state);

      unsigned cs = intr->intrinsic == nir_intrinsic_reduce
                       ? nir_intrinsic_cluster_size(intr)
                       : 0U;
      nir_component_mask_t read_mask = nir_def_components_read(&intr->def);
      if (!read_mask)
         read_mask = (nir_component_mask_t)BITFIELD_MASK(value->num_components);

      if (intr->intrinsic == nir_intrinsic_reduce && !is_int64_reduction(intr) &&
          state->subgroup_size == state->hw_subgroup_size &&
          (cs == 0U || cs >= state->subgroup_size)) {
         unsigned live = util_bitcount(read_mask);
         if (live == 1U) {
            unsigned c = ffs(read_mask) - 1U;
            nir_def *reduced =
               lower_reduction_volcanic_scalar(b, intr, nir_channel(b, value, c),
                                               state);
            nir_def *comps[4];
            for (unsigned i = 0; i < value->num_components; ++i)
               comps[i] = i == c ? reduced : nir_undef(b, 1, intr->def.bit_size);
            return nir_vec(b, comps, value->num_components);
         }

         nir_def *src_words[4];
         nir_def *dst_words[4];
         unsigned idx = 0U;
         nir_op reduction_op = nir_intrinsic_reduction_op(intr);
         for (unsigned c = 0; c < value->num_components; ++c) {
            if (!(read_mask & BITFIELD_BIT(c)))
               continue;
            nir_def *dummy = NULL;
            src_words[idx++] =
               prepare_volcanic_reduction_word(b, reduction_op,
                                               nir_channel(b, value, c), &dummy);
         }
         bool lane0_only =
            def_only_used_on_lane0(b->shader, &intr->def, state, 8U);
         volcanic_lower_reduction_words(b, reduction_op, src_words, live,
                                        value->bit_size, intr->instr.block,
                                        dst_words, lane0_only, state);
         nir_def *comps[4];
         idx = 0U;
         for (unsigned c = 0; c < value->num_components; ++c) {
            comps[c] = (read_mask & BITFIELD_BIT(c))
                          ? dst_words[idx++]
                          : nir_undef(b, 1, intr->def.bit_size);
         }
         return nir_vec(b, comps, value->num_components);
      }

      nir_def *comps[4];
      assert(value->num_components <= ARRAY_SIZE(comps));
      for (unsigned c = 0; c < value->num_components; ++c) {
         comps[c] = (read_mask & BITFIELD_BIT(c))
                       ? lower_reduction_volcanic_scalar(b, intr,
                                                         nir_channel(b, value, c),
                                                         state)
                       : nir_undef(b, 1, intr->def.bit_size);
      }
      return nir_vec(b, comps, value->num_components);
   }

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
   init_loop->control = nir_loop_control_dont_unroll;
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

   if (state->is_volcanic) {
      nir_def *words[4] = { NULL };
      unsigned num_words = 0;
      pack_val_to_u32_words(b, value, words, &num_words);
      assert(num_words <= 4U);

      nir_def *subgroup_id = subgroup_id_val(b, state);
      nir_def *invocation_id = subgroup_invocation_id(b, state);
      nir_def *subgroup_base = nir_imul_imm(b, subgroup_id, state->subgroup_size);
      nir_def *masked_idx = nir_iand_imm(b, index, state->subgroup_size - 1U);

      nir_variable *var = num_words == 1U
                             ? subgroup_var(b->shader, state, true)
                             : subgroup_vec_var(b->shader, state, true, 1U);
      nir_deref_instr *base = nir_build_deref_var(b, var);

      nir_def *st_idx = nir_iadd(b, subgroup_base, invocation_id);
      nir_def *ld_idx = nir_iadd(b, subgroup_base, masked_idx);
      nir_deref_instr *st_deref =
         num_words == 1U ? nir_build_deref_array(b, base, st_idx)
                         : volcanic_shared_vec_deref(b, base, st_idx, num_words);
      nir_deref_instr *ld_deref =
         num_words == 1U ? nir_build_deref_array(b, base, ld_idx)
                         : volcanic_shared_vec_deref(b, base, ld_idx, num_words);

      nir_def *packed =
         num_words == 1U ? words[0] : nir_vec(b, words, num_words);
      nir_store_deref(b, st_deref, packed, BITFIELD_MASK(num_words));

      volcanic_subgroup_barrier(b);

      nir_def *loaded = nir_load_deref(b, ld_deref);
      nir_def *out_words[4];
      for (unsigned w = 0; w < num_words; ++w)
         out_words[w] = num_words == 1U ? loaded : nir_channel(b, loaded, w);
      return unpack_u32_words_to_val(b,
                                     out_words,
                                     value->num_components,
                                     bit_size);
   }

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

struct coalesce_def_list {
   nir_def **defs;
   unsigned count;
};

static bool
def_in_list(const nir_def *def, nir_def **defs, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (defs[i] == def)
         return true;
   }
   return false;
}

static bool
src_not_in_def_list(nir_src *src, void *cb_data)
{
   const struct coalesce_def_list *list = cb_data;
   return !def_in_list(src->ssa, list->defs, list->count);
}

static bool
is_pure_subgroup_sysval(nir_intrinsic_op op)
{
   return op == nir_intrinsic_load_subgroup_invocation ||
          op == nir_intrinsic_load_subgroup_id ||
          op == nir_intrinsic_load_subgroup_size ||
          op == nir_intrinsic_load_local_invocation_index ||
          op == nir_intrinsic_load_num_subgroups;
}

static bool
same_shuffle_index(nir_def *a, nir_def *b, unsigned depth)
{
   if (a == b)
      return true;
   if (depth >= 4U || a->num_components != b->num_components ||
       a->bit_size != b->bit_size)
      return false;

   nir_instr *ia = nir_def_instr(a);
   nir_instr *ib = nir_def_instr(b);
   if (ia->type != ib->type)
      return false;

   if (ia->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *inta = nir_instr_as_intrinsic(ia);
      nir_intrinsic_instr *intb = nir_instr_as_intrinsic(ib);
      return inta->intrinsic == intb->intrinsic &&
             is_pure_subgroup_sysval(inta->intrinsic);
   }

   if (ia->type == nir_instr_type_load_const) {
      nir_load_const_instr *ca = nir_instr_as_load_const(ia);
      nir_load_const_instr *cb = nir_instr_as_load_const(ib);
      for (unsigned i = 0; i < a->num_components; ++i) {
         if (ca->value[i].u64 != cb->value[i].u64)
            return false;
      }
      return true;
   }

   if (ia->type == nir_instr_type_alu) {
      nir_alu_instr *aa = nir_instr_as_alu(ia);
      nir_alu_instr *ab = nir_instr_as_alu(ib);
      if (aa->op != ab->op)
         return false;
      unsigned num_srcs = nir_op_infos[aa->op].num_inputs;
      for (unsigned i = 0; i < num_srcs; ++i) {
         if (memcmp(aa->src[i].swizzle,
                    ab->src[i].swizzle,
                    a->num_components) != 0 ||
             !same_shuffle_index(aa->src[i].src.ssa,
                                 ab->src[i].src.ssa,
                                 depth + 1U))
            return false;
      }
      return true;
   }

   return false;
}

static bool
volcanic_lower_shuffle_batch(nir_builder *b,
                             nir_intrinsic_instr **batch,
                             unsigned count,
                             struct subgroup_state *state)
{
   assert(count >= 2U && count <= 8U);
   nir_intrinsic_op op = batch[0]->intrinsic;
   nir_def *slot_idx = batch[0]->src[1].ssa;

   b->cursor = nir_before_instr(&batch[0]->instr);

   nir_def *words[8] = { NULL };
   unsigned offsets[8] = { 0 };
   bool hi_half[8] = { false };
   bool packed_scalar16[8] = { false };
   unsigned total_words = 0U;
   unsigned pending_word = UINT32_MAX;
   for (unsigned i = 0; i < count; ++i) {
      nir_def *v = batch[i]->src[0].ssa;
      if (v->bit_size == 16U && v->num_components == 1U) {
         packed_scalar16[i] = true;
         if (pending_word != UINT32_MAX) {
            nir_def *hi = nir_ishl_imm(b, nir_u2u32(b, v), 16);
            words[pending_word] = nir_ior(b, words[pending_word], hi);
            offsets[i] = pending_word;
            hi_half[i] = true;
            pending_word = UINT32_MAX;
         } else {
            offsets[i] = total_words;
            pending_word = total_words;
            words[total_words++] = nir_u2u32(b, v);
         }
         continue;
      }
      unsigned nw = 0;
      offsets[i] = total_words;
      pack_val_to_u32_words(b, v, &words[total_words], &nw);
      total_words += nw;
   }
   assert(total_words >= 1U && total_words <= 8U);

   nir_def *subgroup_id = subgroup_id_val(b, state);
   nir_def *invocation_id = subgroup_invocation_id(b, state);

   bool use_vec8 = total_words > 4U;
   nir_variable *var =
      (total_words == 1U)
         ? subgroup_var(b->shader, state, op == nir_intrinsic_shuffle)
         : subgroup_vec_var(b->shader, state, op == nir_intrinsic_shuffle,
                            use_vec8 ? 2U : 1U);
   nir_deref_instr *base = nir_build_deref_var(b, var);

   nir_def *st_slot;
   nir_def *ld_slot;
   if (op == nir_intrinsic_shuffle) {
      nir_def *subgroup_base = nir_imul_imm(b, subgroup_id, state->subgroup_size);
      nir_def *masked_idx = nir_iand_imm(b, slot_idx, state->subgroup_size - 1U);
      st_slot = nir_iadd(b, subgroup_base, invocation_id);
      ld_slot = nir_iadd(b, subgroup_base, masked_idx);
   } else {
      st_slot = subgroup_id;
      ld_slot = subgroup_id;
   }

   nir_def *st_idx = use_vec8 ? nir_ishl_imm(b, st_slot, 1) : st_slot;
   nir_def *ld_idx = use_vec8 ? nir_ishl_imm(b, ld_slot, 1) : ld_slot;

   nir_if *nif = NULL;
   if (op != nir_intrinsic_shuffle)
      nif = nir_push_if(b, nir_ieq(b, slot_idx, invocation_id));

   if (total_words == 1U) {
      nir_deref_instr *st_deref = nir_build_deref_array(b, base, st_idx);
      nir_store_deref(b, st_deref, words[0], 1);
   } else if (!use_vec8) {
      nir_deref_instr *st_deref =
         volcanic_shared_vec_deref(b, base, st_idx, total_words);
      nir_store_deref(b, st_deref, nir_vec(b, words, total_words),
                      BITFIELD_MASK(total_words));
   } else {
      nir_deref_instr *st_hi = nir_build_deref_array(b, base, st_idx);
      nir_store_deref(b, st_hi, nir_vec(b, words, 4U), 0xf);

      unsigned tail_words = total_words - 4U;
      nir_deref_instr *st_lo =
         volcanic_shared_vec_deref(b, base, nir_iadd_imm(b, st_idx, 1),
                                   tail_words);
      nir_store_deref(b, st_lo, nir_vec(b, &words[4], tail_words),
                      BITFIELD_MASK(tail_words));
   }

   if (nif)
      nir_pop_if(b, nif);

   volcanic_subgroup_barrier(b);

   nir_deref_instr *ld_deref;
   nir_def *loaded;
   if (total_words == 1U) {
      ld_deref = nir_build_deref_array(b, base, ld_idx);
      loaded = nir_load_deref(b, ld_deref);
   } else if (use_vec8) {
      ld_deref = nir_build_deref_array(b, base, ld_idx);
      const glsl_type *vtype8 = glsl_vector_type(GLSL_TYPE_UINT, 8);
      ld_deref = nir_build_deref_cast(b, &ld_deref->def, nir_var_mem_shared,
                                      vtype8, 16);
      loaded = nir_load_deref_with_access(b, ld_deref, ACCESS_COHERENT);
   } else {
      ld_deref = volcanic_shared_vec_deref(b, base, ld_idx, total_words);
      loaded = nir_load_deref(b, ld_deref);
   }

   nir_def *out_words[8];
   for (unsigned w = 0; w < total_words; ++w)
      out_words[w] =
         (total_words == 1U) ? loaded : nir_channel(b, loaded, w);

   for (unsigned i = 0; i < count; ++i) {
      nir_def *val = batch[i]->src[0].ssa;
      nir_def *unpacked;
      if (packed_scalar16[i]) {
         nir_def *w = out_words[offsets[i]];
         unpacked =
            nir_u2u16(b, hi_half[i] ? nir_ushr_imm(b, w, 16) : w);
      } else {
         unpacked = unpack_u32_words_to_val(b,
                                            &out_words[offsets[i]],
                                            val->num_components,
                                            val->bit_size);
      }
      nir_def_rewrite_uses(&batch[i]->def, unpacked);
      nir_instr_remove(&batch[i]->instr);
   }
   return true;
}

static bool
is_full_subgroup_scalar_reduce(const nir_intrinsic_instr *intr,
                               const struct subgroup_state *state)
{
   if (intr->intrinsic != nir_intrinsic_reduce)
      return false;
   if (intr->src[0].ssa->num_components != 1U)
      return false;
   unsigned cs = nir_intrinsic_cluster_size(intr);
   return cs == 0U || cs >= state->subgroup_size;
}

static void
volcanic_emit_vec_reduce_stage(nir_builder *b,
                               nir_deref_instr *deref,
                               nir_def *reduction_base,
                               nir_def *invocation_id,
                               unsigned active_threads,
                               unsigned fanout,
                               nir_deref_instr *dst_deref_override,
                               nir_variable *dst_var_override,
                               nir_op reduction_op,
                               unsigned count,
                               unsigned wrmask)
{
   assert(fanout <= 16U);
   nir_def *cond = active_threads == 1U
                      ? nir_ieq_imm(b, invocation_id, 0U)
                      : nir_ult_imm(b, invocation_id, active_threads);
   nir_if *nif = nir_push_if(b, cond);
   {
      nir_def *base_off =
         active_threads == 1U
            ? reduction_base
            : nir_iadd(b,
                       reduction_base,
                       nir_imul_imm(b, invocation_id, fanout));
      nir_def *acc = NULL;
      if ((fanout & 1U) == 0U && count >= 2U && count <= 4U &&
          util_is_power_of_two_nonzero(fanout)) {
         const glsl_type *vtype8 = glsl_vector_type(GLSL_TYPE_UINT, 8);
         nir_def *acc_comps[4] = { NULL };
         for (unsigned j = 0; j < fanout; j += 2U) {
            nir_def *off = j ? nir_iadd_imm(b, base_off, j) : base_off;
            nir_deref_instr *elem = nir_build_deref_array(b, deref, off);
            nir_deref_instr *burst =
               nir_build_deref_cast(b, &elem->def, nir_var_mem_shared,
                                    vtype8, 16);
            nir_def *ld8 =
               nir_load_deref_with_access(b, burst, ACCESS_COHERENT);
            for (unsigned c = 0; c < count; ++c) {
               nir_def *pair =
                  do_reduction_op(b, reduction_op,
                                  nir_channel(b, ld8, c),
                                  nir_channel(b, ld8, 4U + c));
               acc_comps[c] = acc_comps[c]
                                 ? do_reduction_op(b, reduction_op,
                                                   acc_comps[c], pair)
                                 : pair;
            }
         }
         acc = nir_vec(b, acc_comps, count);
      } else {
         for (unsigned j = 0; j < fanout; ++j) {
            nir_def *off = j ? nir_iadd_imm(b, base_off, j) : base_off;
            nir_deref_instr *src_deref =
               volcanic_shared_vec_deref(b, deref, off, count);
            nir_def *v =
               nir_load_deref_with_access(b, src_deref, ACCESS_COHERENT);
            acc = acc ? do_reduction_op(b, reduction_op, acc, v) : v;
         }
      }

      if (dst_var_override) {
         nir_store_var(b, dst_var_override, acc, wrmask);
      } else {
         nir_deref_instr *dst_deref =
            dst_deref_override
               ? dst_deref_override
               : volcanic_shared_vec_deref(b, deref,
                                           nir_iadd(b, reduction_base,
                                                    invocation_id),
                                           count);
         nir_store_deref(b, dst_deref, acc, wrmask);
      }
   }
   nir_pop_if(b, nif);

   if (!dst_var_override)
      volcanic_subgroup_barrier(b);
}

static void
volcanic_lower_reduction_words(nir_builder *b,
                               nir_op reduction_op,
                               nir_def **words,
                               unsigned count,
                               unsigned orig_bit_size,
                               nir_block *block,
                               nir_def **out_words,
                               bool lane0_only,
                               struct subgroup_state *state)
{
   assert(count >= 2U && count <= 4U);
   bool uniform_sg =
      state->subgroup_size == 128U &&
      block_is_subgroup_uniform(b->shader, block, state);

   nir_def *subgroup_id = subgroup_id_val(b, state);
   nir_def *invocation_id = subgroup_invocation_id(b, state);
   nir_def *reduction_base = nir_imul_imm(b, subgroup_id, state->subgroup_size);

   nir_variable *var = subgroup_vec_var(b->shader, state, true, 1U);
   nir_deref_instr *deref = nir_build_deref_var(b, var);
   const glsl_type *vec_type = glsl_vector_type(GLSL_TYPE_UINT, count);
   unsigned wrmask = BITFIELD_MASK(count);

   nir_def *init_scalar = NULL;
   nir_def *is_elected = NULL;
   if (!uniform_sg) {
      if (orig_bit_size == 1U) {
         assert(reduction_op == nir_op_iand ||
                reduction_op == nir_op_ior ||
                reduction_op == nir_op_ixor);
         init_scalar = (reduction_op == nir_op_iand) ? nir_imm_int(b, 1)
                                                     : nir_imm_int(b, 0);
      } else {
         init_scalar = reduction_op_init_val(reduction_op, b, 32U);
      }
      is_elected = nir_ieq(b, invocation_id, nir_first_invocation(b));

      nir_variable *init_iter =
         nir_local_variable_create(b->impl, glsl_uint_type(), "red_v4_init");
      nir_store_var(b, init_iter, nir_imm_int(b, 0), 1);
      nir_def *init_vec = nir_replicate(b, init_scalar, count);
      nir_loop *iloop = nir_push_loop(b);
      iloop->control = nir_loop_control_dont_unroll;
      {
         nir_def *k = nir_load_var(b, init_iter);
         nir_break_if(b, nir_uge_imm(b, k, state->subgroup_size));
         nir_if *init_if = nir_push_if(b, is_elected);
         {
            nir_def *base_off = nir_iadd(b, reduction_base, k);
            for (unsigned u = 0; u < 4U; ++u) {
               nir_def *off = u ? nir_iadd_imm(b, base_off, u) : base_off;
               nir_deref_instr *dst =
                  volcanic_shared_vec_deref(b, deref, off, count);
               nir_store_deref(b, dst, init_vec, wrmask);
            }
         }
         nir_pop_if(b, init_if);
         nir_store_var(b, init_iter, nir_iadd_imm(b, k, 4U), 1);
      }
      nir_pop_loop(b, iloop);

      volcanic_subgroup_barrier(b);
   }

   nir_def *packed = nir_vec(b, words, count);

   nir_deref_instr *inv_deref =
      volcanic_shared_vec_deref(b, deref,
                                nir_iadd(b, reduction_base, invocation_id),
                                count);
   nir_store_deref(b, inv_deref, packed, wrmask);

   volcanic_subgroup_barrier(b);

   nir_deref_instr *out_deref = NULL;
   nir_variable *lane0_var = NULL;
   if (uniform_sg) {
      volcanic_emit_vec_reduce_stage(b, deref, reduction_base, invocation_id,
                                     16U, 8U, NULL, NULL,
                                     reduction_op, count, wrmask);
      if (lane0_only) {
         lane0_var = nir_local_variable_create(b->impl, vec_type, "red_v4_l0");
      } else {
         out_deref = volcanic_shared_vec_deref(b, deref, reduction_base, count);
      }
      volcanic_emit_vec_reduce_stage(b, deref, reduction_base, invocation_id,
                                     1U, 16U, out_deref, lane0_var,
                                     reduction_op, count, wrmask);
   } else {
      nir_variable *sg_var = subgroup_vec_var(b->shader, state, false, 1U);
      out_deref =
         volcanic_shared_vec_deref(b, nir_build_deref_var(b, sg_var),
                                   subgroup_id, count);
      nir_variable *accum_var =
         nir_local_variable_create(b->impl, vec_type, "red_v4_accum");
      nir_variable *i_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "red_v4_iter");
      nir_store_var(b, i_var, nir_imm_int(b, 0), 1);
      nir_store_var(b, accum_var, nir_replicate(b, init_scalar, count), wrmask);

      nir_loop *loop = nir_push_loop(b);
      loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *i = nir_load_var(b, i_var);
         nir_break_if(b, nir_uge_imm(b, i, state->subgroup_size));

         nir_if *nif = nir_push_if(b, is_elected);
         {
            nir_deref_instr *src_deref =
               volcanic_shared_vec_deref(b, deref,
                                         nir_iadd(b, reduction_base, i),
                                         count);
            nir_def *v =
               nir_load_deref_with_access(b, src_deref, ACCESS_COHERENT);
            nir_store_var(b,
                          accum_var,
                          do_reduction_op(b,
                                          reduction_op,
                                          nir_load_var(b, accum_var),
                                          v),
                          wrmask);
         }
         nir_pop_if(b, nif);

         nir_store_var(b, i_var, nir_iadd_imm(b, i, 1U), 1);
      }
      nir_pop_loop(b, loop);

      nir_if *w_if = nir_push_if(b, is_elected);
      {
         nir_store_deref(b, out_deref, nir_load_var(b, accum_var), wrmask);
      }
      nir_pop_if(b, w_if);

      volcanic_subgroup_barrier(b);
   }

   nir_def *loaded =
      lane0_var ? nir_load_var(b, lane0_var)
                : nir_load_deref_with_access(b, out_deref, ACCESS_COHERENT);
   for (unsigned i = 0; i < count; ++i) {
      out_words[i] =
         finish_volcanic_reduction_word(b,
                                        reduction_op,
                                        nir_channel(b, loaded, i),
                                        orig_bit_size);
   }
}

static unsigned
shuffle_batch_packed_dwords(nir_intrinsic_instr **batch,
                            unsigned count,
                            const nir_def *extra)
{
   unsigned scalar16 = 0U;
   unsigned other_dw = 0U;
   for (unsigned i = 0; i < count; ++i) {
      const nir_def *v = batch[i]->src[0].ssa;
      if (v->bit_size == 16U && v->num_components == 1U)
         ++scalar16;
      else
         other_dw += pack_val_dword_count(v);
   }
   if (extra) {
      if (extra->bit_size == 16U && extra->num_components == 1U)
         ++scalar16;
      else
         other_dw += pack_val_dword_count(extra);
   }
   return other_dw + DIV_ROUND_UP(scalar16, 2U);
}

static bool
volcanic_coalesce_shuffles(nir_shader *shader, struct subgroup_state *state)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         for (nir_instr *instr = nir_block_first_instr(block); instr; ) {
            if (instr->type != nir_instr_type_intrinsic) {
               instr = nir_instr_next(instr);
               continue;
            }
            nir_intrinsic_instr *first = nir_instr_as_intrinsic(instr);
            if (first->intrinsic != nir_intrinsic_shuffle &&
                first->intrinsic != nir_intrinsic_read_invocation) {
               instr = nir_instr_next(instr);
               continue;
            }
            unsigned total_dwords = pack_val_dword_count(first->src[0].ssa);
            if (total_dwords >= 8U) {
               instr = nir_instr_next(instr);
               continue;
            }

            const unsigned max_count = 8U;
            nir_intrinsic_instr *batch[9] = { first };
            unsigned count = 1U;

            nir_def *blocked_defs[192];
            unsigned num_blocked = 0U;
            blocked_defs[num_blocked++] = &first->def;

            nir_instr *hoistable[128];
            unsigned num_hoistable = 0U;
            unsigned commit_hoist = 0U;

            nir_variable *stored_vars[32];
            unsigned num_stored = 0U;
            bool stored_overflow = false;

            nir_instr *scan = nir_instr_next(instr);
            unsigned steps = 0U;
            while (scan && steps < 128U && num_blocked < 192U &&
                   num_hoistable < 128U && count < max_count) {
               ++steps;

               if (scan->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *cand = nir_instr_as_intrinsic(scan);
                  if (cand->intrinsic == first->intrinsic) {
                     if (def_in_list(cand->src[0].ssa, blocked_defs, num_blocked) ||
                         def_in_list(cand->src[1].ssa, blocked_defs, num_blocked) ||
                         !same_shuffle_index(cand->src[1].ssa,
                                             first->src[1].ssa,
                                             0U))
                        break;

                     unsigned next_dw =
                        shuffle_batch_packed_dwords(batch, count,
                                                    cand->src[0].ssa);
                     if (next_dw > 8U)
                        break;

                     batch[count++] = cand;
                     batch[count] = NULL;
                     blocked_defs[num_blocked++] = &cand->def;
                     commit_hoist = num_hoistable;
                     scan = nir_instr_next(scan);
                     continue;
                  }

                  if (is_pure_subgroup_sysval(cand->intrinsic)) {
                     hoistable[num_hoistable++] = scan;
                     scan = nir_instr_next(scan);
                     continue;
                  }

                  if (cand->intrinsic == nir_intrinsic_store_deref &&
                      nir_deref_mode_is(nir_src_as_deref(cand->src[0]),
                                        nir_var_function_temp)) {
                     nir_variable *var =
                        nir_deref_instr_get_variable(nir_src_as_deref(cand->src[0]));
                     if (!var || num_stored >= ARRAY_SIZE(stored_vars)) {
                        stored_overflow = true;
                     } else {
                        stored_vars[num_stored++] = var;
                     }
                     scan = nir_instr_next(scan);
                     continue;
                  }

                  if (cand->intrinsic == nir_intrinsic_load_deref &&
                      nir_deref_mode_is(nir_src_as_deref(cand->src[0]),
                                        nir_var_function_temp) &&
                      !stored_overflow) {
                     nir_variable *var =
                        nir_deref_instr_get_variable(nir_src_as_deref(cand->src[0]));
                     bool written = !var;
                     for (unsigned s = 0; !written && s < num_stored; ++s)
                        written = stored_vars[s] == var;
                     struct coalesce_def_list blk = {
                        .defs = blocked_defs,
                        .count = num_blocked,
                     };
                     if (!written && nir_foreach_src(scan, src_not_in_def_list, &blk)) {
                        hoistable[num_hoistable++] = scan;
                        scan = nir_instr_next(scan);
                        continue;
                     }
                  }

                  break;
               }

               if (scan->type == nir_instr_type_alu ||
                   scan->type == nir_instr_type_load_const ||
                   scan->type == nir_instr_type_undef ||
                   scan->type == nir_instr_type_deref) {
                  struct coalesce_def_list blk = {
                     .defs = blocked_defs,
                     .count = num_blocked,
                  };
                  if (nir_foreach_src(scan, src_not_in_def_list, &blk)) {
                     hoistable[num_hoistable++] = scan;
                  } else {
                     nir_def *d = nir_instr_def(scan);
                     if (d)
                        blocked_defs[num_blocked++] = d;
                  }
                  scan = nir_instr_next(scan);
                  continue;
               }

               break;
            }

            if (count > 1U) {
               nir_instr *resume = nir_instr_next(&batch[count - 1U]->instr);
               for (unsigned i = 0; i < commit_hoist; ++i)
                  nir_instr_move(nir_before_instr(&first->instr), hoistable[i]);
               impl_progress |= volcanic_lower_shuffle_batch(&b, batch, count, state);
               instr = resume;
               continue;
            }
            instr = nir_instr_next(instr);
         }
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}

static bool
volcanic_instr_is_pure_for_hoist(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
   case nir_instr_type_phi:
      return true;
   case nir_instr_type_intrinsic:
      return is_pure_subgroup_sysval(nir_instr_as_intrinsic(instr)->intrinsic);
   default:
      return false;
   }
}

struct hoist_dep_ctx {
   nir_block *dest_block;
   nir_instr **deps;
   unsigned *num_deps;
   unsigned max_deps;
   bool valid;
};

static bool
collect_hoist_dep_def(nir_def *def, struct hoist_dep_ctx *ctx);

static bool
collect_hoist_dep_src_cb(nir_src *src, void *cb_data)
{
   struct hoist_dep_ctx *ctx = cb_data;
   if (!collect_hoist_dep_def(src->ssa, ctx)) {
      ctx->valid = false;
      return false;
   }
   return true;
}

static bool
collect_hoist_dep_def(nir_def *def, struct hoist_dep_ctx *ctx)
{
   nir_instr *di = nir_def_instr(def);
   if (nir_block_dominates(di->block, ctx->dest_block))
      return true;

   for (unsigned i = 0; i < *ctx->num_deps; ++i) {
      if (ctx->deps[i] == di)
         return true;
   }

   if (di->type == nir_instr_type_phi ||
       !volcanic_instr_is_pure_for_hoist(di))
      return false;

   if (!nir_foreach_src(di, collect_hoist_dep_src_cb, ctx) || !ctx->valid)
      return false;

   if (*ctx->num_deps >= ctx->max_deps)
      return false;

   ctx->deps[(*ctx->num_deps)++] = di;
   return true;
}

static bool
cf_list_find_hoistable_reduce(struct exec_list *cf_list,
                              nir_block *dest_block,
                              bool need_match,
                              nir_op match_op,
                              unsigned match_bs,
                              const struct subgroup_state *state,
                              nir_intrinsic_instr **cand_out,
                              nir_instr **deps,
                              unsigned *num_deps,
                              unsigned max_deps,
                              unsigned depth)
{
   if (!depth)
      return false;

   foreach_list_typed(nir_cf_node, cf, node, cf_list) {
      if (cf->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(cf);
         nir_foreach_instr(instr, blk) {
            if (volcanic_instr_is_pure_for_hoist(instr))
               continue;

            if (instr->type != nir_instr_type_intrinsic)
               return false;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!is_full_subgroup_scalar_reduce(intr, state))
               return false;

            if (need_match &&
                (nir_intrinsic_reduction_op(intr) != match_op ||
                 intr->src[0].ssa->bit_size != match_bs))
               return false;

            unsigned saved = *num_deps;
            struct hoist_dep_ctx ctx = {
               .dest_block = dest_block,
               .deps = deps,
               .num_deps = num_deps,
               .max_deps = max_deps,
               .valid = true,
            };
            if (!collect_hoist_dep_def(intr->src[0].ssa, &ctx) || !ctx.valid) {
               *num_deps = saved;
               return false;
            }
            *cand_out = intr;
            return true;
         }
      } else if (cf->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(cf);
         if (nir_src_is_divergent(&nif->condition) ||
             !exec_list_is_singular(&nif->else_list) ||
             !exec_list_is_empty(&nir_if_first_else_block(nif)->instr_list))
            return false;

         if (cf_list_find_hoistable_reduce(&nif->then_list, dest_block,
                                           need_match, match_op, match_bs,
                                           state, cand_out, deps, num_deps,
                                           max_deps, depth - 1U))
            return true;
         return false;
      } else {
         return false;
      }
   }
   return false;
}

static bool
volcanic_hoist_uniform_reduces(nir_shader *shader,
                               const struct subgroup_state *state)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      bool again = true;

      while (again) {
         pco_diag_inc_iter();
         again = false;
         nir_metadata_require(impl, nir_metadata_dominance);

         nir_foreach_block(block, impl) {
            unsigned match_count = 0U;
            nir_op match_op = nir_num_opcodes;
            unsigned match_bs = 0U;
            bool blocked = false;

            nir_foreach_instr_reverse(instr, block) {
               if (instr->type == nir_instr_type_jump ||
                   volcanic_instr_is_pure_for_hoist(instr))
                  continue;

               if (instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (is_full_subgroup_scalar_reduce(intr, state)) {
                     nir_op rop = nir_intrinsic_reduction_op(intr);
                     unsigned rbs = intr->src[0].ssa->bit_size;
                     if (!match_count) {
                        match_op = rop;
                        match_bs = rbs;
                        match_count = 1U;
                        continue;
                     }
                     if (rop == match_op && rbs == match_bs) {
                        ++match_count;
                        continue;
                     }
                  }
               }
               blocked = true;
               break;
            }
            (void)blocked;
            if (match_count >= 4U)
               continue;

            nir_intrinsic_instr *cand = NULL;
            nir_instr *deps[32];
            unsigned num_deps = 0U;

            for (nir_cf_node *scan = nir_cf_node_next(&block->cf_node);
                 scan;
                 scan = nir_cf_node_next(scan)) {
               if (scan->type == nir_cf_node_block) {
                  nir_block *nb = nir_cf_node_as_block(scan);
                  bool pure = true;
                  nir_foreach_instr(ni, nb) {
                     if (!volcanic_instr_is_pure_for_hoist(ni)) {
                        pure = false;
                        break;
                     }
                  }
                  if (!pure)
                     break;
                  continue;
               }
               if (scan->type != nir_cf_node_if)
                  break;

               nir_if *nif = nir_cf_node_as_if(scan);
               if (nir_src_is_divergent(&nif->condition) ||
                   !exec_list_is_singular(&nif->else_list) ||
                   !exec_list_is_empty(&nir_if_first_else_block(nif)->instr_list))
                  break;

               if (match_count > 0U) {
                  if (cf_list_find_hoistable_reduce(&nif->then_list, block,
                                                    true, match_op, match_bs,
                                                    state, &cand, deps,
                                                    &num_deps, ARRAY_SIZE(deps),
                                                    8U))
                     break;
                  /* Only keep scanning past completely empty uniform ifs. */
                  if (!exec_list_is_singular(&nif->then_list) ||
                      !exec_list_is_empty(&nir_if_first_then_block(nif)->instr_list))
                     break;
                  continue;
               }

               /* Two sibling uniform ifs: hoist first if second matches it. */
               nir_intrinsic_instr *cand0 = NULL;
               nir_instr *deps0[32];
               unsigned num_deps0 = 0U;
               if (!cf_list_find_hoistable_reduce(&nif->then_list, block,
                                                  false, nir_num_opcodes, 0U,
                                                  state, &cand0, deps0,
                                                  &num_deps0, ARRAY_SIZE(deps0),
                                                  8U))
                  break;

               nir_cf_node *sib = nir_cf_node_next(scan);
               while (sib && sib->type == nir_cf_node_block) {
                  nir_block *jb = nir_cf_node_as_block(sib);
                  bool pure = true;
                  nir_foreach_instr(ni, jb) {
                     if (!volcanic_instr_is_pure_for_hoist(ni)) {
                        pure = false;
                        break;
                     }
                  }
                  if (!pure) {
                     sib = NULL;
                     break;
                  }
                  sib = nir_cf_node_next(sib);
               }
               if (!sib || sib->type != nir_cf_node_if)
                  break;

               nir_if *nif1 = nir_cf_node_as_if(sib);
               if (nir_src_is_divergent(&nif1->condition) ||
                   !exec_list_is_singular(&nif1->else_list) ||
                   !exec_list_is_empty(&nir_if_first_else_block(nif1)->instr_list))
                  break;

               nir_intrinsic_instr *cand1 = NULL;
               nir_instr *deps1[32];
               unsigned num_deps1 = 0U;
               if (cf_list_find_hoistable_reduce(&nif1->then_list, block, true,
                                                 nir_intrinsic_reduction_op(cand0),
                                                 cand0->src[0].ssa->bit_size,
                                                 state, &cand1, deps1,
                                                 &num_deps1, ARRAY_SIZE(deps1),
                                                 8U)) {
                  cand = cand0;
                  num_deps = num_deps0;
                  memcpy(deps, deps0, num_deps * sizeof(deps[0]));
               }
               break;
            }

            if (cand) {
               nir_cursor dst = nir_after_block_before_jump(block);
               for (unsigned i = 0; i < num_deps; ++i)
                  nir_instr_move(dst, deps[i]);
               nir_instr_move(dst, &cand->instr);
               again = true;
               impl_progress = true;
               break;
            }
         }
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

static bool
reduction_op_is_butterfly(nir_op op)
{
   switch (op) {
   case nir_op_iadd:
   case nir_op_imul:
   case nir_op_umin:
   case nir_op_imin:
   case nir_op_umax:
   case nir_op_imax:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_fmin:
   case nir_op_fmax:
      return true;
   default:
      return false;
   }
}

static bool
is_butterfly_invoc_scalar(const nir_shader *shader,
                          nir_scalar s,
                          const struct subgroup_state *state,
                          unsigned depth)
{
   if (!s.def || !depth)
      return false;
   s = nir_scalar_resolved(s.def, s.comp);
   if (nir_scalar_is_intrinsic(s)) {
      switch (nir_scalar_intrinsic_op(s)) {
      case nir_intrinsic_load_subgroup_invocation:
      case nir_intrinsic_load_instance_num_pco:
         return true;
      case nir_intrinsic_load_local_invocation_index:
         return !shader->info.workgroup_size_variable &&
                subgroup_num_invocations(shader, state) <= state->subgroup_size;
      default:
         return false;
      }
   }
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iand) {
      unsigned req = state->subgroup_size - 1U;
      for (unsigned c = 0; c < 2U; ++c) {
         nir_scalar m = nir_scalar_chase_alu_src(s, c);
         m = nir_scalar_resolved(m.def, m.comp);
         if (nir_scalar_is_const(m) && (nir_scalar_as_uint(m) & req) == req) {
            nir_scalar other = nir_scalar_chase_alu_src(s, 1U - c);
            other = nir_scalar_resolved(other.def, other.comp);
            if (nir_scalar_is_intrinsic(other) &&
                nir_scalar_intrinsic_op(other) ==
                   nir_intrinsic_load_local_invocation_index)
               return true;
            return is_butterfly_invoc_scalar(shader, other, state, depth - 1U);
         }
      }
   }
   return false;
}

static bool
xor_mask_of_invoc(const nir_shader *shader,
                  nir_def *idx,
                  const struct subgroup_state *state,
                  unsigned *mask_out)
{
   nir_scalar s = nir_scalar_resolved(idx, 0);
   unsigned req = state->subgroup_size - 1U;
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iand) {
      for (unsigned c = 0; c < 2U; ++c) {
         nir_scalar m = nir_scalar_resolved(nir_scalar_chase_alu_src(s, c).def,
                                            nir_scalar_chase_alu_src(s, c).comp);
         if (nir_scalar_is_const(m) && (nir_scalar_as_uint(m) & req) == req) {
            s = nir_scalar_chase_alu_src(s, 1U - c);
            s = nir_scalar_resolved(s.def, s.comp);
            break;
         }
      }
   }
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_ixor)
      return false;

   for (unsigned c = 0; c < 2U; ++c) {
      nir_scalar mc = nir_scalar_chase_alu_src(s, c);
      mc = nir_scalar_resolved(mc.def, mc.comp);
      if (nir_scalar_is_const(mc)) {
         uint64_t val = nir_scalar_as_uint(mc);
         if (val > 0ULL && val < state->subgroup_size &&
             util_is_power_of_two_nonzero((unsigned)val) &&
             is_butterfly_invoc_scalar(shader,
                                       nir_scalar_chase_alu_src(s, 1U - c),
                                       state, 4U)) {
            *mask_out = (unsigned)val;
            return true;
         }
      }
   }
   return false;
}

struct butterfly_step {
   nir_alu_instr *alu;
   nir_intrinsic_instr *sh;
   nir_alu_instr *f16_widen;
   nir_alu_instr *u16_cast;
   nir_alu_instr *u32_cast;
   nir_alu_instr *f16_narrow;
   nir_instr *vec_pack;
   unsigned mask;
   uint8_t sh_comp;
};

struct butterfly_chain {
   nir_alu_instr *tail;
   nir_def *head_def;
   uint8_t head_swiz[4];
   unsigned num_comps;
   nir_op op;
   unsigned bit_size;
   bool is_f16_widened;
   unsigned mask_bits;
   unsigned c_lo;
   unsigned c_hi;
   unsigned num_hops;
   struct butterfly_step steps[7];
   uint32_t min_idx;
   uint32_t max_idx;
};

static bool
scalar_uses_only_in_set(const nir_def *def,
                        const nir_instr *u0,
                        const nir_instr *u1)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *ui = nir_src_use_instr(src);
      if (ui != u0 && ui != u1)
         return false;
   }
   return true;
}

static bool
alu_src_is_identity(const nir_alu_src *src, unsigned num_comps)
{
   if (src->src.ssa->num_components != num_comps)
      return false;
   for (unsigned c = 0; c < num_comps; ++c) {
      if (src->swizzle[c] != c)
         return false;
   }
   return true;
}

static nir_def *
chase_identity_mov_def(nir_def *def, unsigned num_comps)
{
   for (unsigned d = 0; d < 8U; ++d) {
      nir_instr *instr = nir_def_instr(def);
      if (instr->type != nir_instr_type_alu)
         break;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_mov || !alu_src_is_identity(&alu->src[0], num_comps))
         break;
      def = alu->src[0].src.ssa;
   }
   return def;
}

static bool
match_butterfly_step(const nir_shader *shader,
                     nir_alu_instr *cur,
                     nir_block *block,
                     const struct subgroup_state *state,
                     struct butterfly_step *step_out,
                     nir_def **prev_def_out,
                     uint8_t *prev_swiz_out,
                     bool *widened_out)
{
   const unsigned num_comps = cur->def.num_components;
   if (cur->instr.block != block || num_comps == 0U || num_comps > 4U ||
       !reduction_op_is_butterfly(cur->op))
      return false;

   for (unsigned slot = 0; slot < 2U; ++slot) {
      nir_alu_src peer_src = cur->src[slot];
      nir_alu_src keep_src = cur->src[1U - slot];
      if (num_comps > 1U &&
          (!alu_src_is_identity(&peer_src, num_comps) ||
           !alu_src_is_identity(&keep_src, num_comps)))
         continue;

      nir_scalar keep_res = { 0 };
      nir_def *keep_vec = NULL;
      if (num_comps == 1U)
         keep_res = nir_scalar_resolved(keep_src.src.ssa, keep_src.swizzle[0]);
      else
         keep_vec = chase_identity_mov_def(keep_src.src.ssa, num_comps);

      nir_intrinsic_instr *sh = NULL;
      nir_alu_instr *widen = NULL;
      nir_alu_instr *u16_cast = NULL;
      nir_alu_instr *u32_cast = NULL;
      uint8_t sh_comp = peer_src.swizzle[0];
      bool is_widened = false;

      nir_def *cur_peer = peer_src.src.ssa;
      nir_instr *pi = nir_def_instr(cur_peer);
      if (pi->type == nir_instr_type_alu) {
         nir_alu_instr *palu = nir_instr_as_alu(pi);
         if (palu->op == nir_op_f2f32 && palu->instr.block == block &&
             (cur->op == nir_op_fadd || cur->op == nir_op_fmax ||
              cur->op == nir_op_fmin) &&
             palu->def.num_components == num_comps &&
             (num_comps == 1U || alu_src_is_identity(&palu->src[0], num_comps)) &&
             scalar_uses_only_in_set(&palu->def, &cur->instr, NULL)) {
            widen = palu;
            is_widened = true;
            cur_peer = palu->src[0].src.ssa;
            if (num_comps == 1U)
               sh_comp = palu->src[0].swizzle[peer_src.swizzle[0]];

            nir_instr *ui = nir_def_instr(cur_peer);
            if (ui->type == nir_instr_type_alu) {
               nir_alu_instr *ualu = nir_instr_as_alu(ui);
               if (ualu->op == nir_op_u2u16 && ualu->instr.block == block &&
                   ualu->def.num_components == num_comps &&
                   (num_comps == 1U ||
                    alu_src_is_identity(&ualu->src[0], num_comps)) &&
                   scalar_uses_only_in_set(&ualu->def, &widen->instr, NULL)) {
                  u16_cast = ualu;
                  cur_peer = ualu->src[0].src.ssa;
                  if (num_comps == 1U)
                     sh_comp = ualu->src[0].swizzle[sh_comp];
               }
            }
         }
      }

      nir_instr *si = nir_def_instr(cur_peer);
      if (si->type == nir_instr_type_intrinsic)
         sh = nir_instr_as_intrinsic(si);

      if (!sh || sh->intrinsic != nir_intrinsic_shuffle ||
          sh->instr.block != block ||
          (num_comps > 1U && sh->def.num_components != num_comps))
         continue;

      unsigned mask = 0U;
      if (!xor_mask_of_invoc(shader, sh->src[1].ssa, state, &mask))
         continue;

      nir_alu_instr *narrow = NULL;
      nir_instr *vec_pack = NULL;
      if (num_comps == 1U) {
         nir_scalar sh_in = nir_scalar_resolved(sh->src[0].ssa, sh_comp);
         nir_instr *raw_sh_src_i = nir_def_instr(sh->src[0].ssa);
         if (raw_sh_src_i != nir_def_instr(sh_in.def) &&
             raw_sh_src_i->type == nir_instr_type_alu &&
             nir_op_is_vec(nir_instr_as_alu(raw_sh_src_i)->op) &&
             raw_sh_src_i->block == block &&
             scalar_uses_only_in_set(&nir_instr_as_alu(raw_sh_src_i)->def,
                                     &sh->instr, NULL))
            vec_pack = raw_sh_src_i;

         if (is_widened && u16_cast) {
            if (!nir_scalar_is_alu(sh_in) ||
                nir_scalar_alu_op(sh_in) != nir_op_u2u32)
               continue;
            u32_cast = nir_instr_as_alu(nir_def_instr(sh_in.def));
            nir_instr *u32_use = vec_pack ? vec_pack : &sh->instr;
            if (u32_cast->instr.block != block ||
                u32_cast->def.num_components != 1U ||
                !scalar_uses_only_in_set(&u32_cast->def, u32_use, NULL))
               continue;
            sh_in = nir_scalar_resolved(u32_cast->src[0].src.ssa,
                                        u32_cast->src[0].swizzle[sh_in.comp]);
         }

         if (is_widened) {
            if (!nir_scalar_is_alu(sh_in) ||
                nir_scalar_alu_op(sh_in) != nir_op_f2f16)
               continue;
            narrow = nir_instr_as_alu(nir_def_instr(sh_in.def));
            nir_instr *narrow_use =
               u32_cast ? &u32_cast->instr : (vec_pack ? vec_pack : &sh->instr);
            if (narrow->instr.block != block ||
                narrow->def.num_components != 1U ||
                !scalar_uses_only_in_set(&narrow->def, narrow_use, NULL))
               continue;
            nir_scalar narrow_in =
               nir_scalar_resolved(narrow->src[0].src.ssa,
                                   narrow->src[0].swizzle[sh_in.comp]);
            if (!nir_scalar_equal(narrow_in, keep_res))
               continue;
         } else {
            if (!nir_scalar_equal(sh_in, keep_res))
               continue;
         }
         *prev_def_out = keep_res.def;
         prev_swiz_out[0] = keep_res.comp;
      } else {
         nir_def *cur_in = sh->src[0].ssa;
         if (is_widened) {
            if (u16_cast) {
               nir_instr *ui = nir_def_instr(cur_in);
               if (ui->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *ualu = nir_instr_as_alu(ui);
               if (ualu->op != nir_op_u2u32 || ualu->instr.block != block ||
                   ualu->def.num_components != num_comps ||
                   !alu_src_is_identity(&ualu->src[0], num_comps) ||
                   !scalar_uses_only_in_set(&ualu->def, &sh->instr, NULL))
                  continue;
               u32_cast = ualu;
               cur_in = ualu->src[0].src.ssa;
            }
            nir_instr *ni = nir_def_instr(cur_in);
            if (ni->type != nir_instr_type_alu)
               continue;
            narrow = nir_instr_as_alu(ni);
            nir_instr *narrow_use = u32_cast ? &u32_cast->instr : &sh->instr;
            if (narrow->op != nir_op_f2f16 || narrow->instr.block != block ||
                narrow->def.num_components != num_comps ||
                !alu_src_is_identity(&narrow->src[0], num_comps) ||
                !scalar_uses_only_in_set(&narrow->def, narrow_use, NULL))
               continue;
            cur_in = narrow->src[0].src.ssa;
         }
         if (chase_identity_mov_def(cur_in, num_comps) != keep_vec)
            continue;
         *prev_def_out = keep_vec;
         for (unsigned c = 0; c < num_comps; ++c)
            prev_swiz_out[c] = c;
      }

      step_out->alu = cur;
      step_out->sh = sh;
      step_out->f16_widen = widen;
      step_out->u16_cast = u16_cast;
      step_out->u32_cast = u32_cast;
      step_out->f16_narrow = narrow;
      step_out->vec_pack = vec_pack;
      step_out->mask = mask;
      step_out->sh_comp = sh_comp;
      *widened_out = is_widened;
      return true;
   }

   return false;
}

static bool
match_butterfly_chain(const nir_shader *shader,
                      nir_alu_instr *tail,
                      nir_block *block,
                      const struct subgroup_state *state,
                      struct butterfly_chain *chain_out)
{
   if (tail->def.bit_size != 16U && tail->def.bit_size != 32U)
      return false;

   const unsigned num_comps = tail->def.num_components;
   if (num_comps == 0U || num_comps > 4U)
      return false;

   struct butterfly_step rev[7];
   unsigned count = 0U;
   unsigned seen_masks = 0U;
   nir_op op = tail->op;
   unsigned bs = tail->def.bit_size;
   bool expected_widened = false;
   nir_def *head_def = NULL;
   uint8_t head_swiz[4] = { 0, 1, 2, 3 };
   nir_alu_instr *cur = tail;

   while (cur && count < 7U) {
      if (cur->op != op || cur->def.bit_size != bs ||
          cur->def.num_components != num_comps)
         break;

      struct butterfly_step step;
      nir_def *prev_def = NULL;
      uint8_t prev_swiz[4] = { 0, 1, 2, 3 };
      bool widened = false;
      if (!match_butterfly_step(shader, cur, block, state, &step, &prev_def,
                                prev_swiz, &widened))
         break;

      if (count == 0U)
         expected_widened = widened;
      else if (widened != expected_widened)
         break;

      if (seen_masks & step.mask)
         break;

      seen_masks |= step.mask;
      rev[count++] = step;
      head_def = prev_def;
      memcpy(head_swiz, prev_swiz, sizeof(head_swiz));

      if (nir_def_instr(prev_def)->type != nir_instr_type_alu)
         break;

      nir_alu_instr *prev_alu = nir_instr_as_alu(nir_def_instr(prev_def));
      if (prev_alu->instr.block != block || prev_alu->op != op ||
          prev_alu->def.num_components != num_comps)
         break;

      /* Intermediate accumulators may only feed cur and next-stage shuf/pack. */
      const nir_instr *u0 = &cur->instr;
      const nir_instr *u1 =
         step.f16_narrow
            ? &step.f16_narrow->instr
            : (step.vec_pack ? step.vec_pack : &step.sh->instr);
      if (!scalar_uses_only_in_set(&prev_alu->def, u0, u1))
         break;

      cur = prev_alu;
   }

   if (count < 2U)
      return false;

   unsigned c_lo = ffs(seen_masks) - 1U;
   unsigned c_hi = c_lo + count;
   if (c_hi > util_logbase2(state->subgroup_size))
      return false;
   if (seen_masks != (((1U << count) - 1U) << c_lo))
      return false;

   unsigned group_size = 1U << count;
   if (group_size > 16U && !(c_lo == 0U && group_size == state->subgroup_size &&
                             !expected_widened && num_comps == 1U))
      return false;

   chain_out->tail = tail;
   chain_out->head_def = head_def;
   memcpy(chain_out->head_swiz, head_swiz, sizeof(head_swiz));
   chain_out->num_comps = num_comps;
   chain_out->op = op;
   chain_out->bit_size = bs;
   chain_out->is_f16_widened = expected_widened;
   chain_out->mask_bits = seen_masks;
   chain_out->c_lo = c_lo;
   chain_out->c_hi = c_hi;
   chain_out->num_hops = count;
   chain_out->min_idx = UINT32_MAX;
   chain_out->max_idx = 0U;

   for (unsigned i = 0; i < count; ++i) {
      struct butterfly_step st = rev[count - 1U - i];
      chain_out->steps[i] = st;
      uint32_t s_idx = MIN2(st.sh->instr.index, st.alu->instr.index);
      if (st.f16_narrow)
         s_idx = MIN2(s_idx, st.f16_narrow->instr.index);
      if (st.u32_cast)
         s_idx = MIN2(s_idx, st.u32_cast->instr.index);
      if (st.vec_pack)
         s_idx = MIN2(s_idx, st.vec_pack->index);
      chain_out->min_idx = MIN2(chain_out->min_idx, s_idx);
      chain_out->max_idx = MAX2(chain_out->max_idx, st.alu->instr.index);
   }

   return true;
}

static bool
instr_allowed_in_butterfly_span(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
   case nir_instr_type_phi:
      return true;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (is_pure_subgroup_sysval(intr->intrinsic))
         return true;
      return intr->intrinsic == nir_intrinsic_shuffle;
   }
   default:
      return false;
   }
}

static bool
butterfly_group_sh_uses_covered(const struct butterfly_chain *chains,
                                const unsigned *grp_indices,
                                unsigned grp_count)
{
   for (unsigned g = 0; g < grp_count; ++g) {
      const struct butterfly_chain *c = &chains[grp_indices[g]];
      for (unsigned k = 0; k < c->num_hops; ++k) {
         nir_intrinsic_instr *sh = c->steps[k].sh;
         nir_foreach_use_including_if(src, &sh->def) {
            if (nir_src_is_if(src))
               return false;
            nir_instr *ui = nir_src_use_instr(src);
            bool found = false;
            for (unsigned h = 0; h < grp_count && !found; ++h) {
               const struct butterfly_chain *d = &chains[grp_indices[h]];
               for (unsigned m = 0; m < d->num_hops; ++m) {
                  if (d->steps[m].sh != sh)
                     continue;
                  nir_instr *expected =
                     d->steps[m].u16_cast
                        ? &d->steps[m].u16_cast->instr
                        : (d->steps[m].f16_widen
                              ? &d->steps[m].f16_widen->instr
                              : &d->steps[m].alu->instr);
                  if (ui == expected) {
                     found = true;
                     break;
                  }
               }
            }
            if (!found)
               return false;
         }
      }
   }
   return true;
}

static bool
chains_share_shuffle(const struct butterfly_chain *a,
                     const struct butterfly_chain *b)
{
   for (unsigned i = 0; i < a->num_hops; ++i) {
      for (unsigned j = 0; j < b->num_hops; ++j) {
         if (a->steps[i].sh == b->steps[j].sh)
            return true;
      }
   }
   return false;
}

static bool
lower_butterfly_group(nir_builder *b,
                      struct butterfly_chain *chains,
                      unsigned num_chains,
                      const unsigned *grp_indices,
                      unsigned grp_count,
                      nir_block *block,
                      bool uniform_sg,
                      struct subgroup_state *state)
{
   const struct butterfly_chain *rep = &chains[grp_indices[0]];
   unsigned c_lo = rep->c_lo;
   unsigned c_hi = rep->c_hi;
   unsigned k = rep->num_hops;
   unsigned G = 1U << k;
   nir_op op = rep->op;
   bool is_f16_w = rep->is_f16_widened;
   unsigned orig_bs = rep->bit_size;

   unsigned total_comps = 0U;
   unsigned comp_base[8];
   for (unsigned g = 0; g < grp_count; ++g) {
      comp_base[g] = total_comps;
      total_comps += chains[grp_indices[g]].num_comps;
   }
   assert(total_comps >= 1U && total_comps <= 8U);

   /* Find insertion point after all heads defined in this block. */
   nir_instr *insert_after = NULL;
   uint32_t cursor_idx = 0U;
   for (unsigned g = 0; g < grp_count; ++g) {
      nir_instr *hi = nir_def_instr(chains[grp_indices[g]].head_def);
      if (hi->block == block && hi->index >= cursor_idx) {
         cursor_idx = hi->index + 1U;
         insert_after = hi;
      }
   }

   /* Ensure no external use of any group tail precedes cursor_idx, and no
    * barrier / memory op / unrelated subgroup op overlaps [min_idx..max_idx].
    */
   uint32_t min_span = UINT32_MAX;
   uint32_t max_span = 0U;
   for (unsigned g = 0; g < grp_count; ++g) {
      const struct butterfly_chain *c = &chains[grp_indices[g]];
      min_span = MIN2(min_span, c->min_idx);
      max_span = MAX2(max_span, c->max_idx);
      nir_foreach_use_including_if(src, &c->tail->def) {
         if (!nir_src_is_if(src) && nir_src_use_instr(src)->block == block &&
             nir_src_use_instr(src)->index < cursor_idx)
            return false;
      }
      if (nir_def_instr(c->head_def)->block == block) {
         for (unsigned h = 0; h < grp_count; ++h) {
            if (nir_def_instr(c->head_def) == &chains[grp_indices[h]].tail->instr)
               return false;
         }
      }
   }

   nir_instr *min_span_instr = NULL;
   nir_foreach_instr(bi, block) {
      if (bi->index < min_span || bi->index > max_span)
         continue;
      if (!min_span_instr)
         min_span_instr = bi;
      if (!instr_allowed_in_butterfly_span(bi))
         return false;
      if (bi->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(bi)->intrinsic == nir_intrinsic_shuffle) {
         bool in_group = false;
         for (unsigned g = 0; g < grp_count && !in_group; ++g) {
            const struct butterfly_chain *c = &chains[grp_indices[g]];
            for (unsigned m = 0; m < c->num_hops; ++m) {
               if (&c->steps[m].sh->instr == bi) {
                  in_group = true;
                  break;
               }
            }
         }
         if (!in_group)
            return false;
      }
   }

   if (!butterfly_group_sh_uses_covered(chains, grp_indices, grp_count))
      return false;

   /* Place after all local heads and never before the first chain instruction
    * (so leading barriers/side-effects preceding min_span stay ordered).
    */
   uint32_t emit_idx = min_span;
   if (insert_after && insert_after->index >= min_span) {
      b->cursor = nir_after_instr(insert_after);
      emit_idx = insert_after->index;
   } else if (min_span_instr) {
      b->cursor = nir_before_instr(min_span_instr);
   } else {
      b->cursor = nir_before_block(block);
   }

   nir_def *heads[8];
   for (unsigned g = 0; g < grp_count; ++g) {
      const struct butterfly_chain *c = &chains[grp_indices[g]];
      for (unsigned ci = 0; ci < c->num_comps; ++ci)
         heads[comp_base[g] + ci] = nir_channel(b, c->head_def, c->head_swiz[ci]);
   }

   /* Reuse lower_reduction_volcanic_scalar/words only when subgroup-uniform. */
   if (uniform_sg && !is_f16_w && c_lo == 0U &&
       (G == state->subgroup_size || (G <= 8U && total_comps == 1U)) &&
       total_comps <= 4U) {
      if (total_comps == 1U) {
         nir_def *red = nir_reduce(b, heads[0], .reduction_op = op,
                                   .cluster_size = (G == state->subgroup_size) ? 0U : G);
         nir_def *old_def = &chains[grp_indices[0]].tail->def;
         nir_def_rewrite_uses(old_def, red);
         for (unsigned c = 0; c < num_chains; ++c) {
            if (chains[c].head_def == old_def)
               chains[c].head_def = red;
         }
      } else {
         nir_def *red = nir_reduce(b, nir_vec(b, heads, total_comps),
                                   .reduction_op = op, .cluster_size = 0U);
         for (unsigned g = 0; g < grp_count; ++g) {
            const struct butterfly_chain *c = &chains[grp_indices[g]];
            nir_def *sub_comps[4];
            for (unsigned ci = 0; ci < c->num_comps; ++ci)
               sub_comps[ci] = nir_channel(b, red, comp_base[g] + ci);
            nir_def *v = c->num_comps == 1U ? sub_comps[0]
                                            : nir_vec(b, sub_comps, c->num_comps);
            nir_def *old_def = &c->tail->def;
            nir_def_rewrite_uses(old_def, v);
            for (unsigned cj = 0; cj < num_chains; ++cj) {
               if (chains[cj].head_def == old_def)
                  chains[cj].head_def = v;
            }
         }
      }
   } else {
      bool pack_16 = is_f16_w || orig_bs == 16U;
      unsigned num_dwords =
         pack_16 ? DIV_ROUND_UP(total_comps, 2U) : total_comps;
      assert(num_dwords >= 1U && num_dwords <= 4U);
      unsigned stride_dwords =
         num_dwords == 1U ? 1U : (num_dwords == 2U ? 2U : 4U);

      nir_def *words[4] = { NULL };
      if (pack_16) {
         for (unsigned w = 0; w < num_dwords; ++w) {
            nir_def *h0 = is_f16_w ? nir_f2f16(b, heads[w * 2U]) : heads[w * 2U];
            nir_def *lo = nir_u2u32(b, h0);
            if (w * 2U + 1U < total_comps) {
               nir_def *h1 = is_f16_w ? nir_f2f16(b, heads[w * 2U + 1U])
                                      : heads[w * 2U + 1U];
               nir_def *hi = nir_ishl_imm(b, nir_u2u32(b, h1), 16);
               words[w] = nir_ior(b, lo, hi);
            } else {
               words[w] = lo;
            }
         }
      } else {
         for (unsigned w = 0; w < num_dwords; ++w)
            words[w] = heads[w];
      }

      nir_def *sg_id = subgroup_id_val(b, state);
      nir_def *invoc = subgroup_invocation_id(b, state);
      /* When aliasing per_invoc_vec4_var (16B/slot) as uvec2 (8B/slot), scale
       * sg_base by 2 so every subgroup keeps its own disjoint 2 KiB region.
       */
      unsigned sg_stride =
         (stride_dwords == 2U) ? (state->subgroup_size * 2U)
                               : state->subgroup_size;
      nir_def *sg_base = nir_imul_imm(b, sg_id, sg_stride);

      nir_def *group_id;
      nir_def *st_slot;
      nir_def *grp_base;
      unsigned low_mask = (1U << c_lo) - 1U;
      if (c_lo == 0U) {
         st_slot = nir_iadd(b, sg_base, invoc);
         grp_base =
            nir_iadd(b, sg_base, nir_iand_imm(b, invoc, ~(G - 1U)));
      } else {
         if (c_hi == util_logbase2(state->subgroup_size)) {
            group_id = nir_iand_imm(b, invoc, low_mask);
         } else {
            nir_def *hi_bits =
               nir_iand_imm(b, nir_ushr_imm(b, invoc, k), ~low_mask);
            group_id = nir_ior(b, hi_bits, nir_iand_imm(b, invoc, low_mask));
         }
         nir_def *local_rank =
            nir_iand_imm(b, nir_ushr_imm(b, invoc, c_lo), G - 1U);
         nir_def *transposed =
            nir_iadd(b, nir_imul_imm(b, group_id, G), local_rank);
         st_slot = nir_iadd(b, sg_base, transposed);
         grp_base = nir_iadd(b, sg_base, nir_imul_imm(b, group_id, G));
      }

      nir_variable *var =
         (stride_dwords == 1U) ? subgroup_var(b->shader, state, true)
                               : subgroup_vec_var(b->shader, state, true, 1U);
      nir_deref_instr *base = nir_build_deref_var(b, var);
      nir_deref_instr *uvec2_base = NULL;
      if (stride_dwords == 2U) {
         nir_deref_instr *elem0 = nir_build_deref_array_imm(b, base, 0);
         uvec2_base = nir_build_deref_cast_with_alignment(
            b, &elem0->def, nir_var_mem_shared,
            glsl_vector_type(GLSL_TYPE_UINT, 2), 8, 8, 0);
      }

      if (stride_dwords == 1U) {
         nir_deref_instr *st = nir_build_deref_array(b, base, st_slot);
         nir_store_deref(b, st, words[0], 1);
      } else if (stride_dwords == 2U) {
         nir_deref_instr *st =
            nir_build_deref_ptr_as_array(b, uvec2_base, st_slot);
         nir_store_deref(b, st, nir_vec(b, words, 2), 0x3);
      } else {
         nir_deref_instr *st =
            volcanic_shared_vec_deref(b, base, st_slot, num_dwords);
         nir_store_deref(b, st, nir_vec(b, words, num_dwords),
                         BITFIELD_MASK(num_dwords));
      }

      volcanic_subgroup_barrier(b);

      unsigned total_ld_words = G * stride_dwords;
      unsigned burst_words = MIN2(8U, total_ld_words);
      unsigned elems_per_burst = burst_words / stride_dwords;
      const glsl_type *burst_type =
         glsl_vector_type(GLSL_TYPE_UINT, burst_words);
      unsigned burst_align =
         stride_dwords == 4U ? 16U : (stride_dwords == 2U ? 8U : MIN2(32U, G * 4U));

      nir_def *acc[8] = { NULL };
      for (unsigned off = 0; off < G; off += elems_per_burst) {
         nir_def *slot = off ? nir_iadd_imm(b, grp_base, off) : grp_base;
         nir_deref_instr *elem =
            (stride_dwords == 2U)
               ? nir_build_deref_ptr_as_array(b, uvec2_base, slot)
               : nir_build_deref_array(b, base, slot);
         nir_deref_instr *burst =
            nir_build_deref_cast_with_alignment(b, &elem->def,
                                                nir_var_mem_shared, burst_type,
                                                burst_words * 4U, burst_align,
                                                0);
         nir_def *ld = nir_load_deref_with_access(b, burst, ACCESS_COHERENT);
         for (unsigned ch = 0; ch < total_comps; ++ch) {
            nir_def *burst_vals[8];
            for (unsigned e = 0; e < elems_per_burst; ++e) {
               unsigned base_w = e * stride_dwords;
               if (pack_16) {
                  nir_def *w = nir_channel(b, ld, base_w + ch / 2U);
                  nir_def *h = nir_u2u16(b, (ch & 1U) ? nir_ushr_imm(b, w, 16) : w);
                  burst_vals[e] = is_f16_w ? nir_f2f32(b, h) : h;
               } else {
                  burst_vals[e] = nir_channel(b, ld, base_w + ch);
               }
            }
            nir_def *chunk = combine_tree(b, op, burst_vals, elems_per_burst);
            acc[ch] = acc[ch] ? do_reduction_op(b, op, acc[ch], chunk) : chunk;
         }
      }

      for (unsigned g = 0; g < grp_count; ++g) {
         const struct butterfly_chain *c = &chains[grp_indices[g]];
         nir_def *res = c->num_comps == 1U
                           ? acc[comp_base[g]]
                           : nir_vec(b, &acc[comp_base[g]], c->num_comps);
         nir_def *old_def = &c->tail->def;
         nir_def_rewrite_uses(old_def, res);
         for (unsigned cj = 0; cj < num_chains; ++cj) {
            if (chains[cj].head_def == old_def)
               chains[cj].head_def = res;
         }
      }
   }

   /* Remove dead chain instructions cleanly. */
   nir_instr *dead[192];
   unsigned num_dead = 0U;
   for (unsigned g = 0; g < grp_count; ++g) {
      const struct butterfly_chain *c = &chains[grp_indices[g]];
      for (unsigned m = 0; m < c->num_hops; ++m) {
         nir_instr *cands[7] = {
            &c->steps[m].alu->instr,
            c->steps[m].f16_widen ? &c->steps[m].f16_widen->instr : NULL,
            c->steps[m].u16_cast ? &c->steps[m].u16_cast->instr : NULL,
            &c->steps[m].sh->instr,
            c->steps[m].u32_cast ? &c->steps[m].u32_cast->instr : NULL,
            c->steps[m].vec_pack,
            c->steps[m].f16_narrow ? &c->steps[m].f16_narrow->instr : NULL,
         };
         for (unsigned ci = 0; ci < ARRAY_SIZE(cands); ++ci) {
            if (!cands[ci])
               continue;
            bool seen = false;
            for (unsigned d = 0; d < num_dead && !seen; ++d)
               seen = dead[d] == cands[ci];
            if (!seen && num_dead < ARRAY_SIZE(dead))
               dead[num_dead++] = cands[ci];
         }
      }
   }

   bool removed_any = true;
   while (removed_any) {
      removed_any = false;
      for (unsigned d = 0; d < num_dead; ++d) {
         if (!dead[d])
            continue;
         nir_def *dd = nir_instr_def(dead[d]);
         if (dd && nir_def_is_unused(dd)) {
            nir_instr_remove(dead[d]);
            dead[d] = NULL;
            removed_any = true;
         }
      }
   }

   nir_foreach_instr(ri, block) {
      if (ri->index == 0U)
         ri->index = emit_idx;
   }

   return true;
}

static bool
volcanic_lower_butterfly_shuffles(nir_shader *shader,
                                  struct subgroup_state *state)
{
   if (state->subgroup_size != 128U)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block(block, impl) {
         bool uniform_sg = block_is_subgroup_uniform(shader, block, state);

         uint32_t idx = 1U;
         nir_foreach_instr(instr, block)
            instr->index = idx++;

         struct butterfly_chain chains[32];
         unsigned num_chains = 0U;
         nir_instr *claimed[256];
         unsigned num_claimed = 0U;

         nir_foreach_instr_reverse(instr, block) {
            if (instr->type != nir_instr_type_alu || num_chains >= ARRAY_SIZE(chains))
               continue;
            bool is_claimed = false;
            for (unsigned c = 0; c < num_claimed && !is_claimed; ++c)
               is_claimed = claimed[c] == instr;
            if (is_claimed)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            struct butterfly_chain chain;
            if (!match_butterfly_chain(shader, alu, block, state, &chain))
               continue;

            for (unsigned k = 0; k < chain.num_hops; ++k) {
               if (num_claimed < ARRAY_SIZE(claimed))
                  claimed[num_claimed++] = &chain.steps[k].alu->instr;
            }
            chains[num_chains++] = chain;
         }

         if (!num_chains)
            continue;

         /* Reverse so chains are ordered earliest -> latest in block. */
         for (unsigned i = 0; i < num_chains / 2U; ++i) {
            struct butterfly_chain tmp = chains[i];
            chains[i] = chains[num_chains - 1U - i];
            chains[num_chains - 1U - i] = tmp;
         }

         bool lowered[32] = { false };
         for (unsigned i = 0; i < num_chains; ++i) {
            if (lowered[i])
               continue;

            unsigned max_comps =
               (chains[i].is_f16_widened || chains[i].bit_size == 16U) ? 8U : 4U;
            unsigned grp[8];
            unsigned grp_count = 0U;
            unsigned cur_comps = chains[i].num_comps;
            grp[grp_count++] = i;

            for (unsigned j = i + 1U; j < num_chains && grp_count < 8U; ++j) {
               if (lowered[j])
                  continue;
               if (chains[j].op != chains[i].op ||
                   chains[j].c_lo != chains[i].c_lo ||
                   chains[j].c_hi != chains[i].c_hi ||
                   chains[j].is_f16_widened != chains[i].is_f16_widened ||
                   chains[j].bit_size != chains[i].bit_size ||
                   cur_comps + chains[j].num_comps > max_comps)
                  continue;
               grp[grp_count++] = j;
               cur_comps += chains[j].num_comps;
            }

            /* Also keep any vecN siblings together cleanly. */
            if (grp_count > 1U) {
               bool has_shared = false;
               for (unsigned a = 0; a < grp_count && !has_shared; ++a) {
                  for (unsigned j = 0; j < num_chains && !has_shared; ++j) {
                     if (lowered[j])
                        continue;
                     bool in_grp = false;
                     for (unsigned c = 0; c < grp_count; ++c)
                        in_grp |= grp[c] == j;
                     if (!in_grp && chains_share_shuffle(&chains[grp[a]], &chains[j]))
                        has_shared = true;
                  }
               }
               if (has_shared)
                  grp_count = 1U;
            }

            if (lower_butterfly_group(&b, chains, num_chains, grp, grp_count,
                                      block, uniform_sg, state)) {
               for (unsigned g = 0; g < grp_count; ++g)
                  lowered[grp[g]] = true;
               impl_progress = true;
            } else if (grp_count > 1U &&
                       lower_butterfly_group(&b, chains, num_chains, grp, 1U,
                                             block, uniform_sg, state)) {
               lowered[i] = true;
               impl_progress = true;
            }
         }
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

static nir_def *
quad_swap_x_words(nir_builder *b, nir_def *val)
{
   nir_def *words[8] = { NULL };
   unsigned num_words = 0U;
   pack_val_to_u32_words(b, val, words, &num_words);
   assert(num_words <= ARRAY_SIZE(words));
   for (unsigned w = 0; w < num_words; ++w)
      words[w] = nir_quad_swap_horizontal(b, words[w]);
   return unpack_u32_words_to_val(b, words, val->num_components, val->bit_size);
}

static nir_def *
quad_swap_y_words(nir_builder *b, nir_def *val)
{
   nir_def *words[8] = { NULL };
   unsigned num_words = 0U;
   pack_val_to_u32_words(b, val, words, &num_words);
   assert(num_words <= ARRAY_SIZE(words));
   for (unsigned w = 0; w < num_words; ++w)
      words[w] = nir_quad_swap_vertical(b, words[w]);
   return unpack_u32_words_to_val(b, words, val->num_components, val->bit_size);
}

static nir_def *
lower_quad_broadcast_volcanic_fs(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *val = intr->src[0].ssa;
   nir_def *idx = intr->src[1].ssa;
   nir_def *lane = nir_iand_imm(b, nir_load_instance_num_pco(b), 3U);

   if (nir_src_is_const(intr->src[1])) {
      unsigned target = (unsigned)(nir_src_as_uint(intr->src[1]) & 3U);
      nir_def *sx = quad_swap_x_words(b, val);
      nir_def *sy = quad_swap_y_words(b, val);
      nir_def *sxy = quad_swap_y_words(b, sx);
      nir_def *sel_x = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, lane, 1U), target & 1U),
                                 val, sx);
      nir_def *sel_y = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, lane, 1U), target & 1U),
                                 sy, sxy);
      return nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, lane, 2U), target & 2U),
                       sel_x, sel_y);
   }

   nir_def *diff = nir_ixor(b, lane, nir_iand_imm(b, idx, 3U));
   nir_def *sx = quad_swap_x_words(b, val);
   nir_def *sy = quad_swap_y_words(b, val);
   nir_def *sxy = quad_swap_y_words(b, sx);
   nir_def *sel_lo = nir_bcsel(b, nir_i2b(b, nir_iand_imm(b, diff, 1U)), sx, val);
   nir_def *sel_hi = nir_bcsel(b, nir_i2b(b, nir_iand_imm(b, diff, 1U)), sxy, sy);
   return nir_bcsel(b, nir_i2b(b, nir_iand_imm(b, diff, 2U)), sel_hi, sel_lo);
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
      if (state->is_volcanic && info->stage == MESA_SHADER_COMPUTE &&
          !info->workgroup_size_variable &&
          subgroup_num_invocations(b->shader, state) < state->hw_subgroup_size) {
         new_def = subgroup_invocation_id(b, state);
      } else {
         new_def = (state->is_volcanic &&
                    state->subgroup_size < state->hw_subgroup_size)
                      ? nir_iand_imm(b, nir_load_instance_num_pco(b),
                                     state->subgroup_size - 1U)
                      : nir_load_instance_num_pco(b);
      }
      break;

   case nir_intrinsic_first_invocation:
      if (!state->is_volcanic ||
          (state->subgroup_size == state->hw_subgroup_size &&
           info->stage != MESA_SHADER_FRAGMENT))
         return false;
      new_def = lower_first_invocation_volcanic(b, state);
      break;

   case nir_intrinsic_load_subgroup_id:
      new_def = subgroup_id_val(b, state);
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

   case nir_intrinsic_quad_swap_horizontal:
      if (!state->is_volcanic || info->stage != MESA_SHADER_FRAGMENT ||
          (intr->def.num_components == 1U && intr->def.bit_size == 32U))
         return false;
      new_def = quad_swap_x_words(b, intr->src[0].ssa);
      break;

   case nir_intrinsic_quad_swap_vertical:
      if (!state->is_volcanic || info->stage != MESA_SHADER_FRAGMENT ||
          (intr->def.num_components == 1U && intr->def.bit_size == 32U))
         return false;
      new_def = quad_swap_y_words(b, intr->src[0].ssa);
      break;

   case nir_intrinsic_quad_swap_diagonal:
      if (!state->is_volcanic || info->stage != MESA_SHADER_FRAGMENT)
         return false;
      new_def = quad_swap_y_words(b, quad_swap_x_words(b, intr->src[0].ssa));
      break;

   case nir_intrinsic_quad_broadcast:
      if (!state->is_volcanic || info->stage != MESA_SHADER_FRAGMENT)
         return false;
      new_def = lower_quad_broadcast_volcanic_fs(b, intr);
      break;

   default:
      return false;
   }

   nir_def_rewrite_uses(&intr->def, new_def);
   nir_instr_remove(&intr->instr);
   assert(intr->def.num_components == 1 ||
          state->is_volcanic ||
          ((intr->intrinsic == nir_intrinsic_ballot ||
            intr->intrinsic == nir_intrinsic_ballot_relaxed) &&
           intr->def.num_components == state->ballot_components));
   return true;
}

bool pco_nir_lower_subgroups(nir_shader *shader,
                             unsigned subgroup_size,
                             unsigned hw_subgroup_size,
                             bool is_volcanic)
{
   if (shader->info.internal)
      return false;

   assert(util_is_power_of_two_nonzero(hw_subgroup_size) &&
          hw_subgroup_size >= ROGUE_MAX_INSTANCES_PER_TASK &&
          hw_subgroup_size <= VOLCANIC_MAX_INSTANCES_PER_TASK);
   assert(util_is_power_of_two_nonzero(subgroup_size) &&
          subgroup_size >= ROGUE_MAX_INSTANCES_PER_TASK &&
          subgroup_size <= hw_subgroup_size);
   assert(!shader->info.api_subgroup_size ||
          shader->info.api_subgroup_size == subgroup_size);

   struct subgroup_state state = {
      .subgroup_size = subgroup_size,
      .hw_subgroup_size = hw_subgroup_size,
      .ballot_components = DIV_ROUND_UP(subgroup_size, 32U),
      .is_volcanic = is_volcanic,
   };
   bool progress = false;
   if (is_volcanic && shader->info.stage == MESA_SHADER_COMPUTE) {
      nir_divergence_analysis(shader);
      bool bfly = volcanic_lower_butterfly_shuffles(shader, &state);
      bool hoist = volcanic_hoist_uniform_reduces(shader, &state);
      progress |= bfly | hoist;
      if (bfly)
         nir_divergence_analysis(shader);
      progress |= volcanic_coalesce_shuffles(shader, &state);
   }
   progress |= nir_shader_intrinsics_pass(shader,
                                          lower_subgroup_intrinsic,
                                          nir_metadata_none,
                                          &state);
   return progress;
}

static bool cs_shared_atomic_is_associative(nir_atomic_op op)
{
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_imin:
   case nir_atomic_op_umin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
   case nir_atomic_op_fmin:
   case nir_atomic_op_fmax:
      return true;
   default:
      return false;
   }
}

static nir_def *cs_shared_atomic_compute(nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         nir_def *old_val)
{
   nir_atomic_op aop = nir_intrinsic_atomic_op(intr);
   nir_def *data = intr->src[1].ssa;
   if (aop == nir_atomic_op_xchg)
      return data;
   if (aop == nir_atomic_op_cmpxchg)
      return nir_bcsel(b, nir_ieq(b, old_val, data), intr->src[2].ssa, old_val);
   if (aop == nir_atomic_op_fcmpxchg)
      return nir_bcsel(b, nir_feq(b, old_val, data), intr->src[2].ssa, old_val);
   nir_op alu_op = nir_atomic_op_to_alu(aop);
   assert(alu_op != nir_num_opcodes);
   return nir_build_alu2(b, alu_op, old_val, data);
}

static nir_def *cs_shared_atomic_emit_add1(nir_builder *b,
                                           nir_intrinsic_instr *intr,
                                           unsigned scratch_base,
                                           nir_def *invoc,
                                           nir_def *elected)
{
   nir_def *addr = intr->src[0].ssa;
   bool is_unused = nir_def_is_unused(&intr->def);
   unsigned bcast_base = scratch_base + 128U;

   nir_if *nif_clear = nir_push_if(b, elected);
   {
      nir_def *zero4 = nir_imm_zero(b, 4, 32);
      for (unsigned i = 0; i < 8U; ++i) {
         nir_store_shared(b,
                          zero4,
                          nir_imm_int(b, scratch_base + i * 16U),
                          .write_mask = 0xf,
                          .align_mul = 16);
      }
   }
   nir_pop_if(b, nif_clear);

   nir_store_shared(b,
                    nir_imm_intN_t(b, 1, 8),
                    nir_iadd_imm(b, invoc, scratch_base),
                    .write_mask = 0x1,
                    .align_mul = 1);

   nir_if *nif_elected = nir_push_if(b, elected);
   {
      nir_def *ballot[4];
      nir_def *cnt[4];
      for (unsigned q = 0; q < 4U; ++q) {
         nir_def *word = nir_imm_int(b, 0);
         for (unsigned v = 0; v < 2U; ++v) {
            nir_def *ld4 = nir_load_shared(
               b,
               4,
               32,
               nir_imm_int(b, scratch_base + (q * 2U + v) * 16U),
               .align_mul = 16);
            for (unsigned c = 0; c < 4U; ++c) {
               nir_def *dw = nir_channel(b, ld4, c);
               nir_def *nib = nir_ushr_imm(b, nir_imul_imm(b, dw, 0x01020408U), 24);
               unsigned shift = (v * 4U + c) * 4U;
               if (shift)
                  nib = nir_ishl_imm(b, nib, shift);
               word = nir_ior(b, word, nib);
            }
         }
         ballot[q] = word;
         cnt[q] = nir_bit_count(b, word);
      }
      nir_def *total =
         nir_iadd(b, nir_iadd(b, cnt[0], cnt[1]), nir_iadd(b, cnt[2], cnt[3]));
      nir_def *old_val = nir_load_shared(b, 1, 32, addr, .align_mul = 4);
      nir_store_shared(b,
                       nir_iadd(b, old_val, total),
                       addr,
                       .write_mask = 0x1,
                       .align_mul = 4);
      if (!is_unused) {
         nir_store_shared(b,
                          nir_vec4(b, ballot[0], ballot[1], ballot[2], ballot[3]),
                          nir_imm_int(b, bcast_base),
                          .write_mask = 0xf,
                          .align_mul = 16);
         nir_store_shared(b,
                          old_val,
                          nir_imm_int(b, bcast_base + 16U),
                          .write_mask = 0x1,
                          .align_mul = 4);
      }
   }
   nir_pop_if(b, nif_elected);

   if (is_unused)
      return NULL;

   nir_def *bvec =
      nir_load_shared(b, 4, 32, nir_imm_int(b, bcast_base), .align_mul = 16);
   nir_def *old_b = nir_load_shared(b,
                                    1,
                                    32,
                                    nir_imm_int(b, bcast_base + 16U),
                                    .align_mul = 4);
   nir_def *b0 = nir_channel(b, bvec, 0);
   nir_def *b1 = nir_channel(b, bvec, 1);
   nir_def *b2 = nir_channel(b, bvec, 2);
   nir_def *b3 = nir_channel(b, bvec, 3);
   nir_def *c0 = nir_bit_count(b, b0);
   nir_def *c1 = nir_bit_count(b, b1);
   nir_def *c2 = nir_bit_count(b, b2);
   nir_def *widx = nir_ushr_imm(b, invoc, 5);
   nir_def *bidx = nir_iand_imm(b, invoc, 31U);
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), bidx), -1);
   nir_def *word = nir_bcsel(
      b,
      nir_ieq_imm(b, widx, 0),
      b0,
      nir_bcsel(b,
                nir_ieq_imm(b, widx, 1),
                b1,
                nir_bcsel(b, nir_ieq_imm(b, widx, 2), b2, b3)));
   nir_def *in_word = nir_bit_count(b, nir_iand(b, word, mask));
   nir_def *prior = nir_bcsel(
      b,
      nir_ieq_imm(b, widx, 0),
      nir_imm_int(b, 0),
      nir_bcsel(b,
                nir_ieq_imm(b, widx, 1),
                c0,
                nir_bcsel(b,
                          nir_ieq_imm(b, widx, 2),
                          nir_iadd(b, c0, c1),
                          nir_iadd(b, nir_iadd(b, c0, c1), c2))));
   return nir_iadd(b, old_b, nir_iadd(b, prior, in_word));
}

static void cs_shared_atomic_emit_reduce(nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         nir_def *invoc,
                                         nir_def *elected,
                                         unsigned scratch_base)
{
   nir_def *addr = intr->src[0].ssa;
   nir_def *data = intr->src[1].ssa;
   nir_op alu_op = nir_atomic_op_to_alu(nir_intrinsic_atomic_op(intr));
   nir_def *id = reduction_op_init_val(alu_op, b, 32U);
   nir_def *id4 = nir_replicate(b, id, 4);

   nir_if *nif_clear = nir_push_if(b, elected);
   {
      nir_variable *clr_i =
         nir_local_variable_create(b->impl, glsl_uint_type(), "cs_red_clr_i");
      nir_store_var(b, clr_i, nir_imm_int(b, 0), 0x1);
      nir_loop *clr_loop = nir_push_loop(b);
      clr_loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *off = nir_load_var(b, clr_i);
         nir_break_if(b, nir_uge_imm(b, off, 512U));
         nir_def *base = nir_iadd_imm(b, off, scratch_base);
         for (unsigned u = 0; u < 4U; ++u) {
            nir_store_shared(b,
                             id4,
                             u ? nir_iadd_imm(b, base, u * 16U) : base,
                             .write_mask = 0xf,
                             .align_mul = 16);
         }
         nir_store_var(b, clr_i, nir_iadd_imm(b, off, 64U), 0x1);
      }
      nir_pop_loop(b, clr_loop);
   }
   nir_pop_if(b, nif_clear);

   nir_store_shared(b,
                    data,
                    nir_iadd_imm(b, nir_ishl_imm(b, invoc, 2), scratch_base),
                    .write_mask = 0x1,
                    .align_mul = 4);

   nir_if *nif_elected = nir_push_if(b, elected);
   {
      nir_variable *red_i =
         nir_local_variable_create(b->impl, glsl_uint_type(), "cs_red_i");
      nir_variable *acc_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "cs_red_acc");
      nir_store_var(b, red_i, nir_imm_int(b, 0), 0x1);
      nir_store_var(b, acc_var, id, 0x1);

      nir_loop *red_loop = nir_push_loop(b);
      red_loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *off = nir_load_var(b, red_i);
         nir_break_if(b, nir_uge_imm(b, off, 512U));
         nir_def *base = nir_iadd_imm(b, off, scratch_base);
         nir_def *vals[16];
         for (unsigned u = 0; u < 4U; ++u) {
            nir_def *ld4 = nir_load_shared(
               b,
               4,
               32,
               u ? nir_iadd_imm(b, base, u * 16U) : base,
               .align_mul = 16);
            for (unsigned c = 0; c < 4U; ++c)
               vals[u * 4U + c] = nir_channel(b, ld4, c);
         }
         nir_def *chunk = combine_tree(b, alu_op, vals, 16U);
         nir_store_var(b,
                       acc_var,
                       nir_build_alu2(b, alu_op, nir_load_var(b, acc_var), chunk),
                       0x1);
         nir_store_var(b, red_i, nir_iadd_imm(b, off, 64U), 0x1);
      }
      nir_pop_loop(b, red_loop);

      nir_def *slot_val = nir_load_var(b, acc_var);
      nir_def *old_val = nir_load_shared(b, 1, 32, addr, .align_mul = 4);
      nir_def *new_val = nir_build_alu2(b, alu_op, old_val, slot_val);
      nir_store_shared(b, new_val, addr, .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(b, nif_elected);
}

static nir_def *cs_shared_atomic_emit_loop(nir_builder *b,
                                           nir_intrinsic_instr *intr,
                                           nir_def *invoc,
                                           unsigned trip_count)
{
   nir_def *addr = intr->src[0].ssa;
   bool is_unused = nir_def_is_unused(&intr->def);
   nir_variable *res_var =
      is_unused
         ? NULL
         : nir_local_variable_create(b->impl, glsl_uint_type(), "cs_atom_res");
   nir_variable *u_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "cs_atom_u");
   nir_store_var(b, u_var, nir_imm_int(b, 0), 0x1);

   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   {
      nir_def *u = nir_load_var(b, u_var);
      nir_break_if(b, nir_uge_imm(b, u, trip_count));

      nir_if *nif = nir_push_if(b, nir_ieq(b, u, invoc));
      {
         nir_def *old_val = nir_load_shared(b, 1, 32, addr, .align_mul = 4);
         nir_def *new_val = cs_shared_atomic_compute(b, intr, old_val);
         nir_store_shared(b, new_val, addr, .write_mask = 0x1, .align_mul = 4);
         if (res_var)
            nir_store_var(b, res_var, old_val, 0x1);
      }
      nir_pop_if(b, nif);

      nir_store_var(b, u_var, nir_iadd_imm(b, u, 1U), 0x1);
   }
   nir_pop_loop(b, loop);

   return res_var ? nir_load_var(b, res_var) : NULL;
}

bool pco_nir_lower_shared_atomics_to_cs(nir_shader *shader,
                                        unsigned max_instances)
{
   assert(util_is_power_of_two_nonzero(max_instances));

   unsigned wg_size = shader->info.workgroup_size[0] *
                      shader->info.workgroup_size[1] *
                      shader->info.workgroup_size[2];
   if (shader->info.workgroup_size_variable ||
       wg_size == 0U || wg_size > max_instances)
      return false;

   struct util_dynarray atomics;
   util_dynarray_init(&atomics, NULL);

   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_shared_atomic ||
                intr->intrinsic == nir_intrinsic_shared_atomic_swap)
               util_dynarray_append(&atomics, intr);
         }
      }
   }

   if (!atomics.size) {
      util_dynarray_fini(&atomics);
      return false;
   }

   unsigned scratch_base = ALIGN_POT(shader->info.shared_size, 16U);
   shader->info.shared_size = scratch_base + PCO_VOLCANIC_CS_ATOMIC_SCRATCH_BYTES;

   nir_divergence_analysis(shader);

   util_dynarray_foreach (&atomics, nir_intrinsic_instr *, pintr) {
      nir_intrinsic_instr *intr = *pintr;
      assert(intr->def.bit_size == 32 && intr->def.num_components == 1);

      nir_function_impl *impl =
         nir_cf_node_get_function(&intr->instr.block->cf_node);
      nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));
      nir_def *invoc = nir_load_instance_num_pco(&b);
      nir_def *elected = nir_ieq(&b, invoc, nir_first_invocation(&b));
      nir_atomic_op aop = nir_intrinsic_atomic_op(intr);
      bool addr_uniform =
         !intr->src[0].ssa->divergent || nir_src_is_const(intr->src[0]);

      nir_def *repl = NULL;
      if (addr_uniform &&
          intr->intrinsic == nir_intrinsic_shared_atomic &&
          aop == nir_atomic_op_iadd &&
          nir_src_is_const(intr->src[1]) &&
          nir_src_as_uint(intr->src[1]) == 1U) {
         repl = cs_shared_atomic_emit_add1(&b, intr, scratch_base,
                                           invoc, elected);
      } else if (addr_uniform &&
                 intr->intrinsic == nir_intrinsic_shared_atomic &&
                 nir_def_is_unused(&intr->def) &&
                 cs_shared_atomic_is_associative(aop)) {
         cs_shared_atomic_emit_reduce(&b, intr, invoc, elected, scratch_base);
      } else {
         repl = cs_shared_atomic_emit_loop(&b, intr, invoc, wg_size);
      }

      if (repl)
         nir_def_rewrite_uses(&intr->def, repl);
      nir_instr_remove(&intr->instr);
      nir_progress(true, impl, nir_metadata_none);
   }

   util_dynarray_fini(&atomics);
   return true;
}
