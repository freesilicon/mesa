/*
 * Copyright © 2026 FreeSilicon.org
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_early_exit.c
 *
 * \brief Skips the rest of a fragment shader for quads which have been
 * discarded entirely.
 *
 * Demoted fragments keep running as helpers, as the other fragments of their
 * quad may need them for derivatives. Once all four are gone, nothing they
 * compute is used: outputs are dropped by the ISP feedback and helpers don't
 * write memory. The hardware branches over the skipped code when no instance
 * of the slot needs it.
 */

#include "nir.h"
#include "nir_builder.h"
#include "nir_control_flow.h"
#include "pco_internal.h"

/* Skipping less than this isn't worth the test. */
#define MIN_SKIPPED_COST 96U
#define TEX_COST 8U

static bool is_demote(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_op op = nir_instr_as_intrinsic((nir_instr *)instr)->intrinsic;
   return op == nir_intrinsic_demote || op == nir_intrinsic_demote_if;
}

static bool cf_node_demotes(nir_cf_node *node)
{
   nir_foreach_block_in_cf_node (block, node) {
      nir_foreach_instr (instr, block) {
         if (is_demote(instr))
            return true;
      }
   }

   return false;
}

static unsigned instr_cost(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
      return 1U;
   case nir_instr_type_tex:
      return TEX_COST;
   case nir_instr_type_intrinsic:
      return nir_instr_as_intrinsic((nir_instr *)instr)->intrinsic ==
                   nir_intrinsic_load_deref
                ? 1U
                : 2U;
   default:
      return 0U;
   }
}

/* Cost of everything that comes after \p first. */
static unsigned cost_after(nir_function_impl *impl, nir_instr *first)
{
   unsigned cost = 0U, tex_before = 0U, tex_after = 0U;
   bool counting = false;

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_tex) {
            if (counting)
               tex_after++;
            else
               tex_before++;
         }
         if (instr == first)
            counting = true;
         else if (counting)
            cost += instr_cost(instr);
      }
   }

   /* A late test cannot hide the latency of earlier texture reads. */
   return tex_before > tex_after ? 0U : cost;
}

/* Operations over the whole subgroup must keep seeing the same instances. */
static bool can_skip(nir_shader *shader)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            if (nir_intrinsic_has_semantic(nir_instr_as_intrinsic(instr),
                                           NIR_INTRINSIC_SUBGROUP))
               return false;
         }
      }
   }

   return true;
}

/* Moves the writes to outputs to the end of the shader. They have to run for
 * every instance, as the ISP feedback goes in front of the first of them.
 */
static bool sink_output_stores(nir_builder *b, nir_cursor *first)
{
   nir_block *last = nir_impl_last_block(b->impl);
   nir_intrinsic_instr *stores[2 * FRAG_RESULT_MAX];
   unsigned count = 0U;

   nir_foreach_block (block, b->impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;

         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (!nir_deref_mode_may_be(deref, nir_var_shader_out))
            continue;

         if (block != last || deref->deref_type != nir_deref_type_var ||
             count == ARRAY_SIZE(stores))
            return false;

         stores[count++] = intr;
      }
   }

   if (!count)
      return false;

   for (unsigned i = 0U; i < count; ++i) {
      b->cursor = nir_after_block(last);
      nir_deref_instr *deref =
         nir_build_deref_var(b, nir_intrinsic_get_var(stores[i], 0));
      if (!i)
         *first = nir_before_instr(&deref->instr);
      nir_store_deref(b,
                      deref,
                      stores[i]->src[1].ssa,
                      nir_intrinsic_write_mask(stores[i]));
      nir_instr_remove(&stores[i]->instr);
   }

   return true;
}

static nir_def *quad_is_dead(nir_builder *b)
{
   nir_def *dead = nir_b2i32(b, nir_is_helper_invocation(b, 1));
   dead = nir_iand(b, dead, nir_quad_swap_horizontal(b, dead));
   dead = nir_iand(b, dead, nir_quad_swap_vertical(b, dead));
   return nir_ine_imm(b, dead, 0);
}

bool pco_nir_opt_dead_quads(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!can_skip(shader))
      return nir_no_progress(impl);

   /* The last demote at the top level, or inside a top level if or loop. */
   nir_cursor after = { 0 };
   nir_instr *from = NULL;
   foreach_list_typed (nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr (instr, nir_cf_node_as_block(node)) {
            if (is_demote(instr)) {
               after = nir_after_instr(instr);
               from = instr;
            }
         }
      } else if (cf_node_demotes(node)) {
         after = nir_after_cf_node_and_phis(node);
         from = nir_block_first_instr(nir_cf_node_cf_tree_next(node));
      }
   }

   if (!from || cost_after(impl, from) < MIN_SKIPPED_COST)
      return nir_no_progress(impl);

   nir_builder b = nir_builder_create(impl);
   nir_cursor stores;
   if (!sink_output_stores(&b, &stores))
      return nir_no_progress(impl);

   b.cursor = after;
   nir_if *live = nir_push_if(&b, nir_inot(&b, quad_is_dead(&b)));
   nir_pop_if(&b, live);

   nir_cf_list body;
   nir_cf_extract(&body, nir_after_cf_node(&live->cf_node),
                  stores);
   nir_cf_reinsert(&body, nir_before_cf_list(&live->then_list));

   /* Values from the skipped code are undefined for dead quads. */
   nir_progress(true, impl, nir_metadata_none);
   nir_repair_ssa_impl(impl);

   return true;
}
