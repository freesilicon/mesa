/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_cf.c
 *
 * \brief PCO control-flow passes.
 */

#include "pco.h"
#include "pco_builder.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>

pco_ref pco_emc_ref(pco_func *func, pco_builder *b)
{
   if (pco_ref_is_null(func->emc)) {
      /* Allocate and initialize the emc. */
      func->emc = pco_ref_new_vreg(func);

      pco_cndst(b,
                pco_ref_pred(PCO_PRED_PE),
                func->emc,
                pco_zero,
                pco_ref_imm8(1),
                .exec_cnd = PCO_EXEC_CND_EX_ZX,
                .cnd = PCO_CND_ALWAYS);
   }

   return func->emc;
}

static inline pco_block *cf_section_create(pco_func *func,
                                           pco_cf_node *parent_cf_node,
                                           struct list_head *cf_node_list,
                                           enum pco_cf_node_flag flag)
{
   assert(flag == PCO_CF_NODE_FLAG_PROLOGUE ||
          flag == PCO_CF_NODE_FLAG_INTERLOGUE ||
          flag == PCO_CF_NODE_FLAG_EPILOGUE);

   pco_block *block = pco_block_create(func);
   block->cf_node.parent = parent_cf_node;
   block->cf_node.flag = flag;
   list_addtail(&block->cf_node.link, cf_node_list);

   return block;
}

static inline bool body_has_non_preds(struct list_head *body)
{
   if (list_is_empty(body))
      return false;

   pco_block *block = pco_cf_node_as_block(pco_cf_node_head(body));
   pco_instr *last_instr = NULL;
   pco_foreach_instr_in_block (instr, block) {
      /* Make sure there are no instructions that read/write predicates. */
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_pred(*psrc))
            return true;
      }

      pco_foreach_instr_dest (pdest, instr) {
         if (pco_ref_is_pred(*pdest))
            return true;
      }

      if (!pco_instr_has_exec_cnd(instr))
         return true;

      if (!pco_instr_has_default_exec(instr))
         return true;

      /* Vote is implemented using predicates and control flow. */
      if (instr->op == PCO_OP_VOTE)
         return true;

      last_instr = instr;
   }

   assert(last_instr);
   return last_instr->op == PCO_OP_BR;
}

static inline bool is_single_jump_if(pco_if *pif)
{
   if (!list_is_empty(&pif->else_body) || list_length(&pif->then_body) != 1)
      return false;

   pco_cf_node *node = pco_cf_node_head(&pif->then_body);
   if (node->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;

   pco_block *block = pco_cf_node_as_block(node);
   if (list_length(&block->instrs) != 1)
      return false;

   pco_instr *instr = pco_first_instr(block);
   return instr->op == PCO_OP_BREAK || instr->op == PCO_OP_CONTINUE;
}

static bool cf_list_has_continue(struct list_head *cf_nodes)
{
   list_for_each_entry (pco_cf_node, cf_node, cf_nodes, link) {
      switch (cf_node->type) {
      case PCO_CF_NODE_TYPE_BLOCK: {
         pco_block *block = pco_cf_node_as_block(cf_node);
         pco_foreach_instr_in_block (instr, block) {
            if (instr->op == PCO_OP_CONTINUE)
               return true;
         }
         break;
      }

      case PCO_CF_NODE_TYPE_IF: {
         pco_if *pif = pco_cf_node_as_if(cf_node);
         if (cf_list_has_continue(&pif->then_body) ||
             cf_list_has_continue(&pif->else_body))
            return true;
         break;
      }

      case PCO_CF_NODE_TYPE_LOOP:
         /* Continues inside nested loops target the inner loop. */
         break;

      default:
         break;
      }
   }

   return false;
}

static inline bool can_pred_exec(pco_if *pif, const pco_func *func)
{
   if (PCO_DEBUG(NO_PRED_CF))
      return false;

   /* Volcanic backend lowers BCMP/SCMP/BCSEL/CSEL/FMIN/FMAX/ADD64_32/UADD_CARRY
    * using hardware predicate p0. Use predicated execution only for a single
    * break/continue with an empty else body so no inner instruction can clobber
    * p0 before CNDSM consumes it.
    */
   if (func->parent_shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      return is_single_jump_if(pif);

   /* Skip if there is any nesting. */
   if (list_length(&pif->then_body) > 1 || list_length(&pif->else_body) > 1)
      return false;

   /* Skip if then/else blocks end with a branch, or contain non-predicatable
    * instructions.
    * Note: WDFs can't be predicated and won't be inserted until the scheduling
    * pass which comes after this one, but we don't have to worry about it as if
    * there are no outstanding data fences it'll simply NOP.
    */
   if (body_has_non_preds(&pif->then_body) ||
       body_has_non_preds(&pif->else_body))
      return false;

   return true;
}

static inline void set_body_exec_cnd(struct list_head *body,
                                     enum pco_exec_cnd exec_cnd)
{
   assert(!list_is_empty(body));

   pco_block *block = pco_cf_node_as_block(pco_cf_node_head(body));
   pco_foreach_instr_in_block (instr, block) {
      pco_instr_set_exec_cnd(instr, exec_cnd);
   }
}

static inline void
lower_if_pred_exec(pco_if *pif, pco_func *func, bool has_else, bool invert_cond)
{
   pco_block *prologue = cf_section_create(func,
                                           &pif->cf_node,
                                           &pif->prologue,
                                           PCO_CF_NODE_FLAG_PROLOGUE);

   /* Setup the prologue. */
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(prologue));

   if (pif->predicate_compare) {
      pco_instr *cmp = pif->predicate_compare;
      assert(pco_ref_is_pred(pif->cond) && cmp->op == PCO_OP_BCMP);
      list_del(&cmp->link);
      pco_builder_insert_instr(&b, cmp);
      pif->predicate_compare = NULL;

      /* TSTZ and inverted compares set p0 when the condition is false. */
      invert_cond ^= pif->predicate_is_cond;
   } else {
      /* TODO: see if the cond producer can set p0 directly. */
      pco_tstz(&b,
               pco_ref_null(),
               pco_ref_pred(PCO_PRED_P0),
               pif->cond,
               .tst_type_main = PCO_TST_TYPE_MAIN_U32);
   }

   set_body_exec_cnd(&pif->then_body,
                     invert_cond ? PCO_EXEC_CND_E1_Z1 : PCO_EXEC_CND_E1_Z0);

   if (has_else) {
      set_body_exec_cnd(&pif->else_body,
                        invert_cond ? PCO_EXEC_CND_E1_Z0 : PCO_EXEC_CND_E1_Z1);
   }
}

static inline void
lower_if_cond_exec(pco_if *pif, pco_func *func, bool has_else, bool invert_cond)
{
   pco_block *prologue = cf_section_create(func,
                                           &pif->cf_node,
                                           &pif->prologue,
                                           PCO_CF_NODE_FLAG_PROLOGUE);

   pco_block *interlogue = has_else
                              ? cf_section_create(func,
                                                  &pif->cf_node,
                                                  &pif->interlogue,
                                                  PCO_CF_NODE_FLAG_INTERLOGUE)
                              : NULL;

   pco_block *epilogue = cf_section_create(func,
                                           &pif->cf_node,
                                           &pif->epilogue,
                                           PCO_CF_NODE_FLAG_EPILOGUE);

   /* Setup the prologue. */
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(prologue));
   pco_ref emc = pco_emc_ref(func, &b);

   if (pif->predicate_compare) {
      pco_instr *cmp = pif->predicate_compare;
      assert(pco_ref_is_pred(pif->cond) && cmp->op == PCO_OP_BCMP);
      list_del(&cmp->link);
      pco_builder_insert_instr(&b, cmp);
      pif->predicate_compare = NULL;

      /* TSTZ and inverted compares set p0 when the condition is false. */
      invert_cond ^= pif->predicate_is_cond;
   } else {
      pco_tstz(&b,
               pco_ref_null(),
               pco_ref_pred(PCO_PRED_P0),
               pif->cond,
               .tst_type_main = PCO_TST_TYPE_MAIN_U32);
   }

   pco_cndst(&b,
             pco_ref_pred(PCO_PRED_PE),
             emc,
             emc,
             pco_ref_imm8(1),
             .exec_cnd = PCO_EXEC_CND_EX_ZX,
             .cnd = invert_cond ? PCO_CND_P0_TRUE : PCO_CND_P0_FALSE);

   pco_br(&b,
          has_else ? &interlogue->cf_node : &epilogue->cf_node,
          .branch_cnd = PCO_BRANCH_CND_ALLINST);

   /* Setup the interlogue (if needed). */
   if (has_else) {
      b.cursor = pco_cursor_after_block(interlogue);

      pco_cndef(&b,
                pco_ref_pred(PCO_PRED_PE),
                emc,
                emc,
                pco_ref_imm8(1),
                .exec_cnd = PCO_EXEC_CND_EX_ZX,
                .cnd = PCO_CND_ALWAYS);

      pco_br(&b, &epilogue->cf_node, .branch_cnd = PCO_BRANCH_CND_ALLINST);
   }

   /* Setup the epilogue. */
   b.cursor = pco_cursor_after_block(epilogue);

   pco_cndend(&b,
              pco_ref_pred(PCO_PRED_PE),
              emc,
              emc,
              pco_ref_imm8(1),
              .exec_cnd = PCO_EXEC_CND_EX_ZX);
}

static bool is_bool_const_ref(pco_ref ref, uint32_t *val)
{
   if (pco_ref_is_imm(ref)) {
      *val = pco_ref_get_imm(ref);
      return true;
   }
   if (pco_ref_is_hwreg(ref)) {
      enum pco_reg_class cls = pco_ref_get_reg_class(ref);
      if (cls == PCO_REG_CLASS_CONST || cls == PCO_REG_CLASS_VOLCANIC_CONST) {
         if (ref.val == 0U) {
            *val = 0U;
            return true;
         }
         if (cls == PCO_REG_CLASS_VOLCANIC_CONST && ref.val == 36U) {
            *val = UINT32_MAX;
            return true;
         }
      }
   }
   return false;
}

bool pco_is_volcanic_logical_not(const pco_instr *instr, pco_ref *src_out)
{
   if (!instr || instr->op != PCO_OP_LOGICAL ||
       !pco_ref_is_null(instr->src[0]) || !pco_ref_is_null(instr->src[2]) ||
       pco_ref_has_mods_set(instr->src[1]) ||
       pco_ref_has_mods_set(instr->src[3]) ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1U) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)))
      return false;

   enum pco_logiop op = pco_instr_get_logiop(instr);
   uint32_t target;
   if (op == PCO_LOGIOP_XNOR)
      target = 0U;
   else if (op == PCO_LOGIOP_XOR)
      target = UINT32_MAX;
   else
      return false;

   uint32_t c;
   if (is_bool_const_ref(instr->src[3], &c) && c == target) {
      *src_out = instr->src[1];
      return true;
   }
   if (is_bool_const_ref(instr->src[1], &c) && c == target) {
      *src_out = instr->src[3];
      return true;
   }
   return false;
}

static bool is_canonical_bool(pco_instr **defs, unsigned num_ssa,
                              pco_ref ref, unsigned depth)
{
   if (!pco_ref_is_ssa(ref) || ref.val >= num_ssa || depth > 8U)
      return false;

   pco_instr *def = defs[ref.val];
   if (!def)
      return false;

   switch (def->op) {
   case PCO_OP_BCMP:
   case PCO_OP_TSTZ:
      return true;
   case PCO_OP_MOVI32: {
      uint32_t imm = pco_ref_get_imm(def->src[0]);
      return imm == 0U || imm == UINT32_MAX;
   }
   case PCO_OP_MBYP:
   case PCO_OP_MOV:
      return !pco_ref_has_mods_set(def->src[0]) &&
             is_canonical_bool(defs, num_ssa, def->src[0], depth + 1U);
   case PCO_OP_BCSEL:
      return !pco_ref_has_mods_set(def->src[1]) &&
             !pco_ref_has_mods_set(def->src[2]) &&
             is_canonical_bool(defs, num_ssa, def->src[1], depth + 1U) &&
             is_canonical_bool(defs, num_ssa, def->src[2], depth + 1U);
   case PCO_OP_LOGICAL: {
      if (!pco_ref_is_null(def->src[0]) || !pco_ref_is_null(def->src[2]) ||
          pco_ref_has_mods_set(def->src[1]) ||
          pco_ref_has_mods_set(def->src[3]))
         return false;

      pco_ref inner;
      if (pco_is_volcanic_logical_not(def, &inner))
         return is_canonical_bool(defs, num_ssa, inner, depth + 1U);

      enum pco_logiop op = pco_instr_get_logiop(def);
      if (op == PCO_LOGIOP_AND || op == PCO_LOGIOP_OR ||
          op == PCO_LOGIOP_XOR || op == PCO_LOGIOP_XNOR ||
          op == PCO_LOGIOP_NAND || op == PCO_LOGIOP_NOR)
         return is_canonical_bool(defs, num_ssa, def->src[1], depth + 1U) &&
                is_canonical_bool(defs, num_ssa, def->src[3], depth + 1U);
      return false;
   }
   default:
      return false;
   }
}

bool pco_peel_volcanic_bool_not(pco_instr **ssa_defs,
                                unsigned num_ssa,
                                pco_ref cond,
                                pco_ref *out_ref,
                                bool *out_inverted)
{
   bool inverted = false;
   pco_ref inner;
   while (pco_ref_is_ssa(cond) && cond.val < num_ssa &&
          pco_is_volcanic_logical_not(ssa_defs[cond.val], &inner) &&
          is_canonical_bool(ssa_defs, num_ssa, inner, 0U)) {
      cond = inner;
      inverted = !inverted;
   }
   *out_ref = cond;
   *out_inverted = inverted;
   return inverted;
}

static inline void lower_if(pco_if *pif, pco_func *func,
                            pco_instr **ssa_defs, unsigned num_ssa)
{
   assert(!pco_ref_is_null(pif->cond));
   assert(list_is_empty(&pif->prologue));
   assert(list_is_empty(&pif->interlogue));
   assert(list_is_empty(&pif->epilogue));

   bool has_then = !list_is_empty(&pif->then_body);
   bool has_else = !list_is_empty(&pif->else_body);
   assert(has_then || has_else);

   /* If we only have an else body, invert the condition and bodies. */
   bool invert_cond = false;
   if (!has_then && has_else) {
      struct list_head temp;
      memcpy(&temp, &pif->then_body, sizeof(pif->then_body));
      memcpy(&pif->then_body, &pif->else_body, sizeof(pif->else_body));
      memcpy(&pif->else_body, &pif->then_body, sizeof(pif->then_body));
      invert_cond = true;

      has_then = true;
      has_else = false;
   }

   assert(has_then);

   /* On Volcanic, a negated canonical bool (0 or ~0u) before TSTZ + CNDST
    * only flips the predicate polarity. Peel redundant logical.xnor(_, 0) /
    * logical.xor(_, ~0u) and invert the branch condition instead.
    */
   if (!pif->predicate_compare && ssa_defs) {
      pco_ref peeled;
      bool flipped = false;
      pco_peel_volcanic_bool_not(ssa_defs, num_ssa, pif->cond,
                                 &peeled, &flipped);
      if (flipped || peeled.type != pif->cond.type ||
          peeled.val != pif->cond.val) {
         pif->cond = peeled;
         invert_cond ^= flipped;
      }
   }

   if (pif->pred_exec)
      lower_if_pred_exec(pif, func, has_else, invert_cond);
   else
      lower_if_cond_exec(pif, func, has_else, invert_cond);

   pif->cond = pco_ref_null();
}

static inline void lower_loop(pco_loop *loop, pco_func *func, bool has_continue)
{
   assert(list_is_empty(&loop->prologue));
   assert(list_is_empty(&loop->interlogue));
   assert(list_is_empty(&loop->epilogue));

   pco_block *prologue = cf_section_create(func,
                                           &loop->cf_node,
                                           &loop->prologue,
                                           PCO_CF_NODE_FLAG_PROLOGUE);

   pco_block *interlogue = cf_section_create(func,
                                             &loop->cf_node,
                                             &loop->interlogue,
                                             PCO_CF_NODE_FLAG_INTERLOGUE);

   pco_block *epilogue = cf_section_create(func,
                                           &loop->cf_node,
                                           &loop->epilogue,
                                           PCO_CF_NODE_FLAG_EPILOGUE);

   /* Setup the prologue. */
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(prologue));
   pco_ref emc = pco_emc_ref(func, &b);

   pco_cndst(&b,
             pco_ref_pred(PCO_PRED_PE),
             emc,
             emc,
             pco_ref_imm8(2), /* TODO: make this a define */
             .exec_cnd = PCO_EXEC_CND_EX_ZX,
             .cnd = PCO_CND_ALWAYS);

   pco_br(&b, &epilogue->cf_node, .branch_cnd = PCO_BRANCH_CND_ALLINST);

   /* Setup the interlogue. */
   b.cursor = pco_cursor_after_block(interlogue);

   bool is_volcanic =
      func->parent_shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;

   if (has_continue || !is_volcanic) {
      pco_cndend(&b,
                 pco_ref_pred(PCO_PRED_PE),
                 emc,
                 emc,
                 pco_ref_imm8(1), /* TODO: make this a define */
                 .exec_cnd = PCO_EXEC_CND_EX_ZX);

      pco_cndst(&b,
                pco_ref_pred(PCO_PRED_PE),
                emc,
                emc,
                pco_ref_imm8(1), /* TODO: make this a define */
                .exec_cnd = PCO_EXEC_CND_EX_ZX,
                .cnd = PCO_CND_ALWAYS);
   }

   /* Setup the epilogue. */
   if (is_volcanic) {
      /* Volcanic CTRL.BRLT (op=2) is a counted SLOT-register loop branch
       * (if ANYPET && sl[dst] != 0: sl[dst]--; branch), not a CNDLT predicate
       * branch. Lower loops to CTRL.BR (op=0, bcc=1 ANYPET) here before
       * restoring EMC by 2 in the epilogue via CNDEND 2; pco_binary_volcanic.c
       * promotes uniform counted loops to CTRL.BRLT after RA.
       */
      pco_br(&b,
             pco_cf_node_head(&loop->body),
             .branch_cnd = PCO_BRANCH_CND_ANYINST);

      b.cursor = pco_cursor_after_block(epilogue);

      pco_cndend(&b,
                 pco_ref_pred(PCO_PRED_PE),
                 emc,
                 emc,
                 pco_ref_imm8(2), /* TODO: make this a define */
                 .exec_cnd = PCO_EXEC_CND_EX_ZX);
   } else {
      b.cursor = pco_cursor_after_block(epilogue);

      pco_cndlt(&b,
                pco_ref_pred(PCO_PRED_PE),
                emc,
                pco_ref_pred(PCO_PRED_P0),
                emc,
                pco_ref_imm8(2), /* TODO: make this a define */
                .exec_cnd = PCO_EXEC_CND_EX_ZX,
                .cnd = PCO_CND_ALWAYS);

      pco_br(&b,
             pco_cf_node_head(&loop->body),
             .exec_cnd = PCO_EXEC_CND_E1_Z1,
             .branch_cnd = PCO_BRANCH_CND_EXEC_COND);
   }
}

static inline void lower_break_continue(pco_instr *instr,
                                        pco_func *func,
                                        pco_if *pif,
                                        pco_loop *loop,
                                        unsigned loop_nestings,
                                        bool loop_has_continue,
                                        bool is_continue)
{
   pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
   pco_ref emc = pco_emc_ref(func, &b);
   enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);

   pco_ref val = pco_ref_new_ssa32(func);
   pco_movi32(&b,
              val,
              pco_ref_imm32(loop_nestings + (is_continue ? 1 : 2)),
              .exec_cnd = exec_cnd);

   enum pco_cnd cnd;
   switch (exec_cnd) {
   case PCO_CC_E1_ZX:
      assert(!pif || !pif->pred_exec);
      cnd = PCO_CND_ALWAYS;
      break;

   case PCO_CC_E1_Z1:
      assert(!pif || pif->pred_exec);
      cnd = PCO_CND_P0_TRUE;
      break;

   case PCO_CC_E1_Z0:
      assert(!pif || pif->pred_exec);
      cnd = PCO_CND_P0_FALSE;
      break;

   default:
      UNREACHABLE("");
   }

   pco_cndsm(&b,
             pco_ref_pred(PCO_PRED_PE),
             emc,
             emc,
             val,
             .exec_cnd = PCO_EXEC_CND_EX_ZX,
             .cnd = cnd);

   /* Short-circuit the remaining loop body whenever all lanes in the slot have
    * exited/continued (EMC > 0 across all lanes) so downstream instructions —
    * especially hardware CTRL.WGBARRIER — are never reached with masked lanes.
    */
   if (loop && !list_is_empty(&loop->interlogue)) {
      if (loop_nestings == 0) {
         bool to_epilogue =
            !is_continue && !loop_has_continue &&
            !list_is_empty(&loop->epilogue) &&
            func->parent_shader->ctx->dev_info->ident.arch ==
               PVR_DEVICE_ARCH_VOLCANIC;
         pco_br(&b,
                to_epilogue ? pco_cf_node_head(&loop->epilogue)
                            : pco_cf_node_head(&loop->interlogue),
                .branch_cnd = PCO_BRANCH_CND_ALLINST);
      } else if (loop_nestings == 1 && pif && !pif->pred_exec &&
                 !list_is_empty(&pif->epilogue)) {
         pco_block *epi =
            pco_cf_node_as_block(pco_cf_node_tail(&pif->epilogue));
         pco_instr *last = pco_last_instr(epi);
         if (!last || last->op != PCO_OP_BR) {
            pco_builder b_epi =
               pco_builder_create(func, pco_cursor_after_block(epi));
            pco_br(&b_epi,
                   pco_cf_node_head(&loop->interlogue),
                   .branch_cnd = PCO_BRANCH_CND_ALLINST);
         }
      }
   }

   pco_instr_delete(instr);
}

static inline bool pco_lower_cf(pco_func *func)
{
   bool progress = false;

   void *mem_ctx = ralloc_context(NULL);
   const bool volcanic =
      func->parent_shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   unsigned num_ssa = (volcanic && func->next_ssa) ? func->next_ssa : 0U;
   pco_instr **ssa_defs = NULL;
   if (num_ssa) {
      ssa_defs = rzalloc_array_size(mem_ctx, sizeof(*ssa_defs), num_ssa);
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            if (pdest->val < num_ssa)
               ssa_defs[pdest->val] = instr;
         }
      }
   }
   unsigned loop_nestings = 0;
   struct util_dynarray loop_nestings_stack;
   struct util_dynarray pif_stack;
   struct util_dynarray loop_stack;
   struct util_dynarray loop_has_continue_stack;

   util_dynarray_init(&loop_nestings_stack, mem_ctx);
   util_dynarray_init(&pif_stack, mem_ctx);
   util_dynarray_init(&loop_stack, mem_ctx);
   util_dynarray_init(&loop_has_continue_stack, mem_ctx);

   pco_foreach_cf_node_in_func_structured (cf_node, cf_node_completed, func) {
      /* Handle the end of an if/loop. */
      if (cf_node_completed) {
         switch (cf_node_completed->type) {
         case PCO_CF_NODE_TYPE_IF: {
            pco_if *pif = pco_cf_node_as_if(cf_node_completed);

            ASSERTED pco_if *last_pif = util_dynarray_pop(&pif_stack, pco_if *);
            assert(pif == last_pif);

            if (!pif->pred_exec)
               --loop_nestings;

            break;
         }

         case PCO_CF_NODE_TYPE_LOOP: {
            ASSERTED pco_loop *loop = pco_cf_node_as_loop(cf_node_completed);
            ASSERTED pco_loop *last_loop =
               util_dynarray_pop(&loop_stack, pco_loop *);
            assert(loop == last_loop);
            (void)util_dynarray_pop(&loop_has_continue_stack, bool);

            assert(loop_nestings == 0);
            loop_nestings = util_dynarray_pop(&loop_nestings_stack, unsigned);
            break;
         }

         default:
            break;
         }
      }

      /* Handle the start of an if/loop, or lower break/continue for blocks. */
      switch (cf_node->type) {
      case PCO_CF_NODE_TYPE_IF: {
         pco_if *pif = pco_cf_node_as_if(cf_node);
         pif->pred_exec = can_pred_exec(pif, func);
         util_dynarray_append(&pif_stack, pif);

         if (!pif->pred_exec)
            ++loop_nestings;

         lower_if(pif, func, ssa_defs, num_ssa);
         progress = true;

         break;
      }

      case PCO_CF_NODE_TYPE_LOOP: {
         util_dynarray_append(&loop_nestings_stack, loop_nestings);
         loop_nestings = 0;

         pco_loop *loop = pco_cf_node_as_loop(cf_node);
         bool has_continue = cf_list_has_continue(&loop->body);
         util_dynarray_append(&loop_stack, loop);
         util_dynarray_append(&loop_has_continue_stack, has_continue);

         lower_loop(loop, func, has_continue);
         progress = true;

         break;
      }

      case PCO_CF_NODE_TYPE_BLOCK: {
         pco_block *block = pco_cf_node_as_block(cf_node);
         pco_foreach_instr_in_block_safe (instr, block) {
            if (instr->op != PCO_OP_BREAK && instr->op != PCO_OP_CONTINUE)
               continue;

            /* This has to be the last instruction in the block. */
            assert(instr == pco_last_instr(block));

            pco_if *current_pif = NULL;
            if (instr->parent_block->cf_node.parent->type ==
                PCO_CF_NODE_TYPE_IF) {
               current_pif = util_dynarray_top(&pif_stack, pco_if *);
               assert(current_pif ==
                      pco_cf_node_as_if(instr->parent_block->cf_node.parent));
            }

            pco_loop *current_loop = util_dynarray_top(&loop_stack, pco_loop *);
            bool loop_has_continue =
               util_dynarray_top(&loop_has_continue_stack, bool);

            lower_break_continue(instr,
                                 func,
                                 current_pif,
                                 current_loop,
                                 loop_nestings,
                                 loop_has_continue,
                                 instr->op == PCO_OP_CONTINUE);

            progress = true;
         }

         break;
      }

      default:
         break;
      }
   }

   assert(!util_dynarray_num_elements(&loop_stack, pco_loop *));
   assert(!util_dynarray_num_elements(&loop_has_continue_stack, bool));
   assert(!util_dynarray_num_elements(&pif_stack, pco_if *));
   assert(!util_dynarray_num_elements(&loop_nestings_stack, unsigned));
   assert(loop_nestings == 0);

   ralloc_free(mem_ctx);

   return progress;
}

/**
 * \brief Control-flow pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_cf(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      progress |= pco_lower_cf(func);
   }

   return progress;
}
