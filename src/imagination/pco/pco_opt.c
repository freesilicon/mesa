/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_opt.c
 *
 * \brief PCO optimization passes.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_volcanic_isa.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>

/** Source use. */
struct pco_use {
   pco_instr *instr;
   pco_ref *psrc;
};

/** Shared optimization context. */
struct pco_opt_ctx {
   void *mem_ctx;
   struct util_dynarray mods;
};

/**
 * \brief Prepares modifiers and their users for propagation.
 *
 * Instructions with commutative sources may use a modifier in the source which
 * can't have said modifier applied to it, e.g. fadd can have {abs,neg,flr} set
 * in src0, but src1 only supports abs.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_prep_mods(pco_shader *shader,
                                     struct pco_opt_ctx *ctx)
{
   bool progress = false;
   const bool volcanic =
      shader->ctx && shader->ctx->dev_info &&
      shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;

   util_dynarray_init(&ctx->mods, ctx->mem_ctx);

   /* TODO: support for more modifiers/ops. */
   /* TODO: support cases where > 1 modifier can be applied (e.g. .abs.neg),
    * and where modifiers might need to be applied on more than one source.
    */
   pco_foreach_func_in_shader (func, shader) {
      if (!func->next_ssa)
         continue;

      pco_instr **active_mod =
         rzalloc_array_size(NULL, sizeof(*active_mod), func->next_ssa);
      unsigned *active_order =
         rzalloc_array_size(active_mod, sizeof(*active_order), func->next_ssa);
      struct util_dynarray found_mods = UTIL_DYNARRAY_INIT;
      unsigned next_order = 1U;

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_FNEG || instr->op == PCO_OP_FABS ||
             (!volcanic && instr->op == PCO_OP_FFLR)) {
            if (pco_ref_is_ssa(instr->dest[0])) {
               active_mod[instr->dest[0].val] = instr;
               active_order[instr->dest[0].val] = next_order++;
            }
            util_dynarray_append(&found_mods, instr);
            continue;
         }

         if (volcanic && instr->op == PCO_OP_CSEL &&
             pco_ref_is_ssa(instr->src[0]) &&
             !pco_ref_has_mods_set(instr->src[0]) &&
             pco_instr_get_tst_type_main(instr) == PCO_TST_TYPE_MAIN_F32) {
            pco_instr *mod = active_mod[instr->src[0].val];
            if (mod && mod->op == PCO_OP_FNEG &&
                !pco_ref_has_mods_set(mod->src[0])) {
               enum pco_tst_op_main tst_op = pco_instr_get_tst_op_main(instr);
               enum pco_tst_op_main new_op = tst_op;
               if (tst_op == PCO_TST_OP_MAIN_GZERO)
                  new_op = PCO_TST_OP_MAIN_LESS;
               else if (tst_op == PCO_TST_OP_MAIN_GEZERO)
                  new_op = PCO_TST_OP_MAIN_LEQUAL;
               else if (tst_op != PCO_TST_OP_MAIN_ZERO)
                  continue;

               /* (-x > 0) == (x < 0), (-x >= 0) == (x <= 0), (-x == 0) == (x == 0)
                * across all IEEE-754 values including NaN, +/-0.0, and +/-inf.
                */
               pco_instr_set_tst_op_main(instr, new_op);
               instr->src[0] = mod->src[0];
               progress = true;
            }
            continue;
         }

         if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL)
            continue;

         /* Collect distinct active mods referenced by this instruction in
          * original mod encounter order.
          */
         pco_instr *mods_hit[2] = { NULL, NULL };
         unsigned orders_hit[2] = { 0U, 0U };
         unsigned n_hit = 0U;
         pco_foreach_instr_src_ssa (psrc, instr) {
            pco_instr *m = active_mod[psrc->val];
            if (!m)
               continue;
            if (n_hit == 0U || mods_hit[0] != m) {
               if (n_hit < ARRAY_SIZE(mods_hit)) {
                  mods_hit[n_hit] = m;
                  orders_hit[n_hit] = active_order[psrc->val];
                  n_hit++;
               }
            }
         }
         if (n_hit == 2U && orders_hit[1] < orders_hit[0]) {
            pco_instr *tm = mods_hit[0];
            mods_hit[0] = mods_hit[1];
            mods_hit[1] = tm;
         }

         for (unsigned mi = 0U; mi < n_hit; ++mi) {
            pco_instr *mod = mods_hit[mi];
            pco_ref *match_src = NULL;
            pco_ref *other_src = NULL;
            pco_foreach_instr_src (psrc, instr) {
               if (!pco_ref_is_ssa(*psrc) || psrc->val != mod->dest[0].val)
                  other_src = psrc;
               else
                  match_src = psrc;
            }

            /* Instruction doesn't use the mod. */
            if (!match_src)
               continue;

            /* Mod used in *both* sources; swapping would do nothing. */
            if (!other_src)
               continue;

            unsigned match_src_index = match_src - instr->src;
            unsigned other_src_index = other_src - instr->src;

            bool match_has_mod = false;
            bool other_has_mod = false;

            switch (mod->op) {
            case PCO_OP_FNEG:
               match_has_mod = pco_instr_src_has_neg(instr, match_src_index);
               other_has_mod = pco_instr_src_has_neg(instr, other_src_index);
               break;

            case PCO_OP_FABS:
               match_has_mod = pco_instr_src_has_abs(instr, match_src_index);
               other_has_mod = pco_instr_src_has_abs(instr, other_src_index);
               break;

            case PCO_OP_FFLR:
               match_has_mod = pco_instr_src_has_flr(instr, match_src_index);
               other_has_mod = pco_instr_src_has_flr(instr, other_src_index);
               break;

            default:
               UNREACHABLE("");
            }

            /* Source can already have the mod set. */
            if (match_has_mod)
               continue;

            /* Other source can't have the mod set either. */
            if (!other_has_mod)
               continue;

            /* Swap the sources. */
            pco_ref tmp = *match_src;
            *match_src = *other_src;
            *other_src = tmp;

            progress = true;
         }
      }

      util_dynarray_foreach (&found_mods, pco_instr *, pmod) {
         pco_instr *mod = *pmod;

         /* Rewrite the mod op to a mov. */
         pco_ref src = mod->src[0];
         switch (mod->op) {
         case PCO_OP_FNEG:
            src = pco_ref_neg(src);
            break;

         case PCO_OP_FABS:
            src = pco_ref_abs(src);
            break;

         case PCO_OP_FFLR:
            src = pco_ref_flr(src);
            break;

         default:
            UNREACHABLE("");
         }

         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(mod));
         pco_instr *mov = pco_mov(&b, mod->dest[0], src);
         util_dynarray_append(&ctx->mods, mov);
         pco_instr_delete(mod);

         progress = true;
      }

      util_dynarray_fini(&found_mods);
      ralloc_free(active_mod);
   }

   return progress;
}

/**
 * \brief Lowers modifiers to hardware instructions.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_lower_mods(pco_shader *shader,
                                      struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_foreach (&ctx->mods, pco_instr *, pmod) {
      pco_instr *mod = *pmod;

      pco_builder b =
         pco_builder_create(mod->parent_func, pco_cursor_before_instr(mod));

      if (mod->src[0].flr)
         pco_fadd(&b, mod->dest[0], mod->src[0], pco_nzero);
      else
         pco_mbyp(&b, mod->dest[0], mod->src[0]);

      pco_instr_delete(mod);

      progress = true;
   }

   return progress;
}

/**
 * \brief Checks if an instruction can be back-propagated.
 *
 * \param[in] to Instruction being back-propagated to.
 * \param[in] from Instruction being back-propagated from.
 * \return True if from can be back-propagated.
 */
static inline bool can_back_prop_instr(const pco_instr *to,
                                       const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Ensure any op mods set in from can also be set in to. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod) &&
          !pco_instr_has_mod(to, mod))
         return false;
   }

   return true;
}

/**
 * \brief Transfers any op mods that have been set.
 *
 * \param[in] to Instruction receiving the op mods.
 * \param[in] from Instruction providing the op mods.
 */
static inline void xfer_set_op_mods(pco_instr *to, const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Transfer set op mods. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod)) {
         assert(pco_instr_has_mod(to, mod));
         pco_instr_set_mod(to, mod, pco_instr_get_mod(from, mod));
      }
   }
}

/**
 * \brief Tries to back-propagate an instruction.
 *
 * \param[in] uses Global list of uses.
 * \param[in] instr Instruction to try and back-propagate.
 * \return True if back-propagation was successful.
 */
static inline bool try_back_prop_instr(struct pco_use *uses, pco_instr *instr)
{
   pco_ref *pdest_to = &instr->dest[0];
   if (instr->num_dests != 1 || !pco_ref_is_ssa(*pdest_to))
      return false;

   struct pco_use *use = &uses[pdest_to->val];
   if (!use->instr)
      return false;

   /* TODO: allow propagating instructions which can have their dest/op
    * modifiers set to perform the same operations as use source modifiers.
    *
    * Make sure to check in can_back_prop_instr when implementing this.
    * We're fine for now since mov has no settable dest mods.
    */
   if (use->instr->op != PCO_OP_MOV || pco_ref_has_mods_set(*use->psrc))
      return false;

   if (!can_back_prop_instr(instr, use->instr))
      return false;

   pco_ref *pdest_from = &use->instr->dest[0];

   if (pco_ref_is_idx_reg(*pdest_from))
      return false;

   if (pco_ref_is_reg(*pdest_from) &&
       (pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_PIXOUT ||
        pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_VTXIN ||
        pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_TEMP ||
        pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_SHARED)) {
      return false;

      bool has_isp_fb = false;

      pco_foreach_instr_in_func_from_rev (rev_instr, use->instr) {
         if (rev_instr == instr)
            break;

         if (rev_instr->op == PCO_OP_ALPHAF || rev_instr->op == PCO_OP_DEPTHF) {
            has_isp_fb = true;
            break;
         }
      }

      if (has_isp_fb)
         return false;

      /* Don't move pixout regs into instructions that already use them. */
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_reg(*psrc) &&
             pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_PIXOUT) {
            return false;
         }
      }
   }

   if (pco_ref_get_bits(*pdest_from) != pco_ref_get_bits(*pdest_to) ||
       pco_ref_get_chans(*pdest_from) != pco_ref_get_chans(*pdest_to))
      return false;

   assert(!pco_ref_has_mods_set(*pdest_from) &&
          !pco_ref_has_mods_set(*pdest_to));

   /* Propagate the destination and the set op mods. */
   /* TODO: types? */
   *pdest_to = *pdest_from;
   xfer_set_op_mods(instr, use->instr);
   pco_instr_delete(use->instr);

   return true;
}

static bool volcanic_alu_accepts_imm(const pco_instr *alu, unsigned src,
                                   bool for_movi32)
{
   switch (alu->op) {
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
      return src < 2;
   case PCO_OP_IMADD32:
      return src < 3;
   case PCO_OP_LOGICAL:
      return src == 1 || src == 3;
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
      return src < 2;
   case PCO_OP_FMAD:
      return src < 3 &&
             (!for_movi32 ||
              ((pco_instr_get_f16_srcs(alu) >> (2U * src)) & 3U) == 0U);
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_BCMP:
   case PCO_OP_SCMP:
      return for_movi32 && src < 2;
   case PCO_OP_PSEL:
      return for_movi32 && (src == 1 || src == 2);
   case PCO_OP_SHIFT:
      return for_movi32 && src == 1 &&
             pco_instr_get_shiftop(alu) == PCO_SHIFTOP_LSL;
   case PCO_OP_ADD64_32:
      return for_movi32 && src == 2;
   default:
      return false;
   }
}

static bool volcanic_is_f32_alu_src(const pco_instr *alu, unsigned src)
{
   return (alu->op == PCO_OP_FADD || alu->op == PCO_OP_FMUL ||
           alu->op == PCO_OP_SCMP ||
           (alu->op == PCO_OP_BCMP &&
            pco_instr_get_tst_type_main(alu) == PCO_TST_TYPE_MAIN_F32))
             ? src < 2
             : (alu->op == PCO_OP_FMAD && src < 3 &&
                ((pco_instr_get_f16_srcs(alu) >> (2U * src)) & 3U) == 0U);
}

static bool volcanic_fold_f32_imm(pco_ref ref, uint32_t *imm)
{
   if (ref.flr || ref.oneminus || ref.clamp || ref.elem)
      return false;
   if (ref.abs)
      *imm &= 0x7fffffffU;
   if (ref.neg)
      *imm ^= 0x80000000U;
   return true;
}

static bool volcanic_fop_imm_is_free_sc(const pco_instr *alu, unsigned src,
                                        uint32_t imm, bool sc_f16)
{
   if (!volcanic_is_f32_alu_src(alu, src))
      return false;
   const bool allow_neg =
      !((alu->op == PCO_OP_FMUL || alu->op == PCO_OP_FMAD) && src == 1U &&
        (alu->src[0].abs || alu->src[0].flr ||
         (alu->op == PCO_OP_FMAD && (pco_instr_get_f16_srcs(alu) & 3U) == 3U)));
   return pco_volcanic_sc_lookup_fop(imm, allow_neg, sc_f16, NULL, NULL, NULL);
}

struct pco_const_pool_tracker {
   bool active;
   bool overflow;
   unsigned cap;
   unsigned count;
   uint32_t vals[PCO_VOLCANIC_MAX_CONST_POOL];
};

static bool pco_const_pool_track_imm(struct pco_const_pool_tracker *pool,
                                     uint32_t imm,
                                     bool enforce_cap)
{
   if (!pool || !pool->active || pco_volcanic_sc_lookup(imm) >= 0)
      return true;

   for (unsigned i = 0U; i < pool->count; ++i) {
      if (pool->vals[i] == imm)
         return true;
   }

   const unsigned limit = enforce_cap ? pool->cap : ARRAY_SIZE(pool->vals);
   if (pool->overflow || pool->count >= limit) {
      if (!enforce_cap)
         pool->overflow = true;
      return false;
   }

   pool->vals[pool->count++] = imm;
   return true;
}

/* UBO promotion runs before MOVI folding. Leave room for distinct ALU
 * literals in addition to the encoder's implicit-operand headroom.
 */
unsigned pco_volcanic_alu_const_reserve(nir_shader *nir)
{
   struct pco_const_pool_tracker pool = {
      .active = true,
      .cap = PCO_VOLCANIC_MAX_CONST_POOL - PCO_VOLCANIC_CONST_POOL_HEADROOM,
   };

   nir_foreach_block (block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_load_const)
            continue;

         nir_load_const_instr *load = nir_instr_as_load_const(instr);
         if (load->def.bit_size != 32 || load->def.num_components != 1)
            continue;

         nir_foreach_use (src, &load->def) {
            if (nir_src_use_instr(src)->type != nir_instr_type_alu)
               continue;

            pco_const_pool_track_imm(&pool, load->value[0].u32, true);
            if (pool.count == pool.cap)
               return pool.count;
            break;
         }
      }
   }

   return pool.count;
}

static void pco_const_pool_tracker_init(struct pco_const_pool_tracker *pool,
                                        pco_shader *shader)
{
   pool->active = shader->ctx && shader->ctx->dev_info &&
                  shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
                  shader->stage == MESA_SHADER_COMPUTE;
   pool->overflow = false;
   pool->cap = 0U;
   pool->count = 0U;
   if (!pool->active)
      return;

   unsigned sh_start = shader->data.common.shareds;
   if (shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count > 0U &&
       sh_start < 8U)
      sh_start = 8U;

   const unsigned avail =
      (sh_start < 512U) ? MIN2(PCO_VOLCANIC_MAX_CONST_POOL, 512U - sh_start) : 0U;
   pool->cap = (avail > PCO_VOLCANIC_CONST_POOL_HEADROOM)
                  ? (avail - PCO_VOLCANIC_CONST_POOL_HEADROOM)
                  : 0U;

   /* Seed with any pre-existing non-SC folded ALU immediates so repeated opt
    * passes and back/forward propagation share one bounded const_pool budget.
    */
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src (psrc, instr) {
            if (pco_ref_is_imm(*psrc) &&
                volcanic_alu_accepts_imm(instr, psrc - instr->src, true))
               pco_const_pool_track_imm(pool, pco_ref_get_imm(*psrc), false);
         }
      }
   }
}

/* Let the Volcanic encoder stage a constant or shared register directly for the
 * consuming ALU rather than allocating a TEMP for the move.
 */
static bool fold_volcanic_alu_move(struct pco_use *uses,
                                   struct pco_const_pool_tracker *pool,
                                   pco_instr *move)
{
   if ((move->op != PCO_OP_MOVI32 && move->op != PCO_OP_MBYP) ||
       !pco_ref_is_ssa(move->dest[0]) ||
       (pco_instr_has_rpt(move) && pco_instr_get_rpt(move) > 1) ||
       (pco_instr_has_exec_cnd(move) &&
        pco_instr_get_exec_cnd(move) != PCO_EXEC_CND_E1_ZX) ||
       (pco_instr_has_olchk(move) && pco_instr_get_olchk(move)) ||
       (pco_instr_has_atom(move) && pco_instr_get_atom(move)) ||
       pco_ref_has_mods_set(move->src[0]))
      return false;

   struct pco_use *use = &uses[move->dest[0].val];
   pco_instr *alu = use->instr;
   if (!alu || alu->parent_block != move->parent_block ||
       pco_ref_get_bits(*use->psrc) != 32 || pco_ref_get_chans(*use->psrc) != 1)
      return false;

   const pco_shader *shader = move->parent_func->parent_shader;
   const bool compute = shader->stage == MESA_SHADER_COMPUTE;
   unsigned src = use->psrc - alu->src;
   if (!volcanic_alu_accepts_imm(alu, src, move->op == PCO_OP_MOVI32))
      return false;
   if (compute && (alu->op == PCO_OP_PSEL || alu->op == PCO_OP_SHIFT))
      return false;
   if (!compute && move->op == PCO_OP_MBYP &&
       (alu->op == PCO_OP_FADD || alu->op == PCO_OP_FMUL ||
        alu->op == PCO_OP_FMAD || alu->op == PCO_OP_MIN ||
        alu->op == PCO_OP_MAX || alu->op == PCO_OP_BCMP ||
        alu->op == PCO_OP_SCMP))
      return false;

   if ((pco_instr_has_exec_cnd(alu) &&
        pco_instr_get_exec_cnd(alu) != PCO_EXEC_CND_E1_ZX) ||
       (pco_instr_has_rpt(alu) && pco_instr_get_rpt(alu) > 1) ||
       (pco_instr_has_olchk(alu) && pco_instr_get_olchk(alu)))
      return false;

   pco_ref from = move->src[0];
   bool clear_sign_mods = false;
   if (move->op == PCO_OP_MOVI32) {
      uint32_t imm = pco_ref_get_imm(from);
      const bool f32_src = volcanic_is_f32_alu_src(alu, src) ||
         ((alu->op == PCO_OP_MIN || alu->op == PCO_OP_MAX) &&
          pco_instr_get_tst_type_main(alu) == PCO_TST_TYPE_MAIN_F32);
      if (f32_src && (use->psrc->abs || use->psrc->neg) &&
          volcanic_fold_f32_imm(*use->psrc, &imm)) {
         from = pco_ref_imm32(imm);
         clear_sign_mods = true;
      }
      if ((alu->op == PCO_OP_PSEL || alu->op == PCO_OP_SHIFT ||
           alu->op == PCO_OP_ADD64_32) &&
          pco_ref_has_mods_set(*use->psrc))
         return false;
      if (alu->op == PCO_OP_SHIFT && (imm >= 32U || imm == 24U))
         return false;
      if (!compute && alu->op != PCO_OP_IADD32 && alu->op != PCO_OP_IMUL32 &&
          alu->op != PCO_OP_IMADD32 && alu->op != PCO_OP_LOGICAL &&
          !(alu->op == PCO_OP_ADD64_32 && pco_volcanic_sc_lookup(imm) >= 0) &&
          !pco_volcanic_direct_limm_enabled() &&
          !volcanic_fop_imm_is_free_sc(alu, src, imm,
                                       pco_volcanic_sc_f16_enabled()))
         return false;
   }
   if ((alu->op == PCO_OP_MIN || alu->op == PCO_OP_MAX ||
        alu->op == PCO_OP_BCMP || alu->op == PCO_OP_SCMP) &&
       !clear_sign_mods && pco_ref_has_mods_set(*use->psrc))
      return false;

   if (move->op == PCO_OP_MBYP) {
      const pco_data *data = &shader->data;
      pco_range push = data->common.push_consts.range;
      bool adjacent = pco_next_instr(move) == alu;
      if (!pco_ref_is_reg(from) || pco_ref_get_reg_class(from) != PCO_REG_CLASS_SHARED ||
          (!adjacent && (from.val < push.start || from.val - push.start >= push.count)))
         return false;
      if (pco_ref_has_mods_set(*use->psrc) &&
          (alu->op == PCO_OP_FADD || alu->op == PCO_OP_FMUL ||
           alu->op == PCO_OP_FMAD))
         return false;
      /* SH cannot reside directly in S1 on legalize validation; allow S1 only
       * when try_legalize_src_mappings can commute S0<->S1 without adding a move.
       */
      if ((alu->op == PCO_OP_FADD || alu->op == PCO_OP_FMUL ||
           alu->op == PCO_OP_FMAD) &&
          src == 1 &&
          (pco_ref_is_reg(alu->src[0]) &&
           (pco_ref_get_reg_class(alu->src[0]) == PCO_REG_CLASS_SHARED ||
            pco_ref_get_reg_class(alu->src[0]) == PCO_REG_CLASS_COEFF ||
            pco_ref_get_reg_class(alu->src[0]) == PCO_REG_CLASS_PIXOUT ||
            pco_ref_get_reg_class(alu->src[0]) == PCO_REG_CLASS_INDEX)))
         return false;
   } else if (!pco_const_pool_track_imm(pool, pco_ref_get_imm(from), true)) {
      return false;
   }

   use->psrc->type = from.type;
   use->psrc->reg_class = from.reg_class;
   use->psrc->val = from.val;
   if (clear_sign_mods) {
      use->psrc->abs = false;
      use->psrc->neg = false;
   }
   pco_instr_delete(move);
   return true;
}

/* The packed products use a zero seed. Read the F32 accumulator at
 * the fold if its register still holds the original value.
 */
static bool fold_volcanic_packed_seed(struct pco_use *uses, pco_instr *move)
{
   if (move->op != PCO_OP_MBYP || !pco_ref_is_ssa(move->dest[0]) ||
       !pco_ref_is_vreg(move->src[0]) || !pco_ref_is_scalar(move->src[0]) ||
       !pco_ref_is_scalar(move->dest[0]) || pco_ref_has_mods_set(move->src[0]) ||
       pco_instr_get_rpt(move) != 1 || !pco_instr_has_default_exec(move) ||
       pco_instr_get_atom(move) || pco_instr_get_end(move))
      return false;

   const struct pco_use *use = &uses[move->dest[0].val];
   const pco_instr *fold = use->instr;
   if (!fold || fold->parent_block != move->parent_block || fold->op != PCO_OP_FADD_HALF ||
       use->psrc != &fold->src[0] || pco_ref_has_mods_set(*use->psrc) ||
       pco_ref_get_bits(move->src[0]) != pco_ref_get_bits(*use->psrc) ||
       !pco_instr_has_default_exec(fold))
      return false;

   for (pco_instr *scan = pco_next_instr(move); scan != fold; scan = pco_next_instr(scan)) {
      if (!pco_instr_has_default_exec(scan))
         return false;
      pco_foreach_instr_dest_vreg (dest, scan) {
         if (dest->val == move->src[0].val)
            return false;
      }
   }
   *use->psrc = move->src[0];
   pco_instr_delete(move);
   return true;
}

/* Fold a single-use fadd.sat(x, +0.0) into its floating-point producer so
 * clamp/saturate operations (such as nir_lower_blend) use native FOP .sat
 * instead of an extra 3-dword FADD.sat instruction.
 */
static bool try_fold_fsat(struct pco_use *uses, pco_instr *instr)
{
   if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL &&
       instr->op != PCO_OP_FMAD)
      return false;

   pco_ref *pdest = &instr->dest[0];
   if (instr->num_dests != 1 || !pco_ref_is_ssa(*pdest) ||
       pco_ref_get_bits(*pdest) != 32 || pco_ref_get_chans(*pdest) != 1 ||
       pco_ref_has_mods_set(*pdest))
      return false;

   struct pco_use *use = &uses[pdest->val];
   pco_instr *sat = use->instr;
   if (!sat || sat->parent_block != instr->parent_block ||
       sat->op != PCO_OP_FADD || !pco_instr_get_sat(sat) ||
       pco_ref_has_mods_set(*use->psrc))
      return false;

   pco_ref other = (use->psrc == &sat->src[0]) ? sat->src[1] : sat->src[0];
   if (!pco_ref_is_hwreg(other) ||
       (pco_ref_get_reg_class(other) != PCO_REG_CLASS_CONST &&
        pco_ref_get_reg_class(other) != PCO_REG_CLASS_VOLCANIC_CONST) ||
       other.val != 0 || pco_ref_has_mods_set(other))
      return false;

   pco_ref sat_dest = sat->dest[0];
   if (!pco_ref_is_ssa(sat_dest) || pco_ref_get_bits(sat_dest) != 32 ||
       pco_ref_get_chans(sat_dest) != 1 || pco_ref_has_mods_set(sat_dest))
      return false;

   if (pco_instr_get_exec_cnd(instr) != pco_instr_get_exec_cnd(sat) ||
       pco_instr_get_rpt(instr) > 1 || pco_instr_get_rpt(sat) > 1 ||
       pco_instr_get_olchk(sat) || pco_instr_get_atom(sat) ||
       pco_instr_get_end(sat) || !can_back_prop_instr(instr, sat))
      return false;

   *pdest = sat_dest;
   pco_instr_set_sat(instr, true);
   pco_instr_delete(sat);
   return true;
}

/**
 * \brief Instruction back-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any back-propagations were performed.
 */
static inline bool pco_opt_back_prop(pco_shader *shader)
{
   bool progress = false;
   const bool volcanic =
      shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   const bool volcanic_compute =
      volcanic && shader->stage == MESA_SHADER_COMPUTE;
   struct pco_const_pool_tracker pool;
   pco_const_pool_tracker_init(&pool, shader);
   struct pco_use *uses;
   BITSET_WORD *multi_uses;

   pco_foreach_func_in_shader_rev (func, shader) {
      uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      multi_uses = rzalloc_array_size(uses,
                                      sizeof(*multi_uses),
                                      BITSET_WORDS(func->next_ssa));

      pco_foreach_instr_in_func_safe_rev (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (BITSET_TEST(multi_uses, psrc->val) || uses[psrc->val].instr) {
               BITSET_SET(multi_uses, psrc->val);
               uses[psrc->val].instr = NULL;
               continue;
            }

            uses[psrc->val] = (struct pco_use){
               .instr = instr,
               .psrc = psrc,
            };
         }

         if ((volcanic && fold_volcanic_alu_move(uses, &pool, instr)) ||
             (volcanic_compute &&
              shader->data.volcanic.stream_packed_mma &&
              (!shader->data.volcanic.compact_packed_mma ||
               shader->data.volcanic.stream_row_pairs) &&
              fold_volcanic_packed_seed(uses, instr)))
            progress = true;
         else if (try_fold_fsat(uses, instr))
            progress = true;
         else
            progress |= try_back_prop_instr(uses, instr);
      }

      ralloc_free(uses);
   }

   return progress;
}

/**
 * \brief Checks if a source can be forward-propagated.
 *
 * \param[in] to_instr Instruction being forward-propagated to.
 * \param[in] to Source being forward-propagated to.
 * \param[in] from Source being forward-propagated from.
 * \return True if from can be forward-propagated.
 */
static inline bool can_fwd_prop_src(const pco_instr *to_instr,
                                    const pco_ref *to,
                                    const pco_ref *from)
{
   /* Check sizes. */
   if (pco_ref_get_bits(*from) != pco_ref_get_bits(*to))
      return false;

   if (pco_ref_get_chans(*from) != pco_ref_get_chans(*to))
      return false;

   /* See if the modifiers can be propagated. */
   unsigned to_src_index = to - to_instr->src;
   if (pco_ref_has_mods_set(*from)) {
      /* Integer tests would apply the float modifiers as integer ones. */
      if (pco_instr_has_tst_type_main(to_instr) &&
          pco_instr_get_tst_type_main(to_instr) != PCO_TST_TYPE_MAIN_F32)
         return false;
      /* On FOP.FMAD with F16X2 sources, src0_neg negates only .lo while
       * src0_abs applies to both lanes; never fold F32 modifiers into them.
       */
      if (to_instr->op == PCO_OP_FMAD && to_src_index < 2U &&
          ((pco_instr_get_f16_srcs(to_instr) >> (2U * to_src_index)) & 3U) == 3U)
         return false;
      if (from->oneminus && !pco_instr_src_has_oneminus(to_instr, to_src_index))
         return false;
      if (from->clamp && !pco_instr_src_has_clamp(to_instr, to_src_index))
         return false;
      if (from->flr && !pco_instr_src_has_flr(to_instr, to_src_index))
         return false;
      if (from->abs && !pco_instr_src_has_abs(to_instr, to_src_index))
         return false;
      if (from->neg && !pco_instr_src_has_neg(to_instr, to_src_index))
         return false;
      if (from->elem && !pco_instr_src_has_elem(to_instr, to_src_index))
         return false;
   }

   /* TODO: Also need to consider whether the source can be represented in the
    * propagated instruction.
    *  Or, a legalize pass to insert movs; probably better since
    * feature/arch-agnostic.
    */

   if (pco_ref_is_reg(*from) &&
       (pco_ref_get_reg_class(*from) == PCO_REG_CLASS_PIXOUT ||
        pco_ref_get_reg_class(*from) == PCO_REG_CLASS_TEMP ||
        (to_instr->parent_func->parent_shader->stage == MESA_SHADER_VERTEX &&
         to_instr->parent_func->parent_shader->data.vs.gpl_prolog &&
         pco_ref_get_reg_class(*from) == PCO_REG_CLASS_VTXIN))) {
      return false;
   }

   return true;
}

/**
 * \brief Tries to forward-propagate an instruction.
 *
 * \param[in] writes Global list of writes.
 * \param[in] instr Instruction to try and forward-propagate.
 * \return True if forward-propagation was successful.
 */
static inline bool try_fwd_prop_instr(pco_instr **writes,
                                      pco_instr *instr,
                                      struct pco_const_pool_tracker *pool)
{
   bool progress = false;

   pco_foreach_instr_src_ssa (psrc, instr) {
      pco_instr *parent_instr = writes[psrc->val];
      if (!parent_instr)
         continue;

      if (parent_instr->op == PCO_OP_MOVI32 &&
          pco_ref_get_bits(*psrc) == 32 && pco_ref_get_chans(*psrc) == 1 &&
          (!pco_instr_has_rpt(parent_instr) ||
           pco_instr_get_rpt(parent_instr) == 1) &&
          (!pco_instr_has_exec_cnd(parent_instr) ||
           pco_instr_get_exec_cnd(parent_instr) == PCO_EXEC_CND_E1_ZX) &&
          (!pco_instr_has_olchk(parent_instr) ||
           !pco_instr_get_olchk(parent_instr)) &&
          (!pco_instr_has_atom(parent_instr) ||
           !pco_instr_get_atom(parent_instr)) &&
          (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) == 1) &&
          (!pco_instr_has_exec_cnd(instr) ||
           pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX) &&
          (!pco_instr_has_olchk(instr) || !pco_instr_get_olchk(instr))) {
         const unsigned src_idx = psrc - instr->src;
         uint32_t imm = pco_ref_get_imm(parent_instr->src[0]);
         if (pool->active && !pco_ref_has_mods_set(*psrc) &&
             instr->op != PCO_OP_PSEL && instr->op != PCO_OP_SHIFT &&
             volcanic_alu_accepts_imm(instr, src_idx, true) &&
             pco_const_pool_track_imm(pool, imm, true)) {
            *psrc = pco_ref_imm32(imm);
            progress = true;
            continue;
         }
         const pco_ctx *ctx = instr->parent_func->parent_shader->ctx;
         if (!pool->active && ctx && ctx->dev_info &&
             ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
             volcanic_is_f32_alu_src(instr, src_idx) &&
             volcanic_fold_f32_imm(*psrc, &imm) &&
             volcanic_fop_imm_is_free_sc(instr, src_idx, imm,
                                         pco_volcanic_sc_f16_enabled())) {
            *psrc = pco_ref_imm32(imm);
            progress = true;
            continue;
         }
      }

      if (parent_instr->op != PCO_OP_MOV)
         continue;

      if (!can_fwd_prop_src(instr, psrc, &parent_instr->src[0]))
         continue;

      /* Propagate the source. */
      pco_ref repl = parent_instr->src[0];
      if (psrc->flr)
         repl = pco_ref_flr(repl);
      else if (psrc->abs)
         repl = pco_ref_abs(repl);

      repl.neg ^= psrc->neg;

      /* TODO: types? */
      *psrc = repl;

      if (pco_instr_has_olchk(parent_instr) &&
          pco_instr_get_olchk(parent_instr)) {
         assert(pco_instr_has_olchk(instr));
         pco_instr_set_olchk(instr, true);
      }

      progress = true;
   }

   return progress;
}

static bool is_simple_volcanic_logical(const pco_instr *instr)
{
   return instr && instr->op == PCO_OP_LOGICAL &&
          pco_ref_is_null(instr->src[0]) && pco_ref_is_null(instr->src[2]) &&
          !pco_ref_has_mods_set(instr->src[1]) &&
          !pco_ref_has_mods_set(instr->src[3]) &&
          pco_instr_has_default_exec(instr) &&
          (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) == 1U) &&
          (!pco_instr_has_end(instr) || !pco_instr_get_end(instr)) &&
          (!pco_instr_has_atom(instr) || !pco_instr_get_atom(instr)) &&
          (!pco_instr_has_olchk(instr) || !pco_instr_get_olchk(instr)) &&
          pco_ref_get_chans(instr->dest[0]) == 1U;
}

static bool volcanic_ref_ok_for_logical_fold(pco_ref repl, pco_ref orig)
{
   if (pco_ref_is_null(repl) || pco_ref_has_mods_set(repl) ||
       pco_ref_get_chans(repl) != 1U ||
       pco_ref_get_bits(repl) != pco_ref_get_bits(orig))
      return false;
   if (pco_ref_is_imm(repl) &&
       pco_volcanic_sc_lookup(pco_ref_get_imm(repl)) < 0)
      return false;
   return true;
}

static bool volcanic_negate_logiop(enum pco_logiop op, enum pco_logiop *out)
{
   switch (op) {
   case PCO_LOGIOP_AND:  *out = PCO_LOGIOP_NAND; return true;
   case PCO_LOGIOP_OR:   *out = PCO_LOGIOP_NOR;  return true;
   case PCO_LOGIOP_XOR:  *out = PCO_LOGIOP_XNOR; return true;
   case PCO_LOGIOP_NAND: *out = PCO_LOGIOP_AND;  return true;
   case PCO_LOGIOP_NOR:  *out = PCO_LOGIOP_OR;   return true;
   case PCO_LOGIOP_XNOR: *out = PCO_LOGIOP_XOR;  return true;
   default: return false;
   }
}

static bool logical_not_only_free_peels(pco_func *func, pco_ref outer,
                                        pco_block *outer_block,
                                        unsigned num_ssa)
{
   if (!pco_ref_is_ssa(outer) || outer.val >= num_ssa)
      return false;

   bool saw_use = false;
   pco_foreach_vreg_ssa_if_in_func (pif, func) {
      if (pco_ref_is_ssa(pif->cond) && pif->cond.val == outer.val)
         saw_use = true;
   }
   pco_foreach_instr_in_func (it, func) {
      pco_foreach_instr_src_ssa (psrc, it) {
         if (psrc->val != outer.val)
            continue;
         if ((it->op == PCO_OP_BCSEL && psrc == &it->src[0]) ||
             (it->op == PCO_OP_TSTZ && psrc == &it->src[0]) ||
             (it->op == PCO_OP_LOGICAL &&
              it->parent_block == outer_block &&
              is_simple_volcanic_logical(it) &&
              (psrc == &it->src[1] || psrc == &it->src[3]))) {
            saw_use = true;
            continue;
         }
         return false;
      }
   }
   return saw_use;
}

static bool try_opt_volcanic_logical(pco_instr **writes,
                                     unsigned *use_count,
                                     unsigned num_ssa,
                                     pco_instr *instr)
{
   if (!is_simple_volcanic_logical(instr))
      return false;

   bool progress = false;
   pco_ref inner_ref;

   /* Case A: not(logical_op(a, b)) -> negated_op(a, b) when inner is single-use,
    * and not(not(x)) -> mov x.
    */
   if (pco_is_volcanic_logical_not(instr, &inner_ref) &&
       pco_ref_is_ssa(inner_ref) && inner_ref.val < num_ssa &&
       use_count[inner_ref.val] == 1U) {
      pco_instr *inner = writes[inner_ref.val];
      if (is_simple_volcanic_logical(inner)) {
         pco_ref x;
         if (pco_is_volcanic_logical_not(inner, &x) &&
             pco_ref_is_ssa(instr->dest[0]) &&
             volcanic_ref_ok_for_logical_fold(x, instr->dest[0])) {
            pco_builder b = pco_builder_create(instr->parent_block->parent_func,
                                               pco_cursor_before_instr(instr));
            pco_instr *mov = pco_mov(&b, instr->dest[0], x);
            writes[instr->dest[0].val] = mov;
            use_count[inner_ref.val]--;
            if (pco_ref_is_ssa(x) && x.val < num_ssa)
               use_count[x.val]++;
            pco_instr_delete(instr);
            return true;
         }

         enum pco_logiop iop = pco_instr_get_logiop(inner);
         enum pco_logiop neg_op;
         /* On Volcanic BIT_LUT16, AND (0x8888), OR (0xeeee), and XOR (0x6666)
          * elide word 3 (lut[0] == 0), while NAND/NOR/XNOR force word 3
          * (+4-8 B). Do not invert AND/OR/XOR into NAND/NOR/XNOR when the
          * outer NOT is only consumed by an if/bcsel/tstz or same-block
          * logical op that peels/fuses it at equal or lower byte cost.
          */
         bool expands_lut = (iop == PCO_LOGIOP_AND || iop == PCO_LOGIOP_OR ||
                             iop == PCO_LOGIOP_XOR);
         if (volcanic_negate_logiop(iop, &neg_op) &&
             pco_ref_is_ssa(instr->dest[0]) &&
             !(expands_lut &&
               logical_not_only_free_peels(instr->parent_block->parent_func,
                                           instr->dest[0], instr->parent_block,
                                           num_ssa)) &&
             volcanic_ref_ok_for_logical_fold(inner->src[1], inner->dest[0]) &&
             volcanic_ref_ok_for_logical_fold(inner->src[3], inner->dest[0])) {
            /* Mutate inner in place so its operands do not stay live down to
             * outer, then replace outer with a mov that fwd_prop eliminates.
             */
            pco_instr_set_logiop(inner, neg_op);
            pco_builder b = pco_builder_create(instr->parent_block->parent_func,
                                               pco_cursor_before_instr(instr));
            pco_instr *mov = pco_mov(&b, instr->dest[0], inner_ref);
            writes[instr->dest[0].val] = mov;
            pco_instr_delete(instr);
            return true;
         }
      }
   }

   /* Do not undo canonical not() forms here. */
   if (pco_is_volcanic_logical_not(instr, &inner_ref))
      return progress;

   /* Case B: Bitwise De Morgan / negation-push across OM_LOGIOP ops. */
   pco_ref s1 = instr->src[1];
   pco_ref s3 = instr->src[3];
   pco_ref a = pco_ref_null();
   pco_ref b = pco_ref_null();
   bool not1 = pco_ref_is_ssa(s1) && s1.val < num_ssa &&
               is_simple_volcanic_logical(writes[s1.val]) &&
               pco_is_volcanic_logical_not(writes[s1.val], &a) &&
               volcanic_ref_ok_for_logical_fold(a, s1);
   bool not3 = pco_ref_is_ssa(s3) && s3.val < num_ssa &&
               is_simple_volcanic_logical(writes[s3.val]) &&
               pco_is_volcanic_logical_not(writes[s3.val], &b) &&
               volcanic_ref_ok_for_logical_fold(b, s3);

   enum pco_logiop op = pco_instr_get_logiop(instr);
   if (not1 && not3) {
      enum pco_logiop new_op;
      switch (op) {
      case PCO_LOGIOP_AND:  new_op = PCO_LOGIOP_NOR;  break;
      case PCO_LOGIOP_OR:   new_op = PCO_LOGIOP_NAND; break;
      case PCO_LOGIOP_NAND: new_op = PCO_LOGIOP_OR;   break;
      case PCO_LOGIOP_NOR:  new_op = PCO_LOGIOP_AND;  break;
      case PCO_LOGIOP_XOR:  new_op = PCO_LOGIOP_XOR;  break;
      case PCO_LOGIOP_XNOR: new_op = PCO_LOGIOP_XNOR; break;
      default: return progress;
      }
      use_count[s1.val]--;
      use_count[s3.val]--;
      if (pco_ref_is_ssa(a) && a.val < num_ssa)
         use_count[a.val]++;
      if (pco_ref_is_ssa(b) && b.val < num_ssa)
         use_count[b.val]++;
      instr->src[1] = a;
      instr->src[3] = b;
      pco_instr_set_logiop(instr, new_op);
      return true;
   }

   if (not1 != not3 && (op == PCO_LOGIOP_XOR || op == PCO_LOGIOP_XNOR)) {
      enum pco_logiop new_op =
         (op == PCO_LOGIOP_XOR) ? PCO_LOGIOP_XNOR : PCO_LOGIOP_XOR;
      if (not1) {
         use_count[s1.val]--;
         if (pco_ref_is_ssa(a) && a.val < num_ssa)
            use_count[a.val]++;
         instr->src[1] = a;
      } else {
         use_count[s3.val]--;
         if (pco_ref_is_ssa(b) && b.val < num_ssa)
            use_count[b.val]++;
         instr->src[3] = b;
      }
      pco_instr_set_logiop(instr, new_op);
      return true;
   }

   return progress;
}

/**
 * \brief Instruction forward-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any forward-propagations were performed.
 */
static inline bool pco_opt_fwd_prop(pco_shader *shader)
{
   bool progress = false;
   struct pco_const_pool_tracker pool;
   pco_const_pool_tracker_init(&pool, shader);
   pco_instr **writes;

   const bool volcanic =
      shader->ctx && shader->ctx->dev_info &&
      shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   pco_foreach_func_in_shader (func, shader) {
      writes = rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);
      unsigned *use_count = NULL;
      if (volcanic && func->next_ssa) {
         use_count = rzalloc_array_size(writes, sizeof(*use_count),
                                        func->next_ssa);
         pco_foreach_instr_in_func (it, func) {
            pco_foreach_instr_src_ssa (psrc, it) {
               if (psrc->val < func->next_ssa)
                  use_count[psrc->val]++;
            }
         }
         pco_foreach_vreg_ssa_if_in_func (pif, func) {
            if (pco_ref_is_ssa(pif->cond) && pif->cond.val < func->next_ssa)
               use_count[pif->cond.val]++;
         }
      }

      pco_foreach_instr_in_func_safe (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         progress |= try_fwd_prop_instr(writes, instr, &pool);

         if (volcanic && instr->op == PCO_OP_LOGICAL && use_count) {
            progress |= try_opt_volcanic_logical(writes, use_count,
                                                 func->next_ssa, instr);
            continue;
         }

         if (volcanic && instr->op == PCO_OP_BCSEL &&
             !pco_ref_has_mods_set(instr->src[0])) {
            pco_ref peeled;
            bool flipped = false;
            pco_peel_volcanic_bool_not(writes, func->next_ssa,
                                       instr->src[0], &peeled, &flipped);
            if (flipped || peeled.type != instr->src[0].type ||
                peeled.val != instr->src[0].val) {
               if (use_count) {
                  if (pco_ref_is_ssa(instr->src[0]) &&
                      instr->src[0].val < func->next_ssa)
                     use_count[instr->src[0].val]--;
                  if (pco_ref_is_ssa(peeled) && peeled.val < func->next_ssa)
                     use_count[peeled.val]++;
               }
               instr->src[0] = peeled;
               if (flipped) {
                  pco_ref tmp = instr->src[1];
                  instr->src[1] = instr->src[2];
                  instr->src[2] = tmp;
               }
               progress = true;
            }
         }
      }

      ralloc_free(writes);
   }

   return progress;
}

/**
 * \brief Tries to propagate a comp instruction referencing hw registers.
 *
 * \param[in] src Source to match for replacement.
 * \param[in] repl Replacement hw register reference.
 * \param[in] from Instruction to try and propagate from.
 * \return True if propagation was successful.
 */
static inline bool pco_opt_prop_hw_comps(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      if (!func->next_ssa)
         continue;

      pco_ref *repl_map =
         rzalloc_array_size(NULL, sizeof(*repl_map), func->next_ssa);
      BITSET_WORD *is_repl = rzalloc_array_size(repl_map,
                                                sizeof(*is_repl),
                                                BITSET_WORDS(func->next_ssa));

      pco_foreach_instr_in_func_safe (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (!BITSET_TEST(is_repl, psrc->val))
               continue;

            pco_ref _repl = repl_map[psrc->val];
            if (psrc->flr)
               _repl = pco_ref_flr(_repl);
            else if (psrc->abs)
               _repl = pco_ref_abs(_repl);

            _repl.neg ^= psrc->neg;

            /* TODO: types? */
            *psrc = _repl;

            progress = true;
         }

         if (instr->op != PCO_OP_COMP)
            continue;

         pco_ref vec_src = instr->src[0];
         if (pco_ref_is_ssa(vec_src))
            continue;

         pco_ref dest = instr->dest[0];
         assert(pco_ref_is_ssa(dest));

         unsigned offset = pco_ref_get_imm(instr->src[1]);

         /* Construct a replacement scalar reference. */
         pco_ref repl = vec_src;
         repl = pco_ref_chans(repl, 1);
         repl = pco_ref_offset(repl, offset);

         repl_map[dest.val] = repl;
         BITSET_SET(is_repl, dest.val);

         pco_instr_delete(instr);
      }

      ralloc_free(repl_map);
   }

   return progress;
}

/**
 * \brief Performs shader optimizations.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
static bool volcanic_op_allows_direct_vreg_dest(enum pco_op op)
{
   switch (op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FFLR:
   case PCO_OP_FFRC:
   case PCO_OP_FADD_HALF:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_MBYP:
   case PCO_OP_MOV:
   case PCO_OP_MOVI32:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_PCK:
   case PCO_OP_UNPCK:
      return true;
   default:
      return false;
   }
}

static bool pco_vreg_spans_overlap(pco_ref a, pco_ref b)
{
   unsigned aw = MAX2(pco_ref_get_chans(a), 1U) *
                 DIV_ROUND_UP(pco_ref_get_bits(a), 32U);
   unsigned bw = MAX2(pco_ref_get_chans(b), 1U) *
                 DIV_ROUND_UP(pco_ref_get_bits(b), 32U);
   return a.val < b.val + bw && b.val < a.val + aw;
}

static bool pco_opt_vreg_mbyps(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      if (!func->next_vreg || !func->next_ssa)
         continue;

      unsigned *use_count = rzalloc_array_size(NULL, sizeof(*use_count), func->next_ssa);
      struct pco_use *single_use =
         rzalloc_array_size(use_count, sizeof(*single_use), func->next_ssa);
      pco_instr **ssa_def =
         rzalloc_array_size(use_count, sizeof(*ssa_def), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr)
            ssa_def[pdest->val] = instr;

         pco_foreach_instr_src_ssa (psrc, instr) {
            unsigned id = psrc->val;
            if (use_count[id] == 0U) {
               single_use[id] = (struct pco_use){ .instr = instr, .psrc = psrc };
            } else {
               single_use[id].instr = NULL;
            }
            use_count[id]++;
         }
      }

      /* Fold load_reg copies (mbyp %ssa, $vreg) directly into single scalar uses. */
      pco_foreach_instr_in_func_safe (move, func) {
         if (move->op != PCO_OP_MBYP || !pco_ref_is_ssa(move->dest[0]) ||
             !pco_ref_is_vreg(move->src[0]) ||
             !pco_ref_is_scalar(move->dest[0]) ||
             !pco_ref_is_scalar(move->src[0]) ||
             pco_ref_has_mods_set(move->src[0]) ||
             pco_instr_get_rpt(move) != 1 || pco_instr_get_olchk(move) ||
             pco_instr_get_atom(move) || pco_instr_get_end(move) ||
             pco_instr_get_exec_cnd(move) != PCO_EXEC_CND_E1_ZX)
            continue;

         if (pco_ref_get_bits(move->src[0]) != pco_ref_get_bits(move->dest[0]))
            continue;

         unsigned id = move->dest[0].val;
         if (use_count[id] > 1U) {
            bool mu_ok = true;
            unsigned seen = 0U;
            pco_instr *last_use = NULL;
            for (struct list_head *n = move->link.next;
                 n != &move->parent_block->instrs;
                 n = n->next) {
               pco_instr *scan = list_entry(n, pco_instr, link);
               bool reads_id = false;
               pco_foreach_instr_src_ssa (psrc, scan) {
                  if (psrc->val == id) {
                     reads_id = true;
                     seen++;
                     if (scan->op == PCO_OP_COMP ||
                         scan->op == PCO_OP_BCMP ||
                         !list_is_empty(&scan->phi_srcs) ||
                         !pco_ref_is_scalar(*psrc) ||
                         (pco_instr_has_rpt(scan) && pco_instr_get_rpt(scan) > 1) ||
                         (pco_instr_has_exec_cnd(scan) &&
                          pco_instr_get_exec_cnd(scan) != PCO_EXEC_CND_E1_ZX) ||
                         (pco_instr_has_olchk(scan) && pco_instr_get_olchk(scan))) {
                        mu_ok = false;
                        break;
                     }
                  }
               }
               if (!mu_ok)
                  break;
               if (reads_id)
                  last_use = scan;
            }
            if (!mu_ok || !last_use || seen != use_count[id])
               continue;

            bool clobbered = false;
            for (struct list_head *n = move->link.next;
                 n != &move->parent_block->instrs;
                 n = n->next) {
               pco_instr *scan = list_entry(n, pco_instr, link);
               if (scan == last_use)
                  break;
               if (!pco_instr_has_default_exec(scan)) {
                  clobbered = true;
                  break;
               }
               pco_foreach_instr_dest_vreg (pdest, scan) {
                  if (pco_vreg_spans_overlap(move->src[0], *pdest)) {
                     clobbered = true;
                     break;
                  }
               }
               if (clobbered)
                  break;
            }
            if (clobbered)
               continue;

            for (struct list_head *n = move->link.next;
                 n != &move->parent_block->instrs;
                 n = n->next) {
               pco_instr *scan = list_entry(n, pco_instr, link);
               pco_foreach_instr_src_ssa (psrc, scan) {
                  if (psrc->val == id) {
                     psrc->type = move->src[0].type;
                     psrc->reg_class = move->src[0].reg_class;
                     psrc->val = move->src[0].val;
                  }
               }
               if (scan == last_use)
                  break;
            }
            pco_instr_delete(move);
            progress = true;
            continue;
         }
         if (use_count[id] != 1U || !single_use[id].instr)
            continue;

         pco_instr *use = single_use[id].instr;
         pco_ref *psrc = single_use[id].psrc;
         bool same_block = (use->parent_block == move->parent_block);
         bool to_if_prologue = false;
         if (!same_block &&
             use->op == PCO_OP_BCMP &&
             use->parent_block->cf_node.flag == PCO_CF_NODE_FLAG_PROLOGUE &&
             use->parent_block->cf_node.parent &&
             use->parent_block->cf_node.parent->type == PCO_CF_NODE_TYPE_IF &&
             use == pco_first_instr(use->parent_block)) {
            pco_cf_node *if_node = use->parent_block->cf_node.parent;
            struct list_head *head = pco_parent_cf_node_head(if_node);
            if (if_node->link.prev != head) {
               pco_cf_node *prev =
                  list_entry(if_node->link.prev, pco_cf_node, link);
               to_if_prologue = (prev == &move->parent_block->cf_node);
            }
         }
         if ((!same_block && !to_if_prologue) ||
             use->op == PCO_OP_COMP ||
             !list_is_empty(&use->phi_srcs) ||
             !pco_ref_is_scalar(*psrc) ||
             (pco_instr_has_rpt(use) && pco_instr_get_rpt(use) > 1) ||
             (pco_instr_has_exec_cnd(use) &&
              pco_instr_get_exec_cnd(use) != PCO_EXEC_CND_E1_ZX) ||
             (pco_instr_has_olchk(use) && pco_instr_get_olchk(use)))
            continue;

         bool clobbered = false;
         for (struct list_head *n = move->link.next;
              n != &move->parent_block->instrs;
              n = n->next) {
            pco_instr *scan = list_entry(n, pco_instr, link);
            if (same_block && scan == use)
               break;
            if (!pco_instr_has_default_exec(scan)) {
               clobbered = true;
               break;
            }
            pco_foreach_instr_dest_vreg (pdest, scan) {
               if (pco_vreg_spans_overlap(move->src[0], *pdest)) {
                  clobbered = true;
                  break;
               }
            }
            if (clobbered)
               break;
         }
         if (clobbered)
            continue;

         psrc->type = move->src[0].type;
         psrc->reg_class = move->src[0].reg_class;
         psrc->val = move->src[0].val;
         pco_instr_delete(move);
         progress = true;
      }

      /* Fold store_reg copies (mbyp $vreg, %ssa) directly into producer dests. */
      pco_foreach_instr_in_func_safe (store, func) {
         if (store->op != PCO_OP_MBYP || !pco_ref_is_vreg(store->dest[0]) ||
             !pco_ref_is_ssa(store->src[0]) ||
             !pco_ref_is_scalar(store->dest[0]) ||
             !pco_ref_is_scalar(store->src[0]) ||
             pco_ref_get_bits(store->dest[0]) != pco_ref_get_bits(store->src[0]) ||
             pco_ref_has_mods_set(store->src[0]) ||
             pco_instr_get_rpt(store) != 1 || pco_instr_get_olchk(store) ||
             pco_instr_get_atom(store) || pco_instr_get_end(store) ||
             pco_instr_get_exec_cnd(store) != PCO_EXEC_CND_E1_ZX)
            continue;

         unsigned id = store->src[0].val;
         if (use_count[id] != 1U)
            continue;

         pco_instr *prod = ssa_def[id];
         if (!prod || prod->parent_block != store->parent_block ||
             prod->num_dests != 1U ||
             !pco_refs_are_equal(prod->dest[0], store->src[0], true) ||
             pco_ref_has_mods_set(prod->dest[0]) ||
             !list_is_empty(&prod->phi_srcs) ||
             !volcanic_op_allows_direct_vreg_dest(prod->op) ||
             (pco_instr_has_rpt(prod) && pco_instr_get_rpt(prod) > 1) ||
             (pco_instr_has_exec_cnd(prod) &&
              pco_instr_get_exec_cnd(prod) != PCO_EXEC_CND_E1_ZX) ||
             (pco_instr_has_olchk(prod) && pco_instr_get_olchk(prod)) ||
             (pco_instr_has_atom(prod) && pco_instr_get_atom(prod)) ||
             (pco_instr_has_end(prod) && pco_instr_get_end(prod)))
            continue;

         bool conflict = false;
         for (pco_instr *scan = pco_next_instr(prod);
              scan && scan != store;
              scan = pco_next_instr(scan)) {
            if (!pco_instr_has_default_exec(scan)) {
               conflict = true;
               break;
            }
            pco_foreach_instr_dest_vreg (pdest, scan) {
               if (pco_vreg_spans_overlap(*pdest, store->dest[0])) {
                  conflict = true;
                  break;
               }
            }
            if (conflict)
               break;
            pco_foreach_instr_src_vreg (psrc, scan) {
               if (pco_vreg_spans_overlap(*psrc, store->dest[0])) {
                  conflict = true;
                  break;
               }
            }
            if (conflict)
               break;
         }
         if (conflict)
            continue;

         prod->dest[0] = store->dest[0];
         pco_instr_delete(store);
         progress = true;
      }

      ralloc_free(use_count);
   }

   return progress;
}

bool pco_opt(pco_shader *shader)
{
   bool progress = false;
   struct pco_opt_ctx ctx = { .mem_ctx = ralloc_context(NULL) };
   const bool volcanic =
      shader->ctx->dev_info &&
      shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;

   PCO_PASS(progress, shader, pco_opt_prep_mods, &ctx);
   PCO_PASS(progress, shader, pco_opt_back_prop);
   if (volcanic) {
      for (unsigned iter = 0U; iter < 4U; iter++) {
         bool fwd_progress = false;
         PCO_PASS(fwd_progress, shader, pco_opt_fwd_prop);
         progress |= fwd_progress;
         if (!fwd_progress)
            break;
      }
   } else {
      PCO_PASS(progress, shader, pco_opt_fwd_prop);
   }
   /* TODO: Track whether there are any comp instructions referencing hw
    * registers resulting from the previous passes, and only run
    * pco_opt_prop_hw_comps if this is the case.
    */

   PCO_PASS(progress, shader, pco_opt_prop_hw_comps);

   PCO_PASS(progress, shader, pco_opt_lower_mods, &ctx);
   if (volcanic) {
      bool vreg_progress = false;
      PCO_PASS(vreg_progress, shader, pco_opt_vreg_mbyps);
      if (vreg_progress) {
         progress = true;
         PCO_PASS(progress, shader, pco_opt_back_prop);
         PCO_PASS(progress, shader, pco_opt_fwd_prop);
      }
   }
   ralloc_free(ctx.mem_ctx);
   return progress;
}

/**
 * \brief Checks whether an instruction has side-effects.
 *
 * \param[in] instr Instruction to check.
 * \return True if the instruction has side-effects.
 */
static inline bool instr_has_side_effects(pco_instr *instr)
{
   /* Atomic instructions. */
   if (pco_instr_has_atom(instr) && pco_instr_get_atom(instr))
      return true;

   switch (instr->op) {
   case PCO_OP_ATOMIC:
   case PCO_OP_ATOMIC_LOCAL:
   case PCO_OP_FDSX:
   case PCO_OP_FDSY:

   /* TODO: we don't really want to mark this as having side-effects, but
    * idfwdf does smp without using the results.
    */
   case PCO_OP_SMP:
   case PCO_OP_SMP_WRT:
   case PCO_OP_SMP_WRT_DYNIDX:

   case PCO_OP_IADD32_ATOMIC:
   case PCO_OP_XCHG_ATOMIC:
   case PCO_OP_CMPXCHG_ATOMIC:
   case PCO_OP_MIN_ATOMIC:
   case PCO_OP_MAX_ATOMIC:
   case PCO_OP_LOGICAL_ATOMIC:

   case PCO_OP_OP_ATOMIC_OFFSET:

   case PCO_OP_FLUSH_DMA:

      return true;

   default:
      break;
   }

   /* TODO:
    * - gradient
    * - conditional
    * - sample writes (+ set the destination pointer to point to the write data)
    * - others
    */
   return false;
}

/**
 * \brief Performs DCE.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_dce(pco_shader *shader)
{
   bool progress = false;
   BITSET_WORD *ssa_used;
   BITSET_WORD *vreg_used;

   pco_foreach_func_in_shader (func, shader) {
      ssa_used = rzalloc_array_size(NULL,
                                    sizeof(*ssa_used),
                                    BITSET_WORDS(func->next_ssa));

      vreg_used = rzalloc_array_size(NULL,
                                     sizeof(*vreg_used),
                                     BITSET_WORDS(func->next_vreg));

      /* Collect used SSA/vreg sources. */
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_vreg_ssa (psrc, instr) {
            if (pco_ref_is_ssa(*psrc))
               BITSET_SET(ssa_used, psrc->val);
            else
               BITSET_SET(vreg_used, psrc->val);
         }
      }

      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            BITSET_SET(ssa_used, pif->cond.val);
         else
            BITSET_SET(vreg_used, pif->cond.val);
      }

      /* Remove instructions with unused SSA/vreg destinations (if they also
       * have no side-effects).
       */
      pco_foreach_instr_in_func_safe (instr, func) {
         bool has_dce_dests = false;
         bool dests_used = false;

         pco_foreach_instr_dest_vreg_ssa (pdest, instr) {
            has_dce_dests = true;
            if (pco_ref_is_ssa(*pdest))
               dests_used |= BITSET_TEST(ssa_used, pdest->val);
            else
               dests_used |= BITSET_TEST(vreg_used, pdest->val);
         }

         if (has_dce_dests && !dests_used && !instr_has_side_effects(instr)) {
            pco_instr_delete(instr);
            progress = true;
         } else if (instr->op == PCO_OP_UADD_CARRY) {
            pco_foreach_instr_dest_vreg_ssa (pdest, instr) {
               bool used = pco_ref_is_ssa(*pdest)
                              ? BITSET_TEST(ssa_used, pdest->val)
                              : BITSET_TEST(vreg_used, pdest->val);
               if (!used) {
                  *pdest = pco_ref_null();
                  progress = true;
               }
            }
         }
      }

      ralloc_free(vreg_used);
      ralloc_free(ssa_used);
   }

   return progress;
}

/**
 * \brief Shrinks vectors with unused trailing components (including vectors
 *        containing collated multi-channel sources such as texture coordinates).
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
struct shrink_vec_use {
   unsigned chans_used;
   unsigned min_use_chans;
   bool any_use;
   bool has_comp_use;
   bool has_mod_use;
};

bool pco_shrink_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      if (!func->next_ssa)
         continue;

      struct shrink_vec_use *uses =
         rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      pco_ref *fwd_repl =
         rzalloc_array_size(uses, sizeof(*fwd_repl), func->next_ssa);
      BITSET_WORD *is_fwd = rzalloc_array_size(uses,
                                               sizeof(*is_fwd),
                                               BITSET_WORDS(func->next_ssa));
      bool any_fwd = false;

      /* Single forward pass records uses of each SSA after its def. */
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_COMP) {
            pco_ref src = instr->src[0];
            if (!pco_ref_is_ssa(src))
               continue;

            unsigned offset = pco_ref_get_imm(instr->src[1]);
            struct shrink_vec_use *u = &uses[src.val];
            if (!u->any_use)
               u->min_use_chans = ~0U;
            u->any_use = true;
            u->has_comp_use = true;
            u->chans_used = MAX2(u->chans_used, offset);
            continue;
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            unsigned src_chans = pco_ref_get_chans(*psrc);
            struct shrink_vec_use *u = &uses[psrc->val];
            if (!u->any_use)
               u->min_use_chans = ~0U;
            u->any_use = true;
            u->has_mod_use |= pco_ref_has_mods_set(*psrc);
            u->min_use_chans = MIN2(u->min_use_chans, src_chans);
            u->chans_used = MAX2(u->chans_used, src_chans - 1);
         }
      }

      pco_foreach_instr_in_func_safe (vec, func) {
         if (any_fwd) {
            pco_foreach_instr_src_ssa (psrc, vec) {
               unsigned v = psrc->val;
               if (BITSET_TEST(is_fwd, v)) {
                  pco_ref r = fwd_repl[v];
                  while (pco_ref_is_ssa(r) && BITSET_TEST(is_fwd, r.val))
                     r = fwd_repl[r.val];
                  *psrc = r;
               }
            }
         }

         if (vec->op != PCO_OP_VEC)
            continue;

         pco_ref *pdest = &vec->dest[0];
         unsigned chans = pco_ref_get_chans(*pdest);
         struct shrink_vec_use *u = &uses[pdest->val];

         if (!u->any_use)
            continue;

         unsigned chans_used = u->chans_used + 1U;
         assert(chans_used <= chans);

         /* Find the exact source prefix covering chans_used channels. */
         unsigned acc = 0;
         unsigned new_num_srcs = 0;
         while (new_num_srcs < vec->num_srcs && acc < chans_used) {
            acc += pco_ref_get_chans(vec->src[new_num_srcs]);
            ++new_num_srcs;
         }

         if (acc != chans_used)
            continue;

         /* Identity single-source vector: forward the source directly and drop
          * the redundant vec so RA never allocates or copies padding lanes.
          */
         if (new_num_srcs == 1 && !u->has_comp_use && !u->has_mod_use &&
             u->min_use_chans == chans_used &&
             pco_ref_is_ssa(vec->src[0]) &&
             !pco_ref_has_mods_set(vec->src[0]) &&
             pco_ref_get_bits(vec->src[0]) == pco_ref_get_bits(*pdest) &&
             pco_ref_get_chans(vec->src[0]) == chans_used) {
            pco_ref repl = vec->src[0];
            fwd_repl[pdest->val] = repl;
            BITSET_SET(is_fwd, pdest->val);
            any_fwd = true;
            pco_instr_delete(vec);
            progress = true;
            continue;
         }

         /* Whole vec used, skip. */
         if (chans_used == chans)
            continue;

         /* Update the vec. */
         vec->num_srcs = new_num_srcs;
         *pdest = pco_ref_chans(*pdest, chans_used);

         progress = true;
      }

      ralloc_free(uses);
   }

   return progress;
}

bool pco_opt_comp_only_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      if (!func->next_ssa)
         continue;

      BITSET_WORD *is_vec = rzalloc_array_size(NULL,
                                               sizeof(*is_vec),
                                               BITSET_WORDS(func->next_ssa));
      BITSET_WORD *used_by_noncomps =
         rzalloc_array_size(is_vec,
                            sizeof(*used_by_noncomps),
                            BITSET_WORDS(func->next_ssa));
      pco_instr **dead_vec_of =
         rzalloc_array_size(is_vec, sizeof(*dead_vec_of), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_VEC && pco_ref_is_ssa(instr->dest[0])) {
            BITSET_SET(is_vec, instr->dest[0].val);
            pco_foreach_instr_src_ssa (psrc, instr)
               BITSET_SET(used_by_noncomps, psrc->val);
            continue;
         }
         if (instr->op == PCO_OP_COMP)
            continue;

         pco_foreach_instr_src_ssa (psrc, instr)
            BITSET_SET(used_by_noncomps, psrc->val);
      }

      struct util_dynarray dead_vecs = UTIL_DYNARRAY_INIT;
      pco_foreach_instr_in_func (vec, func) {
         if (vec->op != PCO_OP_VEC)
            continue;

         pco_ref dest = vec->dest[0];
         if (BITSET_TEST(used_by_noncomps, dest.val))
            continue;

         /* Has collated vec, skip. */
         bool has_vector_src = false;
         for (unsigned u = 0; u < vec->num_srcs; ++u) {
            if (pco_ref_get_chans(vec->src[u]) != 1U) {
               has_vector_src = true;
               break;
            }
         }
         if (has_vector_src)
            continue;

         dead_vec_of[dest.val] = vec;
         util_dynarray_append(&dead_vecs, vec);
         progress = true;
      }

      if (progress) {
         BITSET_WORD *seen_vec = rzalloc_array_size(is_vec,
                                                    sizeof(*seen_vec),
                                                    BITSET_WORDS(func->next_ssa));
         pco_foreach_instr_in_func_safe (instr, func) {
            if (instr->op == PCO_OP_VEC && dead_vec_of[instr->dest[0].val]) {
               BITSET_SET(seen_vec, instr->dest[0].val);
               continue;
            }
            if (instr->op != PCO_OP_COMP || !pco_ref_is_ssa(instr->src[0]))
               continue;

            unsigned v = instr->src[0].val;
            if (!BITSET_TEST(seen_vec, v))
               continue;

            pco_instr *vec = dead_vec_of[v];
            if (!vec)
               continue;

            assert(pco_ref_is_ssa(instr->dest[0]));
            unsigned offset = pco_ref_get_imm(instr->src[1]);
            assert(offset < vec->num_srcs);

            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));
            pco_mov(&b, instr->dest[0], vec->src[offset]);

            pco_instr_delete(instr);
         }
      }

      util_dynarray_foreach (&dead_vecs, pco_instr *, dead_vec)
         pco_instr_delete(*dead_vec);

      util_dynarray_fini(&dead_vecs);
      ralloc_free(is_vec);
   }

   return progress;
}

/* Longest distance, in instructions, to keep a constant around for reuse. */
#define VOLCANIC_CONST_REUSE_DISTANCE 8U

/**
 * \brief Reuses a nearby copy of the same constant.
 *
 * Constants are rematerialized for every use to keep register pressure low.
 * Each one costs a LIMM and a move, so share it when the uses are close.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_volcanic_opt_reuse_consts(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_ref *repl = rzalloc_array(NULL, pco_ref, func->next_ssa);

      pco_foreach_block_in_func (block, func) {
         struct {
            pco_instr *movi;
            unsigned pos;
         } recent[VOLCANIC_CONST_REUSE_DISTANCE] = { 0 };
         unsigned pos = 0, count = 0;

         pco_foreach_instr_in_block_safe (instr, block) {
            ++pos;

            /* A constant held across a sample gets in the way of batching it
             * with its neighbours.
             */
            if (instr->op == PCO_OP_SMP) {
               memset(recent, 0, sizeof(recent));
               continue;
            }

            if (instr->op != PCO_OP_MOVI32 || !pco_ref_is_ssa(instr->dest[0]) ||
                !pco_ref_is_scalar(instr->dest[0]) ||
                !pco_instr_has_default_exec(instr) ||
                (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)))
               continue;

            uint32_t imm = pco_ref_get_imm(instr->src[0]);
            pco_instr *same = NULL;
            for (unsigned i = 0; i < ARRAY_SIZE(recent) && !same; ++i) {
               if (recent[i].movi &&
                   pos - recent[i].pos <= VOLCANIC_CONST_REUSE_DISTANCE &&
                   pco_ref_get_imm(recent[i].movi->src[0]) == imm)
                  same = recent[i].movi;
            }

            if (same) {
               repl[instr->dest[0].val] = same->dest[0];
               pco_instr_delete(instr);
               progress = true;
               continue;
            }

            recent[count].movi = instr;
            recent[count].pos = pos;
            count = (count + 1) % ARRAY_SIZE(recent);
         }
      }

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (pco_ref_is_ssa(repl[psrc->val]))
               psrc->val = repl[psrc->val].val;
         }
      }
      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond) && pco_ref_is_ssa(repl[pif->cond.val]))
            pif->cond.val = repl[pif->cond.val].val;
      }

      ralloc_free(repl);
   }

   return progress;
}

struct s8888_group {
   pco_instr *first;
   pco_instr *cast[4];
   pco_ref packed;
   unsigned mask;
};

static bool is_plain_scalar_ssa32(pco_ref ref)
{
   return pco_ref_is_ssa(ref) && pco_ref_get_bits(ref) == 32 &&
          pco_ref_get_chans(ref) == 1 &&
          pco_refs_are_equal(ref, pco_ref_reset_mods(ref), true);
}

/* Collect conversions within one block so the unpack runs in the same
 * execution mask as every scalar conversion. COMP keeps the original SSA
 * definitions and aliases the lanes in RA without emitting copies.
 */
bool pco_volcanic_opt_s8888(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      unsigned num_ssa = func->next_ssa;
      pco_instr **defs = rzalloc_array(NULL, pco_instr *, num_ssa);
      struct s8888_group *groups = rzalloc_array(NULL, struct s8888_group, num_ssa);
      struct util_dynarray pending;
      util_dynarray_init(&pending, NULL);

      pco_foreach_block_in_func (block, func) {
         pco_foreach_instr_in_block (instr, block) {
            if (instr->op == PCO_OP_SEXT_BYTE && pco_ref_is_ssa(instr->dest[0]))
               defs[instr->dest[0].val] = instr;

            if (instr->op != PCO_OP_UNPCK ||
                pco_instr_get_pck_fmt(instr) != PCO_PCK_FMT_S32 ||
                pco_instr_get_rpt(instr) != 1 || pco_instr_get_scale(instr) ||
                pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX ||
                pco_instr_get_end(instr) || pco_instr_get_atom(instr) ||
                !is_plain_scalar_ssa32(instr->src[0]) ||
                !is_plain_scalar_ssa32(instr->dest[0]))
               continue;

            pco_instr *sext = defs[instr->src[0].val];
            if (!sext || sext->op != PCO_OP_SEXT_BYTE || sext->parent_block != block ||
                pco_instr_get_exec_cnd(sext) != PCO_EXEC_CND_E1_ZX ||
                pco_instr_get_end(sext) || pco_instr_get_atom(sext) ||
                !is_plain_scalar_ssa32(sext->src[0]) || !pco_ref_is_imm(sext->src[1]))
               continue;

            unsigned lane = pco_ref_get_imm(sext->src[1]);
            if (lane >= 4)
               continue;

            pco_ref packed = sext->src[0];
            struct s8888_group *group = &groups[packed.val];
            if (!group->first) {
               group->first = instr;
               group->packed = packed;
               util_dynarray_append_typed(&pending, struct s8888_group *, group);
            }
            if (!group->cast[lane]) {
               group->cast[lane] = instr;
               group->mask |= 1U << lane;
            }
         }

         util_dynarray_foreach (&pending, struct s8888_group *, entry) {
            struct s8888_group *group = *entry;
            if (util_bitcount(group->mask) >= 3) {
               pco_builder b = pco_builder_create(func, pco_cursor_before_instr(group->first));
               pco_ref unpacked = pco_ref_new_ssa(func, 32, 4);
               pco_unpck(&b, unpacked, group->packed, .pck_fmt = PCO_PCK_FMT_S8888, .rpt = 4);

               for (unsigned lane = 0; lane < ARRAY_SIZE(group->cast); lane++) {
                  pco_instr *cast = group->cast[lane];
                  if (!cast)
                     continue;
                  b = pco_builder_create(func, pco_cursor_before_instr(cast));
                  pco_comp(&b, cast->dest[0], unpacked, pco_ref_imm8(lane));
                  pco_instr_delete(cast);
               }
               progress = true;
            }
            *group = (struct s8888_group){ 0 };
         }
         util_dynarray_clear(&pending);
      }

      util_dynarray_fini(&pending);
      ralloc_free(groups);
      ralloc_free(defs);
   }

   shader->data.volcanic.uses_s8888_unpck = progress;
   return progress;
}

static bool volcanic_ref_exact_eq(pco_ref a, pco_ref b)
{
   return a.val == b.val && a.type == b.type && a.chans == b.chans &&
          a.bits == b.bits && a.elem == b.elem && a.dtype == b.dtype &&
          a.neg == b.neg && a.abs == b.abs && a.flr == b.flr &&
          a.oneminus == b.oneminus && a.clamp == b.clamp &&
          a.reg_class == b.reg_class;
}

static bool volcanic_vecs_exact_eq(const pco_instr *a, const pco_instr *b)
{
   if (a->op != PCO_OP_VEC || b->op != PCO_OP_VEC ||
       a->num_dests != 1 || b->num_dests != 1 ||
       a->num_srcs != b->num_srcs ||
       !pco_ref_is_ssa(a->dest[0]) || !pco_ref_is_ssa(b->dest[0]) ||
       !pco_instr_has_default_exec(a) || !pco_instr_has_default_exec(b))
      return false;
   if (a->dest[0].chans != b->dest[0].chans ||
       a->dest[0].bits != b->dest[0].bits ||
       a->dest[0].dtype != b->dest[0].dtype ||
       a->dest[0].elem != b->dest[0].elem)
      return false;
   for (unsigned i = 0; i < a->num_srcs; i++) {
      if (!volcanic_ref_exact_eq(a->src[i], b->src[i]))
         return false;
   }
   return true;
}

static unsigned volcanic_block_loop_depth(const pco_block *blk)
{
   unsigned depth = 0;
   for (const pco_cf_node *n = blk->cf_node.parent; n; n = n->parent) {
      if (n->type == PCO_CF_NODE_TYPE_LOOP)
         depth++;
   }
   return depth;
}

/**
 * \brief Sinks pure scalar splat PCO_OP_VEC ops into each cross-block user.
 *
 * Formatless image-store dispatch trees commonly construct vec4(x, x, x, x)
 * before branching across per-format leaves, keeping 4 contiguous temps live
 * across all branches for each splat instead of the single scalar source.
 * Cloning each splat right before its first use in every non-defining block
 * lets pco_shrink_vecs() and pco_opt_comp_only_vecs() trim narrower branches
 * and cuts peak temp pressure across the whole dispatch tree without sinking
 * into deeper loops.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_volcanic_opt_sink_splat_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      const unsigned orig_next_ssa = func->next_ssa;
      if (!orig_next_ssa)
         continue;

      struct splat_info {
         pco_instr *def;
         unsigned def_depth;
         unsigned other_uses;
         bool used_in_def;
         bool blocked;
         bool sink;
         pco_block *last_blk;
         pco_ref last_repl;
      };

      struct splat_info *info =
         rzalloc_array_size(NULL, sizeof(*info), orig_next_ssa);
      bool any_splat = false;

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_VEC && instr->num_dests == 1 &&
             instr->num_srcs >= 2 &&
             pco_ref_is_ssa(instr->dest[0]) &&
             instr->dest[0].val < orig_next_ssa &&
             pco_ref_get_chans(instr->dest[0]) == instr->num_srcs &&
             pco_instr_has_default_exec(instr) &&
             (!pco_instr_has_olchk(instr) || !pco_instr_get_olchk(instr)) &&
             (!pco_instr_has_end(instr) || !pco_instr_get_end(instr)) &&
             (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) <= 1)) {
            pco_ref s0 = instr->src[0];
            if ((pco_ref_is_ssa(s0) || pco_ref_is_imm(s0)) &&
                pco_ref_get_chans(s0) == 1 &&
                !pco_ref_has_mods_set(s0) &&
                pco_ref_get_bits(s0) == pco_ref_get_bits(instr->dest[0])) {
               bool is_splat = true;
               for (unsigned i = 1; i < instr->num_srcs; i++) {
                  if (!volcanic_ref_exact_eq(s0, instr->src[i])) {
                     is_splat = false;
                     break;
                  }
               }
               if (is_splat) {
                  unsigned v = instr->dest[0].val;
                  info[v].def = instr;
                  info[v].def_depth =
                     volcanic_block_loop_depth(instr->parent_block);
                  any_splat = true;
               }
            }
         }
      }

      if (!any_splat) {
         ralloc_free(info);
         continue;
      }

      bool any_comp = false;
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_COMP && instr->num_dests == 1 &&
             pco_ref_is_ssa(instr->dest[0]) &&
             pco_ref_is_ssa(instr->src[0]) &&
             instr->src[0].val < orig_next_ssa &&
             info[instr->src[0].val].def &&
             !pco_ref_has_mods_set(instr->src[0]) &&
             pco_instr_has_default_exec(instr) &&
             (!pco_instr_has_olchk(instr) || !pco_instr_get_olchk(instr)) &&
             (!pco_instr_has_end(instr) || !pco_instr_get_end(instr))) {
            any_comp = true;
            continue;
         }

         unsigned cur_depth = volcanic_block_loop_depth(instr->parent_block);
         pco_foreach_instr_src_ssa (psrc, instr) {
            unsigned v = psrc->val;
            if (v >= orig_next_ssa || !info[v].def)
               continue;
            if (instr->parent_block == info[v].def->parent_block) {
               info[v].used_in_def = true;
            } else if (cur_depth > info[v].def_depth) {
               info[v].blocked = true;
            } else {
               info[v].other_uses++;
            }
         }
      }

      bool any_sink = false;
      for (unsigned v = 0; v < orig_next_ssa; v++) {
         if (info[v].def && !info[v].blocked && info[v].other_uses > 0) {
            info[v].sink = true;
            any_sink = true;
         }
      }

      if (!any_sink && !any_comp) {
         ralloc_free(info);
         continue;
      }

      pco_foreach_instr_in_func_safe (instr, func) {
         if (any_comp && instr->op == PCO_OP_COMP && instr->num_dests == 1 &&
             pco_ref_is_ssa(instr->dest[0]) &&
             pco_ref_is_ssa(instr->src[0]) &&
             instr->src[0].val < orig_next_ssa &&
             info[instr->src[0].val].def &&
             !pco_ref_has_mods_set(instr->src[0]) &&
             pco_instr_has_default_exec(instr) &&
             (!pco_instr_has_olchk(instr) || !pco_instr_get_olchk(instr)) &&
             (!pco_instr_has_end(instr) || !pco_instr_get_end(instr))) {
            unsigned v = instr->src[0].val;
            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));
            pco_mov(&b, instr->dest[0], info[v].def->src[0]);
            pco_instr_delete(instr);
            progress = true;
            continue;
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            unsigned v = psrc->val;
            if (v >= orig_next_ssa || !info[v].sink)
               continue;
            if (instr->parent_block == info[v].def->parent_block)
               continue;

            if (info[v].last_blk != instr->parent_block) {
               pco_ref clone_dest = info[v].def->dest[0];
               clone_dest.val = func->next_ssa++;
               pco_builder b =
                  pco_builder_create(func, pco_cursor_before_instr(instr));
               pco_vec(&b, clone_dest, info[v].def->num_srcs, info[v].def->src);
               info[v].last_blk = instr->parent_block;
               info[v].last_repl = clone_dest;
            }

            psrc->val = info[v].last_repl.val;
            progress = true;
         }
      }

      for (unsigned v = 0; v < orig_next_ssa; v++) {
         if (info[v].sink && !info[v].used_in_def)
            pco_instr_delete(info[v].def);
      }

      ralloc_free(info);
   }

   return progress;
}

/**
 * \brief Narrows Volcanic PCO_OP_PCK_PROG dests when only channel 0 is read.
 *
 * Volcanic emits PCO_OP_PCK_PROG into a single 32-bit destination register in
 * all valid/dynamic format paths (and copies MIN2(src_chans, dst_chans) for
 * INVALID). Narrowing dest to 1 channel when every user is comp offset 0
 * stops RA from allocating 1-3 dead contiguous registers per pack (e.g.
 * r35..38 for U8888 when only r35 is read).
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_volcanic_opt_narrow_pck_prog(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      if (!func->next_ssa)
         continue;

      struct pck_info {
         pco_instr *def;
         unsigned comp0_uses;
         bool non_comp0_use;
      };

      struct pck_info *info =
         rzalloc_array_size(NULL, sizeof(*info), func->next_ssa);
      bool any = false;

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_PCK_PROG && instr->num_dests == 1 &&
             pco_ref_is_ssa(instr->dest[0]) &&
             instr->dest[0].val < func->next_ssa &&
             pco_ref_get_chans(instr->dest[0]) > 1 &&
             pco_instr_has_default_exec(instr) &&
             (!pco_instr_has_end(instr) || !pco_instr_get_end(instr))) {
            info[instr->dest[0].val].def = instr;
            any = true;
         }
      }

      if (!any) {
         ralloc_free(info);
         continue;
      }

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_COMP && instr->num_dests == 1 &&
             pco_ref_is_ssa(instr->dest[0]) &&
             pco_ref_is_ssa(instr->src[0]) &&
             instr->src[0].val < func->next_ssa &&
             info[instr->src[0].val].def &&
             !pco_ref_has_mods_set(instr->src[0]) &&
             pco_ref_is_imm(instr->src[1]) &&
             pco_ref_get_imm(instr->src[1]) == 0 &&
             pco_instr_has_default_exec(instr) &&
             (!pco_instr_has_olchk(instr) || !pco_instr_get_olchk(instr)) &&
             (!pco_instr_has_end(instr) || !pco_instr_get_end(instr))) {
            info[instr->src[0].val].comp0_uses++;
            continue;
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            if (psrc->val < func->next_ssa && info[psrc->val].def)
               info[psrc->val].non_comp0_use = true;
         }
      }

      bool any_narrow = false;
      for (unsigned v = 0; v < func->next_ssa; v++) {
         if (info[v].def && !info[v].non_comp0_use && info[v].comp0_uses > 0) {
            pco_instr *def = info[v].def;
            def->dest[0] = pco_ref_chans(def->dest[0], 1U);
            if (pco_instr_has_rpt(def))
               pco_instr_set_rpt(def, 1U);
            any_narrow = true;
            progress = true;
         }
      }

      if (any_narrow) {
         pco_foreach_instr_in_func_safe (instr, func) {
            if (instr->op != PCO_OP_COMP || instr->num_dests != 1 ||
                !pco_ref_is_ssa(instr->dest[0]) ||
                !pco_ref_is_ssa(instr->src[0]) ||
                instr->src[0].val >= func->next_ssa ||
                pco_ref_has_mods_set(instr->src[0]) ||
                !pco_ref_is_imm(instr->src[1]) ||
                pco_ref_get_imm(instr->src[1]) != 0 ||
                !pco_instr_has_default_exec(instr) ||
                (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
                (pco_instr_has_end(instr) && pco_instr_get_end(instr)))
               continue;

            unsigned v = instr->src[0].val;
            if (!info[v].def || info[v].non_comp0_use || !info[v].comp0_uses)
               continue;

            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));
            pco_mov(&b, instr->dest[0], info[v].def->dest[0]);
            pco_instr_delete(instr);
         }
      }

      ralloc_free(info);
   }

   return progress;
}

/**
 * \brief Reuses an earlier identical SSA PCO_OP_VEC in the same basic block.
 *
 * Paired texture samples sharing coordinates and gradients emit separate
 * vector assemblies after padding is trimmed by pco_shrink_vecs. Sharing the
 * earlier vector eliminates redundant coordinate copies and prevents D0 SMP
 * batch breaks from clobbered copies.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_volcanic_opt_cse_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      bool func_progress = false;
      pco_ref *repl = rzalloc_array(NULL, pco_ref, func->next_ssa);

      pco_foreach_block_in_func (block, func) {
         pco_instr *recent[16] = { 0 };
         unsigned count = 0;

         pco_foreach_instr_in_block_safe (instr, block) {
            if (instr->op != PCO_OP_VEC || instr->num_dests != 1 ||
                !pco_ref_is_ssa(instr->dest[0]) ||
                instr->dest[0].chans < 2 ||
                !pco_instr_has_default_exec(instr) ||
                (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
                (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
                (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1))
               continue;

            bool all_ssa_or_imm = true;
            for (unsigned i = 0; i < instr->num_srcs; i++) {
               if (!pco_ref_is_ssa(instr->src[i]) &&
                   !pco_ref_is_imm(instr->src[i])) {
                  all_ssa_or_imm = false;
                  break;
               }
            }
            if (!all_ssa_or_imm)
               continue;

            pco_instr *same = NULL;
            for (unsigned i = 0; i < ARRAY_SIZE(recent); i++) {
               if (recent[i] && volcanic_vecs_exact_eq(recent[i], instr)) {
                  same = recent[i];
                  break;
               }
            }

            if (same) {
               repl[instr->dest[0].val] = same->dest[0];
               pco_instr_delete(instr);
               func_progress = true;
               continue;
            }

            recent[count] = instr;
            count = (count + 1) % ARRAY_SIZE(recent);
         }
      }

      if (func_progress) {
         pco_foreach_instr_in_func (instr, func) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               unsigned v = psrc->val;
               while (v < func->next_ssa && pco_ref_is_ssa(repl[v]))
                  v = repl[v].val;
               psrc->val = v;
            }
         }
         progress = true;
      }

      ralloc_free(repl);
   }

   return progress;
}

static bool volcanic_ref_is_pure_sh_rhs(pco_ref ref)
{
   return (pco_ref_is_reg(ref) &&
           pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SHARED) ||
          pco_ref_is_imm(ref);
}

static bool is_volcanic_cseable_sh_op(const pco_instr *instr)
{
   if (!instr || instr->num_dests != 1 ||
       !pco_ref_is_ssa(instr->dest[0]) ||
       !pco_ref_is_scalar(instr->dest[0]) ||
       instr->dest[0].bits != PCO_BITS_32 ||
       !pco_instr_has_default_exec(instr) ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1U) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)))
      return false;

   if (instr->op == PCO_OP_IADD32) {
      return instr->num_srcs >= 2 &&
             (instr->num_srcs < 3 || pco_ref_is_null(instr->src[2])) &&
             !pco_ref_has_mods_set(instr->src[0]) &&
             !pco_ref_has_mods_set(instr->src[1]) &&
             pco_ref_is_reg(instr->src[0]) &&
             pco_ref_get_reg_class(instr->src[0]) == PCO_REG_CLASS_SHARED &&
             volcanic_ref_is_pure_sh_rhs(instr->src[1]);
   }

   if (instr->op == PCO_OP_LOGICAL) {
      return is_simple_volcanic_logical(instr) &&
             pco_instr_get_logiop(instr) == PCO_LOGIOP_AND &&
             pco_ref_is_reg(instr->src[1]) &&
             pco_ref_get_reg_class(instr->src[1]) == PCO_REG_CLASS_SHARED &&
             volcanic_ref_is_pure_sh_rhs(instr->src[3]);
   }

   return false;
}

static bool volcanic_sh_ops_eq(const pco_instr *a, const pco_instr *b)
{
   if (a->op != b->op)
      return false;
   if (a->op == PCO_OP_IADD32) {
      if (pco_instr_get_s(a) != pco_instr_get_s(b))
         return false;
      return (volcanic_ref_exact_eq(a->src[0], b->src[0]) &&
              volcanic_ref_exact_eq(a->src[1], b->src[1])) ||
             (volcanic_ref_exact_eq(a->src[0], b->src[1]) &&
              volcanic_ref_exact_eq(a->src[1], b->src[0]));
   }
   return (volcanic_ref_exact_eq(a->src[1], b->src[1]) &&
           volcanic_ref_exact_eq(a->src[3], b->src[3])) ||
          (volcanic_ref_exact_eq(a->src[1], b->src[3]) &&
           volcanic_ref_exact_eq(a->src[3], b->src[1]));
}

/**
 * \brief Deduplicates identical pure shared-register iadd32 and logical.and
 *        operations within each basic block (e.g. repeated sampler base+offset
 *        adds and format-mask checks), eliminating redundant instructions and
 *        D0 register-clobber breaks on adjacent SMP fetches.
 */
bool pco_volcanic_opt_cse_sh_ops(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      if (!func->next_ssa)
         continue;

      bool func_progress = false;
      pco_ref *repl = rzalloc_array(NULL, pco_ref, func->next_ssa);

      pco_foreach_block_in_func (block, func) {
         pco_instr *seen[32] = { 0 };
         unsigned count = 0;
         unsigned next = 0;

         pco_foreach_instr_in_block_safe (instr, block) {
            bool writes_sh = false;
            pco_foreach_instr_dest (pdest, instr) {
               if (pco_ref_is_reg(*pdest) &&
                   pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_SHARED) {
                  writes_sh = true;
                  break;
               }
            }
            if (writes_sh) {
               memset(seen, 0, sizeof(seen));
               count = 0;
               next = 0;
               continue;
            }
            if (!is_volcanic_cseable_sh_op(instr))
               continue;

            pco_instr *same = NULL;
            for (unsigned i = 0; i < count; ++i) {
               if (seen[i] && volcanic_sh_ops_eq(seen[i], instr)) {
                  same = seen[i];
                  break;
               }
            }

            if (same) {
               repl[instr->dest[0].val] = same->dest[0];
               pco_instr_delete(instr);
               func_progress = true;
               continue;
            }

            seen[next] = instr;
            next = (next + 1U) % ARRAY_SIZE(seen);
            if (count < ARRAY_SIZE(seen))
               count++;
         }
      }

      if (func_progress) {
         pco_foreach_instr_in_func (instr, func) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               unsigned v = psrc->val;
               while (v < func->next_ssa && pco_ref_is_ssa(repl[v]))
                  v = repl[v].val;
               psrc->val = v;
            }
         }
         pco_foreach_vreg_ssa_if_in_func (pif, func) {
            if (pco_ref_is_ssa(pif->cond)) {
               unsigned v = pif->cond.val;
               while (v < func->next_ssa && pco_ref_is_ssa(repl[v]))
                  v = repl[v].val;
               pif->cond.val = v;
            }
         }
         progress = true;
      }

      ralloc_free(repl);
   }

   return progress;
}

/**
 * \brief Fuses single-use fflr(x) + fadd(x, -fflr(x)) into native Volcanic FFRC.
 *
 * Keeping multi-use fflr unfused preserves shared floor values and avoids
 * register-pressure and RA alignment churn in shaders that reuse fflr(x).
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_volcanic_opt_ffrc(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      if (!func->next_ssa)
         continue;

      unsigned *uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      pco_instr **fflr_defs =
         rzalloc_array_size(uses, sizeof(*fflr_defs), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (psrc->val < func->next_ssa)
               uses[psrc->val]++;
         }

         if (instr->op == PCO_OP_FFLR && instr->num_dests == 1 &&
             pco_ref_is_ssa(instr->dest[0]) &&
             instr->dest[0].val < func->next_ssa &&
             instr->dest[0].bits == PCO_BITS_32 &&
             pco_ref_get_chans(instr->dest[0]) == 1 &&
             instr->src[0].bits == PCO_BITS_32 &&
             pco_ref_get_chans(instr->src[0]) == 1 &&
             !pco_ref_is_imm(instr->src[0]) &&
             !pco_ref_has_mods_set(instr->src[0]) &&
             pco_instr_has_default_exec(instr) &&
             (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) <= 1) &&
             (!pco_instr_has_sat(instr) || !pco_instr_get_sat(instr)) &&
             (!pco_instr_has_end(instr) || !pco_instr_get_end(instr))) {
            fflr_defs[instr->dest[0].val] = instr;
         }
      }

      pco_foreach_block_in_func (block, func) {
         pco_foreach_instr_in_block_safe (instr, block) {
            if (instr->op != PCO_OP_FADD || instr->num_dests != 1 ||
                instr->num_srcs != 2 ||
                !pco_ref_is_ssa(instr->dest[0]) ||
                instr->dest[0].bits != PCO_BITS_32 ||
                pco_ref_get_chans(instr->dest[0]) != 1 ||
                !pco_instr_has_default_exec(instr) ||
                (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1) ||
                (pco_instr_has_sat(instr) && pco_instr_get_sat(instr)) ||
                (pco_instr_has_roundzero(instr) && pco_instr_get_roundzero(instr)) ||
                (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
                (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
                (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)))
               continue;

            int flr_idx = -1;
            for (unsigned i = 0; i < 2; i++) {
               pco_ref s_flr = instr->src[i];
               pco_ref s_x = instr->src[1 - i];
               if (!pco_ref_is_ssa(s_flr) || s_flr.val >= func->next_ssa)
                  continue;
               if (!s_flr.neg || s_flr.abs || s_flr.flr ||
                   s_flr.oneminus || s_flr.clamp)
                  continue;
               if (uses[s_flr.val] != 1U)
                  continue;
               pco_instr *fdef = fflr_defs[s_flr.val];
               if (!fdef || fdef->parent_block != block)
                  continue;
               if (!volcanic_ref_exact_eq(s_x, fdef->src[0]))
                  continue;
               flr_idx = (int)i;
               break;
            }

            if (flr_idx < 0)
               continue;

            pco_ref x_ref = instr->src[1 - flr_idx];
            pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
            pco_ffrc(&b, instr->dest[0], x_ref);
            fflr_defs[instr->src[flr_idx].val] = NULL;
            pco_instr_delete(instr);
            /* pco_dce removes the now-dead single-use fflr safely. */
            progress = true;
         }
      }

      ralloc_free(uses);
   }

   return progress;
}
