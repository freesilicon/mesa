/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_alu.c
 *
 * \brief PCO NIR per-ALU instruction pass.
 */
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builder_opcodes.h"
#include "compiler/nir/nir_opcodes.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "nir_defines.h"
#include "pco_internal.h"

static bool lc_is_normal_or_inf_nonzero(const nir_load_const_instr *lc,
                                        unsigned comp, unsigned bits,
                                        int *sign_out)
{
   switch (bits) {
   case 16: {
      uint16_t u = lc->value[comp].u16;
      uint16_t exp = (u >> 10) & 0x1fU;
      uint16_t man = u & 0x3ffU;
      if (exp == 0U || (exp == 0x1fU && man != 0U))
         return false;
      if (sign_out)
         *sign_out = (int)((u >> 15) & 1U);
      return true;
   }
   case 32: {
      uint32_t u = lc->value[comp].u32;
      uint32_t exp = (u >> 23) & 0xffU;
      uint32_t man = u & 0x7fffffU;
      if (exp == 0U || (exp == 0xffU && man != 0U))
         return false;
      if (sign_out)
         *sign_out = (int)((u >> 31) & 1U);
      return true;
   }
   case 64: {
      uint64_t u = lc->value[comp].u64;
      uint64_t exp = (u >> 52) & 0x7ffULL;
      uint64_t man = u & ((1ULL << 52) - 1ULL);
      if (exp == 0ULL || (exp == 0x7ffULL && man != 0ULL))
         return false;
      if (sign_out)
         *sign_out = (int)((u >> 63) & 1ULL);
      return true;
   }
   default:
      return false;
   }
}

static bool lc_is_signed_normal_or_inf(const nir_def *def, unsigned comp,
                                       int want_sign)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_load_const)
      return false;
   int s = -1;
   return lc_is_normal_or_inf_nonzero(nir_instr_as_load_const(instr), comp,
                                      def->bit_size, &s) && s == want_sign;
}

static bool lc_is_signed_non_nan(const nir_load_const_instr *lc,
                                 unsigned comp, unsigned bits, int want_sign)
{
   switch (bits) {
   case 16: {
      uint16_t u = lc->value[comp].u16;
      uint16_t exp = (u >> 10) & 0x1fU;
      uint16_t man = u & 0x3ffU;
      if (exp == 0x1fU && man != 0U)
         return false;
      return (int)((u >> 15) & 1U) == want_sign;
   }
   case 32: {
      uint32_t u = lc->value[comp].u32;
      uint32_t exp = (u >> 23) & 0xffU;
      uint32_t man = u & 0x7fffffU;
      if (exp == 0xffU && man != 0U)
         return false;
      return (int)((u >> 31) & 1U) == want_sign;
   }
   case 64: {
      uint64_t u = lc->value[comp].u64;
      uint64_t exp = (u >> 52) & 0x7ffULL;
      uint64_t man = u & ((1ULL << 52) - 1ULL);
      if (exp == 0x7ffULL && man != 0ULL)
         return false;
      return (int)((u >> 63) & 1ULL) == want_sign;
   }
   default:
      return false;
   }
}

static bool fval_is_nonpos(const nir_def *def, unsigned comp, unsigned depth);

static bool fval_is_nonneg(const nir_def *def, unsigned comp, unsigned depth)
{
   if (depth > 4U)
      return false;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const)
      return lc_is_signed_non_nan(nir_instr_as_load_const(instr), comp,
                                  def->bit_size, 0);

   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_fabs:
   case nir_op_fexp2:
   case nir_op_fsat:
   case nir_op_u2f16:
   case nir_op_u2f32:
   case nir_op_u2f64:
   case nir_op_b2f16:
   case nir_op_b2f32:
   case nir_op_b2f64:
      return true;
   case nir_op_fneg:
      return fval_is_nonpos(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                            depth + 1U);
   case nir_op_fmul:
      return alu->src[0].src.ssa == alu->src[1].src.ssa &&
             alu->src[0].swizzle[comp] == alu->src[1].swizzle[comp];
   case nir_op_fmax:
      return fval_is_nonneg(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                            depth + 1U) ||
             fval_is_nonneg(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                            depth + 1U);
   case nir_op_fadd:
   case nir_op_fmin:
      return fval_is_nonneg(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                            depth + 1U) &&
             fval_is_nonneg(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                            depth + 1U);
   case nir_op_bcsel:
      return fval_is_nonneg(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                            depth + 1U) &&
             fval_is_nonneg(alu->src[2].src.ssa, alu->src[2].swizzle[comp],
                            depth + 1U);
   default:
      return false;
   }
}

static bool fval_is_nonpos(const nir_def *def, unsigned comp, unsigned depth)
{
   if (depth > 4U)
      return false;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const)
      return lc_is_signed_non_nan(nir_instr_as_load_const(instr), comp,
                                  def->bit_size, 1);

   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_fneg:
      return fval_is_nonneg(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                            depth + 1U);
   case nir_op_fmin:
      return fval_is_nonpos(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                            depth + 1U) ||
             fval_is_nonpos(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                            depth + 1U);
   case nir_op_fadd:
   case nir_op_fmax:
      return fval_is_nonpos(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                            depth + 1U) &&
             fval_is_nonpos(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                            depth + 1U);
   case nir_op_bcsel:
      return fval_is_nonpos(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                            depth + 1U) &&
             fval_is_nonpos(alu->src[2].src.ssa, alu->src[2].swizzle[comp],
                            depth + 1U);
   default:
      return false;
   }
}

bool pco_nir_fval_cannot_be_neg_zero(const nir_def *def, unsigned comp,
                                     unsigned depth)
{
   if (depth > 4U)
      return false;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      switch (def->bit_size) {
      case 16:
         return (lc->value[comp].u16 & 0x8000U) == 0U;
      case 32:
         return (lc->value[comp].u32 & 0x80000000U) == 0U;
      case 64:
         return (lc->value[comp].u64 & (1ULL << 63)) == 0ULL;
      default:
         return false;
      }
   }

   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_fabs:
   case nir_op_fexp2:
   case nir_op_fsat:
   case nir_op_u2f16:
   case nir_op_u2f32:
   case nir_op_u2f64:
   case nir_op_i2f16:
   case nir_op_i2f32:
   case nir_op_i2f64:
   case nir_op_b2f16:
   case nir_op_b2f32:
   case nir_op_b2f64:
      return true;
   case nir_op_fneg:
      return pco_nir_fval_cannot_be_pos_zero(alu->src[0].src.ssa,
                                             alu->src[0].swizzle[comp],
                                             depth + 1U);
   case nir_op_fmul:
      return alu->src[0].src.ssa == alu->src[1].src.ssa &&
             alu->src[0].swizzle[comp] == alu->src[1].swizzle[comp];
   case nir_op_fmax:
      if (lc_is_signed_normal_or_inf(alu->src[0].src.ssa,
                                     alu->src[0].swizzle[comp], 0) ||
          lc_is_signed_normal_or_inf(alu->src[1].src.ssa,
                                     alu->src[1].swizzle[comp], 0))
         return true;
      return pco_nir_fval_cannot_be_neg_zero(alu->src[0].src.ssa,
                                             alu->src[0].swizzle[comp],
                                             depth + 1U) &&
             pco_nir_fval_cannot_be_neg_zero(alu->src[1].src.ssa,
                                             alu->src[1].swizzle[comp],
                                             depth + 1U);
   case nir_op_fadd:
      return fval_is_nonneg(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                            depth + 1U) &&
             fval_is_nonneg(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                            depth + 1U);
   case nir_op_fmin:
      return pco_nir_fval_cannot_be_neg_zero(alu->src[0].src.ssa,
                                             alu->src[0].swizzle[comp],
                                             depth + 1U) &&
             pco_nir_fval_cannot_be_neg_zero(alu->src[1].src.ssa,
                                             alu->src[1].swizzle[comp],
                                             depth + 1U);
   case nir_op_bcsel:
      return pco_nir_fval_cannot_be_neg_zero(alu->src[1].src.ssa,
                                             alu->src[1].swizzle[comp],
                                             depth + 1U) &&
             pco_nir_fval_cannot_be_neg_zero(alu->src[2].src.ssa,
                                             alu->src[2].swizzle[comp],
                                             depth + 1U);
   default:
      return false;
   }
}

bool pco_nir_fval_cannot_be_pos_zero(const nir_def *def, unsigned comp,
                                     unsigned depth)
{
   if (depth > 4U)
      return false;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      switch (def->bit_size) {
      case 16:
         return (lc->value[comp].u16 & 0x8000U) != 0U;
      case 32:
         return (lc->value[comp].u32 & 0x80000000U) != 0U;
      case 64:
         return (lc->value[comp].u64 & (1ULL << 63)) != 0ULL;
      default:
         return false;
      }
   }

   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_fneg:
      return pco_nir_fval_cannot_be_neg_zero(alu->src[0].src.ssa,
                                             alu->src[0].swizzle[comp],
                                             depth + 1U);
   case nir_op_fmin:
      if (lc_is_signed_normal_or_inf(alu->src[0].src.ssa,
                                     alu->src[0].swizzle[comp], 1) ||
          lc_is_signed_normal_or_inf(alu->src[1].src.ssa,
                                     alu->src[1].swizzle[comp], 1))
         return true;
      return pco_nir_fval_cannot_be_pos_zero(alu->src[0].src.ssa,
                                             alu->src[0].swizzle[comp],
                                             depth + 1U) &&
             pco_nir_fval_cannot_be_pos_zero(alu->src[1].src.ssa,
                                             alu->src[1].swizzle[comp],
                                             depth + 1U);
   case nir_op_fadd:
      return fval_is_nonpos(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                            depth + 1U) &&
             fval_is_nonpos(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                            depth + 1U);
   case nir_op_fmax:
      return pco_nir_fval_cannot_be_pos_zero(alu->src[0].src.ssa,
                                             alu->src[0].swizzle[comp],
                                             depth + 1U) &&
             pco_nir_fval_cannot_be_pos_zero(alu->src[1].src.ssa,
                                             alu->src[1].swizzle[comp],
                                             depth + 1U);
   case nir_op_bcsel:
      return pco_nir_fval_cannot_be_pos_zero(alu->src[1].src.ssa,
                                             alu->src[1].swizzle[comp],
                                             depth + 1U) &&
             pco_nir_fval_cannot_be_pos_zero(alu->src[2].src.ssa,
                                             alu->src[2].swizzle[comp],
                                             depth + 1U);
   default:
      return false;
   }
}

bool pco_nir_fval_cannot_be_zero(const nir_def *def, unsigned comp,
                                 unsigned depth)
{
   if (depth > 4U)
      return false;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const)
      return lc_is_normal_or_inf_nonzero(nir_instr_as_load_const(instr), comp,
                                         def->bit_size, NULL);

   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_fabs:
   case nir_op_fneg:
      return pco_nir_fval_cannot_be_zero(alu->src[0].src.ssa,
                                         alu->src[0].swizzle[comp], depth + 1U);
   case nir_op_fadd:
      return (fval_is_nonneg(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                             depth + 1U) &&
              lc_is_signed_normal_or_inf(alu->src[1].src.ssa,
                                         alu->src[1].swizzle[comp], 0)) ||
             (fval_is_nonneg(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                             depth + 1U) &&
              lc_is_signed_normal_or_inf(alu->src[0].src.ssa,
                                         alu->src[0].swizzle[comp], 0)) ||
             (fval_is_nonpos(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                             depth + 1U) &&
              lc_is_signed_normal_or_inf(alu->src[1].src.ssa,
                                         alu->src[1].swizzle[comp], 1)) ||
             (fval_is_nonpos(alu->src[1].src.ssa, alu->src[1].swizzle[comp],
                             depth + 1U) &&
              lc_is_signed_normal_or_inf(alu->src[0].src.ssa,
                                         alu->src[0].swizzle[comp], 1));
   case nir_op_fmax:
      return lc_is_signed_normal_or_inf(alu->src[0].src.ssa,
                                        alu->src[0].swizzle[comp], 0) ||
             lc_is_signed_normal_or_inf(alu->src[1].src.ssa,
                                        alu->src[1].swizzle[comp], 0);
   case nir_op_fmin:
      return lc_is_signed_normal_or_inf(alu->src[0].src.ssa,
                                        alu->src[0].swizzle[comp], 1) ||
             lc_is_signed_normal_or_inf(alu->src[1].src.ssa,
                                        alu->src[1].swizzle[comp], 1);
   case nir_op_bcsel:
      return pco_nir_fval_cannot_be_zero(alu->src[1].src.ssa,
                                         alu->src[1].swizzle[comp],
                                         depth + 1U) &&
             pco_nir_fval_cannot_be_zero(alu->src[2].src.ssa,
                                         alu->src[2].swizzle[comp],
                                         depth + 1U);
   default:
      return false;
   }
}

static bool alu_src_cannot_be_neg_zero(const nir_alu_instr *alu,
                                       unsigned src_idx)
{
   for (unsigned c = 0; c < alu->def.num_components; c++) {
      if (!pco_nir_fval_cannot_be_neg_zero(alu->src[src_idx].src.ssa,
                                           alu->src[src_idx].swizzle[c], 0U))
         return false;
   }
   return true;
}

static bool alu_src_cannot_be_pos_zero(const nir_alu_instr *alu,
                                       unsigned src_idx)
{
   for (unsigned c = 0; c < alu->def.num_components; c++) {
      if (!pco_nir_fval_cannot_be_pos_zero(alu->src[src_idx].src.ssa,
                                           alu->src[src_idx].swizzle[c], 0U))
         return false;
   }
   return true;
}

static bool alu_src_cannot_be_zero(const nir_alu_instr *alu,
                                   unsigned src_idx)
{
   for (unsigned c = 0; c < alu->def.num_components; c++) {
      if (!pco_nir_fval_cannot_be_zero(alu->src[src_idx].src.ssa,
                                       alu->src[src_idx].swizzle[c], 0U))
         return false;
   }
   return true;
}

/* A native fmin or fmax needs help to order zeros of different signs. With a
 * constant source, trans_nir picks the source that wins a tie instead. When
 * neither operand can be -0.0 (or both fmin operands cannot be +0.0, or either
 * operand cannot be zero), signed-zero tie-breaking is a no-op. On 32-bit
 * Volcanic, if either operand cannot lose the tie, keep preserve_signed_zero
 * intact and let trans_nir's fminmax_swap_srcs() place it in the tie-winner
 * slot (src1).
 */
static bool lower_fminmax_zeros(nir_builder *b, nir_alu_instr *alu)
{
   if (b->shader->options->lower_fminmax_signed_zero ||
       !nir_alu_instr_is_signed_zero_preserve(alu) ||
       (alu->def.bit_size == 32 &&
        (nir_src_is_const(alu->src[0].src) || nir_src_is_const(alu->src[1].src))))
      return false;

   if ((alu_src_cannot_be_neg_zero(alu, 0) &&
        alu_src_cannot_be_neg_zero(alu, 1)) ||
       (alu->op == nir_op_fmin &&
        alu_src_cannot_be_pos_zero(alu, 0) &&
        alu_src_cannot_be_pos_zero(alu, 1)) ||
       alu_src_cannot_be_zero(alu, 0) ||
       alu_src_cannot_be_zero(alu, 1)) {
      alu->fp_math_ctrl &= ~nir_fp_preserve_signed_zero;
      return true;
   }

   if (alu->def.bit_size == 32 && alu->def.num_components == 1 &&
       ((alu->op == nir_op_fmax &&
         (alu_src_cannot_be_neg_zero(alu, 0) ||
          alu_src_cannot_be_neg_zero(alu, 1))) ||
        (alu->op == nir_op_fmin &&
         (alu_src_cannot_be_pos_zero(alu, 0) ||
          alu_src_cannot_be_pos_zero(alu, 1)))))
      return false;

   const uint32_t old_fp_math_ctrl = b->fp_math_ctrl;
   b->cursor = nir_after_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   alu->fp_math_ctrl &= ~nir_fp_preserve_signed_zero;

   nir_def *src0 = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *src1 = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *tie = alu->op == nir_op_fmax ? nir_imax(b, src0, src1) : nir_imin(b, src0, src1);
   nir_def *res = nir_bcsel(b, nir_feq(b, src0, src1), nir_fcanonicalize(b, tie), &alu->def);
   nir_def_rewrite_uses_after(&alu->def, res);

   b->fp_math_ctrl = old_fp_math_ctrl;
   return true;
}

/**
 * \brief Lowers ALU instructions with float_controls2 decorations.
 *
 * \param[in,out] b NIR builder.
 * \param[in,out] alu ALU instruction to lower.
 * \param[in,out] cb_data additional data.
 * \return True if the pass made progress.
 */
static bool
pco_nir_lower_alu_instr(nir_builder *b, nir_alu_instr *alu, void *cb_data)
{
   if (!nir_alu_instr_is_signed_zero_inf_nan_preserve(alu))
      return false;

   const bool lower_fminmax = *(const bool *)cb_data;
   uint32_t old_fp_math_ctrl = b->fp_math_ctrl;
   switch (alu->op) {
   case nir_op_fmax:
   case nir_op_fmin:
      if (!lower_fminmax)
         break;

      if (lower_fminmax_zeros(b, alu))
         return true;

      /* All hardware comparison instructions return false if any operand is NaN
       * so a NaN check before is needed.
       * Directly return the other operand if one of the operands is NaN,
       * otherwise return the operation result.
       */
      if (!nir_alu_instr_is_nan_preserve(alu))
         break;

      b->cursor = nir_after_instr(&alu->instr);
      b->fp_math_ctrl = alu->fp_math_ctrl;
      alu->fp_math_ctrl &= ~nir_fp_preserve_nan;

      nir_def *src0_def = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *src1_def = nir_ssa_for_alu_src(b, alu, 1);

      nir_def *fminmax_nan =
         nir_bcsel(b,
                   nir_fisnan(b, src0_def),
                   src1_def,
                   nir_bcsel(b, nir_fisnan(b, src1_def), src0_def, &alu->def));
      nir_def_rewrite_uses_after(&alu->def, fminmax_nan);

      b->fp_math_ctrl = old_fp_math_ctrl;
      return true;

   case nir_op_fsign:
      /* Explicitly check for -0.0 as fsign requires that to be the result in
       * case the input is also -0.0.
       */
      if (!nir_alu_instr_is_signed_zero_preserve(alu))
         break;

      if (alu_src_cannot_be_neg_zero(alu, 0) || alu_src_cannot_be_zero(alu, 0)) {
         alu->fp_math_ctrl &= ~nir_fp_preserve_signed_zero;
         return true;
      }

      b->fp_math_ctrl = alu->fp_math_ctrl;
      b->cursor = nir_after_instr(&alu->instr);
      nir_def *alu_src = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *fsign_sz = nir_bcsel(b,
                                    nir_feq(b, alu_src, nir_imm_float(b, -0.0)),
                                    nir_imm_float(b, -0.0),
                                    &alu->def);
      alu->fp_math_ctrl &= ~nir_fp_preserve_signed_zero;
      nir_def_rewrite_uses_after(&alu->def, fsign_sz);
      b->fp_math_ctrl = old_fp_math_ctrl;
      return true;

   default:
      break;
   }

   return false;
}

/**
 * \brief Pass that lowers ALU instructions based on special conditions.
 *
 * \param[in,out] shader NIR shader.
 * \param[in] lower_fminmax Whether to add the NaN and signed zero checks for fmin
 *                          and fmax.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_alu(nir_shader *shader, bool lower_fminmax)
{
   return nir_shader_alu_pass(shader,
                              pco_nir_lower_alu_instr,
                              nir_metadata_control_flow,
                              &lower_fminmax);
}

static bool
pco_nir_lower_volcanic_fp16_instr(nir_builder *b,
                                  nir_alu_instr *alu,
                                  UNUSED void *cb_data)
{
   if (alu->op == nir_op_ufind_msb && alu->src[0].src.ssa->bit_size == 32) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *v = x;
      nir_def *r = zero;

      nir_def *s16 = nir_ushr_imm(b, v, 16);
      nir_def *c16 = nir_ine(b, s16, zero);
      r = nir_bcsel(b, c16, nir_imm_int(b, 16), zero);
      v = nir_bcsel(b, c16, s16, v);

      nir_def *s8 = nir_ushr_imm(b, v, 8);
      nir_def *c8 = nir_ine(b, s8, zero);
      r = nir_ior(b, r, nir_bcsel(b, c8, nir_imm_int(b, 8), zero));
      v = nir_bcsel(b, c8, s8, v);

      nir_def *s4 = nir_ushr_imm(b, v, 4);
      nir_def *c4 = nir_ine(b, s4, zero);
      r = nir_ior(b, r, nir_bcsel(b, c4, nir_imm_int(b, 4), zero));
      v = nir_bcsel(b, c4, s4, v);

      nir_def *s2 = nir_ushr_imm(b, v, 2);
      nir_def *c2 = nir_ine(b, s2, zero);
      r = nir_ior(b, r, nir_bcsel(b, c2, nir_imm_int(b, 2), zero));
      v = nir_bcsel(b, c2, s2, v);

      nir_def *s1 = nir_ushr_imm(b, v, 1);
      nir_def *c1 = nir_ine(b, s1, zero);
      r = nir_ior(b, r, nir_bcsel(b, c1, nir_imm_int(b, 1), zero));

      nir_def *res = nir_bcsel(b, nir_ieq(b, x, zero), nir_imm_int(b, -1), r);
      nir_def_rewrite_uses(&alu->def, res);
      nir_instr_remove(&alu->instr);
      return true;
   }

   if (alu->op == nir_op_i2f16 || alu->op == nir_op_u2f16) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *f32 = (alu->op == nir_op_i2f16) ? nir_i2f32(b, src)
                                               : nir_u2f32(b, src);
      nir_def *f16 = nir_f2f16(b, f32);
      nir_def_rewrite_uses(&alu->def, f16);
      nir_instr_remove(&alu->instr);
      return true;
   }

   if (alu->op == nir_op_b2f16) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *res = nir_bcsel(b, src, nir_imm_intN_t(b, 0x3c00U, 16),
                               nir_imm_intN_t(b, 0x0000U, 16));
      nir_def_rewrite_uses(&alu->def, res);
      nir_instr_remove(&alu->instr);
      return true;
   }

   /* Widen 16-bit float inputs to integer conversions via native f2f32. */
   switch (alu->op) {
   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2i32_rtne:
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
      if (alu->src[0].src.ssa->bit_size == 16) {
         b->cursor = nir_before_instr(&alu->instr);
         nir_def *f32 = nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 0));
         nir_src_rewrite(&alu->src[0].src, f32);
         alu->src[0].swizzle[0] = 0;
         return true;
      }
      return false;
   default:
      return false;
   }
}

bool pco_nir_lower_volcanic_fp16(nir_shader *shader)
{
   return nir_shader_alu_pass(shader,
                              pco_nir_lower_volcanic_fp16_instr,
                              nir_metadata_control_flow,
                              NULL);
}
