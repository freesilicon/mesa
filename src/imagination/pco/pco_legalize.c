/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_legalize.c
 *
 * \brief PCO legalizing pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_volcanic_isa.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"

#include <stdbool.h>

static inline bool ref_needs_olchk(pco_ref ref)
{
   if (!pco_ref_is_reg(ref))
      return false;

   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_PIXOUT:
      return true;

   case PCO_REG_CLASS_SPEC:
      return ref.val == PCO_SR_OUTPUT_PART ||
             (ref.val >= PCO_SR_TILED_LD_COMP0 &&
              ref.val <= PCO_SR_TILED_ST_COMP3) ||
             (ref.val >= PCO_SR_TILED_LD_COMP4 &&
              ref.val <= PCO_SR_TILED_ST_COMP7);

   default:
      break;
   }

   return false;
}

/**
 * \brief Insert a mov to legalize how a hardware register is referenced.
 *
 * \param[in,out] instr PCO instr.
 * \param[in,out] ref Reference to be legalized.
 * \param[in] needs_s124 Whether the mapping needs to use S{1,2,4}
 *                       rather than S{0,2,3}.
 * \return True if progress was made.
 */
static void insert_mov_ref(pco_instr *instr, pco_ref *ref, bool needs_s124)
{
   if (instr->op == PCO_OP_MBYP && needs_s124 && !pco_ref_has_mods_set(*ref)) {
      instr->op = PCO_OP_MOVS1;
      return;
   } else if (instr->op == PCO_OP_MOVS1 && !needs_s124) {
      instr->op = PCO_OP_MBYP;
      return;
   }

   assert(pco_ref_is_scalar(*ref));
   pco_ref new_ref = pco_ref_new_ssa(instr->parent_func,
                                     pco_ref_get_bits(*ref),
                                     pco_ref_get_chans(*ref));

   pco_ref_xfer_mods(&new_ref, ref, true);

   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

   enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
   pco_instr *mov_instr;
   if (needs_s124)
      mov_instr = pco_movs1(&b, new_ref, *ref, .exec_cnd = exec_cnd);
   else
      mov_instr = pco_mbyp(&b, new_ref, *ref, .exec_cnd = exec_cnd);

   if (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr) &&
       ref_needs_olchk(*ref)) {
      assert(pco_instr_has_olchk(mov_instr));
      pco_instr_set_olchk(mov_instr, true);
      pco_instr_set_olchk(instr, false);
   }

   *ref = new_ref;
}

static bool is_commutable_s0_s1_op(enum pco_op op)
{
   switch (op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
      return true;
   default:
      return false;
   }
}

/**
 * \brief Try to legalize an instruction's hardware source mappings.
 *
 * \param[in,out] instr PCO instr.
 * \param[in] info PCO op info.
 * \return True if progress was made.
 */
static bool try_legalize_src_mappings(pco_instr *instr,
                                      const struct pco_op_info *info)
{
   bool progress = false;
   bool needs_s124;

   if (is_commutable_s0_s1_op(instr->op) && instr->num_srcs >= 2 &&
       info->src_intrn_map[0] == 1 && info->src_intrn_map[1] == 2 &&
       !instr->src[0].flr && !instr->src[1].flr &&
       !ref_src_map_valid(instr->src[1], PCO_IO_S1, &needs_s124) &&
       ref_src_map_valid(instr->src[1], PCO_IO_S0, &needs_s124) &&
       ref_src_map_valid(instr->src[0], PCO_IO_S1, &needs_s124)) {
      pco_ref tmp = instr->src[0];
      instr->src[0] = instr->src[1];
      instr->src[1] = tmp;
      progress = true;
   }

   /* Check dests. */
   pco_foreach_instr_dest (pdest, instr) {
      unsigned dest_index = pdest - instr->dest;
      if (!info->dest_intrn_map[dest_index])
         continue;

      enum pco_io mapped_src = PCO_IO_S0 + info->dest_intrn_map[dest_index] - 1;

      if (ref_src_map_valid(*pdest, mapped_src, &needs_s124))
         continue;

      insert_mov_ref(instr, pdest, needs_s124);
      progress = true;
   }

   /* Check srcs. */
   pco_foreach_instr_src (psrc, instr) {
      unsigned src_index = psrc - instr->src;
      if (!info->src_intrn_map[src_index])
         continue;

      enum pco_io mapped_src = PCO_IO_S0 + info->src_intrn_map[src_index] - 1;

      if (ref_src_map_valid(*psrc, mapped_src, &needs_s124))
         continue;

      insert_mov_ref(instr, psrc, needs_s124);
      progress = true;
   }

   return progress;
}

static inline bool xfer_op_mods(pco_instr *dest, pco_instr *src)
{
   bool all_xfered = true;

   for (enum pco_op_mod mod = PCO_OP_MOD_NONE + 1; mod < _PCO_OP_MOD_COUNT;
        ++mod) {
      bool dest_has_mod = pco_instr_has_mod(dest, mod);
      bool src_has_mod = pco_instr_has_mod(src, mod);

      if (!dest_has_mod && !src_has_mod)
         continue;

      if (dest_has_mod != src_has_mod) {
         all_xfered = false;
         continue;
      }

      pco_instr_set_mod(dest, mod, pco_instr_get_mod(src, mod));
   }

   return all_xfered;
}

/**
 * \brief Legalize fence pseudo instruction.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool legalize_fence(pco_instr *instr)
{
   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_after_instr(instr));

   /* Volcanic uses explicit hardware scoreboard Wait-Fences and uncached
    * bypass+coherent DMA rather than Rogue's predicated br.next pipeline flush.
    */
   if (instr->parent_func->parent_shader->ctx->dev_info->ident.arch ==
       PVR_DEVICE_ARCH_VOLCANIC) {
      pco_nop(&b);
      pco_instr_delete(instr);
      return true;
   }

   if (pco_is_last_instr(instr)) {
      pco_nop(&b);
      b.cursor = pco_cursor_after_instr(instr);
   }

   pco_flush_p0(&b);
   pco_br_next(&b, .exec_cnd = PCO_EXEC_CND_E1_Z1);
   pco_br_next(&b, .exec_cnd = PCO_EXEC_CND_E1_Z0);

   pco_instr_delete(instr);

   return true;
}

/**
 * \brief Legalize mov_offset pseudo-instruction.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool legalize_mov_offset(pco_instr *instr)
{
   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

   pco_ref dest = instr->dest[0];
   pco_ref src = instr->src[0];
   pco_ref offset = instr->src[1];

   bool is_src = pco_instr_get_offset_sd(instr) == PCO_OFFSET_SD_SRC;
   unsigned base = pco_ref_get_reg_index(is_src ? src : dest);
   bool is_large = !(base <= ROGUE_MAX_REG_OFFSET);

   enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);

   unsigned idx_reg_num = 0;
   pco_ref idx_reg =
      pco_ref_hwreg_idx(idx_reg_num, idx_reg_num, PCO_REG_CLASS_INDEX);

   if (!is_large) {
      pco_mbyp(&b, idx_reg, offset, .exec_cnd = exec_cnd);
   } else {
      pco_movi32(&b, idx_reg, pco_ref_imm32(base), .exec_cnd = exec_cnd);
      pco_iadd32(&b,
                 idx_reg,
                 idx_reg,
                 offset,
                 pco_ref_null(),
                 .exec_cnd = exec_cnd);

      if (is_src)
         src = pco_ref_set_reg_index(src, 0u);
      else
         dest = pco_ref_set_reg_index(dest, 0u);
   }

   if (is_src)
      src = pco_ref_hwreg_idx_from(idx_reg_num, src);
   else
      dest = pco_ref_hwreg_idx_from(idx_reg_num, dest);

   pco_instr *mbyp = pco_ref_is_reg(src) &&
                           pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC
                        ? pco_movs1(&b, dest, src, .exec_cnd = exec_cnd)
                        : pco_mbyp(&b, dest, src, .exec_cnd = exec_cnd);

   xfer_op_mods(mbyp, instr);

   pco_instr_delete(instr);

   return true;
}

/**
 * \brief Legalize dynamic index pseudo-instruction.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool legalize_dynidx(pco_instr *instr)
{
   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

   pco_ref dest0 = instr->dest[0];
   pco_ref dest1 = instr->dest[1];

   pco_ref src0 = instr->src[0];
   pco_ref src1 = instr->src[1];
   assert(pco_ref_is_hwreg(src0));
   assert(pco_ref_is_hwreg(src1) || pco_ref_is_null(src1));

   unsigned src0_base = pco_ref_get_reg_index(src0);
   unsigned src1_base = pco_ref_is_null(src1) ? 0u
                                              : pco_ref_get_reg_index(src1);

   assert(pco_ref_is_null(src1) == pco_ref_is_null(dest1));

   bool two_srcs = !pco_ref_is_null(src1);
   unsigned rpt = pco_instr_get_rpt(instr);
   assert(rpt < 2 || !two_srcs);

   pco_ref elem = instr->src[2];
   pco_ref stride = instr->src[3];

   unsigned idx_reg_num = 0;
   pco_ref idx_reg =
      pco_ref_hwreg_idx(idx_reg_num, idx_reg_num, PCO_REG_CLASS_INDEX);

   if (src0_base <= ROGUE_MAX_REG_OFFSET && src1_base <= ROGUE_MAX_REG_OFFSET) {
      pco_imul32(&b,
                 idx_reg,
                 elem,
                 stride,
                 pco_ref_null(),
                 .exec_cnd = pco_instr_get_exec_cnd(instr));
   } else {
      unsigned src_base = two_srcs ? MIN2(src0_base, src1_base) : src0_base;
      assert((!two_srcs ||
              (MAX2(src0_base, src1_base) - MIN2(src0_base, src1_base)) <=
                 ROGUE_MAX_REG_OFFSET) &&
             "Need to use two index registers!");

      pco_movi32(&b,
                 idx_reg,
                 pco_ref_imm32(src_base),
                 .exec_cnd = pco_instr_get_exec_cnd(instr));
      pco_imadd32(&b,
                  idx_reg,
                  elem,
                  stride,
                  idx_reg,
                  pco_ref_null(),
                  .exec_cnd = pco_instr_get_exec_cnd(instr));

      src0 = pco_ref_set_reg_index(src0, src0_base - src_base);
      if (two_srcs)
         src1 = pco_ref_set_reg_index(src1, src1_base - src_base);
   }

   src0 = pco_ref_hwreg_idx_from(idx_reg_num, src0);

   if (two_srcs) {
      src1 = pco_ref_hwreg_idx_from(idx_reg_num, src1);
      pco_mbyp2(&b,
                dest0,
                dest1,
                src0,
                src1,
                .exec_cnd = pco_instr_get_exec_cnd(instr));
   } else {
      pco_mbyp(&b,
               dest0,
               src0,
               .exec_cnd = pco_instr_get_exec_cnd(instr),
               .rpt = rpt);
   }

   pco_instr_delete(instr);

   return true;
}

/**
 * \brief Legalize sample dynamic index pseudo-instruction.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool legalize_smp_dynidx(pco_instr *instr)
{
   enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
   bool wrt = instr->op == PCO_OP_SMP_WRT_DYNIDX;

   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

   unsigned tex_idx_reg_num = 0;

   pco_ref *tex_state = &instr->src[1];
   assert(pco_ref_is_hwreg(*tex_state));
   unsigned tex_state_base = pco_ref_get_reg_index(*tex_state);
   bool tex_state_base_large = !(tex_state_base <= ROGUE_MAX_REG_OFFSET);

   pco_ref *tex_state_elem = &instr->src[6];
   pco_ref *tex_state_stride = &instr->src[7];
   assert(pco_ref_is_null(*tex_state_elem) ==
          pco_ref_is_null(*tex_state_stride));

   pco_ref tex_idx_reg =
      pco_ref_hwreg_idx(tex_idx_reg_num, tex_idx_reg_num, PCO_REG_CLASS_INDEX);

   if (!pco_ref_is_null(*tex_state_elem)) {
      if (!tex_state_base_large) {
         pco_imul32(&b,
                    tex_idx_reg,
                    *tex_state_elem,
                    *tex_state_stride,
                    pco_ref_null(),
                    .exec_cnd = exec_cnd);
      } else {
         pco_movi32(&b,
                    tex_idx_reg,
                    pco_ref_imm32(tex_state_base),
                    .exec_cnd = exec_cnd);
         pco_imadd32(&b,
                     tex_idx_reg,
                     *tex_state_elem,
                     *tex_state_stride,
                     tex_idx_reg,
                     pco_ref_null(),
                     .exec_cnd = exec_cnd);
         *tex_state = pco_ref_set_reg_index(*tex_state, 0u);
      }

      *tex_state = pco_ref_hwreg_idx_from(tex_idx_reg_num, *tex_state);

      *tex_state_elem = pco_ref_null();
      *tex_state_stride = pco_ref_null();
   } else if (tex_state_base_large) {
      pco_movi32(&b,
                 tex_idx_reg,
                 pco_ref_imm32(tex_state_base),
                 .exec_cnd = exec_cnd);
      *tex_state = pco_ref_set_reg_index(*tex_state, 0u);
      *tex_state = pco_ref_hwreg_idx_from(tex_idx_reg_num, *tex_state);
   }

   /**/

   unsigned smp_idx_reg_num = 1;

   pco_ref *smp_state = &instr->src[3];
   assert(pco_ref_is_hwreg(*smp_state));
   unsigned smp_state_base = pco_ref_get_reg_index(*smp_state);
   bool smp_state_base_large = !(smp_state_base <= ROGUE_MAX_REG_OFFSET);

   pco_ref *smp_state_elem = &instr->src[8];
   pco_ref *smp_state_stride = &instr->src[9];
   assert(pco_ref_is_null(*smp_state_elem) ==
          pco_ref_is_null(*smp_state_stride));

   pco_ref smp_idx_reg =
      pco_ref_hwreg_idx(smp_idx_reg_num, smp_idx_reg_num, PCO_REG_CLASS_INDEX);

   if (!pco_ref_is_null(*smp_state_elem)) {
      if (!smp_state_base_large) {
         pco_imul32(&b,
                    smp_idx_reg,
                    *smp_state_elem,
                    *smp_state_stride,
                    pco_ref_null(),
                    .exec_cnd = exec_cnd);
      } else {
         pco_movi32(&b,
                    smp_idx_reg,
                    pco_ref_imm32(smp_state_base),
                    .exec_cnd = exec_cnd);
         pco_imadd32(&b,
                     smp_idx_reg,
                     *smp_state_elem,
                     *smp_state_stride,
                     smp_idx_reg,
                     pco_ref_null(),
                     .exec_cnd = exec_cnd);
         *smp_state = pco_ref_set_reg_index(*smp_state, 0u);
      }

      *smp_state = pco_ref_hwreg_idx_from(smp_idx_reg_num, *smp_state);

      *smp_state_elem = pco_ref_null();
      *smp_state_stride = pco_ref_null();
   } else if (smp_state_base_large) {
      pco_movi32(&b,
                 smp_idx_reg,
                 pco_ref_imm32(smp_state_base),
                 .exec_cnd = exec_cnd);
      *smp_state = pco_ref_set_reg_index(*smp_state, 0u);
      *smp_state = pco_ref_hwreg_idx_from(smp_idx_reg_num, *smp_state);
   }

   instr->op = wrt ? PCO_OP_SMP_WRT : PCO_OP_SMP;
   instr->num_srcs = 6u;

   return true;
}

/**
 * \brief Legalize atomic offset pseudo-instruction.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool legalize_atomic_offset(pco_instr *instr)
{
   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

   pco_ref dest = instr->dest[0];
   pco_ref shmem_dest = instr->dest[1];

   pco_ref shmem_src = instr->src[0];
   pco_ref value = instr->src[1];
   pco_ref value_swap = instr->src[2];
   pco_ref offset = instr->src[3];

   assert(pco_refs_are_equal(shmem_dest, shmem_src, true));

   unsigned base = pco_ref_get_reg_index(shmem_src);
   bool is_large = !(base <= ROGUE_MAX_REG_OFFSET);

   enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);

   unsigned idx_reg_num = 0;
   pco_ref idx_reg =
      pco_ref_hwreg_idx(idx_reg_num, idx_reg_num, PCO_REG_CLASS_INDEX);

   if (!is_large) {
      pco_mbyp(&b, idx_reg, offset, .exec_cnd = exec_cnd);
   } else {
      pco_movi32(&b, idx_reg, pco_ref_imm32(base), .exec_cnd = exec_cnd);
      pco_iadd32(&b,
                 idx_reg,
                 idx_reg,
                 offset,
                 pco_ref_null(),
                 .exec_cnd = exec_cnd);

      shmem_src = pco_ref_set_reg_index(shmem_src, 0u);
      shmem_dest = pco_ref_set_reg_index(shmem_dest, 0u);
   }

   shmem_dest = pco_ref_hwreg_idx_from(idx_reg_num, shmem_dest);
   shmem_src = pco_ref_hwreg_idx_from(idx_reg_num, shmem_src);

   pco_instr *repl;
   enum pco_atom_op atom_op = pco_instr_get_atom_op(instr);
   switch (atom_op) {
   case PCO_ATOM_OP_ADD:
      assert(pco_ref_is_null(value_swap));
      repl = pco_iadd32_atomic(&b,
                               dest,
                               shmem_dest,
                               shmem_src,
                               value,
                               pco_ref_null(),
                               .s = true);
      break;

   case PCO_ATOM_OP_XCHG:
      assert(pco_ref_is_null(value_swap));
      repl = pco_xchg_atomic(&b, dest, shmem_dest, shmem_src, value);
      break;

   case PCO_ATOM_OP_CMPXCHG:
      assert(!pco_ref_is_null(value_swap));
      repl = pco_cmpxchg_atomic(&b,
                                dest,
                                shmem_dest,
                                shmem_src,
                                value,
                                value_swap,
                                .tst_type_main = PCO_TST_TYPE_MAIN_U32);
      break;

   case PCO_ATOM_OP_UMIN:
      assert(pco_ref_is_null(value_swap));
      repl = pco_min_atomic(&b,
                            dest,
                            shmem_dest,
                            shmem_src,
                            value,
                            .tst_type_main = PCO_TST_TYPE_MAIN_U32);
      break;

   case PCO_ATOM_OP_IMIN:
      assert(pco_ref_is_null(value_swap));
      repl = pco_min_atomic(&b,
                            dest,
                            shmem_dest,
                            shmem_src,
                            value,
                            .tst_type_main = PCO_TST_TYPE_MAIN_S32);
      break;

   case PCO_ATOM_OP_UMAX:
      assert(pco_ref_is_null(value_swap));
      repl = pco_max_atomic(&b,
                            dest,
                            shmem_dest,
                            shmem_src,
                            value,
                            .tst_type_main = PCO_TST_TYPE_MAIN_U32);
      break;

   case PCO_ATOM_OP_IMAX:
      assert(pco_ref_is_null(value_swap));
      repl = pco_max_atomic(&b,
                            dest,
                            shmem_dest,
                            shmem_src,
                            value,
                            .tst_type_main = PCO_TST_TYPE_MAIN_S32);
      break;

   case PCO_ATOM_OP_AND:
      assert(pco_ref_is_null(value_swap));
      repl = pco_logical_atomic(&b,
                                dest,
                                shmem_dest,
                                shmem_src,
                                value,
                                .logiop = PCO_LOGIOP_AND);
      break;

   case PCO_ATOM_OP_OR:
      assert(pco_ref_is_null(value_swap));
      repl = pco_logical_atomic(&b,
                                dest,
                                shmem_dest,
                                shmem_src,
                                value,
                                .logiop = PCO_LOGIOP_OR);
      break;

   case PCO_ATOM_OP_XOR:
      assert(pco_ref_is_null(value_swap));
      repl = pco_logical_atomic(&b,
                                dest,
                                shmem_dest,
                                shmem_src,
                                value,
                                .logiop = PCO_LOGIOP_XOR);
      break;

   default:
      UNREACHABLE("");
   }

   xfer_op_mods(repl, instr);

   pco_instr_delete(instr);

   return true;
}

static bool legalize_pseudo_post_ra(pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_FENCE:
      return legalize_fence(instr);

   case PCO_OP_MOV:
      if (pco_ref_is_reg(instr->src[0]) &&
          pco_ref_get_reg_class(instr->src[0]) == PCO_REG_CLASS_SPEC)
         instr->op = PCO_OP_MOVS1;
      else
         instr->op = PCO_OP_MBYP;

      return true;

   case PCO_OP_MOV_OFFSET:
      return legalize_mov_offset(instr);

   case PCO_OP_DYNIDX:
      return legalize_dynidx(instr);

   case PCO_OP_SMP_DYNIDX:
   case PCO_OP_SMP_WRT_DYNIDX:
      return legalize_smp_dynidx(instr);

   case PCO_OP_OP_ATOMIC_OFFSET:
      return legalize_atomic_offset(instr);

   case PCO_OP_FLUSH_DMA: {
      pco_builder b =
         pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

      pco_ref dest = instr->dest[0];
      pco_ref addr = instr->src[0];

      unsigned chans = pco_ref_get_chans(dest);
      assert(chans == 1);

      pco_ld(&b, dest, pco_ref_drc(PCO_DRC_0), pco_ref_imm8(chans), addr);
      pco_wdf(&b, pco_ref_drc(PCO_DRC_0));

      pco_instr_delete(instr);
      return true;
   }

   case PCO_OP_COMP: {
      pco_builder b =
         pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

      pco_ref dest = instr->dest[0];
      pco_ref src = instr->src[0];

      unsigned chan = pco_ref_get_imm(instr->src[1]);
      unsigned chans = pco_ref_get_chans(dest);
      assert(chans >= 1U);
      assert(chan + chans <= pco_ref_get_chans(src));

      enum pco_exec_cnd exec_cnd = pco_instr_has_exec_cnd(instr)
                                      ? pco_instr_get_exec_cnd(instr)
                                      : PCO_EXEC_CND_E1_ZX;
      if (chans == 1U) {
         pco_ref src_elem = pco_ref_offset(pco_ref_chans(src, 1u), chan);
         if (!pco_refs_are_equal(dest, src_elem, true))
            pco_mbyp(&b, dest, src_elem, .exec_cnd = exec_cnd);
      } else {
         bool copy_rev = pco_ref_is_reg(dest) && pco_ref_is_reg(src) &&
                         pco_ref_get_reg_class(dest) ==
                            pco_ref_get_reg_class(src) &&
                         dest.val > src.val + chan &&
                         dest.val < src.val + chan + chans;

         for (unsigned i = 0U; i < chans; ++i) {
            unsigned u = copy_rev ? (chans - 1U - i) : i;
            pco_ref dst_elem = pco_ref_offset(pco_ref_chans(dest, 1u), u);
            pco_ref src_elem =
               pco_ref_offset(pco_ref_chans(src, 1u), chan + u);
            if (!pco_refs_are_equal(dst_elem, src_elem, true))
               pco_mbyp(&b, dst_elem, src_elem, .exec_cnd = exec_cnd);
         }
      }

      pco_instr_delete(instr);
      return true;
   }

   default:
      break;
   }

   return false;
}

static bool legalize_vote(pco_instr *instr)
{
   ASSERTED enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
   assert(exec_cnd == PCO_EXEC_CND_E1_ZX);

   enum pco_vote_op vote_op = pco_instr_get_vote_op(instr);
   bool is_all = vote_op == PCO_VOTE_OP_ALL;

   pco_ref dest = instr->dest[0];
   pco_ref value = instr->src[0];

   pco_func *func = instr->parent_func;
   pco_ref result = pco_ref_new_vreg(func);

   pco_builder b =
      pco_builder_create(func, pco_cursor_after_instr(instr));

   /* result = false */
   pco_mbyp(&b, result, pco_false);

   /* p0 = !value */
   pco_tstz(&b,
            pco_ref_null(),
            pco_ref_pred(PCO_PRED_P0),
            value,
            .tst_type_main = PCO_TST_TYPE_MAIN_U32);

   pco_ref emc = pco_emc_ref(func, &b);

   /* Mask instance if (all ? value : !value) */
   pco_cndst(&b,
             pco_ref_pred(PCO_PRED_PE),
             emc,
             emc,
             pco_ref_imm8(1),
             .exec_cnd = PCO_EXEC_CND_EX_ZX,
             .cnd = is_all ? PCO_CND_P0_TRUE : PCO_CND_P0_FALSE);

   /* all: if no instances are running, i.e. value is true for all of them
    * any: if at least one instance is running, i.e. value is true for at least
    *      one of them
    *
    * If the condition is true, skip to result = true instruction.
    */
   pco_br_skip_next(&b, .branch_cnd = is_all ? PCO_BRANCH_CND_ALLINST : PCO_BRANCH_CND_ANYINST);

   /* Skip the result = true instruction (if the above branch isn't taken). */
   pco_br_skip_next(&b);

   /* result = true
    * Execute even if the instance is masked out (for the all case).
    * This will only not execute if the instruction is skipped by a branch.
    */
   pco_mbyp(&b, result, pco_true, .exec_cnd = PCO_EXEC_CND_EX_ZX);

   /* Restore emc. */
   pco_cndend(&b,
              pco_ref_pred(PCO_PRED_PE),
              emc,
              emc,
              pco_ref_imm8(1),
              .exec_cnd = PCO_EXEC_CND_EX_ZX);

   /* Copy the result to the destination. */
   /* TODO: just replace it in its users instead. */
   pco_mbyp(&b, dest, result);

   pco_instr_delete(instr);

   return true;
}

static bool legalize_pseudo_pre_ra(pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_VOTE:
      return legalize_vote(instr);

   default:
      break;
   }

   return false;
}

static bool legalize_pseudo(pco_instr *instr, bool pre_ra)
{
   return pre_ra ?
      legalize_pseudo_pre_ra(instr) :
      legalize_pseudo_post_ra(instr);
}

static unsigned max_direct_hwreg_offset(const pco_shader *shader,
                                        enum pco_reg_class reg_class)
{
   if (shader && shader->ctx && shader->ctx->dev_info &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      switch (reg_class) {
      case PCO_REG_CLASS_SHARED:
         return 511U;
      case PCO_REG_CLASS_COEFF:
         return shader->stage == MESA_SHADER_COMPUTE ? 1023U : 395U;
      case PCO_REG_CLASS_TEMP:
         return 255U;
      case PCO_REG_CLASS_VTXIN:
         return 127U;
      default:
         return ROGUE_MAX_REG_OFFSET;
      }
   }
   return ROGUE_MAX_REG_OFFSET;
}

static bool try_legalize_large_hwreg_offsets(pco_instr *instr,
                                             const struct pco_op_info *info)
{
   switch (instr->op) {
   /* Skip, will be handled. */
   case PCO_OP_DYNIDX:
   case PCO_OP_SMP_DYNIDX:
   case PCO_OP_SMP_WRT_DYNIDX:
   case PCO_OP_MOV_OFFSET:
   case PCO_OP_OP_ATOMIC_OFFSET:
      return false;

   default:
      break;
   }

   const pco_shader *shader = instr->parent_func->parent_shader;
   unsigned large_hwreg_count = 0;
   pco_ref *large_hwregs[_PCO_OP_MAX_SRCS + _PCO_OP_MAX_DESTS] = { 0 };

   enum pco_reg_class hwreg_class = ~0;
   unsigned min_large_offset = ~0;
   ASSERTED unsigned max_large_offset = 0;

   /* Check dests. */
   pco_foreach_instr_dest_hwreg (pdest, instr) {
      if (pco_ref_get_reg_index(*pdest) <=
          max_direct_hwreg_offset(shader, pco_ref_get_reg_class(*pdest)))
         continue;

      large_hwregs[large_hwreg_count++] = pdest;
      assert(hwreg_class == ~0 || hwreg_class == pco_ref_get_reg_class(*pdest));
      hwreg_class = pco_ref_get_reg_class(*pdest);

      min_large_offset = MIN2(min_large_offset, pco_ref_get_reg_index(*pdest));
      max_large_offset = MAX2(max_large_offset, pco_ref_get_reg_index(*pdest));
   }

   /* Check srcs. */
   pco_foreach_instr_src_hwreg (psrc, instr) {
      if (pco_ref_get_reg_index(*psrc) <=
          max_direct_hwreg_offset(shader, pco_ref_get_reg_class(*psrc)))
         continue;

      large_hwregs[large_hwreg_count++] = psrc;
      assert(hwreg_class == ~0 || hwreg_class == pco_ref_get_reg_class(*psrc));
      hwreg_class = pco_ref_get_reg_class(*psrc);

      min_large_offset = MIN2(min_large_offset, pco_ref_get_reg_index(*psrc));
      max_large_offset = MAX2(max_large_offset, pco_ref_get_reg_index(*psrc));
   }

   if (!large_hwreg_count)
      return false;

   /* We'd need more than one indexed register to support this. */
   assert((max_large_offset - min_large_offset) <= ROGUE_MAX_REG_OFFSET);

   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

   unsigned idx_reg_num = 0;
   pco_ref idx_reg =
      pco_ref_hwreg_idx(idx_reg_num, idx_reg_num, PCO_REG_CLASS_INDEX);

   pco_ref imm = pco_ref_imm32(min_large_offset);
   pco_movi32(&b, idx_reg, imm, .exec_cnd = pco_instr_get_exec_cnd(instr));

   /* Remap the offset for each large hwreg and replace it with the indexed
    * register.
    */
   for (unsigned u = 0; u < large_hwreg_count; ++u) {
      *large_hwregs[u] = pco_ref_offset(*large_hwregs[u], -min_large_offset);
      *large_hwregs[u] = pco_ref_hwreg_idx_from(idx_reg_num, *large_hwregs[u]);
   }

   return true;
}

/**
 * \brief Check whether a DITR/DITRP instruction requires a pre-fence.
 *
 * Reverse-iterates from the DITR/DITRP back to the previous fence pseudo-op
 * (or the start of the function) and returns true if any instruction in that
 * range uses a register that is also used by the DITR/DITRP destination.
 *
 * \param[in] instr DITR or DITRP PCO instr.
 * \return True if a pre-fence must be inserted before the DITR/DITRP.
 */
static bool ditr_needs_pre_fence(pco_instr *instr)
{
   pco_ref ditr_dest = instr->dest[0];

   pco_foreach_instr_in_func_from_rev (prev, instr) {
      if (prev->op == PCO_OP_FENCE)
         break;

      pco_foreach_instr_dest (pprev_dest, prev) {
         if (pco_ref_is_reg(*pprev_dest) || pco_ref_is_idx_reg(*pprev_dest))
            if (pco_refs_are_overlapping_regs(*pprev_dest, ditr_dest))
               return true;
      }

      pco_foreach_instr_src (pprev_src, prev) {
         if (pco_ref_is_reg(*pprev_src) || pco_ref_is_idx_reg(*pprev_src))
            if (pco_refs_are_overlapping_regs(*pprev_src, ditr_dest))
               return true;
      }
   }

   return false;
}

/**
 * \brief Insert pseudo fences around DITR and DITRP instructions.
 *
 * The pre-fence is only inserted when necessary and
 * ensures no registers are shared with the DITR/DITRP destination.
 * A post-fence is always inserted.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool try_legalize_ditr_fence(pco_instr *instr)
{
   if (instr->op != PCO_OP_DITR && instr->op != PCO_OP_DITRP)
      return false;

   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_after_instr(instr));

   /* Always insert a post-fence to enforce WDF ordering. */
   pco_fence(&b);

   if (ditr_needs_pre_fence(instr)) {
      b.cursor = pco_cursor_before_instr(instr);
      pco_fence(&b);
   }

   return true;
}

/**
 * \brief Insert fences before mutex release ops if required.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool try_legalize_mutex_fence(pco_instr *instr)
{
   if (instr->op != PCO_OP_MUTEX)
      return false;

   /* Only on release ops. */
   if (pco_instr_get_mutex_op(instr) == PCO_MUTEX_OP_LOCK)
      return false;

   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

   /* TODO: only insert if local memory ops were performed?
    *
    * Fine for the time being since the cost of a fence is negligible compared
    * to the runtime cost of a mutex op and the compile-time cost of iterating
    * backwards to find local memory ops.
    */
   pco_fence(&b);

   return true;
}

/**
 * \brief Try to legalizes an instruction.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool try_legalize(pco_instr *instr)
{
   const struct pco_op_info *info = &pco_op_info[instr->op];
   bool progress = false;

   progress |= try_legalize_large_hwreg_offsets(instr, info);
   progress |= try_legalize_mutex_fence(instr);
   progress |= try_legalize_ditr_fence(instr);

   return progress;
}

/* On Volcanic a read of a WorkGroupID coefficient expands to a spill
 * address calculation and DMA load. Give repeated scalar reads an SSA live
 * range before RA so branches reuse the value loaded with the entry mask.
 */
static bool reuse_workgroup_ids(pco_func *func)
{
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_COMPUTE || shader->is_internal ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT ||
       shader->ctx->dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC)
      return false;

   const pco_range ids = shader->data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID];
   const unsigned *size = shader->data.cs.workgroup_size;
   unsigned lanes = size[0] * size[1] * size[2];
   if (!ids.count || !lanes || lanes > pco_ctx_subgroup_size(shader->ctx))
      return false;

   pco_ref *first[3] = { NULL };
   pco_ref cached[3];
   bool progress = false;
   pco_builder b =
      pco_builder_create(func, pco_cursor_before_block(pco_func_first_block(func)));
   pco_foreach_instr_in_func (instr, func) {
      if (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1)
         continue;

      pco_foreach_instr_src (src, instr) {
         if (!pco_ref_is_reg(*src) ||
             pco_ref_get_reg_class(*src) != PCO_REG_CLASS_COEFF ||
             pco_ref_get_bits(*src) != 32 || pco_ref_get_chans(*src) != 1 ||
             src->val < ids.start || src->val - ids.start >= MIN2(ids.count, 3U))
            continue;

         unsigned axis = src->val - ids.start;
         if (!first[axis]) {
            first[axis] = src;
            continue;
         }

         if (pco_ref_is_reg(*first[axis])) {
            cached[axis] = pco_ref_new_ssa32(func);
            pco_mbyp(&b, cached[axis], pco_ref_reset_mods(*src));
            pco_ref replacement = cached[axis];
            pco_ref_xfer_mods(&replacement, first[axis], false);
            *first[axis] = replacement;
            progress = true;
         }

         pco_ref replacement = cached[axis];
         pco_ref_xfer_mods(&replacement, src, false);
         *src = replacement;
      }
   }
   return progress;
}

/**
 * \brief Legalizes instructions where additional restrictions apply.
 * This should be run after register allocation.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_pre_ra_legalize(pco_shader *shader)
{
   bool progress = false;

   assert(!shader->is_grouped);
   assert(!shader->is_legalized);

   const struct pco_op_info *info;

   pco_foreach_func_in_shader (func, shader) {
      progress |= reuse_workgroup_ids(func);
      pco_foreach_instr_in_func_safe (instr, func) {
         info = &pco_op_info[instr->op];
         if (info->type != PCO_OP_TYPE_PSEUDO)
            progress |= try_legalize_src_mappings(instr, info);
         else
            progress |= legalize_pseudo(instr, true);
      }
   }

   return progress;
}

static bool volcanic_is_plain_temp32(pco_ref ref, unsigned *idx_out)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(ref) != 1U || pco_ref_get_bits(ref) != 32U ||
       ref.elem != 0U || pco_ref_has_mods_set(ref))
      return false;
   if (idx_out)
      *idx_out = ref.val;
   return true;
}

static unsigned volcanic_ref_dwords(pco_ref ref)
{
   return MAX2(pco_ref_get_chans(ref), 1U) *
          DIV_ROUND_UP(pco_ref_get_bits(ref), 32U);
}

static bool volcanic_ref_touches_temp(pco_ref ref, unsigned idx)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP)
      return false;
   unsigned dwords = volcanic_ref_dwords(ref);
   return idx >= ref.val && idx < ref.val + dwords;
}

static bool volcanic_instr_reads_temp(const pco_instr *instr, unsigned idx)
{
   pco_foreach_instr_src (src, instr) {
      if (volcanic_ref_touches_temp(*src, idx))
         return true;
   }
   return false;
}

static bool volcanic_instr_exec_matches(const pco_instr *a, const pco_instr *b)
{
   return pco_instr_has_default_exec(a) && pco_instr_has_default_exec(b);
}

static bool volcanic_instr_is_safe_sync_def_for_mbyp_fold(const pco_instr *def)
{
   if ((pco_instr_has_rpt(def) && pco_instr_get_rpt(def) != 1U) ||
       (pco_instr_has_olchk(def) && pco_instr_get_olchk(def)) ||
       (pco_instr_has_end(def) && pco_instr_get_end(def)) ||
       (pco_instr_has_atom(def) && pco_instr_get_atom(def)) ||
       def->num_dests != 1U)
      return false;

   switch (def->op) {
   case PCO_OP_PSEL:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_FFLR:
   case PCO_OP_FFRC:
   case PCO_OP_FCEIL:
   case PCO_OP_FNEG:
   case PCO_OP_FABS:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FSQRT:
   case PCO_OP_FEXP:
   case PCO_OP_FLOG:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_UNPCK:
   case PCO_OP_PCK:
   case PCO_OP_BCMP:
   case PCO_OP_SCMP:
   case PCO_OP_MOVI32:
   case PCO_OP_MBYP:
      return true;
   default:
      return false;
   }
}

static bool volcanic_instr_is_safe_async_def_for_mbyp_fold(const pco_instr *def,
                                                           unsigned *drc_out)
{
   if ((pco_instr_has_rpt(def) && pco_instr_get_rpt(def) != 1U) ||
       (pco_instr_has_olchk(def) && pco_instr_get_olchk(def)) ||
       (pco_instr_has_end(def) && pco_instr_get_end(def)) ||
       (pco_instr_has_atom(def) && pco_instr_get_atom(def)) ||
       def->num_dests != 1U || def->num_srcs < 1U ||
       !pco_ref_is_drc(def->src[0]))
      return false;

   switch (def->op) {
   case PCO_OP_LD:
      if (def->num_srcs < 2U || !pco_ref_is_imm(def->src[1]) ||
          pco_ref_get_imm(def->src[1]) != 1U)
         return false;
      break;
   case PCO_OP_FITR:
      if (def->num_srcs < 3U || !pco_ref_is_imm(def->src[2]) ||
          pco_ref_get_imm(def->src[2]) != 1U)
         return false;
      break;
   case PCO_OP_FITRP:
      if (def->num_srcs < 4U || !pco_ref_is_imm(def->src[3]) ||
          pco_ref_get_imm(def->src[3]) != 1U)
         return false;
      break;
   case PCO_OP_SMP:
      if (pco_ref_get_chans(def->dest[0]) != 1U)
         return false;
      break;
   default:
      return false;
   }

   if (drc_out)
      *drc_out = pco_ref_get_drc(def->src[0]);
   return true;
}

static bool volcanic_instr_is_cf_or_side_effect(const pco_instr *instr)
{
   if (pco_op_info[instr->op].has_target_cf_node)
      return true;

   switch (instr->op) {
   case PCO_OP_BR:
   case PCO_OP_BR_NEXT:
   case PCO_OP_BR_SKIP_NEXT:
   case PCO_OP_BREAK:
   case PCO_OP_CONTINUE:
   case PCO_OP_CNDST:
   case PCO_OP_CNDEF:
   case PCO_OP_CNDSM:
   case PCO_OP_CNDLT:
   case PCO_OP_CNDEND:
   case PCO_OP_NOP:
   case PCO_OP_FENCE:
   case PCO_OP_MUTEX:
   case PCO_OP_VOTE:
      return true;
   default:
      return false;
   }
}

static bool volcanic_instr_touches_temp_dest(const pco_instr *instr,
                                             unsigned idx)
{
   for (unsigned d = 0U; d < instr->num_dests; ++d) {
      if (!pco_ref_is_null(instr->dest[d]) &&
          volcanic_ref_touches_temp(instr->dest[d], idx))
         return true;
   }
   return false;
}

static bool volcanic_instr_is_async_drc_writer(const pco_instr *instr,
                                               unsigned *drc_out)
{
   switch (instr->op) {
   case PCO_OP_LD:
   case PCO_OP_LD_BUFFER:
   case PCO_OP_LD_BOUNDED:
   case PCO_OP_LD_BLOCK:
   case PCO_OP_LD_LOCAL:
   case PCO_OP_LD_REGBL:
   case PCO_OP_ST:
   case PCO_OP_ST32:
   case PCO_OP_ST32_BUFFER:
   case PCO_OP_ST32_REGBL:
   case PCO_OP_ST_LOCAL:
   case PCO_OP_ST_REGBL:
   case PCO_OP_ST_TILED:
   case PCO_OP_FITR:
   case PCO_OP_FITRP:
   case PCO_OP_SMP:
   case PCO_OP_SMP_WRT:
   case PCO_OP_SMP_DYNIDX:
   case PCO_OP_SMP_WRT_DYNIDX:
   case PCO_OP_ATOMIC:
   case PCO_OP_ATOMIC_LOCAL:
      if (instr->num_srcs >= 1U && pco_ref_is_drc(instr->src[0])) {
         if (drc_out)
            *drc_out = pco_ref_get_drc(instr->src[0]);
         return true;
      }
      return true;
   default:
      return false;
   }
}

static bool volcanic_no_pending_async_write_to_dst(const pco_instr *def,
                                                   unsigned dst_idx)
{
   unsigned waited_drc_mask = 0U;
   for (const pco_instr *scan = pco_prev_instr((pco_instr *)def);
        scan && scan->parent_block == def->parent_block;
        scan = pco_prev_instr((pco_instr *)scan)) {
      if (scan->op == PCO_OP_WDF && scan->num_srcs >= 1U &&
          pco_ref_is_drc(scan->src[0])) {
         waited_drc_mask |= (1U << pco_ref_get_drc(scan->src[0]));
         continue;
      }

      unsigned drc = ~0U;
      if (volcanic_instr_is_async_drc_writer(scan, &drc) &&
          volcanic_instr_touches_temp_dest(scan, dst_idx)) {
         if (drc == ~0U || !(waited_drc_mask & (1U << drc)))
            return false;
      }
   }
   return true;
}

static bool volcanic_instr_can_fold_into_mbyp(const pco_instr *def,
                                              const pco_instr *mbyp,
                                              unsigned dst_idx,
                                              unsigned tmp_idx)
{
   if (!def || def->parent_block != mbyp->parent_block ||
       !volcanic_instr_exec_matches(def, mbyp))
      return false;

   unsigned d_tmp = 0U;
   if (!volcanic_is_plain_temp32(def->dest[0], &d_tmp) || d_tmp != tmp_idx)
      return false;

   if (volcanic_instr_reads_temp(def, dst_idx))
      return false;

   unsigned async_drc = ~0U;
   bool is_async = false;
   if (volcanic_instr_is_safe_sync_def_for_mbyp_fold(def)) {
      is_async = false;
   } else if (volcanic_instr_is_safe_async_def_for_mbyp_fold(def, &async_drc)) {
      is_async = true;
   } else {
      return false;
   }

   bool saw_drc_wait = !is_async;
   for (const pco_instr *scan = pco_next_instr((pco_instr *)def);
        scan && scan != mbyp;
        scan = pco_next_instr((pco_instr *)scan)) {
      if (scan->parent_block != mbyp->parent_block)
         return false;
      if (scan->op == PCO_OP_WDF) {
         if (is_async && scan->num_srcs >= 1U && pco_ref_is_drc(scan->src[0]) &&
             pco_ref_get_drc(scan->src[0]) == async_drc)
            saw_drc_wait = true;
         continue;
      }
      if (volcanic_instr_is_cf_or_side_effect(scan))
         return false;
      if (!pco_instr_has_default_exec(scan))
         return false;
      if ((pco_instr_has_rpt(scan) && pco_instr_get_rpt(scan) != 1U) ||
          (pco_instr_has_olchk(scan) && pco_instr_get_olchk(scan)) ||
          (pco_instr_has_end(scan) && pco_instr_get_end(scan)) ||
          (pco_instr_has_atom(scan) && pco_instr_get_atom(scan)))
         return false;
      if (volcanic_instr_reads_temp(scan, tmp_idx) ||
          volcanic_instr_touches_temp_dest(scan, tmp_idx) ||
          volcanic_instr_reads_temp(scan, dst_idx) ||
          volcanic_instr_touches_temp_dest(scan, dst_idx))
         return false;
   }

   if (!saw_drc_wait)
      return false;
   if (is_async && !volcanic_no_pending_async_write_to_dst(def, dst_idx))
      return false;

   return true;
}

static void mbyp_bitset_add_temp_ref(BITSET_WORD *set,
                                     unsigned num_temps,
                                     pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP)
      return;
   unsigned dwords = volcanic_ref_dwords(ref);
   for (unsigned c = 0U; c < dwords; ++c) {
      unsigned t = ref.val + c;
      if (t < num_temps)
         BITSET_SET(set, t);
   }
}

static void mbyp_record_instr_liveness(const pco_instr *instr,
                                       unsigned num_temps,
                                       BITSET_WORD *live)
{
   if (instr->num_dests == 1U && pco_instr_has_default_exec(instr) &&
       (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) == 1U)) {
      unsigned d_idx = 0U;
      if (volcanic_is_plain_temp32(instr->dest[0], &d_idx) &&
          d_idx < num_temps)
         BITSET_CLEAR(live, d_idx);
   }

   pco_foreach_instr_src (src, instr)
      mbyp_bitset_add_temp_ref(live, num_temps, *src);
}

struct mbyp_block_info {
   pco_block *block;
   struct util_dynarray succs;
   BITSET_WORD *use;
   BITSET_WORD *kill;
   BITSET_WORD *live_in;
   BITSET_WORD *live_out;
};

struct mbyp_cfg {
   void *mem_ctx;
   struct mbyp_block_info *blocks;
   unsigned num_blocks;
   unsigned *blk_idx_map;
   unsigned blk_idx_cap;
   unsigned num_temps;
   unsigned words;
};

static unsigned mbyp_cf_list_first_block(const struct mbyp_cfg *cfg,
                                         const struct list_head *list)
{
   list_for_each_entry (pco_cf_node, cn, list, link) {
      if (cn->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_block *b = pco_cf_node_as_block(cn);
         if (b->index < cfg->blk_idx_cap)
            return cfg->blk_idx_map[b->index];
         return ~0U;
      } else if (cn->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *pif = pco_cf_node_as_if(cn);
         unsigned idx = mbyp_cf_list_first_block(cfg, &pif->prologue);
         if (idx != ~0U)
            return idx;
         idx = mbyp_cf_list_first_block(cfg, &pif->then_body);
         if (idx != ~0U)
            return idx;
         idx = mbyp_cf_list_first_block(cfg, &pif->interlogue);
         if (idx != ~0U)
            return idx;
         idx = mbyp_cf_list_first_block(cfg, &pif->else_body);
         if (idx != ~0U)
            return idx;
         idx = mbyp_cf_list_first_block(cfg, &pif->epilogue);
         if (idx != ~0U)
            return idx;
      } else if (cn->type == PCO_CF_NODE_TYPE_LOOP) {
         pco_loop *lp = pco_cf_node_as_loop(cn);
         unsigned idx = mbyp_cf_list_first_block(cfg, &lp->prologue);
         if (idx != ~0U)
            return idx;
         idx = mbyp_cf_list_first_block(cfg, &lp->body);
         if (idx != ~0U)
            return idx;
         idx = mbyp_cf_list_first_block(cfg, &lp->interlogue);
         if (idx != ~0U)
            return idx;
         idx = mbyp_cf_list_first_block(cfg, &lp->epilogue);
         if (idx != ~0U)
            return idx;
      }
   }
   return ~0U;
}

static unsigned mbyp_cf_node_entry(const struct mbyp_cfg *cfg,
                                   pco_cf_node *cn)
{
   if (!cn)
      return ~0U;
   if (cn->type == PCO_CF_NODE_TYPE_BLOCK) {
      const pco_block *b = pco_cf_node_as_block(cn);
      return (b->index < cfg->blk_idx_cap) ? cfg->blk_idx_map[b->index] : ~0U;
   }
   if (cn->type == PCO_CF_NODE_TYPE_IF) {
      const pco_if *pif = pco_cf_node_as_if(cn);
      unsigned idx = mbyp_cf_list_first_block(cfg, &pif->prologue);
      if (idx == ~0U)
         idx = mbyp_cf_list_first_block(cfg, &pif->then_body);
      if (idx == ~0U)
         idx = mbyp_cf_list_first_block(cfg, &pif->interlogue);
      if (idx == ~0U)
         idx = mbyp_cf_list_first_block(cfg, &pif->else_body);
      if (idx == ~0U)
         idx = mbyp_cf_list_first_block(cfg, &pif->epilogue);
      return idx;
   }
   if (cn->type == PCO_CF_NODE_TYPE_LOOP) {
      const pco_loop *lp = pco_cf_node_as_loop(cn);
      unsigned idx = mbyp_cf_list_first_block(cfg, &lp->prologue);
      if (idx == ~0U)
         idx = mbyp_cf_list_first_block(cfg, &lp->body);
      if (idx == ~0U)
         idx = mbyp_cf_list_first_block(cfg, &lp->interlogue);
      if (idx == ~0U)
         idx = mbyp_cf_list_first_block(cfg, &lp->epilogue);
      return idx;
   }
   return ~0U;
}

static void mbyp_add_succ(struct mbyp_cfg *cfg, unsigned from, unsigned to)
{
   if (from == ~0U || to == ~0U || from >= cfg->num_blocks ||
       to >= cfg->num_blocks)
      return;
   struct util_dynarray *succs = &cfg->blocks[from].succs;
   util_dynarray_foreach (succs, unsigned, s) {
      if (*s == to)
         return;
   }
   util_dynarray_append_typed(succs, unsigned, to);
}

static unsigned mbyp_next_entry_after(const struct mbyp_cfg *cfg,
                                      const struct list_head *list,
                                      const pco_cf_node *node,
                                      unsigned fallback)
{
   for (struct list_head *lh = node->link.next; lh != list; lh = lh->next) {
      pco_cf_node *nxt = list_entry(lh, pco_cf_node, link);
      unsigned idx = mbyp_cf_node_entry(cfg, nxt);
      if (idx != ~0U)
         return idx;
   }
   return fallback;
}

static void mbyp_add_list_exit_succ(struct mbyp_cfg *cfg,
                                    const struct list_head *list,
                                    unsigned succ_idx)
{
   if (list_is_empty(list) || succ_idx == ~0U)
      return;
   pco_cf_node *last = list_last_entry(list, pco_cf_node, link);
   if (last->type == PCO_CF_NODE_TYPE_BLOCK) {
      pco_block *lb = pco_cf_node_as_block(last);
      if (lb->index < cfg->blk_idx_cap)
         mbyp_add_succ(cfg, cfg->blk_idx_map[lb->index], succ_idx);
   } else if (last->type == PCO_CF_NODE_TYPE_IF) {
      pco_if *pif = pco_cf_node_as_if(last);
      if (!list_is_empty(&pif->epilogue)) {
         mbyp_add_list_exit_succ(cfg, &pif->epilogue, succ_idx);
      } else {
         if (!list_is_empty(&pif->then_body))
            mbyp_add_list_exit_succ(cfg, &pif->then_body, succ_idx);
         else
            mbyp_add_list_exit_succ(cfg, &pif->prologue, succ_idx);
         if (!list_is_empty(&pif->else_body))
            mbyp_add_list_exit_succ(cfg, &pif->else_body, succ_idx);
         else if (!list_is_empty(&pif->interlogue))
            mbyp_add_list_exit_succ(cfg, &pif->interlogue, succ_idx);
         else if (list_is_empty(&pif->then_body))
            mbyp_add_list_exit_succ(cfg, &pif->prologue, succ_idx);
      }
   } else if (last->type == PCO_CF_NODE_TYPE_LOOP) {
      pco_loop *lp = pco_cf_node_as_loop(last);
      if (!list_is_empty(&lp->epilogue))
         mbyp_add_list_exit_succ(cfg, &lp->epilogue, succ_idx);
      else if (!list_is_empty(&lp->interlogue))
         mbyp_add_list_exit_succ(cfg, &lp->interlogue, succ_idx);
      else
         mbyp_add_list_exit_succ(cfg, &lp->body, succ_idx);
   }
}

static void mbyp_build_cf_edges(struct mbyp_cfg *cfg,
                                const struct list_head *list,
                                unsigned after_idx,
                                unsigned break_idx,
                                unsigned cont_idx)
{
   list_for_each_entry (pco_cf_node, cn, list, link) {
      unsigned nxt = mbyp_next_entry_after(cfg, list, cn, after_idx);
      if (cn->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_block *b = pco_cf_node_as_block(cn);
         unsigned bi = (b->index < cfg->blk_idx_cap) ? cfg->blk_idx_map[b->index] : ~0U;
         if (bi == ~0U)
            continue;
         bool has_end = false;
         pco_foreach_instr_in_block (instr, b) {
            if (pco_op_info[instr->op].has_target_cf_node &&
                instr->target_cf_node) {
               mbyp_add_succ(cfg, bi,
                             mbyp_cf_node_entry(cfg, instr->target_cf_node));
            }
            if (instr->op == PCO_OP_BREAK)
               mbyp_add_succ(cfg, bi, break_idx);
            else if (instr->op == PCO_OP_CONTINUE)
               mbyp_add_succ(cfg, bi, cont_idx);
            if (pco_instr_has_end(instr) && pco_instr_get_end(instr))
               has_end = true;
         }
         if (!has_end)
            mbyp_add_succ(cfg, bi, nxt);
      } else if (cn->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *pif = pco_cf_node_as_if(cn);
         unsigned epi = mbyp_cf_list_first_block(cfg, &pif->epilogue);
         unsigned join = (epi != ~0U) ? epi : nxt;
         unsigned else_e = mbyp_cf_list_first_block(cfg, &pif->else_body);
         unsigned inter_e = mbyp_cf_list_first_block(cfg, &pif->interlogue);
         unsigned then_e = mbyp_cf_list_first_block(cfg, &pif->then_body);
         unsigned alt = (inter_e != ~0U) ? inter_e :
                        (else_e != ~0U) ? else_e : join;
         unsigned pro_nxt = (then_e != ~0U) ? then_e : alt;

         mbyp_build_cf_edges(cfg, &pif->prologue, pro_nxt, break_idx, cont_idx);
         /* Connect prologue directly to alt as well for skipped then_body. */
         if (!list_is_empty(&pif->prologue) && then_e != ~0U && alt != ~0U) {
            pco_cf_node *last = list_last_entry(&pif->prologue, pco_cf_node, link);
            if (last->type == PCO_CF_NODE_TYPE_BLOCK) {
               pco_block *lb = pco_cf_node_as_block(last);
               if (lb->index < cfg->blk_idx_cap)
                  mbyp_add_succ(cfg, cfg->blk_idx_map[lb->index], alt);
            }
         }
         mbyp_build_cf_edges(cfg, &pif->then_body, join, break_idx, cont_idx);
         mbyp_build_cf_edges(cfg, &pif->interlogue,
                             (else_e != ~0U) ? else_e : join,
                             break_idx, cont_idx);
         mbyp_build_cf_edges(cfg, &pif->else_body, join, break_idx, cont_idx);
         mbyp_build_cf_edges(cfg, &pif->epilogue, nxt, break_idx, cont_idx);
      } else if (cn->type == PCO_CF_NODE_TYPE_LOOP) {
         pco_loop *lp = pco_cf_node_as_loop(cn);
         unsigned epi = mbyp_cf_list_first_block(cfg, &lp->epilogue);
         unsigned lp_exit = (epi != ~0U) ? epi : nxt;
         unsigned inter_e = mbyp_cf_list_first_block(cfg, &lp->interlogue);
         unsigned body_e = mbyp_cf_list_first_block(cfg, &lp->body);
         unsigned lp_cont = (inter_e != ~0U) ? inter_e : body_e;
         unsigned pro_nxt = (body_e != ~0U) ? body_e : lp_cont;

         mbyp_build_cf_edges(cfg, &lp->prologue,
                             (pro_nxt != ~0U) ? pro_nxt : lp_exit,
                             lp_exit, lp_cont);
         mbyp_build_cf_edges(cfg, &lp->body,
                             (inter_e != ~0U) ? inter_e : body_e,
                             lp_exit, lp_cont);
         mbyp_build_cf_edges(cfg, &lp->interlogue,
                             (body_e != ~0U) ? body_e : lp_exit,
                             lp_exit, lp_cont);
         /* Back-edge and exit from loop interlogue/body tail. */
         if (!list_is_empty(&lp->interlogue) && lp_exit != ~0U) {
            mbyp_add_list_exit_succ(cfg, &lp->interlogue, lp_exit);
         } else if (inter_e == ~0U && !list_is_empty(&lp->body) &&
                    lp_exit != ~0U) {
            mbyp_add_list_exit_succ(cfg, &lp->body, lp_exit);
         }
         mbyp_build_cf_edges(cfg, &lp->epilogue, nxt, break_idx, cont_idx);
      }
   }
}

static void mbyp_collect_blocks(struct util_dynarray *blocks,
                                const struct list_head *list)
{
   list_for_each_entry (pco_cf_node, cn, list, link) {
      if (cn->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_block *b = pco_cf_node_as_block(cn);
         util_dynarray_append_typed(blocks, pco_block *, b);
      } else if (cn->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *pif = pco_cf_node_as_if(cn);
         mbyp_collect_blocks(blocks, &pif->prologue);
         mbyp_collect_blocks(blocks, &pif->then_body);
         mbyp_collect_blocks(blocks, &pif->interlogue);
         mbyp_collect_blocks(blocks, &pif->else_body);
         mbyp_collect_blocks(blocks, &pif->epilogue);
      } else if (cn->type == PCO_CF_NODE_TYPE_LOOP) {
         pco_loop *lp = pco_cf_node_as_loop(cn);
         mbyp_collect_blocks(blocks, &lp->prologue);
         mbyp_collect_blocks(blocks, &lp->body);
         mbyp_collect_blocks(blocks, &lp->interlogue);
         mbyp_collect_blocks(blocks, &lp->epilogue);
      }
   }
}

static bool mbyp_compute_liveness(struct mbyp_cfg *cfg, pco_func *func)
{
   struct util_dynarray block_list;
   util_dynarray_init(&block_list, cfg->mem_ctx);
   mbyp_collect_blocks(&block_list, &func->body);

   unsigned num_temps = 0U;
   unsigned num_blocks = util_dynarray_num_elements(&block_list, pco_block *);
   util_dynarray_foreach (&block_list, pco_block *, pb) {
      pco_block *block = *pb;
      pco_foreach_instr_in_block (instr, block) {
         pco_foreach_instr_src (src, instr) {
            if (pco_ref_is_idx_reg(*src))
               return false;
            if (pco_ref_is_reg(*src) &&
                pco_ref_get_reg_class(*src) == PCO_REG_CLASS_TEMP) {
               unsigned end = src->val + volcanic_ref_dwords(*src);
               if (end > num_temps)
                  num_temps = end;
            }
         }
         for (unsigned d = 0U; d < instr->num_dests; ++d) {
            pco_ref dst = instr->dest[d];
            if (!pco_ref_is_null(dst) && pco_ref_is_idx_reg(dst))
               return false;
            if (!pco_ref_is_null(dst) && pco_ref_is_reg(dst) &&
                pco_ref_get_reg_class(dst) == PCO_REG_CLASS_TEMP) {
               unsigned end = dst.val + volcanic_ref_dwords(dst);
               if (end > num_temps)
                  num_temps = end;
            }
         }
      }
   }
   if (!num_blocks || !num_temps || num_temps > 512U)
      return false;

   cfg->num_blocks = num_blocks;
   cfg->num_temps = num_temps;
   cfg->words = BITSET_WORDS(num_temps);
   cfg->blk_idx_cap = MAX2(func->next_block, 1U);
   cfg->blk_idx_map = ralloc_array(cfg->mem_ctx, unsigned, cfg->blk_idx_cap);
   for (unsigned i = 0U; i < cfg->blk_idx_cap; ++i)
      cfg->blk_idx_map[i] = ~0U;

   cfg->blocks = rzalloc_array(cfg->mem_ctx, struct mbyp_block_info, num_blocks);
   unsigned bi = 0U;
   util_dynarray_foreach (&block_list, pco_block *, pb) {
      pco_block *block = *pb;
      struct mbyp_block_info *info = &cfg->blocks[bi];
      info->block = block;
      util_dynarray_init(&info->succs, cfg->mem_ctx);
      info->use = rzalloc_array(cfg->mem_ctx, BITSET_WORD, cfg->words);
      info->kill = rzalloc_array(cfg->mem_ctx, BITSET_WORD, cfg->words);
      info->live_in = rzalloc_array(cfg->mem_ctx, BITSET_WORD, cfg->words);
      info->live_out = rzalloc_array(cfg->mem_ctx, BITSET_WORD, cfg->words);
      if (block->index < cfg->blk_idx_cap)
         cfg->blk_idx_map[block->index] = bi;

      pco_foreach_instr_in_block (instr, block) {
         pco_foreach_instr_src (src, instr) {
            if (!pco_ref_is_reg(*src) ||
                pco_ref_get_reg_class(*src) != PCO_REG_CLASS_TEMP)
               continue;
            unsigned dwords = volcanic_ref_dwords(*src);
            for (unsigned c = 0U; c < dwords; ++c) {
               unsigned t = src->val + c;
               if (t < num_temps && !BITSET_TEST(info->kill, t))
                  BITSET_SET(info->use, t);
            }
         }
         if (instr->num_dests == 1U && pco_instr_has_default_exec(instr) &&
             (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) == 1U)) {
            unsigned d_idx = 0U;
            if (volcanic_is_plain_temp32(instr->dest[0], &d_idx) &&
                d_idx < num_temps)
               BITSET_SET(info->kill, d_idx);
         }
      }
      bi++;
   }

   mbyp_build_cf_edges(cfg, &func->body, ~0U, ~0U, ~0U);

   BITSET_WORD *new_in = rzalloc_array(cfg->mem_ctx, BITSET_WORD, cfg->words);
   BITSET_WORD *new_out = rzalloc_array(cfg->mem_ctx, BITSET_WORD, cfg->words);
   bool changed = true;
   while (changed) {
      changed = false;
      for (int i = (int)num_blocks - 1; i >= 0; --i) {
         struct mbyp_block_info *info = &cfg->blocks[i];
         memset(new_out, 0, cfg->words * sizeof(BITSET_WORD));
         util_dynarray_foreach (&info->succs, unsigned, s) {
            for (unsigned w = 0U; w < cfg->words; ++w)
               new_out[w] |= cfg->blocks[*s].live_in[w];
         }
         bool diff = false;
         for (unsigned w = 0U; w < cfg->words; ++w) {
            new_in[w] = info->use[w] | (new_out[w] & ~info->kill[w]);
            if (new_out[w] != info->live_out[w] ||
                new_in[w] != info->live_in[w])
               diff = true;
         }
         if (diff) {
            memcpy(info->live_out, new_out, cfg->words * sizeof(BITSET_WORD));
            memcpy(info->live_in, new_in, cfg->words * sizeof(BITSET_WORD));
            changed = true;
         }
      }
   }

   return true;
}

static bool volcanic_temp_dest_clobbers(const pco_instr *instr, unsigned idx);

static void volcanic_mark_temp_live(pco_instr *instr, unsigned reg)
{
   if (reg < 128U)
      instr->live_temps_mask[reg >> 6] |= 1ULL << (reg & 63U);
   if (!instr->live_temps)
      return;
   instr->live_temps = MAX2(instr->live_temps, reg + 1U);
}

static bool volcanic_fold_post_ra_mbyps(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      bool iter_progress;
      unsigned iters = 0U;
      do {
         iter_progress = false;
         void *mem_ctx = ralloc_context(NULL);
         struct mbyp_cfg cfg = { .mem_ctx = mem_ctx };
         if (!mbyp_compute_liveness(&cfg, func)) {
            ralloc_free(mem_ctx);
            break;
         }

         BITSET_WORD *live =
            rzalloc_array(mem_ctx, BITSET_WORD, cfg.words);
         for (unsigned bi = 0U; bi < cfg.num_blocks; ++bi) {
            struct mbyp_block_info *info = &cfg.blocks[bi];
            pco_block *block = info->block;
            memcpy(live, info->live_out, cfg.words * sizeof(BITSET_WORD));

            pco_instr *mbyp = list_is_empty(&block->instrs)
                                 ? NULL
                                 : list_last_entry(&block->instrs, pco_instr, link);
            while (mbyp) {
               pco_instr *prev_step = (mbyp->link.prev != &block->instrs)
                                         ? list_entry(mbyp->link.prev, pco_instr, link)
                                         : NULL;
               if (mbyp->op == PCO_OP_MBYP && mbyp->num_dests == 1U &&
                   mbyp->num_srcs == 1U &&
                   (!pco_instr_has_rpt(mbyp) || pco_instr_get_rpt(mbyp) == 1U) &&
                   (!pco_instr_has_olchk(mbyp) || !pco_instr_get_olchk(mbyp)) &&
                   (!pco_instr_has_end(mbyp) || !pco_instr_get_end(mbyp))) {
                  unsigned dst_idx = 0U, tmp_idx = 0U;
                  if (volcanic_is_plain_temp32(mbyp->dest[0], &dst_idx) &&
                      volcanic_is_plain_temp32(mbyp->src[0], &tmp_idx) &&
                      dst_idx != tmp_idx &&
                      tmp_idx < cfg.num_temps &&
                      dst_idx < cfg.num_temps &&
                      !BITSET_TEST(live, tmp_idx)) {
                     pco_instr *def = prev_step;
                     unsigned steps = 0U;
                     while (def && steps < 32U) {
                        unsigned d_tmp = 0U;
                        if (def->num_dests == 1U &&
                            volcanic_is_plain_temp32(def->dest[0], &d_tmp) &&
                            d_tmp == tmp_idx)
                           break;
                        if (volcanic_instr_is_cf_or_side_effect(def) ||
                            volcanic_instr_reads_temp(def, tmp_idx) ||
                            volcanic_instr_touches_temp_dest(def, tmp_idx) ||
                            volcanic_instr_reads_temp(def, dst_idx) ||
                            volcanic_instr_touches_temp_dest(def, dst_idx)) {
                           def = NULL;
                           break;
                        }
                        def = (def->link.prev != &block->instrs)
                                 ? list_entry(def->link.prev, pco_instr, link)
                                 : NULL;
                        steps++;
                     }

                     if (def && def->parent_block == block && steps < 32U &&
                         volcanic_instr_can_fold_into_mbyp(def, mbyp,
                                                           dst_idx, tmp_idx)) {
                        def->dest[0] = pco_ref_reset_mods(mbyp->dest[0]);
                        for (pco_instr *m = pco_next_instr(def);
                             m && m->parent_block == block && m != mbyp;
                             m = pco_next_instr(m)) {
                           volcanic_mark_temp_live(m, dst_idx);
                           if (m->live_temps && tmp_idx < 128U)
                              m->live_temps_mask[tmp_idx >> 6] &=
                                 ~(1ULL << (tmp_idx & 63U));
                        }
                        pco_instr_delete(mbyp);
                        /* Skipping liveness update for the deleted mbyp keeps
                         * `live` exact (dst stays live across [def, mbyp), tmp
                         * stays dead).
                         */
                        iter_progress = true;
                        progress = true;
                        mbyp = prev_step;
                        continue;
                     }
                  }
               }

               mbyp_record_instr_liveness(mbyp, cfg.num_temps, live);
               mbyp = prev_step;
            }
         }

         ralloc_free(mem_ctx);
      } while (iter_progress && ++iters < 8U);
   }

   return progress;
}

struct mbyp_val_entry {
   uint32_t kind; /* 1=temp, 2=shared, 3=vtxin, 4=coeff, 5=const, 6=imm */
   uint32_t key;
   uint64_t id;
};

static bool mbyp_val_key(pco_ref ref, uint32_t *kind_out, uint32_t *key_out)
{
   if (pco_ref_get_bits(ref) != 32U || pco_ref_get_chans(ref) != 1U ||
       pco_ref_has_mods_set(ref))
      return false;

   if (pco_ref_is_imm(ref)) {
      *kind_out = 6U;
      *key_out = pco_ref_get_imm(ref);
      return true;
   }
   if (!pco_ref_is_reg(ref))
      return false;
   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_TEMP:
      *kind_out = 1U;
      *key_out = ref.val;
      return true;
   case PCO_REG_CLASS_SHARED:
      *kind_out = 2U;
      *key_out = ref.val;
      return true;
   case PCO_REG_CLASS_VTXIN:
      *kind_out = 3U;
      *key_out = ref.val;
      return true;
   case PCO_REG_CLASS_COEFF:
      *kind_out = 4U;
      *key_out = ref.val;
      return true;
   case PCO_REG_CLASS_CONST:
      *kind_out = 5U;
      *key_out = ref.val;
      return true;
   case PCO_REG_CLASS_VOLCANIC_CONST:
      *kind_out = 7U;
      *key_out = ref.val;
      return true;
   default:
      return false;
   }
}

static uint64_t mbyp_val_get(struct mbyp_val_entry *tab, unsigned *cnt,
                             unsigned cap, uint64_t *next_id,
                             uint32_t kind, uint32_t key)
{
   for (unsigned i = 0U; i < *cnt; ++i) {
      if (tab[i].kind == kind && tab[i].key == key)
         return tab[i].id;
   }
   uint64_t id = (*next_id)++;
   if (*cnt < cap)
      tab[(*cnt)++] = (struct mbyp_val_entry){ .kind = kind, .key = key, .id = id };
   return id;
}

static void mbyp_val_set(struct mbyp_val_entry *tab, unsigned *cnt,
                         unsigned cap, uint32_t kind, uint32_t key, uint64_t id)
{
   for (unsigned i = 0U; i < *cnt; ++i) {
      if (tab[i].kind == kind && tab[i].key == key) {
         tab[i].id = id;
         return;
      }
   }
   if (*cnt < cap)
      tab[(*cnt)++] = (struct mbyp_val_entry){ .kind = kind, .key = key, .id = id };
}

static void mbyp_val_clobber_kind_range(struct mbyp_val_entry *tab, unsigned *cnt,
                                        uint32_t kind, uint32_t start,
                                        unsigned count)
{
   unsigned i = 0U;
   while (i < *cnt) {
      if (tab[i].kind == kind &&
          tab[i].key >= start && tab[i].key < start + count) {
         tab[i] = tab[--(*cnt)];
         continue;
      }
      i++;
   }
}

static bool mbyp_val_clobber_dests(struct mbyp_val_entry *tab, unsigned *cnt,
                                   const pco_instr *instr)
{
   unsigned extra = 1U;
   switch (instr->op) {
   case PCO_OP_LD:
   case PCO_OP_LD_BOUNDED:
   case PCO_OP_LD_BUFFER:
   case PCO_OP_LD_BLOCK:
   case PCO_OP_LD_REGBL:
      if (instr->num_srcs < 2U || !pco_ref_is_imm(instr->src[1]))
         return false;
      extra = MAX2(pco_ref_get_imm(instr->src[1]), 1U);
      break;
   case PCO_OP_LD_LOCAL:
      if (instr->num_srcs < 2U || !pco_ref_is_imm(instr->src[1]))
         return false;
      extra = MAX2(DIV_ROUND_UP(pco_ref_get_imm(instr->src[1]), 32U), 1U);
      break;
   case PCO_OP_FITR:
      if (instr->num_srcs < 3U || !pco_ref_is_imm(instr->src[2]))
         return false;
      extra = MAX2(pco_ref_get_imm(instr->src[2]), 1U);
      break;
   case PCO_OP_FITRP:
      if (instr->num_srcs < 4U || !pco_ref_is_imm(instr->src[3]))
         return false;
      extra = MAX2(pco_ref_get_imm(instr->src[3]), 1U);
      break;
   case PCO_OP_SMP:
      if (instr->num_srcs > 5U && pco_ref_is_imm(instr->src[5])) {
         unsigned chans = pco_ref_get_imm(instr->src[5]);
         extra = (chans >= 1U && chans <= 4U) ? chans : 4U;
      } else {
         extra = 4U;
      }
      break;
   default:
      break;
   }

   unsigned rpt = pco_instr_has_rpt(instr) ? MAX2(pco_instr_get_rpt(instr), 1U) : 1U;
   for (unsigned d = 0U; d < instr->num_dests; ++d) {
      pco_ref dst = instr->dest[d];
      if (pco_ref_is_null(dst))
         continue;
      if (pco_ref_is_idx_reg(dst))
         return false;
      if (!pco_ref_is_reg(dst))
         continue;
      uint32_t kind = 0U;
      switch (pco_ref_get_reg_class(dst)) {
      case PCO_REG_CLASS_TEMP: kind = 1U; break;
      case PCO_REG_CLASS_SHARED: kind = 2U; break;
      case PCO_REG_CLASS_VTXIN: kind = 3U; break;
      case PCO_REG_CLASS_COEFF: kind = 4U; break;
      case PCO_REG_CLASS_CONST: kind = 5U; break;
      case PCO_REG_CLASS_VOLCANIC_CONST: kind = 7U; break;
      default: continue;
      }
      unsigned chans = MAX2(pco_ref_get_chans(dst), 1U);
      unsigned dwords = chans * DIV_ROUND_UP(pco_ref_get_bits(dst), 32U);
      unsigned span = MAX2(dwords, extra) * rpt;
      mbyp_val_clobber_kind_range(tab, cnt, kind, dst.val, span);
   }
   return true;
}

static bool volcanic_elim_redundant_mbyps(pco_shader *shader)
{
   bool progress = false;
   enum { CAP = 512 };

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         struct mbyp_val_entry tab[CAP];
         unsigned cnt = 0U;
         uint64_t next_id = 1U;

         pco_foreach_instr_in_block_safe (instr, block) {
            if (instr->op == PCO_OP_WDF)
               continue;
            if (volcanic_instr_is_cf_or_side_effect(instr)) {
               cnt = 0U;
               continue;
            }
            if ((instr->op == PCO_OP_MBYP || instr->op == PCO_OP_MOV ||
                 instr->op == PCO_OP_MOVI32) &&
                instr->num_dests == 1U &&
                instr->num_srcs == 1U &&
                pco_instr_has_default_exec(instr) &&
                (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) == 1U) &&
                (!pco_instr_has_olchk(instr) || !pco_instr_get_olchk(instr)) &&
                (!pco_instr_has_end(instr) || !pco_instr_get_end(instr)) &&
                (!pco_instr_has_atom(instr) || !pco_instr_get_atom(instr))) {
               uint32_t dk = 0U, dv = 0U, sk = 0U, sv = 0U;
               if (mbyp_val_key(instr->dest[0], &dk, &dv) && dk == 1U &&
                   mbyp_val_key(instr->src[0], &sk, &sv)) {
                  if (sk == 5U || sk == 7U) {
                     uint32_t val = 0U;
                     bool ok = (sk == 5U) ? pco_rogue_const_reg_val(sv, &val)
                                          : (sv < PCO_VOLCANIC_SC_COUNT &&
                                             (val = pco_volcanic_sc_table[sv], true));
                     if (ok) {
                        sk = 6U;
                        sv = val;
                     }
                  }
                  uint64_t sid = mbyp_val_get(tab, &cnt, CAP, &next_id, sk, sv);
                  uint64_t did = mbyp_val_get(tab, &cnt, CAP, &next_id, dk, dv);
                  if (sid == did) {
                     /* Deleting a redundant write extends dv's live range back
                      * to its previous definition (or block entry) so the
                      * encoder cannot pick dv as a scratch/TAP temp in between.
                      */
                     pco_instr *m = (instr->link.prev != &block->instrs)
                                       ? list_entry(instr->link.prev, pco_instr, link)
                                       : NULL;
                     while (m) {
                        volcanic_mark_temp_live(m, dv);
                        if (volcanic_temp_dest_clobbers(m, dv))
                           break;
                        m = (m->link.prev != &block->instrs)
                               ? list_entry(m->link.prev, pco_instr, link)
                               : NULL;
                     }
                     pco_instr_delete(instr);
                     progress = true;
                     continue;
                  }
                  if (cnt >= CAP)
                     mbyp_val_clobber_kind_range(tab, &cnt, dk, dv, 1U);
                  else
                     mbyp_val_set(tab, &cnt, CAP, dk, dv, sid);
                  continue;
               }
            }
            if (!mbyp_val_clobber_dests(tab, &cnt, instr))
               cnt = 0U;
         }
      }
   }

   return progress;
}

/**
 * \brief Post-RA legalization pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
static bool volcanic_temp_dest_clobbers(const pco_instr *instr, unsigned idx)
{
   unsigned extra = 1U;
   switch (instr->op) {
   case PCO_OP_LD:
   case PCO_OP_LD_BOUNDED:
   case PCO_OP_LD_BUFFER:
   case PCO_OP_LD_BLOCK:
   case PCO_OP_LD_REGBL:
      if (instr->num_srcs < 2U || !pco_ref_is_imm(instr->src[1]))
         return true;
      extra = MAX2(pco_ref_get_imm(instr->src[1]), 1U);
      break;
   case PCO_OP_LD_LOCAL:
      if (instr->num_srcs < 2U || !pco_ref_is_imm(instr->src[1]))
         return true;
      extra = MAX2(DIV_ROUND_UP(pco_ref_get_imm(instr->src[1]), 32U), 1U);
      break;
   case PCO_OP_FITR:
      if (instr->num_srcs < 3U || !pco_ref_is_imm(instr->src[2]))
         return true;
      extra = MAX2(pco_ref_get_imm(instr->src[2]), 1U);
      break;
   case PCO_OP_FITRP:
      if (instr->num_srcs < 4U || !pco_ref_is_imm(instr->src[3]))
         return true;
      extra = MAX2(pco_ref_get_imm(instr->src[3]), 1U);
      break;
   case PCO_OP_SMP:
      if (instr->num_srcs > 5U && pco_ref_is_imm(instr->src[5])) {
         unsigned chans = pco_ref_get_imm(instr->src[5]);
         extra = (chans >= 1U && chans <= 4U) ? chans : 4U;
      } else {
         extra = 4U;
      }
      break;
   default:
      break;
   }

   unsigned rpt = pco_instr_has_rpt(instr) ? MAX2(pco_instr_get_rpt(instr), 1U) : 1U;
   for (unsigned d = 0U; d < instr->num_dests; ++d) {
      pco_ref dst = instr->dest[d];
      if (pco_ref_is_null(dst))
         continue;
      if (pco_ref_is_idx_reg(dst))
         return true;
      if (!pco_ref_is_reg(dst) ||
          pco_ref_get_reg_class(dst) != PCO_REG_CLASS_TEMP)
         continue;
      unsigned chans = MAX2(pco_ref_get_chans(dst), 1U);
      unsigned dwords = chans * DIV_ROUND_UP(pco_ref_get_bits(dst), 32U);
      unsigned span = MAX2(dwords, extra) * rpt;
      if (idx >= dst.val && idx < dst.val + span)
         return true;
   }
   return false;
}

static bool volcanic_no_pending_async_write_clobber(const pco_instr *def,
                                                    unsigned idx)
{
   unsigned waited_drc_mask = 0U;
   for (const pco_instr *scan = pco_prev_instr((pco_instr *)def);
        scan && scan->parent_block == def->parent_block;
        scan = pco_prev_instr((pco_instr *)scan)) {
      if (scan->op == PCO_OP_WDF && scan->num_srcs >= 1U &&
          pco_ref_is_drc(scan->src[0])) {
         waited_drc_mask |= (1U << pco_ref_get_drc(scan->src[0]));
         continue;
      }

      unsigned drc = ~0U;
      if (volcanic_instr_is_async_drc_writer(scan, &drc) &&
          volcanic_temp_dest_clobbers(scan, idx)) {
         if (drc == ~0U || !(waited_drc_mask & (1U << drc)))
            return false;
      }
   }
   return true;
}

static bool volcanic_can_copyprop_into(const pco_instr *use, unsigned old_idx)
{
   if (volcanic_instr_is_cf_or_side_effect(use) || use->op == PCO_OP_WDF ||
       pco_op_info[use->op].type == PCO_OP_TYPE_PSEUDO)
      return false;
   if ((pco_instr_has_rpt(use) && pco_instr_get_rpt(use) != 1U) ||
       (pco_instr_has_olchk(use) && pco_instr_get_olchk(use)) ||
       (pco_instr_has_end(use) && pco_instr_get_end(use)) ||
       (pco_instr_has_atom(use) && pco_instr_get_atom(use)) ||
       !pco_instr_has_default_exec(use))
      return false;
   for (unsigned s = 0U; s < use->num_srcs; ++s) {
      pco_ref r = use->src[s];
      if (!volcanic_ref_touches_temp(r, old_idx))
         continue;
      if (pco_ref_is_idx_reg(r) || pco_ref_get_chans(r) != 1U ||
          pco_ref_get_bits(r) != 32U || r.elem != 0U)
         return false;
   }
   for (unsigned d = 0U; d < use->num_dests; ++d) {
      if (!pco_ref_is_null(use->dest[d]) &&
          pco_ref_is_idx_reg(use->dest[d]))
         return false;
   }
   return true;
}

/**
 * \brief Propagates local plain 32-bit TEMP->TEMP mbyp copies whose dest dies.
 */
static bool volcanic_copyprop_dead_mbyps(pco_shader *shader)
{
   /* Fast-link GPL stages communicate raw outputs/inputs through reserved
    * TEMP ABI registers that are live across fall-through shader boundaries
    * and invisible to single-shader liveness.
    */
   if (shader->data.volcanic.omit_ctrl_end ||
       (shader->stage == MESA_SHADER_VERTEX && shader->data.vs.gpl_prolog) ||
       (shader->stage == MESA_SHADER_FRAGMENT &&
        (shader->data.fs.gpl_defer_epilogue ||
         shader->data.fs.gpl_epilogue ||
         shader->data.fs.gpl_dual_src_output.count)))
      return false;

   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      void *mem_ctx = ralloc_context(NULL);
      struct mbyp_cfg cfg = { .mem_ctx = mem_ctx };
      if (!mbyp_compute_liveness(&cfg, func)) {
         ralloc_free(mem_ctx);
         continue;
      }

      for (unsigned bi = 0U; bi < cfg.num_blocks; ++bi) {
         struct mbyp_block_info *info = &cfg.blocks[bi];
         pco_block *block = info->block;

         pco_foreach_instr_in_block_safe (mbyp, block) {
            if (mbyp->op != PCO_OP_MBYP || mbyp->num_dests != 1U ||
                mbyp->num_srcs != 1U || !pco_instr_has_default_exec(mbyp) ||
                (pco_instr_has_rpt(mbyp) && pco_instr_get_rpt(mbyp) != 1U) ||
                (pco_instr_has_olchk(mbyp) && pco_instr_get_olchk(mbyp)) ||
                (pco_instr_has_end(mbyp) && pco_instr_get_end(mbyp)) ||
                (pco_instr_has_atom(mbyp) && pco_instr_get_atom(mbyp)))
               continue;

            unsigned dst_idx = 0U, src_idx = 0U;
            if (!volcanic_is_plain_temp32(mbyp->dest[0], &dst_idx) ||
                !volcanic_is_plain_temp32(mbyp->src[0], &src_idx) ||
                dst_idx == src_idx ||
                dst_idx >= cfg.num_temps || src_idx >= cfg.num_temps)
               continue;

            if (!volcanic_no_pending_async_write_clobber(mbyp, src_idx) ||
                !volcanic_no_pending_async_write_clobber(mbyp, dst_idx))
               continue;

            bool ok = true;
            bool dst_killed = false;
            pco_instr *scan = pco_next_instr(mbyp);
            while (scan && scan->parent_block == block) {
               if (scan->op == PCO_OP_WDF) {
                  scan = pco_next_instr(scan);
                  continue;
               }
               if (volcanic_instr_reads_temp(scan, dst_idx)) {
                  if (!volcanic_can_copyprop_into(scan, dst_idx)) {
                     ok = false;
                     break;
                  }
               }
               if (volcanic_temp_dest_clobbers(scan, dst_idx)) {
                  unsigned d_only = 0U;
                  if (scan->num_dests == 1U &&
                      pco_instr_has_default_exec(scan) &&
                      !volcanic_instr_is_async_drc_writer(scan, NULL) &&
                      (!pco_instr_has_rpt(scan) || pco_instr_get_rpt(scan) == 1U) &&
                      volcanic_is_plain_temp32(scan->dest[0], &d_only) &&
                      d_only == dst_idx) {
                     dst_killed = true;
                     break;
                  }
                  ok = false;
                  break;
               }
               if (volcanic_temp_dest_clobbers(scan, src_idx) ||
                   volcanic_instr_is_cf_or_side_effect(scan)) {
                  ok = false;
                  break;
               }
               scan = pco_next_instr(scan);
            }
            if (!ok)
               continue;
            if (!dst_killed && BITSET_TEST(info->live_out, dst_idx))
               continue;

            pco_instr *last_rewritten = NULL;
            scan = pco_next_instr(mbyp);
            while (scan && scan->parent_block == block) {
               if (scan->op != PCO_OP_WDF) {
                  pco_foreach_instr_src (psrc, scan) {
                     if (volcanic_ref_touches_temp(*psrc, dst_idx)) {
                        psrc->val = src_idx;
                        last_rewritten = scan;
                     }
                  }
                  if (volcanic_temp_dest_clobbers(scan, dst_idx))
                     break;
               }
               scan = pco_next_instr(scan);
            }
            if (last_rewritten) {
               for (pco_instr *m = mbyp; m && m->parent_block == block;
                    m = pco_next_instr(m)) {
                  volcanic_mark_temp_live(m, src_idx);
                  if (m == last_rewritten)
                     break;
               }
            }
            pco_instr_delete(mbyp);
            progress = true;
         }
      }
      ralloc_free(mem_ctx);
   }

   return progress;
}

bool pco_post_ra_legalize(pco_shader *shader)
{
   assert(!shader->is_grouped);

   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         progress |= try_legalize(instr);
      }
   }

   const struct pco_op_info *info;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         info = &pco_op_info[instr->op];
         if (info->type == PCO_OP_TYPE_PSEUDO)
            progress |= legalize_pseudo(instr, false);
      }
   }

   if (shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      progress |= volcanic_fold_post_ra_mbyps(shader);
      progress |= volcanic_elim_redundant_mbyps(shader);
      if (volcanic_copyprop_dead_mbyps(shader)) {
         progress = true;
         volcanic_elim_redundant_mbyps(shader);
      }
   }

   shader->is_legalized = true;
   return progress;
}
