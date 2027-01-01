/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_schedule.c
 *
 * \brief PCO instruction scheduling pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_volcanic_isa.h"
#include "util/macros.h"

#include <stdbool.h>
#include <stdlib.h>

static bool is_tile_load(const pco_instr *instr, unsigned sh_base)
{
   return instr && instr->op == PCO_OP_LD_BUFFER &&
          pco_instr_get_mcu_cache_mode_ld(instr) == PCO_MCU_CACHE_MODE_LD_NORMAL &&
          (pco_ref_get_imm(instr->src[1]) == 2 ||
           pco_ref_get_imm(instr->src[1]) == 4 ||
           pco_ref_get_imm(instr->src[1]) == 8) &&
          pco_ref_is_reg(instr->src[2]) &&
          pco_ref_get_reg_class(instr->src[2]) == PCO_REG_CLASS_SHARED &&
          instr->src[2].val == sh_base;
}

static bool is_cached_buffer_load(const pco_instr *instr, unsigned words)
{
   return instr->op == PCO_OP_LD_BUFFER &&
          pco_instr_get_mcu_cache_mode_ld(instr) == PCO_MCU_CACHE_MODE_LD_NORMAL &&
          pco_ref_get_imm(instr->src[1]) == words;
}

static bool is_short_ssbo_load(const pco_instr *instr, unsigned sh_base)
{
   return (is_cached_buffer_load(instr, 2) || is_cached_buffer_load(instr, 4)) &&
          pco_ref_is_reg(instr->src[2]) &&
          pco_ref_get_reg_class(instr->src[2]) == PCO_REG_CLASS_SHARED &&
          instr->src[2].val != sh_base;
}

static bool is_scalar_copy(const pco_instr *instr)
{
   return instr->op == PCO_OP_MBYP && pco_instr_get_rpt(instr) == 1 &&
          pco_instr_has_default_exec(instr) && !pco_instr_get_end(instr) &&
          !pco_instr_get_atom(instr) && !pco_ref_has_mods_set(instr->src[0]);
}

static bool same_virtual_value(pco_ref a, pco_ref b)
{
   return a.type == b.type && a.val == b.val;
}

/* NIR has already made these reads consecutive. Keep every offset live
 * until the batch ends so a later DMA result cannot overwrite it.
 */
static pco_instr *keep_matvec_load_offsets(pco_shader *shader, pco_instr *first)
{
   if (!shader->data.volcanic.matvec_dual_batch)
      return NULL;
   static const unsigned q8[] = { 1, 2, 8 };
   static const unsigned f16[] = { 2, 4, 2 };
   const unsigned *pattern = is_cached_buffer_load(first, 1) ? q8 : f16;
   pco_instr *loads[6];
   pco_instr *instr = first;
   for (unsigned i = 0; i < ARRAY_SIZE(loads); i++) {
      while (instr && instr->parent_block == first->parent_block && instr->op == PCO_OP_COMP)
         instr = pco_next_instr(instr);
      if (!instr || instr->parent_block != first->parent_block ||
          !is_cached_buffer_load(instr, pattern[i % 3]) ||
          !pco_ref_is_reg(instr->src[2]) ||
          pco_ref_get_reg_class(instr->src[2]) != PCO_REG_CLASS_SHARED ||
          instr->src[2].val == shader->data.cs.shmem.start)
         return NULL;
      loads[i] = instr;
      instr = pco_next_instr(instr);
   }

   pco_instr *last = loads[ARRAY_SIZE(loads) - 1];
   pco_builder b = pco_builder_create(last->parent_block->parent_func,
                                      pco_cursor_after_instr(last));
   for (unsigned i = 0; i + 1 < ARRAY_SIZE(loads); i++)
      pco_keep_dma_offset(&b, loads[i]->src[3]);
   return last;
}

static bool keep_dma_load_offsets(pco_shader *shader, unsigned width, bool batch_xyz)
{
   bool progress = false;
   unsigned sh_base = shader->data.cs.shmem.start;
   bool batch_scalars = shader->data.volcanic.schedule_for_pressure;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         for (pco_instr *instr = pco_first_instr(block); instr && instr->parent_block == block;
              instr = pco_next_instr(instr)) {
            pco_instr *matvec_end = keep_matvec_load_offsets(shader, instr);
            if (matvec_end) {
               instr = matvec_end;
               progress = true;
               continue;
            }
            bool scalar = batch_scalars && is_cached_buffer_load(instr, 1);
            bool xyz = batch_xyz && width > 2 && is_cached_buffer_load(instr, 3);
            bool weights = width > 2 && is_cached_buffer_load(instr, 2) &&
                           instr->src[2].val != sh_base;
            bool scale = width > 2 && is_cached_buffer_load(instr, 1) &&
                         instr->src[2].val != sh_base;
            bool staging = shader->data.volcanic.batch_staging_loads &&
                           is_cached_buffer_load(instr, 1) &&
                           instr->src[2].val != sh_base;
            bool short_ssbo = width > 2 && is_short_ssbo_load(instr, sh_base);
            bool affine = shader->data.volcanic.reduce_address_ivs;
            if (!affine && shader->data.volcanic.keep_lane_inputs &&
                (scale || weights) && !scalar)
               weights = scale = false;
            bool buf_batch = !staging && !scalar && !xyz && !weights && !scale && !short_ssbo &&
                             (width > 2 || batch_scalars) &&
                             instr->op == PCO_OP_LD_BUFFER &&
                             pco_instr_get_mcu_cache_mode_ld(instr) == PCO_MCU_CACHE_MODE_LD_NORMAL &&
                             pco_ref_is_reg(instr->src[2]) &&
                             pco_ref_get_reg_class(instr->src[2]) == PCO_REG_CLASS_SHARED &&
                             instr->src[2].val != sh_base &&
                             pco_ref_get_imm(instr->src[1]) <= 8 &&
                             (pco_ref_get_imm(instr->src[1]) != 3 || batch_xyz);
            if (!buf_batch && !staging && !scalar && !xyz && !weights && !scale && !short_ssbo &&
                (width <= 2 || !is_tile_load(instr, sh_base)))
               continue;
            /* Limit how many offsets compete with the tile data for TEMPs. */
            pco_instr *loads[6] = { instr };
            unsigned count = 1;
            unsigned batch_width = (staging || buf_batch) ? 5 : scalar || xyz || weights || scale ? 3 : width;
            if (short_ssbo && shader->data.volcanic.batch_short_reads)
               batch_width = width;
            unsigned words = buf_batch ? pco_ref_get_imm(instr->src[1]) : 1;
            pco_instr *offset_copy = NULL;
            for (pco_instr *next = pco_next_instr(instr);
                 next && next->parent_block == block && count < batch_width;
                 next = pco_next_instr(next)) {
               if (next->op == PCO_OP_COMP)
                  continue;
               if (affine && scale && count == 2 && !offset_copy &&
                   is_scalar_copy(next) && pco_ref_is_ssa(next->dest[0]) &&
                   pco_ref_is_vreg(next->src[0])) {
                  offset_copy = next;
                  continue;
               }
               bool match = is_tile_load(next, sh_base);
               if (buf_batch) {
                  match = next->op == PCO_OP_LD_BUFFER &&
                          pco_instr_get_mcu_cache_mode_ld(next) == PCO_MCU_CACHE_MODE_LD_NORMAL &&
                          pco_ref_is_reg(next->src[2]) &&
                          pco_ref_get_reg_class(next->src[2]) == PCO_REG_CLASS_SHARED &&
                          next->src[2].val == instr->src[2].val &&
                          pco_ref_get_imm(next->src[1]) != 3 &&
                          pco_ref_get_imm(next->src[1]) <= 8;
                  if (match) {
                     words += pco_ref_get_imm(next->src[1]);
                     match = words <= 20;
                  }
               } else if (staging) {
                  match = (is_cached_buffer_load(next, 1) || is_cached_buffer_load(next, 8)) &&
                          next->src[2].val != sh_base;
                  if (match) {
                     words += pco_ref_get_imm(next->src[1]);
                     match = words <= 12;
                  }
               } else if (scale && !scalar)
                  match = is_cached_buffer_load(next, count == 1 ? 2 : 8) &&
                          (count == 2 || next->src[2].val == instr->src[2].val);
               else if (scalar)
                  match = is_cached_buffer_load(next, 1) && next->src[2].val == instr->src[2].val;
               else if (xyz || (weights && !short_ssbo))
                  match = is_cached_buffer_load(next, count == 1 ? 1 : 8);
               else if (short_ssbo)
                  match = is_short_ssbo_load(next, sh_base) ||
                          (weights && is_cached_buffer_load(next, count == 1 ? 1 : 8));
               if (!match)
                  break;
               loads[count++] = next;
            }
            if (count == 1 ||
                (!staging && (scale || (weights && !short_ssbo)) && !scalar && count != 3))
               continue;
            /* A snapshot of the activation IV can precede the weight
             * loads. Those loads and their COMP aliases only write SSA.
             */
            if (offset_copy && count == 3 &&
                pco_ref_is_ssa(loads[0]->dest[0]) &&
                pco_ref_is_ssa(loads[1]->dest[0]) &&
                pco_refs_are_equal(offset_copy->dest[0], loads[2]->src[3], true)) {
               list_del(&offset_copy->link);
               list_addtail(&offset_copy->link, &instr->link);
            }
            /* Keep issued offsets live until the wave's last load. A later
             * DMA destination must not overwrite an earlier DMA address.
             */
            instr = loads[count - 1];
            pco_builder b = pco_builder_create(func, pco_cursor_after_instr(instr));
            for (unsigned i = 0; i + 1 < count; ++i)
               pco_keep_dma_offset(&b, loads[i]->src[3]);
            progress = true;
         }
      }
   }
   return progress;
}

/* Find the SSA byte offset of a folded SH-based PCO_OP_ADD64_32 feeding ld. */
static pco_ref find_ld_add64_offset(const pco_block *block, pco_ref addr)
{
   if (!pco_ref_is_ssa(addr))
      return pco_ref_null();

   pco_ref lo = pco_ref_null();
   pco_foreach_instr_in_block_rev (it, block) {
      if (it->op == PCO_OP_VEC && it->num_dests == 1 &&
          pco_ref_is_ssa(it->dest[0]) && it->dest[0].val == addr.val &&
          it->num_srcs >= 2) {
         lo = it->src[0];
         break;
      }
   }
   if (!pco_ref_is_ssa(lo))
      return pco_ref_null();

   pco_foreach_instr_in_block_rev (it, block) {
      if (it->op == PCO_OP_ADD64_32 && it->num_dests >= 2 &&
          pco_ref_is_ssa(it->dest[0]) && it->dest[0].val == lo.val &&
          pco_ref_is_reg(it->src[0]) &&
          pco_ref_get_reg_class(it->src[0]) == PCO_REG_CLASS_SHARED &&
          pco_ref_is_reg(it->src[1]) &&
          pco_ref_get_reg_class(it->src[1]) == PCO_REG_CLASS_SHARED &&
          pco_ref_is_ssa(it->src[2]))
         return it->src[2];
   }

   return pco_ref_null();
}

static bool pco_resolve_const_u32_in_block(const pco_block *block,
                                           pco_ref ref,
                                           uint32_t *out)
{
   if (pco_ref_is_imm(ref)) {
      *out = pco_ref_get_imm(ref);
      return true;
   }
   if (!pco_ref_is_ssa(ref))
      return false;
   pco_foreach_instr_in_block_rev (it, block) {
      if (it->num_dests == 1 && pco_ref_is_ssa(it->dest[0]) &&
          it->dest[0].val == ref.val) {
         if (it->op == PCO_OP_MOVI32 && pco_ref_is_imm(it->src[0])) {
            *out = pco_ref_get_imm(it->src[0]);
            return true;
         }
         return false;
      }
   }
   return false;
}

static bool pco_ld_offset_base_disp(const pco_block *block,
                                    pco_ref ref,
                                    unsigned *base_ssa,
                                    int64_t *disp)
{
   if (!pco_ref_is_ssa(ref))
      return false;
   *base_ssa = ref.val;
   *disp = 0;

   pco_foreach_instr_in_block_rev (it, block) {
      if (it->num_dests == 1 && pco_ref_is_ssa(it->dest[0]) &&
          it->dest[0].val == ref.val) {
         if (it->op == PCO_OP_IADD32 && it->num_srcs >= 2 &&
             pco_ref_is_null(it->src[2])) {
            uint32_t c;
            if (pco_ref_is_ssa(it->src[0]) &&
                pco_resolve_const_u32_in_block(block, it->src[1], &c)) {
               *base_ssa = it->src[0].val;
               *disp = (int64_t)(int32_t)c;
               return true;
            }
            if (pco_ref_is_ssa(it->src[1]) &&
                pco_resolve_const_u32_in_block(block, it->src[0], &c)) {
               *base_ssa = it->src[1].val;
               *disp = (int64_t)(int32_t)c;
               return true;
            }
         }
         return true;
      }
   }
   return true;
}

static bool pco_ld_only_comp_uses(pco_func *func, pco_ref def)
{
   bool any = false;
   pco_foreach_instr_in_func (it, func) {
      pco_foreach_instr_src_ssa (src, it) {
         if (src->val != def.val)
            continue;
         if (it->op != PCO_OP_COMP || src != &it->src[0] ||
             !pco_ref_is_imm(it->src[1]))
            return false;
         any = true;
      }
   }
   return any;
}

static bool pco_instr_blocks_ld_merge(const pco_instr *instr)
{
   if (pco_op_info[instr->op].has_target_cf_node)
      return true;
   switch (instr->op) {
   case PCO_OP_ST:
   case PCO_OP_ST32:
   case PCO_OP_ST32_BUFFER:
   case PCO_OP_ST32_REGBL:
   case PCO_OP_ST_LOCAL:
   case PCO_OP_ST_TILED:
   case PCO_OP_ST_REGBL:
   case PCO_OP_SPILL:
   case PCO_OP_FLUSH_DMA:
   case PCO_OP_SMP:
   case PCO_OP_SMP_DYNIDX:
   case PCO_OP_SMP_WRT:
   case PCO_OP_SMP_WRT_DYNIDX:
   case PCO_OP_MUTEX:
   case PCO_OP_IDF:
   case PCO_OP_ATOMIC:
   case PCO_OP_IADD32_ATOMIC:
   case PCO_OP_XCHG_ATOMIC:
   case PCO_OP_MIN_ATOMIC:
   case PCO_OP_MAX_ATOMIC:
   case PCO_OP_LOGICAL_ATOMIC:
   case PCO_OP_CMPXCHG_ATOMIC:
   case PCO_OP_OP_ATOMIC_OFFSET:
   case PCO_OP_ATOMIC_LOCAL:
   case PCO_OP_FENCE:
   case PCO_OP_WOP:
   case PCO_OP_WDF:
   case PCO_OP_BR:
   case PCO_OP_BR_NEXT:
   case PCO_OP_BR_SKIP_NEXT:
   case PCO_OP_BREAK:
   case PCO_OP_CONTINUE:
   case PCO_OP_CNDST:
   case PCO_OP_CNDEF:
   case PCO_OP_CNDEND:
   case PCO_OP_CNDLT:
   case PCO_OP_CNDSM:
      return true;
   default:
      return false;
   }
}

static bool pco_instr_writes_sh_pair(const pco_instr *instr, pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_SHARED)
      return false;
   unsigned ref_chans = MAX2(pco_ref_get_chans(ref), 2U);
   unsigned rpt = pco_instr_has_rpt(instr) ? pco_instr_get_rpt(instr) : 1U;
   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_idx_reg(*pdest) &&
          pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_SHARED)
         return true;
      if (!pco_ref_is_reg(*pdest) ||
          pco_ref_get_reg_class(*pdest) != PCO_REG_CLASS_SHARED)
         continue;
      unsigned dst_chans = MAX2(pco_ref_get_chans(*pdest), rpt);
      if (ref.val < pdest->val + dst_chans && pdest->val < ref.val + ref_chans)
         return true;
   }
   return false;
}

static bool is_small_coalesceable_ld_buffer(const pco_instr *instr)
{
   if (instr->op != PCO_OP_LD_BUFFER ||
       pco_instr_get_mcu_cache_mode_ld(instr) != PCO_MCU_CACHE_MODE_LD_NORMAL ||
       !pco_ref_is_ssa(instr->dest[0]) ||
       pco_ref_get_bits(instr->dest[0]) != 32U ||
       !pco_ref_is_imm(instr->src[1]) ||
       !pco_ref_is_reg(instr->src[2]) ||
       pco_ref_get_reg_class(instr->src[2]) != PCO_REG_CLASS_SHARED ||
       !pco_ref_is_ssa(instr->src[3]))
      return false;
   if ((pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)))
      return false;
   unsigned dw = pco_ref_get_imm(instr->src[1]);
   return dw >= 1U && dw <= 16U && pco_ref_get_chans(instr->dest[0]) == dw;
}

static void rewrite_merged_ld_uses(pco_func *func,
                                   pco_instr *merged,
                                   pco_ref old_def,
                                   unsigned old_dw,
                                   unsigned start_dw)
{
   if (old_dw == 1U) {
      pco_ref scalar = pco_ref_new_ssa32(func);
      pco_builder b = pco_builder_create(func, pco_cursor_after_instr(merged));
      pco_comp(&b, scalar, merged->dest[0], pco_ref_imm8(start_dw));
      pco_foreach_instr_in_func (it, func) {
         if (it->op == PCO_OP_COMP && pco_ref_is_ssa(it->dest[0]) &&
             it->dest[0].val == scalar.val)
            continue;
         pco_foreach_instr_src_ssa (psrc, it) {
            if (psrc->val == old_def.val)
               psrc->val = scalar.val;
         }
      }
      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond) && pif->cond.val == old_def.val)
            pif->cond.val = scalar.val;
      }
      return;
   }

   pco_foreach_instr_in_func (it, func) {
      if (it->op != PCO_OP_COMP || !pco_ref_is_ssa(it->src[0]))
         continue;
      if (it->src[0].val == old_def.val) {
         it->src[0] = merged->dest[0];
         it->src[1] = pco_ref_imm8(pco_ref_get_imm(it->src[1]) + start_dw);
      }
   }
}

static bool coalesce_small_ld_buffer(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      bool pass_changed;
      do {
         pass_changed = false;
         pco_foreach_block_in_func (block, func) {
            for (pco_instr *l0 = pco_first_instr(block);
                 l0 && l0->parent_block == block;
                 l0 = pco_next_instr(l0)) {
               if (!is_small_coalesceable_ld_buffer(l0))
                  continue;

               unsigned dw0 = pco_ref_get_imm(l0->src[1]);
               uint32_t off0;
               if (!pco_resolve_const_u32_in_block(block, l0->src[3], &off0))
                  continue;
               if ((off0 & 3U) != 0U)
                  continue;
               if (dw0 > 1U && !pco_ld_only_comp_uses(func, l0->dest[0]))
                  continue;

               for (pco_instr *l1 = pco_next_instr(l0);
                    l1 && l1->parent_block == block;
                    l1 = pco_next_instr(l1)) {
                  if (pco_instr_blocks_ld_merge(l1) ||
                      pco_instr_writes_sh_pair(l1, l0->src[2]))
                     break;
                  if (!is_small_coalesceable_ld_buffer(l1))
                     continue;

                  unsigned dw1 = pco_ref_get_imm(l1->src[1]);
                  if (pco_ref_get_drc(l0->src[0]) != pco_ref_get_drc(l1->src[0]) ||
                      l0->src[2].val != l1->src[2].val ||
                      pco_instr_get_exec_cnd(l0) != pco_instr_get_exec_cnd(l1))
                     continue;

                  uint32_t off1;
                  if (!pco_resolve_const_u32_in_block(block, l1->src[3], &off1) ||
                      (off1 & 3U) != 0U)
                     continue;

                  uint64_t s0 = off0, e0 = s0 + (uint64_t)dw0 * 4ULL;
                  uint64_t s1 = off1, e1 = s1 + (uint64_t)dw1 * 4ULL;
                  /* Strictly contiguous or overlapping: never introduce an OOB gap. */
                  if (s0 > e1 || s1 > e0)
                     continue;
                  uint64_t min_s = MIN2(s0, s1);
                  uint64_t max_e = MAX2(e0, e1);
                  uint64_t total_dw = (max_e - min_s) / 4ULL;
                  if (total_dw == 0U || total_dw > 8U)
                     continue;
                  if (dw1 > 1U && !pco_ld_only_comp_uses(func, l1->dest[0]))
                     continue;

                  pco_ref old0 = l0->dest[0];
                  pco_ref old1 = l1->dest[0];
                  pco_ref dest = pco_ref_new_ssa(func, 32U, (unsigned)total_dw);
                  pco_builder b = pco_builder_create(func, pco_cursor_before_instr(l0));
                  pco_ref off_ref = l0->src[3];
                  if (min_s != s0) {
                     off_ref = pco_ref_new_ssa32(func);
                     pco_movi32(&b, off_ref, pco_ref_imm32((uint32_t)min_s));
                  }
                  pco_instr *merged = pco_ld_buffer(&b, dest, l0->src[0],
                     pco_ref_imm8((unsigned)total_dw), l0->src[2], off_ref,
                     .exec_cnd = pco_instr_get_exec_cnd(l0),
                     .mcu_cache_mode_ld = pco_instr_get_mcu_cache_mode_ld(l0));

                  rewrite_merged_ld_uses(func, merged, old0, dw0, (unsigned)((s0 - min_s) / 4ULL));
                  rewrite_merged_ld_uses(func, merged, old1, dw1, (unsigned)((s1 - min_s) / 4ULL));

                  pco_instr_delete(l0);
                  pco_instr_delete(l1);
                  l0 = merged;
                  pass_changed = true;
                  progress = true;
                  break;
               }
               if (pass_changed)
                  break;
            }
         }
      } while (pass_changed);
   }

   return progress;
}

static bool is_coalesceable_ld_buffer(const pco_instr *instr)
{
   if (instr->op != PCO_OP_LD_BUFFER ||
       pco_instr_get_mcu_cache_mode_ld(instr) != PCO_MCU_CACHE_MODE_LD_NORMAL ||
       !pco_ref_is_ssa(instr->dest[0]) ||
       pco_ref_get_bits(instr->dest[0]) != 32U ||
       !pco_ref_is_imm(instr->src[1]) ||
       !pco_ref_is_reg(instr->src[2]) ||
       pco_ref_get_reg_class(instr->src[2]) != PCO_REG_CLASS_SHARED ||
       !pco_ref_is_ssa(instr->src[3]))
      return false;
   if ((pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)))
      return false;
   unsigned dw = pco_ref_get_imm(instr->src[1]);
   return (dw == 16U || dw == 32U) && pco_ref_get_chans(instr->dest[0]) == dw;
}

static bool coalesce_consecutive_ld_buffer(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      bool pass_changed;
      do {
         pass_changed = false;
         pco_foreach_block_in_func (block, func) {
            for (pco_instr *l0 = pco_first_instr(block);
                 l0 && l0->parent_block == block;
                 l0 = pco_next_instr(l0)) {
               if (!is_coalesceable_ld_buffer(l0))
                  continue;

               pco_instr *l1 = NULL;
               for (pco_instr *scan = pco_next_instr(l0);
                    scan && scan->parent_block == block;
                    scan = pco_next_instr(scan)) {
                  if (scan->op == PCO_OP_COMP || scan->op == PCO_OP_VEC)
                     continue;
                  if (scan->op == PCO_OP_LD_BUFFER)
                     l1 = scan;
                  break;
               }
               if (!l1 || !is_coalesceable_ld_buffer(l1))
                  continue;

               unsigned dw = pco_ref_get_imm(l0->src[1]);
               if (pco_ref_get_imm(l1->src[1]) != dw ||
                   pco_ref_get_drc(l0->src[0]) != pco_ref_get_drc(l1->src[0]) ||
                   l0->src[2].val != l1->src[2].val ||
                   pco_instr_get_exec_cnd(l0) != pco_instr_get_exec_cnd(l1))
                  continue;

               unsigned base0, base1;
               int64_t disp0, disp1;
               if (!pco_ld_offset_base_disp(block, l0->src[3], &base0, &disp0) ||
                   !pco_ld_offset_base_disp(block, l1->src[3], &base1, &disp1) ||
                   base0 != base1 || disp1 - disp0 != (int64_t)dw * 4)
                  continue;

               if (!pco_ld_only_comp_uses(func, l0->dest[0]) ||
                   !pco_ld_only_comp_uses(func, l1->dest[0]))
                  continue;

               pco_ref old0 = l0->dest[0];
               pco_ref old1 = l1->dest[0];
               pco_ref dest = pco_ref_new_ssa(func, 32U, dw * 2U);
               pco_builder b = pco_builder_create(func, pco_cursor_before_instr(l0));
               pco_instr *merged = pco_ld_buffer(&b, dest, l0->src[0],
                  pco_ref_imm8(dw * 2U), l0->src[2], l0->src[3],
                  .exec_cnd = pco_instr_get_exec_cnd(l0),
                  .mcu_cache_mode_ld = pco_instr_get_mcu_cache_mode_ld(l0));

               pco_foreach_instr_in_func (it, func) {
                  if (it->op != PCO_OP_COMP || !pco_ref_is_ssa(it->src[0]))
                     continue;
                  if (it->src[0].val == old0.val) {
                     it->src[0] = dest;
                  } else if (it->src[0].val == old1.val) {
                     it->src[0] = dest;
                     it->src[1] = pco_ref_imm8(pco_ref_get_imm(it->src[1]) + dw);
                  }
               }

               pco_instr_delete(l0);
               pco_instr_delete(l1);
               l0 = merged;
               pass_changed = true;
               progress = true;
            }
         }
      } while (pass_changed);
   }

   return progress;
}

/* Keep byte offsets live across consecutive BDA PCO_OP_LD bursts so RA cannot
 * overwrite an earlier load's address offset with a later load's destination,
 * which would force vemit_batch_load() to split the D0 deschedule.
 */
static bool is_bda_batch_ld(const pco_instr *instr)
{
   return (instr->op == PCO_OP_LD || instr->op == PCO_OP_LD_BUFFER) &&
          pco_instr_get_mcu_cache_mode_ld(instr) == PCO_MCU_CACHE_MODE_LD_NORMAL &&
          pco_ref_is_imm(instr->src[1]) &&
          pco_ref_get_imm(instr->src[1]) != 0U &&
          pco_ref_get_imm(instr->src[1]) <= 64U &&
          pco_ref_get_imm(instr->src[1]) != 3U;
}

static bool keep_consecutive_ld_offsets(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         for (pco_instr *instr = pco_first_instr(block);
              instr && instr->parent_block == block;
              instr = pco_next_instr(instr)) {
            if (!is_bda_batch_ld(instr))
               continue;

            pco_instr *loads[6] = { instr };
            unsigned count = 1;
            unsigned words = pco_ref_get_imm(instr->src[1]);
            for (pco_instr *next = pco_next_instr(instr);
                 next && next->parent_block == block && count < ARRAY_SIZE(loads);
                 next = pco_next_instr(next)) {
               if (next->op == PCO_OP_COMP || next->op == PCO_OP_VEC)
                  continue;
               if (!is_bda_batch_ld(next))
                  break;
               unsigned nw = pco_ref_get_imm(next->src[1]);
               if (words + nw > 72U)
                  break;
               words += nw;
               loads[count++] = next;
            }
            if (count < 2U)
               continue;

            instr = loads[count - 1];
            /* Anchor byte offsets past any immediately-following independent
             * ALU up to the first use of any load dest in the batch so RA
             * preserves addr_off across deferred D0 overlap ALU as well.
             */
            pco_instr *anchor_after = instr;
            unsigned scan_limit = 0;
            unsigned real_ops = 0;
            for (pco_instr *scan = pco_next_instr(instr);
                 scan && scan->parent_block == block && scan_limit < 96U;
                 scan = pco_next_instr(scan), scan_limit++) {
               if (scan->op == PCO_OP_COMP || scan->op == PCO_OP_VEC ||
                   scan->op == PCO_OP_WDF || scan->op == PCO_OP_KEEP_DMA_OFFSET)
                  continue;
               bool touches_dst = false;
               pco_foreach_instr_src_ssa (psrc, scan) {
                  for (unsigned i = 0; i < count; i++) {
                     if (pco_ref_is_ssa(loads[i]->dest[0]) &&
                         psrc->val == loads[i]->dest[0].val) {
                        touches_dst = true;
                        break;
                     }
                  }
                  if (touches_dst)
                     break;
               }
               if (touches_dst)
                  break;
               anchor_after = scan;
               real_ops++;
            }
            pco_builder b = pco_builder_create(func, pco_cursor_after_instr(
               (real_ops >= 32U) ? anchor_after : instr));
            unsigned keep_n = (real_ops >= 32U) ? count : (count - 1U);
            for (unsigned i = 0; i < keep_n; i++) {
               pco_ref off = loads[i]->op == PCO_OP_LD_BUFFER
                  ? loads[i]->src[3]
                  : find_ld_add64_offset(block, loads[i]->src[2]);
               if (pco_ref_is_ssa(off)) {
                  pco_keep_dma_offset(&b, off);
                  progress = true;
               }
            }
         }
      }
   }

   return progress;
}

static bool is_volcanic_fmad(const pco_instr *instr, const pco_block *block)
{
   return instr && instr->parent_block == block && instr->op == PCO_OP_FMAD &&
          pco_ref_is_ssa(instr->dest[0]) && pco_instr_get_rpt(instr) == 1 &&
          pco_instr_has_default_exec(instr) && !pco_instr_get_end(instr) &&
          !pco_instr_get_atom(instr);
}

static bool is_address_alu(const pco_instr *instr)
{
   return (instr->op == PCO_OP_IADD32 || instr->op == PCO_OP_IMADD32 ||
           instr->op == PCO_OP_SHIFT) && instr->num_dests == 1 &&
          pco_ref_is_ssa(instr->dest[0]) && pco_instr_get_rpt(instr) == 1 &&
          pco_instr_has_default_exec(instr) && !pco_instr_get_end(instr) &&
          !pco_instr_get_atom(instr);
}

/* Alternate two four-term accumulator chains without reassociating either
 * sum. Their shared operand comes from the same loaded word in each term.
 */
static bool schedule_volcanic_fmad_rows(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         for (pco_instr *instr = pco_first_instr(block);
              instr && instr->parent_block == block; instr = pco_next_instr(instr)) {
            if (!is_volcanic_fmad(instr, block) || !pco_instr_get_f16_srcs(instr))
               continue;

            pco_instr *rows[2][4];
            pco_instr *next = instr;
            pco_instr *seed = NULL;
            bool valid = true;
            for (unsigned row = 0; row < 2 && valid; row++) {
               for (unsigned term = 0; term < 4; term++) {
                  if (!is_volcanic_fmad(next, block) ||
                      (term && !pco_refs_are_equal(next->src[2],
                                                   rows[row][term - 1]->dest[0], true))) {
                     valid = false;
                     break;
                  }
                  rows[row][term] = next;
                  next = pco_next_instr(next);
               }
               if (row || !valid || !next || next->parent_block != block)
                  continue;

               pco_instr *store = NULL;
               if (is_scalar_copy(next) && pco_ref_is_vreg(next->dest[0]) &&
                   pco_refs_are_equal(next->src[0], rows[0][3]->dest[0], true)) {
                  store = next;
                  next = pco_next_instr(next);
               }
               for (unsigned i = 0; i < 6 && next && next->parent_block == block &&
                    is_address_alu(next); i++)
                  next = pco_next_instr(next);
               if (next && next->parent_block == block && is_scalar_copy(next) &&
                   pco_ref_is_ssa(next->dest[0]) && pco_ref_is_vreg(next->src[0]) &&
                   (!store || !same_virtual_value(next->src[0], store->dest[0]))) {
                  seed = next;
                  next = pco_next_instr(next);
               }
            }
            if (!valid || (seed && !pco_refs_are_equal(seed->dest[0],
                                                       rows[1][0]->src[2], true)))
               continue;

            for (unsigned term = 0; term < 4; term++) {
               pco_instr *first = rows[0][term], *second = rows[1][term];
               valid &= pco_instr_get_f16_srcs(first) == pco_instr_get_f16_srcs(second) &&
                        pco_refs_are_equal(first->src[1], second->src[1], true);
               pco_foreach_instr_src (src, second) {
                  valid &= !pco_ref_is_vreg(*src);
                  for (unsigned prior = 0; prior < 4; prior++)
                     valid &= !same_virtual_value(*src, rows[0][prior]->dest[0]);
                  for (pco_instr *scan = pco_next_instr(rows[0][3]);
                       scan != rows[1][0]; scan = pco_next_instr(scan)) {
                     if (scan != seed)
                        valid &= !same_virtual_value(*src, scan->dest[0]);
                  }
               }
            }
            if (!valid)
               continue;

            if (seed) {
               list_del(&seed->link);
               list_addtail(&seed->link, &instr->link);
            }
            for (unsigned term = 0; term < 4; term++) {
               pco_instr *second = rows[1][term];
               list_del(&second->link);
               list_add(&second->link, &rows[0][term]->link);
            }
            instr = rows[1][3];
            progress = true;
         }
      }
   }
   return progress;
}

static pco_instr *volcanic_fmad_seed_user(pco_instr *copy)
{
   if (!copy || copy->op != PCO_OP_MBYP || !pco_ref_is_vreg(copy->src[0]) ||
       !pco_ref_is_ssa(copy->dest[0]) || pco_instr_get_rpt(copy) != 1 ||
       !pco_instr_has_default_exec(copy) || pco_instr_get_end(copy) ||
       pco_instr_get_atom(copy) || pco_ref_has_mods_set(copy->src[0]))
      return NULL;

   pco_instr *fmad = pco_next_instr(copy);
   if (!fmad || fmad->parent_block != copy->parent_block ||
       fmad->op != PCO_OP_FMAD || !pco_ref_is_ssa(fmad->dest[0]) ||
       !pco_instr_has_default_exec(fmad) || pco_instr_get_end(fmad) ||
       pco_instr_get_atom(fmad) ||
       !pco_refs_are_equal(copy->dest[0], fmad->src[2], true))
      return NULL;

   unsigned formats = pco_instr_get_f16_srcs(fmad);
   return (formats & 3) && (formats & 12) ? fmad : NULL;
}

/* Load the seeds of neighboring FMA chains together. The intervening FMAs
 * write SSA values, so none can change a seed's source register.
 */
static bool schedule_volcanic_fmad_seeds(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         for (pco_instr *copy = pco_first_instr(block);
              copy && copy->parent_block == block; copy = pco_next_instr(copy)) {
            pco_instr *first = volcanic_fmad_seed_user(copy);
            if (!first)
               continue;

            pco_instr *last = first;
            for (unsigned i = 1; i < 4; i++) {
               pco_instr *next = pco_next_instr(last);
               if (!next || next->parent_block != block)
                  break;
               pco_instr *fmad = volcanic_fmad_seed_user(next);
               if (!fmad)
                  break;

               list_del(&next->link);
               list_addtail(&next->link, &first->link);
               last = fmad;
               progress = true;
            }
            copy = last;
         }
      }
   }
   return progress;
}

static bool volcanic_packed_fmad_has_fold(pco_instr *fmad, pco_instr **low,
                                          pco_instr **high)
{
   if (!fmad || fmad->op != PCO_OP_PACKED_FMAD ||
       !pco_instr_has_default_exec(fmad) || !pco_ref_is_ssa(fmad->dest[0]) ||
       pco_instr_get_end(fmad) || pco_instr_get_atom(fmad))
      return false;
   *low = pco_next_instr(fmad);
   *high = *low ? pco_next_instr(*low) : NULL;
   return *high && (*high)->parent_block == fmad->parent_block &&
          (*low)->op == PCO_OP_FADD_HALF && (*high)->op == PCO_OP_FADD_HALF &&
          pco_instr_has_default_exec(*low) && pco_instr_has_default_exec(*high) &&
          !pco_instr_get_end(*low) && !pco_instr_get_end(*high) &&
          !pco_instr_get_atom(*low) && !pco_instr_get_atom(*high) &&
          pco_ref_is_ssa((*low)->dest[0]) && pco_ref_is_ssa((*high)->dest[0]) &&
          pco_refs_are_equal((*low)->src[1], fmad->dest[0], true) &&
          pco_refs_are_equal((*high)->src[1], fmad->dest[0], true) &&
          pco_refs_are_equal((*high)->src[0], (*low)->dest[0], true);
}

static bool get_volcanic_packed_group(pco_instr **cursor, pco_instr *mads[8],
                                      pco_block *block)
{
   pco_instr *next = *cursor;
   for (unsigned i = 0; i < 8; i++) {
      if (!next || next->parent_block != block ||
          next->op != PCO_OP_PACKED_FMAD || !pco_ref_is_ssa(next->dest[0]) ||
          !pco_instr_has_default_exec(next) || pco_instr_get_end(next) ||
          pco_instr_get_atom(next) ||
          !pco_refs_are_equal(next->src[2], i < 2 ? pco_zero : mads[i - 2]->dest[0], true))
         return false;
      mads[i] = next;
      if (i >= 6) {
         pco_instr *low, *high;
         if (!volcanic_packed_fmad_has_fold(next, &low, &high))
            return false;
         next = high;
      }
      next = pco_next_instr(next);
   }
   *cursor = next;
   return true;
}

/* Two packed groups both start from zero. Interleave their products
 * while leaving the dependent F32 folds in their original order.
 */
static bool schedule_volcanic_packed_products(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         for (pco_instr *instr = pco_first_instr(block);
              instr && instr->parent_block == block; instr = pco_next_instr(instr)) {
            pco_instr *groups[2][8], *end = instr;
            if (!get_volcanic_packed_group(&end, groups[0], block) ||
                !get_volcanic_packed_group(&end, groups[1], block))
               continue;

            bool independent = true;
            for (unsigned i = 0; i < 8 && independent; i++) {
               for (unsigned src = 0; src < 2; src++) {
                  pco_ref input = groups[1][i]->src[src];
                  for (pco_instr *scan = instr; scan != groups[1][i];
                       scan = pco_next_instr(scan))
                     independent &= !same_virtual_value(input, scan->dest[0]);
               }
            }
            if (!independent)
               continue;

            for (unsigned i = 0; i < 8; i += 2) {
               pco_instr *lo = groups[1][i], *hi = groups[1][i + 1];
               list_del(&lo->link);
               list_add(&lo->link, &groups[0][i + 1]->link);
               list_del(&hi->link);
               list_add(&hi->link, &lo->link);
            }
            instr = pco_next_instr(groups[1][7]);
            progress = true;
         }
      }
   }
   return progress;
}

/* Let independent final packed FMADs signal one fence before folding their
 * partials. Keep each F32 sum in its original order.
 */
static bool schedule_volcanic_packed_folds(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         for (pco_instr *fmad = pco_first_instr(block);
              fmad && fmad->parent_block == block; fmad = pco_next_instr(fmad)) {
            pco_instr *low, *high;
            if (!volcanic_packed_fmad_has_fold(fmad, &low, &high))
               continue;

            pco_instr *next = pco_next_instr(high);
            pco_instr *next_low, *next_high;
            if (!next || next->parent_block != block ||
                !volcanic_packed_fmad_has_fold(next, &next_low, &next_high))
               continue;

            bool dependent = false;
            pco_foreach_instr_src (src, next) {
               dependent |= pco_refs_are_equal(*src, low->dest[0], true);
               dependent |= pco_refs_are_equal(*src, high->dest[0], true);
            }
            pco_foreach_instr_src (src, next_low)
               dependent |= pco_refs_are_equal(*src, high->dest[0], true);

            if (dependent)
               continue;
            list_del(&next->link);
            list_addtail(&next->link, &low->link);
            list_del(&next_low->link);
            list_addtail(&next_low->link, &high->link);
            fmad = next_high;
            progress = true;
         }
      }
   }
   return progress;
}

/* Only cross side-effect-free SSA (plus mutable-vreg on VS) ops, immutable
 * input/constant reads, read-only normal-cached loads (including bounded loads,
 * since no op in the window uses P0 and P0 select scheduling runs afterward),
 * and direct or SSA-descriptor texture reads within a single basic block under
 * the default execution mask. Mutable vregs are tracked precisely for
 * RAW/WAR/WAW hazards in schedule_volcanic_samples(); indirect/indexed refs,
 * vreg vec/comp ops, writes, atomics, barriers, control flow, discards, and
 * predicates stay excluded so implicit-derivative quad semantics hold.
 *
 * FS stays SSA-only for now: FS lacks the post-RA occupancy-cliff retry gate
 * used by VS, and widening FS sample windows across mutable vregs currently
 * drops occupancy on 3 corpus shaders and triggers slot-LIMM D0 drains in the
 * encoder.
 */
static bool is_trackable_vreg(pco_ref ref)
{
   if (!pco_ref_is_vreg(ref))
      return false;

   unsigned bits = pco_ref_get_bits(ref);
   unsigned idx = pco_ref_get_reg_index(ref);
   unsigned chans = pco_ref_get_chans(ref);
   if (bits == 0 || bits > 32 || chans == 0 || idx > UINT32_MAX - (chans - 1))
      return false;

   return true;
}

static bool vregs_overlap(pco_ref a, pco_ref b)
{
   if (!pco_ref_is_vreg(a) || !pco_ref_is_vreg(b))
      return false;

   return pco_refs_are_overlapping_regs(a, b);
}

static bool instr_has_sample_window_dep(const pco_instr *earlier,
                                        const pco_instr *later)
{
   /* RAW/WAW against earlier's destination (SSA RAW, vreg RAW/WAW). */
   if (earlier->num_dests == 1) {
      pco_ref ed = earlier->dest[0];
      if (pco_ref_is_ssa(ed)) {
         pco_foreach_instr_src_ssa (src, later) {
            if (src->val == ed.val)
               return true;
         }
      } else if (pco_ref_is_vreg(ed)) {
         pco_foreach_instr_src (src, later) {
            if (vregs_overlap(ed, *src))
               return true;
         }
         for (unsigned d = 0; d < later->num_dests; d++) {
            if (vregs_overlap(ed, later->dest[d]))
               return true;
         }
      }
   }

   /* WAR: later writes a vreg that earlier reads. */
   for (unsigned d = 0; d < later->num_dests; d++) {
      pco_ref ld = later->dest[d];
      if (!pco_ref_is_vreg(ld))
         continue;
      pco_foreach_instr_src (src, earlier) {
         if (vregs_overlap(ld, *src))
            return true;
      }
   }

   return false;
}

static bool in_sample_window(const pco_instr *instr, bool allow_vreg_stage)
{
   switch (instr->op) {
   case PCO_OP_SMP: {
      const enum pco_lod_mode lod_mode = pco_instr_get_lod_mode(instr);
      const enum pco_dim dim = pco_instr_get_dim(instr);
      if ((lod_mode != PCO_LOD_MODE_NORMAL &&
           lod_mode != PCO_LOD_MODE_BIAS &&
           lod_mode != PCO_LOD_MODE_REPLACE &&
           lod_mode != PCO_LOD_MODE_GRADIENTS) ||
          (dim != PCO_DIM_1D && dim != PCO_DIM_2D && dim != PCO_DIM_3D) ||
          (lod_mode == PCO_LOD_MODE_REPLACE && pco_instr_get_integer(instr)) ||
          pco_instr_get_sb_mode(instr) != PCO_SB_MODE_NONE)
         return false;
      /* Direct SH descriptors are checked as immutable hwregs below; SSA
       * (e.g. separate/bindless) descriptors are checked for dependency on
       * pending samples in schedule_volcanic_samples().
       */
      if ((!pco_ref_is_hwreg(instr->src[1]) && !pco_ref_is_ssa(instr->src[1])) ||
          (!pco_ref_is_hwreg(instr->src[3]) && !pco_ref_is_ssa(instr->src[3])))
         return false;
      break;
   }
   case PCO_OP_LD:
   case PCO_OP_LD_BUFFER:
   case PCO_OP_LD_BOUNDED:
      if (pco_instr_get_mcu_cache_mode_ld(instr) != PCO_MCU_CACHE_MODE_LD_NORMAL)
         return false;
      break;
   case PCO_OP_COMP:
   case PCO_OP_VEC:
   case PCO_OP_MOV:
   case PCO_OP_MOVI32:
   case PCO_OP_MBYP:
   case PCO_OP_FNEG:
   case PCO_OP_FABS:
   case PCO_OP_FFLR:
   case PCO_OP_FFRC:
   case PCO_OP_FCEIL:
   case PCO_OP_FSIGN:
   case PCO_OP_ISIGN:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FSQRT:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FEXP:
   case PCO_OP_FSIN:
   case PCO_OP_FCOS:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_SCMP:
   case PCO_OP_BCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
   case PCO_OP_PCK:
   case PCO_OP_UNPCK:
   case PCO_OP_PACK_HALF:
   case PCO_OP_MERGE_HALVES:
   case PCO_OP_FADD_HALF:
   case PCO_OP_PACKED_FADD:
   case PCO_OP_PACKED_FMUL:
   case PCO_OP_PACKED_FMAD:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_CBS:
   case PCO_OP_FTB:
   case PCO_OP_REV:
   case PCO_OP_COPYSIGN:
   case PCO_OP_IBFE:
   case PCO_OP_UBFE:
   case PCO_OP_BFI:
   case PCO_OP_FDSX:
   case PCO_OP_FDSXF:
   case PCO_OP_FDSY:
   case PCO_OP_FDSYF:
   case PCO_OP_QUAD_SWAP_X:
   case PCO_OP_QUAD_SWAP_Y:
   case PCO_OP_FITR:
   case PCO_OP_FITRP:
      break;
   default:
      return false;
   }

   if (instr->num_dests != 1)
      return false;

   bool allow_vreg = allow_vreg_stage &&
                     instr->op != PCO_OP_VEC && instr->op != PCO_OP_COMP;
   bool dest_is_vreg = is_trackable_vreg(instr->dest[0]);
   if ((!pco_ref_is_ssa(instr->dest[0]) && (!allow_vreg || !dest_is_vreg)) ||
       (dest_is_vreg && instr->dest[0].elem != 0) ||
       !pco_instr_has_default_exec(instr) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1))
      return false;

   pco_foreach_instr_src (src, instr) {
      if (pco_ref_is_ssa(*src) || pco_ref_is_imm(*src) ||
          pco_ref_is_null(*src) || pco_ref_is_drc(*src))
         continue;
      if (allow_vreg && is_trackable_vreg(*src))
         continue;
      if (!pco_ref_is_hwreg(*src))
         return false;
      switch (pco_ref_get_reg_class(*src)) {
      case PCO_REG_CLASS_SHARED:
      case PCO_REG_CLASS_CONST:
      case PCO_REG_CLASS_VOLCANIC_CONST:
      case PCO_REG_CLASS_COEFF:
      case PCO_REG_CLASS_VTXIN:
         continue;
      default:
         return false;
      }
   }
   return true;
}

/* The first use of a sample drains all outstanding D0 reads. Sink the
 * transitive SSA and mutable-vreg (RAW/WAR/WAW) users past independent
 * samples, preserving both sample and consumer order. Stop at a dependent
 * sample or any untracked ref/side effect. The encoder still handles physical
 * register hazards after allocation.
 */
static bool schedule_volcanic_samples(pco_block *block, bool allow_vreg_stage,
                                      unsigned max_samples, unsigned max_lookahead)
{
   if (max_samples <= 1U)
      return false;

   bool progress = false;
   pco_instr *first = pco_first_instr(block);
   while (first && first->parent_block == block) {
      if (first->op != PCO_OP_SMP ||
          !in_sample_window(first, allow_vreg_stage)) {
         first = pco_next_instr(first);
         continue;
      }

      /* Bound both lookahead and register pressure. Graphics batches stay
       * capped at 3 samples (at most 12 RGBA channels live); compute allows
       * up to 6 samples (at most 24 RGBA channels, matching the 6-op D0 cap)
       * with a 128-instruction lookahead so spaced texture fetches coalesce.
       */
      pco_instr *pending[128] = { first };
      const unsigned limit = MIN2(max_lookahead, (unsigned)ARRAY_SIZE(pending));
      unsigned count = 1, samples = 1, end = 1;
      pco_instr *next = pco_next_instr(first);
      for (unsigned i = 1; i < limit; i++, next = pco_next_instr(next)) {
         if (!next || next->parent_block != block ||
             !in_sample_window(next, allow_vreg_stage))
            break;

         bool dependent = false;
         for (unsigned j = 0; j < count; j++) {
            if (instr_has_sample_window_dep(pending[j], next)) {
               dependent = true;
               break;
            }
         }
         if (next->op == PCO_OP_SMP) {
            if (dependent)
               break;
            pending[count++] = next;
            end = count;
            if (++samples == max_samples)
               break;
         } else if (dependent) {
            pending[count++] = next;
         }
      }

      /* Leave any dependents found after the last sample in place. */
      pco_instr *last = pending[end - 1];
      first = pco_next_instr(last);
      for (unsigned i = 1; i < end; i++) {
         if (pending[i]->op == PCO_OP_SMP)
            continue;
         list_del(&pending[i]->link);
         list_add(&pending[i]->link, &last->link);
         last = pending[i];
         progress = true;
      }
   }
   return progress;
}

static bool is_volcanic_ssa_fop(const pco_instr *instr, const pco_block *block)
{
   if (!instr || instr->parent_block != block)
      return false;
   if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL &&
       instr->op != PCO_OP_FMAD && instr->op != PCO_OP_FFLR &&
       instr->op != PCO_OP_FFRC &&
       !(instr->op == PCO_OP_MOVI32 && pco_ref_is_imm(instr->src[0])))
      return false;
   if (instr->num_dests != 1 || !pco_ref_is_ssa(instr->dest[0]) ||
       pco_ref_get_bits(instr->dest[0]) != 32 ||
       pco_ref_get_chans(instr->dest[0]) != 1 ||
       !pco_instr_has_default_exec(instr) || pco_instr_get_rpt(instr) > 1 ||
       pco_instr_get_end(instr) || pco_instr_get_atom(instr))
      return false;
   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_vreg(*psrc))
         return false;
   }
   return true;
}

/* Group contiguous pure-SSA 32-bit FOP instructions in Volcanic
 * shaders by dependency wave so independent channels (RGBA blend, lerp, 4x4
 * matrix transforms) coalesce onto a single wait-fence tail instead of
 * stalling on each intermediate scalar RAW dependency.
 */
static bool schedule_volcanic_ssa_fop_waves(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         pco_instr *instr = pco_first_instr(block);
         while (instr && instr->parent_block == block) {
            if (!is_volcanic_ssa_fop(instr, block)) {
               instr = pco_next_instr(instr);
               continue;
            }

            pco_instr *run[16];
            unsigned count = 0;
            pco_instr *cur = instr;
            while (count < ARRAY_SIZE(run) &&
                   is_volcanic_ssa_fop(cur, block)) {
               run[count++] = cur;
               cur = pco_next_instr(cur);
            }

            if (count >= 3) {
               unsigned wave[16] = { 0 };
               unsigned wave_counts[16] = { 0 };
               unsigned max_wave = 0;
               unsigned max_width = 0;

               for (unsigned i = 0; i < count; ++i) {
                  unsigned d = 0;
                  pco_foreach_instr_src_ssa (psrc, run[i]) {
                     for (unsigned j = 0; j < i; ++j) {
                        if (psrc->val == run[j]->dest[0].val) {
                           d = MAX2(d, wave[j] + 1U);
                           break;
                        }
                     }
                  }
                  wave[i] = d;
                  wave_counts[d]++;
                  max_wave = MAX2(max_wave, d);
                  max_width = MAX2(max_width, wave_counts[d]);
               }

               /* Keep immediate materializations right before their earliest
                * consumer wave inside the run instead of hoisting them to
                * wave 0, and bound wave width over FOP ops only.
                */
               for (unsigned i = 0; i < count; ++i) {
                  if (run[i]->op != PCO_OP_MOVI32)
                     continue;
                  unsigned earliest = max_wave + 1U;
                  for (unsigned j = i + 1; j < count; ++j) {
                     pco_foreach_instr_src_ssa (psrc, run[j]) {
                        if (psrc->val == run[i]->dest[0].val) {
                           earliest = MIN2(earliest, wave[j]);
                           break;
                        }
                     }
                  }
                  if (earliest <= max_wave) {
                     wave_counts[wave[i]]--;
                     wave[i] = earliest;
                     wave_counts[earliest]++;
                  }
               }
               max_width = 0;
               for (unsigned i = 0; i < count; ++i) {
                  if (run[i]->op != PCO_OP_MOVI32)
                     max_width = MAX2(max_width, wave_counts[wave[i]]);
               }

               /* Only reorder when there are multiple waves, bounded live
                * width (<= 4 channels/rows to avoid temp pressure inflation),
                * and wave order actually differs from original order.
                */
               bool out_of_order = false;
               for (unsigned i = 1; i < count; ++i) {
                  if (wave[i] < wave[i - 1]) {
                     out_of_order = true;
                     break;
                  }
               }

               if (out_of_order && max_wave >= 1 && max_width <= 4) {
                  struct list_head *anchor = run[0]->link.prev;
                  for (unsigned i = 0; i < count; ++i)
                     list_del(&run[i]->link);
                  for (unsigned w = 0; w <= max_wave; ++w) {
                     for (unsigned i = 0; i < count; ++i) {
                        if (wave[i] == w && run[i]->op == PCO_OP_MOVI32) {
                           list_add(&run[i]->link, anchor);
                           anchor = &run[i]->link;
                        }
                     }
                     for (unsigned i = 0; i < count; ++i) {
                        if (wave[i] == w && run[i]->op != PCO_OP_MOVI32) {
                           list_add(&run[i]->link, anchor);
                           anchor = &run[i]->link;
                        }
                     }
                  }
                  progress = true;
               }
            }

            instr = cur;
         }
      }
   }

   return progress;
}

static bool is_volcanic_compute_fop(const pco_instr *instr, const pco_block *block)
{
   return instr && instr->parent_block == block &&
          (instr->op == PCO_OP_FADD || instr->op == PCO_OP_FMUL ||
           instr->op == PCO_OP_FMAD) &&
          instr->num_dests == 1 &&
          (pco_ref_is_ssa(instr->dest[0]) || pco_ref_is_vreg(instr->dest[0])) &&
          pco_ref_get_bits(instr->dest[0]) == 32 &&
          pco_ref_get_chans(instr->dest[0]) == 1 &&
          pco_instr_has_default_exec(instr) && pco_instr_get_rpt(instr) <= 1 &&
          !pco_instr_get_end(instr) && !pco_instr_get_atom(instr);
}

static bool match_compute_fma_chain(pco_instr *start, pco_block *block,
                                    pco_instr **mul_out,
                                    pco_instr **mad_out,
                                    pco_ref *vreg_out,
                                    pco_instr **next_out)
{
   if (!is_volcanic_compute_fop(start, block) || start->op != PCO_OP_FMUL ||
       !pco_ref_is_ssa(start->dest[0]))
      return false;

   pco_instr *p1 = pco_next_instr(start);
   if (!is_volcanic_compute_fop(p1, block) || p1->op != PCO_OP_FMAD)
      return false;

   bool uses_mul = false;
   pco_foreach_instr_src_ssa (psrc, p1)
      uses_mul |= (psrc->val == start->dest[0].val);
   if (!uses_mul)
      return false;

   *mul_out = start;
   *mad_out = p1;
   *vreg_out = pco_ref_is_vreg(p1->dest[0]) ? p1->dest[0] : pco_ref_null();
   *next_out = pco_next_instr(p1);
   return true;
}

static bool block_in_loop(const pco_block *block)
{
   for (const pco_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == PCO_CF_NODE_TYPE_LOOP)
         return true;
   }
   return false;
}

static bool fop_chain_reads_prev(const pco_instr *ins,
                                 const pco_instr *prev_mul,
                                 const pco_instr *prev_mad,
                                 pco_ref prev_vreg)
{
   pco_foreach_instr_src_ssa (psrc, ins) {
      if (psrc->val == prev_mul->dest[0].val ||
          (pco_ref_is_ssa(prev_mad->dest[0]) &&
           psrc->val == prev_mad->dest[0].val))
         return true;
   }
   pco_foreach_instr_src (psrc, ins) {
      if (pco_ref_is_vreg(*psrc) && pco_ref_is_vreg(prev_vreg) &&
          psrc->val == prev_vreg.val)
         return true;
   }
   return false;
}

static bool pco_instr_reads_vreg(const pco_instr *ins, pco_ref vreg)
{
   if (!pco_ref_is_vreg(vreg))
      return false;
   pco_foreach_instr_src (psrc, ins) {
      if (pco_ref_is_vreg(*psrc) && psrc->val == vreg.val)
         return true;
   }
   return false;
}

/* Under high register pressure, un-interleave consecutive (fmul x k) +
 * (fmad x k) runs into scalar (fmul, fmad) pairs so each product dies
 * immediately instead of holding k live intermediates simultaneously.
 */
static bool serialize_volcanic_ssa_fop_pairs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      unsigned *uses = calloc(func->next_ssa, sizeof(*uses));
      if (!uses)
         continue;

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (src, instr)
            uses[src->val]++;
      }

      pco_foreach_block_in_func (block, func) {
         pco_instr *instr = pco_first_instr(block);
         while (instr && instr->parent_block == block) {
            pco_instr *muls[4], *mads[4];
            unsigned k = 0;
            pco_instr *cur = instr;

            while (k < 4U && is_volcanic_compute_fop(cur, block) &&
                   cur->op == PCO_OP_FMUL && pco_ref_is_ssa(cur->dest[0]) &&
                   uses[cur->dest[0].val] == 1U) {
               muls[k++] = cur;
               cur = pco_next_instr(cur);
            }

            if (k < 2U) {
               instr = pco_next_instr(instr);
               continue;
            }

            bool ok = true;
            for (unsigned i = 0; i < k; ++i) {
               if (!is_volcanic_compute_fop(cur, block) ||
                   cur->op != PCO_OP_FMAD || !pco_ref_is_ssa(cur->dest[0])) {
                  ok = false;
                  break;
               }
               bool uses_own = false;
               pco_foreach_instr_src_ssa (src, cur) {
                  if (src->val == muls[i]->dest[0].val) {
                     uses_own = true;
                  } else {
                     for (unsigned j = 0; j < k; ++j) {
                        if (src->val == muls[j]->dest[0].val ||
                            (j < i && src->val == mads[j]->dest[0].val))
                           ok = false;
                     }
                  }
               }
               if (!uses_own)
                  ok = false;
               if (!ok)
                  break;
               mads[i] = cur;
               cur = pco_next_instr(cur);
            }

            if (!ok) {
               instr = pco_next_instr(instr);
               continue;
            }

            struct list_head *anchor = muls[0]->link.prev;
            for (unsigned i = 0; i < k; ++i) {
               list_del(&muls[i]->link);
               list_add(&muls[i]->link, anchor);
               anchor = &muls[i]->link;
               list_del(&mads[i]->link);
               list_add(&mads[i]->link, anchor);
               anchor = &mads[i]->link;
            }
            progress = true;
            instr = cur;
         }
      }

      free(uses);
   }

   return progress;
}

/* Group runs of 4 independent compute (fmul + fmad) chains inside loops so
 * the 4 fmuls coalesce onto one tail fence and the 4 fmads wait once
 * instead of stalling on every scalar pair.
 */
static bool schedule_volcanic_compute_fop_waves(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      if (func->next_vreg > 96U)
         continue;
      pco_foreach_block_in_func (block, func) {
         if (!block_in_loop(block))
            continue;
         pco_instr *instr = pco_first_instr(block);
         while (instr && instr->parent_block == block) {
            pco_instr *muls[4], *mads[4];
            pco_ref vregs[4];
            unsigned count = 0;
            pco_instr *cur = instr;

            while (count < 4U) {
               pco_instr *next = NULL;
               if (!match_compute_fma_chain(cur, block, &muls[count],
                                            &mads[count], &vregs[count], &next))
                  break;

               bool conflict = false;
               for (unsigned prev = 0; prev < count && !conflict; ++prev) {
                  if ((pco_ref_is_vreg(vregs[count]) &&
                       pco_ref_is_vreg(vregs[prev]) &&
                       vregs[count].val == vregs[prev].val) ||
                      fop_chain_reads_prev(muls[count], muls[prev], mads[prev],
                                           vregs[prev]) ||
                      fop_chain_reads_prev(mads[count], muls[prev], mads[prev],
                                           vregs[prev]) ||
                      pco_instr_reads_vreg(muls[prev], vregs[count]) ||
                      pco_instr_reads_vreg(mads[prev], vregs[count]))
                     conflict = true;
               }
               if (conflict)
                  break;

               count++;
               cur = next;
            }

            if (count >= 2U) {
               struct list_head *anchor = muls[0]->link.prev;
               for (unsigned i = 0; i < count; ++i) {
                  list_del(&muls[i]->link);
                  list_add(&muls[i]->link, anchor);
                  anchor = &muls[i]->link;
               }
               for (unsigned i = 0; i < count; ++i) {
                  list_del(&mads[i]->link);
                  list_add(&mads[i]->link, anchor);
                  anchor = &mads[i]->link;
               }
               progress = true;
               instr = cur;
               continue;
            }

            instr = pco_next_instr(instr);
         }
      }
   }

   return progress;
}

/* Memory operations whose latency can hide the predicate scoreboard
 * between two comparison groups.
 */
static bool volcanic_select_memop(enum pco_op op)
{
   switch (op) {
   case PCO_OP_SMP:
   case PCO_OP_SMP_DYNIDX:
   case PCO_OP_SMP_WRT:
   case PCO_OP_SMP_WRT_DYNIDX:
   case PCO_OP_LD:
   case PCO_OP_LD_BOUNDED:
   case PCO_OP_LD_BLOCK:
   case PCO_OP_LD_BUFFER:
   case PCO_OP_LD_LOCAL:
   case PCO_OP_LD_REGBL:
   case PCO_OP_ST:
   case PCO_OP_ST32:
   case PCO_OP_ST32_BUFFER:
   case PCO_OP_ST_LOCAL:
   case PCO_OP_ST_TILED:
      return true;
   default:
      return false;
   }
}

/* Scalarized vector selects often share a comparison. Keep it in P0 when
 * every use is in the immediately following run: an intervening instruction
 * (including a bounded load) could implicitly overwrite the predicate.
 *
 * P0 is the only predicate, so groups in one function serialize on it:
 * a comparison cannot issue until the previous group's selects have read
 * P0. With few groups, or with memory operations whose latency covers the
 * wait, that costs less than the packets saved. In a purely arithmetic
 * shader with many groups it dominates instead, and takes longer than the
 * register selects it replaces despite fewer packets. Skip the conversion
 * there: no selects at all when groups outnumber memory operations
 * by more than two to one.
 */
#define VOLCANIC_MAX_P0_GROUPS 8U
#define VOLCANIC_SELECT_P0_WINDOW 6U

/* Strictly whitelist scalar ALU/copy ops whose Volcanic lowering never reads
 * or writes P0 so a comparison can stay in P0 across a short intervening run.
 */
static bool volcanic_instr_preserves_p0(const pco_instr *instr)
{
   if ((pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr)) ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)))
      return false;

   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_pred(*pdest))
         return false;
   }
   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_pred(*psrc))
         return false;
   }

   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_MBYP:
   case PCO_OP_MOV:
   case PCO_OP_MOVI32:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FSQRT:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FEXP:
   case PCO_OP_FFLR:
   case PCO_OP_FFRC:
   case PCO_OP_FCEIL:
   case PCO_OP_FDSX:
   case PCO_OP_FDSXF:
   case PCO_OP_FDSY:
   case PCO_OP_FDSYF:
   case PCO_OP_UNPCK:
   case PCO_OP_COMP:
   case PCO_OP_VEC:
      return true;
   case PCO_OP_PCK:
      return pco_instr_get_pck_fmt(instr) != PCO_PCK_FMT_COV;
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
      return pco_ref_is_null(instr->src[2]) &&
             (!pco_instr_has_sat(instr) || !pco_instr_get_sat(instr));
   case PCO_OP_IMADD32:
      return pco_ref_is_null(instr->src[3]) &&
             (!pco_instr_has_sat(instr) || !pco_instr_get_sat(instr));
   default:
      return false;
   }
}

static bool volcanic_is_matching_bcsel(const pco_instr *instr, pco_ref cmp_dest)
{
   return instr->op == PCO_OP_BCSEL && pco_instr_has_default_exec(instr) &&
          pco_instr_get_rpt(instr) == 1 && !pco_instr_get_atom(instr) &&
          !pco_instr_get_end(instr) &&
          pco_refs_are_equal(instr->src[0], cmp_dest, true) &&
          !pco_refs_are_equal(instr->src[1], cmp_dest, true) &&
          !pco_refs_are_equal(instr->src[2], cmp_dest, true) &&
          !pco_ref_has_mods_set(instr->src[1]) &&
          !pco_ref_has_mods_set(instr->src[2]);
}

static bool match_volcanic_select_group(pco_instr *cmp,
                                        const unsigned *uses,
                                        unsigned max_gap,
                                        pco_instr **last_sel_out)
{
   if (cmp->op != PCO_OP_BCMP || !pco_ref_is_ssa(cmp->dest[0]) ||
       !pco_ref_is_scalar(cmp->dest[0]) || !pco_instr_has_default_exec(cmp) ||
       pco_instr_get_rpt(cmp) != 1 || pco_instr_get_end(cmp) ||
       pco_instr_get_atom(cmp))
      return false;

   const unsigned total_uses = uses[cmp->dest[0].val];
   if (!total_uses)
      return false;

   unsigned count = 0;
   unsigned gap = 0;
   pco_instr *last_sel = NULL;
   for (pco_instr *cur = pco_next_instr(cmp);
        cur && cur->parent_block == cmp->parent_block && count < total_uses;
        cur = pco_next_instr(cur)) {
      if (volcanic_is_matching_bcsel(cur, cmp->dest[0])) {
         count++;
         last_sel = cur;
         continue;
      }
      if (gap >= max_gap || !volcanic_instr_preserves_p0(cur))
         break;
      bool reads_cmp = false;
      pco_foreach_instr_src (psrc, cur) {
         if (pco_ref_is_ssa(*psrc) && psrc->val == cmp->dest[0].val) {
            reads_cmp = true;
            break;
         }
      }
      if (reads_cmp)
         break;
      gap++;
   }

   if (!count || count != total_uses)
      return false;
   if (last_sel_out)
      *last_sel_out = last_sel;
   return true;
}

static bool schedule_volcanic_selects(pco_func *func)
{
   unsigned *uses = calloc(func->next_ssa, sizeof(*uses));
   if (!uses)
      return false;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (src, instr)
         uses[src->val]++;
   }

   unsigned max_gap =
      func->parent_shader->data.volcanic.high_reg_pressure
         ? 0U
         : VOLCANIC_SELECT_P0_WINDOW;

   unsigned groups = 0, memops = 0;
   pco_foreach_instr_in_func (instr, func) {
      if (volcanic_select_memop(instr->op))
         memops++;
   }
   pco_foreach_instr_in_func (cmp, func) {
      if (match_volcanic_select_group(cmp, uses, max_gap, NULL))
         groups++;
   }
   if (groups > VOLCANIC_MAX_P0_GROUPS && groups > 2U * memops && max_gap > 0U) {
      max_gap = 0U;
      groups = 0U;
      pco_foreach_instr_in_func (cmp, func) {
         if (match_volcanic_select_group(cmp, uses, 0U, NULL))
            groups++;
      }
   }
   if (groups > VOLCANIC_MAX_P0_GROUPS && groups > 2U * memops) {
      free(uses);
      return false;
   }

   bool progress = false;
   pco_foreach_instr_in_func (cmp, func) {
      pco_instr *last_sel = NULL;
      if (!match_volcanic_select_group(cmp, uses, max_gap, &last_sel))
         continue;

      pco_ref orig_dest = cmp->dest[0];
      cmp->dest[0] = pco_p0;
      for (pco_instr *cur = pco_next_instr(cmp); ; cur = pco_next_instr(cur)) {
         if (volcanic_is_matching_bcsel(cur, orig_dest)) {
            cur->op = PCO_OP_PSEL;
            cur->src[0] = pco_p0;
         }
         if (cur == last_sel)
            break;
      }
      progress = true;
   }
   free(uses);
   return progress;
}

#define VOLCANIC_COND_CHAIN_MAX 8U
#define VOLCANIC_COND_CHAIN_MAX_BODY 16U

struct volcanic_cond_chain {
   pco_instr *cmps[VOLCANIC_COND_CHAIN_MAX];
   pco_instr *joins[VOLCANIC_COND_CHAIN_MAX];
   unsigned num_cmps;
   unsigned num_joins;
};

/* Collect the compares ANDed together in ref. They move to the end of the
 * block, so only allow sources which nothing in between can overwrite.
 */
static bool collect_volcanic_cond_chain(struct volcanic_cond_chain *chain,
                                        pco_instr **defs, const unsigned *uses,
                                        const pco_block *block, pco_ref ref)
{
   if (!pco_ref_is_ssa(ref) || !pco_ref_is_scalar(ref) ||
       pco_ref_has_mods_set(ref) || uses[ref.val] != 1U)
      return false;

   pco_instr *def = defs[ref.val];
   if (!def || def->parent_block != block || !pco_instr_has_default_exec(def) ||
       pco_instr_get_rpt(def) != 1U || pco_instr_get_atom(def) ||
       pco_instr_get_end(def))
      return false;

   if (def->op == PCO_OP_LOGICAL) {
      if (pco_instr_get_logiop(def) != PCO_LOGIOP_AND ||
          !pco_ref_is_null(def->src[0]) || !pco_ref_is_null(def->src[2]) ||
          chain->num_joins == ARRAY_SIZE(chain->joins))
         return false;
      chain->joins[chain->num_joins++] = def;
      return collect_volcanic_cond_chain(chain, defs, uses, block,
                                         def->src[1]) &&
             collect_volcanic_cond_chain(chain, defs, uses, block, def->src[3]);
   }

   if (def->op != PCO_OP_BCMP || chain->num_cmps == ARRAY_SIZE(chain->cmps))
      return false;

   switch (pco_instr_get_tst_type_main(def)) {
   case PCO_TST_TYPE_MAIN_F32:
   case PCO_TST_TYPE_MAIN_S32:
   case PCO_TST_TYPE_MAIN_U32:
      break;
   default:
      return false;
   }

   pco_foreach_instr_src (src, def) {
      if (pco_ref_is_ssa(*src) || pco_ref_is_imm(*src))
         continue;
      if (!pco_ref_is_hwreg(*src))
         return false;
      switch (pco_ref_get_reg_class(*src)) {
      case PCO_REG_CLASS_SHARED:
      case PCO_REG_CLASS_CONST:
      case PCO_REG_CLASS_VOLCANIC_CONST:
         break;
      default:
         return false;
      }
   }

   chain->cmps[chain->num_cmps++] = def;
   return true;
}

static bool volcanic_if_body_is_short(pco_if *pif)
{
   if (!list_is_singular(&pif->then_body))
      return false;

   pco_cf_node *body = pco_cf_node_head(&pif->then_body);
   return body->type == PCO_CF_NODE_TYPE_BLOCK &&
          list_length(&pco_cf_node_as_block(body)->instrs) <=
             VOLCANIC_COND_CHAIN_MAX_BODY;
}

static bool volcanic_pred_body_can_flip(pco_block *tbody)
{
   pco_foreach_instr_in_block (in, tbody) {
      if (in->op == PCO_OP_CNDSM) {
         if (!pco_instr_has_cnd(in))
            return false;
         enum pco_cnd c = pco_instr_get_cnd(in);
         if (c != PCO_CND_P0_FALSE && c != PCO_CND_P0_TRUE)
            return false;
         continue;
      }
      if (in->op == PCO_OP_BR) {
         if (!pco_instr_has_branch_cnd(in) ||
             pco_instr_get_branch_cnd(in) != PCO_BRANCH_CND_ALLINST)
            return false;
         continue;
      }
      if ((in->op != PCO_OP_MBYP && in->op != PCO_OP_MOV &&
           in->op != PCO_OP_MOVI32) ||
          !pco_instr_has_exec_cnd(in))
         return false;
      enum pco_exec_cnd ec = pco_instr_get_exec_cnd(in);
      if (ec != PCO_EXEC_CND_E1_Z0 && ec != PCO_EXEC_CND_E1_Z1)
         return false;
      pco_foreach_instr_src (s, in) {
         if (pco_ref_is_pred(*s))
            return false;
      }
      pco_foreach_instr_dest (d, in) {
         if (pco_ref_is_pred(*d))
            return false;
      }
   }
   return true;
}

static bool chain_volcanic_if_cond(pco_block *prologue, pco_instr **defs,
                                   const unsigned *uses)
{
   pco_if *pif_obj = pco_cf_node_as_if(prologue->cf_node.parent);
   if (!volcanic_if_body_is_short(pif_obj))
      return false;

   pco_instr *tst = pco_first_instr(prologue);

   /* The first use of the EMC initializes it, which emits no code. */
   if (tst && tst->op == PCO_OP_CNDST &&
       pco_instr_get_cnd(tst) == PCO_CND_ALWAYS)
      tst = pco_next_instr(tst);

   if (!tst || tst->op != PCO_OP_TSTZ || !pco_ref_is_null(tst->dest[0]) ||
       !pco_instr_has_default_exec(tst) || !pco_ref_is_ssa(tst->src[0]))
      return false;

   pco_instr *cndst = pco_next_instr(tst);
   if (cndst && cndst->parent_block != prologue)
      cndst = NULL;

   pco_block *pred_tbody = NULL;
   enum pco_cnd cnd = PCO_CND_ALWAYS;
   if (pif_obj->pred_exec) {
      if (cndst || !list_is_empty(&pif_obj->else_body) ||
          !list_is_singular(&pif_obj->then_body))
         return false;
      pco_cf_node *tn = pco_cf_node_head(&pif_obj->then_body);
      if (tn->type != PCO_CF_NODE_TYPE_BLOCK)
         return false;
      pred_tbody = pco_cf_node_as_block(tn);
      if (!volcanic_pred_body_can_flip(pred_tbody))
         return false;
   } else {
      if (!cndst || cndst->op != PCO_OP_CNDST)
         return false;

      cnd = pco_instr_get_cnd(cndst);
      if (cnd != PCO_CND_P0_FALSE && cnd != PCO_CND_P0_TRUE)
         return false;
   }

   const pco_instr *def = defs[tst->src[0].val];
   if (!def)
      return false;

   /* The IF has to follow the block directly, for both to run the same lanes. */
   const pco_cf_node *pif = prologue->cf_node.parent;
   const pco_cf_node *prev = &def->parent_block->cf_node;
   if (prev->parent != pif->parent || prev->flag != pif->flag ||
       prev->link.next != &pif->link)
      return false;

   struct volcanic_cond_chain chain = { 0 };
   if (!collect_volcanic_cond_chain(&chain, defs, uses, def->parent_block,
                                    tst->src[0]) ||
       chain.num_cmps < 2U)
      return false;

   for (unsigned i = 0U; i < chain.num_cmps; ++i) {
      pco_instr *cmp = chain.cmps[i];
      cmp->dest[0] = pco_p0;
      if (i)
         pco_instr_set_exec_cnd(cmp, PCO_EXEC_CND_E1_Z1);

      pco_builder b = pco_builder_create(prologue->parent_func,
                                         pco_cursor_before_instr(tst));
      list_del(&cmp->link);
      pco_builder_insert_instr(&b, cmp);
   }

   /* TSTZ sets P0 if the condition is false, but the chain if it is true. */
   if (pred_tbody) {
      pco_foreach_instr_in_block (in, pred_tbody) {
         if (in->op == PCO_OP_CNDSM) {
            enum pco_cnd cur = pco_instr_get_cnd(in);
            pco_instr_set_cnd(in,
                              cur == PCO_CND_P0_FALSE ? PCO_CND_P0_TRUE
                                                      : PCO_CND_P0_FALSE);
         } else if (in->op != PCO_OP_BR) {
            enum pco_exec_cnd ec = pco_instr_get_exec_cnd(in);
            pco_instr_set_exec_cnd(
               in, ec == PCO_EXEC_CND_E1_Z0 ? PCO_EXEC_CND_E1_Z1
                                            : PCO_EXEC_CND_E1_Z0);
         }
      }
   } else {
      pco_instr_set_cnd(cndst,
                        cnd == PCO_CND_P0_FALSE ? PCO_CND_P0_TRUE
                                                : PCO_CND_P0_FALSE);
   }

   pco_instr_delete(tst);
   for (unsigned i = 0U; i < chain.num_joins; ++i)
      pco_instr_delete(chain.joins[i]);
   return true;
}

/* The condition of an IF such as a < b && c < d normally goes through TEMPs:
 * each compare writes P0 and selects 0/~0 into a register, BIT ops join those,
 * and TSTZ gets the result back to P0. The steps are on different pipes, so
 * each one waits for a fence.
 *
 * CNDST only needs P0, so keep it there: run every compare after the first
 * only in the lanes where P0 is still set. The other lanes keep P0 clear.
 *
 * This needs all the terms to be compares only used here. Testing a bool which
 * is in a register anyway just adds another serialized write of P0. Also limit
 * it to IFs around a short block, where the condition is much of the cost: ones
 * around a large body didn't get faster, and some got slightly slower.
 */
static bool chain_volcanic_if_conds(pco_func *func)
{
   if (!func->next_ssa)
      return false;

   bool progress = false;
   void *mem_ctx = ralloc_context(NULL);
   pco_instr **defs =
      rzalloc_array_size(mem_ctx, sizeof(*defs), func->next_ssa);
   unsigned *uses = rzalloc_array_size(mem_ctx, sizeof(*uses), func->next_ssa);

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (dest, instr)
         defs[dest->val] = instr;
      pco_foreach_instr_src_ssa (src, instr)
         uses[src->val]++;
   }

   pco_foreach_block_in_func (block, func) {
      if (block->cf_node.flag == PCO_CF_NODE_FLAG_PROLOGUE &&
          block->cf_node.parent->type == PCO_CF_NODE_TYPE_IF)
         progress |= chain_volcanic_if_cond(block, defs, uses);
   }

   ralloc_free(mem_ctx);
   return progress;
}

/**
 * \brief Schedules instructions and inserts waits.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */

/* Software-pipeline 4-wide UNPCK (+ its pure LOGICAL/SHIFT feeding ops) ahead
 * of an immediately-preceding 4-op FOP reduction group when the two groups
 * are data-independent (hiding async MOV(UPCK) latency behind the prior FOP
 * wave on the opposite wait fence).
 * Guarded to functions where adding 4 live float temps stays safely inside
 * the target occupancy bucket (no spill / no occupancy cliff).
 */
static bool is_upck_fop_op(enum pco_op op)
{
   return op == PCO_OP_FMUL || op == PCO_OP_FMAD || op == PCO_OP_FADD;
}

static bool instr_defs_ssa_val(const pco_instr *instr, unsigned val)
{
   pco_foreach_instr_dest_ssa (d, instr) {
      if (d->val == val)
         return true;
   }
   return false;
}

static unsigned volcanic_occ_bucket(unsigned temps)
{
   const unsigned base = MIN2(MAX2(ALIGN_POT(MAX2(temps, 1U), 8U), 32U), 256U);
   const unsigned occ = pco_volcanic_compute_occ_bucket(base);
   unsigned b = base;
   while (b < 256U && pco_volcanic_compute_occ_bucket(b + 8U) == occ)
      b += 8U;
   return b;
}

static unsigned volcanic_block_headroom(pco_func *func, pco_block *block)
{
   unsigned n = func->next_ssa;
   if (!n)
      return 0U;
   bool *def_in = rzalloc_array_size(func, sizeof(bool), n);
   bool *used_in = rzalloc_array_size(func, sizeof(bool), n);
   bool *used_out = rzalloc_array_size(func, sizeof(bool), n);
   bool *def_before = rzalloc_array_size(func, sizeof(bool), n);
   unsigned *chans = rzalloc_array_size(func, sizeof(unsigned), n);
   unsigned *last_use = rzalloc_array_size(func, sizeof(unsigned), n);
   unsigned *def_pos = rzalloc_array_size(func, sizeof(unsigned), n);

   unsigned pos = 0;
   bool seen_block = false;
   pco_foreach_block_in_func (b, func) {
      bool in_blk = (b == block);
      if (in_blk)
         seen_block = true;
      pco_foreach_instr_in_block (it, b) {
         if (in_blk)
            pos++;
         pco_foreach_instr_dest_ssa (d, it) {
            if (d->val >= n) continue;
            if (!chans[d->val])
               chans[d->val] = MAX2(pco_ref_get_chans(*d), 1U);
            if (it->op == PCO_OP_COMP || it->op == PCO_OP_VEC)
               continue;
            if (in_blk) {
               def_in[d->val] = true;
               def_pos[d->val] = pos;
            } else if (!seen_block) {
               def_before[d->val] = true;
            }
         }
         pco_foreach_instr_src_ssa (sr, it) {
            if (sr->val >= n) continue;
            if (!chans[sr->val])
               chans[sr->val] = MAX2(pco_ref_get_chans(*sr), 1U);
            if (in_blk) {
               used_in[sr->val] = true;
               last_use[sr->val] = pos;
            } else if (seen_block) {
               used_out[sr->val] = true;
            }
         }
      }
   }

   int *ddelta = rzalloc_array_size(func, sizeof(int), pos + 2U);
   unsigned live_across = 0;
   for (unsigned v = 0; v < n; ++v) {
      if (!chans[v]) continue;
      if (def_before[v] && (used_in[v] || used_out[v])) {
         if (used_out[v]) {
            live_across += chans[v];
         } else {
            ddelta[0] += (int)chans[v];
            ddelta[last_use[v]] -= (int)chans[v];
         }
      } else if (def_in[v]) {
         if (used_out[v]) {
            ddelta[def_pos[v]] += (int)chans[v];
         } else if (last_use[v] > def_pos[v]) {
            ddelta[def_pos[v]] += (int)chans[v];
            ddelta[last_use[v]] -= (int)chans[v];
         }
      }
   }

   int cur = (int)live_across;
   unsigned peak = live_across;
   for (unsigned i = 0; i <= pos; ++i) {
      cur += ddelta[i];
      if (cur > (int)peak)
         peak = (unsigned)cur;
   }

   ralloc_free(def_in);
   ralloc_free(used_in);
   ralloc_free(used_out);
   ralloc_free(def_before);
   ralloc_free(chans);
   ralloc_free(last_use);
   ralloc_free(def_pos);
   ralloc_free(ddelta);

   unsigned bucket = volcanic_occ_bucket(peak);
   return (bucket > peak) ? (bucket - peak) : 0U;
}

static bool block_has_upck_prefetch_headroom_margin(pco_func *func, pco_block *block, unsigned margin)
{
   return volcanic_block_headroom(func, block) >= margin;
}

static bool instr_depends_on_range(const pco_instr *cand, pco_instr *first,
                                   pco_instr *last)
{
   pco_foreach_instr_src_ssa (s, cand) {
      for (pco_instr *it = first; it; it = pco_next_instr(it)) {
         if (instr_defs_ssa_val(it, s->val))
            return true;
         if (it == last)
            break;
      }
   }
   return false;
}


enum volcanic_alu_pipe {
   VALU_PIPE_INT = 0,
   VALU_PIPE_BIT = 1,
   VALU_PIPE_MOV = 2,
   VALU_PIPE_SEL = 3,
   VALU_PIPE_COUNT = 4,
};

static int volcanic_pure_alu_pipe(const pco_instr *in)
{
   if ((pco_instr_has_exec_cnd(in) && !pco_instr_has_default_exec(in)) ||
       (pco_instr_has_rpt(in) && pco_instr_get_rpt(in) != 1U) ||
       (pco_instr_has_atom(in) && pco_instr_get_atom(in)) ||
       (pco_instr_has_end(in) && pco_instr_get_end(in)) ||
       in->num_dests != 1 || !pco_ref_is_ssa(in->dest[0]) ||
       pco_ref_get_chans(in->dest[0]) != 1U)
      return -1;
   pco_foreach_instr_src (sr, in) {
      if (pco_ref_is_drc(*sr) || pco_ref_is_pred(*sr) || pco_ref_has_mods_set(*sr))
         return -1;
   }
   switch (in->op) {
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
      return pco_ref_is_null(in->src[2]) ? VALU_PIPE_INT : -1;
   case PCO_OP_SHIFT:
      return VALU_PIPE_INT;
   case PCO_OP_LOGICAL:
      return (pco_ref_is_null(in->src[0]) && pco_ref_is_null(in->src[2])) ? VALU_PIPE_BIT : -1;
   case PCO_OP_UNPCK:
      return (pco_instr_get_pck_fmt(in) == PCO_PCK_FMT_U32 ||
              pco_instr_get_pck_fmt(in) == PCO_PCK_FMT_S32)
                ? VALU_PIPE_MOV
                : -1;
   case PCO_OP_BCMP:
   case PCO_OP_BCSEL:
      return VALU_PIPE_SEL;
   default:
      return -1;
   }
}

static bool volcanic_alu_run_sched(pco_func *func, pco_block *block,
                                   pco_instr *first, pco_instr *last)
{
   unsigned cap = 0;
   for (pco_instr *it = first; it; it = pco_next_instr(it)) {
      cap++;
      if (it == last)
         break;
   }
   if (cap < 6U || cap > 96U)
      return false;

   /* Leave select-dominated runs to schedule_volcanic_selects(); wave-grouping
    * only pays off when wf_tail-eligible INT/BIT/MOV ops dominate the run.
    */
   unsigned n_sel = 0, n_alu = 0;
   for (pco_instr *it = first; it; it = pco_next_instr(it)) {
      if (volcanic_pure_alu_pipe(it) == VALU_PIPE_SEL)
         n_sel++;
      else
         n_alu++;
      if (it == last)
         break;
   }
   if (n_sel > n_alu)
      return false;

   pco_instr **ins = rzalloc_array_size(func, sizeof(*ins), cap);
   int *pipe = rzalloc_array_size(func, sizeof(*pipe), cap);
   bool *done = rzalloc_array_size(func, sizeof(*done), cap);
   unsigned *in_deg = rzalloc_array_size(func, sizeof(*in_deg), cap);
   unsigned *order = rzalloc_array_size(func, sizeof(*order), cap);
   /* Pair adjacent SHR+AND when const shift/mask so vtry_emit_shr_and_bit keeps firing. */
   int *pair_next = rzalloc_array_size(func, sizeof(*pair_next), cap);
   bool *is_paired_tail = rzalloc_array_size(func, sizeof(*is_paired_tail), cap);

   unsigned idx = 0;
   for (pco_instr *it = first; it; it = pco_next_instr(it)) {
      ins[idx] = it;
      pipe[idx] = volcanic_pure_alu_pipe(it);
      pair_next[idx] = -1;
      idx++;
      if (it == last)
         break;
   }
   for (unsigned i = 0; i + 1 < cap; ++i) {
      if (ins[i]->op == PCO_OP_SHIFT &&
          pco_instr_get_shiftop(ins[i]) == PCO_SHIFTOP_SHR &&
          ins[i + 1]->op == PCO_OP_LOGICAL &&
          pco_instr_get_logiop(ins[i + 1]) == PCO_LOGIOP_AND) {
         unsigned ssa = ins[i]->dest[0].val;
         bool used_later = false;
         bool used_in_next = false;
         pco_foreach_instr_src_ssa (sr, ins[i + 1]) {
            if (sr->val == ssa)
               used_in_next = true;
         }
         for (unsigned k = i + 2; k < cap; ++k) {
            pco_foreach_instr_src_ssa (sr, ins[k]) {
               if (sr->val == ssa)
                  used_later = true;
            }
         }
         if (used_in_next && !used_later) {
            pair_next[i] = (int)(i + 1);
            is_paired_tail[i + 1] = true;
            pipe[i] = VALU_PIPE_BIT;
         }
      }
   }

   /* Build simple O(N^2) SSA dependency DAG inside [first..last]. */
   bool *dep = rzalloc_array_size(func, sizeof(bool), cap * cap);
   for (unsigned j = 0; j < cap; ++j) {
      for (unsigned i = 0; i < j; ++i) {
         unsigned dval = ins[i]->dest[0].val;
         bool has = false;
         pco_foreach_instr_src_ssa (sr, ins[j]) {
            if (sr->val == dval) {
               has = true;
               break;
            }
         }
         if (has && !(pair_next[i] == (int)j)) {
            dep[i * cap + j] = true;
            in_deg[j]++;
         }
      }
   }
   /* Also fold dependencies of paired tail onto head so pair schedules atomically. */
   for (unsigned i = 0; i < cap; ++i) {
      if (pair_next[i] >= 0) {
         unsigned t = (unsigned)pair_next[i];
         for (unsigned k = 0; k < i; ++k) {
            if (dep[k * cap + t] && !dep[k * cap + i]) {
               dep[k * cap + i] = true;
               in_deg[i]++;
            }
         }
      }
   }

   unsigned out_n = 0;
   int cur_pipe = -1;
   unsigned emitted_units = 0;
   while (out_n < cap) {
      unsigned counts[VALU_PIPE_COUNT] = { 0 };
      for (unsigned i = 0; i < cap; ++i) {
         if (!done[i] && !is_paired_tail[i] && in_deg[i] == 0U)
            counts[pipe[i]]++;
      }
      int pick_pipe = cur_pipe;
      if (pick_pipe < 0 || counts[pick_pipe] == 0U) {
         pick_pipe = -1;
         unsigned best = 0;
         /* Tie-break INT -> BIT -> MOV -> SEL. */
         for (int pc = 0; pc < VALU_PIPE_COUNT; ++pc) {
            if (counts[pc] > best) {
               best = counts[pc];
               pick_pipe = pc;
            }
         }
      }

      if (pick_pipe < 0)
         break;
      cur_pipe = pick_pipe;
      int pick = -1;
      for (unsigned i = 0; i < cap; ++i) {
         if (!done[i] && !is_paired_tail[i] && in_deg[i] == 0U && pipe[i] == cur_pipe) {
            pick = (int)i;
            break;
         }
      }
      assert(pick >= 0);
      unsigned u = (unsigned)pick;
      done[u] = true;
      order[out_n++] = u;
      for (unsigned j = 0; j < cap; ++j) {
         if (dep[u * cap + j])
            in_deg[j]--;
      }
      if (pair_next[u] >= 0) {
         unsigned t = (unsigned)pair_next[u];
         done[t] = true;
         order[out_n++] = t;
         for (unsigned j = 0; j < cap; ++j) {
            if (dep[t * cap + j])
               in_deg[j]--;
         }
      }
      emitted_units++;
   }

   bool changed = false;
   if (out_n == cap) {
      for (unsigned i = 0; i < cap; ++i) {
         if (order[i] != i) {
            changed = true;
            break;
         }
      }
   }
   if (changed) {
      pco_instr *anchor = pco_next_instr(last);
      if (anchor && anchor->parent_block != block)
         anchor = NULL;
      struct list_head *insert_before = anchor ? &anchor->link : &block->instrs;
      for (unsigned i = 0; i < cap; ++i) {
         pco_instr *m = ins[order[i]];
         list_del(&m->link);
         list_addtail(&m->link, insert_before);
      }
   }

   ralloc_free(ins);
   ralloc_free(pipe);
   ralloc_free(done);
   ralloc_free(in_deg);
   ralloc_free(order);
   ralloc_free(pair_next);
   ralloc_free(is_paired_tail);
   ralloc_free(dep);
   return changed;
}

static bool schedule_volcanic_alu_waves(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      if (shader->stage != MESA_SHADER_COMPUTE || shader->data.common.uses.barriers)
         continue;
      pco_foreach_block_in_func (block, func) {
         if (!block_in_loop(block))
            continue;
         pco_instr *it = pco_first_instr(block);
         while (it && it->parent_block == block) {
            if (volcanic_pure_alu_pipe(it) < 0) {
               it = pco_next_instr(it);
               continue;
            }
            pco_instr *first = it;
            pco_instr *last = it;
            pco_instr *nx = pco_next_instr(it);
            while (nx && nx->parent_block == block && volcanic_pure_alu_pipe(nx) >= 0) {
               last = nx;
               nx = pco_next_instr(nx);
            }
            progress |= volcanic_alu_run_sched(func, block, first, last);
            it = nx;
         }
      }
   }
   return progress;
}

static bool schedule_volcanic_upck_prefetch(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      /* Conservative gate: skip if too few/no unpacks or non-compute. */
      if (shader->stage != MESA_SHADER_COMPUTE)
         continue;
      if (shader->data.common.uses.barriers)
         continue;
      unsigned n_unpck = 0;
      pco_foreach_instr_in_func (it, func) {
         if (it->op == PCO_OP_UNPCK && pco_instr_get_rpt(it) == 4U &&
             pco_instr_get_pck_fmt(it) == PCO_PCK_FMT_U8888 &&
             pco_instr_get_scale(it))
            n_unpck++;
      }
      if (n_unpck < 4U)
         continue;

      /* Only prefetch when the shader has enough room for one extra quad;
       * in E6i, q4k_soa is 68T (12T free before 80T/oW=6) and q4k_soa_batch
       * is 95T (only 1T free before 96T/oW=5). Leave headroom check in pco
       * via max_ssa_pressure estimate or skip when func->next_vreg > 0.
       */
      pco_foreach_block_in_func (block, func) {
         if (!block_in_loop(block))
            continue;
         if (!block_has_upck_prefetch_headroom_margin(func, block, 8U))
            continue;
         pco_instr *instr = pco_first_instr(block);
         while (instr && instr->parent_block == block) {
            if (instr->op != PCO_OP_UNPCK ||
                pco_instr_get_rpt(instr) != 4U ||
                pco_instr_get_pck_fmt(instr) != PCO_PCK_FMT_U8888 ||
                !pco_instr_get_scale(instr)) {
               instr = pco_next_instr(instr);
               continue;
            }
            /* Collect optional 1-2 pure BIT/SHIFT producers immediately before UNPCK. */
            pco_instr *grp_first = instr;
            pco_instr *prev = pco_prev_instr(instr);
            unsigned pre = 0;
            while (prev && prev->parent_block == block && pre < 2U &&
                   (prev->op == PCO_OP_LOGICAL || prev->op == PCO_OP_SHIFT) &&
                   pco_instr_get_rpt(prev) == 1U &&
                   prev->num_dests == 1 && pco_ref_is_ssa(prev->dest[0]) &&
                   instr_depends_on_range(grp_first, prev, grp_first)) {
               grp_first = prev;
               prev = pco_prev_instr(prev);
               pre++;
            }
            if (pre == 0U || !prev || prev->parent_block != block) {
               instr = pco_next_instr(instr);
               continue;
            }
            /* Skip COMP/VEC pseudos before grp_first to find the preceding FOP run. */
            pco_instr *fop_last = prev;
            while (fop_last && fop_last->parent_block == block &&
                   (fop_last->op == PCO_OP_COMP || fop_last->op == PCO_OP_VEC))
               fop_last = pco_prev_instr(fop_last);
            if (!fop_last || fop_last->parent_block != block ||
                !is_upck_fop_op(fop_last->op)) {
               instr = pco_next_instr(instr);
               continue;
            }
            pco_instr *fop_first = fop_last;
            unsigned nfops = 1U;
            pco_instr *scan = pco_prev_instr(fop_last);
            while (scan && scan->parent_block == block && nfops < 4U &&
                   is_upck_fop_op(scan->op)) {
               fop_first = scan;
               nfops++;
               scan = pco_prev_instr(scan);
            }
            if (nfops < 3U) {
               instr = pco_next_instr(instr);
               continue;
            }
            /* Verify zero dependency from [grp_first .. instr] on [fop_first .. fop_last]
             * (and avoid moving across anything that reads grp_first..instr).
             */
            bool dep = false;
            for (pco_instr *it = grp_first; it; it = pco_next_instr(it)) {
               if (instr_depends_on_range(it, fop_first, prev)) {
                  dep = true;
                  break;
               }
               if (it == instr)
                  break;
            }
            if (dep) {
               instr = pco_next_instr(instr);
               continue;
            }
            /* Move [grp_first .. instr] immediately BEFORE fop_first!
             * (Keep any COMP pseudos attached to UNPCK in place right after instr.)
             */
            pco_instr *next_after = pco_next_instr(instr);
            pco_instr *move_it = grp_first;
            while (move_it) {
               pco_instr *nxt = (move_it == instr) ? NULL : pco_next_instr(move_it);
               list_del(&move_it->link);
               list_addtail(&move_it->link, &fop_first->link);
               move_it = nxt;
            }
            progress = true;
            instr = next_after;
         }
      }
   }
   return progress;
}


static bool is_upck_quad(const pco_instr *in)
{
   return in->op == PCO_OP_UNPCK &&
          pco_instr_get_rpt(in) == 4U &&
          pco_instr_get_pck_fmt(in) == PCO_PCK_FMT_U8888 &&
          pco_instr_get_scale(in);
}

static bool is_volcanic_fop_ilp_op(const pco_instr *in, const pco_block *block)
{
   return is_volcanic_compute_fop(in, block);
}

/* Interleave independent SSA and VREG-accumulator FOP chains inside compute
 * loops without reassociating arithmetic or exceeding the run's live SSA
 * budget (orig_peak + max_extra_live, capped strictly inside the block's
 * occupancy bucket). Tracking VREG RAW/WAR/WAW edges keeps per-token
 * accumulators inside the same run so serial dot chains interleave 1:1 with
 * independent reduction trees, using critical-path height as a tie-breaker
 * when distance is satisfied.
 */
static bool volcanic_fop_ilp_run(pco_func *func, pco_block *block,
                                 pco_instr *first, pco_instr *last,
                                 unsigned min_dist, unsigned max_extra_live)
{
   unsigned cap = 0;
   unsigned n_comp = 0;
   for (pco_instr *it = first; it; it = pco_next_instr(it)) {
      if (is_volcanic_fop_ilp_op(it, block))
         cap++;
      else if (it->op == PCO_OP_COMP || it->op == PCO_OP_VEC)
         n_comp++;
      if (it == last)
         break;
   }
   if (cap < 6U || cap > 96U)
      return false;

   pco_instr **ins = rzalloc_array_size(func, sizeof(*ins), cap);
   pco_instr **comps = n_comp ? rzalloc_array_size(func, sizeof(*comps), n_comp) : NULL;
   unsigned ci = 0, fi = 0;
   for (pco_instr *it = first; it; it = pco_next_instr(it)) {
      if (is_volcanic_fop_ilp_op(it, block))
         ins[fi++] = it;
      else if (it->op == PCO_OP_COMP || it->op == PCO_OP_VEC)
         comps[ci++] = it;
      if (it == last)
         break;
   }

   bool changed = false;
   bool *is_ssa = NULL;
   bool *dep = NULL;
   unsigned *in_deg = NULL;
   bool *done = NULL;
   unsigned *order = NULL;
   unsigned *ext_use = NULL;
   unsigned *rem_uses = NULL;
   unsigned *height = NULL;

   is_ssa = rzalloc_array_size(func, sizeof(bool), cap);
   for (unsigned i = 0; i < cap; ++i)
      is_ssa[i] = pco_ref_is_ssa(ins[i]->dest[0]);

   /* Bail if any COMP/VEC pseudo reads an SSA FOP defined inside this run. */
   for (unsigned c = 0; c < n_comp; ++c) {
      pco_foreach_instr_src_ssa (sr, comps[c]) {
         for (unsigned i = 0; i < cap; ++i) {
            if (is_ssa[i] && sr->val == ins[i]->dest[0].val)
               goto out;
         }
      }
   }

   dep = rzalloc_array_size(func, sizeof(bool), cap * cap);
   in_deg = rzalloc_array_size(func, sizeof(unsigned), cap);
   done = rzalloc_array_size(func, sizeof(bool), cap);
   order = rzalloc_array_size(func, sizeof(unsigned), cap);
   ext_use = rzalloc_array_size(func, sizeof(unsigned), cap);
   rem_uses = rzalloc_array_size(func, sizeof(unsigned), cap);
   height = rzalloc_array_size(func, sizeof(unsigned), cap);

   for (unsigned j = 0; j < cap; ++j) {
      for (unsigned i = 0; i < j; ++i) {
         bool has = false;
         if (is_ssa[i]) {
            unsigned dval = ins[i]->dest[0].val;
            pco_foreach_instr_src_ssa (sr, ins[j]) {
               if (sr->val == dval) {
                  has = true;
                  break;
               }
            }
            if (has)
               rem_uses[i]++;
         } else {
            /* VREG dest: preserve RAW and WAW ordering. */
            unsigned dval = ins[i]->dest[0].val;
            if (!is_ssa[j] && ins[j]->dest[0].val == dval) {
               has = true;
            } else {
               pco_foreach_instr_src (sr, ins[j]) {
                  if (pco_ref_is_vreg(*sr) && sr->val == dval) {
                     has = true;
                     break;
                  }
               }
            }
         }
         if (!has && !is_ssa[j]) {
            /* VREG dest on j: preserve WAR ordering against reads in i. */
            unsigned dval = ins[j]->dest[0].val;
            pco_foreach_instr_src (sr, ins[i]) {
               if (pco_ref_is_vreg(*sr) && sr->val == dval) {
                  has = true;
                  break;
               }
            }
         }
         if (has) {
            dep[i * cap + j] = true;
            in_deg[j]++;
         }
      }
   }

   for (int i = (int)cap - 1; i >= 0; --i) {
      unsigned h = 1U;
      for (unsigned j = (unsigned)i + 1U; j < cap; ++j) {
         if (dep[(unsigned)i * cap + j] && height[j] + 1U > h)
            h = height[j] + 1U;
      }
      height[i] = h;
   }

   for (pco_instr *sc = pco_next_instr(last); sc; sc = pco_next_instr(sc)) {
      pco_foreach_instr_src_ssa (sr, sc) {
         for (unsigned i = 0; i < cap; ++i) {
            if (is_ssa[i] && sr->val == ins[i]->dest[0].val)
               ext_use[i] = 1U;
         }
      }
   }

   int orig_live = 0, orig_peak = 0;
   unsigned *orig_rem = rzalloc_array_size(func, sizeof(unsigned), cap);
   memcpy(orig_rem, rem_uses, cap * sizeof(unsigned));
   for (unsigned i = 0; i < cap; ++i) {
      for (unsigned k = 0; k < i; ++k) {
         if (is_ssa[k] && dep[k * cap + i]) {
            orig_rem[k]--;
            if (orig_rem[k] == 0U && !ext_use[k])
               orig_live--;
         }
      }
      if (is_ssa[i])
         orig_live++;
      if (orig_live > orig_peak)
         orig_peak = orig_live;
   }
   ralloc_free(orig_rem);

   /* For large dual-chain runs (>= 60 FOPs, e.g. 32 serial FMAs + 31 reduction
    * FADDs), cap target distance at 2 so the pair interleaves 1:1 instead of
    * exhausting the tree 2:1 halfway through the serial chain.
    */
   unsigned eff_dist = (cap >= 60U) ? MIN2(min_dist, 2U) : min_dist;
   int live_cap = orig_peak + (int)max_extra_live;
   int cur_live = 0;
   unsigned out_n = 0;
   int last_def[4] = { -1, -1, -1, -1 };

   while (out_n < cap) {
      int best = -1;
      int best_score = -1000000;
      for (unsigned i = 0; i < cap; ++i) {
         if (done[i] || in_deg[i] != 0U)
            continue;
         int kills = 0;
         for (unsigned k = 0; k < i; ++k) {
            if (is_ssa[k] && dep[k * cap + i] && rem_uses[k] == 1U && !ext_use[k])
               kills++;
         }
         int next_live = cur_live + (is_ssa[i] ? 1 : 0) - kills;
         if (next_live > live_cap)
            continue;

         unsigned dist = eff_dist;
         for (unsigned d = 0; d < 4U && d < out_n; ++d) {
            int p = last_def[d];
            if (p >= 0 && dep[(unsigned)p * cap + i]) {
               dist = d + 1U;
               break;
            }
         }
         int score = (int)(MIN2(dist, eff_dist) * 1000U) + kills * 50 +
                     (int)height[i] * 10 - (int)i;
         if (best < 0 || score > best_score) {
            best = (int)i;
            best_score = score;
         }
      }
      if (best < 0)
         break;

      unsigned u = (unsigned)best;
      done[u] = true;
      order[out_n++] = u;
      for (unsigned k = 0; k < u; ++k) {
         if (is_ssa[k] && dep[k * cap + u]) {
            rem_uses[k]--;
            if (rem_uses[k] == 0U && !ext_use[k])
               cur_live--;
         }
      }
      if (is_ssa[u])
         cur_live++;
      for (unsigned j = 0; j < cap; ++j) {
         if (dep[u * cap + j])
            in_deg[j]--;
      }
      last_def[3] = last_def[2];
      last_def[2] = last_def[1];
      last_def[1] = last_def[0];
      last_def[0] = (int)u;
   }

   if (out_n == cap) {
      for (unsigned i = 0; i < cap; ++i) {
         if (order[i] != i) {
            changed = true;
            break;
         }
      }
   }
   if (changed) {
      pco_instr *anchor = pco_next_instr(last);
      if (anchor && anchor->parent_block != block)
         anchor = NULL;
      struct list_head *insert_before = anchor ? &anchor->link : &block->instrs;
      for (unsigned c = 0; c < n_comp; ++c) {
         list_del(&comps[c]->link);
         list_addtail(&comps[c]->link, insert_before);
      }
      for (unsigned i = 0; i < cap; ++i) {
         list_del(&ins[order[i]]->link);
         list_addtail(&ins[order[i]]->link, insert_before);
      }
   }

out:
   ralloc_free(ins);
   ralloc_free(is_ssa);
   ralloc_free(height);
   ralloc_free(comps);
   ralloc_free(dep);
   ralloc_free(in_deg);
   ralloc_free(done);
   ralloc_free(order);
   ralloc_free(ext_use);
   ralloc_free(rem_uses);
   return changed;
}

static bool is_pure_upck_quad(const pco_instr *in)
{
   return is_upck_quad(in) && in->num_dests == 1 &&
          pco_ref_is_ssa(in->dest[0]) &&
          pco_instr_has_default_exec(in) &&
          (!pco_instr_has_atom(in) || !pco_instr_get_atom(in)) &&
          (!pco_instr_has_end(in) || !pco_instr_get_end(in));
}

static bool is_pure_addr_arith_op(const pco_instr *in)
{
   if (in->num_dests != 1 || !pco_ref_is_ssa(in->dest[0]) ||
       pco_ref_get_chans(in->dest[0]) != 1U ||
       (pco_instr_has_rpt(in) && pco_instr_get_rpt(in) != 1U) ||
       (pco_instr_has_exec_cnd(in) && !pco_instr_has_default_exec(in)) ||
       (pco_instr_has_atom(in) && pco_instr_get_atom(in)) ||
       (pco_instr_has_end(in) && pco_instr_get_end(in)))
      return false;
   pco_foreach_instr_src (sr, in) {
      if (pco_ref_is_drc(*sr) || pco_ref_is_pred(*sr))
         return false;
   }
   switch (in->op) {
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_SHIFT:
   case PCO_OP_LOGICAL:
      return true;
   default:
      return false;
   }
}

static bool is_cover_load_op(const pco_instr *in)
{
   return in->op == PCO_OP_LD_BUFFER || in->op == PCO_OP_LD_BOUNDED ||
          in->op == PCO_OP_LD_BLOCK;
}

/* Position a batched rpt4 UNPCK wave immediately after a DMA load (+ WDF and
 * COMP/VEC pseudos) so the DMA FS1 drain can defer past the wave instead of
 * stalling immediately on an in-place address update (Case A) or dependent
 * FOP consumer (Case B).
 */
static bool schedule_volcanic_upck_dma_cover(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      if (shader->stage != MESA_SHADER_COMPUTE || shader->data.common.uses.barriers)
         continue;
      pco_foreach_block_in_func (block, func) {
         if (!block_in_loop(block))
            continue;
         pco_instr *it = pco_first_instr(block);
         while (it && it->parent_block == block) {
            if (!is_cover_load_op(it)) {
               it = pco_next_instr(it);
               continue;
            }
            pco_instr *ld = it;
            pco_instr *anchor = pco_next_instr(ld);
            while (anchor && anchor->parent_block == block &&
                   (anchor->op == PCO_OP_WDF || anchor->op == PCO_OP_COMP ||
                    anchor->op == PCO_OP_VEC))
               anchor = pco_next_instr(anchor);
            if (!anchor || anchor->parent_block != block) {
               it = pco_next_instr(ld);
               continue;
            }

            /* Case A: ld -> [1..4 pure scalar addr arith] -> UNPCK wave. */
            unsigned n_addr = 0;
            pco_instr *sc = anchor;
            while (sc && sc->parent_block == block && n_addr < 4U &&
                   is_pure_addr_arith_op(sc)) {
               if (instr_depends_on_range(sc, ld, anchor))
                  break;
               n_addr++;
               sc = pco_next_instr(sc);
            }
            if (n_addr > 0U && sc && sc->parent_block == block &&
                is_pure_upck_quad(sc)) {
               pco_instr *u_first = sc;
               pco_instr *u_last = sc;
               pco_instr *nx = pco_next_instr(sc);
               while (nx && nx->parent_block == block && is_pure_upck_quad(nx)) {
                  u_last = nx;
                  nx = pco_next_instr(nx);
               }
               pco_instr *addr_last = pco_prev_instr(u_first);
               bool dep = false;
               for (pco_instr *u = u_first; u; u = pco_next_instr(u)) {
                  if (instr_depends_on_range(u, anchor, addr_last)) {
                     dep = true;
                     break;
                  }
                  if (u == u_last)
                     break;
               }
               if (!dep) {
                  pco_instr *insert_before = pco_next_instr(u_last);
                  if (insert_before && insert_before->parent_block != block)
                     insert_before = NULL;
                  struct list_head *ins_lh =
                     insert_before ? &insert_before->link : &block->instrs;
                  pco_instr *mv = anchor;
                  while (mv) {
                     pco_instr *next_mv =
                        (mv == addr_last) ? NULL : pco_next_instr(mv);
                     list_del(&mv->link);
                     list_addtail(&mv->link, ins_lh);
                     mv = next_mv;
                  }
                  progress = true;
                  it = insert_before;
                  continue;
               }
            }

            /* Case B: ld -> [pure FOPs (+COMP/VEC)] -> UNPCK wave. */
            pco_instr *f_scan = anchor;
            unsigned n_fop = 0;
            while (f_scan && f_scan->parent_block == block &&
                   (is_upck_fop_op(f_scan->op) || f_scan->op == PCO_OP_COMP ||
                    f_scan->op == PCO_OP_VEC)) {
               if (is_upck_fop_op(f_scan->op))
                  n_fop++;
               f_scan = pco_next_instr(f_scan);
            }
            if (n_fop > 0U && f_scan && f_scan->parent_block == block &&
                is_pure_upck_quad(f_scan)) {
               pco_instr *u_first = f_scan;
               pco_instr *u_last = f_scan;
               pco_instr *nx = pco_next_instr(f_scan);
               while (nx && nx->parent_block == block && is_pure_upck_quad(nx)) {
                  u_last = nx;
                  nx = pco_next_instr(nx);
               }
               pco_instr *gap_end = pco_prev_instr(u_first);
               bool dep = false;
               for (pco_instr *u = u_first; u; u = pco_next_instr(u)) {
                  if (instr_depends_on_range(u, ld, gap_end)) {
                     dep = true;
                     break;
                  }
                  if (u == u_last)
                     break;
               }
               if (!dep) {
                  pco_instr *mv = u_first;
                  while (mv) {
                     pco_instr *next_mv =
                        (mv == u_last) ? NULL : pco_next_instr(mv);
                     list_del(&mv->link);
                     list_addtail(&mv->link, &anchor->link);
                     mv = next_mv;
                  }
                  progress = true;
                  it = nx;
                  continue;
               }
            }
            it = pco_next_instr(ld);
         }
      }
   }
   return progress;
}

static bool schedule_volcanic_fop_ilp(pco_shader *shader, unsigned min_dist,
                                      unsigned max_extra)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      if (shader->stage != MESA_SHADER_COMPUTE || shader->data.common.uses.barriers)
         continue;
      unsigned n_unpck = 0;
      pco_foreach_instr_in_func (ui, func) {
         if (is_upck_quad(ui))
            n_unpck++;
      }
      /* When batching 8 rpt4 UNPCK quads per wave in large compute kernels,
       * cap ILP distance at 2 so the live FOP tree stays within the 128T
       * occupancy bucket (oW=4) instead of spilling to 130T/oW=3.
       */
      unsigned func_dist = (n_unpck >= 32U) ? MIN2(min_dist, 2U) : min_dist;
      pco_foreach_block_in_func (block, func) {
         if (!block_in_loop(block))
            continue;
         unsigned hr = volcanic_block_headroom(func, block);
         unsigned blk_extra = MAX2(max_extra, MIN2(4U, hr));
         pco_instr *it = pco_first_instr(block);
         while (it && it->parent_block == block) {
            if (!is_volcanic_fop_ilp_op(it, block)) {
               it = pco_next_instr(it);
               continue;
            }
            pco_instr *first = it;
            pco_instr *last = it;
            pco_instr *nx = pco_next_instr(it);
            while (nx && nx->parent_block == block &&
                   (is_volcanic_fop_ilp_op(nx, block) ||
                    nx->op == PCO_OP_COMP || nx->op == PCO_OP_VEC)) {
               if (is_volcanic_fop_ilp_op(nx, block))
                  last = nx;
               nx = pco_next_instr(nx);
            }
            unsigned blk_dist = (n_unpck >= 32U)
                                   ? func_dist
                                   : ((hr >= 4U) ? min_dist : MIN2(min_dist, 2U));
            progress |= volcanic_fop_ilp_run(func, block, first, last,
                                             blk_dist, blk_extra);
            it = pco_next_instr(last);
         }
      }
   }
   return progress;
}

static bool schedule_volcanic_upck_batch(pco_shader *shader, unsigned max_k)
{
   bool progress = false;
   if (max_k < 2U)
      return false;

   pco_foreach_func_in_shader (func, shader) {
      if (shader->stage != MESA_SHADER_COMPUTE || shader->data.common.uses.barriers)
         continue;
      unsigned n_unpck = 0;
      pco_foreach_instr_in_func (it, func) {
         if (is_upck_quad(it))
            n_unpck++;
      }
      if (n_unpck < 4U)
         continue;

      pco_foreach_block_in_func (block, func) {
         if (!block_in_loop(block))
            continue;
         /* Large batched kernels (n_unpck >= 32) already sit in the 128T
          * (oW=4) bucket where pre-coalesce block_has_upck_prefetch_headroom
          * under-estimates live vector loads; batch up to max_k (8) to hide
          * b128 DMAs and merge FOP reduction runs. Smaller kernels keep the
          * 96T (oW=5) cap at 4 (or 1 when tight against an occupancy cliff).
          */
         unsigned blk_k;
         if (n_unpck >= 32U) {
            blk_k = MIN2(max_k, 8U);
         } else {
            blk_k = MIN2(max_k, 4U);
            if (!block_has_upck_prefetch_headroom_margin(func, block, 8U))
               blk_k = 1U;
         }

         /* Walk block collecting consecutive pure (pre[0..2], UNPCK) runs
          * separated only by COMP/VEC pseudos and independent FOPs.
          * Hoist each subsequent (pre, UNPCK) right behind the first UNPCK,
          * keeping all pre ops together BEFORE all UNPCKs!
          */
         pco_instr *it = pco_first_instr(block);
         while (it && it->parent_block == block) {
            if (!is_upck_quad(it)) {
               it = pco_next_instr(it);
               continue;
            }
            /* Collect first group's pre ops + UNPCK. */
            pco_instr *pre_first[8], *pre_last[8], *unpcks[8];
            unsigned k = 0;
            pco_instr *grp0_first = it;
            pco_instr *pv = pco_prev_instr(it);
            unsigned pre0 = 0;
            while (pv && pv->parent_block == block && pre0 < 2U &&
                   (pv->op == PCO_OP_LOGICAL || pv->op == PCO_OP_SHIFT) &&
                   pco_instr_get_rpt(pv) == 1U &&
                   pv->num_dests == 1 && pco_ref_is_ssa(pv->dest[0]) &&
                   instr_depends_on_range(grp0_first, pv, grp0_first)) {
               grp0_first = pv;
               pv = pco_prev_instr(pv);
               pre0++;
            }
            pre_first[0] = (pre0 > 0) ? grp0_first : NULL;
            pre_last[0] = (pre0 > 0) ? pco_prev_instr(it) : NULL;
            unpcks[0] = it;
            k = 1;

            pco_instr *scan = pco_next_instr(it);
            while (k < blk_k && scan && scan->parent_block == block) {
               /* Skip COMP/VEC pseudos and independent FOPs. */
               while (scan && scan->parent_block == block &&
                      (scan->op == PCO_OP_COMP || scan->op == PCO_OP_VEC ||
                       is_upck_fop_op(scan->op))) {
                  scan = pco_next_instr(scan);
               }
               if (!scan || scan->parent_block != block)
                  break;
               /* Optional 1-2 pure BIT/SHIFT producers. */
               pco_instr *pf = NULL, *pl = NULL;
               pco_instr *u = scan;
               if ((u->op == PCO_OP_LOGICAL || u->op == PCO_OP_SHIFT) &&
                   pco_instr_get_rpt(u) == 1U && u->num_dests == 1 &&
                   pco_ref_is_ssa(u->dest[0])) {
                  pf = u;
                  pl = u;
                  u = pco_next_instr(u);
                  if (u && u->parent_block == block &&
                      (u->op == PCO_OP_LOGICAL || u->op == PCO_OP_SHIFT) &&
                      pco_instr_get_rpt(u) == 1U && u->num_dests == 1 &&
                      pco_ref_is_ssa(u->dest[0])) {
                     pl = u;
                     u = pco_next_instr(u);
                  }
               }
               if (!u || u->parent_block != block || !is_upck_quad(u))
                  break;
               /* Verify [pf..u] does not depend on anything in [pco_next(unpcks[k-1]) .. prev(pf or u)]. */
               pco_instr *gap_start = pco_next_instr(unpcks[k - 1]);
               pco_instr *check_first = pf ? pf : u;
               pco_instr *gap_end = pco_prev_instr(check_first);
               bool dep = false;
               if (gap_start && gap_end && check_first != gap_start) {
                  for (pco_instr *c = check_first; c; c = pco_next_instr(c)) {
                     if (instr_depends_on_range(c, gap_start, gap_end)) {
                        dep = true;
                        break;
                     }
                     if (c == u)
                        break;
                  }
               }
               /* Also ensure pf..pl doesn't depend on earlier unpcks[0..k-1] */
               if (!dep && pf) {
                  for (pco_instr *c = pf; c; c = pco_next_instr(c)) {
                     for (unsigned j = 0; j < k; ++j) {
                        if (instr_depends_on_range(c, unpcks[j], unpcks[j])) {
                           dep = true;
                           break;
                        }
                     }
                     if (dep || c == pl)
                        break;
                  }
               }
               if (dep)
                  break;
               pre_first[k] = pf;
               pre_last[k] = pl;
               unpcks[k] = u;
               k++;
               scan = pco_next_instr(u);
            }

            if (k >= 2U) {
               /* Reorder: [all pre_first..pre_last] then [all unpcks] right before unpcks[0]. */
               /* Group pure single-op LOGICAL (sh0) before SHIFT+LOGICAL (sh2)
                * so BIT_LUT16 wf_tail stays homogeneous per shift mode.
                * Only split into two passes if no non-SHIFT entry depends on
                * an earlier SHIFT entry.
                */
               bool two_pass = true;
               for (unsigned j = 0; j < k && two_pass; ++j) {
                  if (!pre_first[j] || pre_first[j]->op == PCO_OP_SHIFT)
                     continue;
                  for (unsigned i = 0; i < j && two_pass; ++i) {
                     if (!pre_first[i] || pre_first[i]->op != PCO_OP_SHIFT)
                        continue;
                     for (pco_instr *c = pre_first[j]; c; c = pco_next_instr(c)) {
                        if (instr_depends_on_range(c, pre_first[i], pre_last[i])) {
                           two_pass = false;
                           break;
                        }
                        if (c == pre_last[j])
                           break;
                     }
                  }
               }
               pco_instr *anchor = unpcks[0];
               for (unsigned pass = 0; pass < (two_pass ? 2U : 1U); ++pass) {
                  for (unsigned j = 0; j < k; ++j) {
                     if (!pre_first[j])
                        continue;
                     if (two_pass) {
                        bool has_shift = (pre_first[j]->op == PCO_OP_SHIFT);
                        if ((pass == 0U) == has_shift)
                           continue;
                     }
                     pco_instr *m = pre_first[j];
                     while (m) {
                        pco_instr *nxt = (m == pre_last[j]) ? NULL : pco_next_instr(m);
                        list_del(&m->link);
                        list_addtail(&m->link, &anchor->link);
                        m = nxt;
                     }
                  }
               }
               struct list_head *u_prev = &unpcks[0]->link;
               for (unsigned j = 1; j < k; ++j) {
                  if (&unpcks[j]->link != u_prev->next) {
                     list_del(&unpcks[j]->link);
                     list_add(&unpcks[j]->link, u_prev);
                  }
                  u_prev = &unpcks[j]->link;
               }
               progress = true;
               it = scan;
            } else {
               it = pco_next_instr(it);
            }
         }
      }
   }
   return progress;
}

static bool is_foldable_vreg_acc_fmad(const pco_instr *in)
{
   return in->op == PCO_OP_FMAD && in->num_dests == 1 && in->num_srcs == 3 &&
          pco_instr_has_default_exec(in) &&
          (!pco_instr_has_rpt(in) || pco_instr_get_rpt(in) == 1U) &&
          (!pco_instr_has_atom(in) || !pco_instr_get_atom(in)) &&
          (!pco_instr_has_end(in) || !pco_instr_get_end(in));
}

/* Fold redundant SSA-wrapping VREG accumulator pairs in large batched compute
 * kernels (n_unpck >= 32):
 *   fmad %t, a, b, $v
 *   ... (no reference to $v) ...
 *   fmad $v, c, d, %t
 * into writing and reading $v directly. This eliminates the temporary SSA live
 * range across long FOP runs and lets the ILP scheduler track RAW/WAW/WAR on
 * $v directly.
 */
static bool fold_volcanic_vreg_acc_wrappers(pco_shader *shader)
{
   bool progress = false;
   if (shader->stage != MESA_SHADER_COMPUTE || shader->data.common.uses.barriers)
      return false;

   pco_foreach_func_in_shader (func, shader) {
      unsigned n_unpck = 0;
      pco_foreach_instr_in_func (ui, func) {
         if (is_upck_quad(ui))
            n_unpck++;
      }
      if (n_unpck < 32U)
         continue;

      pco_foreach_block_in_func (block, func) {
         if (!block_in_loop(block))
            continue;
         pco_foreach_instr_in_block (def, block) {
            if (!is_foldable_vreg_acc_fmad(def) ||
                !pco_ref_is_ssa(def->dest[0]) ||
                pco_ref_get_chans(def->dest[0]) != 1U ||
                pco_ref_get_bits(def->dest[0]) != 32U ||
                !pco_ref_is_vreg(def->src[2]) ||
                pco_ref_get_chans(def->src[2]) != 1U ||
                pco_ref_get_bits(def->src[2]) != 32U ||
                pco_ref_has_mods_set(def->src[2]))
               continue;

            unsigned tval = def->dest[0].val;
            unsigned vval = def->src[2].val;

            pco_instr *use = NULL;
            for (pco_instr *scan = pco_next_instr(def);
                 scan && scan->parent_block == block;
                 scan = pco_next_instr(scan)) {
               bool refs_v = false;
               pco_foreach_instr_dest (pd, scan) {
                  if (pco_ref_is_vreg(*pd) && pd->val == vval) {
                     refs_v = true;
                     break;
                  }
               }
               if (!refs_v) {
                  pco_foreach_instr_src (ps, scan) {
                     if (pco_ref_is_vreg(*ps) && ps->val == vval) {
                        refs_v = true;
                        break;
                     }
                  }
               }
               if (refs_v) {
                  use = scan;
                  break;
               }
            }
            if (!use || !is_foldable_vreg_acc_fmad(use) ||
                !pco_ref_is_vreg(use->dest[0]) || use->dest[0].val != vval ||
                pco_ref_get_chans(use->dest[0]) != 1U ||
                pco_ref_get_bits(use->dest[0]) != 32U ||
                pco_ref_has_mods_set(use->dest[0]) ||
                !pco_ref_is_ssa(use->src[2]) || use->src[2].val != tval ||
                pco_ref_has_mods_set(use->src[2]))
               continue;

            bool bad_use = false;
            for (unsigned s = 0; s < 2U; ++s) {
               if ((pco_ref_is_vreg(use->src[s]) && use->src[s].val == vval) ||
                   (pco_ref_is_ssa(use->src[s]) && use->src[s].val == tval)) {
                  bad_use = true;
                  break;
               }
            }
            if (bad_use)
               continue;

            unsigned t_uses = 0;
            pco_foreach_instr_in_func (it, func) {
               pco_foreach_instr_src_ssa (ps, it) {
                  if (ps->val == tval) {
                     t_uses++;
                     if (t_uses > 1U || it != use || ps != &use->src[2]) {
                        bad_use = true;
                        break;
                     }
                  }
               }
               if (bad_use)
                  break;
            }
            if (bad_use || t_uses != 1U)
               continue;

            pco_ref v_ref = pco_ref_reset_mods(use->dest[0]);
            def->dest[0] = v_ref;
            use->src[2] = v_ref;
            progress = true;
         }
      }
   }
   return progress;
}

static bool is_vs_ld_block_const_ref(pco_ref ref)
{
   if (pco_ref_is_imm(ref))
      return true;
   if (!pco_ref_is_reg(ref))
      return false;
   const enum pco_reg_class cls = pco_ref_get_reg_class(ref);
   return cls == PCO_REG_CLASS_CONST || cls == PCO_REG_CLASS_VOLCANIC_CONST;
}

static bool is_vs_ld_block_eligible(const pco_instr *in)
{
   if (in->op != PCO_OP_LD_BLOCK)
      return false;
   if (pco_instr_has_exec_cnd(in) && !pco_instr_has_default_exec(in))
      return false;
   if (!pco_ref_is_imm(in->src[1]))
      return false;
   const unsigned dwords = pco_ref_get_imm(in->src[1]);
   if (dwords == 0U || dwords > 4U)
      return false;
   if (!pco_ref_is_reg(in->src[2]) ||
       pco_ref_get_reg_class(in->src[2]) != PCO_REG_CLASS_SHARED)
      return false;
   if (!pco_ref_is_ssa(in->src[3]) &&
       (!pco_ref_is_reg(in->src[3]) ||
        pco_ref_get_reg_class(in->src[3]) != PCO_REG_CLASS_SHARED))
      return false;
   if (!(pco_ref_is_ssa(in->src[4]) ||
         (pco_ref_is_reg(in->src[4]) &&
          pco_ref_get_reg_class(in->src[4]) == PCO_REG_CLASS_SHARED)))
      return false;
   if (!(pco_ref_is_ssa(in->src[5]) ||
         (pco_ref_is_reg(in->src[5]) &&
          pco_ref_get_reg_class(in->src[5]) == PCO_REG_CLASS_SHARED)))
      return false;
   return true;
}

static bool is_vs_ld_block_key_match(const pco_instr *a, const pco_instr *b)
{
   return pco_refs_are_equal(a->src[2], b->src[2], true) &&
          pco_refs_are_equal(a->src[4], b->src[4], true) &&
          pco_refs_are_equal(a->src[5], b->src[5], true);
}

static bool is_vs_ld_block_span_safe(const pco_instr *in, bool *pred_live)
{
   if (pco_instr_has_exec_cnd(in) && !pco_instr_has_default_exec(in))
      return false;
   if (pco_instr_has_end(in) && pco_instr_get_end(in))
      return false;
   if (pco_op_info[in->op].has_target_cf_node)
      return false;
   pco_foreach_instr_dest (pdest, in) {
      if (pco_ref_is_null(*pdest) || pco_ref_is_pred(*pdest) ||
          pco_ref_is_ssa(*pdest))
         continue;
      if (!pco_ref_is_reg(*pdest))
         return false;
      const enum pco_reg_class cls = pco_ref_get_reg_class(*pdest);
      if (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_INTERN)
         return false;
   }
   pco_foreach_instr_src (psrc, in) {
      if (pco_ref_is_pred(*psrc) && !*pred_live)
         return false;
   }
   switch (in->op) {
   case PCO_OP_MOV:
   case PCO_OP_MOVI32:
   case PCO_OP_MOVS1:
   case PCO_OP_MBYP:
   case PCO_OP_MBYP2:
   case PCO_OP_FABS:
   case PCO_OP_FNEG:
   case PCO_OP_FADD:
   case PCO_OP_FADD_HALF:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_PACKED_FADD:
   case PCO_OP_PACKED_FMUL:
   case PCO_OP_PACKED_FMAD:
   case PCO_OP_PACK_HALF:
   case PCO_OP_PACK_HALF_MUL:
   case PCO_OP_MERGE_HALVES:
   case PCO_OP_PCK:
   case PCO_OP_PCK_PROG:
   case PCO_OP_UNPCK:
   case PCO_OP_FCEIL:
   case PCO_OP_FFLR:
   case PCO_OP_FFRC:
   case PCO_OP_FRCP:
   case PCO_OP_FRED:
   case PCO_OP_FRSQ:
   case PCO_OP_FSQRT:
   case PCO_OP_FSIN:
   case PCO_OP_FCOS:
   case PCO_OP_FSINC:
   case PCO_OP_FEXP:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FSIGN:
   case PCO_OP_COPYSIGN:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_UADD_CARRY:
   case PCO_OP_UADD_SAT:
   case PCO_OP_ISIGN:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_BFI:
   case PCO_OP_IBFE:
   case PCO_OP_UBFE:
   case PCO_OP_SEXT_BYTE:
   case PCO_OP_ALIGN_DOWN:
   case PCO_OP_UDOT8:
   case PCO_OP_BCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
   case PCO_OP_SCMP:
   case PCO_OP_TSTZ:
   case PCO_OP_PSEL:
   case PCO_OP_PSEL_TRIG:
   case PCO_OP_WDF:
   case PCO_OP_KEEP_DMA_OFFSET:
   case PCO_OP_LD_BOUNDED:
   case PCO_OP_LD_BUFFER:
   case PCO_OP_LD_BLOCK:
   case PCO_OP_COMP:
   case PCO_OP_VEC:
      break;
   default:
      return false;
   }
   pco_foreach_instr_dest (pdest, in) {
      if (pco_ref_is_pred(*pdest))
         *pred_live = true;
   }
   return true;
}

static bool is_vs_ld_block_addr_op(const pco_instr *in)
{
   if (pco_instr_has_exec_cnd(in) && !pco_instr_has_default_exec(in))
      return false;
   if (pco_instr_has_end(in) && pco_instr_get_end(in))
      return false;
   pco_foreach_instr_dest (pdest, in) {
      if (pco_ref_is_null(*pdest))
         continue;
      if (!pco_ref_is_ssa(*pdest))
         return false;
   }
   pco_foreach_instr_src (psrc, in) {
      if (pco_ref_is_pred(*psrc))
         return false;
      if (pco_ref_is_ssa(*psrc) || pco_ref_is_imm(*psrc) ||
          pco_ref_is_null(*psrc) || pco_ref_is_io(*psrc))
         continue;
      if (!pco_ref_is_reg(*psrc))
         return false;
      const enum pco_reg_class cls = pco_ref_get_reg_class(*psrc);
      if (cls != PCO_REG_CLASS_VTXIN && cls != PCO_REG_CLASS_SHARED &&
          cls != PCO_REG_CLASS_CONST && cls != PCO_REG_CLASS_VOLCANIC_CONST)
         return false;
   }
   switch (in->op) {
   case PCO_OP_MOV:
   case PCO_OP_MOVI32:
   case PCO_OP_MOVS1:
   case PCO_OP_MBYP:
   case PCO_OP_FABS:
   case PCO_OP_FNEG:
   case PCO_OP_FMUL:
   case PCO_OP_FADD:
   case PCO_OP_FMAD:
   case PCO_OP_PCK:
   case PCO_OP_PCK_PROG:
   case PCO_OP_UNPCK:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_SHIFT:
   case PCO_OP_LOGICAL:
   case PCO_OP_UBFE:
   case PCO_OP_IBFE:
   case PCO_OP_BFI:
   case PCO_OP_COMP:
   case PCO_OP_VEC:
      return true;
   default:
      return false;
   }
}

/* Search backwards in [start, end) for the SSA instruction defining `ref`. */
static pco_instr *find_ssa_def_in_range(pco_instr *start, pco_instr *end,
                                        pco_ref ref)
{
   if (!pco_ref_is_ssa(ref))
      return NULL;
   for (pco_instr *it = pco_prev_instr(end); it; it = pco_prev_instr(it)) {
      if (it->parent_block != start->parent_block)
         break;
      pco_foreach_instr_dest (pdest, it) {
         if (pco_ref_is_ssa(*pdest) && pdest->val == ref.val)
            return it;
      }
      if (it == start)
         break;
   }
   return NULL;
}

static bool collect_addr_slice(pco_instr *first, pco_instr *before,
                               pco_ref ref, unsigned depth,
                               pco_instr **slice, unsigned *slice_count,
                               unsigned max_slice)
{
   if (!pco_ref_is_ssa(ref))
      return true;
   pco_instr *def = find_ssa_def_in_range(first, before, ref);
   if (!def)
      return true; /* Already defined before `first`. */
   for (unsigned i = 0U; i < *slice_count; ++i) {
      if (slice[i] == def)
         return true;
   }
   if (depth == 0U || *slice_count >= max_slice || !is_vs_ld_block_addr_op(def))
      return false;
   pco_foreach_instr_src (psrc, def) {
      if (!collect_addr_slice(first, def, *psrc, depth - 1U, slice, slice_count,
                              max_slice))
         return false;
   }
   if (*slice_count >= max_slice)
      return false;
   slice[(*slice_count)++] = def;
   return true;
}

/* Hoist pure per-bone base-offset ALU chains computed inline between
 * same-key PCO_OP_LD_BLOCK ops ahead of the first load in the vertex shader
 * span, then cluster up to `max_batch` independent same-key PCO_OP_LD_BLOCK
 * ops back-to-back (with their offset defs ahead of the batch) so
 * vtry_emit_ld_block_guarded_span() collapses the group into one CNDST/BR
 * diamond and vemit_batch_load() issues the group before a single wait.
 */
static bool schedule_volcanic_vs_ld_block_bases(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_VERTEX &&
       shader->stage != MESA_SHADER_FRAGMENT &&
       !(shader->stage == MESA_SHADER_COMPUTE &&
         !shader->data.volcanic.high_reg_pressure))
      return false;

   enum {
      MAX_BASES = 8,
      MAX_SLICE_PER_BASE = 8,
      MAX_HOISTED_PER_SPAN = 32,
      MAX_SPAN_LEN = 256,
      MAX_BATCH = 4,
   };

   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         if (shader->stage == MESA_SHADER_FRAGMENT && !block_in_loop(block))
            continue;
         pco_instr *first = pco_first_instr(block);
         while (first && first->parent_block == block) {
            if (!is_vs_ld_block_eligible(first)) {
               first = pco_next_instr(first);
               continue;
            }

            pco_ref seen_bases[MAX_BASES];
            unsigned num_bases = 0U;
            unsigned total_hoisted = 0U;
            bool pred_live = false;

            /* Record the base of `first` (peeling iadd32(base, const)). */
            pco_ref fbase = first->src[3];
            if (pco_ref_is_ssa(fbase)) {
               pco_instr *fd = find_ssa_def_in_range(pco_first_instr(block),
                                                     first, fbase);
               if (fd && fd->op == PCO_OP_IADD32 && pco_ref_is_null(fd->src[2])) {
                  if (is_vs_ld_block_const_ref(fd->src[1]) &&
                      pco_ref_is_ssa(fd->src[0]))
                     fbase = fd->src[0];
                  else if (is_vs_ld_block_const_ref(fd->src[0]) &&
                           pco_ref_is_ssa(fd->src[1]))
                     fbase = fd->src[1];
               }
               seen_bases[num_bases++] = fbase;
            }

            pco_instr *span_lds[64];
            unsigned span_ld_count = 1U;
            span_lds[0] = first;
            pco_instr *last_ld = first;
            unsigned span_len = 1U;
            pco_instr *cur = pco_next_instr(first);
            while (cur && cur->parent_block == block &&
                   span_len < MAX_SPAN_LEN) {
               pco_instr *next = pco_next_instr(cur);
               if (!is_vs_ld_block_span_safe(cur, &pred_live))
                  break;
               span_len++;
               if (cur->op != PCO_OP_LD_BLOCK) {
                  cur = next;
                  continue;
               }
               if (!is_vs_ld_block_eligible(cur) ||
                   !is_vs_ld_block_key_match(first, cur))
                  break;

               /* Peel MOV/MBYP and simple carry-free IADD32(base, const) to
                * expose the underlying per-bone base SSA value.
                */
               pco_ref base = cur->src[3];
               for (unsigned d = 0U; d < 4U && pco_ref_is_ssa(base); ++d) {
                  pco_instr *def = find_ssa_def_in_range(first, cur, base);
                  if (!def)
                     break;
                  if (def->op == PCO_OP_MOV || def->op == PCO_OP_MOVI32 ||
                      def->op == PCO_OP_MBYP) {
                     if (!pco_ref_has_mods_set(def->src[0])) {
                        base = def->src[0];
                        continue;
                     }
                     break;
                  }
                  if (def->op == PCO_OP_IADD32 &&
                      pco_ref_is_null(def->src[2]) &&
                      !pco_ref_has_mods_set(def->src[0]) &&
                      !pco_ref_has_mods_set(def->src[1])) {
                     if (is_vs_ld_block_const_ref(def->src[1]) &&
                         pco_ref_is_ssa(def->src[0]))
                        base = def->src[0];
                     else if (is_vs_ld_block_const_ref(def->src[0]) &&
                              pco_ref_is_ssa(def->src[1]))
                        base = def->src[1];
                  }
                  break;
               }

               bool already = false;
               for (unsigned k = 0U; k < num_bases; ++k) {
                  if (pco_refs_are_equal(seen_bases[k], base, true)) {
                     already = true;
                     break;
                  }
               }
               if (!already && num_bases < MAX_BASES && pco_ref_is_ssa(base)) {
                  if (find_ssa_def_in_range(first, cur, base)) {
                     pco_instr *slice[MAX_SLICE_PER_BASE];
                     unsigned slice_count = 0U;
                     unsigned cap = MIN2(MAX_SLICE_PER_BASE,
                                         MAX_HOISTED_PER_SPAN - total_hoisted);
                     if (cap > 0U &&
                         collect_addr_slice(first, cur, base, 6U, slice,
                                            &slice_count, cap)) {
                        for (unsigned i = 0U; i < slice_count; ++i) {
                           list_del(&slice[i]->link);
                           list_addtail(&slice[i]->link, &first->link);
                        }
                        total_hoisted += slice_count;
                        seen_bases[num_bases++] = base;
                        progress = true;
                     } else {
                        break;
                     }
                  } else {
                     seen_bases[num_bases++] = base;
                  }
               }
               if (span_ld_count < ARRAY_SIZE(span_lds))
                  span_lds[span_ld_count++] = cur;
               last_ld = cur;
               cur = next;
            }

            /* Save resume point before clustering may move last_ld earlier. */
            pco_instr *resume = pco_next_instr(last_ld);

            /* Cluster consecutive independent loads within the coalesced span
             * so their guarded fast-path DMA.LDs issue back-to-back before a
             * single deschedule wait.
             */
            const unsigned max_batch = MAX_BATCH;
            for (unsigned i = 0U; i < span_ld_count; ) {
               pco_instr *head = span_lds[i];
               pco_instr *tail = head;
               unsigned batch_count = 1U;
               while (i + batch_count < span_ld_count &&
                      batch_count < max_batch) {
                  pco_instr *cand = span_lds[i + batch_count];
                  /* Check whether cand's offset def sits in [head, cand). */
                  pco_instr *off_def = find_ssa_def_in_range(head, cand,
                                                             cand->src[3]);
                  if (off_def) {
                     if (!is_vs_ld_block_addr_op(off_def))
                        break;
                     bool off_ok = true;
                     pco_foreach_instr_src (psrc, off_def) {
                        if (find_ssa_def_in_range(head, off_def, *psrc)) {
                           off_ok = false;
                           break;
                        }
                     }
                     if (!off_ok)
                        break;
                  }
                  /* Ensure cand itself has no SSA dependence on [head, cand)
                   * other than off_def.
                   */
                  bool cand_ok = true;
                  pco_foreach_instr_src (psrc, cand) {
                     pco_instr *d = find_ssa_def_in_range(head, cand, *psrc);
                     if (d && d != off_def) {
                        cand_ok = false;
                        break;
                     }
                  }
                  if (!cand_ok)
                     break;
                  if (off_def) {
                     list_del(&off_def->link);
                     list_addtail(&off_def->link, &head->link);
                  }
                  list_del(&cand->link);
                  list_add(&cand->link, &tail->link);
                  tail = cand;
                  batch_count++;
                  progress = true;
               }
               /* On compute with batch_xyz && dma_ld_batch, a follower 12B
                * (3-dword) load can stay in the active batch when its offset is
                * already in wf[1]; on VS/FS or when W1 must be republished,
                * moving the 12B load to the batch head avoids splitting
                * [4u, 4u, 4u, 3u] into two waits.
                */
               if (batch_count >= 2U &&
                   pco_ref_get_imm(span_lds[i]->src[1]) != 3U) {
                  for (unsigned k = 1U; k < batch_count; ++k) {
                     pco_instr *xyz = span_lds[i + k];
                     if (pco_ref_get_imm(xyz->src[1]) == 3U &&
                         pco_ref_is_ssa(xyz->src[3])) {
                        list_del(&xyz->link);
                        list_addtail(&xyz->link, &head->link);
                        for (unsigned m = k; m > 0U; --m)
                           span_lds[i + m] = span_lds[i + m - 1U];
                        span_lds[i] = xyz;
                        head = xyz;
                        tail = span_lds[i + batch_count - 1U];
                        progress = true;
                        break;
                     }
                  }
               }
               if (batch_count >= 2U) {
                  pco_builder kb =
                     pco_builder_create(func, pco_cursor_after_instr(tail));
                  for (unsigned k = 0U; k + 1U < batch_count; ++k) {
                     pco_ref off = span_lds[i + k]->src[3];
                     if (pco_ref_is_ssa(off))
                        pco_keep_dma_offset(&kb, off);
                  }
               }
               i += batch_count;
            }
            first = resume;
         }
      }
   }
   return progress;
}

static bool ref_may_alias_instr_dest(pco_ref ref, pco_instr *mid)
{
   if (pco_ref_is_imm(ref) || pco_ref_is_null(ref))
      return false;
   if (pco_ref_is_ssa(ref)) {
      pco_foreach_instr_dest_ssa (pdest, mid) {
         if (pdest->val == ref.val)
            return true;
      }
      return false;
   }
   if (pco_ref_is_reg(ref)) {
      enum pco_reg_class cls = pco_ref_get_reg_class(ref);
      unsigned start = pco_ref_get_reg_index(ref);
      unsigned end = start + pco_ref_get_chans(ref);
      for (unsigned d = 0; d < mid->num_dests; ++d) {
         pco_ref dst = mid->dest[d];
         if (dst.type != ref.type || !pco_ref_is_reg(dst) ||
             pco_ref_get_reg_class(dst) != cls)
            continue;
         unsigned ds = pco_ref_get_reg_index(dst);
         unsigned de = ds + pco_ref_get_chans(dst);
         if (start < de && ds < end)
            return true;
      }
   }
   return false;
}

static bool sink_xnor_barrier(const pco_instr *mid, enum pco_exec_cnd expected_cc)
{
   if (mid->op == PCO_OP_BR_SKIP_NEXT || mid->op == PCO_OP_BR ||
       mid->op == PCO_OP_CNDST || mid->op == PCO_OP_CNDEF ||
       mid->op == PCO_OP_CNDEND ||
       mid->op == PCO_OP_CNDSM || mid->op == PCO_OP_CNDLT ||
       mid->op == PCO_OP_MUTEX || mid->op == PCO_OP_NOP)
      return true;
   if ((pco_instr_has_rpt(mid) && pco_instr_get_rpt(mid) != 1U) ||
       (pco_instr_has_end(mid) && pco_instr_get_end(mid)) ||
       (pco_instr_has_atom(mid) && pco_instr_get_atom(mid)) ||
       (pco_instr_has_olchk(mid) && pco_instr_get_olchk(mid)))
      return true;
   if (pco_op_info[mid->op].type != PCO_OP_TYPE_PSEUDO) {
      enum pco_exec_cnd mcc = pco_instr_has_exec_cnd(mid)
                                 ? pco_instr_get_exec_cnd(mid)
                                 : PCO_EXEC_CND_E1_ZX;
      if (mcc != expected_cc)
         return true;
   }
   return false;
}

static bool is_fusible_logical_consumer(const pco_instr *cons,
                                        unsigned prod_ssa,
                                        enum pco_exec_cnd prod_cc)
{
   if (!cons || cons->op != PCO_OP_LOGICAL ||
       !pco_ref_is_null(cons->src[0]) || !pco_ref_is_null(cons->src[2]) ||
       pco_ref_has_mods_set(cons->src[1]) ||
       pco_ref_has_mods_set(cons->src[3]) ||
       (pco_instr_has_rpt(cons) && pco_instr_get_rpt(cons) != 1U) ||
       (pco_instr_has_end(cons) && pco_instr_get_end(cons)) ||
       (pco_instr_has_atom(cons) && pco_instr_get_atom(cons)) ||
       (pco_instr_has_olchk(cons) && pco_instr_get_olchk(cons)) ||
       !pco_ref_is_ssa(cons->dest[0]) ||
       pco_ref_get_chans(cons->dest[0]) != 1U)
      return false;

   enum pco_exec_cnd ccc = pco_instr_has_exec_cnd(cons)
                              ? pco_instr_get_exec_cnd(cons)
                              : PCO_EXEC_CND_E1_ZX;
   if (ccc != prod_cc)
      return false;

   enum pco_logiop op = pco_instr_get_logiop(cons);
   if (op != PCO_LOGIOP_AND && op != PCO_LOGIOP_OR &&
       op != PCO_LOGIOP_XOR && op != PCO_LOGIOP_NAND &&
       op != PCO_LOGIOP_NOR && op != PCO_LOGIOP_XNOR)
      return false;

   bool match_s1 = pco_ref_is_ssa(cons->src[1]) &&
                   pco_ref_get_chans(cons->src[1]) == 1U &&
                   cons->src[1].val == prod_ssa;
   bool match_s3 = pco_ref_is_ssa(cons->src[3]) &&
                   pco_ref_get_chans(cons->src[3]) == 1U &&
                   cons->src[3].val == prod_ssa;
   if (match_s1 == match_s3)
      return false;

   pco_ref other = match_s1 ? cons->src[3] : cons->src[1];
   if (pco_ref_is_imm(other) &&
       pco_volcanic_sc_lookup(pco_ref_get_imm(other)) < 0)
      return false;

   return true;
}

static bool sink_volcanic_xnor_logical(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      if (!func->next_ssa)
         continue;

      unsigned *use_count = rzalloc_array_size(NULL, sizeof(*use_count),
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

      pco_foreach_block_in_func (block, func) {
         pco_instr *next_it;
         for (pco_instr *prod = pco_first_instr(block);
              prod && prod->parent_block == block;
              prod = next_it) {
            next_it = pco_next_instr(prod);

            pco_ref xnor_src;
            if (!pco_is_volcanic_logical_not(prod, &xnor_src) ||
                !pco_ref_is_ssa(prod->dest[0]) ||
                pco_ref_get_chans(prod->dest[0]) != 1U ||
                prod->dest[0].val >= func->next_ssa ||
                use_count[prod->dest[0].val] != 1U)
               continue;

            if (pco_ref_is_imm(xnor_src) &&
                pco_volcanic_sc_lookup(pco_ref_get_imm(xnor_src)) < 0)
               continue;

            const pco_instr *prev = pco_prev_instr(prod);
            if (prev && prev->parent_block == block &&
                prev->op == PCO_OP_BR_SKIP_NEXT)
               continue;

            enum pco_exec_cnd pcc = pco_instr_has_exec_cnd(prod)
                                       ? pco_instr_get_exec_cnd(prod)
                                       : PCO_EXEC_CND_E1_ZX;
            unsigned prod_ssa = prod->dest[0].val;

            bool saw_non_pseudo = false;
            pco_instr *cons = NULL;
            for (pco_instr *scan = pco_next_instr(prod);
                 scan && scan->parent_block == block;
                 scan = pco_next_instr(scan)) {
               bool uses_prod = false;
               pco_foreach_instr_src_ssa (psrc, scan) {
                  if (psrc->val == prod_ssa) {
                     uses_prod = true;
                     break;
                  }
               }
               if (uses_prod) {
                  if (saw_non_pseudo &&
                      is_fusible_logical_consumer(scan, prod_ssa, pcc))
                     cons = scan;
                  break;
               }
               if (sink_xnor_barrier(scan, pcc) ||
                   ref_may_alias_instr_dest(xnor_src, scan))
                  break;
               if (pco_op_info[scan->op].type != PCO_OP_TYPE_PSEUDO)
                  saw_non_pseudo = true;
            }

            if (cons) {
               list_del(&prod->link);
               list_addtail(&prod->link, &cons->link);
               progress = true;
            }
         }
      }

      ralloc_free(use_count);
   }

   return progress;
}

static bool is_fitr_op(enum pco_op op)
{
   return op == PCO_OP_FITR || op == PCO_OP_FITRP;
}

/* Cluster independent FITR/FITRP ops separated by at most 2 intervening ops
 * so the Volcanic encoder shares one wait fence instead of alternating W0/W1
 * while preserving FOP/FITR overlap across longer spans.
 */
static bool schedule_volcanic_fitrs(pco_block *block, bool allow_vreg_stage)
{
   bool progress = false;
   pco_instr *cur = pco_first_instr(block);
   while (cur && cur->parent_block == block) {
      if (!is_fitr_op(cur->op) || !in_sample_window(cur, allow_vreg_stage)) {
         cur = pco_next_instr(cur);
         continue;
      }

      pco_instr *fitrs[16] = { cur };
      unsigned n_fitrs = 1;
      pco_instr *between[2];
      unsigned n_between = 0;
      pco_instr *scan = pco_next_instr(cur);
      while (scan && scan->parent_block == block &&
             n_between < ARRAY_SIZE(between) &&
             n_fitrs < ARRAY_SIZE(fitrs)) {
         pco_instr *next = pco_next_instr(scan);
         if (!in_sample_window(scan, allow_vreg_stage) ||
             scan->op == PCO_OP_SMP || scan->op == PCO_OP_LD ||
             scan->op == PCO_OP_LD_BUFFER || scan->op == PCO_OP_LD_BOUNDED)
            break;

         if (is_fitr_op(scan->op)) {
            bool dep = false;
            for (unsigned j = 0; j < n_between; j++) {
               if (instr_has_sample_window_dep(between[j], scan)) {
                  dep = true;
                  break;
               }
            }
            for (unsigned j = 0; !dep && j < n_fitrs; j++) {
               if (instr_has_sample_window_dep(fitrs[j], scan)) {
                  dep = true;
                  break;
               }
            }
            if (!dep) {
               pco_instr *last_fitr = fitrs[n_fitrs - 1];
               if (n_between > 0) {
                  list_del(&scan->link);
                  list_add(&scan->link, &last_fitr->link);
                  progress = true;
               }
               fitrs[n_fitrs++] = scan;
               scan = next;
               continue;
            }
         }
         between[n_between++] = scan;
         scan = next;
      }
      cur = pco_next_instr(fitrs[n_fitrs - 1]);
   }
   return progress;
}

static bool is_pure_ld_buf_span_op(const pco_instr *in)
{
   if (!pco_instr_has_default_exec(in) ||
       (pco_instr_has_end(in) && pco_instr_get_end(in)) ||
       (pco_instr_has_olchk(in) && pco_instr_get_olchk(in)) ||
       (pco_instr_has_atom(in) && pco_instr_get_atom(in)))
      return false;

   if (in->op == PCO_OP_LD_BUFFER)
      return pco_instr_get_mcu_cache_mode_ld(in) == PCO_MCU_CACHE_MODE_LD_NORMAL &&
             pco_ref_is_hwreg(in->src[2]) &&
             pco_ref_get_reg_class(in->src[2]) == PCO_REG_CLASS_SHARED &&
             pco_ref_is_ssa(in->src[3]) &&
             pco_ref_is_imm(in->src[1]) &&
             pco_ref_get_imm(in->src[1]) >= 1U &&
             pco_ref_get_imm(in->src[1]) <= 4U &&
             in->num_dests == 1U &&
             pco_ref_is_ssa(in->dest[0]);

   switch (in->op) {
   case PCO_OP_COMP:
   case PCO_OP_VEC:
   case PCO_OP_MOV:
   case PCO_OP_MOVI32:
   case PCO_OP_MBYP:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FNEG:
   case PCO_OP_FABS:
   case PCO_OP_FFLR:
   case PCO_OP_FFRC:
   case PCO_OP_FCEIL:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FSQRT:
   case PCO_OP_FLOG:
   case PCO_OP_FEXP:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_PCK:
   case PCO_OP_UNPCK:
   case PCO_OP_BCMP:
   case PCO_OP_SCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
      break;
   default:
      return false;
   }

   /* Ensure pure ops only write SSA defs (no mutable vreg aliasing hazards). */
   pco_foreach_instr_dest (pdest, in) {
      if (!pco_ref_is_null(*pdest) && !pco_ref_is_ssa(*pdest) &&
          !pco_ref_is_pred(*pdest))
         return false;
   }
   pco_foreach_instr_src (psrc, in) {
      if (pco_ref_is_vreg(*psrc))
         return false;
   }
   return true;
}

/* Cluster nearby independent compute ld.buffer ops sharing the same immutable
 * SH buffer base across pure ALU so vemit_batch_load() issues them on a single
 * D0 round-trip instead of serializing each load behind its immediate consumer.
 */
static bool schedule_volcanic_cs_ld_buffer_batches(pco_shader *shader,
                                                   unsigned max_batch)
{
   if (max_batch < 2U || shader->stage != MESA_SHADER_COMPUTE)
      return false;

   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         pco_instr *first = pco_first_instr(block);
         while (first && first->parent_block == block) {
            if (first->op != PCO_OP_LD_BUFFER ||
                !is_pure_ld_buf_span_op(first)) {
               first = pco_next_instr(first);
               continue;
            }
            /* Leave already-contiguous LD_BUFFER bursts to keep_dma_load_offsets()
             * and keep_consecutive_ld_offsets() so their wider batching/matvec
             * contracts stay intact.
             */
            pco_instr *imm = pco_next_instr(first);
            while (imm && imm->parent_block == block && imm->op == PCO_OP_COMP)
               imm = pco_next_instr(imm);
            if (imm && imm->parent_block == block && imm->op == PCO_OP_LD_BUFFER) {
               while (imm && imm->parent_block == block &&
                      (imm->op == PCO_OP_LD_BUFFER || imm->op == PCO_OP_COMP))
                  imm = pco_next_instr(imm);
               first = imm;
               continue;
            }

            pco_instr *lds[6] = { first };
            pco_instr *off_defs[6] = { NULL };
            unsigned n = 1U;
            unsigned words = pco_ref_get_imm(first->src[1]);
            unsigned dist = 0U;
            const unsigned cap = MIN2(max_batch, ARRAY_SIZE(lds));
            pco_instr *scan = pco_next_instr(first);
            while (scan && scan->parent_block == block && n < cap &&
                   dist < 80U) {
               pco_instr *next = pco_next_instr(scan);
               if (!is_pure_ld_buf_span_op(scan))
                  break;
               dist++;
               if (scan->op == PCO_OP_LD_BUFFER &&
                   pco_refs_are_equal(scan->src[2], first->src[2], true)) {
                  unsigned nw = pco_ref_get_imm(scan->src[1]);
                  if (words + nw > 16U)
                     break;
                  pco_instr *od =
                     find_ssa_def_in_range(first, scan, scan->src[3]);
                  bool ok = true;
                  if (od) {
                     if (!is_vs_ld_block_addr_op(od)) {
                        ok = false;
                     } else {
                        pco_foreach_instr_src (ps, od) {
                           if (find_ssa_def_in_range(first, od, *ps)) {
                              ok = false;
                              break;
                           }
                        }
                     }
                  }
                  if (ok) {
                     pco_foreach_instr_src (ps, scan) {
                        pco_instr *d =
                           find_ssa_def_in_range(first, scan, *ps);
                        if (d && d != od) {
                           ok = false;
                           break;
                        }
                     }
                  }
                  if (!ok)
                     break;
                  lds[n] = scan;
                  off_defs[n] = od;
                  words += nw;
                  n++;
               }
               scan = next;
            }

            if (n >= 2U) {
               pco_instr *tail = first;
               for (unsigned i = 1U; i < n; ++i) {
                  if (off_defs[i]) {
                     list_del(&off_defs[i]->link);
                     list_addtail(&off_defs[i]->link, &first->link);
                  }
                  list_del(&lds[i]->link);
                  list_add(&lds[i]->link, &tail->link);
                  tail = lds[i];
               }
               pco_builder kb =
                  pco_builder_create(func, pco_cursor_after_instr(tail));
               for (unsigned i = 0U; i + 1U < n; ++i) {
                  if (pco_ref_is_ssa(lds[i]->src[3]))
                     pco_keep_dma_offset(&kb, lds[i]->src[3]);
               }
               first = pco_next_instr(tail);
               progress = true;
            } else {
               first = pco_next_instr(first);
            }
         }
      }
   }
   return progress;
}

bool pco_schedule(pco_shader *shader)
{
   bool progress = false;
   if ((shader->stage == MESA_SHADER_VERTEX ||
        shader->stage == MESA_SHADER_FRAGMENT ||
        (shader->stage == MESA_SHADER_COMPUTE &&
         !shader->data.volcanic.high_reg_pressure)) &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      progress |= schedule_volcanic_vs_ld_block_bases(shader);
   if ((shader->stage == MESA_SHADER_FRAGMENT ||
        shader->stage == MESA_SHADER_VERTEX ||
        shader->stage == MESA_SHADER_COMPUTE) &&
       !shader->data.volcanic.disable_sample_schedule &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      bool sample_progress = false;
      const bool is_compute = shader->stage == MESA_SHADER_COMPUTE;
      const bool allow_vreg = !shader->data.volcanic.disable_sample_vreg_alias;
      const unsigned max_samples = is_compute ? 6U : 3U;
      const unsigned max_lookahead = is_compute ? 128U : 48U;
      pco_foreach_func_in_shader (func, shader) {
         pco_foreach_block_in_func (block, func)
            sample_progress |= schedule_volcanic_samples(block, allow_vreg,
                                                         max_samples,
                                                         max_lookahead);
      }
      shader->data.volcanic.sample_schedule_applied |= sample_progress;
      progress |= sample_progress;
   }
   if (shader->stage == MESA_SHADER_FRAGMENT &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      const bool allow_vreg = !shader->data.volcanic.disable_sample_vreg_alias;
      pco_foreach_func_in_shader (func, shader) {
         pco_foreach_block_in_func (block, func)
            progress |= schedule_volcanic_fitrs(block, allow_vreg);
      }
   }
   if (shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       pco_volcanic_wf_tail_enabled()) {
      if (!shader->data.volcanic.high_reg_pressure)
         progress |= schedule_volcanic_ssa_fop_waves(shader);
      else if ((shader->stage == MESA_SHADER_COMPUTE ||
                shader->stage == MESA_SHADER_FRAGMENT ||
                shader->stage == MESA_SHADER_VERTEX) &&
               !shader->data.common.uses.barriers &&
               !shader->data.volcanic.uses_packed_mma &&
               !shader->data.volcanic.stream_shared_loads)
         progress |= serialize_volcanic_ssa_fop_pairs(shader);
   }
   if (shader->stage == MESA_SHADER_COMPUTE &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       pco_volcanic_wf_tail_enabled()) {
      progress |= schedule_volcanic_fmad_rows(shader);
      progress |= schedule_volcanic_compute_fop_waves(shader);
      progress |= schedule_volcanic_alu_waves(shader);
      progress |= schedule_volcanic_upck_prefetch(shader);
      progress |= schedule_volcanic_upck_batch(shader, 8U);
      progress |= schedule_volcanic_upck_dma_cover(shader);
      progress |= fold_volcanic_vreg_acc_wrappers(shader);
      progress |= schedule_volcanic_fop_ilp(shader, 3U, 0U);
      progress |= schedule_volcanic_cs_ld_buffer_batches(shader, 2U);
   }
   if (shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      pco_foreach_func_in_shader (func, shader)
         progress |= chain_volcanic_if_conds(func);
   }
   if (shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       pco_volcanic_wf_tail_enabled()) {
      pco_foreach_func_in_shader (func, shader)
         progress |= schedule_volcanic_selects(func);
   }
   if (shader->data.volcanic.stream_shared_loads &&
       shader->data.volcanic.stream_row_pairs && pco_volcanic_wf_tail_enabled())
      progress |= schedule_volcanic_fmad_seeds(shader);
   if (shader->data.volcanic.stream_shared_loads &&
       shader->data.volcanic.uses_packed_mma && pco_volcanic_wf_tail_enabled()) {
      if (!shader->data.volcanic.stream_row_pairs && !shader->data.volcanic.compact_packed_mma)
         progress |= schedule_volcanic_packed_products(shader);
      if (!shader->data.volcanic.compact_packed_mma)
         progress |= schedule_volcanic_packed_folds(shader);
   }
   pco_builder b;
   unsigned width = shader->data.volcanic.dma_batch_width ?: 5;
   /* At width two, let the encoder check whether the allocator left
    * the two addresses independent without retaining extra TEMPs.
    */
   if (shader->stage == MESA_SHADER_COMPUTE &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       debug_get_bool_option("PVR_VOLCANIC_DMA_LD_BATCH", true)) {
      if (coalesce_small_ld_buffer(shader)) {
         pco_dce(shader);
         progress = true;
      }
      if ((shader->data.cs.global_shmem && shader->data.cs.shmem.count) ||
          shader->data.cs.local_shmem) {
         if (width > 2 || shader->data.volcanic.schedule_for_pressure ||
             shader->data.volcanic.batch_staging_loads || shader->data.volcanic.matvec_dual_batch)
            progress |= keep_dma_load_offsets(shader, width,
               debug_get_bool_option("PVR_VOLCANIC_BATCH_XYZ", true));
      } else {
         if (coalesce_consecutive_ld_buffer(shader)) {
            pco_dce(shader);
            progress = true;
         }
         progress |= keep_consecutive_ld_offsets(shader);
      }
   }

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op == PCO_OP_WDF || instr->op == PCO_OP_IDF)
            continue;

         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_drc(*psrc))
               continue;

            b = pco_builder_create(func, pco_cursor_after_instr(instr));

            if ((instr->op == PCO_OP_ST32 || instr->op == PCO_OP_ST32_REGBL) &&
                pco_instr_get_idf(instr)) {
               pco_ref addr = pco_ref_chans(instr->src[3], 2);
               pco_idf(&b, *psrc, addr);
               pco_instr_set_idf(instr, false);
            }

            pco_wdf(&b, *psrc);

            /* LD.BOUNDED zeroes its destination before issuing DMA. Don't
             * let RA overlap the result with the still-needed byte offset.
             */
            if (instr->op == PCO_OP_LD_BOUNDED &&
                shader->stage == MESA_SHADER_COMPUTE &&
                shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
                pco_ref_is_ssa(instr->src[3]) && pco_ref_is_reg(instr->src[2]) &&
                pco_ref_get_reg_class(instr->src[2]) == PCO_REG_CLASS_SHARED)
               pco_keep_dma_offset(&b, instr->src[3]);

            progress = true;
            break;
         }
      }
   }

   if (shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      progress |= sink_volcanic_xnor_logical(shader);

   return progress;
}
