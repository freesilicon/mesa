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
#include "util/macros.h"

#include <stdbool.h>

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

static bool is_volcanic_graphics_fop(const pco_instr *instr,
                                     const pco_block *block)
{
   if (!instr || instr->parent_block != block)
      return false;
   if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL &&
       instr->op != PCO_OP_FMAD)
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

/* Group contiguous pure-SSA 32-bit FOP instructions in Volcanic graphics
 * shaders by dependency wave so independent channels (RGBA blend, lerp, 4x4
 * matrix transforms) coalesce onto a single wait-fence tail instead of
 * stalling on each intermediate scalar RAW dependency.
 */
static bool schedule_volcanic_graphics_fop_waves(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         pco_instr *instr = pco_first_instr(block);
         while (instr && instr->parent_block == block) {
            if (!is_volcanic_graphics_fop(instr, block)) {
               instr = pco_next_instr(instr);
               continue;
            }

            pco_instr *run[16];
            unsigned count = 0;
            pco_instr *cur = instr;
            while (count < ARRAY_SIZE(run) &&
                   is_volcanic_graphics_fop(cur, block)) {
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
                        if (wave[i] == w) {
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

/**
 * \brief Schedules instructions and inserts waits.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_schedule(pco_shader *shader)
{
   bool progress = false;
   if (shader->stage != MESA_SHADER_COMPUTE &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       pco_volcanic_wf_tail_enabled())
      progress |= schedule_volcanic_graphics_fop_waves(shader);
   if (shader->stage == MESA_SHADER_COMPUTE &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       pco_volcanic_wf_tail_enabled())
      progress |= schedule_volcanic_fmad_rows(shader);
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
   if (shader->stage == MESA_SHADER_COMPUTE && shader->data.cs.global_shmem &&
       shader->data.cs.shmem.count &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       (width > 2 || shader->data.volcanic.schedule_for_pressure ||
        shader->data.volcanic.batch_staging_loads || shader->data.volcanic.matvec_dual_batch) &&
       debug_get_bool_option("PVR_VOLCANIC_DMA_LD_BATCH", true))
      progress |= keep_dma_load_offsets(shader, width,
         debug_get_bool_option("PVR_VOLCANIC_BATCH_XYZ", true));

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

            progress = true;
            break;
         }
      }
   }

   return progress;
}
