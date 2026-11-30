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

static bool keep_dma_load_offsets(pco_shader *shader, unsigned width, bool batch_xyz)
{
   bool progress = false;
   unsigned sh_base = shader->data.cs.shmem.start;
   bool batch_scalars = shader->data.volcanic.schedule_for_pressure;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         for (pco_instr *instr = pco_first_instr(block); instr && instr->parent_block == block;
              instr = pco_next_instr(instr)) {
            bool scalar = batch_scalars && is_cached_buffer_load(instr, 1);
            bool xyz = batch_xyz && width > 2 && is_cached_buffer_load(instr, 3);
            bool weights = width > 2 && is_cached_buffer_load(instr, 2) &&
                           instr->src[2].val != sh_base;
            bool scale = width > 2 && is_cached_buffer_load(instr, 1) &&
                         instr->src[2].val != sh_base;
            bool staging = shader->data.volcanic.batch_staging_loads &&
                           is_cached_buffer_load(instr, 1) &&
                           instr->src[2].val != sh_base;
            if (shader->data.volcanic.keep_lane_inputs && (scale || weights) && !scalar)
               continue;
            if (!staging && !scalar && !xyz && !weights && !scale &&
                (width <= 2 || !is_tile_load(instr, sh_base)))
               continue;
            /* Limit how many offsets compete with the tile data for TEMPs. */
            pco_instr *loads[6] = { instr };
            unsigned count = 1;
            unsigned batch_width = staging ? 5 : scalar || xyz || weights || scale ? 3 : width;
            unsigned words = 1;
            for (pco_instr *next = pco_next_instr(instr);
                 next && next->parent_block == block && count < batch_width;
                 next = pco_next_instr(next)) {
               if (next->op == PCO_OP_COMP)
                  continue;
               bool match = is_tile_load(next, sh_base);
               if (staging) {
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
               else if (xyz || weights)
                  match = is_cached_buffer_load(next, count == 1 ? 1 : 8);
               if (!match)
                  break;
               loads[count++] = next;
            }
            if (count == 1 || (!staging && (scale || weights) && !scalar && count != 3))
               continue;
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

/**
 * \brief Schedules instructions and inserts waits.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_schedule(pco_shader *shader)
{
   bool progress = false;
   if (shader->data.volcanic.stream_shared_loads &&
       shader->data.volcanic.stream_row_pairs && pco_volcanic_wf_tail_enabled())
      progress |= schedule_volcanic_fmad_seeds(shader);
   if (shader->data.volcanic.stream_shared_loads &&
       shader->data.volcanic.uses_packed_mma && pco_volcanic_wf_tail_enabled())
      progress |= schedule_volcanic_packed_folds(shader);
   pco_builder b;
   unsigned width = shader->data.volcanic.dma_batch_width ?: 5;
   /* At width two, let the encoder check whether the allocator left
    * the two addresses independent without retaining extra TEMPs.
    */
   if (shader->stage == MESA_SHADER_COMPUTE && shader->data.cs.global_shmem &&
       shader->data.cs.shmem.count &&
       shader->nir->info.shared_size < 8192 &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       (width > 2 || shader->data.volcanic.schedule_for_pressure ||
        shader->data.volcanic.batch_staging_loads) &&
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
