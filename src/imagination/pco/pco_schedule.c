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

/**
 * \brief Schedules instructions and inserts waits.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_schedule(pco_shader *shader)
{
   bool progress = false;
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
