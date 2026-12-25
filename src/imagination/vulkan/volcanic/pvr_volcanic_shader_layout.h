/*
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_VOLCANIC_SHADER_LAYOUT_H
#define PVR_VOLCANIC_SHADER_LAYOUT_H

#include <string.h>

#include "compiler/nir/nir.h"
#include "hwdef/rogue_hw_defs.h"
#include "pco/pco_data.h"
#include "util/bitscan.h"
#include "util/u_math.h"

/* DOOM (2016) finds the lights of a particle with an index which it doesn't
 * clamp to the screen, so it reads past the end of a storage buffer. The
 * garbage from there leads to more reads, far out of bounds, and most likely
 * to GPU faults and resets. It doesn't enable robustBufferAccess. Reading
 * zeros instead means "no lights", so checking storage buffers is enough.
 */
static inline bool
pvr_volcanic_app_needs_robust_ssbos(const char *app_name, const char *engine_name,
                                    bool robust_buffer_access)
{
   return !robust_buffer_access && app_name && engine_name &&
          !strcmp(app_name, "DOOM") && !strcmp(engine_name, "idTech");
}

/* Only complete dwords are accessible. A dynamic descriptor's offset moves
 * its base, not the end of the range relative to that base.
 */
static inline unsigned
pvr_volcanic_ubo_dma_dwords(const pco_ubo_sh_span *span, uint64_t base, uint32_t size)
{
   const unsigned start = span->ubo_dword_offset * 4U;
   if (!base || (base & 3U) || size <= start)
      return 0;

   return MIN2(span->dword_count, (size - start) / 4U);
}

/* Each compute span needs one DMA. Only the span straddling the end of
 * a descriptor also needs a zero tail. Charge another split for overlaps,
 * since adjacent 64-dword bursts can cover the same source dword.
 */
static inline unsigned
pvr_volcanic_ubo_span_bursts(const pco_ubo_sh_span *spans, unsigned count,
                             const pco_ubo_sh_span *next)
{
   bool seen = false;
   for (unsigned i = 0; i < count; i++) {
      const pco_ubo_sh_span *sp = &spans[i];
      if (sp->set != next->set || sp->binding != next->binding)
         continue;

      seen = true;
      if (sp->ubo_dword_offset < next->ubo_dword_offset + next->dword_count &&
          next->ubo_dword_offset < sp->ubo_dword_offset + sp->dword_count)
         return 2;
   }

   return seen ? 1 : 2;
}

/* A promoted draw stage still pays for those extra shared registers on
 * every draw. Past this total the copies cost more than the loads they save.
 */
#define PVR_VOLCANIC_MAX_DRAW_SHAREDS 448U

/* Small draws which each upload their shared registers get much slower when
 * the allocation grows from 26 to 27 blocks of 16 dwords. The number of DMA
 * bursts makes no measurable difference.
 */
#define PVR_VOLCANIC_FAST_DRAW_SHAREDS 416U

/* Leave out some UBO copies if that is enough to stay below the step. Totals
 * above PVR_VOLCANIC_MAX_DRAW_SHAREDS put the descriptors in memory instead.
 */
static inline bool
pvr_volcanic_draw_should_trim_ubo_sh(unsigned base_shareds, unsigned total_shareds)
{
   return base_shareds <= PVR_VOLCANIC_FAST_DRAW_SHAREDS &&
          total_shareds > PVR_VOLCANIC_FAST_DRAW_SHAREDS &&
          total_shareds <= PVR_VOLCANIC_MAX_DRAW_SHAREDS;
}

static inline pco_range
pvr_volcanic_alloc_static_sampler(pco_data *data)
{
   const unsigned start = ALIGN_POT(data->common.shareds, 4);
   /* PCO can read the descriptor words directly. ISA_SMP uses the
    * texture-state heap index stored immediately after those words.
    */
   data->common.shareds = start + ROGUE_NUM_TEXSTATE_DWORDS + 1;
   return (pco_range){ .start = start, .count = ROGUE_NUM_TEXSTATE_DWORDS };
}

static inline void
pvr_volcanic_alloc_shader_constants(pco_data *data, mesa_shader_stage stage)
{
   if (stage == MESA_SHADER_FRAGMENT && data->fs.blend_consts_needed) {
      const unsigned count = util_bitcount(data->fs.blend_consts_needed);
      data->fs.blend_consts = (pco_range){
         .start = data->common.shareds,
         .count = count,
      };
      data->common.shareds += count;
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.num_tile_buffers > 0U) {
      const unsigned start = ALIGN_POT(data->common.shareds, 2U);
      const unsigned count = data->fs.num_tile_buffers * 2U;
      data->fs.tile_buffers = (pco_range){
         .start = start,
         .count = count,
         .stride = 2U,
      };
      data->common.shareds = start + count;
   }

   if (data->common.uses.point_sampler)
      data->common.point_sampler = pvr_volcanic_alloc_static_sampler(data);
   if (data->common.uses.ia_sampler)
      data->common.ia_sampler = pvr_volcanic_alloc_static_sampler(data);
}

static inline pco_range
pvr_volcanic_alloc_view_index(pco_data *data, const nir_shader *nir)
{
   pco_range *range = &data->common.sys_vals[SYSTEM_VALUE_VIEW_INDEX];
   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_VIEW_INDEX)) {
      *range = (pco_range){ .start = data->common.shareds, .count = 1 };
      data->common.shareds++;
   }
   return *range;
}

#endif
